"""Kernels of the sparse Cholesky factorization ``P A Pᵀ = L Lᵀ``.

Plain Python on purpose, like :mod:`gridstate.algebra._selinv_kernels`:
:mod:`gridstate.algebra.sparse_cholesky` compiles them with numba (the optional
``numba`` extra) and the tests run them as they are on small matrices. Kept
apart from the rest of the package so that the optional Cython build leaves the
module as plain Python. The kernels call no helper functions.

Matrices are in CSC form with 64-bit indices. The factor keeps the row indices
of a column ascending, so the diagonal entry comes first.

The factorization goes column by column without BLAS: the factor of a power
network has a few entries per column, so the dense blocks are too small for
library calls to pay off. Runs of columns with one row pattern are still used
to update several columns at a time.
"""

from __future__ import annotations

import numpy as np


def _permute_lower(
    n: int,
    ptr: np.ndarray,
    row: np.ndarray,
    pinv: np.ndarray,
    c_ptr: np.ndarray,
    c_row: np.ndarray,
    c_src: np.ndarray,
) -> None:
    """Lower triangle of ``P A Pᵀ`` from the lower triangle of ``A``.

    ``pinv[i]`` is the position of row ``i`` in the new order. ``c_src[q]`` is
    the slot of ``A`` that entry ``q`` of the result comes from. Rows within a
    column are in no particular order.
    """
    fill = np.zeros(n + 1, dtype=np.int64)
    for j in range(n):
        for p in range(ptr[j], ptr[j + 1]):
            fill[min(pinv[row[p]], pinv[j]) + 1] += 1
    for j in range(n):
        fill[j + 1] += fill[j]
    for j in range(n + 1):
        c_ptr[j] = fill[j]
    for j in range(n):
        for p in range(ptr[j], ptr[j + 1]):
            a = pinv[row[p]]
            b = pinv[j]
            c = min(a, b)
            q = fill[c]
            fill[c] = q + 1
            c_row[q] = max(a, b)
            c_src[q] = p


def _scatter_lower(
    n: int,
    a_ptr: np.ndarray,
    a_row: np.ndarray,
    a_val: np.ndarray,
    ptr: np.ndarray,
    row: np.ndarray,
    out: np.ndarray,
) -> bool:
    """Values of the lower triangle of ``A`` on a pattern that may be wider.

    ``A`` is CSC with rows in any order; repeated entries are summed and the
    holes of the pattern get zeros. ``False`` when ``A`` has an entry outside
    the pattern (``out`` is then incomplete).
    """
    slot = np.full(n, -1, dtype=np.int64)
    for j in range(n):
        first = ptr[j]
        for p in range(first, ptr[j + 1]):
            slot[row[p]] = p
            out[p] = 0.0
        for q in range(a_ptr[j], a_ptr[j + 1]):
            i = a_row[q]
            if i < j:
                continue
            p = slot[i]
            if p < first:  # left by an earlier column
                return False
            out[p] += a_val[q]
    return True


def _etree_counts(
    n: int, r_ptr: np.ndarray, r_col: np.ndarray, parent: np.ndarray, l_ptr: np.ndarray
) -> None:
    """Elimination tree and column pointers of ``L``.

    ``r_ptr``/``r_col`` list the columns ``k <= i`` of every row ``i`` of the
    lower triangle. Row ``i`` of ``L`` is the union of the tree paths from those
    columns up to ``i`` (the row subtree).
    """
    ancestor = np.empty(n, dtype=np.int64)
    mark = np.empty(n, dtype=np.int64)
    count = np.ones(n, dtype=np.int64)
    for i in range(n):
        parent[i] = -1
        ancestor[i] = -1
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while k != -1 and k < i:  # path compression
                up = ancestor[k]
                ancestor[k] = i
                if up == -1:
                    parent[k] = i
                k = up
        mark[i] = i
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while mark[k] != i:
                count[k] += 1
                mark[k] = i
                k = parent[k]
    l_ptr[0] = 0
    for j in range(n):
        l_ptr[j + 1] = l_ptr[j] + count[j]


def _fill_pattern(
    n: int,
    r_ptr: np.ndarray,
    r_col: np.ndarray,
    parent: np.ndarray,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
) -> None:
    """Row indices of ``L``; ascending in every column (rows are visited in order)."""
    mark = np.empty(n, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64)
    for i in range(n):
        mark[i] = i
        pos[i] = l_ptr[i] + 1
        l_row[l_ptr[i]] = i
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while mark[k] != i:
                l_row[pos[k]] = i
                pos[k] += 1
                mark[k] = i
                k = parent[k]


def _supernodes(n: int, l_ptr: np.ndarray, parent: np.ndarray, s_ptr: np.ndarray) -> int:
    """Runs of columns that share one row pattern; ``s_ptr`` gets their first columns.

    Column ``j + 1`` joins the run of ``j`` when it is the parent of ``j`` and
    its pattern is that of ``j`` without the row ``j``.

    Returns:
        The number of runs ``m``; ``s_ptr[m] = n``.
    """
    m = 0
    for j in range(n):
        if j == 0 or parent[j - 1] != j or l_ptr[j] - l_ptr[j - 1] != l_ptr[j + 1] - l_ptr[j] + 1:
            s_ptr[m] = j
            m += 1
    s_ptr[m] = n
    return m


def _factorize(
    n: int,
    c_ptr: np.ndarray,
    c_row: np.ndarray,
    c_src: np.ndarray,
    a_val: np.ndarray,
    s_ptr: np.ndarray,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
    l_val: np.ndarray,
) -> int:
    """Left-looking numeric factorization on a fixed pattern.

    A column is updated by whole supernodes (:func:`_supernodes`), four columns
    at a time: the columns of a run share the row indices, so one indexed write
    serves four updates.

    Returns:
        ``0`` on success; ``j + 1`` when the pivot of column ``j`` is not a
        positive finite number (``l_val`` is then incomplete).
    """
    m = s_ptr.size - 1
    x = np.zeros(n)
    work = np.empty(n)
    pos = np.empty(m, dtype=np.int64)  # offset of the next row in the row list of a run
    head = np.full(n, -1, dtype=np.int64)  # runs whose next row is j
    link = np.empty(m, dtype=np.int64)
    for s in range(m):
        first = s_ptr[s]
        last = s_ptr[s + 1]
        for j in range(first, last):
            for q in range(c_ptr[j], c_ptr[j + 1]):
                x[c_row[q]] += a_val[c_src[q]]
            # The run itself (its columns before j) comes first, then the
            # finished runs linked to row j.
            k = s
            nxt = head[j]
            while k != -1:
                f = s_ptr[k]
                if k == s:
                    e = j
                    t0 = j - f
                else:
                    e = s_ptr[k + 1]
                    t0 = pos[k]
                rows = l_ptr[f]
                size = l_ptr[f + 1] - rows
                c = f
                # Slices let the compiler drop the negative-index handling and
                # vectorize the sums.
                idx = l_row[rows + t0 : rows + size]
                acc = work[: size - t0]
                if c + 4 <= e:
                    acc[:] = 0.0
                    while c + 4 <= e:
                        # Row offset t of the run is slot l_ptr[c] - (c - f) + t of column c.
                        b0 = l_ptr[c] - (c - f)
                        b1 = l_ptr[c + 1] - (c + 1 - f)
                        b2 = l_ptr[c + 2] - (c + 2 - f)
                        b3 = l_ptr[c + 3] - (c + 3 - f)
                        v0 = l_val[b0 + t0 : b0 + size]
                        v1 = l_val[b1 + t0 : b1 + size]
                        v2 = l_val[b2 + t0 : b2 + size]
                        v3 = l_val[b3 + t0 : b3 + size]
                        u0 = v0[0]
                        u1 = v1[0]
                        u2 = v2[0]
                        u3 = v3[0]
                        for t in range(acc.size):
                            acc[t] += v0[t] * u0 + v1[t] * u1 + v2[t] * u2 + v3[t] * u3
                        c += 4
                    for t in range(acc.size):
                        x[idx[t]] -= acc[t]
                while c + 2 <= e:
                    b0 = l_ptr[c] - (c - f)
                    b1 = l_ptr[c + 1] - (c + 1 - f)
                    v0 = l_val[b0 + t0 : b0 + size]
                    v1 = l_val[b1 + t0 : b1 + size]
                    u0 = v0[0]
                    u1 = v1[0]
                    for t in range(idx.size):
                        x[idx[t]] -= v0[t] * u0 + v1[t] * u1
                    c += 2
                if c < e:
                    b0 = l_ptr[c] - (c - f)
                    v0 = l_val[b0 + t0 : b0 + size]
                    u0 = v0[0]
                    for t in range(idx.size):
                        x[idx[t]] -= v0[t] * u0
                if k != s:
                    t0 += 1
                    if t0 < size:
                        pos[k] = t0
                        i = l_row[rows + t0]
                        link[k] = head[i]
                        head[i] = k
                k = nxt
                if k != -1:
                    nxt = link[k]
            d = x[j]
            if not (d > 0.0 and d < np.inf):
                return j + 1
            d = np.sqrt(d)
            x[j] = 0.0
            p0 = l_ptr[j]
            l_val[p0] = d
            for p in range(p0 + 1, l_ptr[j + 1]):
                i = l_row[p]
                l_val[p] = x[i] / d
                x[i] = 0.0
        width = last - first
        rows = l_ptr[first]
        if width < l_ptr[first + 1] - rows:
            pos[s] = width
            i = l_row[rows + width]
            link[s] = head[i]
            head[i] = s
    return 0


def _solve(
    n: int,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
    l_val: np.ndarray,
    pinv: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
) -> None:
    """``out = A⁻¹ b`` with ``P A Pᵀ = L Lᵀ``."""
    y = np.empty(n)
    for i in range(n):
        y[pinv[i]] = b[i]
    for j in range(n):
        yj = y[j] / l_val[l_ptr[j]]
        y[j] = yj
        for p in range(l_ptr[j] + 1, l_ptr[j + 1]):
            y[l_row[p]] -= l_val[p] * yj
    for j in range(n - 1, -1, -1):
        s = y[j]
        for p in range(l_ptr[j] + 1, l_ptr[j + 1]):
            s -= l_val[p] * y[l_row[p]]
        y[j] = s / l_val[l_ptr[j]]
    for i in range(n):
        out[i] = y[pinv[i]]


def _row_norms(
    rows: np.ndarray,
    h_ptr: np.ndarray,
    h_col: np.ndarray,
    h_data: np.ndarray,
    pinv: np.ndarray,
    parent: np.ndarray,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
    l_val: np.ndarray,
    out: np.ndarray,
) -> None:
    """``out[i] = hᵢ A⁻¹ hᵢᵀ = ‖L⁻¹ P hᵢᵀ‖²`` for every row ``i`` in ``rows`` of ``H``.

    The forward solve visits only the elimination-tree paths of the non-zeros
    of ``hᵢ``, merged in ascending order.
    """
    n = pinv.size
    x = np.zeros(n)
    mark = np.full(n, -1, dtype=np.int64)
    reach = np.empty(n, dtype=np.int64)
    for t in range(rows.size):
        i = rows[t]
        size = 0
        for q in range(h_ptr[i], h_ptr[i + 1]):
            k = pinv[h_col[q]]
            x[k] += h_data[q]
            while k != -1 and mark[k] != t:
                mark[k] = t
                reach[size] = k
                size += 1
                k = parent[k]
        order = np.sort(reach[:size])
        acc = 0.0
        for s in range(size):
            j = order[s]
            xj = x[j] / l_val[l_ptr[j]]
            x[j] = 0.0
            if xj == 0.0:
                continue
            acc += xj * xj
            for p in range(l_ptr[j] + 1, l_ptr[j + 1]):
                x[l_row[p]] -= l_val[p] * xj
        out[i] = acc

"""Sparse Cholesky factorization ``P A Pᵀ = L Lᵀ`` with a reusable analysis.

Newton systems of the estimator share one sparsity pattern while the values
change, so the work is split in two:

* :func:`analyse` — fill-reducing ordering, elimination tree and pattern of
  ``L``. The ordering is the minimum degree ordering of ``A`` that scipy's
  SuperLU computes (``MMD_AT_PLUS_A``); a few latest analyses are kept for the
  process, so the repeated solves of one network share theirs;
* :func:`factorize` — values of ``L`` on that pattern.

The kernels (:mod:`gridstate.algebra._chol_kernels`) are compiled by numba (the
optional ``numba`` extra); :func:`load_kernels` returns ``None`` without it. The
module depends on numpy and scipy only and on nothing else in the package.

Matrices are passed as the lower triangle in CSC form (``indptr``, ``indices``,
one value per entry), with every diagonal entry present and no duplicates.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

from gridstate.algebra import _chol_kernels


logger = logging.getLogger(__name__)

#: Number of latest analyses kept by :func:`analyse`.
CACHED_ANALYSES = 4


class NotPositiveDefiniteError(ArithmeticError):
    """A pivot of the factorization is not a positive finite number."""


class AnalysisError(ArithmeticError):
    """No fill-reducing ordering could be computed."""


@dataclass(frozen=True)
class CholeskyKernels:
    """Kernels of :mod:`gridstate.algebra._chol_kernels` (compiled or not)."""

    permute_lower: Callable[..., None]
    scatter_lower: Callable[..., bool]
    etree_counts: Callable[..., None]
    fill_pattern: Callable[..., None]
    supernodes: Callable[..., int]
    factorize: Callable[..., int]
    solve: Callable[..., None]
    row_norms: Callable[..., None]


_KERNEL_NAMES = tuple(CholeskyKernels.__dataclass_fields__)


def python_kernels() -> CholeskyKernels:
    """The kernels as plain Python (reference and tests; slow on large models)."""
    return CholeskyKernels(**{k: getattr(_chol_kernels, f"_{k}") for k in _KERNEL_NAMES})


@functools.lru_cache(maxsize=1)
def load_kernels() -> CholeskyKernels | None:
    """The numba-compiled kernels; ``None`` when unusable.

    Compiled once per process (or loaded from numba's on-disk cache, see
    ``NUMBA_CACHE_DIR``) and checked on a small matrix; any import, compilation
    or agreement failure disables them.
    """
    try:
        from numba import njit
    except Exception as exc:  # ImportError (no numba) or a numba-side failure
        logger.debug("sparse Cholesky: numba unavailable: %s", exc)
        return None
    plain = python_kernels()
    try:
        try:
            jit = njit(cache=True)
            kernels = CholeskyKernels(**{k: jit(getattr(plain, k)) for k in _KERNEL_NAMES})
        except RuntimeError:  # no writable cache location: compile per process
            kernels = CholeskyKernels(**{k: njit(getattr(plain, k)) for k in _KERNEL_NAMES})
        ok = _self_check(kernels)
    except Exception as exc:
        logger.warning("sparse Cholesky kernels failed to compile/run: %s", exc)
        return None
    if not ok:
        logger.warning("sparse Cholesky kernels disagree with a dense solution")
        return None
    return kernels


@dataclass(frozen=True, eq=False)
class Analysis:
    """Ordering and pattern of ``L`` for one pattern of ``A``.

    Attributes:
        indptr, indices: the analysed lower triangle of ``A``.
        perm_inv: ``perm_inv[i]`` is the position of row ``i`` in the factor.
        parent: elimination tree (``-1`` — a root).
        c_ptr, c_row, c_src: lower triangle of ``P A Pᵀ`` and the slots of ``A``
            its entries come from.
        s_ptr: first columns of the supernodes.
        l_ptr, l_row: pattern of ``L`` (rows ascending, diagonal first).
    """

    indptr: np.ndarray
    indices: np.ndarray
    perm_inv: np.ndarray
    parent: np.ndarray
    c_ptr: np.ndarray
    c_row: np.ndarray
    c_src: np.ndarray
    s_ptr: np.ndarray
    l_ptr: np.ndarray
    l_row: np.ndarray

    @property
    def n(self) -> int:
        return int(self.indptr.size - 1)

    def is_for(self, indptr: np.ndarray, indices: np.ndarray) -> bool:
        """The analysis was made for exactly this pattern."""
        return np.array_equal(self.indptr, indptr) and np.array_equal(self.indices, indices)


@dataclass(frozen=True, eq=False)
class Factor:
    """Numeric factor: ``P A Pᵀ = L Lᵀ``, ``L`` on the pattern of ``analysis``."""

    analysis: Analysis
    l_val: np.ndarray
    kernels: CholeskyKernels

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``A⁻¹ rhs`` for one right-hand side."""
        a = self.analysis
        b = np.ascontiguousarray(rhs, dtype=np.float64).ravel()
        if b.size != a.n:
            raise ValueError(f"right-hand side of size {b.size}, matrix of size {a.n}")
        out = np.empty(a.n)
        self.kernels.solve(a.n, a.l_ptr, a.l_row, self.l_val, a.perm_inv, b, out)
        return out

    def row_norms(self, H: csr_matrix, rows: np.ndarray, out: np.ndarray) -> None:
        """Write ``hᵢ A⁻¹ hᵢᵀ`` of the rows ``rows`` of ``H`` into ``out``."""
        a = self.analysis
        if H.shape[1] != a.n:
            raise ValueError(f"H has {H.shape[1]} columns, matrix of size {a.n}")
        self.kernels.row_norms(
            np.ascontiguousarray(rows, dtype=np.int64),
            H.indptr.astype(np.int64),
            H.indices.astype(np.int64),
            np.ascontiguousarray(H.data, dtype=np.float64),
            a.perm_inv,
            a.parent,
            a.l_ptr,
            a.l_row,
            self.l_val,
            out,
        )


# Latest analyses, newest first. Rebound as a whole, never changed in place, so
# concurrent solves at worst repeat an analysis.
_recent: tuple[Analysis, ...] = ()


def analyse(indptr: np.ndarray, indices: np.ndarray, kernels: CholeskyKernels) -> Analysis:
    """Analysis of a lower-triangle pattern (an equal recent one is reused).

    Raises:
        AnalysisError: SuperLU could not order the matrix.
    """
    global _recent
    for known in _recent:
        if known.is_for(indptr, indices):
            return known
    analysis = _analyse(indptr, indices, kernels)
    _recent = (analysis, *_recent[: CACHED_ANALYSES - 1])
    return analysis


def _analyse(indptr: np.ndarray, indices: np.ndarray, kernels: CholeskyKernels) -> Analysis:
    ptr = np.array(indptr, dtype=np.int64)
    row = np.array(indices, dtype=np.int64)
    n = ptr.size - 1
    perm_inv = _minimum_degree(ptr, row)
    c_ptr = np.empty(n + 1, dtype=np.int64)
    c_row = np.empty(row.size, dtype=np.int64)
    c_src = np.empty(row.size, dtype=np.int64)
    kernels.permute_lower(n, ptr, row, perm_inv, c_ptr, c_row, c_src)
    by_row = csr_matrix(csc_matrix((np.ones(row.size), c_row, c_ptr), shape=(n, n)))
    r_ptr = by_row.indptr.astype(np.int64)
    r_col = by_row.indices.astype(np.int64)
    parent = np.empty(n, dtype=np.int64)
    l_ptr = np.empty(n + 1, dtype=np.int64)
    kernels.etree_counts(n, r_ptr, r_col, parent, l_ptr)
    l_row = np.empty(int(l_ptr[-1]), dtype=np.int64)
    kernels.fill_pattern(n, r_ptr, r_col, parent, l_ptr, l_row)
    s_ptr = np.empty(n + 1, dtype=np.int64)
    count = kernels.supernodes(n, l_ptr, parent, s_ptr)
    return Analysis(
        indptr=ptr,
        indices=row,
        perm_inv=perm_inv,
        parent=parent,
        c_ptr=c_ptr,
        c_row=c_row,
        c_src=c_src,
        s_ptr=s_ptr[: count + 1].copy(),
        l_ptr=l_ptr,
        l_row=l_row,
    )


def _minimum_degree(ptr: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Position of every row in a minimum degree ordering of the pattern.

    SuperLU orders by the pattern alone, but only as part of a factorization:
    it gets a diagonally dominant matrix with this pattern.
    """
    n = ptr.size - 1
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    col = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    off = row != col
    r, c = row[off], col[off]
    degree = np.bincount(r, minlength=n) + np.bincount(c, minlength=n)
    diag = np.arange(n, dtype=np.int64)
    pattern = csc_matrix(
        (
            np.concatenate([np.full(2 * r.size, -1.0), degree + 1.0]),
            (np.concatenate([r, c, diag]), np.concatenate([c, r, diag])),
        ),
        shape=(n, n),
    )
    try:
        lu = splu(
            pattern,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
    except (RuntimeError, MemoryError) as exc:
        raise AnalysisError(f"no fill-reducing ordering: {exc}") from exc
    return np.asarray(lu.perm_c, dtype=np.int64)


def values_on(analysis: Analysis, A: csc_matrix, kernels: CholeskyKernels) -> np.ndarray | None:
    """Lower-triangle values of ``A`` on the analysed pattern (zeros in the holes).

    ``None`` when ``A`` has another size or an entry outside the pattern.
    """
    if A.shape[0] != analysis.n:
        return None
    out = np.empty(analysis.indices.size)
    fits = kernels.scatter_lower(
        analysis.n,
        A.indptr.astype(np.int64),
        A.indices.astype(np.int64),
        np.ascontiguousarray(A.data, dtype=np.float64),
        analysis.indptr,
        analysis.indices,
        out,
    )
    return out if fits else None


def factorize(analysis: Analysis, values: np.ndarray, kernels: CholeskyKernels) -> Factor:
    """Numeric factorization of the values of the analysed lower triangle.

    Raises:
        NotPositiveDefiniteError: a pivot is not a positive finite number.
    """
    a = analysis
    vals = np.ascontiguousarray(values, dtype=np.float64)
    if vals.size != a.indices.size:
        raise ValueError(f"{vals.size} values for a pattern of {a.indices.size} entries")
    l_val = np.empty(a.l_row.size)
    failed = kernels.factorize(
        a.n, a.c_ptr, a.c_row, a.c_src, vals, a.s_ptr, a.l_ptr, a.l_row, l_val
    )
    if failed:
        raise NotPositiveDefiniteError(f"pivot {failed} of {a.n} is not positive")
    return Factor(analysis=a, l_val=l_val, kernels=kernels)


def factorize_shifted(
    analysis: Analysis, values: np.ndarray, kernels: CholeskyKernels, shifts: Sequence[float]
) -> tuple[Factor, float] | None:
    """Factor of ``A + eps·diag(A)`` for the first ``eps`` of ``shifts`` that works.

    For a matrix that is positive definite in exact arithmetic only. Returns
    the factor and its ``eps``; ``None`` when no shift helps or the diagonal has
    a non-positive entry.
    """
    a = analysis
    col = np.repeat(np.arange(a.n), np.diff(a.indptr))
    on_diag = a.indices == col
    diag = values[on_diag]
    if not np.all(diag > 0.0):
        return None
    for eps in shifts:
        shifted = np.array(values, dtype=np.float64)
        shifted[on_diag] = diag + eps * diag
        try:
            return factorize(analysis, shifted, kernels), eps
        except NotPositiveDefiniteError:
            continue
    return None


def lower_with_diagonal(A: csc_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(indptr, indices, values)`` of the lower triangle, every diagonal entry present.

    Rows ascend within a column; entries repeated in ``A`` are summed.
    """
    n = A.shape[0]
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()  # sorts the rows as well
    col = np.repeat(np.arange(n), np.diff(A.indptr))
    lower_part = A.indices >= col
    ptr = np.concatenate([[0], np.cumsum(lower_part)])[A.indptr].astype(np.int64)
    row = A.indices[lower_part].astype(np.int64)
    if np.all(np.diff(ptr) > 0) and np.array_equal(row[ptr[:-1]], np.arange(n)):
        return ptr, row, np.asarray(A.data[lower_part], dtype=np.float64)
    coo = A.tocoo()  # a structurally missing diagonal entry
    keep = coo.row >= coo.col
    diag = np.arange(n)
    lower = csc_matrix(
        (
            np.concatenate([coo.data[keep], np.zeros(n)]),
            (np.concatenate([coo.row[keep], diag]), np.concatenate([coo.col[keep], diag])),
        ),
        shape=(n, n),
        dtype=np.float64,
    )
    lower.sum_duplicates()  # keeps explicit zeros
    return lower.indptr.astype(np.int64), lower.indices.astype(np.int64), lower.data


def _self_check(kernels: CholeskyKernels) -> bool:
    """Solution, row norms and the failure code on a small arrow-and-band matrix."""
    n = 12
    A = (
        np.diag(np.full(n, 8.0))
        + np.diag(np.full(n - 1, -2.0), 1)
        + np.diag(np.full(n - 1, -2.0), -1)
    )
    A[-1, : n - 2] = A[: n - 2, -1] = 0.5
    ptr, row, val = lower_with_diagonal(csc_matrix(A))
    analysis = _analyse(ptr, row, kernels)
    factor = factorize(analysis, val, kernels)
    b = np.arange(1.0, n + 1.0)
    H = csr_matrix(np.eye(3, n) + np.eye(3, n, 5))
    got = np.empty(3)
    factor.row_norms(H, np.arange(3), got)
    Hd = H.toarray()
    want = np.einsum("ij,ij->i", Hd, np.linalg.solve(A, Hd.T).T)
    try:
        factorize(analysis, -val, kernels)
    except NotPositiveDefiniteError:
        pass
    else:
        return False
    return bool(
        np.allclose(factor.solve(b), np.linalg.solve(A, b), rtol=1e-12, atol=0.0)
        and np.allclose(got, want, rtol=1e-12, atol=0.0)
    )


__all__ = [
    "Analysis",
    "AnalysisError",
    "CholeskyKernels",
    "Factor",
    "NotPositiveDefiniteError",
    "analyse",
    "factorize",
    "factorize_shifted",
    "load_kernels",
    "lower_with_diagonal",
    "python_kernels",
    "values_on",
]

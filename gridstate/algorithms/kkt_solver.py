"""Solver for a sequence of Newton KKT systems (normal equations).

Within a single solve (WLS LM loop, IPM inner Newton) each iteration solves
``G·d = rhs`` with ``G = HᵀR⁻¹H (+ diagonal term)`` — a symmetric
positive definite matrix whose sparsity structure is practically unchanged between
iterations: only the values change (V/δ in the
trigonometry of H, huber weights in R⁻¹, the barrier diagonal). This makes it possible to
do the symbolic analysis once and afterwards only a numeric
refactorization — ``scipy.sparse.linalg.spsolve`` cannot do that (every
call = full analysis + LU).

The ``"cholesky"`` backend is the package's own sparse Cholesky factorization
(:mod:`gridstate.algebra.sparse_cholesky`, numba kernels, the ``numba`` extra).
Late IPM iterations are close to quasi-definite (barrier ~1e14 on the
diagonal), and the factorization may break down on them by rounding. Such a
matrix is factorized once more with a tiny relative diagonal shift
(:data:`REG_SHIFTS`) and the solution gets one step of iterative refinement
against the unshifted matrix. Only a matrix that breaks down with the largest
shift as well (loss of observability) goes to a single ``spsolve`` with a
warning.

Pattern of ``G``: scipy prunes numerical zeros in a sparse product, so the
pattern of an assembled ``G`` jitters by a few entries between iterations. The
solver keeps the union of the patterns seen so far and stores explicit zeros
in the holes; the analysis is repeated only when the union grows.

Fixed-pattern Gram path (:meth:`KKTSolver.solve_normal`): within one solve the
Jacobian keeps its sparsity pattern (``JacobianPattern``), so the pattern of
``HᵀH`` is fixed as well. ``G = Hᵀ·diag(w)·H`` is then assembled by a numba
kernel straight into the sorted lower triangle of that pattern, skipping
scipy's sparse product and sort, and one analysis serves the whole solve. The
values of ``G`` are bit-identical to the scipy product, which remains the
fallback (a Jacobian whose pattern changes between calls, a disagreement of
the kernel with scipy).
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags, tril
from scipy.sparse.linalg import factorized, spsolve

from gridstate.algebra.sparse_cholesky import (
    Analysis,
    CholeskyKernels,
    analyse,
    factorize,
    factorize_shifted,
    load_kernels,
    lower_with_diagonal,
    values_on,
)
from gridstate.utils import scale_csr_rows


logger = logging.getLogger(__name__)

# Environment switch of the numba kernels: "0" disables them (scipy path).
NUMBA_ENV = "GRIDSTATE_NUMBA"

# Relative diagonal shifts (``G + eps·diag(G)``) tried after the factorization
# breaks down, before falling back to spsolve.
REG_SHIFTS = (1e-14, 1e-12, 1e-10)

# System size from which a missing numba is worth a warning.
LARGE_SYSTEM = 5000


def cholesky_kernels() -> CholeskyKernels | None:
    """Compiled kernels of the sparse Cholesky; ``None`` without a usable numba."""
    if os.environ.get(NUMBA_ENV, "1") == "0":
        return None
    return load_kernels()


@functools.cache
def _warn_slow_backend() -> None:
    """Once per process: a large system without the Cholesky backend."""
    if cholesky_kernels() is not None:
        return
    logger.warning(
        "kkt_solver='auto': numba is not available — every Newton system goes to "
        "spsolve and the normalized residuals to SuperLU; on networks of thousands "
        "of nodes that is minutes instead of seconds (pip install gridstate[numba])"
    )


def resolve_backend(backend: str) -> str:
    """Resolve ``"auto"`` into a concrete backend depending on whether numba is available.

    Args:
        backend: ``"auto"`` | ``"cholesky"`` | ``"scipy"``; ``"cholmod"`` is the
            former name of ``"cholesky"`` and is still accepted.

    Returns:
        ``"cholesky"`` or ``"scipy"``.

    Raises:
        ImportError: an explicit ``"cholesky"`` request without a usable numba.
        ValueError: unknown backend name.
    """
    if backend == "scipy":
        return "scipy"
    if backend in ("cholesky", "cholmod"):
        if cholesky_kernels() is None:
            raise ImportError(
                f"kkt_solver={backend!r} requires numba (pip install gridstate[numba]) "
                f"and {NUMBA_ENV} other than 0; use 'auto' for an automatic fallback"
            )
        return "cholesky"
    if backend == "auto":
        return "cholesky" if cholesky_kernels() is not None else "scipy"
    raise ValueError(f"unknown kkt_solver: {backend!r}; available: 'auto', 'cholesky', 'scipy'")


def gram_scipy(
    H: csr_matrix,
    w: np.ndarray,
    diag: np.ndarray | None = None,
    HtW: Any = None,
) -> csc_matrix:
    """``Hᵀ·diag(w)·H (+ diag(diag))`` the way the solvers build it with scipy.

    ``HtW`` — precomputed ``scale_csr_rows(H, w).T`` (built here when omitted).
    """
    if HtW is None:
        HtW = scale_csr_rows(H, w).T
    G = (HtW @ H).tocsc()
    if diag is not None:
        G = G + diags(diag, format="csc")
    return G


GramKernel = Callable[..., None]


@functools.lru_cache(maxsize=1)
def _load_gram_kernel() -> GramKernel | None:
    """Import and JIT the numba Gram kernel; ``None`` when unusable.

    The kernel is compiled once per process (or loaded from numba's on-disk
    cache) and self-checked against the scipy product on a case where a fused
    multiply-add would change the last bit; any import, compilation or
    agreement failure disables the fast path.
    """
    try:
        from gridstate.algorithms._gram_numba import gram_lower
    except Exception as exc:  # ImportError (no numba) or a numba-side failure
        logger.debug("kkt: numba Gram kernel unavailable: %s", exc)
        return None
    try:
        ok = _self_check(gram_lower)
    except Exception as exc:
        logger.warning("kkt: numba Gram kernel failed to compile/run, scipy path used: %s", exc)
        return None
    if not ok:
        logger.warning("kkt: numba Gram kernel disagrees with scipy, scipy path used")
        return None
    kernel: GramKernel = gram_lower
    return kernel


def numba_gram_available() -> bool:
    """The numba Gram kernel is installed, compiled and agrees with scipy.

    The first call pays the JIT (or numba cache load) cost, so it doubles as a
    warm-up for long-running processes. ``GRIDSTATE_NUMBA=0`` still disables
    the path at solve time.
    """
    return _load_gram_kernel() is not None


def _self_check(kernel: GramKernel) -> bool:
    """Bitwise agreement of ``kernel`` with :func:`gram_scipy` on a tiny case.

    ``G[0, 0]`` accumulates ``-(1+2⁻²⁹) + (1+2⁻³⁰)²``: rounding the product
    first gives exactly ``0`` (scipy), a fused multiply-add gives ``2⁻⁶⁰``.
    """
    a = 1.0 + 2.0**-30
    H = csr_matrix(np.array([[1.0, 0.0], [a, 0.5], [0.0, 3.0]]))
    w = np.array([-(1.0 + 2.0**-29), 1.0, 0.75])
    pattern = _GramPattern(H)
    got = np.zeros((2, 2))
    got[pattern.g_row, pattern.g_col] = pattern.assemble(kernel, H, w, None)
    ref = tril(gram_scipy(H, w)).toarray()
    return bool(np.array_equal(got, ref) and ref[0, 0] == 0.0)


def _canonical_csr(H: Any) -> bool:
    """``H`` is a float64 CSR matrix with strictly increasing column indices per row."""
    if not isinstance(H, csr_matrix) or H.dtype != np.float64:
        return False
    if H.nnz == 0:
        return True
    increasing = np.diff(H.indices.astype(np.int64)) > 0
    # A row start may step down; mark the first entry of every non-empty row.
    first = H.indptr[:-1][np.diff(H.indptr) > 0]
    row_start = np.zeros(H.nnz, dtype=bool)
    row_start[first] = True
    return bool(np.all(increasing | row_start[1:]))


class _GramPattern:
    """Fixed sparsity structure of ``Hᵀ·diag(w)·H`` for one Jacobian pattern.

    Holds ``H``'s CSR and CSC index arrays and the sorted CSC pattern of the
    lower triangle of ``HᵀH`` plus the full diagonal (the barrier Hessian may
    land on any diagonal position).
    """

    def __init__(self, H: csr_matrix) -> None:
        n = int(H.shape[1])
        self.shape = (n, n)
        self.h_indptr = H.indptr.copy()
        self.h_indices = H.indices.copy()
        self.h_ptr = H.indptr.astype(np.int64)
        self.h_col = H.indices.astype(np.int64)
        # CSC view of H as a permutation of its CSR data slots.
        slots = csr_matrix(
            (np.arange(H.nnz, dtype=np.int64), H.indices, H.indptr), shape=H.shape
        ).tocsc()
        slots.sort_indices()
        self.hc_ptr = slots.indptr.astype(np.int64)
        self.hc_row = slots.indices.astype(np.int64)
        self.hc_slot = slots.data.astype(np.int64)
        ones = csr_matrix((np.ones(H.nnz), H.indices, H.indptr), shape=H.shape)
        eye = csc_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n))
        S = tril((ones.T @ ones).tocsc() + eye, format="csc")
        S.sort_indices()
        self.g_ptr = S.indptr.astype(np.int64)
        self.g_row = S.indices.astype(np.int64)
        self.g_col = np.repeat(np.arange(n, dtype=np.int64), np.diff(self.g_ptr))
        on_diag = self.g_row == self.g_col
        self.diag_pos = np.empty(n, dtype=np.int64)
        self.diag_pos[self.g_col[on_diag]] = np.flatnonzero(on_diag)

    def matches(self, H: csr_matrix) -> bool:
        """``H`` has exactly the pattern this structure was built for."""
        if H.shape[1] != self.shape[0]:
            return False
        same_ptr = H.indptr is self.h_indptr or np.array_equal(H.indptr, self.h_indptr)
        return same_ptr and (
            H.indices is self.h_indices or np.array_equal(H.indices, self.h_indices)
        )

    def assemble(
        self, kernel: GramKernel, H: csr_matrix, w: np.ndarray, diag: np.ndarray | None
    ) -> np.ndarray:
        """Lower-triangle values of ``Hᵀ·diag(w)·H (+ diag(diag))`` on the pattern."""
        out = np.empty(self.g_row.size)
        kernel(
            self.shape[0],
            self.hc_ptr,
            self.hc_row,
            self.hc_slot,
            self.h_ptr,
            self.h_col,
            np.ascontiguousarray(H.data, dtype=np.float64),
            np.ascontiguousarray(w, dtype=np.float64),
            self.g_ptr,
            self.g_row,
            out,
        )
        if diag is not None:
            d = self.diag_pos
            out[d] = out[d] + diag
        return out


class KKTSolver:
    """Solver of ``G·d = rhs`` that reuses the symbolic analysis.

    One instance lives for one iterative loop (solve_wls / solve_ipm): it keeps
    the analysis of the pattern and refactorizes only the values until the
    pattern grows.

    The ``"scipy"`` backend is spsolve on every system.
    """

    def __init__(self, backend: str = "auto") -> None:
        self.backend = resolve_backend(backend)
        self._kernels = cholesky_kernels() if self.backend == "cholesky" else None
        # Union pattern of the assembled matrices (solve / the scipy product).
        self._analysis: Analysis | None = None
        # Fixed-pattern Gram path; given up for good once H changes its pattern.
        self._gram: _GramPattern | None = None
        self._gram_off = False

    def solve_normal(
        self,
        H: csr_matrix,
        w: np.ndarray,
        rhs: np.ndarray,
        *,
        diag: np.ndarray | None = None,
        HtW: Any = None,
    ) -> np.ndarray:
        """Solve ``(Hᵀ·diag(w)·H + diag(diag))·d = rhs``.

        The matrix is assembled on the fixed pattern of ``H`` when possible
        (see the module docstring). ``HtW`` — the caller's
        ``scale_csr_rows(H, w).T``, reused by the scipy path.
        """
        return self._factor_normal(H, w, diag, HtW, scipy_lu=False)(rhs)

    def factor_normal(
        self,
        H: csr_matrix,
        w: np.ndarray,
        *,
        diag: np.ndarray | None = None,
        HtW: Any = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Factorize ``Hᵀ·diag(w)·H + diag(diag)`` once; return a solve for any rhs.

        For methods that solve several right-hand sides with one matrix
        (predictor and corrector of a primal-dual IPM). The matrix and the
        stability cascade are those of :meth:`solve_normal`; the ``scipy``
        backend keeps a SuperLU factor instead of calling ``spsolve`` per rhs.
        """
        return self._factor_normal(H, w, diag, HtW, scipy_lu=True)

    def solve(self, G: csc_matrix, rhs: np.ndarray) -> np.ndarray:
        """Solve ``G·d = rhs``; G is an SPD csc matrix.

        A factorization that breaks down is repeated on a fresh analysis of
        ``G`` alone when the union pattern is wider than ``G`` (another ordering
        rounds differently), then with a diagonal shift, and only then
        replaced by ``spsolve`` (a truly singular G — loss of observability).
        """
        return self._factor(G, scipy_lu=False)(rhs)

    def _factor_normal(
        self, H: csr_matrix, w: np.ndarray, diag: np.ndarray | None, HtW: Any, *, scipy_lu: bool
    ) -> Callable[[np.ndarray], np.ndarray]:
        gram = self._gram_pattern_for(H)
        kernel = _load_gram_kernel() if gram is not None else None
        if gram is None or kernel is None:
            return self._factor(gram_scipy(H, w, diag, HtW), scipy_lu=scipy_lu)
        assert self._kernels is not None
        values = gram.assemble(kernel, H, w, diag)
        try:
            analysis = analyse(gram.g_ptr, gram.g_row, self._kernels)
        except ArithmeticError:
            return _spsolve_with(gram_scipy(H, w, diag, HtW))
        try:
            return factorize(analysis, values, self._kernels).solve
        except ArithmeticError:
            return _regularized_or_spsolve(
                analysis, values, gram_scipy(H, w, diag, HtW), self._kernels
            )

    def _gram_pattern_for(self, H: Any) -> _GramPattern | None:
        """Fixed Gram structure for ``H`` when the numba path applies."""
        if self.backend != "cholesky" or self._gram_off:
            return None
        if self._gram is None:
            if not _canonical_csr(H) or _load_gram_kernel() is None:
                return None
            self._gram = _GramPattern(H)
        elif not self._gram.matches(H):
            self._gram = None
            self._gram_off = True
        return self._gram

    def _factor(self, G: csc_matrix, *, scipy_lu: bool) -> Callable[[np.ndarray], np.ndarray]:
        """Factorize ``G`` (see :meth:`solve`); return the solve for a rhs."""
        if self._kernels is None:
            if G.shape[0] >= LARGE_SYSTEM:
                _warn_slow_backend()
            return factorized(G.tocsc()) if scipy_lu else _spsolve_with(G)
        G = G.tocsc()
        try:
            analysis, values = self._on_union_pattern(G)
        except ArithmeticError:
            return _spsolve_with(G)
        try:
            return factorize(analysis, values, self._kernels).solve
        except ArithmeticError:
            pass
        ptr, row, own = lower_with_diagonal(G)
        if not analysis.is_for(ptr, row):
            try:
                analysis, values = analyse(ptr, row, self._kernels), own
                self._analysis = analysis  # lives on for the following systems
                return factorize(analysis, values, self._kernels).solve
            except ArithmeticError:
                pass
        return _regularized_or_spsolve(analysis, values, G, self._kernels)

    def _on_union_pattern(self, G: csc_matrix) -> tuple[Analysis, np.ndarray]:
        """Analysis of the union pattern and the values of ``G`` on it."""
        assert self._kernels is not None
        known = self._analysis
        if known is not None:
            values = values_on(known, G, self._kernels)
            if values is not None:
                return known, values
        ptr, row, values = lower_with_diagonal(G)
        n = ptr.size - 1
        if known is not None and known.n == n:
            keys = _entry_keys(ptr, row)
            union = np.union1d(_entry_keys(known.indptr, known.indices), keys)
            wide = np.zeros(union.size)
            wide[np.searchsorted(union, keys)] = values
            ptr = np.searchsorted(union, np.arange(n + 1, dtype=np.int64) * n).astype(np.int64)
            row, values = union % n, wide
        self._analysis = analyse(ptr, row, self._kernels)
        return self._analysis, values


def _entry_keys(ptr: np.ndarray, row: np.ndarray) -> np.ndarray:
    """``column·n + row`` of every entry; ascending for a sorted CSC pattern."""
    n = ptr.size - 1
    keys: np.ndarray = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr)) * n + row
    return keys


def _regularized_or_spsolve(
    analysis: Analysis, values: np.ndarray, G: Any, kernels: CholeskyKernels
) -> Callable[[np.ndarray], np.ndarray]:
    """Solve for a G on which the factorization broke down.

    Factorizes ``G + eps·diag(G)`` for the first ``eps`` of :data:`REG_SHIFTS`
    that goes through, then refines the solution once against ``G`` itself. A
    matrix that is not positive definite with the largest shift either (or has
    a non-positive diagonal) goes to ``spsolve``.
    """
    shifted = factorize_shifted(analysis, values, kernels, REG_SHIFTS)
    if shifted is None:
        logger.warning(
            "kkt cholesky: matrix is not PD even with a diagonal shift — falling back to spsolve"
        )
        return _spsolve_with(G)
    factor, eps = shifted
    logger.debug("kkt cholesky: not PD — solved with a diagonal shift of %g", eps)

    def _solve(rhs: np.ndarray) -> np.ndarray:
        b = np.asarray(rhs, dtype=np.float64).ravel()
        x = factor.solve(b)
        refined: np.ndarray = x + factor.solve(b - np.asarray(G @ x, dtype=np.float64).ravel())
        return refined

    return _solve


def _spsolve_with(G: csc_matrix) -> Callable[[np.ndarray], np.ndarray]:
    """``rhs → spsolve(G, rhs)``."""

    def _solve(rhs: np.ndarray) -> np.ndarray:
        return np.asarray(spsolve(G, rhs), dtype=np.float64).ravel()

    return _solve


__all__ = [
    "NUMBA_ENV",
    "REG_SHIFTS",
    "KKTSolver",
    "cholesky_kernels",
    "gram_scipy",
    "numba_gram_available",
    "resolve_backend",
]

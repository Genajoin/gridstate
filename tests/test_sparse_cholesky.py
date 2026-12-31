"""Own sparse Cholesky factorization: kernels, analysis reuse, failures."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse import random as sparse_random

from gridstate.algebra import sparse_cholesky as sc


def _kernel_sets() -> list:
    compiled = sc.load_kernels()
    return [
        pytest.param(sc.python_kernels(), id="python"),
        pytest.param(
            compiled,
            id="numba",
            marks=pytest.mark.skipif(compiled is None, reason="numba is not installed"),
        ),
    ]


@pytest.fixture(params=_kernel_sets())
def kernels(request: pytest.FixtureRequest) -> sc.CholeskyKernels:
    return request.param


def _spd(n: int, seed: int, density: float) -> csc_matrix:
    A = sparse_random(n, n, density=density, random_state=seed, format="csc")
    return csc_matrix(A @ A.T + csc_matrix(np.diag(np.linspace(0.5, 3.0, n))))


def _grid(side: int) -> csc_matrix:
    """Laplacian of a square grid plus a small diagonal: runs of equal columns at the end."""
    n = side * side
    A = np.zeros((n, n))
    for k in range(n):
        for other in ([k + 1] if (k + 1) % side else []) + ([k + side] if k + side < n else []):
            A[k, other] = A[other, k] = -1.0
    return csc_matrix(A + np.diag(0.1 - A.sum(axis=1)))


CASES = [
    pytest.param(_spd(1, 0, 1.0), id="1x1"),
    pytest.param(csc_matrix(np.diag([1.0, 2.0, 3.0])), id="diagonal"),
    pytest.param(_spd(60, 1, 0.03), id="sparse"),
    pytest.param(_spd(30, 2, 1.0), id="dense"),
    pytest.param(_grid(9), id="grid"),
    pytest.param(
        csc_matrix(np.kron(np.eye(4), np.array([[2.0, -1.0], [-1.0, 2.0]]))), id="islands"
    ),
]


def _factor(A: csc_matrix, kernels: sc.CholeskyKernels) -> sc.Factor:
    ptr, row, val = sc.lower_with_diagonal(A)
    return sc.factorize(sc.analyse(ptr, row, kernels), val, kernels)


@pytest.mark.parametrize("A", CASES)
def test_factor_and_solution(A: csc_matrix, kernels: sc.CholeskyKernels) -> None:
    n = A.shape[0]
    f = _factor(A, kernels)
    a = f.analysis
    L = csc_matrix((f.l_val, a.l_row, a.l_ptr), shape=(n, n))
    assert L.has_sorted_indices and np.array_equal(a.l_row[a.l_ptr[:-1]], np.arange(n))
    perm = np.argsort(a.perm_inv)
    dense = A.toarray()
    np.testing.assert_allclose((L @ L.T).toarray(), dense[np.ix_(perm, perm)], atol=1e-12)
    b = np.random.default_rng(0).standard_normal(n)
    np.testing.assert_allclose(f.solve(b), np.linalg.solve(dense, b), rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("A", CASES)
def test_row_norms(A: csc_matrix, kernels: sc.CholeskyKernels) -> None:
    n = A.shape[0]
    H = csr_matrix(sparse_random(40, n, density=0.3, random_state=3))
    rows = np.arange(0, 40, 3)
    out = np.full(40, np.nan)
    _factor(A, kernels).row_norms(H, rows, out)
    Hd = H.toarray()
    ref = np.einsum("ij,ji->i", Hd, np.linalg.solve(A.toarray(), Hd.T))
    np.testing.assert_allclose(out[rows], ref[rows], rtol=1e-9, atol=1e-14)
    assert np.isnan(np.delete(out, rows)).all()


@pytest.mark.parametrize("bad", [-1.0, 0.0, np.nan, np.inf])
def test_bad_pivot_is_reported(bad: float, kernels: sc.CholeskyKernels) -> None:
    ptr, row, val = sc.lower_with_diagonal(csc_matrix(np.diag([1.0, 2.0, 3.0])))
    val[1] = bad
    with pytest.raises(sc.NotPositiveDefiniteError):
        sc.factorize(sc.analyse(ptr, row, kernels), val, kernels)


def test_shift_rescues_a_semidefinite_matrix(kernels: sc.CholeskyKernels) -> None:
    ptr, row, val = sc.lower_with_diagonal(csc_matrix(np.ones((3, 3))))
    analysis = sc.analyse(ptr, row, kernels)
    with pytest.raises(sc.NotPositiveDefiniteError):
        sc.factorize(analysis, val, kernels)
    shifted = sc.factorize_shifted(analysis, val, kernels, (0.0, 1e-6))
    assert shifted is not None and shifted[1] == 1e-6
    ptr, row, val = sc.lower_with_diagonal(csc_matrix(np.diag([1.0, -1.0])))
    assert sc.factorize_shifted(sc.analyse(ptr, row, kernels), val, kernels, (1e-6,)) is None


def test_analysis_is_reused_for_an_equal_pattern(kernels: sc.CholeskyKernels) -> None:
    A = _grid(5)
    ptr, row, _ = sc.lower_with_diagonal(A)
    first = sc.analyse(ptr, row, kernels)
    assert sc.analyse(ptr.copy(), row.copy(), kernels) is first
    ptr2, row2, _ = sc.lower_with_diagonal(_grid(4))
    assert sc.analyse(ptr2, row2, kernels) is not first
    assert sc.analyse(ptr, row, kernels) is first


def test_lower_triangle_gets_missing_diagonal_and_sorted_rows() -> None:
    A = csc_matrix(np.array([[1.0, 5.0, 0.0], [5.0, 0.0, 2.0], [0.0, 2.0, 3.0]]))
    ptr, row, val = sc.lower_with_diagonal(A)  # no entry at (1, 1)
    assert ptr.tolist() == [0, 2, 4, 5]
    assert row.tolist() == [0, 1, 1, 2, 2]
    assert val.tolist() == [1.0, 5.0, 0.0, 2.0, 3.0]
    unsorted = csc_matrix(
        (np.array([5.0, 1.0, 5.0, 4.0]), np.array([1, 0, 0, 1]), np.array([0, 2, 4])), shape=(2, 2)
    )
    ptr, row, val = sc.lower_with_diagonal(unsorted)
    assert (ptr.tolist(), row.tolist(), val.tolist()) == ([0, 2, 3], [0, 1, 1], [1.0, 5.0, 4.0])
    assert unsorted.data.tolist() == [5.0, 1.0, 5.0, 4.0]  # the input is left alone


def test_values_on_a_wider_pattern(kernels: sc.CholeskyKernels) -> None:
    wide = csc_matrix(np.array([[4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]))
    ptr, row, _ = sc.lower_with_diagonal(wide)
    analysis = sc.analyse(ptr, row, kernels)
    narrow = csc_matrix(np.array([[2.0, 0.0, 7.0], [0.0, 3.0, 0.0], [7.0, 0.0, 5.0]]))
    got = sc.values_on(analysis, narrow, kernels)
    assert got is not None
    assert got.tolist() == [2.0, 0.0, 7.0, 3.0, 0.0, 5.0]
    ptr, row, _ = sc.lower_with_diagonal(narrow)
    # Entries (1, 0) and (2, 1) are outside; (2, 1) has a slot left by column 0.
    assert sc.values_on(sc.analyse(ptr, row, kernels), wide, kernels) is None
    only_21 = csc_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 9.0], [0.0, 9.0, 1.0]]))
    assert sc.values_on(sc.analyse(ptr, row, kernels), only_21, kernels) is None
    assert sc.values_on(analysis, csc_matrix((2, 2)), kernels) is None


def test_size_mismatch_is_rejected(kernels: sc.CholeskyKernels) -> None:
    f = _factor(_grid(3), kernels)
    with pytest.raises(ValueError, match="right-hand side"):
        f.solve(np.ones(4))
    with pytest.raises(ValueError, match="columns"):
        f.row_norms(csr_matrix((2, 4)), np.arange(2), np.empty(2))
    with pytest.raises(ValueError, match="values"):
        sc.factorize(f.analysis, np.ones(2), kernels)

"""KKTSolver: reuse of the symbolic analysis + scipy fallback.

The cholesky backend tests are skipped without numba (optional dependency
``gridstate[numba]``); the scipy path and the resolve logic are always checked.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse import eye as _eye
from scipy.sparse import random as sparse_random
from scipy.sparse.linalg import spsolve

from gridstate.algorithms import kkt_solver as ks
from gridstate.algorithms.kkt_solver import KKTSolver, resolve_backend


HAS_CHOLESKY = ks.cholesky_kernels() is not None

needs_cholesky = pytest.mark.skipif(not HAS_CHOLESKY, reason="numba is not installed")


def _spd(n: int, seed: int, density: float = 0.1) -> csc_matrix:
    """Random SPD matrix: AᵀA + n·I."""
    rng = np.random.default_rng(seed)
    A = sparse_random(n, n, density=density, random_state=rng, format="csc")
    eye = csc_matrix((np.full(n, float(n)), (np.arange(n), np.arange(n))), shape=(n, n))
    return (A.T @ A + eye).tocsc()


class TestResolveBackend:
    def test_scipy_always(self) -> None:
        assert resolve_backend("scipy") == "scipy"

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown kkt_solver"):
            resolve_backend("pardiso")

    def test_auto_resolves(self) -> None:
        assert resolve_backend("auto") == ("cholesky" if HAS_CHOLESKY else "scipy")

    @pytest.mark.parametrize("name", ["cholesky", "cholmod"])
    def test_explicit_cholesky_without_numba_raises(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ks, "load_kernels", lambda: None)
        with pytest.raises(ImportError, match="numba"):
            resolve_backend(name)
        assert resolve_backend("auto") == "scipy"

    def test_numba_switch_selects_scipy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ks.NUMBA_ENV, "0")
        assert resolve_backend("auto") == "scipy"

    @needs_cholesky
    def test_former_name_is_accepted(self) -> None:
        assert resolve_backend("cholesky") == "cholesky"


class TestScipyBackend:
    def test_matches_spsolve(self) -> None:
        G = _spd(30, seed=1)
        rhs = np.arange(30, dtype=np.float64)
        solver = KKTSolver("scipy")
        np.testing.assert_array_equal(solver.solve(G, rhs), spsolve(G, rhs))


@needs_cholesky
class TestCholeskyBackend:
    def test_sequence_same_pattern(self) -> None:
        """Values change, the pattern is fixed - symbolic analysis runs once."""
        G = _spd(40, seed=2)
        solver = KKTSolver("cholesky")
        rng = np.random.default_rng(3)
        for _ in range(5):
            Gi = G.copy()
            Gi.data = Gi.data * rng.uniform(0.5, 2.0)
            Gi = (Gi + Gi.T).tocsc()  # symmetry after random scaling
            Gi = (
                Gi + csc_matrix((np.full(40, 80.0), (np.arange(40), np.arange(40))), (40, 40))
            ).tocsc()
            rhs = rng.normal(size=40)
            np.testing.assert_allclose(
                solver.solve(Gi, rhs), spsolve(Gi, rhs), rtol=1e-8, atol=1e-12
            )

    def test_pattern_growth_and_shrink(self) -> None:
        """Pattern jitter (±entries) - superset projection, solutions are correct."""
        n = 25
        base = _spd(n, seed=4)
        extra = csc_matrix(([0.3, 0.3], ([0, n - 1], [n - 1, 0])), shape=(n, n))
        seq = [base, (base + extra).tocsc(), base, (base + 2 * extra).tocsc()]
        solver = KKTSolver("cholesky")
        for Gi in seq:
            rhs = np.ones(n)
            np.testing.assert_allclose(
                solver.solve(Gi, rhs), spsolve(Gi, rhs), rtol=1e-8, atol=1e-12
            )

    def test_non_pd_falls_back_to_spsolve(self) -> None:
        """Symmetric non-PD matrix: single spsolve fallback."""
        G = csc_matrix(np.diag([1.0, -1.0, 2.0]))
        rhs = np.array([1.0, 2.0, 4.0])
        solver = KKTSolver("cholesky")
        np.testing.assert_allclose(solver.solve(G, rhs), [1.0, -2.0, 2.0])

    def test_semidefinite_by_rounding_solved_with_shift(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gram with weights 1 and 1e19: LLᵀ breaks down, a diagonal shift does not.

        The solve stays on the Cholesky path (no spsolve) and is accurate after refinement.
        """
        H = (sparse_random(80, 40, density=0.1, random_state=1) + _eye(80, 40)).tocsr()
        w = np.ones(80)
        w[:5] = 1e19
        G = (H.T @ (H.multiply(w[:, None]))).tocsc()
        x0 = np.random.default_rng(0).standard_normal(40)
        rhs = G @ x0
        monkeypatch.setattr(ks, "_spsolve_with", lambda _G: pytest.fail("spsolve fallback"))
        x = KKTSolver("cholesky").solve(G, rhs)
        assert np.linalg.norm(G @ x - rhs) <= 1e-12 * np.linalg.norm(rhs)

    def test_wider_pattern_gives_the_same_solution(self) -> None:
        """Holes of the union pattern hold zeros and do not distort the solution."""
        n = 25
        base = _spd(n, seed=5)
        extra = csc_matrix(([0.3, 0.3], ([0, n - 1], [n - 1, 0])), shape=(n, n))
        solver = KKTSolver("cholesky")
        rhs = np.ones(n)
        solver.solve((base + extra).tocsc(), rhs)
        wide = solver._analysis
        np.testing.assert_allclose(
            solver.solve(base, rhs), spsolve(base, rhs), rtol=1e-8, atol=1e-12
        )
        assert solver._analysis is wide  # not analysed again

    def test_failure_on_the_union_pattern_retries_the_own_pattern(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        n = 25
        base = _spd(n, seed=6)
        extra = csc_matrix(([0.3, 0.3], ([0, n - 1], [n - 1, 0])), shape=(n, n))
        solver = KKTSolver("cholesky")
        rhs = np.ones(n)
        solver.solve((base + extra).tocsc(), rhs)
        wide = solver._analysis
        real = ks.factorize

        def failing(analysis, values, kernels):
            if analysis is wide:
                raise ArithmeticError("breakdown")
            return real(analysis, values, kernels)

        monkeypatch.setattr(ks, "factorize", failing)
        np.testing.assert_allclose(solver.solve(base, rhs), spsolve(base, rhs), rtol=1e-8)
        assert solver._analysis is not wide

    def test_failed_ordering_falls_back_to_spsolve(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def failing(*_args):
            raise ArithmeticError("no ordering")

        monkeypatch.setattr(ks, "analyse", failing)
        G = _spd(20, seed=7)
        rhs = np.ones(20)
        np.testing.assert_array_equal(KKTSolver("cholesky").solve(G, rhs), spsolve(G, rhs))


@needs_cholesky
class TestSolverIntegration:
    def test_run_same_result_both_backends(self) -> None:
        """run() with kkt_solver='cholesky' ≈ 'scipy' (wls and ipm)."""
        import sys
        from pathlib import Path

        from gridstate.pipeline import PipelineConfig, run

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_pipeline_idempotent import _make_model_with_reactor

        for algorithm in ("wls", "ipm"):
            results = {}
            for backend in ("scipy", "cholesky"):
                # Shunt reactor muted: a model with a 605 MVAr reactor conflicts with
                # zero Qinj measurements and does not reach success on IPM (as in
                # test_bad_data_repass).
                model = _make_model_with_reactor(susceptance_uS=0.0)
                res = run(model, config=PipelineConfig(algorithm=algorithm, kkt_solver=backend))
                assert res.success, (algorithm, backend)
                results[backend] = res
            np.testing.assert_allclose(
                results["cholesky"].v_pu, results["scipy"].v_pu, rtol=1e-6, atol=1e-9
            )
            np.testing.assert_allclose(
                results["cholesky"].delta_rad, results["scipy"].delta_rad, rtol=1e-6, atol=1e-8
            )


def test_pipeline_config_accepts_the_former_backend_name() -> None:
    from gridstate.pipeline import PipelineConfig

    assert PipelineConfig(kkt_solver="cholmod").kkt_solver == "cholesky"
    with pytest.raises(ValueError, match="kkt_solver"):
        PipelineConfig(kkt_solver="cvxopt")

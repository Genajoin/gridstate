"""``max_iterations``: the limit given by the caller holds for every solver."""

from __future__ import annotations

from typing import Any

import pytest

import gridstate.api as api
from gridstate.algorithms.kkt_solver import resolve_backend
from gridstate.algorithms.status import SolveStatus
from gridstate.api import DEFAULT_MAX_ITERATIONS, estimate
from gridstate.pipeline import PipelineConfig
from gridstate.pipeline.passes import _estimate_kwargs
from tests._golden import load_ieee_input
from tests.test_boxed_balance import _build_net_with_transit


BACKENDS = ["scipy"] + (["cholesky"] if resolve_backend("auto") == "cholesky" else [])


def _solve(**kwargs: Any):
    m = _build_net_with_transit()
    return estimate(m, include_quality_summary=False, **kwargs)


@pytest.mark.parametrize("limit", [1, 2])
def test_ipm_pd_stops_at_the_given_limit(limit: int) -> None:
    assert _solve(algorithm="ipm_pd").iterations > limit
    res = _solve(algorithm="ipm_pd", max_iterations=limit)
    assert res.iterations == limit
    assert not res.success
    assert res.solve_status is SolveStatus.MAX_ITER
    # A stop at the caller's limit is not redone by the primal IPM.
    assert res.message.startswith("iteration limit")


def test_ipm_pd_limit_above_the_need_changes_nothing() -> None:
    free = _solve(algorithm="ipm_pd")
    capped = _solve(algorithm="ipm_pd", max_iterations=free.iterations + 1)
    assert capped.success and capped.iterations == free.iterations
    assert capped.v_pu.tolist() == free.v_pu.tolist()


@pytest.mark.parametrize("given, expected", [(None, 300), (40, 40), (400, 400)])
def test_ipm_pd_receives_the_limit(monkeypatch, given: int | None, expected: int) -> None:
    seen: list[int] = []
    real = api.solve_ipm_pd

    def spy(*args: Any, **kwargs: Any):
        seen.append(kwargs["max_iter"])
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "solve_ipm_pd", spy)
    _solve(algorithm="ipm_pd", max_iterations=given)
    assert seen == [expected]
    assert DEFAULT_MAX_ITERATIONS["ipm_pd"] == 300


def test_default_limit_still_falls_back_to_the_primal_ipm(monkeypatch) -> None:
    monkeypatch.setitem(api.DEFAULT_MAX_ITERATIONS, "ipm_pd", 1)
    res = _solve(algorithm="ipm_pd")
    assert res.success
    assert "fallback to ipm" in res.message


@pytest.mark.parametrize(
    "algorithm, given, expected",
    [("wls", None, 80), ("ipm", None, 80), ("ipm_pd", None, None), ("wls", 7, 7), ("ipm_pd", 7, 7)],
)
def test_pipeline_limit(algorithm: str, given: int | None, expected: int | None) -> None:
    cfg = PipelineConfig(algorithm=algorithm, max_iterations=given)
    assert _estimate_kwargs(cfg, init="flat")["max_iterations"] == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_wls_message_names_the_count_and_the_limit(backend: str) -> None:
    # An observable case: a singular gain matrix would stop the solve at iteration 0.
    model = load_ieee_input("case14").model
    res = estimate(
        model,
        algorithm="wls",
        max_iterations=1,
        kkt_solver=backend,
        include_quality_summary=False,
    )
    assert not res.success
    assert res.solve_status is SolveStatus.MAX_ITER
    assert res.message.startswith("Did not converge in 1 iterations (max_iterations=1)")

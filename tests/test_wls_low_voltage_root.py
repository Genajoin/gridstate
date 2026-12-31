"""WLS leaves the low-voltage root of the estimation problem (#114)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from gridstate import api
from gridstate.api import estimate
from gridstate.constants import NodeType
from gridstate.state import InitialPoint, lifted_voltages, tap_consistent_voltages
from gridstate.units import model_to_pu
from gridstate.working import Working
from gridstate.z_vector import (
    KIND_POWER_INJECTION_P,
    KIND_POWER_INJECTION_Q,
    KIND_VOLTAGE,
    OBJ_NODE,
)
from tests.test_boxed_balance import _build_line, _build_net_with_transit


def _net_with_dead_end(v_kv: float = 108.0, v_variance: float | None = None) -> Working:
    """The 4-node network plus a chain 4-5-6 without load: zero P and Q at 5 and 6.

    ``V = 0`` satisfies those zeros as well as the normal voltage does.
    """
    m = _build_net_with_transit()
    # Zero injection of the transit node 2: without it its angle is unobservable.
    zeros = [(2, KIND_POWER_INJECTION_P), (2, KIND_POWER_INJECTION_Q)]
    for k, (nid, kind) in enumerate(zeros):
        m.measurements.add(
            {
                "id": 90 + k,
                "object_type": OBJ_NODE,
                "object_id": nid,
                "measurement_type": kind,
                "value": 0.0,
                "variance": 1e-2,
                "status": True,
            }
        )
    mid = 100
    for nid, prev in ((5, 4), (6, 5)):
        m.nodes.add(
            {
                "id": nid,
                "voltage_nominal": 110.0,
                "voltage_magnitude": 108.0,
                "status": True,
                "node_type": int(NodeType.PQ),
            }
        )
        _build_line(m, 100 * nid, prev, nid)
        rows = [(KIND_POWER_INJECTION_P, 0.0, 1e-2), (KIND_POWER_INJECTION_Q, 0.0, 1e-2)]
        if v_variance is not None:
            rows.append((KIND_VOLTAGE, v_kv, v_variance))
        for kind, value, variance in rows:
            mid += 1
            m.measurements.add(
                {
                    "id": mid,
                    "object_type": OBJ_NODE,
                    "object_id": nid,
                    "measurement_type": kind,
                    "value": value,
                    "variance": variance,
                    "status": True,
                }
            )
    return m


def _start(v_dead_end: float) -> InitialPoint:
    v = np.array([1.0, 0.99, 0.98, 0.97, v_dead_end, v_dead_end]) * 110.0
    return InitialPoint(np.arange(1, 7), v, np.array([0.0, -0.02, -0.03, -0.04, -0.04, -0.04]))


def _solve(m: Working, v0: float, **kwargs):
    return estimate(m, algorithm="wls", include_quality_summary=False, x0=_start(v0), **kwargs)


# Without a V measurement, with a weak one and with one the low root contradicts.
@pytest.mark.parametrize("v_variance", [None, 25.0, 1.0])
@pytest.mark.parametrize("v0", [0.4, 0.3, 0.2, 0.1])
def test_low_root_is_left(v0: float, v_variance: float | None) -> None:
    normal = _solve(_net_with_dead_end(v_variance=v_variance), 1.0)
    assert normal.success and normal.message == ""
    # The first solve does end on the low root: this is what the check reports.
    stuck = _solve(_net_with_dead_end(v_variance=v_variance), v0, implausible_v_ratio=0.0)
    assert stuck.v_pu.min() < 0.3

    res = _solve(_net_with_dead_end(v_variance=v_variance), v0)
    assert res.success
    assert "left the low-voltage root at 2 node(s) [5, 6]" in res.message
    np.testing.assert_allclose(res.v_pu, normal.v_pu, atol=1e-6)
    np.testing.assert_allclose(res.delta_rad, normal.delta_rad, atol=1e-6)
    assert res.iterations > stuck.iterations  # all solves are counted


def test_normal_solution_is_not_solved_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = api.solve_wls
    monkeypatch.setattr(api, "solve_wls", lambda **kw: calls.append(1) or real(**kw))
    assert _solve(_net_with_dead_end(), 1.0).success
    assert len(calls) == 1


def test_a_low_voltage_the_data_support_is_still_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The bus is dead and measured so: the estimate is reported, not replaced."""
    m = _net_with_dead_end(v_kv=2.0, v_variance=1e-4)
    with caplog.at_level(logging.INFO, logger="gridstate.api"):
        res = _solve(m, 0.02)
    assert not res.success
    assert "implausible solution" in res.message and "left the low" not in res.message
    assert res.v_pu.min() < 0.3


def test_worse_fitting_plausible_solution_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    objectives = iter([10.0, 20.0, 20.0])
    real = api._wls_objective
    monkeypatch.setattr(
        api, "_wls_objective", lambda *a, **k: next(objectives, None) or real(*a, **k)
    )
    res = _solve(_net_with_dead_end(), 0.2)
    assert not res.success and "implausible solution" in res.message


def test_lifted_voltages_follow_the_neighbours() -> None:
    pu = model_to_pu(_net_with_dead_end())
    v = np.array([1.0, 0.99, 0.98, 0.95, 0.02, np.nan])
    delta = np.array([0.0, -0.1, -0.2, -0.3, 2.0, np.nan])
    v_new, delta_new = lifted_voltages(v, delta, pu, 0.7)
    np.testing.assert_allclose(v_new, [1.0, 0.99, 0.98, 0.95, 0.95, 0.95])
    np.testing.assert_allclose(delta_new, [0.0, -0.1, -0.2, -0.3, -0.3, -0.3])
    assert np.isnan(v[5])  # the input is left alone


def test_lifted_voltages_without_a_plausible_node() -> None:
    pu = model_to_pu(_net_with_dead_end())
    v_new, delta_new = lifted_voltages(np.full(6, 0.1), np.full(6, 0.5), pu, 0.7)
    np.testing.assert_allclose(v_new, tap_consistent_voltages(pu))
    np.testing.assert_allclose(delta_new, 0.5)

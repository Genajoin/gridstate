"""WLS does not take a step shortened by damping for convergence.

IEEE case39 with exact measurements, tight zero injections and reference voltage, and
the tap-consistent start: the undamped step increases J, and the damped one that
replaces it is short. The solve used to stop there, far from the minimum, with
``success=True``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import diags

from gridstate.algebra.base import BaseAlgebra
from gridstate.algorithms.status import SolveStatus
from gridstate.algorithms.wls import solve_wls
from gridstate.algorithms.wls_box import voltage_boxes
from gridstate.contract.serialize import load_se_input_npz
from gridstate.state import StateLayout, flat_start, tap_consistent_voltages, unpack
from gridstate.units import model_to_pu
from gridstate.ybus import build_ybus
from gridstate.z_vector import (
    KIND_POWER_INJECTION_P,
    KIND_POWER_INJECTION_Q,
    KIND_VOLTAGE,
    build_z_and_r,
)


_IEEE = Path(__file__).parent / "test_data" / "ieee"
# Variances, p.u.²: flows of 6 MW accuracy, a tight reference voltage and tight zeros.
_VAR_FLOW = 3.6e-3
_VAR_INJECTION = 1e-2
_VAR_TIGHT = 1e-6


@pytest.fixture(scope="module")
def problem() -> dict[str, Any]:
    model = load_se_input_npz(_IEEE / "case39.npz").model
    truth = np.load(_IEEE / "case39_truth.npz")
    pu = model_to_pu(model)
    layout = StateLayout.from_slack(pu.n_bus, pu.slack_idx)
    ybus, yf, yt = build_ybus(pu)
    _, r_matrix, idx = build_z_and_r(model, model.measurements, pu)

    row = {int(n): k for k, n in enumerate(truth["node_id"])}
    order = [row[int(n)] for n in pu.bus_ids]
    v = truth["vm_pu_true"][order]
    delta = np.radians(truth["va_degree_true"][order])
    delta = delta - delta[pu.slack_idx]
    z = BaseAlgebra(ybus, yf, yt, idx, layout, pu).evaluate_h(v, delta)

    injection = np.isin(idx.kind, (KIND_POWER_INJECTION_P, KIND_POWER_INJECTION_Q))
    voltage = idx.kind == KIND_VOLTAGE
    variance = np.where(voltage, r_matrix.diagonal(), _VAR_FLOW)
    variance[injection] = _VAR_INJECTION
    variance[injection & (np.abs(z) < 1e-5)] = _VAR_TIGHT
    variance[voltage & (idx.object_pos == pu.slack_idx)] = _VAR_TIGHT
    start = flat_start(layout)
    start[layout.offset_v : layout.offset_v + layout.n_bus] = tap_consistent_voltages(pu)
    args = (start, z, diags(variance).tocsr(), ybus, yf, yt, idx, layout, pu)
    return {"args": args, "layout": layout, "v": v, "delta": delta}


@pytest.mark.parametrize("tolerance", [1e-3, 1e-6])
@pytest.mark.parametrize("boxes", [False, True])
def test_exact_measurements_give_the_exact_state(
    problem: dict[str, Any], tolerance: float, boxes: bool
) -> None:
    """With boxes the solution is inside all of them: none may stay pinned."""
    v, n = problem["v"], problem["v"].size
    box = voltage_boxes(np.full(n, 0.9), np.maximum(1.05, v + 0.01)) if boxes else None
    res = solve_wls(
        *problem["args"],
        tolerance=tolerance,
        max_iterations=80,
        node_box=box,
        box_round_tolerance=100.0 * tolerance,
    )
    delta_est, v_est = unpack(res.x, problem["layout"])
    assert res.success
    assert res.solve_status is SolveStatus.KKT
    np.testing.assert_allclose(v_est, v, atol=1e-5)
    np.testing.assert_allclose(delta_est, problem["delta"], atol=1e-5)
    if boxes:
        assert res.box_stats is not None and res.box_stats["active"] == 0

"""Public API of the SE module.

A single entry point — ``estimate()``. Dispatch on ``algorithm`` routes the call
to the corresponding implementation in ``gridstate/algorithms/``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from gridstate.algebra.base import BaseAlgebra
from gridstate.algebra.estimators import build_branch_pq_huber_mask
from gridstate.algebra.normalized_residuals import (
    SELINV_REFINE_BELOW,
    check_rn_options,
    compute_normalized_residuals,
)
from gridstate.algorithms.ipm import IPMResult, solve_ipm
from gridstate.algorithms.ipm_pd import solve_ipm_pd
from gridstate.algorithms.kkt_solver import KKTSolver
from gridstate.algorithms.status import (
    SUCCESS_POLICIES,
    SolveStatus,
    SuccessPolicy,
    success_from_status,
)
from gridstate.algorithms.wls import WLSResult, solve_wls
from gridstate.algorithms.wls_box import BoxWarmStart, node_injection_boxes, voltage_boxes
from gridstate.ipm_hints import has_dominant_limiter, ipm_convergence_hints
from gridstate.post_processing import (
    apply_load_characteristic,
    reconcile_node_balance,
    split_free_injection,
    write_measurement_estimates,
    write_node_estimates,
    write_node_estimates_from_inj,
    write_part_estimates,
)
from gridstate.preprocessing.ipm_setup import build_ipm_setup
from gridstate.quality_summary import (
    NEAR_CRITICAL_THRESHOLD,
    compute_chi2,
    near_critical_measurements,
    observability_warnings_from_H,
    residual_scope_mask,
    top_worst_imbalance,
    top_worst_residuals,
)
from gridstate.result import MeasurementNormalizedResiduals, SEResult, extract_output_tables
from gridstate.solution_hints import low_voltage_hints, low_voltage_nodes, residual_hints
from gridstate.state import (
    InitialPoint,
    StateLayout,
    flat_start,
    flat_start_with_box,
    lifted_voltages,
    pack,
    tap_consistent_voltages,
    unpack,
    unpack_full,
)
from gridstate.supernodes import (
    SolvedRows,
    Supernodes,
    add_merged_branch_shunts,
    build_supernodes,
    merged_branch_ids,
    reduce_rows,
    reduce_state,
    solved_base_rows,
    start_network,
    without_branch_measurements,
    write_merged_results,
)
from gridstate.units import (
    BASE_MVA,
    model_to_pu,
    network_pu_from_tables,
    write_results_to_model,
)
from gridstate.utils import floored_sigma2, id_to_pos_map
from gridstate.ybus import build_ybus
from gridstate.z_vector import (
    KIND_BOX_PRIOR_PGEN,
    KIND_BOX_PRIOR_PNAG,
    KIND_BOX_PRIOR_QGEN,
    KIND_BOX_PRIOR_QNAG,
    KIND_VOLTAGE,
    OBJ_NODE,
    MeasurementIndex,
    build_z_and_r,
    measurement_bounds_pu,
)


if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from gridstate.units import NetworkPU
    from gridstate.working import Working, _ArrayCollection


logger = logging.getLogger(__name__)


Algorithm = Literal["wls", "ipm", "ipm_pd"]
#: Iteration limit of a solve by algorithm when ``max_iterations`` is ``None``.
#: ``ipm_pd``: weakly determined units need up to ~260 iterations with separate
#: injection parts, with or without equality rows.
DEFAULT_MAX_ITERATIONS: dict[str, int] = {"wls": 50, "ipm": 50, "ipm_pd": 300}


def iteration_limit(algorithm: str, max_iterations: int | None) -> int:
    """``max_iterations`` of a solve, ``None`` resolved by :data:`DEFAULT_MAX_ITERATIONS`."""
    return DEFAULT_MAX_ITERATIONS[algorithm] if max_iterations is None else int(max_iterations)


InitMode = Literal["flat", "results", "slack"]

# Nodes below this V/Vnom are lifted for the second solve of WLS that leaves the
# low-voltage root: the neighbours of a collapsed node are dragged down as well.
LIFT_BELOW_V_RATIO = 0.7
ZeroInjectionMode = Literal["aux_bus", "no_inj_bus", "zero_pwr_bus"]


def estimate(
    model: Working,
    measurements: _ArrayCollection | None = None,
    algorithm: Algorithm = "wls",
    init: InitMode = "flat",
    tolerance: float = 1e-6,
    max_iterations: int | None = None,
    zero_injection: ZeroInjectionMode | None = None,
    huber_c: float = 1.5,
    huber_use_mad: bool = False,
    reconcile_balance: bool = True,
    reconcile_respect_bounds: bool = False,
    kkt_solver: str = "auto",
    include_quality_summary: bool = True,
    quality_summary_top_n: int = 10,
    quality_summary_scope: str = "real",
    x0: InitialPoint | None = None,
    quality_summary_rn_method: str = "selected_inversion",
    quality_summary_rn_refine_below: float = SELINV_REFINE_BELOW,
    quality_summary_near_critical: float = NEAR_CRITICAL_THRESHOLD,
    success_policy: SuccessPolicy = "legacy",
    implausible_v_ratio: float = 0.3,
    merge_breakers_z_ohm_per_kv: float | None = None,
    wls_node_box: bool = False,
    wls_node_box_variance_mw: float = 1e-2,
    wls_node_box_warm_start: BoxWarmStart | None = None,
    **ipm_kwargs: Any,
) -> SEResult:
    """Run state estimation for a model and telemetry.

    ``model`` is updated in place: ``voltage_magnitude`` (kV) / ``voltage_angle`` (rad) are
    written into the ``NodeCollection``; ``power_from_p/q`` / ``power_to_p/q`` (MW/MVAr) and
    ``current_from/to`` (A) into the
    ``BranchCollection``.

    Args:
        model: working network model — the carrier of the contract input tables.
        measurements: measurement collection. If ``None``,
            ``model.measurements``.
        algorithm: SE algorithm: ``"wls"`` (Gauss-Newton), ``"ipm"``
            (primal log-barrier with box load/generation variables) or
            ``"ipm_pd"`` (the same problem by the primal-dual Mehrotra
            predictor-corrector, :mod:`gridstate.algorithms.ipm_pd`).
        init: initial guess strategy:
            - ``"flat"`` — δ=0 for all nodes, V consistent with the
              transformer ratios (:func:`gridstate.state.tap_consistent_voltages`;
              1 p.u. without off-nominal ratios);
            - ``"results"`` — take the current ``voltage_magnitude``/``voltage_angle``
              from ``model``;
            - ``"slack"`` — V=V_slack for all nodes, δ=0.
        x0: explicit initial point (:class:`gridstate.state.InitialPoint`,
            V in kV / δ in rad keyed by node id). The nodes it covers start
            from it (V converted with their ``voltage_nominal``; a
            non-positive V starts at 1.0 p.u.), the others from ``init``.
            Unlike seeding ``voltage_magnitude``/``voltage_angle`` into the
            node table, ``x0`` changes only the solver's starting point: the
            measurements and pseudo-measurements are untouched. Box variables
            of the IPM start from the node table as usual. ``None`` (default):
            the start is defined by ``init`` alone.
        tolerance: stopping criterion on ``max|ΔE|``.
        max_iterations: iteration limit of one solve. ``None`` (default) — the
            default of the solver (:data:`DEFAULT_MAX_ITERATIONS`). ``"ipm_pd"``:
            the whole solve; when a limit given here runs out, the solve stops
            with ``solve_status="max_iter"`` and is not redone by the primal
            IPM. ``"ipm"``: Newton iterations per barrier value. ``"wls"``:
            Gauss-Newton iterations up to the first convergence; with
            ``wls_node_box`` every change of the active boxes adds up to twice
            the limit, seven times the limit in total.
        zero_injection: how to handle nodes without injection (not yet
            used — a placeholder for future use).
        reconcile_balance: close the nodal imbalance of the estimates with a final
            post-pass (``gen_est − load_est ≡ p/q_inj_calc``, see
            :func:`gridstate.post_processing.reconcile_node_balance`).
            Default ``True`` — the SE output is consistent as a state (PF input,
            promotion). V/δ and convergence are not affected.
        reconcile_respect_bounds: clip the drain of the reconcile remainder to the
            physical node bounds (``load/gen_*_min/max``; transit → 0).
            Default ``False`` — the former behaviour (unconditional drain).
            See ``reconcile_node_balance(respect_bounds=...)``.
        kkt_solver: solver of the Newton systems (``"auto"`` | ``"cholmod"`` |
            ``"scipy"``, see ``gridstate.algorithms.kkt_solver``). ``auto``
            uses CHOLMOD when cvxopt is installed (×8-11 on large
            models), otherwise scipy spsolve (the former behaviour, bit for bit).
        huber_c: SHGM-IRLS tuning constant; 0 disables robust reweighting
            (see ``gridstate.algebra.estimators``).
        huber_use_mad: normalize SHGM residuals by the MAD scale.
        include_quality_summary: compute chi2/worst_* diagnostics on the
            final solution. Disable in loops/tests where the summary is not
            needed — on large models it costs about as much as a solve.
        quality_summary_top_n: row count of worst_residuals/worst_imbalance.
        quality_summary_scope: ``"real"`` (default) — worst_residuals ranks
            only real (telemetry) measurements; pseudo-priors otherwise crowd
            out telemetry (large models: 8/10 of the top are our own priors
            with r_N in the hundreds) and the masked block-solve is ~2.5×
            cheaper. ``"all"`` — legacy semantics (every z-vector row).
        quality_summary_rn_method: method of ``diag(H G⁻¹ Hᵀ)`` for the
            normalized residuals: ``"selected_inversion"`` (default; Takahashi
            recurrence on the sparse Cholesky factor, the rows with a small
            ``Ω_ii / σ²_i`` recomputed by solves; needs numba, otherwise
            ``"solve"`` is used) or ``"solve"`` (per-row triangular solves);
            see :mod:`gridstate.algebra.normalized_residuals`.
        quality_summary_rn_refine_below: ``"selected_inversion"`` only —
            measurements whose ``Ω_ii / σ²_i`` from the selected inverse is
            below this value are recomputed by per-row solves; those at the
            critical cut-off always are. ``0`` — only those.
        quality_summary_near_critical: ``Ω_ii / σ²_i`` threshold of
            ``near_critical_measurements``; those measurements are left out
            of ``worst_residuals``. ``0`` reports none and ranks every
            finite ``r_N``.
        success_policy: how ``SEResult.success`` is derived. ``"legacy"``
            (default) — the solver's own flag (WLS: step below the tolerance,
            also when the trust region collapsed; IPM: the barrier schedule
            ran through). ``"status"`` — from ``SEResult.solve_status`` via
            :func:`gridstate.algorithms.status.success_from_status`
            (``kkt`` or ``mu_schedule_done`` only). ``solve_status`` and
            ``objective_wls`` are reported under both policies.
        implausible_v_ratio: a solved state with ``V/Vnom`` below it at any
            node is not a usable estimate whatever the solver reports (e.g. the
            low-voltage root at a node whose V is barely observable):
            ``success`` becomes ``False``, the message names the nodes and a
            WARNING lists hints (:mod:`gridstate.solution_hints`). WLS first
            tries to leave such a root: it solves again (at most twice) with the
            low nodes started at the voltage of their neighbours and keeps
            that solution when it is plausible and fits the data no worse.
            ``0`` disables the check and the extra solves. A WLS solve that does not converge logs its
            largest normalized residuals.
        merge_breakers_z_ohm_per_kv: ``ipm`` / ``ipm_pd`` only. Nodes joined
            by active branches with ``|r + jx| ≤ value · Vnom`` Ohm (``Vnom``
            of the ``from`` node) are merged into supernodes with one V and δ
            (:mod:`gridstate.supernodes`; a merged transformer keeps its ratio
            and phase shift between its ends): the merged branches leave the
            network, their flow measurements are not used, the member nodes
            keep their other measurements and box variables. The flows of the
            merged branches are recovered from the member balances. ``None``
            (default): no merging.
        wls_node_box: ``wls`` only. Keep every node injection within the box
            of its generation and load limits (a transit node at zero) and
            every node voltage within the box of the ipm_pd voltage guard
            (:class:`VoltageGuard` defaults), :mod:`gridstate.algorithms.wls_box`:
            an active set of bound rows
            joins once the unconstrained solve has converged, tightening in
            three stages. ``False`` (default): no boxes.
        wls_node_box_variance_mw: variance of the bound rows in the last
            stage, MW² (Mvar² for Q); the earlier stages are ×1e4 and ×1e2.
            The rounds of the active set converge at 100 × ``tolerance``,
            the solve at ``tolerance``.
        wls_node_box_warm_start: active set of the boxes from a previous
            solve of the same network (``SEResult.wls_box_warm_start``): the
            warm re-solves of the pipeline start from it.
        **ipm_kwargs: IPM-mode knobs, ignored for WLS. ``trust_region_scope``
            (``"state"`` default | ``"all"``) selects the coordinates the IPM
            trust region is measured on (see ``_run_ipm``); everything else is
            forwarded to ``build_ipm_setup`` (``balance_weight_factor``,
            prior sigmas — the A/B-calibration knobs).

    Returns:
        ``SEResult`` with the fields ``success``, ``iterations``, ``objective_value``
        and a reference to the updated ``model``.

    Raises:
        NotImplementedError: for unsupported ``algorithm`` or
            ``zero_injection``.
        ValueError: unknown ``quality_summary_rn_method`` or an invalid
            ``quality_summary_rn_refine_below``.
    """
    if include_quality_summary:
        check_rn_options(quality_summary_rn_method, quality_summary_rn_refine_below)
    if algorithm not in ("wls", "ipm", "ipm_pd"):
        raise NotImplementedError(
            f"Algorithm {algorithm!r} is not implemented yet; available: 'wls', 'ipm' and 'ipm_pd'."
        )
    if zero_injection is not None:
        raise NotImplementedError(f"zero_injection={zero_injection!r} is not implemented yet.")
    if success_policy not in SUCCESS_POLICIES:
        raise ValueError(
            f"success_policy must be one of {SUCCESS_POLICIES}, got {success_policy!r}"
        )

    if merge_breakers_z_ohm_per_kv is not None and algorithm == "wls":
        raise ValueError("merge_breakers_z_ohm_per_kv requires algorithm='ipm' or 'ipm_pd'")

    if measurements is None:
        measurements = model.measurements

    # 1. Conversion to p.u. (without the merged branches)
    network_pu, solve_measurements, supernodes = _solve_network(
        model, measurements, merge_breakers_z_ohm_per_kv
    )
    layout = StateLayout.from_slack(network_pu.n_bus, network_pu.slack_idx)

    # 2. Y-bus, Yf, Yt
    ybus, yf, yt = build_ybus(network_pu)

    # 3. Measurement vector
    z, r_matrix, meas_index = build_z_and_r(model, solve_measurements, network_pu)

    # 4. Initial guess E (the flat start sees the merged branches)
    e_init = _build_initial_state(
        model,
        network_pu,
        layout,
        init,
        x0=x0,
        start_net=start_network(network_pu, supernodes) if supernodes is not None else None,
    )

    # Newton-system solver: one per estimate — reuse of the symbolic
    # factorization between iterations (the structure of G is unchanged).
    kkt = KKTSolver(kkt_solver)

    role_estimates: dict[int, float] = {}
    merge_out: dict[str, Any] = {}
    box_warm_start: BoxWarmStart | None = None
    if algorithm in ("ipm", "ipm_pd"):
        # IPM mode: extend layout/state/measurements with box variables and
        # nodal balance equations. ipm_kwargs are passed on to build_ipm_setup
        # (prior_sigma2_*, balance_weight_factor, ...) for A/B
        # calibration runs.
        ipm_res = _run_ipm(
            model,
            network_pu,
            ybus,
            yf,
            yt,
            z,
            r_matrix,
            meas_index,
            layout,
            e_init,
            tolerance=tolerance,
            max_iterations=max_iterations,
            huber_c=huber_c,
            huber_use_mad=huber_use_mad,
            kkt=kkt,
            solver=algorithm,
            measurements=solve_measurements,
            role_estimates=role_estimates,
            supernodes=supernodes,
            merge_out=merge_out,
            **ipm_kwargs,
        )
        # _run_ipm has already written *_estimated into model.nodes; the layout
        # changed inside, so for unpack we use the V/δ prefix of the state vector.
        e_final = ipm_res.x
        success = ipm_res.success
        iterations = ipm_res.iterations_outer
        objective = ipm_res.objective_data
        algo_message = ipm_res.message
        convergence_status = ipm_res.status
        solve_status = ipm_res.solve_status
        delta, v_pu = unpack(e_final[: 2 * network_pu.n_bus - 1], layout)
    else:
        # 5. WLS
        node_box = None
        if wls_node_box:
            # Injection boxes plus the V box of the ipm_pd voltage guard.
            node_box = node_injection_boxes(
                model.nodes.to_numpy(), network_pu, base_mva=network_pu.base_mva
            ).concat(voltage_boxes(*_voltage_box_pu(model, network_pu, VoltageGuard())))
        box_s2 = float(wls_node_box_variance_mw) / network_pu.base_mva**2

        def _solve(start: np.ndarray) -> WLSResult:
            return solve_wls(
                e_init=start,
                z=z,
                r_matrix=r_matrix,
                ybus=ybus,
                yf=yf,
                yt=yt,
                meas_index=meas_index,
                layout=layout,
                network_pu=network_pu,
                tolerance=tolerance,
                max_iterations=iteration_limit("wls", max_iterations),
                huber_c=huber_c,
                huber_use_mad=huber_use_mad,
                kkt_solver=kkt,
                node_box=node_box,
                box_sigma2_schedule=(box_s2 * 1e4, box_s2 * 1e2, box_s2),
                box_tol=0.01 / network_pu.base_mva,
                box_round_tolerance=100.0 * tolerance,
                box_warm_start=wls_node_box_warm_start,
            )

        wls_res, algo_message = _leave_low_voltage_root(
            _solve(e_init),
            _solve,
            e_init=e_init,
            layout=layout,
            network_pu=network_pu,
            implausible_v_ratio=implausible_v_ratio,
            data_objective=lambda v, d: _wls_objective(
                z, r_matrix, ybus, yf, yt, meas_index, layout, network_pu, v, d
            ),
        )
        box_warm_start = wls_res.box_warm_start
        e_final = wls_res.x
        success = wls_res.success
        iterations = wls_res.iterations
        objective = wls_res.objective

        # 6. Unpack the state and write it back into the model
        delta, v_pu = unpack(e_final, layout)
        if wls_res.box_stats is not None:
            bs = wls_res.box_stats
            box_message = (
                f"node boxes: {bs['rows']} rows, stage {bs['stage']}, {bs['active']} active "
                f"({bs['activated']} pinned, {bs['released']} released)"
            )
            algo_message = f"{algo_message}; {box_message}" if algo_message else box_message
        convergence_status = "converged" if success else "not_converged"
        solve_status = wls_res.solve_status
    # Solver-independent objective: the plain WLS objective of the base
    # measurement vector at the final V/δ (no Huber weights, no ½, no IPM
    # balance/prior rows), comparable between the solvers.
    objective_wls = _wls_objective(
        z,
        r_matrix,
        ybus,
        yf,
        yt,
        meas_index,
        layout,
        network_pu,
        v_pu,
        delta,
        supernodes=supernodes,
        residuals=merge_out.get("residuals"),
    )
    if success_policy == "status":
        success = success_from_status(solve_status)
    message = (
        algo_message
        if algo_message
        else (
            ""
            if success
            else f"Did not converge in {iterations} iterations "
            f"(max_iterations={iteration_limit(algorithm, max_iterations)})"
        )
    )
    if success_policy == "status" and not success:
        message = f"solve status {solve_status.value}: {message}"
    low_v = low_voltage_nodes(v_pu, implausible_v_ratio)
    if low_v.size:
        ids = network_pu.bus_ids[low_v][:5].tolist()
        more = ", ..." if low_v.size > 5 else ""
        note = (
            f"implausible solution: V/Vnom < {implausible_v_ratio:g} at "
            f"{low_v.size} node(s) {ids}{more}"
        )
        success = False
        message = f"{note}; {message}" if message else note
        hints = low_voltage_hints(
            low_v, v_pu=v_pu, network_pu=network_pu, meas_index=meas_index, z=z
        )
        logger.warning("%s %s:\n%s", algorithm, note, "\n".join(hints))
    elif not success and algorithm == "wls" and z.shape[0]:
        algebra = BaseAlgebra(ybus, yf, yt, meas_index, layout, network_pu)
        hints = residual_hints(
            z - algebra.evaluate_h(v_pu, delta),
            np.sqrt(floored_sigma2(r_matrix.diagonal())),
            meas_index=meas_index,
            network_pu=network_pu,
        )
        if hints:
            logger.warning("wls did not converge (%s):\n%s", message, "\n".join(hints))
    write_results_to_model(model, v_pu, delta, network_pu, yf=yf, yt=yt, ybus=ybus)
    if supernodes is not None:
        write_merged_results(
            model,
            network_pu,
            supernodes,
            merge_out["outflow_p"],
            merge_out["outflow_q"],
            v_pu,
        )
        # A member injection row measures the box variables of its node.
        role_estimates.update(merge_out["estimates"])
        role_estimates.update(dict.fromkeys(merge_out["dropped_ids"].tolist(), float("nan")))
    # 7. Post-processing of measurements: estimated_si/value/residual.
    write_measurement_estimates(
        model=model,
        measurements=measurements,
        v_pu=v_pu,
        delta_rad=delta,
        network_pu=network_pu,
        ybus=ybus,
        yf=yf,
        yt=yt,
        meas_index=meas_index,
        z=z,
    )
    if role_estimates:
        # The part rows measure box variables, not the net injection.
        write_part_estimates(measurements, role_estimates)
    # 8. In WLS mode spread p_inj_calc over load_*_estimated /
    # generation_*_estimated. For IPM this is already done via box-vars in
    # _run_ipm (write_node_estimates), no need to repeat.
    if algorithm == "wls":
        write_node_estimates_from_inj(model)
        # If the model contains load characteristics (``load_characteristics``) and a node refers to
        # one, override load_*_estimated with the P(V)/Q(V) polynomial.
        apply_load_characteristic(model)

    # 9. Finalization of the spreading: close the residual nodal imbalance
    # (soft IPM / clips and the load-characteristic override of the WLS spreading) so that the SE output is
    # a consistent state: gen_est − load_est ≡ p/q_inj_calc. Last —
    # after all edits of *_estimated, before extract_output_tables.
    if reconcile_balance:
        reconcile_stats = reconcile_node_balance(model, respect_bounds=reconcile_respect_bounds)
        logger.debug("reconcile_node_balance: %s", reconcile_stats)

    result = SEResult(
        model=model,
        success=success,
        iterations=iterations,
        objective_value=objective,
        algorithm=algorithm,
        v_pu=v_pu,
        delta_rad=delta,
        convergence_status=convergence_status,
        # For IPM the solver diagnostics are passed through (μ_final, |grad|∞ and
        # the stop reason) — previously they were lost in _run_ipm, and the UI saw
        # only a bare "did not converge".
        message=message,
        solve_status=solve_status,
        objective_wls=objective_wls,
        # Output container: all results keyed by id (nodes/branches/measurements),
        # extracted from the model after writing. The canonical Output contract.
        outputs=extract_output_tables(model),
        solved_rows=merge_out.get("solved"),
        wls_box_warm_start=box_warm_start,
    )

    if include_quality_summary:
        _populate_quality_summary(
            result,
            model=model,
            measurements=measurements,
            network_pu=network_pu,
            ybus=ybus,
            yf=yf,
            yt=yt,
            z=z,
            r_matrix=r_matrix,
            meas_index=meas_index,
            layout=layout,
            v_pu=v_pu,
            delta_rad=delta,
            top_n=quality_summary_top_n,
            scope=quality_summary_scope,
            rn_method=quality_summary_rn_method,
            rn_refine_below=quality_summary_rn_refine_below,
            near_critical=quality_summary_near_critical,
            solved=result.solved_rows,
        )

    return result


def _solve_network(
    model: Working,
    measurements: _ArrayCollection,
    merge_z_ohm_per_kv: float | None,
) -> tuple[NetworkPU, _ArrayCollection, Supernodes | None]:
    """p.u. network, the measurements it is solved with and its supernodes.

    Without merging (``None``, or no branch to merge): ``model_to_pu`` and the
    measurements as they are. Otherwise the merged branches leave the network
    (their shunts go to their ends) and their flow measurements are switched
    off in a copy of the measurements.
    """
    if merge_z_ohm_per_kv is None:
        return model_to_pu(model), measurements, None
    nodes = model.nodes.to_numpy()
    branches = model.branches.to_numpy()
    ids = merged_branch_ids(nodes, branches, merge_z_ohm_per_kv)
    if ids.size == 0:
        return network_pu_from_tables(nodes, branches), measurements, None
    kept = branches.copy()
    kept["status"][np.isin(kept["id"], ids)] = False
    network_pu = add_merged_branch_shunts(network_pu_from_tables(nodes, kept), branches, ids)
    supernodes = build_supernodes(network_pu, branches, ids)
    return network_pu, without_branch_measurements(measurements, ids), supernodes


def _leave_low_voltage_root(
    first: WLSResult,
    solve: Callable[[np.ndarray], WLSResult],
    *,
    e_init: np.ndarray,
    layout: StateLayout,
    network_pu: NetworkPU,
    implausible_v_ratio: float,
    data_objective: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[WLSResult, str]:
    """Solve again when the first WLS solve ended on the low-voltage root.

    The power-flow equations of a node have a normal and a low-voltage root,
    and Gauss-Newton stays on the one its start is close to. The next solves
    start with the low nodes, and those dragged down with them (below
    :data:`LIFT_BELOW_V_RATIO`), lifted to the voltage of their neighbours:
    first in the initial guess, when it had such nodes itself (a warm start from
    a collapsed state), then in the first solution. The first of them that
    converged to a plausible state whose data objective is not worse replaces
    the solution. Where the measurements do support a low voltage, the first
    solution stays and is reported as implausible.

    Returns:
        The solution to use and a note for the message (``""`` — the first one).
    """
    delta, v = unpack(first.x, layout)
    low = low_voltage_nodes(v, implausible_v_ratio)
    if not low.size:
        return first, ""
    below = max(implausible_v_ratio, LIFT_BELOW_V_RATIO)
    was = data_objective(v, delta)
    iterations = first.iterations
    for e in (e_init, first.x):
        delta_e, v_e = unpack(e, layout)
        if e is e_init and np.all(v_e >= below):
            continue  # nothing to lift: it would repeat the first solve
        v_start, delta_start = lifted_voltages(v_e, delta_e, network_pu, below)
        again = solve(pack(delta_start, v_start, layout))
        iterations += again.iterations
        delta_2, v_2 = unpack(again.x, layout)
        if (
            not again.success
            or not np.all(np.isfinite(v_2))
            or low_voltage_nodes(v_2, implausible_v_ratio).size
        ):
            continue
        now = data_objective(v_2, delta_2)
        # A non-finite objective of the first solution loses to any finite one.
        if np.isfinite(was) and not now <= was * (1.0 + 1e-3) + 1e-6:
            logger.info(
                "wls: a plausible solution fits the data worse than the low-voltage one "
                "(objective %.6g against %.6g) and is not used",
                now,
                was,
            )
            continue
        note = (
            f"left the low-voltage root at {low.size} node(s) "
            f"{network_pu.bus_ids[low][:5].tolist()} by another solve"
        )
        logger.info("wls: %s (objective %.6g → %.6g)", note, was, now)
        return replace(again, iterations=iterations), note
    return first, ""


def _wls_objective(
    z: np.ndarray,
    r_matrix: csr_matrix,
    ybus: csr_matrix,
    yf: csr_matrix,
    yt: csr_matrix,
    meas_index: MeasurementIndex,
    layout: StateLayout,
    network_pu: NetworkPU,
    v_pu: np.ndarray,
    delta_rad: np.ndarray,
    *,
    supernodes: Supernodes | None = None,
    residuals: dict[int, float] | None = None,
) -> float:
    """``Σ (z − h(V, δ))² / σ²`` over the measurement vector (σ² floored as in the solvers).

    With ``supernodes`` the member injection rows take their residual from
    ``residuals`` (by measurement id, measured on the box variables); those
    dropped are left out.
    """
    if z.shape[0] == 0:
        return float("nan")
    algebra = BaseAlgebra(ybus, yf, yt, meas_index, layout, network_pu)
    r = z - algebra.evaluate_h(v_pu, delta_rad)
    terms = r * r / floored_sigma2(r_matrix.diagonal())
    if supernodes is not None:
        keep = solved_base_rows(meas_index, supernodes)
        sigma2 = floored_sigma2(r_matrix.diagonal())
        row_of = id_to_pos_map(meas_index.meas_id)
        for mid, value in (residuals or {}).items():
            k = row_of[int(mid)]
            keep[k] = True
            terms[k] = value * value / sigma2[k]
        terms = terms[keep]
    return float(np.sum(terms))


def _populate_quality_summary(
    result: SEResult,
    *,
    model: Working,
    measurements: _ArrayCollection,
    network_pu: NetworkPU,
    ybus: csr_matrix | None,
    yf: csr_matrix | None,
    yt: csr_matrix | None,
    z: np.ndarray,
    r_matrix: csr_matrix | None,
    meas_index: MeasurementIndex,
    layout: StateLayout,
    v_pu: np.ndarray,
    delta_rad: np.ndarray,
    top_n: int,
    scope: str = "real",
    rn_method: str = "selected_inversion",
    rn_refine_below: float = SELINV_REFINE_BELOW,
    near_critical: float = NEAR_CRITICAL_THRESHOLD,
    solved: SolvedRows | None = None,
) -> None:
    """Fill ``result.chi2 / worst_residuals / worst_imbalance /
    observability_warnings / near_critical_measurements /
    normalized_residuals`` after
    ``write_results_to_model``.

    All errors in the summary are swallowed into the logs: report quality is not an indicator of
    SE success, and a failure here must not break ``estimate()``.

    ``solved`` (a supernode or injection-role solve, see
    :class:`gridstate.supernodes.SolvedRows`):
    the summary is computed on the rows and the state the solver ran on
    (balance and prior rows count as pseudo-measurements); the network
    arguments and ``z`` / ``r_matrix`` / ``meas_index`` / ``layout`` are then
    not used.
    """
    try:
        if solved is not None:
            network_pu = solved.network_pu
            r_vec, H, z = solved.residual, solved.jacobian, solved.z
            meas_index, layout = solved.meas_index, solved.layout
            sigma2 = floored_sigma2(solved.sigma2)
            sn = solved.supernodes
            obs_network = (
                network_pu
                if sn is None
                else replace(network_pu, n_bus=sn.n_group, bus_ids=network_pu.bus_ids[sn.rep])
            )
        if z.shape[0] == 0:
            # No measurements — leave the default empty.
            result.worst_imbalance = top_worst_imbalance(model, n=top_n)
            return

        if solved is None:
            if ybus is None or yf is None or yt is None or r_matrix is None:
                raise ValueError("the quality summary needs the network matrices and R")
            algebra = BaseAlgebra(ybus, yf, yt, meas_index, layout, network_pu)
            h_pu = algebra.evaluate_h(v_pu, delta_rad)
            r_vec = z - h_pu
            H = algebra.evaluate_jacobian(v_pu, delta_rad)
            sigma2 = floored_sigma2(r_matrix.diagonal())
            obs_network = network_pu

        # Marking pseudo-priors in z order: meas_id → is_pseudo from the collection.
        is_pseudo_z: np.ndarray | None = None
        meas_arr = measurements.to_numpy()
        if meas_arr.size and "is_pseudo" in (meas_arr.dtype.names or ()):
            pseudo_by_id = dict(
                zip(meas_arr["id"].tolist(), meas_arr["is_pseudo"].tolist(), strict=True)
            )
            is_pseudo_z = np.array(
                [bool(pseudo_by_id.get(int(mid), False)) for mid in meas_index.meas_id],
                dtype=bool,
            )
        if solved is not None:
            # The balance and prior rows of the solve (negative ids) are not data.
            own = np.asarray(meas_index.meas_id) < 0
            is_pseudo_z = own if is_pseudo_z is None else is_pseudo_z | own

        # A solved H may leave out dependent box columns (see _run_ipm).
        n_state = int(H.shape[1]) if solved is not None else int(layout.size)
        result.chi2 = compute_chi2(r_vec, sigma2, n_state=n_state)
        rows_mask = residual_scope_mask(scope, is_pseudo_z)
        if rows_mask is None or rows_mask.any():
            normalized = compute_normalized_residuals(
                r_vec,
                H,
                sigma2,
                rows_mask=rows_mask,
                method=rn_method,
                refine_below=rn_refine_below,
            )
            result.worst_residuals = top_worst_residuals(
                r_vec,
                sigma2,
                H,
                meas_index,
                z,
                n=top_n,
                network_pu=network_pu,
                is_pseudo=is_pseudo_z,
                scope=scope,
                normalized=normalized,
                near_critical=near_critical,
            )
            result.near_critical_measurements = near_critical_measurements(
                normalized,
                meas_index,
                threshold=near_critical,
                is_pseudo=is_pseudo_z,
                network_pu=network_pu,
            )
            result.normalized_residuals = MeasurementNormalizedResiduals(
                measurement_id=np.asarray(meas_index.meas_id, dtype=np.int64).copy(),
                normalized_residual=np.asarray(normalized.rn, dtype=np.float64).copy(),
                omega_ratio=np.asarray(normalized.omega_ratio, dtype=np.float64).copy(),
            )
        result.worst_imbalance = top_worst_imbalance(model, n=top_n)
        result.observability_warnings = observability_warnings_from_H(
            H,
            obs_network,
            n_bus=int(obs_network.n_bus),
            non_slack_idx=layout.non_slack_idx,
        )
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("quality_summary failed: %s", exc)


def populate_quality_summary(
    result: SEResult,
    *,
    top_n: int = 10,
    scope: str = "real",
    rn_method: str = "selected_inversion",
    rn_refine_below: float = SELINV_REFINE_BELOW,
    near_critical: float = NEAR_CRITICAL_THRESHOLD,
) -> None:
    """Compute the quality summary post hoc — from the final ``result.model``.

    Does the same as ``estimate(..., include_quality_summary=True)``, but on a
    ready result: rebuilds the p.u. network/Y-bus/z-vector from the current
    state of ``result.model`` and fills ``result.chi2 / worst_residuals /
    worst_imbalance / observability_warnings``. Needed by the pipeline: intermediate
    solves (anti-overshoot, bad-data re-pass) run without a summary, while the summary
    is computed once — on the final solution. The measurements and V/δ
    of the model must correspond to the final solve (in the pipeline they do:
    the revert branches roll back both measurements and V/δ).

    ``top_n`` / ``scope`` / ``rn_method`` / ``rn_refine_below`` /
    ``near_critical`` have the meaning of the ``quality_summary_*`` arguments
    of :func:`estimate`. A supernode solve and an IPM solve with injection
    part rows keep the rows they ran on (``result.solved_rows``); the summary
    is computed on them.

    Raises:
        ValueError: unknown ``rn_method`` or an invalid ``rn_refine_below``.
    """
    check_rn_options(rn_method, rn_refine_below)
    model = result.model
    measurements = model.measurements
    if result.solved_rows is not None:
        _populate_quality_summary(
            result,
            model=model,
            measurements=measurements,
            network_pu=result.solved_rows.network_pu,
            ybus=None,
            yf=None,
            yt=None,
            z=result.solved_rows.z,
            r_matrix=None,
            meas_index=result.solved_rows.meas_index,
            layout=result.solved_rows.layout,
            v_pu=result.v_pu,
            delta_rad=result.delta_rad,
            top_n=top_n,
            scope=scope,
            rn_method=rn_method,
            rn_refine_below=rn_refine_below,
            near_critical=near_critical,
            solved=result.solved_rows,
        )
        return
    network_pu = model_to_pu(model)
    layout = StateLayout.from_slack(network_pu.n_bus, network_pu.slack_idx)
    ybus, yf, yt = build_ybus(network_pu)
    z, r_matrix, meas_index = build_z_and_r(model, measurements, network_pu)
    _populate_quality_summary(
        result,
        model=model,
        measurements=measurements,
        network_pu=network_pu,
        ybus=ybus,
        yf=yf,
        yt=yt,
        z=z,
        r_matrix=r_matrix,
        meas_index=meas_index,
        layout=layout,
        v_pu=result.v_pu,
        delta_rad=result.delta_rad,
        top_n=top_n,
        scope=scope,
        rn_method=rn_method,
        rn_refine_below=rn_refine_below,
        near_critical=near_critical,
    )


def _build_initial_state(
    model: Working,
    network_pu: NetworkPU,
    layout: StateLayout,
    init: InitMode,
    x0: InitialPoint | None = None,
    start_net: NetworkPU | None = None,
) -> np.ndarray:
    """Build ``e_init`` according to the chosen strategy, then overlay ``x0``.

    ``start_net``: the network the flat-start voltages are propagated over
    (default ``network_pu``).
    """
    e_init = _initial_state_from_mode(model, network_pu, layout, init, start_net=start_net)
    if x0 is None:
        return e_init
    delta, v_pu = unpack(e_init, layout)
    _overlay_initial_point(model, network_pu, x0, v_pu=v_pu, delta=delta)
    return pack(delta, v_pu, layout)


def _overlay_initial_point(
    model: Working,
    network_pu: NetworkPU,
    x0: InitialPoint,
    *,
    v_pu: np.ndarray,
    delta: np.ndarray,
) -> None:
    """Write the V/δ of ``x0`` into ``v_pu``/``delta`` (bus order) in place.

    Same conversion as ``init="results"`` reading the node table: a node
    covered by ``x0`` starts exactly where it would if its table V/δ had been
    replaced by the ``x0`` values.
    """
    point = x0.as_dict()
    nodes_arr = model.nodes.to_numpy()
    id_to_pos = id_to_pos_map(network_pu.bus_ids)
    for row in nodes_arr[nodes_arr["status"]]:
        got = point.get(int(row["id"]))
        if got is None:
            continue
        pos = id_to_pos[int(row["id"])]
        vm, va = got
        vn = float(row["voltage_nominal"])
        v_pu[pos] = vm / vn if vm > 0 and vn > 0 else 1.0
        delta[pos] = va


def _initial_state_from_mode(
    model: Working,
    network_pu: NetworkPU,
    layout: StateLayout,
    init: InitMode,
    *,
    start_net: NetworkPU | None = None,
) -> np.ndarray:
    """``e_init`` of the ``init`` strategy alone."""
    if init == "flat":
        e = flat_start(layout)
        e[layout.offset_v : layout.offset_v + layout.n_bus] = tap_consistent_voltages(
            start_net if start_net is not None else network_pu
        )
        return e

    if init == "results":
        nodes_arr = model.nodes.to_numpy()
        active = nodes_arr[nodes_arr["status"]]
        # Renumber to the order of network_pu.bus_ids.
        id_to_pos = id_to_pos_map(network_pu.bus_ids)
        v_pu = np.ones(network_pu.n_bus, dtype=np.float64)
        delta = np.zeros(network_pu.n_bus, dtype=np.float64)
        for row in active:
            pos = id_to_pos[int(row["id"])]
            vm = float(row["voltage_magnitude"])
            vn = float(row["voltage_nominal"])
            if vm > 0 and vn > 0:
                v_pu[pos] = vm / vn
            delta[pos] = float(row["voltage_angle"])
        return pack(delta, v_pu, layout)

    if init == "slack":
        # V_slack is taken from the model (or 1.0 p.u. if not set).
        slack_pos = layout.slack_idx
        slack_id = int(network_pu.bus_ids[slack_pos])
        slack_node = model.nodes.get_by_id(slack_id)
        vm = float(slack_node.voltage_magnitude) if slack_node is not None else 0.0
        vn = float(network_pu.bus_vn_kv[slack_pos])
        v_init = vm / vn if vm > 0 and vn > 0 else 1.0
        v = np.full(network_pu.n_bus, v_init, dtype=np.float64)
        delta = np.zeros(network_pu.n_bus, dtype=np.float64)
        return pack(delta, v, layout)

    raise ValueError(f"Unknown init mode init={init!r}")


@dataclass(frozen=True)
class VoltageGuard:
    """Settings of the ipm_pd voltage guard (``voltage_guard=True``).

    Node V box in p.u. of the nominal voltage:

    * lower side: ``voltage_min`` when set and at least ``lo_min``, else
      ``lo_fallback``;
    * upper side: ``voltage_max`` when set and at most ``hi_max``, else
      ``hi_fallback``;
    * a node with neither limit set: ``unset_lo`` … ``unset_hi``.

    Box of a supernode of several nodes (``group``, see
    :func:`_voltage_guard_kwargs`): the intersection of the boxes of its
    members (``supernode_box_from="all"``) or of its members with a voltage
    measurement, pseudo-measurements included (``"measured"``; all members
    when none is measured). ``supernode_unmeasured_box`` (``(lo, hi)`` p.u.,
    ``None`` — off) replaces the box of a supernode without a voltage
    measurement; the member limits are then not used.

    Step limits of one iteration: ``|αp·ΔV| ≤ v_step_rel·V``,
    ``|αp·Δδ| ≤ angle_step_rad`` and ``|αp·(Δδ_i − Δδ_j)| ≤
    branch_angle_step_rad`` over a branch (``0`` switches a limit off).
    """

    lo_min: float = 0.5
    lo_fallback: float = 0.55
    hi_max: float = 2.0
    hi_fallback: float = 1.8
    unset_lo: float = 0.55
    unset_hi: float = 1.8
    supernode_box_from: str = "all"
    supernode_unmeasured_box: tuple[float, float] | None = None
    v_step_rel: float = 0.2
    angle_step_rad: float = 0.6
    branch_angle_step_rad: float = 0.35


def _voltage_measured(meas_index: MeasurementIndex, n_bus: int) -> np.ndarray:
    """Bool per bus: the bus has a voltage row in ``z``."""
    out = np.zeros(n_bus, dtype=bool)
    rows = (meas_index.kind == KIND_VOLTAGE) & (meas_index.object_kind == OBJ_NODE)
    out[meas_index.object_pos[rows]] = True
    return out


def _voltage_box_pu(
    model: Working, network_pu: NetworkPU, g: VoltageGuard
) -> tuple[np.ndarray, np.ndarray]:
    """Node V box in p.u. per bus (``network_pu`` order), as :class:`VoltageGuard` says."""
    nodes = model.nodes.to_numpy()
    id_to_pos = id_to_pos_map(network_pu.bus_ids)
    n = network_pu.n_bus
    umin = np.zeros(n)
    umax = np.zeros(n)
    for row in nodes[nodes["status"]]:
        pos = id_to_pos.get(int(row["id"]))
        if pos is not None:
            umin[pos] = float(row["voltage_min"])
            umax[pos] = float(row["voltage_max"])
    vn = np.asarray(network_pu.bus_vn_kv, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_pu = np.where(vn > 0, umin / vn, 0.0)
        hi_pu = np.where(vn > 0, umax / vn, 0.0)
    lo = np.where((umin > 0) & (lo_pu >= g.lo_min), lo_pu, g.lo_fallback)
    hi = np.where((umax > 0) & (hi_pu <= g.hi_max), hi_pu, g.hi_fallback)
    unset = (umin <= 0) & (umax <= 0)
    lo[unset], hi[unset] = g.unset_lo, g.unset_hi
    bad = lo >= hi
    lo[bad], hi[bad] = g.lo_fallback, g.hi_fallback
    return lo, hi


def _voltage_guard_kwargs(
    model: Working,
    network_pu: NetworkPU,
    layout: StateLayout,
    guard: VoltageGuard | None = None,
    *,
    group: np.ndarray | None = None,
    v_scale: np.ndarray | None = None,
    v_measured: np.ndarray | None = None,
) -> dict[str, Any]:
    """``solve_ipm_pd`` kwargs of the voltage guard: V boxes and step limits.

    The box of a node comes from its ``voltage_min`` / ``voltage_max`` (kV); a
    limit that is unset (0) or implausible falls back as :class:`VoltageGuard`
    says. It keeps the iteration out of the collapsed region (V → 0, where the
    node angle is undetermined); the step limits keep one Newton step from
    crossing into it.

    ``group`` (bus → supernode, ``layout`` is then the supernode layout) and
    ``v_scale`` (``V_bus = v_scale · V_rep``): the box of a supernode is the
    intersection of its members' boxes (the fallback box when it is empty);
    the branch angle limit applies to the branches between supernodes.
    ``v_measured`` (bool per bus: the bus has a voltage row) selects the
    members by :attr:`VoltageGuard.supernode_box_from` and finds the
    supernodes without a voltage measurement.
    """
    g = guard if guard is not None else VoltageGuard()
    lo, hi = _voltage_box_pu(model, network_pu, g)
    n = network_pu.n_bus
    from_idx, to_idx = network_pu.from_idx, network_pu.to_idx
    if group is not None:
        # A member's box in the p.u. of its representative: V_member = scale · V_rep.
        scale = v_scale if v_scale is not None else np.ones(n)
        n = layout.n_bus
        measured = v_measured if v_measured is not None else np.zeros(group.shape[0], bool)
        size = np.bincount(group, minlength=n)
        has_v = np.bincount(group, weights=measured, minlength=n) > 0
        member = np.ones(group.shape[0], dtype=bool)
        if g.supernode_box_from == "measured":
            # Only the measured members of a measured supernode give its box.
            member = measured | ~has_v[group]
        elif g.supernode_box_from != "all":
            raise ValueError(
                f"supernode_box_from={g.supernode_box_from!r} is not one of all/measured"
            )
        lo_g, hi_g = np.full(n, -np.inf), np.full(n, np.inf)
        np.maximum.at(lo_g, group[member], (lo / scale)[member])
        np.minimum.at(hi_g, group[member], (hi / scale)[member])
        bad = lo_g >= hi_g
        lo_g[bad], hi_g[bad] = g.lo_fallback, g.hi_fallback
        if g.supernode_unmeasured_box is not None:
            free = (size > 1) & ~has_v
            lo_g[free], hi_g[free] = g.supernode_unmeasured_box
        lo, hi = lo_g, hi_g
        between = group[from_idx] != group[to_idx]
        from_idx, to_idx = group[from_idx[between]], group[to_idx[between]]
    v_idx = np.arange(layout.offset_v, layout.offset_v + n, dtype=np.int64)
    delta_of = np.full(n, -1, dtype=np.int64)
    delta_of[layout.non_slack_idx] = layout.offset_delta + np.arange(n - 1)
    return {
        "state_box_idx": v_idx,
        "state_box_lo": lo,
        "state_box_hi": hi,
        "step_rel_idx": v_idx,
        "step_rel_max": g.v_step_rel,
        "step_abs_idx": delta_of[layout.non_slack_idx],
        "step_abs_max": g.angle_step_rad,
        "step_diff_pairs": (delta_of[from_idx], delta_of[to_idx]),
        "step_diff_max": g.branch_angle_step_rad,
    }


def _free_injection_pairs(
    meas_index: MeasurementIndex,
    gen_pos: np.ndarray,
    load_pos: np.ndarray,
    prior_kinds: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes with a generation and a load box variable that only the balance ties.

    Neither variable has a row of its own (a prior or a measured part,
    ``prior_kinds`` — the generation and load kinds of one axis), so the
    objective depends on their difference only. Returns the indices into
    ``gen_pos`` / ``load_pos`` of these nodes, pairwise.
    """
    own = meas_index.object_kind == OBJ_NODE
    anchored = np.unique(meas_index.object_pos[own & np.isin(meas_index.kind, prior_kinds)])
    load_of = {int(p): j for j, p in enumerate(load_pos.tolist())}
    pairs = [
        (i, load_of[int(p)])
        for i, p in enumerate(gen_pos.tolist())
        if int(p) in load_of and int(p) not in anchored
    ]
    if not pairs:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    gi, ni = zip(*pairs, strict=True)
    return np.asarray(gi, dtype=np.int64), np.asarray(ni, dtype=np.int64)


def _run_ipm(
    model: Working,
    network_pu: NetworkPU,
    ybus: csr_matrix,
    yf: csr_matrix,
    yt: csr_matrix,
    z: np.ndarray,
    r_matrix: csr_matrix,
    meas_index: MeasurementIndex,
    layout_base: StateLayout,
    e_init_base: np.ndarray,
    *,
    tolerance: float,
    max_iterations: int | None,
    huber_c: float = 0.0,
    huber_use_mad: bool = False,
    huber_skip_transformers: bool = True,
    huber_leverage_b_threshold_pu: float = 2.0,
    huber_w_floor: float = 0.05,
    kkt: KKTSolver | None = None,
    trust_region_scope: str = "state",
    solver: str = "ipm",
    measurements: _ArrayCollection | None = None,
    measurement_bounds: bool = False,
    injection_roles: bool = False,
    role_estimates: dict[int, float] | None = None,
    hint_iterations: int = 100,
    huber_threshold: str = "fixed",
    injection_split: str = "solver",
    voltage_guard: bool = True,
    voltage_guard_settings: VoltageGuard | None = None,
    supernodes: Supernodes | None = None,
    merge_out: dict[str, Any] | None = None,
    **ipm_kwargs: Any,
) -> IPMResult:
    """IPM mode: extends the state vector with box-vars and solves the primal log-barrier WLS.

    Returns the whole :class:`IPMResult` (``x`` of length ``layout_ipm.size``
    including the box sections, the two-level ``status``, the μ/grad diagnostics).
    Writes the box-var values from the result into ``model.nodes`` via
    ``write_node_estimates``.

    ``trust_region_scope`` — the coordinates whose Newton step is bounded by
    the trust region (``tr_radius=0.5``): ``"state"`` (default) — V and δ only;
    ``"all"`` — the whole state vector, box variables included. In both cases
    the step keeps its direction (one scaling factor for the whole step); with
    ``"state"`` the factor comes from V/δ, so a generation/load box variable
    that has to move tens of p.u. no longer shrinks the V/δ step. The box
    variables stay protected by the fraction-to-boundary rule (``"ipm"``; with
    ``"ipm_pd"`` the box variables are never in the trust region). Note that the
    Huber reweighting starts after ``huber_warmup_iters`` inner iterations, so
    a solve that converges in fewer steps may finish before it engages.

    ``solver`` — ``"ipm"`` (:func:`solve_ipm`) or ``"ipm_pd"``
    (:func:`solve_ipm_pd`). ``measurement_bounds`` (``"ipm_pd"`` only) bounds
    the estimated value of every measurement with ``min_value`` /
    ``max_value`` set (see :func:`gridstate.z_vector.measurement_bounds_pu`).
    A hard balance (``balance_mode="hard"``, forwarded to ``build_ipm_setup``)
    makes the balance rows equality constraints of either solver. An ``"ipm_pd"``
    solve that does not reach its KKT test is redone by :func:`solve_ipm` from
    the same start (without the measurement boxes); the message says so.

    ``injection_roles`` (forwarded to ``build_ipm_setup`` with ``measurements``)
    lets the generation / load part rows of node injections measure their box
    variables; ``role_estimates`` (when given) receives the estimate of each
    part row in MW / MVAr by measurement id, ``nan`` for a part row folded into a
    net injection.

    A solve that does not converge, falls back from ``ipm_pd`` or takes more
    than ``hint_iterations`` iterations (``0`` — no iteration trigger) logs a
    WARNING with convergence hints (:mod:`gridstate.ipm_hints`).

    ``voltage_guard`` (``"ipm_pd"`` only, ignored by ``"ipm"``): node V boxes
    from ``voltage_min`` / ``voltage_max`` and per-step limits on V/δ (see
    :func:`_voltage_guard_kwargs`).

    ``injection_split``: ``"solver"`` writes the box variables as solved;
    ``"generation_first"`` re-splits the net injection of the nodes whose
    generation and load only the balance ties (see :func:`_free_injection_pairs`)
    by :func:`gridstate.post_processing.split_free_injection`. The objective
    and the state do not change, only the written estimates.

    ``huber_threshold`` (``"ipm_pd"`` only): ``"fixed"`` keeps the Huber
    threshold at ``huber_c``; ``"adaptive"`` raises it to ``k·median|r/σ|``,
    recomputed every iteration, so the estimate follows the solver path. The
    primal IPM keeps its adaptive threshold (recomputed once per outer step).

    ``supernodes`` (:mod:`gridstate.supernodes`): the solver runs on one V / δ
    per supernode and on the supernode balances; the returned ``x`` is
    expanded back to the node layout. ``merge_out`` (when given) receives
    ``outflow_p`` / ``outflow_q`` (p.u. per bus: what a bus sends through the
    merged branches), ``residuals`` / ``estimates`` (by measurement id: p.u.
    residual / MW-MVAr estimate of the member injection rows measured on the
    box variables) and ``dropped_ids`` (member injection rows without a box
    variable, not used).
    """
    if huber_threshold not in ("fixed", "adaptive"):
        raise ValueError(f"huber_threshold={huber_threshold!r} is not one of fixed/adaptive")
    if injection_split not in ("solver", "generation_first"):
        raise ValueError(
            f"injection_split={injection_split!r} is not one of solver/generation_first"
        )
    if measurement_bounds and solver != "ipm_pd":
        raise ValueError("measurement_bounds requires algorithm='ipm_pd'")
    if trust_region_scope not in ("all", "state"):
        raise ValueError(
            f"trust_region_scope={trust_region_scope!r} is not one of ['all', 'state']"
        )
    setup = build_ipm_setup(
        model,
        network_pu,
        z,
        r_matrix,
        meas_index,
        layout_base=layout_base,
        injection_roles=injection_roles,
        measurements=measurements if injection_roles else None,
        **ipm_kwargs,
    )
    layout_ipm = setup.layout
    red_state = reduce_state(layout_ipm, supernodes) if supernodes is not None else None
    red_rows = reduce_rows(setup, supernodes) if supernodes is not None else None

    # Starting state: V/δ from e_init_base + box-vars from the initial values of the node table.
    delta_init, v_init = unpack(e_init_base, layout_base)
    e_init_ipm = flat_start_with_box(
        layout_ipm,
        pgen_init=setup.pgen_init,
        qgen_init=setup.qgen_init,
        pnag_init=setup.pnag_init,
        qnag_init=setup.qnag_init,
    )
    # Overwrite δ, V from e_init_base (if init="results" — it is not flat there).
    e_init_ipm[layout_ipm.offset_delta : layout_ipm.offset_delta + layout_ipm.n_bus - 1] = (
        delta_init[layout_ipm.non_slack_idx]
    )
    e_init_ipm[layout_ipm.offset_v : layout_ipm.offset_v + layout_ipm.n_bus] = v_init

    algebra = BaseAlgebra(ybus, yf, yt, setup.meas_index, layout_ipm, network_pu)

    sigma2_rows = red_rows.sigma2 if red_rows is not None else setup.r_matrix.diagonal()
    r_inv_diag = 1.0 / floored_sigma2(sigma2_rows)

    # SHGM-IRLS mask shared with solve_wls; balance/prior rows appended by
    # build_ipm_setup are never reweighted (padding inside the helper).
    huber_mask = None
    if huber_c > 0.0:
        mask = build_branch_pq_huber_mask(
            setup.meas_index,
            network_pu,
            m_total=int(setup.z.shape[0]),
            skip_transformers=huber_skip_transformers,
            leverage_b_threshold_pu=huber_leverage_b_threshold_pu,
        )
        if red_rows is not None:
            mask = mask[red_rows.src] & red_rows.plain
        huber_mask = mask if mask.any() else None

    def node_residual(x_node: np.ndarray) -> np.ndarray:
        delta, v, pgen, qgen, pnag, qnag = unpack_full(x_node, layout_ipm)
        h = algebra.evaluate_h(
            v,
            delta,
            pgen_estimated=pgen,
            qgen_estimated=qgen,
            pnag_estimated=pnag,
            qnag_estimated=qnag,
        )
        residual: np.ndarray = setup.z - h
        return residual

    def residual_fn(x: np.ndarray) -> np.ndarray:
        if red_state is None or red_rows is None:
            return node_residual(x)
        return red_rows.apply(node_residual(red_state.expand(x)))

    def jacobian_fn(x: np.ndarray) -> csr_matrix:
        x_node = red_state.expand(x) if red_state is not None else x
        delta, v, _pg, _qg, _pn, _qn = unpack_full(x_node, layout_ipm)
        jac = algebra.evaluate_jacobian(v, delta)
        if red_state is None or red_rows is None:
            return jac
        return cast("csr_matrix", (red_rows.rows @ jac @ red_state.t).tocsr())

    eq_idx = setup.eq_rows
    eq_tol = setup.eq_tol
    box_idx = setup.box_idx_in_state
    x_init = e_init_ipm
    solve_layout = layout_ipm
    if red_state is not None and red_rows is not None:
        eq_idx, eq_tol = red_rows.eq_rows, red_rows.eq_tol
        box_idx = red_state.box_index(box_idx)
        x_init = red_state.reduce(e_init_ipm)
        solve_layout = red_state.layout
    pd_result: IPMResult | None = None
    if solver == "ipm_pd":
        mb_rows = mb_lo = mb_hi = None
        if measurement_bounds and measurements is not None:
            lo, hi = measurement_bounds_pu(measurements, setup.meas_index, network_pu)
            # A part row's box is already the box of its variable.
            lo[setup.role_rows] = -np.inf
            hi[setup.role_rows] = np.inf
            # Bounds on h − z, the value the solver constrains (−r). A member
            # injection row measured on the box variables keeps the bound of
            # the injection (its h − z is the injection estimate − z).
            lo, hi = lo - setup.z, hi - setup.z
            if red_rows is not None:
                solved = red_rows.plain | red_rows.converted
                lo = np.where(solved, lo[red_rows.src], -np.inf)
                hi = np.where(solved, hi[red_rows.src], np.inf)
            boxed = np.isfinite(lo) | np.isfinite(hi)
            mb_rows = np.flatnonzero(boxed)
            mb_lo = lo[boxed]
            mb_hi = hi[boxed]
        result = solve_ipm_pd(
            x_init=x_init,
            residual_fn=residual_fn,
            jacobian_fn=jacobian_fn,
            r_inv_diag=r_inv_diag,
            box_idx=box_idx,
            box_lo=setup.box_lo,
            box_hi=setup.box_hi,
            meas_box_rows=mb_rows,
            meas_box_lo=mb_lo,
            meas_box_hi=mb_hi,
            eq_idx=eq_idx,
            eq_tol=eq_tol,
            mu_init=1.0,
            step_tol=max(tolerance, 1e-4),
            max_iter=iteration_limit("ipm_pd", max_iterations),
            tr_radius=0.5,
            huber_c=huber_c,
            huber_mask=huber_mask,
            huber_w_floor=huber_w_floor,
            huber_use_mad=huber_use_mad,
            huber_warmup_iters=2,
            huber_adaptive_k=0.0 if huber_threshold == "fixed" else 2.0,
            kkt_solver=kkt,
            **(
                _voltage_guard_kwargs(
                    model,
                    network_pu,
                    solve_layout,
                    voltage_guard_settings,
                    group=supernodes.group if supernodes is not None else None,
                    v_scale=supernodes.v_scale if supernodes is not None else None,
                    v_measured=_voltage_measured(meas_index, network_pu.n_bus),
                )
                if voltage_guard
                else {}
            ),
        )
        pd_result = result
        # An iteration limit set by the caller is a stop, not a failure to redo.
        limit_reached = max_iterations is not None and result.solve_status is SolveStatus.MAX_ITER
        if result.solve_status is not SolveStatus.KKT and not limit_reached:
            # Safety net: on a weakly determined direction (e.g. an unmeasured
            # unit with a wide box) the primal-dual iteration can still crawl
            # past its limit. Measurement boxes have no primal counterpart.
            logger.warning(
                "ipm_pd did not converge (%s), falling back to the primal IPM", result.message
            )
            pd_message = result.message
    if solver != "ipm_pd" or (result.solve_status is not SolveStatus.KKT and not limit_reached):
        result = solve_ipm(
            x_init=x_init,
            residual_fn=residual_fn,
            jacobian_fn=jacobian_fn,
            r_inv_diag=r_inv_diag,
            box_idx=box_idx,
            box_lo=setup.box_lo,
            box_hi=setup.box_hi,
            inner_tol=max(tolerance, 1e-4),
            inner_max=iteration_limit("ipm", max_iterations),
            outer_max=20,
            mu_init=0.1,
            tr_radius=0.5,
            # The box sections are the only boxed coordinates of layout_ipm, so
            # "outside the boxes" is exactly V/δ.
            tr_exclude_box=trust_region_scope == "state",
            huber_c=huber_c,
            huber_mask=huber_mask,
            huber_w_floor=huber_w_floor,
            huber_use_mad=huber_use_mad,
            # On average IPM makes 1 inner step per outer (lazy-outer break). Over
            # 9-12 outers on large models warmup=5 (as in WLS) gives Huber
            # 0-3 effective iterations. We reduce it to 2 — Huber activates
            # from the 3rd outer iteration, leaving headroom before μ_min for the downweight of
            # outliers.
            huber_warmup_iters=2,
            # adaptive_k=2.0 (Abur & Exposito ch.6 standard): c_eff =
            # max(c, 2·median(|r/σ|)). In solve_ipm adaptive_applied is reset
            # on every outer — c_eff is recomputed from the current residuals.
            huber_adaptive_k=2.0,
            kkt_solver=kkt,
            eq_idx=eq_idx,
            eq_tol=eq_tol,
        )
        if solver == "ipm_pd":
            result.message = f"ipm_pd fallback to ipm ({pd_message}): {result.message}"

    if supernodes is not None and red_state is not None and red_rows is not None:
        x_solved = result.x
        result.x = red_state.expand(x_solved)
        if pd_result is not None and pd_result is not result:
            pd_result.x = red_state.expand(pd_result.x)
        if merge_out is not None:
            r_node = node_residual(result.x)
            r_solved = residual_fn(x_solved)
            # The balance residual of a member node is what it sends through
            # the merged branches: its injection minus its network flow.
            outflow = np.zeros((2, network_pu.n_bus))
            for axis in (0, 1):
                rows = setup.balance_start + axis * setup.n_balance + np.arange(setup.n_balance)
                outflow[axis, setup.meas_index.object_pos[rows]] = r_node[rows]
            merge_out["outflow_p"], merge_out["outflow_q"] = outflow[0], outflow[1]
            conv = np.flatnonzero(red_rows.converted)
            ids = setup.meas_index.meas_id[red_rows.src[conv]].tolist()
            merge_out["residuals"] = dict(zip(ids, r_solved[conv].tolist(), strict=True))
            h_conv = (setup.z[red_rows.src[conv]] - r_solved[conv]) * BASE_MVA
            merge_out["estimates"] = dict(zip(ids, h_conv.tolist(), strict=True))
            merge_out["dropped_ids"] = red_rows.dropped_ids
            src = red_rows.src
            merge_out["solved"] = SolvedRows(
                residual=r_solved,
                jacobian=jacobian_fn(x_solved),
                sigma2=red_rows.sigma2,
                z=setup.z[src],
                meas_index=MeasurementIndex(
                    kind=setup.meas_index.kind[src],
                    object_kind=setup.meas_index.object_kind[src],
                    object_pos=setup.meas_index.object_pos[src],
                    branch_side=setup.meas_index.branch_side[src],
                    meas_id=setup.meas_index.meas_id[src],
                ),
                layout=red_state.layout,
                network_pu=network_pu,
                supernodes=supernodes,
            )

    slow: IPMResult | None = None
    if pd_result is not None and pd_result is not result:
        slow, reason = pd_result, "ipm_pd fell back to the primal IPM"
    elif not result.success:
        slow, reason = result, f"not converged ({result.status})"
    elif 0 < hint_iterations < result.iterations_inner_total and has_dominant_limiter(
        result, result.iterations_inner_total
    ):
        slow, reason = result, f"{result.iterations_inner_total} iterations > {hint_iterations}"
    if slow is not None:
        if red_state is not None and red_rows is not None:
            # The step diagnostics index the supernode state and the solved
            # rows: name them by the node of the representative / the node row.
            slow = replace(
                slow,
                step_limiters={int(red_state.pick[j]): c for j, c in slow.step_limiters.items()},
                limiting_rows={int(red_rows.src[k]): c for k, c in slow.limiting_rows.items()},
            )
        hints = ipm_convergence_hints(
            setup=setup,
            network_pu=network_pu,
            result=slow,
            residual=node_residual(result.x),
            iterations=slow.iterations_inner_total,
        )
        if hints:
            logger.warning("%s convergence hints (%s):\n%s", solver, reason, "\n".join(hints))

    # Extract the box-vars and write them into the node table (MW/MVAr = p.u. * BASE_MVA).
    _, _, pgen, qgen, pnag, qnag = unpack_full(result.x, layout_ipm)
    if injection_split == "generation_first":
        # Copies: unpack_full returns views of result.x, which stays as solved.
        pgen, qgen, pnag, qnag = (a.copy() for a in (pgen, qgen, pnag, qnag))
        nodes = model.nodes.to_numpy()
        row_of = id_to_pos_map(nodes["id"].astype(np.int64))
        for gen, load, g_pos, n_pos, prior_kinds, cols in (
            (
                pgen,
                pnag,
                layout_ipm.pgen_node_pos,
                layout_ipm.pnag_node_pos,
                (KIND_BOX_PRIOR_PGEN, KIND_BOX_PRIOR_PNAG),
                ("generation_p_min", "generation_p_max", "load_p_min", "load_p_max"),
            ),
            (
                qgen,
                qnag,
                layout_ipm.qgen_node_pos,
                layout_ipm.qnag_node_pos,
                (KIND_BOX_PRIOR_QGEN, KIND_BOX_PRIOR_QNAG),
                ("generation_q_min", "generation_q_max", "load_q_min", "load_q_max"),
            ),
        ):
            gi, ni = _free_injection_pairs(setup.meas_index, g_pos, n_pos, prior_kinds)
            if gi.size == 0:
                continue
            at = np.asarray([row_of[int(i)] for i in network_pu.bus_ids[g_pos[gi]]])
            g_lo, g_hi, n_lo, n_hi = (nodes[c][at] for c in cols)
            g_new, n_new = split_free_injection(
                (gen[gi] - load[ni]) * BASE_MVA, (g_lo, g_hi), (n_lo, n_hi)
            )
            gen[gi], load[ni] = g_new / BASE_MVA, n_new / BASE_MVA

    if role_estimates is not None:
        if setup.role_rows.size > 0:
            h_role = setup.z[setup.role_rows] - node_residual(result.x)[setup.role_rows]
            role_estimates.update(
                zip(setup.role_meas_ids.tolist(), (h_role * BASE_MVA).tolist(), strict=True)
            )
        role_estimates.update(dict.fromkeys(setup.role_dropped_ids.tolist(), float("nan")))

    if (
        merge_out is not None
        and supernodes is None
        and (setup.role_rows.size > 0 or setup.role_dropped_ids.size > 0)
    ):
        # The part rows measure box variables and replace the node's net rows:
        # the quality summary has to see the rows the solver ran on. The load
        # column of a node whose generation and load only the balance ties is
        # the generation column negated: dropping it keeps the column space of
        # H (so Ω) and makes G non-singular.
        free = [
            layout_ipm.offset_pnag
            + _free_injection_pairs(
                setup.meas_index,
                layout_ipm.pgen_node_pos,
                layout_ipm.pnag_node_pos,
                (KIND_BOX_PRIOR_PGEN, KIND_BOX_PRIOR_PNAG),
            )[1],
            layout_ipm.offset_qnag
            + _free_injection_pairs(
                setup.meas_index,
                layout_ipm.qgen_node_pos,
                layout_ipm.qnag_node_pos,
                (KIND_BOX_PRIOR_QGEN, KIND_BOX_PRIOR_QNAG),
            )[1],
        ]
        jac = jacobian_fn(result.x)
        kept = np.setdiff1d(np.arange(jac.shape[1]), np.concatenate(free))
        merge_out["solved"] = SolvedRows(
            residual=node_residual(result.x),
            jacobian=cast("csr_matrix", jac.tocsc()[:, kept].tocsr()),
            sigma2=setup.r_matrix.diagonal(),
            z=setup.z,
            meas_index=setup.meas_index,
            layout=layout_ipm,
            network_pu=network_pu,
        )

    if pgen.size > 0:
        write_node_estimates(
            model,
            node_ids=network_pu.bus_ids[layout_ipm.pgen_node_pos],
            generation_p=pgen * BASE_MVA,
        )
    if qgen.size > 0:
        write_node_estimates(
            model,
            node_ids=network_pu.bus_ids[layout_ipm.qgen_node_pos],
            generation_q=qgen * BASE_MVA,
        )
    if pnag.size > 0:
        write_node_estimates(
            model,
            node_ids=network_pu.bus_ids[layout_ipm.pnag_node_pos],
            load_p=pnag * BASE_MVA,
        )
    if qnag.size > 0:
        write_node_estimates(
            model,
            node_ids=network_pu.bus_ids[layout_ipm.qnag_node_pos],
            load_q=qnag * BASE_MVA,
        )

    return result

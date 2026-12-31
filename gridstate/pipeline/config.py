"""Pipeline configuration: :class:`PipelineConfig` and its UI metadata.

The dataclass is the single source of truth for the pipeline defaults
(gridstate does not depend on pydantic). Every field carries ``metadata`` for
the UI manifest (:func:`gridstate.pipeline.manifest`):

* ``kind``: ``"toggle"`` (boolean step on/off) | ``"param"`` (scalar);
* ``group``: form section;
* ``label``: human-readable caption;
* ``help``: hint text;
* ``control``: UI control hint (``"switch"`` / ``"number"`` / ``"select"``);
* ``min`` / ``max``: bounds (numbers); ``choices``: allowed values (select);
* ``depends``: show only when every named field matches: a scalar value means
  equality, a list means one of its values (e.g. ``algorithm`` in
  ``["ipm", "ipm_pd"]``).

``choices`` / ``min`` / ``max`` are enforced: :meth:`PipelineConfig.validate`
runs on construction and at the start of a run.

Downstream configurations subclass :class:`PipelineConfig` to change defaults
(fields stay flat; the class is neither frozen nor slotted). A subclass field
redeclared with a bare default keeps the UI metadata of the base declaration
(:func:`_effective_metadata`), for the manifest and the validation alike.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import Field, dataclass, field, fields
from typing import Any, Literal


def _toggle(default: bool, *, group: str, label: str, help: str = "") -> Any:
    return field(
        default=default,
        metadata={
            "kind": "toggle",
            "control": "switch",
            "group": group,
            "label": label,
            "help": help,
        },
    )


def _param(
    default: Any,
    *,
    group: str,
    label: str,
    control: str,
    help: str = "",
    min: Any = None,
    max: Any = None,
    choices: list | None = None,
    depends: dict | None = None,
) -> Any:
    md: dict[str, Any] = {
        "kind": "param",
        "control": control,
        "group": group,
        "label": label,
        "help": help,
    }
    if min is not None:
        md["min"] = min
    if max is not None:
        md["max"] = max
    if choices is not None:
        md["choices"] = choices
    if depends is not None:
        md["depends"] = depends
    return field(default=default, metadata=md)


# Form sections (``group`` of fields and steps). The values are user-facing
# captions published by the manifest, so they are kept verbatim.
_G_INPUT = "Препроцессинг входа"
_G_MODE = "Режим (нагрузка/генерация)"
_G_CASCADE = "Каскад и статусы"
_G_PSEUDO = "Псевдо-измерения"
_G_EST = "Оценка состояния"
# Algorithms that read the IPM settings (``depends`` of the IPM group).
_IPM_SOLVERS = ["ipm", "ipm_pd"]
_G_IPM = "IPM"
_G_POST = "Пост-обработка"


@dataclass
class PipelineConfig:
    """All pipeline knobs. The defaults are the validated production configuration."""

    # --- Input preprocessing ---
    normalize_breakers: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Нормализация X короткозамыкателей",
        help="volt-aware X_pu для R=X=0 ветвей (убирает β-выбросы dV_max на LV).",
    )
    breaker_x_pu: float | None = _param(
        None,
        group=_G_INPUT,
        label="Breaker X, p.u.",
        control="number",
        min=1e-6,
        max=1e-1,
        depends={"normalize_breakers": True},
        help="X of a breaker branch given by the input format's marker (R=0, X=1 Ohm). "
        "Unset (default): X = 110·min_x·Vnom Ohm with min_x = 4e-6 (≈0.044/Vnom p.u.: "
        "8.8e-5 at 500 kV, 4e-4 at 110 kV). A number: that X in p.u. on any voltage "
        "class. Breaker branches with any other X are taken from the model as they are.",
    )
    apply_voltage_nominal: bool = _toggle(
        False,
        group=_G_INPUT,
        label="Vnom (номинальное напряжение)",
        help="Заполнить voltage_nominal=0 узлов из готового плана Vnom. Обычно vn уже "
        "задан на входе; default OFF.",
    )
    apply_topology: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Топология (ON_LINE статусы)",
        help="Применить готовый план ON_LINE-статусов → status узлов/ветвей/ген/реакторов.",
    )
    apply_rpn: bool = _toggle(
        True,
        group=_G_INPUT,
        label="РПН (№ отпаек)",
        help="Применить готовый план № отпаек → динамический tap_ratio/phase_shift.",
    )
    apply_reactors: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Реакторы → шунт узла",
        help="apply_reactors_to_node_shunt (ШР в shunt_b). Физически необходим "
        "для длинных ВЛ 500/750 кВ.",
    )
    apply_voltage_range_filter: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Фильтр V вне диапазона",
        help="downweight V вне voltage_critical/max+10%.",
    )
    voltage_filter_min_nominal_kv: float = _param(
        110.0,
        group=_G_INPUT,
        label="Мин. класс V-фильтра, кВ",
        control="number",
        min=0.0,
        max=1200.0,
        help="apply_voltage_range_filter: узлы с Vnom ниже порога не проверяются. "
        "0 = проверять все классы; ловит битые LV U-меры (датчик чужого класса, "
        "value ≫ Vnom), которые проходят нижний фильтр apply_telemetry.",
        depends={"apply_voltage_range_filter": True},
    )
    voltage_filter_deactivate_nonphysical: bool = _toggle(
        False,
        group=_G_INPUT,
        label="Деактивировать нефизичные V",
        help="apply_voltage_range_filter: V<=0, V<Vnom·lower и V>Vnom·upper (физически "
        "невозможные как напряжение) деактивируются (status=False), а не downweight. "
        "σ×10 не гасит pu=127 / отрицательные / коллапс — они рушат solve.",
    )
    voltage_filter_nonphysical_lower_factor: float = _param(
        0.5,
        group=_G_INPUT,
        label="Нижний физ-предел V, ×Vnom",
        control="number",
        min=0.0,
        max=0.9,
        help="voltage_filter_deactivate_nonphysical: V<Vnom·factor деактивируется как "
        "нефизичное (default 0.5 = 50 % Vnom, = soft-floor). V<=0 деактивируется всегда.",
        depends={"voltage_filter_deactivate_nonphysical": True},
    )
    voltage_filter_nonphysical_upper_factor: float = _param(
        1.5,
        group=_G_INPUT,
        label="Верхний физ-предел V, ×Vnom",
        control="number",
        min=1.1,
        max=5.0,
        help="voltage_filter_deactivate_nonphysical: V>Vnom·factor деактивируется как "
        "нефизичное (default 1.5 = 150 % Vnom).",
        depends={"voltage_filter_deactivate_nonphysical": True},
    )
    aggregate_generators: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Агрегировать генераторы к узлу",
        help="aggregate_generators_to_node: multi-gen → узловая генерация.",
    )
    release_load_only_injections: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Снять неполные инжекции ген-узлов",
        help=(
            "release_load_only_injections: a node injection built from the load "
            "component only (PN without PG, QN without QG) is dropped on nodes "
            "with generation; the generation stays free within its range."
        ),
    )
    relax_generation_min_to_injection: bool = _toggle(
        False,
        group=_G_INPUT,
        label="Снять Pmin, противоречащий инжекции",
        help=(
            "relax_generation_min_to_injection: when the P injection reading of a "
            "generating node, plus its load box and 3 sigma, stays below the minimum "
            "generation, the minimum is lowered to the reading."
        ),
    )
    widen_generation_only_injections: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Учесть ящик нагрузки в инжекции из генерации",
        help=(
            "widen_generation_only_injections: a node injection built from the "
            "generation component only (PG without PN, QG without QN) on a node "
            "with a load box is shifted by the box centre and its variance grows "
            "by (hi - lo)^2 / 12, so the load can settle within its box; with "
            "load but no box the load is unknown and the measurement is dropped."
        ),
    )
    apply_gen_v_calibration: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Калибровка σ² V ген-узлов",
        help="apply_voltage_meas_calibration_for_gen_nodes.",
    )
    gen_v_calibration_mode: str = _param(
        "absolute",
        group=_G_INPUT,
        label="Режим калибровки σ² V ген-узлов",
        control="select",
        choices=["absolute", "tighten"],
        help="absolute: variance GOOD V-мер ген-узлов := sigma2 (0.1 кВ²); у шин 6-16 кВ "
        "телеметрийная variance меньше (~0.01-0.025), так что режим их ОСЛАБЛЯЕТ до ×10 "
        "и затирает прежнее масштабирование. tighten: variance := min(текущая, sigma2), "
        "никогда не ослабляет.",
        depends={"apply_gen_v_calibration": True},
    )
    flow_sigma_floor_kv_frac: float | None = _param(
        None,
        group=_G_INPUT,
        label="σ-floor flow-мер (доля шкалы)",
        control="number",
        min=0.0,
        max=1.0,
        help="σ_min real branch-flow мер P/Q = доля шкалы канала √3·Vn·1кА "
        "(Vn ветви = max(Vn концов)): variance := max(variance, floor²). "
        "Лечит пере-доверие мелким потокам (σ≈α·|z| занижена при малых z). "
        "None = выключено; 0.010 = 1 % шкалы (110 кВ → 1.9 МВт, 500 кВ → 8.7 МВт).",
    )
    external_sigma2: Literal["final", "base"] = _param(
        "final",
        group=_G_INPUT,
        label="Внешние σ² мер",
        control="select",
        choices=["final", "base"],
        help="What the pipeline does with the variances given in "
        "DerivedInputs.measurement_sigma2 (no effect without them). final — the "
        "variance is final: no QUESTIONABLE multiplier, no producer sigma^2 scale "
        "plans, no Q-loss downweight, no V range downweight, no load box widening, "
        "no gen-V calibration, no flow sigma floor; a row only partly covered by "
        "the given variances is an error. base — the variance replaces the "
        "built-in rule only, every adjustment applies as usual. Deactivations "
        "(bad quality, dead sensors, inconsistent flows) apply in both modes.",
    )
    questionable_sigma2_multiplier: float = _param(
        100.0,
        group=_G_INPUT,
        label="Множитель σ² QUESTIONABLE",
        control="number",
        min=1.0,
        max=1e6,
        help="Variance multiplier of a QUESTIONABLE reading (telemetry quality, out-of-"
        "range V). 1 — the quality does not change the weight.",
    )
    q_loss_filter: Literal["downweight", "deactivate", "off"] = _param(
        "downweight",
        group=_G_INPUT,
        label="Фильтр Q-потерь ветвей",
        control="select",
        choices=["downweight", "deactivate", "off"],
        help="Branch Q readings whose |Q_from + Q_to| contradicts the branch pi model: "
        "downweight — their variance × 100; deactivate — dropped; off — no check.",
    )
    flow_sign_check: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Проверка знаков P ветви",
        help="A branch whose P_from and P_to readings flow into the line (|P_from + "
        "P_to| ≥ 100 MW) gets none of its flow readings activated.",
    )
    v_below_half_nominal_check: bool = _toggle(
        True,
        group=_G_INPUT,
        label="Отсечка V < 0.5·Uном",
        help="A node V reading below half the nominal voltage is taken for a dead "
        "sensor and left inactive.",
    )

    # --- Operating point ---
    materialize: bool = _toggle(
        True,
        group=_G_MODE,
        label="Материализация режима",
        help="Применить наблюдаемый узловой режим node.pn/qn/pg/qg "
        "(нагрузка по районам + генерация вербатим). Кормит IPM box-init.",
    )

    # --- Cascade / statuses ---
    refine_slack: bool = _toggle(
        True,
        group=_G_CASCADE,
        label="Выбор slack (refine_slack_to_one)",
        help="Keep exactly one slack node, the balancing node chosen by the input "
        "(the legacy multi-slack mode is deprecated).",
    )
    refine_node_types: bool = _toggle(True, group=_G_CASCADE, label="Типы узлов из генераторов")
    disable_orphan_branches: bool = _toggle(
        True,
        group=_G_CASCADE,
        label="Гасить orphan-ветви (×2)",
        help="disable_orphan_branches before and after disconnected_components (a branch "
        "left dangling by a node disabled in the second pass is switched off too).",
    )
    disable_disconnected: bool = _toggle(
        True, group=_G_CASCADE, label="Гасить отсоединённые компоненты"
    )
    disable_isolated: bool = _toggle(True, group=_G_CASCADE, label="Гасить изолированные узлы")
    apply_generator_status: bool = _toggle(
        True,
        group=_G_CASCADE,
        label="Статус генераторов от узла",
        help="apply_generator_status_from_node (node off ⇒ gen off).",
    )
    deactivate_orphan_measurements: bool = _toggle(
        True, group=_G_CASCADE, label="Деактивировать orphan-измерения"
    )

    # --- Pseudo measurements ---
    mirror_voltage_unit_tap: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Зеркалить V через ktr=1 связи",
        help="wye-точки 3-обм АТ получают V-якорь HV-шины.",
    )
    external_pseudo: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Внешние псевдо-измерения",
        help="Add the pseudo-measurements given in DerivedInputs.pseudo_measurements "
        "(value and variance as given, before the built-in priors; a node with an "
        "external prior of a kind gets no built-in prior of that kind).",
    )
    add_pseudo: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Добавить псевдо-приоры",
        help="add_pseudo_measurements: слабые V/P_inj/Q_inj приоры от недонаблюдаемости.",
    )
    pseudo_v: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Псевдо-U",
        help="add_pseudo_measurements: V priors of the nodes without a V measurement.",
    )
    pseudo_injections: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Псевдо-инжекции",
        help="add_pseudo_measurements: P/Q injection priors of the nodes without an "
        "injection measurement (zero on transit nodes, the operating point elsewhere).",
    )
    transit_zero_injection_mode: Literal["soft", "tight"] = _param(
        "soft",
        group=_G_PSEUDO,
        label="Transit zero injection",
        control="select",
        choices=["soft", "tight"],
        depends={"pseudo_injections": True},
        help="Zero injection prior of a transit node (no exist_gen/exist_load). soft — "
        "the previous rule: variance 100 MW², no prior where a real injection "
        "measurement exists, so the solver may move a data conflict into a fictitious "
        "transit injection; tight — zero P and Q on every transit node, measured or not, "
        "with transit_zero_injection_variance, as the IPM transit balance row. "
        "Meant for wls; with the IPM solvers it adds to their own balance rows.",
    )
    transit_zero_injection_variance: float = _param(
        1e-2,
        group=_G_PSEUDO,
        label="Transit zero injection variance, MW²",
        control="number",
        min=1e-8,
        max=1e4,
        depends={"transit_zero_injection_mode": "tight"},
        help="Variance of the tight transit zero injection (MW² for P, Mvar² for Q).",
    )
    wls_node_box: bool = _toggle(
        False,
        group=_G_PSEUDO,
        label="Node injection boxes (wls)",
        help="wls only: every node injection stays within the box of its generation "
        "and load limits (generation range minus load range of the parts the node "
        "has; a transit node at zero; an unset side stays open), and every node voltage "
        "within the box of the ipm_pd voltage guard (defaults). An active set of "
        "bound rows joins once the unconstrained solve has converged: a node that "
        "leaves its box is pinned to the bound, released when the solution pulls it "
        "back inside; the bound weight tightens in three stages.",
    )
    wls_node_box_variance_mw: float = _param(
        1e-2,
        group=_G_PSEUDO,
        label="Node box bound variance, MW²",
        control="number",
        min=1e-8,
        max=1e4,
        depends={"wls_node_box": True},
        help="Variance of the bound rows in the last stage (MW² for P, Mvar² for Q); "
        "the earlier stages are ×1e4 and ×1e2.",
    )
    loosen_unknown_load_pseudo: bool = _toggle(
        True,
        group=_G_PSEUDO,
        label="Рыхлый приор нагрузки без данных",
        help=(
            "add_pseudo_measurements(loosen_unknown_load): a node with load but no "
            "load box and nothing materialized gets its zero P/Q injection prior "
            "loosened where the injection is fixed by flow (or, for Q, voltage) "
            "measurements."
        ),
    )
    pseudo_voltage_scope: Literal["all", "generation", "none"] = _param(
        "all",
        group=_G_PSEUDO,
        label="Узлы с псевдо-U",
        control="select",
        choices=["all", "generation", "none"],
        depends={"add_pseudo": True},
        help="Nodes without a V measurement whose pseudo-V prior keeps its σ. "
        "all — every node (default); generation — only the slack and the nodes "
        "with generation (exist_gen or an active generator), which can hold their "
        "voltage. Elsewhere the prior is loosened (σ × 100) and stays for "
        "observability only: a prior at the nominal V on a load node pulls its "
        "estimate down and the solver makes up the difference with the load Q. "
        "none — every pseudo-V prior is loosened, the slack and the generation "
        "nodes included: V is held by the network, the measurements and the "
        "voltage limits. Meant for ipm/ipm_pd (their barrier keeps V within the "
        "limits); with WLS V of an unmeasured area rests on the loosened prior.",
    )
    unobservable_v_sigma_frac: float = _param(
        0.02,
        group=_G_PSEUDO,
        label="σ V ненабл. узлов (доля)",
        control="number",
        min=0.001,
        max=1.0,
        help="unobservable_v_sigma_frac.",
    )
    unobservable_v_min_vm_deviation: float = _param(
        0.01,
        group=_G_PSEUDO,
        label="Порог V-якоря (доля Vnom)",
        control="number",
        min=0.0,
        max=0.5,
        help="Gate of the hard V anchor: a node is anchored only when its input "
        "operating point deviates from Vnom by more than this share; on a flat "
        "input (vm = vn) the anchor is a no-op.",
    )

    # --- State estimation ---
    algorithm: str = _param(
        "wls",
        group=_G_EST,
        label="Алгоритм",
        control="select",
        choices=["wls", "ipm", "ipm_pd"],
        help="wls — Gauss-Newton (надёжно сходится); ipm — primal log-barrier с box-vars; "
        "ipm_pd — the same problem by the primal-dual Mehrotra predictor-corrector "
        "(adaptive μ, one factorization per iteration).",
    )
    init: str = _param(
        "flat",
        group=_G_EST,
        label="Начальное приближение",
        control="select",
        choices=["flat", "results", "slack"],
        help="flat (V=1,δ=0) | results | slack.",
    )
    warm_start_mode: str = _param(
        "x0_only",
        group=_G_EST,
        label="Режим warm start",
        control="select",
        choices=["seed_inputs", "x0_only"],
        help="How run(init_state=...) uses the previous solution. seed_inputs: its "
        "V/δ are written into the node table before preprocessing, so they are both "
        "the solver start and the V operating point the pseudo-V priors are built "
        "from (the previous default; the result depends on the history of "
        "warm starts). x0_only (default): the previous solution is only the solver "
        "initial point; the priors come from the input exactly as on a cold start, "
        "so a warm result matches the cold one to the solver tolerance.",
    )
    tolerance: float = _param(
        1e-3,
        group=_G_EST,
        label="Допуск сходимости",
        control="number",
        min=1e-8,
        max=1.0,
        help="default региональной модели 1e-3.",
    )
    max_iterations: int | None = _param(
        None,
        group=_G_EST,
        label="Макс. итераций",
        control="number",
        min=1,
        max=500,
        help="Iteration limit of one solve (the re-solve passes count their own). Unset "
        "(default): 80 for wls and ipm, 300 for ipm_pd. A number applies to every method. "
        "ipm_pd: the whole solve; when it runs out, the solve stops as not converged and is "
        "not redone by the primal IPM. ipm: Newton iterations per barrier value. wls: up to "
        "the first convergence; with wls_node_box every change of the active boxes adds up to "
        "twice the limit (at most seven times the limit in total), so the reported count can "
        "exceed it.",
    )
    implausible_v_ratio: float = _param(
        0.3,
        group=_G_EST,
        label="Implausible V/Vnom",
        control="number",
        min=0.0,
        max=0.9,
        help="A solved state with V/Vnom below this at any node is marked not converged "
        "and logged with hints (e.g. the low-voltage root at a node whose V is barely "
        "observable). 0 disables the check.",
    )
    transit_injection_warn_mva: float = _param(
        5.0,
        group=_G_EST,
        label="Transit injection warning, MVA",
        control="number",
        min=0.0,
        max=1e4,
        help="After the run, transit nodes (no exist_gen/exist_load) whose solved "
        "injection exceeds this are listed in a WARNING: a data conflict or an "
        "undescribed generation, load or shunt. 0 disables the warning.",
    )
    kkt_solver: str = _param(
        "auto",
        group=_G_EST,
        label="KKT-солвер",
        control="select",
        choices=["auto", "cholesky", "scipy"],
        help="Решатель Newton-систем: cholesky — собственное разреженное разложение "
        "Холецкого с реюзом символьного анализа (×8-11 на крупных моделях), нужен "
        "numba; scipy — spsolve; auto — cholesky при установленном numba. "
        "cholmod — прежнее имя cholesky.",
    )
    huber_c: float | None = _param(
        None,
        group=_G_EST,
        label="Huber c (SHGM-IRLS)",
        control="number",
        min=0.0,
        max=100.0,
        help="None = авто (1.5 для wls, 2.0 для ipm). >0 включает робастный downweight. "
        "0 = выключено: чистая взвешенная сумма квадратов (wls, ipm, ipm_pd).",
    )
    success_policy: str = _param(
        "legacy",
        group=_G_EST,
        label="Success policy",
        control="select",
        choices=["legacy", "status"],
        help="How the solve is judged converged (gates the post-solve passes and the "
        "re-solve revert). legacy — the solver's own flag: WLS step below the tolerance "
        "(also when the trust region collapsed), IPM barrier schedule run through. "
        "status — from the solver-independent status: kkt or mu_schedule_done only.",
    )
    quality_summary: bool = _toggle(
        True,
        group=_G_EST,
        label="Quality summary",
        help="Compute the quality summary on the final solution: χ², normalized "
        "residuals r_N, worst residuals and imbalances, near-critical measurements. "
        "On a large network r_N cost about as much as the solve itself; a cyclic "
        "estimation that does not read them can switch it off (the summary fields "
        "stay empty). Never computed on a solution that did not converge.",
    )
    top_residuals_n: int = _param(
        20,
        group=_G_EST,
        label="Топ-N худших невязок",
        control="number",
        min=0,
        max=200,
        help="Размер worst_residuals/worst_imbalance в quality summary (bad-data панель).",
    )
    normalized_residuals_method: Literal["solve", "selected_inversion"] = _param(
        "selected_inversion",
        group=_G_EST,
        label="Normalized residuals method",
        control="select",
        choices=["solve", "selected_inversion"],
        help="How diag(H G⁻¹ Hᵀ) of the quality summary r_N is computed. solve: one "
        "triangular solve per measurement (the most accurate; the previous default). "
        "selected_inversion (default): the entries of G⁻¹ on the pattern of the "
        "sparse Cholesky factor (Takahashi recurrence) and one quadratic form per "
        "measurement, then the measurements with a small Ω/σ² recomputed by solves "
        "(see selected_inversion_refine_below); many times faster on large models, "
        "needs the numba extra (otherwise solve is used for every measurement). The "
        "methods agree to rounding on the remaining measurements; a nearly critical "
        "measurement's r_N is numerically unreliable with either method (see "
        "near_critical_threshold).",
    )
    selected_inversion_refine_below: float = _param(
        1e-2,
        group=_G_EST,
        label="Selected inversion: refine below Ω/σ²",
        control="number",
        min=0.0,
        max=1.0,
        depends={"normalized_residuals_method": "selected_inversion"},
        help="A measurement whose Ω_ii/σ²_i from the selected inverse is below this value "
        "is recomputed by a solve on the same factorization: on an ill-conditioned gain "
        "the selected inverse loses digits that the cancellation σ²_i − (H G⁻¹ Hᵀ)_ii "
        "amplifies by σ²/Ω. Measurements at the critical cut-off (r_N = inf) are always "
        "recomputed, so no r_N = inf comes from the selected inverse. 0 — only those "
        "(a critical measurement may then keep a finite r_N); 1 — every measurement "
        "(slower than solve).",
    )
    near_critical_threshold: float = _param(
        1e-4,
        group=_G_EST,
        label="Near-critical threshold Ω/σ²",
        control="number",
        min=0.0,
        max=1.0,
        help="A measurement with Ω_ii/σ²_i below this value is listed in "
        "near_critical_measurements of the quality summary: Ω_ii = σ²_i − (H G⁻¹ Hᵀ)_ii "
        "is a small difference of nearly equal numbers, so its r_N carries the rounding "
        "amplified by σ²/Ω. Such measurements are left out of worst_residuals. Reporting "
        "only: r_N values and the bad-data test are not changed. 0 lists none and ranks "
        "every finite r_N.",
    )

    # --- IPM ---
    ipm_balance_weight_factor: float = _param(
        0.1,
        group=_G_IPM,
        label="Вес balance-pseudo",
        control="number",
        min=1e-4,
        max=1e6,
        depends={"algorithm": _IPM_SOLVERS},
        help="Меньше → balance мягче. default 0.1. Soft balance only (ipm_balance_mode=soft).",
    )
    ipm_balance_mode: str = _param(
        "soft",
        group=_G_IPM,
        label="Balance mode",
        control="select",
        choices=["soft", "hard"],
        depends={"algorithm": _IPM_SOLVERS},
        help="soft — the nodal P/Q balance is a weighted pseudo-measurement "
        "(ipm_balance_weight_factor); hard — an equality constraint enforced with "
        "Lagrange multipliers (ipm: method of multipliers; ipm_pd: regularised KKT) "
        "to ipm_balance_tol_p_mw / ipm_balance_tol_q_mvar.",
    )
    ipm_balance_tol_p_mw: float = _param(
        1.0,
        group=_G_IPM,
        label="Hard balance tolerance P, MW",
        control="number",
        min=1e-6,
        max=1e3,
        depends={"ipm_balance_mode": "hard"},
        help="Admissible |P imbalance| of a node under the hard balance.",
    )
    ipm_balance_tol_q_mvar: float = _param(
        10.0,
        group=_G_IPM,
        label="Hard balance tolerance Q, MVAr",
        control="number",
        min=1e-6,
        max=1e3,
        depends={"ipm_balance_mode": "hard"},
        help="Admissible |Q imbalance| of a node under the hard balance.",
    )
    ipm_fixed_injection_from_input: bool = _toggle(
        False,
        group=_G_IPM,
        label="Fixed injection of non-estimated parts",
        help="The balance of a node carries the input generation/load of its parts "
        "without exist_gen/exist_load as a fixed term instead of zero. Default OFF.",
    )
    ipm_measurement_bounds: bool = _toggle(
        False,
        group=_G_IPM,
        label="Measurement value bounds (ipm_pd)",
        help="ipm_pd only: the estimated value of every measurement with "
        "min_value/max_value set is kept within [min_value, max_value] as an "
        "inequality of the interior-point problem. Default OFF.",
    )
    ipm_voltage_guard: bool = _toggle(
        True,
        group=_G_IPM,
        label="Voltage guard (ipm_pd)",
        help="ipm_pd only (ignored otherwise): every node V is kept within a box "
        "from its voltage_min/voltage_max (unset or implausible limits fall back "
        "to 0.55/1.8 p.u. of nominal, also with neither set), and one step "
        "changes V by at most 20 %, an angle by at most 0.6 rad and a branch "
        "angle difference by at most 0.35 rad (ipm_voltage_guard_* set the "
        "numbers). Default ON.",
    )
    ipm_voltage_guard_lo_min: float = _param(
        0.5,
        group=_G_IPM,
        label="Guard: min plausible voltage_min, p.u.",
        control="number",
        min=0.0,
        max=1.0,
        depends={"ipm_voltage_guard": True},
        help="voltage_min below this share of the nominal voltage is ignored (the box takes "
        "ipm_voltage_guard_lo_fallback).",
    )
    ipm_voltage_guard_lo_fallback: float = _param(
        0.55,
        group=_G_IPM,
        label="Guard: fallback lower V, p.u.",
        control="number",
        min=0.0,
        max=1.0,
        depends={"ipm_voltage_guard": True},
        help="Lower side of the V box where voltage_min is unset or implausible.",
    )
    ipm_voltage_guard_hi_max: float = _param(
        2.0,
        group=_G_IPM,
        label="Guard: max plausible voltage_max, p.u.",
        control="number",
        min=1.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="voltage_max above this share of the nominal voltage is ignored (the box takes "
        "ipm_voltage_guard_hi_fallback).",
    )
    ipm_voltage_guard_hi_fallback: float = _param(
        1.8,
        group=_G_IPM,
        label="Guard: fallback upper V, p.u.",
        control="number",
        min=1.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="Upper side of the V box where voltage_max is unset or implausible.",
    )
    ipm_voltage_guard_unset_lo: float = _param(
        0.55,
        group=_G_IPM,
        label="Guard: lower V, no limits, p.u.",
        control="number",
        min=0.0,
        max=1.0,
        depends={"ipm_voltage_guard": True},
        help="Lower side of the V box of a node with neither voltage_min nor voltage_max "
        "(before 2.10: 0.7).",
    )
    ipm_voltage_guard_unset_hi: float = _param(
        1.8,
        group=_G_IPM,
        label="Guard: upper V, no limits, p.u.",
        control="number",
        min=1.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="Upper side of the V box of a node with neither voltage_min nor voltage_max "
        "(before 2.10: 1.5).",
    )
    ipm_voltage_guard_v_step: float = _param(
        0.2,
        group=_G_IPM,
        label="Guard: max V step (share of V)",
        control="number",
        min=0.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="One iteration changes a node V by at most this share of it; 0 — no limit.",
    )
    ipm_voltage_guard_angle_step: float = _param(
        0.6,
        group=_G_IPM,
        label="Guard: max angle step, rad",
        control="number",
        min=0.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="One iteration changes a node angle by at most this; 0 — no limit.",
    )
    ipm_voltage_guard_branch_angle_step: float = _param(
        0.35,
        group=_G_IPM,
        label="Guard: max branch angle step, rad",
        control="number",
        min=0.0,
        max=10.0,
        depends={"ipm_voltage_guard": True},
        help="One iteration changes the angle difference over a branch by at most this; "
        "0 — no limit.",
    )
    ipm_injection_roles: bool = _toggle(
        False,
        group=_G_IPM,
        label="Separate generation / load injection measurements",
        help="ipm/ipm_pd only: telemetry keeps the generation and the load part of "
        "a node injection as separate measurements; each measures the box "
        "variable of its part; its node box is narrowed by the measurement "
        "box (min_value/max_value) when set, and the unmeasured other part of "
        "the node gets a loose prior. The net row stays only where a measured "
        "part has no box variable. release_load_only_injections and "
        "widen_generation_only_injections do not apply. Default OFF.",
    )
    ipm_unmeasured_part_prior: bool = _toggle(
        True,
        group=_G_IPM,
        label="Prior of the unmeasured injection part",
        help="ipm_injection_roles: the unmeasured part of a node whose other part is "
        "measured gets a prior at its start (generation: the half-width of its "
        "range, or the variance of the measured part when the range is unset; "
        "load: the variance of a value uniform in its box). OFF: no prior, the "
        "part is held by its box and the node balance only. Default ON.",
    )
    ipm_injection_split: str = _param(
        "solver",
        group=_G_IPM,
        label="Split of a free node injection",
        control="select",
        choices=["solver", "generation_first"],
        depends={"algorithm": _IPM_SOLVERS},
        help="A node whose generation and load have no measurement and no prior of "
        "their own (only the balance ties them, e.g. ipm_unmeasured_part_prior off "
        "with no part measured) has a determined net injection only. solver — the "
        "split the solve ends at; generation_first — the net goes to the generation "
        "within its box, the rest to the load (an unset box is 0/0; see "
        "post_processing.split_free_injection). The state and the objective do not "
        "change. Default solver.",
    )
    ipm_merge_breakers: bool = _toggle(
        False,
        group=_G_IPM,
        label="Merge nodes joined by switches",
        help="ipm/ipm_pd only: nodes joined by active branches with a small impedance "
        "(see ipm_merge_breakers_z_ohm_per_kv) form one supernode with one V and δ "
        "(a merged transformer keeps its ratio and phase shift between its ends). "
        "The merged branches leave the network and their flow "
        "measurements are not used; the member nodes keep their other measurements "
        "and box variables, the node balances add up to the supernode balance, a "
        "member's net injection measurement measures the box variables of its node. "
        "The flows of the merged branches are recovered from the member balances. "
        "Default OFF: a switch is a branch with its X.",
    )
    # = gridstate.supernodes.DEFAULT_MERGE_Z_OHM_PER_KV (110·4e-6), kept literal
    # so that the config module imports nothing from the core.
    ipm_merge_breakers_z_ohm_per_kv: float = _param(
        4.4e-4,
        group=_G_IPM,
        label="Merge threshold |Z|, Ohm per kV",
        control="number",
        min=0.0,
        max=1.0,
        depends={"ipm_merge_breakers": True},
        help="ipm_merge_breakers: a branch is merged when |r + jx| ≤ value · Vnom Ohm "
        "(Vnom of the from node). Default 4.4e-4 = 110·min_x with min_x = 4e-6: the "
        "X the breaker normalization gives (normalize_breakers with breaker_x_pu "
        "unset). For another min_x: 110·min_x.",
    )
    ipm_merge_breakers_v_box_from: str = _param(
        "all",
        group=_G_IPM,
        label="Supernode V box: members",
        control="select",
        choices=["all", "measured"],
        depends={"ipm_merge_breakers": True},
        help="ipm_merge_breakers, ipm_pd voltage guard: the V box of a supernode is the "
        "intersection of the boxes of all its members (all) or of its members with a "
        "voltage measurement, pseudo-measurements included (measured; all members when "
        "none is measured). Default all.",
    )
    ipm_merge_breakers_unmeasured_v_box: bool = _toggle(
        False,
        group=_G_IPM,
        label="Own V box of unmeasured supernodes",
        help="ipm_merge_breakers, ipm_pd voltage guard: a supernode of several nodes "
        "without a voltage measurement gets the box ipm_merge_breakers_unmeasured_v_lo "
        "… ipm_merge_breakers_unmeasured_v_hi; the member limits are not used. "
        "Default OFF.",
    )
    ipm_merge_breakers_unmeasured_v_lo: float = _param(
        0.7,
        group=_G_IPM,
        label="Unmeasured supernode: lower V, p.u.",
        control="number",
        min=0.0,
        max=1.0,
        depends={"ipm_merge_breakers_unmeasured_v_box": True},
        help="Lower side of the V box of a supernode without a voltage measurement.",
    )
    ipm_merge_breakers_unmeasured_v_hi: float = _param(
        1.5,
        group=_G_IPM,
        label="Unmeasured supernode: upper V, p.u.",
        control="number",
        min=1.0,
        max=10.0,
        depends={"ipm_merge_breakers_unmeasured_v_box": True},
        help="Upper side of the V box of a supernode without a voltage measurement.",
    )
    ipm_hint_iterations: int = _param(
        100,
        group=_G_IPM,
        label="Convergence hints after N iterations",
        control="number",
        min=0,
        max=10000,
        help="ipm/ipm_pd: log a WARNING with convergence hints (the nodes and "
        "measurements that held the iteration back) when a solve takes more than "
        "N iterations. Non-converged solves and ipm_pd fallbacks always get the "
        "hints; 0 = only those.",
    )
    ipm_huber_threshold: str = _param(
        "fixed",
        group=_G_IPM,
        label="Huber threshold (ipm_pd)",
        control="select",
        choices=["fixed", "adaptive"],
        help="ipm_pd only (ignored by the other algorithms): fixed — c_eff = c; "
        "adaptive — c_eff = max(c, k·median|r/σ|) recomputed every iteration, which "
        "makes the estimate depend on the solver path. Default fixed.",
    )
    ipm_boxed_balance_weight_factor: float = _param(
        0.0,
        group=_G_IPM,
        label="Balance weight of boxed nodes",
        control="number",
        min=0.0,
        max=1e6,
        depends={"algorithm": _IPM_SOLVERS},
        help="Nodes whose injection range is fully set by their generation/load boxes get a "
        "balance row with variance median(σ²_data) / factor. The box carries the node's "
        "freedom; a loose balance only hides data conflicts as an imbalance. 0 — off.",
    )
    ipm_transit_balance_weight_factor: float = _param(
        0.0,
        group=_G_IPM,
        label="Balance weight of transit nodes",
        control="number",
        min=0.0,
        max=1e6,
        depends={"algorithm": _IPM_SOLVERS},
        help="Transit nodes (no exist_gen/exist_load) get a balance row with variance "
        "median(σ²_data) / factor. Their injection is known to be zero; a loose balance "
        "turns data conflicts into a fictitious injection. 0 — off.",
    )
    ipm_transit_balance_mode: str = _param(
        "soft",
        group=_G_IPM,
        label="Balance mode of transit nodes",
        control="select",
        choices=["soft", "hard"],
        depends={"algorithm": _IPM_SOLVERS},
        help="soft — the balance of a transit node (no exist_gen/exist_load) is a "
        "weighted row like the others (ipm_transit_balance_weight_factor); hard — an "
        "equality constraint to ipm_transit_balance_tol_p_mw / _q_mvar, the other "
        "balance rows stay soft. No effect when ipm_balance_mode=hard.",
    )
    ipm_transit_balance_tol_p_mw: float = _param(
        0.01,
        group=_G_IPM,
        label="Transit balance tolerance P, MW",
        control="number",
        min=1e-6,
        max=1e3,
        depends={"ipm_transit_balance_mode": "hard"},
        help="Admissible |P injection| of a transit node under the hard transit balance.",
    )
    ipm_transit_balance_tol_q_mvar: float = _param(
        0.1,
        group=_G_IPM,
        label="Transit balance tolerance Q, MVAr",
        control="number",
        min=1e-6,
        max=1e3,
        depends={"ipm_transit_balance_mode": "hard"},
        help="Admissible |Q injection| of a transit node under the hard transit balance.",
    )
    ipm_prior_sigma2_bus_equiv_pu: float = _param(
        0.01,
        group=_G_IPM,
        label="σ² prior BUS-эквив.",
        control="number",
        min=0.0,
        max=10.0,
        depends={"algorithm": _IPM_SOLVERS},
        help="default 0.01 p.u.².",
    )
    ipm_trust_region_scope: str = _param(
        "state",
        group=_G_IPM,
        label="Trust region scope",
        control="select",
        choices=["all", "state"],
        depends={"algorithm": "ipm"},
        help="Primal ipm only (with ipm_pd: its fallback solve). "
        "Coordinates whose Newton step is bounded by the trust region (0.5 p.u.). "
        "all — the whole state vector, generation/load box variables included "
        "(the previous default); state (default) — V and δ only: a box variable "
        "that has to move far no longer shrinks the V/δ step (boxes stay protected "
        "by fraction-to-boundary), fewer inner Newton iterations at the same "
        "estimate quality.",
    )

    # --- Post-processing ---
    bad_data: bool = _toggle(
        False,
        group=_G_POST,
        label="Bad-data re-pass (двухпроходный)",
        help="Classify real measurements by the residuals of the solved estimate "
        "(flip sign errors, reject broken zeros and outliers, damp Qinj), then "
        "warm re-solve. Pair immunity of consistent branch pairs and the (node, "
        "domain) coverage guard protect honest measurements. Validated on four "
        "large production models. Default OFF (changes the solution and the run "
        "time; enabled by the caller).",
    )
    bad_data_threshold: float = _param(
        10.0,
        group=_G_POST,
        label="Порог T (на σ_det)",
        control="number",
        min=1.0,
        max=100.0,
        depends={"bad_data": True},
        help="Кандидат: |z−h|/σ_det > T. Держатели глубоких ям имеют rn_det 10-15 — "
        "T>10 их пропускает.",
    )
    bad_data_sigma_cap: float = _param(
        30.0,
        group=_G_POST,
        label="Cap детекционной σ (МВт/МВАр)",
        control="number",
        min=0.0,
        max=1000.0,
        depends={"bad_data": True},
        help="σ_det = min(σ, cap): снимает маскировку конфликтов гигантской σ≈α·|z| "
        "больших потоков. Веса солвера не меняются. ≤0 — без капа.",
    )
    bad_data_flip_ratio: float = _param(
        0.33,
        group=_G_POST,
        label="γ flip-критерия",
        control="number",
        min=0.0,
        max=1.0,
        depends={"bad_data": True},
        help="flip вместо reject, если |z+h| < γ·|z−h| (относительный критерий: "
        "у ямы h ≠ −z точно).",
    )
    bad_data_damp_factor: float = _param(
        5.0,
        group=_G_POST,
        label="Демпф Qinj (σ × k)",
        control="number",
        min=1.0,
        max=100.0,
        depends={"bad_data": True},
        help="Qinj-кандидаты не отключаются, а демпфируются: variance × k². "
        "Снятие Qinj со слепого узла сажает его на мусорный pseudo-приор.",
    )
    v_refine: bool = _toggle(
        False,
        group=_G_POST,
        label="V-refine (ужесточение согласованных V)",
        help="Two-pass: tighten σ (× factor) of real V measurements consistent "
        "with the first-pass solution (|z−h|/σ < rn), then warm re-solve. Fixes a "
        "global downward V bias (the estimate sags below its own V measurements). "
        "Conflicting V measurements (a bad boundary reading) are left alone. Values "
        "and statuses are unchanged, only variances, so it cannot inject a gross "
        "error. Validated on four large production models. Default OFF (enabled "
        "by the caller).",
    )
    v_refine_rn: float = _param(
        3.0,
        group=_G_POST,
        label="Порог согласованности rn",
        control="number",
        min=1.0,
        max=100.0,
        depends={"v_refine": True},
        help="Ужесточаем V-меру, если |z−h|/σ < rn (согласована с решением). "
        "Выше порога — кандидат в грубую ошибку, оставляем рыхлой.",
    )
    v_refine_factor: float = _param(
        0.7,
        group=_G_POST,
        label="Множитель σ (factor)",
        control="number",
        min=0.05,
        max=1.0,
        depends={"v_refine": True},
        help="variance := variance · factor² (σ × factor). 0.7 is the best value "
        "across the validation models; 0.5 removes more bias but worsens the "
        "per-class maximum error on a model with a bad boundary V measurement.",
    )
    v_mirror: bool = _toggle(
        False,
        group=_G_POST,
        label="V-mirror (значение pseudo-V слепых кластеров)",
        help="Two-pass: move the pseudo-V placeholders (value=Vnom) of blind "
        "clusters without real telemetry to the median pu of their boundary of the "
        "SAME voltage class × Vnom (only nodes systematically below the boundary, "
        "see the lift gate), then warm re-solve. Fixes blind tails sagging to "
        "nominal while physically they stay at the boundary level. Only the prior "
        "value changes, σ is kept. Validated on four large production models "
        "(best case p50 −13 %, p95 −16 %). Default OFF (enabled by the caller).",
    )
    v_mirror_max_pu_dev: float = _param(
        0.25,
        group=_G_POST,
        label="Гейт границы |pu−1|",
        control="number",
        min=0.01,
        max=1.0,
        depends={"v_mirror": True},
        help="Кластер перетираем, только если median(V/Vnom) границы в пределах "
        "[1−d, 1+d]. Отбрасывает мусорную границу с диким уровнем.",
    )
    v_mirror_min_lift: float = _param(
        0.01,
        group=_G_POST,
        label="Lift-гейт (pu граница − pu узел)",
        control="number",
        min=0.0,
        max=0.5,
        depends={"v_mirror": True},
        help="A node is moved only when its solution is below the boundary of its "
        "class by more than min_lift (pu). Nodes already at the level stay put: "
        "lifting them pushes the observed network up (a model whose input carries "
        "a real operating point regresses).",
    )
    v_mirror_cross_at: bool = _toggle(
        False,
        group=_G_POST,
        label="V-mirror через АТ (cross-class)",
        help="When a blind cluster has NO boundary of its own class but has one "
        "across an active transformer (branch_type=1, tap>0), use median(pu of the "
        "solved transformer boundary)·Vnom (pu is invariant to an ideal tap). The "
        "lift/max_pu_dev gates still apply. Default OFF: the pu invariant across "
        "tap≈2 leaves a 2-4 % residual error and some models may regress; enable "
        "only after an A/B comparison on the target models.",
    )
    refine_merge: bool = _toggle(
        False,
        group=_G_POST,
        label="Слить v_refine/v_mirror/chain в один re-solve (research)",
        help="Performance mode: the v_refine, v_mirror and v_mirror_chain "
        "classifications run in turn on ONE solution (after bad_data), their plans "
        "are applied to the measurements, then ONE warm re-solve replaces three. "
        "Saves two full solves (up to −25 % wall time). The semantics change: "
        "v_mirror/chain classify the solution BEFORE the v_refine tightening (not "
        "bit-identical), so enable it only after an A/B quality check. The "
        "individual toggles are respected (a disabled stage does not take part). "
        "Default OFF.",
    )
    v_mirror_chain: bool = _toggle(
        False,
        group=_G_POST,
        label="Chain-mirror pseudo-V глубоких цепочек (research)",
        help="Two-pass: move the pseudo-V placeholders (value=Vnom) of nodes at "
        "depth d≥1 from the nearest live real V measurement (multi-source BFS over "
        "active branches of the same class, plus autotransformers ≥110 kV with "
        "v_mirror_cross_at) to (1+(pu_src−1)·decay^(d−1))·Vnom, then warm "
        "re-solve. Complements v_mirror, which covers fully blind clusters only, "
        "while nodes observed through flows alone sag to nominal (36-48 % of such "
        "nodes sit at d≥2). The v_mirror gates (max_pu_dev, min_lift) still apply. "
        "Default OFF.",
    )
    v_mirror_chain_decay: float = _param(
        0.85,
        group=_G_POST,
        label="Затухание pu к номиналу за шаг",
        control="number",
        min=0.0,
        max=1.0,
        depends={"v_mirror_chain": True},
        help="pu_target = 1 + (pu_src−1)·decay^(d−1): d=1 takes the full source pu "
        "(like a v_mirror boundary), deeper nodes decay towards Vnom. 0.85 is the "
        "best A/B value (2026-07-06) and degrades none of the validation models; "
        "1.0 (no decay) overshoots: deep nodes whose voltage physically stays near "
        "nominal are lifted by +3…7 kV (p95 +2.2 %). The decay approximates the "
        "physical voltage drop along unmeasured chains; it is not an extrapolation.",
    )
    v_mirror_chain_max_depth: int = _param(
        12,
        group=_G_POST,
        label="Максимальная глубина BFS",
        control="number",
        min=1,
        max=30,
        depends={"v_mirror_chain": True},
        help="The front stops here: with decay=0.85 the contribution at d=12 is "
        "already ~17 % of the lift; chains up to d=18 occur, but that far the "
        "nominal value is the more honest prior.",
    )
    shunt_sanity: bool = _toggle(
        False,
        group=_G_POST,
        label="Shunt-sanity try-off/flip (research)",
        help="Orchestrated BY contract.run (not a pipeline step): after the base "
        "run, active shunts on nodes with a V mismatch |z−h| > v_frac·Vnom are "
        "tried off and flipped with a FULL pipeline re-run on a copy of the input; "
        "a variant is accepted ONLY when Σrn² drops by more than gate_drop. Catches "
        "reactor records that are defective in behaviour (statically "
        "indistinguishable from honest ones). Expensive: (1 + 2·candidates) full "
        "runs. Research: it edits the network from measurement statistics, so on "
        "live telemetry it may flicker between snapshots; for a production fix an "
        "offline data audit is preferable. Validation (2026-07-06, four large "
        "models): dVmax −40.7 % on one model, the others bit-identical.",
    )
    shunt_sanity_v_frac: float = _param(
        0.012,
        group=_G_POST,
        label="Порог V-невязки кандидата (доля Vnom)",
        control="number",
        min=0.001,
        max=0.2,
        depends={"shunt_sanity": True},
        help="Кандидат — шунт-узел с node-V-мерой |z−h| > v_frac·Vnom.",
    )
    shunt_sanity_gate_drop: float = _param(
        5.0,
        group=_G_POST,
        label="Гейт принятия ΔΣrn²",
        control="number",
        min=0.0,
        max=1e6,
        depends={"shunt_sanity": True},
        help="Правка принимается, только если Σrn² падает больше чем на gate_drop.",
    )
    shunt_sanity_max_candidates: int = _param(
        6,
        group=_G_POST,
        label="Максимум кандидатов",
        control="number",
        min=1,
        max=64,
        depends={"shunt_sanity": True},
        help="Кап числа кандидатов (каждый стоит до двух warm re-solve).",
    )
    anti_overshoot: bool = _toggle(
        True,
        group=_G_POST,
        label="Anti-overshoot уточнение",
        help="refine_anti_overshoot со само-валидацией: гасит нефизичный overshoot V "
        "на слабонаблюдаемых radial-узлах; принимает ТОЛЬКО если max(V/Vnom)↓, "
        "иначе откат. Безопасен по построению (не может ухудшить).",
    )
    anti_overshoot_ceiling: float = _param(
        1.15,
        group=_G_POST,
        label="Потолок V/Vnom",
        control="number",
        min=1.0,
        max=1.5,
        depends={"anti_overshoot": True},
        help="Узлы выше этого порога без real-V-меры зажимаются. default 1.15.",
    )
    reconcile_balance: bool = _toggle(
        True,
        group=_G_POST,
        label="Закрыть узловой небаланс оценок",
        help="reconcile_node_balance: финализировать разнесение gen/load — "
        "слить остаток inj_calc − (gen−load) по разметке узла. Выход SE "
        "становится согласованным режимом (вход PF, промоут). V/δ не задеты.",
    )
    reconcile_respect_bounds: bool = _toggle(
        False,
        group=_G_POST,
        label="Reconcile уважает границы",
        help="The residual split is clipped to load/gen_*_min/max (transit → 0), so "
        "the soft balance residual does not fabricate non-physical negative loads "
        "(a consistent operating point never violates the load minimum pn_min). "
        "The unclosed part goes to stats sum_unclosed_p_mw. Default OFF (previous "
        "behaviour).",
    )

    # --- Validation ---

    def __post_init__(self) -> None:
        if self.kkt_solver == "cholmod":  # the former name, still in saved configurations
            object.__setattr__(self, "kkt_solver", "cholesky")
        self.validate()

    @classmethod
    def no_extras(cls, **overrides: Any) -> PipelineConfig:
        """Configuration without the extras: the objective is the plain weighted sum of squares.

        Everything the pipeline adds on top of the given data and variances is
        switched off: the robust weights (Huber), the post-solve passes
        (bad data, V refine, V mirrors, refine merge, anti-overshoot, shunt
        sanity), the variance adjustments (QUESTIONABLE multiplier, Q-loss
        filter, V range filter, load box widening, gen-V calibration, flow sigma
        floor), the injection releases, the V mirror across unit-ratio links,
        the built-in pseudo-measurements and the prior of the unmeasured
        injection part (``ipm_injection_roles``). External variances are final
        (``external_sigma2="final"``); external pseudo-measurements are still
        added. The data validity checks stay on (bad quality, dead V sensors,
        inconsistent P signs).

        The algorithm, the balance modes, the voltage guard and the boxes are the
        statement of the problem and are left to the caller: the preset works
        with any ``algorithm`` (wls / ipm / ipm_pd). ``overrides`` are applied
        on top.
        """
        values: dict[str, Any] = {
            "huber_c": 0.0,
            "bad_data": False,
            "v_refine": False,
            "v_mirror": False,
            "v_mirror_chain": False,
            "refine_merge": False,
            "anti_overshoot": False,
            "shunt_sanity": False,
            "external_sigma2": "final",
            "questionable_sigma2_multiplier": 1.0,
            "q_loss_filter": "off",
            "apply_voltage_range_filter": False,
            "widen_generation_only_injections": False,
            "apply_gen_v_calibration": False,
            "flow_sigma_floor_kv_frac": None,
            "release_load_only_injections": False,
            "relax_generation_min_to_injection": False,
            "mirror_voltage_unit_tap": False,
            "add_pseudo": False,
            "ipm_unmeasured_part_prior": False,
        }
        values.update(overrides)
        return cls(**values)

    def validate(self) -> None:
        """Check every value against the ``choices`` / ``min`` / ``max`` of its metadata.

        Runs on construction (also for ``dataclasses.replace``) and again at the
        start of :func:`gridstate.pipeline.run`, so an out-of-range value fails
        before any preprocessing instead of deep inside the solver. A subclass
        field redeclared with a bare default is checked against the metadata of
        the base declaration; fields without metadata are not checked. ``None``
        is accepted where the field type allows it (an optional knob that is
        switched off or automatic).

        Raises:
            ValueError: listing every invalid field.
        """
        problems: list[str] = []
        for f in fields(self):
            md = _effective_metadata(f)
            value = getattr(self, f.name)
            choices = md.get("choices")
            lo, hi = md.get("min"), md.get("max")
            if choices is None and lo is None and hi is None:
                continue
            if value is None:
                if "None" not in str(f.type):
                    problems.append(f"{f.name}=None is not allowed")
                continue
            if choices is not None:
                if value not in choices:
                    problems.append(f"{f.name}={value!r} is not one of {choices}")
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                problems.append(f"{f.name}={value!r} is not a number")
            elif math.isnan(value):
                problems.append(f"{f.name}=nan is not a number")
            elif lo is not None and value < lo:
                problems.append(f"{f.name}={value!r} is below the minimum {lo!r}")
            elif hi is not None and value > hi:
                problems.append(f"{f.name}={value!r} is above the maximum {hi!r}")
        for lo_name, hi_name in (
            ("ipm_voltage_guard_lo_fallback", "ipm_voltage_guard_hi_fallback"),
            ("ipm_voltage_guard_unset_lo", "ipm_voltage_guard_unset_hi"),
            ("ipm_merge_breakers_unmeasured_v_lo", "ipm_merge_breakers_unmeasured_v_hi"),
        ):
            lo, hi = getattr(self, lo_name), getattr(self, hi_name)
            if isinstance(lo, numbers.Real) and isinstance(hi, numbers.Real) and lo >= hi:
                problems.append(f"{lo_name}={lo!r} is not below {hi_name}={hi!r}")
        if getattr(self, "ipm_measurement_bounds", False) and self.algorithm != "ipm_pd":
            problems.append("ipm_measurement_bounds requires algorithm='ipm_pd'")
        if getattr(self, "ipm_injection_roles", False) and self.algorithm not in (
            "ipm",
            "ipm_pd",
        ):
            problems.append("ipm_injection_roles requires algorithm='ipm' or 'ipm_pd'")
        if getattr(self, "ipm_merge_breakers", False) and self.algorithm not in ("ipm", "ipm_pd"):
            problems.append("ipm_merge_breakers requires algorithm='ipm' or 'ipm_pd'")
        if problems:
            raise ValueError(f"invalid {type(self).__name__}: " + "; ".join(problems))


#: UI metadata of the base declarations, by field name.
_BASE_METADATA: dict[str, dict[str, Any]] = {
    f.name: dict(f.metadata) for f in fields(PipelineConfig)
}


def _effective_metadata(f: Field[Any]) -> dict[str, Any]:
    """UI metadata of a config field.

    A subclass that redeclares a field with a bare default (to change the
    default) drops its metadata; the base declaration's metadata then applies,
    for the manifest and for the validation alike.
    """
    return dict(f.metadata) or dict(_BASE_METADATA.get(f.name, {}))

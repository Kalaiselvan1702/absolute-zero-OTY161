"""Closed-loop rolling-horizon resource optimization driver (Phase 7.3).

Executes sequential receding-horizon re-optimization on top of the Phase 7.1
checkpoint-advancement primitives (`prepare_stage1_checkpoint`,
`project_causal_decision_checkpoint`, `advance_checkpoint_one_step`) and the
Phase 7.2 optimization pipeline (`generate_candidate_plans`,
`evaluate_candidates`, `rank_evaluated_candidates`), preserving strict causal
isolation between the factual world state and counterfactual planning views.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.dispatch import (
    DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
    DispatchConfig,
    DispatchPlan,
    HoldIdleDispatchPolicy,
    NearestFeasibleDispatchPolicy,
    RiskAwareDispatchPolicy,
    is_solo_action_burnout_feasible,
)
from fireline.agents.suppression import resolve_cell_suppression_interval
from fireline.optimization.strategic import (
    StrategicContainmentAssessment,
    StrategicPlanConfig,
    assess_strategic_containment,
    evaluate_wind_shift_strategic_impact,
)
from fireline.optimization.resource_demand import (
    ResourceDemandAssessment,
    ResourceDemandConfig,
    estimate_incident_resource_demand,
    should_recalculate_demand,
)
from fireline.optimization.extinction_contracts import (
    IncidentTerminalStatus,
    UnifiedExtinctionDecision,
)
from fireline.optimization.extinction_coordinator import (
    CoordinatorStepContext,
    ExtinctionCoordinatorConfig,
    classify_incident_terminal_status,
    coordinate_extinction_step,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.scenarios import ScenarioSpec
from fireline.contracts.weather_continuity import (
    WeatherContinuationPolicy,
    WeatherMissingReport,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    summarize_weather_coverage,
    weather_timeline_from_dataset,
)
from fireline.optimization._identity import (
    compute_dataset_identity,
    compute_full_checkpoint_state_digest,
)
from fireline.optimization.candidate_gen import generate_candidate_plans
from fireline.optimization.contracts import (
    AssetCatalogueMismatchRankingError,
    CandidateEvaluationRecord,
    CandidateGenerationResult,
    CandidateGenConfig,
    CandidatePlanSpec,
    CandidateRankingResult,
    ConfirmatoryInferenceStatus,
    ContainmentStatus,
    EvaluationBatchResult,
    EvaluationConfig,
    ExcludedCandidateRecord,
    IncompleteBatchRankingError,
    MandatoryBaselineRankingError,
    RankedCandidateRecord,
    RankingCompletenessStatus,
    RankingConfig,
    compute_asset_catalogue_digest,
    compute_grid_identity,
    resolve_asset_catalogue_provenance_label,
)
from fireline.optimization.evaluator import evaluate_candidates
from fireline.optimization.objectives import evaluate_exposed_asset_ids
from fireline.optimization.ranking import rank_evaluated_candidates
from fireline.prediction.assets import AssetDataset
from fireline.simulation.checkpoint import (
    ASSET_EXPOSURE_EVALUATED,
    ASSET_EXPOSURE_UNAVAILABLE,
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
    freeze_nested,
)
from fireline.simulation.engine import (
    SimulationResult,
    _resolve_interval_weather,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.simulation.events import CompletionReason
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.spread_base import SpreadModel
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.state import (
    HARD_MAX_OPERATIONAL_HORIZON_STEPS,
    CellState,
    SimulationConfig,
)


class RollingHorizonErrorPolicy(str, Enum):
    """Explicit recovery policy when an optimization step yields an incomplete/rejected batch."""

    FAIL_CLOSED = "FAIL_CLOSED"
    EXPLORATORY_FALLBACK = "EXPLORATORY_FALLBACK"
    BASELINE_FALLBACK = "BASELINE_FALLBACK"


class RollingHorizonStepMode(str, Enum):
    """How the dispatch decision at a single factual step was obtained."""

    OPTIMIZED = "OPTIMIZED"
    EXPLORATORY_RANKED = "EXPLORATORY_RANKED"
    TRIVIAL_SINGLE_CANDIDATE = "TRIVIAL_SINGLE_CANDIDATE"
    NO_ACTIVE_FIRE_IDLE_STEP = "NO_ACTIVE_FIRE_IDLE_STEP"
    STRIDE_FOLLOW_ON = "STRIDE_FOLLOW_ON"
    FALLBACK_BASELINE = "FALLBACK_BASELINE"


_ROLLING_HORIZON_LIMITATIONS: tuple[str, ...] = (
    "RECEDING_HORIZON_HEURISTIC_NOT_GLOBAL_OPTIMALITY: each step optimizes only over a finite lookahead window using bounded first-step candidates and nearest-feasible continuation.",
    "NOT_OPERATIONAL_FIELD_CERTIFICATION: results are software simulation outputs only and are NOT validated against observed Ooty/Nilgiris wildfires.",
    "SINGLE_TRAJECTORY_COMPARISON_DESCRIPTIVE_ONLY: baseline-vs-rolling-horizon comparisons on a single factual trajectory do not establish statistical significance.",
)

_IMMUTABLE_STEP_ARTIFACT_TYPES: tuple[type[Any], ...] = (
    CandidateGenerationResult,
    EvaluationBatchResult,
    CandidateRankingResult,
    CandidatePlanSpec,
    CandidateEvaluationRecord,
    RankedCandidateRecord,
    ExcludedCandidateRecord,
    SimulationCheckpoint,
)


def _freeze_step_artifact(value: Any) -> Any:
    """Freeze step artifact containers without deepcopying frozen Phase 7.2 results."""
    if isinstance(value, _IMMUTABLE_STEP_ARTIFACT_TYPES):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_step_artifact(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_step_artifact(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze_step_artifact(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_step_artifact(v) for v in value)
    if isinstance(value, np.ndarray):
        arr = np.array(value, copy=True)
        arr.setflags(write=False)
        return arr
    return freeze_nested(value)


def _validate_initial_factual_checkpoint(
    initial_checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    caller_name: str,
) -> None:
    """Validate an externally supplied initial factual POST_STEP checkpoint before execution."""
    if not isinstance(initial_checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"initial_checkpoint must be SimulationCheckpoint, got {type(initial_checkpoint).__name__}."
        )
    if initial_checkpoint.boundary != CheckpointBoundary.POST_STEP:
        raise ValueError(
            "initial_checkpoint must have boundary=CheckpointBoundary.POST_STEP "
            f"(got {initial_checkpoint.boundary.value})."
        )
    if not initial_checkpoint.history_retained:
        raise ValueError(
            "initial_checkpoint must be captured with retain_history=True so the final "
            "SimulationResult preserves full snapshot and event history."
        )
    if initial_checkpoint.causal_mode == CausalMode.CAUSAL_ONLY:
        raise ValueError(
            "initial_checkpoint must not have causal_mode=CausalMode.CAUSAL_ONLY because "
            "pending_ignitions_by_step is stripped and factual scheduled ignitions cannot be "
            "preserved; capture the initial factual checkpoint with causal_only=False "
            "(CausalMode.ORACLE_HINDSIGHT_BOUND)."
        )
    if initial_checkpoint.controller_snapshot is None:
        raise ValueError(
            f"{caller_name} requires agents to be enabled (controller_snapshot present)."
        )
    if initial_checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"initial_checkpoint shape {initial_checkpoint.current_state.shape} != "
            f"dataset grid {dataset.grid.shape}."
        )


@dataclass(frozen=True)
class RollingHorizonConfig:
    """Immutable configuration governing Phase 7.3 closed-loop rolling-horizon execution."""

    lookahead_steps: int = 6
    replan_interval_steps: int = 1
    candidate_gen_config: CandidateGenConfig | None = None
    evaluation_config: EvaluationConfig | None = None
    ranking_config: RankingConfig | None = None
    error_policy: RollingHorizonErrorPolicy = RollingHorizonErrorPolicy.FAIL_CLOSED
    follow_on_stride_policy_mode: str = "nearest_feasible"
    short_circuit_trivial_single_candidate: bool = True
    retain_step_checkpoints: bool = False
    retain_step_optimization_artifacts: bool = False
    replan_on_wind_shift: bool = False
    wind_shift_angle_threshold_deg: float = 35.0
    wind_shift_speed_delta_m_s: float = 1.5
    strategic_layer_enabled: bool = False
    strategic_horizon_steps: int = 18
    separate_baseline_anchors: bool = False
    defer_empty_wind_shift_replan: bool = False
    estimate_resource_demand: bool = True
    resource_demand_config: ResourceDemandConfig | None = None
    schedule_logistics: bool = True
    adaptive_multi_agent_mode: bool = False
    coordinator_config: ExtinctionCoordinatorConfig | None = None
    weather_timeline: WeatherTimeline | None = None
    weather_continuation_policy: WeatherContinuationPolicy | None = None
    max_operational_horizon_steps: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.lookahead_steps, bool) or not isinstance(self.lookahead_steps, int):
            raise TypeError("lookahead_steps must be an int >= 1.")
        if self.lookahead_steps < 1:
            raise ValueError(f"lookahead_steps must be >= 1, got {self.lookahead_steps}.")
        if isinstance(self.replan_interval_steps, bool) or not isinstance(
            self.replan_interval_steps, int
        ):
            raise TypeError("replan_interval_steps must be an int >= 1.")
        if self.replan_interval_steps < 1:
            raise ValueError(
                f"replan_interval_steps must be >= 1, got {self.replan_interval_steps}."
            )
        if not isinstance(self.error_policy, RollingHorizonErrorPolicy):
            object.__setattr__(
                self,
                "error_policy",
                RollingHorizonErrorPolicy(self.error_policy),
            )
        if self.follow_on_stride_policy_mode not in ("nearest_feasible", "hold_idle", "risk_aware"):
            raise ValueError(
                "follow_on_stride_policy_mode must be 'nearest_feasible', 'hold_idle', or 'risk_aware', "
                f"got {self.follow_on_stride_policy_mode!r}."
            )
        if not math.isfinite(self.wind_shift_angle_threshold_deg) or not (
            0.0 < self.wind_shift_angle_threshold_deg <= 180.0
        ):
            raise ValueError(
                "wind_shift_angle_threshold_deg must be finite and in (0, 180], "
                f"got {self.wind_shift_angle_threshold_deg!r}."
            )
        if not math.isfinite(self.wind_shift_speed_delta_m_s) or self.wind_shift_speed_delta_m_s <= 0.0:
            raise ValueError(
                "wind_shift_speed_delta_m_s must be finite and > 0, "
                f"got {self.wind_shift_speed_delta_m_s!r}."
            )
        if isinstance(self.strategic_horizon_steps, bool) or self.strategic_horizon_steps < 1:
            raise ValueError(
                f"strategic_horizon_steps must be an int >= 1, got {self.strategic_horizon_steps!r}."
            )
        if self.evaluation_config is not None:
            if not isinstance(self.evaluation_config, EvaluationConfig):
                raise TypeError("evaluation_config must be EvaluationConfig or None.")
            if self.evaluation_config.causal_mode != CausalMode.CAUSAL_ONLY:
                raise ValueError(
                    "Rolling-horizon counterfactual evaluation requires causal_mode=CausalMode.CAUSAL_ONLY."
                )
            if self.evaluation_config.rollout_horizon_steps != self.lookahead_steps:
                raise ValueError(
                    "Conflicting lookahead configuration: "
                    f"EvaluationConfig.rollout_horizon_steps ({self.evaluation_config.rollout_horizon_steps}) "
                    f"!= RollingHorizonConfig.lookahead_steps ({self.lookahead_steps}). "
                    "Set both to the same value (end-of-horizon clamping is applied automatically) "
                    "or omit evaluation_config."
                )
        if self.candidate_gen_config is not None and not isinstance(
            self.candidate_gen_config, CandidateGenConfig
        ):
            raise TypeError("candidate_gen_config must be CandidateGenConfig or None.")
        if self.ranking_config is not None and not isinstance(self.ranking_config, RankingConfig):
            raise TypeError("ranking_config must be RankingConfig or None.")
        if self.resource_demand_config is not None and not isinstance(
            self.resource_demand_config, ResourceDemandConfig
        ):
            raise TypeError("resource_demand_config must be ResourceDemandConfig or None.")
        if self.coordinator_config is not None and not isinstance(
            self.coordinator_config, ExtinctionCoordinatorConfig
        ):
            raise TypeError("coordinator_config must be ExtinctionCoordinatorConfig or None.")
        if self.weather_timeline is not None and not isinstance(
            self.weather_timeline, WeatherTimeline
        ):
            raise TypeError("weather_timeline must be WeatherTimeline or None.")
        if self.weather_continuation_policy is not None and not isinstance(
            self.weather_continuation_policy, WeatherContinuationPolicy
        ):
            object.__setattr__(
                self,
                "weather_continuation_policy",
                WeatherContinuationPolicy(self.weather_continuation_policy),
            )
        if self.max_operational_horizon_steps is not None:
            if (
                isinstance(self.max_operational_horizon_steps, bool)
                or not isinstance(self.max_operational_horizon_steps, int)
                or self.max_operational_horizon_steps < 1
                or self.max_operational_horizon_steps > HARD_MAX_OPERATIONAL_HORIZON_STEPS
            ):
                raise ValueError(
                    "max_operational_horizon_steps must be an int in "
                    f"[1, {HARD_MAX_OPERATIONAL_HORIZON_STEPS}], got {self.max_operational_horizon_steps!r}."
                )


@dataclass(frozen=True)
class RollingHorizonStepRecord:
    """Immutable per-step audit record for one closed-loop rolling-horizon decision interval."""

    step: int
    elapsed_start_minutes: int
    remaining_horizon_steps: int
    effective_lookahead_steps: int
    lookahead_truncated_at_horizon: bool
    decision_checkpoint_digest: str
    decision_full_checkpoint_state_digest: str
    decision_causal_mode: CausalMode
    step_mode: RollingHorizonStepMode
    burning_cells_at_step_start: int
    selected_candidate_id: str | None
    selected_decisions_count: int
    assigned_unit_ids: tuple[str, ...]
    assigned_targets: tuple[tuple[int, int], ...]
    candidates_generated_count: int
    rollout_calls_executed: int
    batch_completeness: RankingCompletenessStatus | None
    confirmatory_inference: ConfirmatoryInferenceStatus | None
    official_ranking_eligible: bool | None
    used_fallback: bool
    fallback_reason: str | None
    step_wall_time_ms: float
    warnings: tuple[str, ...] = ()
    strategic_assessment_summary: Mapping[str, Any] | None = None
    wind_shift_strategic_impact: Mapping[str, Any] | None = None
    selection_basis: str | None = None
    marginal_spread_saved_ha: float | None = None
    resource_demand_summary: Mapping[str, Any] | None = None
    terminal_status: IncidentTerminalStatus | None = None
    replan_trigger_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RollingHorizonResult:
    """Complete immutable output of one Phase 7.3 rolling-horizon run."""

    simulation_result: SimulationResult
    rolling_config: RollingHorizonConfig
    dataset_identity: str
    grid_identity: str
    initial_full_checkpoint_state_digest: str
    final_full_checkpoint_state_digest: str
    asset_catalogue_digest: str | None
    asset_provenance_kind: str
    step_records: tuple[RollingHorizonStepRecord, ...]
    total_rollout_calls_executed: int
    optimization_steps_executed: int
    fallback_steps_count: int
    total_wall_time_ms: float
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = _ROLLING_HORIZON_LIMITATIONS
    retained_factual_checkpoints: tuple[SimulationCheckpoint, ...] = ()
    retained_decision_checkpoints: tuple[SimulationCheckpoint, ...] = ()
    retained_step_artifacts: tuple[Mapping[str, Any], ...] = ()
    wind_shift_replans_count: int = 0
    latest_resource_demand: ResourceDemandAssessment | None = None
    resource_demand_history: tuple[Mapping[str, Any], ...] = ()
    latest_extinction_decision: UnifiedExtinctionDecision | None = None
    extinction_decision_history: tuple[Mapping[str, Any], ...] = ()
    weather_missing_report: WeatherMissingReport | None = None
    weather_continuation_policy_used: WeatherContinuationPolicy | None = None
    operational_horizon_steps: int | None = None
    weather_resolution_summary: tuple[Mapping[str, Any], ...] = ()
    terminal_status: IncidentTerminalStatus | None = None
    latest_coordinator_context: CoordinatorStepContext | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_records", tuple(self.step_records))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(
            self,
            "retained_factual_checkpoints",
            tuple(self.retained_factual_checkpoints),
        )
        object.__setattr__(
            self,
            "retained_decision_checkpoints",
            tuple(self.retained_decision_checkpoints),
        )
        object.__setattr__(
            self,
            "retained_step_artifacts",
            tuple(_freeze_step_artifact(dict(a)) for a in self.retained_step_artifacts),
        )
        object.__setattr__(
            self,
            "resource_demand_history",
            tuple(_freeze_step_artifact(dict(d)) for d in self.resource_demand_history),
        )
        object.__setattr__(
            self,
            "extinction_decision_history",
            tuple(_freeze_step_artifact(dict(d)) for d in self.extinction_decision_history),
        )
        object.__setattr__(
            self,
            "weather_resolution_summary",
            tuple(_freeze_step_artifact(dict(w)) for w in self.weather_resolution_summary),
        )


@dataclass(frozen=True)
class StrategyTrajectorySummary:
    """Comparable factual-trajectory metrics for one dispatch strategy from identical initial state."""

    strategy_name: str
    simulation_id: str
    steps_executed: int
    completion_reason: CompletionReason
    containment_status: ContainmentStatus
    containment_time_minutes: float | None
    burned_area_ha: float
    burning_area_ha: float
    suppressed_area_ha: float
    ever_ignited_area_ha: float
    capacity_consumed_units: float
    total_travel_distance_m: float
    targets_suppressed_count: int
    asset_exposure_status: str
    exposed_asset_ids: tuple[str, ...]
    exposed_assets_count: int
    exposed_asset_criticality_sum: float


@dataclass(frozen=True)
class RollingHorizonComparisonResult:
    """Paired trajectory comparison across hold-idle, nearest-feasible, and rolling-horizon."""

    initial_full_checkpoint_state_digest: str
    dataset_identity: str
    grid_identity: str
    seed: int
    horizon_steps: int
    step_indexed_crn: bool
    hold_idle_summary: StrategyTrajectorySummary
    nearest_feasible_summary: StrategyTrajectorySummary
    rolling_horizon_summary: StrategyTrajectorySummary
    hold_idle_result: SimulationResult
    nearest_feasible_result: SimulationResult
    rolling_horizon_result: RollingHorizonResult
    limitations: tuple[str, ...] = _ROLLING_HORIZON_LIMITATIONS


def _extract_trajectory_summary(
    strategy_name: str,
    sim_res: SimulationResult,
    initial_ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    forbid_synthetic_assets: bool = False,
) -> StrategyTrajectorySummary:
    grid = dataset.grid
    m = sim_res.metrics
    early_stop = bool(sim_res.config.early_stop)
    if sim_res.metrics.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE:
        if early_stop and sim_res.metrics.steps_executed > 0:
            c_status = ContainmentStatus.CONTAINED_WITHIN_HORIZON
            c_time: float | None = float(sim_res.final_state.elapsed_minutes)
        else:
            c_status = ContainmentStatus.NOT_DETERMINABLE
            c_time = None
    elif sim_res.final_state.burning_count > 0:
        c_status = ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON
        c_time = None
    elif early_stop:
        c_status = ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON
        c_time = None
    else:
        c_status = ContainmentStatus.NOT_DETERMINABLE
        c_time = None

    # Reconstruct ever_ignited_mask from snapshots (or initial + final burned/burning/suppressed).
    ever_mask = np.array(initial_ckpt.ever_ignited_mask, dtype=bool, copy=True)
    for snap in sim_res.snapshots:
        cs = snap.cell_state
        ever_mask |= (cs == int(CellState.BURNING)) | (cs == int(CellState.BURNED)) | (
            cs == int(CellState.SUPPRESSED)
        )
    cs_final = sim_res.final_state.cell_state
    ever_mask |= (
        (cs_final == int(CellState.BURNING))
        | (cs_final == int(CellState.BURNED))
        | (cs_final == int(CellState.SUPPRESSED))
    )
    ever_area_ha = float(int(ever_mask.sum())) * grid.cell_area_ha

    start_dist = 0.0
    if initial_ckpt.controller_snapshot is not None:
        start_dist = math.fsum(
            float(st.accumulated_travel_distance_m)
            for st in initial_ckpt.controller_snapshot.states.values()
        )
    end_dist = math.fsum(
        float(st.accumulated_travel_distance_m) for st in sim_res.final_agent_states.values()
    )
    travel_dist_m = max(0.0, end_dist - start_dist)

    if assets is None:
        exp_status = ASSET_EXPOSURE_UNAVAILABLE
        exp_ids: tuple[str, ...] = ()
        exp_cnt = 0
        exp_crit = 0.0
    else:
        is_synth = assets.provenance.is_synthetic or any(
            r.provenance.is_synthetic for r in assets.records
        )
        if forbid_synthetic_assets and is_synth:
            exp_status = ASSET_EXPOSURE_UNAVAILABLE
            exp_ids = ()
            exp_cnt = 0
            exp_crit = 0.0
        else:
            exp_set = evaluate_exposed_asset_ids(
                assets,
                ever_mask,
                grid,
                forbid_synthetic_assets=forbid_synthetic_assets,
            )
            exp_status = ASSET_EXPOSURE_EVALUATED
            exp_ids = tuple(sorted(exp_set))
            exp_cnt = len(exp_ids)
            exp_crit = math.fsum(
                float(r.priority_criticality) for r in assets.records if r.asset_id in exp_set
            )

    return StrategyTrajectorySummary(
        strategy_name=strategy_name,
        simulation_id=sim_res.simulation_id,
        steps_executed=m.steps_executed,
        completion_reason=m.completion_reason,
        containment_status=c_status,
        containment_time_minutes=c_time,
        burned_area_ha=float(m.simulated_burned_area_ha),
        burning_area_ha=float(m.burning_cells) * grid.cell_area_ha,
        suppressed_area_ha=float(m.simulated_suppressed_area_ha),
        ever_ignited_area_ha=ever_area_ha,
        capacity_consumed_units=float(m.suppression_capacity_consumed_units),
        total_travel_distance_m=travel_dist_m,
        targets_suppressed_count=int(m.targets_suppressed_count),
        asset_exposure_status=exp_status,
        exposed_asset_ids=exp_ids,
        exposed_assets_count=exp_cnt,
        exposed_asset_criticality_sum=exp_crit,
    )


def _is_plan_burnout_feasible(
    plan: DispatchPlan,
    decision_ckpt: SimulationCheckpoint,
) -> bool:
    """Validate that every assignment in `plan` can finish suppression before burnout."""
    if not plan.decisions:
        return True
    assert decision_ckpt.controller_snapshot is not None
    assert decision_ckpt.prepared_pre_dispatch is not None
    ctrl = decision_ckpt.controller_snapshot
    prep = decision_ckpt.prepared_pre_dispatch
    dcfg = ctrl.config.dispatch
    max_per_target = dcfg.max_units_per_target if dcfg.allow_multi_unit_same_target else 1
    req_map = prep.req_effort_dict()
    bmap = prep.burnout_dict()
    elapsed_start = float(prep.elapsed_start)
    dt_min = float(prep.dt_minutes)

    if not (dcfg.allow_multi_unit_same_target and max_per_target >= 2):
        for dec in plan.decisions:
            u = ctrl.states[dec.unit_id]
            fc = dec.target.fire_cell
            req_e = float(req_map.get(fc, 0.0))
            cur_e = float(ctrl.suppression_effort[fc[0], fc[1]])
            rem_e = max(0.0, req_e - cur_e)
            if not is_solo_action_burnout_feasible(
                elapsed_minutes=elapsed_start,
                eta_minutes=float(dec.route.estimated_travel_minutes),
                remaining_effort_units=rem_e,
                remaining_capacity_units=float(u.remaining_capacity_units),
                suppression_rate_units_per_min=float(u.suppression_rate_units_per_min),
                suppression_effectiveness=float(u.suppression_effectiveness),
                burnout_elapsed_minutes=bmap.get(fc),
                safety_margin_min=DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
            ):
                return False
        return True

    # Cooperative multi-unit mode: check per-target coalition completion before burnout.
    by_target: dict[tuple[int, int], list[Any]] = {}
    for dec in plan.decisions:
        by_target.setdefault(dec.target.fire_cell, []).append(dec)
    for fc, decs in by_target.items():
        req_e = float(req_map.get(fc, 0.0))
        cur_e = float(ctrl.suppression_effort[fc[0], fc[1]])
        bt = bmap.get(fc)
        min_eta = min(float(d.route.estimated_travel_minutes) for d in decs)
        eval_end = (
            max(elapsed_start + dt_min, float(bt) + 1e-9)
            if (bt is not None and math.isfinite(bt))
            else elapsed_start + max(dt_min, min_eta + dt_min)
        )
        windows = [
            (
                replace(ctrl.states[d.unit_id], assigned_target=d.target),
                elapsed_start + float(d.route.estimated_travel_minutes),
            )
            for d in sorted(decs, key=lambda x: (x.route.estimated_travel_minutes, x.unit_id))
        ]
        _, _, supp_ok, _ = resolve_cell_suppression_interval(
            windows,
            current_cell_effort_units=cur_e,
            required_effort_units=req_e,
            step=int(prep.step),
            interval_end_minutes=eval_end,
            burnout_elapsed_minutes=bt,
        )
        if not supp_ok:
            return False
    return True


def select_containment_candidate(
    rank_res: CandidateRankingResult,
    cand_by_id: Mapping[str, CandidatePlanSpec],
    decision_ckpt: SimulationCheckpoint,
    *,
    strategic_assessment: StrategicContainmentAssessment | None = None,
    separate_baseline_anchors: bool = True,
) -> tuple[str, str, float | None]:
    """Select an operational dispatch candidate with baseline-anchor separation.

    Mandatory comparison anchors remain in `rank_res` for reporting. Anchor B
    (`nearest_feasible`) is excluded from operational selection whenever it is
    not burnout-feasible, and never overrides a feasible operational candidate
    with equal or better expected containment outcome.

    Returns:
        (selected_candidate_id, selection_basis, marginal_spread_saved_ha_vs_hold)
    """
    hold_rc = next(
        (rc for rc in rank_res.ranked_candidates if "no_new_dispatch" in rc.mandatory_anchor_roles),
        None,
    )
    hold_new_ha = float(hold_rc.statistical_summary.new_ignited_area_ha.mean) if hold_rc else None
    down_map = (
        strategic_assessment.downstream_spread_by_cell
        if strategic_assessment is not None
        else {}
    )

    eligible: list[tuple[tuple[float, float, float, float, float, int, str], str, bool, float, float]] = []
    for rc in rank_res.ranked_candidates:
        cid = rc.candidate_id
        plan = cand_by_id[cid].dispatch_plan
        is_hold = "no_new_dispatch" in rc.mandatory_anchor_roles
        is_nearest_anchor = "nearest_feasible" in rc.mandatory_anchor_roles and not is_hold
        feasible = True if is_hold else _is_plan_burnout_feasible(plan, decision_ckpt)
        if separate_baseline_anchors and not is_hold and not feasible:
            # Infeasible baseline reference (e.g. Anchor B) stays in rank_res but is never selected.
            continue
        ss = rc.statistical_summary
        new_ha = float(ss.new_ignited_area_ha.mean)
        res_active = float(ss.final_active_burning_area_ha.mean)
        cap_used = float(ss.capacity_consumed_units.mean) if ss.capacity_consumed_units else 0.0
        travel_m = float(ss.travel_distance_m.mean) if ss.travel_distance_m else 0.0
        strat_cov = math.fsum(float(down_map.get(d.target.fire_cell, 0.0)) for d in plan.decisions)
        # Containment-first lexicographic key (zero arbitrary tuned weights):
        # 1. Minimize expected new_ignited_area_ha (maximize marginal spread reduction vs Hold)
        # 2. Break 6-step tactical ties by longer-horizon strategic downstream spread covered
        # 3. Minimize residual active burning area
        # 4. Operational cost tie-breakers (capacity, travel)
        # 5. Prefer non-anchor operational candidate over Anchor B on exact ties
        key = (
            round(new_ha, 6),
            -round(strat_cov, 6),
            round(res_active, 6),
            round(cap_used, 6),
            round(travel_m, 3),
            1 if is_nearest_anchor else 0,
            cid,
        )
        eligible.append((key, cid, is_hold, new_ha, strat_cov))

    if not eligible:
        fallback_cid = hold_rc.candidate_id if hold_rc is not None else rank_res.ranked_candidates[0].candidate_id
        return fallback_cid, "FALLBACK_NO_FEASIBLE_OPERATIONAL_CANDIDATE", 0.0

    eligible.sort(key=lambda item: item[0])
    _, best_cid, best_is_hold, best_new_ha, best_strat_cov = eligible[0]
    marg_saved = (hold_new_ha - best_new_ha) if hold_new_ha is not None else None

    if best_is_hold:
        return best_cid, "HOLD_NO_POSITIVE_MARGINAL_BENEFIT", 0.0
    if hold_new_ha is not None and best_new_ha > hold_new_ha + 1e-6 and hold_rc is not None:
        return hold_rc.candidate_id, "HOLD_BEATS_ALL_FEASIBLE_ACTIONS", 0.0
    if (
        hold_new_ha is not None
        and abs(best_new_ha - hold_new_ha) <= 1e-6
        and best_strat_cov <= 0.0
        and hold_rc is not None
        and best_new_ha >= hold_new_ha - 1e-6
    ):
        # If no tactical reduction AND no strategic corridor coverage, check residual active fire.
        hold_res_act = float(hold_rc.statistical_summary.final_active_burning_area_ha.mean)
        best_rc = next(r for r in rank_res.ranked_candidates if r.candidate_id == best_cid)
        if float(best_rc.statistical_summary.final_active_burning_area_ha.mean) >= hold_res_act - 1e-6:
            return hold_rc.candidate_id, "HOLD_ZERO_MARGINAL_CONTAINMENT_BENEFIT", 0.0

    best_is_anchor = any(
        r.candidate_id == best_cid and "nearest_feasible" in r.mandatory_anchor_roles
        for r in rank_res.ranked_candidates
    )
    basis = (
        "FEASIBLE_BASELINE_ANCHOR_UNBEATEN"
        if best_is_anchor
        else (
            "STRATEGIC_CORRIDOR_TIEBREAK"
            if (marg_saved is not None and abs(marg_saved) <= 1e-6 and best_strat_cov > 0.0)
            else "CONTAINMENT_MARGINAL_IMPACT_OPTIMIZED"
        )
    )
    return best_cid, basis, marg_saved


def _baseline_plan_for_decision_checkpoint(
    decision_ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
) -> DispatchPlan:
    assert decision_ckpt.controller_snapshot is not None
    assert decision_ckpt.prepared_pre_dispatch is not None
    ctrl = decision_ckpt.controller_snapshot
    policy = NearestFeasibleDispatchPolicy(ctrl.config.dispatch)
    return policy.plan_dispatch(
        ctrl.states,
        decision_ckpt.current_state,
        dataset,
        step=decision_ckpt.next_step_index,
        elapsed_minutes=float(decision_ckpt.prepared_pre_dispatch.elapsed_start),
        traversability_policy=ctrl.config.traversability,
        required_effort_fn=decision_ckpt.prepared_pre_dispatch.req_effort_dict(),
    )


def run_rolling_horizon(
    dataset: FirelineDataset,
    *,
    initial_checkpoint: SimulationCheckpoint | None = None,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    agent_config: Any | None = None,
    units: Sequence[Any] | None = None,
    dispatch_policy: Any | None = None,
    assets: AssetDataset | None = None,
    step_indexed_crn: bool = False,
    rolling_config: RollingHorizonConfig | None = None,
    weather_timeline: WeatherTimeline | None = None,
    initial_coordinator_context: CoordinatorStepContext | None = None,
) -> RollingHorizonResult:
    """Execute closed-loop rolling-horizon optimization from step 0 or an initial checkpoint."""
    t_total_0 = time.perf_counter()
    rcfg = rolling_config or RollingHorizonConfig()
    if not isinstance(rcfg, RollingHorizonConfig):
        raise TypeError(
            f"rolling_config must be RollingHorizonConfig or None, got {type(rcfg).__name__}."
        )

    if initial_checkpoint is not None:
        if any(
            arg is not None
            for arg in (scenario, ignitions, config, spread_model, agent_config, units, dispatch_policy)
        ) or step_indexed_crn is not False:
            raise ValueError(
                "When initial_checkpoint is supplied, do not also pass scenario, ignitions, "
                "config, spread_model, agent_config, units, dispatch_policy, or step_indexed_crn."
            )
        _validate_initial_factual_checkpoint(
            initial_checkpoint,
            dataset,
            caller_name="run_rolling_horizon",
        )
        factual_ckpt = initial_checkpoint
    else:
        base_cfg = config or SimulationConfig(
            horizon_steps=dataset.grid.horizon_steps,
            step_minutes=dataset.grid.step_minutes,
            enable_agents=True,
        )
        if not base_cfg.enable_agents:
            base_cfg = replace(base_cfg, enable_agents=True)
        factual_ckpt = capture_simulation_checkpoint(
            dataset,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            scenario=scenario,
            ignitions=ignitions,
            config=base_cfg,
            spread_model=spread_model,
            enable_agents=True,
            agent_config=agent_config,
            units=units,
            dispatch_policy=dispatch_policy,
            step_indexed_crn=step_indexed_crn,
            causal_only=False,
            retain_history=True,
        )

    base_cgen_cfg = rcfg.candidate_gen_config or CandidateGenConfig()
    base_eval_cfg = rcfg.evaluation_config or EvaluationConfig(
        rollout_horizon_steps=rcfg.lookahead_steps,
        causal_mode=CausalMode.CAUSAL_ONLY,
    )
    base_rank_cfg = rcfg.ranking_config or RankingConfig()

    run_warnings: list[str] = []
    if factual_ckpt.step_indexed_crn:
        is_stochastic_model = (
            type(factual_ckpt.spread_model_snapshot) is StochasticNeighborBaselineSpread
        )
        if is_stochastic_model and base_eval_cfg.require_step_indexed_crn:
            effective_rollout_seeds: tuple[int, ...] = (
                tuple(int(s) for s in base_eval_cfg.rollout_seeds)
                if base_eval_cfg.rollout_seeds is not None
                else (int(factual_ckpt.seed),)
            )
            if int(factual_ckpt.seed) in effective_rollout_seeds:
                if base_eval_cfg.rollout_seeds is None:
                    run_warnings.append(
                        "COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED: EvaluationConfig.rollout_seeds "
                        "is None, so stochastic counterfactuals default to the factual simulation seed "
                        "and share step-k noise with the factual trajectory."
                    )
                else:
                    run_warnings.append(
                        "COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED: EvaluationConfig.rollout_seeds "
                        "includes the factual simulation seed; stochastic counterfactuals share step-k "
                        "noise with the factual trajectory."
                    )

    init_full_digest = compute_full_checkpoint_state_digest(factual_ckpt)
    ds_id = compute_dataset_identity(dataset)
    grid_id = compute_grid_identity(dataset.grid)
    asset_dig = compute_asset_catalogue_digest(assets)
    asset_prov = resolve_asset_catalogue_provenance_label(assets)

    step_records: list[RollingHorizonStepRecord] = []
    retained_factual: list[SimulationCheckpoint] = (
        [factual_ckpt] if rcfg.retain_step_checkpoints else []
    )
    retained_decision: list[SimulationCheckpoint] = []
    retained_artifacts: list[dict[str, Any]] = []

    total_rollouts = 0
    opt_steps = 0
    fallback_steps = 0
    wind_shift_replans = 0
    pending_wind_shift_replan = False
    last_decision_weather: tuple[float, float] | None = None
    last_strategic_assessment: StrategicContainmentAssessment | None = None
    demand_cfg = rcfg.resource_demand_config or ResourceDemandConfig(
        strategic_horizon_steps=rcfg.strategic_horizon_steps
    )
    latest_demand: ResourceDemandAssessment | None = (
        initial_coordinator_context.last_demand
        if initial_coordinator_context is not None
        else None
    )
    demand_history: list[dict[str, Any]] = []
    ext_ctx: CoordinatorStepContext | None = initial_coordinator_context
    latest_ext_dec: UnifiedExtinctionDecision | None = (
        initial_coordinator_context.last_decision
        if initial_coordinator_context is not None
        else None
    )
    ext_history: list[dict[str, Any]] = []
    eff_coord_cfg = (
        rcfg.coordinator_config
        if rcfg.coordinator_config is not None
        else ExtinctionCoordinatorConfig(
            strategic_layer_enabled=rcfg.strategic_layer_enabled,
            strategic_horizon_steps=rcfg.strategic_horizon_steps,
            replan_interval_steps=rcfg.replan_interval_steps,
            wind_shift_angle_threshold_deg=rcfg.wind_shift_angle_threshold_deg,
            wind_shift_speed_delta_m_s=rcfg.wind_shift_speed_delta_m_s,
            schedule_logistics=rcfg.schedule_logistics,
            forbid_synthetic_assets=base_cgen_cfg.forbid_synthetic_assets,
            resource_demand_config=demand_cfg,
        )
    )

    eff_timeline: WeatherTimeline | None = (
        weather_timeline
        if weather_timeline is not None
        else (
            rcfg.weather_timeline
            if rcfg.weather_timeline is not None
            else dataset.weather_timeline
        )
    )
    eff_policy: WeatherContinuationPolicy | None = (
        eff_timeline.continuation_policy
        if eff_timeline is not None
        else (
            rcfg.weather_continuation_policy
            if rcfg.weather_continuation_policy is not None
            else factual_ckpt.config.weather_continuation_policy
        )
    )
    if eff_timeline is None and (
        rcfg.weather_continuation_policy is not None
        or factual_ckpt.config.strict_weather_continuity
        or factual_ckpt.config.weather_continuation_policy is not None
    ):
        lift_pol = eff_policy or WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
        eff_timeline = weather_timeline_from_dataset(
            dataset,
            policy=lift_pol,
            require_wind=True,
            require_humidity=bool(factual_ckpt.config.require_humidity_input),
            require_temperature=bool(factual_ckpt.config.require_temperature_input),
        )
        eff_policy = eff_timeline.continuation_policy

    horizon_cap_candidates = [
        int(factual_ckpt.original_horizon_steps),
        int(factual_ckpt.config.max_operational_horizon_steps),
        HARD_MAX_OPERATIONAL_HORIZON_STEPS,
    ]
    if rcfg.max_operational_horizon_steps is not None:
        horizon_cap_candidates.append(int(rcfg.max_operational_horizon_steps))
    effective_horizon_limit = min(horizon_cap_candidates)

    weather_res_records: list[dict[str, Any]] = []
    latest_missing_report: WeatherMissingReport | None = None

    while (
        not factual_ckpt.completed
        and factual_ckpt.next_step_index < effective_horizon_limit
    ):
        t_step_0 = time.perf_counter()
        step_k = factual_ckpt.next_step_index
        remaining = effective_horizon_limit - step_k
        eff_lookahead = min(rcfg.lookahead_steps, remaining)
        lookahead_truncated = eff_lookahead < rcfg.lookahead_steps

        ws_k_resolved, res_w_k, missing_rep_k = _resolve_interval_weather(
            dataset,
            step_k,
            cfg=factual_ckpt.config,
            model=factual_ckpt.spread_model_snapshot,
            weather_timeline_override=eff_timeline,
        )
        if res_w_k is not None:
            weather_res_records.append(res_w_k.to_dict())
        if missing_rep_k is not None:
            paused_ckpt = advance_checkpoint_one_step(
                factual_ckpt,
                dataset,
                weather_timeline=eff_timeline,
            )
            latest_missing_report = paused_ckpt.weather_missing_report or missing_rep_k
            run_warnings.append(
                f"WEATHER_INPUT_EXHAUSTED_AT_STEP_{step_k}: {latest_missing_report.detail}"
            )
            if rcfg.retain_step_checkpoints:
                retained_factual.append(paused_ckpt)
            factual_ckpt = paused_ckpt
            break

        if eff_timeline is not None:
            causal_cov = summarize_weather_coverage(
                eff_timeline,
                current_step=step_k,
                requested_horizon_steps=step_k + eff_lookahead,
                decision_step=step_k,
                causal_only=True,
            )
            if 0 < causal_cov.contiguous_horizon_steps < eff_lookahead:
                eff_lookahead = max(1, int(causal_cov.contiguous_horizon_steps))
                lookahead_truncated = True

        stage1_factual = prepare_stage1_checkpoint(factual_ckpt, dataset)
        decision_ckpt = project_causal_decision_checkpoint(stage1_factual)
        if rcfg.retain_step_checkpoints:
            retained_decision.append(decision_ckpt)
        decision_full_digest = compute_full_checkpoint_state_digest(decision_ckpt)
        burning_cnt = decision_ckpt.current_state.burning_count

        step_warnings: list[str] = []
        if lookahead_truncated:
            step_warnings.append(
                f"END_OF_HORIZON_LOOKAHEAD_CLAMPED: lookahead reduced from "
                f"{rcfg.lookahead_steps} to remaining_steps={eff_lookahead} at step {step_k}."
            )

        selected_cid: str | None = None
        cands_count = 0
        step_rollouts = 0
        batch_comp: RankingCompletenessStatus | None = None
        conf_status: ConfirmatoryInferenceStatus | None = None
        official_elig: bool | None = None
        used_fallback = False
        fallback_reason: str | None = None
        chosen_plan: DispatchPlan | None = None
        stride_override_policy: Any | None = None
        cands_res: CandidateGenerationResult | None = None
        eval_res: EvaluationBatchResult | None = None
        rank_res: CandidateRankingResult | None = None
        step_strat: StrategicContainmentAssessment | None = None
        step_strat_summary: Mapping[str, Any] | None = None
        step_ws_impact: Mapping[str, Any] | None = None
        selection_basis: str | None = None
        marg_saved_ha: float | None = None
        ws_triggered_this_step = False
        step_terminal_status: IncidentTerminalStatus | None = None
        step_trigger_codes: tuple[str, ...] = ()
        step_ext_dict: dict[str, Any] | None = None
        step_log_plan: Any | None = None

        if rcfg.adaptive_multi_agent_mode:
            ext_dec, ext_ctx = coordinate_extinction_step(
                decision_ckpt,
                dataset,
                assets=assets,
                prev_context=ext_ctx,
                config=eff_coord_cfg,
                weather_timeline=eff_timeline,
            )
            latest_ext_dec = ext_dec
            ext_d = ext_dec.to_dict()
            ext_history.append(ext_d)
            step_ext_dict = ext_d
            latest_demand = ext_ctx.last_demand
            last_strategic_assessment = ext_ctx.last_strategic
            step_terminal_status = ext_dec.terminal_status
            step_trigger_codes = ext_dec.replan_trigger.trigger_codes
            if "strategic_summary" in ext_dec.demand_summary:
                step_strat_summary = ext_dec.demand_summary["strategic_summary"]
            if "wind_shift_strategic_impact" in ext_dec.demand_summary:
                step_ws_impact = ext_dec.demand_summary["wind_shift_strategic_impact"]
            if any(c.startswith("WIND_SHIFT_TRIGGERED") or c == "DEFERRED_WIND_SHIFT_CLEARED" for c in step_trigger_codes):
                wind_shift_replans += 1
                step_warnings.append(
                    f"WIND_SHIFT_REPLAN_TRIGGERED: step={step_k}, codes={list(step_trigger_codes)}"
                )
            elif "WIND_SHIFT_DEFERRED_NO_UNITS" in step_trigger_codes:
                step_warnings.append(
                    f"WIND_SHIFT_DEFERRED_NO_AVAILABLE_UNITS: step={step_k}"
                )
            chosen_plan = ext_dec.assignment_plan.dispatch_plan
            if rcfg.schedule_logistics:
                step_log_plan = ext_dec.logistics_plan
            if burning_cnt == 0:
                step_mode = RollingHorizonStepMode.NO_ACTIVE_FIRE_IDLE_STEP
                selection_basis = "NO_ACTIVE_FIRE_IDLE_STEP"
                step_warnings.append(
                    f"NO_ACTIVE_FIRE_AT_STEP_{step_k}: adaptive coordinator idle/terminal={ext_dec.terminal_status.value}."
                )
            elif ext_dec.replan_trigger.should_replan:
                opt_steps += 1
                step_mode = RollingHorizonStepMode.OPTIMIZED
                selected_cid = f"adaptive_step_{step_k}"
                selection_basis = "ADAPTIVE_MULTI_AGENT_EXTINCTION"
                cands_count = len(ext_dec.task_plan.tasks)
                if latest_demand is not None:
                    demand_history.append(dict(ext_dec.demand_summary))
            else:
                step_mode = RollingHorizonStepMode.EXPLORATORY_RANKED
                selection_basis = "ADAPTIVE_HOLD_STEADY"
                cands_count = len(ext_dec.task_plan.tasks)

            next_factual = advance_checkpoint_one_step(
                stage1_factual,
                dataset,
                forced_dispatch_plan=chosen_plan,
                forced_logistics_plan=step_log_plan,
                weather_timeline=eff_timeline,
            )
            eff_decisions = chosen_plan.decisions
            assigned_uids = tuple(d.unit_id for d in eff_decisions)
            assigned_tgts = tuple(d.target.fire_cell for d in eff_decisions)
            decisions_cnt = len(eff_decisions)
            step_demand_summary = dict(ext_dec.demand_summary)
            if rcfg.retain_step_checkpoints:
                retained_factual.append(next_factual)
            if rcfg.retain_step_optimization_artifacts:
                retained_artifacts.append(
                    {
                        "step": step_k,
                        "extinction_decision": step_ext_dict,
                    }
                )
            step_ms = (time.perf_counter() - t_step_0) * 1000.0
            step_records.append(
                RollingHorizonStepRecord(
                    step=step_k,
                    elapsed_start_minutes=step_k * factual_ckpt.config.step_minutes,
                    remaining_horizon_steps=remaining,
                    effective_lookahead_steps=eff_lookahead,
                    lookahead_truncated_at_horizon=lookahead_truncated,
                    decision_checkpoint_digest=decision_ckpt.checkpoint_digest,
                    decision_full_checkpoint_state_digest=decision_full_digest,
                    decision_causal_mode=decision_ckpt.causal_mode,
                    step_mode=step_mode,
                    burning_cells_at_step_start=burning_cnt,
                    selected_candidate_id=selected_cid,
                    selected_decisions_count=decisions_cnt,
                    assigned_unit_ids=assigned_uids,
                    assigned_targets=assigned_tgts,
                    candidates_generated_count=cands_count,
                    rollout_calls_executed=step_rollouts,
                    batch_completeness=batch_comp,
                    confirmatory_inference=conf_status,
                    official_ranking_eligible=official_elig,
                    used_fallback=used_fallback,
                    fallback_reason=fallback_reason,
                    step_wall_time_ms=step_ms,
                    warnings=tuple(step_warnings),
                    strategic_assessment_summary=step_strat_summary,
                    wind_shift_strategic_impact=step_ws_impact,
                    selection_basis=selection_basis,
                    marginal_spread_saved_ha=marg_saved_ha,
                    resource_demand_summary=step_demand_summary,
                    terminal_status=step_terminal_status,
                    replan_trigger_codes=step_trigger_codes,
                )
            )
            factual_ckpt = next_factual
            continue

        is_decision_step = (step_k % rcfg.replan_interval_steps) == 0
        avail_idle_count = 0
        if stage1_factual.controller_snapshot is not None:
            min_cap = max(
                1e-12, float(stage1_factual.controller_snapshot.config.dispatch.min_dispatch_capacity_units)
            )
            avail_idle_count = sum(
                1
                for u_st in stage1_factual.controller_snapshot.states.values()
                if u_st.status.value == "AVAILABLE"
                and u_st.remaining_cooldown_minutes <= 1e-9
                and u_st.remaining_capacity_units >= min_cap
            )

        curr_weather: tuple[float, float] | None = None
        if ws_k_resolved is not None:
            curr_weather = (
                float(ws_k_resolved.wind_direction_from_deg),
                float(ws_k_resolved.wind_speed_m_s),
            )
            if rcfg.replan_on_wind_shift and last_decision_weather is not None:
                prev_deg, prev_spd = last_decision_weather
                curr_deg, curr_spd = curr_weather
                angle_delta = abs(((curr_deg - prev_deg + 540.0) % 360.0) - 180.0)
                speed_delta = abs(curr_spd - prev_spd)
                if (
                    angle_delta >= rcfg.wind_shift_angle_threshold_deg
                    or speed_delta >= rcfg.wind_shift_speed_delta_m_s
                ):
                    if rcfg.defer_empty_wind_shift_replan and avail_idle_count == 0 and burning_cnt > 0:
                        pending_wind_shift_replan = True
                        step_warnings.append(
                            f"WIND_SHIFT_DEFERRED_NO_AVAILABLE_UNITS: step={step_k}, "
                            f"angle_delta={angle_delta:.1f}deg, speed_delta={speed_delta:.2f}m/s"
                        )
                    else:
                        is_decision_step = True
                        ws_triggered_this_step = True
                        wind_shift_replans += 1
                        pending_wind_shift_replan = False
                        step_warnings.append(
                            f"WIND_SHIFT_REPLAN_TRIGGERED: step={step_k}, "
                            f"angle_delta={angle_delta:.1f}deg, speed_delta={speed_delta:.2f}m/s"
                        )
        if not is_decision_step and pending_wind_shift_replan and avail_idle_count > 0 and burning_cnt > 0:
            is_decision_step = True
            ws_triggered_this_step = True
            wind_shift_replans += 1
            pending_wind_shift_replan = False
            step_warnings.append(
                f"WIND_SHIFT_REPLAN_TRIGGERED_DEFERRED: step={step_k}"
            )
        elif is_decision_step and not (rcfg.defer_empty_wind_shift_replan and avail_idle_count == 0):
            pending_wind_shift_replan = False
        if is_decision_step and curr_weather is not None:
            last_decision_weather = curr_weather

        if not is_decision_step:
            step_mode = RollingHorizonStepMode.STRIDE_FOLLOW_ON
            assert stage1_factual.controller_snapshot is not None
            if rcfg.follow_on_stride_policy_mode == "hold_idle":
                stride_override_policy = HoldIdleDispatchPolicy()
            elif rcfg.follow_on_stride_policy_mode == "risk_aware":
                stride_override_policy = RiskAwareDispatchPolicy(
                    stage1_factual.controller_snapshot.config.dispatch
                )
            else:
                stride_override_policy = NearestFeasibleDispatchPolicy(
                    stage1_factual.controller_snapshot.config.dispatch
                )
        elif burning_cnt == 0:
            step_mode = RollingHorizonStepMode.NO_ACTIVE_FIRE_IDLE_STEP
            chosen_plan = DispatchPlan()
            step_warnings.append(
                f"NO_ACTIVE_FIRE_AT_STEP_{step_k}: skipped optimization and applied empty DispatchPlan()."
            )
            if rcfg.estimate_resource_demand and (
                latest_demand is None or latest_demand.active_burning_cells_count > 0
            ):
                latest_demand = estimate_incident_resource_demand(
                    decision_ckpt,
                    dataset,
                    assets=assets,
                    strategic_assessment=None,
                    previous_assessment=latest_demand,
                    recalculation_reason="FIRE_EXTINGUISHED",
                    config=demand_cfg,
                    weather_timeline=eff_timeline,
                )
                demand_history.append(latest_demand.to_summary_dict())
        else:
            opt_steps += 1
            strat_prios: Mapping[tuple[int, int], float] | None = None
            if rcfg.strategic_layer_enabled:
                step_strat = assess_strategic_containment(
                    decision_ckpt,
                    dataset,
                    assets=assets,
                    config=StrategicPlanConfig(
                        strategic_horizon_steps=rcfg.strategic_horizon_steps,
                        forbid_synthetic_assets=base_cgen_cfg.forbid_synthetic_assets,
                    ),
                    weather_timeline=eff_timeline,
                )
                strat_prios = step_strat.priority_by_cell
                step_strat_summary = step_strat.to_trace_summary()
                if ws_triggered_this_step and last_strategic_assessment is not None:
                    active_tgts = tuple(
                        u.assigned_target.fire_cell
                        for u in (stage1_factual.controller_snapshot.states.values() if stage1_factual.controller_snapshot else ())
                        if u.assigned_target is not None
                    )
                    ws_imp = evaluate_wind_shift_strategic_impact(
                        last_strategic_assessment,
                        step_strat,
                        active_assigned_targets=active_tgts,
                    )
                    step_ws_impact = ws_imp.to_dict()
                last_strategic_assessment = step_strat

            if rcfg.estimate_resource_demand:
                recalc_rsn = (
                    "WIND_SHIFT_TRIGGERED"
                    if ws_triggered_this_step
                    else ("INITIAL_DECISION_STEP" if latest_demand is None else "PERIODIC_REPLAN_BOUNDARY")
                )
                latest_demand = estimate_incident_resource_demand(
                    decision_ckpt,
                    dataset,
                    assets=assets,
                    strategic_assessment=step_strat,
                    previous_assessment=latest_demand,
                    recalculation_reason=recalc_rsn,
                    config=demand_cfg,
                    weather_timeline=eff_timeline,
                )
                demand_history.append(latest_demand.to_summary_dict())

            cands_res = generate_candidate_plans(
                decision_ckpt,
                dataset,
                assets=assets,
                config=base_cgen_cfg,
                strategic_priorities=strat_prios,
            )
            cands_count = len(cands_res.candidates)

            if rcfg.short_circuit_trivial_single_candidate and cands_count == 1:
                only_cand = cands_res.candidates[0]
                chosen_plan = only_cand.dispatch_plan
                selected_cid = only_cand.candidate_id
                step_mode = RollingHorizonStepMode.TRIVIAL_SINGLE_CANDIDATE
                selection_basis = "TRIVIAL_SINGLE_CANDIDATE"
            else:
                step_eval_cfg = replace(base_eval_cfg, rollout_horizon_steps=eff_lookahead)
                eval_res = evaluate_candidates(
                    decision_ckpt,
                    dataset,
                    cands_res,
                    assets=assets,
                    config=step_eval_cfg,
                    weather_timeline=eff_timeline,
                )
                step_rollouts = int(eval_res.total_rollout_calls_executed)
                total_rollouts += step_rollouts

                cand_by_id = {c.candidate_id: c for c in cands_res.candidates}
                try:
                    rank_res = rank_evaluated_candidates(eval_res, config=base_rank_cfg)
                    batch_comp = rank_res.batch_completeness
                    conf_status = rank_res.confirmatory_inference
                    official_elig = rank_res.official_ranking_eligible
                    if rcfg.separate_baseline_anchors or rcfg.strategic_layer_enabled:
                        selected_cid, selection_basis, marg_saved_ha = select_containment_candidate(
                            rank_res,
                            cand_by_id,
                            decision_ckpt,
                            strategic_assessment=step_strat,
                            separate_baseline_anchors=True,
                        )
                        chosen_plan = cand_by_id[selected_cid].dispatch_plan
                        step_mode = (
                            RollingHorizonStepMode.OPTIMIZED
                            if rank_res.official_winner_candidate_id is not None
                            else RollingHorizonStepMode.EXPLORATORY_RANKED
                        )
                    elif rank_res.official_winner_candidate_id is not None:
                        selected_cid = rank_res.official_winner_candidate_id
                        chosen_plan = cand_by_id[selected_cid].dispatch_plan
                        step_mode = RollingHorizonStepMode.OPTIMIZED
                        selection_basis = "PHASE72_OFFICIAL_WINNER"
                    else:
                        selected_cid = rank_res.ranked_candidates[0].candidate_id
                        chosen_plan = cand_by_id[selected_cid].dispatch_plan
                        step_mode = RollingHorizonStepMode.EXPLORATORY_RANKED
                        selection_basis = "PHASE72_EXPLORATORY_TOP"
                except IncompleteBatchRankingError as exc:
                    if rcfg.error_policy == RollingHorizonErrorPolicy.FAIL_CLOSED:
                        raise
                    if rcfg.error_policy == RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK:
                        try:
                            rank_res = rank_evaluated_candidates(
                                eval_res,
                                config=replace(base_rank_cfg, require_complete_batch=False),
                            )
                        except IncompleteBatchRankingError as inner_exc:
                            chosen_plan = _baseline_plan_for_decision_checkpoint(
                                decision_ckpt, dataset
                            )
                            step_mode = RollingHorizonStepMode.FALLBACK_BASELINE
                            used_fallback = True
                            fallback_reason = f"{type(inner_exc).__name__}: {inner_exc}"
                            fallback_steps += 1
                            step_warnings.append(
                                f"ROLLING_HORIZON_FALLBACK_TO_NEAREST_FEASIBLE: {fallback_reason}"
                            )
                        else:
                            batch_comp = rank_res.batch_completeness
                            conf_status = rank_res.confirmatory_inference
                            official_elig = rank_res.official_ranking_eligible
                            selected_cid = rank_res.ranked_candidates[0].candidate_id
                            chosen_plan = cand_by_id[selected_cid].dispatch_plan
                            step_mode = RollingHorizonStepMode.EXPLORATORY_RANKED
                            used_fallback = True
                            fallback_reason = f"{type(exc).__name__}: {exc}"
                            fallback_steps += 1
                            step_warnings.append(
                                f"ROLLING_HORIZON_EXPLORATORY_FALLBACK: {fallback_reason}"
                            )
                    else:
                        chosen_plan = _baseline_plan_for_decision_checkpoint(
                            decision_ckpt, dataset
                        )
                        step_mode = RollingHorizonStepMode.FALLBACK_BASELINE
                        used_fallback = True
                        fallback_reason = f"{type(exc).__name__}: {exc}"
                        fallback_steps += 1
                        step_warnings.append(
                            f"ROLLING_HORIZON_FALLBACK_TO_NEAREST_FEASIBLE: {fallback_reason}"
                        )
                except (
                    MandatoryBaselineRankingError,
                    AssetCatalogueMismatchRankingError,
                ) as exc:
                    if rcfg.error_policy != RollingHorizonErrorPolicy.BASELINE_FALLBACK:
                        raise
                    chosen_plan = _baseline_plan_for_decision_checkpoint(
                        decision_ckpt, dataset
                    )
                    step_mode = RollingHorizonStepMode.FALLBACK_BASELINE
                    used_fallback = True
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                    fallback_steps += 1
                    step_warnings.append(
                        f"ROLLING_HORIZON_FALLBACK_TO_NEAREST_FEASIBLE: {fallback_reason}"
                    )

        step_log_plan: Any | None = None
        if (
            rcfg.schedule_logistics
            and latest_demand is not None
            and stage1_factual.controller_snapshot is not None
            and getattr(stage1_factual.controller_snapshot, "logistics_manager", None) is not None
            and (is_decision_step or step_mode == RollingHorizonStepMode.NO_ACTIVE_FIRE_IDLE_STEP)
        ):
            from fireline.optimization.logistics_scheduler import schedule_logistics_actions

            log_mgr_snap = stage1_factual.controller_snapshot.logistics_manager
            step_log_plan = schedule_logistics_actions(
                log_mgr_snap,
                latest_demand,
                sim_state=decision_ckpt.current_state,
                dataset=dataset,
                incident_states=dict(stage1_factual.controller_snapshot.states),
                step=step_k,
                elapsed_minutes=float(step_k * factual_ckpt.config.step_minutes),
                execute_actions=False,
            )

        if step_mode == RollingHorizonStepMode.STRIDE_FOLLOW_ON:
            next_factual = advance_checkpoint_one_step(
                stage1_factual,
                dataset,
                forced_logistics_plan=step_log_plan,
                override_dispatch_policy=stride_override_policy,
                weather_timeline=eff_timeline,
            )
            eff_decisions = ()
            if stage1_factual.controller_snapshot is not None:
                # Extract actual assignments made during step_k from agent events delta if needed.
                prev_len = len(stage1_factual.agent_events)
                new_evs = next_factual.agent_events[prev_len:]
                assigned_uids = tuple(
                    ev.unit_id
                    for ev in new_evs
                    if getattr(ev.event_type, "value", "") == "ASSIGNMENT_CREATED"
                    and ev.unit_id is not None
                )
                assigned_tgts = tuple(
                    ev.target_cell
                    for ev in new_evs
                    if getattr(ev.event_type, "value", "") == "ASSIGNMENT_CREATED"
                    and ev.target_cell is not None
                )
                decisions_cnt = len(assigned_uids)
            else:
                assigned_uids = ()
                assigned_tgts = ()
                decisions_cnt = 0
        else:
            assert chosen_plan is not None
            next_factual = advance_checkpoint_one_step(
                stage1_factual,
                dataset,
                forced_dispatch_plan=chosen_plan,
                forced_logistics_plan=step_log_plan,
                weather_timeline=eff_timeline,
            )
            eff_decisions = chosen_plan.decisions
            assigned_uids = tuple(d.unit_id for d in eff_decisions)
            assigned_tgts = tuple(d.target.fire_cell for d in eff_decisions)
            decisions_cnt = len(eff_decisions)

        step_demand_summary: Mapping[str, Any] | None = None
        if rcfg.estimate_resource_demand and not is_decision_step:
            trig_demand, trig_rsn = should_recalculate_demand(
                latest_demand,
                decision_ckpt,
                dataset,
                last_weather=last_decision_weather,
                config=demand_cfg,
                weather_timeline=eff_timeline,
            )
            if trig_demand:
                reuse_strat = (
                    None
                    if (
                        trig_rsn.startswith("WIND_SHIFT")
                        or trig_rsn.startswith("SPOT_IGNITION")
                    )
                    else last_strategic_assessment
                )
                latest_demand = estimate_incident_resource_demand(
                    decision_ckpt,
                    dataset,
                    assets=assets,
                    strategic_assessment=reuse_strat,
                    previous_assessment=latest_demand,
                    recalculation_reason=trig_rsn,
                    config=demand_cfg,
                    weather_timeline=eff_timeline,
                )
                demand_history.append(latest_demand.to_summary_dict())
                step_demand_summary = latest_demand.to_summary_dict()
        elif rcfg.estimate_resource_demand and latest_demand is not None and latest_demand.decision_step == step_k:
            step_demand_summary = latest_demand.to_summary_dict()

        if rcfg.retain_step_checkpoints:
            retained_factual.append(next_factual)
        if rcfg.retain_step_optimization_artifacts:
            retained_artifacts.append(
                {
                    "step": step_k,
                    "candidate_generation": cands_res,
                    "evaluation_batch": eval_res,
                    "ranking_result": rank_res,
                }
            )

        step_ms = (time.perf_counter() - t_step_0) * 1000.0
        step_records.append(
            RollingHorizonStepRecord(
                step=step_k,
                elapsed_start_minutes=step_k * factual_ckpt.config.step_minutes,
                remaining_horizon_steps=remaining,
                effective_lookahead_steps=eff_lookahead,
                lookahead_truncated_at_horizon=lookahead_truncated,
                decision_checkpoint_digest=decision_ckpt.checkpoint_digest,
                decision_full_checkpoint_state_digest=decision_full_digest,
                decision_causal_mode=decision_ckpt.causal_mode,
                step_mode=step_mode,
                burning_cells_at_step_start=burning_cnt,
                selected_candidate_id=selected_cid,
                selected_decisions_count=decisions_cnt,
                assigned_unit_ids=assigned_uids,
                assigned_targets=assigned_tgts,
                candidates_generated_count=cands_count,
                rollout_calls_executed=step_rollouts,
                batch_completeness=batch_comp,
                confirmatory_inference=conf_status,
                official_ranking_eligible=official_elig,
                used_fallback=used_fallback,
                fallback_reason=fallback_reason,
                step_wall_time_ms=step_ms,
                warnings=tuple(step_warnings),
                strategic_assessment_summary=step_strat_summary,
                wind_shift_strategic_impact=step_ws_impact,
                selection_basis=selection_basis,
                marginal_spread_saved_ha=marg_saved_ha,
                resource_demand_summary=step_demand_summary,
            )
        )
        factual_ckpt = next_factual

    if (
        not factual_ckpt.completed
        and factual_ckpt.next_step_index == effective_horizon_limit
        and effective_horizon_limit < factual_ckpt.original_horizon_steps
    ):
        factual_ckpt = replace(
            factual_ckpt,
            completed=True,
            completion_reason=CompletionReason.HORIZON_REACHED,
            checkpoint_digest="",
        )
    final_sim_result = continue_simulation_from_checkpoint(
        factual_ckpt, dataset, weather_timeline=eff_timeline
    )
    final_full_digest = compute_full_checkpoint_state_digest(factual_ckpt)
    fin_term_status: IncidentTerminalStatus | None = None
    if latest_ext_dec is not None and factual_ckpt.completed:
        fin_log = (
            getattr(factual_ckpt.controller_snapshot, "logistics_manager", None)
            if factual_ckpt.controller_snapshot is not None
            else None
        )
        t_stat, t_det, ext_feas = classify_incident_terminal_status(
            factual_ckpt,
            dataset,
            task_plan=latest_ext_dec.task_plan,
            demand_assessment=latest_demand,
            assignment_plan=latest_ext_dec.assignment_plan,
            logistics_manager=fin_log,
        )
        fin_term_status = t_stat
        latest_ext_dec = replace(
            latest_ext_dec,
            terminal_status=t_stat,
            terminal_reason_detail=t_det,
            extinction_feasible=ext_feas,
        )
    elif latest_missing_report is not None:
        fin_term_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
    elif latest_ext_dec is not None:
        fin_term_status = latest_ext_dec.terminal_status
    total_ms = (time.perf_counter() - t_total_0) * 1000.0

    return RollingHorizonResult(
        simulation_result=final_sim_result,
        rolling_config=rcfg,
        dataset_identity=ds_id,
        grid_identity=grid_id,
        initial_full_checkpoint_state_digest=init_full_digest,
        final_full_checkpoint_state_digest=final_full_digest,
        asset_catalogue_digest=asset_dig,
        asset_provenance_kind=asset_prov,
        step_records=tuple(step_records),
        total_rollout_calls_executed=total_rollouts,
        optimization_steps_executed=opt_steps,
        fallback_steps_count=fallback_steps,
        total_wall_time_ms=total_ms,
        warnings=tuple(dict.fromkeys(run_warnings)),
        retained_factual_checkpoints=tuple(retained_factual),
        retained_decision_checkpoints=tuple(retained_decision),
        retained_step_artifacts=tuple(retained_artifacts),
        wind_shift_replans_count=wind_shift_replans,
        latest_resource_demand=latest_demand,
        resource_demand_history=tuple(demand_history),
        latest_extinction_decision=latest_ext_dec,
        extinction_decision_history=tuple(ext_history),
        weather_missing_report=latest_missing_report,
        weather_continuation_policy_used=eff_policy,
        operational_horizon_steps=effective_horizon_limit,
        weather_resolution_summary=tuple(weather_res_records),
        terminal_status=fin_term_status,
        latest_coordinator_context=ext_ctx,
    )


def compare_baseline_vs_rolling_horizon(
    dataset: FirelineDataset,
    *,
    initial_checkpoint: SimulationCheckpoint | None = None,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    agent_config: Any | None = None,
    units: Sequence[Any] | None = None,
    assets: AssetDataset | None = None,
    step_indexed_crn: bool = False,
    rolling_config: RollingHorizonConfig | None = None,
    weather_timeline: WeatherTimeline | None = None,
) -> RollingHorizonComparisonResult:
    """Compare HoldIdle, NearestFeasible, and RollingHorizon from the exact same POST_STEP(0) checkpoint."""
    rcfg = rolling_config or RollingHorizonConfig()
    if not isinstance(rcfg, RollingHorizonConfig):
        raise TypeError(
            f"rolling_config must be RollingHorizonConfig or None, got {type(rcfg).__name__}."
        )
    if initial_checkpoint is not None:
        if any(
            arg is not None
            for arg in (scenario, ignitions, config, spread_model, agent_config, units)
        ) or step_indexed_crn is not False:
            raise ValueError(
                "When initial_checkpoint is supplied, do not also pass scenario, ignitions, "
                "config, spread_model, agent_config, units, or step_indexed_crn."
            )
        _validate_initial_factual_checkpoint(
            initial_checkpoint,
            dataset,
            caller_name="compare_baseline_vs_rolling_horizon",
        )
        init_ckpt = initial_checkpoint
    else:
        base_cfg = config or SimulationConfig(
            horizon_steps=dataset.grid.horizon_steps,
            step_minutes=dataset.grid.step_minutes,
            enable_agents=True,
        )
        if not base_cfg.enable_agents:
            base_cfg = replace(base_cfg, enable_agents=True)
        init_ckpt = capture_simulation_checkpoint(
            dataset,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            scenario=scenario,
            ignitions=ignitions,
            config=base_cfg,
            spread_model=spread_model,
            enable_agents=True,
            agent_config=agent_config,
            units=units,
            step_indexed_crn=step_indexed_crn,
            causal_only=False,
            retain_history=True,
        )

    assert init_ckpt.controller_snapshot is not None
    dcfg: DispatchConfig = init_ckpt.controller_snapshot.config.dispatch
    forbid_synth = (
        rcfg.evaluation_config.forbid_synthetic_assets
        if rcfg.evaluation_config is not None
        else False
    )

    eff_compare_tl = (
        weather_timeline
        if weather_timeline is not None
        else rcfg.weather_timeline
    )
    hold_res = continue_simulation_from_checkpoint(
        init_ckpt,
        dataset,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
        weather_timeline=eff_compare_tl,
    )
    nearest_res = continue_simulation_from_checkpoint(
        init_ckpt,
        dataset,
        override_dispatch_policy=NearestFeasibleDispatchPolicy(dcfg),
        weather_timeline=eff_compare_tl,
    )
    rh_res = run_rolling_horizon(
        dataset,
        initial_checkpoint=init_ckpt,
        assets=assets,
        rolling_config=rcfg,
        weather_timeline=eff_compare_tl,
    )

    return RollingHorizonComparisonResult(
        initial_full_checkpoint_state_digest=compute_full_checkpoint_state_digest(init_ckpt),
        dataset_identity=compute_dataset_identity(dataset),
        grid_identity=compute_grid_identity(dataset.grid),
        seed=init_ckpt.seed,
        horizon_steps=init_ckpt.original_horizon_steps,
        step_indexed_crn=init_ckpt.step_indexed_crn,
        hold_idle_summary=_extract_trajectory_summary(
            "hold_idle",
            hold_res,
            init_ckpt,
            dataset,
            assets=assets,
            forbid_synthetic_assets=forbid_synth,
        ),
        nearest_feasible_summary=_extract_trajectory_summary(
            "nearest_feasible",
            nearest_res,
            init_ckpt,
            dataset,
            assets=assets,
            forbid_synthetic_assets=forbid_synth,
        ),
        rolling_horizon_summary=_extract_trajectory_summary(
            "rolling_horizon",
            rh_res.simulation_result,
            init_ckpt,
            dataset,
            assets=assets,
            forbid_synthetic_assets=forbid_synth,
        ),
        hold_idle_result=hold_res,
        nearest_feasible_result=nearest_res,
        rolling_horizon_result=rh_res,
    )

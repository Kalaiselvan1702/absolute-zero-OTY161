"""Unified adaptive multi-agent extinction coordinator for FIRELINE Phase 7.

Integrates dynamic sector/task analysis (`operational_tasks`), multi-agent
resource assignment (`resource_assignment`), dynamic resource demand estimation
(`resource_demand`), causal strategic projections (`strategic`), and bounded
staging/water/recovery logistics (`logistics_scheduler`) under a single
non-duplicative per-step pipeline.

Invariants enforced:
    - Operates strictly on `CausalMode.CAUSAL_ONLY` `STAGE1_PRE_DISPATCH`
      checkpoints; never peeks at unrevealed future ignitions or mutates caller
      checkpoints.
    - Separates topological containment (`CONTAINED`: zero reachable unburned
      fuel) from full extinction (`EXTINGUISHED`: zero burning cells, zero
      persisting fronts, zero known future ignitions).
    - Reuses strategic projections and demand assessments across sub-modules on
      each replan boundary to avoid redundant counterfactual rollouts.
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.dispatch import DispatchPlan
from fireline.agents.events import AgentEventType
from fireline.agents.logistics import LogisticsEventType, LogisticsRuntimeManager
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import is_diagonal_corner_clear
from fireline.contracts.logistics import ResourceLocationKind, StagingStatus
from fireline.contracts.units import ResourceLifecycleState, UnitStatus
from fireline.optimization.extinction_contracts import (
    IncidentTerminalStatus,
    MultiAgentAssignmentPlan,
    OperationalTaskDescriptor,
    OperationalTaskPlan,
    ReplanTriggerEvent,
    UnassignedResourceExplanation,
    UnifiedExtinctionDecision,
)
from fireline.optimization.logistics_scheduler import (
    LogisticsSchedulePlan,
    LogisticsSchedulerConfig,
    schedule_logistics_actions,
)
from fireline.optimization.operational_tasks import build_operational_task_plan
from fireline.optimization.resource_assignment import assign_resources_to_tasks
from fireline.optimization.resource_demand import (
    RecommendedUnitAssignment,
    ResourceDemandAssessment,
    ResourceDemandConfig,
    estimate_incident_resource_demand,
    should_recalculate_demand,
)
from fireline.optimization.strategic import (
    StrategicContainmentAssessment,
    StrategicPlanConfig,
    assess_strategic_containment,
    evaluate_wind_shift_strategic_impact,
)
from fireline.prediction.assets import AssetDataset
from fireline.simulation.checkpoint import (
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
)
from fireline.simulation.events import CompletionReason, SimulationEventType
from fireline.simulation.state import CellState

_EPS = 1e-9
_MOORE8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)
_UNSAFE_TOKENS: tuple[str, ...] = ("INTENSITY", "BURNOUT", "UNSAFE", "DEADLINE")
_UNREACHABLE_TOKENS: tuple[str, ...] = (
    "UNREACHABLE",
    "ROUTE_BLOCKED",
    "WATER_OR_TERRAIN",
    "NO_PATH",
    "BARRIER",
    "SLOPE",
    "COMPONENT",
)
_EXHAUSTED_TOKENS: tuple[str, ...] = (
    "CAPACITY_EXHAUSTED",
    "WATER_TANK_EMPTY",
    "INSUFFICIENT_CAPACITY",
    "NO_CONFIGURED_WATER",
    "WATER_SOURCE_DEPLETED",
    "WATER_ACCESS_UNREACHABLE",
)


@dataclass(frozen=True)
class ExtinctionCoordinatorConfig:
    """Configuration governing unified adaptive replanning and module coordination."""

    replan_interval_steps: int = 1
    strategic_layer_enabled: bool = True
    strategic_horizon_steps: int = 18
    forbid_synthetic_assets: bool = False
    wind_shift_angle_threshold_deg: float = 30.0
    wind_shift_speed_delta_m_s: float = 1.5
    defer_empty_wind_shift_replan: bool = True
    perimeter_growth_replan_rel_delta: float = 0.12
    schedule_logistics: bool = True
    resource_demand_config: ResourceDemandConfig | None = None
    logistics_scheduler_config: LogisticsSchedulerConfig | None = None
    task_config: Any | None = None
    assignment_config: Any | None = None

    def __post_init__(self) -> None:
        if isinstance(self.replan_interval_steps, bool) or self.replan_interval_steps < 1:
            raise ValueError(
                f"replan_interval_steps must be an int >= 1, got {self.replan_interval_steps!r}"
            )
        if isinstance(self.strategic_horizon_steps, bool) or self.strategic_horizon_steps < 1:
            raise ValueError(
                f"strategic_horizon_steps must be an int >= 1, got {self.strategic_horizon_steps!r}"
            )
        if not math.isfinite(self.wind_shift_angle_threshold_deg) or not (
            0.0 < self.wind_shift_angle_threshold_deg <= 180.0
        ):
            raise ValueError(
                "wind_shift_angle_threshold_deg must be finite and in (0, 180], "
                f"got {self.wind_shift_angle_threshold_deg!r}"
            )
        if (
            not math.isfinite(self.wind_shift_speed_delta_m_s)
            or self.wind_shift_speed_delta_m_s <= 0.0
        ):
            raise ValueError(
                "wind_shift_speed_delta_m_s must be finite and > 0, "
                f"got {self.wind_shift_speed_delta_m_s!r}"
            )
        if (
            not math.isfinite(self.perimeter_growth_replan_rel_delta)
            or self.perimeter_growth_replan_rel_delta < 0.0
        ):
            raise ValueError(
                "perimeter_growth_replan_rel_delta must be finite and >= 0, "
                f"got {self.perimeter_growth_replan_rel_delta!r}"
            )


@dataclass(frozen=True)
class CoordinatorStepContext:
    """Immutable cross-step memory carried across sequential coordinator invocations."""

    step: int
    last_replan_step: int | None = None
    last_weather: tuple[float, float] | None = None
    last_strategic: StrategicContainmentAssessment | None = None
    last_demand: ResourceDemandAssessment | None = None
    last_task_plan: OperationalTaskPlan | None = None
    last_assignment_plan: MultiAgentAssignmentPlan | None = None
    last_decision: UnifiedExtinctionDecision | None = None
    last_burning_count: int = 0
    last_deployable_unit_ids: tuple[str, ...] = ()
    last_committed_targets: Mapping[str, tuple[int, int]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    last_logistics_digest: str | None = None
    pending_deferred_wind_shift: bool = False
    last_terminal_status: IncidentTerminalStatus = IncidentTerminalStatus.ACTIVE
    last_weather_timeline_digest: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.last_committed_targets, MappingProxyType):
            object.__setattr__(
                self,
                "last_committed_targets",
                MappingProxyType(
                    {str(k): (int(v[0]), int(v[1])) for k, v in self.last_committed_targets.items()}
                ),
            )


def _validate_causal_stage1_checkpoint(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    caller: str,
) -> None:
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"{caller} requires SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    if checkpoint.causal_mode != CausalMode.CAUSAL_ONLY:
        raise ValueError(
            f"{caller} strictly requires CausalMode.CAUSAL_ONLY "
            f"(got {checkpoint.causal_mode.value})."
        )
    if checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
        raise ValueError(
            f"{caller} requires CheckpointBoundary.STAGE1_PRE_DISPATCH "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.controller_snapshot is None:
        raise ValueError(f"{caller} requires agents enabled (controller_snapshot present).")
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != dataset grid {dataset.grid.shape}."
        )


def _resolve_causal_wind(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    step: int,
    weather_timeline: Any | None = None,
) -> tuple[float, float] | None:
    """Return causal (wind_direction_from_deg, wind_speed_m_s) at `step` if available."""
    tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    if tl is not None:
        from fireline.data.weather_continuity import resolve_weather_for_step

        res = resolve_weather_for_step(
            tl,
            step,
            decision_step=int(checkpoint.next_step_index),
            causal_only=True,
        )
        if res.is_available and res.weather_step is not None:
            ws = res.weather_step
            return float(ws.wind_direction_from_deg), float(ws.wind_speed_m_s)
    elif dataset.weather is not None and step in dataset.weather.records["step"].values:
        ws = dataset.weather.get_step(step)
        return float(ws.wind_direction_from_deg), float(ws.wind_speed_m_s)
    est_prof = getattr(checkpoint.spread_model_snapshot, "estimated_profile", None)
    if (
        est_prof is not None
        and est_prof.wind_direction_from_deg is not None
        and est_prof.wind_speed_m_s is not None
    ):
        return float(est_prof.wind_direction_from_deg), float(est_prof.wind_speed_m_s)
    return None


def _deployable_candidate_ids(checkpoint: SimulationCheckpoint) -> tuple[str, ...]:
    """Identify incident units currently eligible for new dispatch (excluding dry/refilling/recovering)."""
    ctrl = checkpoint.controller_snapshot
    if ctrl is None:
        return ()
    min_cap = max(1e-12, float(ctrl.config.dispatch.min_dispatch_capacity_units))
    eligible: list[str] = []
    for uid in sorted(ctrl.states):
        u = ctrl.states[uid]
        if u.status != UnitStatus.AVAILABLE:
            continue
        if u.lifecycle_state in (
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.MOBILISING,
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.RETURNING,
        ):
            continue
        if u.remaining_cooldown_minutes > _EPS:
            continue
        if u.remaining_capacity_units < min_cap:
            continue
        if (
            u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= _EPS
        ):
            continue
        eligible.append(uid)
    return tuple(eligible)


def _committed_targets_by_unit(checkpoint: SimulationCheckpoint) -> dict[str, tuple[int, int]]:
    ctrl = checkpoint.controller_snapshot
    if ctrl is None:
        return {}
    out: dict[str, tuple[int, int]] = {}
    for uid in sorted(ctrl.states):
        u = ctrl.states[uid]
        if u.assigned_target is not None and u.status in (
            UnitStatus.DISPATCHED,
            UnitStatus.MOVING,
            UnitStatus.SUPPRESSING,
        ):
            out[uid] = u.assigned_target.fire_cell
    return out


def evaluate_replan_triggers(
    decision_ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    prev_context: CoordinatorStepContext | None = None,
    force_replan: bool = False,
    config: ExtinctionCoordinatorConfig | None = None,
    weather_timeline: Any | None = None,
) -> ReplanTriggerEvent:
    """Evaluate causal adaptive replanning triggers at the current Stage-1 decision step."""
    cfg = config or ExtinctionCoordinatorConfig()
    step = int(decision_ckpt.next_step_index)
    sim_state = decision_ckpt.current_state
    burning_now = int(sim_state.burning_count)
    ctrl = decision_ckpt.controller_snapshot
    log_mgr: LogisticsRuntimeManager | None = getattr(ctrl, "logistics_manager", None) if ctrl else None
    deployable_now = _deployable_candidate_ids(decision_ckpt)

    if force_replan:
        return ReplanTriggerEvent(
            step=step,
            trigger_codes=("FORCE_REPLAN",),
            should_replan=True,
            summary=f"Forced replan at step {step} (burning={burning_now}).",
        )

    if prev_context is None or prev_context.last_decision is None:
        return ReplanTriggerEvent(
            step=step,
            trigger_codes=("INITIAL_DECISION",),
            should_replan=True,
            summary=f"Initial coordinator decision at step {step} (burning={burning_now}).",
        )

    codes: list[str] = []
    deferred_note = False
    prev_step = int(prev_context.step)

    if burning_now == 0 and prev_context.last_burning_count > 0:
        codes.append("FIRE_EXTINGUISHED")
    elif burning_now > 0 and prev_context.last_burning_count == 0:
        codes.append("NEW_ACTIVE_FIRE_DETECTED")

    # 1. Spot ignitions or realized scheduled ignitions since previous step (strictly <= step)
    spot_cnt = sum(
        1
        for ev in decision_ckpt.simulation_events
        if ev.event_type == SimulationEventType.SPOT_IGNITION
        and prev_step < int(ev.step) <= step
    )
    if spot_cnt > 0:
        codes.append(f"SPOT_IGNITION_TRIGGERED({spot_cnt})")

    ign_cnt = sum(
        1
        for ev in decision_ckpt.simulation_events
        if ev.event_type == SimulationEventType.IGNITION_ACCEPTED
        and prev_step < int(ev.step) <= step
    )
    if ign_cnt > 0:
        codes.append(f"REALIZED_IGNITION_DETECTED({ign_cnt})")

    # 2. Causal weather wind-shift detection (with empty-fleet deferral support)
    curr_weather = _resolve_causal_wind(
        decision_ckpt, dataset, step=step, weather_timeline=weather_timeline
    )
    eff_tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    cur_tl_digest = getattr(eff_tl, "timeline_digest", None) if eff_tl is not None else None
    if (
        cur_tl_digest is not None
        and prev_context.last_weather_timeline_digest is not None
        and cur_tl_digest != prev_context.last_weather_timeline_digest
    ):
        codes.append("WEATHER_TIMELINE_UPDATED")
    if curr_weather is not None and prev_context.last_weather is not None:
        prev_deg, prev_spd = prev_context.last_weather
        curr_deg, curr_spd = curr_weather
        ang_delta = abs(((curr_deg - prev_deg + 540.0) % 360.0) - 180.0)
        spd_delta = abs(curr_spd - prev_spd)
        if (
            ang_delta >= cfg.wind_shift_angle_threshold_deg
            or spd_delta >= cfg.wind_shift_speed_delta_m_s
        ):
            if cfg.defer_empty_wind_shift_replan and not deployable_now and burning_now > 0:
                deferred_note = True
            else:
                codes.append(f"WIND_SHIFT_TRIGGERED(d_ang={ang_delta:.1f},d_spd={spd_delta:.2f})")

    if prev_context.pending_deferred_wind_shift and deployable_now and burning_now > 0:
        codes.append("DEFERRED_WIND_SHIFT_CLEARED")

    # 3. Fleet deployability, arrival, refill, recovery, and logistics transitions
    if deployable_now != prev_context.last_deployable_unit_ids:
        codes.append("UNIT_AVAILABILITY_CHANGED")

    if log_mgr is not None:
        cur_dig = log_mgr.digest()
        if cur_dig != prev_context.last_logistics_digest:
            recent_log_types = {
                ev.event_type
                for ev in log_mgr.events
                if prev_step <= int(ev.step) <= step
            }
            if LogisticsEventType.RESOURCE_ARRIVED_AT_INCIDENT in recent_log_types:
                codes.append("DEPOT_UNIT_ARRIVED")
            if LogisticsEventType.REFILL_COMPLETED in recent_log_types:
                codes.append("REFILL_COMPLETED")
            if LogisticsEventType.RECOVERY_COMPLETED in recent_log_types:
                codes.append("RECOVERY_COMPLETED")
            if LogisticsEventType.ROUTE_BLOCKED in recent_log_types:
                codes.append("LOGISTICS_ROUTE_BLOCKED")
            if not any(
                c in codes
                for c in (
                    "DEPOT_UNIT_ARRIVED",
                    "REFILL_COMPLETED",
                    "RECOVERY_COMPLETED",
                    "LOGISTICS_ROUTE_BLOCKED",
                )
            ):
                codes.append("LOGISTICS_STATE_CHANGED")

    # 4. Target invalidation / assignment cancellation check
    if ctrl is not None:
        for uid, prev_fc in prev_context.last_committed_targets.items():
            u_now = ctrl.states.get(uid)
            if u_now is None:
                continue
            if int(sim_state.cell_state[prev_fc[0], prev_fc[1]]) != int(CellState.BURNING):
                codes.append("COMMITTED_TARGET_EXTINGUISHED_OR_BURNED")
                break
            if u_now.assigned_target is None:
                codes.append("COMMITTED_ASSIGNMENT_RELEASED")
                break
        if "COMMITTED_ASSIGNMENT_RELEASED" not in codes and any(
            ev.event_type == AgentEventType.ASSIGNMENT_CANCELLED
            and prev_step <= int(ev.step) <= step
            for ev in decision_ckpt.agent_events
        ):
            codes.append("ASSIGNMENT_CANCELLED")

    # 5. Active perimeter growth / shrink beyond hysteresis band
    if burning_now > 0 and prev_context.last_burning_count > 0:
        rel_change = abs(burning_now - prev_context.last_burning_count) / float(
            prev_context.last_burning_count
        )
        if rel_change >= cfg.perimeter_growth_replan_rel_delta:
            codes.append(f"ACTIVE_PERIMETER_CHANGED({prev_context.last_burning_count}->{burning_now})")

    # 6. Periodic stride boundary (only when fire is active)
    if burning_now > 0 and (
        prev_context.last_replan_step is None
        or (step - prev_context.last_replan_step) >= cfg.replan_interval_steps
    ):
        codes.append("PERIODIC_STRIDE_BOUNDARY")

    # Cancel idle incoming depot units if fire just went to zero without active triggers
    if burning_now == 0 and not codes and log_mgr is not None:
        has_incoming = any(
            r.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
            for r in log_mgr.records.values()
        )
        if has_incoming:
            codes.append("IDLE_INCOMING_LOGISTICS_CANCEL")

    # Suppress futile periodic/perimeter replans while RESOURCE_LIMITED until a true wakeup arrives.
    _RESOURCE_LIMITED_WAKEUP_PREFIXES = (
        "FIRE_EXTINGUISHED",
        "NEW_ACTIVE_FIRE_DETECTED",
        "SPOT_IGNITION_TRIGGERED",
        "REALIZED_IGNITION_DETECTED",
        "WIND_SHIFT_TRIGGERED",
        "DEFERRED_WIND_SHIFT_CLEARED",
        "UNIT_AVAILABILITY_CHANGED",
        "DEPOT_UNIT_ARRIVED",
        "REFILL_COMPLETED",
        "RECOVERY_COMPLETED",
        "LOGISTICS_ROUTE_BLOCKED",
        "WEATHER_TIMELINE_UPDATED",
        "COMMITTED_TARGET_EXTINGUISHED_OR_BURNED",
        "COMMITTED_ASSIGNMENT_RELEASED",
        "ASSIGNMENT_CANCELLED",
        "IDLE_INCOMING_LOGISTICS_CANCEL",
    )
    if (
        prev_context.last_terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED
        and burning_now > 0
        and codes
        and not any(c.startswith(_RESOURCE_LIMITED_WAKEUP_PREFIXES) for c in codes)
    ):
        return ReplanTriggerEvent(
            step=step,
            trigger_codes=("RESOURCE_LIMITED_HOLD_UNTIL_WAKEUP",),
            should_replan=False,
            summary=f"Step {step}: suppressing futile replan while RESOURCE_LIMITED pending capability/weather wakeup.",
        )

    should_replan = bool(codes)
    if not should_replan and deferred_note:
        out_codes: tuple[str, ...] = ("WIND_SHIFT_DEFERRED_NO_UNITS",)
        summary = f"Wind shift deferred at step {step}: zero deployable units available."
    elif not should_replan:
        out_codes = (
            ("NO_ACTIVE_FIRE_HOLD_STEADY",) if burning_now == 0 else ("HOLD_STEADY_WITHIN_STRIDE",)
        )
        summary = f"Step {step}: holding steady ({out_codes[0]})."
    else:
        if deferred_note:
            codes.append("WIND_SHIFT_DEFERRED_NO_UNITS")
        out_codes = tuple(dict.fromkeys(codes))
        summary = f"Step {step}: replanning triggered by {', '.join(out_codes)}."

    return ReplanTriggerEvent(
        step=step,
        trigger_codes=out_codes,
        should_replan=should_replan,
        summary=summary,
    )


def _compute_reachable_unburned_count(
    checkpoint: SimulationCheckpoint,
) -> tuple[bool, int]:
    """Flood-fill UNBURNED fuel reachable from BURNING cells across diagonal-safe Moore-8 links.

    Returns:
        (is_topologically_contained, reachable_unburned_cells_count)
    """
    sim_state = checkpoint.current_state
    cs = sim_state.cell_state
    rows, cols = cs.shape
    burning_mask = cs == int(CellState.BURNING)
    if not burning_mask.any():
        model = checkpoint.spread_model_snapshot
        has_persisting = bool(model.has_active_fronts(sim_state)) if hasattr(model, "has_active_fronts") else False
        return (not has_persisting), (1 if has_persisting else 0)

    surface_passable = cs != int(CellState.NON_BURNABLE)
    unburned_ok = (cs == int(CellState.UNBURNED)) & (sim_state.fuel_remaining > np.float32(0.0))

    visited_unburned = np.zeros((rows, cols), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    br, bc = np.nonzero(burning_mask)
    for r_i, c_i in zip(br.tolist(), bc.tolist()):
        q.append((r_i, c_i))

    reached_cnt = 0
    while q:
        r, c = q.popleft()
        for dr, dc in _MOORE8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if visited_unburned[nr, nc] or not unburned_ok[nr, nc]:
                continue
            if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                surface_passable, r, c, nr, nc, require_both_orthogonal=True
            ):
                continue
            visited_unburned[nr, nc] = True
            reached_cnt += 1
            q.append((nr, nc))

    return (reached_cnt == 0), reached_cnt


def _collect_rejection_reasons(
    task_plan: OperationalTaskPlan | None,
    assignment_plan: MultiAgentAssignmentPlan | None,
    demand_assessment: ResourceDemandAssessment | None,
) -> tuple[list[str], list[str]]:
    """Collect task-level and resource/pair-level rejection strings."""
    task_reasons: list[str] = []
    pair_reasons: list[str] = []
    if task_plan is not None:
        for _, rsn in task_plan.rejected_targets:
            task_reasons.append(str(rsn).upper())
        for td in task_plan.tasks:
            if not td.feasible and td.rejection_reason:
                task_reasons.append(str(td.rejection_reason).upper())
    if assignment_plan is not None:
        for _, _, rsn in assignment_plan.rejected_task_pairs:
            pair_reasons.append(str(rsn).upper())
        for u in assignment_plan.unassigned_resources:
            pair_reasons.append(str(u.reason_code).upper())
    if demand_assessment is not None:
        for rsn in demand_assessment.inventory.unavailable_reasons.values():
            pair_reasons.append(str(rsn).upper())
        for rsn in demand_assessment.shortfall.shortfall_reasons:
            pair_reasons.append(str(rsn).upper())
    return task_reasons, pair_reasons


def _has_usable_water_refill_path(
    logistics_manager: LogisticsRuntimeManager | None,
) -> bool:
    if logistics_manager is None:
        return False
    if not logistics_manager.network.water_access_points:
        return False
    for src in logistics_manager.water_sources.values():
        if src.operational_status == StagingStatus.OPERATIONAL and (
            src.is_assumed_inexhaustible
            or (src.available_water_litres is not None and src.available_water_litres > _EPS)
        ):
            return True
    return False


def _count_pipeline_and_reserve_units(
    checkpoint: SimulationCheckpoint,
    logistics_manager: LogisticsRuntimeManager | None,
    *,
    min_task_effort: float,
    allow_cooperative: bool,
) -> tuple[int, int, float]:
    """Count (committed_units, active_pipeline_or_usable_units, total_usable_capacity)."""
    ctrl = checkpoint.controller_snapshot
    if ctrl is None:
        return 0, 0, 0.0
    min_cap = max(1e-12, float(ctrl.config.dispatch.min_dispatch_capacity_units))
    committed = 0
    usable_or_pipeline = 0
    total_usable_cap = 0.0
    has_water_refill = _has_usable_water_refill_path(logistics_manager)

    for u in ctrl.states.values():
        if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING):
            committed += 1
            usable_or_pipeline += 1
            total_usable_cap += float(u.remaining_capacity_units) * float(u.suppression_effectiveness)
            continue
        is_tank_empty = (
            u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= _EPS
        )
        if u.lifecycle_state in (
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.MOBILISING,
            ResourceLifecycleState.TRAVELLING,
        ):
            usable_or_pipeline += 1
            total_usable_cap += float(u.remaining_capacity_units) * float(u.suppression_effectiveness)
            continue
        if is_tank_empty:
            if has_water_refill and u.spec.as_resource_package().capabilities.refill_compatible is True:
                usable_or_pipeline += 1
                total_usable_cap += float(u.total_capacity_units) * float(u.suppression_effectiveness)
            continue
        eff_cap = float(u.remaining_capacity_units) * float(u.suppression_effectiveness)
        if u.status == UnitStatus.UNAVAILABLE or u.remaining_capacity_units < min_cap:
            continue
        if not allow_cooperative and eff_cap + _EPS < min_task_effort:
            continue
        usable_or_pipeline += 1
        total_usable_cap += eff_cap

    if logistics_manager is not None:
        for rec in logistics_manager.records.values():
            if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                usable_or_pipeline += 1
                cap = float(
                    rec.runtime_capacity_units
                    if rec.runtime_capacity_units is not None
                    else (rec.package.capabilities.suppression_capacity_units or 0.0)
                )
                eff = float(rec.package.capabilities.suppression_effectiveness or 1.0)
                total_usable_cap += cap * eff
            elif (
                rec.location_kind == ResourceLocationKind.STAGING_DEPOT
                and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
                and rec.depot_id is not None
            ):
                depot = logistics_manager.network.depot_by_id(rec.depot_id)
                if depot.operational_status == StagingStatus.OPERATIONAL:
                    usable_or_pipeline += 1
                    cap = float(
                        rec.runtime_capacity_units
                        if rec.runtime_capacity_units is not None
                        else (rec.package.capabilities.suppression_capacity_units or 0.0)
                    )
                    eff = float(rec.package.capabilities.suppression_effectiveness or 1.0)
                    total_usable_cap += cap * eff

    return committed, usable_or_pipeline, total_usable_cap


def classify_incident_terminal_status(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    task_plan: OperationalTaskPlan | None = None,
    demand_assessment: ResourceDemandAssessment | None = None,
    assignment_plan: MultiAgentAssignmentPlan | None = None,
    logistics_manager: LogisticsRuntimeManager | None = None,
) -> tuple[IncidentTerminalStatus, str, bool]:
    """Classify incident status separating containment from extinction & failure modes.

    Returns:
        (terminal_status, terminal_reason_detail, extinction_feasible)
    """
    sim_state = checkpoint.current_state
    step = int(checkpoint.next_step_index)
    horizon = int(checkpoint.original_horizon_steps)
    burning_cnt = int(sim_state.burning_count)
    model = checkpoint.spread_model_snapshot
    has_persisting = (
        bool(model.has_active_fronts(sim_state))
        if hasattr(model, "has_active_fronts")
        else False
    )
    has_known_future_ign = any(s >= step for s in checkpoint.pending_ignitions_dict())

    if burning_cnt == 0 and not has_persisting and not has_known_future_ign:
        return (
            IncidentTerminalStatus.EXTINGUISHED,
            "Zero active burning cells, zero persisting fronts, and zero known future ignitions.",
            True,
        )

    if checkpoint.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
        miss_det = (
            checkpoint.weather_missing_report.detail
            if checkpoint.weather_missing_report is not None
            else f"Weather input exhausted or missing required variables at step {step}."
        )
        return (
            IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED,
            miss_det,
            False,
        )

    is_contained, reachable_unburned = _compute_reachable_unburned_count(checkpoint)
    if is_contained and not has_known_future_ign:
        ext_feas = (
            bool(demand_assessment.extinction_feasible_under_current_inventory)
            if demand_assessment is not None
            else True
        )
        return (
            IncidentTerminalStatus.CONTAINED,
            f"Fire topologically contained (0 reachable unburned cells; {burning_cnt} interior burning cell(s)).",
            ext_feas,
        )

    if checkpoint.completed or step >= horizon:
        if checkpoint.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE:
            return (
                IncidentTerminalStatus.EXTINGUISHED,
                "Simulation completed with EXTINGUISHED_NO_ACTIVE_FIRE.",
                True,
            )
        return (
            IncidentTerminalStatus.HORIZON_REACHED,
            f"Horizon {horizon} step(s) reached with {burning_cnt} burning and {reachable_unburned} reachable unburned cell(s).",
            False,
        )

    ctrl = checkpoint.controller_snapshot
    log_mgr = logistics_manager or (getattr(ctrl, "logistics_manager", None) if ctrl else None)
    allow_coop = bool(
        ctrl is not None
        and ctrl.config.dispatch.allow_multi_unit_same_target
        and ctrl.config.dispatch.max_units_per_target >= 2
    )
    nec_tasks = [
        t for t in (task_plan.tasks if task_plan is not None else ()) if t.base_task.operationally_necessary
    ]
    min_task_effort = (
        min(float(t.base_task.required_effort_units) for t in nec_tasks)
        if nec_tasks
        else float(ctrl.config.suppression.base_effort_threshold_units if ctrl else 18.0)
    )
    committed_cnt, usable_or_pipeline, total_usable_cap = _count_pipeline_and_reserve_units(
        checkpoint,
        log_mgr,
        min_task_effort=min_task_effort,
        allow_cooperative=allow_coop,
    )
    assigned_now = len(assignment_plan.assignments) if assignment_plan is not None else 0
    ext_feas_demand = (
        bool(demand_assessment.extinction_feasible_under_current_inventory)
        if demand_assessment is not None
        else False
    )

    if assigned_now == 0 and committed_cnt == 0:
        task_rsns, pair_rsns = _collect_rejection_reasons(
            task_plan, assignment_plan, demand_assessment
        )
        all_rsns = task_rsns + pair_rsns
        has_unsafe = any(any(tok in r for tok in _UNSAFE_TOKENS) for r in all_rsns)
        has_unreach = any(any(tok in r for tok in _UNREACHABLE_TOKENS) for r in all_rsns)
        has_exhausted = any(any(tok in r for tok in _EXHAUSTED_TOKENS) for r in all_rsns)

        feasible_tasks_cnt = sum(1 for t in nec_tasks if t.feasible)
        # 1. Unsafe to attack (e.g. intensity exceeds every resource cap or burnout unsafe)
        if has_unsafe and (
            (nec_tasks and feasible_tasks_cnt == 0 and not has_unreach)
            or any("INTENSITY" in r for r in pair_rsns)
        ):
            return (
                IncidentTerminalStatus.UNSAFE_TO_ATTACK,
                f"All {len(nec_tasks)} necessary active task(s) exceed resource intensity/safety limits.",
                False,
            )

        # 2. Unreachable (water/terrain/slope blocks all units & depots from necessary tasks)
        # Never classify an incident as UNREACHABLE solely because a subset of units
        # (e.g., across a water corridor) are blocked while reachable-component units
        # are in cooldown or capacity-exhausted.
        unreach_unit_ids: set[str] = set()
        if assignment_plan is not None:
            for u in assignment_plan.unassigned_resources:
                if any(tok in str(u.reason_code).upper() for tok in _UNREACHABLE_TOKENS):
                    unreach_unit_ids.add(u.resource_id)
        if demand_assessment is not None:
            for uid, rsn in demand_assessment.inventory.unavailable_reasons.items():
                if any(tok in str(rsn).upper() for tok in _UNREACHABLE_TOKENS):
                    unreach_unit_ids.add(uid)

        reachable_usable_or_pipeline = usable_or_pipeline
        reachable_usable_cap = total_usable_cap
        if ctrl is not None:
            reachable_usable_or_pipeline = 0
            reachable_usable_cap = 0.0
            min_cap = max(1e-12, float(ctrl.config.dispatch.min_dispatch_capacity_units))
            has_water_refill = _has_usable_water_refill_path(log_mgr)
            for uid, u in ctrl.states.items():
                if uid in unreach_unit_ids:
                    continue
                if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING):
                    reachable_usable_or_pipeline += 1
                    reachable_usable_cap += float(u.remaining_capacity_units) * float(u.suppression_effectiveness)
                    continue
                is_tank_empty = (
                    u.water_tank_capacity_litres is not None
                    and u.remaining_water_litres is not None
                    and u.remaining_water_litres <= _EPS
                )
                if is_tank_empty:
                    if has_water_refill and u.spec.as_resource_package().capabilities.refill_compatible is True:
                        reachable_usable_or_pipeline += 1
                        reachable_usable_cap += float(u.total_capacity_units) * float(u.suppression_effectiveness)
                    continue
                eff_cap = float(u.remaining_capacity_units) * float(u.suppression_effectiveness)
                if u.status == UnitStatus.UNAVAILABLE or u.remaining_capacity_units < min_cap:
                    continue
                if not allow_coop and eff_cap + _EPS < min_task_effort:
                    continue
                reachable_usable_or_pipeline += 1
                reachable_usable_cap += eff_cap
            if log_mgr is not None:
                for rid, rec in log_mgr.records.items():
                    if rid in ctrl.states or rid in unreach_unit_ids:
                        continue
                    if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT or (
                        rec.location_kind == ResourceLocationKind.STAGING_DEPOT
                        and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
                        and rec.depot_id is not None
                        and log_mgr.network.depot_by_id(rec.depot_id).operational_status == StagingStatus.OPERATIONAL
                    ):
                        cap = float(
                            rec.runtime_capacity_units
                            if rec.runtime_capacity_units is not None
                            else (rec.package.capabilities.suppression_capacity_units or 0.0)
                        )
                        eff = float(rec.package.capabilities.suppression_effectiveness or 1.0)
                        reachable_usable_or_pipeline += 1
                        reachable_usable_cap += cap * eff

        has_cooldown_or_cap_deficit = any(
            tok in r
            for r in all_rsns
            for tok in (
                "ON_COOLDOWN",
                "COOLDOWN",
                "NO_BURNOUT_FEASIBLE",
                "BURNOUT_INFEASIBLE",
                "ON_REFILLING",
                "ON_RECOVERING",
            )
        )
        has_reachable_unit_blocked_by_resource = (
            ctrl is not None
            and any(uid not in unreach_unit_ids for uid in ctrl.states)
        )
        all_tasks_unreachable = bool(nec_tasks) and all(
            not t.feasible and not t.crew_access_component_ids for t in nec_tasks
        )
        if has_unreach and (
            all_tasks_unreachable
            or (
                demand_assessment is not None
                and demand_assessment.necessary_task_count > 0
                and demand_assessment.shortfall.unreachable_necessary_tasks_count
                >= demand_assessment.necessary_task_count
            )
            or (
                not has_exhausted
                and not has_cooldown_or_cap_deficit
                and not has_reachable_unit_blocked_by_resource
                and not has_unsafe
                and usable_or_pipeline > 0
            )
        ):
            return (
                IncidentTerminalStatus.UNREACHABLE,
                f"Active fire ({burning_cnt} burning, {reachable_unburned} reachable unburned) is isolated behind water/terrain barriers.",
                False,
            )

        # 3. Resource limited (no remaining reachable usable capacity/units or deficit with zero pipeline)
        if (
            reachable_usable_or_pipeline == 0
            or reachable_usable_cap + _EPS < min_task_effort
            or (has_exhausted and assigned_now == 0)
        ):
            return (
                IncidentTerminalStatus.RESOURCE_LIMITED,
                f"Insufficient reachable deliverable capacity ({reachable_usable_cap:.1f} usable units) against {burning_cnt} burning cell(s).",
                False,
            )

    if demand_assessment is not None and not ext_feas_demand and usable_or_pipeline == 0:
        return (
            IncidentTerminalStatus.RESOURCE_LIMITED,
            f"Resource deficit against {burning_cnt} active burning cell(s) with zero remaining usable units.",
            False,
        )

    return (
        IncidentTerminalStatus.ACTIVE,
        (
            f"Active incident at step {step}: {burning_cnt} burning, "
            f"{reachable_unburned} reachable unburned, {assigned_now} newly assigned, "
            f"{committed_cnt} committed."
        ),
        ext_feas_demand,
    )


def _build_hold_steady_assignment_plan(
    checkpoint: SimulationCheckpoint,
    logistics_manager: LogisticsRuntimeManager | None,
    *,
    step: int,
    elapsed_minutes: float,
    reason_detail: str,
) -> MultiAgentAssignmentPlan:
    ctrl = checkpoint.controller_snapshot
    unassigned: list[UnassignedResourceExplanation] = []
    if ctrl is not None:
        for uid in sorted(ctrl.states):
            u = ctrl.states[uid]
            rec = logistics_manager.records.get(uid) if logistics_manager is not None else None
            lc_state = (
                rec.lifecycle_state.value
                if rec is not None
                else (u.lifecycle_state.value if u.lifecycle_state else u.status.value)
            )
            loc_kind = rec.location_kind.value if rec is not None else ResourceLocationKind.AT_INCIDENT.value
            if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING):
                code = "ALREADY_COMMITTED"
                detail = f"Unit {uid} continuing active mission ({u.status.value})."
            elif u.lifecycle_state == ResourceLifecycleState.REFILLING:
                code = "ON_REFILLING"
                detail = f"Unit {uid} refilling water tank."
            elif u.lifecycle_state == ResourceLifecycleState.RECOVERING:
                code = "ON_RECOVERING"
                detail = f"Unit {uid} in recovery."
            elif u.status == UnitStatus.COOLDOWN or u.remaining_cooldown_minutes > _EPS:
                code = "ON_COOLDOWN"
                detail = f"Unit {uid} cooling down ({u.remaining_cooldown_minutes:.1f} min remaining)."
            elif u.status == UnitStatus.UNAVAILABLE or u.remaining_capacity_units <= _EPS:
                code = "CAPACITY_EXHAUSTED"
                detail = f"Unit {uid} unavailable or exhausted."
            else:
                code = "REPLAN_HELD_STEADY"
                detail = reason_detail
            unassigned.append(
                UnassignedResourceExplanation(
                    resource_id=uid,
                    lifecycle_state=lc_state,
                    location_kind=loc_kind,
                    reason_code=code,
                    detail=detail,
                )
            )
    if logistics_manager is not None:
        incident_ids = set(ctrl.states) if ctrl is not None else set()
        for rid in sorted(logistics_manager.records):
            if rid in incident_ids:
                continue
            rec = logistics_manager.records[rid]
            unassigned.append(
                UnassignedResourceExplanation(
                    resource_id=rid,
                    lifecycle_state=rec.lifecycle_state.value,
                    location_kind=rec.location_kind.value,
                    reason_code=f"LOGISTICS_{rec.location_kind.value}",
                    detail=f"Resource {rid} in {rec.location_kind.value} ({rec.lifecycle_state.value}).",
                )
            )
    return MultiAgentAssignmentPlan(
        step=step,
        elapsed_minutes=elapsed_minutes,
        assignments=(),
        unassigned_resources=tuple(unassigned),
        rejected_task_pairs=(),
        cooperative_groups={},
        total_marginal_benefit_cells=0.0,
        duplicate_assignment_prevented_count=0,
        dispatch_plan=DispatchPlan(),
        wall_time_ms=0.0,
    )


def _sync_demand_for_logistics(
    demand: ResourceDemandAssessment,
    assignment_plan: MultiAgentAssignmentPlan,
    task_plan: OperationalTaskPlan,
) -> ResourceDemandAssessment:
    """Align `optimal_recommended_deployment` with authoritative Phase 7 assignments for depot mobilisation."""
    if not assignment_plan.assignments:
        return demand
    task_by_id: dict[str, OperationalTaskDescriptor] = {t.task_id: t for t in task_plan.tasks}
    recs: list[RecommendedUnitAssignment] = []
    for a in assignment_plan.assignments:
        td = task_by_id.get(a.task_id)
        if td is None:
            continue
        recs.append(
            RecommendedUnitAssignment(
                unit_id=a.resource_id,
                task_id=a.task_id,
                fire_cell=a.fire_cell,
                engagement_cell=a.engagement_cell,
                eta_minutes=a.travel_eta_minutes,
                distance_m=a.route.total_distance_m,
                required_effort_units=td.base_task.required_effort_units,
                expected_spread_prevented_cells=a.expected_spread_prevented_cells,
                task_category=td.base_task.category,
            )
        )
    if not recs:
        return demand
    return replace(demand, optimal_recommended_deployment=tuple(recs))


def _sanitize_summary_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = None
        else:
            out[k] = v
    return out


def coordinate_extinction_step(
    decision_ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    prev_context: CoordinatorStepContext | None = None,
    force_replan: bool = False,
    config: ExtinctionCoordinatorConfig | None = None,
    weather_timeline: Any | None = None,
) -> tuple[UnifiedExtinctionDecision, CoordinatorStepContext]:
    """Execute one unified, non-duplicative CAUSAL_ONLY adaptive extinction coordination step."""
    t0 = time.perf_counter()
    _validate_causal_stage1_checkpoint(
        decision_ckpt, dataset, caller="coordinate_extinction_step"
    )
    cfg = config or ExtinctionCoordinatorConfig()
    step = int(decision_ckpt.next_step_index)
    elapsed_min = float(step * decision_ckpt.config.step_minutes)
    ctrl = decision_ckpt.controller_snapshot
    assert ctrl is not None
    log_mgr: LogisticsRuntimeManager | None = getattr(ctrl, "logistics_manager", None)
    burning_cnt = int(decision_ckpt.current_state.burning_count)
    curr_weather = _resolve_causal_wind(
        decision_ckpt, dataset, step=step, weather_timeline=weather_timeline
    )
    eff_tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    cur_tl_digest = getattr(eff_tl, "timeline_digest", None) if eff_tl is not None else None

    trigger = evaluate_replan_triggers(
        decision_ckpt,
        dataset,
        prev_context=prev_context,
        force_replan=force_replan,
        config=cfg,
        weather_timeline=weather_timeline,
    )
    demand_cfg = cfg.resource_demand_config or ResourceDemandConfig(
        strategic_horizon_steps=cfg.strategic_horizon_steps,
        wind_shift_angle_threshold_deg=cfg.wind_shift_angle_threshold_deg,
        wind_shift_speed_delta_m_s=cfg.wind_shift_speed_delta_m_s,
    )

    step_strat: StrategicContainmentAssessment | None = None
    ws_impact_dict: dict[str, Any] | None = None
    demand: ResourceDemandAssessment | None = None
    task_plan: OperationalTaskPlan | None = None
    assignment_plan: MultiAgentAssignmentPlan | None = None
    logistics_plan: LogisticsSchedulePlan | None = None

    if burning_cnt == 0:
        # Zero active fire: avoid strategic rollouts; keep demand/tasks lightweight & cancel idle incoming.
        if (
            prev_context is not None
            and prev_context.last_demand is not None
            and prev_context.last_demand.active_burning_cells_count == 0
            and not trigger.should_replan
        ):
            demand = prev_context.last_demand
        else:
            demand = estimate_incident_resource_demand(
                decision_ckpt,
                dataset,
                assets=assets,
                strategic_assessment=None,
                previous_assessment=prev_context.last_demand if prev_context else None,
                recalculation_reason=(
                    "FIRE_EXTINGUISHED"
                    if (prev_context is not None and prev_context.last_burning_count > 0)
                    else "NO_ACTIVE_FIRE"
                ),
                config=demand_cfg,
                weather_timeline=weather_timeline,
            )
        task_plan = build_operational_task_plan(
            decision_ckpt,
            dataset,
            demand_assessment=demand,
            strategic_assessment=None,
            assets=assets,
            config=cfg.task_config,
            weather_timeline=weather_timeline,
        )
        if trigger.should_replan:
            assignment_plan = assign_resources_to_tasks(
                decision_ckpt,
                dataset,
                task_plan=task_plan,
                demand_assessment=demand,
                logistics_manager=log_mgr,
                assets=assets,
                config=cfg.assignment_config,
            )
        else:
            assignment_plan = _build_hold_steady_assignment_plan(
                decision_ckpt,
                log_mgr,
                step=step,
                elapsed_minutes=elapsed_min,
                reason_detail="Zero active burning cells.",
            )
        if cfg.schedule_logistics and log_mgr is not None and trigger.should_replan:
            logistics_plan = schedule_logistics_actions(
                log_mgr,
                demand,
                sim_state=decision_ckpt.current_state,
                dataset=dataset,
                incident_states=dict(ctrl.states),
                step=step,
                elapsed_minutes=elapsed_min,
                config=cfg.logistics_scheduler_config,
                execute_actions=False,
            )
    elif trigger.should_replan:
        # 1. Strategic projection (executed at most once per step and shared downstream).
        if cfg.strategic_layer_enabled:
            step_strat = assess_strategic_containment(
                decision_ckpt,
                dataset,
                assets=assets,
                config=StrategicPlanConfig(
                    strategic_horizon_steps=cfg.strategic_horizon_steps,
                    forbid_synthetic_assets=cfg.forbid_synthetic_assets,
                ),
                weather_timeline=weather_timeline,
            )
            if (
                prev_context is not None
                and prev_context.last_strategic is not None
                and any(c.startswith("WIND_SHIFT_TRIGGERED") for c in trigger.trigger_codes)
            ):
                active_tgts = tuple(_committed_targets_by_unit(decision_ckpt).values())
                ws_impact_dict = evaluate_wind_shift_strategic_impact(
                    prev_context.last_strategic,
                    step_strat,
                    active_assigned_targets=active_tgts,
                ).to_dict()

        # 2. Resource demand (reusing `step_strat` so strategic rollouts never duplicate).
        recalc_demand = prev_context is None or prev_context.last_demand is None
        if not recalc_demand and prev_context is not None:
            recalc_demand, demand_rsn = should_recalculate_demand(
                prev_context.last_demand,
                decision_ckpt,
                dataset,
                last_weather=prev_context.last_weather,
                config=demand_cfg,
                weather_timeline=weather_timeline,
            )
            if not recalc_demand and any(
                c.startswith(("WIND_SHIFT", "SPOT_IGNITION", "DEFERRED_WIND_SHIFT", "FORCE_REPLAN"))
                for c in trigger.trigger_codes
            ):
                recalc_demand = True
                demand_rsn = trigger.trigger_codes[0]
        else:
            demand_rsn = trigger.trigger_codes[0]

        if recalc_demand:
            demand = estimate_incident_resource_demand(
                decision_ckpt,
                dataset,
                assets=assets,
                strategic_assessment=step_strat,
                previous_assessment=prev_context.last_demand if prev_context else None,
                recalculation_reason=demand_rsn,
                config=demand_cfg,
                weather_timeline=weather_timeline,
            )
        else:
            assert prev_context is not None and prev_context.last_demand is not None
            demand = prev_context.last_demand

        # 3. Dynamic sector & operational task plan (Agent 1).
        task_plan = build_operational_task_plan(
            decision_ckpt,
            dataset,
            demand_assessment=demand,
            strategic_assessment=step_strat,
            assets=assets,
            config=cfg.task_config,
            weather_timeline=weather_timeline,
        )

        # 4. Multi-agent cooperative resource assignment (Agent 2).
        assignment_plan = assign_resources_to_tasks(
            decision_ckpt,
            dataset,
            task_plan=task_plan,
            demand_assessment=demand,
            logistics_manager=log_mgr,
            assets=assets,
            config=cfg.assignment_config,
        )

        # 5. Bounded depot mobilisation, water refill & wait advisories (aligned to assignments).
        if cfg.schedule_logistics and log_mgr is not None:
            aligned_demand = _sync_demand_for_logistics(demand, assignment_plan, task_plan)
            logistics_plan = schedule_logistics_actions(
                log_mgr,
                aligned_demand,
                sim_state=decision_ckpt.current_state,
                dataset=dataset,
                incident_states=dict(ctrl.states),
                step=step,
                elapsed_minutes=elapsed_min,
                config=cfg.logistics_scheduler_config,
                execute_actions=False,
            )
    else:
        # Hold steady within replan stride: reuse cached strategic/demand/task state, emit empty DispatchPlan.
        assert prev_context is not None
        step_strat = prev_context.last_strategic
        demand = prev_context.last_demand
        if demand is None:
            demand = estimate_incident_resource_demand(
                decision_ckpt,
                dataset,
                assets=assets,
                strategic_assessment=step_strat,
                previous_assessment=None,
                recalculation_reason="HOLD_STEADY_INITIAL_DEMAND",
                config=demand_cfg,
            )
        task_plan = (
            prev_context.last_task_plan
            if prev_context.last_task_plan is not None
            else build_operational_task_plan(
                decision_ckpt,
                dataset,
                demand_assessment=demand,
                strategic_assessment=step_strat,
                assets=assets,
                config=cfg.task_config,
            )
        )
        assignment_plan = _build_hold_steady_assignment_plan(
            decision_ckpt,
            log_mgr,
            step=step,
            elapsed_minutes=elapsed_min,
            reason_detail=trigger.summary,
        )

    assert task_plan is not None and assignment_plan is not None and demand is not None

    term_status, term_detail, ext_feasible = classify_incident_terminal_status(
        decision_ckpt,
        dataset,
        task_plan=task_plan,
        demand_assessment=demand,
        assignment_plan=assignment_plan,
        logistics_manager=log_mgr,
    )

    demand_summary = _sanitize_summary_dict(demand.to_summary_dict())
    demand_summary["replan_triggered"] = bool(trigger.should_replan)
    if step_strat is not None:
        demand_summary["strategic_summary"] = step_strat.to_trace_summary()
    if ws_impact_dict is not None:
        demand_summary["wind_shift_strategic_impact"] = ws_impact_dict

    total_ms = (time.perf_counter() - t0) * 1000.0
    decision = UnifiedExtinctionDecision(
        step=step,
        elapsed_minutes=elapsed_min,
        replan_trigger=trigger,
        terminal_status=term_status,
        terminal_reason_detail=term_detail,
        extinction_feasible=ext_feasible,
        task_plan=task_plan,
        assignment_plan=assignment_plan,
        logistics_plan=logistics_plan,
        demand_summary=demand_summary,
        total_step_wall_time_ms=total_ms,
    )

    # Compute post-decision committed targets & deferred wind-shift flag for next step
    committed_after = _committed_targets_by_unit(decision_ckpt)
    for dec in assignment_plan.dispatch_plan.decisions:
        committed_after[dec.unit_id] = dec.target.fire_cell

    if "WIND_SHIFT_DEFERRED_NO_UNITS" in trigger.trigger_codes:
        next_pending_ws = True
    elif trigger.should_replan:
        next_pending_ws = False
    else:
        next_pending_ws = prev_context.pending_deferred_wind_shift if prev_context else False

    next_context = CoordinatorStepContext(
        step=step,
        last_replan_step=(
            step if trigger.should_replan else (prev_context.last_replan_step if prev_context else None)
        ),
        last_weather=curr_weather if (trigger.should_replan or prev_context is None) else prev_context.last_weather,
        last_strategic=step_strat,
        last_demand=demand,
        last_task_plan=task_plan,
        last_assignment_plan=assignment_plan,
        last_decision=decision,
        last_burning_count=burning_cnt,
        last_deployable_unit_ids=_deployable_candidate_ids(decision_ckpt),
        last_committed_targets=committed_after,
        last_logistics_digest=log_mgr.digest() if log_mgr is not None else None,
        pending_deferred_wind_shift=next_pending_ws,
        last_terminal_status=term_status,
        last_weather_timeline_digest=cur_tl_digest,
    )
    return decision, next_context


__all__ = [
    "CoordinatorStepContext",
    "ExtinctionCoordinatorConfig",
    "classify_incident_terminal_status",
    "coordinate_extinction_step",
    "evaluate_replan_triggers",
]

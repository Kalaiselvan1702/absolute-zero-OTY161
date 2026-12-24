"""Bounded multi-agent resource-to-task assignment & cooperative suppression (Phase 7).

Assigns ALL configured incident resources (arbitrary fleet size N, zero fixed
4/8-unit caps) to operational tasks from `OperationalTaskPlan` while enforcing:
  - Phase 5 `OperationalResourcePackage` capabilities (supported task categories,
    maximum fireline intensity, effective engagement range, water tank levels,
    lifecycle states, and strict crew+apparatus single counting).
  - Phase 6 logistics ownership & timing (staged depot, MOBILISING, TRAVELLING,
    RETURNING, REFILLING, RECOVERING, COOLDOWN, and already-committed units
    never inflate current incident capacity and receive explicit explanations).
  - Bounded bipartite + conflict-corrected assignment with cooperative coalition
    rescue and diminishing-returns checks via `resolve_cell_suppression_interval`
    so two crews are never credited with the same prevented spread area.
  - Hierarchical safety-first objectives (hard constraints -> critical/asset/
    chokepoint spread prevention -> extinction progress & speed -> travel/water
    conservation) producing an authoritative `DispatchPlan`.

Complexity (grid R x C, eligible incident units U, active tasks T, max per target M):
  - Route precomputation: O(U * R * C * log(R * C)) via single-source Dijkstra
    (reusing cached static traversability components).
  - Bipartite primary matching: O((U + T)^3) via Jonker-Volgenant (`linear_sum_assignment`),
    bounded by `max_candidate_tasks` if configured.
  - Cooperative rescue & acceleration: O(T * M * U) calls to `resolve_cell_suppression_interval`.
  - Space: O(U * T + R * C).
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.agents.contracts import (
    AgentRuntimeState,
    PlannedRoute,
    SuppressionTarget,
)
from fireline.agents.dispatch import (
    DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
    AssignmentRejection,
    DispatchConfig,
    DispatchDecision,
    DispatchPlan,
    is_solo_action_burnout_feasible,
)
from fireline.agents.pathfinding import compute_single_source_routes, find_shortest_path
from fireline.agents.suppression import (
    SuppressionConfig,
    resolve_cell_suppression_interval,
)
from fireline.agents.targets import find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityPolicy,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.logistics import ResourceLocationKind
from fireline.contracts.units import (
    OperationalResourcePackage,
    ResourceLifecycleState,
    UnitStatus,
    unit_status_to_lifecycle_state,
)
from fireline.optimization.extinction_contracts import (
    ExtendedTaskRole,
    MultiAgentAssignmentPlan,
    OperationalTaskDescriptor,
    OperationalTaskPlan,
    ResourceAssignmentDecision,
    UnassignedResourceExplanation,
)
from fireline.optimization.resource_demand import ResourceDemandAssessment
from fireline.prediction.assets import AssetDataset
from fireline.simulation.checkpoint import SimulationCheckpoint
from fireline.simulation.state import CellState

_EPS = 1e-9
_INFEASIBLE_COST = 1e9

_CRITICAL_ROLES: frozenset[ExtendedTaskRole] = frozenset(
    {
        ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION,
        ExtendedTaskRole.CHOKEPOINT_PROTECTION,
        ExtendedTaskRole.STRATEGIC_CORRIDOR,
        ExtendedTaskRole.HEAD_FIRE,
        ExtendedTaskRole.ISOLATED_SPOT_FIRE,
    }
)


@dataclass(frozen=True)
class ResourceAssignmentConfig:
    """Explicit configuration for Phase 7 multi-agent resource-to-task assignment."""

    allow_multi_unit_same_target: bool | None = None
    max_units_per_target: int | None = None
    burnout_safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN
    min_marginal_benefit_cells: float = 0.05
    min_cooperative_time_gain_min: float = 0.25
    cooperative_diminishing_returns_penalty: float = 0.15
    travel_cost_weight_per_min: float = 0.06
    water_conservation_weight: float = 0.02
    chokepoint_priority_bonus: float = 1.5
    asset_protection_priority_bonus: float = 3.0
    head_fire_priority_bonus: float = 1.0
    spot_fire_priority_bonus: float = 1.25
    chokepoint_reserve_count: int = 0
    max_candidate_tasks: int | None = None
    require_positive_marginal_benefit: bool = True
    cooperative_coalition_beam: int = 8

    def __post_init__(self) -> None:
        if self.max_units_per_target is not None and (
            isinstance(self.max_units_per_target, bool) or int(self.max_units_per_target) < 1
        ):
            raise ValueError(
                f"max_units_per_target must be >= 1 or None, got {self.max_units_per_target!r}"
            )
        for name in (
            "burnout_safety_margin_min",
            "min_marginal_benefit_cells",
            "min_cooperative_time_gain_min",
            "cooperative_diminishing_returns_penalty",
            "travel_cost_weight_per_min",
            "water_conservation_weight",
            "chokepoint_priority_bonus",
            "asset_protection_priority_bonus",
            "head_fire_priority_bonus",
            "spot_fire_priority_bonus",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if isinstance(self.chokepoint_reserve_count, bool) or int(self.chokepoint_reserve_count) < 0:
            raise ValueError("chokepoint_reserve_count must be an int >= 0.")
        if self.max_candidate_tasks is not None and (
            isinstance(self.max_candidate_tasks, bool) or int(self.max_candidate_tasks) < 1
        ):
            raise ValueError("max_candidate_tasks must be >= 1 or None.")
        if isinstance(self.cooperative_coalition_beam, bool) or int(self.cooperative_coalition_beam) < 1:
            raise ValueError("cooperative_coalition_beam must be >= 1.")


@dataclass(frozen=True)
class _EngagementOption:
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    route: PlannedRoute
    engagement_distance_m: float


@dataclass(frozen=True)
class _EvaluatedCandidate:
    unit_id: str
    task: OperationalTaskDescriptor
    option: _EngagementOption
    marginal_benefit_score: float
    marginal_spread_prevented: float
    expected_completion_min: float | None
    expected_cap_used: float
    expected_water_litres: float | None
    effective_rate: float


def _usable_capacity_units(u: AgentRuntimeState) -> float:
    """Return deliverable capacity units bounded by calibrated remaining water when present."""
    cap = max(0.0, float(u.remaining_capacity_units))
    prof = getattr(u.spec, "resource_profile", None)
    lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
    if (
        u.water_tank_capacity_litres is not None
        and u.remaining_water_litres is not None
        and lpu is not None
        and float(lpu) > 0.0
    ):
        cap = min(cap, max(0.0, float(u.remaining_water_litres)) / float(lpu))
    return cap


def _remaining_route_eta_minutes(u: AgentRuntimeState) -> float:
    """Compute remaining travel time along an already-committed unit's planned route."""
    if u.status == UnitStatus.SUPPRESSING or u.planned_route is None:
        return 0.0
    rt = u.planned_route
    idx = int(u.route_leg_index)
    if idx >= rt.num_legs:
        return 0.0
    cur_len = max(1e-9, float(rt.leg_distances_m[idx]))
    rem_frac = max(0.0, min(1.0, 1.0 - (float(u.leg_progress_m) / cur_len)))
    rem_time = float(rt.leg_travel_times_min[idx]) * rem_frac
    if idx + 1 < rt.num_legs:
        rem_time += math.fsum(rt.leg_travel_times_min[idx + 1 :])
    return max(0.0, rem_time)


def _capture_fraction(steps_to_complete: int) -> float:
    """Fraction of task downstream spread prevented as a decreasing function of steps to suppress."""
    if steps_to_complete <= 1:
        return 1.0
    if steps_to_complete == 2:
        return 0.75
    if steps_to_complete == 3:
        return 0.55
    return max(0.25, 1.0 / (1.0 + 0.35 * float(steps_to_complete - 1)))


def _task_base_spread_prevented(task: OperationalTaskDescriptor) -> float:
    bt = task.base_task
    val = float(bt.expected_spread_prevented_cells)
    if val <= _EPS and bt.unburned_neighbor_count > 0:
        val = max(0.0, float(bt.projected_downstream_spread_cells))
    return max(0.0, val)


def _task_tier1_bonus(task: OperationalTaskDescriptor, cfg: ResourceAssignmentConfig) -> float:
    bt = task.base_task
    bonus = 0.0
    if task.role == ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION or bt.asset_criticality > 0.0:
        bonus += cfg.asset_protection_priority_bonus * max(1.0, float(bt.asset_criticality))
    if task.role in (
        ExtendedTaskRole.CHOKEPOINT_PROTECTION,
        ExtendedTaskRole.STRATEGIC_CORRIDOR,
    ):
        bonus += cfg.chokepoint_priority_bonus
    if task.role == ExtendedTaskRole.HEAD_FIRE:
        bonus += cfg.head_fire_priority_bonus
    if task.role == ExtendedTaskRole.ISOLATED_SPOT_FIRE or bt.is_spot_ignition_front:
        bonus += cfg.spot_fire_priority_bonus
    return bonus


def _is_critical_task(task: OperationalTaskDescriptor) -> bool:
    return task.role in _CRITICAL_ROLES or float(task.base_task.asset_criticality) > 0.0


def _make_target_for_option(
    task: OperationalTaskDescriptor,
    opt: _EngagementOption,
    *,
    step: int,
    elapsed_min: float,
) -> SuppressionTarget:
    return SuppressionTarget(
        target_id=task.task_id or f"fire:{opt.fire_cell[0]},{opt.fire_cell[1]}",
        fire_row=opt.fire_cell[0],
        fire_col=opt.fire_cell[1],
        engagement_row=opt.engagement_cell[0],
        engagement_col=opt.engagement_cell[1],
        engagement_distance_m=opt.engagement_distance_m,
        assigned_step=step,
        assigned_at_minutes=elapsed_min,
    )


def _evaluate_coalition_addition(
    unit: AgentRuntimeState,
    task: OperationalTaskDescriptor,
    opt: _EngagementOption,
    *,
    prior_windows: list[tuple[AgentRuntimeState, float]],
    cur_effort: float,
    req_effort: float,
    burnout_t: float | None,
    step: int,
    elapsed_min: float,
    dt_min: float,
    cfg: ResourceAssignmentConfig,
) -> tuple[bool, str, _EvaluatedCandidate | None]:
    """Evaluate marginal spread reduction & completion of adding `unit` to `prior_windows`."""
    usable_cap = _usable_capacity_units(unit)
    eff_rate = max(1e-9, float(unit.suppression_rate_units_per_min) * float(unit.suppression_effectiveness))
    if usable_cap <= _EPS:
        return False, "INSUFFICIENT_REMAINING_CAPACITY", None

    tgt = _make_target_for_option(task, opt, step=step, elapsed_min=elapsed_min)
    u_view = replace(unit, assigned_target=tgt, remaining_capacity_units=usable_cap)
    t_arr = elapsed_min + float(opt.route.estimated_travel_minutes)

    all_windows = [*prior_windows, (u_view, t_arr)]
    max_arr = max(ts for _, ts in all_windows)
    if burnout_t is not None and math.isfinite(burnout_t):
        eval_end = max(elapsed_min + dt_min, float(burnout_t) + 1e-6)
    else:
        eval_end = max(elapsed_min + dt_min, max_arr + 180.0)

    # Prior baseline
    if prior_windows:
        _, _, sup_prior, t_done_prior = resolve_cell_suppression_interval(
            prior_windows,
            current_cell_effort_units=cur_effort,
            required_effort_units=req_effort,
            step=step,
            interval_end_minutes=eval_end,
            burnout_elapsed_minutes=burnout_t,
        )
        if (
            sup_prior
            and burnout_t is not None
            and math.isfinite(burnout_t)
            and t_done_prior is not None
            and t_done_prior > float(burnout_t) - float(cfg.burnout_safety_margin_min) + _EPS
        ):
            sup_prior = False
            t_done_prior = None
    else:
        sup_prior = cur_effort >= req_effort - _EPS
        t_done_prior = elapsed_min if sup_prior else None

    # Augmented coalition
    outcomes_with, _, sup_with, t_done_with = resolve_cell_suppression_interval(
        all_windows,
        current_cell_effort_units=cur_effort,
        required_effort_units=req_effort,
        step=step,
        interval_end_minutes=eval_end,
        burnout_elapsed_minutes=burnout_t,
    )

    if not sup_with:
        return False, "BURNOUT_INFEASIBLE", None
    if (
        burnout_t is not None
        and math.isfinite(burnout_t)
        and t_done_with is not None
        and t_done_with > float(burnout_t) - float(cfg.burnout_safety_margin_min) + _EPS
    ):
        return False, "BURNOUT_INFEASIBLE", None

    out_u = outcomes_with.get(unit.unit_id)
    cap_used = float(out_u.capacity_consumed_units) if out_u is not None else 0.0
    if prior_windows and cap_used <= 1e-6:
        return False, "NO_POSITIVE_MARGINAL_BENEFIT", None

    steps_prior = (
        max(1, int(math.ceil(max(0.0, float(t_done_prior) - elapsed_min) / max(1e-6, dt_min))))
        if (sup_prior and t_done_prior is not None)
        else None
    )
    steps_with = (
        max(1, int(math.ceil(max(0.0, float(t_done_with) - elapsed_min) / max(1e-6, dt_min))))
        if t_done_with is not None
        else 1
    )

    frac_prior = _capture_fraction(steps_prior) if steps_prior is not None else 0.0
    frac_with = _capture_fraction(steps_with)
    delta_frac = max(0.0, frac_with - frac_prior)

    s_total = _task_base_spread_prevented(task)
    marginal_spread = delta_frac * s_total

    # If prior already achieves step-1 suppression, a second unit yields zero extra spread reduction.
    if prior_windows and delta_frac <= _EPS:
        return False, "NO_POSITIVE_MARGINAL_BENEFIT", None
    if cfg.require_positive_marginal_benefit and marginal_spread < float(cfg.min_marginal_benefit_cells) - _EPS:
        return False, "NO_POSITIVE_MARGINAL_BENEFIT", None

    prof = getattr(unit.spec, "resource_profile", None)
    lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
    water_used = (
        min(float(unit.remaining_water_litres), cap_used * float(lpu))
        if (lpu is not None and unit.remaining_water_litres is not None)
        else None
    )

    tier1 = _task_tier1_bonus(task, cfg)
    progress_bonus = 0.35 * (cur_effort / max(1e-6, req_effort)) if cur_effort > _EPS else 0.0
    rel_done_min = max(0.0, float(t_done_with) - elapsed_min) if t_done_with is not None else float(opt.route.estimated_travel_minutes)
    speed_bonus = 0.25 / (1.0 + 0.1 * rel_done_min)
    travel_pen = cfg.travel_cost_weight_per_min * float(opt.route.estimated_travel_minutes)
    water_pen = cfg.water_conservation_weight * (cap_used / max(1.0, usable_cap))
    coop_pen = cfg.cooperative_diminishing_returns_penalty * float(len(prior_windows)) if prior_windows else 0.0

    score = (
        marginal_spread * (1.0 + 0.25 * tier1)
        + 0.12 * float(task.base_task.priority_score) * delta_frac
        + progress_bonus
        + speed_bonus
        - travel_pen
        - water_pen
        - coop_pen
    )

    return True, "FEASIBLE", _EvaluatedCandidate(
        unit_id=unit.unit_id,
        task=task,
        option=opt,
        marginal_benefit_score=score,
        marginal_spread_prevented=marginal_spread,
        expected_completion_min=t_done_with,
        expected_cap_used=cap_used,
        expected_water_litres=water_used,
        effective_rate=eff_rate,
    )


def assign_resources_to_tasks(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    task_plan: OperationalTaskPlan,
    demand_assessment: ResourceDemandAssessment,
    logistics_manager: Any | None = None,
    assets: AssetDataset | None = None,
    config: ResourceAssignmentConfig | None = None,
) -> MultiAgentAssignmentPlan:
    """Assign configured incident resources to operational tasks with cooperative checks.

    Never mutates `checkpoint`, `dataset`, `task_plan`, `demand_assessment`, or
    `logistics_manager`. Enforces Phase 5 capabilities, Phase 6 logistics ownership
    and timing, zero duplicate assignments, and marginal-benefit diminishing returns.
    """
    del assets, demand_assessment  # tasks & capability audit already fused into task_plan / checkpoint
    t0 = time.perf_counter()
    cfg = config or ResourceAssignmentConfig()

    sim_state = checkpoint.current_state
    step = int(checkpoint.next_step_index)
    elapsed_min = float(sim_state.elapsed_minutes)
    dt_min = float(checkpoint.config.step_minutes)
    ctrl = checkpoint.controller_snapshot
    agents: Mapping[str, AgentRuntimeState] = ctrl.states if ctrl is not None else {}
    dcfg: DispatchConfig = ctrl.config.dispatch if ctrl is not None else DispatchConfig()
    trav_pol: TraversabilityPolicy = (
        ctrl.config.traversability if ctrl is not None else TraversabilityPolicy()
    )
    sup_cfg: SuppressionConfig = (
        ctrl.config.suppression if ctrl is not None else SuppressionConfig()
    )
    allow_same_cell = bool(ctrl.config.allow_same_cell_occupancy) if ctrl is not None else False
    eff_grid = (
        ctrl.suppression_effort
        if ctrl is not None
        else (
            sim_state.suppression_effort
            if sim_state.suppression_effort is not None
            else np.zeros(dataset.grid.shape, dtype=np.float64)
        )
    )
    log_mgr = (
        logistics_manager
        if logistics_manager is not None
        else (getattr(ctrl, "logistics_manager", None) if ctrl is not None else None)
    )
    log_records: Mapping[str, Any] = getattr(log_mgr, "records", {}) if log_mgr is not None else {}

    # Effective cooperative suppression settings (must respect controller DispatchConfig when present)
    if ctrl is not None:
        allow_multi = bool(dcfg.allow_multi_unit_same_target) and (
            True if cfg.allow_multi_unit_same_target is None else bool(cfg.allow_multi_unit_same_target)
        )
        max_per_target = (
            max(
                1,
                int(
                    dcfg.max_units_per_target
                    if cfg.max_units_per_target is None
                    else min(dcfg.max_units_per_target, cfg.max_units_per_target)
                ),
            )
            if allow_multi
            else 1
        )
    else:
        allow_multi = (
            bool(cfg.allow_multi_unit_same_target)
            if cfg.allow_multi_unit_same_target is not None
            else bool(dcfg.allow_multi_unit_same_target)
        )
        max_per_target = (
            max(
                1,
                int(
                    cfg.max_units_per_target
                    if cfg.max_units_per_target is not None
                    else dcfg.max_units_per_target
                ),
            )
            if allow_multi
            else 1
        )

    # Required effort & natural burnout maps
    if checkpoint.prepared_pre_dispatch is not None and checkpoint.prepared_pre_dispatch.step == step:
        req_effort_map = checkpoint.prepared_pre_dispatch.req_effort_dict()
        burnout_map = checkpoint.prepared_pre_dispatch.burnout_dict()
    else:
        fuel_rate = float(checkpoint.config.fuel_consumption_rate_kg_m2_per_min)
        req_effort_map = {}
        burnout_map = {}
        burn_rs, burn_cs = np.nonzero(sim_state.cell_state == int(CellState.BURNING))
        for br, bc in zip(burn_rs.tolist(), burn_cs.tolist()):
            fc_b = (int(br), int(bc))
            fuel_b = float(sim_state.fuel_remaining[br, bc])
            req_effort_map[fc_b] = sup_cfg.required_effort_units(fuel_b)
            if fuel_rate > 0.0:
                burnout_map[fc_b] = elapsed_min + (fuel_b / fuel_rate)

    # 1. Classify ALL configured resources (incident + logistics), preventing double counting
    unassigned_map: dict[str, UnassignedResourceExplanation] = {}
    dispatch_rejections: list[AssignmentRejection] = []
    reserved_cells: set[tuple[int, int]] = set()
    existing_target_claims: dict[tuple[int, int], int] = {}
    committed_windows_by_fc: dict[tuple[int, int], list[tuple[AgentRuntimeState, float]]] = {}
    committed_ids_by_fc: dict[tuple[int, int], list[str]] = {}
    eligible_units: list[AgentRuntimeState] = []

    seen_crew_ids: set[str] = set()
    seen_apparatus_ids: set[str] = set()
    duplicate_prevented_count = 0

    for uid in sorted(agents):
        u = agents[uid]
        reserved_cells.add(u.position)
        if u.assigned_target is not None:
            fc_a = u.assigned_target.fire_cell
            existing_target_claims[fc_a] = existing_target_claims.get(fc_a, 0) + 1
            reserved_cells.add(u.assigned_target.engagement_cell)
            t_arr_a = elapsed_min + _remaining_route_eta_minutes(u)
            committed_windows_by_fc.setdefault(fc_a, []).append(
                (replace(u, remaining_capacity_units=_usable_capacity_units(u)), t_arr_a)
            )
            committed_ids_by_fc.setdefault(fc_a, []).append(uid)

    # Check non-incident / future-arriving / water-refilling / recovering records from logistics
    for rid in sorted(log_records):
        rec = log_records[rid]
        loc_k = rec.location_kind
        lc_s = rec.lifecycle_state
        if loc_k == ResourceLocationKind.STAGING_DEPOT:
            unassigned_map[rid] = UnassignedResourceExplanation(
                resource_id=rid,
                lifecycle_state=lc_s.value,
                location_kind=loc_k.value,
                reason_code="STAGED_AT_DEPOT_NOT_AT_INCIDENT",
                detail=f"Resource staged at depot {rec.depot_id!r}; does not contribute current incident capacity.",
            )
        elif loc_k == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
            rc = (
                "MOBILISING_NOT_YET_ARRIVED"
                if lc_s == ResourceLifecycleState.MOBILISING
                else "FUTURE_ARRIVING_IN_TRANSIT"
            )
            unassigned_map[rid] = UnassignedResourceExplanation(
                resource_id=rid,
                lifecycle_state=lc_s.value,
                location_kind=loc_k.value,
                reason_code=rc,
                detail=f"Future-arriving resource ({lc_s.value}, eta={rec.eta_minutes}); cannot be assigned until arrival.",
            )
        elif loc_k == ResourceLocationKind.RETURNING_TO_DEPOT:
            unassigned_map[rid] = UnassignedResourceExplanation(
                resource_id=rid,
                lifecycle_state=lc_s.value,
                location_kind=loc_k.value,
                reason_code="RETURNING_TO_DEPOT",
                detail="Resource is returning to staging depot.",
            )
        elif loc_k in (
            ResourceLocationKind.IN_TRANSIT_TO_WATER,
            ResourceLocationKind.AT_WATER_ACCESS_POINT,
        ) or lc_s == ResourceLifecycleState.REFILLING:
            rc = "REFILLING" if lc_s == ResourceLifecycleState.REFILLING else "IN_TRANSIT_TO_WATER"
            unassigned_map[rid] = UnassignedResourceExplanation(
                resource_id=rid,
                lifecycle_state=lc_s.value,
                location_kind=loc_k.value,
                reason_code=rc,
                detail=f"Resource unavailable during water replenishment ({rec.water_access_id or 'water point'}).",
            )
        elif lc_s == ResourceLifecycleState.RECOVERING:
            unassigned_map[rid] = UnassignedResourceExplanation(
                resource_id=rid,
                lifecycle_state=lc_s.value,
                location_kind=loc_k.value,
                reason_code="RECOVERING",
                detail=f"Resource in post-operation recovery ({rec.unavailability_reason or 'RECOVERY'}).",
            )

    min_cap = max(1e-12, float(dcfg.min_dispatch_capacity_units))
    pkg_by_uid: dict[str, OperationalResourcePackage] = {}

    for uid in sorted(agents):
        u = agents[uid]
        pkg = u.spec.as_resource_package()
        pkg_by_uid[uid] = pkg

        # Guard against duplicate crew/apparatus double-counting across incident fleet
        if pkg.crew is not None:
            if pkg.crew.crew_id in seen_crew_ids:
                duplicate_prevented_count += 1
                unassigned_map[uid] = UnassignedResourceExplanation(
                    resource_id=uid,
                    lifecycle_state=pkg.lifecycle_state.value,
                    location_kind=ResourceLocationKind.AT_INCIDENT.value,
                    reason_code="DUPLICATE_CREW_PREVENTED",
                    detail=f"Crew {pkg.crew.crew_id!r} already represented by another resource package.",
                )
                continue
            seen_crew_ids.add(pkg.crew.crew_id)
        if pkg.apparatus is not None:
            if pkg.apparatus.apparatus_id in seen_apparatus_ids:
                duplicate_prevented_count += 1
                unassigned_map[uid] = UnassignedResourceExplanation(
                    resource_id=uid,
                    lifecycle_state=pkg.lifecycle_state.value,
                    location_kind=ResourceLocationKind.AT_INCIDENT.value,
                    reason_code="DUPLICATE_APPARATUS_PREVENTED",
                    detail=f"Apparatus {pkg.apparatus.apparatus_id!r} already represented by another resource package.",
                )
                continue
            seen_apparatus_ids.add(pkg.apparatus.apparatus_id)

        if uid in unassigned_map:
            dispatch_rejections.append(
                AssignmentRejection(uid, None, unassigned_map[uid].reason_code)
            )
            continue

        rec = log_records.get(uid)
        lc_state = (
            rec.lifecycle_state
            if (
                rec is not None
                and rec.lifecycle_state
                in (
                    ResourceLifecycleState.REFILLING,
                    ResourceLifecycleState.RECOVERING,
                    ResourceLifecycleState.UNAVAILABLE,
                )
            )
            else (
                u.lifecycle_state
                if u.lifecycle_state is not None
                else unit_status_to_lifecycle_state(u.status)
            )
        )
        loc_kind = (
            rec.location_kind.value
            if rec is not None
            else ResourceLocationKind.AT_INCIDENT.value
        )

        if lc_state == ResourceLifecycleState.REFILLING:
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid, lc_state.value, loc_kind, "REFILLING", "Resource is refilling water tank."
            )
            dispatch_rejections.append(AssignmentRejection(uid, None, "REFILLING"))
            continue
        if lc_state == ResourceLifecycleState.RECOVERING:
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid, lc_state.value, loc_kind, "RECOVERING", "Resource is in recovery."
            )
            dispatch_rejections.append(AssignmentRejection(uid, None, "RECOVERING"))
            continue
        if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING) or u.assigned_target is not None:
            tgt_fc = u.assigned_target.fire_cell if u.assigned_target is not None else None
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid,
                lc_state.value,
                loc_kind,
                "ALREADY_COMMITTED",
                f"Resource already committed ({u.status.value}) to {tgt_fc}.",
            )
            continue
        if u.status == UnitStatus.COOLDOWN or lc_state == ResourceLifecycleState.COOLDOWN or u.remaining_cooldown_minutes > _EPS:
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid,
                ResourceLifecycleState.COOLDOWN.value,
                loc_kind,
                "COOLDOWN",
                f"Resource in cooldown ({u.remaining_cooldown_minutes:.2f} min remaining).",
            )
            dispatch_rejections.append(AssignmentRejection(uid, None, "UNIT_IN_COOLDOWN"))
            continue
        if u.status == UnitStatus.UNAVAILABLE or lc_state == ResourceLifecycleState.UNAVAILABLE:
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid,
                ResourceLifecycleState.UNAVAILABLE.value,
                loc_kind,
                "UNAVAILABLE",
                "Resource status is UNAVAILABLE.",
            )
            dispatch_rejections.append(AssignmentRejection(uid, None, "UNIT_UNAVAILABLE"))
            continue
        if u.remaining_capacity_units < min_cap:
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid,
                lc_state.value,
                loc_kind,
                "INSUFFICIENT_REMAINING_CAPACITY",
                f"Remaining capacity ({u.remaining_capacity_units:.3f}) below dispatch minimum ({min_cap:.3f}).",
            )
            dispatch_rejections.append(AssignmentRejection(uid, None, "INSUFFICIENT_REMAINING_CAPACITY"))
            continue
        lpu = pkg.capabilities.litres_per_suppression_unit
        if (
            u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= _EPS
            and lpu is not None
        ):
            unassigned_map[uid] = UnassignedResourceExplanation(
                uid,
                lc_state.value,
                loc_kind,
                "WATER_TANK_EMPTY_REQUIRES_REFILL",
                "Calibrated water tank is empty (0.0 L); requires refill before dispatch.",
            )
            dispatch_rejections.append(
                AssignmentRejection(uid, None, "WATER_TANK_EMPTY_REQUIRES_REFILL")
            )
            continue

        eligible_units.append(u)

    # 2. Collect dispatchable burning tasks from OperationalTaskPlan (deduplicated by fire_cell)
    task_by_fc: dict[tuple[int, int], OperationalTaskDescriptor] = {}
    for t in task_plan.tasks:
        fr, fc = t.fire_cell
        if not dataset.grid.in_bounds(fr, fc):
            continue
        if not t.feasible:
            continue
        if int(sim_state.cell_state[fr, fc]) != int(CellState.BURNING):
            continue
        if existing_target_claims.get((fr, fc), 0) >= max_per_target:
            continue
        prev_t = task_by_fc.get((fr, fc))
        if prev_t is None or (
            (_task_tier1_bonus(t, cfg), t.base_task.priority_score)
            > (_task_tier1_bonus(prev_t, cfg), prev_t.base_task.priority_score)
        ):
            task_by_fc[(fr, fc)] = t

    active_tasks = sorted(
        task_by_fc.values(),
        key=lambda t: (
            -_task_tier1_bonus(t, cfg),
            -_task_base_spread_prevented(t),
            -float(t.base_task.priority_score),
            t.fire_cell[0],
            t.fire_cell[1],
        ),
    )
    if cfg.max_candidate_tasks is not None and len(active_tasks) > int(cfg.max_candidate_tasks):
        active_tasks = active_tasks[: int(cfg.max_candidate_tasks)]

    if not active_tasks or not eligible_units:
        for u in eligible_units:
            unassigned_map[u.unit_id] = UnassignedResourceExplanation(
                resource_id=u.unit_id,
                lifecycle_state=ResourceLifecycleState.AVAILABLE.value,
                location_kind=ResourceLocationKind.AT_INCIDENT.value,
                reason_code="JUSTIFIED_RESERVE",
                detail="No feasible burning operational tasks requiring assignment; held in reserve.",
            )
        if not eligible_units and active_tasks:
            for t in active_tasks:
                dispatch_rejections.append(
                    AssignmentRejection(None, t.fire_cell, "NO_AVAILABLE_ELIGIBLE_UNITS")
                )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return MultiAgentAssignmentPlan(
            step=step,
            elapsed_minutes=elapsed_min,
            assignments=(),
            unassigned_resources=tuple(unassigned_map[k] for k in sorted(unassigned_map)),
            rejected_task_pairs=(),
            cooperative_groups={},
            total_marginal_benefit_cells=0.0,
            duplicate_assignment_prevented_count=duplicate_prevented_count,
            dispatch_plan=DispatchPlan(decisions=(), rejections=tuple(dispatch_rejections)),
            wall_time_ms=wall_ms,
        )

    # 3. Single-source Dijkstra reachability & capability screening per eligible unit
    active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
    rows, cols = dataset.grid.shape
    rejected_pairs: list[tuple[str, str, str]] = []
    # Map (uid, fire_cell) -> sorted list of _EngagementOption
    unit_task_options: dict[tuple[str, tuple[int, int]], list[_EngagementOption]] = {}
    unit_rejection_reasons: dict[str, set[str]] = {u.unit_id: set() for u in eligible_units}

    for u in eligible_units:
        uid = u.unit_id
        pkg = pkg_by_uid[uid]
        caps = pkg.capabilities
        eng_r = (
            min(int(dcfg.engagement_range_cells), int(caps.effective_range_cells))
            if caps.effective_range_cells is not None
            else int(dcfg.engagement_range_cells)
        )
        allow_direct = (dcfg.engagement_range_cells == 0) or bool(dcfg.allow_direct_target_cell_fallback)
        other_occupied = (reserved_cells - {u.position}) if not allow_same_cell else set()

        base_trav, comp_labels = get_static_traversability_components(
            dataset, unit_constraints=u.movement_constraints, policy=trav_pol
        )
        u_comp = int(comp_labels[u.position]) if bool(base_trav[u.position]) else 0

        trav_indirect = None
        indirect_goals: set[tuple[int, int]] = set()
        task_eng_candidates: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
        direct_routes: dict[tuple[int, int], PlannedRoute] = {}

        for t in active_tasks:
            fc = t.fire_cell
            req_e = float(
                req_effort_map.get(
                    fc, sup_cfg.required_effort_units(float(sim_state.fuel_remaining[fc[0], fc[1]]))
                )
            )
            cur_e = float(eff_grid[fc[0], fc[1]])
            rem_e = max(0.0, req_e - cur_e)

            # Capability checks
            if pkg.supported_task_categories and (
                t.base_task.category.value not in pkg.supported_task_categories
                and t.role.value not in pkg.supported_task_categories
            ):
                rejected_pairs.append((uid, t.task_id, "TASK_CATEGORY_UNSUPPORTED"))
                unit_rejection_reasons[uid].add("TASK_CATEGORY_UNSUPPORTED")
                continue

            if (
                caps.max_fireline_intensity_kw_per_m is not None
                and float(t.base_task.fireline_intensity_kw_per_m)
                > float(caps.max_fireline_intensity_kw_per_m)
            ):
                rejected_pairs.append((uid, t.task_id, "INTENSITY_EXCEEDS_CAPABILITY"))
                unit_rejection_reasons[uid].add("INTENSITY_EXCEEDS_CAPABILITY")
                continue

            if dcfg.require_full_suppression_capacity:
                if u.remaining_capacity_units * u.suppression_effectiveness < rem_e - _EPS:
                    rejected_pairs.append(
                        (uid, t.task_id, "INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION")
                    )
                    unit_rejection_reasons[uid].add("INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION")
                    continue

            if eng_r == 0 and not allow_direct:
                rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")
                continue

            # Fast static connected-component pruning
            if u_comp > 0:
                r0 = max(0, fc[0] - eng_r)
                r1 = min(rows, fc[0] + eng_r + 1)
                c0 = max(0, fc[1] - eng_r)
                c1 = min(cols, fc[1] + eng_r + 1)
                if not bool((comp_labels[r0:r1, c0:c1] == u_comp).any()):
                    rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                    unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")
                    continue

            if trav_indirect is None:
                trav_indirect = build_traversability_grid(
                    dataset,
                    unit_constraints=u.movement_constraints,
                    policy=trav_pol,
                    active_fire_mask=active_fire_mask,
                    occupied_cells=other_occupied,
                    allowed_goal_cells=(),
                )

            eng_list: tuple[tuple[tuple[int, int], float], ...] = ()
            if eng_r > 0:
                eng_list = find_engagement_cells(
                    fc,
                    trav_indirect,
                    dataset.grid,
                    engagement_range_cells=eng_r,
                    allow_direct_target_cell_fallback=False,
                    occupied_cells=other_occupied,
                    unit_position=u.position,
                )
            if eng_list:
                filt_eng = (
                    tuple((ec, dm) for ec, dm in eng_list if int(comp_labels[ec]) == u_comp)
                    if u_comp > 0
                    else eng_list
                )
                if filt_eng:
                    task_eng_candidates[fc] = filt_eng
                    for ec, _ in filt_eng:
                        indirect_goals.add(ec)
                    continue

            if allow_direct:
                if u_comp > 0 and int(comp_labels[fc]) != u_comp:
                    rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                    unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")
                    continue
                trav_direct = (
                    trav_indirect
                    if u.movement_constraints.allow_active_fire_traversal
                    else build_traversability_grid(
                        dataset,
                        unit_constraints=u.movement_constraints,
                        policy=trav_pol,
                        active_fire_mask=active_fire_mask,
                        occupied_cells=other_occupied,
                        allowed_goal_cells=(fc,),
                    )
                )
                direct_eng = find_engagement_cells(
                    fc,
                    trav_direct,
                    dataset.grid,
                    engagement_range_cells=0,
                    allow_direct_target_cell_fallback=True,
                    occupied_cells=other_occupied,
                    unit_position=u.position,
                )
                if not direct_eng:
                    rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                    unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")
                    continue
                if u.movement_constraints.allow_active_fire_traversal:
                    task_eng_candidates[fc] = direct_eng
                    indirect_goals.add(fc)
                else:
                    rt_dir = find_shortest_path(
                        u.position,
                        fc,
                        trav_direct,
                        dataset.grid,
                        travel_speed_m_s=u.travel_speed_m_s,
                        allow_start_blocked=True,
                    )
                    if rt_dir is not None:
                        task_eng_candidates[fc] = direct_eng
                        direct_routes[fc] = rt_dir
                    else:
                        rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                        unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")
            else:
                rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")

        routes_map = (
            compute_single_source_routes(
                u.position,
                indirect_goals,
                trav_indirect,
                dataset.grid,
                travel_speed_m_s=u.travel_speed_m_s,
                allow_start_blocked=True,
            )
            if indirect_goals and trav_indirect is not None
            else {}
        )

        for t in active_tasks:
            fc = t.fire_cell
            eng_list = task_eng_candidates.get(fc)
            if not eng_list:
                continue
            opts: list[_EngagementOption] = []
            for ec, dm in eng_list:
                rt = (
                    direct_routes.get(fc)
                    if (ec == fc and fc in direct_routes)
                    else routes_map.get(ec)
                )
                if rt is not None:
                    opts.append(
                        _EngagementOption(
                            fire_cell=fc,
                            engagement_cell=ec,
                            route=rt,
                            engagement_distance_m=float(dm),
                        )
                    )
            if opts:
                opts.sort(
                    key=lambda o: (
                        round(o.route.estimated_travel_minutes, 9),
                        round(o.route.total_distance_m, 9),
                        o.engagement_cell[0],
                        o.engagement_cell[1],
                    )
                )
                unit_task_options[(uid, fc)] = opts
            else:
                rejected_pairs.append((uid, t.task_id, "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"))
                unit_rejection_reasons[uid].add("NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL")

    # 4. Evaluate solo & prior-augmented feasibility for all reachable (unit, task) pairs
    eligible_by_id = {u.unit_id: u for u in eligible_units}
    assigned_units: set[str] = set()
    claimed_eng_cells: set[tuple[int, int]] = set(reserved_cells)
    claims_by_fc: dict[tuple[int, int], int] = dict(existing_target_claims)
    windows_by_fc: dict[tuple[int, int], list[tuple[AgentRuntimeState, float]]] = {
        fc: list(ws) for fc, ws in committed_windows_by_fc.items()
    }
    accepted_by_uid: dict[str, tuple[OperationalTaskDescriptor, _EvaluatedCandidate, str]] = {}

    def _task_reqs(fc: tuple[int, int]) -> tuple[float, float, float | None]:
        req_e = float(
            req_effort_map.get(
                fc, sup_cfg.required_effort_units(float(sim_state.fuel_remaining[fc[0], fc[1]]))
            )
        )
        cur_e = float(eff_grid[fc[0], fc[1]])
        bt = burnout_map.get(fc)
        return cur_e, req_e, bt

    # Evaluate primary single-addition candidates against current committed baseline on each fc
    primary_best_cand: dict[tuple[str, tuple[int, int]], _EvaluatedCandidate] = {}
    for u in eligible_units:
        uid = u.unit_id
        for t in active_tasks:
            fc = t.fire_cell
            opts = unit_task_options.get((uid, fc))
            if not opts:
                continue
            cur_e, req_e, bt = _task_reqs(fc)
            prior = windows_by_fc.get(fc, [])
            ok, rsn, ev = _evaluate_coalition_addition(
                u,
                t,
                opts[0],
                prior_windows=prior,
                cur_effort=cur_e,
                req_effort=req_e,
                burnout_t=bt,
                step=step,
                elapsed_min=elapsed_min,
                dt_min=dt_min,
                cfg=cfg,
            )
            if ok and ev is not None:
                primary_best_cand[(uid, fc)] = ev
            else:
                rejected_pairs.append((uid, t.task_id, rsn))
                unit_rejection_reasons[uid].add(rsn)

    # 4a. Cooperative Coalition Rescue for tasks where NO single unit can finish before burnout
    #     (only when allow_multi=True and max_per_target >= 2)
    if allow_multi and max_per_target >= 2:
        for t in active_tasks:
            fc = t.fire_cell
            slots_left = max_per_target - claims_by_fc.get(fc, 0)
            if slots_left < 2 and not windows_by_fc.get(fc):
                continue
            if slots_left < 1:
                continue
            # Check if any unassigned unit can already solo-suppress this task
            has_solo = any(
                (u.unit_id, fc) in primary_best_cand and u.unit_id not in assigned_units
                for u in eligible_units
            )
            if has_solo:
                continue

            # Gather unassigned units that have valid route/capability to fc
            reach_pool = [
                (u, unit_task_options[(u.unit_id, fc)])
                for u in eligible_units
                if u.unit_id not in assigned_units and (u.unit_id, fc) in unit_task_options
            ]
            if len(reach_pool) < (1 if windows_by_fc.get(fc) else 2):
                continue

            cur_e, req_e, bt = _task_reqs(fc)
            s_total = _task_base_spread_prevented(t)
            if cfg.require_positive_marginal_benefit and s_total < cfg.min_marginal_benefit_cells - _EPS:
                continue

            # Order bounded beam by earliest arrival and highest rate
            reach_pool.sort(
                key=lambda item: (
                    item[1][0].route.estimated_travel_minutes,
                    -(item[0].suppression_rate_units_per_min * item[0].suppression_effectiveness),
                    item[0].unit_id,
                )
            )
            beam_pool = reach_pool[: int(cfg.cooperative_coalition_beam)]

            coalition: list[tuple[AgentRuntimeState, _EngagementOption, float]] = []
            temp_claimed_ec = set(claimed_eng_cells)
            temp_windows = list(windows_by_fc.get(fc, []))
            coalition_ok = False
            final_outcomes: dict[str, Any] = {}
            final_t_done: float | None = None

            for _step_k in range(slots_left):
                best_member: tuple[float, AgentRuntimeState, _EngagementOption, float] | None = None
                for cand_u, cand_opts in beam_pool:
                    if any(cu.unit_id == cand_u.unit_id for cu, _, _ in coalition):
                        continue
                    chosen_opt = next(
                        (
                            o
                            for o in cand_opts
                            if allow_same_cell
                            or o.engagement_cell not in temp_claimed_ec
                            or o.engagement_cell == cand_u.position
                        ),
                        None,
                    )
                    if chosen_opt is None:
                        continue
                    ucap = _usable_capacity_units(cand_u)
                    if ucap <= _EPS:
                        continue
                    tgt = _make_target_for_option(t, chosen_opt, step=step, elapsed_min=elapsed_min)
                    u_v = replace(cand_u, assigned_target=tgt, remaining_capacity_units=ucap)
                    t_arr = elapsed_min + float(chosen_opt.route.estimated_travel_minutes)
                    trial_windows = [*temp_windows, (u_v, t_arr)]
                    max_a = max(ts for _, ts in trial_windows)
                    eval_end = (
                        max(elapsed_min + dt_min, float(bt) + 1e-6)
                        if (bt is not None and math.isfinite(bt))
                        else max(elapsed_min + dt_min, max_a + 180.0)
                    )
                    outs, eff_tot, sup_ok, t_dn = resolve_cell_suppression_interval(
                        trial_windows,
                        current_cell_effort_units=cur_e,
                        required_effort_units=req_e,
                        step=step,
                        interval_end_minutes=eval_end,
                        burnout_elapsed_minutes=bt,
                    )
                    margin_ok = sup_ok and (
                        bt is None
                        or not math.isfinite(bt)
                        or t_dn is None
                        or t_dn <= float(bt) - float(cfg.burnout_safety_margin_min) + _EPS
                    )
                    gain_key = (
                        (1.0 if margin_ok else 0.0) * 1e6
                        + eff_tot * 100.0
                        - float(chosen_opt.route.estimated_travel_minutes)
                    )
                    if best_member is None or gain_key > best_member[0]:
                        best_member = (gain_key, cand_u, chosen_opt, t_arr)

                if best_member is None:
                    break
                _, sel_u, sel_opt, sel_t_arr = best_member
                ucap = _usable_capacity_units(sel_u)
                tgt = _make_target_for_option(t, sel_opt, step=step, elapsed_min=elapsed_min)
                u_v = replace(sel_u, assigned_target=tgt, remaining_capacity_units=ucap)
                temp_windows.append((u_v, sel_t_arr))
                if not allow_same_cell:
                    temp_claimed_ec.add(sel_opt.engagement_cell)
                coalition.append((sel_u, sel_opt, sel_t_arr))

                max_a = max(ts for _, ts in temp_windows)
                eval_end = (
                    max(elapsed_min + dt_min, float(bt) + 1e-6)
                    if (bt is not None and math.isfinite(bt))
                    else max(elapsed_min + dt_min, max_a + 180.0)
                )
                final_outcomes, _, sup_ok, final_t_done = resolve_cell_suppression_interval(
                    temp_windows,
                    current_cell_effort_units=cur_e,
                    required_effort_units=req_e,
                    step=step,
                    interval_end_minutes=eval_end,
                    burnout_elapsed_minutes=bt,
                )
                if sup_ok and (
                    bt is None
                    or not math.isfinite(bt)
                    or final_t_done is None
                    or final_t_done <= float(bt) - float(cfg.burnout_safety_margin_min) + _EPS
                ):
                    coalition_ok = True
                    break

            if not coalition_ok or not coalition:
                continue

            # Compare coalition value against what its members could achieve solo elsewhere
            steps_c = (
                max(1, int(math.ceil(max(0.0, float(final_t_done) - elapsed_min) / max(1e-6, dt_min))))
                if final_t_done is not None
                else 1
            )
            coalition_spread = _capture_fraction(steps_c) * s_total
            if cfg.require_positive_marginal_benefit and coalition_spread < cfg.min_marginal_benefit_cells - _EPS:
                continue
            coalition_value = coalition_spread * (1.0 + 0.25 * _task_tier1_bonus(t, cfg))
            solo_alt_sum = 0.0
            for cu, _, _ in coalition:
                best_alt = max(
                    (
                        ev.marginal_benefit_score
                        for (uid_k, fc_k), ev in primary_best_cand.items()
                        if uid_k == cu.unit_id and fc_k != fc
                    ),
                    default=0.0,
                )
                solo_alt_sum += best_alt
            if coalition_value + _EPS < solo_alt_sum and not _is_critical_task(t):
                continue

            # Check choke-point reserve rule on non-critical tasks
            if (
                cfg.chokepoint_reserve_count > 0
                and not _is_critical_task(t)
                and (len(eligible_units) - len(assigned_units) - len(coalition))
                < cfg.chokepoint_reserve_count
            ):
                continue

            # Commit coalition atomically, attributing spread proportionally to effective effort
            total_new_eff = sum(
                float(final_outcomes[cu.unit_id].effective_effort_units)
                for cu, _, _ in coalition
                if cu.unit_id in final_outcomes
            )
            for idx_c, (cu, c_opt, c_t_arr) in enumerate(coalition):
                out_cu = final_outcomes.get(cu.unit_id)
                cap_u = float(out_cu.capacity_consumed_units) if out_cu is not None else 0.0
                eff_u = float(out_cu.effective_effort_units) if out_cu is not None else 0.0
                if cap_u <= 1e-6:
                    continue
                share = (eff_u / total_new_eff) if total_new_eff > _EPS else (1.0 / len(coalition))
                marg_sp = coalition_spread * share
                pkg_c = pkg_by_uid[cu.unit_id]
                lpu_c = pkg_c.capabilities.litres_per_suppression_unit
                w_used = (
                    min(float(cu.remaining_water_litres), cap_u * float(lpu_c))
                    if (lpu_c is not None and cu.remaining_water_litres is not None)
                    else None
                )
                ev_c = _EvaluatedCandidate(
                    unit_id=cu.unit_id,
                    task=t,
                    option=c_opt,
                    marginal_benefit_score=coalition_value * share
                    - cfg.travel_cost_weight_per_min * float(c_opt.route.estimated_travel_minutes),
                    marginal_spread_prevented=marg_sp,
                    expected_completion_min=final_t_done,
                    expected_cap_used=cap_u,
                    expected_water_litres=w_used,
                    effective_rate=max(
                        1e-9, cu.suppression_rate_units_per_min * cu.suppression_effectiveness
                    ),
                )
                assigned_units.add(cu.unit_id)
                claims_by_fc[fc] = claims_by_fc.get(fc, 0) + 1
                if not allow_same_cell:
                    claimed_eng_cells.add(c_opt.engagement_cell)
                tgt_c = _make_target_for_option(t, c_opt, step=step, elapsed_min=elapsed_min)
                windows_by_fc.setdefault(fc, []).append(
                    (replace(cu, assigned_target=tgt_c, remaining_capacity_units=_usable_capacity_units(cu)), c_t_arr)
                )
                role_c = "COOPERATIVE_LEAD" if (idx_c == 0 and not committed_ids_by_fc.get(fc)) else "COOPERATIVE_SUPPORT"
                accepted_by_uid[cu.unit_id] = (t, ev_c, role_c)

    # 5. Stage 2: Bounded Bipartite Optimal Primary Matching + Conflict Correction
    rem_units = [u for u in eligible_units if u.unit_id not in assigned_units]
    rem_tasks = [t for t in active_tasks if claims_by_fc.get(t.fire_cell, 0) < max_per_target]

    if rem_units and rem_tasks:
        n_u = len(rem_units)
        n_t = len(rem_tasks)
        cost_mat = np.full((n_u, n_t + n_u), _INFEASIBLE_COST, dtype=np.float64)
        for i, u in enumerate(rem_units):
            cost_mat[i, n_t + i] = 0.0  # dummy unassigned slot
            for j, t in enumerate(rem_tasks):
                ev = primary_best_cand.get((u.unit_id, t.fire_cell))
                if ev is not None and ev.marginal_benefit_score > 0.0:
                    cost_mat[i, j] = -float(ev.marginal_benefit_score)

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matched_pairs: list[tuple[float, AgentRuntimeState, OperationalTaskDescriptor, _EvaluatedCandidate]] = []
        for r_idx, c_idx in zip(row_ind.tolist(), col_ind.tolist()):
            if c_idx < n_t and cost_mat[r_idx, c_idx] < _INFEASIBLE_COST * 0.5:
                u = rem_units[r_idx]
                t = rem_tasks[c_idx]
                ev = primary_best_cand[(u.unit_id, t.fire_cell)]
                matched_pairs.append((ev.marginal_benefit_score, u, t, ev))

        # Apply highest-benefit matches first, resolving any engagement-cell occupancy conflicts
        matched_pairs.sort(
            key=lambda item: (
                -item[0],
                item[3].option.route.estimated_travel_minutes,
                item[1].unit_id,
                item[2].fire_cell,
            )
        )
        displaced_units: list[AgentRuntimeState] = []

        for _, u, t, ev in matched_pairs:
            uid = u.unit_id
            fc = t.fire_cell
            if uid in assigned_units:
                duplicate_prevented_count += 1
                continue
            if claims_by_fc.get(fc, 0) >= max_per_target:
                continue
            if (
                cfg.chokepoint_reserve_count > 0
                and not _is_critical_task(t)
                and (len(eligible_units) - len(assigned_units) - 1) < cfg.chokepoint_reserve_count
            ):
                continue

            # Pick best non-conflicting engagement cell for (u, t)
            opts = unit_task_options.get((uid, fc), [])
            cur_e, req_e, bt = _task_reqs(fc)
            chosen_ev: _EvaluatedCandidate | None = None
            for opt in opts:
                if (
                    not allow_same_cell
                    and opt.engagement_cell in claimed_eng_cells
                    and opt.engagement_cell != u.position
                ):
                    continue
                ok, _, alt_ev = _evaluate_coalition_addition(
                    u,
                    t,
                    opt,
                    prior_windows=windows_by_fc.get(fc, []),
                    cur_effort=cur_e,
                    req_effort=req_e,
                    burnout_t=bt,
                    step=step,
                    elapsed_min=elapsed_min,
                    dt_min=dt_min,
                    cfg=cfg,
                )
                if ok and alt_ev is not None:
                    chosen_ev = alt_ev
                    break

            if chosen_ev is None:
                duplicate_prevented_count += 1
                displaced_units.append(u)
                continue

            assigned_units.add(uid)
            claims_by_fc[fc] = claims_by_fc.get(fc, 0) + 1
            if not allow_same_cell:
                claimed_eng_cells.add(chosen_ev.option.engagement_cell)
            tgt = _make_target_for_option(t, chosen_ev.option, step=step, elapsed_min=elapsed_min)
            t_arr = elapsed_min + float(chosen_ev.option.route.estimated_travel_minutes)
            had_prior = bool(windows_by_fc.get(fc))
            windows_by_fc.setdefault(fc, []).append(
                (replace(u, assigned_target=tgt, remaining_capacity_units=_usable_capacity_units(u)), t_arr)
            )
            accepted_by_uid[uid] = (
                t,
                chosen_ev,
                "COOPERATIVE_SUPPORT" if had_prior else "SOLO",
            )

        # Fallback repair pass for any units displaced by engagement-cell collisions
        if displaced_units:
            fallback_pool: list[tuple[float, AgentRuntimeState, OperationalTaskDescriptor, _EvaluatedCandidate]] = []
            for u in displaced_units:
                uid = u.unit_id
                for t in active_tasks:
                    fc = t.fire_cell
                    if claims_by_fc.get(fc, 0) >= max_per_target:
                        continue
                    opts = unit_task_options.get((uid, fc), [])
                    cur_e, req_e, bt = _task_reqs(fc)
                    for opt in opts:
                        if (
                            not allow_same_cell
                            and opt.engagement_cell in claimed_eng_cells
                            and opt.engagement_cell != u.position
                        ):
                            continue
                        ok, _, alt_ev = _evaluate_coalition_addition(
                            u,
                            t,
                            opt,
                            prior_windows=windows_by_fc.get(fc, []),
                            cur_effort=cur_e,
                            req_effort=req_e,
                            burnout_t=bt,
                            step=step,
                            elapsed_min=elapsed_min,
                            dt_min=dt_min,
                            cfg=cfg,
                        )
                        if ok and alt_ev is not None:
                            fallback_pool.append((alt_ev.marginal_benefit_score, u, t, alt_ev))
                            break
            fallback_pool.sort(key=lambda item: (-item[0], item[1].unit_id, item[2].fire_cell))
            for _, u, t, alt_ev in fallback_pool:
                uid = u.unit_id
                fc = t.fire_cell
                if uid in assigned_units or claims_by_fc.get(fc, 0) >= max_per_target:
                    continue
                if (
                    not allow_same_cell
                    and alt_ev.option.engagement_cell in claimed_eng_cells
                    and alt_ev.option.engagement_cell != u.position
                ):
                    continue
                if (
                    cfg.chokepoint_reserve_count > 0
                    and not _is_critical_task(t)
                    and (len(eligible_units) - len(assigned_units) - 1) < cfg.chokepoint_reserve_count
                ):
                    continue
                assigned_units.add(uid)
                claims_by_fc[fc] = claims_by_fc.get(fc, 0) + 1
                if not allow_same_cell:
                    claimed_eng_cells.add(alt_ev.option.engagement_cell)
                tgt = _make_target_for_option(t, alt_ev.option, step=step, elapsed_min=elapsed_min)
                t_arr = elapsed_min + float(alt_ev.option.route.estimated_travel_minutes)
                had_prior = bool(windows_by_fc.get(fc))
                windows_by_fc.setdefault(fc, []).append(
                    (replace(u, assigned_target=tgt, remaining_capacity_units=_usable_capacity_units(u)), t_arr)
                )
                accepted_by_uid[uid] = (
                    t,
                    alt_ev,
                    "COOPERATIVE_SUPPORT" if had_prior else "SOLO",
                )

    # 6. Stage 3: Bounded Cooperative Acceleration Pass (strict diminishing-returns check)
    if allow_multi and max_per_target >= 2:
        while True:
            rem_coop_units = [u for u in eligible_units if u.unit_id not in assigned_units]
            if not rem_coop_units:
                break
            best_coop: tuple[float, AgentRuntimeState, OperationalTaskDescriptor, _EvaluatedCandidate] | None = None
            for u in rem_coop_units:
                uid = u.unit_id
                for t in active_tasks:
                    fc = t.fire_cell
                    if claims_by_fc.get(fc, 0) >= max_per_target:
                        continue
                    if (
                        cfg.chokepoint_reserve_count > 0
                        and not _is_critical_task(t)
                        and (len(eligible_units) - len(assigned_units) - 1)
                        < cfg.chokepoint_reserve_count
                    ):
                        continue
                    opts = unit_task_options.get((uid, fc))
                    if not opts:
                        continue
                    cur_e, req_e, bt = _task_reqs(fc)
                    prior = windows_by_fc.get(fc, [])
                    for opt in opts:
                        if (
                            not allow_same_cell
                            and opt.engagement_cell in claimed_eng_cells
                            and opt.engagement_cell != u.position
                        ):
                            continue
                        ok, rsn, ev = _evaluate_coalition_addition(
                            u,
                            t,
                            opt,
                            prior_windows=prior,
                            cur_effort=cur_e,
                            req_effort=req_e,
                            burnout_t=bt,
                            step=step,
                            elapsed_min=elapsed_min,
                            dt_min=dt_min,
                            cfg=cfg,
                        )
                        if ok and ev is not None and ev.marginal_benefit_score > 0.0:
                            if best_coop is None or (
                                ev.marginal_benefit_score,
                                -ev.option.route.estimated_travel_minutes,
                                uid,
                            ) > (
                                best_coop[0],
                                -best_coop[3].option.route.estimated_travel_minutes,
                                best_coop[1].unit_id,
                            ):
                                best_coop = (ev.marginal_benefit_score, u, t, ev)
                        elif not ok:
                            rejected_pairs.append((uid, t.task_id, rsn))
                            unit_rejection_reasons[uid].add(rsn)
                        break

            if best_coop is None:
                break
            _, u, t, ev = best_coop
            uid = u.unit_id
            fc = t.fire_cell
            assigned_units.add(uid)
            claims_by_fc[fc] = claims_by_fc.get(fc, 0) + 1
            if not allow_same_cell:
                claimed_eng_cells.add(ev.option.engagement_cell)
            tgt = _make_target_for_option(t, ev.option, step=step, elapsed_min=elapsed_min)
            t_arr = elapsed_min + float(ev.option.route.estimated_travel_minutes)
            had_prior = bool(windows_by_fc.get(fc))
            windows_by_fc.setdefault(fc, []).append(
                (replace(u, assigned_target=tgt, remaining_capacity_units=_usable_capacity_units(u)), t_arr)
            )
            accepted_by_uid[uid] = (
                t,
                ev,
                "COOPERATIVE_SUPPORT" if had_prior else "SOLO",
            )

    # 7. Finalize cooperative roles, cooperative_groups, ResourceAssignmentDecision & DispatchPlan
    new_uids_by_fc: dict[tuple[int, int], list[str]] = {}
    for uid, (t, _, _) in accepted_by_uid.items():
        new_uids_by_fc.setdefault(t.fire_cell, []).append(uid)

    cooperative_groups: dict[tuple[int, int], tuple[str, ...]] = {}
    for fc in sorted(set(new_uids_by_fc) | set(committed_ids_by_fc)):
        all_ids = sorted(set(committed_ids_by_fc.get(fc, [])) | set(new_uids_by_fc.get(fc, [])))
        if len(all_ids) >= 2:
            cooperative_groups[fc] = tuple(all_ids)
            new_list = sorted(
                new_uids_by_fc.get(fc, []),
                key=lambda x: (accepted_by_uid[x][1].option.route.estimated_travel_minutes, x),
            )
            has_committed = bool(committed_ids_by_fc.get(fc))
            for idx_m, member_uid in enumerate(new_list):
                t_m, ev_m, _ = accepted_by_uid[member_uid]
                role_m = (
                    "COOPERATIVE_LEAD"
                    if (idx_m == 0 and not has_committed)
                    else "COOPERATIVE_SUPPORT"
                )
                accepted_by_uid[member_uid] = (t_m, ev_m, role_m)

    assignment_decisions: list[ResourceAssignmentDecision] = []
    dispatch_decisions: list[DispatchDecision] = []
    seen_final_uids: set[str] = set()

    for uid in sorted(accepted_by_uid):
        if uid in seen_final_uids:
            duplicate_prevented_count += 1
            continue
        seen_final_uids.add(uid)
        t, ev, coop_role = accepted_by_uid[uid]
        pkg = pkg_by_uid[uid]
        rt = ev.option.route
        eta = float(rt.estimated_travel_minutes)
        rationale = (
            f"ADAPTIVE_{coop_role} role={t.role.value} "
            f"spread_saved={ev.marginal_spread_prevented:.2f} "
            f"eta={eta:.2f}m score={ev.marginal_benefit_score:.3f}"
        )
        assignment_decisions.append(
            ResourceAssignmentDecision(
                resource_id=uid,
                task_id=t.task_id,
                fire_cell=t.fire_cell,
                engagement_cell=ev.option.engagement_cell,
                route=rt,
                resource_category=pkg.category.value,
                travel_eta_minutes=eta,
                arrival_elapsed_minutes=elapsed_min + eta,
                effective_suppression_rate=ev.effective_rate,
                expected_suppression_completion_minutes=ev.expected_completion_min,
                expected_water_litres_used=ev.expected_water_litres,
                marginal_benefit_score=ev.marginal_benefit_score,
                expected_spread_prevented_cells=ev.marginal_spread_prevented,
                cooperative_role=coop_role,
                rationale=rationale,
            )
        )
        tgt = _make_target_for_option(t, ev.option, step=step, elapsed_min=elapsed_min)
        dispatch_decisions.append(
            DispatchDecision(
                unit_id=uid,
                target=tgt,
                route=rt,
                objective_value=round(ev.marginal_benefit_score, 6),
                objective_name="adaptive_multi_agent_marginal_benefit",
                reason=rationale,
            )
        )

    # 8. Explain EVERY unused eligible resource cleanly
    for u in eligible_units:
        uid = u.unit_id
        if uid in seen_final_uids or uid in unassigned_map:
            continue
        reasons = unit_rejection_reasons.get(uid, set())
        if "NO_POSITIVE_MARGINAL_BENEFIT" in reasons:
            rc = "NO_POSITIVE_MARGINAL_BENEFIT"
            detail = "Additional deployment provides zero/negligible marginal spread reduction after prior unit effort."
        elif "BURNOUT_INFEASIBLE" in reasons:
            rc = "BURNOUT_INFEASIBLE"
            detail = "Target cells burn out before arrival and suppression completion."
        elif "INTENSITY_EXCEEDS_CAPABILITY" in reasons:
            rc = "INTENSITY_EXCEEDS_CAPABILITY"
            detail = "Reachable fireline intensity exceeds resource max_fireline_intensity_kw_per_m."
        elif "TASK_CATEGORY_UNSUPPORTED" in reasons:
            rc = "TASK_CATEGORY_UNSUPPORTED"
            detail = "Active task categories are incompatible with resource supported_task_categories."
        elif "INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION" in reasons:
            rc = "INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION"
            detail = "Remaining suppression capacity insufficient for full target effort."
        elif "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL" in reasons:
            rc = "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"
            detail = "All compatible tasks are blocked by water barriers, terrain slope, or occupancy."
        else:
            rc = "JUSTIFIED_RESERVE"
            detail = "All beneficial reachable tasks covered; resource retained in operational reserve."

        rec = log_records.get(uid)
        unassigned_map[uid] = UnassignedResourceExplanation(
            resource_id=uid,
            lifecycle_state=ResourceLifecycleState.AVAILABLE.value,
            location_kind=(
                rec.location_kind.value if rec is not None else ResourceLocationKind.AT_INCIDENT.value
            ),
            reason_code=rc,
            detail=detail,
        )
        dispatch_rejections.append(AssignmentRejection(uid, None, rc))

    assigned_cells = {a.fire_cell for a in assignment_decisions}
    for t in active_tasks:
        fc = t.fire_cell
        if fc not in assigned_cells and claims_by_fc.get(fc, 0) == 0:
            dispatch_rejections.append(
                AssignmentRejection(None, fc, "NO_COMPATIBLE_BENEFICIAL_RESOURCE_AVAILABLE")
            )

    total_marginal_cells = sum(a.expected_spread_prevented_cells for a in assignment_decisions)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    return MultiAgentAssignmentPlan(
        step=step,
        elapsed_minutes=elapsed_min,
        assignments=tuple(assignment_decisions),
        unassigned_resources=tuple(unassigned_map[k] for k in sorted(unassigned_map)),
        rejected_task_pairs=tuple(rejected_pairs),
        cooperative_groups=cooperative_groups,
        total_marginal_benefit_cells=float(total_marginal_cells),
        duplicate_assignment_prevented_count=int(duplicate_prevented_count),
        dispatch_plan=DispatchPlan(
            decisions=tuple(dispatch_decisions),
            rejections=tuple(dispatch_rejections),
        ),
        wall_time_ms=wall_ms,
    )


__all__ = [
    "ResourceAssignmentConfig",
    "assign_resources_to_tasks",
]

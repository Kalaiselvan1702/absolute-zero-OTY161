"""Nearest-feasible-unit baseline dispatch policy (NOT Phase 7 optimization)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Protocol, runtime_checkable

import numpy as np

from fireline.agents.contracts import (
    AgentRuntimeState,
    PlannedRoute,
    SuppressionTarget,
)
from fireline.agents.pathfinding import compute_single_source_routes, find_shortest_path
from fireline.agents.targets import find_burning_targets, find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityPolicy,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.units import UnitStatus
from fireline.contracts.weather import wind_from_deg_to_enu_vector
from fireline.simulation.state import CellState, SimulationState


class DispatchObjective(str, Enum):
    """Selection metric used by the nearest-feasible baseline dispatch policy."""

    MIN_ETA_MINUTES = "min_eta_minutes"
    MIN_DISTANCE_M = "min_distance_m"


@dataclass(frozen=True)
class DispatchConfig:
    """Explicit configuration for baseline target assignment and conflict control."""

    objective: DispatchObjective = DispatchObjective.MIN_ETA_MINUTES
    engagement_range_cells: int = 1
    allow_direct_target_cell_fallback: bool = False
    allow_multi_unit_same_target: bool = False
    max_units_per_target: int = 1
    min_dispatch_capacity_units: float = 1e-6
    require_full_suppression_capacity: bool = False

    def __post_init__(self) -> None:
        if self.engagement_range_cells < 0:
            raise ValueError(
                f"engagement_range_cells must be >= 0, got {self.engagement_range_cells}"
            )
        if self.max_units_per_target < 1:
            raise ValueError(
                f"max_units_per_target must be >= 1, got {self.max_units_per_target}"
            )
        if self.min_dispatch_capacity_units < 0.0:
            raise ValueError(
                f"min_dispatch_capacity_units must be >= 0, got {self.min_dispatch_capacity_units}"
            )
        if not isinstance(self.objective, DispatchObjective):
            object.__setattr__(self, "objective", DispatchObjective(self.objective))


@dataclass(frozen=True)
class DispatchDecision:
    """Single accepted unit -> target assignment with planned route and rationale."""

    unit_id: str
    target: SuppressionTarget
    route: PlannedRoute
    objective_value: float
    objective_name: str
    reason: str


@dataclass(frozen=True)
class AssignmentRejection:
    """Traceable explanation when a target or unit could not be dispatched."""

    unit_id: str | None
    fire_cell: tuple[int, int] | None
    reason: str


@dataclass(frozen=True)
class DispatchPlan:
    """Complete deterministic output of one interval-start dispatch pass."""

    decisions: tuple[DispatchDecision, ...] = ()
    rejections: tuple[AssignmentRejection, ...] = ()


@runtime_checkable
class DispatchPolicy(Protocol):
    """Replaceable dispatch interface (Phase 6 baseline; Phase 7 risk-aware optimizer)."""

    policy_name: str

    def plan_dispatch(
        self,
        agents: Mapping[str, AgentRuntimeState],
        sim_state: SimulationState,
        dataset: FirelineDataset,
        *,
        step: int,
        elapsed_minutes: float,
        traversability_policy: TraversabilityPolicy,
        required_effort_fn: Mapping[tuple[int, int], float] | None = None,
        burnout_elapsed_minutes_fn: Mapping[tuple[int, int], float] | None = None,
        suppression_effort_grid: np.ndarray | None = None,
    ) -> DispatchPlan: ...


class NearestFeasibleDispatchPolicy:
    """Deterministic nearest-feasible-unit baseline dispatch (no global optimization).

    Note on occupancy asymmetry (N5): this baseline always treats other units'
    positions and reserved engagement cells as unavailable regardless of
    ``AgentSystemConfig.allow_same_cell_occupancy``.
    """

    policy_name: str = "nearest_feasible_unit_baseline"

    def __init__(self, config: DispatchConfig | None = None) -> None:
        self.config = config or DispatchConfig()

    def plan_dispatch(
        self,
        agents: Mapping[str, AgentRuntimeState],
        sim_state: SimulationState,
        dataset: FirelineDataset,
        *,
        step: int,
        elapsed_minutes: float,
        traversability_policy: TraversabilityPolicy,
        required_effort_fn: Mapping[tuple[int, int], float] | None = None,
    ) -> DispatchPlan:
        cfg = self.config
        max_per_target = cfg.max_units_per_target if cfg.allow_multi_unit_same_target else 1

        burning_targets = find_burning_targets(sim_state.cell_state)
        if not burning_targets:
            return DispatchPlan()

        # Count active assignments per target and track reserved occupancy cells.
        target_claims: dict[tuple[int, int], int] = {}
        reserved_cells: set[tuple[int, int]] = set()
        for u in agents.values():
            reserved_cells.add(u.position)
            if u.assigned_target is not None:
                fc = u.assigned_target.fire_cell
                target_claims[fc] = target_claims.get(fc, 0) + 1
                reserved_cells.add(u.assigned_target.engagement_cell)

        eligible_targets = [
            fc for fc in burning_targets if target_claims.get(fc, 0) < max_per_target
        ]
        if not eligible_targets:
            return DispatchPlan()

        rejections: list[AssignmentRejection] = []
        eligible_units: list[AgentRuntimeState] = []
        for uid in sorted(agents):
            u = agents[uid]
            if u.status != UnitStatus.AVAILABLE:
                continue
            if u.remaining_cooldown_minutes > 1e-9:
                rejections.append(
                    AssignmentRejection(
                        unit_id=uid,
                        fire_cell=None,
                        reason="UNIT_IN_COOLDOWN",
                    )
                )
                continue
            if u.remaining_capacity_units < max(1e-12, cfg.min_dispatch_capacity_units):
                rejections.append(
                    AssignmentRejection(
                        unit_id=uid,
                        fire_cell=None,
                        reason="INSUFFICIENT_REMAINING_CAPACITY",
                    )
                )
                continue
            prof = getattr(u.spec, "resource_profile", None)
            lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
            if (
                u.water_tank_capacity_litres is not None
                and u.remaining_water_litres is not None
                and u.remaining_water_litres <= 1e-9
                and lpu is not None
            ):
                rejections.append(
                    AssignmentRejection(
                        unit_id=uid,
                        fire_cell=None,
                        reason="WATER_TANK_EMPTY_REQUIRES_REFILL",
                    )
                )
                continue
            eligible_units.append(u)

        if not eligible_units:
            for fc in eligible_targets:
                rejections.append(
                    AssignmentRejection(
                        unit_id=None,
                        fire_cell=fc,
                        reason="NO_AVAILABLE_ELIGIBLE_UNITS",
                    )
                )
            return DispatchPlan(rejections=tuple(rejections))

        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)

        # Precompute candidate feasible routes per (unit, target, engagement_cell).
        # Sort key guarantees deterministic tie-breaking across equal-ETA/distance assignments.
        candidates: list[tuple[float, float, int, int, int, int, str, PlannedRoute, float]] = []
        unit_target_feasible: set[tuple[str, tuple[int, int]]] = set()

        allow_direct = (
            cfg.engagement_range_cells == 0 or cfg.allow_direct_target_cell_fallback
        )
        rows, cols = dataset.grid.shape
        eng_r = cfg.engagement_range_cells
        for u in eligible_units:
            base_trav, comp_labels = get_static_traversability_components(
                dataset, unit_constraints=u.movement_constraints, policy=traversability_policy
            )
            u_comp = int(comp_labels[u.position]) if bool(base_trav[u.position]) else 0
            other_occupied = reserved_cells - {u.position}

            target_eng_map: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
            indirect_goals: set[tuple[int, int]] = set()
            direct_routes: dict[tuple[int, int], PlannedRoute] = {}
            trav_indirect = None

            for fc in eligible_targets:
                if cfg.require_full_suppression_capacity and required_effort_fn is not None:
                    req_e = float(required_effort_fn.get(fc, 0.0))
                    if u.remaining_capacity_units * u.suppression_effectiveness < req_e - 1e-9:
                        rejections.append(
                            AssignmentRejection(
                                unit_id=u.unit_id,
                                fire_cell=fc,
                                reason="INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION",
                            )
                        )
                        continue
                if u_comp > 0:
                    r0 = max(0, fc[0] - eng_r)
                    r1 = min(rows, fc[0] + eng_r + 1)
                    c0 = max(0, fc[1] - eng_r)
                    c1 = min(cols, fc[1] + eng_r + 1)
                    if not bool((comp_labels[r0:r1, c0:c1] == u_comp).any()):
                        continue
                if trav_indirect is None:
                    # Indirect engagement NEVER allows transiting active fire cells (matches controller).
                    trav_indirect = build_traversability_grid(
                        dataset,
                        unit_constraints=u.movement_constraints,
                        policy=traversability_policy,
                        active_fire_mask=active_fire_mask,
                        occupied_cells=other_occupied,
                        allowed_goal_cells=(),
                    )
                eng_list: tuple[tuple[tuple[int, int], float], ...] = ()
                if cfg.engagement_range_cells > 0:
                    eng_list = find_engagement_cells(
                        fc,
                        trav_indirect,
                        dataset.grid,
                        engagement_range_cells=cfg.engagement_range_cells,
                        allow_direct_target_cell_fallback=False,
                        occupied_cells=other_occupied,
                        unit_position=u.position,
                    )
                if eng_list:
                    if u_comp > 0:
                        filt_eng = tuple(
                            (ecell, d_m)
                            for ecell, d_m in eng_list
                            if int(comp_labels[ecell]) == u_comp
                        )
                    else:
                        filt_eng = eng_list
                    if filt_eng:
                        target_eng_map[fc] = filt_eng
                        for ecell, _ in filt_eng:
                            indirect_goals.add(ecell)
                        continue
                if not eng_list and allow_direct:
                    if u_comp > 0 and int(comp_labels[fc]) != u_comp:
                        continue
                    # Direct target cell fc may be entered ONLY as the terminal goal of
                    # a route to fc itself (never as an intermediate transit cell to F2).
                    if u.movement_constraints.allow_active_fire_traversal:
                        trav_direct = trav_indirect
                    else:
                        trav_direct = build_traversability_grid(
                            dataset,
                            unit_constraints=u.movement_constraints,
                            policy=traversability_policy,
                            active_fire_mask=active_fire_mask,
                            occupied_cells=other_occupied,
                            allowed_goal_cells=(fc,),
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
                        continue
                    if u.movement_constraints.allow_active_fire_traversal:
                        target_eng_map[fc] = direct_eng
                        indirect_goals.add(fc)
                    else:
                        rt_direct = find_shortest_path(
                            u.position,
                            fc,
                            trav_direct,
                            dataset.grid,
                            travel_speed_m_s=u.travel_speed_m_s,
                            allow_start_blocked=True,
                        )
                        if rt_direct is not None:
                            target_eng_map[fc] = direct_eng
                            direct_routes[fc] = rt_direct

            if not indirect_goals and not direct_routes:
                continue

            routes_map = (
                compute_single_source_routes(
                    u.position,
                    indirect_goals,
                    trav_indirect,
                    dataset.grid,
                    travel_speed_m_s=u.travel_speed_m_s,
                    allow_start_blocked=True,
                )
                if indirect_goals
                else {}
            )

            for fc, eng_list in target_eng_map.items():
                for ecell, eng_dist_m in eng_list:
                    route = direct_routes.get(fc) if (ecell == fc and fc in direct_routes) else routes_map.get(ecell)
                    if route is None:
                        continue
                    unit_target_feasible.add((u.unit_id, fc))
                    metric_val = (
                        route.estimated_travel_minutes
                        if cfg.objective == DispatchObjective.MIN_ETA_MINUTES
                        else route.total_distance_m
                    )
                    candidates.append(
                        (
                            round(metric_val, 9),
                            round(route.total_distance_m, 9),
                            fc[0],
                            fc[1],
                            ecell[0],
                            ecell[1],
                            u.unit_id,
                            route,
                            eng_dist_m,
                        )
                    )

        candidates.sort(key=lambda item: item[:7])

        assigned_units: set[str] = set()
        claimed_engagement_cells: set[tuple[int, int]] = set(reserved_cells)
        decisions: list[DispatchDecision] = []

        for (
            metric_val,
            _,
            fr,
            fc,
            er,
            ec,
            uid,
            route,
            eng_dist_m,
        ) in candidates:
            fire_cell = (fr, fc)
            eng_cell = (er, ec)
            if uid in assigned_units:
                continue
            if target_claims.get(fire_cell, 0) >= max_per_target:
                continue
            # Permit unit to stay on its own starting cell if already adjacent to target.
            if eng_cell in claimed_engagement_cells and eng_cell != agents[uid].position:
                continue

            assigned_units.add(uid)
            target_claims[fire_cell] = target_claims.get(fire_cell, 0) + 1
            claimed_engagement_cells.add(eng_cell)
            target = SuppressionTarget(
                target_id=f"fire:{fr},{fc}",
                fire_row=fr,
                fire_col=fc,
                engagement_row=er,
                engagement_col=ec,
                engagement_distance_m=eng_dist_m,
                assigned_step=step,
                assigned_at_minutes=float(elapsed_minutes),
            )
            decisions.append(
                DispatchDecision(
                    unit_id=uid,
                    target=target,
                    route=route,
                    objective_value=metric_val,
                    objective_name=cfg.objective.value,
                    reason=(
                        f"NEAREST_FEASIBLE_{cfg.objective.value.upper()} "
                        f"(val={metric_val:.4f}, dist_m={route.total_distance_m:.2f}, "
                        f"eta_min={route.estimated_travel_minutes:.4f})"
                    ),
                )
            )

        assigned_targets = {d.target.fire_cell for d in decisions}
        for fc in eligible_targets:
            if fc not in assigned_targets and target_claims.get(fc, 0) == 0:
                any_feasible = any((u.unit_id, fc) in unit_target_feasible for u in eligible_units)
                rejections.append(
                    AssignmentRejection(
                        unit_id=None,
                        fire_cell=fc,
                        reason=(
                            "ALL_FEASIBLE_UNITS_ASSIGNED_ELSEWHERE"
                            if any_feasible
                            else "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"
                        ),
                    )
                )

        return DispatchPlan(decisions=tuple(decisions), rejections=tuple(rejections))


class HoldIdleDispatchPolicy:
    """Explicit no-op dispatch policy leaving all AVAILABLE units idle.

    Used for isolated counterfactual branches so existing MOVING, SUPPRESSING,
    and COOLDOWN missions continue normally while no new unintended assignments
    are created for idle units.
    """

    policy_name: str = "hold_idle_policy"

    def plan_dispatch(
        self,
        agents: Mapping[str, AgentRuntimeState],
        sim_state: SimulationState,
        dataset: FirelineDataset,
        *,
        step: int,
        elapsed_minutes: float,
        traversability_policy: TraversabilityPolicy,
        required_effort_fn: Mapping[tuple[int, int], float] | None = None,
        burnout_elapsed_minutes_fn: Mapping[tuple[int, int], float] | None = None,
        suppression_effort_grid: np.ndarray | None = None,
    ) -> DispatchPlan:
        del (
            agents,
            sim_state,
            dataset,
            step,
            elapsed_minutes,
            traversability_policy,
            required_effort_fn,
            burnout_elapsed_minutes_fn,
            suppression_effort_grid,
        )
        return DispatchPlan()


_INV_SQRT2 = math.sqrt(0.5)
_MOORE8_DIRS: tuple[tuple[int, int, float, float], ...] = (
    (-1, 0, 0.0, 1.0),
    (-1, 1, _INV_SQRT2, _INV_SQRT2),
    (0, 1, 1.0, 0.0),
    (1, 1, _INV_SQRT2, -_INV_SQRT2),
    (1, 0, 0.0, -1.0),
    (1, -1, -_INV_SQRT2, -_INV_SQRT2),
    (0, -1, -1.0, 0.0),
    (-1, -1, -_INV_SQRT2, _INV_SQRT2),
)


DEFAULT_BURNOUT_SAFETY_MARGIN_MIN: float = 0.25


def compute_target_spread_risk(
    fc: tuple[int, int],
    sim_state: SimulationState,
    dataset: FirelineDataset,
    wind_vec: tuple[float, float] | None,
    wind_speed_ms: float,
    *,
    wind_alignment_weight: float = 1.6,
    wind_speed_scale_m_s: float = 4.0,
    unburned_neighbor_weight: float = 1.0,
    slope_uphill_weight: float = 0.5,
    fuel_weight: float = 0.25,
) -> float:
    """Physics-informed local downwind head-fire spread risk for one burning cell.

    Shared by RiskAwareDispatchPolicy and Phase 7.2 candidate generation so both
    prioritize active fronts using identical wind, slope, fuel, and Moore-8 exposure.
    """
    fr, fcol = fc
    rows, cols = sim_state.shape
    elev = dataset.elevation_m.data if dataset.elevation_m is not None else None
    unburned_score = 0.0
    wind_score = 0.0
    slope_score = 0.0
    fuel_score = 0.0
    wind_gain = min(2.5, max(0.25, wind_speed_ms / max(0.5, wind_speed_scale_m_s)))
    src_elev = float(elev[fr, fcol]) if elev is not None else 0.0

    nb_code = int(CellState.NON_BURNABLE)
    for dr, dc, ue, un in _MOORE8_DIRS:
        nr, nc = fr + dr, fcol + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        if abs(dr) == 1 and abs(dc) == 1:
            if (
                int(sim_state.cell_state[fr, nc]) == nb_code
                or int(sim_state.cell_state[nr, fcol]) == nb_code
            ):
                continue
        if int(sim_state.cell_state[nr, nc]) != int(CellState.UNBURNED):
            continue
        nfuel = float(sim_state.fuel_remaining[nr, nc])
        if nfuel <= 0.0:
            continue
        unburned_score += 1.0
        fuel_score += nfuel
        if wind_vec is not None:
            cos_w = ue * wind_vec[0] + un * wind_vec[1]
            if cos_w > 0.0:
                wind_score += cos_w * wind_gain
        if elev is not None:
            dist_m = math.hypot(dc * dataset.grid.cell_size_m, dr * dataset.grid.cell_size_m)
            dir_slope = (float(elev[nr, nc]) - src_elev) / max(1.0, dist_m)
            if dir_slope > 0.0:
                slope_score += min(1.0, dir_slope * 2.5)

    if unburned_score == 0.0:
        return 0.0
    return (
        unburned_neighbor_weight * unburned_score
        + wind_alignment_weight * wind_score
        + slope_uphill_weight * slope_score
        + fuel_weight * (fuel_score / max(1.0, unburned_score))
    )


def is_solo_action_burnout_feasible(
    *,
    elapsed_minutes: float,
    eta_minutes: float,
    remaining_effort_units: float,
    remaining_capacity_units: float,
    suppression_rate_units_per_min: float,
    suppression_effectiveness: float,
    burnout_elapsed_minutes: float | None,
    safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
) -> bool:
    """Shared burnout-feasibility predicate for solo suppression assignments.

    Returns True iff the unit has enough remaining capacity to supply the remaining
    effort AND can arrive and complete suppression before natural cell burnout.
    """
    eff = float(suppression_effectiveness)
    rem_e = max(0.0, float(remaining_effort_units))
    if float(remaining_capacity_units) * eff < rem_e - 1e-9:
        return False
    if burnout_elapsed_minutes is None or not math.isfinite(burnout_elapsed_minutes):
        return True
    eff_rate = max(1e-9, float(suppression_rate_units_per_min) * eff)
    t_finish = float(elapsed_minutes) + float(eta_minutes) + (rem_e / eff_rate)
    return t_finish <= float(burnout_elapsed_minutes) - float(safety_margin_min)


@dataclass(frozen=True)
class RiskAwareDispatchConfig:
    """Configuration for burnout-aware, wind-aligned, anti-clustering dispatch."""

    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    require_finishable_before_burnout: bool = True
    burnout_safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN
    wind_alignment_weight: float = 1.6
    wind_speed_scale_m_s: float = 4.0
    unburned_neighbor_weight: float = 1.0
    slope_uphill_weight: float = 0.5
    fuel_weight: float = 0.25
    partial_progress_bonus: float = 1.2
    eta_penalty_per_min: float = 0.14
    clustering_penalty: float = 1.25
    clustering_radius_cells: int = 3
    allow_unfinishable_fallback_if_none: bool = False
    scoring_mode: str = "risk_per_minute"

    def __post_init__(self) -> None:
        if self.burnout_safety_margin_min < 0.0 or not math.isfinite(self.burnout_safety_margin_min):
            raise ValueError("burnout_safety_margin_min must be finite and >= 0")
        if self.clustering_radius_cells < 0:
            raise ValueError("clustering_radius_cells must be >= 0")
        if self.scoring_mode not in ("risk_per_minute", "additive_eta"):
            raise ValueError(
                f"scoring_mode must be 'risk_per_minute' or 'additive_eta', got {self.scoring_mode!r}"
            )


class RiskAwareDispatchPolicy:
    """Deterministic burnout-filtered, wind-aligned, anti-clustering dispatch policy.

    Addresses three confirmed weaknesses of legacy ETA-only NearestFeasibleDispatchPolicy:
      1. Eliminates wasted capacity on doomed cells that naturally burn out before
         the unit can arrive and complete required suppression effort.
      2. Prioritizes active downwind head-fire fronts threatening the most unburned
         fuel (incorporating wind vector, directional slope, and fuel remaining).
      3. Penalizes clustering multiple idle units near the same flank when distinct
         threatening fronts exist.

    Strictly honors unit speed, remaining capacity, cooldown, water barriers,
    active-fire avoidance, and cell occupancy — zero teleportation or parameter cheating.
    """

    policy_name: str = "risk_aware_front_dispatch"

    def __init__(self, config: RiskAwareDispatchConfig | DispatchConfig | None = None) -> None:
        if isinstance(config, DispatchConfig):
            self.risk_config = RiskAwareDispatchConfig(dispatch=config)
        elif isinstance(config, RiskAwareDispatchConfig):
            self.risk_config = config
        else:
            self.risk_config = RiskAwareDispatchConfig()
        self.config: DispatchConfig = self.risk_config.dispatch

    def _compute_target_spread_risk(
        self,
        fc: tuple[int, int],
        sim_state: SimulationState,
        dataset: FirelineDataset,
        wind_vec: tuple[float, float] | None,
        wind_speed_ms: float,
    ) -> float:
        rcfg = self.risk_config
        return compute_target_spread_risk(
            fc,
            sim_state,
            dataset,
            wind_vec,
            wind_speed_ms,
            wind_alignment_weight=rcfg.wind_alignment_weight,
            wind_speed_scale_m_s=rcfg.wind_speed_scale_m_s,
            unburned_neighbor_weight=rcfg.unburned_neighbor_weight,
            slope_uphill_weight=rcfg.slope_uphill_weight,
            fuel_weight=rcfg.fuel_weight,
        )

    def plan_dispatch(
        self,
        agents: Mapping[str, AgentRuntimeState],
        sim_state: SimulationState,
        dataset: FirelineDataset,
        *,
        step: int,
        elapsed_minutes: float,
        traversability_policy: TraversabilityPolicy,
        required_effort_fn: Mapping[tuple[int, int], float] | None = None,
        burnout_elapsed_minutes_fn: Mapping[tuple[int, int], float] | None = None,
        suppression_effort_grid: np.ndarray | None = None,
    ) -> DispatchPlan:
        rcfg = self.risk_config
        cfg = self.config
        max_per_target = cfg.max_units_per_target if cfg.allow_multi_unit_same_target else 1

        burning_targets = find_burning_targets(sim_state.cell_state)
        if not burning_targets:
            return DispatchPlan()

        target_claims: dict[tuple[int, int], int] = {}
        reserved_cells: set[tuple[int, int]] = set()
        active_target_positions: list[tuple[int, int]] = []
        for u in agents.values():
            reserved_cells.add(u.position)
            if u.assigned_target is not None:
                fc = u.assigned_target.fire_cell
                target_claims[fc] = target_claims.get(fc, 0) + 1
                reserved_cells.add(u.assigned_target.engagement_cell)
                active_target_positions.append(fc)

        eligible_targets = [
            fc for fc in burning_targets if target_claims.get(fc, 0) < max_per_target
        ]
        if not eligible_targets:
            return DispatchPlan()

        rejections: list[AssignmentRejection] = []
        eligible_units: list[AgentRuntimeState] = []
        for uid in sorted(agents):
            u = agents[uid]
            if u.status != UnitStatus.AVAILABLE:
                continue
            if u.remaining_cooldown_minutes > 1e-9:
                rejections.append(AssignmentRejection(uid, None, "UNIT_IN_COOLDOWN"))
                continue
            if u.remaining_capacity_units < max(1e-12, cfg.min_dispatch_capacity_units):
                rejections.append(AssignmentRejection(uid, None, "INSUFFICIENT_REMAINING_CAPACITY"))
                continue
            prof = getattr(u.spec, "resource_profile", None)
            lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
            if (
                u.water_tank_capacity_litres is not None
                and u.remaining_water_litres is not None
                and u.remaining_water_litres <= 1e-9
                and lpu is not None
            ):
                rejections.append(AssignmentRejection(uid, None, "WATER_TANK_EMPTY_REQUIRES_REFILL"))
                continue
            eligible_units.append(u)

        if not eligible_units:
            for fc in eligible_targets:
                rejections.append(AssignmentRejection(None, fc, "NO_AVAILABLE_ELIGIBLE_UNITS"))
            return DispatchPlan(rejections=tuple(rejections))

        # Resolve current weather vector for downwind head-fire front scoring.
        wind_vec: tuple[float, float] | None = None
        wind_speed_ms = 0.0
        if dataset.weather is not None and step in dataset.weather.records["step"].values:
            ws = dataset.weather.get_step(step)
            wind_speed_ms = float(ws.wind_speed_m_s)
            wind_vec = wind_from_deg_to_enu_vector(float(ws.wind_direction_from_deg))

        risk_scores: dict[tuple[int, int], float] = {
            fc: self._compute_target_spread_risk(fc, sim_state, dataset, wind_vec, wind_speed_ms)
            for fc in eligible_targets
        }

        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        allow_direct = cfg.engagement_range_cells == 0 or cfg.allow_direct_target_cell_fallback
        enforce_solo_burnout = not (cfg.allow_multi_unit_same_target and max_per_target >= 2)
        default_req_e = 18.0

        # Candidate tuple: (base_score, route_eta, dist, fc, ecell, uid, route, eng_dist_m, finishable)
        candidates: list[tuple[float, float, float, tuple[int, int], tuple[int, int], str, PlannedRoute, float, bool]] = []
        burned_out_before_done: set[tuple[str, tuple[int, int]]] = set()
        unit_target_feasible: set[tuple[str, tuple[int, int]]] = set()

        rows, cols = dataset.grid.shape
        eng_r = cfg.engagement_range_cells
        for u in eligible_units:
            eff_rate = max(1e-9, float(u.suppression_rate_units_per_min) * float(u.suppression_effectiveness))
            base_trav, comp_labels = get_static_traversability_components(
                dataset, unit_constraints=u.movement_constraints, policy=traversability_policy
            )
            u_comp = int(comp_labels[u.position]) if bool(base_trav[u.position]) else 0
            other_occupied = reserved_cells - {u.position}
            trav_indirect = None
            target_eng_map: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
            indirect_goals: set[tuple[int, int]] = set()
            direct_routes: dict[tuple[int, int], PlannedRoute] = {}

            for fc in eligible_targets:
                req_e = float(required_effort_fn.get(fc, default_req_e)) if required_effort_fn is not None else default_req_e
                cur_e = float(suppression_effort_grid[fc[0], fc[1]]) if suppression_effort_grid is not None else 0.0
                rem_e = max(0.0, req_e - cur_e)
                if u.remaining_capacity_units * u.suppression_effectiveness < rem_e - 1e-9:
                    if cfg.require_full_suppression_capacity:
                        rejections.append(
                            AssignmentRejection(u.unit_id, fc, "INSUFFICIENT_CAPACITY_FOR_FULL_SUPPRESSION")
                        )
                        continue
                if u_comp > 0:
                    r0 = max(0, fc[0] - eng_r)
                    r1 = min(rows, fc[0] + eng_r + 1)
                    c0 = max(0, fc[1] - eng_r)
                    c1 = min(cols, fc[1] + eng_r + 1)
                    if not bool((comp_labels[r0:r1, c0:c1] == u_comp).any()):
                        continue
                if trav_indirect is None:
                    trav_indirect = build_traversability_grid(
                        dataset,
                        unit_constraints=u.movement_constraints,
                        policy=traversability_policy,
                        active_fire_mask=active_fire_mask,
                        occupied_cells=other_occupied,
                        allowed_goal_cells=(),
                    )
                eng_list: tuple[tuple[tuple[int, int], float], ...] = ()
                if cfg.engagement_range_cells > 0:
                    eng_list = find_engagement_cells(
                        fc,
                        trav_indirect,
                        dataset.grid,
                        engagement_range_cells=cfg.engagement_range_cells,
                        allow_direct_target_cell_fallback=False,
                        occupied_cells=other_occupied,
                        unit_position=u.position,
                    )
                if eng_list:
                    filt_eng = (
                        tuple((ecell, d_m) for ecell, d_m in eng_list if int(comp_labels[ecell]) == u_comp)
                        if u_comp > 0
                        else eng_list
                    )
                    if filt_eng:
                        target_eng_map[fc] = filt_eng
                        for ecell, _ in filt_eng:
                            indirect_goals.add(ecell)
                        continue
                if not eng_list and allow_direct:
                    if u_comp > 0 and int(comp_labels[fc]) != u_comp:
                        continue
                    trav_direct = (
                        trav_indirect
                        if u.movement_constraints.allow_active_fire_traversal
                        else build_traversability_grid(
                            dataset,
                            unit_constraints=u.movement_constraints,
                            policy=traversability_policy,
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
                        continue
                    if u.movement_constraints.allow_active_fire_traversal:
                        target_eng_map[fc] = direct_eng
                        indirect_goals.add(fc)
                    else:
                        rt_direct = find_shortest_path(
                            u.position,
                            fc,
                            trav_direct,
                            dataset.grid,
                            travel_speed_m_s=u.travel_speed_m_s,
                            allow_start_blocked=True,
                        )
                        if rt_direct is not None:
                            target_eng_map[fc] = direct_eng
                            direct_routes[fc] = rt_direct

            if not indirect_goals and not direct_routes:
                continue

            routes_map = (
                compute_single_source_routes(
                    u.position,
                    indirect_goals,
                    trav_indirect,
                    dataset.grid,
                    travel_speed_m_s=u.travel_speed_m_s,
                    allow_start_blocked=True,
                )
                if indirect_goals
                else {}
            )

            for fc, eng_list in target_eng_map.items():
                req_e = float(required_effort_fn.get(fc, default_req_e)) if required_effort_fn is not None else default_req_e
                cur_e = float(suppression_effort_grid[fc[0], fc[1]]) if suppression_effort_grid is not None else 0.0
                rem_e = max(0.0, req_e - cur_e)
                prog_bonus = rcfg.partial_progress_bonus * (cur_e / req_e) if (cur_e > 0.0 and req_e > 0.0) else 0.0

                for ecell, eng_dist_m in eng_list:
                    route = direct_routes.get(fc) if (ecell == fc and fc in direct_routes) else routes_map.get(ecell)
                    if route is None:
                        continue
                    unit_target_feasible.add((u.unit_id, fc))
                    finishable = is_solo_action_burnout_feasible(
                        elapsed_minutes=float(elapsed_minutes),
                        eta_minutes=float(route.estimated_travel_minutes),
                        remaining_effort_units=rem_e,
                        remaining_capacity_units=float(u.remaining_capacity_units),
                        suppression_rate_units_per_min=float(u.suppression_rate_units_per_min),
                        suppression_effectiveness=float(u.suppression_effectiveness),
                        burnout_elapsed_minutes=burnout_elapsed_minutes_fn.get(fc)
                        if burnout_elapsed_minutes_fn is not None
                        else None,
                        safety_margin_min=rcfg.burnout_safety_margin_min,
                    )
                    if enforce_solo_burnout and rcfg.require_finishable_before_burnout and not finishable:
                        burned_out_before_done.add((u.unit_id, fc))
                        if not rcfg.allow_unfinishable_fallback_if_none:
                            continue
                    if rcfg.scoring_mode == "risk_per_minute":
                        total_commit_min = max(
                            1.0, float(route.estimated_travel_minutes) + (rem_e / eff_rate)
                        )
                        base_score = (risk_scores[fc] + prog_bonus) / total_commit_min
                    else:
                        base_score = (
                            risk_scores[fc]
                            + prog_bonus
                            - rcfg.eta_penalty_per_min * float(route.estimated_travel_minutes)
                        )
                    if enforce_solo_burnout and not finishable:
                        base_score -= 100.0
                    candidates.append(
                        (
                            base_score,
                            round(float(route.estimated_travel_minutes), 9),
                            round(float(route.total_distance_m), 9),
                            fc,
                            ecell,
                            u.unit_id,
                            route,
                            eng_dist_m,
                            finishable,
                        )
                    )

        # Iterative greedy selection with anti-clustering penalty around already-assigned targets.
        assigned_units: set[str] = set()
        claimed_engagement_cells: set[tuple[int, int]] = set(reserved_cells)
        chosen_targets: list[tuple[int, int]] = list(active_target_positions)
        decisions: list[DispatchDecision] = []

        pool = list(candidates)
        while pool and len(assigned_units) < len(eligible_units):
            best_idx = -1
            best_key: tuple[float, float, float, int, int, int, int, str] | None = None
            best_eff_score = -math.inf
            for idx, item in enumerate(pool):
                base_sc, eta_m, dist_m, fc, ecell, uid, route, eng_dist_m, finishable = item
                if uid in assigned_units:
                    continue
                if target_claims.get(fc, 0) >= max_per_target:
                    continue
                if ecell in claimed_engagement_cells and ecell != agents[uid].position:
                    continue
                # Anti-clustering penalty relative to active + already-selected fronts.
                eff_score = base_sc
                if rcfg.clustering_radius_cells > 0 and chosen_targets:
                    min_d = min(abs(fc[0] - tr) + abs(fc[1] - tc) for tr, tc in chosen_targets)
                    if min_d <= rcfg.clustering_radius_cells:
                        prox = 1.0 - (min_d / float(rcfg.clustering_radius_cells + 1))
                        if rcfg.scoring_mode == "risk_per_minute":
                            cluster_frac = min(0.85, 0.35 * (rcfg.clustering_penalty / 1.25) * prox)
                            eff_score = base_sc * (1.0 - cluster_frac) if base_sc > 0.0 else base_sc - cluster_frac
                        else:
                            eff_score = base_sc - rcfg.clustering_penalty * prox
                key = (
                    -round(eff_score, 9),
                    eta_m,
                    dist_m,
                    fc[0],
                    fc[1],
                    ecell[0],
                    ecell[1],
                    uid,
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
                    best_eff_score = eff_score

            if best_idx < 0:
                break
            _, eta_m, dist_m, fc, ecell, uid, route, eng_dist_m, finishable = pool[best_idx]
            assigned_units.add(uid)
            target_claims[fc] = target_claims.get(fc, 0) + 1
            claimed_engagement_cells.add(ecell)
            chosen_targets.append(fc)
            tgt = SuppressionTarget(
                target_id=f"fire:{fc[0]},{fc[1]}",
                fire_row=fc[0],
                fire_col=fc[1],
                engagement_row=ecell[0],
                engagement_col=ecell[1],
                engagement_distance_m=eng_dist_m,
                assigned_step=step,
                assigned_at_minutes=float(elapsed_minutes),
            )
            decisions.append(
                DispatchDecision(
                    unit_id=uid,
                    target=tgt,
                    route=route,
                    objective_value=round(best_eff_score, 6),
                    objective_name="risk_aware_front_score",
                    reason=(
                        f"RISK_AWARE_FRONT (score={best_eff_score:.3f}, "
                        f"risk={risk_scores[fc]:.3f}, eta_min={eta_m:.2f}, "
                        f"dist_m={dist_m:.1f}, finishable={finishable})"
                    ),
                )
            )

        assigned_targets = {d.target.fire_cell for d in decisions}
        for fc in eligible_targets:
            if fc not in assigned_targets and target_claims.get(fc, 0) == 0:
                any_burnout_rej = any((u.unit_id, fc) in burned_out_before_done for u in eligible_units)
                any_feasible = any((u.unit_id, fc) in unit_target_feasible for u in eligible_units)
                if any_burnout_rej and rcfg.require_finishable_before_burnout:
                    reason = "TARGET_BURNS_OUT_BEFORE_COMPLETION"
                elif any_feasible:
                    reason = "ALL_FEASIBLE_UNITS_ASSIGNED_ELSEWHERE"
                else:
                    reason = "NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL"
                rejections.append(AssignmentRejection(None, fc, reason))

        return DispatchPlan(decisions=tuple(decisions), rejections=tuple(rejections))

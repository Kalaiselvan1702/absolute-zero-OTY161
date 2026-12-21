"""Nearest-feasible-unit baseline dispatch policy (NOT Phase 7 optimization)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

import numpy as np

from fireline.agents.contracts import (
    AgentRuntimeState,
    PlannedRoute,
    SuppressionTarget,
)
from fireline.agents.pathfinding import compute_single_source_routes
from fireline.agents.targets import find_burning_targets, find_engagement_cells
from fireline.agents.traversability import TraversabilityPolicy, build_traversability_grid
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.units import UnitStatus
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
    ) -> DispatchPlan: ...


class NearestFeasibleDispatchPolicy:
    """Deterministic nearest-feasible-unit baseline dispatch (no global optimization)."""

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

        for u in eligible_units:
            other_occupied = reserved_cells - {u.position}
            # Direct target cell is only allowed as goal when engagement_range_cells == 0
            # or allow_direct_target_cell_fallback is True.
            allowed_goals = (
                tuple(eligible_targets)
                if (cfg.engagement_range_cells == 0 or cfg.allow_direct_target_cell_fallback)
                else ()
            )
            trav = build_traversability_grid(
                dataset,
                unit_constraints=u.movement_constraints,
                policy=traversability_policy,
                active_fire_mask=active_fire_mask,
                occupied_cells=other_occupied,
                allowed_goal_cells=allowed_goals,
            )

            target_eng_map: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
            all_goals: set[tuple[int, int]] = set()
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
                eng_list = find_engagement_cells(
                    fc,
                    trav,
                    dataset.grid,
                    engagement_range_cells=cfg.engagement_range_cells,
                    allow_direct_target_cell_fallback=cfg.allow_direct_target_cell_fallback,
                    occupied_cells=other_occupied,
                    unit_position=u.position,
                )
                if not eng_list:
                    continue
                target_eng_map[fc] = eng_list
                for ecell, _ in eng_list:
                    all_goals.add(ecell)

            if not all_goals:
                continue

            routes_map = compute_single_source_routes(
                u.position,
                all_goals,
                trav,
                dataset.grid,
                travel_speed_m_s=u.travel_speed_m_s,
                allow_start_blocked=True,
            )

            for fc, eng_list in target_eng_map.items():
                for ecell, eng_dist_m in eng_list:
                    route = routes_map.get(ecell)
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
    ) -> DispatchPlan:
        del agents, sim_state, dataset, step, elapsed_minutes, traversability_policy, required_effort_fn
        return DispatchPlan()

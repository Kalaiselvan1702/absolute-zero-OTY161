"""Speed-limited, continuous-progress grid movement without teleportation."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from fireline.agents.contracts import AgentRuntimeState, PlannedRoute
from fireline.agents.traversability import (
    BLOCK_WATER,
    StaticDijkstraCache,
    TraversabilityGrid,
    get_cached_static_dijkstra_map,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.units import ResourceCategory, UnitStatus

_TIME_EPS = 1e-12
_DIST_EPS = 1e-9
_ORTHO_REF_M = 100.0
_DIAG_REF_M = math.hypot(100.0, 100.0)


class MovementPhaseState(str, Enum):
    """Explicit continuous movement state for a firefighting resource."""

    IDLE = "IDLE"
    MOBILISING = "MOBILISING"
    TRAVELLING = "TRAVELLING"
    ARRIVED = "ARRIVED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class MovementStepOutcome:
    """Result of advancing one agent along its PlannedRoute during [t_start, t_end)."""

    agent: AgentRuntimeState
    distance_moved_m: float
    cells_entered: tuple[tuple[int, int], ...]
    arrived: bool
    arrival_time_minutes: float | None
    post_arrival_minutes: float
    blocked_reason: str | None = None
    conflict_cell: tuple[int, int] | None = None


@dataclass(frozen=True)
class UnitTravelState:
    """Explicit continuous per-unit travel state supporting clean mid-route rerouting."""

    unit_id: str
    current_position: tuple[int, int]
    destination: tuple[int, int] | None
    planned_route: PlannedRoute | None
    distance_remaining_m: float
    effective_speed_mps: float
    estimated_arrival_step: int | None
    actual_arrival_step: int | None
    movement_state: MovementPhaseState
    route_leg_index: int = 0
    leg_progress_m: float = 0.0
    accumulated_distance_m: float = 0.0
    base_speed_mps: float = 1.0
    estimated_arrival_minutes: float | None = None
    actual_arrival_minutes: float | None = None
    reroute_count: int = 0
    blocked_reason: str | None = None
    conflict_cell: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not self.unit_id or not self.unit_id.strip():
            raise ValueError("UnitTravelState.unit_id must be non-empty.")
        if not math.isfinite(self.base_speed_mps) or self.base_speed_mps <= 0.0:
            raise ValueError(f"base_speed_mps must be > 0, got {self.base_speed_mps}")
        if not math.isfinite(self.effective_speed_mps) or self.effective_speed_mps <= 0.0:
            raise ValueError(f"effective_speed_mps must be > 0, got {self.effective_speed_mps}")
        if not math.isfinite(self.distance_remaining_m) or self.distance_remaining_m < -_DIST_EPS:
            raise ValueError(f"distance_remaining_m must be >= 0, got {self.distance_remaining_m}")
        if not math.isfinite(self.accumulated_distance_m) or self.accumulated_distance_m < -_DIST_EPS:
            raise ValueError(f"accumulated_distance_m must be >= 0, got {self.accumulated_distance_m}")
        if not math.isfinite(self.leg_progress_m) or self.leg_progress_m < -_DIST_EPS:
            raise ValueError(f"leg_progress_m must be >= 0, got {self.leg_progress_m}")
        if self.route_leg_index < 0:
            raise ValueError(f"route_leg_index must be >= 0, got {self.route_leg_index}")
        object.__setattr__(self, "distance_remaining_m", max(0.0, float(self.distance_remaining_m)))
        object.__setattr__(self, "accumulated_distance_m", max(0.0, float(self.accumulated_distance_m)))
        object.__setattr__(self, "leg_progress_m", max(0.0, float(self.leg_progress_m)))
        object.__setattr__(
            self, "current_position", (int(self.current_position[0]), int(self.current_position[1]))
        )
        if self.destination is not None:
            object.__setattr__(
                self, "destination", (int(self.destination[0]), int(self.destination[1]))
            )
        if not isinstance(self.movement_state, MovementPhaseState):
            object.__setattr__(
                self, "movement_state", MovementPhaseState(str(self.movement_state))
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "current_position": [self.current_position[0], self.current_position[1]],
            "destination": (
                [self.destination[0], self.destination[1]]
                if self.destination is not None
                else None
            ),
            "planned_route_waypoints": (
                [list(wp) for wp in self.planned_route.waypoints]
                if self.planned_route is not None
                else None
            ),
            "route_leg_index": int(self.route_leg_index),
            "leg_progress_m": round(self.leg_progress_m, 4),
            "distance_remaining_m": round(self.distance_remaining_m, 4),
            "accumulated_distance_m": round(self.accumulated_distance_m, 4),
            "base_speed_mps": round(self.base_speed_mps, 4),
            "effective_speed_mps": round(self.effective_speed_mps, 4),
            "estimated_arrival_step": self.estimated_arrival_step,
            "actual_arrival_step": self.actual_arrival_step,
            "estimated_arrival_minutes": (
                round(self.estimated_arrival_minutes, 3)
                if self.estimated_arrival_minutes is not None
                else None
            ),
            "actual_arrival_minutes": (
                round(self.actual_arrival_minutes, 3)
                if self.actual_arrival_minutes is not None
                else None
            ),
            "movement_state": self.movement_state.value,
            "reroute_count": int(self.reroute_count),
            "blocked_reason": self.blocked_reason,
            "conflict_cell": list(self.conflict_cell) if self.conflict_cell is not None else None,
        }


def validate_route_continuity(route: PlannedRoute) -> None:
    """Verify every consecutive waypoint pair is a valid 8-neighbour step."""
    for i in range(route.num_legs):
        r0, c0 = route.waypoints[i]
        r1, c1 = route.waypoints[i + 1]
        dr, dc = abs(r1 - r0), abs(c1 - c0)
        if dr > 1 or dc > 1 or (dr == 0 and dc == 0):
            raise ValueError(
                f"Invalid non-adjacent route leg {i}: {(r0, c0)} -> {(r1, c1)} (teleportation forbidden)."
            )


def validate_route_against_traversability(
    route: PlannedRoute,
    traversability: TraversabilityGrid,
    *,
    dataset: FirelineDataset | None = None,
    allow_start_blocked: bool = True,
) -> None:
    """Verify 8-neighbor continuity, geometry, zero water (code==80), and zero diagonal pinch."""
    validate_route_continuity(route)
    trav_mask = traversability.traversable_mask
    reason_mask = traversability.block_reason_code
    lc_arr = (
        dataset.landcover_code.data
        if (dataset is not None and dataset.landcover_code is not None)
        else None
    )

    if not allow_start_blocked:
        sr, sc = route.waypoints[0]
        if not bool(trav_mask[sr, sc]):
            raise ValueError(f"Route start {(sr, sc)} is non-traversable.")
        if lc_arr is not None and int(lc_arr[sr, sc]) == WATER_LANDCOVER_CODE:
            raise ValueError(f"Route start {(sr, sc)} is on water (landcover_code == 80).")

    for i in range(route.num_legs):
        r0, c0 = route.waypoints[i]
        r1, c1 = route.waypoints[i + 1]
        if not bool(trav_mask[r1, c1]):
            if int(reason_mask[r1, c1]) == BLOCK_WATER:
                raise ValueError(f"Route enters water cell {(r1, c1)} at leg {i}.")
            raise ValueError(f"Route enters non-traversable cell {(r1, c1)} at leg {i}.")
        if lc_arr is not None and int(lc_arr[r1, c1]) == WATER_LANDCOVER_CODE:
            raise ValueError(f"Route enters water cell {(r1, c1)} (code == 80) at leg {i}.")
        if abs(r1 - r0) == 1 and abs(c1 - c0) == 1:
            if not traversability.can_step_diagonal(r0, c0, r1, c1):
                raise ValueError(
                    f"Route cuts pinched diagonal corner {(r0, c0)} -> {(r1, c1)} at leg {i}."
                )


def compute_maximum_step_distance_m(
    effective_speed_mps: float,
    elapsed_seconds: float,
) -> float:
    """Return exact continuous movement ceiling ``effective_speed_mps * elapsed_seconds``."""
    if not math.isfinite(effective_speed_mps) or effective_speed_mps <= 0.0:
        raise ValueError(f"effective_speed_mps must be finite > 0, got {effective_speed_mps}")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0.0:
        raise ValueError(f"elapsed_seconds must be finite >= 0, got {elapsed_seconds}")
    return float(effective_speed_mps) * float(elapsed_seconds)


def _resolve_leg_multiplier(
    route: PlannedRoute,
    leg_idx: int,
    traversability: TraversabilityGrid | None = None,
) -> float:
    if traversability is not None and leg_idx < route.num_legs:
        r0, c0 = route.waypoints[leg_idx]
        r1, c1 = route.waypoints[leg_idx + 1]
        m0 = float(traversability.cell_cost_multiplier[r0, c0])
        m1 = float(traversability.cell_cost_multiplier[r1, c1])
        if math.isfinite(m0) and math.isfinite(m1):
            return max(1.0, 0.5 * (m0 + m1))
    if leg_idx < route.num_legs:
        return max(1.0, float(route.leg_cost_multipliers[leg_idx]))
    return 1.0


def compute_distance_remaining_m(
    route: PlannedRoute | None,
    route_leg_index: int = 0,
    leg_progress_m: float = 0.0,
) -> float:
    """Return exact remaining geometric distance (m) along PlannedRoute."""
    if route is None or route.num_legs == 0 or route_leg_index >= route.num_legs:
        return 0.0
    rem_legs = route.leg_distances_m[route_leg_index:]
    if not rem_legs:
        return 0.0
    total = math.fsum(sorted(rem_legs)) - float(leg_progress_m)
    return max(0.0, total)


def compute_weighted_remaining_m(
    route: PlannedRoute | None,
    route_leg_index: int = 0,
    leg_progress_m: float = 0.0,
    traversability: TraversabilityGrid | None = None,
) -> float:
    """Return remaining terrain-weighted path cost (m) for accurate ETA calculation."""
    if route is None or route.num_legs == 0 or route_leg_index >= route.num_legs:
        return 0.0
    rem_weighted: list[float] = []
    for idx in range(route_leg_index, route.num_legs):
        d = float(route.leg_distances_m[idx])
        if idx == route_leg_index:
            d = max(0.0, d - float(leg_progress_m))
        m = _resolve_leg_multiplier(route, idx, traversability)
        rem_weighted.append(d * m)
    return max(0.0, math.fsum(sorted(rem_weighted)))


def compute_effective_speed_mps(
    base_speed_mps: float,
    route: PlannedRoute | None = None,
    route_leg_index: int = 0,
    traversability: TraversabilityGrid | None = None,
) -> float:
    """Return terrain-adjusted speed ``base_speed_mps / leg_multiplier`` (m/s)."""
    if route is None or route.num_legs == 0 or route_leg_index >= route.num_legs:
        return float(base_speed_mps)
    leg_mult = _resolve_leg_multiplier(route, route_leg_index, traversability)
    return float(base_speed_mps) / max(1.0, leg_mult)


def build_unit_travel_state(
    agent: AgentRuntimeState,
    *,
    current_step: int = 0,
    elapsed_minutes: float = 0.0,
    step_minutes: float = 10.0,
    traversability: TraversabilityGrid | None = None,
    actual_arrival_step: int | None = None,
    actual_arrival_minutes: float | None = None,
) -> UnitTravelState:
    """Build explicit UnitTravelState from an existing AgentRuntimeState."""
    route = agent.planned_route
    dest: tuple[int, int] | None = (
        agent.assigned_target.engagement_cell
        if agent.assigned_target is not None
        else (route.goal_cell if route is not None else None)
    )
    rem_dist = compute_distance_remaining_m(route, agent.route_leg_index, agent.leg_progress_m)
    weighted_rem = compute_weighted_remaining_m(
        route, agent.route_leg_index, agent.leg_progress_m, traversability
    )
    eff_speed = compute_effective_speed_mps(
        agent.travel_speed_m_s, route, agent.route_leg_index, traversability
    )
    rem_min = weighted_rem / (float(agent.travel_speed_m_s) * 60.0) if weighted_rem > 0.0 else 0.0
    if route is not None and (agent.route_leg_index >= route.num_legs or rem_dist <= _DIST_EPS):
        m_state = MovementPhaseState.ARRIVED
        eta_step: int | None = actual_arrival_step if actual_arrival_step is not None else int(current_step)
        eta_min: float | None = (
            actual_arrival_minutes if actual_arrival_minutes is not None else float(elapsed_minutes)
        )
    elif route is not None:
        m_state = MovementPhaseState.TRAVELLING
        eta_min = float(elapsed_minutes) + rem_min
        eta_step = int(current_step + math.ceil(max(rem_min, _TIME_EPS) / float(step_minutes)))
    elif agent.status == UnitStatus.DISPATCHED:
        m_state = MovementPhaseState.MOBILISING
        eta_min = None
        eta_step = None
    else:
        m_state = MovementPhaseState.IDLE
        eta_min = None
        eta_step = None

    return UnitTravelState(
        unit_id=agent.unit_id,
        current_position=agent.position,
        destination=dest,
        planned_route=route,
        distance_remaining_m=rem_dist,
        effective_speed_mps=eff_speed,
        estimated_arrival_step=eta_step,
        actual_arrival_step=actual_arrival_step,
        movement_state=m_state,
        route_leg_index=int(agent.route_leg_index),
        leg_progress_m=float(agent.leg_progress_m),
        accumulated_distance_m=float(agent.accumulated_travel_distance_m),
        base_speed_mps=float(agent.travel_speed_m_s),
        estimated_arrival_minutes=eta_min,
        actual_arrival_minutes=actual_arrival_minutes,
    )


def create_travel_state(
    unit_id: str,
    start_position: tuple[int, int],
    destination: tuple[int, int],
    *,
    base_speed_mps: float,
    traversability: TraversabilityGrid,
    grid: GridSpec,
    current_step: int = 0,
    elapsed_minutes: float = 0.0,
    step_minutes: float = 10.0,
    dataset: FirelineDataset | None = None,
    allow_start_blocked: bool = True,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    cache: StaticDijkstraCache | None = None,
) -> UnitTravelState:
    """Construct an initial UnitTravelState routed via deterministic cached Dijkstra."""
    start = (int(start_position[0]), int(start_position[1]))
    goal = (int(destination[0]), int(destination[1]))
    dmap = get_cached_static_dijkstra_map(
        start,
        traversability,
        grid,
        agent_category=agent_category,
        require_road_access=require_road_access,
        allow_start_blocked=allow_start_blocked,
        cache=cache,
    )
    route = dmap.reconstruct_route(goal, traversability, grid, float(base_speed_mps))
    if route is None:
        return UnitTravelState(
            unit_id=unit_id,
            current_position=start,
            destination=goal,
            planned_route=None,
            distance_remaining_m=0.0,
            effective_speed_mps=float(base_speed_mps),
            estimated_arrival_step=None,
            actual_arrival_step=None,
            movement_state=MovementPhaseState.BLOCKED,
            base_speed_mps=float(base_speed_mps),
            blocked_reason="NO_FEASIBLE_ROUTE",
        )
    validate_route_against_traversability(
        route, traversability, dataset=dataset, allow_start_blocked=allow_start_blocked
    )
    if route.num_legs == 0:
        return UnitTravelState(
            unit_id=unit_id,
            current_position=start,
            destination=goal,
            planned_route=route,
            distance_remaining_m=0.0,
            effective_speed_mps=float(base_speed_mps),
            estimated_arrival_step=int(current_step),
            actual_arrival_step=int(current_step),
            movement_state=MovementPhaseState.ARRIVED,
            base_speed_mps=float(base_speed_mps),
            estimated_arrival_minutes=float(elapsed_minutes),
            actual_arrival_minutes=float(elapsed_minutes),
        )
    eff_speed = compute_effective_speed_mps(base_speed_mps, route, 0, traversability)
    eta_rel = route.estimated_travel_minutes
    eta_step = int(current_step + math.ceil(max(eta_rel, _TIME_EPS) / float(step_minutes)))
    return UnitTravelState(
        unit_id=unit_id,
        current_position=start,
        destination=goal,
        planned_route=route,
        distance_remaining_m=route.total_distance_m,
        effective_speed_mps=eff_speed,
        estimated_arrival_step=eta_step,
        actual_arrival_step=None,
        movement_state=MovementPhaseState.TRAVELLING,
        route_leg_index=0,
        leg_progress_m=0.0,
        accumulated_distance_m=0.0,
        base_speed_mps=float(base_speed_mps),
        estimated_arrival_minutes=float(elapsed_minutes) + eta_rel,
    )


def reroute_travel_state(
    travel_state: UnitTravelState,
    new_destination: tuple[int, int],
    *,
    traversability: TraversabilityGrid,
    grid: GridSpec,
    current_step: int,
    elapsed_minutes: float,
    step_minutes: float = 10.0,
    dataset: FirelineDataset | None = None,
    allow_start_blocked: bool = True,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    cache: StaticDijkstraCache | None = None,
) -> UnitTravelState:
    """Mid-route rerouting preserving accumulated_distance_m and preventing teleportation."""
    cur_pos = travel_state.current_position
    goal = (int(new_destination[0]), int(new_destination[1]))
    dmap = get_cached_static_dijkstra_map(
        cur_pos,
        traversability,
        grid,
        agent_category=agent_category,
        require_road_access=require_road_access,
        allow_start_blocked=allow_start_blocked,
        cache=cache,
    )
    new_route = dmap.reconstruct_route(goal, traversability, grid, travel_state.base_speed_mps)
    if new_route is None:
        return replace(
            travel_state,
            destination=goal,
            planned_route=None,
            route_leg_index=0,
            leg_progress_m=0.0,
            distance_remaining_m=0.0,
            estimated_arrival_step=None,
            estimated_arrival_minutes=None,
            movement_state=MovementPhaseState.BLOCKED,
            reroute_count=travel_state.reroute_count + 1,
            blocked_reason="NO_FEASIBLE_ROUTE",
            conflict_cell=None,
        )

    validate_route_against_traversability(
        new_route, traversability, dataset=dataset, allow_start_blocked=allow_start_blocked
    )

    if new_route.num_legs == 0:
        return replace(
            travel_state,
            destination=goal,
            planned_route=new_route,
            route_leg_index=0,
            leg_progress_m=0.0,
            distance_remaining_m=0.0,
            effective_speed_mps=travel_state.base_speed_mps,
            estimated_arrival_step=int(current_step),
            actual_arrival_step=int(current_step),
            estimated_arrival_minutes=float(elapsed_minutes),
            actual_arrival_minutes=float(elapsed_minutes),
            movement_state=MovementPhaseState.ARRIVED,
            reroute_count=travel_state.reroute_count + 1,
            blocked_reason=None,
            conflict_cell=None,
        )

    # Preserve sub-leg forward progress ONLY if the new route takes the exact same immediate next cell;
    # otherwise start cleanly from cur_pos (never teleporting progress onto a different heading)
    # while ALWAYS preserving accumulated_distance_m.
    kept_leg_prog = 0.0
    old_route = travel_state.planned_route
    if (
        old_route is not None
        and travel_state.route_leg_index < old_route.num_legs
        and travel_state.leg_progress_m > 0.0
    ):
        old_next = old_route.waypoints[travel_state.route_leg_index + 1]
        new_next = new_route.waypoints[1]
        if old_next == new_next:
            kept_leg_prog = min(
                float(travel_state.leg_progress_m), float(new_route.leg_distances_m[0])
            )

    rem_dist = compute_distance_remaining_m(new_route, 0, kept_leg_prog)
    weighted_rem = compute_weighted_remaining_m(new_route, 0, kept_leg_prog, traversability)
    eff_speed = compute_effective_speed_mps(travel_state.base_speed_mps, new_route, 0, traversability)
    rem_min = weighted_rem / (travel_state.base_speed_mps * 60.0)
    eta_step = int(current_step + math.ceil(max(rem_min, _TIME_EPS) / float(step_minutes)))
    return replace(
        travel_state,
        destination=goal,
        planned_route=new_route,
        route_leg_index=0,
        leg_progress_m=kept_leg_prog,
        distance_remaining_m=rem_dist,
        effective_speed_mps=eff_speed,
        estimated_arrival_step=eta_step,
        actual_arrival_step=None,
        estimated_arrival_minutes=float(elapsed_minutes) + rem_min,
        actual_arrival_minutes=None,
        movement_state=MovementPhaseState.TRAVELLING,
        reroute_count=travel_state.reroute_count + 1,
        blocked_reason=None,
        conflict_cell=None,
    )


def advance_travel_state(
    travel_state: UnitTravelState,
    *,
    dt_seconds: float,
    current_step: int,
    elapsed_start_minutes: float,
    traversability: TraversabilityGrid,
    occupied_cells: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    allow_same_cell_occupancy: bool = False,
    step_minutes: float = 10.0,
    dataset: FirelineDataset | None = None,
    use_traversability_multipliers: bool = True,
) -> tuple[UnitTravelState, float]:
    """Advance UnitTravelState for ``dt_seconds`` enforcing ``effective_speed_mps * dt_seconds``."""
    if not math.isfinite(dt_seconds) or dt_seconds < 0.0:
        raise ValueError(f"dt_seconds must be finite >= 0, got {dt_seconds}")
    route = travel_state.planned_route
    if route is None:
        raise ValueError(f"Unit {travel_state.unit_id!r} has no planned_route to advance.")
    validate_route_continuity(route)

    if route.num_legs == 0 or travel_state.route_leg_index >= route.num_legs:
        goal = route.goal_cell
        if travel_state.current_position != goal:
            raise ValueError(
                f"Unit {travel_state.unit_id!r} position {travel_state.current_position} "
                f"inconsistent with goal {goal}."
            )
        arrived_state = replace(
            travel_state,
            distance_remaining_m=0.0,
            movement_state=MovementPhaseState.ARRIVED,
            actual_arrival_step=(
                travel_state.actual_arrival_step
                if travel_state.actual_arrival_step is not None
                else int(current_step)
            ),
            actual_arrival_minutes=(
                travel_state.actual_arrival_minutes
                if travel_state.actual_arrival_minutes is not None
                else float(elapsed_start_minutes)
            ),
        )
        return arrived_state, 0.0

    cur_row, cur_col = travel_state.current_position
    if (cur_row, cur_col) != route.waypoints[travel_state.route_leg_index]:
        raise ValueError(
            f"Unit {travel_state.unit_id!r} position {(cur_row, cur_col)} does not match "
            f"waypoint[{travel_state.route_leg_index}]={route.waypoints[travel_state.route_leg_index]}."
        )

    lc_arr = (
        dataset.landcover_code.data
        if (dataset is not None and dataset.landcover_code is not None)
        else None
    )
    rem_sec = float(dt_seconds)
    leg_idx = int(travel_state.route_leg_index)
    leg_prog = float(travel_state.leg_progress_m)
    total_moved = 0.0
    blocked_reason: str | None = None
    conflict_cell: tuple[int, int] | None = None
    arrived = False
    arrival_t: float | None = None

    while rem_sec > _TIME_EPS and leg_idx < route.num_legs:
        next_row, next_col = route.waypoints[leg_idx + 1]
        if lc_arr is not None and int(lc_arr[next_row, next_col]) == WATER_LANDCOVER_CODE:
            blocked_reason = "WATER_BARRIER_BLOCK"
            conflict_cell = (next_row, next_col)
            break
        if not bool(traversability.traversable_mask[next_row, next_col]):
            blocked_reason = (
                "WATER_BARRIER_BLOCK"
                if int(traversability.block_reason_code[next_row, next_col]) == BLOCK_WATER
                else "DYNAMIC_TERRAIN_OR_FIRE_BLOCK"
            )
            conflict_cell = (next_row, next_col)
            break
        if (
            abs(next_row - cur_row) == 1
            and abs(next_col - cur_col) == 1
            and not traversability.can_step_diagonal(cur_row, cur_col, next_row, next_col)
        ):
            blocked_reason = "DYNAMIC_CORNER_BLOCK"
            conflict_cell = (next_row, next_col)
            break
        if not allow_same_cell_occupancy and (next_row, next_col) in occupied_cells:
            blocked_reason = "OCCUPANCY_CONFLICT"
            conflict_cell = (next_row, next_col)
            break

        leg_dist = float(route.leg_distances_m[leg_idx])
        leg_mult = (
            _resolve_leg_multiplier(route, leg_idx, traversability)
            if use_traversability_multipliers
            else max(1.0, float(route.leg_cost_multipliers[leg_idx]))
        )
        eff_speed_mps = float(travel_state.base_speed_mps) / leg_mult
        max_step_dist = compute_maximum_step_distance_m(eff_speed_mps, rem_sec)
        rem_leg_dist = max(0.0, leg_dist - leg_prog)

        if rem_leg_dist <= max_step_dist + _DIST_EPS:
            t_used_sec = rem_leg_dist / eff_speed_mps
            cur_row, cur_col = next_row, next_col
            total_moved += rem_leg_dist
            rem_sec = max(0.0, rem_sec - t_used_sec)
            leg_idx += 1
            leg_prog = 0.0
            if leg_idx >= route.num_legs:
                arrived = True
                elapsed_used_min = (float(dt_seconds) - rem_sec) / 60.0
                arrival_t = float(elapsed_start_minutes) + elapsed_used_min
                break
        else:
            leg_prog = min(leg_dist, leg_prog + max_step_dist)
            total_moved += max_step_dist
            rem_sec = 0.0
            if leg_dist - leg_prog <= _DIST_EPS:
                cur_row, cur_col = next_row, next_col
                leg_idx += 1
                leg_prog = 0.0
                if leg_idx >= route.num_legs:
                    arrived = True
                    arrival_t = float(elapsed_start_minutes) + float(dt_seconds) / 60.0

    trav_for_eta = traversability if use_traversability_multipliers else None
    rem_dist = compute_distance_remaining_m(route, leg_idx, leg_prog)
    weighted_rem = compute_weighted_remaining_m(route, leg_idx, leg_prog, trav_for_eta)
    next_eff_speed = compute_effective_speed_mps(
        travel_state.base_speed_mps, route, leg_idx, trav_for_eta
    )

    if arrived:
        next_state = MovementPhaseState.ARRIVED
        act_step = int(current_step + 1)
        est_step = act_step
        est_min = arrival_t
    elif blocked_reason is not None:
        next_state = MovementPhaseState.BLOCKED
        act_step = None
        est_step = None
        est_min = None
    else:
        next_state = MovementPhaseState.TRAVELLING
        act_step = None
        rem_min = weighted_rem / (travel_state.base_speed_mps * 60.0)
        elapsed_end_min = float(elapsed_start_minutes) + float(dt_seconds) / 60.0
        est_min = elapsed_end_min + rem_min
        est_step = int(current_step + 1 + math.ceil(max(rem_min, _TIME_EPS) / float(step_minutes)))

    updated = replace(
        travel_state,
        current_position=(cur_row, cur_col),
        route_leg_index=leg_idx,
        leg_progress_m=leg_prog,
        distance_remaining_m=rem_dist,
        accumulated_distance_m=travel_state.accumulated_distance_m + total_moved,
        effective_speed_mps=next_eff_speed,
        estimated_arrival_step=est_step,
        actual_arrival_step=act_step,
        estimated_arrival_minutes=est_min,
        actual_arrival_minutes=arrival_t,
        movement_state=next_state,
        blocked_reason=blocked_reason,
        conflict_cell=conflict_cell,
    )
    return updated, total_moved


def advance_agent_movement(
    agent: AgentRuntimeState,
    *,
    dt_minutes: float,
    elapsed_start_minutes: float,
    traversability: TraversabilityGrid,
    occupied_cells: set[tuple[int, int]],
    allow_same_cell_occupancy: bool = False,
    use_traversability_multipliers: bool = False,
) -> MovementStepOutcome:
    """Advance agent along its PlannedRoute respecting speed, elapsed time, and barriers."""
    if dt_minutes < 0.0:
        raise ValueError(f"dt_minutes must be >= 0, got {dt_minutes}")
    route = agent.planned_route
    if route is None:
        raise ValueError(f"Unit {agent.unit_id!r} has no planned_route to advance.")
    validate_route_continuity(route)

    # Zero-leg route (already at goal cell).
    if route.num_legs == 0 or agent.route_leg_index >= route.num_legs:
        goal = route.goal_cell
        if agent.position != goal:
            raise ValueError(
                f"Unit {agent.unit_id!r} route_leg_index={agent.route_leg_index} inconsistent "
                f"with position {agent.position} vs goal {goal}."
            )
        return MovementStepOutcome(
            agent=agent,
            distance_moved_m=0.0,
            cells_entered=(),
            arrived=True,
            arrival_time_minutes=float(elapsed_start_minutes),
            post_arrival_minutes=float(dt_minutes),
        )

    cur_row, cur_col = agent.row, agent.col
    if (cur_row, cur_col) != route.waypoints[agent.route_leg_index]:
        raise ValueError(
            f"Unit {agent.unit_id!r} position {(cur_row, cur_col)} does not match "
            f"route waypoint[{agent.route_leg_index}]={route.waypoints[agent.route_leg_index]}."
        )

    rem_min = float(dt_minutes)
    leg_idx = agent.route_leg_index
    leg_prog = agent.leg_progress_m
    total_moved = 0.0
    entered: list[tuple[int, int]] = []
    blocked_reason: str | None = None
    conflict_cell: tuple[int, int] | None = None
    arrived = False
    arrival_t: float | None = None

    base_speed_m_per_min = float(agent.travel_speed_m_s) * 60.0

    while rem_min > _TIME_EPS and leg_idx < route.num_legs:
        next_row, next_col = route.waypoints[leg_idx + 1]
        # Verify dynamic traversability, corner-cutting rule, and occupancy before entering next cell.
        if not bool(traversability.traversable_mask[next_row, next_col]):
            blocked_reason = "DYNAMIC_TERRAIN_OR_FIRE_BLOCK"
            conflict_cell = (next_row, next_col)
            break
        if (
            abs(next_row - cur_row) == 1
            and abs(next_col - cur_col) == 1
            and not traversability.can_step_diagonal(cur_row, cur_col, next_row, next_col)
        ):
            blocked_reason = "DYNAMIC_CORNER_BLOCK"
            conflict_cell = (next_row, next_col)
            break
        if not allow_same_cell_occupancy and (next_row, next_col) in occupied_cells:
            blocked_reason = "OCCUPANCY_CONFLICT"
            conflict_cell = (next_row, next_col)
            break

        leg_dist = route.leg_distances_m[leg_idx]
        leg_mult = (
            _resolve_leg_multiplier(route, leg_idx, traversability)
            if use_traversability_multipliers
            else route.leg_cost_multipliers[leg_idx]
        )
        eff_speed = base_speed_m_per_min / leg_mult
        rem_leg_dist = max(0.0, leg_dist - leg_prog)
        t_needed = rem_leg_dist / eff_speed

        if t_needed <= rem_min + _TIME_EPS:
            cur_row, cur_col = next_row, next_col
            entered.append((cur_row, cur_col))
            total_moved += rem_leg_dist
            rem_min = max(0.0, rem_min - t_needed)
            leg_idx += 1
            leg_prog = 0.0
            if leg_idx >= route.num_legs:
                arrived = True
                arrival_t = float(elapsed_start_minutes) + (float(dt_minutes) - rem_min)
                break
        else:
            step_dist = eff_speed * rem_min
            leg_prog = min(leg_dist, leg_prog + step_dist)
            total_moved += step_dist
            rem_min = 0.0
            if leg_dist - leg_prog <= _DIST_EPS:
                # Numerical snap strictly when distance remaining is sub-nanometre.
                cur_row, cur_col = next_row, next_col
                entered.append((cur_row, cur_col))
                leg_idx += 1
                leg_prog = 0.0
                if leg_idx >= route.num_legs:
                    arrived = True
                    arrival_t = float(elapsed_start_minutes) + float(dt_minutes)

    updated = replace(
        agent,
        row=cur_row,
        col=cur_col,
        route_leg_index=leg_idx,
        leg_progress_m=leg_prog,
        accumulated_travel_distance_m=agent.accumulated_travel_distance_m + total_moved,
    )
    return MovementStepOutcome(
        agent=updated,
        distance_moved_m=total_moved,
        cells_entered=tuple(entered),
        arrived=arrived,
        arrival_time_minutes=arrival_t,
        post_arrival_minutes=rem_min if arrived else 0.0,
        blocked_reason=blocked_reason,
        conflict_cell=conflict_cell,
    )

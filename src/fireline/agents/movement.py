"""Speed-limited, continuous-progress grid movement without teleportation."""
from __future__ import annotations

from dataclasses import dataclass, replace

from fireline.agents.contracts import AgentRuntimeState, PlannedRoute
from fireline.agents.traversability import TraversabilityGrid

_TIME_EPS = 1e-12
_DIST_EPS = 1e-9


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


def advance_agent_movement(
    agent: AgentRuntimeState,
    *,
    dt_minutes: float,
    elapsed_start_minutes: float,
    traversability: TraversabilityGrid,
    occupied_cells: set[tuple[int, int]],
    allow_same_cell_occupancy: bool = False,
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
        leg_mult = route.leg_cost_multipliers[leg_idx]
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

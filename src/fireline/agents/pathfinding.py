"""Deterministic 8-neighbour grid pathfinding (A* and single-source Dijkstra).

Numerical optimality & tie-breaking semantics:
    1. Canonical summation: every candidate path cost ``g`` is computed as
       ``math.fsum(sorted(leg_costs))`` (Shewchuk full-precision IEEE-754 binary64
       sum over sorted leg costs), eliminating summation-order rounding drift across
       permutations of the same leg multiset.
    2. Strict two-tier comparison:
         - Primary ordering: exact unrounded binary64 ``g_cand < g_prev``.
           Tie-breaking NEVER overrides a distinguishable lower binary64 route cost
           (unlike rounded quantization such as ``round(g, 6)``).
         - Secondary deterministic tie-breaking (applied strictly when
           ``g_cand == g_prev``): ``(len(path_cand), path_cand) < (len(path_prev), path_prev)``.
    3. Precision limit: optimality holds up to IEEE-754 binary64 representation
       accuracy (~53 bits significand, relative epsilon ~2.22e-16). Cost differences
       smaller than ~1 ULP of the total path cost cannot be distinguished in binary64.
       A tiny frontier tie-drain band is used after first reaching a goal so heuristic
       addition rounding never terminates search before all equal-cost optimal routes
       are evaluated.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

from fireline.agents.contracts import PlannedRoute
from fireline.agents.traversability import TraversabilityGrid
from fireline.contracts.grid import GridSpec

# Fixed deterministic direction order: N, NE, E, SE, S, SW, W, NW
_DIRECTIONS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)
_DIRECTIONS_8_SET: frozenset[tuple[int, int]] = frozenset(_DIRECTIONS_8)

# Small frontier drain margin to account for binary64 addition ULP differences in f = g + h
# or prefix sum vs fsum(sorted(legs)) when draining equal-cost optimal routes.
_TIE_DRAIN_REL_BAND: float = 1e-11
_TIE_DRAIN_ABS_BAND: float = 1e-12


def _validate_directions(
    neighbor_directions: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    if len(neighbor_directions) != 8 or frozenset(neighbor_directions) != _DIRECTIONS_8_SET:
        raise ValueError(
            "neighbor_directions must be an exact permutation of the 8 Moore directions."
        )
    return neighbor_directions


def _canonical_cost(leg_costs: tuple[float, ...]) -> float:
    """Return permutation-invariant full-precision float64 sum of positive leg costs."""
    if not leg_costs:
        return 0.0
    return math.fsum(sorted(leg_costs))


def _is_better_route(
    g_cand: float,
    path_cand: tuple[tuple[int, int], ...],
    g_prev: float,
    path_prev: tuple[tuple[int, int], ...],
) -> bool:
    """Strict two-tier comparator: exact float64 cost first, deterministic tie-break second."""
    if g_cand != g_prev:
        return g_cand < g_prev
    return (len(path_cand), path_cand) < (len(path_prev), path_prev)


def _drain_limit(goal_cost: float) -> float:
    return goal_cost + max(_TIE_DRAIN_ABS_BAND, _TIE_DRAIN_REL_BAND * abs(goal_cost))


def _cell_steps(grid: GridSpec) -> tuple[float, float, float]:
    dx = abs(float(grid.transform[0]))
    dy = abs(float(grid.transform[4]))
    diag = math.hypot(dx, dy)
    return dx, dy, diag


def _octile_heuristic_m(
    r: int,
    c: int,
    gr: int,
    gc: int,
    dx: float,
    dy: float,
    diag: float,
) -> float:
    dr = abs(gr - r)
    dc = abs(gc - c)
    k = min(dr, dc)
    return k * diag + (dr - k) * dy + (dc - k) * dx


def _reconstruct_route(
    waypoints: tuple[tuple[int, int], ...],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    travel_speed_m_s: float,
) -> PlannedRoute:
    dx, dy, diag = _cell_steps(grid)
    speed_m_per_min = float(travel_speed_m_s) * 60.0
    mult_grid = traversability.cell_cost_multiplier

    leg_dists: list[float] = []
    leg_mults: list[float] = []
    leg_weighted: list[float] = []
    leg_times: list[float] = []

    for i in range(len(waypoints) - 1):
        r0, c0 = waypoints[i]
        r1, c1 = waypoints[i + 1]
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        if dr == 1 and dc == 1:
            d_m = diag
        elif dr == 1 and dc == 0:
            d_m = dy
        else:
            d_m = dx
        m_leg = 0.5 * (float(mult_grid[r0, c0]) + float(mult_grid[r1, c1]))
        if not math.isfinite(m_leg) or m_leg < 1.0:
            m_leg = 1.0
        w_m = d_m * m_leg
        t_min = w_m / speed_m_per_min
        leg_dists.append(d_m)
        leg_mults.append(m_leg)
        leg_weighted.append(w_m)
        leg_times.append(t_min)

    return PlannedRoute(
        waypoints=waypoints,
        leg_distances_m=tuple(leg_dists),
        leg_cost_multipliers=tuple(leg_mults),
        leg_travel_times_min=tuple(leg_times),
        total_distance_m=math.fsum(sorted(leg_dists)) if leg_dists else 0.0,
        total_weighted_cost_m=math.fsum(sorted(leg_weighted)) if leg_weighted else 0.0,
        estimated_travel_minutes=math.fsum(sorted(leg_times)) if leg_times else 0.0,
    )


def find_shortest_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    travel_speed_m_s: float,
    allow_start_blocked: bool = True,
    neighbor_directions: tuple[tuple[int, int], ...] = _DIRECTIONS_8,
) -> PlannedRoute | None:
    """Find deterministic shortest feasible 8-neighbour route via A* with exact cost ordering."""
    if not math.isfinite(travel_speed_m_s) or travel_speed_m_s <= 0.0:
        raise ValueError(f"travel_speed_m_s must be finite and > 0, got {travel_speed_m_s}")
    dirs = _validate_directions(neighbor_directions)
    sr, sc = int(start[0]), int(start[1])
    gr, gc = int(goal[0]), int(goal[1])
    if not (grid.in_bounds(sr, sc) and grid.in_bounds(gr, gc)):
        return None
    if not traversability.is_traversable(gr, gc):
        return None
    if not allow_start_blocked and not traversability.is_traversable(sr, sc):
        return None
    if (sr, sc) == (gr, gc):
        return _reconstruct_route(((sr, sc),), traversability, grid, travel_speed_m_s)

    dx, dy, diag = _cell_steps(grid)
    trav_mask = traversability.traversable_mask
    mult_grid = traversability.cell_cost_multiplier

    start_h = _octile_heuristic_m(sr, sc, gr, gc, dx, dy, diag)
    start_path: tuple[tuple[int, int], ...] = ((sr, sc),)
    # Heap key: (f_exact, path_len, path_tuple, g_exact, leg_costs)
    heap: list[tuple[float, int, tuple[tuple[int, int], ...], float, tuple[float, ...]]] = [
        (start_h, 1, start_path, 0.0, ())
    ]
    best_route: dict[
        tuple[int, int], tuple[float, tuple[tuple[int, int], ...], tuple[float, ...]]
    ] = {(sr, sc): (0.0, start_path, ())}

    while heap:
        f_exact, path_len, path, g_exact, legs = heap[0]
        if (gr, gc) in best_route and f_exact > _drain_limit(best_route[(gr, gc)][0]):
            break
        heapq.heappop(heap)
        cur = path[-1]
        best_entry = best_route.get(cur)
        if best_entry is None or best_entry[0] != g_exact or best_entry[1] != path:
            continue
        if cur == (gr, gc):
            continue

        r, c = cur
        m_cur = float(mult_grid[r, c]) if math.isfinite(float(mult_grid[r, c])) else 1.0
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not grid.in_bounds(nr, nc):
                continue
            if not bool(trav_mask[nr, nc]):
                continue
            if dr != 0 and dc != 0 and not traversability.can_step_diagonal(r, c, nr, nc):
                continue

            step_d = diag if (dr != 0 and dc != 0) else (dy if dr != 0 else dx)
            m_nxt = float(mult_grid[nr, nc])
            leg_cost = step_d * (0.5 * (m_cur + m_nxt))
            n_legs = legs + (leg_cost,)
            g_exact_new = _canonical_cost(n_legs)
            n_path = path + ((nr, nc),)
            prev_best = best_route.get((nr, nc))
            if prev_best is None or _is_better_route(g_exact_new, n_path, prev_best[0], prev_best[1]):
                best_route[(nr, nc)] = (g_exact_new, n_path, n_legs)
                h_new = _octile_heuristic_m(nr, nc, gr, gc, dx, dy, diag)
                heapq.heappush(
                    heap, (g_exact_new + h_new, path_len + 1, n_path, g_exact_new, n_legs)
                )

    goal_entry = best_route.get((gr, gc))
    if goal_entry is None:
        return None
    return _reconstruct_route(goal_entry[1], traversability, grid, travel_speed_m_s)


def compute_single_source_routes(
    start: tuple[int, int],
    goals: Iterable[tuple[int, int]],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    travel_speed_m_s: float,
    allow_start_blocked: bool = True,
    neighbor_directions: tuple[tuple[int, int], ...] = _DIRECTIONS_8,
) -> dict[tuple[int, int], PlannedRoute]:
    """Compute exact deterministic shortest paths from start to goals (Dijkstra)."""
    if not math.isfinite(travel_speed_m_s) or travel_speed_m_s <= 0.0:
        raise ValueError(f"travel_speed_m_s must be finite and > 0, got {travel_speed_m_s}")
    dirs = _validate_directions(neighbor_directions)
    sr, sc = int(start[0]), int(start[1])
    if not grid.in_bounds(sr, sc):
        return {}
    if not allow_start_blocked and not traversability.is_traversable(sr, sc):
        return {}

    target_goals = {
        (int(r), int(c))
        for r, c in goals
        if grid.in_bounds(int(r), int(c)) and traversability.is_traversable(int(r), int(c))
    }
    if not target_goals:
        return {}
    remaining_goals = set(target_goals)

    dx, dy, diag = _cell_steps(grid)
    trav_mask = traversability.traversable_mask
    mult_grid = traversability.cell_cost_multiplier

    start_path: tuple[tuple[int, int], ...] = ((sr, sc),)
    # Heap key: (g_exact, path_len, path_tuple, leg_costs)
    heap: list[tuple[float, int, tuple[tuple[int, int], ...], tuple[float, ...]]] = [
        (0.0, 1, start_path, ())
    ]
    best_route: dict[
        tuple[int, int], tuple[float, tuple[tuple[int, int], ...], tuple[float, ...]]
    ] = {(sr, sc): (0.0, start_path, ())}
    max_goal_g = 0.0

    while heap:
        g_exact, path_len, path, legs = heap[0]
        if not remaining_goals and g_exact > _drain_limit(max_goal_g):
            break
        heapq.heappop(heap)
        cur = path[-1]
        best_entry = best_route.get(cur)
        if best_entry is None or best_entry[0] != g_exact or best_entry[1] != path:
            continue
        if cur in remaining_goals:
            remaining_goals.remove(cur)
            if g_exact > max_goal_g:
                max_goal_g = g_exact

        r, c = cur
        m_cur = float(mult_grid[r, c]) if math.isfinite(float(mult_grid[r, c])) else 1.0
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not grid.in_bounds(nr, nc):
                continue
            if not bool(trav_mask[nr, nc]):
                continue
            if dr != 0 and dc != 0 and not traversability.can_step_diagonal(r, c, nr, nc):
                continue

            step_d = diag if (dr != 0 and dc != 0) else (dy if dr != 0 else dx)
            m_nxt = float(mult_grid[nr, nc])
            leg_cost = step_d * (0.5 * (m_cur + m_nxt))
            n_legs = legs + (leg_cost,)
            g_exact_new = _canonical_cost(n_legs)
            n_path = path + ((nr, nc),)
            prev_best = best_route.get((nr, nc))
            if prev_best is None or _is_better_route(g_exact_new, n_path, prev_best[0], prev_best[1]):
                best_route[(nr, nc)] = (g_exact_new, n_path, n_legs)
                heapq.heappush(heap, (g_exact_new, path_len + 1, n_path, n_legs))

    return {
        goal: _reconstruct_route(best_route[goal][1], traversability, grid, travel_speed_m_s)
        for goal in sorted(target_goals)
        if goal in best_route
    }

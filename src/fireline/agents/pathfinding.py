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


_UNIFORM_COST_CACHE_BY_STEP: dict[tuple[float, float, float], dict[tuple[int, int, int], float]] = {}


def _get_uniform_cost_cache(dx: float, dy: float, diag: float) -> dict[tuple[int, int, int], float]:
    key = (dx, dy, diag)
    cache = _UNIFORM_COST_CACHE_BY_STEP.get(key)
    if cache is None:
        if len(_UNIFORM_COST_CACHE_BY_STEP) >= 16:
            _UNIFORM_COST_CACHE_BY_STEP.clear()
        cache = {(0, 0, 0): 0.0}
        _UNIFORM_COST_CACHE_BY_STEP[key] = cache
    return cache


def _reconstruct_route(
    waypoints: tuple[tuple[int, int], ...],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    travel_speed_m_s: float,
    *,
    is_uniform_unit: bool = False,
) -> PlannedRoute:
    dx, dy, diag = _cell_steps(grid)
    speed_m_per_min = float(travel_speed_m_s) * 60.0
    n_legs = len(waypoints) - 1

    if is_uniform_unit:
        leg_dists = [0.0] * n_legs
        leg_mults = [1.0] * n_legs
        leg_times = [0.0] * n_legs
        t_dx = dx / speed_m_per_min
        t_dy = dy / speed_m_per_min
        t_diag = diag / speed_m_per_min
        nx = ny = nd = 0
        for i in range(n_legs):
            r0, c0 = waypoints[i]
            r1, c1 = waypoints[i + 1]
            dr = r1 - r0 if r1 >= r0 else r0 - r1
            dc = c1 - c0 if c1 >= c0 else c0 - c1
            if dr == 1 and dc == 1:
                leg_dists[i] = diag
                leg_times[i] = t_diag
                nd += 1
            elif dr == 1:
                leg_dists[i] = dy
                leg_times[i] = t_dy
                ny += 1
            else:
                leg_dists[i] = dx
                leg_times[i] = t_dx
                nx += 1
        if n_legs == 0:
            tot_d = 0.0
            tot_t = 0.0
        else:
            ccache = _get_uniform_cost_cache(dx, dy, diag)
            ckey = (nx, ny, nd)
            tot_d = ccache.get(ckey)
            if tot_d is None:
                legs_u: list[float] = []
                if nx:
                    legs_u.extend((dx,) * nx)
                if ny:
                    legs_u.extend((dy,) * ny)
                if nd:
                    legs_u.extend((diag,) * nd)
                legs_u.sort()
                tot_d = math.fsum(legs_u)
                ccache[ckey] = tot_d
            tot_t = math.fsum(sorted(leg_times))
        return PlannedRoute(
            waypoints=waypoints,
            leg_distances_m=tuple(leg_dists),
            leg_cost_multipliers=tuple(leg_mults),
            leg_travel_times_min=tuple(leg_times),
            total_distance_m=tot_d,
            total_weighted_cost_m=tot_d,
            estimated_travel_minutes=tot_t,
        )

    mult_grid = traversability.cell_cost_multiplier
    leg_dists = []
    leg_mults = []
    leg_weighted: list[float] = []
    leg_times = []

    for i in range(n_legs):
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


def _is_sid_path_better(
    parent_sid: int,
    new_len: int,
    nr: int,
    nc: int,
    prev_sid: int,
    prev_len: int,
    node_r: list[int],
    node_c: list[int],
    node_parent: list[int],
) -> bool:
    """Compare candidate path ending at (nr, nc) via parent_sid against prev_sid lazily."""
    if new_len != prev_len:
        return new_len < prev_len
    diff_a = (nr, nc)
    diff_b = (node_r[prev_sid], node_c[prev_sid])
    sa = parent_sid
    sb = node_parent[prev_sid]
    while sa != sb:
        diff_a = (node_r[sa], node_c[sa])
        diff_b = (node_r[sb], node_c[sb])
        sa = node_parent[sa]
        sb = node_parent[sb]
    return diff_a < diff_b


def _extract_waypoints(
    sid: int,
    node_r: list[int],
    node_c: list[int],
    node_parent: list[int],
) -> tuple[tuple[int, int], ...]:
    pts: list[tuple[int, int]] = []
    cur = sid
    while cur >= 0:
        pts.append((node_r[cur], node_c[cur]))
        cur = node_parent[cur]
    pts.reverse()
    return tuple(pts)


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
    rows, cols = grid.rows, grid.cols
    if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
        return None
    trav_mask = traversability.traversable_mask
    if not bool(trav_mask[gr, gc]):
        return None
    if not allow_start_blocked and not bool(trav_mask[sr, sc]):
        return None
    if (sr, sc) == (gr, gc):
        return _reconstruct_route(((sr, sc),), traversability, grid, travel_speed_m_s)

    dx, dy, diag = _cell_steps(grid)
    mult_grid = traversability.cell_cost_multiplier
    trav_rows = trav_mask.tolist()
    mult_rows = mult_grid.tolist()
    require_both = traversability.corner_cutting_rule.value == "require_both_orthogonal_clear"

    start_mult = mult_rows[sr][sc]
    is_uniform = (
        not bool((trav_mask & (mult_grid != 1.0)).any())
        and (start_mult == 1.0 or not math.isfinite(start_mult))
    )

    step_specs: list[tuple[int, int, bool, float, int, int, int]] = []
    for dr, dc in dirs:
        is_diag = dr != 0 and dc != 0
        if is_diag:
            step_specs.append((dr, dc, True, diag, 0, 0, 1))
        elif dr != 0:
            step_specs.append((dr, dc, False, dy, 0, 1, 0))
        else:
            step_specs.append((dr, dc, False, dx, 1, 0, 0))

    start_h = _octile_heuristic_m(sr, sc, gr, gc, dx, dy, diag)
    node_r: list[int] = [sr]
    node_c: list[int] = [sc]
    node_parent: list[int] = [-1]

    heappush = heapq.heappush
    heappop = heapq.heappop

    if is_uniform:
        fsum = math.fsum
        cost_cache: dict[tuple[int, int, int], float] = {(0, 0, 0): 0.0}
        # Heap key: (f_exact, path_len, sid, r, c, g_exact, nx, ny, nd)
        heap_u: list[tuple[float, int, int, int, int, float, int, int, int]] = [
            (start_h, 1, 0, sr, sc, 0.0, 0, 0, 0)
        ]
        best_u: dict[tuple[int, int], tuple[float, int, int]] = {(sr, sc): (0.0, 1, 0)}

        while heap_u:
            f_exact, path_len, sid, r, c, g_exact, nx, ny, nd = heap_u[0]
            g_entry = best_u.get((gr, gc))
            if g_entry is not None and f_exact > _drain_limit(g_entry[0]):
                break
            heappop(heap_u)
            best_entry = best_u.get((r, c))
            if best_entry is None or best_entry[2] != sid:
                continue
            if r == gr and c == gc:
                continue

            n_len = path_len + 1
            for dr, dc, is_diag, _step_d, ix, iy, idg in step_specs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                    continue
                if is_diag:
                    if require_both:
                        if not (trav_rows[nr][c] and trav_rows[r][nc]):
                            continue
                    elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                        continue

                nnx, nny, nnd = nx + ix, ny + iy, nd + idg
                ckey = (nnx, nny, nnd)
                g_exact_new = cost_cache.get(ckey)
                if g_exact_new is None:
                    legs_u: list[float] = []
                    if nnx:
                        legs_u.extend((dx,) * nnx)
                    if nny:
                        legs_u.extend((dy,) * nny)
                    if nnd:
                        legs_u.extend((diag,) * nnd)
                    legs_u.sort()
                    g_exact_new = fsum(legs_u)
                    cost_cache[ckey] = g_exact_new

                nxt = (nr, nc)
                prev_best = best_u.get(nxt)
                if prev_best is not None:
                    prev_g, prev_len, prev_sid = prev_best
                    if g_exact_new > prev_g:
                        continue
                    if g_exact_new == prev_g and not _is_sid_path_better(
                        sid, n_len, nr, nc, prev_sid, prev_len, node_r, node_c, node_parent
                    ):
                        continue

                new_sid = len(node_r)
                node_r.append(nr)
                node_c.append(nc)
                node_parent.append(sid)
                best_u[nxt] = (g_exact_new, n_len, new_sid)
                h_new = _octile_heuristic_m(nr, nc, gr, gc, dx, dy, diag)
                heappush(heap_u, (g_exact_new + h_new, n_len, new_sid, nr, nc, g_exact_new, nnx, nny, nnd))

        goal_u = best_u.get((gr, gc))
        if goal_u is None:
            return None
        return _reconstruct_route(
            _extract_waypoints(goal_u[2], node_r, node_c, node_parent),
            traversability,
            grid,
            travel_speed_m_s,
        )

    # General non-uniform multiplier A*
    heap: list[tuple[float, int, int, int, int, float, tuple[float, ...]]] = [
        (start_h, 1, 0, sr, sc, 0.0, ())
    ]
    best_route: dict[tuple[int, int], tuple[float, int, int]] = {(sr, sc): (0.0, 1, 0)}

    while heap:
        f_exact, path_len, sid, r, c, g_exact, legs = heap[0]
        g_entry = best_route.get((gr, gc))
        if g_entry is not None and f_exact > _drain_limit(g_entry[0]):
            break
        heappop(heap)
        best_entry = best_route.get((r, c))
        if best_entry is None or best_entry[2] != sid:
            continue
        if r == gr and c == gc:
            continue

        m_raw = mult_rows[r][c]
        m_cur = m_raw if math.isfinite(m_raw) else 1.0
        n_len = path_len + 1
        for dr, dc, is_diag, step_d, _ix, _iy, _idg in step_specs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                continue
            if is_diag:
                if require_both:
                    if not (trav_rows[nr][c] and trav_rows[r][nc]):
                        continue
                elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                    continue

            leg_cost = step_d * (0.5 * (m_cur + mult_rows[nr][nc]))
            n_legs = legs + (leg_cost,)
            g_exact_new = _canonical_cost(n_legs)
            nxt = (nr, nc)
            prev_best = best_route.get(nxt)
            if prev_best is not None:
                prev_g, prev_len, prev_sid = prev_best
                if g_exact_new > prev_g:
                    continue
                if g_exact_new == prev_g and not _is_sid_path_better(
                    sid, n_len, nr, nc, prev_sid, prev_len, node_r, node_c, node_parent
                ):
                    continue

            new_sid = len(node_r)
            node_r.append(nr)
            node_c.append(nc)
            node_parent.append(sid)
            best_route[nxt] = (g_exact_new, n_len, new_sid)
            h_new = _octile_heuristic_m(nr, nc, gr, gc, dx, dy, diag)
            heappush(heap, (g_exact_new + h_new, n_len, new_sid, nr, nc, g_exact_new, n_legs))

    goal_entry = best_route.get((gr, gc))
    if goal_entry is None:
        return None
    return _reconstruct_route(
        _extract_waypoints(goal_entry[2], node_r, node_c, node_parent),
        traversability,
        grid,
        travel_speed_m_s,
    )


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
    rows, cols = grid.rows, grid.cols
    if not (0 <= sr < rows and 0 <= sc < cols):
        return {}
    trav_mask = traversability.traversable_mask
    if not allow_start_blocked and not bool(trav_mask[sr, sc]):
        return {}

    target_goals = {
        (int(r), int(c))
        for r, c in goals
        if 0 <= int(r) < rows and 0 <= int(c) < cols and bool(trav_mask[int(r), int(c)])
    }
    if not target_goals:
        return {}
    remaining_goals = set(target_goals)

    dx, dy, diag = _cell_steps(grid)
    mult_grid = traversability.cell_cost_multiplier
    trav_rows = trav_mask.tolist()
    mult_rows = mult_grid.tolist()
    require_both = traversability.corner_cutting_rule.value == "require_both_orthogonal_clear"

    start_mult = mult_rows[sr][sc]
    is_uniform = (
        not bool((trav_mask & (mult_grid != 1.0)).any())
        and (start_mult == 1.0 or not math.isfinite(start_mult))
    )

    step_specs: list[tuple[int, int, bool, float, int, int, int]] = []
    for dr, dc in dirs:
        is_diag = dr != 0 and dc != 0
        if is_diag:
            step_specs.append((dr, dc, True, diag, 0, 0, 1))
        elif dr != 0:
            step_specs.append((dr, dc, False, dy, 0, 1, 0))
        else:
            step_specs.append((dr, dc, False, dx, 1, 0, 0))

    node_r: list[int] = [sr]
    node_c: list[int] = [sc]
    node_parent: list[int] = [-1]
    heappush = heapq.heappush
    heappop = heapq.heappop
    max_goal_g = 0.0

    if is_uniform:
        fsum = math.fsum
        cost_cache = _get_uniform_cost_cache(dx, dy, diag)
        n_cells = rows * cols
        best_g = [math.inf] * n_cells
        best_len = [0] * n_cells
        best_sid = [-1] * n_cells
        s_idx = sr * cols + sc
        best_g[s_idx] = 0.0
        best_len[s_idx] = 1
        best_sid[s_idx] = 0
        # Heap key: (g_exact, path_len, sid, r, c, nx, ny, nd)
        heap_u: list[tuple[float, int, int, int, int, int, int, int]] = [
            (0.0, 1, 0, sr, sc, 0, 0, 0)
        ]

        while heap_u:
            g_exact, path_len, sid, r, c, nx, ny, nd = heap_u[0]
            if not remaining_goals and g_exact > _drain_limit(max_goal_g):
                break
            heappop(heap_u)
            c_idx = r * cols + c
            if best_sid[c_idx] != sid:
                continue
            cur = (r, c)
            if cur in remaining_goals:
                remaining_goals.remove(cur)
                if g_exact > max_goal_g:
                    max_goal_g = g_exact

            n_len = path_len + 1
            for dr, dc, is_diag, _step_d, ix, iy, idg in step_specs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                    continue
                if is_diag:
                    if require_both:
                        if not (trav_rows[nr][c] and trav_rows[r][nc]):
                            continue
                    elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                        continue

                nnx, nny, nnd = nx + ix, ny + iy, nd + idg
                ckey = (nnx, nny, nnd)
                g_exact_new = cost_cache.get(ckey)
                if g_exact_new is None:
                    legs_u: list[float] = []
                    if nnx:
                        legs_u.extend((dx,) * nnx)
                    if nny:
                        legs_u.extend((dy,) * nny)
                    if nnd:
                        legs_u.extend((diag,) * nnd)
                    legs_u.sort()
                    g_exact_new = fsum(legs_u)
                    cost_cache[ckey] = g_exact_new

                n_idx = nr * cols + nc
                prev_g = best_g[n_idx]
                if g_exact_new > prev_g:
                    continue
                if g_exact_new == prev_g and not _is_sid_path_better(
                    sid, n_len, nr, nc, best_sid[n_idx], best_len[n_idx], node_r, node_c, node_parent
                ):
                    continue

                new_sid = len(node_r)
                node_r.append(nr)
                node_c.append(nc)
                node_parent.append(sid)
                best_g[n_idx] = g_exact_new
                best_len[n_idx] = n_len
                best_sid[n_idx] = new_sid
                heappush(heap_u, (g_exact_new, n_len, new_sid, nr, nc, nnx, nny, nnd))

        return {
            goal: _reconstruct_route(
                _extract_waypoints(best_sid[goal[0] * cols + goal[1]], node_r, node_c, node_parent),
                traversability,
                grid,
                travel_speed_m_s,
                is_uniform_unit=True,
            )
            for goal in sorted(target_goals)
            if best_sid[goal[0] * cols + goal[1]] >= 0
        }

    # General non-uniform multiplier Dijkstra
    heap: list[tuple[float, int, int, int, int, tuple[float, ...]]] = [
        (0.0, 1, 0, sr, sc, ())
    ]
    best_route: dict[tuple[int, int], tuple[float, int, int]] = {(sr, sc): (0.0, 1, 0)}

    while heap:
        g_exact, path_len, sid, r, c, legs = heap[0]
        if not remaining_goals and g_exact > _drain_limit(max_goal_g):
            break
        heappop(heap)
        cur = (r, c)
        best_entry = best_route.get(cur)
        if best_entry is None or best_entry[2] != sid:
            continue
        if cur in remaining_goals:
            remaining_goals.remove(cur)
            if g_exact > max_goal_g:
                max_goal_g = g_exact

        m_raw = mult_rows[r][c]
        m_cur = m_raw if math.isfinite(m_raw) else 1.0
        n_len = path_len + 1
        for dr, dc, is_diag, step_d, _ix, _iy, _idg in step_specs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                continue
            if is_diag:
                if require_both:
                    if not (trav_rows[nr][c] and trav_rows[r][nc]):
                        continue
                elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                    continue

            leg_cost = step_d * (0.5 * (m_cur + mult_rows[nr][nc]))
            n_legs = legs + (leg_cost,)
            g_exact_new = _canonical_cost(n_legs)
            nxt = (nr, nc)
            prev_best = best_route.get(nxt)
            if prev_best is not None:
                prev_g, prev_len, prev_sid = prev_best
                if g_exact_new > prev_g:
                    continue
                if g_exact_new == prev_g and not _is_sid_path_better(
                    sid, n_len, nr, nc, prev_sid, prev_len, node_r, node_c, node_parent
                ):
                    continue

            new_sid = len(node_r)
            node_r.append(nr)
            node_c.append(nc)
            node_parent.append(sid)
            best_route[nxt] = (g_exact_new, n_len, new_sid)
            heappush(heap, (g_exact_new, n_len, new_sid, nr, nc, n_legs))

    return {
        goal: _reconstruct_route(
            _extract_waypoints(best_route[goal][2], node_r, node_c, node_parent),
            traversability,
            grid,
            travel_speed_m_s,
        )
        for goal in sorted(target_goals)
        if goal in best_route
    }

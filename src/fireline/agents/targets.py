"""Active fire-target discovery and explicit engagement-cell selection."""
from __future__ import annotations

import math

import numpy as np

from fireline.agents.traversability import TraversabilityGrid
from fireline.contracts.grid import GridSpec
from fireline.simulation.state import CellState


def find_burning_targets(cell_state: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return sorted row-major coordinates of all currently BURNING cells."""
    rs, cs = np.nonzero(cell_state == int(CellState.BURNING))
    return tuple((int(r), int(c)) for r, c in zip(rs.tolist(), cs.tolist()))


def find_engagement_cells(
    fire_cell: tuple[int, int],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    engagement_range_cells: int = 1,
    allow_direct_target_cell_fallback: bool = False,
    occupied_cells: set[tuple[int, int]] | None = None,
    unit_position: tuple[int, int] | None = None,
) -> tuple[tuple[tuple[int, int], float], ...]:
    """Return valid (engagement_cell, distance_m) candidates around a burning cell.

    `engagement_range_cells == 0`: direct in-cell suppression at `fire_cell`.
    `engagement_range_cells == 1`: Moore-8 adjacent perimeter cells (with
        corner-cutting check so units cannot suppress across pinched diagonal water).
    """
    if engagement_range_cells < 0:
        raise ValueError(f"engagement_range_cells must be >= 0, got {engagement_range_cells}")

    fr, fc = int(fire_cell[0]), int(fire_cell[1])
    if not grid.in_bounds(fr, fc):
        return ()

    dx = abs(float(grid.transform[0]))
    dy = abs(float(grid.transform[4]))
    occ = occupied_cells or set()

    def _cell_usable(r: int, c: int) -> bool:
        if not grid.in_bounds(r, c):
            return False
        if (r, c) in occ and (r, c) != unit_position:
            return False
        if (r, c) == unit_position:
            return True
        return traversability.is_traversable(r, c)

    candidates: list[tuple[tuple[int, int], float]] = []
    if engagement_range_cells == 0:
        if _cell_usable(fr, fc):
            candidates.append(((fr, fc), 0.0))
        return tuple(candidates)

    for dr in range(-engagement_range_cells, engagement_range_cells + 1):
        for dc in range(-engagement_range_cells, engagement_range_cells + 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = fr + dr, fc + dc
            if not _cell_usable(nr, nc):
                continue
            if abs(dr) == 1 and abs(dc) == 1:
                if not traversability.can_step_diagonal(nr, nc, fr, fc):
                    continue
            dist_m = math.hypot(dc * dx, dr * dy)
            candidates.append(((nr, nc), dist_m))

    if not candidates and allow_direct_target_cell_fallback and _cell_usable(fr, fc):
        candidates.append(((fr, fc), 0.0))

    candidates.sort(key=lambda item: (round(item[1], 9), item[0][0], item[0][1]))
    return tuple(candidates)

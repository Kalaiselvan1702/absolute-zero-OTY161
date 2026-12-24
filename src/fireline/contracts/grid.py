"""Canonical spatial and temporal grid specification for FIRELINE."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    """Immutable specification of the north-up regular simulation grid.

    Transform follows the standard GDAL/Affine 6-tuple order:
        (a, b, c, d, e, f) == (pixel_width, row_rot, x_min, col_rot, -pixel_height, y_max)
    """

    rows: int = 64
    cols: int = 64
    cell_size_m: float = 100.0
    step_minutes: int = 10
    horizon_steps: int = 72
    crs: str = "EPSG:32643"
    transform: tuple[float, float, float, float, float, float] = (
        100.0,
        0.0,
        0.0,
        0.0,
        -100.0,
        6400.0,
    )

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"Grid dimensions must be positive, got ({self.rows}, {self.cols})")
        if self.cell_size_m <= 0:
            raise ValueError(f"cell_size_m must be positive, got {self.cell_size_m}")
        if self.step_minutes <= 0:
            raise ValueError(f"step_minutes must be positive, got {self.step_minutes}")
        if self.horizon_steps <= 0:
            raise ValueError(f"horizon_steps must be positive, got {self.horizon_steps}")
        if not self.crs or not self.crs.strip():
            raise ValueError("crs must be a non-empty string")
        if len(self.transform) != 6:
            raise ValueError(
                f"transform must be a 6-element tuple, got length {len(self.transform)}"
            )
        t = tuple(float(v) for v in self.transform)
        object.__setattr__(self, "transform", t)
        if t[0] <= 0 or t[4] >= 0:
            raise ValueError(
                f"Expected north-up affine transform with a > 0 and e < 0, got {t}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Grid array shape as (rows, cols)."""
        return (self.rows, self.cols)

    @property
    def cell_count(self) -> int:
        """Total number of grid cells."""
        return self.rows * self.cols

    @property
    def cell_area_m2(self) -> float:
        """Area of a single cell in square metres."""
        return self.cell_size_m * self.cell_size_m

    @property
    def cell_area_ha(self) -> float:
        """Area of a single cell in hectares."""
        return self.cell_area_m2 / 10_000.0

    @property
    def total_area_ha(self) -> float:
        """Total nominal domain area in hectares."""
        return self.cell_count * self.cell_area_ha

    @property
    def horizon_minutes(self) -> int:
        """Total simulation horizon spanned by horizon_steps intervals."""
        return self.horizon_steps * self.step_minutes

    def in_bounds(self, row: int, col: int) -> bool:
        """Return True if integer indices (row, col) lie inside the grid."""
        return 0 <= row < self.rows and 0 <= col < self.cols


def is_diagonal_corner_clear(
    passable_mask: np.ndarray,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    *,
    require_both_orthogonal: bool = True,
) -> bool:
    """Return True if transition (r0,c0) -> (r1,c1) clears diagonal corner flanks.

    For orthogonal steps (|r1-r0| + |c1-c0| <= 1), always returns True.
    For diagonal steps (|r1-r0| == 1 and |c1-c0| == 1), evaluates the two intervening
    orthogonal cells (r0, c1) and (r1, c0) on ``passable_mask``:
      - require_both_orthogonal=True: both flanking orthogonal cells must be passable.
      - require_both_orthogonal=False: at least one flanking cell must be passable.
    """
    if abs(r1 - r0) != 1 or abs(c1 - c0) != 1:
        return True
    orth_a = bool(passable_mask[r0, c1])
    orth_b = bool(passable_mask[r1, c0])
    if require_both_orthogonal:
        return orth_a and orth_b
    return orth_a or orth_b


def diagonal_corner_clearance_slice(
    passable_mask: np.ndarray,
    dr: int,
    dc: int,
    *,
    require_both_orthogonal: bool = True,
) -> np.ndarray | None:
    """Return vectorized boolean flank-clearance mask aligned to source/dest slices.

    Returns ``None`` for non-diagonal offsets (``abs(dr) != 1 or abs(dc) != 1``).
    For diagonal steps ``(r, c) -> (r + dr, c + dc)``, the returned array has shape
    ``(rows - 1, cols - 1)`` matching both source slice
    ``[max(0,-dr):rows-max(0,dr), max(0,-dc):cols-max(0,dc)]`` and destination slice
    ``[max(0,dr):rows-max(0,-dr), max(0,dc):cols-max(0,-dc)]``.
    """
    if abs(dr) != 1 or abs(dc) != 1:
        return None
    rows, cols = passable_mask.shape
    r_src_s = max(0, -dr)
    r_src_e = rows - max(0, dr)
    c_src_s = max(0, -dc)
    c_src_e = cols - max(0, dc)
    r_dst_s = max(0, dr)
    r_dst_e = rows - max(0, -dr)
    c_dst_s = max(0, dc)
    c_dst_e = cols - max(0, -dc)

    orth_a = np.asarray(passable_mask[r_src_s:r_src_e, c_dst_s:c_dst_e], dtype=bool)
    orth_b = np.asarray(passable_mask[r_dst_s:r_dst_e, c_src_s:c_src_e], dtype=bool)
    return (orth_a & orth_b) if require_both_orthogonal else (orth_a | orth_b)

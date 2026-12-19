"""Canonical spatial and temporal grid specification for FIRELINE."""
from __future__ import annotations

from dataclasses import dataclass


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

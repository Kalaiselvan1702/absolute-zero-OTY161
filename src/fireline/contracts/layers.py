"""2D environmental layer contract and land-cover vocabulary constants."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fireline.contracts.provenance import LayerProvenance

ESA_WORLDCOVER_LABELS: dict[int, str] = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare/sparse vegetation",
    80: "Permanent water",
}

ESA_WORLDCOVER_2021_LABELS: dict[int, str] = {
    **ESA_WORLDCOVER_LABELS,
    70: "Snow and ice",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}

BUILTUP_LANDCOVER_CODE: int = 50
WATER_LANDCOVER_CODE: int = 80
DEFAULT_NON_BURNABLE_CODES: frozenset[int] = frozenset(
    {BUILTUP_LANDCOVER_CODE, WATER_LANDCOVER_CODE}
)

CANONICAL_LAYER_NAMES: tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "landcover_code",
    "burnable_mask",
    "fuel_load_kg_m2",
    "fuel_moisture_pct",
    "canopy_cover_fraction",
    "latitude",
    "longitude",
)


@dataclass(frozen=True)
class Layer2D:
    """Immutable, provenance-tagged 2D raster layer.

    Stores a defensive read-only copy of the underlying array so consumers
    cannot silently mutate loaded raw data in memory.
    """

    name: str
    data: np.ndarray
    units: str
    provenance: LayerProvenance
    is_categorical: bool = False
    nodata_value: float | int | None = None
    derived_from: tuple[str, ...] = ()
    valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Layer2D.name must be a non-empty string")
        if not isinstance(self.data, np.ndarray):
            raise TypeError(
                f"Layer2D({self.name!r}).data must be a numpy.ndarray, got {type(self.data).__name__}"
            )
        if self.data.ndim != 2:
            raise ValueError(
                f"Layer2D({self.name!r}).data must be 2D, got shape {self.data.shape}"
            )
        if not self.units or not self.units.strip():
            raise ValueError(f"Layer2D({self.name!r}).units must be a non-empty string")
        if not isinstance(self.provenance, LayerProvenance):
            raise TypeError(
                f"Layer2D({self.name!r}).provenance must be a LayerProvenance instance"
            )
        readonly = np.array(self.data, copy=True)
        readonly.setflags(write=False)
        object.__setattr__(self, "data", readonly)
        object.__setattr__(self, "derived_from", tuple(self.derived_from))

        if self.valid_mask is not None:
            if not isinstance(self.valid_mask, np.ndarray):
                raise TypeError(
                    f"Layer2D({self.name!r}).valid_mask must be a numpy.ndarray or None"
                )
            if self.valid_mask.shape != readonly.shape:
                raise ValueError(
                    f"Layer2D({self.name!r}).valid_mask shape {self.valid_mask.shape} "
                    f"must match data shape {readonly.shape}"
                )
            mask_ro = np.array(self.valid_mask, dtype=bool, copy=True)
            mask_ro.setflags(write=False)
            object.__setattr__(self, "valid_mask", mask_ro)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def is_finite(self) -> bool:
        if np.issubdtype(self.data.dtype, np.number):
            return bool(np.isfinite(self.data).all())
        return True

    @property
    def valid_values_finite(self) -> bool:
        """Check finiteness strictly over valid cells when valid_mask is set."""
        if not np.issubdtype(self.data.dtype, np.number):
            return True
        if self.valid_mask is not None:
            return bool(np.isfinite(self.data[self.valid_mask]).all())
        return bool(np.isfinite(self.data).all())

    @property
    def has_nodata(self) -> bool:
        """Return True if valid_mask marks at least one cell as invalid/nodata."""
        return self.valid_mask is not None and not bool(self.valid_mask.all())

    @property
    def coverage_pct(self) -> float:
        """Percentage of grid cells containing valid (non-nodata) observations."""
        if self.valid_mask is not None:
            return 100.0 * float(self.valid_mask.mean())
        if np.issubdtype(self.data.dtype, np.number):
            return 100.0 * float(np.isfinite(self.data).mean())
        return 100.0

    @property
    def nodata_pct(self) -> float:
        """Percentage of grid cells without valid observations."""
        return max(0.0, 100.0 - self.coverage_pct)

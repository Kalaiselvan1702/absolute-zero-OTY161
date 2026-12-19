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

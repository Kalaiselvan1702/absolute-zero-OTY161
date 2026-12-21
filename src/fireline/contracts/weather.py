"""Weather time-series contract and meteorological wind direction helpers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import overload

import numpy as np
import pandas as pd

from fireline.contracts.provenance import LayerProvenance

REQUIRED_WEATHER_COLUMNS: tuple[str, ...] = (
    "step",
    "elapsed_minutes",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "wind_direction_from_deg",
    "precipitation_mm_per_10min",
    "provenance",
)


@overload
def wind_from_deg_to_to_deg(wind_from_deg: float) -> float: ...


@overload
def wind_from_deg_to_to_deg(wind_from_deg: np.ndarray) -> np.ndarray: ...


def wind_from_deg_to_to_deg(wind_from_deg: float | np.ndarray) -> float | np.ndarray:
    """Convert meteorological wind direction FROM (deg CW from N) to TO direction.

    Example:
        0° (North wind, blowing FROM North) -> 180° (blowing TO South)
        90° (East wind, blowing FROM East)  -> 270° (blowing TO West)
        180° (South wind, FROM South)       -> 0° (blowing TO North)
        270° (West wind, FROM West)         -> 90° (blowing TO East)
    """
    if isinstance(wind_from_deg, np.ndarray):
        return (wind_from_deg.astype(np.float64) + 180.0) % 360.0
    return float((float(wind_from_deg) + 180.0) % 360.0)


def wind_from_deg_to_enu_vector(wind_from_deg: float) -> tuple[float, float]:
    """Convert meteorological FROM bearing to unit propagation vector (east, north)."""
    to_rad = math.radians(wind_from_deg_to_to_deg(float(wind_from_deg)))
    east = math.sin(to_rad)
    north = math.cos(to_rad)
    return (east, north)


def wind_from_deg_to_grid_vector(wind_from_deg: float) -> tuple[float, float]:
    """Convert meteorological FROM bearing to unit propagation vector (drow, dcol).

    Uses the north-up raster convention (row 0 at north edge):
        +drow points South, +dcol points East.

    Therefore:
        0°   (FROM North -> TO South) => (+1,  0)
        90°  (FROM East  -> TO West)  => ( 0, -1)
        180° (FROM South -> TO North) => (-1,  0)
        270° (FROM West  -> TO East)  => ( 0, +1)
    """
    to_rad = math.radians(wind_from_deg_to_to_deg(float(wind_from_deg)))
    drow = -math.cos(to_rad)
    dcol = math.sin(to_rad)
    return (drow, dcol)


@dataclass(frozen=True)
class WeatherStep:
    """Single interval-start weather forcing record."""

    step: int
    elapsed_minutes: int
    temperature_c: float
    relative_humidity_pct: float
    wind_speed_m_s: float
    wind_direction_from_deg: float
    wind_direction_to_deg: float
    wind_grid_vector: tuple[float, float]
    precipitation_mm_per_10min: float
    provenance: str
    wind_reference_height_m: float | None = None
    wind_height_semantics: str = "unspecified"


@dataclass(frozen=True)
class WeatherSeries:
    """Validated weather forcing table covering uniform interval-start steps.

    Row k represents interval-start conditions governing step k over
    [k * step_minutes, (k + 1) * step_minutes). For 72 rows at 10-minute
    intervals, the total horizon spanned is [0, 720) minutes (12 hours).
    """

    records: pd.DataFrame
    step_minutes: int = 10
    provenance: LayerProvenance | None = None
    convention_note: str = (
        "Interval-start forcing: step k covers [k*step_minutes, (k+1)*step_minutes); "
        "wind_direction_from_deg uses meteorological FROM convention."
    )
    wind_reference_height_m: float | None = None
    wind_height_semantics: str = "unspecified"

    def __post_init__(self) -> None:
        if not isinstance(self.records, pd.DataFrame):
            raise TypeError(
                f"WeatherSeries.records must be a pandas.DataFrame, got {type(self.records).__name__}"
            )
        if self.step_minutes <= 0:
            raise ValueError(f"step_minutes must be positive, got {self.step_minutes}")
        if self.wind_reference_height_m is not None:
            h = float(self.wind_reference_height_m)
            if not math.isfinite(h) or h <= 0.0:
                raise ValueError(
                    f"wind_reference_height_m must be finite and > 0, got {self.wind_reference_height_m}"
                )
            object.__setattr__(self, "wind_reference_height_m", h)
        if not self.wind_height_semantics or not str(self.wind_height_semantics).strip():
            raise ValueError("wind_height_semantics must be a non-empty string")
        object.__setattr__(self, "records", self.records.copy(deep=True))

    @property
    def num_steps(self) -> int:
        return int(len(self.records))

    @property
    def horizon_minutes(self) -> int:
        """Total simulated time spanned by all interval-start records."""
        return self.num_steps * self.step_minutes

    def wind_direction_to_array(self) -> np.ndarray:
        """Return array of downwind propagation bearings (degrees CW from North)."""
        return wind_from_deg_to_to_deg(
            self.records["wind_direction_from_deg"].to_numpy(dtype=np.float64)
        )

    def get_step(self, step: int) -> WeatherStep:
        """Return structured forcing for simulation step index k."""
        matches = self.records.loc[self.records["step"] == step]
        if matches.empty:
            raise KeyError(f"Weather record for step {step} not found")
        row = matches.iloc[0]
        wind_from = float(row["wind_direction_from_deg"])
        return WeatherStep(
            step=int(row["step"]),
            elapsed_minutes=int(row["elapsed_minutes"]),
            temperature_c=float(row["temperature_c"]),
            relative_humidity_pct=float(row["relative_humidity_pct"]),
            wind_speed_m_s=float(row["wind_speed_m_s"]),
            wind_direction_from_deg=wind_from,
            wind_direction_to_deg=wind_from_deg_to_to_deg(wind_from),
            wind_grid_vector=wind_from_deg_to_grid_vector(wind_from),
            precipitation_mm_per_10min=float(row["precipitation_mm_per_10min"]),
            provenance=str(row["provenance"]),
            wind_reference_height_m=self.wind_reference_height_m,
            wind_height_semantics=self.wind_height_semantics,
        )

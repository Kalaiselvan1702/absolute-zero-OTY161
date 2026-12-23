"""FIRELINE THE BLACKOUT: Causal sensor fusion & current-state feature extraction.

Transforms strictly causal `BlackoutObservationSnapshot` objects (from
`fireline.data.blackout_replay`) plus validated static terrain/source metadata
into a deterministic `cell_id x cutoff_step` feature table for current hidden-state
reconstruction.

Strict isolation guarantees:
    - Accepts `BlackoutObservationSnapshot` only; explicitly rejects
      `BlackoutTruthBundle` and forbids calibration-truth target columns.
    - Never reads `calibration_truth.csv`, `weather.csv`, or
      `historical_transitions.csv`.
    - Never clips invalid out-of-range thermal values into [0, 1]; flags and
      excludes them from valid aggregates while preserving provenance counts.
    - Never averages compass wind degrees arithmetically; uses unit-vector /
      circular aggregation with documented meteorological FROM convention:
          u_east  = -speed_ms * sin(deg_to_rad(wind_from_deg))
          v_north = -speed_ms * cos(deg_to_rad(wind_from_deg))
    - Derives the runtime `burnable` mask purely from terrain land cover
      (`rock` is non-burnable in this release), never from evaluation truth.
    - Does NOT compute future forecasts (`new_affected_3`, `new_affected_6`).
"""
from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.data.blackout_replay import (
    DEFAULT_GRID_SIDE,
    DEFAULT_GRID_SPACING_M,
    BlackoutObservationSnapshot,
    BlackoutReplayError,
    sha256_frame,
    validate_terrain,
)
from fireline.data.terrain import derive_slope_and_aspect

BLACKOUT_FEATURE_SCHEMA_VERSION = "blackout_current_state_features_v1"

KNOWN_THERMAL_SOURCES: tuple[str, ...] = ("GROUND_A", "DRONE_A", "DRONE_B", "SAT_A")
KNOWN_LAND_COVER_CLASSES: tuple[str, ...] = ("forest", "grass", "shrub", "rock")
NON_BURNABLE_LAND_COVERS: frozenset[str] = frozenset({"rock"})

SENTINEL_VALUE = -999.0
FEET_TO_METRES = 0.3048
KMH_TO_MS = 1.0 / 3.6
_CIRCULAR_EPS = 1e-9

KEY_COLUMNS: tuple[str, ...] = ("scenario_id", "cutoff_step", "cell_id")
FORBIDDEN_TARGET_COLUMNS: frozenset[str] = frozenset({
    "burning_now",
    "affected_now",
    "new_affected_3",
    "new_affected_6",
    "state_code",
    "state_label",
})
METADATA_ONLY_COLUMNS: frozenset[str] = frozenset({
    *KEY_COLUMNS,
    "x_m",
    "y_m",
    "grid_col",
    "grid_row_south_to_north",
    "array_row",
    "array_col",
    "burnable",
    "land_cover",
    "elevation_unit",
    "spatial_block_id",
})


@dataclass(frozen=True)
class BlackoutFeatureConfig:
    """Explicit deterministic configuration for causal sensor fusion features."""

    known_thermal_sources: tuple[str, ...] = KNOWN_THERMAL_SOURCES
    expected_grid_side: int = DEFAULT_GRID_SIDE
    expected_spacing_m: float = DEFAULT_GRID_SPACING_M
    weather_idw_k: int = 4
    weather_idw_power: float = 2.0
    weather_idw_exact_eps_m: float = 1e-6
    max_valid_wind_speed_ms: float | None = None
    neighbor_connectivity: int = 8
    recent_thermal_window_steps: int = 6
    derive_slope_aspect: bool = True
    non_burnable_land_covers: frozenset[str] = NON_BURNABLE_LAND_COVERS

    def __post_init__(self) -> None:
        if not self.known_thermal_sources:
            raise BlackoutReplayError("known_thermal_sources must be non-empty")
        if len(set(self.known_thermal_sources)) != len(self.known_thermal_sources):
            raise BlackoutReplayError("known_thermal_sources must not contain duplicates")
        if self.expected_grid_side < 2:
            raise BlackoutReplayError(f"expected_grid_side must be >= 2; got {self.expected_grid_side}")
        if self.expected_spacing_m <= 0 or not math.isfinite(self.expected_spacing_m):
            raise BlackoutReplayError(f"expected_spacing_m must be finite and > 0; got {self.expected_spacing_m}")
        if self.weather_idw_k < 1:
            raise BlackoutReplayError(f"weather_idw_k must be >= 1; got {self.weather_idw_k}")
        if self.weather_idw_power <= 0 or not math.isfinite(self.weather_idw_power):
            raise BlackoutReplayError(f"weather_idw_power must be finite and > 0; got {self.weather_idw_power}")
        if self.weather_idw_exact_eps_m < 0 or not math.isfinite(self.weather_idw_exact_eps_m):
            raise BlackoutReplayError(
                f"weather_idw_exact_eps_m must be finite and >= 0; got {self.weather_idw_exact_eps_m}"
            )
        if self.max_valid_wind_speed_ms is not None and (
            not math.isfinite(self.max_valid_wind_speed_ms) or self.max_valid_wind_speed_ms <= 0
        ):
            raise BlackoutReplayError(
                f"max_valid_wind_speed_ms must be finite and > 0 or None; got {self.max_valid_wind_speed_ms}"
            )
        if self.neighbor_connectivity not in (4, 8):
            raise BlackoutReplayError(
                f"neighbor_connectivity must be 4 or 8; got {self.neighbor_connectivity}"
            )
        if self.recent_thermal_window_steps < 0:
            raise BlackoutReplayError(
                f"recent_thermal_window_steps must be >= 0; got {self.recent_thermal_window_steps}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "known_thermal_sources": list(self.known_thermal_sources),
            "expected_grid_side": self.expected_grid_side,
            "expected_spacing_m": self.expected_spacing_m,
            "weather_idw_k": self.weather_idw_k,
            "weather_idw_power": self.weather_idw_power,
            "weather_idw_exact_eps_m": self.weather_idw_exact_eps_m,
            "max_valid_wind_speed_ms": self.max_valid_wind_speed_ms,
            "neighbor_connectivity": self.neighbor_connectivity,
            "recent_thermal_window_steps": self.recent_thermal_window_steps,
            "derive_slope_aspect": self.derive_slope_aspect,
            "non_burnable_land_covers": sorted(self.non_burnable_land_covers),
        }


@dataclass(frozen=True)
class BlackoutFeatureTable:
    """Immutable-access causal feature table keyed by (scenario_id, cutoff_step, cell_id)."""

    _features: pd.DataFrame
    feature_columns: tuple[str, ...]
    schema_version: str
    table_sha256: str
    provenance: dict[str, Any]

    @property
    def features(self) -> pd.DataFrame:
        return self._features.copy(deep=True)


def _require_non_bool_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise BlackoutReplayError(f"{label} must be an integer; got {value!r}")
    out = int(value)
    if out < 0:
        raise BlackoutReplayError(f"{label} must be non-negative; got {out}")
    return out


def _assert_no_truth_columns(df: pd.DataFrame, label: str) -> None:
    leaked = sorted(FORBIDDEN_TARGET_COLUMNS & set(df.columns))
    if leaked:
        raise BlackoutReplayError(
            f"Forbidden truth/target columns detected in {label}: {leaked}"
        )


def _assert_causal_packets(
    df: pd.DataFrame,
    cutoff_step: int,
    label: str,
    *,
    expected_scenario_id: str | None = None,
) -> None:
    if df.empty:
        return
    if expected_scenario_id is not None:
        if "scenario_id" not in df.columns:
            raise BlackoutReplayError(f"{label} missing required scenario_id column")
        found = sorted({str(s).strip() for s in df["scenario_id"].dropna().unique()})
        has_null = bool(df["scenario_id"].isna().any())
        if has_null or found != [str(expected_scenario_id).strip()]:
            raise BlackoutReplayError(
                f"{label} violates scenario isolation: expected {expected_scenario_id!r}, "
                f"found {found!r} (nulls={has_null})"
            )
    for col in ("event_step", "available_step"):
        if col not in df.columns:
            raise BlackoutReplayError(f"{label} missing temporal column: {col}")
    event = pd.to_numeric(df["event_step"], errors="coerce")
    avail = pd.to_numeric(df["available_step"], errors="coerce")
    if event.isna().any() or avail.isna().any():
        raise BlackoutReplayError(f"{label} contains null/non-numeric event_step or available_step")
    e_vals = event.to_numpy(dtype=np.float64)
    a_vals = avail.to_numpy(dtype=np.float64)
    if not (np.all(np.isfinite(e_vals)) and np.all(np.isfinite(a_vals))):
        raise BlackoutReplayError(f"{label} contains non-finite step values")
    if not (np.all(np.floor(e_vals) == e_vals) and np.all(np.floor(a_vals) == a_vals)):
        raise BlackoutReplayError(f"{label} contains non-integer step values")
    if (e_vals < 0).any() or (a_vals < 0).any():
        raise BlackoutReplayError(f"{label} contains negative step values")
    if (e_vals > a_vals).any():
        raise BlackoutReplayError(f"{label} has packet with event_step > available_step")
    if (a_vals > cutoff_step).any() or (e_vals > cutoff_step).any():
        raise BlackoutReplayError(
            f"{label} violates causality: packet arrives or occurs after cutoff_step={cutoff_step}"
        )


def _downwind_unit_components(wind_from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological FROM degrees (cw from North) to downwind unit (u_east, v_north)."""
    rad = np.deg2rad(wind_from_deg)
    return -np.sin(rad), -np.cos(rad)


def _unit_components_to_wind_from_deg(u_east: np.ndarray, v_north: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert downwind (u_east, v_north) components to (resultant_length, wind_from_deg).

    When resultant length < `_CIRCULAR_EPS` (e.g., exact 180-degree opposition),
    `wind_from_deg` is set to NaN rather than fabricating an arbitrary bearing.
    """
    u = np.asarray(u_east, dtype=np.float64)
    v = np.asarray(v_north, dtype=np.float64)
    r = np.hypot(u, v)
    deg = np.full(u.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(r) & (r >= _CIRCULAR_EPS)
    deg[valid] = (np.degrees(np.arctan2(-u[valid], -v[valid])) + 360.0) % 360.0
    return r, deg


# ---------------------------------------------------------------------------
# Terrain normalization and derivative features (no truth labels)
# ---------------------------------------------------------------------------


def normalize_blackout_terrain(
    terrain: pd.DataFrame,
    *,
    expected_grid_side: int = DEFAULT_GRID_SIDE,
    expected_spacing_m: float = DEFAULT_GRID_SPACING_M,
    non_burnable_land_covers: frozenset[str] = NON_BURNABLE_LAND_COVERS,
    derive_slope_aspect: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, deduplicate, normalize units, and derive terrain features.

    Grid orientation convention (matching `fireline.data.terrain.derive_slope_and_aspect`):
        - `grid_col = round(x_m / spacing_m)` increases Eastward (0..N-1).
        - `grid_row_south_to_north = round(y_m / spacing_m)` increases Northward
          (0..N-1, with y_m = 0 at South).
        - North-up 2D array indices used for finite-difference gradients:
            `array_row = (N - 1) - grid_row_south_to_north` (row 0 = North)
            `array_col = grid_col`                          (col 0 = West)
    """
    _assert_no_truth_columns(terrain, "terrain")
    report = validate_terrain(
        terrain,
        expected_grid_side=expected_grid_side,
        expected_spacing_m=expected_spacing_m,
    )
    t = terrain.drop_duplicates().copy()
    t["cell_id"] = t["cell_id"].astype(str).str.strip()
    t = t.sort_values("cell_id", kind="mergesort").reset_index(drop=True)

    # Coordinate lattice indices strictly from x_m/y_m (never from CSV row order).
    x_m = pd.to_numeric(t["x_m"], errors="raise").to_numpy(dtype=np.float64)
    y_m = pd.to_numeric(t["y_m"], errors="raise").to_numpy(dtype=np.float64)
    grid_col = np.rint(x_m / expected_spacing_m).astype(np.int64)
    grid_row_s2n = np.rint(y_m / expected_spacing_m).astype(np.int64)
    array_row = (expected_grid_side - 1) - grid_row_s2n
    array_col = grid_col

    # Elevation normalization to metres without fabricating missing/sentinel/unknown-unit values.
    elev_unit_raw = t["elevation_unit"]
    elev_unit_is_null = elev_unit_raw.isna().to_numpy(dtype=bool)
    elev_unit = elev_unit_raw.fillna("").astype(str).str.strip().str.lower()
    elev_raw = pd.to_numeric(t["elevation"], errors="coerce").to_numpy(dtype=np.float64)
    elev_is_sentinel = np.isfinite(elev_raw) & (elev_raw == SENTINEL_VALUE)
    elev_is_m = (~elev_unit_is_null) & elev_unit.eq("m").to_numpy(dtype=bool)
    elev_is_ft = (~elev_unit_is_null) & elev_unit.eq("ft").to_numpy(dtype=bool)
    elev_known_unit = elev_is_m | elev_is_ft
    elev_valid = np.isfinite(elev_raw) & ~elev_is_sentinel & elev_known_unit
    elev_unknown_unit = (~elev_known_unit) & np.isfinite(elev_raw) & ~elev_is_sentinel
    elevation_m = np.full(len(t), np.nan, dtype=np.float64)
    elevation_m[elev_valid] = np.where(
        elev_is_ft[elev_valid],
        elev_raw[elev_valid] * FEET_TO_METRES,
        elev_raw[elev_valid],
    )

    # Fuel density: -999 -> NaN, preserve missingness flag.
    fd_raw = pd.to_numeric(t["fuel_density"], errors="coerce").to_numpy(dtype=np.float64)
    fd_is_sentinel = np.isfinite(fd_raw) & (fd_raw == SENTINEL_VALUE)
    fd_valid = np.isfinite(fd_raw) & ~fd_is_sentinel
    fuel_density = np.where(fd_valid, fd_raw, np.nan)

    # Fuel moisture: preserve missingness (and convert -999 sentinel if present).
    fm_raw = pd.to_numeric(t["fuel_moisture"], errors="coerce").to_numpy(dtype=np.float64)
    fm_is_sentinel = np.isfinite(fm_raw) & (fm_raw == SENTINEL_VALUE)
    fm_valid = np.isfinite(fm_raw) & ~fm_is_sentinel
    fuel_moisture = np.where(fm_valid, fm_raw, np.nan)

    # Land cover normalization and terrain-derived burnable mask.
    if t["land_cover"].isna().any():
        raise BlackoutReplayError("terrain.csv contains null land_cover values")
    lc_norm = t["land_cover"].astype(str).str.strip().str.lower()
    if (lc_norm == "").any():
        raise BlackoutReplayError("terrain.csv contains blank land_cover values")
    lc_arr = lc_norm.to_numpy(dtype=object)
    non_burnable_norm = frozenset(c.strip().lower() for c in non_burnable_land_covers)
    burnable = (~lc_norm.isin(non_burnable_norm)).astype(np.int64).to_numpy()
    unknown_lc = sorted(set(lc_norm.unique()) - set(KNOWN_LAND_COVER_CLASSES))

    # Optional DEM slope/aspect via FIRELINE's existing north-up utility.
    slope_vals = np.full(len(t), np.nan, dtype=np.float64)
    aspect_vals = np.full(len(t), np.nan, dtype=np.float64)
    aspect_sin = np.full(len(t), np.nan, dtype=np.float64)
    aspect_cos = np.full(len(t), np.nan, dtype=np.float64)
    slope_valid = np.zeros(len(t), dtype=np.int64)
    if derive_slope_aspect:
        dem = np.full((expected_grid_side, expected_grid_side), np.nan, dtype=np.float64)
        dem[array_row, array_col] = elevation_m
        dem_valid = np.isfinite(dem)
        # Pixel centres at x_m in [0, (N-1)*dx], y_m in [0, (N-1)*dy].
        transform = (
            float(expected_spacing_m),
            0.0,
            -0.5 * float(expected_spacing_m),
            0.0,
            -float(expected_spacing_m),
            (expected_grid_side - 0.5) * float(expected_spacing_m),
        )
        grid_spec = GridSpec(
            rows=expected_grid_side,
            cols=expected_grid_side,
            cell_size_m=float(expected_spacing_m),
            crs="LOCAL:METRES",
            transform=transform,
        )
        elev_layer = Layer2D(
            name="blackout_elevation_m",
            data=dem.astype(np.float32),
            units="m",
            provenance=LayerProvenance(
                kind=ProvenanceKind.DERIVED,
                source_name="BLACKOUT terrain.csv (unit-normalized to metres)",
                units="m",
                native_crs="LOCAL:METRES",
                target_crs="LOCAL:METRES",
                target_resolution=f"{expected_spacing_m:.1f} m x {expected_spacing_m:.1f} m",
                nodata_policy="NaN for missing or -999 sentinel values",
                limitations="Unit-normalized from supplied terrain.csv elevation field (ft/m -> m).",
            ),
            is_categorical=False,
            nodata_value=float("nan"),
            valid_mask=dem_valid,
        )
        slope_layer, aspect_layer, _ = derive_slope_and_aspect(elev_layer, grid_spec)
        s_grid = slope_layer.data.astype(np.float64)
        a_grid = aspect_layer.data.astype(np.float64)
        v_grid = slope_layer.valid_mask if slope_layer.valid_mask is not None else np.isfinite(s_grid)
        slope_vals = s_grid[array_row, array_col]
        aspect_vals = a_grid[array_row, array_col]
        sv_bool = v_grid[array_row, array_col].astype(bool)
        slope_valid = sv_bool.astype(np.int64)
        # Keep circular sin/cos NaN where aspect is invalid; 0 where flat (slope == 0).
        non_flat = sv_bool & (slope_vals > 1e-12)
        flat = sv_bool & ~non_flat
        a_rad = np.deg2rad(aspect_vals[non_flat])
        aspect_sin[non_flat] = np.sin(a_rad)
        aspect_cos[non_flat] = np.cos(a_rad)
        aspect_sin[flat] = 0.0
        aspect_cos[flat] = 0.0

    out = pd.DataFrame({
        "cell_id": t["cell_id"].to_numpy(),
        "x_m": x_m,
        "y_m": y_m,
        "grid_col": grid_col,
        "grid_row_south_to_north": grid_row_s2n,
        "array_row": array_row,
        "array_col": array_col,
        "land_cover": lc_arr,
        "burnable": burnable,
        "elevation_unit": elev_unit.to_numpy(),
        "elevation_m": elevation_m,
        "elevation_is_ft": elev_is_ft.astype(np.int64),
        "elevation_sentinel_minus999": elev_is_sentinel.astype(np.int64),
        "elevation_missing": (~elev_valid).astype(np.int64),
        "fuel_density": fuel_density,
        "fuel_density_sentinel_minus999": fd_is_sentinel.astype(np.int64),
        "fuel_density_missing": (~fd_valid).astype(np.int64),
        "fuel_moisture": fuel_moisture,
        "fuel_moisture_sentinel_minus999": fm_is_sentinel.astype(np.int64),
        "fuel_moisture_missing": (~fm_valid).astype(np.int64),
        "terrain_slope_deg": slope_vals,
        "terrain_aspect_deg": aspect_vals,
        "terrain_aspect_sin": aspect_sin,
        "terrain_aspect_cos": aspect_cos,
        "terrain_slope_valid": slope_valid,
    })
    for lc_cls in KNOWN_LAND_COVER_CLASSES:
        out[f"land_cover_{lc_cls}"] = (lc_norm == lc_cls).astype(np.int64).to_numpy()
    out["land_cover_unknown"] = (~lc_norm.isin(KNOWN_LAND_COVER_CLASSES)).astype(np.int64).to_numpy()

    meta = {
        **report,
        "elevation_valid_cells": int(elev_valid.sum()),
        "elevation_missing_cells": int((~elev_valid).sum()),
        "elevation_sentinel_cells": int(elev_is_sentinel.sum()),
        "elevation_unknown_unit_cells": int(elev_unknown_unit.sum()),
        "fuel_density_missing_cells": int((~fd_valid).sum()),
        "fuel_moisture_missing_cells": int((~fm_valid).sum()),
        "burnable_cells_terrain_mask": int(burnable.sum()),
        "non_burnable_cells_terrain_mask": int((burnable == 0).sum()),
        "non_burnable_land_covers": sorted(non_burnable_norm),
        "unknown_land_cover_classes": unknown_lc,
        "slope_aspect_derived": bool(derive_slope_aspect),
        "slope_valid_cells": int(slope_valid.sum()),
        "grid_orientation": (
            "north-up 2D array: array_row=(N-1)-round(y_m/spacing_m) increases Southward; "
            "array_col=round(x_m/spacing_m) increases Eastward; downslope aspect cw from North"
        ),
    }
    return out, meta


# ---------------------------------------------------------------------------
# Thermal sensor normalization & cross-source fusion
# ---------------------------------------------------------------------------


def _safe_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.median(finite))


def _safe_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.mean(finite))


def _safe_pop_std(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    if len(finite) == 1:
        return 0.0
    return float(np.std(finite, ddof=0))


def build_thermal_features(
    thermal_packets: pd.DataFrame,
    sensor_sources: pd.DataFrame,
    cell_ids: Sequence[str],
    cutoff_step: int,
    *,
    known_sources: Sequence[str] = KNOWN_THERMAL_SOURCES,
    expected_scenario_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build deterministic source-specific and cross-source thermal features.

    Distinct packets sharing `(scenario_id, source_id, cell_id, event_step)` are
    aggregated deterministically (never silently deduplicated). Out-of-range
    measurements after unit conversion (`fraction` or `pct / 100`) are flagged
    invalid and excluded from valid aggregates without clipping.
    """
    cutoff = _require_non_bool_int(cutoff_step, "cutoff_step")
    _assert_no_truth_columns(thermal_packets, "thermal_packets")
    _assert_causal_packets(
        thermal_packets,
        cutoff,
        "thermal_packets",
        expected_scenario_id=expected_scenario_id,
    )

    known = tuple(str(s) for s in known_sources)
    cells = [str(c) for c in cell_ids]
    n_cells = len(cells)
    cell_to_idx = {c: i for i, c in enumerate(cells)}

    source_meta_records: list[dict[str, str]] = []
    if sensor_sources is not None and not sensor_sources.empty:
        ss = sensor_sources.drop_duplicates().copy()
        ss["source_id"] = ss["source_id"].astype(str).str.strip()
        if ss["source_id"].duplicated().any():
            bad = sorted(ss.loc[ss["source_id"].duplicated(keep=False), "source_id"].unique().tolist())
            raise BlackoutReplayError(f"sensor_sources contains conflicting duplicate source_id rows: {bad}")
        ss = ss.sort_values("source_id", kind="mergesort")
        for row in ss.itertuples(index=False):
            source_meta_records.append({
                "source_id": str(row.source_id),
                "sensor_type": str(getattr(row, "sensor_type", "")),
                "thermal_units": str(getattr(row, "thermal_units", "")),
            })

    cols: dict[str, np.ndarray] = {}
    for src in known:
        p = f"thermal_{src.lower()}_"
        cols[f"{p}present"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}packet_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}valid_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}null_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}sentinel_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}invalid_range_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}unknown_unit_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}unique_event_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}max_same_event_multiplicity"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}total_same_event_extra_packets"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}latest_value"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_event_step"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}age_steps"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latency_min_steps"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latency_median_steps"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latency_max_steps"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_event_packet_count"] = np.zeros(n_cells, dtype=np.int64)
        cols[f"{p}latest_event_dispersion"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_event_span"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_quality_hint_median"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_quality_hint_mean"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}all_valid_quality_hint_median"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}history_valid_max"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}history_valid_median"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}recent_valid_trend"] = np.full(n_cells, np.nan, dtype=np.float64)
        cols[f"{p}latest_missing_flag"] = np.ones(n_cells, dtype=np.int64)

    unknown_source_counts = np.zeros(n_cells, dtype=np.int64)
    unknown_source_ids: set[str] = set()
    unknown_cell_packets = 0
    total_packets = int(len(thermal_packets))
    total_valid = 0
    total_null = 0
    total_sentinel = 0
    total_invalid_range = 0
    total_unknown_unit = 0
    total_invalid_quality_hint = 0

    if not thermal_packets.empty:
        tp = thermal_packets.copy()
        tp["source_id"] = tp["source_id"].astype(str).str.strip()
        tp["cell_id"] = tp["cell_id"].astype(str).str.strip()
        tp["event_step"] = pd.to_numeric(tp["event_step"], errors="raise").astype(np.int64)
        tp["available_step"] = pd.to_numeric(tp["available_step"], errors="raise").astype(np.int64)
        tp["latency"] = tp["available_step"] - tp["event_step"]

        raw_val = pd.to_numeric(tp["thermal_value"], errors="coerce")
        raw_np = raw_val.to_numpy(dtype=np.float64)
        # Count NaN, non-numeric coerced to NaN, and +/-inf consistently as null/non-finite.
        is_null = pd.Series(~np.isfinite(raw_np), index=tp.index)
        is_sentinel = pd.Series(np.isfinite(raw_np) & (raw_np == SENTINEL_VALUE), index=tp.index)
        unit = tp["thermal_unit"].astype(str).str.strip().str.lower()
        is_frac = unit.eq("fraction")
        is_pct = unit.eq("pct")
        is_unknown_unit = np.isfinite(raw_np) & ~is_sentinel.to_numpy() & ~(is_frac | is_pct).to_numpy()

        norm_val = np.full(len(tp), np.nan, dtype=np.float64)
        norm_val[is_frac.to_numpy()] = raw_np[is_frac.to_numpy()]
        norm_val[is_pct.to_numpy()] = raw_np[is_pct.to_numpy()] / 100.0
        # Sentinel values are excluded from range errors and converted to missing.
        is_known_finite = np.isfinite(norm_val) & ~is_sentinel.to_numpy() & ~is_unknown_unit
        is_invalid_range = is_known_finite & ((norm_val < 0.0) | (norm_val > 1.0))
        is_valid = is_known_finite & ~is_invalid_range

        qh_raw = pd.to_numeric(tp["quality_hint"], errors="coerce").to_numpy(dtype=np.float64)
        qh_ok = np.isfinite(qh_raw) & (qh_raw >= 0.0) & (qh_raw <= 1.0)
        qh_valid = np.where(qh_ok, qh_raw, np.nan)
        total_invalid_quality_hint = int((np.isfinite(qh_raw) & ~qh_ok).sum())

        tp["norm_val"] = np.where(is_valid, norm_val, np.nan)
        tp["qh_valid"] = qh_valid
        tp["is_null"] = is_null.astype(np.int64)
        tp["is_sentinel"] = is_sentinel.astype(np.int64)
        tp["is_invalid_range"] = is_invalid_range.astype(np.int64)
        tp["is_unknown_unit"] = is_unknown_unit.astype(np.int64)
        tp["is_valid"] = is_valid.astype(np.int64)

        total_valid = int(is_valid.sum())
        total_null = int(is_null.sum())
        total_sentinel = int(is_sentinel.sum())
        total_invalid_range = int(is_invalid_range.sum())
        total_unknown_unit = int(is_unknown_unit.sum())

        # Track packets referencing unknown cells or unknown sources.
        known_set = set(known)
        in_cells_mask = tp["cell_id"].isin(cell_to_idx)
        unknown_cell_packets = int((~in_cells_mask).sum())
        tp_in = tp.loc[in_cells_mask].copy()
        tp_in["_cidx"] = tp_in["cell_id"].map(cell_to_idx).astype(np.int64)

        unk_src_mask = ~tp_in["source_id"].isin(known_set)
        if unk_src_mask.any():
            unknown_source_ids = set(tp_in.loc[unk_src_mask, "source_id"].unique().tolist())
            unk_counts = tp_in.loc[unk_src_mask].groupby("_cidx").size()
            unknown_source_counts[unk_counts.index.to_numpy(dtype=np.int64)] = unk_counts.to_numpy(dtype=np.int64)

        # Aggregate per known source deterministically.
        for src in known:
            p = f"thermal_{src.lower()}_"
            sub = tp_in.loc[tp_in["source_id"] == src]
            if sub.empty:
                continue

            # All-packet quality/count aggregates per cell.
            cell_grp = sub.groupby("_cidx", sort=True)
            cidxs = cell_grp.size().index.to_numpy(dtype=np.int64)
            cols[f"{p}present"][cidxs] = 1
            cols[f"{p}packet_count"][cidxs] = cell_grp.size().to_numpy(dtype=np.int64)
            cols[f"{p}valid_count"][cidxs] = cell_grp["is_valid"].sum().to_numpy(dtype=np.int64)
            cols[f"{p}null_count"][cidxs] = cell_grp["is_null"].sum().to_numpy(dtype=np.int64)
            cols[f"{p}sentinel_count"][cidxs] = cell_grp["is_sentinel"].sum().to_numpy(dtype=np.int64)
            cols[f"{p}invalid_range_count"][cidxs] = cell_grp["is_invalid_range"].sum().to_numpy(dtype=np.int64)
            cols[f"{p}unknown_unit_count"][cidxs] = cell_grp["is_unknown_unit"].sum().to_numpy(dtype=np.int64)

            # Event-level multiplicity across ALL packets at (cell, event_step).
            ev_all = sub.groupby(["_cidx", "event_step"], sort=True).size().rename("ev_pkt_count").reset_index()
            ev_all_cell = ev_all.groupby("_cidx", sort=True)["ev_pkt_count"]
            ev_cidxs = ev_all_cell.size().index.to_numpy(dtype=np.int64)
            uniq_ev = ev_all_cell.size().to_numpy(dtype=np.int64)
            max_mult = ev_all_cell.max().to_numpy(dtype=np.int64)
            cols[f"{p}unique_event_count"][ev_cidxs] = uniq_ev
            cols[f"{p}max_same_event_multiplicity"][ev_cidxs] = max_mult
            cols[f"{p}total_same_event_extra_packets"][ev_cidxs] = (
                cols[f"{p}packet_count"][ev_cidxs] - uniq_ev
            )

            # Valid measurements only for value/age/dispersion aggregates.
            valid_sub = sub.loc[sub["is_valid"] == 1].sort_values(
                ["_cidx", "event_step", "available_step", "packet_id"], kind="mergesort"
            )
            if valid_sub.empty:
                continue

            # All-valid quality hint median per cell.
            all_qh = valid_sub.groupby("_cidx", sort=True)["qh_valid"].median()
            cols[f"{p}all_valid_quality_hint_median"][all_qh.index.to_numpy(dtype=np.int64)] = (
                all_qh.to_numpy(dtype=np.float64)
            )

            # Aggregate distinct same-event packets cleanly.
            ev_valid = valid_sub.groupby(["_cidx", "event_step"], sort=True).agg(
                event_valid_value=("norm_val", "median"),
                event_valid_min=("norm_val", "min"),
                event_valid_max=("norm_val", "max"),
                event_valid_dispersion=("norm_val", lambda s: float(np.std(s.to_numpy(dtype=np.float64), ddof=0))),
                event_latency_min=("latency", "min"),
                event_latency_median=("latency", "median"),
                event_latency_max=("latency", "max"),
                event_qh_median=("qh_valid", "median"),
                event_qh_mean=("qh_valid", "mean"),
                event_valid_count=("norm_val", "size"),
            ).reset_index()
            ev_valid["event_valid_span"] = ev_valid["event_valid_max"] - ev_valid["event_valid_min"]
            ev_valid = ev_valid.merge(ev_all, on=["_cidx", "event_step"], how="left")
            ev_valid = ev_valid.sort_values(["_cidx", "event_step"], kind="mergesort").reset_index(drop=True)

            # History stats across valid events.
            hist_grp = ev_valid.groupby("_cidx", sort=True)
            h_idx = hist_grp["event_valid_value"].max().index.to_numpy(dtype=np.int64)
            cols[f"{p}history_valid_max"][h_idx] = hist_grp["event_valid_value"].max().to_numpy(dtype=np.float64)
            cols[f"{p}history_valid_median"][h_idx] = hist_grp["event_valid_value"].median().to_numpy(dtype=np.float64)

            # Latest valid event strictly by maximum event_step.
            latest = ev_valid.groupby("_cidx", sort=True).tail(1)
            l_idx = latest["_cidx"].to_numpy(dtype=np.int64)
            l_step = latest["event_step"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_value"][l_idx] = latest["event_valid_value"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_event_step"][l_idx] = l_step
            cols[f"{p}age_steps"][l_idx] = float(cutoff) - l_step
            cols[f"{p}latency_min_steps"][l_idx] = latest["event_latency_min"].to_numpy(dtype=np.float64)
            cols[f"{p}latency_median_steps"][l_idx] = latest["event_latency_median"].to_numpy(dtype=np.float64)
            cols[f"{p}latency_max_steps"][l_idx] = latest["event_latency_max"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_event_packet_count"][l_idx] = latest["ev_pkt_count"].to_numpy(dtype=np.int64)
            cols[f"{p}latest_event_dispersion"][l_idx] = latest["event_valid_dispersion"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_event_span"][l_idx] = latest["event_valid_span"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_quality_hint_median"][l_idx] = latest["event_qh_median"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_quality_hint_mean"][l_idx] = latest["event_qh_mean"].to_numpy(dtype=np.float64)
            cols[f"{p}latest_missing_flag"][l_idx] = 0

            # Recent trend (latest - previous valid event) where >= 2 valid events exist.
            ev_counts = hist_grp.size()
            multi_cidxs = ev_counts[ev_counts >= 2].index.to_numpy(dtype=np.int64)
            if len(multi_cidxs) > 0:
                tail2 = ev_valid.loc[ev_valid["_cidx"].isin(multi_cidxs)].groupby("_cidx", sort=True).tail(2)
                prev_vals = tail2.groupby("_cidx", sort=True).head(1)["event_valid_value"].to_numpy(dtype=np.float64)
                last_vals = tail2.groupby("_cidx", sort=True).tail(1)["event_valid_value"].to_numpy(dtype=np.float64)
                t_idx = tail2.groupby("_cidx", sort=True).tail(1)["_cidx"].to_numpy(dtype=np.int64)
                cols[f"{p}recent_valid_trend"][t_idx] = last_vals - prev_vals

    # Cross-source fusion across known sources (preserving source-specific columns above).
    n_src = len(known)
    latest_mat = np.column_stack([cols[f"thermal_{s.lower()}_latest_value"] for s in known])
    age_mat = np.column_stack([cols[f"thermal_{s.lower()}_age_steps"] for s in known])
    qh_mat = np.column_stack([cols[f"thermal_{s.lower()}_latest_quality_hint_median"] for s in known])
    hist_max_mat = np.column_stack([cols[f"thermal_{s.lower()}_history_valid_max"] for s in known])
    hist_med_mat = np.column_stack([cols[f"thermal_{s.lower()}_history_valid_median"] for s in known])
    disp_mat = np.column_stack([cols[f"thermal_{s.lower()}_latest_event_dispersion"] for s in known])
    present_mat = np.column_stack([cols[f"thermal_{s.lower()}_present"] for s in known])
    pkt_mat = np.column_stack([cols[f"thermal_{s.lower()}_packet_count"] for s in known])
    valid_mat = np.column_stack([cols[f"thermal_{s.lower()}_valid_count"] for s in known])
    invalid_mat = np.column_stack([
        cols[f"thermal_{s.lower()}_null_count"]
        + cols[f"thermal_{s.lower()}_sentinel_count"]
        + cols[f"thermal_{s.lower()}_invalid_range_count"]
        + cols[f"thermal_{s.lower()}_unknown_unit_count"]
        for s in known
    ])
    mult_mat = np.column_stack([cols[f"thermal_{s.lower()}_max_same_event_multiplicity"] for s in known])

    valid_latest_mask = np.isfinite(latest_mat)
    src_valid_count = valid_latest_mask.sum(axis=1).astype(np.int64)
    src_any_count = present_mat.sum(axis=1).astype(np.int64)

    latest_median = np.full(n_cells, np.nan, dtype=np.float64)
    latest_min = np.full(n_cells, np.nan, dtype=np.float64)
    latest_max = np.full(n_cells, np.nan, dtype=np.float64)
    latest_spread = np.full(n_cells, np.nan, dtype=np.float64)
    latest_mad = np.full(n_cells, np.nan, dtype=np.float64)
    conflict_score = np.full(n_cells, np.nan, dtype=np.float64)
    mean_qh = np.full(n_cells, np.nan, dtype=np.float64)
    newest_age = np.full(n_cells, np.nan, dtype=np.float64)
    oldest_age = np.full(n_cells, np.nan, dtype=np.float64)
    age_span = np.full(n_cells, np.nan, dtype=np.float64)
    hist_max_any = np.full(n_cells, np.nan, dtype=np.float64)
    hist_med_any = np.full(n_cells, np.nan, dtype=np.float64)
    max_within_disp = np.full(n_cells, np.nan, dtype=np.float64)

    has_any = src_valid_count >= 1
    if has_any.any():
        lm_any = latest_mat[has_any]
        am_any = age_mat[has_any]
        qm_any = qh_mat[has_any]
        hm_any = hist_max_mat[has_any]
        hmed_any = hist_med_mat[has_any]
        dm_any = disp_mat[has_any]

        med_vals = np.nanmedian(lm_any, axis=1)
        min_vals = np.nanmin(lm_any, axis=1)
        max_vals = np.nanmax(lm_any, axis=1)
        spread_vals = max_vals - min_vals
        mad_vals = np.nanmedian(np.abs(lm_any - med_vals[:, None]), axis=1)

        latest_median[has_any] = med_vals
        latest_min[has_any] = min_vals
        latest_max[has_any] = max_vals
        latest_spread[has_any] = spread_vals
        latest_mad[has_any] = mad_vals
        # Explicit inter-source conflict score: 0 when single source, range [0, 1] when >= 2 sources,
        # NaN when 0 valid sources (do not conflate missing observation with zero disagreement).
        conflict_score[has_any] = np.where(src_valid_count[has_any] >= 2, spread_vals, 0.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_qh[has_any] = np.nanmean(qm_any, axis=1)
            hist_max_any[has_any] = np.nanmax(hm_any, axis=1)
            hist_med_any[has_any] = np.nanmedian(hmed_any, axis=1)
            max_within_disp[has_any] = np.nanmax(dm_any, axis=1)

        min_a = np.nanmin(am_any, axis=1)
        max_a = np.nanmax(am_any, axis=1)
        newest_age[has_any] = min_a
        oldest_age[has_any] = max_a
        age_span[has_any] = max_a - min_a

    cols["thermal_source_count_any"] = src_any_count
    cols["thermal_source_count"] = src_valid_count
    cols["thermal_missing_source_count"] = (n_src - src_valid_count).astype(np.int64)
    cols["thermal_has_any_valid"] = has_any.astype(np.int64)
    cols["thermal_total_packet_count"] = pkt_mat.sum(axis=1).astype(np.int64)
    cols["thermal_total_valid_count"] = valid_mat.sum(axis=1).astype(np.int64)
    cols["thermal_total_invalid_count"] = invalid_mat.sum(axis=1).astype(np.int64)
    cols["thermal_unknown_source_packet_count"] = unknown_source_counts
    cols["thermal_latest_median"] = latest_median
    cols["thermal_latest_min"] = latest_min
    cols["thermal_latest_max"] = latest_max
    cols["thermal_latest_spread"] = latest_spread
    cols["thermal_latest_mad"] = latest_mad
    cols["thermal_conflict_score"] = conflict_score
    cols["thermal_latest_mean_quality_hint"] = mean_qh
    cols["thermal_history_max_any_source"] = hist_max_any
    cols["thermal_history_median_any_source"] = hist_med_any
    cols["thermal_history_latest_minus_max"] = latest_median - hist_max_any
    cols["thermal_within_event_max_dispersion"] = max_within_disp
    cols["thermal_observation_age_steps"] = newest_age
    cols["thermal_oldest_age_steps"] = oldest_age
    cols["thermal_age_span_steps"] = age_span
    cols["thermal_max_same_event_multiplicity_any"] = mult_mat.max(axis=1).astype(np.int64)

    df_out = pd.DataFrame({"cell_id": cells, **cols})
    meta = {
        "known_sources": list(known),
        "source_metadata": source_meta_records,
        "total_packets": total_packets,
        "total_valid_measurements": total_valid,
        "total_null_or_non_numeric": total_null,
        "total_sentinel_minus999": total_sentinel,
        "total_invalid_range_unclipped": total_invalid_range,
        "total_unknown_unit": total_unknown_unit,
        "total_invalid_quality_hint": total_invalid_quality_hint,
        "unknown_source_ids": sorted(unknown_source_ids),
        "unknown_cell_packets": unknown_cell_packets,
        "cells_with_any_valid_thermal": int(has_any.sum()),
        "cells_with_multi_source_thermal": int((src_valid_count >= 2).sum()),
        "quality_hint_policy": (
            "Retained as raw source quality indicator only; NOT treated as a calibrated "
            "reliability weight or probability."
        ),
    }
    return df_out, meta


# ---------------------------------------------------------------------------
# Weather station aggregation & spatial interpolation
# ---------------------------------------------------------------------------


def build_weather_features(
    weather_packets: pd.DataFrame,
    cell_coords_df: pd.DataFrame,
    cutoff_step: int,
    *,
    idw_k: int = 4,
    idw_power: float = 2.0,
    exact_eps_m: float = 1e-6,
    max_valid_wind_speed_ms: float | None = None,
    expected_scenario_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate per-station causal weather packets and interpolate to cells.

    Field-level validation is independent per variable so an invalid humidity or
    temperature does not discard a valid wind measurement on the same packet.
    Wind direction is always aggregated using downwind unit vectors:
        u_east  = -speed_ms * sin(deg_to_rad(wind_from_deg))
        v_north = -speed_ms * cos(deg_to_rad(wind_from_deg))
    Never reads quarantined `weather.csv`.
    """
    cutoff = _require_non_bool_int(cutoff_step, "cutoff_step")
    if idw_k < 1:
        raise BlackoutReplayError(f"idw_k must be >= 1; got {idw_k}")
    if idw_power <= 0 or not math.isfinite(idw_power):
        raise BlackoutReplayError(f"idw_power must be finite and > 0; got {idw_power}")
    if exact_eps_m < 0 or not math.isfinite(exact_eps_m):
        raise BlackoutReplayError(f"exact_eps_m must be finite and >= 0; got {exact_eps_m}")
    if max_valid_wind_speed_ms is not None and (
        not math.isfinite(max_valid_wind_speed_ms) or max_valid_wind_speed_ms <= 0
    ):
        raise BlackoutReplayError(
            f"max_valid_wind_speed_ms must be finite and > 0 or None; got {max_valid_wind_speed_ms}"
        )
    _assert_no_truth_columns(weather_packets, "weather_packets")
    _assert_causal_packets(
        weather_packets,
        cutoff,
        "weather_packets",
        expected_scenario_id=expected_scenario_id,
    )

    cells = cell_coords_df["cell_id"].astype(str).tolist()
    cx = cell_coords_df["x_m"].to_numpy(dtype=np.float64)
    cy = cell_coords_df["y_m"].to_numpy(dtype=np.float64)
    n_cells = len(cells)

    # Pre-allocate NaN/zero outputs so missing stations never fabricate wind values.
    out_cols: dict[str, np.ndarray] = {
        "weather_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_nearest_station_dist_m": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_observation_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_oldest_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_speed_ms": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_u_east_ms": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_v_north_ms": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_vector_speed_ms": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_from_deg": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_dir_resultant_length": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_dir_circular_dispersion": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_temp_c": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_humidity_pct": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_speed_spatial_std": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_temp_spatial_std": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_humidity_spatial_std": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_speed_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_wind_dir_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_wind_vec_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_temp_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_humidity_station_count": np.zeros(n_cells, dtype=np.int64),
        "weather_nearest_station_latency_median_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_speed_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_wind_dir_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_temp_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
        "weather_humidity_age_steps": np.full(n_cells, np.nan, dtype=np.float64),
    }

    meta: dict[str, Any] = {
        "total_packets": int(len(weather_packets)),
        "unique_stations_total": 0,
        "unique_stations_with_any_valid": 0,
        "same_event_extra_packets": 0,
        "station_event_max_multiplicity": 0,
        "station_event_max_speed_dispersion_ms": None,
        "station_event_max_temp_span_c": None,
        "station_event_max_humidity_span_pct": None,
        "invalid_counts": {
            "wind_speed_null_or_non_numeric": 0,
            "wind_speed_sentinel_minus999": 0,
            "wind_speed_negative": 0,
            "wind_speed_above_max_valid": 0,
            "wind_speed_unknown_unit": 0,
            "wind_dir_null_or_non_numeric": 0,
            "wind_dir_sentinel_minus999": 0,
            "wind_dir_out_of_range": 0,
            "temp_null_or_non_numeric": 0,
            "temp_sentinel_minus999": 0,
            "humidity_null_or_non_numeric": 0,
            "humidity_sentinel_minus999": 0,
            "humidity_out_of_range": 0,
        },
        "quality_warnings": {
            "wind_speed_extreme_above_40_ms": 0,
        },
        "station_dir_conflict_events": 0,
        "interpolation_method": f"inverse_distance_weighting(k={idw_k}, power={idw_power}, exact_eps_m={exact_eps_m})",
        "wind_convention": (
            "meteorological wind_from_deg (cw from North); downwind vector: "
            "u_east=-speed_ms*sin(rad), v_north=-speed_ms*cos(rad)"
        ),
    }

    if weather_packets.empty:
        return pd.DataFrame({"cell_id": cells, **out_cols}), meta

    wp = weather_packets.copy()
    wp["station_id"] = wp["station_id"].astype(str).str.strip()
    wp["event_step"] = pd.to_numeric(wp["event_step"], errors="raise").astype(np.int64)
    wp["available_step"] = pd.to_numeric(wp["available_step"], errors="raise").astype(np.int64)
    wp["latency"] = wp["available_step"] - wp["event_step"]
    wp["x_m"] = pd.to_numeric(wp["x_m"], errors="coerce")
    wp["y_m"] = pd.to_numeric(wp["y_m"], errors="coerce")

    if wp["x_m"].isna().any() or wp["y_m"].isna().any() or not np.isfinite(wp[["x_m", "y_m"]].to_numpy()).all():
        raise BlackoutReplayError("weather_packets contain null or non-finite station coordinates")

    # Enforce stable station coordinates per station_id.
    coord_spread = wp.groupby("station_id", sort=True)[["x_m", "y_m"]].nunique()
    bad_coords = coord_spread.gt(1).any(axis=1)
    if bad_coords.any():
        bad = coord_spread.index[bad_coords].tolist()[:5]
        raise BlackoutReplayError(f"weather_packets have conflicting coordinates for stations: {bad}")

    # Independent per-field validation (never blanket-drop rows).
    speed_raw = pd.to_numeric(wp["wind_speed"], errors="coerce").to_numpy(dtype=np.float64)
    speed_unit = wp["speed_unit"].astype(str).str.strip().str.lower()
    is_ms = speed_unit.eq("m/s").to_numpy()
    is_kmh = speed_unit.eq("km/h").to_numpy()
    speed_null = ~np.isfinite(speed_raw)
    speed_sentinel = np.isfinite(speed_raw) & (speed_raw == SENTINEL_VALUE)
    speed_unknown_unit = np.isfinite(speed_raw) & ~speed_sentinel & ~(is_ms | is_kmh)
    speed_neg = np.isfinite(speed_raw) & ~speed_sentinel & ~speed_unknown_unit & (speed_raw < 0.0)
    speed_ms_raw = np.full(len(wp), np.nan, dtype=np.float64)
    speed_conv_ok = np.isfinite(speed_raw) & ~speed_sentinel & ~speed_neg & ~speed_unknown_unit
    speed_ms_raw[speed_conv_ok & is_ms] = speed_raw[speed_conv_ok & is_ms]
    speed_ms_raw[speed_conv_ok & is_kmh] = speed_raw[speed_conv_ok & is_kmh] * KMH_TO_MS
    extreme_speed_count = int((np.isfinite(speed_ms_raw) & (speed_ms_raw > 40.0)).sum())
    if max_valid_wind_speed_ms is not None:
        speed_above_max = speed_conv_ok & (speed_ms_raw > max_valid_wind_speed_ms)
    else:
        speed_above_max = np.zeros(len(wp), dtype=bool)
    speed_valid = speed_conv_ok & ~speed_above_max
    speed_ms = np.where(speed_valid, speed_ms_raw, np.nan)

    dir_raw = pd.to_numeric(wp["wind_from_deg"], errors="coerce").to_numpy(dtype=np.float64)
    dir_null = ~np.isfinite(dir_raw)
    dir_sentinel = np.isfinite(dir_raw) & (dir_raw == SENTINEL_VALUE)
    dir_oor = np.isfinite(dir_raw) & ~dir_sentinel & ((dir_raw < 0.0) | (dir_raw >= 360.0))
    dir_valid = np.isfinite(dir_raw) & ~dir_sentinel & ~dir_oor
    dir_clean = np.where(dir_valid, dir_raw, np.nan)
    dir_u, dir_v = _downwind_unit_components(np.where(dir_valid, dir_clean, 0.0))
    dir_u = np.where(dir_valid, dir_u, np.nan)
    dir_v = np.where(dir_valid, dir_v, np.nan)
    vec_valid = speed_valid & dir_valid
    vec_u = np.where(vec_valid, speed_ms * dir_u, np.nan)
    vec_v = np.where(vec_valid, speed_ms * dir_v, np.nan)

    temp_raw = pd.to_numeric(wp["temp_c"], errors="coerce").to_numpy(dtype=np.float64)
    temp_null = ~np.isfinite(temp_raw)
    temp_sentinel = np.isfinite(temp_raw) & (temp_raw == SENTINEL_VALUE)
    temp_valid = np.isfinite(temp_raw) & ~temp_sentinel
    temp_clean = np.where(temp_valid, temp_raw, np.nan)

    hum_raw = pd.to_numeric(wp["humidity_pct"], errors="coerce").to_numpy(dtype=np.float64)
    hum_null = ~np.isfinite(hum_raw)
    hum_sentinel = np.isfinite(hum_raw) & (hum_raw == SENTINEL_VALUE)
    hum_oor = np.isfinite(hum_raw) & ~hum_sentinel & ((hum_raw < 0.0) | (hum_raw > 100.0))
    hum_valid = np.isfinite(hum_raw) & ~hum_sentinel & ~hum_oor
    hum_clean = np.where(hum_valid, hum_raw, np.nan)

    meta["invalid_counts"] = {
        "wind_speed_null_or_non_numeric": int(speed_null.sum()),
        "wind_speed_sentinel_minus999": int(speed_sentinel.sum()),
        "wind_speed_negative": int(speed_neg.sum()),
        "wind_speed_above_max_valid": int(speed_above_max.sum()),
        "wind_speed_unknown_unit": int(speed_unknown_unit.sum()),
        "wind_dir_null_or_non_numeric": int(dir_null.sum()),
        "wind_dir_sentinel_minus999": int(dir_sentinel.sum()),
        "wind_dir_out_of_range": int(dir_oor.sum()),
        "temp_null_or_non_numeric": int(temp_null.sum()),
        "temp_sentinel_minus999": int(temp_sentinel.sum()),
        "humidity_null_or_non_numeric": int(hum_null.sum()),
        "humidity_sentinel_minus999": int(hum_sentinel.sum()),
        "humidity_out_of_range": int(hum_oor.sum()),
    }
    meta["quality_warnings"] = {
        "wind_speed_extreme_above_40_ms": extreme_speed_count,
    }

    wp["speed_ms"] = speed_ms
    wp["dir_u"] = dir_u
    wp["dir_v"] = dir_v
    wp["vec_u"] = vec_u
    wp["vec_v"] = vec_v
    wp["temp_clean"] = temp_clean
    wp["hum_clean"] = hum_clean
    wp["any_valid"] = (speed_valid | dir_valid | temp_valid | hum_valid).astype(np.int64)

    # Same-(station_id, event_step) deterministic aggregation.
    wp = wp.sort_values(["station_id", "event_step", "available_step", "packet_id"], kind="mergesort")
    ev_rows: list[dict[str, Any]] = []
    dir_conflict_events = 0
    for (sid, estep), g in wp.groupby(["station_id", "event_step"], sort=True):
        dir_conflict = False
        du_m = _safe_mean(g["dir_u"].to_numpy(dtype=np.float64))
        dv_m = _safe_mean(g["dir_v"].to_numpy(dtype=np.float64))
        if np.isfinite(du_m) and np.isfinite(dv_m):
            r_len, _ = _unit_components_to_wind_from_deg(np.array([du_m]), np.array([dv_m]))
            r_val = float(r_len[0])
            if r_val < _CIRCULAR_EPS:
                # Opposite/cancelling bearings at the same station/event -> do not fabricate direction.
                dir_conflict_events += 1
                dir_conflict = True
                du_out, dv_out = float("nan"), float("nan")
            else:
                # Normalize to unit vector so event weighting is uniform across stations.
                du_out, dv_out = du_m / r_val, dv_m / r_val
        else:
            du_out, dv_out = float("nan"), float("nan")

        # Downwind velocity vector: never average cancelling opposite bearings into fake calm (0, 0).
        vec_u_vals = g["vec_u"].to_numpy(dtype=np.float64)
        vec_v_vals = g["vec_v"].to_numpy(dtype=np.float64)
        vec_ok = np.isfinite(vec_u_vals) & np.isfinite(vec_v_vals)
        if not vec_ok.any():
            vec_u_out, vec_v_out = float("nan"), float("nan")
        else:
            vu_m = float(np.mean(vec_u_vals[vec_ok]))
            vv_m = float(np.mean(vec_v_vals[vec_ok]))
            mean_vec_speed = float(np.mean(np.hypot(vec_u_vals[vec_ok], vec_v_vals[vec_ok])))
            vec_mag = float(np.hypot(vu_m, vv_m))
            if dir_conflict or (mean_vec_speed > _CIRCULAR_EPS and (vec_mag / mean_vec_speed) < _CIRCULAR_EPS):
                vec_u_out, vec_v_out = float("nan"), float("nan")
            else:
                vec_u_out, vec_v_out = vu_m, vv_m

        sp_vals = g["speed_ms"].to_numpy(dtype=np.float64)
        tp_vals = g["temp_clean"].to_numpy(dtype=np.float64)
        hm_vals = g["hum_clean"].to_numpy(dtype=np.float64)
        tp_fin = tp_vals[np.isfinite(tp_vals)]
        hm_fin = hm_vals[np.isfinite(hm_vals)]

        ev_rows.append({
            "station_id": str(sid),
            "event_step": int(estep),
            "x_m": float(g["x_m"].iloc[0]),
            "y_m": float(g["y_m"].iloc[0]),
            "packet_count": int(len(g)),
            "latency_median": float(g["latency"].median()),
            "speed_ms": _safe_median(sp_vals),
            "speed_dispersion_ms": _safe_pop_std(sp_vals),
            "dir_u": du_out,
            "dir_v": dv_out,
            "vec_u": vec_u_out,
            "vec_v": vec_v_out,
            "temp_c": _safe_median(tp_vals),
            "temp_span_c": float(tp_fin.max() - tp_fin.min()) if len(tp_fin) > 0 else float("nan"),
            "humidity_pct": _safe_median(hm_vals),
            "humidity_span_pct": float(hm_fin.max() - hm_fin.min()) if len(hm_fin) > 0 else float("nan"),
            "any_valid": int(g["any_valid"].max()),
        })

    ev_df = pd.DataFrame(ev_rows).sort_values(["station_id", "event_step"], kind="mergesort").reset_index(drop=True)
    meta["unique_stations_total"] = int(ev_df["station_id"].nunique())
    meta["same_event_extra_packets"] = int((ev_df["packet_count"] - 1).sum())
    meta["station_event_max_multiplicity"] = int(ev_df["packet_count"].max())
    sp_disp = ev_df["speed_dispersion_ms"].to_numpy(dtype=np.float64)
    tp_span = ev_df["temp_span_c"].to_numpy(dtype=np.float64)
    hm_span = ev_df["humidity_span_pct"].to_numpy(dtype=np.float64)
    meta["station_event_max_speed_dispersion_ms"] = float(np.nanmax(sp_disp)) if np.isfinite(sp_disp).any() else None
    meta["station_event_max_temp_span_c"] = float(np.nanmax(tp_span)) if np.isfinite(tp_span).any() else None
    meta["station_event_max_humidity_span_pct"] = float(np.nanmax(hm_span)) if np.isfinite(hm_span).any() else None
    meta["station_dir_conflict_events"] = dir_conflict_events

    # Latest valid observation per station, independently per variable.
    st_records: list[dict[str, Any]] = []
    for sid, g in ev_df.groupby("station_id", sort=True):
        def _latest_scalar(col: str) -> tuple[float, float]:
            vg = g.loc[np.isfinite(g[col].to_numpy(dtype=np.float64))]
            if vg.empty:
                return float("nan"), float("nan")
            row = vg.iloc[-1]
            return float(row[col]), float(cutoff - int(row["event_step"]))

        def _latest_pair(col_u: str, col_v: str) -> tuple[float, float, float]:
            arr_u = g[col_u].to_numpy(dtype=np.float64)
            arr_v = g[col_v].to_numpy(dtype=np.float64)
            vg = g.loc[np.isfinite(arr_u) & np.isfinite(arr_v)]
            if vg.empty:
                return float("nan"), float("nan"), float("nan")
            row = vg.iloc[-1]
            return float(row[col_u]), float(row[col_v]), float(cutoff - int(row["event_step"]))

        sp_v, sp_age = _latest_scalar("speed_ms")
        du_v, dv_v, dir_age = _latest_pair("dir_u", "dir_v")
        vu_v, vv_v, vec_age = _latest_pair("vec_u", "vec_v")
        tp_v, tp_age = _latest_scalar("temp_c")
        hm_v, hm_age = _latest_scalar("humidity_pct")

        any_vg = g.loc[g["any_valid"] == 1]
        if any_vg.empty:
            continue
        last_any = any_vg.iloc[-1]
        st_records.append({
            "station_id": str(sid),
            "x_m": float(last_any["x_m"]),
            "y_m": float(last_any["y_m"]),
            "age_steps": float(cutoff - int(last_any["event_step"])),
            "latency_median": float(last_any["latency_median"]),
            "speed_ms": sp_v,
            "speed_age": sp_age,
            "dir_u": du_v,
            "dir_v": dv_v,
            "dir_age": dir_age,
            "vec_u": vu_v,
            "vec_v": vv_v,
            "vec_age": vec_age,
            "temp_c": tp_v,
            "temp_age": tp_age,
            "humidity_pct": hm_v,
            "humidity_age": hm_age,
        })

    meta["unique_stations_with_any_valid"] = len(st_records)
    if not st_records:
        return pd.DataFrame({"cell_id": cells, **out_cols}), meta

    st_df = pd.DataFrame(st_records).sort_values("station_id", kind="mergesort").reset_index(drop=True)
    sx = st_df["x_m"].to_numpy(dtype=np.float64)
    sy = st_df["y_m"].to_numpy(dtype=np.float64)
    # Deterministic pairwise Euclidean distance matrix (n_cells x n_stations).
    dists_all = np.hypot(cx[:, None] - sx[None, :], cy[:, None] - sy[None, :])

    def _idw_select_weights(
        valid_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Select up to k nearest valid stations with exact-distance tie breaking by station_id."""
        idx_pool = np.nonzero(valid_mask)[0]
        n_pool = len(idx_pool)
        if n_pool == 0:
            return np.empty((n_cells, 0), dtype=np.int64), np.empty((n_cells, 0)), np.empty((n_cells, 0)), 0
        k_use = min(idw_k, n_pool)
        d_sub = dists_all[:, idx_pool]
        # Lexicographic sort guarantees deterministic tie-breaking by station_id order (idx_pool is sorted).
        order = np.argsort(d_sub, axis=1, kind="mergesort")[:, :k_use]
        row_arange = np.arange(n_cells)[:, None]
        sel_idx = idx_pool[order]
        sel_d = d_sub[row_arange, order]

        weights = np.zeros_like(sel_d, dtype=np.float64)
        exact_mask = sel_d <= exact_eps_m
        any_exact = exact_mask.any(axis=1)
        if any_exact.any():
            # Uniform average over all stations within exact_eps_m (no divide-by-zero).
            em = exact_mask[any_exact].astype(np.float64)
            weights[any_exact] = em / em.sum(axis=1, keepdims=True)
        non_exact = ~any_exact
        if non_exact.any():
            inv = np.power(sel_d[non_exact], -idw_power)
            weights[non_exact] = inv / inv.sum(axis=1, keepdims=True)
        return sel_idx, sel_d, weights, k_use

    # Overall station coverage, distance, and age across stations with ANY valid variable.
    any_idx, any_d, _, k_any = _idw_select_weights(np.ones(len(st_df), dtype=bool))
    out_cols["weather_station_count"][:] = k_any
    out_cols["weather_nearest_station_dist_m"] = any_d[:, 0]
    ages_sel = st_df["age_steps"].to_numpy(dtype=np.float64)[any_idx]
    out_cols["weather_observation_age_steps"] = np.min(ages_sel, axis=1)
    out_cols["weather_oldest_age_steps"] = np.max(ages_sel, axis=1)
    out_cols["weather_nearest_station_latency_median_steps"] = (
        st_df["latency_median"].to_numpy(dtype=np.float64)[any_idx[:, 0]]
    )

    # Scalar variables interpolated independently.
    for col_src, col_val, col_std, col_cnt, col_age, age_src in (
        ("speed_ms", "weather_wind_speed_ms", "weather_wind_speed_spatial_std", "weather_wind_speed_station_count", "weather_wind_speed_age_steps", "speed_age"),
        ("temp_c", "weather_temp_c", "weather_temp_spatial_std", "weather_temp_station_count", "weather_temp_age_steps", "temp_age"),
        ("humidity_pct", "weather_humidity_pct", "weather_humidity_spatial_std", "weather_humidity_station_count", "weather_humidity_age_steps", "humidity_age"),
    ):
        arr = st_df[col_src].to_numpy(dtype=np.float64)
        age_arr = st_df[age_src].to_numpy(dtype=np.float64)
        v_idx, _, w, k_use = _idw_select_weights(np.isfinite(arr))
        if k_use > 0:
            vals = arr[v_idx]
            out_cols[col_val] = np.sum(w * vals, axis=1)
            out_cols[col_std] = np.std(vals, axis=1, ddof=0) if k_use >= 2 else np.zeros(n_cells, dtype=np.float64)
            out_cols[col_cnt][:] = k_use
            out_cols[col_age] = np.min(age_arr[v_idx], axis=1)

    # Circular unit-direction interpolation.
    du_arr = st_df["dir_u"].to_numpy(dtype=np.float64)
    dv_arr = st_df["dir_v"].to_numpy(dtype=np.float64)
    d_age_arr = st_df["dir_age"].to_numpy(dtype=np.float64)
    d_idx, _, d_w, k_dir = _idw_select_weights(np.isfinite(du_arr) & np.isfinite(dv_arr))
    if k_dir > 0:
        wu = np.sum(d_w * du_arr[d_idx], axis=1)
        wv = np.sum(d_w * dv_arr[d_idx], axis=1)
        r_len, from_deg = _unit_components_to_wind_from_deg(wu, wv)
        out_cols["weather_wind_from_deg"] = from_deg
        out_cols["weather_wind_dir_resultant_length"] = r_len
        out_cols["weather_wind_dir_circular_dispersion"] = 1.0 - np.clip(r_len, 0.0, 1.0)
        out_cols["weather_wind_dir_station_count"][:] = k_dir
        out_cols["weather_wind_dir_age_steps"] = np.min(d_age_arr[d_idx], axis=1)

    # Downwind velocity vector interpolation (speed_ms * unit direction).
    vu_arr = st_df["vec_u"].to_numpy(dtype=np.float64)
    vv_arr = st_df["vec_v"].to_numpy(dtype=np.float64)
    v_idx, _, v_w, k_vec = _idw_select_weights(np.isfinite(vu_arr) & np.isfinite(vv_arr))
    if k_vec > 0:
        ivu = np.sum(v_w * vu_arr[v_idx], axis=1)
        ivv = np.sum(v_w * vv_arr[v_idx], axis=1)
        out_cols["weather_wind_u_east_ms"] = ivu
        out_cols["weather_wind_v_north_ms"] = ivv
        out_cols["weather_wind_vector_speed_ms"] = np.hypot(ivu, ivv)
        out_cols["weather_wind_vec_station_count"][:] = k_vec

    return pd.DataFrame({"cell_id": cells, **out_cols}), meta


# ---------------------------------------------------------------------------
# Spatial observation context (observations ONLY; never truth/labels)
# ---------------------------------------------------------------------------


def build_spatial_observation_context(
    features_df: pd.DataFrame,
    *,
    grid_side: int = DEFAULT_GRID_SIDE,
    connectivity: int = 8,
    recent_window_steps: int = 6,
) -> pd.DataFrame:
    """Compute local neighbourhood summaries strictly from observation columns.

    Uses in-bounds neighbours only (no wrap-around, no zero-padding). Never
    reads labels, burnable truth, or simulator fire masks.
    """
    _assert_no_truth_columns(features_df, "spatial_context_input")
    if connectivity not in (4, 8):
        raise BlackoutReplayError(f"connectivity must be 4 or 8; got {connectivity}")
    if recent_window_steps < 0:
        raise BlackoutReplayError(f"recent_window_steps must be >= 0; got {recent_window_steps}")

    ar = features_df["array_row"].to_numpy(dtype=np.int64)
    ac = features_df["array_col"].to_numpy(dtype=np.int64)
    if len(ar) > 0:
        if (ar < 0).any() or (ar >= grid_side).any() or (ac < 0).any() or (ac >= grid_side).any():
            raise BlackoutReplayError(
                f"spatial_context array_row/array_col out of bounds for grid_side={grid_side}"
            )
        flat_idx = ar * grid_side + ac
        if len(np.unique(flat_idx)) != len(flat_idx):
            raise BlackoutReplayError("spatial_context input contains duplicate (array_row, array_col) coordinates")
    shape = (grid_side, grid_side)

    def _to_grid(col: str, fill: float = np.nan) -> np.ndarray:
        g = np.full(shape, fill, dtype=np.float64)
        g[ar, ac] = features_df[col].to_numpy(dtype=np.float64)
        return g

    src_cnt_g = _to_grid("thermal_source_count", 0.0)
    age_g = _to_grid("thermal_observation_age_steps", np.nan)
    med_g = _to_grid("thermal_latest_median", np.nan)
    max_g = _to_grid("thermal_latest_max", np.nan)
    hist_g = _to_grid("thermal_history_max_any_source", np.nan)

    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

    k = len(offsets)
    in_bounds_stack = np.zeros((k, *shape), dtype=bool)
    any_stack = np.zeros((k, *shape), dtype=bool)
    recent_stack = np.zeros((k, *shape), dtype=bool)
    hist_any_stack = np.zeros((k, *shape), dtype=bool)
    med_stack = np.full((k, *shape), np.nan, dtype=np.float64)
    max_stack = np.full((k, *shape), np.nan, dtype=np.float64)
    hist_stack = np.full((k, *shape), np.nan, dtype=np.float64)
    age_stack = np.full((k, *shape), np.nan, dtype=np.float64)

    for i, (dr, dc) in enumerate(offsets):
        r_dst_0 = max(0, dr)
        r_dst_1 = min(grid_side, grid_side + dr)
        c_dst_0 = max(0, dc)
        c_dst_1 = min(grid_side, grid_side + dc)
        r_src_0 = r_dst_0 - dr
        r_src_1 = r_dst_1 - dr
        c_src_0 = c_dst_0 - dc
        c_src_1 = c_dst_1 - dc

        in_bounds_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = True
        sc = src_cnt_g[r_src_0:r_src_1, c_src_0:c_src_1]
        ag = age_g[r_src_0:r_src_1, c_src_0:c_src_1]
        md = med_g[r_src_0:r_src_1, c_src_0:c_src_1]
        mx = max_g[r_src_0:r_src_1, c_src_0:c_src_1]
        hm = hist_g[r_src_0:r_src_1, c_src_0:c_src_1]

        any_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = sc > 0
        recent_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = (sc > 0) & np.isfinite(ag) & (ag <= recent_window_steps)
        hist_any_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = np.isfinite(hm)
        med_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = md
        max_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = mx
        hist_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = hm
        age_stack[i, r_dst_0:r_dst_1, c_dst_0:c_dst_1] = ag

    nb_count = in_bounds_stack.sum(axis=0).astype(np.int64)
    nb_any = any_stack.sum(axis=0).astype(np.int64)
    nb_recent = recent_stack.sum(axis=0).astype(np.int64)
    nb_hist_any = hist_any_stack.sum(axis=0).astype(np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nb_med = np.nanmedian(med_stack, axis=0)
        nb_max = np.nanmax(max_stack, axis=0)
        nb_std = np.nanstd(med_stack, axis=0, ddof=0)
        nb_hist_max = np.nanmax(hist_stack, axis=0)
        nb_age_min = np.nanmin(age_stack, axis=0)

    return pd.DataFrame({
        "cell_id": features_df["cell_id"].to_numpy(),
        "obs_neighbor_count": nb_count[ar, ac],
        "obs_neighbor_thermal_any_count": nb_any[ar, ac],
        "obs_neighbor_thermal_recent_count": nb_recent[ar, ac],
        "obs_neighbor_thermal_recent_frac": nb_recent[ar, ac] / np.maximum(1, nb_count[ar, ac]),
        "obs_neighbor_thermal_history_any_count": nb_hist_any[ar, ac],
        "obs_neighbor_thermal_median": nb_med[ar, ac],
        "obs_neighbor_thermal_max": nb_max[ar, ac],
        "obs_neighbor_thermal_std": nb_std[ar, ac],
        "obs_neighbor_thermal_history_max": nb_hist_max[ar, ac],
        "obs_neighbor_thermal_age_min": nb_age_min[ar, ac],
    })


# ---------------------------------------------------------------------------
# Public snapshot -> feature table entry points
# ---------------------------------------------------------------------------


def _validate_snapshot_type(snapshot: Any) -> BlackoutObservationSnapshot:
    if not isinstance(snapshot, BlackoutObservationSnapshot):
        raise TypeError(
            "Feature extraction accepts BlackoutObservationSnapshot only; "
            f"got {type(snapshot).__name__} (truth bundles are strictly prohibited)."
        )
    return snapshot


def _select_model_feature_columns(df: pd.DataFrame) -> tuple[str, ...]:
    excluded = METADATA_ONLY_COLUMNS | FORBIDDEN_TARGET_COLUMNS
    return tuple(c for c in df.columns if c not in excluded)


def build_blackout_feature_table(
    snapshot: BlackoutObservationSnapshot,
    *,
    config: BlackoutFeatureConfig | None = None,
) -> BlackoutFeatureTable:
    """Build a deterministic current-state feature table from one observation snapshot.

    Pure transformation of `BlackoutObservationSnapshot` (observations + static
    terrain/source metadata). Never reads calibration truth or quarantined streams.
    """
    snap = _validate_snapshot_type(snapshot)
    cfg = config or BlackoutFeatureConfig()

    terrain_df, terrain_meta = normalize_blackout_terrain(
        snap.terrain,
        expected_grid_side=cfg.expected_grid_side,
        expected_spacing_m=cfg.expected_spacing_m,
        non_burnable_land_covers=cfg.non_burnable_land_covers,
        derive_slope_aspect=cfg.derive_slope_aspect,
    )
    cell_ids = terrain_df["cell_id"].tolist()

    thermal_df, thermal_meta = build_thermal_features(
        snap.thermal_packets,
        snap.sensor_sources,
        cell_ids,
        snap.cutoff_step,
        known_sources=cfg.known_thermal_sources,
        expected_scenario_id=snap.scenario_id,
    )
    weather_df, weather_meta = build_weather_features(
        snap.weather_packets,
        terrain_df[["cell_id", "x_m", "y_m"]],
        snap.cutoff_step,
        idw_k=cfg.weather_idw_k,
        idw_power=cfg.weather_idw_power,
        exact_eps_m=cfg.weather_idw_exact_eps_m,
        max_valid_wind_speed_ms=cfg.max_valid_wind_speed_ms,
        expected_scenario_id=snap.scenario_id,
    )

    merged = (
        terrain_df
        .merge(thermal_df, on="cell_id", how="inner", validate="one_to_one")
        .merge(weather_df, on="cell_id", how="inner", validate="one_to_one")
    )
    spatial_df = build_spatial_observation_context(
        merged,
        grid_side=cfg.expected_grid_side,
        connectivity=cfg.neighbor_connectivity,
        recent_window_steps=cfg.recent_thermal_window_steps,
    )
    merged = merged.merge(spatial_df, on="cell_id", how="inner", validate="one_to_one")
    merged.insert(0, "cutoff_step", int(snap.cutoff_step))
    merged.insert(0, "scenario_id", str(snap.scenario_id))
    merged = merged.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)

    _assert_no_truth_columns(merged, "blackout_feature_table")
    feature_cols = _select_model_feature_columns(merged)
    table_sha = sha256_frame(merged, KEY_COLUMNS)
    provenance_id = hashlib.sha256(
        f"{BLACKOUT_FEATURE_SCHEMA_VERSION}|{snap.scenario_id}|{snap.cutoff_step}|"
        f"{snap.thermal_asof_sha256}|{snap.weather_asof_sha256}|{snap.terrain_sha256}|{table_sha}".encode("utf-8")
    ).hexdigest()

    provenance: dict[str, Any] = {
        "schema_version": BLACKOUT_FEATURE_SCHEMA_VERSION,
        "scenario_id": str(snap.scenario_id),
        "cutoff_step": int(snap.cutoff_step),
        "cutoff_minute": int(snap.cutoff_minute),
        "rows": int(len(merged)),
        "feature_count": len(feature_cols),
        "thermal_asof_sha256": snap.thermal_asof_sha256,
        "weather_asof_sha256": snap.weather_asof_sha256,
        "terrain_sha256": snap.terrain_sha256,
        "table_sha256": table_sha,
        "replay_provenance_id": provenance_id,
        "config": cfg.to_dict(),
        "terrain": terrain_meta,
        "thermal": thermal_meta,
        "weather": weather_meta,
        "spatial_context": {
            "connectivity": cfg.neighbor_connectivity,
            "recent_thermal_window_steps": cfg.recent_thermal_window_steps,
            "edge_policy": "in-bounds neighbours only (no wrap-around, no zero-padding)",
            "truth_free": True,
        },
        "quarantined_streams_used": [],
    }
    return BlackoutFeatureTable(
        _features=merged,
        feature_columns=feature_cols,
        schema_version=BLACKOUT_FEATURE_SCHEMA_VERSION,
        table_sha256=table_sha,
        provenance=provenance,
    )


def build_blackout_feature_tables(
    snapshots: Sequence[BlackoutObservationSnapshot],
    *,
    config: BlackoutFeatureConfig | None = None,
) -> BlackoutFeatureTable:
    """Build and stack deterministic feature tables across multiple replay snapshots."""
    if not snapshots:
        raise BlackoutReplayError("snapshots must be non-empty")
    cfg = config or BlackoutFeatureConfig()
    tables = [build_blackout_feature_table(s, config=cfg) for s in snapshots]
    frames = [t.features for t in tables]
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(list(KEY_COLUMNS)).any():
        raise BlackoutReplayError("Combined feature tables contain duplicate (scenario_id, cutoff_step, cell_id) keys")
    combined = combined.sort_values(list(KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    _assert_no_truth_columns(combined, "blackout_feature_tables")

    feature_cols = _select_model_feature_columns(combined)
    table_sha = sha256_frame(combined, KEY_COLUMNS)
    prov_ids = [t.provenance["replay_provenance_id"] for t in tables]
    combined_prov_id = hashlib.sha256("|".join(sorted(prov_ids)).encode("utf-8")).hexdigest()

    provenance: dict[str, Any] = {
        "schema_version": BLACKOUT_FEATURE_SCHEMA_VERSION,
        "scenario_ids": sorted(combined["scenario_id"].astype(str).unique().tolist()),
        "cutoff_steps": [int(x) for x in sorted(combined["cutoff_step"].unique().tolist())],
        "rows": int(len(combined)),
        "feature_count": len(feature_cols),
        "table_sha256": table_sha,
        "replay_provenance_id": combined_prov_id,
        "config": cfg.to_dict(),
        "snapshots": [t.provenance for t in tables],
        "quarantined_streams_used": [],
    }
    return BlackoutFeatureTable(
        _features=combined,
        feature_columns=feature_cols,
        schema_version=BLACKOUT_FEATURE_SCHEMA_VERSION,
        table_sha256=table_sha,
        provenance=provenance,
    )


__all__ = [
    "BLACKOUT_FEATURE_SCHEMA_VERSION",
    "FEET_TO_METRES",
    "FORBIDDEN_TARGET_COLUMNS",
    "KEY_COLUMNS",
    "KMH_TO_MS",
    "KNOWN_LAND_COVER_CLASSES",
    "KNOWN_THERMAL_SOURCES",
    "METADATA_ONLY_COLUMNS",
    "NON_BURNABLE_LAND_COVERS",
    "SENTINEL_VALUE",
    "BlackoutFeatureConfig",
    "BlackoutFeatureTable",
    "build_blackout_feature_table",
    "build_blackout_feature_tables",
    "build_spatial_observation_context",
    "build_thermal_features",
    "build_weather_features",
    "normalize_blackout_terrain",
]

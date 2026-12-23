"""FIRELINE THE BLACKOUT: CAL01 causal observation replay and truth-isolated audit.

Integrates the CAL01 causal replay harness into FIRELINE's existing data package
without modifying simulation, checkpoint, controller, optimization, or frontend
modules. This module establishes causal observation replay and evaluation-only
truth separation only; it does NOT reconstruct hidden fire state, train a
forecasting model, or claim THE BLACKOUT mission is solved.

Strict replay contract:
    scenario_id == requested scenario
    0 <= event_step <= available_step <= cutoff_step

Strict separation of concerns:
    - Observation loading/replay (`load_blackout_observation_dataset`,
      `replay_cal01_observations`) NEVER reads `calibration_truth.csv` and NEVER
      exposes truth labels inside observation snapshots or replay folders.
    - `weather.csv` is quarantined and excluded from strict causal replay until
      scenario_id/event_step/available_step alignment is established.
    - `historical_transitions.csv` is quarantined as a separate supervised
      model-development dataset (must be split by grouped `scenario_id`).
    - `calibration_truth.csv` is loaded exclusively through
      `load_blackout_calibration_truth` into `BlackoutTruthBundle` for
      evaluation only.

Raw observation values (missing/NaN, `-999` sentinels, out-of-range readings,
mixed units) are preserved verbatim in observation snapshots and reported in
data-quality summaries; values are never silently imputed to zero or clipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from fireline.contracts.validation import DatasetValidationError

CAL01_SCENARIO_ID = "CAL01"
CAL01_EXPECTED_CUTOFF_STEPS: tuple[int, ...] = (18, 30, 42, 54, 66)
DEFAULT_TRUTH_END_STEP = 72
DEFAULT_STEP_MINUTES = 10
DEFAULT_GRID_SIDE = 64
DEFAULT_GRID_SPACING_M = 100.0
REPLAY_MODULE_VERSION = "0.2.0"

OBSERVATION_REQUIRED_FILES: tuple[str, ...] = (
    "checkpoints.csv",
    "scenario_catalog.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
    "sensor_sources.csv",
    "terrain.csv",
    "resources.csv",
)

QUARANTINED_FILES: tuple[str, ...] = (
    "historical_transitions.csv",
    "weather.csv",
)

TRUTH_FILE = "calibration_truth.csv"

REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "checkpoints.csv": frozenset({
        "scenario_id", "cutoff_step", "cutoff_minute",
        "forecast_horizon_steps_1", "forecast_horizon_steps_2",
    }),
    "scenario_catalog.csv": frozenset({
        "scenario_id", "split", "initial_step", "last_truth_step",
        "initial_ignition_cell",
    }),
    "calibration_truth.csv": frozenset({
        "scenario_id", "cutoff_step", "cell_id", "burning_now",
        "affected_now", "new_affected_3", "new_affected_6", "burnable",
    }),
    "thermal_packets.csv": frozenset({
        "scenario_id", "packet_id", "source_id", "cell_id", "event_step",
        "available_step", "thermal_value", "thermal_unit", "quality_hint",
    }),
    "weather_packets.csv": frozenset({
        "scenario_id", "packet_id", "station_id", "event_step",
        "available_step", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct",
    }),
    "terrain.csv": frozenset({
        "cell_id", "x_m", "y_m", "elevation", "elevation_unit",
        "fuel_density", "fuel_moisture", "land_cover",
    }),
    "sensor_sources.csv": frozenset({
        "source_id", "sensor_type", "thermal_units", "description",
    }),
    "resources.csv": frozenset({
        "unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min",
    }),
    "historical_transitions.csv": frozenset({
        "scenario_id", "fuel_density", "moisture", "slope_deg",
        "wind_toward_target_ms", "distance_m", "ignited_next_step",
    }),
    "weather.csv": frozenset({
        "station_id", "hour", "x_m", "y_m", "wind_speed", "speed_unit",
        "wind_from_deg", "temp_c", "humidity_pct",
    }),
}

TRUTH_BINARY_COLUMNS: tuple[str, ...] = (
    "burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable",
)
TRUTH_LABEL_COLUMNS: frozenset[str] = frozenset(TRUTH_BINARY_COLUMNS)

PREDICTION_COLUMNS: dict[str, str] = {
    "p_burning_now": "burning_now",
    "p_affected_now": "affected_now",
    "p_new_affected_3": "new_affected_3",
    "p_new_affected_6": "new_affected_6",
}
PREDICTION_REQUIRED: frozenset[str] = frozenset(
    {"scenario_id", "cutoff_step", "cell_id", *PREDICTION_COLUMNS}
)

WEATHER_CSV_EXCLUSION_REASON = (
    "excluded_from_strict_causal_replay: weather.csv lacks scenario_id, event_step, "
    "and available_step alignment"
)
HISTORICAL_TRANSITIONS_EXCLUSION_REASON = (
    "model_development_only: historical_transitions.csv is a separate supervised "
    "transition dataset, not an observation stream; split by grouped scenario_id"
)
TARGET_COVERAGE_LIMITATION = (
    "Supplied CAL01 truth directly labels burning_now, affected_now, "
    "new_affected_3, and new_affected_6 only. Future active-burning and future "
    "cumulative-affected labels at +3/+6 steps are not directly supplied."
)
SCOPE_DISCLAIMER = (
    "This module establishes causal observation replay, data-quality reporting, "
    "reproducibility provenance, and truth isolation only. It does not reconstruct "
    "hidden fire state, train a forecasting model, or solve THE BLACKOUT."
)


class BlackoutReplayError(DatasetValidationError):
    """Raised when a BLACKOUT dataset or replay violates a hard contract."""


# ---------------------------------------------------------------------------
# Public immutable data containers (strict truth isolation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlackoutExcludedStreams:
    """Quarantined datasets that must never enter strict causal packet replay."""

    _historical_transitions: pd.DataFrame
    _legacy_weather: pd.DataFrame
    historical_transitions_summary: dict[str, Any]
    legacy_weather_summary: dict[str, Any]
    historical_transitions_reason: str = HISTORICAL_TRANSITIONS_EXCLUSION_REASON
    legacy_weather_reason: str = WEATHER_CSV_EXCLUSION_REASON
    excluded_from_causal_replay: bool = True

    @property
    def historical_transitions(self) -> pd.DataFrame:
        return self._historical_transitions.copy(deep=True)

    @property
    def legacy_weather(self) -> pd.DataFrame:
        return self._legacy_weather.copy(deep=True)


@dataclass(frozen=True)
class BlackoutObservationDataset:
    """Validated non-truth BLACKOUT inputs with quarantined streams separated.

    This container never loads or holds `calibration_truth.csv`.
    """

    data_dir: Path
    _checkpoints: pd.DataFrame
    _scenario_catalog: pd.DataFrame
    _thermal_packets: pd.DataFrame
    _weather_packets: pd.DataFrame
    _sensor_sources: pd.DataFrame
    _terrain: pd.DataFrame
    _resources: pd.DataFrame
    excluded_streams: BlackoutExcludedStreams
    terrain_report: dict[str, Any]
    thermal_packet_identity: dict[str, int]
    weather_packet_identity: dict[str, int]
    thermal_time: dict[str, Any]
    weather_time: dict[str, Any]
    sensor_sources_report: dict[str, Any]
    resources_report: dict[str, Any]
    input_sha256: dict[str, str]

    @property
    def checkpoints(self) -> pd.DataFrame:
        return self._checkpoints.copy(deep=True)

    @property
    def scenario_catalog(self) -> pd.DataFrame:
        return self._scenario_catalog.copy(deep=True)

    @property
    def thermal_packets(self) -> pd.DataFrame:
        return self._thermal_packets.copy(deep=True)

    @property
    def weather_packets(self) -> pd.DataFrame:
        return self._weather_packets.copy(deep=True)

    @property
    def sensor_sources(self) -> pd.DataFrame:
        return self._sensor_sources.copy(deep=True)

    @property
    def terrain(self) -> pd.DataFrame:
        return self._terrain.copy(deep=True)

    @property
    def resources(self) -> pd.DataFrame:
        return self._resources.copy(deep=True)


@dataclass(frozen=True)
class BlackoutObservationSnapshot:
    """Strictly causal observation snapshot for one scenario checkpoint.

    Contains NO calibration truth labels, NO `weather.csv` rows, and NO
    `historical_transitions.csv` rows. All getters return defensive copies.
    """

    scenario_id: str
    cutoff_step: int
    cutoff_minute: int
    _thermal_packets: pd.DataFrame
    _weather_packets: pd.DataFrame
    _sensor_sources: pd.DataFrame
    _terrain: pd.DataFrame
    _resources: pd.DataFrame
    eligible_thermal: int
    eligible_weather: int
    thermal_late_measurements_not_yet_available: int
    weather_late_measurements_not_yet_available: int
    thermal_future_event_packets: int
    weather_future_event_packets: int
    thermal_quality: dict[str, Any]
    weather_quality: dict[str, Any]
    thermal_asof_sha256: str
    weather_asof_sha256: str
    terrain_sha256: str

    @property
    def thermal_packets(self) -> pd.DataFrame:
        return self._thermal_packets.copy(deep=True)

    @property
    def weather_packets(self) -> pd.DataFrame:
        return self._weather_packets.copy(deep=True)

    @property
    def sensor_sources(self) -> pd.DataFrame:
        return self._sensor_sources.copy(deep=True)

    @property
    def terrain(self) -> pd.DataFrame:
        return self._terrain.copy(deep=True)

    @property
    def resources(self) -> pd.DataFrame:
        return self._resources.copy(deep=True)


@dataclass(frozen=True)
class BlackoutTruthBundle:
    """Evaluation-only container for `calibration_truth.csv`.

    Never pass this object into observation replay, feature extraction, or
    inference components.
    """

    scenario_id: str
    cutoff_steps: tuple[int, ...]
    _truth: pd.DataFrame
    summary: dict[str, Any]
    truth_file_sha256: str
    evaluation_only: bool = True

    def __post_init__(self) -> None:
        if self.evaluation_only is not True:
            raise BlackoutReplayError("BlackoutTruthBundle must remain evaluation_only=True")

    @property
    def truth(self) -> pd.DataFrame:
        return self._truth.copy(deep=True)


@dataclass(frozen=True)
class BlackoutReproducibilityMetadata:
    """Reproducibility, quality, and provenance metadata for observation replay.

    Intentionally excludes calibration truth labels.
    """

    module: str
    module_version: str
    scenario_id: str
    data_dir: str
    output_dir: str | None
    hard_checks_passed: bool
    terrain: dict[str, Any]
    thermal_packet_identity: dict[str, int]
    weather_packet_identity: dict[str, int]
    thermal_time: dict[str, Any]
    weather_time: dict[str, Any]
    sensor_sources: dict[str, Any]
    resources: dict[str, Any]
    excluded_streams: dict[str, Any]
    replays: tuple[dict[str, Any], ...]
    input_sha256: dict[str, str]
    design_warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "module_version": self.module_version,
            "scenario_id": self.scenario_id,
            "data_dir": self.data_dir,
            "output_dir": self.output_dir,
            "hard_checks_passed": self.hard_checks_passed,
            "terrain": self.terrain,
            "thermal_packet_identity": self.thermal_packet_identity,
            "weather_packet_identity": self.weather_packet_identity,
            "thermal_time": self.thermal_time,
            "weather_time": self.weather_time,
            "sensor_sources": self.sensor_sources,
            "resources": self.resources,
            "excluded_streams": self.excluded_streams,
            "replays": list(self.replays),
            "input_sha256": dict(self.input_sha256),
            "design_warnings": list(self.design_warnings),
        }


@dataclass(frozen=True)
class BlackoutReplayResult:
    """Result of observation-only CAL01 causal replay (contains NO truth)."""

    snapshots: tuple[BlackoutObservationSnapshot, ...]
    metadata: BlackoutReproducibilityMetadata


# ---------------------------------------------------------------------------
# Hashing and CSV reading helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame, sort_by: list[str] | tuple[str, ...]) -> str:
    """Stable SHA-256 digest over column names and canonical CSV bytes."""
    ordered = df.sort_values(list(sort_by), kind="mergesort").reset_index(drop=True)
    payload = ordered.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


CORE_REFERENCE_SUBDIR = "core_reference"


def _resolve_input_csv_path(data_dir: Path, filename: str) -> Path:
    """Resolve a BLACKOUT CSV from either flattened root or nested `core_reference/` layout."""
    root_path = data_dir / filename
    nested_path = data_dir / CORE_REFERENCE_SUBDIR / filename
    root_exists = root_path.is_file()
    nested_exists = nested_path.is_file()
    if root_exists and nested_exists:
        if sha256_file(root_path) != sha256_file(nested_path):
            raise BlackoutReplayError(
                f"Ambiguous input {filename}: present in both {root_path} and {nested_path} with different contents"
            )
        return root_path
    if root_exists:
        return root_path
    if nested_exists:
        return nested_path
    raise BlackoutReplayError(f"Missing required input: {root_path} (also checked {nested_path})")


def _read_required_csv(data_dir: Path, filename: str) -> tuple[pd.DataFrame, str]:
    required = REQUIRED_COLUMNS[filename]
    path = _resolve_input_csv_path(data_dir, filename)
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise BlackoutReplayError(f"Failed to parse CSV {path}: {exc}") from exc
    missing = required - set(frame.columns)
    if missing:
        raise BlackoutReplayError(f"{filename} missing required columns: {sorted(missing)}")
    return frame, sha256_file(path)


def _require_non_bool_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise BlackoutReplayError(f"{label} must be an integer; got {value!r}")
    return int(value)


def _parse_integer_step_series(series: pd.Series, label: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise BlackoutReplayError(f"{label} contains null, non-numeric, or non-finite steps")
    values = numeric.to_numpy(dtype=float)
    if not np.all(np.floor(values) == values):
        raise BlackoutReplayError(f"{label} contains non-integer step values")
    if (values < 0).any():
        raise BlackoutReplayError(f"{label} contains negative step values")
    return numeric.astype(np.int64)


def _assert_non_empty_string_column(df: pd.DataFrame, col: str, filename: str) -> None:
    if df[col].isna().any():
        raise BlackoutReplayError(f"{filename} contains null {col} values")
    stripped = df[col].astype(str).str.strip()
    if (stripped == "").any():
        raise BlackoutReplayError(f"{filename} contains blank {col} values")


def _assert_binary(df: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    for col in columns:
        if df[col].isna().any():
            raise BlackoutReplayError(f"{label}.{col} contains null labels")
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            raise BlackoutReplayError(f"{label}.{col} contains non-numeric labels")
        vals = set(numeric.unique().tolist())
        if not vals.issubset({0, 1, 0.0, 1.0}):
            raise BlackoutReplayError(f"{label}.{col} is not binary: {sorted(vals)[:10]}")


# ---------------------------------------------------------------------------
# Schema, temporal, identity, and data-quality validation
# ---------------------------------------------------------------------------


def validate_packet_identity(df: pd.DataFrame, filename: str) -> dict[str, int]:
    """Reject same `(scenario_id, packet_id)` with conflicting payloads; count exact copies."""
    for col in ("scenario_id", "packet_id"):
        if col not in df.columns:
            raise BlackoutReplayError(f"{filename} missing required identity column: {col}")
    if df.empty:
        return {"raw_rows": 0, "exact_duplicate_rows": 0, "unique_packet_ids": 0}
    _assert_non_empty_string_column(df, "scenario_id", filename)
    _assert_non_empty_string_column(df, "packet_id", filename)
    key = ["scenario_id", "packet_id"]
    distinct_per_id = df.groupby(key, dropna=False).nunique(dropna=False)
    conflicts = distinct_per_id.gt(1).any(axis=1)
    if conflicts.any():
        sample = [list(x) for x in distinct_per_id[conflicts].head(5).index.tolist()]
        raise BlackoutReplayError(
            f"{filename} has conflicting records for packet identity; examples={sample}"
        )
    repeated_ids = int(df.duplicated(key, keep="first").sum())
    exact_duplicates = int(df.duplicated(keep="first").sum())
    if repeated_ids != exact_duplicates:
        raise BlackoutReplayError(
            f"{filename}: repeated packet IDs are not solely exact duplicate rows "
            f"(repeated_ids={repeated_ids}, exact_duplicates={exact_duplicates})"
        )
    return {
        "raw_rows": int(len(df)),
        "exact_duplicate_rows": exact_duplicates,
        "unique_packet_ids": int(df[key].drop_duplicates().shape[0]),
    }


def validate_time_order(
    df: pd.DataFrame,
    filename: str,
    *,
    truth_end_step: int = DEFAULT_TRUTH_END_STEP,
) -> dict[str, Any]:
    """Enforce integer non-negative `event_step <= available_step` and compute latency stats."""
    for col in ("event_step", "available_step"):
        if col not in df.columns:
            raise BlackoutReplayError(f"{filename} missing required temporal column: {col}")
    if df.empty:
        return {
            "event_step_min": None,
            "event_step_max": None,
            "available_step_min": None,
            "available_step_max": None,
            "max_latency_steps": None,
            "median_latency_steps": None,
            "mean_latency_steps": None,
            f"packets_arriving_after_truth_end_{truth_end_step}": 0,
        }
    event = _parse_integer_step_series(df["event_step"], f"{filename}.event_step")
    avail = _parse_integer_step_series(df["available_step"], f"{filename}.available_step")
    invalid = event > avail
    if invalid.any():
        cols = [c for c in ("scenario_id", "packet_id", "event_step", "available_step") if c in df.columns]
        examples = df.loc[invalid, cols].head(5)
        raise BlackoutReplayError(f"{filename} has packets available before event time:\n{examples}")
    lag = avail - event
    return {
        "event_step_min": int(event.min()),
        "event_step_max": int(event.max()),
        "available_step_min": int(avail.min()),
        "available_step_max": int(avail.max()),
        "max_latency_steps": int(lag.max()),
        "median_latency_steps": float(lag.median()),
        "mean_latency_steps": float(lag.mean()),
        f"packets_arriving_after_truth_end_{truth_end_step}": int((avail > truth_end_step).sum()),
    }


def validate_terrain(
    terrain: pd.DataFrame,
    *,
    expected_grid_side: int = DEFAULT_GRID_SIDE,
    expected_spacing_m: float = DEFAULT_GRID_SPACING_M,
) -> dict[str, Any]:
    """Validate terrain coordinate lattice and report raw quality/unit anomalies."""
    missing = REQUIRED_COLUMNS["terrain.csv"] - set(terrain.columns)
    if missing:
        raise BlackoutReplayError(f"terrain.csv missing required columns: {sorted(missing)}")
    expected_cells = expected_grid_side * expected_grid_side
    expected_extent = (expected_grid_side - 1) * expected_spacing_m

    raw_rows = len(terrain)
    exact_dups = int(terrain.duplicated().sum())
    t = terrain.drop_duplicates().copy()
    if t["cell_id"].duplicated().any():
        bad = t.loc[t["cell_id"].duplicated(keep=False), "cell_id"].head(10).tolist()
        raise BlackoutReplayError(f"Terrain has conflicting duplicate cell_id values: {bad}")
    if len(t) != expected_cells:
        raise BlackoutReplayError(f"Terrain must contain {expected_cells} unique cells; found {len(t)}")
    if t["x_m"].nunique() != expected_grid_side or t["y_m"].nunique() != expected_grid_side:
        raise BlackoutReplayError(
            f"Terrain does not contain a {expected_grid_side}x{expected_grid_side} coordinate lattice"
        )
    xs = np.sort(t["x_m"].unique())
    ys = np.sort(t["y_m"].unique())
    if not np.allclose(np.diff(xs), expected_spacing_m) or not np.allclose(np.diff(ys), expected_spacing_m):
        raise BlackoutReplayError(
            f"Terrain coordinates do not have exact {expected_spacing_m:g} m spacing"
        )
    if not (xs[0] == 0 and xs[-1] == expected_extent and ys[0] == 0 and ys[-1] == expected_extent):
        raise BlackoutReplayError(
            f"Terrain coordinate extents differ from expected 0..{expected_extent:g} m"
        )
    if t[["x_m", "y_m"]].drop_duplicates().shape[0] != expected_cells:
        raise BlackoutReplayError("Terrain coordinate pairs are not one-to-one with cells")
    units = t["elevation_unit"].value_counts(dropna=False).to_dict()
    unknown_units = set(t["elevation_unit"].dropna().unique()) - {"m", "ft"}
    if unknown_units:
        raise BlackoutReplayError(f"Unknown terrain elevation units: {sorted(unknown_units)}")
    fuel_density_num = pd.to_numeric(t["fuel_density"], errors="coerce")
    return {
        "raw_rows": int(raw_rows),
        "exact_duplicate_rows": exact_dups,
        "unique_cells": int(len(t)),
        "unique_x": int(t["x_m"].nunique()),
        "unique_y": int(t["y_m"].nunique()),
        "coordinate_spacing_m": expected_spacing_m,
        "elevation_unit_counts": {str(k): int(v) for k, v in units.items()},
        "elevation_ft_rows": int((t["elevation_unit"] == "ft").sum()),
        "fuel_density_sentinel_minus999": int(fuel_density_num.eq(-999).sum()),
        "fuel_moisture_null": int(t["fuel_moisture"].isna().sum()),
        "land_cover_counts": {str(k): int(v) for k, v in t["land_cover"].value_counts(dropna=False).items()},
        "terrain_sha256": sha256_frame(t, ["cell_id"]),
    }


def _validate_catalog_table(df: pd.DataFrame, filename: str, key_col: str) -> dict[str, Any]:
    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dedup = df.drop_duplicates().copy()
    if not dedup.empty:
        _assert_non_empty_string_column(dedup, key_col, filename)
    if dedup[key_col].duplicated().any():
        bad = dedup.loc[dedup[key_col].duplicated(keep=False), key_col].head(10).tolist()
        raise BlackoutReplayError(f"{filename} has conflicting duplicate {key_col} values: {bad}")
    return {
        "raw_rows": int(raw_rows),
        "exact_duplicate_rows": exact_dups,
        "unique_keys": int(len(dedup)),
    }


def _validate_checkpoints_and_catalog(
    checkpoints: pd.DataFrame,
    catalog: pd.DataFrame,
    *,
    step_minutes: int = DEFAULT_STEP_MINUTES,
    expected_cal01_steps: tuple[int, ...] | None = CAL01_EXPECTED_CUTOFF_STEPS,
) -> pd.DataFrame:
    if checkpoints.empty or catalog.empty:
        raise BlackoutReplayError("checkpoints.csv and scenario_catalog.csv must be non-empty")
    _assert_non_empty_string_column(checkpoints, "scenario_id", "checkpoints.csv")
    _assert_non_empty_string_column(catalog, "scenario_id", "scenario_catalog.csv")
    if checkpoints.duplicated(["scenario_id", "cutoff_step"]).any():
        raise BlackoutReplayError("Duplicate scenario/checkpoint rows in checkpoints.csv")
    if catalog["scenario_id"].duplicated().any():
        raise BlackoutReplayError("Duplicate scenario_id rows in scenario_catalog.csv")

    cutoff_step = _parse_integer_step_series(checkpoints["cutoff_step"], "checkpoints.csv.cutoff_step")
    cutoff_minute = _parse_integer_step_series(checkpoints["cutoff_minute"], "checkpoints.csv.cutoff_minute")
    h1 = _parse_integer_step_series(
        checkpoints["forecast_horizon_steps_1"], "checkpoints.csv.forecast_horizon_steps_1"
    )
    h2 = _parse_integer_step_series(
        checkpoints["forecast_horizon_steps_2"], "checkpoints.csv.forecast_horizon_steps_2"
    )
    if not np.all(cutoff_minute.to_numpy() == cutoff_step.to_numpy() * step_minutes):
        raise BlackoutReplayError(f"cutoff_minute must equal cutoff_step * {step_minutes}")
    if not ((h1 == 3) & (h2 == 6)).all():
        raise BlackoutReplayError("Expected 3-step and 6-step forecast horizons")
    if set(checkpoints["scenario_id"].astype(str).unique()) != set(catalog["scenario_id"].astype(str).unique()):
        raise BlackoutReplayError("Scenario catalog and checkpoint scenarios do not match")

    cal_catalog = catalog.loc[catalog["scenario_id"] == CAL01_SCENARIO_ID]
    if len(cal_catalog) != 1 or cal_catalog.iloc[0]["split"] != "calibration":
        raise BlackoutReplayError("CAL01 must be uniquely marked as calibration")

    cal_checkpoints = checkpoints.loc[checkpoints["scenario_id"] == CAL01_SCENARIO_ID].copy()
    cal_checkpoints["cutoff_step"] = _parse_integer_step_series(
        cal_checkpoints["cutoff_step"], "checkpoints.csv.cutoff_step"
    )
    cal_checkpoints = cal_checkpoints.sort_values("cutoff_step", kind="mergesort").reset_index(drop=True)
    actual_steps = tuple(int(s) for s in cal_checkpoints["cutoff_step"].tolist())
    if expected_cal01_steps is not None and actual_steps != tuple(expected_cal01_steps):
        raise BlackoutReplayError(
            f"CAL01 checkpoints must equal {list(expected_cal01_steps)}; found {list(actual_steps)}"
        )
    return cal_checkpoints


def validate_truth(
    truth: pd.DataFrame,
    checkpoints: pd.DataFrame,
    *,
    expected_cells_per_checkpoint: int = DEFAULT_GRID_SIDE * DEFAULT_GRID_SIDE,
) -> dict[str, Any]:
    """Validate evaluation-only CAL01 calibration truth invariants."""
    missing = REQUIRED_COLUMNS[TRUTH_FILE] - set(truth.columns)
    if missing:
        raise BlackoutReplayError(f"{TRUTH_FILE} missing required columns: {sorted(missing)}")
    if truth.empty:
        raise BlackoutReplayError(f"{TRUTH_FILE} is empty")
    _assert_non_empty_string_column(truth, "scenario_id", TRUTH_FILE)
    _assert_non_empty_string_column(truth, "cell_id", TRUTH_FILE)
    if set(truth["scenario_id"].astype(str).unique()) != {CAL01_SCENARIO_ID}:
        raise BlackoutReplayError("calibration_truth.csv must contain CAL01 only for this release")
    _assert_binary(truth, TRUTH_BINARY_COLUMNS, "calibration_truth")
    truth_steps = _parse_integer_step_series(truth["cutoff_step"], f"{TRUTH_FILE}.cutoff_step")
    if truth.assign(_cs=truth_steps).duplicated(["scenario_id", "_cs", "cell_id"]).any():
        raise BlackoutReplayError("Calibration truth contains duplicate scenario/cutoff/cell keys")

    cal_checkpoints = checkpoints.loc[checkpoints["scenario_id"] == CAL01_SCENARIO_ID].copy()
    expected_steps = sorted(
        _parse_integer_step_series(cal_checkpoints["cutoff_step"], "checkpoints.csv.cutoff_step").unique().tolist()
    )
    actual_steps = sorted(truth_steps.unique().tolist())
    if actual_steps != expected_steps:
        raise BlackoutReplayError("CAL01 truth checkpoints do not exactly match CAL01 checkpoint catalog")

    t_norm = truth.assign(cutoff_step=truth_steps)
    rows: list[dict[str, Any]] = []
    for cutoff, g in t_norm.groupby("cutoff_step", sort=True):
        if len(g) != expected_cells_per_checkpoint or g["cell_id"].nunique() != expected_cells_per_checkpoint:
            raise BlackoutReplayError(
                f"CAL01 cutoff {cutoff} must have exactly {expected_cells_per_checkpoint} "
                f"unique cells; found {len(g)}"
            )
        if ((g["new_affected_3"] == 1) & (g["new_affected_6"] == 0)).any():
            raise BlackoutReplayError(f"new_affected_3 is not a subset of new_affected_6 at cutoff {cutoff}")
        for col in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
            if g.loc[g["burnable"] == 0, col].sum() != 0:
                raise BlackoutReplayError(f"Non-burnable cells have positive {col} labels at cutoff {cutoff}")
        rows.append({
            "cutoff_step": int(cutoff),
            "cells": int(len(g)),
            "burning_now_positive": int(g["burning_now"].sum()),
            "affected_now_positive": int(g["affected_now"].sum()),
            "new_affected_3_positive": int(g["new_affected_3"].sum()),
            "new_affected_6_positive": int(g["new_affected_6"].sum()),
            "burnable_cells": int(g["burnable"].sum()),
            "new_3_prevalence": float(g["new_affected_3"].mean()),
            "new_6_prevalence": float(g["new_affected_6"].mean()),
        })
    return {"scenario_id": CAL01_SCENARIO_ID, "checkpoint_summaries": rows}


def _reading_quality_counts(
    df: pd.DataFrame,
    stream: str,
    *,
    known_source_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Compute non-destructive data-quality counts without altering raw values."""
    if stream == "thermal":
        is_raw_null = df["thermal_value"].isna()
        raw_num = pd.to_numeric(df["thermal_value"], errors="coerce")
        non_numeric = raw_num.isna() & ~is_raw_null
        sentinel = raw_num.eq(-999)
        unit = df["thermal_unit"].astype(str)
        invalid_fraction = unit.eq("fraction") & ((raw_num < 0) | (raw_num > 1)) & ~sentinel & raw_num.notna()
        invalid_pct = unit.eq("pct") & ((raw_num < 0) | (raw_num > 100)) & ~sentinel & raw_num.notna()
        unknown_unit = ~unit.isin(["fraction", "pct"])
        quality_hint_null = int(df["quality_hint"].isna().sum()) if "quality_hint" in df.columns else 0
        source_counts = {str(k): int(v) for k, v in df["source_id"].value_counts(dropna=False).items()}
        observed_sources = {str(s) for s in df["source_id"].dropna().unique()}
        unknown_sources = sorted(observed_sources - known_source_ids) if known_source_ids is not None else []
        lag = (
            _parse_integer_step_series(df["available_step"], "thermal.available_step")
            - _parse_integer_step_series(df["event_step"], "thermal.event_step")
        ) if not df.empty else pd.Series(dtype=np.int64)
        return {
            "rows": int(len(df)),
            "null_readings": int(raw_num.isna().sum()),
            "raw_null_readings": int(is_raw_null.sum()),
            "non_numeric_readings": int(non_numeric.sum()),
            "sentinel_minus999": int(sentinel.sum()),
            "fraction_out_of_range": int(invalid_fraction.sum()),
            "pct_out_of_range": int(invalid_pct.sum()),
            "unknown_unit_rows": int(unknown_unit.sum()),
            "quality_hint_null": quality_hint_null,
            "unique_cells_observed": int(df["cell_id"].nunique()),
            "unique_sources_observed": int(df["source_id"].nunique()),
            "source_id_counts": source_counts,
            "unknown_source_ids": unknown_sources,
            "max_latency_steps": int(lag.max()) if not lag.empty else None,
            "mean_latency_steps": float(lag.mean()) if not lag.empty else None,
        }

    weather_cols = ["wind_speed", "wind_from_deg", "temp_c", "humidity_pct"]
    num_df = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in weather_cols})
    raw_null_any = df[weather_cols].isna().any(axis=1)
    non_numeric_any = (num_df.isna() & ~df[weather_cols].isna()).any(axis=1)
    sentinel_any = num_df.eq(-999).any(axis=1)
    wind = num_df["wind_speed"]
    direction = num_df["wind_from_deg"]
    humidity = num_df["humidity_pct"]
    speed_unit_counts = {str(k): int(v) for k, v in df["speed_unit"].value_counts(dropna=False).items()}
    lag = (
        _parse_integer_step_series(df["available_step"], "weather.available_step")
        - _parse_integer_step_series(df["event_step"], "weather.event_step")
    ) if not df.empty else pd.Series(dtype=np.int64)
    return {
        "rows": int(len(df)),
        "rows_with_any_null_weather_field": int(num_df.isna().any(axis=1).sum()),
        "rows_with_any_raw_null_weather_field": int(raw_null_any.sum()),
        "rows_with_any_non_numeric_weather_field": int(non_numeric_any.sum()),
        "rows_with_any_minus999_sentinel": int(sentinel_any.sum()),
        "wind_speed_negative_non_sentinel": int(((wind < 0) & wind.ne(-999) & wind.notna()).sum()),
        "wind_direction_out_of_range_non_sentinel": int(
            (((direction < 0) | (direction >= 360)) & direction.ne(-999) & direction.notna()).sum()
        ),
        "humidity_out_of_range_non_sentinel": int(
            (((humidity < 0) | (humidity > 100)) & humidity.ne(-999) & humidity.notna()).sum()
        ),
        "speed_unit_counts": speed_unit_counts,
        "unique_stations_observed": int(df["station_id"].nunique()),
        "max_latency_steps": int(lag.max()) if not lag.empty else None,
        "mean_latency_steps": float(lag.mean()) if not lag.empty else None,
    }


def _summarize_quarantined_streams(
    historical_transitions: pd.DataFrame,
    legacy_weather: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ht_summary = {
        "rows": int(len(historical_transitions)),
        "unique_scenarios": int(historical_transitions["scenario_id"].nunique()),
        "excluded_from_causal_replay": True,
        "reason": HISTORICAL_TRANSITIONS_EXCLUSION_REASON,
    }
    w_summary = {
        "rows": int(len(legacy_weather)),
        "unique_stations": int(legacy_weather["station_id"].nunique()),
        "excluded_from_causal_replay": True,
        "reason": WEATHER_CSV_EXCLUSION_REASON,
    }
    return ht_summary, w_summary


# ---------------------------------------------------------------------------
# Strict as-of causal selection
# ---------------------------------------------------------------------------


def select_asof_packets(
    df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    *,
    _identity_prevalidated: bool = False,
) -> pd.DataFrame:
    """Return a deterministic copy of packets causally available at `cutoff_step`.

    Enforces:
        - `scenario_id == requested scenario`
        - non-null, non-negative integer `event_step <= available_step`
        - `available_step <= cutoff_step` (and therefore `event_step <= cutoff_step`)
        - conflicting duplicate `(scenario_id, packet_id)` rejected (fail-closed)
        - exact duplicate rows removed deterministically
        - sorted stably by `["available_step", "event_step", "packet_id"]`
    """
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise BlackoutReplayError(f"scenario_id must be a non-empty string; got {scenario_id!r}")
    cutoff = _require_non_bool_int(cutoff_step, "cutoff_step")
    if cutoff < 0:
        raise BlackoutReplayError(f"cutoff_step must be non-negative; got {cutoff}")
    for col in ("scenario_id", "packet_id", "event_step", "available_step"):
        if col not in df.columns:
            raise BlackoutReplayError(f"Packet DataFrame missing required column: {col}")

    subset = df.loc[df["scenario_id"] == scenario_id].copy()
    if subset.empty:
        return subset.reset_index(drop=True)

    if not _identity_prevalidated:
        validate_packet_identity(subset, f"packets[{scenario_id}]")

    event = _parse_integer_step_series(subset["event_step"], f"packets[{scenario_id}].event_step")
    avail = _parse_integer_step_series(subset["available_step"], f"packets[{scenario_id}].available_step")
    if (event > avail).any():
        raise BlackoutReplayError("A packet has event_step > available_step")

    mask = (avail <= cutoff) & (event <= cutoff)
    eligible = subset.loc[mask].copy()
    if eligible.empty:
        return eligible.reset_index(drop=True)

    eligible_event = event.loc[mask]
    eligible_avail = avail.loc[mask]
    eligible = eligible.assign(_sort_avail=eligible_avail, _sort_event=eligible_event)
    # Exact duplicates only; conflicting packet IDs were rejected above.
    eligible = eligible.drop_duplicates(subset=list(subset.columns)).sort_values(
        ["_sort_avail", "_sort_event", "packet_id"], kind="mergesort"
    ).drop(columns=["_sort_avail", "_sort_event"]).reset_index(drop=True)

    final_avail = _parse_integer_step_series(eligible["available_step"], "eligible.available_step")
    if (final_avail > cutoff).any():
        raise BlackoutReplayError("Internal replay error: future-arriving packet entered as-of snapshot")
    return eligible


# ---------------------------------------------------------------------------
# Public loaders (observation-only vs evaluation-only truth)
# ---------------------------------------------------------------------------


def load_blackout_observation_dataset(
    data_dir: str | Path,
    *,
    expected_grid_side: int = DEFAULT_GRID_SIDE,
    expected_spacing_m: float = DEFAULT_GRID_SPACING_M,
    expected_cal01_steps: tuple[int, ...] | None = CAL01_EXPECTED_CUTOFF_STEPS,
    truth_end_step: int = DEFAULT_TRUTH_END_STEP,
) -> BlackoutObservationDataset:
    """Load and validate non-truth BLACKOUT datasets from an explicit directory.

    This function NEVER opens or reads `calibration_truth.csv`.
    `weather.csv` and `historical_transitions.csv` are validated for schema/SHA-256
    and placed into `excluded_streams`, completely separate from packet replay.
    """
    base = Path(data_dir)
    if not base.is_dir():
        raise BlackoutReplayError(f"BLACKOUT data directory does not exist: {base}")

    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    for filename in (*OBSERVATION_REQUIRED_FILES, *QUARANTINED_FILES):
        frame, digest = _read_required_csv(base, filename)
        frames[filename] = frame
        hashes[filename] = digest

    checkpoints = frames["checkpoints.csv"]
    catalog = frames["scenario_catalog.csv"]
    _validate_checkpoints_and_catalog(
        checkpoints,
        catalog,
        expected_cal01_steps=expected_cal01_steps,
    )

    thermal = frames["thermal_packets.csv"]
    weather_pkts = frames["weather_packets.csv"]
    thermal_id = validate_packet_identity(thermal, "thermal_packets.csv")
    weather_id = validate_packet_identity(weather_pkts, "weather_packets.csv")
    thermal_time = validate_time_order(thermal, "thermal_packets.csv", truth_end_step=truth_end_step)
    weather_time = validate_time_order(weather_pkts, "weather_packets.csv", truth_end_step=truth_end_step)

    allowed_scenarios = set(catalog["scenario_id"].astype(str))
    for label, df in (("thermal", thermal), ("weather", weather_pkts)):
        unknown = set(df["scenario_id"].astype(str)) - allowed_scenarios
        if unknown:
            raise BlackoutReplayError(f"{label} packets contain unknown scenarios: {sorted(unknown)}")

    terrain_report = validate_terrain(
        frames["terrain.csv"],
        expected_grid_side=expected_grid_side,
        expected_spacing_m=expected_spacing_m,
    )
    sensor_sources_report = _validate_catalog_table(
        frames["sensor_sources.csv"], "sensor_sources.csv", "source_id"
    )
    resources_report = _validate_catalog_table(
        frames["resources.csv"], "resources.csv", "unit_id"
    )

    ht_summary, w_summary = _summarize_quarantined_streams(
        frames["historical_transitions.csv"],
        frames["weather.csv"],
    )
    excluded = BlackoutExcludedStreams(
        _historical_transitions=frames["historical_transitions.csv"].copy(deep=True),
        _legacy_weather=frames["weather.csv"].copy(deep=True),
        historical_transitions_summary=ht_summary,
        legacy_weather_summary=w_summary,
    )

    return BlackoutObservationDataset(
        data_dir=base.resolve(),
        _checkpoints=checkpoints.copy(deep=True),
        _scenario_catalog=catalog.copy(deep=True),
        _thermal_packets=thermal.copy(deep=True),
        _weather_packets=weather_pkts.copy(deep=True),
        _sensor_sources=frames["sensor_sources.csv"].drop_duplicates().reset_index(drop=True).copy(deep=True),
        _terrain=frames["terrain.csv"].drop_duplicates().reset_index(drop=True).copy(deep=True),
        _resources=frames["resources.csv"].drop_duplicates().reset_index(drop=True).copy(deep=True),
        excluded_streams=excluded,
        terrain_report=terrain_report,
        thermal_packet_identity=thermal_id,
        weather_packet_identity=weather_id,
        thermal_time=thermal_time,
        weather_time=weather_time,
        sensor_sources_report=sensor_sources_report,
        resources_report=resources_report,
        input_sha256=hashes,
    )


def load_blackout_calibration_truth(
    data_dir: str | Path,
    *,
    checkpoints: pd.DataFrame | None = None,
    expected_cells_per_checkpoint: int = DEFAULT_GRID_SIDE * DEFAULT_GRID_SIDE,
) -> BlackoutTruthBundle:
    """Load evaluation-only CAL01 calibration truth separately from observations."""
    base = Path(data_dir)
    if not base.is_dir():
        raise BlackoutReplayError(f"BLACKOUT data directory does not exist: {base}")
    if checkpoints is None:
        checkpoints_df, _ = _read_required_csv(base, "checkpoints.csv")
    else:
        missing = REQUIRED_COLUMNS["checkpoints.csv"] - set(checkpoints.columns)
        if missing:
            raise BlackoutReplayError(f"checkpoints missing required columns: {sorted(missing)}")
        checkpoints_df = checkpoints.copy()
    truth_df, truth_sha = _read_required_csv(base, TRUTH_FILE)
    summary = validate_truth(
        truth_df,
        checkpoints_df,
        expected_cells_per_checkpoint=expected_cells_per_checkpoint,
    )
    truth_sorted = truth_df.assign(
        cutoff_step=_parse_integer_step_series(truth_df["cutoff_step"], f"{TRUTH_FILE}.cutoff_step")
    ).sort_values(["cutoff_step", "cell_id"], kind="mergesort").reset_index(drop=True)
    steps = tuple(int(s["cutoff_step"]) for s in summary["checkpoint_summaries"])
    return BlackoutTruthBundle(
        scenario_id=CAL01_SCENARIO_ID,
        cutoff_steps=steps,
        _truth=truth_sorted,
        summary=summary,
        truth_file_sha256=truth_sha,
        evaluation_only=True,
    )


# ---------------------------------------------------------------------------
# Causal checkpoint replay
# ---------------------------------------------------------------------------


def _build_checkpoint_snapshot(
    scenario_id: str,
    cutoff_step: int,
    thermal: pd.DataFrame,
    weather: pd.DataFrame,
    sensor_sources: pd.DataFrame,
    terrain: pd.DataFrame,
    resources: pd.DataFrame,
    terrain_sha256: str,
    *,
    output_dir: Path | None = None,
    _identity_prevalidated: bool = False,
) -> tuple[BlackoutObservationSnapshot, dict[str, Any]]:
    cutoff = _require_non_bool_int(cutoff_step, "cutoff_step")
    thermal_s = thermal.loc[thermal["scenario_id"] == scenario_id]
    weather_s = weather.loc[weather["scenario_id"] == scenario_id]

    thermal_asof = select_asof_packets(
        thermal, scenario_id, cutoff, _identity_prevalidated=_identity_prevalidated
    )
    weather_asof = select_asof_packets(
        weather, scenario_id, cutoff, _identity_prevalidated=_identity_prevalidated
    )

    t_event = _parse_integer_step_series(thermal_s["event_step"], "thermal.event_step") if not thermal_s.empty else pd.Series(dtype=np.int64)
    t_avail = _parse_integer_step_series(thermal_s["available_step"], "thermal.available_step") if not thermal_s.empty else pd.Series(dtype=np.int64)
    w_event = _parse_integer_step_series(weather_s["event_step"], "weather.event_step") if not weather_s.empty else pd.Series(dtype=np.int64)
    w_avail = _parse_integer_step_series(weather_s["available_step"], "weather.available_step") if not weather_s.empty else pd.Series(dtype=np.int64)

    late_thermal_count = int(((t_event <= cutoff) & (t_avail > cutoff)).sum()) if not thermal_s.empty else 0
    late_weather_count = int(((w_event <= cutoff) & (w_avail > cutoff)).sum()) if not weather_s.empty else 0
    future_thermal_count = int((t_event > cutoff).sum()) if not thermal_s.empty else 0
    future_weather_count = int((w_event > cutoff).sum()) if not weather_s.empty else 0

    known_sources = frozenset(sensor_sources["source_id"].astype(str).unique()) if not sensor_sources.empty else frozenset()
    thermal_quality = _reading_quality_counts(thermal_asof, "thermal", known_source_ids=known_sources)
    weather_quality = _reading_quality_counts(weather_asof, "weather")

    thermal_asof_sha = sha256_frame(thermal_asof, ["scenario_id", "packet_id"])
    weather_asof_sha = sha256_frame(weather_asof, ["scenario_id", "packet_id"])

    replay_meta: dict[str, Any] = {
        "scenario_id": scenario_id,
        "cutoff_step": cutoff,
        "cutoff_minute": cutoff * DEFAULT_STEP_MINUTES,
        "eligible_thermal": int(len(thermal_asof)),
        "eligible_weather": int(len(weather_asof)),
        "thermal_late_measurements_not_yet_available": late_thermal_count,
        "weather_late_measurements_not_yet_available": late_weather_count,
        "thermal_future_event_packets": future_thermal_count,
        "weather_future_event_packets": future_weather_count,
        "thermal_quality": thermal_quality,
        "weather_quality": weather_quality,
        "thermal_asof_sha256": thermal_asof_sha,
        "weather_asof_sha256": weather_asof_sha,
    }

    if output_dir is not None:
        replay_dir = output_dir / "replays" / f"{scenario_id}_T{cutoff:02d}"
        replay_dir.mkdir(parents=True, exist_ok=True)
        thermal_path = replay_dir / "thermal_packets_asof.csv"
        weather_path = replay_dir / "weather_packets_asof.csv"
        thermal_asof.to_csv(thermal_path, index=False)
        weather_asof.to_csv(weather_path, index=False)
        replay_meta["thermal_file_sha256"] = sha256_file(thermal_path)
        replay_meta["weather_file_sha256"] = sha256_file(weather_path)
        replay_meta["replay_dir"] = str(replay_dir.resolve())

    snapshot = BlackoutObservationSnapshot(
        scenario_id=scenario_id,
        cutoff_step=cutoff,
        cutoff_minute=cutoff * DEFAULT_STEP_MINUTES,
        _thermal_packets=thermal_asof.copy(deep=True),
        _weather_packets=weather_asof.copy(deep=True),
        _sensor_sources=sensor_sources.copy(deep=True),
        _terrain=terrain.copy(deep=True),
        _resources=resources.copy(deep=True),
        eligible_thermal=int(len(thermal_asof)),
        eligible_weather=int(len(weather_asof)),
        thermal_late_measurements_not_yet_available=late_thermal_count,
        weather_late_measurements_not_yet_available=late_weather_count,
        thermal_future_event_packets=future_thermal_count,
        weather_future_event_packets=future_weather_count,
        thermal_quality=thermal_quality,
        weather_quality=weather_quality,
        thermal_asof_sha256=thermal_asof_sha,
        weather_asof_sha256=weather_asof_sha,
        terrain_sha256=terrain_sha256,
    )
    return snapshot, replay_meta


def _assert_safe_output_dir(data_dir: Path, output_dir: Path) -> None:
    resolved_data = data_dir.resolve()
    resolved_out = output_dir.resolve()
    if resolved_out == resolved_data or resolved_out.is_relative_to(resolved_data):
        raise BlackoutReplayError(
            f"output_dir ({output_dir}) must lie outside data_dir ({data_dir}) to keep raw data immutable"
        )


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats to None for strict RFC-8259 JSON serialization."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Mapping):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def replay_scenario_observations(
    dataset: BlackoutObservationDataset,
    scenario_id: str,
    *,
    output_dir: str | Path | None = None,
) -> BlackoutReplayResult:
    """Replay causal observations for any cataloged scenario without touching truth.

    Supports `CAL01`, `BLIND01`, `BLIND02`, or any scenario present in
    `dataset.scenario_catalog` and `dataset.checkpoints`. Enforces strict
    scenario isolation and `0 <= event_step <= available_step <= cutoff_step`.
    """
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise BlackoutReplayError(f"scenario_id must be a non-empty string; got {scenario_id!r}")
    sid = scenario_id.strip()

    catalog = dataset.scenario_catalog
    known_scenarios = set(catalog["scenario_id"].astype(str).str.strip().unique())
    if sid not in known_scenarios:
        raise BlackoutReplayError(
            f"Unknown scenario_id {sid!r}; available catalog scenarios={sorted(known_scenarios)}"
        )

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        _assert_safe_output_dir(dataset.data_dir, out_path)
        out_path.mkdir(parents=True, exist_ok=True)

    checkpoints = dataset.checkpoints
    scen_checkpoints = checkpoints.loc[checkpoints["scenario_id"].astype(str).str.strip() == sid].copy()
    if scen_checkpoints.empty:
        raise BlackoutReplayError(f"No checkpoints found for scenario_id {sid!r}")
    scen_checkpoints["cutoff_step"] = _parse_integer_step_series(
        scen_checkpoints["cutoff_step"], "checkpoints.csv.cutoff_step"
    )
    scen_checkpoints = scen_checkpoints.sort_values("cutoff_step", kind="mergesort")

    thermal = dataset.thermal_packets
    weather = dataset.weather_packets
    sensor_sources = dataset.sensor_sources
    terrain = dataset.terrain
    resources = dataset.resources
    terrain_sha = str(dataset.terrain_report["terrain_sha256"])

    snapshots: list[BlackoutObservationSnapshot] = []
    replay_metas: list[dict[str, Any]] = []
    for row in scen_checkpoints.itertuples(index=False):
        snap, meta = _build_checkpoint_snapshot(
            sid,
            int(row.cutoff_step),
            thermal,
            weather,
            sensor_sources,
            terrain,
            resources,
            terrain_sha,
            output_dir=out_path,
            _identity_prevalidated=True,
        )
        snapshots.append(snap)
        replay_metas.append(meta)

    metadata = BlackoutReproducibilityMetadata(
        module="fireline.data.blackout_replay",
        module_version=REPLAY_MODULE_VERSION,
        scenario_id=sid,
        data_dir=str(dataset.data_dir),
        output_dir=str(out_path.resolve()) if out_path is not None else None,
        hard_checks_passed=True,
        terrain=dataset.terrain_report,
        thermal_packet_identity=dataset.thermal_packet_identity,
        weather_packet_identity=dataset.weather_packet_identity,
        thermal_time=dataset.thermal_time,
        weather_time=dataset.weather_time,
        sensor_sources=dataset.sensor_sources_report,
        resources=dataset.resources_report,
        excluded_streams={
            "historical_transitions.csv": dataset.excluded_streams.historical_transitions_summary,
            "weather.csv": dataset.excluded_streams.legacy_weather_summary,
        },
        replays=tuple(replay_metas),
        input_sha256=dict(dataset.input_sha256),
        design_warnings=(
            WEATHER_CSV_EXCLUSION_REASON,
            HISTORICAL_TRANSITIONS_EXCLUSION_REASON,
            TARGET_COVERAGE_LIMITATION,
            SCOPE_DISCLAIMER,
        ),
    )
    return BlackoutReplayResult(snapshots=tuple(snapshots), metadata=metadata)


def replay_cal01_observations(
    dataset: BlackoutObservationDataset,
    *,
    output_dir: str | Path | None = None,
) -> BlackoutReplayResult:
    """Replay CAL01 observations at its catalog checkpoints without touching truth."""
    return replay_scenario_observations(dataset, CAL01_SCENARIO_ID, output_dir=output_dir)


# ---------------------------------------------------------------------------
# Evaluation-only scoring (never mixed into observation replay)
# ---------------------------------------------------------------------------


def _average_precision(y: np.ndarray, p: np.ndarray) -> float:
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    precision = tp / ranks
    return float((precision * y_sorted).sum() / positives)


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = int(y.sum())
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p <= edges[i + 1]) if i == bins - 1 else (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            ece += float(mask.sum() / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return ece


def score_probabilities(y: Iterable[int], probabilities: Iterable[float]) -> dict[str, float | int]:
    """Compute binary probability scoring metrics for evaluation-only labels."""
    y_arr = np.asarray(list(y), dtype=int)
    p_arr = np.asarray(list(probabilities), dtype=float)
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        raise BlackoutReplayError("Cannot score empty or mismatched labels/predictions")
    if not np.isin(y_arr, [0, 1]).all():
        raise BlackoutReplayError("Labels must be binary 0/1")
    if not np.isfinite(p_arr).all() or ((p_arr < 0) | (p_arr > 1)).any():
        raise BlackoutReplayError("Probabilities must be finite and in [0, 1]")
    eps = 1e-15
    p_clip = np.clip(p_arr, eps, 1 - eps)
    prevalence = float(y_arr.mean())
    return {
        "n": int(len(y_arr)),
        "positives": int(y_arr.sum()),
        "prevalence": prevalence,
        "brier_score": float(np.mean((p_arr - y_arr) ** 2)),
        "log_loss": float(-np.mean(y_arr * np.log(p_clip) + (1 - y_arr) * np.log(1 - p_clip))),
        "pr_auc_average_precision": _average_precision(y_arr, p_arr),
        "roc_auc": _roc_auc(y_arr, p_arr),
        "ece_10_bins": _ece(y_arr, p_arr),
        "prevalence_baseline_brier": float(prevalence * (1 - prevalence)),
        "prevalence_baseline_log_loss": float(
            -(prevalence * math.log(max(prevalence, eps)) + (1 - prevalence) * math.log(max(1 - prevalence, eps)))
        ),
    }


def evaluate_cal01_predictions(
    predictions: str | Path | pd.DataFrame,
    truth_bundle: BlackoutTruthBundle,
) -> dict[str, Any]:
    """Evaluate CAL01 probability forecasts against an evaluation-only truth bundle."""
    if not isinstance(truth_bundle, BlackoutTruthBundle) or not truth_bundle.evaluation_only:
        raise BlackoutReplayError("A valid evaluation-only BlackoutTruthBundle is required")

    if isinstance(predictions, (str, Path)):
        pred_path = Path(predictions)
        if not pred_path.is_file():
            raise BlackoutReplayError(f"Prediction file does not exist: {pred_path}")
        pred = pd.read_csv(pred_path)
        pred_label = str(pred_path.resolve())
    elif isinstance(predictions, pd.DataFrame):
        pred = predictions.copy()
        pred_label = "<in-memory>"
    else:
        raise BlackoutReplayError(f"Unsupported predictions input type: {type(predictions).__name__}")

    missing = PREDICTION_REQUIRED - set(pred.columns)
    if missing:
        raise BlackoutReplayError(f"Prediction file missing columns: {sorted(missing)}")
    _assert_non_empty_string_column(pred, "scenario_id", "predictions")
    _assert_non_empty_string_column(pred, "cell_id", "predictions")
    if set(pred["scenario_id"].astype(str).unique()) != {CAL01_SCENARIO_ID}:
        raise BlackoutReplayError(
            "Calibration evaluation accepts CAL01 predictions only; blind data must not enter evaluation"
        )
    pred["cutoff_step"] = _parse_integer_step_series(pred["cutoff_step"], "predictions.cutoff_step")
    if pred.duplicated(["scenario_id", "cutoff_step", "cell_id"]).any():
        raise BlackoutReplayError("Predictions contain duplicate scenario/cutoff/cell keys")
    for col in PREDICTION_COLUMNS:
        pred[col] = pd.to_numeric(pred[col], errors="coerce")
        if pred[col].isna().any() or not np.isfinite(pred[col].to_numpy(dtype=float)).all():
            raise BlackoutReplayError(f"Prediction column {col} contains null/non-finite values")
        if ((pred[col] < 0) | (pred[col] > 1)).any():
            raise BlackoutReplayError(f"Prediction column {col} contains probabilities outside [0,1]")

    truth = truth_bundle.truth
    expected = truth[["scenario_id", "cutoff_step", "cell_id"]].copy()
    merged = expected.merge(pred, on=["scenario_id", "cutoff_step", "cell_id"], how="outer", indicator=True)
    if not merged["_merge"].eq("both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise BlackoutReplayError(
            f"Prediction key coverage must exactly match CAL01 truth; merge counts={counts}"
        )
    eval_df = truth.merge(pred, on=["scenario_id", "cutoff_step", "cell_id"], validate="one_to_one")

    nonburnable = eval_df["burnable"] == 0
    for pcol in PREDICTION_COLUMNS:
        if (eval_df.loc[nonburnable, pcol].abs() > 1e-12).any():
            raise BlackoutReplayError(f"{pcol} assigns positive probability to non-burnable cells")
    if (eval_df["p_burning_now"] > eval_df["p_affected_now"] + 1e-12).any():
        raise BlackoutReplayError("State probability coherence failed: P(burning_now) > P(affected_now)")
    if (eval_df["p_new_affected_3"] > eval_df["p_new_affected_6"] + 1e-12).any():
        raise BlackoutReplayError("Horizon probability coherence failed: P(new_affected_3) > P(new_affected_6)")

    results: dict[str, Any] = {
        "prediction_file": pred_label,
        "evaluated_targets": list(PREDICTION_COLUMNS.values()),
        "target_coverage_limitation": TARGET_COVERAGE_LIMITATION,
        "metrics": [],
        "aggregate_metrics": [],
    }
    for cutoff, group in eval_df.groupby("cutoff_step", sort=True):
        for pcol, ycol in PREDICTION_COLUMNS.items():
            results["metrics"].append({
                "cutoff_step": int(cutoff),
                "target": ycol,
                "prediction_column": pcol,
                **score_probabilities(group[ycol], group[pcol]),
            })
    for pcol, ycol in PREDICTION_COLUMNS.items():
        results["aggregate_metrics"].append({
            "target": ycol,
            "prediction_column": pcol,
            **score_probabilities(eval_df[ycol], eval_df[pcol]),
        })
    return results


# ---------------------------------------------------------------------------
# Audit report and end-to-end orchestration
# ---------------------------------------------------------------------------


def build_cal01_audit_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown audit report for a CAL01 replay run."""
    lines = [
        "# FIRELINE THE BLACKOUT — CAL01 Causal Replay Audit",
        "",
        f"**Status:** {'PASS' if report['hard_checks_passed'] else 'FAIL'}  ",
        f"**Module:** `{report['module']}` v{report['module_version']}  ",
        f"**Scenario:** {report['scenario_id']}  ",
        "",
        "## Replay contract",
        "",
        "Only packets satisfying `scenario_id == CAL01`, `0 <= event_step <= available_step`, "
        "and `available_step <= cutoff_step` are included. CAL01 labels are loaded separately "
        "into `BlackoutTruthBundle(evaluation_only=True)` and exported exclusively under "
        "`truth_eval_only/`.",
        "",
        "## Dataset checks",
        "",
        f"- Terrain: {report['terrain']['unique_cells']} unique cells; {report['terrain']['exact_duplicate_rows']} exact duplicate raw rows; `elevation_unit` counts={report['terrain']['elevation_unit_counts']}.",
        f"- Thermal packets: {report['thermal_packet_identity']['raw_rows']} raw rows; {report['thermal_packet_identity']['exact_duplicate_rows']} exact duplicate rows; max latency {report['thermal_time']['max_latency_steps']} steps.",
        f"- Weather packets: {report['weather_packet_identity']['raw_rows']} raw rows; {report['weather_packet_identity']['exact_duplicate_rows']} exact duplicate rows; max latency {report['weather_time']['max_latency_steps']} steps.",
        f"- Calibration truth: {sum(x['cells'] for x in report['calibration_truth']['checkpoint_summaries'])} rows across {len(report['calibration_truth']['checkpoint_summaries'])} CAL01 checkpoints.",
        "",
        "## Per-checkpoint causal replay",
        "",
        "| Checkpoint | Thermal available | Weather available | Late thermal | Late weather | Thermal cells | Weather stations |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["replays"]:
        lines.append(
            f"| {r['cutoff_step']} | {r['eligible_thermal']} | {r['eligible_weather']} | "
            f"{r['thermal_late_measurements_not_yet_available']} | {r['weather_late_measurements_not_yet_available']} | "
            f"{r['thermal_quality']['unique_cells_observed']} | {r['weather_quality']['unique_stations_observed']} |"
        )
    lines.extend([
        "",
        "## Calibration label prevalence (evaluation-only)",
        "",
        "| Checkpoint | Burning now | Affected now | New affected 30m | New affected 60m |",
        "|---:|---:|---:|---:|---:|",
    ])
    for r in report["calibration_truth"]["checkpoint_summaries"]:
        lines.append(
            f"| {r['cutoff_step']} | {r['burning_now_positive']} | {r['affected_now_positive']} | "
            f"{r['new_affected_3_positive']} ({r['new_3_prevalence']:.2%}) | "
            f"{r['new_affected_6_positive']} ({r['new_6_prevalence']:.2%}) |"
        )
    lines.extend([
        "",
        "## Excluded streams",
        "",
        f"- `weather.csv`: {WEATHER_CSV_EXCLUSION_REASON}",
        f"- `historical_transitions.csv`: {HISTORICAL_TRANSITIONS_EXCLUSION_REASON}",
        "",
        "## Important target-coverage limitation",
        "",
        TARGET_COVERAGE_LIMITATION,
        "",
    ])
    if report.get("prediction_evaluation"):
        lines.extend([
            "## Prediction evaluation",
            "",
            "| Target | N | Positives | Brier | Log loss | PR-AUC | ROC-AUC | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m in report["prediction_evaluation"]["aggregate_metrics"]:
            lines.append(
                f"| {m['target']} | {m['n']} | {m['positives']} | {m['brier_score']:.5f} | "
                f"{m['log_loss']:.5f} | {m['pr_auc_average_precision']:.5f} | "
                f"{m['roc_auc']:.5f} | {m['ece_10_bins']:.5f} |"
            )
        lines.append("")
    lines.extend(["## Scope", "", SCOPE_DISCLAIMER, ""])
    return "\n".join(lines)


def run_cal01_replay_audit(
    data_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    predictions_path: str | Path | None = None,
    expected_grid_side: int = DEFAULT_GRID_SIDE,
    expected_spacing_m: float = DEFAULT_GRID_SPACING_M,
    expected_cal01_steps: tuple[int, ...] | None = CAL01_EXPECTED_CUTOFF_STEPS,
) -> dict[str, Any]:
    """Run the full CAL01 replay audit while keeping observations and truth separated."""
    base = Path(data_dir)
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        _assert_safe_output_dir(base, out_path)
        out_path.mkdir(parents=True, exist_ok=True)

    # Stage 1: Observation-only loading and causal replay (never touches truth).
    obs_dataset = load_blackout_observation_dataset(
        base,
        expected_grid_side=expected_grid_side,
        expected_spacing_m=expected_spacing_m,
        expected_cal01_steps=expected_cal01_steps,
    )
    replay_result = replay_cal01_observations(obs_dataset, output_dir=out_path)

    # Stage 2: Separate evaluation-only truth loading (and optional scoring).
    truth_bundle = load_blackout_calibration_truth(
        base,
        checkpoints=obs_dataset.checkpoints,
        expected_cells_per_checkpoint=expected_grid_side * expected_grid_side,
    )
    if out_path is not None:
        truth_dir = out_path / "truth_eval_only"
        truth_dir.mkdir(parents=True, exist_ok=True)
        for cutoff, group in truth_bundle.truth.groupby("cutoff_step", sort=True):
            group.to_csv(truth_dir / f"CAL01_T{int(cutoff):02d}_truth_EVALUATION_ONLY.csv", index=False)

    prediction_eval = None
    if predictions_path is not None:
        prediction_eval = evaluate_cal01_predictions(predictions_path, truth_bundle)

    report = replay_result.metadata.to_dict()
    report["calibration_truth"] = truth_bundle.summary
    report["prediction_evaluation"] = prediction_eval
    report["input_sha256"][TRUTH_FILE] = truth_bundle.truth_file_sha256

    if out_path is not None:
        (out_path / "cal01_replay_manifest.json").write_text(
            json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8"
        )
        (out_path / "CAL01_REPLAY_AUDIT.md").write_text(
            build_cal01_audit_markdown(report), encoding="utf-8"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the ten release CSVs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for replay snapshots and audit outputs")
    parser.add_argument("--predictions", type=Path, default=None, help="Optional CAL01 probability CSV for evaluation")
    args = parser.parse_args(argv)
    try:
        report = run_cal01_replay_audit(
            args.data_dir,
            output_dir=args.output_dir,
            predictions_path=args.predictions,
        )
    except Exception as exc:
        print(f"CAL01 REPLAY FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"CAL01 REPLAY PASS: {len(report['replays'])} checkpoints replayed")
    print(f"Audit: {args.output_dir / 'CAL01_REPLAY_AUDIT.md'}")
    print(f"Manifest: {args.output_dir / 'cal01_replay_manifest.json'}")
    return 0


__all__ = [
    "CAL01_EXPECTED_CUTOFF_STEPS",
    "CAL01_SCENARIO_ID",
    "HISTORICAL_TRANSITIONS_EXCLUSION_REASON",
    "OBSERVATION_REQUIRED_FILES",
    "PREDICTION_COLUMNS",
    "QUARANTINED_FILES",
    "REQUIRED_COLUMNS",
    "SCOPE_DISCLAIMER",
    "TARGET_COVERAGE_LIMITATION",
    "TRUTH_BINARY_COLUMNS",
    "TRUTH_FILE",
    "TRUTH_LABEL_COLUMNS",
    "WEATHER_CSV_EXCLUSION_REASON",
    "BlackoutExcludedStreams",
    "BlackoutObservationDataset",
    "BlackoutObservationSnapshot",
    "BlackoutReplayError",
    "BlackoutReplayResult",
    "BlackoutReproducibilityMetadata",
    "BlackoutTruthBundle",
    "build_cal01_audit_markdown",
    "evaluate_cal01_predictions",
    "load_blackout_calibration_truth",
    "load_blackout_observation_dataset",
    "main",
    "replay_cal01_observations",
    "replay_scenario_observations",
    "run_cal01_replay_audit",
    "score_probabilities",
    "select_asof_packets",
    "sha256_file",
    "sha256_frame",
    "validate_packet_identity",
    "validate_terrain",
    "validate_time_order",
    "validate_truth",
]


if __name__ == "__main__":
    raise SystemExit(main())

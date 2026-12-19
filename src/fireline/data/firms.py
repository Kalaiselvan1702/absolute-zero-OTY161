"""Local NASA FIRMS active-fire observation ingestion and explicit conversion policy.

Satellite thermal-anomaly detections are NOT guaranteed ignition points or
continuous fire perimeters. Observations remain tabular records unless a caller
explicitly opts into FirmsIgnitionConversionPolicy(acknowledge_hotspot_not_ignition=True).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import Transformer

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.scenarios import IgnitionSpec
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)

_REQUIRED_FIRMS_COLUMNS: tuple[str, ...] = ("latitude", "longitude", "acq_date", "acq_time")


def get_firms_api_key() -> str | None:
    """Read NASA_FIRMS_MAP_KEY from environment without ever logging its value."""
    key = os.getenv("NASA_FIRMS_MAP_KEY")
    return key if key else None


@dataclass(frozen=True)
class FirmsIgnitionConversionPolicy:
    """Explicit opt-in policy required before mapping hotspots to ignition inputs."""

    acknowledge_hotspot_not_ignition: bool = False
    allowed_confidence: tuple[str, ...] = ("h", "high", "n", "nominal")
    min_numeric_confidence: float = 50.0
    min_frp: float | None = None
    reference_start_utc: str | None = None


def _parse_firms_utc_timestamp(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    hhmm = (
        time_series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
    )
    combined = date_series.astype(str).str.strip() + " " + hhmm.str.slice(0, 2) + ":" + hhmm.str.slice(2, 4)
    return pd.to_datetime(combined, format="%Y-%m-%d %H:%M", utc=True, errors="coerce")


def load_firms_csv(
    path: str | Path,
    *,
    grid: GridSpec | None = None,
) -> tuple[pd.DataFrame, LayerProvenance, list[ValidationFinding]]:
    """Load a locally downloaded NASA FIRMS CSV preserving all source columns."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"NASA FIRMS CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [c for c in _REQUIRED_FIRMS_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"FIRMS CSV {csv_path.name!r} is missing required columns: {missing}.",
            findings=(
                ValidationFinding(
                    code="FIRMS_MISSING_COLUMNS",
                    severity=FindingSeverity.ERROR,
                    component="firms",
                    message=f"Missing required FIRMS columns: {missing}.",
                    details={"missing_columns": missing, "path": str(csv_path)},
                ),
            ),
        )

    findings: list[ValidationFinding] = []
    out = df.copy(deep=True)
    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out["observation_time_utc"] = _parse_firms_utc_timestamp(out["acq_date"], out["acq_time"])

    invalid_coords = int((out["latitude"].isna() | out["longitude"].isna()).sum())
    invalid_times = int(out["observation_time_utc"].isna().sum())
    if invalid_coords > 0 or invalid_times > 0:
        raise DatasetValidationError(
            f"FIRMS CSV contains invalid coordinates ({invalid_coords}) or timestamps ({invalid_times}).",
            findings=(
                ValidationFinding(
                    code="FIRMS_INVALID_RECORDS",
                    severity=FindingSeverity.ERROR,
                    component="firms",
                    message=(
                        f"FIRMS CSV has {invalid_coords} invalid coordinate row(s) and "
                        f"{invalid_times} unparseable UTC timestamp row(s)."
                    ),
                    details={
                        "invalid_coordinates": invalid_coords,
                        "invalid_timestamps": invalid_times,
                    },
                ),
            ),
        )

    if "frp" in out.columns:
        out["frp"] = pd.to_numeric(out["frp"], errors="coerce")

    in_grid_count: int | None = None
    if grid is not None and not out.empty:
        transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
        xs, ys = transformer.transform(
            out["longitude"].to_numpy(dtype=np.float64),
            out["latitude"].to_numpy(dtype=np.float64),
        )
        inv = ~Affine(*grid.transform)
        cols_f, rows_f = inv @ (xs, ys)
        grid_rows = np.floor(rows_f).astype(np.int64)
        grid_cols = np.floor(cols_f).astype(np.int64)
        in_bounds = (
            (grid_rows >= 0)
            & (grid_rows < grid.rows)
            & (grid_cols >= 0)
            & (grid_cols < grid.cols)
        )
        out["grid_row"] = grid_rows
        out["grid_col"] = grid_cols
        out["in_grid_bounds"] = in_bounds
        in_grid_count = int(in_bounds.sum())
    elif grid is not None:
        out["grid_row"] = pd.Series(dtype=np.int64)
        out["grid_col"] = pd.Series(dtype=np.int64)
        out["in_grid_bounds"] = pd.Series(dtype=bool)
        in_grid_count = 0

    date_min = str(out["observation_time_utc"].min()) if not out.empty else None
    date_max = str(out["observation_time_utc"].max()) if not out.empty else None
    source_date = f"{date_min} .. {date_max}" if date_min and date_max else None

    prov = LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name=f"NASA FIRMS CSV ({csv_path.name})",
        source_identifier=str(csv_path.name),
        source_url="https://firms.modaps.eosdis.nasa.gov/",
        source_date=source_date,
        units="point observations (deg lon/lat, UTC, MW FRP if provided)",
        native_crs="EPSG:4326",
        native_resolution="sensor pixel (~375 m VIIRS / ~1 km MODIS)",
        limitations=(
            "NASA FIRMS satellite thermal-anomaly detections; NOT guaranteed ignition "
            "points or continuous fire perimeters. Require explicit conversion policy "
            "before using as simulation ignitions."
        ),
        attribution="NASA LANCE FIRMS",
    )

    findings.append(
        ValidationFinding(
            code="FIRMS_OBSERVATIONS_LOADED",
            severity=FindingSeverity.INFO,
            component="firms",
            message=(
                f"Loaded {len(out)} FIRMS thermal-anomaly observation(s)"
                + (f" ({in_grid_count} within target grid bounds)." if in_grid_count is not None else ".")
                + " Kept strictly as observation records, not automatic ignitions."
            ),
            details={
                "record_count": int(len(out)),
                "in_grid_count": in_grid_count,
                "columns_preserved": list(out.columns),
            },
        )
    )
    return out, prov, findings


def firms_to_candidate_ignitions(
    observations: pd.DataFrame,
    grid: GridSpec,
    policy: FirmsIgnitionConversionPolicy,
) -> tuple[tuple[IgnitionSpec, ...], list[ValidationFinding]]:
    """Convert filtered FIRMS hotspots into candidate IgnitionSpec records.

    Refuses to run unless policy.acknowledge_hotspot_not_ignition is True.
    """
    if not policy.acknowledge_hotspot_not_ignition:
        raise DatasetValidationError(
            "Refused to convert FIRMS hotspots to IgnitionSpec without explicit acknowledgement.",
            findings=(
                ValidationFinding(
                    code="FIRMS_CONVERSION_POLICY_REQUIRED",
                    severity=FindingSeverity.ERROR,
                    component="firms",
                    message=(
                        "Set FirmsIgnitionConversionPolicy(acknowledge_hotspot_not_ignition=True) "
                        "to explicitly convert satellite thermal anomalies into candidate ignitions."
                    ),
                ),
            ),
        )

    findings: list[ValidationFinding] = []
    if observations.empty:
        return (), findings

    df = observations.copy()
    if "in_grid_bounds" in df.columns:
        df = df[df["in_grid_bounds"].astype(bool)]
    else:
        raise DatasetValidationError(
            "FIRMS observations must be projected to grid (load with grid=GridSpec) before conversion."
        )

    if "confidence" in df.columns and not df.empty:
        allowed_lower = {s.lower() for s in policy.allowed_confidence}

        def _passes_conf(val: object) -> bool:
            if pd.isna(val):
                return False
            s = str(val).strip().lower()
            if s in allowed_lower:
                return True
            try:
                return float(s) >= policy.min_numeric_confidence
            except ValueError:
                return False

        df = df[df["confidence"].map(_passes_conf)]

    if policy.min_frp is not None and "frp" in df.columns and not df.empty:
        df = df[df["frp"].fillna(-1.0) >= policy.min_frp]

    if df.empty:
        return (), findings

    if policy.reference_start_utc is not None:
        t0 = pd.to_datetime(policy.reference_start_utc, utc=True)
    else:
        t0 = df["observation_time_utc"].min()

    candidates: list[IgnitionSpec] = []
    for row in df.itertuples(index=False):
        delta_min = (row.observation_time_utc - t0).total_seconds() / 60.0
        step = int(np.floor(delta_min / grid.step_minutes))
        if 0 <= step < grid.horizon_steps and grid.in_bounds(int(row.grid_row), int(row.grid_col)):
            candidates.append(
                IgnitionSpec(
                    row=int(row.grid_row),
                    col=int(row.grid_col),
                    step=step,
                    intensity=1.0,
                )
            )

    findings.append(
        ValidationFinding(
            code="FIRMS_CANDIDATE_IGNITIONS_CREATED",
            severity=FindingSeverity.WARNING,
            component="firms",
            message=(
                f"Converted {len(candidates)} filtered FIRMS hotspot(s) into candidate "
                "IgnitionSpec records under explicit opt-in policy."
            ),
            details={"candidate_count": len(candidates), "reference_start_utc": str(t0)},
        )
    )
    return tuple(candidates), findings

"""Local ERA5-Land regional weather forcing ingestion and scientific normalization.

Official ECMWF ERA5-Land precipitation convention:
    In hourly ERA5-Land forecasts (CDS), total precipitation (`tp`, metres of
    water equivalent) is accumulated from 00:00 UTC to the end of each hourly
    forecast step:
        - 01:00 UTC holds the 1-hour accumulation [00:00, 01:00].
        - H:00 UTC (H = 2..23) holds the H-hour accumulation [00:00, H:00].
        - 00:00 UTC of day D+1 holds the full 24-hour accumulation
          [D 00:00, D+1 00:00].

    De-accumulating into exact hourly increments therefore requires:
        - At 01:00 UTC (daily reset):  inc[i] = tp[i]
        - At all other hours (incl. 00:00 UTC preceded by 23:00 UTC):
                                       inc[i] = tp[i] - tp[i - 1]

    Multiplying raw `tp` directly by 1000 does NOT yield hourly or 10-minute
    rainfall. Unit conversion (m -> mm) is applied ONLY after de-accumulation.

Spatial-resolution limitation:
    ERA5-Land has a native spatial resolution of approximately 0.1° (~9 km),
    far coarser than FIRELINE's 100 m simulation cells. Outputs represent
    regional weather forcing only, NOT measured 100 m observations.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherSeries
from fireline.data.raster import grid_bounds

_ERA5_NATIVE_RESOLUTION = (
    "~0.1 deg (~9 km), hourly reanalysis (regional forcing, NOT 100 m observations)"
)
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_KNOWN_RAW_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp",
        "timestamp_utc",
        "time",
        "valid_time",
        "t2m",
        "temperature_c",
        "d2m",
        "dewpoint_c",
        "relative_humidity_pct",
        "u10",
        "v10",
        "wind_speed_m_s",
        "wind_direction_from_deg",
        "tp",
        "tp_semantics",
        "tp_units",
        "precipitation_mm_per_10min",
        "swvl1",
        "latitude",
        "longitude",
        "provenance",
    }
)


class Era5PrecipitationSemantics(str, Enum):
    """Explicit accumulation semantics for ERA5-Land precipitation inputs."""

    CUMULATIVE_FROM_00UTC = "cumulative_from_00utc"
    DEACCUMULATED_HOURLY = "deaccumulated_hourly"
    DEACCUMULATED_STEP = "deaccumulated_step"


class Era5FirstStepPolicy(str, Enum):
    """Policy for the first row of a cumulative hourly precipitation sequence."""

    REQUIRE_PREDECESSOR = "require_predecessor"
    USE_AS_ANCHOR_AND_DROP = "use_as_anchor_and_drop"


class Era5PrecipitationDownscaling(str, Enum):
    """Temporal disaggregation rule from source interval totals to simulation steps."""

    UNIFORM_MASS_CONSERVING = "uniform_mass_conserving"
    STEP_HOLD_RATE = "step_hold_rate"


@dataclass(frozen=True)
class Era5IngestionConfig:
    """Explicit configuration for ERA5-Land ingestion and precipitation handling.

    When input contains `tp`, `precipitation_semantics` (and `precipitation_units`
    if not provided in source metadata) MUST be declared explicitly — the loader
    never guesses accumulation semantics from the column name `tp` alone.
    """

    precipitation_semantics: Era5PrecipitationSemantics | None = None
    precipitation_units: str | None = None
    first_step_policy: Era5FirstStepPolicy = Era5FirstStepPolicy.REQUIRE_PREDECESSOR
    negative_tolerance_m: float = 0.0
    interpolation: str = "linear_uv"
    precipitation_downscaling: Era5PrecipitationDownscaling = (
        Era5PrecipitationDownscaling.UNIFORM_MASS_CONSERVING
    )

    def __post_init__(self) -> None:
        if self.interpolation not in {"linear_uv", "hold"}:
            raise ValueError(
                f"interpolation must be 'linear_uv' or 'hold', got {self.interpolation!r}"
            )
        if not math.isfinite(self.negative_tolerance_m) or self.negative_tolerance_m < 0.0:
            raise ValueError(
                f"negative_tolerance_m must be finite and >= 0, got {self.negative_tolerance_m}"
            )
        if self.precipitation_units is not None and self.precipitation_units not in {"m", "mm"}:
            raise ValueError(
                f"precipitation_units must be 'm' or 'mm', got {self.precipitation_units!r}"
            )


def get_era5_format_support() -> dict[str, Any]:
    """Report actual runtime availability of ERA5-Land file format readers."""
    has_xarray = importlib.util.find_spec("xarray") is not None
    has_netcdf4 = importlib.util.find_spec("netCDF4") is not None
    has_h5netcdf = importlib.util.find_spec("h5netcdf") is not None
    has_scipy = importlib.util.find_spec("scipy") is not None
    has_cfgrib = importlib.util.find_spec("cfgrib") is not None
    has_eccodes = importlib.util.find_spec("eccodes") is not None
    with rasterio.Env() as env:
        gdal_drivers = env.drivers()
    return {
        "csv": {"supported": True, "backend": "pandas"},
        "json": {"supported": True, "backend": "stdlib json + pandas"},
        "npz": {"supported": True, "backend": "numpy"},
        "netcdf3": {
            "supported": has_scipy or (has_xarray and has_netcdf4),
            "backend": "xarray+netCDF4" if (has_xarray and has_netcdf4) else ("scipy.io.netcdf_file" if has_scipy else None),
        },
        "netcdf4": {
            "supported": has_xarray and (has_netcdf4 or has_h5netcdf),
            "backend": (
                "xarray+netCDF4"
                if (has_xarray and has_netcdf4)
                else ("xarray+h5netcdf" if (has_xarray and has_h5netcdf) else None)
            ),
            "missing_packages": [] if (has_xarray and (has_netcdf4 or has_h5netcdf)) else ["xarray", "netCDF4 (or h5netcdf)"],
        },
        "grib": {
            "supported": (has_xarray and has_cfgrib and has_eccodes),
            "gdal_driver_present": "GRIB" in gdal_drivers,
            "backend": "xarray+cfgrib" if (has_xarray and has_cfgrib and has_eccodes) else None,
            "missing_packages": [] if (has_xarray and has_cfgrib and has_eccodes) else ["xarray", "cfgrib", "eccodes"],
        },
    }


def uv_to_speed_and_wind_from_deg(
    u10: np.ndarray,
    v10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological zonal/meridional wind components (m/s) to speed & FROM deg."""
    u = np.asarray(u10, dtype=np.float64)
    v = np.asarray(v10, dtype=np.float64)
    speed = np.hypot(u, v)
    from_deg = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    from_deg = np.where(speed < 1e-12, 0.0, from_deg)
    return speed, from_deg


def _magnus_relative_humidity_pct(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """Compute relative humidity (%) from air and dewpoint temperatures (°C)."""
    es = np.exp((17.625 * temp_c) / (243.04 + temp_c))
    e = np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
    return np.clip(100.0 * (e / es), 0.0, 100.0)


def _decode_attr(val: Any) -> Any:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def _parse_cf_time(values: np.ndarray, units_str: str) -> pd.Series:
    match = re.match(
        r"^\s*(seconds|minutes|hours|days)\s+since\s+(.+?)\s*$",
        units_str,
        flags=re.IGNORECASE,
    )
    if not match:
        raise DatasetValidationError(f"Unsupported CF time units string: {units_str!r}")
    unit_word = match.group(1).lower()
    origin_str = match.group(2)
    origin = pd.to_datetime(origin_str, utc=True)
    pd_unit = {"seconds": "s", "minutes": "m", "hours": "h", "days": "D"}[unit_word]
    return pd.Series(origin + pd.to_timedelta(np.asarray(values, dtype=np.float64), unit=pd_unit))


def _grid_center_lonlat(grid: GridSpec) -> tuple[float, float]:
    left, bottom, right, top = grid_bounds(grid)
    cx = 0.5 * (left + right)
    cy = 0.5 * (bottom + top)
    inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(cx, cy)
    return float(lon), float(lat)


def _read_era5_netcdf(path: Path, grid: GridSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read NetCDF-3 natively via scipy, or NetCDF-4 via optional xarray+netCDF4/h5netcdf."""
    header = path.read_bytes()[:8]
    is_hdf5_nc4 = header == _HDF5_MAGIC

    has_xarray = importlib.util.find_spec("xarray") is not None
    has_nc4 = importlib.util.find_spec("netCDF4") is not None
    has_h5nc = importlib.util.find_spec("h5netcdf") is not None

    if has_xarray and (has_nc4 or has_h5nc):
        import xarray as xr

        engine = "netcdf4" if has_nc4 else "h5netcdf"
        with xr.open_dataset(path, engine=engine) as ds:
            target_lon, target_lat = _grid_center_lonlat(grid)
            sel_kwargs: dict[str, Any] = {}
            for lat_name in ("latitude", "lat"):
                if lat_name in ds.coords:
                    sel_kwargs[lat_name] = target_lat
                    break
            for lon_name in ("longitude", "lon"):
                if lon_name in ds.coords:
                    sel_kwargs[lon_name] = target_lon
                    break
            sub = ds.sel(sel_kwargs, method="nearest") if sel_kwargs else ds
            meta: dict[str, Any] = {"reader": f"xarray+{engine}"}
            for attr_k, attr_v in ds.attrs.items():
                meta[str(attr_k)] = _decode_attr(attr_v)
            if "tp" in sub.data_vars:
                tp_attrs = {str(k): _decode_attr(v) for k, v in sub["tp"].attrs.items()}
                if "units" in tp_attrs:
                    meta["precipitation_units"] = str(tp_attrs["units"]).strip().lower()
                if "accumulation_semantics" in tp_attrs:
                    meta["precipitation_semantics"] = str(tp_attrs["accumulation_semantics"]).strip().lower()
            df = sub.to_dataframe().reset_index()
            if "valid_time" in df.columns and "timestamp_utc" not in df.columns:
                df["timestamp_utc"] = df["valid_time"]
            elif "time" in df.columns and "timestamp_utc" not in df.columns:
                df["timestamp_utc"] = df["time"]
            return df, meta

    if is_hdf5_nc4:
        raise RuntimeError(
            f"{path.name!r} is a NetCDF-4/HDF5 file, which requires optional packages not installed "
            "in this environment. Install with: pip install xarray netCDF4 (or pip install xarray h5netcdf). "
            "Alternatively export to NetCDF-3, CSV, JSON, or NPZ."
        )

    # Pure-stdlib/scipy fallback for NetCDF-3 Classic / 64-bit offset files.
    from scipy.io import netcdf_file

    with netcdf_file(str(path), "r", mmap=False) as nc:
        meta = {"reader": "scipy.io.netcdf_file (NetCDF-3)"}
        for attr_k, attr_v in getattr(nc, "_attributes", {}).items():
            meta[str(attr_k)] = _decode_attr(attr_v)

        time_name = next((n for n in ("valid_time", "time", "timestamp") if n in nc.variables), None)
        if time_name is None:
            raise DatasetValidationError(
                f"NetCDF-3 file {path.name!r} contains no time variable ('valid_time', 'time', 'timestamp')."
            )
        tvar = nc.variables[time_name]
        t_units = str(_decode_attr(tvar._attributes.get("units", "")))
        t_vals = np.array(tvar.data, copy=True)
        timestamps = _parse_cf_time(t_vals, t_units) if t_units else pd.to_datetime(t_vals, utc=True)

        target_lon, target_lat = _grid_center_lonlat(grid)
        lat_name = next((n for n in ("latitude", "lat") if n in nc.variables), None)
        lon_name = next((n for n in ("longitude", "lon") if n in nc.variables), None)
        lat_idx = (
            int(np.argmin(np.abs(np.array(nc.variables[lat_name].data, dtype=np.float64) - target_lat)))
            if lat_name is not None
            else None
        )
        lon_idx = (
            int(np.argmin(np.abs(np.array(nc.variables[lon_name].data, dtype=np.float64) - target_lon)))
            if lon_name is not None
            else None
        )

        columns: dict[str, Any] = {"timestamp_utc": timestamps}
        skip = {time_name, lat_name, lon_name}
        for vname, var in nc.variables.items():
            if vname in skip:
                continue
            dims = tuple(var.dimensions)
            data = np.array(var.data, dtype=np.float64, copy=True)
            scale = float(_decode_attr(var._attributes.get("scale_factor", 1.0)))
            offset = float(_decode_attr(var._attributes.get("add_offset", 0.0)))
            fill_val = var._attributes.get("_FillValue", None)
            if fill_val is not None:
                fv = float(_decode_attr(fill_val))
                data[data == fv] = np.nan
            data = data * scale + offset

            if dims == (time_name,):
                col_vals = data
            elif len(dims) == 3 and time_name in dims:
                # Reorder slices for (time, lat, lon) or arbitrary axis order.
                slicer = []
                for d in dims:
                    if d == time_name:
                        slicer.append(slice(None))
                    elif d == lat_name and lat_idx is not None:
                        slicer.append(lat_idx)
                    elif d == lon_name and lon_idx is not None:
                        slicer.append(lon_idx)
                    else:
                        slicer.append(0)
                col_vals = np.asarray(data[tuple(slicer)], dtype=np.float64).reshape(-1)
            else:
                continue

            columns[vname] = col_vals
            if vname == "tp":
                v_units = _decode_attr(var._attributes.get("units", None))
                v_sem = _decode_attr(var._attributes.get("accumulation_semantics", None))
                if v_units is not None:
                    meta["precipitation_units"] = str(v_units).strip().lower()
                if v_sem is not None:
                    meta["precipitation_semantics"] = str(v_sem).strip().lower()

        if lat_name is not None and lat_idx is not None:
            meta["selected_grid_latitude"] = float(nc.variables[lat_name].data[lat_idx])
        if lon_name is not None and lon_idx is not None:
            meta["selected_grid_longitude"] = float(nc.variables[lon_name].data[lon_idx])
        return pd.DataFrame(columns), meta


def _read_era5_grib(path: Path, grid: GridSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read GRIB via optional xarray+cfgrib; otherwise raise explicit install error."""
    has_xarray = importlib.util.find_spec("xarray") is not None
    has_cfgrib = importlib.util.find_spec("cfgrib") is not None
    has_eccodes = importlib.util.find_spec("eccodes") is not None

    if has_xarray and has_cfgrib and has_eccodes:
        import xarray as xr

        with xr.open_dataset(path, engine="cfgrib") as ds:
            target_lon, target_lat = _grid_center_lonlat(grid)
            sub = ds.sel(latitude=target_lat, longitude=target_lon, method="nearest")
            meta: dict[str, Any] = {"reader": "xarray+cfgrib"}
            for attr_k, attr_v in ds.attrs.items():
                meta[str(attr_k)] = _decode_attr(attr_v)
            df = sub.to_dataframe().reset_index()
            if "valid_time" in df.columns and "timestamp_utc" not in df.columns:
                df["timestamp_utc"] = df["valid_time"]
            return df, meta

    missing = [
        pkg
        for pkg, ok in (("xarray", has_xarray), ("cfgrib", has_cfgrib), ("eccodes", has_eccodes))
        if not ok
    ]
    raise RuntimeError(
        f"GRIB ingestion for {path.name!r} requires optional dependencies not installed in this "
        f"environment: missing {missing}. Install with: pip install xarray cfgrib (plus the "
        "ecCodes C library, e.g. via conda-forge `eccodes`). Note: GDAL's GRIB driver is present, "
        "but reliable ERA5-Land multi-variable step/accumulation decoding requires ecCodes/cfgrib."
    )


def _read_era5_input(path: Path, grid: GridSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path), {"reader": "pandas.read_csv"}
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return pd.DataFrame(payload), {"reader": "json.list"}
        if isinstance(payload, dict) and "records" in payload:
            meta = dict(payload.get("metadata", {}))
            meta["reader"] = "json.object"
            return pd.DataFrame(payload["records"]), meta
        raise DatasetValidationError(
            f"Unsupported ERA5 JSON structure in {path.name!r}; expected list or dict with 'records'."
        )
    if suffix == ".npz":
        with np.load(path) as npz:
            return pd.DataFrame({k: npz[k] for k in npz.files}), {"reader": "numpy.load"}
    if suffix == ".nc":
        return _read_era5_netcdf(path, grid)
    if suffix in {".grib", ".grb", ".grib2"}:
        return _read_era5_grib(path, grid)
    raise ValueError(f"Unsupported ERA5-Land file format: {suffix}")


def _extract_utc_timestamps(df: pd.DataFrame) -> pd.Series:
    for col in ("timestamp_utc", "timestamp", "valid_time", "time"):
        if col in df.columns:
            ts = pd.to_datetime(df[col], utc=True, errors="coerce")
            if ts.isna().any():
                raise DatasetValidationError(
                    f"ERA5-Land column {col!r} contains unparseable timestamps.",
                    findings=(
                        ValidationFinding(
                            code="ERA5_INVALID_TIMESTAMPS",
                            severity=FindingSeverity.ERROR,
                            component="era5_land",
                            message=f"{int(ts.isna().sum())} timestamp(s) failed UTC parsing.",
                        ),
                    ),
                )
            return ts
    raise DatasetValidationError(
        "ERA5-Land table is missing a timestamp column (expected one of: "
        "'timestamp_utc', 'timestamp', 'valid_time', 'time').",
        findings=(
            ValidationFinding(
                code="ERA5_MISSING_TIMESTAMP",
                severity=FindingSeverity.ERROR,
                component="era5_land",
                message="No recognized timestamp column found in ERA5-Land input.",
            ),
        ),
    )


def _deaccumulate_precipitation(
    norm: pd.DataFrame,
    ts_arr: pd.Series,
    *,
    dt_min: int,
    source_interval_min: float,
    src_meta: dict[str, Any],
    cfg: Era5IngestionConfig,
    findings: list[ValidationFinding],
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, str, dict[str, Any]]:
    """De-accumulate and convert precipitation into mm per source interval.

    Returns:
        (kept_norm_df, kept_ts_series, precip_mm_per_source_interval, conversion_note, details)
    """
    # Self-describing column `precipitation_mm_per_10min` carries explicit interval & units.
    if "precipitation_mm_per_10min" in norm.columns and "tp" not in norm.columns:
        vals = pd.to_numeric(norm["precipitation_mm_per_10min"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(vals).all():
            raise DatasetValidationError(
                "precipitation_mm_per_10min contains non-finite values.",
                findings=(
                    ValidationFinding(
                        code="ERA5_INVALID_PRECIPITATION",
                        severity=FindingSeverity.ERROR,
                        component="era5_land",
                        message="Non-finite values in precipitation_mm_per_10min.",
                    ),
                ),
            )
        if (vals < 0.0).any():
            raise DatasetValidationError(
                "precipitation_mm_per_10min contains negative rainfall values.",
                findings=(
                    ValidationFinding(
                        code="ERA5_NEGATIVE_PRECIPITATION_INCREMENT",
                        severity=FindingSeverity.ERROR,
                        component="era5_land",
                        message=f"Negative rainfall detected (min={float(vals.min()):.6g} mm/10min).",
                    ),
                ),
            )
        return (
            norm,
            ts_arr,
            vals,
            "precipitation_mm_per_10min (already de-accumulated mm/10min)",
            {"semantics": Era5PrecipitationSemantics.DEACCUMULATED_STEP.value, "source_units": "mm"},
        )

    if "tp" not in norm.columns:
        raise DatasetValidationError(
            "ERA5-Land input missing precipitation ('tp' or 'precipitation_mm_per_10min'). "
            "Precipitation is never fabricated silently.",
            findings=(
                ValidationFinding(
                    code="ERA5_MISSING_REQUIRED_VARIABLE",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message="Missing precipitation source variable ('tp' or 'precipitation_mm_per_10min').",
                ),
            ),
        )

    # Resolve explicit semantics (never guess from column name `tp` alone!).
    sem: Era5PrecipitationSemantics | None = cfg.precipitation_semantics
    if sem is None:
        raw_sem = src_meta.get("precipitation_semantics")
        if raw_sem is None and "tp_semantics" in norm.columns:
            uniq = norm["tp_semantics"].dropna().astype(str).str.strip().str.lower().unique()
            if len(uniq) == 1:
                raw_sem = uniq[0]
        if raw_sem is not None:
            try:
                sem = Era5PrecipitationSemantics(str(raw_sem).strip().lower())
            except ValueError as exc:
                raise DatasetValidationError(
                    f"Unknown ERA5 precipitation_semantics value: {raw_sem!r}.",
                    findings=(
                        ValidationFinding(
                            code="ERA5_AMBIGUOUS_PRECIPITATION_SEMANTICS",
                            severity=FindingSeverity.ERROR,
                            component="era5_land",
                            message=f"Invalid precipitation_semantics={raw_sem!r}.",
                        ),
                    ),
                ) from exc

    if sem is None:
        raise DatasetValidationError(
            "Column 'tp' has ambiguous accumulation semantics. Explicitly specify "
            "Era5IngestionConfig(precipitation_semantics=...) or metadata 'precipitation_semantics' "
            "('cumulative_from_00utc', 'deaccumulated_hourly', or 'deaccumulated_step').",
            findings=(
                ValidationFinding(
                    code="ERA5_AMBIGUOUS_PRECIPITATION_SEMANTICS",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message=(
                        "Refused to guess whether 'tp' is cumulative ERA5-Land forecast "
                        "accumulation or already-deaccumulated precipitation."
                    ),
                ),
            ),
        )

    # Resolve explicit units (default to 'm' only if explicitly specified in config or metadata).
    units_str: str | None = cfg.precipitation_units
    if units_str is None:
        raw_u = src_meta.get("precipitation_units")
        if raw_u is None and "tp_units" in norm.columns:
            uniq_u = norm["tp_units"].dropna().astype(str).str.strip().str.lower().unique()
            if len(uniq_u) == 1:
                raw_u = uniq_u[0]
        if raw_u is not None:
            ru = str(raw_u).strip().lower()
            if ru in {"m", "meter", "meters", "metre", "metres", "m of water equivalent"}:
                units_str = "m"
            elif ru in {"mm", "millimeter", "millimeters", "millimetre", "millimetres"}:
                units_str = "mm"
            else:
                raise DatasetValidationError(
                    f"Unsupported ERA5 precipitation units: {raw_u!r}. Expected 'm' or 'mm'."
                )
    if units_str is None:
        raise DatasetValidationError(
            "Precipitation units for 'tp' are missing. Specify precipitation_units ('m' or 'mm') "
            "in Era5IngestionConfig or source metadata.",
            findings=(
                ValidationFinding(
                    code="ERA5_MISSING_PRECIPITATION_UNITS",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message="Refused to assume units for 'tp' without explicit metadata.",
                ),
            ),
        )

    tp_raw = pd.to_numeric(norm["tp"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(tp_raw).all():
        raise DatasetValidationError(
            "ERA5-Land 'tp' contains missing or non-finite values.",
            findings=(
                ValidationFinding(
                    code="ERA5_INVALID_PRECIPITATION",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message=f"{int((~np.isfinite(tp_raw)).sum())} non-finite value(s) in 'tp'.",
                ),
            ),
        )

    # Convert negative tolerance into source units.
    tol_native = cfg.negative_tolerance_m if units_str == "m" else cfg.negative_tolerance_m * 1000.0
    if (tp_raw < -tol_native).any():
        bad_idx = int(np.argmin(tp_raw))
        raise DatasetValidationError(
            f"ERA5-Land 'tp' contains negative raw value {tp_raw[bad_idx]:.8g} {units_str} "
            f"at {ts_arr.iloc[bad_idx].isoformat()}.",
            findings=(
                ValidationFinding(
                    code="ERA5_NEGATIVE_PRECIPITATION_INCREMENT",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message=f"Negative raw precipitation at {ts_arr.iloc[bad_idx].isoformat()}.",
                    details={"timestamp_utc": ts_arr.iloc[bad_idx].isoformat(), "value": float(tp_raw[bad_idx])},
                ),
            ),
        )

    scale_to_mm = 1000.0 if units_str == "m" else 1.0
    if sem == Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC:
        # Strict hourly UTC spacing check for cumulative forecast sequences.
        if len(ts_arr) >= 2:
            diffs_min = ts_arr.diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
            bad_gaps = np.where(np.abs(diffs_min - 60.0) > 1e-6)[0]
            if len(bad_gaps) > 0:
                gi = int(bad_gaps[0])
                raise DatasetValidationError(
                    "ERA5-Land cumulative precipitation sequence has missing or non-hourly timestamps "
                    f"between {ts_arr.iloc[gi].isoformat()} and {ts_arr.iloc[gi + 1].isoformat()} "
                    f"(gap={diffs_min[gi]:.2f} min; expected exactly 60 min).",
                    findings=(
                        ValidationFinding(
                            code="ERA5_MISSING_TIMESTAMPS",
                            severity=FindingSeverity.ERROR,
                            component="era5_land",
                            message=(
                                f"Cumulative ERA5-Land tp requires strict 60-min spacing; found "
                                f"{diffs_min[gi]:.2f} min gap at {ts_arr.iloc[gi].isoformat()}."
                            ),
                            details={
                                "prev_timestamp_utc": ts_arr.iloc[gi].isoformat(),
                                "next_timestamp_utc": ts_arr.iloc[gi + 1].isoformat(),
                                "gap_minutes": float(diffs_min[gi]),
                            },
                        ),
                    ),
                )

        inc_native = np.full(len(tp_raw), np.nan, dtype=np.float64)
        keep_mask = np.ones(len(tp_raw), dtype=bool)
        t0 = ts_arr.iloc[0]

        if t0.hour == 1 and t0.minute == 0:
            # Official reset hour: 01:00 UTC is the exact [00:00, 01:00] 1-hour total.
            inc_native[0] = tp_raw[0]
        else:
            if cfg.first_step_policy == Era5FirstStepPolicy.REQUIRE_PREDECESSOR:
                raise DatasetValidationError(
                    f"Cumulative ERA5-Land tp sequence starts at {t0.isoformat()} without its "
                    "preceding hour. At 00:00 UTC, tp holds the preceding 24-hour total; at "
                    f"{t0.hour:02d}:00 UTC, it holds the {t0.hour}-hour total from 00:00 UTC. "
                    "Include the preceding hour or opt into first_step_policy='use_as_anchor_and_drop'.",
                    findings=(
                        ValidationFinding(
                            code="ERA5_CUMULATIVE_INITIAL_BOUNDARY_AMBIGUOUS",
                            severity=FindingSeverity.ERROR,
                            component="era5_land",
                            message=(
                                f"Cannot recover 1-hour increment for initial cumulative timestamp "
                                f"{t0.isoformat()} without preceding hour."
                            ),
                            details={"first_timestamp_utc": t0.isoformat()},
                        ),
                    ),
                )
            keep_mask[0] = False
            findings.append(
                ValidationFinding(
                    code="ERA5_CUMULATIVE_INITIAL_ANCHOR_DROPPED",
                    severity=FindingSeverity.INFO,
                    component="era5_land",
                    message=(
                        f"Initial cumulative record {t0.isoformat()} used strictly as boundary anchor "
                        "and dropped from de-accumulated hourly output."
                    ),
                    details={"dropped_timestamp_utc": t0.isoformat()},
                )
            )

        for i in range(1, len(tp_raw)):
            ti = ts_arr.iloc[i]
            if ti.hour == 1 and ti.minute == 0:
                # Official daily reset: do NOT subtract previous day's 00:00 UTC 24h accumulation.
                inc_native[i] = tp_raw[i]
            else:
                # Covers H=2..23 AND 00:00 UTC preceded by 23:00 UTC of day D-1.
                inc_native[i] = tp_raw[i] - tp_raw[i - 1]

        norm_out = norm.loc[keep_mask].reset_index(drop=True)
        ts_out = ts_arr.loc[keep_mask].reset_index(drop=True)
        inc_kept = inc_native[keep_mask]
        if len(inc_kept) == 0:
            raise DatasetValidationError(
                "No valid hourly precipitation increments remain after dropping initial anchor."
            )

        clamped_count = 0
        min_clamped = 0.0
        for j, val in enumerate(inc_kept):
            if val < -tol_native:
                tj = ts_out.iloc[j]
                raise DatasetValidationError(
                    f"Negative de-accumulated precipitation increment {val:.8g} {units_str} "
                    f"at {tj.isoformat()} (exceeds tolerance {tol_native:.3g} {units_str}).",
                    findings=(
                        ValidationFinding(
                            code="ERA5_NEGATIVE_PRECIPITATION_INCREMENT",
                            severity=FindingSeverity.ERROR,
                            component="era5_land",
                            message=(
                                f"De-accumulated tp diff at {tj.isoformat()} is negative "
                                f"({val:.8g} {units_str}); refusing to clamp silently to zero."
                            ),
                            details={
                                "timestamp_utc": tj.isoformat(),
                                "increment_native": float(val),
                                "units": units_str,
                                "tolerance_native": float(tol_native),
                            },
                        ),
                    ),
                )
            if val < 0.0:
                clamped_count += 1
                min_clamped = min(min_clamped, float(val))
                inc_kept[j] = 0.0

        if clamped_count > 0:
            findings.append(
                ValidationFinding(
                    code="ERA5_PRECIP_TINY_NEGATIVE_CLAMPED",
                    severity=FindingSeverity.WARNING,
                    component="era5_land",
                    message=(
                        f"Clamped {clamped_count} tiny negative cumulative difference(s) "
                        f"(min={min_clamped:.3e} {units_str}) within explicit tolerance "
                        f"{tol_native:.3e} {units_str}."
                    ),
                    details={
                        "clamped_count": clamped_count,
                        "min_value_native": min_clamped,
                        "tolerance_native": float(tol_native),
                    },
                )
            )

        inc_mm = inc_kept * scale_to_mm
        note = (
            f"tp ({units_str}, cumulative_from_00utc) -> official ECMWF daily-reset "
            f"de-accumulation (01:00 UTC reset, 00:00 UTC = tp(00)-tp(23)) -> mm/hr (*{scale_to_mm:g})"
        )
        details = {
            "semantics": sem.value,
            "source_units": units_str,
            "source_accumulation_interval_min": 60.0,
            "first_step_policy": cfg.first_step_policy.value,
        }
        return norm_out, ts_out, inc_mm, note, details

    # DEACCUMULATED_HOURLY or DEACCUMULATED_STEP
    inc_kept = tp_raw.copy()
    if (inc_kept < -tol_native).any():
        bad_idx = int(np.argmin(inc_kept))
        raise DatasetValidationError(
            f"De-accumulated precipitation contains negative value {inc_kept[bad_idx]:.8g} "
            f"{units_str} at {ts_arr.iloc[bad_idx].isoformat()}.",
            findings=(
                ValidationFinding(
                    code="ERA5_NEGATIVE_PRECIPITATION_INCREMENT",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message=f"Negative de-accumulated precipitation at {ts_arr.iloc[bad_idx].isoformat()}.",
                ),
            ),
        )
    inc_kept = np.where(inc_kept < 0.0, 0.0, inc_kept)
    inc_mm = inc_kept * scale_to_mm
    interval_label = "60 min" if sem == Era5PrecipitationSemantics.DEACCUMULATED_HOURLY else f"{source_interval_min:.0f} min"
    note = f"tp ({units_str}, {sem.value}, interval={interval_label}) -> mm (*{scale_to_mm:g})"
    details = {
        "semantics": sem.value,
        "source_units": units_str,
        "source_accumulation_interval_min": (
            60.0 if sem == Era5PrecipitationSemantics.DEACCUMULATED_HOURLY else source_interval_min
        ),
    }
    return norm, ts_arr, inc_mm, note, details


def load_era5_land(
    path: str | Path,
    grid: GridSpec,
    *,
    config: Era5IngestionConfig | None = None,
    step_minutes: int | None = None,
    horizon_steps: int | None = None,
    interpolation: str | None = None,
) -> tuple[WeatherSeries, pd.DataFrame, list[ValidationFinding]]:
    """Load and normalize local ERA5-Land weather forcing into WeatherSeries."""
    cfg = config or Era5IngestionConfig()
    if interpolation is not None and interpolation != cfg.interpolation:
        cfg = Era5IngestionConfig(
            precipitation_semantics=cfg.precipitation_semantics,
            precipitation_units=cfg.precipitation_units,
            first_step_policy=cfg.first_step_policy,
            negative_tolerance_m=cfg.negative_tolerance_m,
            interpolation=interpolation,
            precipitation_downscaling=cfg.precipitation_downscaling,
        )

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"ERA5-Land weather file not found: {file_path}")

    raw_df, src_meta = _read_era5_input(file_path, grid)
    if raw_df.empty:
        raise DatasetValidationError(f"ERA5-Land file {file_path.name!r} contains zero rows.")

    findings: list[ValidationFinding] = []
    unknown_cols = sorted(set(raw_df.columns) - _KNOWN_RAW_COLUMNS)
    if unknown_cols:
        findings.append(
            ValidationFinding(
                code="ERA5_UNKNOWN_COLUMNS_PRESERVED",
                severity=FindingSeverity.INFO,
                component="era5_land",
                message=(
                    f"Preserved {len(unknown_cols)} additional ERA5-Land source column(s): "
                    f"{unknown_cols}."
                ),
                details={"unknown_columns": unknown_cols},
            )
        )

    dt_min = int(step_minutes if step_minutes is not None else grid.step_minutes)
    timestamps = _extract_utc_timestamps(raw_df)
    if timestamps.duplicated().any():
        dup_vals = sorted({str(t) for t in timestamps[timestamps.duplicated()]})
        raise DatasetValidationError(
            f"ERA5-Land input contains {int(timestamps.duplicated().sum())} duplicate timestamp(s): {dup_vals[:5]}.",
            findings=(
                ValidationFinding(
                    code="ERA5_DUPLICATE_TIMESTAMPS",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message=f"Duplicate UTC timestamps detected: {dup_vals[:5]}.",
                    details={"duplicate_timestamps": dup_vals},
                ),
            ),
        )

    norm = raw_df.copy(deep=True)
    norm["timestamp_utc"] = timestamps
    norm = norm.sort_values("timestamp_utc").reset_index(drop=True)
    ts_arr = norm["timestamp_utc"]

    if len(ts_arr) >= 2:
        diffs_min = ts_arr.diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
        source_interval_min = float(np.median(diffs_min))
        if source_interval_min <= 0:
            raise DatasetValidationError("ERA5-Land timestamps must be strictly increasing.")
    else:
        source_interval_min = float(dt_min)

    # Precipitation de-accumulation FIRST (may drop initial anchor row if opted in).
    norm, ts_arr, precip_mm_per_src, precip_conversion, precip_details = _deaccumulate_precipitation(
        norm,
        ts_arr,
        dt_min=dt_min,
        source_interval_min=source_interval_min,
        src_meta=src_meta,
        cfg=cfg,
        findings=findings,
    )
    precip_interval_min = float(precip_details.get("source_accumulation_interval_min", source_interval_min))
    norm["precip_mm_per_source_interval"] = precip_mm_per_src

    # Temperature (K -> °C when t2m is provided).
    if "temperature_c" in norm.columns:
        temp_c = pd.to_numeric(norm["temperature_c"], errors="coerce").to_numpy(dtype=np.float64)
        temp_conversion = "temperature_c (native °C)"
    elif "t2m" in norm.columns:
        t2m = pd.to_numeric(norm["t2m"], errors="coerce").to_numpy(dtype=np.float64)
        temp_c = t2m - 273.15
        temp_conversion = "t2m (K -> °C via -273.15)"
    else:
        raise DatasetValidationError(
            "ERA5-Land input missing temperature ('t2m' or 'temperature_c').",
            findings=(
                ValidationFinding(
                    code="ERA5_MISSING_REQUIRED_VARIABLE",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message="Neither 't2m' nor 'temperature_c' was found in ERA5-Land input.",
                ),
            ),
        )

    # Relative humidity (% directly or Magnus-Tetens from d2m/dewpoint_c).
    if "relative_humidity_pct" in norm.columns:
        rh_pct = pd.to_numeric(norm["relative_humidity_pct"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        rh_conversion = "relative_humidity_pct (native %)"
    elif "d2m" in norm.columns or "dewpoint_c" in norm.columns:
        if "dewpoint_c" in norm.columns:
            dew_c = pd.to_numeric(norm["dewpoint_c"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            dew_c = pd.to_numeric(norm["d2m"], errors="coerce").to_numpy(dtype=np.float64) - 273.15
        rh_pct = _magnus_relative_humidity_pct(temp_c, dew_c)
        rh_conversion = "derived from d2m/t2m via Magnus-Tetens formula"
    else:
        raise DatasetValidationError(
            "ERA5-Land input missing humidity ('relative_humidity_pct', 'd2m', or 'dewpoint_c'). "
            "Humidity is never fabricated silently.",
            findings=(
                ValidationFinding(
                    code="ERA5_MISSING_REQUIRED_VARIABLE",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message="Missing humidity source variable; cannot fabricate relative_humidity_pct.",
                ),
            ),
        )

    # Wind components (wraparound-safe u/v interpolation).
    if "u10" in norm.columns and "v10" in norm.columns:
        u10 = pd.to_numeric(norm["u10"], errors="coerce").to_numpy(dtype=np.float64)
        v10 = pd.to_numeric(norm["v10"], errors="coerce").to_numpy(dtype=np.float64)
        wind_ref_h: float | None = 10.0
        wind_h_sem = "10m_era5_land_reanalysis"
        wind_conversion = "u10/v10 (10 m height, m/s) -> 10 m wind speed & meteorological FROM bearing"
    elif "wind_speed_m_s" in norm.columns and "wind_direction_from_deg" in norm.columns:
        ws_raw = pd.to_numeric(norm["wind_speed_m_s"], errors="coerce").to_numpy(dtype=np.float64)
        wd_raw = pd.to_numeric(norm["wind_direction_from_deg"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        rad = np.radians(wd_raw)
        u10 = -ws_raw * np.sin(rad)
        v10 = -ws_raw * np.cos(rad)
        raw_h = src_meta.get("wind_reference_height_m")
        if raw_h is not None:
            wind_ref_h = float(raw_h)
            wind_h_sem = f"{wind_ref_h:g}m_source_metadata"
        else:
            wind_ref_h = None
            wind_h_sem = "unspecified_source_table"
        wind_conversion = (
            f"wind_speed_m_s/wind_direction_from_deg (native, height={wind_h_sem})"
        )
    else:
        raise DatasetValidationError(
            "ERA5-Land input missing wind variables ('u10'+'v10' or 'wind_speed_m_s'+'wind_direction_from_deg').",
            findings=(
                ValidationFinding(
                    code="ERA5_MISSING_REQUIRED_VARIABLE",
                    severity=FindingSeverity.ERROR,
                    component="era5_land",
                    message="Missing wind components in ERA5-Land input.",
                ),
            ),
        )

    # Target simulation time axis.
    t0 = ts_arr.iloc[0]
    src_elapsed_min = ((ts_arr - t0).dt.total_seconds() / 60.0).to_numpy(dtype=np.float64)
    if horizon_steps is not None:
        n_steps = int(horizon_steps)
    else:
        n_steps = int(math.floor(src_elapsed_min[-1] / dt_min)) + 1
    dst_elapsed_min = np.arange(n_steps, dtype=np.float64) * dt_min

    # Instantaneous variables: linear_uv or hold.
    if cfg.interpolation == "linear_uv" and len(src_elapsed_min) >= 2:
        dst_temp = np.interp(dst_elapsed_min, src_elapsed_min, temp_c)
        dst_rh = np.clip(np.interp(dst_elapsed_min, src_elapsed_min, rh_pct), 0.0, 100.0)
        dst_u = np.interp(dst_elapsed_min, src_elapsed_min, u10)
        dst_v = np.interp(dst_elapsed_min, src_elapsed_min, v10)
    else:
        idx = np.clip(
            np.searchsorted(src_elapsed_min, dst_elapsed_min, side="right") - 1,
            0,
            len(src_elapsed_min) - 1,
        )
        dst_temp = temp_c[idx]
        dst_rh = np.clip(rh_pct[idx], 0.0, 100.0)
        dst_u = u10[idx]
        dst_v = v10[idx]

    # Precipitation totals: mass-conserving interval disaggregation (NEVER linear point interp).
    if abs(precip_interval_min - dt_min) <= 1e-6:
        p_idx = np.clip(
            np.searchsorted(src_elapsed_min, dst_elapsed_min, side="right") - 1,
            0,
            len(src_elapsed_min) - 1,
        )
        dst_precip = precip_mm_per_src[p_idx]
        disagg_note = "native_step_match (no disaggregation needed)"
    else:
        p_idx = np.clip(
            np.searchsorted(src_elapsed_min, dst_elapsed_min, side="right") - 1,
            0,
            len(src_elapsed_min) - 1,
        )
        dst_precip = precip_mm_per_src[p_idx] * (dt_min / precip_interval_min)
        disagg_note = (
            f"{cfg.precipitation_downscaling.value} "
            f"(each {precip_interval_min:.0f}-min total divided into "
            f"{precip_interval_min / dt_min:.3g} equal {dt_min}-min steps; "
            "ESTIMATED regional disaggregation, NOT observed 10-min rainfall)"
        )

    dst_ws, dst_wd_from = uv_to_speed_and_wind_from_deg(dst_u, dst_v)
    dst_timestamps = t0 + pd.to_timedelta(dst_elapsed_min, unit="m")

    weather_df = pd.DataFrame(
        {
            "step": np.arange(n_steps, dtype=np.int64),
            "elapsed_minutes": (np.arange(n_steps, dtype=np.int64) * dt_min),
            "timestamp_utc": dst_timestamps.astype(str),
            "temperature_c": dst_temp,
            "relative_humidity_pct": dst_rh,
            "wind_speed_m_s": dst_ws,
            "wind_direction_from_deg": dst_wd_from,
            "precipitation_mm_per_10min": dst_precip,
            "provenance": "ERA5_LAND_REGIONAL_FORCING_ESTIMATED",
        }
    )

    norm["temperature_c_normalized"] = temp_c
    norm["relative_humidity_pct_normalized"] = rh_pct
    norm["u10_m_s"] = u10
    norm["v10_m_s"] = v10

    prov = LayerProvenance(
        kind=ProvenanceKind.ESTIMATED,
        source_name=f"ERA5-Land local file ({file_path.name})",
        source_identifier=file_path.name,
        source_url="https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land",
        source_date=f"{ts_arr.iloc[0].isoformat()} .. {ts_arr.iloc[-1].isoformat()}",
        units="C, %, m/s, deg_from, mm/10min (normalized from native ERA5-Land)",
        native_crs="EPSG:4326",
        native_resolution=_ERA5_NATIVE_RESOLUTION,
        target_crs=grid.crs,
        target_resolution=f"{grid.cell_size_m:.1f} m regional forcing, {dt_min} min step",
        resampling_method=(
            f"instantaneous={cfg.interpolation}; precipitation={cfg.precipitation_downscaling.value} "
            f"({precip_interval_min:.0f} min -> {dt_min} min)"
        ),
        processing_steps=(
            f"reader={src_meta.get('reader', 'unknown')}",
            temp_conversion,
            rh_conversion,
            wind_conversion,
            precip_conversion,
            f"precipitation_disaggregation={disagg_note}",
        ),
        limitations=(
            "ERA5-Land (~0.1° / ~9 km) is much coarser than FIRELINE's 100 m cells. "
            "Values represent regional weather forcing only, NOT measured 100 m observations. "
            "10-metre wind components (u10/v10) represent 10 m open/regional reference height, "
            "NOT sheltered midflame wind speed. "
            "10-minute precipitation is temporally disaggregated from coarser accumulation "
            "totals, NOT observed 10-minute rainfall."
        ),
        attribution="Copernicus Climate Change Service (C3S) / ECMWF ERA5-Land",
    )
    series = WeatherSeries(
        records=weather_df,
        step_minutes=dt_min,
        provenance=prov,
        convention_note=(
            f"Regional ERA5-Land forcing aligned to {dt_min}-min interval-start steps "
            f"(inst={cfg.interpolation}, precip={cfg.precipitation_downscaling.value}, "
            f"wind_height={wind_h_sem}). "
            f"Source UTC window: {ts_arr.iloc[0].isoformat()} .. {ts_arr.iloc[-1].isoformat()}."
        ),
        wind_reference_height_m=wind_ref_h,
        wind_height_semantics=wind_h_sem,
    )
    findings.append(
        ValidationFinding(
            code="ERA5_REGIONAL_FORCING_ALIGNED",
            severity=FindingSeverity.INFO,
            component="era5_land",
            message=(
                f"Aligned {len(norm)} ERA5-Land record(s) ({precip_interval_min:.0f}-min precip interval) "
                f"to {n_steps} {dt_min}-min step(s). Regional forcing & disaggregated rainfall — "
                "NOT observed 100 m or 10-min measurements."
            ),
            details={
                "source_rows_output": int(len(norm)),
                "output_steps": n_steps,
                "interpolation": cfg.interpolation,
                "precipitation_downscaling": cfg.precipitation_downscaling.value,
                "precipitation": precip_details,
                "start_utc": ts_arr.iloc[0].isoformat(),
                "end_utc": ts_arr.iloc[-1].isoformat(),
            },
        )
    )
    return series, norm, findings

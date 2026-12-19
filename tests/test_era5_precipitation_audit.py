"""Phase 2.1 scientific audit tests for ERA5-Land precipitation & NetCDF/GRIB support."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import netcdf_file

from fireline import (
    DatasetValidationError,
    Era5FirstStepPolicy,
    Era5IngestionConfig,
    Era5PrecipitationDownscaling,
    Era5PrecipitationSemantics,
    ProvenanceKind,
    get_era5_format_support,
    load_canonical_grid_spec,
    load_era5_land,
)


def _hourly_df(timestamps: list[str], tp_vals: list[float]) -> pd.DataFrame:
    n = len(timestamps)
    return pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "t2m": [295.15] * n,
            "d2m": [285.15] * n,
            "u10": [2.0] * n,
            "v10": [0.0] * n,
            "tp": tp_vals,
        }
    )


def test_ambiguous_tp_without_semantics_is_rejected(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    csv_path = tmp_path / "ambig.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T02:00:00Z"],
        [0.001, 0.003],
    ).to_csv(csv_path, index=False)

    with pytest.raises(DatasetValidationError) as exc:
        load_era5_land(csv_path, grid)
    assert any(f.code == "ERA5_AMBIGUOUS_PRECIPITATION_SEMANTICS" for f in exc.value.findings)


def test_cumulative_normal_sequence_and_mass_conserving_disaggregation(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    csv_path = tmp_path / "cum_normal.csv"
    # Official ECMWF cumulative from 00:00 UTC:
    # 01:00 -> 0.001 m (1.0 mm hr)
    # 02:00 -> 0.004 m (3.0 mm hr)
    # 03:00 -> 0.004 m (0.0 mm hr)
    # 04:00 -> 0.010 m (6.0 mm hr)
    _hourly_df(
        [
            "2023-03-15T01:00:00Z",
            "2023-03-15T02:00:00Z",
            "2023-03-15T03:00:00Z",
            "2023-03-15T04:00:00Z",
        ],
        [0.001, 0.004, 0.004, 0.010],
    ).to_csv(csv_path, index=False)

    cfg = Era5IngestionConfig(
        precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
        precipitation_units="m",
        precipitation_downscaling=Era5PrecipitationDownscaling.UNIFORM_MASS_CONSERVING,
    )
    ws, raw_df, _ = load_era5_land(csv_path, grid, config=cfg)

    assert np.allclose(raw_df["precip_mm_per_source_interval"].to_numpy(), [1.0, 3.0, 0.0, 6.0])
    # First 6 steps (00..50 min) correspond to hour 1 -> total must equal exactly 1.0 mm!
    p = ws.records["precipitation_mm_per_10min"].to_numpy()
    assert math.isclose(float(p[0:6].sum()), 1.0, abs_tol=1e-9)
    assert math.isclose(float(p[6:12].sum()), 3.0, abs_tol=1e-9)
    assert math.isclose(float(p[12:18].sum()), 0.0, abs_tol=1e-9)
    assert ws.provenance is not None
    assert ws.provenance.kind == ProvenanceKind.ESTIMATED
    assert "NOT observed 10-minute rainfall" in ws.provenance.limitations


def test_daily_reset_00utc_and_01utc_boundary(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    csv_path = tmp_path / "daily_boundary.csv"
    # Crossing midnight:
    # Day 1 22:00 -> 0.010 m (anchor)
    # Day 1 23:00 -> 0.012 m (+2.0 mm)
    # Day 2 00:00 -> 0.015 m (24h total; +3.0 mm over 23:00..00:00)
    # Day 2 01:00 -> 0.002 m (RESET! exact 2.0 mm, NOT 0.002 - 0.015!)
    # Day 2 02:00 -> 0.005 m (+3.0 mm)
    _hourly_df(
        [
            "2023-03-15T22:00:00Z",
            "2023-03-15T23:00:00Z",
            "2023-03-16T00:00:00Z",
            "2023-03-16T01:00:00Z",
            "2023-03-16T02:00:00Z",
        ],
        [0.010, 0.012, 0.015, 0.002, 0.005],
    ).to_csv(csv_path, index=False)

    # Strict default rejects starting at 22:00 without predecessor
    strict_cfg = Era5IngestionConfig(
        precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
        precipitation_units="m",
        first_step_policy=Era5FirstStepPolicy.REQUIRE_PREDECESSOR,
    )
    with pytest.raises(DatasetValidationError) as exc:
        load_era5_land(csv_path, grid, config=strict_cfg)
    assert any(f.code == "ERA5_CUMULATIVE_INITIAL_BOUNDARY_AMBIGUOUS" for f in exc.value.findings)

    # Opt-in anchor drop gives exact increments [2.0, 3.0, 2.0, 3.0] mm
    anchor_cfg = Era5IngestionConfig(
        precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
        precipitation_units="m",
        first_step_policy=Era5FirstStepPolicy.USE_AS_ANCHOR_AND_DROP,
    )
    _, raw_df, findings = load_era5_land(csv_path, grid, config=anchor_cfg)
    assert np.allclose(raw_df["precip_mm_per_source_interval"].to_numpy(), [2.0, 3.0, 2.0, 3.0])
    assert any(f.code == "ERA5_CUMULATIVE_INITIAL_ANCHOR_DROPPED" for f in findings)


def test_starting_at_00utc_rejected_by_default_and_anchored_cleanly(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    csv_path = tmp_path / "start_00.csv"
    _hourly_df(
        ["2023-03-16T00:00:00Z", "2023-03-16T01:00:00Z", "2023-03-16T02:00:00Z"],
        [0.025, 0.001, 0.004],
    ).to_csv(csv_path, index=False)

    with pytest.raises(DatasetValidationError) as exc:
        load_era5_land(
            csv_path,
            grid,
            config=Era5IngestionConfig(
                precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
                precipitation_units="m",
            ),
        )
    assert any(f.code == "ERA5_CUMULATIVE_INITIAL_BOUNDARY_AMBIGUOUS" for f in exc.value.findings)

    _, raw_df, _ = load_era5_land(
        csv_path,
        grid,
        config=Era5IngestionConfig(
            precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
            precipitation_units="m",
            first_step_policy=Era5FirstStepPolicy.USE_AS_ANCHOR_AND_DROP,
        ),
    )
    assert np.allclose(raw_df["precip_mm_per_source_interval"].to_numpy(), [1.0, 3.0])


def test_missing_duplicate_and_negative_differences_rejected(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    cfg = Era5IngestionConfig(
        precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
        precipitation_units="m",
    )

    # Missing timestamp (gap 02:00 -> 04:00)
    gap_csv = tmp_path / "gap.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T02:00:00Z", "2023-03-15T04:00:00Z"],
        [0.001, 0.002, 0.005],
    ).to_csv(gap_csv, index=False)
    with pytest.raises(DatasetValidationError) as exc_gap:
        load_era5_land(gap_csv, grid, config=cfg)
    assert any(f.code == "ERA5_MISSING_TIMESTAMPS" for f in exc_gap.value.findings)

    # Duplicate timestamp
    dup_csv = tmp_path / "dup.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T01:00:00Z"],
        [0.001, 0.001],
    ).to_csv(dup_csv, index=False)
    with pytest.raises(DatasetValidationError) as exc_dup:
        load_era5_land(dup_csv, grid, config=cfg)
    assert any(f.code == "ERA5_DUPLICATE_TIMESTAMPS" for f in exc_dup.value.findings)

    # Negative cumulative difference (strict default refuses silent zero clamping)
    neg_csv = tmp_path / "neg.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T02:00:00Z"],
        [0.005, 0.002],
    ).to_csv(neg_csv, index=False)
    with pytest.raises(DatasetValidationError) as exc_neg:
        load_era5_land(neg_csv, grid, config=cfg)
    assert any(f.code == "ERA5_NEGATIVE_PRECIPITATION_INCREMENT" for f in exc_neg.value.findings)

    # Tiny negative quantization noise within explicit tolerance clamps WITH warning
    tiny_csv = tmp_path / "tiny_neg.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T02:00:00Z"],
        [0.0050000, 0.0049995],
    ).to_csv(tiny_csv, index=False)
    _, raw_tiny, findings_tiny = load_era5_land(
        tiny_csv,
        grid,
        config=Era5IngestionConfig(
            precipitation_semantics=Era5PrecipitationSemantics.CUMULATIVE_FROM_00UTC,
            precipitation_units="m",
            negative_tolerance_m=1e-6,
        ),
    )
    assert math.isclose(float(raw_tiny.loc[1, "precip_mm_per_source_interval"]), 0.0)
    assert any(f.code == "ERA5_PRECIP_TINY_NEGATIVE_CLAMPED" for f in findings_tiny)


def test_deaccumulated_mm_and_m_units(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    mm_csv = tmp_path / "deacc_mm.csv"
    _hourly_df(
        ["2023-03-15T01:00:00Z", "2023-03-15T02:00:00Z"],
        [3.0, 6.0],
    ).to_csv(mm_csv, index=False)

    ws_mm, raw_mm, _ = load_era5_land(
        mm_csv,
        grid,
        config=Era5IngestionConfig(
            precipitation_semantics=Era5PrecipitationSemantics.DEACCUMULATED_HOURLY,
            precipitation_units="mm",
        ),
    )
    assert np.allclose(raw_mm["precip_mm_per_source_interval"].to_numpy(), [3.0, 6.0])
    assert math.isclose(float(ws_mm.get_step(0).precipitation_mm_per_10min), 0.5, abs_tol=1e-9)


def test_netcdf3_reader_and_netcdf4_grib_clear_errors(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    fmt = get_era5_format_support()
    assert fmt["csv"]["supported"] is True
    assert fmt["netcdf3"]["supported"] is True

    # Write a real 3D NetCDF-3 Classic fixture via scipy.io.netcdf_file
    nc_path = tmp_path / "era5_fixture.nc"
    with netcdf_file(str(nc_path), "w") as nc:
        nc.createDimension("time", 3)
        nc.createDimension("latitude", 2)
        nc.createDimension("longitude", 2)
        tvar = nc.createVariable("time", "d", ("time",))
        tvar[:] = [1.0, 2.0, 3.0]
        tvar.units = "hours since 2023-03-15 00:00:00"
        latv = nc.createVariable("latitude", "d", ("latitude",))
        latv[:] = [11.4, 11.5]
        lonv = nc.createVariable("longitude", "d", ("longitude",))
        lonv[:] = [76.6, 76.7]

        for name, vals in (
            ("t2m", [293.15, 294.15, 295.15]),
            ("d2m", [283.15, 283.15, 283.15]),
            ("u10", [3.0, 3.0, 3.0]),
            ("v10", [4.0, 4.0, 4.0]),
            ("tp", [0.001, 0.003, 0.006]),
        ):
            v = nc.createVariable(name, "d", ("time", "latitude", "longitude"))
            arr = np.zeros((3, 2, 2), dtype=np.float64)
            for ti, val in enumerate(vals):
                arr[ti, :, :] = val
            v[:] = arr
            if name == "tp":
                v.units = "m"
                v.accumulation_semantics = "cumulative_from_00utc"

    ws, raw_df, _ = load_era5_land(nc_path, grid)
    assert np.allclose(raw_df["precip_mm_per_source_interval"].to_numpy(), [1.0, 2.0, 3.0])
    assert math.isclose(ws.get_step(0).temperature_c, 20.0, abs_tol=1e-6)

    # Simulated NetCDF-4/HDF5 header fails honestly if xarray+netCDF4 not installed
    if not fmt["netcdf4"]["supported"]:
        nc4_path = tmp_path / "fake_nc4.nc"
        nc4_path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)
        with pytest.raises(RuntimeError, match="NetCDF-4/HDF5"):
            load_era5_land(nc4_path, grid)

    # GRIB fails honestly when cfgrib/eccodes not installed
    if not fmt["grib"]["supported"]:
        grib_path = tmp_path / "fake.grib"
        grib_path.write_bytes(b"GRIB\x00\x00\x00\x00")
        with pytest.raises(RuntimeError, match="cfgrib"):
            load_era5_land(grib_path, grid)

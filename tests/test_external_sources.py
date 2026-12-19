"""Offline tests for WorldCover 2021, NASA FIRMS CSV, and ERA5-Land local ingestion.

All sample files created in tmp_path are controlled test fixtures, NOT real observations.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    DatasetValidationError,
    Era5IngestionConfig,
    Era5PrecipitationSemantics,
    FirmsIgnitionConversionPolicy,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    derive_burnable_mask_from_worldcover,
    firms_to_candidate_ignitions,
    load_canonical_grid_spec,
    load_era5_land,
    load_firms_csv,
    uv_to_speed_and_wind_from_deg,
    validate_worldcover_layer,
)


def test_worldcover_vocabulary_and_unknown_code_handling() -> None:
    arr = np.full((64, 64), 10, dtype=np.uint16)
    arr[0:5, 0:5] = 80    # Permanent water (non-burnable)
    arr[5:10, 0:5] = 95   # Mangroves (valid 2021 class)
    arr[10:12, 0:5] = 111 # Unknown class code (must be preserved, not remapped)
    prov = LayerProvenance(kind=ProvenanceKind.MEASURED, source_name="fixture_wc", units="class")
    layer = Layer2D(name="landcover_code", data=arr, units="class", provenance=prov, is_categorical=True)

    findings = validate_worldcover_layer(layer)
    assert any(f.code == "WORLDCOVER_UNKNOWN_CLASS_CODES" for f in findings)
    assert 111 in layer.data  # preserved verbatim

    bm, bm_findings = derive_burnable_mask_from_worldcover(layer)
    assert bm.provenance.kind == ProvenanceKind.DERIVED
    assert bm.derived_from == ("landcover_code",)
    assert bm.data[0, 0] == 0    # water (always excluded)
    assert bm.data[6, 0] == 0    # mangroves (conservative default: excluded until opted in)
    assert bm.data[10, 0] == 0   # unknown conservatively excluded
    assert bm.data[30, 30] == 1  # tree cover (core vegetation candidate)
    assert any(f.code == "BURNABLE_MASK_UNKNOWN_CLASS_EXCLUDED" for f in bm_findings)


def test_firms_csv_parsing_and_explicit_conversion_policy(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    csv_path = tmp_path / "fixture_firms.csv"
    pd.DataFrame(
        [
            {
                "latitude": 11.4100,
                "longitude": 76.6950,
                "acq_date": "2023-03-15",
                "acq_time": "805",
                "confidence": "h",
                "frp": 14.2,
                "satellite": "N21",
                "instrument": "VIIRS",
                "custom_attr": "keep_me",
            },
            {
                "latitude": 12.5000,  # outside grid
                "longitude": 77.5000,
                "acq_date": "2023-03-15",
                "acq_time": "0835",
                "confidence": "l",
                "frp": 2.1,
                "satellite": "N21",
                "instrument": "VIIRS",
                "custom_attr": "outside",
            },
        ]
    ).to_csv(csv_path, index=False)

    df, prov, findings = load_firms_csv(csv_path, grid=grid)
    assert prov.kind == ProvenanceKind.MEASURED
    assert "NOT guaranteed ignition points" in prov.limitations
    assert len(df) == 2
    assert "custom_attr" in df.columns
    assert str(df.loc[0, "observation_time_utc"]) == "2023-03-15 08:05:00+00:00"
    assert bool(df.loc[0, "in_grid_bounds"]) is True
    assert bool(df.loc[1, "in_grid_bounds"]) is False
    assert any(f.code == "FIRMS_OBSERVATIONS_LOADED" for f in findings)

    # Automatic conversion MUST fail without explicit acknowledgement
    with pytest.raises(DatasetValidationError) as exc:
        firms_to_candidate_ignitions(df, grid, FirmsIgnitionConversionPolicy())
    assert any(f.code == "FIRMS_CONVERSION_POLICY_REQUIRED" for f in exc.value.findings)

    # Explicit opt-in converts only in-bounds high-confidence detection
    cands, c_findings = firms_to_candidate_ignitions(
        df,
        grid,
        FirmsIgnitionConversionPolicy(
            acknowledge_hotspot_not_ignition=True,
            reference_start_utc="2023-03-15T08:00:00Z",
        ),
    )
    assert len(cands) == 1
    assert cands[0].step == 0
    assert any(f.code == "FIRMS_CANDIDATE_IGNITIONS_CREATED" for f in c_findings)


@pytest.mark.parametrize(
    ("u10", "v10", "expected_from_deg"),
    [
        (0.0, -5.0, 0.0),    # Blows South -> FROM North
        (-5.0, 0.0, 90.0),   # Blows West  -> FROM East
        (0.0, 5.0, 180.0),   # Blows North -> FROM South
        (5.0, 0.0, 270.0),   # Blows East  -> FROM West
    ],
)
def test_uv_to_speed_and_wind_from_deg(u10: float, v10: float, expected_from_deg: float) -> None:
    ws, wd = uv_to_speed_and_wind_from_deg(np.array([u10]), np.array([v10]))
    assert math.isclose(float(ws[0]), 5.0, abs_tol=1e-9)
    assert math.isclose(float(wd[0]), expected_from_deg, abs_tol=1e-9)


def test_era5_land_normalization_units_and_missing_vars(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    era5_csv = tmp_path / "fixture_era5.csv"
    pd.DataFrame(
        [
            {
                "timestamp_utc": "2023-03-15T00:00:00Z",
                "t2m": 293.15,      # 20.0 °C
                "d2m": 283.15,      # 10.0 °C -> RH ~52.4%
                "u10": 3.0,         # blowing East
                "v10": 4.0,         # blowing North -> speed 5.0
                "tp": 0.006,        # 6 mm/hr -> 1.0 mm/10min
                "swvl1": 0.25,
                "extra_sensor_flag": "ok",
            },
            {
                "timestamp_utc": "2023-03-15T01:00:00Z",
                "t2m": 295.15,      # 22.0 °C
                "d2m": 285.15,      # 12.0 °C
                "u10": 3.0,
                "v10": 4.0,
                "tp": 0.0,
                "swvl1": 0.24,
                "extra_sensor_flag": "ok",
            },
        ]
    ).to_csv(era5_csv, index=False)

    cfg = Era5IngestionConfig(
        precipitation_semantics=Era5PrecipitationSemantics.DEACCUMULATED_HOURLY,
        precipitation_units="m",
        interpolation="linear_uv",
    )
    ws, raw_df, findings = load_era5_land(era5_csv, grid, config=cfg)
    assert ws.num_steps == 7  # 0, 10, 20, 30, 40, 50, 60 min
    assert ws.provenance is not None
    assert ws.provenance.kind == ProvenanceKind.ESTIMATED
    assert "~0.1 deg" in (ws.provenance.native_resolution or "")
    s0 = ws.get_step(0)
    assert math.isclose(s0.temperature_c, 20.0, abs_tol=1e-6)
    assert math.isclose(s0.wind_speed_m_s, 5.0, abs_tol=1e-6)
    assert math.isclose(s0.precipitation_mm_per_10min, 1.0, abs_tol=1e-6)
    assert 50.0 < s0.relative_humidity_pct < 55.0
    assert "extra_sensor_flag" in raw_df.columns
    assert any(f.code == "ERA5_UNKNOWN_COLUMNS_PRESERVED" for f in findings)

    # Missing humidity must fail honestly rather than fabricating values
    bad_json = tmp_path / "missing_rh.json"
    bad_json.write_text(
        json.dumps([{"timestamp_utc": "2023-03-15T00:00:00Z", "t2m": 293.15, "u10": 1.0, "v10": 0.0, "tp": 0.0}]),
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError) as exc:
        load_era5_land(bad_json, grid, config=cfg)
    assert any(f.code == "ERA5_MISSING_REQUIRED_VARIABLE" for f in exc.value.findings)

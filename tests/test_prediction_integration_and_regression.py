"""Phase 5 end-to-end integration, immutability, and Phase 1-4.2 raw hash regression."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from fireline import (
    ASSET_UNAVAILABLE_STATUS,
    DEFAULT_DATA_DIR,
    HEURISTIC_OUTPUT_SEMANTICS,
    IgnitionRiskMode,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    RealGeospatialConfig,
    SimulationConfig,
    compute_ignition_risk,
    compute_vulnerability,
    load_canonical_grid_spec,
    load_dev_dataset,
    load_real_dataset,
    run_simulation,
)


def test_end_to_end_dev_and_real_immutability_and_json_determinism() -> None:
    dev_ds = load_dev_dataset()
    raw_elev = dev_ds.elevation_m.data.copy()
    raw_moist = dev_ds.fuel_moisture_pct.data.copy()

    risk1 = compute_ignition_risk(dev_ds, mode="risk_baseline", step=18)
    risk2 = compute_ignition_risk(dev_ds, mode="risk_baseline", step=18)
    assert np.array_equal(risk1.ignition_risk_score, risk2.ignition_risk_score, equal_nan=True)
    s1, s2 = risk1.summary(), risk2.summary()
    s1.pop("runtime_ms", None)
    s2.pop("runtime_ms", None)
    assert s1 == s2
    assert json.loads(risk1.to_json_summary())["output_semantics"] == HEURISTIC_OUTPUT_SEMANTICS

    sim = run_simulation(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=24, seed=20261219),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
    )
    arr_copy = sim.arrival_time_minutes.copy()
    v1 = compute_vulnerability(dev_ds, sim)
    v2 = compute_vulnerability(dev_ds, sim)
    assert np.array_equal(v1.vulnerability_score, v2.vulnerability_score, equal_nan=True)
    vs1, vs2 = v1.summary(), v2.summary()
    vs1.pop("runtime_ms", None)
    vs2.pop("runtime_ms", None)
    assert vs1 == vs2
    assert vs1["asset_capability_status"] == ASSET_UNAVAILABLE_STATUS

    # Source arrays & arrival_time_minutes remain completely untouched
    assert np.array_equal(dev_ds.elevation_m.data, raw_elev)
    assert np.array_equal(dev_ds.fuel_moisture_pct.data, raw_moist)
    assert np.array_equal(sim.arrival_time_minutes, arr_copy, equal_nan=True)

    # Real Ooty GeoTIFF dataset (if acquired locally): runs offline, zero synthetic substitution
    raw_real = Path("data/raw/real")
    if (raw_real / "copernicus").is_dir() and (raw_real / "worldcover").is_dir():
        real_ds = load_real_dataset(
            raw_real,
            config=RealGeospatialConfig(
                target_grid=load_canonical_grid_spec(),
                derive_terrain=True,
                derive_burnable_mask=True,
                forbid_synthetic=True,
            ),
        )
        real_risk = compute_ignition_risk(
            real_ds, mode=IgnitionRiskMode.RISK_BASELINE, forbid_synthetic=True
        )
        assert real_risk.output_semantics == HEURISTIC_OUTPUT_SEMANTICS
        assert real_risk.is_calibrated_probability is False
        assert "fuel_load_kg_m2" in real_risk.capability_report.missing_features
        assert "wind_speed_m_s" in real_risk.capability_report.missing_features
        assert "aspect_slope_drying_proxy" not in real_risk.active_weights
        assert real_risk.data_adequacy["status"] == "LIMITED_PARTIAL_INPUTS_INDEX_ONLY"
        assert real_risk.data_adequacy["calibrated_probability_supported"] is False
        assert any("FUEL_LOAD_FALLBACK_ACTIVE" in w for w in real_risk.warnings)
        assert any("PARTIAL_FEATURE_SET_RENORMALIZED" in w for w in real_risk.warnings)
        assert any("DATA_ADEQUACY_WARNING" in w for w in real_risk.warnings)


def test_raw_synthetic_and_real_geotiff_hashes_preserved_in_phase5() -> None:
    expected = {
        DEFAULT_DATA_DIR / "fireline_dev_64x64.npz": "a837becbcb6d",
        DEFAULT_DATA_DIR / "metadata.json": "db7fa3883d8e",
        DEFAULT_DATA_DIR / "scenarios.json": "4b2b850eaa54",
        DEFAULT_DATA_DIR / "weather_timeseries.csv": "e295131195ce",
        DEFAULT_DATA_DIR / "firefighting_units.csv": "4c5deeb8c135",
    }
    for path, prefix in expected.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()[:12] == prefix

    real_dem = Path("data/raw/real/copernicus/copernicus_dem_N11E076_window.tif")
    real_wc = Path("data/raw/real/worldcover/esa_worldcover_2021_N09E075_window.tif")
    if real_dem.is_file():
        assert hashlib.sha256(real_dem.read_bytes()).hexdigest().startswith("e061f51fb35e")
    if real_wc.is_file():
        assert hashlib.sha256(real_wc.read_bytes()).hexdigest().startswith("c590c2e7a09a")

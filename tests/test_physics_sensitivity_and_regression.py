"""Phase 4 tests for sensitivity analysis, monotonicity, and raw-data regression."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from fireline import (
    DEFAULT_DATA_DIR,
    ParameterRangeSpec,
    PhysicsInputMode,
    SimulationConfig,
    load_dev_dataset,
    run_sensitivity_analysis,
)


def test_sensitivity_analysis_monotonicity_and_determinism() -> None:
    ds = load_dev_dataset()
    specs = (
        ParameterRangeSpec("base_ros_m_per_min", 2.0, 4.0, 8.0, "m/min", "test"),
        ParameterRangeSpec("fuel_load_multiplier", 0.7, 1.0, 1.3, "dimensionless", "test"),
    )
    cfg = SimulationConfig(horizon_steps=18, step_minutes=10, seed=20261219)
    rep1 = run_sensitivity_analysis(
        ds,
        scenario="S01_SINGLE_IGNITION",
        parameter_specs=specs,
        sim_config=cfg,
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    rep2 = run_sensitivity_analysis(
        ds,
        scenario="S01_SINGLE_IGNITION",
        parameter_specs=specs,
        sim_config=cfg,
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )

    assert rep1.frequency_label == "EMPIRICAL_SCENARIO_FREQUENCY_NOT_CALIBRATED_PROBABILITY"
    assert np.array_equal(rep1.empirical_arrival_frequency, rep2.empirical_arrival_frequency)
    d1, d2 = rep1.to_dict(), rep2.to_dict()
    d1["nominal"].pop("runtime_ms", None)
    d2["nominal"].pop("runtime_ms", None)
    for c1, c2 in zip(d1["cases"], d2["cases"]):
        c1.pop("runtime_ms", None)
        c2.pop("runtime_ms", None)
    assert d1 == d2
    assert float(rep1.empirical_arrival_frequency.min()) >= 0.0
    assert float(rep1.empirical_arrival_frequency.max()) <= 1.0

    by_id = {c.case_id: c for c in rep1.cases}
    # Higher base_ros increases total affected cells and burned area
    assert by_id["base_ros_m_per_min:high"].total_affected_cells >= rep1.nominal_case.total_affected_cells
    assert rep1.nominal_case.total_affected_cells >= by_id["base_ros_m_per_min:low"].total_affected_cells
    assert by_id["base_ros_m_per_min:high"].max_front_extent_m >= by_id["base_ros_m_per_min:low"].max_front_extent_m

    for c in (rep1.nominal_case, *rep1.cases):
        assert c.fuel_mass_conservation_error_kg == pytest.approx(0.0, abs=10.0)


def test_raw_synthetic_and_real_geotiff_hashes_preserved_in_phase4() -> None:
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

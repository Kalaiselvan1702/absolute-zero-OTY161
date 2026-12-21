"""Phase 4 tests for fuel/moisture monotonicity, capability modes, and strict provenance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fireline import (
    DatasetValidationError,
    EstimatedFuelWeatherProfile,
    FuelPolicy,
    IgnitionEvent,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    RealGeospatialConfig,
    SimulationConfig,
    assess_physics_capabilities,
    compute_fuel_factor,
    compute_moisture_factor,
    evaluate_neighbor_links,
    load_canonical_grid_spec,
    load_dev_dataset,
    load_real_dataset,
    run_simulation,
)
from tests.test_physics_directional_wind_terrain import _controlled_dataset


def test_fuel_and_moisture_monotonicity_and_extinction() -> None:
    p = PhysicsSpreadParameters(moisture_extinction_pct=40.0)

    # Zero fuel => zero factor; higher fuel => strictly higher until max_fuel_factor
    ff = compute_fuel_factor(np.array([0.0, 0.3, 1.0, 2.0]), p)
    assert ff[0] == 0.0
    assert ff[1] < ff[2] < ff[3]

    # Higher moisture => lower factor; >= extinction => exact 0.0
    fm = compute_moisture_factor(np.array([5.0, 15.0, 30.0, 40.0, 55.0]), p)
    assert fm[0] > fm[1] > fm[2] > 0.0
    assert fm[3] == 0.0 and fm[4] == 0.0

    # End-to-end link rate responds monotonically
    low_fuel_ds = _controlled_dataset(fuel_kg_m2=0.4, moisture_pct=15.0, wind_speed_m_s=0.0)
    high_fuel_ds = _controlled_dataset(fuel_kg_m2=1.6, moisture_pct=15.0, wind_speed_m_s=0.0)
    wet_ds = _controlled_dataset(fuel_kg_m2=1.6, moisture_pct=35.0, wind_speed_m_s=0.0)
    ext_ds = _controlled_dataset(fuel_kg_m2=1.6, moisture_pct=40.0, wind_speed_m_s=0.0)

    r_low = evaluate_neighbor_links(low_fuel_ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT)[0].ros_m_per_min
    r_high = evaluate_neighbor_links(high_fuel_ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT)[0].ros_m_per_min
    r_wet = evaluate_neighbor_links(wet_ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT)[0].ros_m_per_min
    r_ext = evaluate_neighbor_links(ext_ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT)[0].ros_m_per_min

    assert r_high > r_low > 0.0
    assert r_high > r_wet > 0.0
    assert r_ext == 0.0


def test_strict_mode_rejects_synthetic_and_incomplete_real_datasets() -> None:
    syn_ds = load_dev_dataset()
    p = PhysicsSpreadParameters()

    with pytest.raises(DatasetValidationError) as exc_syn:
        assess_physics_capabilities(syn_ds, p, PhysicsInputMode.STRICT_PHYSICAL_INPUTS)
    assert any(f.code == "SYNTHETIC_INPUT_IN_STRICT_MODE" for f in exc_syn.value.findings)

    # Real Ooty dataset (if acquired locally) lacks fuel_load, fuel_moisture, weather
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
        with pytest.raises(DatasetValidationError) as exc_real:
            assess_physics_capabilities(real_ds, p, PhysicsInputMode.STRICT_PHYSICAL_INPUTS)
        assert any(f.code == "MISSING_PHYSICAL_INPUT" for f in exc_real.value.findings)

        # Explicit estimated mode MUST fail if profile omits any missing input
        with pytest.raises(DatasetValidationError):
            assess_physics_capabilities(
                real_ds,
                p,
                PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
                EstimatedFuelWeatherProfile(profile_name="incomplete", fuel_load_kg_m2=1.0),
            )

        # Explicit complete estimated profile runs cleanly and marks uncalibrated status
        profile = EstimatedFuelWeatherProfile(
            profile_name="ooty_demo_estimate_only",
            landcover_fuel_load_kg_m2={10: 1.4, 30: 0.4, 40: 0.45},
            fuel_moisture_pct=16.0,
            wind_speed_m_s=3.5,
            wind_direction_from_deg=240.0,
        )
        model = PhysicsInformedSpreadModel(
            input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
            estimated_profile=profile,
        )
        res = run_simulation(
            real_ds,
            ignitions=[IgnitionEvent(event_id="demo_ooty", row=32, col=32, step=0)],
            config=SimulationConfig(
                horizon_steps=6,
                fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL,
                abstract_demo_fuel_kg_m2=1.0,
                seed=1,
            ),
            spread_model=model,
        )
        assert res.capability_report["input_mode"] == "explicit_estimated_scenario"
        assert "elevation_m" in res.capability_report["measured_inputs"]
        assert "slope_deg" in res.capability_report["derived_inputs"]
        assert "fuel_load_kg_m2" in res.capability_report["estimated_or_synthetic_inputs"]


def test_synthetic_dev_dry_fuel_override_and_immutability() -> None:
    ds = load_dev_dataset()
    assert ds.fuel_moisture_pct is not None
    raw_moist = ds.fuel_moisture_pct.data.copy()

    res_nom = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=18, seed=1),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
    )
    res_dry = run_simulation(
        ds,
        scenario="S03_DRY_FUEL",  # applies fuel_moisture_multiplier=0.70 override
        config=SimulationConfig(horizon_steps=18, seed=1),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
    )
    assert res_nom.fuel_provenance.kind == ProvenanceKind.SYNTHETIC
    assert res_dry.spread_diagnostics["effective_moisture_multiplier"] == pytest.approx(0.70)
    assert np.array_equal(ds.fuel_moisture_pct.data, raw_moist)

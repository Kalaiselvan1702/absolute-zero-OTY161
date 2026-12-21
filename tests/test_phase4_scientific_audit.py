"""Phase 4.1 audit tests: scenario provenance, wind height, MTT burnout persistence & mass tolerance."""
from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    SOLVER_FORMULATION_NAME,
    CellState,
    CompletionReason,
    DatasetValidationError,
    Era5IngestionConfig,
    Era5PrecipitationSemantics,
    FUEL_MASS_REL_TOL,
    FirelineDataset,
    FrontPersistencePolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    ParameterProvenanceKind,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    RealGeospatialConfig,
    SimulationConfig,
    WeatherSeries,
    apply_controlled_layer_override,
    apply_controlled_weather_override,
    assess_physics_capabilities,
    build_scenario_a_flat_zero_wind,
    build_scenario_b_cardinal_wind,
    build_scenario_c_planar_slope,
    build_scenario_d_fuel_moisture,
    compute_wind_factor,
    load_canonical_grid_spec,
    load_dev_dataset,
    load_era5_land,
    load_real_dataset,
    run_simulation,
    summarize_scenario_provenance,
)
from tests.test_physics_directional_wind_terrain import _controlled_dataset


def _measured_dem_dataset() -> FirelineDataset:
    base = build_scenario_a_flat_zero_wind()
    g = base.grid
    r_idx, c_idx = np.indices(g.shape)
    measured_elev = (1950.0 + 3.0 * r_idx - 2.0 * c_idx).astype(np.float32)
    meas_prov = LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name="Copernicus DEM GLO-30 test fixture",
        source_identifier="copernicus_glo30_test",
        units="m",
        native_resolution="30 m",
    )
    elev_lyr = Layer2D(name="elevation_m", data=measured_elev, units="m", provenance=meas_prov)
    from fireline import derive_slope_and_aspect

    slope_lyr, aspect_lyr, _ = derive_slope_and_aspect(elev_lyr, g)
    assert slope_lyr.provenance.kind == ProvenanceKind.DERIVED
    return FirelineDataset(
        dataset_name="measured_dem_test",
        dataset_status="REAL_TEST_FIXTURE",
        grid=g,
        layers={**base.layers, "elevation_m": elev_lyr, "slope_deg": slope_lyr, "aspect_deg": aspect_lyr},
        weather=base.weather,
    )


def test_controlled_overrides_refuse_measured_and_preserve_parent_lineage() -> None:
    ds_meas = _measured_dem_dataset()
    orig_elev_copy = ds_meas.elevation_m.data.copy()
    flat_elev = np.full(ds_meas.grid.shape, 2000.0, dtype=np.float32)

    # Hard guard: refusing MEASURED or DERIVED provenance on controlled overrides.
    for forbidden in (ProvenanceKind.MEASURED, ProvenanceKind.DERIVED):
        with pytest.raises(DatasetValidationError) as exc:
            apply_controlled_layer_override(
                ds_meas,
                "elevation_m",
                flat_elev,
                reason="attempt_fake_measured",
                override_kind=forbidden,
            )
        assert any(f.code == "CONTROLLED_OVERRIDE_INVALID_PROVENANCE" for f in exc.value.findings)

        with pytest.raises(DatasetValidationError) as exc_w:
            apply_controlled_weather_override(
                ds_meas,
                wind_speed_m_s=5.0,
                wind_direction_from_deg=90.0,
                reason="attempt_fake_measured_weather",
                override_kind=forbidden,
            )
        assert any(f.code == "CONTROLLED_OVERRIDE_INVALID_PROVENANCE" for f in exc_w.value.findings)

    # Valid controlled override records lineage and recomputes slope/aspect without DERIVED/MEASURED.
    overridden = apply_controlled_layer_override(
        ds_meas,
        "elevation_m",
        flat_elev,
        reason="Flat 2000 m control plane",
        override_kind=ProvenanceKind.SYNTHETIC,
    )
    assert np.array_equal(ds_meas.elevation_m.data, orig_elev_copy)
    assert ds_meas.elevation_m.provenance.kind == ProvenanceKind.MEASURED
    assert overridden.elevation_m is not None
    assert overridden.elevation_m.provenance.kind == ProvenanceKind.SYNTHETIC
    assert overridden.slope_deg is not None
    assert overridden.slope_deg.provenance.kind == ProvenanceKind.SYNTHETIC
    assert overridden.aspect_deg is not None
    assert overridden.aspect_deg.provenance.kind == ProvenanceKind.SYNTHETIC
    assert np.allclose(overridden.slope_deg.data, 0.0, atol=1e-6)
    assert "Copernicus DEM GLO-30 test fixture" in overridden.elevation_m.provenance.limitations
    assert "controlled_overrides" in overridden.metadata

    # Builders A-D never mark fabricated surfaces as MEASURED.
    for builder_ds in (
        build_scenario_a_flat_zero_wind(),
        build_scenario_b_cardinal_wind(90.0),
        build_scenario_c_planar_slope(slope_deg=15.0, downslope_aspect_deg=180.0),
        build_scenario_d_fuel_moisture(fuel_load_kg_m2=1.5, fuel_moisture_pct=12.0),
    ):
        prov_rows = summarize_scenario_provenance(builder_ds)
        assert all(r["provenance_kind"] != ProvenanceKind.MEASURED.value for r in prov_rows)

    # Scenario C 15-deg South-facing slope preserves exact analytical slope/aspect as SYNTHETIC.
    sc_c = build_scenario_c_planar_slope(slope_deg=15.0, downslope_aspect_deg=180.0)
    assert sc_c.slope_deg is not None and sc_c.aspect_deg is not None
    assert sc_c.slope_deg.provenance.kind == ProvenanceKind.SYNTHETIC
    assert np.allclose(sc_c.slope_deg.data, 15.0, atol=1e-3)
    assert np.allclose(sc_c.aspect_deg.data, 180.0, atol=1e-2)


def test_scenario_override_downgrades_measured_moisture_in_capability_report() -> None:
    ds_meas = _measured_dem_dataset()
    g = ds_meas.grid
    bm_der = Layer2D(
        name="burnable_mask",
        data=ds_meas.burnable_mask.data,
        units="binary {0,1}",
        provenance=LayerProvenance(kind=ProvenanceKind.DERIVED, source_name="wc_derived", units="binary {0,1}"),
        is_categorical=True,
    )
    fuel_meas = Layer2D(
        name="fuel_load_kg_m2",
        data=ds_meas.fuel_load_kg_m2.data,
        units="kg/m^2",
        provenance=LayerProvenance(kind=ProvenanceKind.MEASURED, source_name="plot_fuel_test", units="kg/m^2"),
    )
    moist_meas = Layer2D(
        name="fuel_moisture_pct",
        data=np.full(g.shape, 20.0, dtype=np.float32),
        units="percent",
        provenance=LayerProvenance(
            kind=ProvenanceKind.MEASURED,
            source_name="field_sensor_test",
            units="percent",
        ),
    )
    assert ds_meas.weather is not None
    weather_est = WeatherSeries(
        records=ds_meas.weather.records,
        step_minutes=10,
        provenance=LayerProvenance(kind=ProvenanceKind.ESTIMATED, source_name="era5_test", units="mixed"),
        wind_reference_height_m=10.0,
        wind_height_semantics="10m_era5_land_reanalysis",
    )
    ds_with_meas_moist = FirelineDataset(
        dataset_name="meas_moisture_override_test",
        dataset_status="REAL_TEST_FIXTURE",
        grid=g,
        layers={
            **ds_meas.layers,
            "burnable_mask": bm_der,
            "fuel_load_kg_m2": fuel_meas,
            "fuel_moisture_pct": moist_meas,
        },
        weather=weather_est,
    )
    cap = assess_physics_capabilities(
        ds_with_meas_moist,
        PhysicsSpreadParameters(),
        PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
        scenario_overrides={"fuel_moisture_multiplier": 0.70},
        fuel_moisture_multiplier=0.70,
    )
    assert "fuel_moisture_pct" not in cap.measured_inputs
    assert "fuel_moisture_pct" in cap.estimated_or_synthetic_inputs
    assert cap.applied_scenario_overrides["fuel_moisture_multiplier"] == 0.70
    assert any("SCENARIO_OVERRIDE_APPLIED" in d for d in cap.diagnostics)


def test_wind_reference_height_metadata_and_waf(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()

    # ERA5 u10/v10 retains 10.0 m reference height.
    era_csv = tmp_path / "era5_u10_v10.csv"
    pd.DataFrame(
        [
            {"timestamp_utc": "2023-03-10T09:00:00Z", "t2m": 295.15, "d2m": 285.15, "u10": 4.0, "v10": 0.0, "tp": 0.0},
            {"timestamp_utc": "2023-03-10T10:00:00Z", "t2m": 296.15, "d2m": 285.15, "u10": 4.0, "v10": 0.0, "tp": 0.0},
        ]
    ).to_csv(era_csv, index=False)
    series, _, _ = load_era5_land(
        era_csv,
        grid,
        config=Era5IngestionConfig(
            precipitation_semantics=Era5PrecipitationSemantics.DEACCUMULATED_HOURLY,
            precipitation_units="m",
        ),
    )
    assert series.wind_reference_height_m == pytest.approx(10.0)
    assert series.wind_height_semantics == "10m_era5_land_reanalysis"
    assert series.get_step(0).wind_reference_height_m == pytest.approx(10.0)

    # Raw synthetic dev CSV has unspecified height and triggers explicit diagnostic.
    dev_ds = load_dev_dataset()
    assert dev_ds.weather is not None
    assert dev_ds.weather.wind_reference_height_m is None
    cap_dev = assess_physics_capabilities(
        dev_ds, PhysicsSpreadParameters(), PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    assert cap_dev.wind_height_metadata["midflame_calibrated"] is False
    assert any("WIND_HEIGHT_UNSPECIFIED" in d for d in cap_dev.diagnostics)

    # Mismatched height without WAF triggers explicit mismatch diagnostic.
    ds_2m = apply_controlled_weather_override(
        build_scenario_a_flat_zero_wind(),
        wind_speed_m_s=5.0,
        wind_direction_from_deg=270.0,
        reason="2m anemometer test",
        wind_reference_height_m=2.0,
        wind_height_semantics="2m_anemometer_test",
    )
    cap_2m = assess_physics_capabilities(
        ds_2m, PhysicsSpreadParameters(), PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    assert any("WIND_HEIGHT_MISMATCH" in d for d in cap_2m.diagnostics)

    # Explicit WAF scales wind speed monotonically and preserves provenance.
    p_raw = PhysicsSpreadParameters()
    p_waf = PhysicsSpreadParameters(
        wind_adjustment_factor=0.40,
        wind_adjustment_provenance="explicit_test_waf_0.4",
    )
    fw_raw, _ = compute_wind_factor(10.0, 270.0, 1.0, 0.0, p_raw)
    fw_waf, _ = compute_wind_factor(10.0, 270.0, 1.0, 0.0, p_waf)
    fw_eq, _ = compute_wind_factor(4.0, 270.0, 1.0, 0.0, p_raw)
    assert float(fw_waf) < float(fw_raw)
    assert float(fw_waf) == pytest.approx(float(fw_eq), rel=1e-9)

    with pytest.raises(ValueError):
        PhysicsSpreadParameters(wind_adjustment_factor=0.0)
    with pytest.raises(ValueError):
        PhysicsSpreadParameters(wind_adjustment_factor=1.2)


def test_source_burnout_and_front_persistence_all_four_cases() -> None:
    # 1. Source burns shorter than travel time (10 min @ 2.5 m/min = p=0.25 < 0.50).
    ds_p025 = _controlled_dataset(rows=7, cols=7, wind_speed_m_s=0.0, fuel_kg_m2=1.0, moisture_pct=0.0)
    cfg_10min = SimulationConfig(
        horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1, early_stop=True
    )
    res_c1_cancel = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c1a", row=3, col=3, step=0)],
        config=cfg_10min,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=2.5, front_persistence_policy=FrontPersistencePolicy.CANCEL_ON_BURNOUT),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    res_c1_bound = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c1b", row=3, col=3, step=0)],
        config=cfg_10min,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=2.5, front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    res_c1_launch = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c1c", row=3, col=3, step=0)],
        config=cfg_10min,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=2.5, front_persistence_policy=FrontPersistencePolicy.PERSIST_AFTER_LAUNCH),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert res_c1_cancel.metrics.burned_cells == 1
    assert res_c1_bound.metrics.burned_cells == 1
    assert res_c1_launch.arrival_time_minutes is not None
    assert res_c1_launch.arrival_time_minutes[3, 4] == pytest.approx(40.0, abs=1e-5)

    # 2. Source burns longer than link travel time -> all 3 policies match identically.
    cfg_long = SimulationConfig(
        horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01
    )
    arrs_long = []
    for pol in (
        FrontPersistencePolicy.CANCEL_ON_BURNOUT,
        FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
        FrontPersistencePolicy.PERSIST_AFTER_LAUNCH,
    ):
        r = run_simulation(
            ds_p025,
            ignitions=[IgnitionEvent(event_id=f"c2_{pol.value}", row=3, col=3, step=0)],
            config=cfg_long,
            spread_model=PhysicsInformedSpreadModel(
                params=PhysicsSpreadParameters(base_ros_m_per_min=15.0, front_persistence_policy=pol),
                input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
            ),
        )
        assert r.arrival_time_minutes is not None
        arrs_long.append(r.arrival_time_minutes)
    assert np.array_equal(arrs_long[0], arrs_long[1])
    assert np.array_equal(arrs_long[1], arrs_long[2])

    # 3. Partial progress p=0.60 >= 0.50 (cardinals) vs p=0.4243 < 0.50 (diagonals) at source burnout (t=10).
    cfg_2steps = SimulationConfig(
        horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1, early_stop=True
    )
    res_c3_cancel = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c3a", row=3, col=3, step=0)],
        config=cfg_2steps,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=6.0, front_persistence_policy=FrontPersistencePolicy.CANCEL_ON_BURNOUT),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    res_c3_bound = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c3b", row=3, col=3, step=0)],
        config=cfg_2steps,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=6.0, front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert res_c3_cancel.metrics.steps_executed == 1
    assert res_c3_cancel.metrics.burned_cells == 1
    # PERSIST_PAST_BOUNDARY does NOT early-stop at step 1, reaches cardinal neighbours at 16.6667 min, cancels diagonals
    assert res_c3_bound.metrics.steps_executed == 2
    assert res_c3_bound.arrival_time_minutes is not None
    assert res_c3_bound.arrival_time_minutes[3, 4] == pytest.approx(100.0 / 6.0, abs=1e-5)
    assert math.isinf(float(res_c3_bound.arrival_time_minutes[4, 4]))

    res_c3_launch = run_simulation(
        ds_p025,
        ignitions=[IgnitionEvent(event_id="c3c", row=3, col=3, step=0)],
        config=SimulationConfig(
            horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1, early_stop=True
        ),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=6.0, front_persistence_policy=FrontPersistencePolicy.PERSIST_AFTER_LAUNCH),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert res_c3_launch.arrival_time_minutes is not None
    assert res_c3_launch.arrival_time_minutes[4, 4] == pytest.approx(
        100.0 * math.sqrt(2.0) / 6.0, abs=1e-4
    )

    # 4. Wind increases at step 1 (t=10) while persisting edge p=0.60 is in flight after burnout.
    w_shift = apply_controlled_weather_override(
        ds_p025,
        wind_speed_m_s=[0.0, 5.0] + [0.0] * (ds_p025.grid.horizon_steps - 2),
        wind_direction_from_deg=270.0,  # blows East (+col) at step 1
        reason="wind_shift_during_persisting_front",
    )
    res_c4 = run_simulation(
        w_shift,
        ignitions=[IgnitionEvent(event_id="c4", row=3, col=3, step=0)],
        config=cfg_2steps,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=6.0, front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert res_c4.arrival_time_minutes is not None
    ros_east_step1 = 6.0 * math.exp(5.0 * 0.18)
    expected_t_east = 10.0 + 40.0 / ros_east_step1
    assert res_c4.arrival_time_minutes[3, 4] == pytest.approx(expected_t_east, abs=1e-5)
    assert res_c4.arrival_time_minutes[3, 4] < res_c4.arrival_time_minutes[3, 2]


def test_parameter_catalog_solver_naming_and_conservation_tolerance() -> None:
    params = PhysicsSpreadParameters()
    assert params.parameter_provenance == ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE
    table = params.parameter_audit_table()
    field_names = {f.name for f in fields(PhysicsSpreadParameters)}
    catalog_names = {row["parameter"] for row in table}
    assert catalog_names == field_names
    for row in table:
        assert row["units"]
        assert row["scientific_role"]
        assert row["source_or_justification"]

    dev_ds = load_dev_dataset()
    res = run_simulation(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=24, seed=42),
        spread_model=PhysicsInformedSpreadModel(
            params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        ),
    )
    assert res.spread_diagnostics["solver_formulation"] == SOLVER_FORMULATION_NAME
    assert res.capability_report["model_formulation"].endswith(SOLVER_FORMULATION_NAME)
    assert res.metrics.fuel_mass_within_tolerance is True
    assert res.metrics.fuel_mass_relative_error <= FUEL_MASS_REL_TOL
    assert any("Rothermel (1972)" in lim for lim in res.model_limitations)

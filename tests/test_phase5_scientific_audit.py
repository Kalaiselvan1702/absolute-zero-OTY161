"""Phase 5.1 Scientific Integrity & Vulnerability Time-Semantics Audit Tests."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    ASSET_UNAVAILABLE_STATUS,
    DEFAULT_HEURISTIC_WEIGHTS,
    HEURISTIC_OUTPUT_SEMANTICS,
    SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY,
    CalibrationMethod,
    CellState,
    ClassifierKind,
    DatasetValidationError,
    FireExposureState,
    FirelineDataset,
    GradientBoostingClassifier,
    GridSpec,
    HeuristicRiskConfig,
    IgnitionEvent,
    IgnitionLabelDataset,
    Layer2D,
    LayerProvenance,
    LogisticRegressionClassifier,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    RandomForestClassifier,
    RealGeospatialConfig,
    SimulationConfig,
    SplitStrategy,
    TimeToImpactCategory,
    TrainedIgnitionModelArtifact,
    TrainingConfig,
    VulnerabilityConfig,
    build_scenario_a_flat_zero_wind,
    build_scenario_c_planar_slope,
    compute_heuristic_ignition_risk,
    compute_ignition_risk,
    compute_vulnerability,
    create_leakage_safe_splits,
    extract_environmental_features,
    grouped_cross_validate,
    load_canonical_grid_spec,
    load_dev_dataset,
    load_real_dataset,
    predict_ignition_risk_with_model,
    run_simulation,
    train_ignition_risk_model,
    validate_ignition_labels,
)


def test_audit_a_aspect_slope_drying_proxy_formula_provenance_and_no_double_counting() -> None:
    # 1. Exact formula & ESTIMATED provenance on non-synthetic DEM
    ds_slope = build_scenario_c_planar_slope(slope_deg=15.0, downslope_aspect_deg=180.0)
    parent_prov = LayerProvenance(
        kind=ProvenanceKind.ESTIMATED,
        source_name="test_copernicus_like_dem",
        source_identifier="TEST-DEM-1",
        source_date="2020-01-01",
        units="m",
        native_crs=ds_slope.grid.crs,
        native_resolution="30 m",
    )
    elev_lyr = Layer2D(
        name="elevation_m",
        data=ds_slope.elevation_m.data,
        units="m",
        provenance=parent_prov,
    )
    bm_est = Layer2D(
        name="burnable_mask",
        data=ds_slope.burnable_mask.data,
        units="binary {0,1}",
        provenance=LayerProvenance(
            kind=ProvenanceKind.DERIVED,
            source_name="test_derived_burnable_mask",
            units="binary {0,1}",
        ),
        is_categorical=True,
    )
    ds_est = FirelineDataset(
        dataset_name="audit_a_est",
        dataset_status="TEST",
        grid=ds_slope.grid,
        layers={"elevation_m": elev_lyr, "burnable_mask": bm_est},
    )
    bundle = extract_environmental_features(ds_est, forbid_synthetic=True)
    assert "solar_drying_exposure" not in bundle.features
    assert "aspect_slope_drying_proxy" in bundle.features
    desc = bundle.descriptors["aspect_slope_drying_proxy"]
    assert desc.provenance.kind == ProvenanceKind.ESTIMATED
    assert desc.provenance.source_identifier == "TEST-DEM-1"
    assert desc.provenance.source_date == "2020-01-01"
    assert "NOT compute solar position" in desc.provenance.limitations

    expected = 0.5 + 0.5 * min(1.0, 15.0 / 20.0) * math.cos(math.radians(180.0 - 202.5))
    assert float(bundle.features["aspect_slope_drying_proxy"][12, 12]) == pytest.approx(
        expected, abs=1e-4
    )

    # 2. Temporal feature without weather provenance uses DERIVED, never MEASURED
    bundle_ts = extract_environmental_features(
        ds_est, observation_timestamp_utc="2023-03-10T12:00:00Z", forbid_synthetic=True
    )
    assert bundle_ts.descriptors["hour_of_day_utc"].provenance.kind == ProvenanceKind.DERIVED

    # 3. Synthetic dev dataset tags aspect_slope_drying_proxy as SYNTHETIC
    dev_bundle = extract_environmental_features(load_dev_dataset())
    assert dev_bundle.descriptors["aspect_slope_drying_proxy"].provenance.kind == ProvenanceKind.SYNTHETIC
    assert "solar_drying_exposure" not in dev_bundle.features

    # 4. Default heuristic weights exclude aspect_slope_drying_proxy to eliminate slope double-counting
    assert "aspect_slope_drying_proxy" not in DEFAULT_HEURISTIC_WEIGHTS
    assert "solar_drying_exposure" not in DEFAULT_HEURISTIC_WEIGHTS
    assert DEFAULT_HEURISTIC_WEIGHTS["slope_deg"] == pytest.approx(0.20, abs=1e-12)
    assert math.isclose(sum(DEFAULT_HEURISTIC_WEIGHTS.values()), 1.0, abs_tol=1e-12)

    # Users may still explicitly opt in to aspect_slope_drying_proxy via custom config
    opt_cfg = HeuristicRiskConfig(
        weights={"slope_deg": 0.5, "aspect_slope_drying_proxy": 0.5},
        require_burnable_mask=True,
    )
    opt_res = compute_heuristic_ignition_risk(ds_est, config=opt_cfg)
    assert "aspect_slope_drying_proxy" in opt_res.active_weights
    assert not any("quartile" in lim.lower() and "not empirical quartiles" not in lim.lower() for lim in opt_res.limitations)

    # 5. Real Ooty risk baseline (if acquired locally): prominent data adequacy warnings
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
        rr = compute_ignition_risk(real_ds, mode="risk_baseline", forbid_synthetic=True)
        summary = rr.summary()
        assert summary["output_semantics"] == HEURISTIC_OUTPUT_SEMANTICS
        assert summary["is_calibrated_probability"] is False
        assert summary["data_adequacy"]["status"] == "LIMITED_PARTIAL_INPUTS_INDEX_ONLY"
        assert summary["data_adequacy"]["calibrated_probability_supported"] is False
        assert any("DATA_ADEQUACY_WARNING" in w for w in summary["warnings"])


def _build_synthetic_arrival_case(
    *,
    cell_r: int = 12,
    cell_c: int = 13,
    arrival_min: float = 20.0,
    horizon_steps: int = 12,
    burnout_at_step_3: bool = True,
) -> tuple[FirelineDataset, object]:
    """Build a deterministic SimulationResult with controlled arrival_time & snapshot states."""
    ds = build_scenario_a_flat_zero_wind()
    sim = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="aud_src", row=12, col=12, step=0)],
        config=SimulationConfig(
            horizon_steps=horizon_steps,
            step_minutes=10,
            fuel_consumption_rate_kg_m2_per_min=0.05,
            early_stop=False,
        ),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=4.0),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    arr = np.full(ds.grid.shape, np.inf, dtype=np.float64)
    arr[12, 12] = 0.0
    arr[cell_r, cell_c] = arrival_min
    # Beyond-horizon test cell (150 min > 120 min horizon)
    arr[12, 15] = float(horizon_steps * 10 + 30)
    # Invalid NaN arrival cell
    arr[14, 14] = np.nan

    new_snaps = []
    for snap in sim.snapshots:
        st = np.full(ds.grid.shape, int(CellState.UNBURNED), dtype=np.int8)
        st[0, 0] = int(CellState.NON_BURNABLE)
        if snap.elapsed_minutes < 20:
            st[12, 12] = int(CellState.BURNING)
        elif snap.elapsed_minutes == 20:
            st[12, 12] = int(CellState.BURNED)
            st[cell_r, cell_c] = int(CellState.BURNING)
        else:
            st[12, 12] = int(CellState.BURNED)
            st[cell_r, cell_c] = int(CellState.BURNED if burnout_at_step_3 else CellState.BURNING)
        new_snaps.append(dataclasses.replace(snap, cell_state=st))

    sim_mod = dataclasses.replace(sim, snapshots=tuple(new_snaps), arrival_time_minutes=arr)
    return ds, sim_mod


def test_audit_b_and_c_vulnerability_time_reference_modes_and_states() -> None:
    ds, sim_mod = _build_synthetic_arrival_case(arrival_min=20.0, burnout_at_step_3=True)

    # Forecast-from-start (as_of = 0.0) and reproducibility
    v0_a = compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=0.0)
    v0_b = compute_vulnerability(ds, sim_mod)
    assert v0_a.assessment_mode == "forecast_from_start"
    assert v0_a.as_of_elapsed_minutes == 0.0
    assert v0_a.output_semantics == SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY
    assert v0_a.asset_capability_status == ASSET_UNAVAILABLE_STATUS
    assert np.array_equal(v0_a.exposure_score, v0_b.exposure_score, equal_nan=True)
    assert np.array_equal(v0_a.vulnerability_score, v0_b.vulnerability_score, equal_nan=True)
    assert int(v0_a.fire_exposure_state[12, 13]) == int(FireExposureState.IMMINENT_FUTURE_ARRIVAL)
    assert float(v0_a.time_to_impact_minutes[12, 13]) == pytest.approx(20.0, abs=1e-5)
    assert float(v0_a.exposure_score[12, 13]) == pytest.approx(85.0, abs=1e-4)

    # Separate components remain directly accessible
    assert v0_a.environmental_sensitivity_score is not None
    assert v0_a.asset_criticality_score is not None
    assert float(v0_a.asset_criticality_score[12, 13]) == 0.0

    # Beyond-horizon arrival (150 min > 120 min) & +inf & NaN UNKNOWN & NON_BURNABLE
    assert int(v0_a.fire_exposure_state[12, 15]) == int(FireExposureState.UNREACHED_WITHIN_HORIZON)
    assert np.isposinf(v0_a.time_to_impact_minutes[12, 15])
    assert int(v0_a.fire_exposure_state[20, 20]) == int(FireExposureState.UNREACHED_WITHIN_HORIZON)
    assert int(v0_a.fire_exposure_state[14, 14]) == int(FireExposureState.UNKNOWN)
    assert not v0_a.valid_mask[14, 14]
    assert int(v0_a.fire_exposure_state[0, 0]) == int(FireExposureState.NON_BURNABLE)

    # t = 10 min: remaining = 10 min (subtracted ONCE, never double-subtracted)
    v10 = compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=10.0)
    assert v10.assessment_mode == "current_state_assessment"
    assert int(v10.fire_exposure_state[12, 13]) == int(FireExposureState.IMMINENT_FUTURE_ARRIVAL)
    assert float(v10.time_to_impact_minutes[12, 13]) == pytest.approx(10.0, abs=1e-5)
    assert float(v10.exposure_score[12, 13]) == pytest.approx(92.5, abs=1e-4)

    # t = 20 min: arrival == t_ref -> ALREADY_BURNING, NEVER a future warning
    v20 = compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=20.0)
    assert int(v20.fire_exposure_state[12, 13]) == int(FireExposureState.ALREADY_BURNING)
    assert float(v20.time_to_impact_minutes[12, 13]) == 0.0
    assert float(v20.exposure_score[12, 13]) == 100.0
    assert int(v20.fire_exposure_state[12, 12]) == int(FireExposureState.ALREADY_AFFECTED)
    assert np.isnan(v20.time_to_impact_minutes[12, 12])

    # t = 30 min (burned): ALREADY_AFFECTED historical impact, NOT a future warning, tti=NaN
    v30 = compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=30.0)
    assert int(v30.fire_exposure_state[12, 13]) == int(FireExposureState.ALREADY_AFFECTED)
    assert int(v30.time_to_impact_category[12, 13]) == int(
        TimeToImpactCategory.ALREADY_AFFECTED_HISTORICAL
    )
    assert np.isnan(v30.time_to_impact_minutes[12, 13])
    assert float(v30.exposure_score[12, 13]) == 0.0
    assert float(v30.vulnerability_score[12, 13]) == 0.0

    # t = 30 min (still burning variant): ALREADY_BURNING, tti=0.0
    _, sim_still = _build_synthetic_arrival_case(arrival_min=20.0, burnout_at_step_3=False)
    v30_still = compute_vulnerability(ds, sim_still, as_of_elapsed_minutes=30.0)
    assert int(v30_still.fire_exposure_state[12, 13]) == int(FireExposureState.ALREADY_BURNING)
    assert float(v30_still.time_to_impact_minutes[12, 13]) == 0.0

    # Reference time beyond final snapshot is rejected explicitly
    with pytest.raises(DatasetValidationError) as exc_beyond:
        compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=150.0)
    assert any(
        f.code == "ASSESSMENT_TIME_BEYOND_FINAL_SNAPSHOT" for f in exc_beyond.value.findings
    )

    # Mismatched evaluation_step vs as_of_elapsed_minutes is rejected explicitly
    with pytest.raises(DatasetValidationError) as exc_mis:
        compute_vulnerability(
            ds,
            sim_mod,
            config=VulnerabilityConfig(evaluation_step=1),
            as_of_elapsed_minutes=20.0,
        )
    assert any(f.code == "SNAPSHOT_ASSESSMENT_TIME_MISMATCH" for f in exc_mis.value.findings)

    # Inter-snapshot time without matching snapshot is rejected explicitly
    with pytest.raises(DatasetValidationError) as exc_inter:
        compute_vulnerability(ds, sim_mod, as_of_elapsed_minutes=15.0)
    assert any(f.code == "SNAPSHOT_ASSESSMENT_TIME_MISMATCH" for f in exc_inter.value.findings)


def test_audit_d_custom_ml_guards_determinism_and_synthetic_separation(tmp_path: Path) -> None:
    # Hyperparameter validation guards
    with pytest.raises(ValueError):
        LogisticRegressionClassifier(l2_reg=-1.0)
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=0)
    with pytest.raises(ValueError):
        GradientBoostingClassifier(learning_rate=0.0)

    # Unfitted predict guard
    with pytest.raises(RuntimeError):
        LogisticRegressionClassifier().predict_raw_score(np.zeros((2, 3)))

    # Synthetic fixture (explicitly SYNTHETIC provenance: 12 events x 12 = 144 rows)
    rng = np.random.default_rng(7)
    grid = GridSpec(rows=64, cols=64, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 6400.0))
    rows = []
    t0 = pd.Timestamp("2023-02-01T06:00:00Z")
    for e in range(12):
        for s in range(12):
            y = 1 if s < 3 else 0
            rows.append(
                {
                    "event_id": f"syn_ev_{e:02d}",
                    "row": (e // 4) * 16 + int(rng.integers(0, 12)),
                    "col": (e % 4) * 16 + int(rng.integers(0, 12)),
                    "timestamp_utc": (t0 + pd.Timedelta(days=3 * e, minutes=10 * s)).isoformat(),
                    "label": y,
                    "spatial_accuracy_m": 100.0,
                    "fuel_moisture_pct": float(rng.normal(10.0 if y else 28.0, 3.0)),
                    "wind_speed_m_s": float(rng.normal(8.0 if y else 2.0, 1.5)),
                }
            )
    lbl_ds = IgnitionLabelDataset(
        records=pd.DataFrame(rows),
        feature_names=("fuel_moisture_pct", "wind_speed_m_s"),
        feature_units={"fuel_moisture_pct": "percent", "wind_speed_m_s": "m/s"},
        grid=grid,
        provenance=LayerProvenance(
            kind=ProvenanceKind.SYNTHETIC,
            source_name="audit_d_synthetic_fixture",
            units="mixed",
        ),
        positive_definition="synthetic unit-test positive",
        negative_definition="synthetic unit-test negative",
    )

    # Default production config strictly rejects synthetic fixture
    with pytest.raises(DatasetValidationError) as exc_prod:
        validate_ignition_labels(lbl_ds, TrainingConfig())
    assert any(f.code == "SYNTHETIC_LABELS_FORBIDDEN" for f in exc_prod.value.findings)

    # Internal verification runs deterministically with zero group leakage
    cfg = TrainingConfig(
        classifier_kind=ClassifierKind.GRADIENT_BOOSTING,
        calibration_method=CalibrationMethod.PLATT,
        split_strategy=SplitStrategy.EVENT_GROUPED,
        forbid_synthetic_labels=False,
        seed=12345,
    )
    a1 = train_ignition_risk_model(lbl_ds, config=cfg)
    a2 = train_ignition_risk_model(lbl_ds, config=cfg)
    assert a1.to_dict() == a2.to_dict()
    assert a1.is_synthetic_verification_only is True
    assert a1.implementation_backend == "fireline_native_numpy_scipy"

    df_val, _ = validate_ignition_labels(lbl_ds, cfg)
    splits = create_leakage_safe_splits(df_val, cfg)
    assert set(splits.group_labels[splits.fit_idx]).isdisjoint(splits.group_labels[splits.cal_idx])
    assert set(splits.group_labels[splits.fit_idx]).isdisjoint(splits.group_labels[splits.test_idx])
    assert set(splits.group_labels[splits.cal_idx]).isdisjoint(splits.group_labels[splits.test_idx])

    cv_folds = grouped_cross_validate(lbl_ds, cfg)
    assert len(cv_folds) == 3

    saved = tmp_path / "syn_art.json"
    a1.save_json(saved)
    reloaded = TrainedIgnitionModelArtifact.load_json(saved)
    grid_ds = build_scenario_a_flat_zero_wind()

    with pytest.raises(DatasetValidationError) as exc_fs:
        predict_ignition_risk_with_model(grid_ds, reloaded, forbid_synthetic=True)
    assert any(f.code == "SYNTHETIC_MODEL_ARTIFACT_FORBIDDEN" for f in exc_fs.value.findings)

    p1 = predict_ignition_risk_with_model(grid_ds, a1, forbid_synthetic=False)
    p2 = predict_ignition_risk_with_model(grid_ds, reloaded, forbid_synthetic=False)
    assert np.array_equal(p1.ignition_risk_score, p2.ignition_risk_score, equal_nan=True)

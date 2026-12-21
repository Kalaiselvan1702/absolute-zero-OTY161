"""Phase 5 tests for optional ML guards, leakage-safe splitting, calibration & evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CALIBRATED_ML_OUTPUT_SEMANTICS,
    UNCALIBRATED_ML_OUTPUT_SEMANTICS,
    CalibrationMethod,
    ClassifierKind,
    DatasetValidationError,
    DuplicateEventPolicy,
    GridSpec,
    IgnitionLabelDataset,
    LayerProvenance,
    ProvenanceKind,
    SplitStrategy,
    TrainedIgnitionModelArtifact,
    TrainingConfig,
    build_scenario_a_flat_zero_wind,
    compute_ignition_risk,
    create_leakage_safe_splits,
    grouped_cross_validate,
    load_dev_dataset,
    predict_ignition_risk_with_model,
    train_ignition_risk_model,
    validate_ignition_labels,
)


def _make_synthetic_algorithm_test_label_dataset(
    *,
    n_events: int = 12,
    samples_per_event: int = 12,
    imbalance_pos_rate: float = 0.25,
    seed: int = 2026,
    provenance_kind: ProvenanceKind = ProvenanceKind.SYNTHETIC,
    source_is_raw_hotspot: bool = False,
    source_is_synthetic_scenario: bool = False,
    include_duplicates: bool = False,
    spatial_accuracy_m: float = 100.0,
) -> IgnitionLabelDataset:
    """Synthetic RNG fixture strictly for internal ML algorithm verification (NOT real Ooty records)."""
    rng = np.random.default_rng(seed)
    grid = GridSpec(rows=64, cols=64, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 6400.0))
    rows_out: list[dict] = []
    t0 = pd.Timestamp("2023-01-10T06:00:00Z")

    for e in range(n_events):
        blk_r = (e // 4) * 16
        blk_c = (e % 4) * 16
        ev_time = t0 + pd.Timedelta(days=e * 4)
        for s in range(samples_per_event):
            r = int(np.clip(blk_r + rng.integers(0, 14), 0, 63))
            c = int(np.clip(blk_c + rng.integers(0, 14), 0, 63))
            ts = ev_time + pd.Timedelta(minutes=10 * s)
            # Imbalanced positive vs background samples driven by dry/windy/steep physics proxy
            is_pos = 1 if (s < max(1, int(round(samples_per_event * imbalance_pos_rate)))) else 0
            if is_pos:
                moist = float(np.clip(rng.normal(11.0, 3.0), 3.0, 35.0))
                wind = float(np.clip(rng.normal(8.0, 2.0), 0.5, 18.0))
                slope = float(np.clip(rng.normal(18.0, 5.0), 0.0, 35.0))
                fuel = float(np.clip(rng.normal(1.7, 0.3), 0.2, 3.0))
            else:
                moist = float(np.clip(rng.normal(26.0, 4.0), 8.0, 45.0))
                wind = float(np.clip(rng.normal(2.5, 1.5), 0.0, 10.0))
                slope = float(np.clip(rng.normal(6.0, 4.0), 0.0, 25.0))
                fuel = float(np.clip(rng.normal(0.7, 0.3), 0.1, 2.5))

            rows_out.append(
                {
                    "event_id": f"ev_{e:02d}",
                    "row": r,
                    "col": c,
                    "timestamp_utc": ts.isoformat(),
                    "label": is_pos,
                    "spatial_accuracy_m": spatial_accuracy_m,
                    "fuel_moisture_pct": moist,
                    "wind_speed_m_s": wind,
                    "slope_deg": slope,
                    "fuel_load_kg_m2": fuel,
                }
            )
    if include_duplicates and rows_out:
        rows_out.append(dict(rows_out[0]))

    df = pd.DataFrame(rows_out)
    prov = LayerProvenance(kind=provenance_kind, source_name="synthetic_unit_test_fixture", units="mixed")
    return IgnitionLabelDataset(
        records=df,
        feature_names=("fuel_moisture_pct", "wind_speed_m_s", "slope_deg", "fuel_load_kg_m2"),
        feature_units={
            "fuel_moisture_pct": "percent",
            "wind_speed_m_s": "m/s",
            "slope_deg": "degrees",
            "fuel_load_kg_m2": "kg/m^2",
        },
        grid=grid,
        provenance=prov,
        positive_definition="Confirmed ignition origin within +/-100 m & +/-1 hr",
        negative_definition="Stratified spatiotemporal pseudo-absence background sample (NOT verified non-ignition)",
        contains_pseudo_absence_negatives=True,
        source_is_raw_thermal_hotspot=source_is_raw_hotspot,
        source_is_synthetic_scenario=source_is_synthetic_scenario,
    )


def test_label_validation_rejects_unverified_synthetic_duplicates_and_small_sets() -> None:
    # 1. Calling mode='trained_model' with no artifact fails explicitly
    dev = load_dev_dataset()
    with pytest.raises(DatasetValidationError) as exc_none:
        compute_ignition_risk(dev, mode="trained_model")
    assert any(f.code == "TRAINED_MODEL_UNAVAILABLE_NO_VERIFIED_LABELS" for f in exc_none.value.findings)

    cfg = TrainingConfig()
    assert cfg.forbid_synthetic_labels is True
    # 2. Production default strictly rejects synthetic labels
    syn_ds = _make_synthetic_algorithm_test_label_dataset(provenance_kind=ProvenanceKind.SYNTHETIC)
    with pytest.raises(DatasetValidationError) as exc_syn:
        validate_ignition_labels(syn_ds, cfg)
    assert any(f.code == "SYNTHETIC_LABELS_FORBIDDEN" for f in exc_syn.value.findings)

    # 3. Reject raw thermal hotspots (even when synthetic override is off)
    firms_ds = _make_synthetic_algorithm_test_label_dataset(
        provenance_kind=ProvenanceKind.SYNTHETIC, source_is_raw_hotspot=True
    )
    with pytest.raises(DatasetValidationError) as exc_hs:
        validate_ignition_labels(firms_ds, TrainingConfig(forbid_synthetic_labels=False))
    assert any(f.code == "UNVERIFIED_HOTSPOT_LABELS_REJECTED" for f in exc_hs.value.findings)

    # Internal validator tests explicitly opt out of synthetic rejection while keeping SYNTHETIC provenance
    internal_cfg = TrainingConfig(forbid_synthetic_labels=False)

    # 4. Reject coarse spatial accuracy
    coarse_ds = _make_synthetic_algorithm_test_label_dataset(spatial_accuracy_m=2500.0)
    with pytest.raises(DatasetValidationError) as exc_acc:
        validate_ignition_labels(coarse_ds, internal_cfg)
    assert any(f.code == "LABEL_SPATIAL_ACCURACY_INSUFFICIENT" for f in exc_acc.value.findings)

    # 5. Reject duplicates under default REJECT policy, deduplicate under DEDUPLICATE_KEEP_FIRST
    dup_ds = _make_synthetic_algorithm_test_label_dataset(include_duplicates=True)
    with pytest.raises(DatasetValidationError) as exc_dup:
        validate_ignition_labels(dup_ds, internal_cfg)
    assert any(f.code == "DUPLICATE_IGNITION_LABELS" for f in exc_dup.value.findings)

    clean_df, findings = validate_ignition_labels(
        dup_ds,
        TrainingConfig(
            forbid_synthetic_labels=False,
            duplicate_policy=DuplicateEventPolicy.DEDUPLICATE_KEEP_FIRST,
        ),
    )
    assert len(clean_df) == len(dup_ds.records) - 1
    assert any(f.code == "DUPLICATE_LABELS_DEDUPLICATED" for f in findings)
    assert any(f.code == "SYNTHETIC_ALGORITHM_VERIFICATION_LABELS" for f in findings)

    # 6. Reject single-class & small datasets
    base_ds = _make_synthetic_algorithm_test_label_dataset(n_events=2, samples_per_event=5)
    with pytest.raises(DatasetValidationError) as exc_small:
        validate_ignition_labels(base_ds, internal_cfg)
    assert any(f.code == "INSUFFICIENT_LABEL_SAMPLE_SIZE" for f in exc_small.value.findings)

    df_single = dup_ds.records[dup_ds.records["label"] == 0].copy()
    single_ds = IgnitionLabelDataset(
        records=df_single,
        feature_names=dup_ds.feature_names,
        feature_units=dup_ds.feature_units,
        grid=dup_ds.grid,
        provenance=dup_ds.provenance,
        positive_definition="pos",
        negative_definition="neg",
    )
    with pytest.raises(DatasetValidationError) as exc_sc:
        validate_ignition_labels(single_ds, internal_cfg)
    assert any(f.code == "SINGLE_CLASS_LABELS" for f in exc_sc.value.findings)


@pytest.mark.parametrize(
    "strategy",
    [
        SplitStrategy.EVENT_GROUPED,
        SplitStrategy.TEMPORAL_HOLDOUT,
        SplitStrategy.SPATIAL_BLOCK,
        SplitStrategy.SPATIOTEMPORAL_GROUPED,
    ],
)
def test_leakage_safe_splitting_and_grouped_cv(strategy: SplitStrategy) -> None:
    ds = _make_synthetic_algorithm_test_label_dataset(n_events=12, samples_per_event=12)
    assert len(ds.records) == 144
    assert ds.records["event_id"].nunique() == 12
    assert int((ds.records["label"] == 1).sum()) == 36
    assert int((ds.records["label"] == 0).sum()) == 108

    cfg = TrainingConfig(
        split_strategy=strategy,
        calibration_method=CalibrationMethod.PLATT,
        spatial_block_size_cells=16,
        forbid_synthetic_labels=False,
    )
    df, _ = validate_ignition_labels(ds, cfg)
    splits = create_leakage_safe_splits(df, cfg)

    g_fit = set(splits.group_labels[splits.fit_idx])
    g_cal = set(splits.group_labels[splits.cal_idx])
    g_test = set(splits.group_labels[splits.test_idx])
    assert g_fit.isdisjoint(g_cal)
    assert g_fit.isdisjoint(g_test)
    assert g_cal.isdisjoint(g_test)

    if strategy == SplitStrategy.TEMPORAL_HOLDOUT:
        assert df.iloc[splits.fit_idx]["_ts_utc"].max() < df.iloc[splits.cal_idx]["_ts_utc"].min()
        assert df.iloc[splits.cal_idx]["_ts_utc"].max() < df.iloc[splits.test_idx]["_ts_utc"].min()

    cv_res = grouped_cross_validate(ds, cfg)
    assert len(cv_res) >= 2
    assert all(r["roc_auc"] is not None and r["roc_auc"] > 0.7 for r in cv_res)
    # Disjoint group verification across CV folds
    seen_groups: set[str] = set()
    for fold in cv_res:
        fg = set(fold["test_groups"])
        assert fg.isdisjoint(seen_groups)
        seen_groups |= fg


@pytest.mark.parametrize(
    ("clf_kind", "cal_method"),
    [
        (ClassifierKind.LOGISTIC_REGRESSION, CalibrationMethod.PLATT),
        (ClassifierKind.RANDOM_FOREST, CalibrationMethod.ISOTONIC),
        (ClassifierKind.GRADIENT_BOOSTING, CalibrationMethod.NONE),
    ],
)
def test_train_calibrate_save_reload_predict_and_schema_guard(
    tmp_path: Path,
    clf_kind: ClassifierKind,
    cal_method: CalibrationMethod,
) -> None:
    lbl_ds = _make_synthetic_algorithm_test_label_dataset(n_events=12, samples_per_event=14, imbalance_pos_rate=0.25)
    assert len(lbl_ds.records) == 168
    assert lbl_ds.records["event_id"].nunique() == 12
    # Synthetic heuristic baseline comparison scores on label rows
    h_scores = np.clip(
        100.0 - 2.0 * lbl_ds.records["fuel_moisture_pct"].to_numpy() + 3.0 * lbl_ds.records["wind_speed_m_s"].to_numpy(),
        0.0,
        100.0,
    )
    cfg = TrainingConfig(
        classifier_kind=clf_kind,
        calibration_method=cal_method,
        split_strategy=SplitStrategy.EVENT_GROUPED,
        forbid_synthetic_labels=False,
        seed=20261219,
    )
    artifact = train_ignition_risk_model(lbl_ds, config=cfg, heuristic_baseline_scores=h_scores)
    assert artifact.is_synthetic_verification_only is True
    assert artifact.implementation_backend == "fireline_native_numpy_scipy"
    rep = artifact.evaluation_report
    assert rep["pr_auc"] is not None and rep["pr_auc"] > 0.7
    assert rep["roc_auc"] is not None and rep["roc_auc"] > 0.8
    assert "confusion_matrix" in rep
    assert "heuristic_baseline_pr_auc" in rep["baseline_comparison"]
    if cal_method == CalibrationMethod.NONE:
        assert not artifact.is_calibrated
        assert rep["brier_score"] is None
    else:
        assert artifact.is_calibrated
        assert rep["brier_score"] is not None
        assert rep["calibration_curve"] is not None

    # Save & reload JSON round-trip preserves synthetic-verification tag
    saved = tmp_path / "model_artifact.json"
    artifact.save_json(saved)
    reloaded = TrainedIgnitionModelArtifact.load_json(saved)
    assert reloaded.model_version == artifact.model_version
    assert reloaded.is_synthetic_verification_only is True

    # Inference on compatible 16x16 grid
    grid_ds = build_scenario_a_flat_zero_wind(
        GridSpec(rows=16, cols=16, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1600.0))
    )
    # forbid_synthetic=True strictly blocks synthetic-trained artifacts
    with pytest.raises(DatasetValidationError) as exc_art:
        compute_ignition_risk(grid_ds, mode="trained_model", trained_model=reloaded, forbid_synthetic=True)
    assert any(f.code == "SYNTHETIC_MODEL_ARTIFACT_FORBIDDEN" for f in exc_art.value.findings)

    res = compute_ignition_risk(grid_ds, mode="trained_model", trained_model=reloaded, forbid_synthetic=False)
    assert any("SYNTHETIC_MODEL_VERIFICATION_ONLY" in w for w in res.warnings)
    if cal_method == CalibrationMethod.NONE:
        assert res.predicted_probability is None
        assert res.is_calibrated_probability is False
        assert res.output_semantics == UNCALIBRATED_ML_OUTPUT_SEMANTICS
    else:
        assert res.predicted_probability is not None
        assert res.is_calibrated_probability is True
        assert res.output_semantics == CALIBRATED_ML_OUTPUT_SEMANTICS
        assert float(res.predicted_probability[res.burnable_mask].min()) >= 0.0
        assert float(res.predicted_probability[res.burnable_mask].max()) <= 1.0

    # Schema mismatch fails explicitly when required feature missing
    bad_art = TrainedIgnitionModelArtifact(
        **{**reloaded.to_dict(), "feature_names": (*reloaded.feature_names, "nonexistent_feature"), "classifier_kind": reloaded.classifier_kind, "calibration_method": reloaded.calibration_method, "category_thresholds": reloaded.category_thresholds}
    )
    with pytest.raises(DatasetValidationError) as exc_sch:
        predict_ignition_risk_with_model(grid_ds, bad_art)
    assert any(f.code == "MODEL_FEATURE_SCHEMA_MISMATCH" for f in exc_sch.value.findings)

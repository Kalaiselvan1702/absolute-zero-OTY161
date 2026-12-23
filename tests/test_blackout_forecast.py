"""Offline synthetic regression tests for THE BLACKOUT Phase 2 30m/60m forecasting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.data import (
    BlackoutFeatureConfig,
    build_blackout_feature_tables,
    load_blackout_calibration_truth,
    load_blackout_observation_dataset,
    replay_scenario_observations,
)
from fireline.prediction import (
    BLACKOUT_FORECAST_SCHEMA_VERSION,
    FUTURE_ACTIVE_BURNING_STATUS,
    BinaryHorizonConfig,
    BlackoutForecastError,
    evaluate_historical_transitions_grouped_cv,
    fit_frozen_forecast_pipeline,
    predict_blackout_forecast_bundle,
    run_cal01_forecast_benchmark,
    validate_forecast_frame,
)
from tests.test_blackout_cal01_replay import _write_synthetic_release


def _make_8x8_release(tmp_path: Path) -> Path:
    data_dir = _write_synthetic_release(tmp_path / "rel8", grid_side=8, include_truth=True)
    # Give truth varied positives across cells & cutoffs so spatial CV + chrono learn meaningfully.
    truth = pd.read_csv(data_dir / "calibration_truth.csv")
    cell_num = truth["cell_id"].str[1:].astype(int)
    burnable = truth["burnable"] == 1
    rng = np.random.default_rng(42)
    aff = np.where(burnable & ((cell_num % 7 == 0) | (cell_num % 11 == 0)), 1, 0)
    burn = np.where((aff == 1) & (cell_num % 2 == 0), 1, 0)
    unaff = burnable & (aff == 0)
    n3 = np.where(unaff & (cell_num % 5 == 0), 1, 0)
    n6 = np.where(unaff & ((n3 == 1) | (cell_num % 9 == 0)), 1, 0)
    # Add slight noise so logreg/gbt are not degenerate.
    flip = unaff & (rng.random(len(truth)) < 0.05)
    n6 = np.where(flip, 1, n6)
    truth["affected_now"] = aff
    truth["burning_now"] = burn
    truth["new_affected_3"] = n3
    truth["new_affected_6"] = n6
    truth.to_csv(data_dir / "calibration_truth.csv", index=False)

    # Inject matching thermal packets on burning/affected cells so features carry signal.
    tp = pd.read_csv(data_dir / "thermal_packets.csv")
    extra_rows = []
    pid = 100
    for step in (18, 30, 42, 54, 66):
        for cid in range(64):
            if cid < 2:
                continue
            val = 0.75 if (cid % 5 == 0 or cid % 7 == 0) else 0.05
            extra_rows.append({
                "scenario_id": "CAL01",
                "packet_id": f"TX{pid}",
                "source_id": "DRONE_A",
                "cell_id": f"C{cid:04d}",
                "event_step": step,
                "available_step": step,
                "thermal_value": val,
                "thermal_unit": "fraction",
                "quality_hint": 0.9,
            })
            pid += 1
            extra_rows.append({
                "scenario_id": "BLIND01",
                "packet_id": f"BX{pid}",
                "source_id": "SAT_A",
                "cell_id": f"C{cid:04d}",
                "event_step": step,
                "available_step": step,
                "thermal_value": val * 0.8,
                "thermal_unit": "fraction",
                "quality_hint": 0.7,
            })
            pid += 1
    pd.concat([tp, pd.DataFrame(extra_rows)], ignore_index=True).to_csv(
        data_dir / "thermal_packets.csv", index=False
    )
    return data_dir


def test_forecast_benchmark_coherence_and_blind_inference(tmp_path: Path):
    data_dir = _make_8x8_release(tmp_path)
    obs_ds = load_blackout_observation_dataset(data_dir, expected_grid_side=8)
    truth_bundle = load_blackout_calibration_truth(
        data_dir, checkpoints=obs_ds.checkpoints, expected_cells_per_checkpoint=64
    )
    fcfg = BlackoutFeatureConfig(expected_grid_side=8)

    cal_replay = replay_scenario_observations(obs_ds, "CAL01")
    cal_ft = build_blackout_feature_tables(cal_replay.snapshots, config=fcfg)

    bench = run_cal01_forecast_benchmark(
        cal_ft,
        truth_bundle,
        spatial_block_size_cells=2,
        n_splits=4,
        candidate_configs=[
            BinaryHorizonConfig(model_kind="prior"),
            BinaryHorizonConfig(model_kind="logreg", l2_reg=10.0),
            BinaryHorizonConfig(model_kind="gbt", gbt_n_estimators=8, gbt_max_depth=2, gbt_min_samples_leaf=4),
        ],
    )
    assert bench["schema_version"] == BLACKOUT_FORECAST_SCHEMA_VERSION
    assert bench["future_active_burning_status"] == FUTURE_ACTIVE_BURNING_STATUS
    assert set(bench["models"].keys()) == {"prior", "logreg", "gbt"}
    for kind, df in bench["oof_frames"].items():
        validate_forecast_frame(df, enforce_burnable_mask=True)
        assert (df["p_new_affected_30m"] <= df["p_new_affected_60m"] + 1e-12).all()
        assert df["p_burning_plus_30m"].isna().all()
        assert df["p_burning_plus_60m"].isna().all()
        nb = df["burnable"] == 0
        assert (df.loc[nb, "p_new_affected_30m"] == 0.0).all()
        assert (df.loc[nb, "p_new_affected_60m"] == 0.0).all()
        assert "readiness_status" in bench["models"][kind]["readiness"]

    # Blind inference uses NO truth bundle and produces identical hashes on rerun.
    pipeline = fit_frozen_forecast_pipeline(cal_ft, truth_bundle, horizon_config=BinaryHorizonConfig(model_kind="logreg", l2_reg=10.0))
    blind_replay = replay_scenario_observations(obs_ds, "BLIND01")
    blind_ft = build_blackout_feature_tables(blind_replay.snapshots, config=fcfg)
    b_df_1, b_meta_1 = predict_blackout_forecast_bundle(pipeline, blind_ft)
    b_df_2, b_meta_2 = predict_blackout_forecast_bundle(pipeline, blind_ft)
    assert b_meta_1["forecast_sha256"] == b_meta_2["forecast_sha256"]
    assert len(b_df_1) == 64 * 5
    assert set(b_df_1["scenario_id"].unique()) == {"BLIND01"}
    validate_forecast_frame(b_df_1, enforce_burnable_mask=True)


def test_forecast_validator_rejects_horizon_inversion_and_future_burning(tmp_path: Path):
    data_dir = _make_8x8_release(tmp_path)
    obs_ds = load_blackout_observation_dataset(data_dir, expected_grid_side=8)
    truth_bundle = load_blackout_calibration_truth(
        data_dir, checkpoints=obs_ds.checkpoints, expected_cells_per_checkpoint=64
    )
    fcfg = BlackoutFeatureConfig(expected_grid_side=8)
    cal_ft = build_blackout_feature_tables(replay_scenario_observations(obs_ds, "CAL01").snapshots, config=fcfg)
    pipeline = fit_frozen_forecast_pipeline(cal_ft, truth_bundle, horizon_config=BinaryHorizonConfig(model_kind="prior"))
    out_df, _ = predict_blackout_forecast_bundle(pipeline, cal_ft)

    bad_inv = out_df.copy()
    bad_inv.loc[bad_inv["burnable"] == 1, "p_new_affected_30m"] = 0.9
    bad_inv.loc[bad_inv["burnable"] == 1, "p_new_affected_60m"] = 0.2
    with pytest.raises(BlackoutForecastError, match="Horizon coherence"):
        validate_forecast_frame(bad_inv)

    bad_burn = out_df.copy()
    bad_burn.loc[0, "p_burning_plus_30m"] = 0.5
    with pytest.raises(BlackoutForecastError, match="Unlabelled future active-burning"):
        validate_forecast_frame(bad_burn)


def test_historical_transitions_grouped_cv_disjoint_scenarios():
    rng = np.random.default_rng(123)
    rows = []
    for s in range(10):
        for _ in range(20):
            fuel = float(rng.uniform(0.5, 2.0))
            moist = float(rng.uniform(5.0, 25.0))
            slope = float(rng.uniform(-10.0, 20.0))
            wind = float(rng.uniform(-5.0, 10.0))
            dist = float(rng.choice([100.0, 141.4]))
            logit = 0.8 * fuel - 0.08 * moist + 0.1 * wind
            p = 1.0 / (1.0 + np.exp(-logit))
            rows.append({
                "scenario_id": f"H{s:02d}",
                "fuel_density": fuel,
                "moisture": moist,
                "slope_deg": slope,
                "wind_toward_target_ms": wind,
                "distance_m": dist,
                "ignited_next_step": int(rng.random() < p),
            })
    df = pd.DataFrame(rows)
    res = evaluate_historical_transitions_grouped_cv(df, n_splits=5)
    assert res["unique_scenarios"] == 10
    assert res["rows"] == 200
    assert res["logistic_regression"]["log_loss"] < res["prior_baseline"]["log_loss"]

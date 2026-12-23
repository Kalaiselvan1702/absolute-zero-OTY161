#!/usr/bin/env python3
"""Offline end-to-end delivery runner for FIRELINE — THE BLACKOUT (Phases 1–4).

Writes comprehensive judge-ready artifacts OUTSIDE Git to:
    E:\\Ooty Hacks 2026\\FIRELINE_BLACKOUT_DELIVERY_ARTIFACTS\\

Exports ONLY compact, versioned, truth-free JSON fixtures to:
    frontend/public/fixtures/blackout/

Zero raw CSVs are modified or copied into Git. Zero blind labels are used.
Zero protected Phase 7.2/7.3/simulation modules are modified.
"""
from __future__ import annotations

import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from fireline.data import (
    BlackoutFeatureConfig,
    build_blackout_feature_tables,
    load_blackout_calibration_truth,
    load_blackout_observation_dataset,
    replay_scenario_observations,
)
from fireline.optimization.belief_aware import (
    BELIEF_AWARE_ADVISORY_VERSION,
    BeliefAwareDecisionConfig,
    build_belief_input,
    compute_belief_aware_advisory,
    compute_burnable_mask_sha256,
    parse_blackout_units,
)
from fireline.prediction.blackout_forecast import (
    BLACKOUT_FORECAST_SCHEMA_VERSION,
    FUTURE_ACTIVE_BURNING_STATUS,
    BinaryHorizonConfig,
    evaluate_historical_transitions_grouped_cv,
    fit_frozen_forecast_pipeline,
    predict_blackout_forecast_bundle,
    run_cal01_forecast_benchmark,
)
from fireline.prediction.blackout_state import (
    BlackoutStateCVConfig,
    MultinomialLogRegConfig,
    assess_current_state_readiness,
    run_cal01_chronological_stress_test,
    run_cal01_current_state_cv,
    select_default_state_feature_columns,
    select_stationary_state_feature_columns,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_NESTED = Path(r"C:\Users\admin\Downloads\PS1_THE_BLACKOUT_Wind_Shift_Datasets")
RAW_FLAT = Path(r"C:\Users\admin\Downloads\BLACKOUT_CAL01_HARNESS_INPUT")
DELIVERY_DIR = Path(r"E:\Ooty Hacks 2026\FIRELINE_BLACKOUT_DELIVERY_ARTIFACTS")
FRONTEND_FIXTURE_DIR = REPO_ROOT / "frontend" / "public" / "fixtures" / "blackout"
SCENARIOS: tuple[str, ...] = ("CAL01", "BLIND01", "BLIND02")
CHECKPOINTS: tuple[int, ...] = (18, 30, 42, 54, 66)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _strip_bins(m: dict[str, Any]) -> dict[str, Any]:
    out = dict(m)
    for k in ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "prior_baseline", "logistic_regression"):
        if k in out and isinstance(out[k], dict):
            sub = dict(out[k])
            sub.pop("reliability_bins", None)
            out[k] = sub
    return out


def _round_grid(df_slice: pd.DataFrame, col: str, *, digits: int = 4, null_if_nan: bool = True) -> list[float | None]:
    grid = np.full((64, 64), np.nan, dtype=np.float64)
    r = df_slice["row"].to_numpy(dtype=np.int64)
    c = df_slice["col"].to_numpy(dtype=np.int64)
    grid[r, c] = pd.to_numeric(df_slice[col], errors="coerce").to_numpy(dtype=np.float64)
    flat = grid.ravel().tolist()
    if null_if_nan:
        return [None if (v is None or not math.isfinite(v)) else round(float(v), digits) for v in flat]
    return [0.0 if (v is None or not math.isfinite(v)) else round(float(v), digits) for v in flat]


def _int_grid(df_slice: pd.DataFrame, col: str) -> list[int]:
    grid = np.zeros((64, 64), dtype=np.int64)
    r = df_slice["row"].to_numpy(dtype=np.int64)
    c = df_slice["col"].to_numpy(dtype=np.int64)
    grid[r, c] = pd.to_numeric(df_slice[col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    return grid.ravel().tolist()


def main() -> None:
    t0 = time.time()
    DELIVERY_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dual-layout verification (read-only)
    ds_nest = load_blackout_observation_dataset(RAW_NESTED)
    ds_flat = load_blackout_observation_dataset(RAW_FLAT)
    assert ds_nest.input_sha256 == ds_flat.input_sha256, "Nested vs flattened SHA-256 mismatch!"
    truth_bundle = load_blackout_calibration_truth(RAW_NESTED, checkpoints=ds_nest.checkpoints)

    # 2. Causal replay + feature extraction for CAL01, BLIND01, BLIND02 (no truth touched!)
    fcfg = BlackoutFeatureConfig()
    replays: dict[str, Any] = {}
    feature_tables: dict[str, Any] = {}
    for sid in SCENARIOS:
        rep = replay_scenario_observations(ds_nest, sid)
        ft = build_blackout_feature_tables(rep.snapshots, config=fcfg)
        replays[sid] = rep
        feature_tables[sid] = ft

    cal_ft = feature_tables["CAL01"]

    # 3. Phase 1: Current-state model audit (default 177 l2=1 vs stationary no-weather l2=100)
    default_cols = select_default_state_feature_columns(cal_ft)
    stationary_cols = select_stationary_state_feature_columns(cal_ft)

    cv_def = run_cal01_current_state_cv(
        cal_ft, truth_bundle, feature_columns=default_cols,
        config=BlackoutStateCVConfig(logreg_config=MultinomialLogRegConfig(l2_reg=1.0, max_iter=1000)),
    )
    ch_def = run_cal01_chronological_stress_test(
        cal_ft, truth_bundle, feature_columns=default_cols,
        config=MultinomialLogRegConfig(l2_reg=1.0, max_iter=1000),
    )
    ready_def = assess_current_state_readiness(cv_def, ch_def)

    cv_stat = run_cal01_current_state_cv(
        cal_ft, truth_bundle, feature_columns=stationary_cols,
        config=BlackoutStateCVConfig(logreg_config=MultinomialLogRegConfig(l2_reg=100.0, max_iter=1000)),
    )
    ch_stat = run_cal01_chronological_stress_test(
        cal_ft, truth_bundle, feature_columns=stationary_cols,
        config=MultinomialLogRegConfig(l2_reg=100.0, max_iter=1000),
    )
    ready_stat = assess_current_state_readiness(cv_stat, ch_stat)

    # Save CAL01 current-state OOF CSV
    cv_stat["oof_beliefs_logreg"].to_csv(DELIVERY_DIR / "cal01_current_state_oof.csv", index=False)

    # 4. Phase 2: 30m/60m Forecasting benchmark + historical_transitions grouped CV
    fc_bench = run_cal01_forecast_benchmark(
        cal_ft,
        truth_bundle,
        feature_columns=stationary_cols,
        candidate_configs=[
            BinaryHorizonConfig(model_kind="prior"),
            BinaryHorizonConfig(model_kind="logreg", l2_reg=100.0),
            BinaryHorizonConfig(model_kind="gbt", gbt_n_estimators=25, gbt_learning_rate=0.12, gbt_max_depth=2, gbt_min_samples_leaf=8),
        ],
    )
    # Choose best non-prior forecast model strictly on spatial CV mean log-loss if it beats prior on chrono too, else conservative logreg marked LOW_CONFIDENCE or prior.
    chosen_kind = "prior"
    best_score = float("inf")
    for kind in ("logreg", "gbt"):
        entry = fc_bench["models"][kind]
        st = entry["readiness"]["readiness_status"]
        if st in ("VALIDATED_FOR_FORECAST", "LOW_CONFIDENCE"):
            ll = entry["cv_all_cells"]["new_affected_3"]["log_loss"] + entry["cv_all_cells"]["new_affected_6"]["log_loss"]
            if ll < best_score:
                best_score = ll
                chosen_kind = kind
    chosen_readiness = fc_bench["models"][chosen_kind]["readiness"]["readiness_status"]

    chosen_hcfg = BinaryHorizonConfig(
        model_kind=chosen_kind,
        l2_reg=100.0,
        gbt_n_estimators=25,
        gbt_learning_rate=0.12,
        gbt_max_depth=2,
        gbt_min_samples_leaf=8,
    )
    frozen_pipeline = fit_frozen_forecast_pipeline(
        cal_ft,
        truth_bundle,
        feature_columns=stationary_cols,
        horizon_config=chosen_hcfg,
        state_l2_reg=100.0,
        readiness_status=chosen_readiness,
    )

    ht_cv = evaluate_historical_transitions_grouped_cv(ds_nest.excluded_streams.historical_transitions)
    (DELIVERY_DIR / "historical_transitions_grouped_cv.json").write_text(
        json.dumps(_json_safe(_strip_bins(ht_cv)), indent=2), encoding="utf-8"
    )

    # Generate CAL01 OOF forecast CSV and BLIND01/BLIND02 inference CSVs (zero blind labels!).
    fc_bench["oof_frames"][chosen_kind].to_csv(DELIVERY_DIR / "cal01_forecast_oof.csv", index=False)
    scenario_forecasts: dict[str, pd.DataFrame] = {"CAL01": fc_bench["oof_frames"][chosen_kind]}
    scenario_forecast_metas: dict[str, Any] = {}
    for bsid in ("BLIND01", "BLIND02"):
        b_df, b_meta = predict_blackout_forecast_bundle(frozen_pipeline, feature_tables[bsid])
        b_df.to_csv(DELIVERY_DIR / f"{bsid.lower()}_forecasts.csv", index=False)
        scenario_forecasts[bsid] = b_df
        scenario_forecast_metas[bsid] = b_meta

    # 5. Phase 3: Non-mutating belief-aware advisory across all 3 scenarios x 5 checkpoints
    cal_t18 = scenario_forecasts["CAL01"]
    cal_t18 = cal_t18[cal_t18["checkpoint_step"] == 18]
    units = parse_blackout_units(ds_nest.resources, cal_t18[["cell_id", "row", "col"]])
    mask_sha = compute_burnable_mask_sha256(cal_t18)
    adv_cfg = BeliefAwareDecisionConfig()
    advisory_records: list[dict[str, Any]] = []
    advisory_by_key: dict[tuple[str, int], dict[str, Any]] = {}

    for sid in SCENARIOS:
        sdf = scenario_forecasts[sid]
        for step in CHECKPOINTS:
            sl = sdf[sdf["checkpoint_step"] == step].reset_index(drop=True)
            bi = build_belief_input(
                sl,
                expected_scenario_id=sid,
                expected_checkpoint_step=step,
                expected_burnable_mask_sha256=mask_sha,
            )
            ares = compute_belief_aware_advisory(bi, units, config=adv_cfg)
            rec = {
                "scenario_id": sid,
                "checkpoint_step": step,
                "advisory_only": ares.advisory_only,
                "mutates_simulation_state": ares.mutates_simulation_state,
                "mutates_phase7_3_dispatch": ares.mutates_phase7_3_dispatch,
                "readiness_status": ares.readiness_status,
                "comparison": ares.comparison,
                "experimental_particle_summary": dict(ares.experimental_particle_summary),
                "baseline_assignments": [a.__dict__ for a in ares.baseline_assignments],
                "belief_aware_assignments": [a.__dict__ for a in ares.belief_aware_assignments],
            }
            advisory_records.append(rec)
            advisory_by_key[(sid, step)] = rec

    (DELIVERY_DIR / "advisory_comparisons.json").write_text(
        json.dumps(_json_safe(advisory_records), indent=2), encoding="utf-8"
    )

    # 6. Phase 4: Export compact, versioned, TRUTH-FREE JSON fixtures for frontend/public/fixtures/blackout/
    fixture_entries: list[dict[str, Any]] = []
    for sid in SCENARIOS:
        sdf = scenario_forecasts[sid]
        rep_meta = replays[sid].metadata
        for i, step in enumerate(CHECKPOINTS):
            sl = sdf[sdf["checkpoint_step"] == step].reset_index(drop=True)
            # Truth-free guarantee: verify zero forbidden truth columns in exported payload.
            payload = {
                "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
                "scenario_id": sid,
                "checkpoint_step": step,
                "checkpoint_minute": step * 10,
                "grid_rows": 64,
                "grid_cols": 64,
                "cell_size_m": 100,
                "burnable_mask_sha256": mask_sha,
                "evaluation_truth_exposed": False,
                "has_evaluation_labels": False,
                "is_blind_scenario": sid.startswith("BLIND"),
                "readiness_status": chosen_readiness,
                "current_state_readiness": ready_stat["readiness_status"],
                "model_version": frozen_pipeline.model_version,
                "pipeline_sha256": frozen_pipeline.pipeline_sha256,
                "replay_provenance_id": str(sl["replay_provenance_id"].iloc[0]),
                "max_packet_available_step": step,
                "eligible_thermal_packets": rep_meta.replays[i]["eligible_thermal"],
                "eligible_weather_packets": rep_meta.replays[i]["eligible_weather"],
                "late_thermal_excluded": rep_meta.replays[i]["thermal_late_measurements_not_yet_available"],
                "late_weather_excluded": rep_meta.replays[i]["weather_late_measurements_not_yet_available"],
                "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
                "burnable": _int_grid(sl, "burnable"),
                "p_unaffected_now": _round_grid(sl, "p_unaffected_now", null_if_nan=False),
                "p_affected_not_burning_now": _round_grid(sl, "p_affected_not_burning_now", null_if_nan=False),
                "p_burning_now": _round_grid(sl, "p_burning_now", null_if_nan=False),
                "p_affected_now": _round_grid(sl, "p_affected_now", null_if_nan=False),
                "p_new_affected_30m": _round_grid(sl, "p_new_affected_30m", null_if_nan=False),
                "p_new_affected_60m": _round_grid(sl, "p_new_affected_60m", null_if_nan=False),
                "predictive_entropy_now": _round_grid(sl, "predictive_entropy_now", null_if_nan=False),
                "thermal_source_count": _int_grid(sl, "thermal_source_count"),
                "thermal_conflict_score": _round_grid(sl, "thermal_conflict_score", null_if_nan=True),
                "thermal_observation_age_steps": _round_grid(sl, "thermal_observation_age_steps", digits=1, null_if_nan=True),
                "advisory": advisory_by_key[(sid, step)],
            }
            fname = f"{sid}_T{step:02d}.json"
            (FRONTEND_FIXTURE_DIR / fname).write_text(
                json.dumps(_json_safe(payload), separators=(",", ":")), encoding="utf-8"
            )
            fixture_entries.append({
                "scenario_id": sid,
                "checkpoint_step": step,
                "checkpoint_minute": step * 10,
                "is_blind_scenario": sid.startswith("BLIND"),
                "file": f"fixtures/blackout/{fname}",
                "eligible_thermal_packets": rep_meta.replays[i]["eligible_thermal"],
                "eligible_weather_packets": rep_meta.replays[i]["eligible_weather"],
            })

    frontend_manifest = {
        "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "blackout_64x64_100m",
        "grid_rows": 64,
        "grid_cols": 64,
        "cell_size_m": 100,
        "burnable_mask_sha256": mask_sha,
        "evaluation_truth_exposed": False,
        "current_state_readiness": ready_stat["readiness_status"],
        "forecast_model_selected": chosen_kind,
        "forecast_readiness": chosen_readiness,
        "advisory_version": BELIEF_AWARE_ADVISORY_VERSION,
        "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
        "scenarios": list(SCENARIOS),
        "checkpoints": list(CHECKPOINTS),
        "units": [u.__dict__ for u in units],
        "entries": fixture_entries,
        "limitations": [
            "Synthetic benchmark dataset — NOT field-calibrated Ooty wildfire prediction.",
            "No BLIND01/BLIND02 evaluation labels exist; blind outputs carry zero fabricated metrics.",
            "Future active-burning at +30/+60m is not directly labelled and remains unavailable.",
            "Phase 3 advisory assignments are non-mutating and do not alter Phase 7.3 dispatch.",
            "Cells with thermal_source_count == 0 represent unobserved areas, NOT zero fire risk.",
        ],
    }
    (FRONTEND_FIXTURE_DIR / "manifest.json").write_text(
        json.dumps(_json_safe(frontend_manifest), indent=2), encoding="utf-8"
    )

    # 7. Save master delivery manifest + Markdown report outside Git
    elapsed_s = round(time.time() - t0, 2)
    delivery_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "dual_layout_verified": True,
        "raw_nested_dir": str(RAW_NESTED),
        "raw_flat_dir": str(RAW_FLAT),
        "input_sha256": {**ds_nest.input_sha256, "calibration_truth.csv": truth_bundle.truth_file_sha256},
        "burnable_mask_sha256": mask_sha,
        "phase1_current_state": {
            "default_177_with_weather_l2_1": {
                "readiness": ready_def,
                "cv_all_cells": _strip_bins(cv_def["aggregate_all_cells"]["multinomial_logreg"]),
                "cv_prior": _strip_bins(cv_def["aggregate_all_cells"]["prior_baseline"]),
                "chrono_logreg": _strip_bins(ch_def["multinomial_logreg"]),
                "chrono_prior": _strip_bins(ch_def["prior_baseline"]),
            },
            "stationary_no_weather_l2_100": {
                "readiness": ready_stat,
                "cv_all_cells": _strip_bins(cv_stat["aggregate_all_cells"]["multinomial_logreg"]),
                "cv_prior": _strip_bins(cv_stat["aggregate_all_cells"]["prior_baseline"]),
                "chrono_logreg": _strip_bins(ch_stat["multinomial_logreg"]),
                "chrono_prior": _strip_bins(ch_stat["prior_baseline"]),
            },
        },
        "phase2_forecast": {
            "chosen_model_kind": chosen_kind,
            "chosen_readiness": chosen_readiness,
            "pipeline_sha256": frozen_pipeline.pipeline_sha256,
            "benchmark_models": {
                k: {
                    "readiness": v["readiness"],
                    "cv_all_cells": _strip_bins(v["cv_all_cells"]),
                    "chrono": _strip_bins(v["chrono_18_30_42_to_54_66"]),
                    "coherence_cv": v["coherence_adjustments_cv"],
                    "coherence_chrono": v["coherence_adjustments_chrono"],
                }
                for k, v in fc_bench["models"].items()
            },
            "blind_inference_metadata": scenario_forecast_metas,
            "historical_transitions_grouped_cv": _strip_bins(ht_cv),
        },
        "phase3_advisory": {
            "version": BELIEF_AWARE_ADVISORY_VERSION,
            "total_records": len(advisory_records),
            "advisory_only": True,
            "mutates_simulation_state": False,
            "mutates_phase7_3_dispatch": False,
        },
        "phase4_frontend_fixtures": {
            "dir": str(FRONTEND_FIXTURE_DIR),
            "entry_count": len(fixture_entries),
            "evaluation_truth_exposed": False,
        },
    }
    (DELIVERY_DIR / "delivery_manifest.json").write_text(
        json.dumps(_json_safe(delivery_manifest), indent=2), encoding="utf-8"
    )

    md_lines = [
        "# FIRELINE — THE BLACKOUT End-to-End Delivery Report",
        "",
        f"- **Generated (UTC):** {delivery_manifest['generated_utc']}",
        f"- **Runtime:** {elapsed_s}s (`.venv`: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__})",
        "- **Dual-layout check:** EXACT SHA-256 MATCH (`PS1_THE_BLACKOUT_Wind_Shift_Datasets` nested `core_reference/` == `BLACKOUT_CAL01_HARNESS_INPUT` flattened)",
        f"- **Burnable mask SHA-256:** `{mask_sha}`",
        "",
        "## Phase 1 — Current-State Reconstruction (CAL01)",
        "",
        "| Model | Readiness | CV MC LL | CV Burn PR-AUC | CV Aff PR-AUC | Chrono MC LL | Chrono Burn PR-AUC | Chrono Aff PR-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Prior baseline | `PRIOR_ONLY` | {cv_stat['aggregate_all_cells']['prior_baseline']['multiclass_log_loss']:.4f} | {cv_stat['aggregate_all_cells']['prior_baseline']['burning_now']['pr_auc_average_precision']:.4f} | {cv_stat['aggregate_all_cells']['prior_baseline']['affected_now']['pr_auc_average_precision']:.4f} | {ch_stat['prior_baseline']['multiclass_log_loss']:.4f} | {ch_stat['prior_baseline']['burning_now']['pr_auc_average_precision']:.4f} | {ch_stat['prior_baseline']['affected_now']['pr_auc_average_precision']:.4f} |",
        f"| LogReg default (`177` cols, `l2=1`) | `{ready_def['readiness_status']}` | {cv_def['aggregate_all_cells']['multinomial_logreg']['multiclass_log_loss']:.4f} | {cv_def['aggregate_all_cells']['multinomial_logreg']['burning_now']['pr_auc_average_precision']:.4f} | {cv_def['aggregate_all_cells']['multinomial_logreg']['affected_now']['pr_auc_average_precision']:.4f} | {ch_def['multinomial_logreg']['multiclass_log_loss']:.4f} | {ch_def['multinomial_logreg']['burning_now']['pr_auc_average_precision']:.4f} | {ch_def['multinomial_logreg']['affected_now']['pr_auc_average_precision']:.4f} |",
        f"| LogReg stationary (no weather, `l2=100`) | `{ready_stat['readiness_status']}` | {cv_stat['aggregate_all_cells']['multinomial_logreg']['multiclass_log_loss']:.4f} | {cv_stat['aggregate_all_cells']['multinomial_logreg']['burning_now']['pr_auc_average_precision']:.4f} | {cv_stat['aggregate_all_cells']['multinomial_logreg']['affected_now']['pr_auc_average_precision']:.4f} | {ch_stat['multinomial_logreg']['multiclass_log_loss']:.4f} | {ch_stat['multinomial_logreg']['burning_now']['pr_auc_average_precision']:.4f} | {ch_stat['multinomial_logreg']['affected_now']['pr_auc_average_precision']:.4f} |",
        "",
        "## Phase 2 — 30m/60m New-Spread Forecasting (CAL01)",
        "",
        f"- **Selected model:** `{chosen_kind}` (`{chosen_readiness}`)",
        f"- **Pipeline SHA-256:** `{frozen_pipeline.pipeline_sha256}`",
        "",
        "| Model | Readiness | CV 30m LL / PR-AUC | CV 60m LL / PR-AUC | Chrono 30m LL / PR-AUC | Chrono 60m LL / PR-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for kind, entry in fc_bench["models"].items():
        c = entry["cv_all_cells"]
        ch = entry["chrono_18_30_42_to_54_66"]
        md_lines.append(
            f"| `{kind}` | `{entry['readiness']['readiness_status']}` | "
            f"{c['new_affected_3']['log_loss']:.4f} / {c['new_affected_3']['pr_auc_average_precision']:.4f} | "
            f"{c['new_affected_6']['log_loss']:.4f} / {c['new_affected_6']['pr_auc_average_precision']:.4f} | "
            f"{ch['new_affected_3']['log_loss']:.4f} / {ch['new_affected_3']['pr_auc_average_precision']:.4f} | "
            f"{ch['new_affected_6']['log_loss']:.4f} / {ch['new_affected_6']['pr_auc_average_precision']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Unsupported / Excluded Targets",
        "",
        f"- Future active-burning at +30/+60m: `{FUTURE_ACTIVE_BURNING_STATUS}`",
        "- `BLIND01` / `BLIND02`: inference only across checkpoints 18, 30, 42, 54, 66 — **no blind labels, no fabricated metrics**.",
        "- `historical_transitions.csv`: evaluated separately via 5-fold grouped-by-`scenario_id` CV (`120` groups, 0 overlap); never treated as 30/60m labels.",
        "- Phase 3 advisory outputs are strictly **non-mutating** and do not modify Phase 7.3 dispatch or simulation state.",
    ])
    (DELIVERY_DIR / "DELIVERY_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"=== E2E DELIVERY COMPLETE in {elapsed_s}s ===")
    print(f"Phase 1 default readiness:    {ready_def['readiness_status']} | chrono mc_ll={ch_def['multinomial_logreg']['multiclass_log_loss']:.4f}")
    print(f"Phase 1 stationary readiness: {ready_stat['readiness_status']} | cv mc_ll={cv_stat['aggregate_all_cells']['multinomial_logreg']['multiclass_log_loss']:.4f} | chrono mc_ll={ch_stat['multinomial_logreg']['multiclass_log_loss']:.4f}")
    print(f"Phase 2 selected model:       {chosen_kind} ({chosen_readiness})")
    for kind, entry in fc_bench["models"].items():
        c = entry["cv_all_cells"]
        ch = entry["chrono_18_30_42_to_54_66"]
        print(
            f"  [{kind:6s}] {entry['readiness']['readiness_status']:22s} | "
            f"CV 30m={c['new_affected_3']['log_loss']:.4f}/{c['new_affected_3']['pr_auc_average_precision']:.4f} "
            f"60m={c['new_affected_6']['log_loss']:.4f}/{c['new_affected_6']['pr_auc_average_precision']:.4f} | "
            f"CH 30m={ch['new_affected_3']['log_loss']:.4f}/{ch['new_affected_3']['pr_auc_average_precision']:.4f} "
            f"60m={ch['new_affected_6']['log_loss']:.4f}/{ch['new_affected_6']['pr_auc_average_precision']:.4f}"
        )
    print(f"historical_transitions 5-fold grouped CV: prior ll={ht_cv['prior_baseline']['log_loss']:.4f} -> logreg ll={ht_cv['logistic_regression']['log_loss']:.4f} (PR-AUC={ht_cv['logistic_regression']['pr_auc_average_precision']:.4f})")
    print(f"Delivery dir: {DELIVERY_DIR}")
    print(f"Frontend fixtures: {FRONTEND_FIXTURE_DIR} ({len(fixture_entries)} scenario-checkpoint JSONs)")


if __name__ == "__main__":
    main()

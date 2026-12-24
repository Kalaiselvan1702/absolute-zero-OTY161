"""Live authoritative BLACKOUT causal observation replay, forecasting & advisory service.

Enforces:
    - Dual-layout dataset discovery (FIRELINE_BLACKOUT_DATA_DIR, nested Downloads, flattened Downloads).
    - Fail-closed 503 reporting if no BLACKOUT dataset directory is available (zero fake fallback).
    - Strict packet causality: every thermal and weather packet satisfies
      0 <= event_step <= available_step <= checkpoint_step.
    - Complete truth isolation: `calibration_truth.csv` is loaded ONLY briefly inside
      pipeline initialization to calibrate CAL01 OOF & frozen blind pipeline and is
      immediately discarded; zero truth labels are stored or exposed in any API response.
    - Honest readiness tags: `LOW_CONFIDENCE` current state, `PRIOR_ONLY` 30m/60m forecasts
      when learned models fail chronological holdout, and `NOT_DIRECTLY_LABELLED_NOT_SUPPORTED`
      for future active burning.
    - Non-mutating Phase 3 advisory (`advisory_only=True`, `mutates_simulation_state=False`,
      `mutates_phase7_3_dispatch=False`).
"""
from __future__ import annotations

import copy
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.analyst.context_builder import (
    FORBIDDEN_FIXTURE_KEYS,
    find_forbidden_keys_recursive,
)

logger = logging.getLogger("fireline.api.blackout")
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
    FrozenBlackoutForecastPipeline,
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
    select_stationary_state_feature_columns,
)

BLACKOUT_SCENARIOS: tuple[str, ...] = ("CAL01", "BLIND01", "BLIND02")
BLACKOUT_CHECKPOINTS: tuple[int, ...] = (18, 30, 42, 54, 66)

DEFAULT_CANDIDATE_DIRS: tuple[Path, ...] = (
    Path(r"C:\Users\admin\Downloads\PS1_THE_BLACKOUT_Wind_Shift_Datasets"),
    Path(r"C:\Users\admin\Downloads\BLACKOUT_CAL01_HARNESS_INPUT"),
)

_SENTINEL = -999.0
_FEET_TO_M = 0.3048
_KMH_TO_MS = 1.0 / 3.6


class BlackoutDatasetUnavailableError(LookupError):
    """Raised when the external BLACKOUT dataset directory cannot be located."""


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


def _round_grid(
    df_slice: pd.DataFrame,
    col: str,
    *,
    digits: int = 4,
    null_if_nan: bool = True,
) -> list[float | None]:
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


def _extract_terrain_elevation_slope(
    terrain_df: pd.DataFrame,
    cell_coords_df: pd.DataFrame,
) -> tuple[list[float | None], list[float | None]]:
    """Convert raw BLACKOUT terrain table into aligned 64x64 elevation (m) & slope (deg) arrays."""
    merged = cell_coords_df[["cell_id", "row", "col"]].merge(
        terrain_df[["cell_id", "elevation", "elevation_unit"]],
        on="cell_id",
        how="left",
    )
    elev_grid = np.full((64, 64), np.nan, dtype=np.float64)
    for rec in merged.itertuples(index=False):
        raw_val = rec.elevation
        try:
            fv = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv) or fv == _SENTINEL:
            continue
        unit = str(rec.elevation_unit or "m").strip().lower()
        if unit in ("ft", "feet", "foot"):
            fv *= _FEET_TO_M
        elev_grid[int(rec.row), int(rec.col)] = fv

    # Compute finite-difference slope on valid elevation grid (100m spacing),
    # masking slope back to NaN wherever raw elevation was missing.
    raw_elev_valid = np.isfinite(elev_grid)
    filled = np.where(
        raw_elev_valid,
        elev_grid,
        np.nanmedian(elev_grid) if raw_elev_valid.any() else 0.0,
    )
    dy, dx = np.gradient(filled, 100.0)
    slope_grid = np.degrees(np.arctan(np.sqrt(dx * dx + dy * dy)))
    slope_grid = np.where(raw_elev_valid, slope_grid, np.nan)
    elev_out = [round(float(v), 1) if math.isfinite(v) else None for v in elev_grid.ravel().tolist()]
    slope_out = [round(float(v), 1) if math.isfinite(v) else None for v in slope_grid.ravel().tolist()]
    return elev_out, slope_out


def _summarize_causal_weather(weather_df: pd.DataFrame, cutoff_step: int) -> dict[str, Any]:
    """Summarize strictly causal weather packets (excluding -999 / invalid sentinels)."""
    if weather_df.empty:
        return {
            "eligible_packets": 0,
            "valid_wind_packets": 0,
            "mean_wind_speed_m_s": None,
            "mean_wind_from_deg": None,
            "mean_temp_c": None,
            "mean_humidity_pct": None,
            "max_available_step": None,
        }
    max_av = int(pd.to_numeric(weather_df["available_step"], errors="coerce").max())
    if max_av > cutoff_step:
        raise RuntimeError(f"Causal violation in weather packets: available_step {max_av} > {cutoff_step}")

    ws_raw = pd.to_numeric(weather_df["wind_speed"], errors="coerce")
    unit = weather_df["speed_unit"].astype(str).str.strip().str.lower()
    ws_ms = np.where(unit.isin(["km/h", "kmh", "kph"]), ws_raw * _KMH_TO_MS, ws_raw)
    wf = pd.to_numeric(weather_df["wind_from_deg"], errors="coerce").to_numpy(dtype=np.float64)
    valid_w = (
        np.isfinite(ws_ms) & (ws_ms >= 0) & (ws_ms != _SENTINEL)
        & np.isfinite(wf) & (wf >= 0) & (wf <= 360)
    )
    mean_ws = None
    mean_wf = None
    if valid_w.any():
        u = -ws_ms[valid_w] * np.sin(np.radians(wf[valid_w]))
        v = -ws_ms[valid_w] * np.cos(np.radians(wf[valid_w]))
        mu, mv = float(np.mean(u)), float(np.mean(v))
        mean_ws = round(float(np.mean(ws_ms[valid_w])), 2)
        mean_wf = round(float((np.degrees(np.arctan2(-mu, -mv)) + 360.0) % 360.0), 1)

    temp = pd.to_numeric(weather_df["temp_c"], errors="coerce").to_numpy(dtype=np.float64)
    valid_t = np.isfinite(temp) & (temp != _SENTINEL) & (temp > -50) & (temp < 70)
    rh = pd.to_numeric(weather_df["humidity_pct"], errors="coerce").to_numpy(dtype=np.float64)
    valid_rh = np.isfinite(rh) & (rh != _SENTINEL) & (rh >= 0) & (rh <= 100)

    return {
        "eligible_packets": int(len(weather_df)),
        "valid_wind_packets": int(valid_w.sum()),
        "mean_wind_speed_m_s": mean_ws,
        "mean_wind_from_deg": mean_wf,
        "mean_temp_c": round(float(np.mean(temp[valid_t])), 1) if valid_t.any() else None,
        "mean_humidity_pct": round(float(np.mean(rh[valid_rh])), 1) if valid_rh.any() else None,
        "max_available_step": max_av,
    }


def resolve_blackout_data_dir(explicit: Path | str | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        return Path(explicit) if Path(explicit).is_dir() else None
    env_dir = os.environ.get("FIRELINE_BLACKOUT_DATA_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(DEFAULT_CANDIDATE_DIRS)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


class BlackoutLiveService:
    """Thread-safe live causal BLACKOUT replay, forecasting, and advisory engine."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._explicit_data_dir = data_dir
        self._lock = threading.RLock()
        self._initialized = False
        self._init_error: str | None = None
        self._data_dir: Path | None = None
        self._obs_dataset: Any | None = None
        self._frozen_pipeline: FrozenBlackoutForecastPipeline | None = None
        self._cal01_oof_df: pd.DataFrame | None = None
        self._chosen_kind: str = "prior"
        self._chosen_readiness: str = "PRIOR_ONLY"
        self._current_state_readiness: str = "LOW_CONFIDENCE"
        self._units: tuple[Any, ...] = ()
        self._mask_sha: str = ""
        self._terrain_elev: list[float | None] = []
        self._terrain_slope: list[float | None] = []
        self._payload_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._scenario_replay_cache: dict[str, Any] = {}
        self._scenario_forecast_cache: dict[str, pd.DataFrame] = {}
        self._feature_cfg = BlackoutFeatureConfig()
        self._adv_cfg = BeliefAwareDecisionConfig()

    def get_dataset_status(self) -> dict[str, Any]:
        resolved = resolve_blackout_data_dir(self._explicit_data_dir)
        return {
            "available": resolved is not None,
            "initialized": self._initialized,
            "data_dir_name": resolved.name if resolved is not None else None,
            "error": self._init_error,
            "scenarios": list(BLACKOUT_SCENARIOS),
            "checkpoints": list(BLACKOUT_CHECKPOINTS),
            "current_state_readiness": self._current_state_readiness if self._initialized else None,
            "forecast_model_selected": self._chosen_kind if self._initialized else None,
            "forecast_readiness": self._chosen_readiness if self._initialized else None,
            "evaluation_truth_exposed": False,
        }

    def _ensure_initialized(self) -> None:
        with self._lock:
            if self._initialized:
                return
            data_dir = resolve_blackout_data_dir(self._explicit_data_dir)
            if data_dir is None:
                self._init_error = (
                    "BLACKOUT dataset directory unavailable. Set FIRELINE_BLACKOUT_DATA_DIR "
                    "to the PS1_THE_BLACKOUT_Wind_Shift_Datasets or flattened harness input folder."
                )
                raise BlackoutDatasetUnavailableError(self._init_error)

            try:
                obs_ds = load_blackout_observation_dataset(data_dir)
                # Run CAL01 causal replay + feature extraction for server-side model selection.
                cal_rep = replay_scenario_observations(obs_ds, "CAL01")
                cal_ft = build_blackout_feature_tables(cal_rep.snapshots, config=self._feature_cfg)
                stationary_cols = select_stationary_state_feature_columns(cal_ft)

                # Truth is strictly local to initialization and NEVER retained on self or exposed.
                truth_bundle = load_blackout_calibration_truth(data_dir, checkpoints=obs_ds.checkpoints)
                cv_stat = run_cal01_current_state_cv(
                    cal_ft,
                    truth_bundle,
                    feature_columns=stationary_cols,
                    config=BlackoutStateCVConfig(
                        logreg_config=MultinomialLogRegConfig(l2_reg=100.0, max_iter=1000)
                    ),
                )
                ch_stat = run_cal01_chronological_stress_test(
                    cal_ft,
                    truth_bundle,
                    feature_columns=stationary_cols,
                    config=MultinomialLogRegConfig(l2_reg=100.0, max_iter=1000),
                )
                ready_stat = assess_current_state_readiness(cv_stat, ch_stat)

                fc_bench = run_cal01_forecast_benchmark(
                    cal_ft,
                    truth_bundle,
                    feature_columns=stationary_cols,
                    candidate_configs=[
                        BinaryHorizonConfig(model_kind="prior"),
                        BinaryHorizonConfig(model_kind="logreg", l2_reg=100.0),
                    ],
                )
                chosen_kind = "prior"
                best_score = float("inf")
                for kind in ("logreg",):
                    entry = fc_bench["models"][kind]
                    st = entry["readiness"]["readiness_status"]
                    if st in ("VALIDATED_FOR_FORECAST", "LOW_CONFIDENCE"):
                        ll = (
                            entry["cv_all_cells"]["new_affected_3"]["log_loss"]
                            + entry["cv_all_cells"]["new_affected_6"]["log_loss"]
                        )
                        if ll < best_score:
                            best_score = ll
                            chosen_kind = kind
                chosen_readiness = fc_bench["models"][chosen_kind]["readiness"]["readiness_status"]
                frozen = fit_frozen_forecast_pipeline(
                    cal_ft,
                    truth_bundle,
                    feature_columns=stationary_cols,
                    horizon_config=BinaryHorizonConfig(model_kind=chosen_kind, l2_reg=100.0),
                    state_l2_reg=100.0,
                    readiness_status=chosen_readiness,
                )
                # Drop truth_bundle immediately after calibration.
                del truth_bundle

                cal_oof_df = fc_bench["oof_frames"][chosen_kind].copy(deep=True)
                cal_t18 = cal_oof_df[cal_oof_df["checkpoint_step"] == 18]
                units = parse_blackout_units(obs_ds.resources, cal_t18[["cell_id", "row", "col"]])
                mask_sha = compute_burnable_mask_sha256(cal_t18)
                elev_arr, slope_arr = _extract_terrain_elevation_slope(
                    obs_ds.terrain, cal_t18[["cell_id", "row", "col"]]
                )

                self._data_dir = data_dir
                self._obs_dataset = obs_ds
                self._frozen_pipeline = frozen
                self._cal01_oof_df = cal_oof_df
                self._chosen_kind = chosen_kind
                self._chosen_readiness = str(chosen_readiness)
                self._current_state_readiness = str(ready_stat["readiness_status"])
                self._units = units
                self._mask_sha = mask_sha
                self._terrain_elev = elev_arr
                self._terrain_slope = slope_arr
                self._scenario_replay_cache["CAL01"] = cal_rep
                self._scenario_forecast_cache["CAL01"] = cal_oof_df
                self._init_error = None
                self._initialized = True
            except BlackoutDatasetUnavailableError:
                raise
            except Exception:
                logger.exception("BLACKOUT dataset initialization failed")
                self._init_error = "Failed to initialize BLACKOUT dataset."
                raise

    def get_catalogue(self) -> dict[str, Any]:
        self._ensure_initialized()
        assert self._obs_dataset is not None
        return _json_safe({
            "source": "LIVE_PYTHON_BACKEND",
            "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
            "dataset_id": "blackout_64x64_100m",
            "grid_rows": 64,
            "grid_cols": 64,
            "cell_size_m": 100,
            "burnable_mask_sha256": self._mask_sha,
            "evaluation_truth_exposed": False,
            "current_state_readiness": self._current_state_readiness,
            "forecast_model_selected": self._chosen_kind,
            "forecast_readiness": self._chosen_readiness,
            "advisory_version": BELIEF_AWARE_ADVISORY_VERSION,
            "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
            "scenarios": list(BLACKOUT_SCENARIOS),
            "checkpoints": list(BLACKOUT_CHECKPOINTS),
            "units": [u.__dict__ for u in self._units],
            "entries": [
                {
                    "scenario_id": sid,
                    "checkpoint_step": step,
                    "checkpoint_minute": step * 10,
                    "is_blind_scenario": sid.startswith("BLIND"),
                    "file": f"/api/blackout/replay/{sid}/{step}",
                }
                for sid in BLACKOUT_SCENARIOS
                for step in BLACKOUT_CHECKPOINTS
            ],
            "limitations": [
                "Synthetic benchmark dataset — NOT field-calibrated Ooty wildfire prediction.",
                "No BLIND01/BLIND02 evaluation labels exist; blind outputs carry zero fabricated metrics.",
                "Future active-burning at +30/+60m is not directly labelled and remains unavailable.",
                "Phase 3 advisory assignments are non-mutating and do not alter Phase 7.3 dispatch.",
                "Cells with thermal_source_count == 0 represent unobserved areas, NOT zero fire risk.",
            ],
        })

    def replay_checkpoint(
        self,
        scenario_id: str,
        checkpoint_step: int,
        *,
        force_recompute: bool = False,
    ) -> dict[str, Any]:
        sid = str(scenario_id or "").strip().upper()
        if sid not in BLACKOUT_SCENARIOS:
            raise ValueError(
                f"Unsupported BLACKOUT scenario_id {scenario_id!r}; allowed={list(BLACKOUT_SCENARIOS)}"
            )
        if isinstance(checkpoint_step, bool) or not isinstance(checkpoint_step, int) or checkpoint_step not in BLACKOUT_CHECKPOINTS:
            raise ValueError(
                f"Unsupported BLACKOUT checkpoint_step {checkpoint_step!r}; allowed={list(BLACKOUT_CHECKPOINTS)}"
            )

        self._ensure_initialized()
        assert self._obs_dataset is not None
        assert self._frozen_pipeline is not None
        assert self._cal01_oof_df is not None

        cache_key = (sid, checkpoint_step)
        with self._lock:
            if not force_recompute and cache_key in self._payload_cache:
                return copy.deepcopy(self._payload_cache[cache_key])

        # 1. Execute LIVE causal observation replay strictly enforcing available_step <= checkpoint_step.
        with self._lock:
            rep = None if force_recompute else self._scenario_replay_cache.get(sid)
        if rep is None:
            rep = replay_scenario_observations(self._obs_dataset, sid)
            with self._lock:
                self._scenario_replay_cache[sid] = rep
        snap_idx = next(
            (i for i, s in enumerate(rep.snapshots) if int(s.cutoff_step) == checkpoint_step),
            None,
        )
        if snap_idx is None:
            raise RuntimeError(f"Checkpoint {checkpoint_step} missing from live replay for {sid}")
        snap = rep.snapshots[snap_idx]
        rep_row = rep.metadata.replays[snap_idx]

        # Explicit runtime causal guard on eligible thermal & weather packets.
        available_maxes: list[int] = []
        tp = snap.thermal_packets
        if not tp.empty:
            t_ev = pd.to_numeric(tp["event_step"], errors="raise")
            t_av = pd.to_numeric(tp["available_step"], errors="raise")
            if bool((t_ev > t_av).any()) or bool((t_av > checkpoint_step).any()):
                raise RuntimeError(f"Thermal causal leakage detected for {sid} T{checkpoint_step}")
            available_maxes.append(int(t_av.max()))
        wp = snap.weather_packets
        if not wp.empty:
            w_ev = pd.to_numeric(wp["event_step"], errors="raise")
            w_av = pd.to_numeric(wp["available_step"], errors="raise")
            if bool((w_ev > w_av).any()) or bool((w_av > checkpoint_step).any()):
                raise RuntimeError(f"Weather causal leakage detected for {sid} T{checkpoint_step}")
            available_maxes.append(int(w_av.max()))
        max_packet_available_step: int | None = max(available_maxes) if available_maxes else None

        weather_summary = _summarize_causal_weather(wp, checkpoint_step)

        # 2. Obtain forecast/belief dataframe (strictly truth-free!).
        if sid == "CAL01":
            sl = self._cal01_oof_df[self._cal01_oof_df["checkpoint_step"] == checkpoint_step].reset_index(drop=True)
        else:
            with self._lock:
                b_df = None if force_recompute else self._scenario_forecast_cache.get(sid)
            if b_df is None:
                ft = build_blackout_feature_tables(rep.snapshots, config=self._feature_cfg)
                b_df, _ = predict_blackout_forecast_bundle(self._frozen_pipeline, ft)
                with self._lock:
                    self._scenario_forecast_cache[sid] = b_df
            sl = b_df[b_df["checkpoint_step"] == checkpoint_step].reset_index(drop=True)

        # 3. Non-mutating Phase 3 belief-aware advisory.
        bi = build_belief_input(
            sl,
            expected_scenario_id=sid,
            expected_checkpoint_step=checkpoint_step,
            expected_burnable_mask_sha256=self._mask_sha,
        )
        ares = compute_belief_aware_advisory(bi, self._units, config=self._adv_cfg)
        advisory = {
            "scenario_id": sid,
            "checkpoint_step": checkpoint_step,
            "advisory_only": True,
            "mutates_simulation_state": False,
            "mutates_phase7_3_dispatch": False,
            "readiness_status": ares.readiness_status,
            "comparison": ares.comparison,
            "experimental_particle_summary": dict(ares.experimental_particle_summary),
            "baseline_assignments": [a.__dict__ for a in ares.baseline_assignments],
            "belief_aware_assignments": [a.__dict__ for a in ares.belief_aware_assignments],
        }

        payload = _json_safe({
            "source": "LIVE_PYTHON_BACKEND",
            "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
            "scenario_id": sid,
            "checkpoint_step": checkpoint_step,
            "checkpoint_minute": checkpoint_step * 10,
            "grid_rows": 64,
            "grid_cols": 64,
            "cell_size_m": 100,
            "burnable_mask_sha256": self._mask_sha,
            "evaluation_truth_exposed": False,
            "has_evaluation_labels": False,
            "is_blind_scenario": sid.startswith("BLIND"),
            "readiness_status": self._chosen_readiness,
            "current_state_readiness": self._current_state_readiness,
            "calibration_status": "UNCALIBRATED",
            "protected_region_vuln_exposure": "UNAVAILABLE",
            "model_version": self._frozen_pipeline.model_version,
            "pipeline_sha256": self._frozen_pipeline.pipeline_sha256,
            "replay_provenance_id": str(sl["replay_provenance_id"].iloc[0]),
            "max_packet_available_step": max_packet_available_step,
            "eligible_thermal_packets": int(rep_row["eligible_thermal"]),
            "eligible_weather_packets": int(rep_row["eligible_weather"]),
            "late_thermal_excluded": int(rep_row["thermal_late_measurements_not_yet_available"]),
            "late_weather_excluded": int(rep_row["weather_late_measurements_not_yet_available"]),
            "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
            "weather_summary": weather_summary,
            "units": [u.__dict__ for u in self._units],
            "terrain_elevation_m": self._terrain_elev,
            "terrain_slope_deg": self._terrain_slope,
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
            "advisory": advisory,
        })

        # Fail-closed recursive truth isolation assertion before returning or caching.
        leaked = find_forbidden_keys_recursive(payload, FORBIDDEN_FIXTURE_KEYS)
        if leaked:
            raise RuntimeError(f"Forbidden truth keys leaked in BLACKOUT response: {leaked}")
        assert payload["evaluation_truth_exposed"] is False
        assert payload["has_evaluation_labels"] is False

        with self._lock:
            self._payload_cache[cache_key] = copy.deepcopy(payload)
        return copy.deepcopy(payload)

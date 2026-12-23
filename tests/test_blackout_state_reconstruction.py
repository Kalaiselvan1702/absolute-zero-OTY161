"""Comprehensive offline tests for FIRELINE THE BLACKOUT Integration 02.

Covers causal thermal/weather/terrain feature extraction, spatial observation
context, strict truth isolation, 3-state probabilistic current-state estimation,
burnability invariants, spatially grouped CV, chronological stress test, and
blind inference without truth files.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.data import (
    BlackoutFeatureConfig,
    BlackoutFeatureTable,
    BlackoutReplayError,
    BlackoutTruthBundle,
    FEET_TO_METRES,
    KMH_TO_MS,
    build_blackout_feature_table,
    build_blackout_feature_tables,
    build_spatial_observation_context,
    build_thermal_features,
    build_weather_features,
    load_blackout_calibration_truth,
    load_blackout_observation_dataset,
    normalize_blackout_terrain,
    replay_cal01_observations,
)
from fireline.data.blackout_replay import (
    CAL01_EXPECTED_CUTOFF_STEPS,
    CAL01_SCENARIO_ID,
    BlackoutObservationSnapshot,
)
from fireline.prediction import (
    BLACKOUT_PRIOR_MODEL_VERSION,
    BLACKOUT_STATE_MODEL_VERSION,
    BlackoutStateCVConfig,
    BlackoutStateError,
    FoldPreprocessor,
    MultinomialLogRegConfig,
    MultinomialLogRegEstimator,
    PriorBaselineEstimator,
    STATE_AFFECTED_NOT_BURNING,
    STATE_BURNING,
    STATE_UNAFFECTED,
    assign_spatial_blocks,
    build_group_kfold_splits,
    compute_predictive_entropy,
    encode_current_state_targets,
    evaluate_current_state_metrics,
    predict_current_state_beliefs,
    run_cal01_chronological_stress_test,
    run_cal01_current_state_cv,
    select_default_state_feature_columns,
    validate_belief_frame,
)


# ---------------------------------------------------------------------------
# Minimal synthetic fixture helpers (no raw challenge dataset required)
# ---------------------------------------------------------------------------


def _make_terrain_df(
    side: int = 8,
    spacing_m: float = 100.0,
    *,
    rock_cells: set[str] | None = None,
    elevation_fn=None,
) -> pd.DataFrame:
    rows = []
    rock_set = rock_cells or set()
    for r in range(side):
        for c in range(side):
            cid = f"C{r * side + c:04d}"
            x_m = float(c * spacing_m)
            y_m = float(r * spacing_m)
            elev = float(elevation_fn(x_m, y_m)) if elevation_fn else 100.0 + 0.05 * x_m + 0.02 * y_m
            unit = "m"
            fd = 0.7
            fm = 0.25
            lc = "rock" if cid in rock_set else ["forest", "grass", "shrub"][(r + c) % 3]
            if (r == 0 and c == 1):
                elev = elev / FEET_TO_METRES
                unit = "ft"
            if (r == 0 and c == 2):
                fd = -999.0
            if (r == 0 and c == 3):
                fm = np.nan
            rows.append({
                "cell_id": cid,
                "x_m": x_m,
                "y_m": y_m,
                "elevation": elev,
                "elevation_unit": unit,
                "fuel_density": fd,
                "fuel_moisture": fm,
                "land_cover": lc,
            })
    return pd.DataFrame(rows)


def _make_sensor_sources_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"source_id": "GROUND_A", "sensor_type": "ground", "thermal_units": "mixed", "description": "trust 0.9"},
        {"source_id": "DRONE_A", "sensor_type": "drone", "thermal_units": "mixed", "description": "trust 0.5"},
        {"source_id": "DRONE_B", "sensor_type": "drone", "thermal_units": "fraction", "description": "trust 0.8"},
        {"source_id": "SAT_A", "sensor_type": "satellite", "thermal_units": "pct", "description": "trust 0.3"},
    ])


def _write_synthetic_blackout_dir(
    base_dir: Path,
    *,
    scenario_id: str = CAL01_SCENARIO_ID,
    side: int = 8,
    cutoffs: tuple[int, ...] = CAL01_EXPECTED_CUTOFF_STEPS,
    include_truth: bool = True,
    split: str = "calibration",
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    base_dir.mkdir(parents=True, exist_ok=True)
    rock_cells = {f"C{side * side - 1:04d}", f"C{side * side - 2:04d}"}
    terrain = _make_terrain_df(side=side, rock_cells=rock_cells)
    # Add 2 exact duplicate rows to confirm dedupe.
    terrain_raw = pd.concat([terrain, terrain.iloc[:2]], ignore_index=True)
    terrain_raw.to_csv(base_dir / "terrain.csv", index=False)

    sources = _make_sensor_sources_df()
    sources.to_csv(base_dir / "sensor_sources.csv", index=False)

    pd.DataFrame([
        {"unit_id": "U1", "start_cell": "C0000", "speed_m_per_min": 50.0, "capacity_cells": 4, "cooldown_min": 20}
    ]).to_csv(base_dir / "resources.csv", index=False)

    pd.DataFrame([
        {
            "scenario_id": scenario_id,
            "cutoff_step": cs,
            "cutoff_minute": cs * 10,
            "forecast_horizon_steps_1": 3,
            "forecast_horizon_steps_2": 6,
        }
        for cs in cutoffs
    ]).to_csv(base_dir / "checkpoints.csv", index=False)

    pd.DataFrame([
        {
            "scenario_id": scenario_id,
            "split": split,
            "initial_step": 0,
            "last_truth_step": 72,
            "initial_ignition_cell": "C0000",
        }
    ]).to_csv(base_dir / "scenario_catalog.csv", index=False)

    # Quarantined files (poisoned values to prove they are never read!).
    pd.DataFrame([
        {
            "station_id": "POISON",
            "hour": 0,
            "x_m": 0.0,
            "y_m": 0.0,
            "wind_speed": 9999.0,
            "speed_unit": "m/s",
            "wind_from_deg": 180.0,
            "temp_c": 999.0,
            "humidity_pct": 5.0,
        }
    ]).to_csv(base_dir / "weather.csv", index=False)

    pd.DataFrame([
        {
            "scenario_id": "HIST01",
            "fuel_density": 0.5,
            "moisture": 0.2,
            "slope_deg": 10.0,
            "wind_toward_target_ms": 3.0,
            "distance_m": 100.0,
            "ignited_next_step": 1,
        }
    ]).to_csv(base_dir / "historical_transitions.csv", index=False)

    # Construct spatially structured synthetic states & causal observations.
    truth_rows = []
    thermal_rows = []
    weather_rows = []
    tid = 1
    wid = 1
    cell_ids = terrain["cell_id"].tolist()

    for cs in cutoffs:
        for idx, cid in enumerate(cell_ids):
            r = idx // side
            c = idx % side
            burnable = 0 if cid in rock_cells else 1
            if not burnable:
                burning, affected, na3, na6 = 0, 0, 0, 0
            else:
                dist = math.hypot(r - 1.5, c - 1.5)
                burn_radius = 1.2 + cs / 25.0
                aff_radius = burn_radius + 1.0
                if abs(dist - burn_radius) <= 0.9:
                    burning, affected, na3, na6 = 1, 1, 0, 0
                elif dist < burn_radius:
                    burning, affected, na3, na6 = 0, 1, 0, 0
                elif dist <= aff_radius:
                    burning, affected, na3, na6 = 0, 0, 1, 1
                else:
                    burning, affected, na3, na6 = 0, 0, 0, 0

            truth_rows.append({
                "scenario_id": scenario_id,
                "cutoff_step": cs,
                "cell_id": cid,
                "burning_now": burning,
                "affected_now": affected,
                "new_affected_3": na3,
                "new_affected_6": na6,
                "burnable": burnable,
            })

            # Emit thermal packets for most cells with noise, sentinels, and latency.
            if rng.random() < 0.7:
                src = ["GROUND_A", "DRONE_A", "DRONE_B", "SAT_A"][idx % 4]
                if burning:
                    val = float(np.clip(0.85 + rng.normal(0, 0.08), 0.05, 0.99))
                elif affected:
                    val = float(np.clip(0.35 + rng.normal(0, 0.08), 0.02, 0.95))
                    # Earlier higher reading for cooling/burnout signal.
                    thermal_rows.append({
                        "scenario_id": scenario_id,
                        "packet_id": f"{scenario_id}-T{tid:06d}",
                        "source_id": src,
                        "cell_id": cid,
                        "event_step": max(0, cs - 6),
                        "available_step": max(0, cs - 5),
                        "thermal_value": float(np.clip(0.82 + rng.normal(0, 0.05), 0.1, 0.99)),
                        "thermal_unit": "fraction",
                        "quality_hint": 0.8,
                    })
                    tid += 1
                else:
                    val = float(np.clip(0.05 + rng.normal(0, 0.04), 0.0, 0.45))

                use_pct = (idx % 2 == 1)
                thermal_rows.append({
                    "scenario_id": scenario_id,
                    "packet_id": f"{scenario_id}-T{tid:06d}",
                    "source_id": src,
                    "cell_id": cid,
                    "event_step": max(0, cs - 1),
                    "available_step": cs,
                    "thermal_value": val * 100.0 if use_pct else val,
                    "thermal_unit": "pct" if use_pct else "fraction",
                    "quality_hint": round(float(rng.uniform(0.2, 1.0)), 3),
                })
                tid += 1

        # Add a delayed future-arriving packet that must NOT leak into cs.
        thermal_rows.append({
            "scenario_id": scenario_id,
            "packet_id": f"{scenario_id}-T{tid:06d}",
            "source_id": "DRONE_A",
            "cell_id": "C0000",
            "event_step": cs,
            "available_step": cs + 2,
            "thermal_value": 0.99,
            "thermal_unit": "fraction",
            "quality_hint": 1.0,
        })
        tid += 1

        # Add weather packets for 2 stations.
        for sid, sx, sy, wunit, wspd, wdeg in (
            ("S00", 150.0, 150.0, "m/s", 5.0, 90.0),
            ("S01", 550.0, 550.0, "km/h", 18.0, 80.0),
        ):
            weather_rows.append({
                "scenario_id": scenario_id,
                "packet_id": f"{scenario_id}-W{wid:05d}",
                "station_id": sid,
                "event_step": max(0, cs - 1),
                "available_step": cs,
                "x_m": sx,
                "y_m": sy,
                "wind_speed": wspd,
                "speed_unit": wunit,
                "wind_from_deg": wdeg,
                "temp_c": 26.0,
                "humidity_pct": 38.0,
            })
            wid += 1

    pd.DataFrame(thermal_rows).to_csv(base_dir / "thermal_packets.csv", index=False)
    pd.DataFrame(weather_rows).to_csv(base_dir / "weather_packets.csv", index=False)
    if include_truth:
        pd.DataFrame(truth_rows).to_csv(base_dir / "calibration_truth.csv", index=False)
    return base_dir


def _make_simple_snapshot(
    thermal_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    terrain_df: pd.DataFrame,
    *,
    scenario_id: str = CAL01_SCENARIO_ID,
    cutoff_step: int = 18,
) -> BlackoutObservationSnapshot:
    return BlackoutObservationSnapshot(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step,
        cutoff_minute=cutoff_step * 10,
        _thermal_packets=thermal_df.copy(deep=True),
        _weather_packets=weather_df.copy(deep=True),
        _sensor_sources=_make_sensor_sources_df(),
        _terrain=terrain_df.copy(deep=True),
        _resources=pd.DataFrame(),
        eligible_thermal=len(thermal_df),
        eligible_weather=len(weather_df),
        thermal_late_measurements_not_yet_available=0,
        weather_late_measurements_not_yet_available=0,
        thermal_future_event_packets=0,
        weather_future_event_packets=0,
        thermal_quality={},
        weather_quality={},
        thermal_asof_sha256="t_sha",
        weather_asof_sha256="w_sha",
        terrain_sha256="ter_sha",
    )


# ---------------------------------------------------------------------------
# Thermal feature tests
# ---------------------------------------------------------------------------


def test_thermal_normalization_sentinels_unclipped_and_quality_hint() -> None:
    tp = pd.DataFrame([
        # Valid fraction & valid pct for same cell/source -> different events.
        {"scenario_id": "CAL01", "packet_id": "P1", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 10, "available_step": 11, "thermal_value": 0.4, "thermal_unit": "fraction", "quality_hint": 0.9},
        {"scenario_id": "CAL01", "packet_id": "P2", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 12, "available_step": 13, "thermal_value": 60.0, "thermal_unit": "pct", "quality_hint": 0.25},
        # Later event is sentinel -999 -> must NOT overwrite valid event_step=12!
        {"scenario_id": "CAL01", "packet_id": "P3", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 14, "available_step": 14, "thermal_value": -999.0, "thermal_unit": "fraction", "quality_hint": 1.0},
        # Null and out-of-range (unclipped!) readings.
        {"scenario_id": "CAL01", "packet_id": "P4", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 15, "available_step": 15, "thermal_value": np.nan, "thermal_unit": "pct", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "P5", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 16, "available_step": 16, "thermal_value": 135.0, "thermal_unit": "pct", "quality_hint": 0.9},
        {"scenario_id": "CAL01", "packet_id": "P6", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 17, "available_step": 17, "thermal_value": -0.35, "thermal_unit": "fraction", "quality_hint": 0.9},
        # Cell C0001 has ONLY out-of-range -> latest_value must remain NaN (not clipped to 1.0!).
        {"scenario_id": "CAL01", "packet_id": "P7", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 10, "available_step": 10, "thermal_value": 1.9, "thermal_unit": "fraction", "quality_hint": 1.0},
    ])
    df, meta = build_thermal_features(tp, _make_sensor_sources_df(), ["C0000", "C0001", "C0002"], cutoff_step=18)
    r0 = df.loc[df["cell_id"] == "C0000"].iloc[0]
    assert r0["thermal_ground_a_present"] == 1
    assert r0["thermal_ground_a_packet_count"] == 6
    assert r0["thermal_ground_a_valid_count"] == 2
    assert r0["thermal_ground_a_sentinel_count"] == 1
    assert r0["thermal_ground_a_null_count"] == 1
    assert r0["thermal_ground_a_invalid_range_count"] == 2
    assert math.isclose(r0["thermal_ground_a_latest_value"], 0.6, rel_tol=1e-12)
    assert math.isclose(r0["thermal_ground_a_latest_event_step"], 12.0)
    assert math.isclose(r0["thermal_ground_a_age_steps"], 6.0)
    assert math.isclose(r0["thermal_ground_a_latency_median_steps"], 1.0)
    # quality_hint retained verbatim as raw signal (0.25 from event 12, NOT weighted by description "trust 0.9").
    assert math.isclose(r0["thermal_ground_a_latest_quality_hint_median"], 0.25)
    assert math.isclose(r0["thermal_ground_a_recent_valid_trend"], 0.2, rel_tol=1e-12)

    r1 = df.loc[df["cell_id"] == "C0001"].iloc[0]
    assert r1["thermal_drone_a_present"] == 1
    assert r1["thermal_drone_a_valid_count"] == 0
    assert r1["thermal_drone_a_invalid_range_count"] == 1
    assert np.isnan(r1["thermal_drone_a_latest_value"])
    assert r1["thermal_source_count"] == 0
    assert np.isnan(r1["thermal_conflict_score"])

    r2 = df.loc[df["cell_id"] == "C0002"].iloc[0]
    assert r2["thermal_source_count"] == 0
    assert r2["thermal_has_any_valid"] == 0
    assert np.isnan(r2["thermal_latest_median"])
    assert np.isnan(r2["thermal_observation_age_steps"])
    assert meta["total_invalid_range_unclipped"] == 3
    assert meta["total_sentinel_minus999"] == 1


def test_thermal_same_event_multiplicity_late_event_time_and_cross_source_conflict() -> None:
    tp = pd.DataFrame([
        # Two distinct packets sharing (source, cell, event_step=10) -> must aggregate deterministically.
        {"scenario_id": "CAL01", "packet_id": "P1", "source_id": "DRONE_A", "cell_id": "C0000", "event_step": 10, "available_step": 11, "thermal_value": 0.2, "thermal_unit": "fraction", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "P2", "source_id": "DRONE_A", "cell_id": "C0000", "event_step": 10, "available_step": 15, "thermal_value": 0.8, "thermal_unit": "fraction", "quality_hint": 0.9},
        # Older event (event_step=8) that arrived LATER (available_step=17) -> must NOT beat event_step=10!
        {"scenario_id": "CAL01", "packet_id": "P3", "source_id": "DRONE_A", "cell_id": "C0000", "event_step": 8, "available_step": 17, "thermal_value": 0.99, "thermal_unit": "fraction", "quality_hint": 1.0},
        # Conflicting second source SAT_A at event_step=12.
        {"scenario_id": "CAL01", "packet_id": "P4", "source_id": "SAT_A", "cell_id": "C0000", "event_step": 12, "available_step": 12, "thermal_value": 95.0, "thermal_unit": "pct", "quality_hint": 0.4},
    ])
    df, _ = build_thermal_features(tp, _make_sensor_sources_df(), ["C0000"], cutoff_step=18)
    r = df.iloc[0]
    assert r["thermal_drone_a_max_same_event_multiplicity"] == 2
    assert r["thermal_drone_a_total_same_event_extra_packets"] == 1
    assert math.isclose(r["thermal_drone_a_latest_value"], 0.5, rel_tol=1e-12)
    assert math.isclose(r["thermal_drone_a_latest_event_step"], 10.0)
    assert math.isclose(r["thermal_drone_a_latest_event_dispersion"], 0.3, rel_tol=1e-12)
    assert math.isclose(r["thermal_drone_a_latest_event_span"], 0.6, rel_tol=1e-12)
    assert math.isclose(r["thermal_drone_a_latency_min_steps"], 1.0)
    assert math.isclose(r["thermal_drone_a_latency_max_steps"], 5.0)
    assert math.isclose(r["thermal_drone_a_latency_median_steps"], 3.0)
    # Cross-source fusion preserves source values and computes conflict.
    assert r["thermal_source_count"] == 2
    assert math.isclose(r["thermal_latest_median"], 0.725, rel_tol=1e-12)
    assert math.isclose(r["thermal_conflict_score"], 0.45, rel_tol=1e-12)
    assert math.isclose(r["thermal_latest_mad"], 0.225, rel_tol=1e-12)
    assert math.isclose(r["thermal_observation_age_steps"], 6.0)  # newest: SAT_A 18-12
    assert math.isclose(r["thermal_oldest_age_steps"], 8.0)       # oldest: DRONE_A 18-10
    assert math.isclose(r["thermal_age_span_steps"], 2.0)

    # Shuffling input rows must produce identical output.
    df_shuf, _ = build_thermal_features(tp.iloc[::-1].reset_index(drop=True), _make_sensor_sources_df(), ["C0000"], cutoff_step=18)
    pd.testing.assert_frame_equal(df, df_shuf)


def test_thermal_delayed_packet_absent_before_arrival_and_present_at_arrival(tmp_path: Path) -> None:
    data_dir = _write_synthetic_blackout_dir(tmp_path / "cal01", side=4, cutoffs=(18, 30, 42, 54, 66))
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    # Replay directly via Integration 01 API: verify delayed packet absent at T18, present at T30.
    replay = replay_cal01_observations(obs)
    t18_snap = replay.snapshots[0]
    t30_snap = replay.snapshots[1]
    assert not ((t18_snap.thermal_packets["event_step"] == 18) & (t18_snap.thermal_packets["available_step"] == 20)).any()
    assert ((t30_snap.thermal_packets["event_step"] == 18) & (t30_snap.thermal_packets["available_step"] == 20)).any()

    # Causal guard rejects packet arriving after cutoff_step.
    bad_tp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "LATE", "source_id": "DRONE_A", "cell_id": "C0000", "event_step": 18, "available_step": 19, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 1.0}
    ])
    with pytest.raises(BlackoutReplayError, match="causality"):
        build_thermal_features(bad_tp, _make_sensor_sources_df(), ["C0000"], cutoff_step=18)


# ---------------------------------------------------------------------------
# Weather feature tests
# ---------------------------------------------------------------------------


def test_weather_units_circular_mean_downwind_sign_and_independent_validation() -> None:
    # Two packets at same station/event wrapping across 0°/360° (350° and 10°).
    # True circular mean wind-FROM is 0° (North), so downwind blows South (u=0, v=-speed).
    wp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "W1", "station_id": "S00", "event_step": 10, "available_step": 10, "x_m": 0.0, "y_m": 0.0, "wind_speed": 36.0, "speed_unit": "km/h", "wind_from_deg": 350.0, "temp_c": 25.0, "humidity_pct": -999.0},
        {"scenario_id": "CAL01", "packet_id": "W2", "station_id": "S00", "event_step": 10, "available_step": 12, "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "m/s", "wind_from_deg": 10.0, "temp_c": np.nan, "humidity_pct": 145.0},
        # Invalid speed/dir/humidity in later event must NOT discard valid temp_c=27.0!
        {"scenario_id": "CAL01", "packet_id": "W3", "station_id": "S00", "event_step": 14, "available_step": 14, "x_m": 0.0, "y_m": 0.0, "wind_speed": -5.0, "speed_unit": "m/s", "wind_from_deg": 400.0, "temp_c": 27.0, "humidity_pct": 40.0},
        # Exact opposite bearings at S01 (90° vs 270°) -> wind_from_deg must be NaN (conflict)!
        {"scenario_id": "CAL01", "packet_id": "W4", "station_id": "S01", "event_step": 10, "available_step": 10, "x_m": 100.0, "y_m": 0.0, "wind_speed": 5.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W5", "station_id": "S01", "event_step": 10, "available_step": 10, "x_m": 100.0, "y_m": 0.0, "wind_speed": 5.0, "speed_unit": "m/s", "wind_from_deg": 270.0, "temp_c": 20.0, "humidity_pct": 50.0},
    ])
    cells = pd.DataFrame({"cell_id": ["C0", "C1", "C2"], "x_m": [0.0, 50.0, 100.0], "y_m": [0.0, 0.0, 0.0]})
    df, meta = build_weather_features(wp, cells, cutoff_step=18, idw_k=2, idw_power=2.0)

    # Edge-distance cell C0 sits directly on S00 (distance=0) -> exact S00 values (no div-by-zero!).
    c0 = df.loc[df["cell_id"] == "C0"].iloc[0]
    assert math.isclose(c0["weather_nearest_station_dist_m"], 0.0)
    assert math.isclose(c0["weather_wind_speed_ms"], 10.0, rel_tol=1e-12)  # 36 km/h == 10 m/s
    assert math.isclose(c0["weather_wind_from_deg"], 0.0, abs_tol=1e-9)
    assert math.isclose(c0["weather_wind_u_east_ms"], 0.0, abs_tol=1e-9)
    assert math.isclose(c0["weather_wind_v_north_ms"], -10.0 * math.cos(math.radians(10.0)), rel_tol=1e-9)
    # Latest valid temp came from event 14 (27.0), latest valid humidity came from event 14 (40.0).
    assert math.isclose(c0["weather_temp_c"], 27.0, rel_tol=1e-12)
    assert math.isclose(c0["weather_humidity_pct"], 40.0, rel_tol=1e-12)

    assert meta["same_event_extra_packets"] == 2
    assert meta["station_dir_conflict_events"] == 1
    assert meta["invalid_counts"]["wind_speed_negative"] == 1
    assert meta["invalid_counts"]["wind_dir_out_of_range"] == 1
    assert meta["invalid_counts"]["humidity_sentinel_minus999"] == 1
    assert meta["invalid_counts"]["humidity_out_of_range"] == 1

    # Missing station case: all weather outputs remain NaN, station count == 0 (never fabricated!).
    empty_df, _ = build_weather_features(wp.iloc[:0], cells, cutoff_step=18)
    assert (empty_df["weather_station_count"] == 0).all()
    assert empty_df["weather_wind_speed_ms"].isna().all()
    assert empty_df["weather_wind_from_deg"].isna().all()


def test_weather_downwind_east_north_signs() -> None:
    # Wind FROM 90° (East) blows West -> u_east = -speed, v_north = 0.
    # Wind FROM 180° (South) blows North -> u_east = 0, v_north = +speed.
    wp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "WE", "station_id": "SE", "event_step": 10, "available_step": 10, "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "WS", "station_id": "SS", "event_step": 10, "available_step": 10, "x_m": 1000.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "m/s", "wind_from_deg": 180.0, "temp_c": 20.0, "humidity_pct": 50.0},
    ])
    cells = pd.DataFrame({"cell_id": ["CE", "CS"], "x_m": [0.0, 1000.0], "y_m": [0.0, 0.0]})
    df, _ = build_weather_features(wp, cells, cutoff_step=10, idw_k=1)
    ce = df.loc[df["cell_id"] == "CE"].iloc[0]
    cs = df.loc[df["cell_id"] == "CS"].iloc[0]
    assert math.isclose(ce["weather_wind_u_east_ms"], -10.0, abs_tol=1e-9)
    assert math.isclose(ce["weather_wind_v_north_ms"], 0.0, abs_tol=1e-9)
    assert math.isclose(cs["weather_wind_u_east_ms"], 0.0, abs_tol=1e-9)
    assert math.isclose(cs["weather_wind_v_north_ms"], 10.0, abs_tol=1e-9)


def test_quarantined_weather_csv_is_never_used(tmp_path: Path) -> None:
    data_dir = _write_synthetic_blackout_dir(tmp_path / "cal01", side=4)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    replay = replay_cal01_observations(obs)
    ft = build_blackout_feature_table(
        replay.snapshots[0],
        config=BlackoutFeatureConfig(expected_grid_side=4),
    )
    # Poison weather.csv has wind_speed=9999 and temp_c=999; real snapshot has 5.0 m/s and 26.0 C.
    assert ft.features["weather_wind_speed_ms"].max() < 20.0
    assert ft.features["weather_temp_c"].max() < 50.0
    assert ft.provenance["quarantined_streams_used"] == []


# ---------------------------------------------------------------------------
# Terrain & spatial context tests
# ---------------------------------------------------------------------------


def test_terrain_dedupe_conflict_units_missingness_mask_and_slope_orientation() -> None:
    # Plane rising strictly Eastward: z = 0.5 * x_m => slope = atan(0.5) deg, downslope faces West (270°).
    t_east = _make_terrain_df(side=4, rock_cells={"C0015"}, elevation_fn=lambda x, y: 0.5 * x)
    # Shuffle rows & append exact duplicate to confirm order-invariance and exact dedupe.
    t_shuffled = pd.concat([t_east.sample(frac=1.0, random_state=7), t_east.iloc[[0]]], ignore_index=True)
    norm, meta = normalize_blackout_terrain(t_shuffled, expected_grid_side=4, expected_spacing_m=100.0)
    assert len(norm) == 16
    assert meta["exact_duplicate_rows"] == 1
    assert meta["non_burnable_cells_terrain_mask"] == 1
    assert int(norm.loc[norm["cell_id"] == "C0015", "burnable"].iloc[0]) == 0
    assert int(norm.loc[norm["cell_id"] == "C0015", "land_cover_rock"].iloc[0]) == 1
    # Check feet-to-metres conversion (row 0, col 1 == C0001).
    r1 = norm.loc[norm["cell_id"] == "C0001"].iloc[0]
    assert r1["elevation_is_ft"] == 1
    assert math.isclose(r1["elevation_m"], 50.0, rel_tol=1e-6)
    # Fuel density sentinel -999 -> NaN with flag; fuel moisture null preserved (not zero-filled).
    r2 = norm.loc[norm["cell_id"] == "C0002"].iloc[0]
    assert r2["fuel_density_sentinel_minus999"] == 1 and np.isnan(r2["fuel_density"])
    r3 = norm.loc[norm["cell_id"] == "C0003"].iloc[0]
    assert r3["fuel_moisture_missing"] == 1 and np.isnan(r3["fuel_moisture"])
    # Check slope/aspect on interior cell C0005 (x=100, y=100): downslope points West (270°).
    interior = norm.loc[norm["cell_id"] == "C0005"].iloc[0]
    expected_slope = math.degrees(math.atan(0.5))
    assert math.isclose(interior["terrain_slope_deg"], expected_slope, abs_tol=1e-3)
    assert math.isclose(interior["terrain_aspect_deg"], 270.0, abs_tol=1e-3)

    # Plane rising strictly Northward: z = 0.5 * y_m => downslope faces South (180°).
    t_north = _make_terrain_df(side=4, elevation_fn=lambda x, y: 0.5 * y)
    norm_n, _ = normalize_blackout_terrain(t_north, expected_grid_side=4, expected_spacing_m=100.0)
    interior_n = norm_n.loc[norm_n["cell_id"] == "C0005"].iloc[0]
    assert math.isclose(interior_n["terrain_slope_deg"], expected_slope, abs_tol=1e-3)
    assert math.isclose(interior_n["terrain_aspect_deg"], 180.0, abs_tol=1e-3)

    # Conflicting duplicate cell_id must fail loudly.
    bad = pd.concat([t_east, t_east.iloc[[0]].assign(elevation=9999.0)], ignore_index=True)
    with pytest.raises(BlackoutReplayError, match="conflicting duplicate"):
        normalize_blackout_terrain(bad, expected_grid_side=4, expected_spacing_m=100.0)


def test_spatial_observation_context_boundaries_and_determinism() -> None:
    t = _make_terrain_df(side=4)
    norm, _ = normalize_blackout_terrain(t, expected_grid_side=4)
    tp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "P1", "source_id": "GROUND_A", "cell_id": "C0005", "event_step": 16, "available_step": 17, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9},
    ])
    th, _ = build_thermal_features(tp, _make_sensor_sources_df(), norm["cell_id"].tolist(), cutoff_step=18)
    merged = norm.merge(th, on="cell_id")
    ctx8 = build_spatial_observation_context(merged, grid_side=4, connectivity=8, recent_window_steps=3)
    # Corner cell C0000 has 3 in-bounds 8-connected neighbours; C0005 is diagonal to C0000!
    c0 = ctx8.loc[ctx8["cell_id"] == "C0000"].iloc[0]
    assert c0["obs_neighbor_count"] == 3
    assert c0["obs_neighbor_thermal_recent_count"] == 1
    assert math.isclose(c0["obs_neighbor_thermal_median"], 0.9, rel_tol=1e-12)
    # With 4-connected, diagonal neighbour C0005 is NOT counted for corner C0000.
    ctx4 = build_spatial_observation_context(merged, grid_side=4, connectivity=4, recent_window_steps=3)
    c0_4 = ctx4.loc[ctx4["cell_id"] == "C0000"].iloc[0]
    assert c0_4["obs_neighbor_count"] == 2
    assert c0_4["obs_neighbor_thermal_recent_count"] == 0
    assert np.isnan(c0_4["obs_neighbor_thermal_median"])


# ---------------------------------------------------------------------------
# Isolation, model, CV, chronological stress test, and blind inference tests
# ---------------------------------------------------------------------------


def test_isolation_rejects_truth_bundle_and_excludes_future_targets(tmp_path: Path) -> None:
    data_dir = _write_synthetic_blackout_dir(tmp_path / "cal01", side=8)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=8)
    truth = load_blackout_calibration_truth(data_dir, expected_cells_per_checkpoint=64)
    replay = replay_cal01_observations(obs)

    with pytest.raises(TypeError, match="BlackoutObservationSnapshot"):
        build_blackout_feature_table(truth)  # type: ignore[arg-type]

    ft = build_blackout_feature_tables(replay.snapshots, config=BlackoutFeatureConfig(expected_grid_side=8))
    forbidden = {"burning_now", "affected_now", "new_affected_3", "new_affected_6", "state_code", "state_label"}
    assert forbidden.isdisjoint(ft.features.columns)
    assert forbidden.isdisjoint(ft.feature_columns)

    model_cols = select_default_state_feature_columns(ft)
    assert not any(c.endswith("_latest_event_step") for c in model_cols)
    assert "x_m" not in model_cols and "y_m" not in model_cols and "burnable" not in model_cols
    assert "terrain_aspect_deg" not in model_cols and "weather_wind_from_deg" not in model_cols
    assert "terrain_aspect_sin" in model_cols and "terrain_aspect_cos" in model_cols
    assert "weather_wind_u_east_ms" in model_cols and "weather_wind_v_north_ms" in model_cols

    # Attempting to pass a target column as a model feature fails loudly.
    bad_df = ft.features.copy()
    bad_df["new_affected_3"] = 0
    with pytest.raises(BlackoutStateError, match="Forbidden target"):
        MultinomialLogRegEstimator(["new_affected_3"]).fit(bad_df, np.zeros(len(bad_df), dtype=int))


def test_target_invariant_checks_and_terrain_burnable_mismatch(tmp_path: Path) -> None:
    data_dir = _write_synthetic_blackout_dir(tmp_path / "cal01", side=4)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    truth = load_blackout_calibration_truth(data_dir, expected_cells_per_checkpoint=16)
    replay = replay_cal01_observations(obs)
    ft = build_blackout_feature_tables(replay.snapshots, config=BlackoutFeatureConfig(expected_grid_side=4))

    # Valid alignment works cleanly.
    targets, summary = encode_current_state_targets(truth, ft.features)
    assert summary["terrain_burnable_matches_truth"] is True
    assert set(targets["state_code"].unique()).issubset({STATE_UNAFFECTED, STATE_AFFECTED_NOT_BURNING, STATE_BURNING})

    # burning_now=1 with affected_now=0 must fail.
    bad_t = truth.truth.copy()
    bad_t.loc[0, "burning_now"] = 1
    bad_t.loc[0, "affected_now"] = 0
    bad_bundle = BlackoutTruthBundle("CAL01", truth.cutoff_steps, bad_t, {}, "sha", evaluation_only=True)
    with pytest.raises(BlackoutStateError, match="burning_now=1 and affected_now=0"):
        encode_current_state_targets(bad_bundle, ft.features)

    # Terrain vs truth burnable mismatch must fail.
    bad_feat = ft.features.copy()
    bad_feat.loc[0, "burnable"] = 1 - int(bad_feat.loc[0, "burnable"])
    with pytest.raises(BlackoutStateError, match="Terrain-derived burnable mask disagrees"):
        encode_current_state_targets(truth, bad_feat)


def test_fold_preprocessor_uses_training_fold_only() -> None:
    X_trn = np.array([[1.0, 10.0], [3.0, np.nan], [5.0, 20.0]])
    X_val = np.array([[1000.0, np.nan], [2.0, 9999.0]])
    prep = FoldPreprocessor(input_columns=("a", "b"), add_missing_indicators=True, clip_z=100.0)
    Z_trn = prep.fit_transform(X_trn)
    assert math.isclose(prep.fill_values_[0], 3.0)
    assert math.isclose(prep.fill_values_[1], 15.0)
    # Indicator added ONLY for column b (which had NaN in training).
    assert prep.indicator_indices_.tolist() == [1]
    assert Z_trn.shape == (3, 3)
    # Training mean/std unaffected by extreme validation values.
    saved_mean = prep.mean_.copy()
    saved_std = prep.std_.copy()
    _ = prep.transform(X_val)
    np.testing.assert_array_equal(prep.mean_, saved_mean)
    np.testing.assert_array_equal(prep.std_, saved_std)


def test_logreg_gradient_accuracy_and_end_to_end_spatial_cv_and_blind_inference(tmp_path: Path) -> None:
    cal_dir = _write_synthetic_blackout_dir(tmp_path / "cal01", scenario_id="CAL01", side=8, seed=11)
    obs = load_blackout_observation_dataset(cal_dir, expected_grid_side=8)
    truth = load_blackout_calibration_truth(cal_dir, expected_cells_per_checkpoint=64)
    replay = replay_cal01_observations(obs)
    cfg_feat = BlackoutFeatureConfig(expected_grid_side=8)
    ft1 = build_blackout_feature_tables(replay.snapshots, config=cfg_feat)
    ft2 = build_blackout_feature_tables(replay.snapshots, config=cfg_feat)
    assert ft1.table_sha256 == ft2.table_sha256
    assert len(ft1.features) == 5 * 64

    # Check spatial block grouping keeps all 5 checkpoints of a block in ONE fold.
    blocks = assign_spatial_blocks(ft1.features, block_size_cells=4)
    assert len(set(blocks)) == 4
    splits = build_group_kfold_splits(blocks, n_splits=4, seed=20261222)
    for trn_i, val_i in splits:
        assert set(blocks[trn_i]).isdisjoint(set(blocks[val_i]))
        # Every cell in val_i appears across all 5 checkpoints.
        val_sub = ft1.features.iloc[val_i]
        assert (val_sub.groupby("cell_id")["cutoff_step"].nunique() == 5).all()

    # Run full spatially grouped CV twice -> deterministic hashes.
    cv_cfg = BlackoutStateCVConfig(n_splits=4, spatial_block_size_cells=4, seed=20261222)
    res1 = run_cal01_current_state_cv(ft1, truth, config=cv_cfg)
    res2 = run_cal01_current_state_cv(ft2, truth, config=cv_cfg)
    assert res1["reproducibility"]["oof_logreg_sha256"] == res2["reproducibility"]["oof_logreg_sha256"]
    assert res1["reproducibility"]["oof_prior_sha256"] == res2["reproducibility"]["oof_prior_sha256"]
    assert res1["reproducibility"]["all_folds_converged"] is True
    assert len(res1["reproducibility"]["snapshot_input_hashes"]) == 5
    assert res1["reproducibility"]["feature_config"] == cfg_feat.to_dict()

    # Validate belief frame invariants.
    oof = res1["oof_beliefs_logreg"]
    validate_belief_frame(oof, enforce_burnable_mask=True)
    # Supervised model must clearly outperform constant prior baseline on synthetic separable signal.
    lr_ll = res1["aggregate_all_cells"]["multinomial_logreg"]["multiclass_log_loss"]
    pr_ll = res1["aggregate_all_cells"]["prior_baseline"]["multiclass_log_loss"]
    assert lr_ll < pr_ll

    # Chronological stress test (train T18/T30/T42, test T54/T66).
    assert MultinomialLogRegConfig().max_iter == 1000
    chrono = run_cal01_chronological_stress_test(ft1, truth, train_cutoffs=(18, 30, 42), test_cutoffs=(54, 66))
    assert chrono["n_test_rows"] == 2 * 64
    assert chrono["logreg_converged"] is True
    assert isinstance(chrono["logreg_n_iter"], int) and chrono["logreg_n_iter"] >= 1
    assert chrono["multinomial_logreg"]["burning_now"]["brier_score"] < chrono["prior_baseline"]["burning_now"]["brier_score"]

    # Blind-style inference WITHOUT any calibration_truth.csv file!
    blind_dir = _write_synthetic_blackout_dir(
        tmp_path / "blind_like",
        scenario_id="CAL01",
        side=8,
        include_truth=False,
        seed=99,
    )
    assert not (blind_dir / "calibration_truth.csv").exists()
    blind_obs = load_blackout_observation_dataset(blind_dir, expected_grid_side=8)
    blind_replay = replay_cal01_observations(blind_obs)
    blind_ft = build_blackout_feature_table(blind_replay.snapshots[0], config=cfg_feat)

    # Fit model on training split and run inference on blind snapshot with ZERO truth loaded.
    targets, _ = encode_current_state_targets(truth, ft1.features)
    cols = select_default_state_feature_columns(ft1)
    burn_mask = ft1.features["burnable"].to_numpy(dtype=int) == 1
    model = MultinomialLogRegEstimator(cols, config=MultinomialLogRegConfig(l2_reg=1.0)).fit(
        ft1.features.loc[burn_mask], targets.loc[burn_mask, "state_code"].to_numpy(dtype=int)
    )
    beliefs = predict_current_state_beliefs(model, blind_ft, enforce_burnable_mask=True)
    validate_belief_frame(beliefs, enforce_burnable_mask=True)
    assert len(beliefs) == 64
    assert beliefs["model_version"].iloc[0] == BLACKOUT_STATE_MODEL_VERSION


def test_single_class_metrics_reported_as_undefined_not_zero() -> None:
    df = pd.DataFrame({
        "scenario_id": ["CAL01"] * 4,
        "cutoff_step": [18] * 4,
        "cell_id": [f"C{i}" for i in range(4)],
        "p_unaffected": [0.9, 0.8, 0.7, 0.6],
        "p_affected_not_burning": [0.05, 0.1, 0.2, 0.2],
        "p_burning_now": [0.05, 0.1, 0.1, 0.2],
        "p_affected_now": [0.1, 0.2, 0.3, 0.4],
        "predictive_entropy": compute_predictive_entropy(np.array([
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.6, 0.2, 0.2],
        ])),
        "burnable": [1, 1, 1, 1],
    })
    targets = pd.DataFrame({
        "scenario_id": ["CAL01"] * 4,
        "cutoff_step": [18] * 4,
        "cell_id": [f"C{i}" for i in range(4)],
        "burning_now": [0, 0, 0, 0],
        "affected_now": [0, 0, 0, 0],
        "burnable": [1, 1, 1, 1],
        "state_code": [0, 0, 0, 0],
    })
    m = evaluate_current_state_metrics(df, targets)
    assert m["burning_now"]["single_class_undefined"] is True
    assert m["burning_now"]["pr_auc_average_precision"] is None
    assert m["burning_now"]["roc_auc"] is None
    assert m["affected_now"]["pr_auc_average_precision"] is None
    assert m["affected_now"]["roc_auc"] is None


def test_64x64_grid_validation_and_empty_blackout_snapshot() -> None:
    # Verify full 64x64 lattice (4,096 cells at 100 m spacing) with total sensor blackout.
    terrain64 = _make_terrain_df(side=64, spacing_m=100.0, rock_cells={"C0000", "C4095"})
    snap = _make_simple_snapshot(
        pd.DataFrame(columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value", "thermal_unit", "quality_hint"]),
        pd.DataFrame(columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step", "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct"]),
        terrain64,
        cutoff_step=18,
    )
    ft = build_blackout_feature_table(snap, config=BlackoutFeatureConfig(expected_grid_side=64, expected_spacing_m=100.0))
    assert len(ft.features) == 4096
    assert (ft.features["thermal_source_count"] == 0).all()
    assert (ft.features["weather_station_count"] == 0).all()
    assert ft.features["weather_wind_speed_ms"].isna().all()
    assert int((ft.features["burnable"] == 0).sum()) == 2
    assert ft.provenance["terrain"]["unique_cells"] == 4096


def test_belief_validator_rejects_incoherent_and_nonburnable_violations() -> None:
    base = pd.DataFrame({
        "scenario_id": ["CAL01", "CAL01"],
        "cutoff_step": [18, 18],
        "cell_id": ["C0", "C1"],
        "p_unaffected": [0.7, 1.0],
        "p_affected_not_burning": [0.2, 0.0],
        "p_burning_now": [0.1, 0.0],
        "p_affected_now": [0.3, 0.0],
        "predictive_entropy": compute_predictive_entropy(np.array([[0.7, 0.2, 0.1], [1.0, 0.0, 0.0]])),
        "burnable": [1, 0],
        "thermal_source_count": [1, 0],
        "thermal_observation_age_steps": [2.0, np.nan],
        "thermal_conflict_score": [0.0, np.nan],
        "weather_station_count": [1, 1],
        "weather_observation_age_steps": [1.0, 1.0],
        "model_version": [BLACKOUT_STATE_MODEL_VERSION] * 2,
        "feature_schema_version": ["v1"] * 2,
        "replay_provenance_id": ["abc"] * 2,
    })
    validate_belief_frame(base, enforce_burnable_mask=True)

    bad_sum = base.copy()
    bad_sum.loc[0, "p_unaffected"] = 0.9
    with pytest.raises(BlackoutStateError, match="do not sum to 1"):
        validate_belief_frame(bad_sum)

    bad_hier = base.copy()
    bad_hier.loc[0, "p_affected_now"] = 0.05
    with pytest.raises(BlackoutStateError, match="p_affected_now does not equal|Hierarchy"):
        validate_belief_frame(bad_hier)

    bad_nb = base.copy()
    bad_nb.loc[1, ["p_unaffected", "p_burning_now", "p_affected_now"]] = [0.5, 0.5, 0.5]
    with pytest.raises(BlackoutStateError, match="Non-burnable cells"):
        validate_belief_frame(bad_nb, enforce_burnable_mask=True)


def test_logreg_missing_class_fold_embeds_cleanly_into_three_states() -> None:
    df = pd.DataFrame({"f1": [0.0, 1.0, 0.1, 0.9], "f2": [1.0, 0.0, 0.9, 0.1]})
    # Training fold contains only classes 0 and 2 (class 1 absent).
    y = np.array([0, 2, 0, 2], dtype=int)
    model = MultinomialLogRegEstimator(("f1", "f2")).fit(df, y)
    probs = model.predict_state_proba(df)
    assert probs.shape == (4, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(probs[:, 1], 0.0, atol=1e-12)
    assert probs[1, 2] > probs[0, 2]

    # Single-class training fold.
    m1 = MultinomialLogRegEstimator(("f1", "f2")).fit(df, np.zeros(4, dtype=int))
    p1 = m1.predict_state_proba(df)
    np.testing.assert_allclose(p1, np.tile([1.0, 0.0, 0.0], (4, 1)))


def test_real_cal01_exported_packets_fusion_smoke_if_present() -> None:
    """Optional offline smoke check on exported CAL01 replay CSVs (no terrain.csv needed)."""
    replay_dir = Path(r"E:\Ooty Hacks 2026\FIRELINE_BLACKOUT_CAL01_HARNESS\artifacts\fireline_integrated_raw_validation\replays\CAL01_T66")
    if not (replay_dir / "thermal_packets_asof.csv").is_file():
        pytest.skip("Exported CAL01 replay CSVs not present on this machine")
    tp = pd.read_csv(replay_dir / "thermal_packets_asof.csv")
    wp = pd.read_csv(replay_dir / "weather_packets_asof.csv")
    cells = [f"C{i:04d}" for i in range(4096)]
    coords = pd.DataFrame({
        "cell_id": cells,
        "x_m": [(i % 64) * 100.0 for i in range(4096)],
        "y_m": [(i // 64) * 100.0 for i in range(4096)],
    })
    th_df, th_meta = build_thermal_features(tp, _make_sensor_sources_df(), cells, cutoff_step=66)
    w_df, w_meta = build_weather_features(wp, coords, cutoff_step=66)
    assert len(th_df) == 4096 and len(w_df) == 4096
    assert th_meta["total_invalid_range_unclipped"] > 0
    assert th_meta["total_sentinel_minus999"] > 0
    assert w_meta["same_event_extra_packets"] > 0
    assert w_meta["station_dir_conflict_events"] > 0
    assert w_meta["quality_warnings"]["wind_speed_extreme_above_40_ms"] > 0
    assert (w_df["weather_station_count"] > 0).all()

    # Specifically verify real S18 event 60 (180-deg bearing conflict) does NOT fabricate calm wind.
    s18 = wp[(wp["station_id"] == "S18") & (wp["event_step"] == 60)].copy()
    if len(s18) == 2:
        c_s18 = pd.DataFrame({"cell_id": ["C_S18"], "x_m": [s18["x_m"].iloc[0]], "y_m": [s18["y_m"].iloc[0]]})
        s18_df, s18_meta = build_weather_features(s18, c_s18, cutoff_step=66, idw_k=1)
        assert s18_meta["station_dir_conflict_events"] == 1
        assert np.isnan(s18_df["weather_wind_from_deg"].iloc[0])
        assert np.isnan(s18_df["weather_wind_u_east_ms"].iloc[0])
        assert np.isnan(s18_df["weather_wind_v_north_ms"].iloc[0])
        assert np.isnan(s18_df["weather_wind_vector_speed_ms"].iloc[0])
        assert int(s18_df["weather_wind_vec_station_count"].iloc[0]) == 0


def test_weather_opposite_bearings_do_not_fabricate_calm_while_zero_speed_is_preserved() -> None:
    wp_opp = pd.DataFrame([
        # Station S_OPP: equal speed, exact 180-deg opposition -> dir & vec must be NaN (NOT 0,0 calm!).
        {"scenario_id": "CAL01", "packet_id": "W1", "station_id": "S_OPP", "event_step": 10, "available_step": 10, "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "m/s", "wind_from_deg": 25.0, "temp_c": 22.0, "humidity_pct": 40.0},
        {"scenario_id": "CAL01", "packet_id": "W2", "station_id": "S_OPP", "event_step": 10, "available_step": 11, "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "m/s", "wind_from_deg": 205.0, "temp_c": 24.0, "humidity_pct": 50.0},
    ])
    c_opp = pd.DataFrame({"cell_id": ["C_OPP"], "x_m": [0.0], "y_m": [0.0]})
    df_opp, meta_opp = build_weather_features(wp_opp, c_opp, cutoff_step=12, idw_k=1)

    opp = df_opp.iloc[0]
    assert math.isclose(opp["weather_wind_speed_ms"], 10.0)
    assert np.isnan(opp["weather_wind_from_deg"])
    assert np.isnan(opp["weather_wind_u_east_ms"])
    assert np.isnan(opp["weather_wind_v_north_ms"])
    assert np.isnan(opp["weather_wind_vector_speed_ms"])
    assert int(opp["weather_wind_vec_station_count"]) == 0
    assert meta_opp["station_dir_conflict_events"] == 1
    assert meta_opp["station_event_max_multiplicity"] == 2
    assert math.isclose(meta_opp["station_event_max_temp_span_c"], 2.0)
    assert math.isclose(meta_opp["station_event_max_humidity_span_pct"], 10.0)

    wp = pd.DataFrame([
        # Station S_CALM: genuinely valid calm wind (speed=0.0) -> vec MUST remain (0.0, 0.0).
        {"scenario_id": "CAL01", "packet_id": "W3", "station_id": "S_CALM", "event_step": 10, "available_step": 10, "x_m": 500.0, "y_m": 0.0, "wind_speed": 0.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 60.0},
        # Station S_EXTREME: extreme positive speed (95 m/s) flagged in quality_warnings; rejected only if max_valid set.
        {"scenario_id": "CAL01", "packet_id": "W4", "station_id": "S_EXTREME", "event_step": 10, "available_step": 10, "x_m": 1000.0, "y_m": 0.0, "wind_speed": 95.0, "speed_unit": "m/s", "wind_from_deg": 180.0, "temp_c": 25.0, "humidity_pct": 30.0},
    ])
    cells = pd.DataFrame({"cell_id": ["C_CALM", "C_EXT"], "x_m": [500.0, 1000.0], "y_m": [0.0, 0.0]})
    df, meta = build_weather_features(wp, cells, cutoff_step=12, idw_k=1)
    assert meta["quality_warnings"]["wind_speed_extreme_above_40_ms"] == 1

    calm = df.loc[df["cell_id"] == "C_CALM"].iloc[0]
    assert math.isclose(calm["weather_wind_speed_ms"], 0.0)
    assert math.isclose(calm["weather_wind_u_east_ms"], 0.0, abs_tol=1e-12)
    assert math.isclose(calm["weather_wind_v_north_ms"], 0.0, abs_tol=1e-12)
    assert math.isclose(calm["weather_wind_vector_speed_ms"], 0.0, abs_tol=1e-12)
    assert int(calm["weather_wind_vec_station_count"]) == 1

    ext_default = df.loc[df["cell_id"] == "C_EXT"].iloc[0]
    assert math.isclose(ext_default["weather_wind_speed_ms"], 95.0)
    df_cap, meta_cap = build_weather_features(
        wp.loc[wp["station_id"] == "S_EXTREME"],
        cells.loc[cells["cell_id"] == "C_EXT"],
        cutoff_step=12,
        idw_k=1,
        max_valid_wind_speed_ms=40.0,
    )
    assert np.isnan(df_cap["weather_wind_speed_ms"].iloc[0])
    assert meta_cap["invalid_counts"]["wind_speed_above_max_valid"] == 1


def test_thermal_inf_accounting_sensor_source_conflicts_and_scenario_isolation() -> None:
    tp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "P_INF", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 10, "available_step": 10, "thermal_value": np.inf, "thermal_unit": "fraction", "quality_hint": 1.5},
    ])
    df, meta = build_thermal_features(tp, _make_sensor_sources_df(), ["C0000"], cutoff_step=12)
    r = df.iloc[0]
    assert int(r["thermal_ground_a_packet_count"]) == 1
    assert int(r["thermal_ground_a_null_count"]) == 1
    assert meta["total_null_or_non_numeric"] == 1
    assert meta["total_invalid_quality_hint"] == 1

    # Conflicting duplicate sensor_sources rows must fail loudly.
    ss_bad = pd.DataFrame([
        {"source_id": "GROUND_A", "sensor_type": "ground", "thermal_units": "fraction", "description": "a"},
        {"source_id": "GROUND_A", "sensor_type": "satellite", "thermal_units": "pct", "description": "b"},
    ])
    with pytest.raises(BlackoutReplayError, match="conflicting duplicate source_id"):
        build_thermal_features(tp.iloc[:0], ss_bad, ["C0000"], cutoff_step=12)

    # Cross-scenario packet inside a CAL01 snapshot must fail loudly.
    t4 = _make_terrain_df(side=4)
    tp_cross = pd.DataFrame([
        {"scenario_id": "BLIND01", "packet_id": "LEAK", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 10, "available_step": 10, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 1.0},
    ])
    wp_empty = pd.DataFrame(columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step", "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct"])
    snap = _make_simple_snapshot(tp_cross, wp_empty, t4, scenario_id="CAL01", cutoff_step=18)
    with pytest.raises(BlackoutReplayError, match="scenario isolation"):
        build_blackout_feature_table(snap, config=BlackoutFeatureConfig(expected_grid_side=4))


def test_terrain_null_elevation_unit_and_spatial_context_validation() -> None:
    t = _make_terrain_df(side=4)
    t.loc[0, "elevation_unit"] = np.nan
    norm, meta = normalize_blackout_terrain(t, expected_grid_side=4)
    r0 = norm.loc[norm["cell_id"] == "C0000"].iloc[0]
    assert np.isnan(r0["elevation_m"])
    assert int(r0["elevation_missing"]) == 1
    assert meta["elevation_unknown_unit_cells"] == 1

    # Duplicate or out-of-bounds (array_row, array_col) must fail loudly.
    tp = pd.DataFrame(columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value", "thermal_unit", "quality_hint"])
    th, _ = build_thermal_features(tp, _make_sensor_sources_df(), norm["cell_id"].tolist(), cutoff_step=18)
    merged = norm.merge(th, on="cell_id")
    bad_dup = merged.copy()
    bad_dup.loc[1, ["array_row", "array_col"]] = bad_dup.loc[0, ["array_row", "array_col"]]
    with pytest.raises(BlackoutReplayError, match="duplicate"):
        build_spatial_observation_context(bad_dup, grid_side=4)
    bad_oob = merged.copy()
    bad_oob.loc[0, "array_row"] = 99
    with pytest.raises(BlackoutReplayError, match="out of bounds"):
        build_spatial_observation_context(bad_oob, grid_side=4)


def test_logreg_production_objective_finite_difference_gradient() -> None:
    rng = np.random.default_rng(2026)
    n, d, k = 35, 6, 3
    Z = rng.normal(size=(n, d))
    y = rng.integers(0, k, size=n)
    Y = np.eye(k)[y]
    reg_coeff = 2.3 / float(n)
    theta = rng.normal(scale=0.35, size=d * k + k)
    _, analytic_grad = MultinomialLogRegEstimator._softmax_nll_and_grad(theta, Z, Y, reg_coeff)
    eps = 1e-6
    fd_grad = np.zeros_like(analytic_grad)
    for i in range(len(theta)):
        tp = theta.copy()
        tm = theta.copy()
        tp[i] += eps
        tm[i] -= eps
        fp, _ = MultinomialLogRegEstimator._softmax_nll_and_grad(tp, Z, Y, reg_coeff)
        fm, _ = MultinomialLogRegEstimator._softmax_nll_and_grad(tm, Z, Y, reg_coeff)
        fd_grad[i] = (fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(analytic_grad, fd_grad, rtol=1e-6, atol=1e-8)


def test_all_positive_single_class_metrics_and_nonbinary_burnable_rejected() -> None:
    df = pd.DataFrame({
        "scenario_id": ["CAL01"] * 4,
        "cutoff_step": [18] * 4,
        "cell_id": [f"C{i}" for i in range(4)],
        "p_unaffected": [0.1, 0.2, 0.3, 0.4],
        "p_affected_not_burning": [0.0, 0.0, 0.0, 0.0],
        "p_burning_now": [0.9, 0.8, 0.7, 0.6],
        "p_affected_now": [0.9, 0.8, 0.7, 0.6],
        "predictive_entropy": compute_predictive_entropy(np.array([
            [0.1, 0.0, 0.9], [0.2, 0.0, 0.8], [0.3, 0.0, 0.7], [0.4, 0.0, 0.6]
        ])),
        "burnable": [1, 1, 1, 1],
        "thermal_source_count": [1, 1, 1, 1],
        "thermal_observation_age_steps": [1.0, 1.0, 1.0, 1.0],
        "thermal_conflict_score": [0.0, 0.0, 0.0, 0.0],
        "weather_station_count": [1, 1, 1, 1],
        "weather_observation_age_steps": [1.0, 1.0, 1.0, 1.0],
        "model_version": [BLACKOUT_STATE_MODEL_VERSION] * 4,
        "feature_schema_version": ["v1"] * 4,
        "replay_provenance_id": ["abc"] * 4,
    })
    targets_all_pos = pd.DataFrame({
        "scenario_id": ["CAL01"] * 4,
        "cutoff_step": [18] * 4,
        "cell_id": [f"C{i}" for i in range(4)],
        "burning_now": [1, 1, 1, 1],
        "affected_now": [1, 1, 1, 1],
        "burnable": [1, 1, 1, 1],
        "state_code": [STATE_BURNING] * 4,
    })
    m = evaluate_current_state_metrics(df, targets_all_pos, n_bins=5)
    assert m["burning_now"]["single_class_undefined"] is True
    assert m["burning_now"]["pr_auc_average_precision"] is None
    assert m["burning_now"]["roc_auc"] is None
    assert m["burning_now"]["ece_10_bins"] is None
    assert m["burning_now"]["ece"] is not None

    bad_burn = df.copy()
    bad_burn["burnable"] = bad_burn["burnable"].astype(float)
    bad_burn.loc[0, "burnable"] = 0.5
    with pytest.raises(BlackoutStateError, match="strictly binary"):
        validate_belief_frame(bad_burn)
    bad_burn2 = df.copy()
    bad_burn2.loc[0, "burnable"] = 2
    with pytest.raises(BlackoutStateError, match="strictly binary"):
        validate_belief_frame(bad_burn2)
    bad_burn_nan = df.copy()
    bad_burn_nan["burnable"] = bad_burn_nan["burnable"].astype(float)
    bad_burn_nan.loc[0, "burnable"] = np.nan
    with pytest.raises(BlackoutStateError, match="null, non-numeric, or non-finite"):
        validate_belief_frame(bad_burn_nan)


def test_packet_quality_accounting_is_mutually_exclusive() -> None:
    tp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "T1", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 10, "available_step": 10, "thermal_value": np.nan, "thermal_unit": "unknown", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "T2", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 11, "available_step": 11, "thermal_value": -999.0, "thermal_unit": "unknown", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "T3", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 12, "available_step": 12, "thermal_value": 0.5, "thermal_unit": "unknown", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "T4", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 13, "available_step": 13, "thermal_value": 1.5, "thermal_unit": "fraction", "quality_hint": 0.5},
        {"scenario_id": "CAL01", "packet_id": "T5", "source_id": "GROUND_A", "cell_id": "C0000", "event_step": 14, "available_step": 14, "thermal_value": 0.4, "thermal_unit": "fraction", "quality_hint": 0.5},
    ])
    t_df, t_meta = build_thermal_features(tp, _make_sensor_sources_df(), ["C0000"], cutoff_step=18)
    assert t_meta["total_null_or_non_numeric"] == 1
    assert t_meta["total_sentinel_minus999"] == 1
    assert t_meta["total_unknown_unit"] == 1
    assert t_meta["total_invalid_range_unclipped"] == 1
    assert t_meta["total_valid_measurements"] == 1
    assert (
        t_meta["total_null_or_non_numeric"]
        + t_meta["total_sentinel_minus999"]
        + t_meta["total_unknown_unit"]
        + t_meta["total_invalid_range_unclipped"]
        + t_meta["total_valid_measurements"]
        == t_meta["total_packets"]
    )
    r = t_df.iloc[0]
    assert int(r["thermal_ground_a_packet_count"]) == (
        int(r["thermal_ground_a_valid_count"])
        + int(r["thermal_ground_a_null_count"])
        + int(r["thermal_ground_a_sentinel_count"])
        + int(r["thermal_ground_a_invalid_range_count"])
        + int(r["thermal_ground_a_unknown_unit_count"])
    )

    wp = pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "W1", "station_id": "S00", "event_step": 10, "available_step": 10, "x_m": 0.0, "y_m": 0.0, "wind_speed": np.nan, "speed_unit": "mph", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W2", "station_id": "S00", "event_step": 11, "available_step": 11, "x_m": 0.0, "y_m": 0.0, "wind_speed": -999.0, "speed_unit": "mph", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W3", "station_id": "S00", "event_step": 12, "available_step": 12, "x_m": 0.0, "y_m": 0.0, "wind_speed": -5.0, "speed_unit": "mph", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W4", "station_id": "S00", "event_step": 13, "available_step": 13, "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "mph", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W5", "station_id": "S00", "event_step": 14, "available_step": 14, "x_m": 0.0, "y_m": 0.0, "wind_speed": -2.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W6", "station_id": "S00", "event_step": 15, "available_step": 15, "x_m": 0.0, "y_m": 0.0, "wind_speed": 50.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
        {"scenario_id": "CAL01", "packet_id": "W7", "station_id": "S00", "event_step": 16, "available_step": 16, "x_m": 0.0, "y_m": 0.0, "wind_speed": 8.0, "speed_unit": "m/s", "wind_from_deg": 90.0, "temp_c": 20.0, "humidity_pct": 50.0},
    ])
    cells = pd.DataFrame({"cell_id": ["C0"], "x_m": [0.0], "y_m": [0.0]})
    w_df, w_meta = build_weather_features(wp, cells, cutoff_step=18, idw_k=1, max_valid_wind_speed_ms=40.0)
    ic = w_meta["invalid_counts"]
    assert ic["wind_speed_null_or_non_numeric"] == 1
    assert ic["wind_speed_sentinel_minus999"] == 1
    assert ic["wind_speed_unknown_unit"] == 2
    assert ic["wind_speed_negative"] == 1
    assert ic["wind_speed_above_max_valid"] == 1
    assert math.isclose(w_df["weather_wind_speed_ms"].iloc[0], 8.0)


def test_stationary_feature_selector_temperature_scaling_and_readiness_gate():
    from fireline.prediction.blackout_state import (
        TemperatureScalingCalibrator,
        assess_current_state_readiness,
        select_stationary_state_feature_columns,
    )

    terrain_df = _make_terrain_df(side=4)
    snap = _make_simple_snapshot(
        pd.DataFrame(columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value", "thermal_unit", "quality_hint"]),
        pd.DataFrame(columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step", "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct"]),
        terrain_df,
    )
    ft = build_blackout_feature_table(snap, config=BlackoutFeatureConfig(expected_grid_side=4))

    default_cols = select_default_state_feature_columns(ft)
    stationary_cols = select_stationary_state_feature_columns(ft)
    assert any(c.startswith("weather_") for c in default_cols)
    assert not any(c.startswith("weather_") for c in stationary_cols)
    assert any(c.startswith("thermal_") for c in stationary_cols)
    assert any(c.startswith("obs_neighbor_") for c in stationary_cols)

    # Temperature scaling preserves simplex sum and lowers NLL on overconfident probs.
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=300)
    raw = np.full((300, 3), 0.02, dtype=np.float64)
    raw[np.arange(300), y] = 0.96
    # Flip 40% to make raw predictions severely overconfident.
    flip = rng.random(300) < 0.4
    y_noisy = np.where(flip, (y + 1) % 3, y)
    cal = TemperatureScalingCalibrator().fit(raw, y_noisy)
    assert cal.temperature_ > 1.0
    p_cal = cal.transform(raw)
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-12)
    nll_raw = float(-np.mean(np.log(np.clip(raw[np.arange(300), y_noisy], 1e-15, 1.0))))
    nll_cal = float(-np.mean(np.log(np.clip(p_cal[np.arange(300), y_noisy], 1e-15, 1.0))))
    assert nll_cal < nll_raw

    # Readiness gate returns PRIOR_ONLY when chrono log-loss is worse than prior.
    bad_chrono = {
        "logreg_converged": True,
        "prior_baseline": {"multiclass_log_loss": 1.46, "multiclass_brier_score": 0.93, "burning_now": {"pr_auc_average_precision": 0.10}, "affected_now": {"pr_auc_average_precision": 0.64}},
        "multinomial_logreg": {"multiclass_log_loss": 2.72, "multiclass_brier_score": 0.81, "burning_now": {"pr_auc_average_precision": 0.11}, "affected_now": {"pr_auc_average_precision": 0.85}},
    }
    good_cv = {
        "reproducibility": {"all_folds_converged": True},
        "aggregate_all_cells": {
            "prior_baseline": {"multiclass_log_loss": 0.80, "multiclass_brier_score": 0.48},
            "multinomial_logreg": {"multiclass_log_loss": 0.55, "multiclass_brier_score": 0.30},
        },
    }
    assert assess_current_state_readiness(good_cv, bad_chrono)["readiness_status"] == "PRIOR_ONLY"

    # LOW_CONFIDENCE when overall chrono beats prior but burning_now PR-AUC margin is weak.
    weak_burn_chrono = {
        "logreg_converged": True,
        "prior_baseline": {"multiclass_log_loss": 1.46, "multiclass_brier_score": 0.93, "burning_now": {"pr_auc_average_precision": 0.103}, "affected_now": {"pr_auc_average_precision": 0.640}},
        "multinomial_logreg": {"multiclass_log_loss": 1.03, "multiclass_brier_score": 0.53, "burning_now": {"pr_auc_average_precision": 0.096}, "affected_now": {"pr_auc_average_precision": 0.898}},
    }
    assert assess_current_state_readiness(good_cv, weak_burn_chrono)["readiness_status"] == "LOW_CONFIDENCE"

    # VALIDATED_FOR_CURRENT_STATE when all criteria pass.
    strong_chrono = {
        "logreg_converged": True,
        "prior_baseline": {"multiclass_log_loss": 1.46, "multiclass_brier_score": 0.93, "burning_now": {"pr_auc_average_precision": 0.10}, "affected_now": {"pr_auc_average_precision": 0.64}},
        "multinomial_logreg": {"multiclass_log_loss": 0.90, "multiclass_brier_score": 0.45, "burning_now": {"pr_auc_average_precision": 0.25}, "affected_now": {"pr_auc_average_precision": 0.90}},
    }
    assert assess_current_state_readiness(good_cv, strong_chrono)["readiness_status"] == "VALIDATED_FOR_CURRENT_STATE"

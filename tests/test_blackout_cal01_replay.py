"""Offline regression tests for THE BLACKOUT CAL01 causal observation replay.

All tests run on small synthetic fixtures inside `tmp_path` without requiring
the external raw challenge dataset or network access.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.contracts import DatasetValidationError
from fireline.data import (
    CAL01_EXPECTED_CUTOFF_STEPS,
    CAL01_SCENARIO_ID,
    BlackoutObservationDataset,
    BlackoutObservationSnapshot,
    BlackoutReplayError,
    BlackoutTruthBundle,
    evaluate_cal01_predictions,
    load_blackout_calibration_truth,
    load_blackout_observation_dataset,
    replay_cal01_observations,
    replay_scenario_observations,
    run_cal01_replay_audit,
    score_probabilities,
    select_asof_packets,
    validate_packet_identity,
    validate_terrain,
    validate_time_order,
    validate_truth,
)
from fireline.data.blackout_replay import (
    HISTORICAL_TRANSITIONS_EXCLUSION_REASON,
    TRUTH_LABEL_COLUMNS,
    WEATHER_CSV_EXCLUSION_REASON,
    main,
    sha256_frame,
)


def _make_terrain_df(side: int = 64, spacing_m: float = 100.0) -> pd.DataFrame:
    rows = []
    idx = 0
    for iy in range(side):
        for ix in range(side):
            land = "rock" if (iy == 0 and ix < 2) else ("forest" if (ix + iy) % 2 == 0 else "grass")
            fuel_density = -999.0 if idx == 5 else 1.5
            fuel_moisture = np.nan if idx == 6 else 12.0
            elev_unit = "ft" if idx == 7 else "m"
            rows.append({
                "cell_id": f"C{idx:04d}",
                "x_m": ix * spacing_m,
                "y_m": iy * spacing_m,
                "elevation": 2200.0 if elev_unit == "m" else 7217.8,
                "elevation_unit": elev_unit,
                "fuel_density": fuel_density,
                "fuel_moisture": fuel_moisture,
                "land_cover": land,
            })
            idx += 1
    df = pd.DataFrame(rows)
    # Include one exact duplicate raw row to verify deduplication reporting.
    return pd.concat([df, df.iloc[[0]]], ignore_index=True)


def _write_synthetic_release(
    root: Path,
    *,
    grid_side: int = 4,
    include_truth: bool = True,
    steps: tuple[int, ...] = CAL01_EXPECTED_CUTOFF_STEPS,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    n_cells = grid_side * grid_side

    checkpoints_rows = []
    for scenario in (CAL01_SCENARIO_ID, "BLIND01"):
        for step in steps:
            checkpoints_rows.append({
                "scenario_id": scenario,
                "cutoff_step": step,
                "cutoff_minute": step * 10,
                "forecast_horizon_steps_1": 3,
                "forecast_horizon_steps_2": 6,
            })
    pd.DataFrame(checkpoints_rows).to_csv(root / "checkpoints.csv", index=False)

    pd.DataFrame([
        {
            "scenario_id": CAL01_SCENARIO_ID,
            "split": "calibration",
            "initial_step": 0,
            "last_truth_step": 72,
            "initial_ignition_cell": "C0003",
        },
        {
            "scenario_id": "BLIND01",
            "split": "blind",
            "initial_step": 0,
            "last_truth_step": 72,
            "initial_ignition_cell": "C0004",
        },
    ]).to_csv(root / "scenario_catalog.csv", index=False)

    pd.DataFrame([
        {"source_id": "DRONE_A", "sensor_type": "drone", "thermal_units": "pct", "description": "Drone IR"},
        {"source_id": "SAT_B", "sensor_type": "sat", "thermal_units": "fraction", "description": "Satellite"},
    ]).to_csv(root / "sensor_sources.csv", index=False)

    pd.DataFrame([
        {"unit_id": "U1", "start_cell": "C0002", "speed_m_per_min": 50.0, "capacity_cells": 3, "cooldown_min": 10},
    ]).to_csv(root / "resources.csv", index=False)

    _make_terrain_df(side=grid_side, spacing_m=100.0).to_csv(root / "terrain.csv", index=False)

    thermal_rows = [
        # Eligible at step 18
        {"scenario_id": "CAL01", "packet_id": "T01", "source_id": "DRONE_A", "cell_id": "C0003",
         "event_step": 5, "available_step": 10, "thermal_value": 12.5, "thermal_unit": "pct", "quality_hint": 0.9},
        # Exact duplicate of T01
        {"scenario_id": "CAL01", "packet_id": "T01", "source_id": "DRONE_A", "cell_id": "C0003",
         "event_step": 5, "available_step": 10, "thermal_value": 12.5, "thermal_unit": "pct", "quality_hint": 0.9},
        # Missing value (must be preserved as NaN)
        {"scenario_id": "CAL01", "packet_id": "T02", "source_id": "SAT_B", "cell_id": "C0004",
         "event_step": 8, "available_step": 12, "thermal_value": np.nan, "thermal_unit": "fraction", "quality_hint": 0.5},
        # -999 sentinel (must be preserved)
        {"scenario_id": "CAL01", "packet_id": "T03", "source_id": "SAT_B", "cell_id": "C0005",
         "event_step": 12, "available_step": 15, "thermal_value": -999.0, "thermal_unit": "fraction", "quality_hint": 1.0},
        # Out-of-range pct (>100, must NOT be clipped)
        {"scenario_id": "CAL01", "packet_id": "T04", "source_id": "DRONE_A", "cell_id": "C0006",
         "event_step": 18, "available_step": 18, "thermal_value": 135.0, "thermal_unit": "pct", "quality_hint": 0.8},
        # Out-of-range fraction (>1, must NOT be clipped) + unknown source_id
        {"scenario_id": "CAL01", "packet_id": "T05", "source_id": "UNKNOWN_X", "cell_id": "C0007",
         "event_step": 20, "available_step": 22, "thermal_value": 1.8, "thermal_unit": "fraction", "quality_hint": 0.4},
        # Late measurement: occurred <= 18, arrives at 25 (must NOT appear at 18, appears at 30+)
        {"scenario_id": "CAL01", "packet_id": "T06", "source_id": "DRONE_A", "cell_id": "C0008",
         "event_step": 17, "available_step": 25, "thermal_value": 45.0, "thermal_unit": "pct", "quality_hint": 0.7},
        # Checkpoint progression packets
        {"scenario_id": "CAL01", "packet_id": "T07", "source_id": "DRONE_A", "cell_id": "C0009",
         "event_step": 35, "available_step": 42, "thermal_value": 0.4, "thermal_unit": "fraction", "quality_hint": 0.6},
        {"scenario_id": "CAL01", "packet_id": "T08", "source_id": "SAT_B", "cell_id": "C0010",
         "event_step": 50, "available_step": 54, "thermal_value": 0.6, "thermal_unit": "fraction", "quality_hint": 0.8},
        {"scenario_id": "CAL01", "packet_id": "T09", "source_id": "SAT_B", "cell_id": "C0011",
         "event_step": 60, "available_step": 66, "thermal_value": 0.7, "thermal_unit": "fraction", "quality_hint": 0.9},
        # Post-truth-end arrival (must NOT appear at any checkpoint <= 66)
        {"scenario_id": "CAL01", "packet_id": "T10", "source_id": "SAT_B", "cell_id": "C0012",
         "event_step": 65, "available_step": 75, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9},
        # Blind scenario packet (must NEVER enter CAL01 replay)
        {"scenario_id": "BLIND01", "packet_id": "B01", "source_id": "DRONE_A", "cell_id": "C0004",
         "event_step": 1, "available_step": 1, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.9},
    ]
    pd.DataFrame(thermal_rows).to_csv(root / "thermal_packets.csv", index=False)

    weather_rows = [
        {"scenario_id": "CAL01", "packet_id": "W01", "station_id": "S00", "event_step": 0, "available_step": 0,
         "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "km/h", "wind_from_deg": 90.0, "temp_c": 22.0, "humidity_pct": 40.0},
        # Exact duplicate
        {"scenario_id": "CAL01", "packet_id": "W01", "station_id": "S00", "event_step": 0, "available_step": 0,
         "x_m": 0.0, "y_m": 0.0, "wind_speed": 10.0, "speed_unit": "km/h", "wind_from_deg": 90.0, "temp_c": 22.0, "humidity_pct": 40.0},
        # Sentinel -999 + null temp
        {"scenario_id": "CAL01", "packet_id": "W02", "station_id": "S01", "event_step": 6, "available_step": 10,
         "x_m": 100.0, "y_m": 0.0, "wind_speed": 5.0, "speed_unit": "m/s", "wind_from_deg": 120.0, "temp_c": np.nan, "humidity_pct": -999.0},
        # Invalid wind/direction/humidity (non-sentinel; must NOT be clipped)
        {"scenario_id": "CAL01", "packet_id": "W03", "station_id": "S02", "event_step": 10, "available_step": 18,
         "x_m": 200.0, "y_m": 0.0, "wind_speed": -3.0, "speed_unit": "m/s", "wind_from_deg": 370.0, "temp_c": 25.0, "humidity_pct": 115.0},
        # Late arrival
        {"scenario_id": "CAL01", "packet_id": "W04", "station_id": "S03", "event_step": 15, "available_step": 28,
         "x_m": 300.0, "y_m": 0.0, "wind_speed": 7.0, "speed_unit": "m/s", "wind_from_deg": 180.0, "temp_c": 21.0, "humidity_pct": 50.0},
        # Blind scenario weather packet
        {"scenario_id": "BLIND01", "packet_id": "BW01", "station_id": "S00", "event_step": 0, "available_step": 0,
         "x_m": 0.0, "y_m": 0.0, "wind_speed": 4.0, "speed_unit": "m/s", "wind_from_deg": 45.0, "temp_c": 20.0, "humidity_pct": 55.0},
    ]
    pd.DataFrame(weather_rows).to_csv(root / "weather_packets.csv", index=False)

    # Quarantined legacy weather.csv (no scenario_id/event_step/available_step)
    pd.DataFrame([
        {"station_id": "S00", "hour": 0, "x_m": 0.0, "y_m": 0.0, "wind_speed": 99.0, "speed_unit": "m/s",
         "wind_from_deg": 0.0, "temp_c": 30.0, "humidity_pct": 10.0},
    ]).to_csv(root / "weather.csv", index=False)

    # Quarantined model-development dataset
    pd.DataFrame([
        {"scenario_id": "HIST01", "fuel_density": 1.2, "moisture": 10.0, "slope_deg": 5.0,
         "wind_toward_target_ms": 3.0, "distance_m": 100.0, "ignited_next_step": 1},
        {"scenario_id": "HIST02", "fuel_density": 0.8, "moisture": 20.0, "slope_deg": 0.0,
         "wind_toward_target_ms": 0.5, "distance_m": 141.4, "ignited_next_step": 0},
    ]).to_csv(root / "historical_transitions.csv", index=False)

    if include_truth:
        truth_rows = []
        for step in steps:
            for idx in range(n_cells):
                burnable = 0 if idx < 2 else 1
                burning_now = 1 if (burnable and idx == 3) else 0
                affected_now = 1 if (burnable and idx in (3, 4)) else 0
                new3 = 1 if (burnable and idx == 5) else 0
                new6 = 1 if (burnable and idx in (5, 6)) else 0
                truth_rows.append({
                    "scenario_id": CAL01_SCENARIO_ID,
                    "cutoff_step": step,
                    "cell_id": f"C{idx:04d}",
                    "burning_now": burning_now,
                    "affected_now": affected_now,
                    "new_affected_3": new3,
                    "new_affected_6": new6,
                    "burnable": burnable,
                })
        pd.DataFrame(truth_rows).to_csv(root / "calibration_truth.csv", index=False)
    return root


def _packet_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"scenario_id": "CAL01", "packet_id": "p1", "event_step": 4, "available_step": 5, "value": 1},
        {"scenario_id": "CAL01", "packet_id": "p2", "event_step": 4, "available_step": 8, "value": 2},
        {"scenario_id": "CAL01", "packet_id": "p3", "event_step": 6, "available_step": 6, "value": 3},
        {"scenario_id": "BLIND01", "packet_id": "p4", "event_step": 4, "available_step": 4, "value": 4},
    ])


# ---------------------------------------------------------------------------
# Causal filtering, temporal order, and packet identity
# ---------------------------------------------------------------------------


def test_asof_includes_only_packets_available_by_cutoff():
    selected = select_asof_packets(_packet_frame(), "CAL01", 6)
    assert selected["packet_id"].tolist() == ["p1", "p3"]
    assert (selected["available_step"] <= 6).all()


def test_late_old_measurement_excluded_until_arrival():
    frame = _packet_frame()
    assert "p2" not in set(select_asof_packets(frame, "CAL01", 6)["packet_id"])
    assert "p2" in set(select_asof_packets(frame, "CAL01", 8)["packet_id"])


def test_other_scenario_packets_never_enter_replay():
    selected = select_asof_packets(_packet_frame(), "CAL01", 8)
    assert set(selected["scenario_id"]) == {"CAL01"}


def test_event_after_available_rejected_in_select_and_time_order():
    frame = _packet_frame()
    frame.loc[0, "event_step"] = 10
    with pytest.raises(BlackoutReplayError, match="event_step > available_step"):
        select_asof_packets(frame, "CAL01", 10)
    with pytest.raises(BlackoutReplayError, match="available before event"):
        validate_time_order(frame, "thermal_packets.csv")


def test_negative_and_non_integer_steps_rejected():
    frame = _packet_frame()
    frame.loc[0, "event_step"] = -1
    with pytest.raises(BlackoutReplayError, match="negative"):
        validate_time_order(frame, "thermal_packets.csv")

    frame2 = _packet_frame()
    frame2["available_step"] = frame2["available_step"].astype(float)
    frame2.loc[0, "available_step"] = 5.5
    with pytest.raises(BlackoutReplayError, match="non-integer"):
        validate_time_order(frame2, "thermal_packets.csv")


def test_exact_duplicate_counted_and_conflicting_packet_id_rejected():
    frame = _packet_frame().iloc[[0, 0, 1]].copy()
    result = validate_packet_identity(frame, "thermal_packets.csv")
    assert result["exact_duplicate_rows"] == 1
    assert result["unique_packet_ids"] == 2

    conflict = pd.concat([frame.iloc[[0]], frame.iloc[[0]].assign(value=999)], ignore_index=True)
    with pytest.raises(BlackoutReplayError, match="conflicting records"):
        validate_packet_identity(conflict, "thermal_packets.csv")
    # Public select_asof_packets must also fail closed on conflicts directly.
    with pytest.raises(BlackoutReplayError, match="conflicting records"):
        select_asof_packets(conflict, "CAL01", 10)


def test_blank_or_null_packet_identity_rejected():
    frame = _packet_frame()
    frame.loc[0, "packet_id"] = "   "
    with pytest.raises(BlackoutReplayError, match="blank packet_id"):
        validate_packet_identity(frame, "thermal_packets.csv")

    frame2 = _packet_frame()
    frame2.loc[0, "scenario_id"] = np.nan
    with pytest.raises(BlackoutReplayError, match="null scenario_id"):
        validate_packet_identity(frame2, "thermal_packets.csv")


def test_blackout_replay_error_is_dataset_validation_error():
    assert issubclass(BlackoutReplayError, DatasetValidationError)


# ---------------------------------------------------------------------------
# Full five-checkpoint CAL01 replay, truth isolation, and data quality
# ---------------------------------------------------------------------------


def test_observation_loader_and_replay_never_require_calibration_truth(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=False)
    assert not (data_dir / "calibration_truth.csv").exists()

    ds = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    assert isinstance(ds, BlackoutObservationDataset)
    result = replay_cal01_observations(ds)

    assert tuple(s.cutoff_step for s in result.snapshots) == CAL01_EXPECTED_CUTOFF_STEPS
    assert result.metadata.hard_checks_passed is True
    assert result.metadata.thermal_packet_identity["exact_duplicate_rows"] == 1
    assert result.metadata.weather_packet_identity["exact_duplicate_rows"] == 1
    assert result.metadata.terrain["exact_duplicate_rows"] == 1
    assert result.metadata.terrain["elevation_ft_rows"] == 1
    assert result.metadata.terrain["fuel_density_sentinel_minus999"] == 1
    assert result.metadata.terrain["fuel_moisture_null"] == 1
    assert result.metadata.thermal_time["packets_arriving_after_truth_end_72"] == 1

    # Verify strict causal inclusion at step 18 vs step 30 vs step 66.
    s18, s30, s42, s54, s66 = result.snapshots
    assert isinstance(s18, BlackoutObservationSnapshot)
    assert set(s18.thermal_packets["packet_id"]) == {"T01", "T02", "T03", "T04"}
    assert s18.thermal_late_measurements_not_yet_available == 1
    assert s18.weather_late_measurements_not_yet_available == 1
    assert "T06" not in set(s18.thermal_packets["packet_id"])
    assert "T06" in set(s30.thermal_packets["packet_id"])
    assert "W04" not in set(s18.weather_packets["packet_id"])
    assert "W04" in set(s30.weather_packets["packet_id"])
    assert "T07" in set(s42.thermal_packets["packet_id"])
    assert "T08" in set(s54.thermal_packets["packet_id"])
    assert "T09" in set(s66.thermal_packets["packet_id"])
    for snap in result.snapshots:
        assert set(snap.thermal_packets["scenario_id"]) == {"CAL01"}
        assert set(snap.weather_packets["scenario_id"]) == {"CAL01"}
        assert "T10" not in set(snap.thermal_packets["packet_id"])
        assert "B01" not in set(snap.thermal_packets["packet_id"])
        assert "BW01" not in set(snap.weather_packets["packet_id"])
        assert (snap.thermal_packets["event_step"] <= snap.thermal_packets["available_step"]).all()
        assert (snap.thermal_packets["available_step"] <= snap.cutoff_step).all()
        assert (snap.weather_packets["event_step"] <= snap.weather_packets["available_step"]).all()
        assert (snap.weather_packets["available_step"] <= snap.cutoff_step).all()


def test_truth_isolation_and_quarantined_streams(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=True)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    replay = replay_cal01_observations(obs)

    # No truth column or attribute on observation dataset, snapshots, or metadata.
    assert "calibration_truth.csv" not in obs.input_sha256
    assert "calibration_truth.csv" not in replay.metadata.input_sha256
    assert not hasattr(obs, "truth")
    assert not hasattr(replay, "truth")
    for snap in replay.snapshots:
        assert not hasattr(snap, "truth")
        assert TRUTH_LABEL_COLUMNS.isdisjoint(snap.thermal_packets.columns)
        assert TRUTH_LABEL_COLUMNS.isdisjoint(snap.weather_packets.columns)
        assert TRUTH_LABEL_COLUMNS.isdisjoint(snap.terrain.columns)
        # Quarantined weather.csv (wind_speed=99.0) must never appear in weather_packets.
        assert 99.0 not in snap.weather_packets["wind_speed"].tolist()
        assert "HIST01" not in snap.thermal_packets["scenario_id"].tolist()

    assert obs.excluded_streams.excluded_from_causal_replay is True
    assert obs.excluded_streams.legacy_weather_reason == WEATHER_CSV_EXCLUSION_REASON
    assert obs.excluded_streams.historical_transitions_reason == HISTORICAL_TRANSITIONS_EXCLUSION_REASON
    assert obs.excluded_streams.historical_transitions_summary["unique_scenarios"] == 2
    assert obs.excluded_streams.legacy_weather_summary["rows"] == 1

    # Defensive copies prevent consumer mutation from affecting stored state.
    mutated = replay.snapshots[0].thermal_packets
    mutated.loc[:, "thermal_value"] = 0.0
    assert (replay.snapshots[0].thermal_packets["thermal_value"] != 0.0).any()

    # Evaluation-only truth loads separately.
    truth_bundle = load_blackout_calibration_truth(
        data_dir, checkpoints=obs.checkpoints, expected_cells_per_checkpoint=16
    )
    assert isinstance(truth_bundle, BlackoutTruthBundle)
    assert truth_bundle.evaluation_only is True
    assert truth_bundle.cutoff_steps == CAL01_EXPECTED_CUTOFF_STEPS
    with pytest.raises(BlackoutReplayError, match="evaluation_only=True"):
        BlackoutTruthBundle(
            scenario_id="CAL01",
            cutoff_steps=CAL01_EXPECTED_CUTOFF_STEPS,
            _truth=truth_bundle.truth,
            summary=truth_bundle.summary,
            truth_file_sha256=truth_bundle.truth_file_sha256,
            evaluation_only=False,
        )


def test_raw_missing_sentinel_and_invalid_readings_preserved_and_reported(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=False)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    replay = replay_cal01_observations(obs)
    s30 = replay.snapshots[1]

    t_df = s30.thermal_packets.set_index("packet_id")
    assert pd.isna(t_df.loc["T02", "thermal_value"])
    assert t_df.loc["T03", "thermal_value"] == -999.0
    assert t_df.loc["T04", "thermal_value"] == 135.0
    assert t_df.loc["T05", "thermal_value"] == 1.8

    tq = s30.thermal_quality
    assert tq["null_readings"] == 1
    assert tq["sentinel_minus999"] == 1
    assert tq["pct_out_of_range"] == 1
    assert tq["fraction_out_of_range"] == 1
    assert tq["unknown_source_ids"] == ["UNKNOWN_X"]
    assert tq["max_latency_steps"] == 8  # T06: 25 - 17

    w_df = s30.weather_packets.set_index("packet_id")
    assert pd.isna(w_df.loc["W02", "temp_c"])
    assert w_df.loc["W02", "humidity_pct"] == -999.0
    assert w_df.loc["W03", "wind_speed"] == -3.0
    assert w_df.loc["W03", "wind_from_deg"] == 370.0
    assert w_df.loc["W03", "humidity_pct"] == 115.0

    wq = s30.weather_quality
    assert wq["rows_with_any_null_weather_field"] == 1
    assert wq["rows_with_any_minus999_sentinel"] == 1
    assert wq["wind_speed_negative_non_sentinel"] == 1
    assert wq["wind_direction_out_of_range_non_sentinel"] == 1
    assert wq["humidity_out_of_range_non_sentinel"] == 1
    assert wq["speed_unit_counts"] == {"m/s": 3, "km/h": 1}


def test_deterministic_replay_hashes_across_row_permutation(tmp_path: Path):
    dir_a = _write_synthetic_release(tmp_path / "rel_a", grid_side=4, include_truth=False)
    dir_b = _write_synthetic_release(tmp_path / "rel_b", grid_side=4, include_truth=False)

    # Reverse packet row order in dir_b.
    for fname in ("thermal_packets.csv", "weather_packets.csv"):
        df = pd.read_csv(dir_b / fname).iloc[::-1].reset_index(drop=True)
        df.to_csv(dir_b / fname, index=False)

    res_a = replay_cal01_observations(load_blackout_observation_dataset(dir_a, expected_grid_side=4))
    res_b = replay_cal01_observations(load_blackout_observation_dataset(dir_b, expected_grid_side=4))

    for sa, sb in zip(res_a.snapshots, res_b.snapshots, strict=True):
        assert sa.thermal_asof_sha256 == sb.thermal_asof_sha256
        assert sa.weather_asof_sha256 == sb.weather_asof_sha256
        assert sa.terrain_sha256 == sb.terrain_sha256
        assert sa.thermal_packets["packet_id"].tolist() == sb.thermal_packets["packet_id"].tolist()
        assert sa.weather_packets["packet_id"].tolist() == sb.weather_packets["packet_id"].tolist()
    assert sha256_frame(res_a.snapshots[0].thermal_packets, ["scenario_id", "packet_id"]) == (
        res_a.snapshots[0].thermal_asof_sha256
    )


def test_full_audit_artifacts_separate_truth_and_cli_runs_offline(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=True)
    out_dir = tmp_path / "artifacts"

    report = run_cal01_replay_audit(data_dir, output_dir=out_dir, expected_grid_side=4)
    assert report["hard_checks_passed"] is True
    assert len(report["input_sha256"]) == 10
    assert (out_dir / "cal01_replay_manifest.json").is_file()
    assert (out_dir / "CAL01_REPLAY_AUDIT.md").is_file()

    # Check manifest is valid strict JSON and excludes truth values from replay entries.
    manifest = json.loads((out_dir / "cal01_replay_manifest.json").read_text(encoding="utf-8"))
    for step in CAL01_EXPECTED_CUTOFF_STEPS:
        rdir = out_dir / "replays" / f"CAL01_T{step:02d}"
        assert sorted(p.name for p in rdir.iterdir()) == [
            "thermal_packets_asof.csv",
            "weather_packets_asof.csv",
        ]
        t_cols = set(pd.read_csv(rdir / "thermal_packets_asof.csv").columns)
        w_cols = set(pd.read_csv(rdir / "weather_packets_asof.csv").columns)
        assert TRUTH_LABEL_COLUMNS.isdisjoint(t_cols)
        assert TRUTH_LABEL_COLUMNS.isdisjoint(w_cols)
        assert (out_dir / "truth_eval_only" / f"CAL01_T{step:02d}_truth_EVALUATION_ONLY.csv").is_file()

    assert len(manifest["replays"]) == 5

    # Reject output_dir equal to or inside data_dir.
    with pytest.raises(BlackoutReplayError, match="outside data_dir"):
        run_cal01_replay_audit(data_dir, output_dir=data_dir, expected_grid_side=4)
    with pytest.raises(BlackoutReplayError, match="outside data_dir"):
        run_cal01_replay_audit(data_dir, output_dir=data_dir / "nested", expected_grid_side=4)

    # Full 64x64 CLI smoke test with default production constants.
    data64 = _write_synthetic_release(tmp_path / "release64", grid_side=64, include_truth=True)
    out64 = tmp_path / "artifacts64"
    rc = main(["--data-dir", str(data64), "--output-dir", str(out64)])
    assert rc == 0
    assert (out64 / "cal01_replay_manifest.json").is_file()


# ---------------------------------------------------------------------------
# Malformed/missing inputs, terrain, truth, and probability evaluation
# ---------------------------------------------------------------------------


def test_missing_file_and_missing_column_fail_closed(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=True)
    (data_dir / "sensor_sources.csv").unlink()
    with pytest.raises(BlackoutReplayError, match="Missing required input"):
        load_blackout_observation_dataset(data_dir, expected_grid_side=4)

    data_dir2 = _write_synthetic_release(tmp_path / "release2", grid_side=4, include_truth=True)
    pd.read_csv(data_dir2 / "thermal_packets.csv").drop(columns=["available_step"]).to_csv(
        data_dir2 / "thermal_packets.csv", index=False
    )
    with pytest.raises(BlackoutReplayError, match="missing required columns"):
        load_blackout_observation_dataset(data_dir2, expected_grid_side=4)


def test_validate_terrain_rejects_bad_spacing_and_conflicting_cell(tmp_path: Path):
    t = _make_terrain_df(side=64, spacing_m=100.0)
    report = validate_terrain(t)
    assert report["unique_cells"] == 4096
    assert report["exact_duplicate_rows"] == 1

    bad_spacing = t.copy()
    bad_spacing["x_m"] = bad_spacing["x_m"] * 0.5
    with pytest.raises(BlackoutReplayError, match="spacing"):
        validate_terrain(bad_spacing)

    conflict = pd.concat([t.iloc[[1]], t.iloc[[1]].assign(elevation=9999.0)], ignore_index=True)
    with pytest.raises(BlackoutReplayError, match="conflicting duplicate cell_id"):
        validate_terrain(conflict)


def test_validate_truth_and_prediction_evaluation(tmp_path: Path):
    data_dir = _write_synthetic_release(tmp_path / "release", grid_side=4, include_truth=True)
    obs = load_blackout_observation_dataset(data_dir, expected_grid_side=4)
    truth_bundle = load_blackout_calibration_truth(
        data_dir, checkpoints=obs.checkpoints, expected_cells_per_checkpoint=16
    )

    # Non-burnable positive label must fail.
    bad_truth = truth_bundle.truth.copy()
    bad_truth.loc[bad_truth["burnable"] == 0, "burning_now"] = 1
    with pytest.raises(BlackoutReplayError, match="Non-burnable"):
        validate_truth(bad_truth, obs.checkpoints, expected_cells_per_checkpoint=16)

    # Coherent valid predictions succeed.
    pred = truth_bundle.truth[["scenario_id", "cutoff_step", "cell_id", "burnable"]].copy()
    for col in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        pred[col] = np.where(pred["burnable"] == 1, 0.2, 0.0)
    pred = pred.drop(columns=["burnable"])
    metrics = evaluate_cal01_predictions(pred, truth_bundle)
    assert metrics["evaluated_targets"] == ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
    assert len(metrics["aggregate_metrics"]) == 4

    # Horizon incoherence fails.
    bad_pred = pred.copy()
    bad_pred.loc[bad_pred["p_new_affected_3"] > 0, "p_new_affected_3"] = 0.8
    with pytest.raises(BlackoutReplayError, match="Horizon probability coherence"):
        evaluate_cal01_predictions(bad_pred, truth_bundle)


def test_probability_metrics_valid_and_out_of_range():
    metrics = score_probabilities([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["brier_score"] < 0.05
    assert metrics["log_loss"] < 0.25
    assert metrics["pr_auc_average_precision"] == 1.0
    assert metrics["roc_auc"] == 1.0

    with pytest.raises(BlackoutReplayError, match=r"in \[0, 1\]"):
        score_probabilities([0, 1], [0.1, 1.2])


def test_dual_layout_core_reference_and_blind_scenario_replay(tmp_path: Path):
    flat_dir = _write_synthetic_release(tmp_path / "flat", grid_side=4, include_truth=False)
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir(parents=True)
    core_dir = nested_dir / "core_reference"
    core_dir.mkdir()

    # Move the 4 core_reference CSVs matching the original participant release layout.
    core_files = {"terrain.csv", "resources.csv", "weather.csv", "historical_transitions.csv"}
    for p in flat_dir.glob("*.csv"):
        dst = (core_dir / p.name) if p.name in core_files else (nested_dir / p.name)
        dst.write_bytes(p.read_bytes())

    ds_flat = load_blackout_observation_dataset(flat_dir, expected_grid_side=4)
    ds_nested = load_blackout_observation_dataset(nested_dir, expected_grid_side=4)
    assert ds_flat.input_sha256 == ds_nested.input_sha256
    assert ds_flat.terrain_report["terrain_sha256"] == ds_nested.terrain_report["terrain_sha256"]

    # Generic scenario replay isolates BLIND01 strictly without touching truth.
    blind_res = replay_scenario_observations(ds_nested, "BLIND01")
    assert blind_res.metadata.scenario_id == "BLIND01"
    assert len(blind_res.snapshots) == 5
    for snap in blind_res.snapshots:
        assert snap.scenario_id == "BLIND01"
        assert set(snap.thermal_packets["scenario_id"].unique()) == {"BLIND01"}
        assert set(snap.weather_packets["scenario_id"].unique()) == {"BLIND01"}
        assert (snap.thermal_packets["available_step"] <= snap.cutoff_step).all()
        assert (snap.weather_packets["available_step"] <= snap.cutoff_step).all()
        assert TRUTH_LABEL_COLUMNS.isdisjoint(snap.thermal_packets.columns)

    # Unknown scenario fails closed.
    with pytest.raises(BlackoutReplayError, match="Unknown scenario_id"):
        replay_scenario_observations(ds_nested, "NO_SUCH_SCENARIO")

    # Conflicting copy in both root and core_reference/ fails closed.
    conflict_dir = tmp_path / "conflict"
    conflict_dir.mkdir()
    (conflict_dir / "core_reference").mkdir()
    for p in flat_dir.glob("*.csv"):
        (conflict_dir / p.name).write_bytes(p.read_bytes())
    (conflict_dir / "core_reference" / "resources.csv").write_text(
        "unit_id,start_cell,speed_m_per_min,capacity_cells,cooldown_min\nU9,C0000,10,1,5\n",
        encoding="utf-8",
    )
    with pytest.raises(BlackoutReplayError, match="Ambiguous input"):
        load_blackout_observation_dataset(conflict_dir, expected_grid_side=4)

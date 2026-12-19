"""Tests for simulation loop, determinism, metrics, barriers, and Phase 1/2 regression."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from fireline import (
    CellState,
    CompletionReason,
    DEFAULT_DATA_DIR,
    IgnitionEvent,
    SimulationConfig,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    load_dev_dataset,
    run_simulation,
)


def test_deterministic_replay_and_seed_sensitivity() -> None:
    ds = load_dev_dataset()
    cfg_a = SimulationConfig(horizon_steps=20, seed=20261219)
    res_1 = run_simulation(ds, scenario="S01_SINGLE_IGNITION", config=cfg_a)
    res_2 = run_simulation(ds, scenario="S01_SINGLE_IGNITION", config=cfg_a)

    assert res_1.simulation_id == res_2.simulation_id
    assert np.array_equal(res_1.final_state.cell_state, res_2.final_state.cell_state)
    assert np.array_equal(res_1.final_state.fuel_consumed, res_2.final_state.fuel_consumed)
    assert np.array_equal(res_1.final_state.fuel_remaining, res_2.final_state.fuel_remaining)
    assert res_1.metrics == res_2.metrics
    assert res_1.events == res_2.events
    assert res_1.summary() == res_2.summary()

    # Different seed produces distinct stochastic trajectory
    res_diff = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=20, seed=999999),
    )
    assert not np.array_equal(res_1.final_state.cell_state, res_diff.final_state.cell_state)


def test_early_stopping_full_horizon_and_area_accounting() -> None:
    ds = load_dev_dataset()
    # Single cell with p=0 and high burn rate burns out quickly -> early stop!
    cfg_stop = SimulationConfig(
        horizon_steps=72,
        seed=1,
        fuel_consumption_rate_kg_m2_per_min=0.5,
        early_stop=True,
    )
    res_stop = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="quick", row=31, col=29, step=0)],
        config=cfg_stop,
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res_stop.metrics.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
    assert res_stop.metrics.steps_executed < 72
    assert res_stop.metrics.burned_cells == 1
    assert res_stop.metrics.burning_cells == 0
    assert res_stop.metrics.simulated_burned_area_ha == 1.0
    assert res_stop.snapshots[0].step == 0
    assert res_stop.snapshots[-1].step == res_stop.final_state.step
    assert res_stop.events[-1].event_type == SimulationEventType.SIMULATION_TERMINATED

    # Same setup with early_stop=False runs full 72-step horizon
    cfg_full = SimulationConfig(
        horizon_steps=72,
        seed=1,
        fuel_consumption_rate_kg_m2_per_min=0.5,
        early_stop=False,
    )
    res_full = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="quick", row=31, col=29, step=0)],
        config=cfg_full,
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res_full.metrics.completion_reason == CompletionReason.HORIZON_REACHED
    assert res_full.metrics.steps_executed == 72
    assert res_full.events[-1].event_type == SimulationEventType.SIMULATION_COMPLETED

    # Snapshot cell totals always equal 4096
    for snap in res_full.snapshots:
        assert (
            snap.burning_count
            + snap.burned_count
            + snap.unburned_count
            + snap.non_burnable_count
            == 4096
        )
        assert snap.simulated_burned_area_ha == float(snap.burned_count) * ds.grid.cell_area_ha


def test_water_barrier_never_ignites_or_crosses() -> None:
    ds = load_dev_dataset()
    assert ds.landcover_code is not None and ds.burnable_mask is not None
    # Start right next to the north-south water corridor at (20, 19) with p=1.0
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="bank", row=20, col=19, step=0)],
        config=SimulationConfig(horizon_steps=12, seed=42, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    water = ds.landcover_code.data == 80
    nb = ds.burnable_mask.data == 0
    assert np.all(res.final_state.cell_state[water] == int(CellState.NON_BURNABLE))
    assert np.all(res.final_state.cell_state[nb] == int(CellState.NON_BURNABLE))
    assert np.all(res.final_state.fuel_consumed[nb] == 0.0)


def test_raw_synthetic_and_real_geotiff_hashes_unchanged() -> None:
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

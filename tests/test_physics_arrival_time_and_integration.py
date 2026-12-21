"""Phase 4 tests for MTT travel times, barriers, dynamic weather, and Phase 3 integration."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    WeatherSeries,
    load_dev_dataset,
    run_simulation,
)
from tests.test_physics_directional_wind_terrain import _controlled_dataset


def test_cardinal_vs_diagonal_and_multistep_exact_travel_time() -> None:
    # Base ROS = 4 m/min, fuel = 1.0, zero wind, zero moisture (moisture=0 -> F_moist=1.0), flat
    # => exact ROS = 4.0 m/min everywhere!
    # Cardinal distance 100 m -> exact arrival 25.0 min (interval 2: [20, 30) -> burns at step 3, t=30)
    # Diagonal distance 141.421356 m -> exact arrival 35.355339 min
    params = PhysicsSpreadParameters(
        base_ros_m_per_min=4.0,
        moisture_extinction_pct=40.0,
    )
    ds = _controlled_dataset(rows=9, cols=9, wind_speed_m_s=0.0, fuel_kg_m2=1.0, moisture_pct=0.0)
    model = PhysicsInformedSpreadModel(
        params=params,
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="c", row=4, col=4, step=0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.001),
        spread_model=model,
    )
    arr = res.arrival_time_minutes
    assert arr is not None
    assert arr[4, 4] == 0.0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        assert arr[4 + dr, 4 + dc] == pytest.approx(25.0, abs=1e-6)
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        assert arr[4 + dr, 4 + dc] == pytest.approx(25.0 * math.sqrt(2.0), abs=1e-5)
    # Distance-2 cardinal cell (4, 6): 200 m / 4 m/min = exact 50.0 min!
    assert arr[4, 6] == pytest.approx(50.0, abs=1e-6)
    # Snapshot consistency: (4, 5) arrived at 25.0 -> UNBURNED at step 2 (t=20), BURNING at step 3 (t=30)
    assert int(res.snapshots[2].cell_state[4, 5]) == int(CellState.UNBURNED)
    assert int(res.snapshots[3].cell_state[4, 5]) == int(CellState.BURNING)


def test_substep_chaining_no_zero_time_cascade_and_multiple_sources() -> None:
    # Fast ROS = 25 m/min -> 4.0 min per 100 m cell -> arrives at 4.0, 8.0 min inside [0, 10)
    # Two sources at (4, 2) at step 0 and (4, 8) at step 1 (t=10 min)
    params = PhysicsSpreadParameters(base_ros_m_per_min=25.0, max_ros_m_per_min=60.0)
    ds = _controlled_dataset(rows=9, cols=11, wind_speed_m_s=0.0, fuel_kg_m2=1.0, moisture_pct=0.0)
    model = PhysicsInformedSpreadModel(
        params=params,
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    res = run_simulation(
        ds,
        ignitions=[
            IgnitionEvent(event_id="src_a", row=4, col=2, step=0),
            IgnitionEvent(event_id="src_b", row=4, col=8, step=1),
        ],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=model,
    )
    arr = res.arrival_time_minutes
    assert arr is not None
    assert arr[4, 2] == 0.0
    assert arr[4, 3] == pytest.approx(4.0, abs=1e-6)
    assert arr[4, 4] == pytest.approx(8.0, abs=1e-6)
    # Strictly increasing arrival times (no same-instant cascade)
    assert arr[4, 4] > arr[4, 3] > arr[4, 2]
    # (4, 8) activated at t=10.0 min directly or earlier if reached
    assert arr[4, 8] <= 10.0


def test_barriers_unreachable_island_and_cell_burnout() -> None:
    ds = _controlled_dataset(rows=9, cols=9, wind_speed_m_s=0.0, fuel_kg_m2=0.2, moisture_pct=0.0)
    assert ds.burnable_mask is not None
    # Build complete vertical barrier wall at col=4 separating West and East halves
    bm = ds.burnable_mask.data.copy()
    bm[:, 4] = 0
    ds_bar = FirelineDataset(
        dataset_name="barrier_test",
        dataset_status="TEST_FIXTURE",
        grid=ds.grid,
        layers={
            **ds.layers,
            "burnable_mask": Layer2D(
                name="burnable_mask",
                data=bm,
                units="binary {0,1}",
                provenance=ds.burnable_mask.provenance,
                is_categorical=True,
            ),
        },
        weather=ds.weather,
    )

    model = PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(base_ros_m_per_min=15.0),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    res = run_simulation(
        ds_bar,
        ignitions=[IgnitionEvent(event_id="west", row=4, col=2, step=0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=model,
    )
    arr = res.arrival_time_minutes
    assert arr is not None
    # Barrier and unreachable East island remain strictly +inf
    assert np.all(np.isinf(arr[:, 4]))
    assert np.all(np.isinf(arr[:, 5:]))
    assert np.all(res.final_state.cell_state[:, 4] == int(CellState.NON_BURNABLE))
    assert np.all(res.final_state.cell_state[:, 5:] == int(CellState.UNBURNED))

    # Burnout stops unfinished links: slow ROS=2 m/min (50 min/cell) but fuel burns out in 10 min!
    fast_burn_model = PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(base_ros_m_per_min=2.0),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    res_burnout = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="short_burn", row=4, col=4, step=0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=fast_burn_model,
    )
    assert res_burnout.metrics.burned_cells == 1
    assert res_burnout.metrics.total_affected_cells == 1


def test_time_varying_weather_shift_and_deterministic_replay() -> None:
    ds_base = _controlled_dataset(rows=15, cols=15, wind_speed_m_s=0.0, fuel_kg_m2=1.0, moisture_pct=0.0)
    # Wind blows East for steps 0..2, then reverses to blow West for steps 3..11
    wd = [270.0] * 3 + [90.0] * 9
    wdf = pd.DataFrame(
        {
            "step": np.arange(12, dtype=np.int64),
            "elapsed_minutes": np.arange(12, dtype=np.int64) * 10,
            "temperature_c": 24.0,
            "relative_humidity_pct": 40.0,
            "wind_speed_m_s": 8.0,
            "wind_direction_from_deg": wd,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "TEST_FIXTURE",
        }
    )
    prov = LayerProvenance(kind=ProvenanceKind.ESTIMATED, source_name="wind_shift", units="mixed")
    ds_shift = FirelineDataset(
        dataset_name="wind_shift_test",
        dataset_status="TEST_FIXTURE",
        grid=ds_base.grid,
        layers=ds_base.layers,
        weather=WeatherSeries(records=wdf, step_minutes=10, provenance=prov),
    )

    model = PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(base_ros_m_per_min=3.0),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    cfg = SimulationConfig(horizon_steps=6, step_minutes=10, seed=42, fuel_consumption_rate_kg_m2_per_min=0.01)
    r1 = run_simulation(ds_shift, ignitions=[IgnitionEvent(event_id="ws", row=7, col=7, step=0)], config=cfg, spread_model=model)
    r2 = run_simulation(ds_shift, ignitions=[IgnitionEvent(event_id="ws", row=7, col=7, step=0)], config=cfg, spread_model=model)

    assert r1.arrival_time_minutes is not None and r2.arrival_time_minutes is not None
    assert np.array_equal(r1.arrival_time_minutes, r2.arrival_time_minutes, equal_nan=False)
    assert r1.metrics == r2.metrics
    assert r1.metrics.fuel_mass_conservation_error_kg / r1.metrics.initial_fuel_mass_kg < 1e-6
    assert r1.environmental_forcing_summary["temporal_assumption"] == "piecewise_constant_per_10min_interval"
    # During steps 0..2 (0..30 min) wind blows East -> East neighbor (7,8) arrives faster than West neighbor (7,6)
    assert r1.arrival_time_minutes[7, 8] < r1.arrival_time_minutes[7, 6]
    # Baseline model remains unchanged and selectable
    dev_ds = load_dev_dataset()
    base_res = run_simulation(dev_ds, scenario="S01_SINGLE_IGNITION", config=SimulationConfig(horizon_steps=5, seed=1))
    assert base_res.spread_model_name == StochasticNeighborBaselineSpread.model_name

"""Phase 6 integration tests: Unified clock, physics spread halt, replay, and regressions."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from fireline import (
    AgentSystemConfig,
    CellState,
    DEFAULT_DATA_DIR,
    DispatchConfig,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    SimulationConfig,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    load_dev_dataset,
    run_simulation,
)


def test_disabled_agents_preserves_phase1_to_5_behavior_and_hashes() -> None:
    ds = load_dev_dataset()
    res_off = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=16, seed=20261219),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
    )
    assert res_off.agents_enabled is False
    assert res_off.agent_events == ()
    assert res_off.final_agent_states == {}
    assert res_off.metrics.suppressed_cells == 0
    assert res_off.metrics.fuel_mass_within_tolerance is True

    # All raw synthetic & real GeoTIFF hashes untouched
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


def test_agent_enabled_dev_simulation_determinism_and_suppression_reduces_spread() -> None:
    ds = load_dev_dataset()
    agent_cfg = AgentSystemConfig(
        suppression=SuppressionConfig(base_effort_threshold_units=12.0),
        dispatch=DispatchConfig(allow_multi_unit_same_target=False),
    )

    sim_no_ag = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=20, seed=20261219),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=False,
    )
    sim_ag_1 = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=20, seed=20261219),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        agent_config=agent_cfg,
    )
    sim_ag_2 = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=20, seed=20261219),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        agent_config=agent_cfg,
    )

    # Strict deterministic replay across agent states, events, metrics, and cell grids
    assert sim_ag_1.simulation_id == sim_ag_2.simulation_id
    assert np.array_equal(sim_ag_1.final_state.cell_state, sim_ag_2.final_state.cell_state)
    assert np.array_equal(sim_ag_1.final_state.fuel_remaining, sim_ag_2.final_state.fuel_remaining)
    assert sim_ag_1.agent_events == sim_ag_2.agent_events
    assert sim_ag_1.metrics == sim_ag_2.metrics
    assert sim_ag_1.metrics.fuel_mass_within_tolerance is True

    # Suppression events recorded in both engine events & snapshots
    assert sim_ag_1.metrics.suppressed_cells >= 1
    assert any(ev.event_type == SimulationEventType.CELL_SUPPRESSED for ev in sim_ag_1.events)
    assert len(sim_ag_1.snapshots[-1].unit_snapshots) == 4

    # Western units U01 & U03 must NEVER cross the water corridor to suppress eastern S01 fire
    assert sim_ag_1.final_agent_states["U01"].targets_suppressed_count == 0
    assert sim_ag_1.final_agent_states["U03"].targets_suppressed_count == 0
    # Active firefighting suppresses cells and keeps total burned+burning <= unmanaged run
    assert sim_ag_1.metrics.burned_cells + sim_ag_1.metrics.burning_cells <= (
        sim_no_ag.metrics.burned_cells + sim_no_ag.metrics.burning_cells
    )

    # Snapshot cell totals always equal 4096 across all 5 CellState categories
    for snap in sim_ag_1.snapshots:
        assert (
            snap.burning_count
            + snap.burned_count
            + snap.suppressed_count
            + snap.unburned_count
            + snap.non_burnable_count
            == 4096
        )

    # Also verify stochastic baseline compatibility with agents enabled
    sim_base = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=16, seed=42),
        spread_model=StochasticNeighborBaselineSpread(0.25),
        enable_agents=True,
        agent_config=agent_cfg,
    )
    assert sim_base.agents_enabled is True
    assert sim_base.metrics.fuel_mass_within_tolerance is True
    assert not np.any(sim_base.final_state.cell_state[ds.burnable_mask.data == 0] == int(CellState.SUPPRESSED))

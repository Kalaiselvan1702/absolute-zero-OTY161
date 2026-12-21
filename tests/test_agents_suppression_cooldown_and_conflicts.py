"""Phase 6 tests: Numerical suppression, fuel conservation, cooldown, and conflicts."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    AgentEventType,
    AgentSystemConfig,
    CellState,
    DispatchConfig,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    UnitStatus,
    reconstruct_unit_lifecycle,
    run_simulation,
)


def _mini_ds(fuel_val: float = 1.0) -> FirelineDataset:
    grid = GridSpec(rows=10, cols=10, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1000.0))
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_sup", units="code")
    lc = np.full((10, 10), 30, dtype=np.int32)
    bm = np.ones((10, 10), dtype=np.uint8)
    fuel = np.full((10, 10), fuel_val, dtype=np.float32)
    return FirelineDataset(
        "sup_test",
        "TEST",
        grid,
        layers={
            "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", prov, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "binary {0,1}", prov, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", prov),
        },
    )


def test_suppression_only_after_arrival_threshold_conservation_and_no_spread() -> None:
    ds = _mini_ds(fuel_val=2.0)
    # Unit starts 2 cells away (200 m). At 200 m / 10 min = 0.3333 m/s -> arrives at exact t = 10 min!
    # Therefore interval [0, 10) must apply ZERO suppression credit.
    # During interval [10, 20), rate=2.0/min * 10 min = 20.0 units >= threshold 18.0 -> suppressed at t=19.0 min!
    speed = 200.0 / 600.0
    unit = UnitSpec("U1", 5, 2, speed, 50.0, 2.0, 20.0)
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ig1", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[unit],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=18.0)
        ),
    )

    sup_events = [e for e in res.agent_events if e.event_type == AgentEventType.SUPPRESSION_APPLIED]
    assert len(sup_events) == 1
    assert sup_events[0].step == 1
    assert sup_events[0].elapsed_minutes == pytest.approx(19.0, abs=1e-4)

    # Cell (5, 5) is SUPPRESSED (NOT BURNED!) and retains unburned fuel
    assert int(res.final_state.cell_state[5, 5]) == int(CellState.SUPPRESSED)
    assert res.metrics.burned_cells == 0
    assert res.metrics.suppressed_cells == 1
    assert res.metrics.simulated_burned_area_ha == 0.0
    assert res.metrics.simulated_suppressed_area_ha == 1.0
    assert float(res.final_state.fuel_remaining[5, 5]) > 1.8
    assert res.metrics.fuel_mass_within_tolerance is True
    assert res.metrics.suppression_capacity_consumed_units == pytest.approx(18.0, abs=1e-6)

    # Capacity consumed accurately & unit entered COOLDOWN after suppression
    u_final = res.final_agent_states["U1"]
    assert u_final.remaining_capacity_units == pytest.approx(32.0, abs=1e-6)
    life = reconstruct_unit_lifecycle(res.agent_events, "U1")
    assert life["cooldown_started_count"] == 1
    assert life["targets_suppressed"] == [(5, 5)]

    # Verify cooldown ticks accurately when early_stop=False (20 min cooldown from t=19 -> step 2->3->4)
    res_cd = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ig1", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01, early_stop=False),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[unit],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=18.0)
        ),
    )
    life_cd = reconstruct_unit_lifecycle(res_cd.agent_events, "U1")
    assert life_cd["cooldown_started_count"] == 1
    assert life_cd["cooldown_completed_count"] == 1
    assert res_cd.final_agent_states["U1"].status == UnitStatus.AVAILABLE


def test_capacity_exhaustion_leaves_fire_burning_and_unit_unavailable() -> None:
    ds = _mini_ds(fuel_val=5.0)
    # Unit already adjacent at (5, 4), capacity=10 < threshold=25 -> exhausts without suppressing!
    unit = UnitSpec("U_LOW", 5, 4, 4.0, 10.0, 2.0, 10.0)
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ig1", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[unit],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=25.0)
        ),
    )
    assert int(res.final_state.cell_state[5, 5]) == int(CellState.BURNING)
    assert res.metrics.suppressed_cells == 0
    u_fin = res.final_agent_states["U_LOW"]
    assert u_fin.status == UnitStatus.UNAVAILABLE
    assert u_fin.remaining_capacity_units == 0.0
    assert u_fin.accumulated_suppression_effort_units == pytest.approx(10.0, abs=1e-6)


def test_target_burned_out_mid_travel_cancels_assignment_and_no_duplicate_claim() -> None:
    ds = _mini_ds(fuel_val=0.1)  # burns out after 1 step at rate 0.05/min
    # Speed 0.25 m/s = 150 m per 10-min step: U_A is still MOVING mid-route when (5,4) burns out at t=10!
    units = [
        UnitSpec("U_A", 5, 0, 0.25, 100.0, 2.0, 20.0),
        UnitSpec("U_B", 5, 9, 0.25, 100.0, 2.0, 20.0),
    ]
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ig1", 5, 4, 0)],
        config=SimulationConfig(horizon_steps=4, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05, early_stop=False),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=units,
        agent_config=AgentSystemConfig(dispatch=DispatchConfig(allow_multi_unit_same_target=False)),
    )
    # Exactly ONE unit was assigned to the single fire target (no duplicate claim)
    assigned = [e for e in res.agent_events if e.event_type == AgentEventType.ASSIGNMENT_CREATED]
    assert len(assigned) == 1
    assert assigned[0].unit_id == "U_A"
    # After target burned out, U_A's assignment was cancelled back to AVAILABLE
    cancels = [e for e in res.agent_events if e.event_type == AgentEventType.ASSIGNMENT_CANCELLED]
    assert len(cancels) >= 1
    assert res.final_agent_states["U_A"].status == UnitStatus.AVAILABLE

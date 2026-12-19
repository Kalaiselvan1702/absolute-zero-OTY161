"""Phase 3.1 audit tests for exact interval-start ignition and timestep semantics."""
from __future__ import annotations

import numpy as np

from fireline import (
    CellState,
    CompletionReason,
    IgnitionEvent,
    SimulationConfig,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    load_dev_dataset,
    run_simulation,
)


def test_step0_ignition_active_in_initial_snapshot_and_spreads_in_first_interval() -> None:
    ds = load_dev_dataset()
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="s0", row=31, col=29, step=0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    # Initial snapshot at t=0 ALREADY reflects active step-0 ignition!
    s0 = res.snapshots[0]
    assert s0.step == 0 and s0.elapsed_minutes == 0
    assert s0.burning_count == 1
    assert int(s0.cell_state[31, 29]) == int(CellState.BURNING)
    assert s0.fuel_consumed_mass_kg == 0.0

    # After interval [0, 10), snapshot 1 (t=10 min) reflects:
    # - fuel consumed on (31,29)
    # - 1st-ring Moore neighbors ignited (exact 3x3 = 9 cells)
    # - zero same-interval cascade to distance 2
    s1 = res.snapshots[1]
    assert s1.step == 1 and s1.elapsed_minutes == 10
    assert s1.burning_count + s1.burned_count == 9
    assert s1.fuel_consumed_mass_kg > 0.0
    assert int(s1.cell_state[31, 31]) == int(CellState.UNBURNED)
    assert int(s1.cell_state[29, 29]) == int(CellState.UNBURNED)

    # Event timestamps match exact boundary semantics
    acc = [e for e in res.events if e.event_type == SimulationEventType.IGNITION_ACCEPTED]
    assert len(acc) == 1 and acc[0].step == 0 and acc[0].elapsed_minutes == 0
    ev_ign = [e for e in res.events if e.event_type == SimulationEventType.CELL_IGNITED and e.metadata.get("cause") == "ignition_event"]
    assert len(ev_ign) == 1 and ev_ign[0].step == 0 and ev_ign[0].elapsed_minutes == 0
    sp_ign = [e for e in res.events if e.event_type == SimulationEventType.CELL_IGNITED and e.metadata.get("cause") == "spread_proposal" and e.step == 1]
    assert len(sp_ign) == 8 and all(e.elapsed_minutes == 10 for e in sp_ign)


def test_step1_ignition_waits_until_t10_and_spreads_in_interval_1() -> None:
    ds = load_dev_dataset()
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="s1", row=31, col=29, step=1)],
        config=SimulationConfig(horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    # t=0 and t=10 snapshots show 0 burning before scheduled activation at start of [10, 20)
    assert res.snapshots[0].burning_count == 0
    assert res.snapshots[1].burning_count == 0
    assert res.snapshots[1].fuel_consumed_mass_kg == 0.0
    # At t=20 (after [10, 20)), (31,29) consumed fuel AND spread to exact 3x3 ring (9 cells)!
    assert res.snapshots[2].step == 2 and res.snapshots[2].elapsed_minutes == 20
    assert res.snapshots[2].burning_count + res.snapshots[2].burned_count == 9
    assert res.snapshots[2].fuel_consumed_mass_kg > 0.0
    # No cascade to distance 2 during [10, 20)
    assert int(res.snapshots[2].cell_state[31, 31]) == int(CellState.UNBURNED)


def test_ignition_at_final_boundary_and_after_quiet_period() -> None:
    ds = load_dev_dataset()
    # Final permitted boundary for horizon_steps=5 is step=4 (interval [40, 50))
    res_end = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="final_step", row=31, col=29, step=4)],
        config=SimulationConfig(horizon_steps=5, step_minutes=10),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    assert res_end.metrics.accepted_ignitions == 1
    assert res_end.metrics.steps_executed == 5
    assert res_end.final_state.step == 5 and res_end.final_state.elapsed_minutes == 50
    assert res_end.metrics.total_affected_cells == 9
    assert res_end.metrics.fuel_consumed_mass_kg > 0.0

    # Future ignition after a quiet period with zero active fires (step 0 rejected on water)
    res_quiet = run_simulation(
        ds,
        scenario="S04_MULTI_IGNITION",
        config=SimulationConfig(horizon_steps=10, step_minutes=10, early_stop=True),
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res_quiet.metrics.rejected_ignitions == 1
    assert res_quiet.metrics.accepted_ignitions == 1
    assert res_quiet.metrics.first_ignition_step == 6
    assert res_quiet.metrics.first_ignition_minutes == 60
    assert res_quiet.snapshots[6].burning_count == 0
    assert res_quiet.snapshots[7].burning_count == 1
    # Cell (43,46) has 1.1135 kg/m^2 fuel; at 0.5 kg/m^2 per step it burns out
    # cleanly after 3 active intervals (step 9) and triggers early stop.
    assert res_quiet.metrics.steps_executed == 9
    assert res_quiet.metrics.burned_cells == 1
    assert res_quiet.metrics.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE


def test_simultaneous_ignitions_and_deterministic_replay() -> None:
    ds = load_dev_dataset()
    igns = [
        IgnitionEvent(event_id="a0", row=30, col=30, step=0),
        IgnitionEvent(event_id="b0", row=40, col=40, step=0),
        IgnitionEvent(event_id="c2", row=25, col=35, step=2),
    ]
    cfg = SimulationConfig(horizon_steps=8, step_minutes=10, seed=777)
    r1 = run_simulation(ds, ignitions=igns, config=cfg)
    r2 = run_simulation(ds, ignitions=igns, config=cfg)
    assert r1.initial_state.burning_count == 2
    assert r1.metrics == r2.metrics
    assert r1.events == r2.events
    assert np.array_equal(r1.final_state.cell_state, r2.final_state.cell_state)

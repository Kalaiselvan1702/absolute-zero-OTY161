"""Tests for ignition-event processing and the replaceable baseline spread model."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    CellState,
    DatasetValidationError,
    IgnitionEvent,
    IgnitionPolicy,
    IgnitionStatus,
    SimulationConfig,
    SpreadEnvironment,
    SpreadProposal,
    StochasticNeighborBaselineSpread,
    initialize_simulation_state,
    load_dev_dataset,
    resolve_step_ignitions,
    run_simulation,
    validate_unique_ignition_ids,
)


def test_ignition_validation_and_resolution_rules() -> None:
    ds = load_dev_dataset()
    state, _ = initialize_simulation_state(ds, SimulationConfig())

    events = [
        IgnitionEvent(event_id="e_ok1", row=31, col=29, step=0, intensity=1.0),
        IgnitionEvent(event_id="e_dup_target", row=31, col=29, step=0, intensity=0.5),
        IgnitionEvent(event_id="e_oob", row=64, col=10, step=0, intensity=1.0),
        IgnitionEvent(event_id="e_water", row=20, col=18, step=0, intensity=1.0),
    ]
    mask, resolved = resolve_step_ignitions(
        events, state, ds, policy=IgnitionPolicy.STRICT_REJECT, horizon_steps=72
    )
    by_id = {ev.event_id: ev for ev in resolved}
    # Sorted deterministically by event_id: 'e_dup_target' precedes 'e_ok1'.
    assert by_id["e_dup_target"].status == IgnitionStatus.ACCEPTED
    assert by_id["e_ok1"].status == IgnitionStatus.REJECTED
    assert by_id["e_ok1"].rejection_reason == "DUPLICATE_TARGET_IN_STEP"
    assert bool(mask[31, 29]) is True
    assert by_id["e_oob"].status == IgnitionStatus.REJECTED
    assert by_id["e_oob"].rejection_reason == "IGNITION_OUT_OF_BOUNDS"
    assert by_id["e_water"].status == IgnitionStatus.REJECTED
    assert by_id["e_water"].rejection_reason == "IGNITION_ON_NON_BURNABLE"

    with pytest.raises(DatasetValidationError):
        validate_unique_ignition_ids([
            IgnitionEvent(event_id="same", row=10, col=10, step=0),
            IgnitionEvent(event_id="same", row=11, col=11, step=0),
        ])


def test_raw_s04_strict_rejection_and_demo_variant_guard() -> None:
    ds = load_dev_dataset()
    res_raw = run_simulation(
        ds,
        scenario="S04_MULTI_IGNITION",
        config=SimulationConfig(horizon_steps=10, seed=123),
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res_raw.metrics.rejected_ignitions == 1
    assert res_raw.metrics.accepted_ignitions == 1
    assert any(
        ev.event_id == "S04_MULTI_IGNITION:ign:0"
        and ev.status == IgnitionStatus.REJECTED
        and ev.rejection_reason == "IGNITION_ON_NON_BURNABLE"
        for ev in res_raw.ignition_records
    )

    # Demo variant MUST be refused unless allow_demonstration_scenarios=True
    demo_sc = ds.get_scenario("S04_MULTI_IGNITION_CORRECTED_DEMO")
    with pytest.raises(DatasetValidationError) as exc:
        run_simulation(
            ds,
            scenario=demo_sc,
            config=SimulationConfig(horizon_steps=10, allow_demonstration_scenarios=False),
        )
    assert any(f.code == "DEMO_SCENARIO_NOT_ENABLED" for f in exc.value.findings)

    res_demo = run_simulation(
        ds,
        scenario=demo_sc,
        config=SimulationConfig(horizon_steps=10, allow_demonstration_scenarios=True, seed=123),
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res_demo.metrics.accepted_ignitions == 2
    assert res_demo.metrics.rejected_ignitions == 0


def test_eight_neighbor_spread_boundaries_and_no_same_step_cascade() -> None:
    ds = load_dev_dataset()
    # Under interval-start activation: step 0 activates (0,0) in initial_state (t=0);
    # interval [0, 10) spreads strictly 1 Moore ring to the 2x2 corner block by step 1 (t=10 min)
    # with zero same-interval cascade to distance 2.
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="corner", row=0, col=0, step=0)],
        config=SimulationConfig(horizon_steps=2, seed=7, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    snap0 = res.snapshots[0]
    assert snap0.burning_count == 1
    assert int(snap0.cell_state[0, 0]) == int(CellState.BURNING)

    snap1 = res.snapshots[1]
    assert snap1.burning_count + snap1.burned_count == 4
    for r, c in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert int(snap1.cell_state[r, c]) in (int(CellState.BURNING), int(CellState.BURNED))
    for r, c in ((0, 2), (2, 0), (2, 2)):
        assert int(snap1.cell_state[r, c]) == int(CellState.UNBURNED)

    # p=0.0 yields zero spread beyond ignition cell
    res0 = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="solo", row=31, col=29, step=0)],
        config=SimulationConfig(horizon_steps=5, seed=7),
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    assert res0.metrics.total_affected_cells == 1


def test_spread_model_protocol_is_replaceable() -> None:
    class _FixedEastStepSpread:
        model_name = "test_fixed_east_spread"
        model_kind = "TEST_STUB"

        def propose_spread(self, current_state, environment: SpreadEnvironment, rng):
            proposed = np.zeros(current_state.shape, dtype=bool)
            burning = current_state.cell_state == int(CellState.BURNING)
            proposed[:, 1:] = burning[:, :-1]
            return SpreadProposal(
                proposed_ignitions=proposed,
                model_name=self.model_name,
                model_kind=self.model_kind,
            )

    ds = load_dev_dataset()
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent(event_id="east", row=30, col=30, step=0)],
        config=SimulationConfig(horizon_steps=3, seed=1, fuel_consumption_rate_kg_m2_per_min=0.001),
        spread_model=_FixedEastStepSpread(),
    )
    assert res.spread_model_name == "test_fixed_east_spread"
    # Step 0 activates (30,30); 3 intervals [0,10), [10,20), [20,30) advance 3 cells east.
    assert int(res.final_state.cell_state[30, 30]) == int(CellState.BURNING)
    assert int(res.final_state.cell_state[30, 31]) == int(CellState.BURNING)
    assert int(res.final_state.cell_state[30, 32]) == int(CellState.BURNING)
    assert int(res.final_state.cell_state[30, 33]) == int(CellState.BURNING)
    assert int(res.final_state.cell_state[30, 29]) == int(CellState.UNBURNED)

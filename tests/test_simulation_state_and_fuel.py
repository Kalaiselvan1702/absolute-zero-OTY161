"""Tests for Phase 3 formal fire-state model, transitions, and fuel accounting."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    CellState,
    DatasetValidationError,
    FirelineDataset,
    FuelPolicy,
    InvalidStateTransitionError,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    SimulationConfig,
    compute_fuel_consumption,
    initialize_simulation_state,
    is_legal_transition,
    load_dev_dataset,
    validate_state_transition,
)


def test_initial_state_creation_and_immutability() -> None:
    ds = load_dev_dataset()
    assert ds.burnable_mask is not None and ds.fuel_load_kg_m2 is not None
    raw_fuel_copy = ds.fuel_load_kg_m2.data.copy()

    cfg = SimulationConfig(seed=42)
    state, fuel_prov = initialize_simulation_state(ds, cfg)

    assert state.step == 0
    assert state.elapsed_minutes == 0
    assert state.cell_state.dtype == np.uint8
    assert state.fuel_remaining.dtype == np.float32
    assert state.fuel_consumed.dtype == np.float32
    assert state.shape == (64, 64)
    assert not state.cell_state.flags.writeable
    assert not state.fuel_remaining.flags.writeable
    assert not state.fuel_consumed.flags.writeable
    assert state.burning_count == 0
    assert state.burned_count == 0
    assert state.non_burnable_count == int((ds.burnable_mask.data == 0).sum())
    assert state.unburned_count == int((ds.burnable_mask.data == 1).sum())
    assert fuel_prov.kind == ProvenanceKind.SYNTHETIC

    # Non-burnable cells must have zero fuel remaining
    nb = state.cell_state == int(CellState.NON_BURNABLE)
    assert np.all(state.fuel_remaining[nb] == 0.0)
    assert np.all(state.fuel_consumed == 0.0)
    # Source dataset array untouched
    assert np.array_equal(ds.fuel_load_kg_m2.data, raw_fuel_copy)


def test_all_state_transition_rules() -> None:
    legal = {
        (CellState.NON_BURNABLE, CellState.NON_BURNABLE),
        (CellState.UNBURNED, CellState.UNBURNED),
        (CellState.UNBURNED, CellState.BURNING),
        (CellState.BURNING, CellState.BURNING),
        (CellState.BURNING, CellState.BURNED),
        (CellState.BURNING, CellState.SUPPRESSED),
        (CellState.BURNED, CellState.BURNED),
        (CellState.SUPPRESSED, CellState.SUPPRESSED),
    }
    for src in CellState:
        for dst in CellState:
            assert is_legal_transition(src, dst) == ((src, dst) in legal)

    # Illegal transitions raise InvalidStateTransitionError
    illegal_pairs = [
        (CellState.NON_BURNABLE, CellState.BURNING),
        (CellState.NON_BURNABLE, CellState.UNBURNED),
        (CellState.NON_BURNABLE, CellState.SUPPRESSED),
        (CellState.BURNED, CellState.BURNING),
        (CellState.BURNED, CellState.SUPPRESSED),
        (CellState.BURNING, CellState.UNBURNED),
        (CellState.UNBURNED, CellState.BURNED),
        (CellState.UNBURNED, CellState.SUPPRESSED),
        (CellState.SUPPRESSED, CellState.BURNING),
        (CellState.SUPPRESSED, CellState.BURNED),
        (CellState.SUPPRESSED, CellState.UNBURNED),
    ]
    for src, dst in illegal_pairs:
        prev = np.full((2, 2), int(src), dtype=np.uint8)
        nxt = np.full((2, 2), int(dst), dtype=np.uint8)
        with pytest.raises(InvalidStateTransitionError):
            validate_state_transition(prev, nxt)

    # Out-of-domain state code rejected
    with pytest.raises(InvalidStateTransitionError):
        validate_state_transition(
            np.zeros((2, 2), dtype=np.uint8),
            np.full((2, 2), 9, dtype=np.uint8),
        )


def test_missing_fuel_policy_explicit_only() -> None:
    ds = load_dev_dataset()
    assert ds.burnable_mask is not None
    # Strip fuel_load_kg_m2 to emulate real dataset lacking measured fuel
    no_fuel_ds = FirelineDataset(
        dataset_name="no_fuel_dataset",
        dataset_status="TEST_NO_FUEL",
        grid=ds.grid,
        layers={"burnable_mask": ds.burnable_mask},
    )

    with pytest.raises(DatasetValidationError) as exc:
        initialize_simulation_state(
            no_fuel_ds, SimulationConfig(fuel_policy=FuelPolicy.REQUIRE_DATASET_FUEL)
        )
    assert any(f.code == "MISSING_FUEL_LAYER" for f in exc.value.findings)

    # Explicit opt-in abstract demo budget succeeds and is honestly tagged ESTIMATED
    state, prov = initialize_simulation_state(
        no_fuel_ds,
        SimulationConfig(
            fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL,
            abstract_demo_fuel_kg_m2=1.25,
        ),
    )
    assert prov.kind == ProvenanceKind.ESTIMATED
    assert "NOT measured fuel load" in prov.limitations
    burn = state.cell_state == int(CellState.UNBURNED)
    nb = state.cell_state == int(CellState.NON_BURNABLE)
    assert np.allclose(state.fuel_remaining[burn], 1.25)
    assert np.all(state.fuel_remaining[nb] == 0.0)


def test_fuel_consumption_conservation_and_exhaustion() -> None:
    cell_state = np.array(
        [
            [CellState.NON_BURNABLE, CellState.UNBURNED],
            [CellState.BURNING, CellState.BURNED],
        ],
        dtype=np.uint8,
    )
    fuel_rem = np.array([[0.0, 1.0], [0.4, 0.0]], dtype=np.float32)
    fuel_cons = np.zeros((2, 2), dtype=np.float32)
    initial_total = float(fuel_rem.sum())

    # Step 1: consumes min(0.4, 0.3) = 0.3 on (1,0)
    r1, c1, b1, ex1 = compute_fuel_consumption(
        cell_state, fuel_rem, fuel_cons, rate_kg_m2_per_min=0.03, step_minutes=10
    )
    assert float(b1[1, 0]) == pytest.approx(0.3)
    assert float(b1[0, 0]) == 0.0 and float(b1[0, 1]) == 0.0 and float(b1[1, 1]) == 0.0
    assert float(r1[1, 0]) == pytest.approx(0.1)
    assert not bool(ex1[1, 0])
    assert float((r1 + c1).sum()) == pytest.approx(initial_total)

    # Step 2: remaining 0.1 < budget 0.3 -> exhausted to exact 0.0
    r2, c2, b2, ex2 = compute_fuel_consumption(
        cell_state, r1, c1, rate_kg_m2_per_min=0.03, step_minutes=10
    )
    assert float(b2[1, 0]) == pytest.approx(0.1)
    assert float(r2[1, 0]) == 0.0
    assert bool(ex2[1, 0])
    assert np.all(r2 >= 0.0)
    assert float((r2 + c2).sum()) == pytest.approx(initial_total)

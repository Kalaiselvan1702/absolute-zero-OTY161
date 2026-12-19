"""Phase 3.1 audit tests for physical fuel units, mass accounting, and conservation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    CellState,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    SimulationConfig,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    compute_fuel_mass_kg,
    compute_fuel_mass_tonnes,
    compute_mean_burnable_density_kg_m2,
    load_dev_dataset,
    run_simulation,
)


def _mini_dataset(cell_size_m: float, fuel_arr: np.ndarray, bm_arr: np.ndarray) -> FirelineDataset:
    rows, cols = fuel_arr.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        step_minutes=10,
        horizon_steps=10,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, rows * cell_size_m),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_fixture", units="kg/m^2")
    bm_prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_fixture", units="binary {0,1}")
    return FirelineDataset(
        dataset_name="mini_mass_audit",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "fuel_load_kg_m2": Layer2D(name="fuel_load_kg_m2", data=fuel_arr, units="kg/m^2", provenance=prov),
            "burnable_mask": Layer2D(
                name="burnable_mask", data=bm_arr, units="binary {0,1}", provenance=bm_prov, is_categorical=True
            ),
        },
    )


def test_full_dev_dataset_fuel_mass_conservation_and_event_totals() -> None:
    ds = load_dev_dataset()
    res = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=72, seed=20261219),
        spread_model=StochasticNeighborBaselineSpread(0.25),
    )
    m = res.metrics

    # Exact float64 cell-area multiplication (100m x 100m = 10,000 m^2)
    expected_init_kg = compute_fuel_mass_kg(res.initial_state.fuel_remaining, ds.grid)
    expected_cons_kg = compute_fuel_mass_kg(res.final_state.fuel_consumed, ds.grid)
    expected_rem_kg = compute_fuel_mass_kg(res.final_state.fuel_remaining, ds.grid)

    assert math.isclose(m.initial_fuel_mass_kg, expected_init_kg, rel_tol=1e-12)
    assert math.isclose(m.fuel_consumed_mass_kg, expected_cons_kg, rel_tol=1e-12)
    assert math.isclose(m.fuel_remaining_mass_kg, expected_rem_kg, rel_tol=1e-12)
    assert math.isclose(m.initial_fuel_mass_tonnes, m.initial_fuel_mass_kg / 1000.0, rel_tol=1e-12)
    assert math.isclose(m.fuel_consumed_mass_tonnes, m.fuel_consumed_mass_kg / 1000.0, rel_tol=1e-12)
    assert math.isclose(m.fuel_remaining_mass_tonnes, m.fuel_remaining_mass_kg / 1000.0, rel_tol=1e-12)

    # Conservation across ~40.7 million kg (float32 per-cell accumulation tolerance <= 1.0 kg, ~2.5e-8 rel)
    assert m.fuel_mass_conservation_error_kg <= 10.0
    assert m.fuel_mass_conservation_error_kg / m.initial_fuel_mass_kg < 1e-6

    # Sum of step FUEL_CONSUMED event mass equals final metric mass
    event_cons_sum_kg = sum(
        float(ev.metadata["step_fuel_consumed_mass_kg"])
        for ev in res.events
        if ev.event_type == SimulationEventType.FUEL_CONSUMED
    )
    assert math.isclose(event_cons_sum_kg, m.fuel_consumed_mass_kg, rel_tol=1e-5, abs_tol=1.0)

    # Snapshots match initial/final mass and burnable mean density
    assert math.isclose(res.snapshots[0].fuel_remaining_mass_kg, m.initial_fuel_mass_kg, rel_tol=1e-12)
    assert res.snapshots[0].fuel_consumed_mass_kg == 0.0
    assert math.isclose(res.snapshots[-1].fuel_consumed_mass_kg, m.fuel_consumed_mass_kg, rel_tol=1e-12)
    expected_mean = compute_mean_burnable_density_kg_m2(
        res.final_state.fuel_remaining, res.final_state.cell_state, ds.grid
    )
    assert math.isclose(m.mean_burnable_fuel_remaining_kg_m2, expected_mean, rel_tol=1e-12)

    # Summary carries explicit unit keys and cell_area_m2
    s = res.summary()
    assert s["cell_area_m2"] == 10_000.0
    assert "fuel_consumed_mass_kg" in s["metrics"]
    assert "fuel_consumed_mass_tonnes" in s["metrics"]
    assert "fuel_consumed_kg_m2_sum" not in s["metrics"]


@pytest.mark.parametrize("cell_size_m", [50.0, 100.0, 200.0])
def test_fuel_mass_scales_with_grid_cell_area(cell_size_m: float) -> None:
    area = cell_size_m * cell_size_m
    fuel = np.array([[0.0, 1.5], [0.5, 0.0]], dtype=np.float32)
    bm = np.array([[0, 1], [1, 1]], dtype=np.uint8)  # (1,1) burnable with zero fuel
    ds = _mini_dataset(cell_size_m, fuel, bm)

    res = run_simulation(
        ds,
        ignitions=[
            IgnitionEvent(event_id="i1", row=0, col=1, step=0),
            IgnitionEvent(event_id="i2", row=1, col=0, step=0),
            IgnitionEvent(event_id="i0", row=1, col=1, step=0),  # zero fuel -> rejected
        ],
        config=SimulationConfig(
            horizon_steps=2,
            step_minutes=10,
            fuel_consumption_rate_kg_m2_per_min=0.05,  # 0.5 kg/m^2 per 10-min step
            seed=1,
        ),
        spread_model=StochasticNeighborBaselineSpread(0.0),
    )
    # Initial mass = (1.5 + 0.5) * area
    assert math.isclose(res.metrics.initial_fuel_mass_kg, 2.0 * area, rel_tol=1e-9)
    assert math.isclose(res.metrics.initial_fuel_mass_tonnes, (2.0 * area) / 1000.0, rel_tol=1e-9)
    # Step 1: (0,1) burns 0.5 -> 1.0 remaining; (1,0) burns 0.5 -> 0.0 (BURNED)
    # Step 2: (0,1) burns 0.5 -> 0.5 remaining (BURNING); (1,0) already BURNED
    assert math.isclose(res.metrics.fuel_consumed_mass_kg, 1.5 * area, rel_tol=1e-6)
    assert math.isclose(res.metrics.fuel_remaining_mass_kg, 0.5 * area, rel_tol=1e-6)
    assert res.metrics.fuel_mass_conservation_error_kg == pytest.approx(0.0, abs=1e-3)
    assert res.metrics.burned_cells == 1
    assert res.metrics.burning_cells == 1
    assert res.metrics.rejected_ignitions == 1  # zero-fuel cell rejected
    assert res.metrics.simulated_burned_area_ha == pytest.approx(area / 10_000.0)
    # Per-cell densities stay strictly in kg/m^2
    assert float(res.final_state.fuel_remaining[0, 1]) == pytest.approx(0.5)
    assert float(res.final_state.fuel_consumed[0, 1]) == pytest.approx(1.0)
    assert int(res.final_state.cell_state[0, 0]) == int(CellState.NON_BURNABLE)
    assert float(res.final_state.fuel_consumed[0, 0]) == 0.0
    # Mean burnable remaining density over 3 burnable cells = 0.5 / 3 kg/m^2
    assert math.isclose(
        res.metrics.mean_burnable_fuel_remaining_kg_m2,
        0.5 / 3.0,
        rel_tol=1e-6,
    )
    assert math.isclose(
        compute_fuel_mass_tonnes(res.metrics.fuel_consumed_mass_kg),
        res.metrics.fuel_consumed_mass_tonnes,
        rel_tol=1e-12,
    )

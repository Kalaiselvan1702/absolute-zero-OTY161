"""Phase 6 tests: Speed-limited movement, no teleportation, and nearest-feasible dispatch."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    CellState,
    DispatchConfig,
    DispatchObjective,
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    NearestFeasibleDispatchPolicy,
    PlannedRoute,
    ProvenanceKind,
    SimulationState,
    TraversabilityPolicy,
    UnitSpec,
    UnitStatus,
    advance_agent_movement,
    build_traversability_grid,
    find_shortest_path,
    initialize_agent_states,
    validate_route_continuity,
)


def _flat_ds(rows: int = 12, cols: int = 12) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_mv", units="code")
    lc = np.full((rows, cols), 30, dtype=np.int32)
    bm = np.ones((rows, cols), dtype=np.uint8)
    return FirelineDataset(
        "mv_test",
        "TEST",
        grid,
        layers={
            "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", prov, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "binary {0,1}", prov, is_categorical=True),
        },
    )


def test_movement_speed_limit_partial_progress_arrival_and_no_teleportation() -> None:
    ds = _flat_ds()
    trav = build_traversability_grid(ds)
    # 0.25 m/s = 15 m/min -> 150 m per 10-minute step (takes 20 min for 300 m = 3 legs).
    unit = UnitSpec("U_SLOW", 5, 1, 0.25, 100.0, 2.0, 20.0)
    agent = initialize_agent_states([unit], ds.grid)["U_SLOW"]
    route = find_shortest_path((5, 1), (5, 4), trav, ds.grid, travel_speed_m_s=0.25)
    assert route is not None
    agent = agent.__class__(**{**agent.__dict__, "planned_route": route, "status": UnitStatus.MOVING})

    # Interval 1 [0, 10): advances 150 m -> reaches (5, 2) with 50 m progress on leg 1
    out1 = advance_agent_movement(
        agent, dt_minutes=10.0, elapsed_start_minutes=0.0, traversability=trav, occupied_cells=set()
    )
    assert out1.arrived is False
    assert out1.distance_moved_m == pytest.approx(150.0, abs=1e-6)
    assert out1.agent.position == (5, 2)
    assert out1.agent.route_leg_index == 1
    assert out1.agent.leg_progress_m == pytest.approx(50.0, abs=1e-6)
    assert out1.post_arrival_minutes == 0.0

    # Interval 2 [10, 20): finishes remaining 150 m -> arrives exactly at t = 20.0 min
    out2 = advance_agent_movement(
        out1.agent, dt_minutes=10.0, elapsed_start_minutes=10.0, traversability=trav, occupied_cells=set()
    )
    assert out2.arrived is True
    assert out2.agent.position == (5, 4)
    assert out2.arrival_time_minutes == pytest.approx(20.0, abs=1e-6)
    assert out2.post_arrival_minutes == pytest.approx(0.0, abs=1e-6)

    # Non-adjacent teleport route rejected
    bad_route = PlannedRoute(
        waypoints=((5, 1), (5, 4)),
        leg_distances_m=(300.0,),
        leg_cost_multipliers=(1.0,),
        leg_travel_times_min=(20.0,),
        total_distance_m=300.0,
        total_weighted_cost_m=300.0,
        estimated_travel_minutes=20.0,
    )
    with pytest.raises(ValueError, match="teleportation"):
        validate_route_continuity(bad_route)


def test_nearest_feasible_dispatch_exclusions_ties_and_multi_targets() -> None:
    ds = _flat_ds()
    # Add water wall isolating column 0..2 from target at (5, 6)
    lc = ds.landcover_code.data.copy()
    lc[:, 3] = 80
    ds = FirelineDataset(
        ds.dataset_name,
        ds.dataset_status,
        ds.grid,
        layers={
            "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", ds.landcover_code.provenance, is_categorical=True),
            "burnable_mask": ds.burnable_mask,
        },
    )
    cs = np.full(ds.grid.shape, int(CellState.UNBURNED), dtype=np.uint8)
    cs[5, 6] = int(CellState.BURNING)
    cs[8, 8] = int(CellState.BURNING)
    state = SimulationState(
        step=0,
        elapsed_minutes=0,
        cell_state=cs,
        fuel_remaining=np.ones(ds.grid.shape, dtype=np.float32),
        fuel_consumed=np.zeros(ds.grid.shape, dtype=np.float32),
    )

    units = [
        UnitSpec("U_WEST_BLOCKED", 5, 1, 10.0, 100.0, 2.0, 20.0),  # closer but blocked by water
        UnitSpec("U_TIE_B", 5, 8, 4.0, 100.0, 2.0, 20.0),         # equidistant tie with U_TIE_A to (5,6)
        UnitSpec("U_TIE_A", 5, 4, 4.0, 100.0, 2.0, 20.0),         # lexicographically earlier ID
        UnitSpec("U_UNAVAIL", 0, 5, 10.0, 100.0, 2.0, 20.0, initial_status=UnitStatus.UNAVAILABLE),
    ]
    agents = initialize_agent_states(units, ds.grid)
    policy = NearestFeasibleDispatchPolicy(DispatchConfig(objective=DispatchObjective.MIN_ETA_MINUTES))
    plan = policy.plan_dispatch(
        agents,
        state,
        ds,
        step=0,
        elapsed_minutes=0.0,
        traversability_policy=TraversabilityPolicy(),
    )

    by_unit = {d.unit_id: d for d in plan.decisions}
    assert "U_WEST_BLOCKED" not in by_unit
    assert "U_UNAVAIL" not in by_unit
    assert set(by_unit) == {"U_TIE_A", "U_TIE_B"}
    # Deterministic tie-break assigns U_TIE_A to (5, 6) and U_TIE_B to (8, 8) (no duplicate targets!)
    assert by_unit["U_TIE_A"].target.fire_cell == (5, 6)
    assert by_unit["U_TIE_B"].target.fire_cell == (8, 8)
    assert len({d.target.fire_cell for d in plan.decisions}) == 2

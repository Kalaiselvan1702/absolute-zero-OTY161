"""Phase 6.2 regression tests: chained sub-step propagation & exact A*/Dijkstra optimality."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    CornerCuttingRule,
    FirelineDataset,
    FrontPersistencePolicy,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    SpreadEnvironment,
    TraversabilityGrid,
    WeatherSeries,
    compute_single_source_routes,
    find_shortest_path,
    initialize_simulation_state,
    run_simulation,
)
from fireline.agents.pathfinding import _DIRECTIONS_8


def _chain_dataset(
    rows: int,
    cols: int,
    *,
    burnable_mask: np.ndarray,
    fuel_kg_m2: np.ndarray,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=6,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="phase6_2_chain", units="mixed")
    elev = np.zeros((rows, cols), dtype=np.float32)
    moist = np.zeros((rows, cols), dtype=np.float32)
    wdf = pd.DataFrame(
        {
            "step": np.arange(6, dtype=np.int64),
            "elapsed_minutes": np.arange(6, dtype=np.int64) * 10,
            "temperature_c": 20.0,
            "relative_humidity_pct": 50.0,
            "wind_speed_m_s": 0.0,
            "wind_direction_from_deg": 0.0,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "TEST_FIXTURE",
        }
    )
    return FirelineDataset(
        dataset_name="phase6_2_chain",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", prov),
            "burnable_mask": Layer2D("burnable_mask", burnable_mask.astype(np.uint8), "binary {0,1}", prov, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel_kg_m2.astype(np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", prov),
        },
        weather=WeatherSeries(records=wdf, step_minutes=10, provenance=prov),
    )


def _single_chain_ds(fuel_a: float = 10.0, fuel_b: float = 1.0, fuel_c: float = 1.0) -> FirelineDataset:
    # Strict 1D corridor on row 2: A=(2,1) -> B=(2,2) -> C=(2,3) -> D=(2,4)
    bm = np.zeros((5, 6), dtype=np.uint8)
    bm[2, 1:5] = 1
    fuel = np.zeros((5, 6), dtype=np.float32)
    fuel[2, 1] = fuel_a
    fuel[2, 2] = fuel_b
    fuel[2, 3] = fuel_c
    fuel[2, 4] = 1.0
    return _chain_dataset(5, 6, burnable_mask=bm, fuel_kg_m2=fuel)


def _chain_model(
    *,
    ros_m_per_min: float = 40.0,
    policy: FrontPersistencePolicy = FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
    min_progress: float = 0.50,
) -> PhysicsInformedSpreadModel:
    return PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(
            base_ros_m_per_min=ros_m_per_min,
            max_ros_m_per_min=100.0,
            front_persistence_policy=policy,
            front_persistence_min_progress=min_progress,
        ),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )


def _start_state_with_burning(ds: FirelineDataset, burning_cells: list[tuple[int, int]]):
    state, _ = initialize_simulation_state(ds, SimulationConfig(horizon_steps=4, step_minutes=10))
    cs = state.cell_state.copy()
    for r, c in burning_cells:
        cs[r, c] = int(CellState.BURNING)
    return state.__class__(
        step=0,
        elapsed_minutes=0,
        cell_state=cs,
        fuel_remaining=state.fuel_remaining,
        fuel_consumed=state.fuel_consumed,
        active_ignition_ids=("seed",),
        seed=state.seed,
        config=state.config,
    )


# ---------------------------------------------------------------------------
# ISSUE 1: Sub-step chained propagation & per-cell active burning lifetime
# ---------------------------------------------------------------------------


def test_chain_a_ignites_b_then_b_ignites_c_before_b_suppression() -> None:
    """ROS=40 m/min -> A=(2,1) ignites B=(2,2) at 2.5 min; B ignites C=(2,3) at 5.0 min < t_sup(B)=7.0."""
    ds = _single_chain_ds()
    state = _start_state_with_burning(ds, [(2, 1)])
    model = _chain_model(ros_m_per_min=40.0)
    model.initialize_run(state, ds)

    cutoff = np.full(state.shape, np.inf, dtype=np.float64)
    cutoff[2, 2] = 7.0  # suppressed strictly AFTER C arrives at 5.0 min
    env = SpreadEnvironment(
        dataset=ds,
        grid=ds.grid,
        step=0,
        elapsed_minutes=0,
        weather_step=ds.weather.get_step(0),
        suppression_cutoff_minutes=cutoff,
        fuel_consumption_rate_kg_m2_per_min=0.01,
    )
    prop = model.propose_spread(state, env, np.random.default_rng(0))

    assert bool(prop.proposed_ignitions[2, 2]) is True
    assert bool(prop.proposed_ignitions[2, 3]) is True
    assert bool(prop.proposed_ignitions[2, 4]) is True  # C was ignited at 5.0 < t_sup(B)=7.0, so C ignites D at 7.5 min.
    assert model._arrival_time is not None
    assert model._arrival_time[2, 2] == pytest.approx(2.5, abs=1e-9)
    assert model._arrival_time[2, 3] == pytest.approx(5.0, abs=1e-9)
    assert model._arrival_time[2, 4] == pytest.approx(7.5, abs=1e-9)
    # B was suppressed during [0, 10) -> all outgoing edge progress from B cleared.
    assert model._edge_progress is not None
    assert np.all(model._edge_progress[:, 2, 2] == 0.0)


def test_chain_b_suppressed_before_c_blocks_c_and_clears_progress() -> None:
    """A->B at 2.5 min; B suppressed at 4.0 min < t_cand(C)=5.0 min -> C and D stay unburned."""
    ds = _single_chain_ds()
    state = _start_state_with_burning(ds, [(2, 1)])
    model = _chain_model(ros_m_per_min=40.0)
    model.initialize_run(state, ds)

    cutoff = np.full(state.shape, np.inf, dtype=np.float64)
    cutoff[2, 2] = 4.0
    env = SpreadEnvironment(
        dataset=ds,
        grid=ds.grid,
        step=0,
        elapsed_minutes=0,
        weather_step=ds.weather.get_step(0),
        suppression_cutoff_minutes=cutoff,
        fuel_consumption_rate_kg_m2_per_min=0.01,
    )
    prop = model.propose_spread(state, env, np.random.default_rng(0))

    assert bool(prop.proposed_ignitions[2, 2]) is True
    assert bool(prop.proposed_ignitions[2, 3]) is False
    assert bool(prop.proposed_ignitions[2, 4]) is False
    assert model._arrival_time is not None
    assert model._arrival_time[2, 2] == pytest.approx(2.5, abs=1e-9)
    assert math.isinf(float(model._arrival_time[2, 3]))
    assert math.isinf(float(model._arrival_time[2, 4]))
    assert model._edge_progress is not None
    assert np.all(model._edge_progress[:, 2, 2] == 0.0)


def test_chain_exact_boundary_suppression_at_candidate_arrival() -> None:
    """Strict pre-suppression boundary: propagation requires t_cand < t_sup - 1e-12."""
    ds = _single_chain_ds()

    # Exact tie: t_sup(B) == t_cand(C) == 5.0 min -> C MUST NOT ignite.
    state_tie = _start_state_with_burning(ds, [(2, 1)])
    m_tie = _chain_model(ros_m_per_min=40.0)
    m_tie.initialize_run(state_tie, ds)
    cut_tie = np.full(state_tie.shape, np.inf, dtype=np.float64)
    cut_tie[2, 2] = 5.0
    p_tie = m_tie.propose_spread(
        state_tie,
        SpreadEnvironment(
            dataset=ds,
            grid=ds.grid,
            step=0,
            elapsed_minutes=0,
            weather_step=ds.weather.get_step(0),
            suppression_cutoff_minutes=cut_tie,
            fuel_consumption_rate_kg_m2_per_min=0.01,
        ),
        np.random.default_rng(0),
    )
    assert bool(p_tie.proposed_ignitions[2, 2]) is True
    assert bool(p_tie.proposed_ignitions[2, 3]) is False
    assert m_tie._edge_progress is not None and np.all(m_tie._edge_progress[:, 2, 2] == 0.0)

    # Just after arrival: t_sup(B) = 5.0 + 1e-6 min -> C MUST ignite at exact 5.0 min.
    state_after = _start_state_with_burning(ds, [(2, 1)])
    m_after = _chain_model(ros_m_per_min=40.0)
    m_after.initialize_run(state_after, ds)
    cut_after = np.full(state_after.shape, np.inf, dtype=np.float64)
    cut_after[2, 2] = 5.0 + 1e-6
    p_after = m_after.propose_spread(
        state_after,
        SpreadEnvironment(
            dataset=ds,
            grid=ds.grid,
            step=0,
            elapsed_minutes=0,
            weather_step=ds.weather.get_step(0),
            suppression_cutoff_minutes=cut_after,
            fuel_consumption_rate_kg_m2_per_min=0.01,
        ),
        np.random.default_rng(0),
    )
    assert bool(p_after.proposed_ignitions[2, 2]) is True
    assert bool(p_after.proposed_ignitions[2, 3]) is True
    assert m_after._arrival_time is not None
    assert m_after._arrival_time[2, 3] == pytest.approx(5.0, abs=1e-9)


def test_chain_b_natural_burnout_before_reaching_c() -> None:
    """B ignites at 2.5 min with fuel=1.0; at rate=1.0 kg/m2/min B burns out at 3.5 min (p_burn=0.40)."""
    ds = _single_chain_ds(fuel_a=10.0, fuel_b=1.0, fuel_c=1.0)

    # 1. CANCEL_ON_BURNOUT -> C blocked, B edge progress cleared.
    m_cancel = _chain_model(policy=FrontPersistencePolicy.CANCEL_ON_BURNOUT)
    r_cancel = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=1.0),
        spread_model=m_cancel,
    )
    assert r_cancel.arrival_time_minutes is not None
    assert r_cancel.arrival_time_minutes[2, 2] == pytest.approx(2.5, abs=1e-9)
    assert math.isinf(float(r_cancel.arrival_time_minutes[2, 3]))
    assert m_cancel._edge_progress is not None and np.all(m_cancel._edge_progress[:, 2, 2] == 0.0)

    # 2. PERSIST_PAST_BOUNDARY (default min_progress=0.50 > p_burn=0.40) -> C blocked, progress cleared.
    m_def = _chain_model(policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY, min_progress=0.50)
    r_def = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=1.0),
        spread_model=m_def,
    )
    assert r_def.arrival_time_minutes is not None
    assert math.isinf(float(r_def.arrival_time_minutes[2, 3]))
    assert m_def._edge_progress is not None and np.all(m_def._edge_progress[:, 2, 2] == 0.0)

    # 3. PERSIST_PAST_BOUNDARY (min_progress=0.35 <= p_burn=0.40) -> detached front reaches C at 5.0 min.
    m_pers = _chain_model(policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY, min_progress=0.35)
    r_pers = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=1.0),
        spread_model=m_pers,
    )
    assert r_pers.arrival_time_minutes is not None
    assert r_pers.arrival_time_minutes[2, 3] == pytest.approx(5.0, abs=1e-9)

    # 4. Sufficient fuel control (rate=0.25 -> B burns out at 6.5 min > 5.0 min) -> C ignites under CANCEL_ON_BURNOUT.
    m_ctrl = _chain_model(policy=FrontPersistencePolicy.CANCEL_ON_BURNOUT)
    r_ctrl = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.25),
        spread_model=m_ctrl,
    )
    assert r_ctrl.arrival_time_minutes is not None
    assert r_ctrl.arrival_time_minutes[2, 3] == pytest.approx(5.0, abs=1e-9)


def test_chain_multiple_secondary_cells_distinct_suppressions_and_determinism() -> None:
    """Two isolated parallel chains B1 (t_sup=6.5 > 5.0) and B2 (t_sup=3.5 < 5.0), replayed deterministically."""
    bm = np.zeros((5, 6), dtype=np.uint8)
    bm[1, 1:4] = 1  # Chain 1: A1=(1,1) -> B1=(1,2) -> C1=(1,3)
    bm[3, 1:4] = 1  # Chain 2: A2=(3,1) -> B2=(3,2) -> C2=(3,3)
    fuel = bm.astype(np.float32) * 10.0
    # Use fuel=1.0 everywhere so ROS = 40.0 m/min exactly
    fuel[bm == 1] = 1.0
    ds = _chain_dataset(5, 6, burnable_mask=bm, fuel_kg_m2=fuel)

    def _run_once():
        state = _start_state_with_burning(ds, [(1, 1), (3, 1)])
        model = _chain_model(ros_m_per_min=40.0)
        model.initialize_run(state, ds)
        cutoff = np.full(state.shape, np.inf, dtype=np.float64)
        cutoff[1, 2] = 6.5  # after C1 arrival (5.0)
        cutoff[3, 2] = 3.5  # before C2 arrival (5.0)
        env = SpreadEnvironment(
            dataset=ds,
            grid=ds.grid,
            step=0,
            elapsed_minutes=0,
            weather_step=ds.weather.get_step(0),
            suppression_cutoff_minutes=cutoff,
            fuel_consumption_rate_kg_m2_per_min=0.01,
        )
        prop = model.propose_spread(state, env, np.random.default_rng(123))
        return prop, model._arrival_time.copy(), model._edge_progress.copy()

    p1, a1, e1 = _run_once()
    p2, a2, e2 = _run_once()

    assert bool(p1.proposed_ignitions[1, 2]) is True
    assert bool(p1.proposed_ignitions[1, 3]) is True  # allowed
    assert bool(p1.proposed_ignitions[3, 2]) is True
    assert bool(p1.proposed_ignitions[3, 3]) is False  # blocked
    assert np.all(e1[:, 1, 2] == 0.0)
    assert np.all(e1[:, 3, 2] == 0.0)
    assert np.array_equal(p1.proposed_ignitions, p2.proposed_ignitions)
    assert np.array_equal(a1, a2)
    assert np.array_equal(e1, e2)


# ---------------------------------------------------------------------------
# ISSUE 2: Adversarial A* vs Dijkstra numerical optimality & tie-breaking
# ---------------------------------------------------------------------------


def _make_trav(mask: np.ndarray, mult: np.ndarray) -> tuple[GridSpec, TraversabilityGrid]:
    rows, cols = mask.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
    )
    trav = TraversabilityGrid(
        traversable_mask=mask,
        cell_cost_multiplier=mult,
        block_reason_code=np.zeros((rows, cols), dtype=np.uint8),
        corner_cutting_rule=CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR,
        provenance_note="ADVERSARIAL_PATHFINDING_TEST",
    )
    return grid, trav


@pytest.mark.parametrize("delta_m", [2.0e-7, 2.0e-9])
def test_astar_and_dijkstra_prefer_true_lower_cost_below_1e6(delta_m: float) -> None:
    """Lower-cost route has MORE hops (8 vs 4) AND larger lex tuple, differing by < 1e-6 m.

    Old round(g, 6) bucketed both routes identically (700.000000) and wrongly returned
    the more expensive 4-waypoint upper route. With row 1 cols 1..2 blocked and strict
    orthogonal corner rules, zero diagonal shortcuts exist.
    """
    mask = np.zeros((3, 4), dtype=bool)
    mult = np.ones((3, 4), dtype=np.float64)
    upper = [(0, 0), (0, 1), (0, 2), (0, 3)]
    lower = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (1, 3), (0, 3)]
    for r, c in upper + lower:
        mask[r, c] = True

    lower_cost = 700.0
    # Upper cost = 100 + 100*(m1 + m2); solve so upper_cost = lower_cost + delta_m.
    m_up = 3.0 + delta_m / 200.0
    mult[0, 1] = m_up
    mult[0, 2] = m_up

    grid, trav = _make_trav(mask, mult)
    # Confirm old 6-decimal rounding collapses both route costs into the same bin.
    assert round(lower_cost, 6) == round(lower_cost + delta_m, 6)

    r_a = find_shortest_path((0, 0), (0, 3), trav, grid, travel_speed_m_s=4.0)
    r_d = compute_single_source_routes((0, 0), [(0, 3)], trav, grid, travel_speed_m_s=4.0)[(0, 3)]

    assert r_a is not None
    assert r_a.waypoints == tuple(lower)
    assert r_d.waypoints == tuple(lower)
    assert r_a.total_weighted_cost_m == pytest.approx(lower_cost, abs=1e-12)
    assert r_a.total_weighted_cost_m == r_d.total_weighted_cost_m


def test_equal_cost_different_lengths_prefers_fewer_waypoints() -> None:
    """Exact equal cost (600.0 m): 3-waypoint route beats 7-waypoint route deterministically."""
    mask = np.zeros((3, 3), dtype=bool)
    mult = np.ones((3, 3), dtype=np.float64)
    for rc in ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2)):
        mask[rc] = True
    mult[0, 1] = 5.0  # short: (0,0)->(0,1)->(0,2) = 300 + 300 = 600.0 exact
    # long:  (0,0)->(1,0)->(2,0)->(2,1)->(2,2)->(1,2)->(0,2) = 6 * 100 = 600.0 exact
    grid, trav = _make_trav(mask, mult)
    r_a = find_shortest_path((0, 0), (0, 2), trav, grid, travel_speed_m_s=4.0)
    r_d = compute_single_source_routes((0, 0), [(0, 2)], trav, grid, travel_speed_m_s=4.0)[(0, 2)]
    assert r_a is not None
    assert r_a.total_weighted_cost_m == 600.0
    assert r_d.total_weighted_cost_m == 600.0
    assert r_a.waypoints == ((0, 0), (0, 1), (0, 2))
    assert r_d.waypoints == ((0, 0), (0, 1), (0, 2))


def test_equal_cost_equal_length_and_traversal_order_invariance() -> None:
    """Identical cost & hop count resolves identically across A*, Dijkstra, and 6 direction orders."""
    mask = np.zeros((5, 5), dtype=bool)
    mult = np.ones((5, 5), dtype=np.float64)
    # Two symmetric exact-equal routes S=(2,0) -> G=(2,4):
    #   Upper: (2,0)->(1,1)->(1,2)->(1,3)->(2,4)  (lex smaller!)
    #   Lower: (2,0)->(3,1)->(3,2)->(3,3)->(2,4)  (lex larger!)
    # Middle row blocked so both routes have exact same 2*diag + 2*card multiset.
    for rc in (
        (2, 0), (2, 4),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
    ):
        mask[rc] = True
    # Wait: (1,0)-(2,0)-(1,1) allows diagonal (2,0)->(1,1) since (1,0) & (2,1) must be open?
    # Let's open (2,1) and (2,3) while keeping (2,2) blocked!
    mask[2, 1] = True
    mask[2, 3] = True
    mask[2, 2] = False
    grid, trav = _make_trav(mask, mult)

    expected_wp = ((2, 0), (1, 1), (1, 2), (1, 3), (2, 4))
    dir_perms = [
        _DIRECTIONS_8,
        tuple(reversed(_DIRECTIONS_8)),
        _DIRECTIONS_8[2:] + _DIRECTIONS_8[:2],
        _DIRECTIONS_8[4:] + _DIRECTIONS_8[:4],
        _DIRECTIONS_8[5:] + _DIRECTIONS_8[:5],
        _DIRECTIONS_8[::2] + _DIRECTIONS_8[1::2],
    ]
    for dirs in dir_perms:
        r_a = find_shortest_path(
            (2, 0), (2, 4), trav, grid, travel_speed_m_s=4.0, neighbor_directions=dirs
        )
        r_d = compute_single_source_routes(
            (2, 0), [(2, 4)], trav, grid, travel_speed_m_s=4.0, neighbor_directions=dirs
        )[(2, 4)]
        assert r_a is not None
        assert r_a.waypoints == expected_wp
        assert r_d.waypoints == expected_wp
        assert r_a.total_weighted_cost_m == r_d.total_weighted_cost_m


def test_close_terrain_multipliers_prefer_cheaper_across_direction_orders() -> None:
    """Close terrain multipliers (1.0 vs 1.0 + 1e-8) pick the lower-cost corridor every time."""
    mask = np.zeros((5, 5), dtype=bool)
    mult = np.ones((5, 5), dtype=np.float64)
    for rc in (
        (2, 0), (2, 1), (2, 3), (2, 4),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
    ):
        mask[rc] = True
    # Upper corridor is slightly more expensive by 1e-8 multiplier (~1e-6 m total!)
    mult[1, 2] = 1.0 + 1.0e-8
    grid, trav = _make_trav(mask, mult)
    expected_lower = ((2, 0), (3, 1), (3, 2), (3, 3), (2, 4))

    for dirs in (_DIRECTIONS_8, tuple(reversed(_DIRECTIONS_8)), _DIRECTIONS_8[3:] + _DIRECTIONS_8[:3]):
        r_a = find_shortest_path(
            (2, 0), (2, 4), trav, grid, travel_speed_m_s=4.0, neighbor_directions=dirs
        )
        r_d = compute_single_source_routes(
            (2, 0), [(2, 4)], trav, grid, travel_speed_m_s=4.0, neighbor_directions=dirs
        )[(2, 4)]
        assert r_a is not None
        assert r_a.waypoints == expected_lower
        assert r_d.waypoints == expected_lower
        assert r_a.total_weighted_cost_m == r_d.total_weighted_cost_m

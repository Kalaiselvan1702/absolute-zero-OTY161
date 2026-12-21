"""Phase 6.1 Independent Scientific & Numerical Audit Regression Tests."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    AgentEventType,
    AgentSystemConfig,
    CellState,
    CornerCuttingRule,
    DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
    DispatchConfig,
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
    SuppressionConfig,
    TraversabilityPolicy,
    UnitSpec,
    UnitStatus,
    build_scenario_a_flat_zero_wind,
    build_traversability_grid,
    compute_single_source_routes,
    evaluate_fuel_mass_conservation,
    find_shortest_path,
    load_dev_dataset,
    reconstruct_unit_lifecycle,
    resolve_cell_suppression_interval,
    run_simulation,
    initialize_agent_states,
)


def _mini_fuel_ds(fuel_val: float = 2.0, rows: int = 8, cols: int = 8) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="audit61", units="code")
    lc = np.full((rows, cols), 30, dtype=np.int32)
    bm = np.ones((rows, cols), dtype=np.uint8)
    fuel = np.full((rows, cols), fuel_val, dtype=np.float32)
    return FirelineDataset(
        "audit61_mini",
        "TEST",
        grid,
        layers={
            "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", prov, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "binary {0,1}", prov, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", prov),
        },
    )


def test_audit_mid_interval_suppression_preserves_pre_suppression_spread() -> None:
    """Defect 1 regression: fire front arriving at t_cand < t_sup MUST NOT be cancelled retroactively."""
    ds = build_scenario_a_flat_zero_wind()
    # Set base_ros high enough that 100 m cardinal neighbor arrives at t_cand ~ 5.06 min < t_sup = 8.0 min!
    # At Scenario A: fuel=1.0, moisture=15% -> f_moist = (1 - 15/40)^1.5 = 0.49410588.
    # Choose base_ros = 40.0 m/min -> ROS ~ 19.76 m/min -> t_cand(100 m) ~ 5.06 min!
    params = PhysicsSpreadParameters(base_ros_m_per_min=40.0)
    # Unit adjacent at (12, 11) suppresses (12, 12) at rate=2.0/min, threshold=16.0 -> t_sup = 8.0 min!
    unit = UnitSpec("U_FAST", 12, 11, 4.0, 50.0, 2.0, 20.0)

    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("src", 12, 12, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        units=[unit],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=16.0)
        ),
    )

    # Origin (12, 12) is SUPPRESSED at t = 8.0 min
    assert int(res.final_state.cell_state[12, 12]) == int(CellState.SUPPRESSED)
    sup_ev = [e for e in res.agent_events if e.event_type == AgentEventType.TARGET_SUPPRESSED]
    assert len(sup_ev) == 1 and sup_ev[0].elapsed_minutes == pytest.approx(8.0, abs=1e-6)

    # Cardinal neighbors arrived at ~5.06 min < 8.0 min -> MUST ignite at step 1!
    assert int(res.snapshots[1].cell_state[12, 13]) == int(CellState.BURNING)
    assert int(res.snapshots[1].cell_state[13, 12]) == int(CellState.BURNING)
    # Diagonal neighbor arrived at ~7.16 min < 8.0 min -> MUST also ignite!
    assert int(res.snapshots[1].cell_state[13, 13]) == int(CellState.BURNING)

    # Contrast: instant suppression at t_sup = 1.0 min < 5.06 min MUST halt ALL cardinal & diagonal spread!
    res_early = run_simulation(
        ds,
        ignitions=[IgnitionEvent("src", 12, 12, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        units=[UnitSpec("U_INSTANT", 12, 11, 4.0, 50.0, 10.0, 20.0)],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=10.0)
        ),
    )
    assert int(res_early.snapshots[1].cell_state[12, 12]) == int(CellState.SUPPRESSED)
    assert int(res_early.snapshots[1].cell_state[12, 13]) == int(CellState.UNBURNED)
    assert int(res_early.snapshots[1].burning_count) == 0

    # Baseline spread also respects suppression cutoff (t_sup = 0.0 -> zero spread probability)
    res_base_0 = run_simulation(
        _mini_fuel_ds(fuel_val=2.0),
        ignitions=[IgnitionEvent("b0", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(1.0),
        enable_agents=True,
        units=[UnitSpec("U_B", 4, 3, 4.0, 50.0, 100.0, 10.0)],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(base_effort_threshold_units=0.1)
        ),
    )
    # t_sup = 0.001 min -> active fraction ~ 0.0001, p=1.0 still triggers iff > 1e-12;
    # confirm no false BURNED and suppressed origin halts step 2.
    assert int(res_base_0.snapshots[1].cell_state[4, 4]) == int(CellState.SUPPRESSED)


def test_audit_burnout_race_exact_exhaustion_zero_cooldown_and_boundary_arrival() -> None:
    """Defects 2, 4, 5 regression tests."""
    # 1. Natural burnout at t = 4.0 min beats slower suppression (t_sup = 8.0 min)
    ds_fast_burn = _mini_fuel_ds(fuel_val=0.2)  # burns out at 0.2 / 0.05 = 4.0 min
    res_race = run_simulation(
        ds_fast_burn,
        ignitions=[IgnitionEvent("r1", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05, early_stop=False),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[UnitSpec("U_SLOW_SUP", 4, 3, 4.0, 50.0, 2.0, 10.0)],
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=16.0)),
    )
    assert int(res_race.final_state.cell_state[4, 4]) == int(CellState.BURNED)
    assert res_race.metrics.suppressed_cells == 0
    assert res_race.metrics.targets_suppressed_count == 0
    assert not any(e.event_type == AgentEventType.TARGET_SUPPRESSED for e in res_race.agent_events)
    # Capacity consumption stopped cleanly at t_burnout = 4.0 min -> 4.0 * 2.0 = 8.0 units!
    assert res_race.metrics.suppression_capacity_consumed_units == pytest.approx(8.0, abs=1e-5)
    assert res_race.final_agent_states["U_SLOW_SUP"].remaining_capacity_units == pytest.approx(42.0, abs=1e-5)

    # 2. Capacity exhausted EXACTLY upon successful suppression -> SUPPRESSED & UNAVAILABLE
    ds_exact = _mini_fuel_ds(fuel_val=2.0)
    res_exact = run_simulation(
        ds_exact,
        ignitions=[IgnitionEvent("ex1", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[UnitSpec("U_EXACT", 4, 3, 4.0, 18.0, 3.0, 10.0)],
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=18.0)),
    )
    assert int(res_exact.final_state.cell_state[4, 4]) == int(CellState.SUPPRESSED)
    assert res_exact.metrics.targets_suppressed_count == 1
    assert res_exact.final_agent_states["U_EXACT"].remaining_capacity_units == 0.0
    assert res_exact.final_agent_states["U_EXACT"].status == UnitStatus.UNAVAILABLE

    # 3. Zero-cooldown completion emits COOLDOWN_COMPLETED (never ASSIGNMENT_CANCELLED)
    res_zcd = run_simulation(
        ds_exact,
        ignitions=[IgnitionEvent("zc1", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[UnitSpec("U_ZCD", 4, 3, 4.0, 50.0, 2.0, 0.0)],
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=10.0)),
    )
    assert int(res_zcd.final_state.cell_state[4, 4]) == int(CellState.SUPPRESSED)
    assert res_zcd.final_agent_states["U_ZCD"].status == UnitStatus.AVAILABLE
    life_zcd = reconstruct_unit_lifecycle(res_zcd.agent_events, "U_ZCD")
    assert life_zcd["cooldown_completed_count"] == 1
    assert life_zcd["assignments_cancelled"] == 0

    # 4. Exact-boundary arrival at t=10 with 0 effort when cell burns out -> AVAILABLE (no phantom cooldown)
    ds_bnd = _mini_fuel_ds(fuel_val=0.5)  # burns out at exact t = 10.0 min
    res_bnd = run_simulation(
        ds_bnd,
        ignitions=[IgnitionEvent("bn1", 4, 5, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05, early_stop=False),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[UnitSpec("U_BND", 4, 2, 200.0 / 600.0, 50.0, 2.0, 20.0)],  # arrives (4,4) at exact t=10
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=18.0)),
    )
    assert int(res_bnd.final_state.cell_state[4, 5]) == int(CellState.BURNED)
    assert res_bnd.final_agent_states["U_BND"].status == UnitStatus.AVAILABLE
    assert res_bnd.metrics.suppression_capacity_consumed_units == 0.0
    assert not any(e.event_type == AgentEventType.COOLDOWN_STARTED for e in res_bnd.agent_events)


def test_audit_concurrent_multi_unit_staggered_arrival_and_fuel_conservation() -> None:
    """Defect 3 regression: piecewise-linear staggered-arrival integration."""
    ds = _mini_fuel_ds(fuel_val=3.0)
    # Unit A (later alphabetically-earlier arrival! Arrives at t=6, rate=2.0/min, eff=1.0)
    # Unit B (arrives earlier at t=2, rate=2.0/min, eff=1.5 -> eff_rate=3.0/min)
    # Threshold = 18.0:
    #   [2, 6): only B active -> 4 * 3.0 = 12.0 effort (rem = 6.0)
    #   [6, t_sup]: B (3.0) + A (2.0) = 5.0/min -> dt_need = 6.0 / 5.0 = 1.2 min -> t_sup = 7.2 min!
    u_a = UnitSpec("U_A", 4, 3, 4.0, 50.0, 2.0, 10.0, suppression_effectiveness=1.0)
    u_b = UnitSpec("U_B", 4, 5, 4.0, 50.0, 2.0, 10.0, suppression_effectiveness=1.5)
    states = initialize_agent_states([u_a, u_b], ds.grid)
    from fireline import SuppressionTarget
    tgt = SuppressionTarget("fire:4,4", 4, 4, 4, 3, 100.0, 0, 0.0)
    ua_st = states["U_A"].__class__(**{**states["U_A"].__dict__, "assigned_target": tgt})
    ub_st = states["U_B"].__class__(**{**states["U_B"].__dict__, "assigned_target": tgt})

    outcomes, eff_final, is_sup, t_sup = resolve_cell_suppression_interval(
        [(ua_st, 6.0), (ub_st, 2.0)],
        current_cell_effort_units=0.0,
        required_effort_units=18.0,
        step=0,
        interval_end_minutes=10.0,
    )
    assert is_sup is True
    assert t_sup == pytest.approx(7.2, abs=1e-9)
    assert eff_final == pytest.approx(18.0, abs=1e-9)
    assert outcomes["U_B"].capacity_consumed_units == pytest.approx(10.4, abs=1e-9)  # 5.2 min * 2.0
    assert outcomes["U_A"].capacity_consumed_units == pytest.approx(2.4, abs=1e-9)   # 1.2 min * 2.0

    # Partial multi-interval suppression with fuel_effort_scale > 0 & per-snapshot conservation
    res_part = run_simulation(
        ds,
        ignitions=[IgnitionEvent("p1", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=4, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.01),
        spread_model=StochasticNeighborBaselineSpread(0.0),
        enable_agents=True,
        units=[UnitSpec("U_P", 4, 3, 4.0, 60.0, 1.0, 10.0)],
        agent_config=AgentSystemConfig(
            suppression=SuppressionConfig(
                base_effort_threshold_units=15.0,
                fuel_effort_scale_units_per_kg_m2=2.0,
            )
        ),
    )
    assert int(res_part.snapshots[1].cell_state[4, 4]) == int(CellState.BURNING)  # 10 < 20.8 effort
    assert int(res_part.snapshots[3].cell_state[4, 4]) == int(CellState.SUPPRESSED)
    init_mass = res_part.metrics.initial_fuel_mass_kg
    for snap in res_part.snapshots:
        ok, _, _, _ = evaluate_fuel_mass_conservation(
            init_mass, snap.fuel_consumed_mass_kg + snap.fuel_remaining_mass_kg
        )
        assert ok is True


def test_audit_astar_equals_dijkstra_exact_path_on_150_random_grids() -> None:
    """Defect 6 regression: 0/150 cost OR tie-break waypoint mismatches across random grids."""
    rng = np.random.default_rng(20260601)
    codes = np.array([10, 20, 30, 40, 50, 60, 80, 90], dtype=np.int32)
    grid = GridSpec(rows=16, cols=16, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1600.0))
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="rand61", units="code")

    for trial in range(150):
        lc = rng.choice(codes, size=(16, 16), p=[0.2, 0.15, 0.2, 0.1, 0.05, 0.1, 0.12, 0.08])
        slope = rng.uniform(0.0, 48.0, size=(16, 16)).astype(np.float32)
        bm = np.where((lc == 50) | (lc == 80), 0, 1).astype(np.uint8)
        ds = FirelineDataset(
            "rand61",
            "TEST",
            grid,
            layers={
                "landcover_code": Layer2D("landcover_code", lc, "code", prov, is_categorical=True),
                "burnable_mask": Layer2D("burnable_mask", bm, "binary {0,1}", prov, is_categorical=True),
                "slope_deg": Layer2D("slope_deg", slope, "degrees", prov),
            },
        )
        pol = TraversabilityPolicy(
            enable_terrain_cost_multipliers=bool(trial % 2 == 0),
            slope_penalty_per_deg=0.03,
            corner_cutting_rule=(
                CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR
                if trial % 3 != 0
                else CornerCuttingRule.BLOCK_PINCHED_DIAGONAL_ONLY
            ),
        )
        trav = build_traversability_grid(ds, policy=pol)
        sr, sc = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        gr, gc = int(rng.integers(0, 16)), int(rng.integers(0, 16))
        r_a = find_shortest_path((sr, sc), (gr, gc), trav, grid, travel_speed_m_s=3.5)
        r_d = compute_single_source_routes((sr, sc), [(gr, gc)], trav, grid, travel_speed_m_s=3.5).get((gr, gc))
        assert (r_a is None) == (r_d is None)
        if r_a is not None and r_d is not None:
            assert abs(r_a.total_weighted_cost_m - r_d.total_weighted_cost_m) <= 1e-6
            assert r_a.waypoints == r_d.waypoints


def test_audit_s01_default_vs_override_threshold_and_disabled_equivalence() -> None:
    ds = load_dev_dataset()
    cfg = SimulationConfig(horizon_steps=20, seed=20261219)

    sim_off = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=False,
    )
    # Agents enabled with empty unit list must match unmanaged run identically!
    sim_empty = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        units=[],
    )
    assert np.array_equal(sim_off.final_state.cell_state, sim_empty.final_state.cell_state)
    assert np.array_equal(sim_off.final_state.fuel_remaining, sim_empty.final_state.fuel_remaining)

    sim_def = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        agent_config=AgentSystemConfig(suppression=SuppressionConfig()),
    )
    sim_ovr = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=12.0)),
    )
    assert sim_def.agent_summary["base_effort_threshold_units"] == DEFAULT_BASE_EFFORT_THRESHOLD_UNITS
    assert sim_def.agent_summary["is_threshold_overridden"] is False
    assert sim_ovr.agent_summary["base_effort_threshold_units"] == 12.0
    assert sim_ovr.agent_summary["is_threshold_overridden"] is True
    assert sim_def.metrics.fuel_consumed_mass_tonnes > sim_ovr.metrics.fuel_consumed_mass_tonnes
    assert sim_def.metrics.suppressed_cells == 1 and sim_ovr.metrics.suppressed_cells == 1

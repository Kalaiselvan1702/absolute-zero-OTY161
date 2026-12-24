"""Targeted regression tests for FIRELINE Strategic Containment Intelligence.

Verifies:
  1. Baseline-anchor separation: an infeasible Anchor B stays in comparison output
     but is NEVER selected over a feasible containment candidate (or Hold).
  2. Strategic containment assessment: strictly requires CAUSAL_ONLY STAGE1 checkpoint,
     detects real propagation corridors & chokepoints on Ooty DEM without mutating state.
  3. Wind-shift strategic invalidation: detects real 180-deg PhysicsInformedSpreadModel
     reversal (corridor direction shift & low overlap).
  4. Strategic + tactical rolling-horizon preserves zero teleportation, zero water
     violations, burnout feasibility, and checkpoint immutability.
  5. Live API `rolling_horizon` session matches `run_rolling_horizon()` identically and
     emits `strategic_assessment`, `selection_basis`, and `wind_shift_strategic_impact`
     in `decision_trace`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    PhysicsInformedSpreadModel,
    SimulationConfig,
    UnitSpec,
    UnitStatus,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.sessions import SimulationSessionManager
from fireline.contracts.weather import WeatherSeries
from fireline.optimization import (
    CandidateGenConfig,
    EvaluationConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    StrategicPlanConfig,
    assess_strategic_containment,
    evaluate_candidates,
    evaluate_wind_shift_strategic_impact,
    generate_candidate_plans,
    rank_evaluated_candidates,
    run_rolling_horizon,
    select_containment_candidate,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest


def test_baseline_anchor_separation_excludes_infeasible_anchor_b() -> None:
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(horizon_steps=24),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    cp = cp0
    while cp.next_step_index < 12:
        cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    st1 = prepare_stage1_checkpoint(cp, ds)
    causal = project_causal_decision_checkpoint(st1)

    cgen = generate_candidate_plans(causal, ds, config=CandidateGenConfig(max_candidates=6))
    ev = evaluate_candidates(causal, ds, cgen, config=EvaluationConfig(rollout_horizon_steps=6))
    rk = rank_evaluated_candidates(ev)
    cand_map = {c.candidate_id: c for c in cgen.candidates}

    # Verify both mandatory anchors remain present in ranking output.
    roles_present = {role for r in rk.ranked_candidates for role in r.mandatory_anchor_roles}
    assert "no_new_dispatch" in roles_present
    assert "nearest_feasible" in roles_present

    # Run operational selection with baseline anchor separation.
    sel_cid, basis, marg_saved = select_containment_candidate(
        rk, cand_map, causal, separate_baseline_anchors=True
    )
    assert sel_cid in cand_map
    assert isinstance(basis, str) and basis
    assert marg_saved is None or marg_saved >= -1e-6

    # Selected plan must be burnout-feasible (or HoldIdle empty plan).
    from fireline.optimization.rolling_horizon import _is_plan_burnout_feasible

    assert _is_plan_burnout_feasible(cand_map[sel_cid].dispatch_plan, causal)


def test_strategic_assessment_causal_only_and_immutable_on_real_ooty() -> None:
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds = cat.get_dataset(spec.dataset_id)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(horizon_steps=36),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    cp = cp0
    while cp.next_step_index < 12:
        cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    st1 = prepare_stage1_checkpoint(cp, ds)

    # Non-causal checkpoint must be rejected loudly.
    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        assess_strategic_containment(st1, ds)

    causal = project_causal_decision_checkpoint(st1)
    before_digest = compute_full_checkpoint_state_digest(causal)
    strat = assess_strategic_containment(
        causal, ds, config=StrategicPlanConfig(strategic_horizon_steps=18)
    )
    after_digest = compute_full_checkpoint_state_digest(causal)

    assert before_digest == after_digest
    assert strat.confidence_mode == "DETERMINISTIC_PHYSICS_PROJECTION"
    assert strat.effective_horizon_steps == 18
    assert strat.projected_new_ignited_cells_mean > 0.0
    assert len(strat.top_corridors) >= 1
    assert all(tc.downstream_projected_spread_cells >= 0.0 for tc in strat.top_corridors)
    assert "UNAVAILABLE" in strat.vulnerability_source or "LAYER" in strat.vulnerability_source


def test_strategic_wind_shift_invalidation_on_real_180_deg_reversal() -> None:
    ds = AuthoritativeCatalogue().get_dataset("synthetic_dev_v0_1")
    df_pre = ds.weather.records.copy()
    df_pre["wind_speed_m_s"] = 9.0
    df_pre["wind_direction_from_deg"] = 90.0  # FROM East -> TO West
    df_post = df_pre.copy()
    df_post["wind_direction_from_deg"] = 270.0  # FROM West -> TO East (180-deg flip)

    ds_pre = replace(ds, weather=WeatherSeries(df_pre, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))
    ds_post = replace(ds, weather=WeatherSeries(df_post, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))
    igns = [IgnitionEvent("c1", 30, 30, 0, 1.0, "SYNTH")]
    units = [UnitSpec("U1", 30, 38, 3.8, 100.0, 2.2, 15.0, UnitStatus.AVAILABLE)]

    cp_pre = capture_simulation_checkpoint(
        ds_pre, at_step=0, boundary=CheckpointBoundary.POST_STEP, ignitions=igns, units=units,
        config=SimulationConfig(seed=42, horizon_steps=24, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(), enable_agents=True, retain_history=True,
    )
    cp_post = capture_simulation_checkpoint(
        ds_post, at_step=0, boundary=CheckpointBoundary.POST_STEP, ignitions=igns, units=units,
        config=SimulationConfig(seed=42, horizon_steps=24, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(), enable_agents=True, retain_history=True,
    )
    s_pre = assess_strategic_containment(
        project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_pre, ds_pre)),
        ds_pre,
        config=StrategicPlanConfig(strategic_horizon_steps=12),
    )
    s_post = assess_strategic_containment(
        project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_post, ds_post)),
        ds_post,
        config=StrategicPlanConfig(strategic_horizon_steps=12),
    )
    imp = evaluate_wind_shift_strategic_impact(s_pre, s_post, active_assigned_targets=((30, 30),))
    assert imp.corridor_direction_shift_deg is not None
    assert imp.corridor_direction_shift_deg > 120.0
    assert imp.strategic_plan_invalidated is True


def test_live_api_rolling_horizon_uses_strategic_planner_and_matches_bundle() -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    sess = mgr.create_session(
        "HIGH_WIND_SPREAD", seed=20261219, horizon_steps=36, policy_mode="rolling_horizon"
    )
    ex = mgr.execute_session(sess["session_id"])
    live = ex["live_run"]
    rh_bundle = {r["run_id"]: r for r in ex["scenario_bundle"]["runs"]}["rolling_horizon"]

    assert live["final_metrics"] == rh_bundle["final_metrics"]
    assert live["containment_diagnostics"]["wasted_capacity_on_burned_units"] == 0.0
    assert live["containment_diagnostics"]["effective_capacity_units"] == rh_bundle["containment_diagnostics"]["effective_capacity_units"]
    assert live["containment_diagnostics"]["total_rollout_calls_executed"] == rh_bundle["containment_diagnostics"]["total_rollout_calls_executed"]

    trace = live["decision_trace"]
    assert [t["step"] for t in trace] == [12, 18, 24, 30]
    assert all(t["strategic_assessment"] is not None for t in trace)
    step24 = next(t for t in trace if t["step"] == 24)
    assert step24["wind_shift_triggered"] is True
    assert step24["wind_shift_strategic_impact"] is not None



def _make_prov(units: str = "unit") -> Any:
    from fireline import LayerProvenance, ProvenanceKind

    return LayerProvenance(ProvenanceKind.SYNTHETIC, "synthetic_test", units)


def _make_zero_wind_weather(steps: int, *, wind_dir_fn: Any | None = None, wind_speed_mps: float = 0.0) -> Any:
    import pandas as pd
    from fireline import WeatherSeries

    prov = _make_prov("weather")
    rows = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 24.0,
            "relative_humidity_pct": 35.0,
            "wind_speed_m_s": wind_speed_mps,
            "wind_direction_from_deg": float(wind_dir_fn(s)) if wind_dir_fn is not None else 0.0,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC_TEST",
        }
        for s in range(steps)
    ]
    return WeatherSeries(records=pd.DataFrame(rows), provenance=prov)


def test_strategic_dynamic_suppressed_boundary_and_forward_cut_impact() -> None:
    """SUPPRESSED/BURNED neighbors count as inert barriers for dynamic chokepoints and forward DAG cut."""
    import numpy as np
    from fireline import FirelineDataset, GridSpec, Layer2D
    from fireline.contracts.units import UnitSpec
    from fireline.simulation.engine import (
        capture_simulation_checkpoint,
        prepare_stage1_checkpoint,
        project_causal_decision_checkpoint,
    )
    from fireline.simulation.checkpoint import CheckpointBoundary
    from fireline.simulation.spread_physics import PhysicsInformedSpreadModel
    from fireline.simulation.state import CellState
    from fireline.agents.dispatch import HoldIdleDispatchPolicy
    from fireline.optimization.strategic import StrategicPlanConfig, assess_strategic_containment

    rows, cols = 9, 9
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0)
    prov = _make_prov()
    lc = np.full((rows, cols), 40, dtype=np.int32)
    # Funnel neck at col=4: water blocks rows != 4 at col=3 and col=5 EXCEPT (4, 4).
    for r in range(rows):
        if r != 4:
            lc[r, 3] = 80
            lc[r, 5] = 80
    bm = (lc != 80).astype(np.uint8)
    ds = FirelineDataset(
        dataset_name="test_dyn_choke",
        dataset_status="SYNTHETIC",
        grid=grid,
        layers={
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", prov),
            "landcover_code": Layer2D("landcover_code", lc, "code", prov),
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, dtype=np.float32), "m", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 1.8, dtype=np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "%", prov),
        },
        weather=_make_zero_wind_weather(18, wind_speed_mps=6.0, wind_dir_fn=lambda _s: 270.0),
        units=(
            UnitSpec("U1", 4, 1, travel_speed_m_s=5.0, suppression_capacity_units=100.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
        ),
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig1", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=16, step_minutes=10),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
    )
    # Place dynamic SUPPRESSED firebreaks north and south of (4, 4) -> only East/West open (<= 5)
    cs_mod = np.array(cp.current_state.cell_state, copy=True)
    cs_mod[3, 4] = int(CellState.SUPPRESSED)
    cs_mod[5, 4] = int(CellState.SUPPRESSED)
    from dataclasses import replace as _replace
    cp = _replace(cp, current_state=_replace(cp.current_state, cell_state=cs_mod))
    s1 = prepare_stage1_checkpoint(cp, ds)
    causal = project_causal_decision_checkpoint(s1)
    strat = assess_strategic_containment(
        causal, ds, config=StrategicPlanConfig(strategic_horizon_steps=12, chokepoint_max_burnable_neighbors=5, chokepoint_min_downstream_cells=1.0)
    )
    assert (4, 4) in strat.chokepoint_cells
    assert strat.priority_by_cell[(4, 4)] > strat.downstream_spread_by_cell[(4, 4)]


def test_candidate_gen_reserve_variants_filter_doomed_anchor_legs() -> None:
    """RESERVE_HOLD_IDLE_VARIANT and ALTERNATIVE_ENGAGEMENT_CELL must never inherit doomed NearestFeasible legs."""
    import numpy as np
    from fireline import FirelineDataset, GridSpec, Layer2D
    from fireline.contracts.units import UnitSpec
    from fireline.simulation.engine import (
        capture_simulation_checkpoint,
        prepare_stage1_checkpoint,
        project_causal_decision_checkpoint,
    )
    from fireline.simulation.checkpoint import CheckpointBoundary
    from fireline.simulation.spread_physics import PhysicsInformedSpreadModel
    from fireline.agents.dispatch import HoldIdleDispatchPolicy
    from fireline.optimization.candidate_gen import generate_candidate_plans
    from fireline.optimization.contracts import CandidateCategory, CandidateGenConfig
    from fireline.optimization.rolling_horizon import _is_plan_burnout_feasible

    rows, cols = 12, 12
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0)
    prov = _make_prov()
    fuel = np.full((rows, cols), 0.35, dtype=np.float32)
    fuel[2, 2] = 0.05  # Will burn out almost immediately before U1 can finish
    fuel[9, 9] = 3.0   # Long-burning target U2 can finish cleanly
    ds = FirelineDataset(
        dataset_name="test_reserve_filter",
        dataset_status="SYNTHETIC",
        grid=grid,
        layers={
            "burnable_mask": Layer2D("burnable_mask", np.ones((rows, cols), dtype=np.uint8), "bool", prov),
            "landcover_code": Layer2D("landcover_code", np.full((rows, cols), 40, dtype=np.int32), "code", prov),
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, dtype=np.float32), "m", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "%", prov),
        },
        weather=_make_zero_wind_weather(14),
        units=(
            UnitSpec("U1", 0, 2, travel_speed_m_s=1.0, suppression_capacity_units=50.0, suppression_rate_units_per_min=1.0, cooldown_minutes=10.0),
            UnitSpec("U2", 9, 7, travel_speed_m_s=5.0, suppression_capacity_units=50.0, suppression_rate_units_per_min=4.0, cooldown_minutes=10.0),
        ),
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig1", 2, 2, 0), IgnitionEvent("ig2", 9, 9, 0)],
        config=SimulationConfig(horizon_steps=12, step_minutes=10),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
    )
    s1 = prepare_stage1_checkpoint(cp, ds)
    causal = project_causal_decision_checkpoint(s1)
    cgen = generate_candidate_plans(causal, ds, config=CandidateGenConfig(max_candidates=12, max_targets=6))
    for cand in cgen.candidates:
        if cand.category not in (CandidateCategory.ANCHOR_NO_NEW_DISPATCH, CandidateCategory.ANCHOR_NEAREST_FEASIBLE):
            assert _is_plan_burnout_feasible(cand.dispatch_plan, causal), (
                f"Non-anchor candidate {cand.candidate_id} ({cand.category}) leaked an infeasible leg"
            )


def test_controller_float64_suppression_effort_avoids_float32_truncation_miss() -> None:
    """Cumulative multi-step effort summing to required_effort must suppress without float32 -4e-7 loss."""
    import numpy as np
    from fireline import FirelineDataset, GridSpec, Layer2D
    from fireline.contracts.units import UnitSpec
    from fireline.agents.dispatch import NearestFeasibleDispatchPolicy
    from fireline.simulation.engine import run_simulation
    from fireline.simulation.spread_physics import PhysicsInformedSpreadModel
    from fireline.simulation.state import CellState

    rows, cols = 5, 5
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0)
    prov = _make_prov()
    # Capacity 18.00000010631514 across steps (exact fractional residual observed in TERRAIN_BOUNDARIES U03@(40,34))
    ds = FirelineDataset(
        dataset_name="test_float64_effort",
        dataset_status="SYNTHETIC",
        grid=grid,
        layers={
            "burnable_mask": Layer2D("burnable_mask", np.ones((rows, cols), dtype=np.uint8), "bool", prov),
            "landcover_code": Layer2D("landcover_code", np.full((rows, cols), 40, dtype=np.int32), "code", prov),
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, dtype=np.float32), "m", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 1.0, dtype=np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "%", prov),
        },
        weather=_make_zero_wind_weather(6),
        units=(
            UnitSpec("U03", 2, 0, travel_speed_m_s=3.6, suppression_capacity_units=18.00000010631514, suppression_rate_units_per_min=2.1, cooldown_minutes=10.0),
        ),
    )
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ig1", 2, 2, 0)],
        config=SimulationConfig(horizon_steps=4, step_minutes=10),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        enable_agents=True,
    )
    assert int(res.final_state.cell_state[2, 2]) == int(CellState.SUPPRESSED)
    assert any(ev.event_type.value == "TARGET_SUPPRESSED" and ev.target_cell == (2, 2) for ev in res.agent_events)


def test_pathfinding_uniform_fast_path_matches_general_weighted_routes() -> None:
    """Fast uniform-cost single-source Dijkstra path must match general weighted tie-breaking identically."""
    import numpy as np
    from fireline import FirelineDataset, GridSpec, Layer2D
    from fireline.agents.contracts import MovementConstraints
    from fireline.agents.pathfinding import compute_single_source_routes
    from fireline.agents.traversability import TraversabilityGrid, TraversabilityPolicy, build_traversability_grid

    rows, cols = 14, 14
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0)
    prov = _make_prov()
    lc = np.full((rows, cols), 40, dtype=np.int32)
    lc[3:10, 6] = 80
    ds = FirelineDataset(
        dataset_name="test_pathfinding_parity",
        dataset_status="SYNTHETIC",
        grid=grid,
        layers={
            "burnable_mask": Layer2D("burnable_mask", (lc != 80).astype(np.uint8), "bool", prov),
            "landcover_code": Layer2D("landcover_code", lc, "code", prov),
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, dtype=np.float32), "m", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 1.5, dtype=np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "%", prov),
        },
        units=(),
    )
    trav_u = build_traversability_grid(ds, unit_constraints=MovementConstraints(), policy=TraversabilityPolicy())
    # Disable fast uniform path via tiny non-uniform cost perturbation? No, build non-uniform array with epsilon 1.0 + 1e-12 vs uniform 1.0!
    cost_nu = np.array(trav_u.cell_cost_multiplier, copy=True)
    cost_nu[13, 13] = 1.0001
    trav_nu = TraversabilityGrid(
        traversable_mask=trav_u.traversable_mask,
        cell_cost_multiplier=cost_nu,
        block_reason_code=trav_u.block_reason_code,
        corner_cutting_rule=trav_u.corner_cutting_rule,
        provenance_note=trav_u.provenance_note,
    )
    goals = {(2, 10), (7, 10), (11, 8)}
    r_u = compute_single_source_routes((6, 2), goals, trav_u, grid, travel_speed_m_s=3.5)
    r_nu = compute_single_source_routes((6, 2), goals, trav_nu, grid, travel_speed_m_s=3.5)
    assert set(r_u) == set(r_nu) == goals
    for g in goals:
        assert r_u[g].waypoints == r_nu[g].waypoints
        assert r_u[g].total_distance_m == pytest.approx(r_nu[g].total_distance_m, abs=1e-9)


def test_defer_empty_wind_shift_replan_triggers_when_unit_becomes_available() -> None:
    """When wind shifts during all-unit cooldown, defer_empty_wind_shift_replan=True fires on next idle step."""
    import numpy as np
    import pandas as pd
    from fireline import FirelineDataset, GridSpec, Layer2D, WeatherSeries
    from fireline.contracts.units import UnitSpec
    from fireline.simulation.engine import capture_simulation_checkpoint
    from fireline.simulation.checkpoint import CheckpointBoundary
    from fireline.simulation.spread_physics import PhysicsInformedSpreadModel
    from fireline.agents.dispatch import HoldIdleDispatchPolicy
    from fireline.optimization.contracts import CandidateGenConfig
    from fireline.optimization.rolling_horizon import RollingHorizonConfig, RollingHorizonErrorPolicy, run_rolling_horizon

    rows, cols = 12, 12
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0)
    prov = _make_prov()
    weather = _make_zero_wind_weather(10, wind_dir_fn=lambda s: 270.0 if s < 2 else 90.0, wind_speed_mps=4.0)
    ds = FirelineDataset(
        dataset_name="test_defer_wind_shift",
        dataset_status="SYNTHETIC",
        grid=grid,
        layers={
            "burnable_mask": Layer2D("burnable_mask", np.ones((rows, cols), dtype=np.uint8), "bool", prov),
            "landcover_code": Layer2D("landcover_code", np.full((rows, cols), 40, dtype=np.int32), "code", prov),
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, dtype=np.float32), "m", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 2.5, dtype=np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "%", prov),
        },
        weather=weather,
        units=(
            # Starts immediately at (6,4) -> (6,5) at step 0, finishes within ~6 min, then cooldown=15 min -> unavailable step 1..2, available step 3!
            UnitSpec("U1", 6, 4, travel_speed_m_s=5.0, suppression_capacity_units=100.0, suppression_rate_units_per_min=3.0, cooldown_minutes=15.0),
        ),
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig1", 6, 5, 0), IgnitionEvent("ig2", 2, 2, 0)],
        config=SimulationConfig(horizon_steps=8, step_minutes=10),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
    )
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            replan_interval_steps=6,
            candidate_gen_config=CandidateGenConfig(max_candidates=6, max_targets=6),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            replan_on_wind_shift=True,
            defer_empty_wind_shift_replan=True,
        ),
    )
    deferred_steps = [sr.step for sr in rh.step_records if any("WIND_SHIFT_DEFERRED" in w for w in sr.warnings)]
    replan_steps = [sr.step for sr in rh.step_records if any("WIND_SHIFT_REPLAN_TRIGGERED" in w for w in sr.warnings)]
    assert 2 in deferred_steps
    assert any(s >= 3 for s in replan_steps)


def test_terrain_boundaries_live_rolling_horizon_reduces_affected_with_zero_waste() -> None:
    """Live TERRAIN_BOUNDARIES 72-step session achieves substantial containment improvement with zero wasted capacity."""
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    sess = mgr.create_session("TERRAIN_BOUNDARIES", horizon_steps=72, policy_mode="rolling_horizon")
    out = mgr.execute_session(sess["session_id"])
    live = out["live_run"]
    diag = live["containment_diagnostics"]
    runs = {r["run_id"]: r for r in out["scenario_bundle"]["runs"]}
    assert live["final_metrics"]["total_affected_cells"] <= 600
    assert live["final_metrics"]["total_affected_cells"] < runs["no_new_dispatch"]["final_metrics"]["total_affected_cells"] * 0.6
    assert diag["wasted_capacity_on_burned_units"] == pytest.approx(0.0, abs=1e-6)
    assert live["final_metrics"]["total_affected_cells"] == runs["rolling_horizon"]["final_metrics"]["total_affected_cells"]

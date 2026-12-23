"""Regression tests for FIRELINE firefighting containment fixes (Stages 2–4).

Covers:
  1. Physical suppression invariants (zero re-ignition, edge progress cleared, early extinction).
  2. RiskAwareDispatchPolicy burnout-feasibility guard (rejects doomed cells & cuts wasted capacity).
  3. Wind-aligned head-fire targeting (180-deg wind flip flips chosen target).
  4. Anti-clustering penalty distributes available units across distinct threatening fronts.
  5. Phase 7.3 wind-shift replanning trigger (fires at step 24 on HIGH_WIND_SPREAD even off-stride).
  6. Live API session integration (`risk_aware_dispatch`, `rolling_horizon`, diagnostics in bundles).
  7. Backward compatibility for legacy HoldIdle/NearestFeasible and 7-arg custom policies.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    CheckpointBoundary,
    DispatchConfig,
    DispatchPlan,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    NearestFeasibleDispatchPolicy,
    RiskAwareDispatchConfig,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    TraversabilityPolicy,
    UnitSpec,
    UnitStatus,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    initialize_agent_states,
    run_simulation,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.sessions import SimulationSessionManager
from fireline.contracts.weather import WeatherSeries
from fireline.optimization import (
    CandidateGenConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)
from fireline.simulation.state import SimulationState

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTH_DIR = REPO_ROOT / "data" / "raw" / "synthetic_dev_v0_1"


def _load_synth_ds():
    return AuthoritativeCatalogue().get_dataset("synthetic_dev_v0_1")


def _make_dataset_with_constant_wind(wind_from_deg: float, wind_speed_m_s: float = 8.0):
    from dataclasses import replace

    ds = _load_synth_ds()
    assert ds.weather is not None
    df = ds.weather.records.copy()
    df["wind_direction_from_deg"] = float(wind_from_deg)
    df["wind_speed_m_s"] = float(wind_speed_m_s)
    new_weather = WeatherSeries(
        records=df,
        step_minutes=ds.weather.step_minutes,
        provenance=ds.weather.provenance,
    )
    return replace(ds, weather=new_weather)


def _wasted_and_effective_cap(cp) -> tuple[float, float]:
    cs = cp.current_state.cell_state
    eff = 0.0
    waste = 0.0
    assert cp.controller_snapshot is not None
    for st in cp.controller_snapshot.states.values():
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            if int(cs[r, c]) == int(CellState.SUPPRESSED):
                eff += cap
            elif int(cs[r, c]) == int(CellState.BURNED):
                waste += cap
    return eff, waste


def test_physical_suppression_extinguishes_early_attack_and_never_reignites() -> None:
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    res = run_simulation(
        ds,
        config=spec.make_sim_config(horizon_steps=24),
        spread_model=spec.make_spread_model(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        **spec.engine_kwargs(),
    )
    assert res.metrics.completion_reason.value == "EXTINGUISHED_NO_ACTIVE_FIRE"
    assert res.metrics.burning_cells == 0
    assert res.metrics.burned_cells == 0
    assert res.metrics.suppressed_cells >= 1

    # Verify zero SUPPRESSED -> BURNING transitions across all snapshots.
    prev = res.snapshots[0].cell_state
    for snap in res.snapshots[1:]:
        cur = snap.cell_state
        reignited = int(((prev == int(CellState.SUPPRESSED)) & (cur == int(CellState.BURNING))).sum())
        assert reignited == 0
        prev = cur


def test_risk_aware_rejects_doomed_burnout_cell() -> None:
    ds = _load_synth_ds()
    rows, cols = ds.grid.shape
    cs = np.zeros((rows, cols), dtype=np.uint8)
    cs[ds.burnable_mask.data != 0] = int(CellState.UNBURNED)
    fuel = np.zeros((rows, cols), dtype=np.float32)
    fuel[ds.burnable_mask.data != 0] = 1.5
    cs[25, 30] = int(CellState.BURNING)  # doomed cell (burns out in 2 min)
    cs[25, 35] = int(CellState.BURNING)  # healthy cell (burns out in 60 min)
    sim_state = SimulationState(
        step=5,
        elapsed_minutes=50,
        cell_state=cs,
        fuel_remaining=fuel,
        fuel_consumed=np.zeros((rows, cols), dtype=np.float32),
    )
    units = [UnitSpec("U_TEST", 25, 32, 3.5, 80.0, 2.0, 20.0, UnitStatus.AVAILABLE)]
    agents = initialize_agent_states(units, ds.grid)
    pol = RiskAwareDispatchPolicy(RiskAwareDispatchConfig(burnout_safety_margin_min=0.5))
    plan = pol.plan_dispatch(
        agents,
        sim_state,
        ds,
        step=5,
        elapsed_minutes=50.0,
        traversability_policy=TraversabilityPolicy(),
        required_effort_fn={(25, 30): 18.0, (25, 35): 18.0},
        burnout_elapsed_minutes_fn={(25, 30): 52.0, (25, 35): 110.0},
    )
    assert len(plan.decisions) == 1
    assert plan.decisions[0].target.fire_cell == (25, 35)
    rej_reasons = {r.fire_cell: r.reason for r in plan.rejections}
    assert rej_reasons.get((25, 30)) == "TARGET_BURNS_OUT_BEFORE_COMPLETION"


def test_risk_aware_flips_target_on_180_deg_wind_reversal() -> None:
    # Two equidistant burning cells at (25, 29) [WEST] and (25, 31) [EAST] from unit at (25, 30) —
    # wait, place unit south at (27, 30) and two burning cells at (25, 26) and (25, 34).
    # One side is blocked by already-burned cells on its opposite side? No: place unburned fuel
    # symmetrically and add a non-burnable edge? Even simpler: burnable cells surround BOTH,
    # Wait: wind vector alignment scores unburned neighbors downwind — if BOTH have symmetric
    # unburned Moore-8 neighbors, we break symmetry with water? No, place a small BURNED block
    # on the west of (25,26) and east of (25,34) so only the outward edge is unburned!
    #   - (25, 26) has unburned neighbors mainly to the WEST (outward).
    #   - (25, 34) has unburned neighbors mainly to the EAST (outward).
    # When wind blows FROM East (90°, TO West), (25, 26) is downwind head-fire.
    # When wind blows FROM West (270°, TO East), (25, 34) is downwind head-fire.
    ds_to_west = _make_dataset_with_constant_wind(wind_from_deg=90.0, wind_speed_m_s=10.0)
    ds_to_east = _make_dataset_with_constant_wind(wind_from_deg=270.0, wind_speed_m_s=10.0)
    rows, cols = ds_to_west.grid.shape
    cs = np.zeros((rows, cols), dtype=np.uint8)
    cs[ds_to_west.burnable_mask.data != 0] = int(CellState.UNBURNED)
    fuel = np.zeros((rows, cols), dtype=np.float32)
    fuel[ds_to_west.burnable_mask.data != 0] = 1.5

    west_fc = (25, 26)
    east_fc = (25, 34)
    # Mark interior corridor burned so west_fc spreads West and east_fc spreads East.
    cs[23:28, 27:34] = int(CellState.BURNED)
    fuel[cs == int(CellState.BURNED)] = 0.0
    cs[west_fc] = int(CellState.BURNING)
    cs[east_fc] = int(CellState.BURNING)
    sim_state = SimulationState(
        step=2,
        elapsed_minutes=20,
        cell_state=cs,
        fuel_remaining=fuel,
        fuel_consumed=np.zeros((rows, cols), dtype=np.float32),
    )
    units = [UnitSpec("U_MID", 22, 30, 3.5, 80.0, 2.0, 20.0, UnitStatus.AVAILABLE)]
    agents = initialize_agent_states(units, ds_to_west.grid)
    pol = RiskAwareDispatchPolicy()

    plan_west = pol.plan_dispatch(
        agents, sim_state, ds_to_west, step=2, elapsed_minutes=20.0, traversability_policy=TraversabilityPolicy()
    )
    plan_east = pol.plan_dispatch(
        agents, sim_state, ds_to_east, step=2, elapsed_minutes=20.0, traversability_policy=TraversabilityPolicy()
    )
    assert len(plan_west.decisions) == 1 and plan_west.decisions[0].target.fire_cell == west_fc
    assert len(plan_east.decisions) == 1 and plan_east.decisions[0].target.fire_cell == east_fc


def test_risk_aware_anti_clustering_spreads_units_across_fronts() -> None:
    ds = _make_dataset_with_constant_wind(wind_from_deg=270.0, wind_speed_m_s=2.0)
    rows, cols = ds.grid.shape
    cs = np.zeros((rows, cols), dtype=np.uint8)
    cs[ds.burnable_mask.data != 0] = int(CellState.UNBURNED)
    fuel = np.zeros((rows, cols), dtype=np.float32)
    fuel[ds.burnable_mask.data != 0] = 1.5

    # Front A has two adjacent burning cells; Front B is 10 cells south (equally risky).
    cs[20, 35] = int(CellState.BURNING)
    cs[21, 35] = int(CellState.BURNING)
    cs[32, 35] = int(CellState.BURNING)
    sim_state = SimulationState(
        step=2,
        elapsed_minutes=20,
        cell_state=cs,
        fuel_remaining=fuel,
        fuel_consumed=np.zeros((rows, cols), dtype=np.float32),
    )
    # Place both units near Front A so without anti-clustering both pick (20,35) & (21,35).
    units = [
        UnitSpec("U1", 20, 38, 3.5, 80.0, 2.0, 20.0, UnitStatus.AVAILABLE),
        UnitSpec("U2", 21, 38, 3.5, 80.0, 2.0, 20.0, UnitStatus.AVAILABLE),
    ]
    agents = initialize_agent_states(units, ds.grid)
    pol = RiskAwareDispatchPolicy(
        RiskAwareDispatchConfig(
            clustering_penalty=3.0,
            clustering_radius_cells=3,
            eta_penalty_per_min=0.05,
        )
    )
    plan = pol.plan_dispatch(
        agents, sim_state, ds, step=2, elapsed_minutes=20.0, traversability_policy=TraversabilityPolicy()
    )
    chosen = {d.target.fire_cell for d in plan.decisions}
    assert len(chosen) == 2
    assert (32, 35) in chosen


def test_risk_aware_reduces_wasted_capacity_on_high_wind_spread() -> None:
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(horizon_steps=48),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    cp12 = cp0
    while not cp12.completed and cp12.next_step_index < 12:
        cp12 = advance_checkpoint_one_step(cp12, ds, override_dispatch_policy=HoldIdleDispatchPolicy())

    cur_nf = cp12
    cur_ra = cp12
    while not cur_nf.completed:
        cur_nf = advance_checkpoint_one_step(cur_nf, ds, override_dispatch_policy=NearestFeasibleDispatchPolicy())
    while not cur_ra.completed:
        cur_ra = advance_checkpoint_one_step(cur_ra, ds, override_dispatch_policy=RiskAwareDispatchPolicy())

    _, waste_nf = _wasted_and_effective_cap(cur_nf)
    _, waste_ra = _wasted_and_effective_cap(cur_ra)
    assert waste_ra < waste_nf, f"Expected RiskAware waste ({waste_ra}) < NearestFeasible waste ({waste_nf})"


def test_rolling_horizon_triggers_wind_shift_replan_at_step_24() -> None:
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(horizon_steps=28),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    cp18 = cp0
    while not cp18.completed and cp18.next_step_index < 18:
        cp18 = advance_checkpoint_one_step(cp18, ds, override_dispatch_policy=HoldIdleDispatchPolicy())

    # Use replan_interval_steps=10 so step 24 is NOT on the periodic stride (18%10=8, 20%10=0, 24%10=4).
    rh_res = run_rolling_horizon(
        ds,
        initial_checkpoint=cp18,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            replan_interval_steps=10,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode="risk_aware",
            replan_on_wind_shift=True,
            wind_shift_angle_threshold_deg=35.0,
        ),
    )
    assert rh_res.wind_shift_replans_count >= 1
    ws_steps = [
        rec.step
        for rec in rh_res.step_records
        if any(w.startswith("WIND_SHIFT_REPLAN_TRIGGERED") for w in rec.warnings)
    ]
    assert 24 in ws_steps


def test_api_session_supports_rolling_horizon_and_risk_aware_modes() -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)

    s_ra = mgr.create_session("HIGH_WIND_SPREAD", horizon_steps=16, policy_mode="risk_aware_dispatch")
    out_ra = mgr.advance_session(s_ra["session_id"], steps=16)
    assert out_ra["completed"] is True
    assert "containment_diagnostics" in out_ra["live_run"]

    s_rh = mgr.create_session("HIGH_WIND_SPREAD", horizon_steps=16, policy_mode="rolling_horizon")
    out_rh = mgr.execute_session(s_rh["session_id"])
    assert out_rh["completed"] is True
    assert out_rh["live_run"]["containment_diagnostics"]["replan_count"] >= 1
    run_ids = [r["run_id"] for r in out_rh["scenario_bundle"]["runs"]]
    assert "rolling_horizon" in run_ids
    assert "risk_aware_dispatch" in run_ids
    assert "dispatch_from_checkpoint" in run_ids
    assert "no_new_dispatch" in run_ids
    assert "nearest_feasible" in run_ids


def test_legacy_7_arg_custom_dispatch_policy_remains_compatible() -> None:
    class LegacySevenArgPolicy:
        policy_name = "legacy_seven_arg"

        def plan_dispatch(
            self,
            agents,
            sim_state,
            dataset,
            *,
            step: int,
            elapsed_minutes: float,
            traversability_policy: TraversabilityPolicy,
            required_effort_fn: Mapping[tuple[int, int], float] | None = None,
        ) -> DispatchPlan:
            del agents, sim_state, dataset, step, elapsed_minutes, traversability_policy, required_effort_fn
            return DispatchPlan()

    ds = _load_synth_ds()
    res = run_simulation(
        ds,
        config=SimulationConfig(seed=42, horizon_steps=3, enable_agents=True),
        ignitions=[IgnitionEvent("ig", 25, 30, 0, 1.0, "SYNTH")],
        dispatch_policy=LegacySevenArgPolicy(),
    )
    assert res.metrics.steps_executed == 3


def test_live_rolling_horizon_execute_parity_and_decision_trace() -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    sess = mgr.create_session("HIGH_WIND_SPREAD", seed=20261219, horizon_steps=36, policy_mode="rolling_horizon")
    executed = mgr.execute_session(sess["session_id"])
    live = executed["live_run"]
    rh_bundle = {r["run_id"]: r for r in executed["scenario_bundle"]["runs"]}["rolling_horizon"]

    assert live["final_metrics"] == rh_bundle["final_metrics"]
    assert live["containment_diagnostics"]["effective_capacity_units"] == rh_bundle["containment_diagnostics"]["effective_capacity_units"]
    assert live["containment_diagnostics"]["wasted_capacity_on_burned_units"] == rh_bundle["containment_diagnostics"]["wasted_capacity_on_burned_units"]
    assert live["containment_diagnostics"]["replan_count"] == rh_bundle["containment_diagnostics"]["replan_count"]
    assert live["containment_diagnostics"]["wind_shift_replans_count"] == rh_bundle["containment_diagnostics"]["wind_shift_replans_count"]
    assert live["containment_diagnostics"]["total_rollout_calls_executed"] == rh_bundle["containment_diagnostics"]["total_rollout_calls_executed"]
    assert live["containment_diagnostics"]["total_rollout_calls_executed"] > 0

    trace = live["decision_trace"]
    assert [t["step"] for t in trace] == [12, 18, 24, 30]
    step24 = next(t for t in trace if t["step"] == 24)
    assert step24["wind_shift_triggered"] is True
    assert step24["wind_shift_angle_delta_deg"] >= 35.0
    assert live["containment_diagnostics"]["wasted_capacity_on_burned_units"] == 0.0
    assert live["containment_diagnostics"]["capacity_efficiency_pct"] == 100.0
    assert any(len(t["committed_dispatches"]) >= 1 for t in trace)
    assert trace[-1]["suppressed_cells_after"] >= 1


def test_phase72_candidate_gen_filters_doomed_solo_actions_and_keeps_anchors() -> None:
    from fireline import prepare_stage1_checkpoint
    from fireline.optimization import CandidateCategory, generate_candidate_plans

    ds = _load_synth_ds()
    # Two fires: (25, 30) burns out in ~20 min (doomed for a far unit or slow rate),
    # while (25, 35) is closer and finishable.
    # Actually place one unit at (25, 32) with rate=2.0/min, effort=18.0 -> needs 9 min suppression.
    # Fire A at (25, 25) is ~7 cells away (~1,400m @ 3.5 m/s = 6.7 min ETA -> finishes ~15.7 min).
    # Trigger burnout at step=0 with low fuel on (25, 25) or check at stage1 directly!
    units = [UnitSpec("U_ solo", 25, 33, 3.5, 80.0, 2.0, 20.0, UnitStatus.AVAILABLE)]
    igns = [
        IgnitionEvent("far_doomed", 25, 24, 0, 1.0, "SYNTH"),
        IgnitionEvent("near_ok", 25, 34, 0, 1.0, "SYNTH"),
    ]
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        units=units,
        config=SimulationConfig(seed=42, horizon_steps=12, enable_agents=True),
        enable_agents=True,
        retain_history=True,
    )
    # Advance 1 step so far_doomed has less remaining fuel, then test solo burnout filter on stage1.
    cp1 = advance_checkpoint_one_step(cp0, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    st1 = prepare_stage1_checkpoint(cp1, ds)
    bmap = st1.prepared_pre_dispatch.burnout_dict()
    rmap = st1.prepared_pre_dispatch.req_effort_dict()
    cgen = generate_candidate_plans(st1, ds)
    # Mandatory anchors always preserved.
    cats = {c.category for c in cgen.candidates}
    assert CandidateCategory.ANCHOR_NO_NEW_DISPATCH in cats
    assert CandidateCategory.ANCHOR_NEAREST_FEASIBLE in cats
    # Every NON-ANCHOR candidate action must be solo-burnout-feasible.
    for cand in cgen.candidates:
        if cand.is_mandatory_anchor:
            continue
        for dec in cand.dispatch_plan.decisions:
            fc = dec.target.fire_cell
            t_finish = (
                st1.prepared_pre_dispatch.elapsed_start
                + dec.route.estimated_travel_minutes
                + rmap[fc] / (2.0 * 1.0)
            )
            assert t_finish <= bmap[fc] - 0.05 + 1e-6


def test_api_supports_rolling_horizon_fixed_strategy_mode() -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    s_fixed = mgr.create_session(
        "HIGH_WIND_SPREAD", seed=20261219, horizon_steps=28, policy_mode="rolling_horizon_fixed"
    )
    out = mgr.execute_session(s_fixed["session_id"])
    assert out["completed"] is True
    assert out["policy_mode"] == "rolling_horizon_fixed"
    assert out["live_run"]["containment_diagnostics"]["wind_shift_replans_count"] == 0
    run_ids = [r["run_id"] for r in out["scenario_bundle"]["runs"]]
    assert "rolling_horizon" in run_ids
    assert "rolling_horizon_fixed" in run_ids
    assert "risk_aware_dispatch" in run_ids
    assert "dispatch_from_checkpoint" in run_ids

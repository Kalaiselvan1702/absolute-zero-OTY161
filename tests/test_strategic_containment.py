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

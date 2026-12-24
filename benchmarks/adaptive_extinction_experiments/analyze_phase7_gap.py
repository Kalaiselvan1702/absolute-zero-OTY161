"""Empirical Phase 7 Performance Gap Analyzer (Phase 8 Stage 1 — Read-Only Diagnostic).

Traces step-by-step execution of:
  - C_RiskAware_Static
  - D_Strategic_Tactical_RH
  - E_Adaptive_MultiAgent
from identical initial POST_STEP checkpoints (digest-verified) on the four
scenarios where E_Adaptive_MultiAgent trailed D_Strategic_Tactical_RH or
C_RiskAware_Static in Phase 7 benchmarks:
  1. HIGH_WIND_SPREAD (seed=20261219; 746 vs 709)
  2. PHYSICS_180DEG_WIND_REVERSAL (seed=20261219; 440 vs 435 / 432)
  3. RESOURCE_CONTAINMENT (seed=20261219; 557 vs 556)
  4. HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS (seeds 1001..1020; 958.5 vs 957.1)

Captures exact step-by-step replan triggers, cooldown intervals, wind-shift
timing, target selection, travel distances, suppression outcomes, and rollout
vs deterministic bipartite matching differences without modifying any `src/` file.

Outputs:
  - benchmarks/adaptive_extinction_experiments/results/phase7_gap_analysis.json
  - benchmarks/adaptive_extinction_experiments/results/phase7_gap_analysis.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fireline import (  # noqa: E402
    CellState,
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    PhysicsInformedSpreadModel,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    ExtinctionCoordinatorConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest  # noqa: E402

SEEDS_20: tuple[int, ...] = tuple(range(1001, 1021))


def _snapshot_agents(states: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for uid in sorted(states):
        u = states[uid]
        out[uid] = {
            "status": u.status.value,
            "pos": [int(u.position[0]), int(u.position[1])],
            "target": list(u.assigned_target.fire_cell) if u.assigned_target is not None else None,
            "eng": list(u.assigned_target.engagement_cell) if u.assigned_target is not None else None,
            "rem_cap": round(float(u.remaining_capacity_units), 2),
            "rem_cd_min": round(float(u.remaining_cooldown_minutes), 2),
            "travel_m": round(float(u.accumulated_travel_distance_m), 1),
        }
    return out


def _extract_step_agent_events(events: tuple[Any, ...], start_idx: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events[start_idx:]:
        etype = getattr(ev.event_type, "value", str(ev.event_type))
        if etype in (
            "ASSIGNMENT_CREATED",
            "UNIT_ARRIVED",
            "TARGET_SUPPRESSED",
            "ASSIGNMENT_CANCELLED",
            "UNIT_COOLDOWN_STARTED",
            "UNIT_COOLDOWN_ENDED",
            "UNIT_EXHAUSTED",
        ):
            out.append(
                {
                    "step": int(ev.step),
                    "type": etype,
                    "unit_id": ev.unit_id,
                    "target": list(ev.target_cell) if ev.target_cell is not None else None,
                    "meta": {
                        k: v
                        for k, v in (ev.metadata or {}).items()
                        if k in ("eta_minutes", "travel_distance_m", "reason", "capacity_consumed_units")
                    },
                }
            )
    return out


def _run_c_traced(cp_k: Any, ds: Any) -> dict[str, Any]:
    cur = cp_k
    policy = RiskAwareDispatchPolicy()
    steps_trace: list[dict[str, Any]] = []
    while not cur.completed:
        step_k = int(cur.next_step_index)
        burning_before = int(cur.current_state.burning_count)
        prev_ev_len = len(cur.agent_events)
        prev_states = cur.controller_snapshot.states if cur.controller_snapshot else {}
        avail_before = sorted(
            uid
            for uid, u in prev_states.items()
            if u.status == UnitStatus.AVAILABLE and u.remaining_cooldown_minutes <= 1e-9 and u.remaining_capacity_units > 1e-6
        )
        cd_before = {
            uid: round(float(u.remaining_cooldown_minutes), 1)
            for uid, u in prev_states.items()
            if u.remaining_cooldown_minutes > 1e-9 or u.status == UnitStatus.COOLDOWN
        }
        nxt = advance_checkpoint_one_step(cur, ds, override_dispatch_policy=policy)
        new_evs = _extract_step_agent_events(nxt.agent_events, prev_ev_len)
        dispatches = [e for e in new_evs if e["type"] == "ASSIGNMENT_CREATED"]
        suppressions = [e for e in new_evs if e["type"] == "TARGET_SUPPRESSED"]
        cancellations = [e for e in new_evs if e["type"] == "ASSIGNMENT_CANCELLED"]
        ws = (
            ds.weather.get_step(step_k)
            if ds.weather is not None and step_k in ds.weather.records["step"].values
            else None
        )
        steps_trace.append(
            {
                "step": step_k,
                "burning_before": burning_before,
                "burning_after": int(nxt.current_state.burning_count),
                "affected_after": int(
                    (
                        (nxt.current_state.cell_state == int(CellState.BURNING))
                        | (nxt.current_state.cell_state == int(CellState.BURNED))
                        | (nxt.current_state.cell_state == int(CellState.SUPPRESSED))
                    ).sum()
                ),
                "wind": (
                    {"from_deg": round(float(ws.wind_direction_from_deg), 1), "speed_m_s": round(float(ws.wind_speed_m_s), 2)}
                    if ws is not None
                    else None
                ),
                "avail_before": avail_before,
                "cooldown_before": cd_before,
                "dispatches": dispatches,
                "suppressions": suppressions,
                "cancellations": cancellations,
                "events": new_evs,
            }
        )
        cur = nxt
    cs = cur.current_state.cell_state
    states = cur.controller_snapshot.states if cur.controller_snapshot else {}
    return {
        "strategy": "C_RiskAware_Static",
        "final": _final_summary(cs, states, cur.completion_reason.value),
        "steps": steps_trace,
    }


def _final_summary(cs: np.ndarray, states: Any, reason: str) -> dict[str, Any]:
    burning = int((cs == int(CellState.BURNING)).sum())
    burned = int((cs == int(CellState.BURNED)).sum())
    suppressed = int((cs == int(CellState.SUPPRESSED)).sum())
    affected = burning + burned + suppressed
    travel = sum(float(u.accumulated_travel_distance_m) for u in states.values())
    eff = 0.0
    wasted = 0.0
    for u in states.values():
        for rec in u.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            if int(cs[r, c]) == int(CellState.SUPPRESSED):
                eff += float(rec.capacity_consumed_units)
            elif int(cs[r, c]) == int(CellState.BURNED):
                wasted += float(rec.capacity_consumed_units)
    return {
        "completion_reason": reason,
        "burning_cells": burning,
        "burned_cells": burned,
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "travel_distance_m": round(travel, 1),
        "effective_capacity": round(eff, 2),
        "wasted_capacity": round(wasted, 2),
    }


def _run_d_traced(
    cp_k: Any,
    ds: Any,
    *,
    stride: int,
    lookahead: int,
    max_cands: int,
    strat_h: int,
) -> dict[str, Any]:
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp_k,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=lookahead,
            replan_interval_steps=stride,
            candidate_gen_config=CandidateGenConfig(max_candidates=max_cands),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode="risk_aware",
            replan_on_wind_shift=True,
            strategic_layer_enabled=True,
            strategic_horizon_steps=strat_h,
            separate_baseline_anchors=True,
            retain_step_checkpoints=True,
            retain_step_optimization_artifacts=True,
        ),
    )
    sim = rh.simulation_result
    steps_trace = _extract_rh_trace(rh, ds)
    return {
        "strategy": "D_Strategic_Tactical_RH",
        "final": _final_summary(
            sim.final_state.cell_state,
            sim.final_agent_states,
            sim.metrics.completion_reason.value,
        ),
        "optimization_steps_executed": int(rh.optimization_steps_executed),
        "total_rollout_calls": int(rh.total_rollout_calls_executed),
        "wind_shift_replans": int(rh.wind_shift_replans_count),
        "steps": steps_trace,
    }


def _run_e_traced(
    cp_k: Any,
    ds: Any,
    *,
    stride: int,
    strat_h: int,
) -> dict[str, Any]:
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp_k,
        rolling_config=RollingHorizonConfig(
            adaptive_multi_agent_mode=True,
            replan_interval_steps=stride,
            strategic_layer_enabled=True,
            strategic_horizon_steps=strat_h,
            schedule_logistics=True,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            coordinator_config=ExtinctionCoordinatorConfig(
                replan_interval_steps=stride,
                strategic_layer_enabled=True,
                strategic_horizon_steps=strat_h,
                wind_shift_angle_threshold_deg=35.0,
                wind_shift_speed_delta_m_s=1.5,
                schedule_logistics=True,
            ),
            retain_step_checkpoints=True,
            retain_step_optimization_artifacts=True,
        ),
    )
    sim = rh.simulation_result
    steps_trace = _extract_rh_trace(rh, ds)
    return {
        "strategy": "E_Adaptive_MultiAgent",
        "final": _final_summary(
            sim.final_state.cell_state,
            sim.final_agent_states,
            sim.metrics.completion_reason.value,
        ),
        "optimization_steps_executed": int(rh.optimization_steps_executed),
        "total_rollout_calls": int(rh.total_rollout_calls_executed),
        "wind_shift_replans": int(rh.wind_shift_replans_count),
        "steps": steps_trace,
    }


def _extract_rh_trace(rh: Any, ds: Any) -> list[dict[str, Any]]:
    f_ckpts = rh.retained_factual_checkpoints
    arts = rh.retained_step_artifacts
    out: list[dict[str, Any]] = []
    for idx, sr in enumerate(rh.step_records):
        step_k = int(sr.step)
        pre_ckpt = f_ckpts[idx] if idx < len(f_ckpts) else None
        post_ckpt = f_ckpts[idx + 1] if (idx + 1) < len(f_ckpts) else None
        prev_ev_len = len(pre_ckpt.agent_events) if pre_ckpt is not None else 0
        new_evs = (
            _extract_step_agent_events(post_ckpt.agent_events, prev_ev_len)
            if post_ckpt is not None
            else []
        )
        states_before = (
            pre_ckpt.controller_snapshot.states
            if pre_ckpt is not None and pre_ckpt.controller_snapshot is not None
            else {}
        )
        avail_before = sorted(
            uid
            for uid, u in states_before.items()
            if u.status == UnitStatus.AVAILABLE
            and u.remaining_cooldown_minutes <= 1e-9
            and u.remaining_capacity_units > 1e-6
        )
        cd_before = {
            uid: round(float(u.remaining_cooldown_minutes), 1)
            for uid, u in states_before.items()
            if u.remaining_cooldown_minutes > 1e-9 or u.status == UnitStatus.COOLDOWN
        }
        ws = (
            ds.weather.get_step(step_k)
            if ds.weather is not None and step_k in ds.weather.records["step"].values
            else None
        )
        art = arts[idx] if idx < len(arts) else {}
        extra: dict[str, Any] = {}
        if "extinction_decision" in art and art["extinction_decision"] is not None:
            ed = art["extinction_decision"]
            ap = ed.get("assignment_plan", {})
            tp = ed.get("task_plan", {})
            extra["adaptive_assignments"] = [
                {
                    "uid": a["resource_id"],
                    "fc": a["fire_cell"],
                    "ec": a["engagement_cell"],
                    "eta_min": a["travel_eta_minutes"],
                    "dist_m": a["route_distance_m"],
                    "role": next(
                        (t["role"] for t in tp.get("tasks", []) if t["task_id"] == a["task_id"]),
                        None,
                    ),
                    "score": a["marginal_benefit_score"],
                    "saved": a["expected_spread_prevented_cells"],
                }
                for a in ap.get("assignments", [])
            ]
            extra["adaptive_unassigned"] = [
                {"uid": u["resource_id"], "reason": u["reason_code"]}
                for u in ap.get("unassigned_resources", [])
            ]
            extra["adaptive_top_tasks"] = [
                {
                    "fc": t["fire_cell"],
                    "role": t["role"],
                    "down": t["projected_downstream_spread_cells"],
                    "prio": t["priority_score"],
                    "req_cap": t["required_capacity_units"],
                    "feasible": t["feasible"],
                }
                for t in tp.get("tasks", [])[:6]
            ]
        if "ranking_result" in art and art["ranking_result"] is not None:
            rr = art["ranking_result"]
            cg = art.get("candidate_generation")
            cand_map = {c.candidate_id: c for c in cg.candidates} if cg is not None else {}
            extra["rh_ranked_top3"] = [
                {
                    "cid": rc.candidate_id,
                    "roles": list(rc.mandatory_anchor_roles),
                    "new_ha": round(float(rc.statistical_summary.new_ignited_area_ha.mean), 3),
                    "res_act_ha": round(float(rc.statistical_summary.final_active_burning_area_ha.mean), 3),
                    "travel_m": round(float(rc.statistical_summary.travel_distance_m.mean), 1)
                    if rc.statistical_summary.travel_distance_m
                    else 0.0,
                    "assignments": [
                        [d.unit_id, list(d.target.fire_cell), round(float(d.route.estimated_travel_minutes), 2)]
                        for d in cand_map[rc.candidate_id].dispatch_plan.decisions
                    ]
                    if rc.candidate_id in cand_map
                    else [],
                }
                for rc in rr.ranked_candidates[:4]
            ]

        post_cs = post_ckpt.current_state.cell_state if post_ckpt is not None else None
        out.append(
            {
                "step": step_k,
                "step_mode": sr.step_mode.value,
                "selection_basis": sr.selection_basis,
                "trigger_codes": list(sr.replan_trigger_codes),
                "terminal_status": sr.terminal_status.value if sr.terminal_status else None,
                "burning_before": int(sr.burning_cells_at_step_start),
                "burning_after": int(post_ckpt.current_state.burning_count) if post_ckpt else None,
                "affected_after": (
                    int(
                        (
                            (post_cs == int(CellState.BURNING))
                            | (post_cs == int(CellState.BURNED))
                            | (post_cs == int(CellState.SUPPRESSED))
                        ).sum()
                    )
                    if post_cs is not None
                    else None
                ),
                "wind": (
                    {"from_deg": round(float(ws.wind_direction_from_deg), 1), "speed_m_s": round(float(ws.wind_speed_m_s), 2)}
                    if ws is not None
                    else None
                ),
                "avail_before": avail_before,
                "cooldown_before": cd_before,
                "assigned_uids": list(sr.assigned_unit_ids),
                "assigned_targets": [list(t) for t in sr.assigned_targets],
                "rollouts": int(sr.rollout_calls_executed),
                "marg_saved_ha": sr.marginal_spread_saved_ha,
                "dispatches": [e for e in new_evs if e["type"] == "ASSIGNMENT_CREATED"],
                "suppressions": [e for e in new_evs if e["type"] == "TARGET_SUPPRESSED"],
                "cancellations": [e for e in new_evs if e["type"] == "ASSIGNMENT_CANCELLED"],
                "events": new_evs,
                **extra,
            }
        )
    return out


def _first_divergence(trace_a: list[dict[str, Any]], trace_b: list[dict[str, Any]]) -> dict[str, Any] | None:
    for sa, sb in zip(trace_a, trace_b):
        da = [(d["unit_id"], d["target"]) for d in sa["dispatches"]]
        db = [(d["unit_id"], d["target"]) for d in sb["dispatches"]]
        if da != db or sa["affected_after"] != sb["affected_after"]:
            return {
                "step": int(sa["step"]),
                "a_dispatches": sa["dispatches"],
                "b_dispatches": sb["dispatches"],
                "a_affected_after": sa["affected_after"],
                "b_affected_after": sb["affected_after"],
                "a_burning_after": sa["burning_after"],
                "b_burning_after": sb["burning_after"],
            }
    return None


def _summarize_trace_stats(traced: dict[str, Any]) -> dict[str, Any]:
    steps = traced["steps"]
    total_dispatches = sum(len(s["dispatches"]) for s in steps)
    total_suppressions = sum(len(s["suppressions"]) for s in steps)
    total_cancellations = sum(len(s["cancellations"]) for s in steps)
    idle_avail_steps = sum(
        1 for s in steps if len(s["avail_before"]) > 0 and len(s["dispatches"]) == 0
    )
    replan_steps = [
        s["step"]
        for s in steps
        if s.get("step_mode") in ("OPTIMIZED", "TRIVIAL_SINGLE_CANDIDATE")
        or (s.get("trigger_codes") and not any("HOLD_STEADY" in c for c in s["trigger_codes"]))
    ]
    stride_follow_dispatches = sum(
        len(s["dispatches"]) for s in steps if s.get("step_mode") == "STRIDE_FOLLOW_ON"
    )
    trigger_counts: Counter[str] = Counter()
    for s in steps:
        for c in s.get("trigger_codes", ()):
            trigger_counts[c.split("(")[0]] += 1
    mean_eta = []
    for s in steps:
        for d in s["dispatches"]:
            if "eta_minutes" in d.get("meta", {}):
                mean_eta.append(float(d["meta"]["eta_minutes"]))
    return {
        **traced["final"],
        "total_dispatches": total_dispatches,
        "stride_follow_on_dispatches": stride_follow_dispatches,
        "total_suppressions": total_suppressions,
        "total_cancellations": total_cancellations,
        "steps_with_idle_avail_unit_not_dispatched": idle_avail_steps,
        "mean_dispatch_eta_min": round(float(np.mean(mean_eta)), 2) if mean_eta else None,
        "replan_steps": replan_steps,
        "trigger_counts": dict(trigger_counts),
    }


def _build_curated_cp(cat: AuthoritativeCatalogue, scenario_id: str, seed: int) -> tuple[Any, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    eff_h = min(int(spec.horizon_steps), 72 if spec.dataset_id == "synthetic_dev_v0_1" else int(spec.horizon_steps))
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(seed=seed, horizon_steps=eff_h),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    while not cp.completed and cp.next_step_index < spec.checkpoint_step:
        cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    return cp, ds


def _build_wind_reversal_cp(cat: AuthoritativeCatalogue, seed: int) -> tuple[Any, Any]:
    ds = cat.get_dataset("synthetic_dev_v0_1")
    df = ds.weather.records.copy()
    df["wind_speed_m_s"] = 9.0
    df["wind_direction_from_deg"] = np.where(df["step"] < 12, 90.0, 270.0)
    ds_w = replace(ds, weather=WeatherSeries(df, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))
    units = (
        UnitSpec("U_EAST", 30, 39, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
        UnitSpec("U_WEST", 30, 21, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
    )
    igns = [IgnitionEvent("c1", 30, 30, 0, 1.0, "SYNTH_WIND_SHIFT")]
    cp = capture_simulation_checkpoint(
        ds_w,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        units=units,
        config=SimulationConfig(seed=seed, horizon_steps=32, snapshot_interval=1, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    while cp.next_step_index < 10:
        cp = advance_checkpoint_one_step(cp, ds_w, override_dispatch_policy=HoldIdleDispatchPolicy())
    return cp, ds_w


def _build_stochastic_crn_cp(cat: AuthoritativeCatalogue, seed: int) -> tuple[Any, Any]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=SimulationConfig(
            seed=seed,
            horizon_steps=28,
            snapshot_interval=1,
            allow_demonstration_scenarios=True,
            enable_agents=True,
        ),
        spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=0.22),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        step_indexed_crn=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    while cp.next_step_index < 8:
        cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    return cp, ds


def analyze_scenario_block(
    label: str,
    cp: Any,
    ds: Any,
    *,
    stride: int,
    lookahead: int,
    max_cands: int,
    strat_h: int,
) -> dict[str, Any]:
    cp_digest = compute_full_checkpoint_state_digest(cp)
    res_c = _run_c_traced(cp, ds)
    res_d = _run_d_traced(cp, ds, stride=stride, lookahead=lookahead, max_cands=max_cands, strat_h=strat_h)
    res_e = _run_e_traced(cp, ds, stride=stride, strat_h=strat_h)

    return {
        "scenario_id": label,
        "checkpoint_step": int(cp.next_step_index),
        "horizon_steps": int(cp.original_horizon_steps),
        "initial_cp_digest": cp_digest,
        "initial_burning": int(cp.current_state.burning_count),
        "summaries": {
            "C_RiskAware_Static": _summarize_trace_stats(res_c),
            "D_Strategic_Tactical_RH": _summarize_trace_stats(res_d),
            "E_Adaptive_MultiAgent": _summarize_trace_stats(res_e),
        },
        "first_divergence_E_vs_D": _first_divergence(res_e["steps"], res_d["steps"]),
        "first_divergence_E_vs_C": _first_divergence(res_e["steps"], res_c["steps"]),
        "traces": {
            "C_RiskAware_Static": res_c["steps"],
            "D_Strategic_Tactical_RH": res_d["steps"],
            "E_Adaptive_MultiAgent": res_e["steps"],
        },
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    seed0 = 20261219

    print("[analyze_phase7_gap] Running HIGH_WIND_SPREAD (seed=20261219)...", flush=True)
    cp_hw, ds_hw = _build_curated_cp(cat, "HIGH_WIND_SPREAD", seed0)
    hw_analysis = analyze_scenario_block("HIGH_WIND_SPREAD", cp_hw, ds_hw, stride=6, lookahead=6, max_cands=6, strat_h=18)

    print("[analyze_phase7_gap] Running PHYSICS_180DEG_WIND_REVERSAL (seed=20261219)...", flush=True)
    cp_wr, ds_wr = _build_wind_reversal_cp(cat, seed0)
    wr_analysis = analyze_scenario_block("PHYSICS_180DEG_WIND_REVERSAL", cp_wr, ds_wr, stride=10, lookahead=6, max_cands=6, strat_h=16)

    print("[analyze_phase7_gap] Running RESOURCE_CONTAINMENT (seed=20261219)...", flush=True)
    cp_rc, ds_rc = _build_curated_cp(cat, "RESOURCE_CONTAINMENT", seed0)
    rc_analysis = analyze_scenario_block("RESOURCE_CONTAINMENT", cp_rc, ds_rc, stride=6, lookahead=6, max_cands=6, strat_h=18)

    print("[analyze_phase7_gap] Running HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS...", flush=True)
    crn_per_seed: list[dict[str, Any]] = []
    worst_loss_block: dict[str, Any] | None = None
    worst_delta = -10**9
    for sd in SEEDS_20:
        cp_s, ds_s = _build_stochastic_crn_cp(cat, sd)
        blk = analyze_scenario_block(
            f"HIGH_WIND_SPREAD_STOCHASTIC_CRN_seed_{sd}",
            cp_s,
            ds_s,
            stride=6,
            lookahead=4,
            max_cands=4,
            strat_h=12,
        )
        sc = blk["summaries"]["C_RiskAware_Static"]
        sdd = blk["summaries"]["D_Strategic_Tactical_RH"]
        se = blk["summaries"]["E_Adaptive_MultiAgent"]
        delta_ed = se["affected_cells"] - sdd["affected_cells"]
        delta_ec = se["affected_cells"] - sc["affected_cells"]
        row = {
            "seed": sd,
            "C_affected": sc["affected_cells"],
            "D_affected": sdd["affected_cells"],
            "E_affected": se["affected_cells"],
            "delta_E_minus_D": delta_ed,
            "delta_E_minus_C": delta_ec,
            "C_dispatches": sc["total_dispatches"],
            "D_dispatches": sdd["total_dispatches"],
            "E_dispatches": se["total_dispatches"],
            "C_suppressions": sc["total_suppressions"],
            "D_suppressions": sdd["total_suppressions"],
            "E_suppressions": se["total_suppressions"],
            "C_travel_m": sc["travel_distance_m"],
            "D_travel_m": sdd["travel_distance_m"],
            "E_travel_m": se["travel_distance_m"],
            "E_replans": len(se["replan_steps"]),
            "D_stride_follow_dispatches": sdd["stride_follow_on_dispatches"],
            "first_div_E_vs_D_step": blk["first_divergence_E_vs_D"]["step"] if blk["first_divergence_E_vs_D"] else None,
        }
        crn_per_seed.append(row)
        if delta_ed > worst_delta:
            worst_delta = delta_ed
            worst_loss_block = blk

    crn_agg = {
        "n_seeds": len(SEEDS_20),
        "C_affected_mean": round(float(np.mean([r["C_affected"] for r in crn_per_seed])), 2),
        "D_affected_mean": round(float(np.mean([r["D_affected"] for r in crn_per_seed])), 2),
        "E_affected_mean": round(float(np.mean([r["E_affected"] for r in crn_per_seed])), 2),
        "E_mean_delta_vs_D": round(float(np.mean([r["delta_E_minus_D"] for r in crn_per_seed])), 2),
        "E_mean_delta_vs_C": round(float(np.mean([r["delta_E_minus_C"] for r in crn_per_seed])), 2),
        "E_dispatches_mean": round(float(np.mean([r["E_dispatches"] for r in crn_per_seed])), 2),
        "D_dispatches_mean": round(float(np.mean([r["D_dispatches"] for r in crn_per_seed])), 2),
        "C_dispatches_mean": round(float(np.mean([r["C_dispatches"] for r in crn_per_seed])), 2),
        "E_suppressions_mean": round(float(np.mean([r["E_suppressions"] for r in crn_per_seed])), 2),
        "D_suppressions_mean": round(float(np.mean([r["D_suppressions"] for r in crn_per_seed])), 2),
        "C_suppressions_mean": round(float(np.mean([r["C_suppressions"] for r in crn_per_seed])), 2),
        "E_travel_m_mean": round(float(np.mean([r["E_travel_m"] for r in crn_per_seed])), 1),
        "D_travel_m_mean": round(float(np.mean([r["D_travel_m"] for r in crn_per_seed])), 1),
        "C_travel_m_mean": round(float(np.mean([r["C_travel_m"] for r in crn_per_seed])), 1),
        "per_seed": crn_per_seed,
        "worst_loss_trace": worst_loss_block,
    }

    report_obj = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios": {
            "HIGH_WIND_SPREAD": hw_analysis,
            "PHYSICS_180DEG_WIND_REVERSAL": wr_analysis,
            "RESOURCE_CONTAINMENT": rc_analysis,
            "HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS": crn_agg,
        },
    }

    json_path = RESULTS_DIR / "phase7_gap_analysis.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report_obj, fh, indent=2)

    # Render concise Markdown evidence report
    md_lines: list[str] = [
        "# FIRELINE Phase 7 Empirical Performance Gap Analysis (§13)",
        "",
        f"- Generated UTC: `{report_obj['generated_utc']}`",
        "- Diagnostic scope: strictly read-only trace from identical `POST_STEP` checkpoints comparing `C_RiskAware_Static`, `D_Strategic_Tactical_RH`, and `E_Adaptive_MultiAgent`.",
        "",
    ]
    for sc_name, blk in (
        ("HIGH_WIND_SPREAD", hw_analysis),
        ("PHYSICS_180DEG_WIND_REVERSAL", wr_analysis),
        ("RESOURCE_CONTAINMENT", rc_analysis),
    ):
        md_lines.extend([
            f"## {sc_name} (`cp_step={blk['checkpoint_step']}`, `horizon={blk['horizon_steps']}`, `digest={blk['initial_cp_digest']}`)",
            "",
            "| Strategy | Affected | Burned | Supp | Rem Burn | Dispatches | Suppressions | Idle-Avail Steps | Mean ETA (m) | Travel (m) | Wasted Cap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for st_name in ("C_RiskAware_Static", "D_Strategic_Tactical_RH", "E_Adaptive_MultiAgent"):
            sm = blk["summaries"][st_name]
            md_lines.append(
                f"| `{st_name}` | {sm['affected_cells']} | {sm['burned_cells']} | {sm['suppressed_cells']} | "
                f"{sm['burning_cells']} | {sm['total_dispatches']} | {sm['total_suppressions']} | "
                f"{sm['steps_with_idle_avail_unit_not_dispatched']} | {sm['mean_dispatch_eta_min']} | "
                f"{sm['travel_distance_m']} | {sm['wasted_capacity']} |"
            )
        div_ed = blk["first_divergence_E_vs_D"]
        div_ec = blk["first_divergence_E_vs_C"]
        md_lines.append("")
        md_lines.append(f"- First divergence `E vs D`: `{div_ed}`")
        md_lines.append(f"- First divergence `E vs C`: `{div_ec}`")
        md_lines.append("")
        md_lines.append("### Step-by-Step Comparison (`D` vs `E`)")
        md_lines.append("")
        md_lines.append("| Step | Wind | D Mode / Triggers | D Dispatches | D Aff | E Mode / Triggers | E Dispatches | E Aff |")
        md_lines.append("|---:|---|---|---|---|---|---:|---|")
        for sd_step, se_step in zip(blk["traces"]["D_Strategic_Tactical_RH"], blk["traces"]["E_Adaptive_MultiAgent"]):
            w_str = f"{sd_step['wind']['from_deg']}deg/{sd_step['wind']['speed_m_s']}m/s" if sd_step["wind"] else "N/A"
            d_disp = "; ".join(f"{d['unit_id']}->{d['target']}({d['meta'].get('eta_minutes', '?')}m)" for d in sd_step["dispatches"]) or "-"
            e_disp = "; ".join(f"{d['unit_id']}->{d['target']}({d['meta'].get('eta_minutes', '?')}m)" for d in se_step["dispatches"]) or "-"
            d_mode = f"{sd_step['step_mode']} ({sd_step['selection_basis'] or ''})"
            e_mode = f"{se_step['step_mode']} {se_step['trigger_codes']}"
            md_lines.append(
                f"| {sd_step['step']} | {w_str} | `{d_mode}` | `{d_disp}` | {sd_step['affected_after']} | "
                f"`{e_mode}` | `{e_disp}` | {se_step['affected_after']} |"
            )
        md_lines.append("")

    md_lines.extend([
        "## HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS (Seeds 1001..1020)",
        "",
        f"- `C_RiskAware_Static` mean affected: **{crn_agg['C_affected_mean']}** (mean dispatches={crn_agg['C_dispatches_mean']}, suppressions={crn_agg['C_suppressions_mean']}, travel={crn_agg['C_travel_m_mean']} m)",
        f"- `D_Strategic_Tactical_RH` mean affected: **{crn_agg['D_affected_mean']}** (mean dispatches={crn_agg['D_dispatches_mean']}, suppressions={crn_agg['D_suppressions_mean']}, travel={crn_agg['D_travel_m_mean']} m)",
        f"- `E_Adaptive_MultiAgent` mean affected: **{crn_agg['E_affected_mean']}** (mean dispatches={crn_agg['E_dispatches_mean']}, suppressions={crn_agg['E_suppressions_mean']}, travel={crn_agg['E_travel_m_mean']} m)",
        f"- Mean delta `E - D`: **{crn_agg['E_mean_delta_vs_D']:+.2f}** cells; `E - C`: **{crn_agg['E_mean_delta_vs_C']:+.2f}** cells",
        "",
        "| Seed | C Aff | D Aff | E Aff | E-D | E-C | D Disp | E Disp | D Travel | E Travel | 1st Div Step |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in crn_per_seed:
        md_lines.append(
            f"| {r['seed']} | {r['C_affected']} | {r['D_affected']} | {r['E_affected']} | "
            f"{r['delta_E_minus_D']:+d} | {r['delta_E_minus_C']:+d} | {r['D_dispatches']} | "
            f"{r['E_dispatches']} | {r['D_travel_m']} | {r['E_travel_m']} | {r['first_div_E_vs_D_step']} |"
        )
    md_path = RESULTS_DIR / "phase7_gap_analysis.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    print(f"[analyze_phase7_gap] Wrote {json_path} and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

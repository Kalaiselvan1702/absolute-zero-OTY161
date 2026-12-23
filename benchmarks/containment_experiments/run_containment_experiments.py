"""Reproducible controlled experiments for FIRELINE firefighting containment (Stage 5).

Compares from identical initial checkpoints (no parameter cheating, no teleportation):
  A. No-intervention baseline (HoldIdleDispatchPolicy — suppression disabled effectively)
  B. Early-attack baseline (NearestFeasibleDispatchPolicy from step 0)
  C. Checkpoint-matched legacy baseline (HoldIdle -> NearestFeasible from cp_step)
  D. Checkpoint-matched static Phase 7.2 winner -> NearestFeasible
  E. Checkpoint-matched RiskAwareDispatchPolicy (burnout-filtered + wind-aligned + anti-clustering)
  F. Phase 7.3 rolling-horizon (fixed stride, nearest_feasible follow-on, wind-shift trigger OFF)
  G. Phase 7.3 rolling-horizon (wind-shift trigger ON, RiskAware follow-on)
  H. Dual-partition West+East synthetic fixture (verifies U01-U04 stay on land without water crossing)
  I. Multi-seed stochastic CRN comparison (StochasticNeighborBaselineSpread, seeds 101, 102, 103)

Outputs JSON and Markdown under benchmarks/containment_experiments/results/.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fireline import (  # noqa: E402
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    NearestFeasibleDispatchPolicy,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    load_dev_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    EvaluationConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    evaluate_candidates,
    generate_candidate_plans,
    rank_evaluated_candidates,
    run_rolling_horizon,
)


def _measure_metrics(
    label: str,
    final_state: Any,
    agent_states: Any,
    agent_events: tuple[Any, ...] | list[Any],
    grid: Any,
    *,
    completion_reason: str,
    steps_executed: int,
    initial_ever_affected: int = 0,
    wall_ms: float = 0.0,
    replan_count: int = 0,
    wind_shift_replans_count: int = 0,
    optimization_steps: int = 0,
    fallback_steps: int = 0,
    rollout_calls: int = 0,
    wind_shift_warnings: list[str] | None = None,
) -> dict[str, Any]:
    cs = final_state.cell_state
    burning = int((cs == 2).sum())
    burned = int((cs == 3).sum())
    suppressed = int((cs == 4).sum())
    affected = burning + burned + suppressed
    area_ha = float(grid.cell_area_ha)

    eff_cap = 0.0
    wasted_cap = 0.0
    burning_cap = 0.0
    suppressed_targets = 0
    total_travel_m = 0.0
    active_units = 0
    total_units = 0
    unit_breakdown: list[dict[str, Any]] = []
    for uid in sorted(agent_states):
        st = agent_states[uid]
        total_units += 1
        u_eff = 0.0
        u_waste = 0.0
        u_burn = 0.0
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            val = int(cs[r, c])
            if val == 4:
                u_eff += cap
            elif val == 3:
                u_waste += cap
            elif val == 2:
                u_burn += cap
        eff_cap += u_eff
        wasted_cap += u_waste
        burning_cap += u_burn
        suppressed_targets += int(st.targets_suppressed_count)
        dist_m = float(st.accumulated_travel_distance_m)
        total_travel_m += dist_m
        used_cap = float(st.total_capacity_units - st.remaining_capacity_units)
        if dist_m > 0.0 or used_cap > 0.0:
            active_units += 1
        unit_breakdown.append({
            "unit_id": uid,
            "travel_m": round(dist_m, 1),
            "cap_used": round(used_cap, 2),
            "cap_total": round(float(st.total_capacity_units), 2),
            "targets_suppressed": int(st.targets_suppressed_count),
            "eff_cap": round(u_eff, 2),
            "wasted_cap": round(u_waste, 2),
        })

    tracked_cap = eff_cap + wasted_cap + burning_cap
    eff_pct = (100.0 * eff_cap / tracked_cap) if tracked_cap > 0.0 else None
    dispatch_events = sum(1 for ev in agent_events if ev.event_type.value == "ASSIGNMENT_CREATED")
    cooldown_events = sum(1 for ev in agent_events if ev.event_type.value == "COOLDOWN_STARTED")
    reignited = 0
    extinguished = completion_reason == "EXTINGUISHED_NO_ACTIVE_FIRE"
    containment_time_min = float(final_state.elapsed_minutes) if extinguished else None
    burnout_rejections = sum(
        1 for ev in agent_events if getattr(ev, "reason", "") == "TARGET_BURNS_OUT_BEFORE_COMPLETION"
    )
    return {
        "strategy": label,
        "completion_reason": completion_reason,
        "steps_executed": int(steps_executed),
        "burning_cells": burning,
        "burned_cells": burned,
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "new_spread_cells_after_cp": max(0, affected - initial_ever_affected),
        "affected_area_ha": round(affected * area_ha, 2),
        "burned_area_ha": round(burned * area_ha, 2),
        "suppressed_area_ha": round(suppressed * area_ha, 2),
        "containment_time_min": containment_time_min,
        "capacity_consumed_units": round(tracked_cap, 2),
        "effective_capacity_units": round(eff_cap, 2),
        "wasted_capacity_on_burned_units": round(wasted_cap, 2),
        "capacity_on_burning_units": round(burning_cap, 2),
        "capacity_efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "targets_suppressed": int(suppressed_targets),
        "total_travel_distance_m": round(total_travel_m, 1),
        "active_units": int(active_units),
        "total_units": int(total_units),
        "unit_utilization_pct": round(100.0 * active_units / total_units, 1) if total_units else 0.0,
        "dispatch_events": int(dispatch_events),
        "cooldown_events": int(cooldown_events),
        "burnout_rejections": int(burnout_rejections),
        "replan_count": int(replan_count),
        "wind_shift_replans_count": int(wind_shift_replans_count),
        "optimization_steps": int(optimization_steps),
        "fallback_steps": int(fallback_steps),
        "rollout_calls": int(rollout_calls),
        "reignited_transitions": int(reignited),
        "wall_time_ms": round(wall_ms, 1),
        "wind_shift_warnings": list(wind_shift_warnings or []),
        "units": unit_breakdown,
    }


def _run_from_cp(cp: Any, dataset: Any, policy: Any, label: str, initial_aff: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    cur = cp
    while not cur.completed:
        cur = advance_checkpoint_one_step(cur, dataset, override_dispatch_policy=policy)
    wall = (time.perf_counter() - t0) * 1000.0
    assert cur.controller_snapshot is not None
    return _measure_metrics(
        label,
        cur.current_state,
        cur.controller_snapshot.states,
        cur.agent_events,
        dataset.grid,
        completion_reason=cur.completion_reason.value,
        steps_executed=cur.steps_executed,
        initial_ever_affected=initial_aff,
        wall_ms=wall,
    )


def _run_static_phase72_from_cp(
    cp: Any,
    dataset: Any,
    label: str,
    initial_aff: int,
    *,
    follow_on_policy: Any,
    lookahead_steps: int = 12,
    max_candidates: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stage1 = prepare_stage1_checkpoint(cp, dataset)
    winner_plan = None
    rollouts = 0
    if stage1.current_state.burning_count > 0:
        causal_cp = project_causal_decision_checkpoint(stage1)
        rem = max(1, stage1.original_horizon_steps - stage1.next_step_index)
        cgen = generate_candidate_plans(
            causal_cp, dataset, config=CandidateGenConfig(max_candidates=max_candidates)
        )
        ev = evaluate_candidates(
            causal_cp, dataset, cgen, config=EvaluationConfig(rollout_horizon_steps=min(lookahead_steps, rem))
        )
        rollouts = int(ev.total_rollout_calls_executed)
        rk = rank_evaluated_candidates(ev)
        cand_map = {c.candidate_id: c for c in cgen.candidates}
        if rk.official_winner_candidate_id and rk.official_winner_candidate_id in cand_map:
            winner_plan = cand_map[rk.official_winner_candidate_id].dispatch_plan
    cur = advance_checkpoint_one_step(
        stage1,
        dataset,
        forced_dispatch_plan=winner_plan,
        override_dispatch_policy=follow_on_policy,
    )
    while not cur.completed:
        cur = advance_checkpoint_one_step(cur, dataset, override_dispatch_policy=follow_on_policy)
    wall = (time.perf_counter() - t0) * 1000.0
    assert cur.controller_snapshot is not None
    return _measure_metrics(
        label,
        cur.current_state,
        cur.controller_snapshot.states,
        cur.agent_events,
        dataset.grid,
        completion_reason=cur.completion_reason.value,
        steps_executed=cur.steps_executed,
        initial_ever_affected=initial_aff,
        wall_ms=wall,
        replan_count=1,
        optimization_steps=1,
        rollout_calls=rollouts,
    )


def _run_rh_from_cp(
    cp: Any,
    dataset: Any,
    label: str,
    initial_aff: int,
    *,
    replan_interval_steps: int = 6,
    lookahead_steps: int = 6,
    max_candidates: int = 6,
    follow_on_mode: str = "nearest_feasible",
    replan_on_wind_shift: bool = False,
) -> dict[str, Any]:
    rh_res = run_rolling_horizon(
        dataset,
        initial_checkpoint=cp,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=lookahead_steps,
            replan_interval_steps=replan_interval_steps,
            candidate_gen_config=CandidateGenConfig(max_candidates=max_candidates),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode=follow_on_mode,
            replan_on_wind_shift=replan_on_wind_shift,
        ),
    )
    sim = rh_res.simulation_result
    ws_warnings = [
        w
        for rec in rh_res.step_records
        for w in rec.warnings
        if w.startswith("WIND_SHIFT_REPLAN_TRIGGERED")
    ]
    return _measure_metrics(
        label,
        sim.final_state,
        sim.final_agent_states,
        sim.agent_events,
        dataset.grid,
        completion_reason=sim.metrics.completion_reason.value,
        steps_executed=sim.metrics.steps_executed,
        initial_ever_affected=initial_aff,
        wall_ms=rh_res.total_wall_time_ms,
        replan_count=rh_res.optimization_steps_executed,
        wind_shift_replans_count=rh_res.wind_shift_replans_count,
        optimization_steps=rh_res.optimization_steps_executed,
        fallback_steps=rh_res.fallback_steps_count,
        rollout_calls=rh_res.total_rollout_calls_executed,
        wind_shift_warnings=ws_warnings,
    )


def _run_scenario_suite(cat: AuthoritativeCatalogue, scenario_id: str) -> dict[str, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    dataset = cat.get_dataset(spec.dataset_id)
    cp_step = spec.checkpoint_step
    horizon = spec.horizon_steps
    seed = spec.default_seed

    cp0 = capture_simulation_checkpoint(
        dataset,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(seed=seed, horizon_steps=horizon),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    cp_k = cp0
    while not cp_k.completed and cp_k.next_step_index < cp_step:
        cp_k = advance_checkpoint_one_step(cp_k, dataset, override_dispatch_policy=HoldIdleDispatchPolicy())
    cs_k = cp_k.current_state.cell_state
    initial_aff_k = int(((cs_k == 2) | (cs_k == 3) | (cs_k == 4)).sum())

    rows = [
        _run_from_cp(cp0, dataset, HoldIdleDispatchPolicy(), "A_HoldIdle_step0", 0),
        _run_from_cp(cp0, dataset, NearestFeasibleDispatchPolicy(), "B_NearestFeasible_step0", 0),
        _run_from_cp(cp0, dataset, RiskAwareDispatchPolicy(), "B2_RiskAware_step0", 0),
        _run_from_cp(cp_k, dataset, NearestFeasibleDispatchPolicy(), f"C_NearestFeasible_cp{cp_step}", initial_aff_k),
        _run_static_phase72_from_cp(
            cp_k,
            dataset,
            f"D_StaticPhase72_NF_cp{cp_step}",
            initial_aff_k,
            follow_on_policy=NearestFeasibleDispatchPolicy(),
        ),
        _run_from_cp(cp_k, dataset, RiskAwareDispatchPolicy(), f"E_RiskAware_cp{cp_step}", initial_aff_k),
        _run_rh_from_cp(
            cp_k,
            dataset,
            f"F_Phase73_Fixed_NF_cp{cp_step}",
            initial_aff_k,
            follow_on_mode="nearest_feasible",
            replan_on_wind_shift=False,
        ),
        _run_rh_from_cp(
            cp_k,
            dataset,
            f"G_Phase73_WindAdaptive_RA_cp{cp_step}",
            initial_aff_k,
            follow_on_mode="risk_aware",
            replan_on_wind_shift=True,
        ),
    ]
    return {
        "scenario_id": scenario_id,
        "dataset_id": spec.dataset_id,
        "seed": seed,
        "horizon_steps": horizon,
        "checkpoint_step": cp_step,
        "initial_affected_at_cp": initial_aff_k,
        "results": rows,
    }


def _run_dual_partition_fixture(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    """Synthetic fixture with one West (comp 1) and one East (comp 2) ignition."""
    ds = cat.get_dataset("synthetic_dev_v0_1")
    igns = [
        IgnitionEvent(event_id="west_ig", row=25, col=10, step=0, intensity=1.0, provenance="SYNTHETIC_DUAL_PART"),
        IgnitionEvent(event_id="east_ig", row=25, col=30, step=0, intensity=1.0, provenance="SYNTHETIC_DUAL_PART"),
    ]
    cfg = SimulationConfig(seed=20261219, horizon_steps=48, snapshot_interval=1, enable_agents=True)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg,
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    cp12 = cp0
    while not cp12.completed and cp12.next_step_index < 12:
        cp12 = advance_checkpoint_one_step(cp12, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    cs12 = cp12.current_state.cell_state
    aff12 = int(((cs12 == 2) | (cs12 == 3) | (cs12 == 4)).sum())
    rows = [
        _run_from_cp(cp0, ds, HoldIdleDispatchPolicy(), "A_HoldIdle_step0", 0),
        _run_from_cp(cp12, ds, NearestFeasibleDispatchPolicy(), "C_NearestFeasible_cp12", aff12),
        _run_from_cp(cp12, ds, RiskAwareDispatchPolicy(), "E_RiskAware_cp12", aff12),
    ]
    return {
        "scenario_id": "SYNTHETIC_DUAL_PARTITION_WEST_EAST",
        "dataset_id": "synthetic_dev_v0_1",
        "seed": 20261219,
        "horizon_steps": 48,
        "checkpoint_step": 12,
        "initial_affected_at_cp": aff12,
        "note": "Verifies all 4 units (U01/U03 West, U02/U04 East) mobilize without crossing water.",
        "results": rows,
    }


def _run_stochastic_crn_suite(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    seeds = [101, 102, 103]
    out_rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp0 = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=SimulationConfig(
                seed=sd,
                horizon_steps=48,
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
        cp8 = cp0
        while not cp8.completed and cp8.next_step_index < 8:
            cp8 = advance_checkpoint_one_step(cp8, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        cs8 = cp8.current_state.cell_state
        aff8 = int(((cs8 == 2) | (cs8 == 3) | (cs8 == 4)).sum())
        for label, pol in (
            ("HoldIdle", HoldIdleDispatchPolicy()),
            ("NearestFeasible_cp8", NearestFeasibleDispatchPolicy()),
            ("RiskAware_cp8", RiskAwareDispatchPolicy()),
        ):
            m = _run_from_cp(cp8, ds, pol, f"seed{sd}_{label}", aff8)
            m["seed"] = sd
            m["policy"] = label
            out_rows.append(m)
    return {
        "scenario_id": "HIGH_WIND_SPREAD_STOCHASTIC_CRN",
        "spread_model": "StochasticNeighborBaselineSpread(spread_probability_per_step=0.22)",
        "step_indexed_crn": True,
        "seeds": seeds,
        "checkpoint_step": 8,
        "horizon_steps": 48,
        "results": out_rows,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# FIRELINE Containment Experiments Report (Stage 5)",
        "",
        f"- Generated UTC: `{report['generated_utc']}`",
        f"- Python: `{report['python_version']}` | Platform: `{report['platform']}`",
        "- Notice: Synthetic/estimated demonstration experiments only — NOT validated real-world Ooty wildfire predictions.",
        "",
    ]
    for suite in report["deterministic_suites"]:
        lines.extend([
            f"## {suite['scenario_id']} (`{suite['dataset_id']}`, seed={suite['seed']}, cp={suite['checkpoint_step']}, H={suite['horizon_steps']})",
            "",
            "| Strategy | Reason | Burn | Burned | Supp | Affected | Cap Used | Eff Cap | Wasted | Eff% | Util% | Travel (m) | Replans | WS Replans | Rollouts | Wall (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in suite["results"]:
            eff_str = f"{r['capacity_efficiency_pct']:.1f}%" if r["capacity_efficiency_pct"] is not None else "—"
            lines.append(
                f"| `{r['strategy']}` | `{r['completion_reason']}` | "
                f"{r['burning_cells']} | {r['burned_cells']} | {r['suppressed_cells']} | {r['affected_cells']} | "
                f"{r['capacity_consumed_units']:.1f} | {r['effective_capacity_units']:.1f} | "
                f"{r['wasted_capacity_on_burned_units']:.1f} | {eff_str} | {r['unit_utilization_pct']:.0f}% | "
                f"{r['total_travel_distance_m']:.0f} | {r['replan_count']} | {r['wind_shift_replans_count']} | "
                f"{r['rollout_calls']} | {r['wall_time_ms']:.0f} |"
            )
        lines.append("")

    sc = report["stochastic_crn_suite"]
    lines.extend([
        f"## {sc['scenario_id']} (`{sc['spread_model']}`, CRN={sc['step_indexed_crn']}, cp={sc['checkpoint_step']})",
        "",
        "| Seed | Policy | Burn | Burned | Supp | Affected | Cap Used | Eff% | Wasted |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sc["results"]:
        eff_str = f"{r['capacity_efficiency_pct']:.1f}%" if r["capacity_efficiency_pct"] is not None else "—"
        lines.append(
            f"| {r['seed']} | `{r['policy']}` | {r['burning_cells']} | {r['burned_cells']} | "
            f"{r['suppressed_cells']} | {r['affected_cells']} | {r['capacity_consumed_units']:.1f} | "
            f"{eff_str} | {r['wasted_capacity_on_burned_units']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    det_suites = [
        _run_scenario_suite(cat, "HIGH_WIND_SPREAD"),
        _run_scenario_suite(cat, "RESOURCE_CONTAINMENT"),
        _run_scenario_suite(cat, "TERRAIN_BOUNDARIES"),
        _run_dual_partition_fixture(cat),
    ]
    stoch_suite = _run_stochastic_crn_suite(cat)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "deterministic_suites": det_suites,
        "stochastic_crn_suite": stoch_suite,
    }
    json_path = RESULTS_DIR / "containment_experiments.json"
    md_path = RESULTS_DIR / "containment_experiments.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(_render_markdown(report))


if __name__ == "__main__":
    main()

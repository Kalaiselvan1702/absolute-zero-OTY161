"""Controlled 2x2 factorial experiment for FIRELINE Phase 7.3 fair comparison.

Isolates the two effects strictly from identical initial POST_STEP checkpoints:
  Factor 1 (Follow-on stride policy):  nearest_feasible  vs  risk_aware
  Factor 2 (Wind-shift replanning):    False (fixed)     vs  True (wind-triggered)

Matrix:
  A. NearestFeasible + Fixed planning
  B. RiskAware       + Fixed planning
  C. NearestFeasible + Wind-triggered replanning
  D. RiskAware       + Wind-triggered replanning

Evaluates deterministic PhysicsInformedSpreadModel on:
  - HIGH_WIND_SPREAD     (stride=6 [on-stride at step 24] AND stride=10 [off-stride at step 24])
  - RESOURCE_CONTAINMENT (stride=6 AND stride=10)
  - TERRAIN_BOUNDARIES   (stride=6, real Ooty DEM/WorldCover, all 4 units connected)

And paired multi-seed StochasticNeighborBaselineSpread (CRN=True, seeds 101, 102, 103)
on HIGH_WIND_SPREAD weather (stride=10, cp=8, H=40).

Also validates live HTTP `/api/simulations/{id}/execute` parity against `run_rolling_horizon()`.
"""
from __future__ import annotations

import json
import platform
import sys
import threading
import time
import urllib.request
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
    NearestFeasibleDispatchPolicy,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.api.server import create_api_server  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)


def _extract_metrics(
    label: str,
    cell_state: np.ndarray,
    elapsed_minutes: float,
    agent_states: Any,
    agent_events: tuple[Any, ...] | list[Any],
    *,
    completion_reason: str,
    replan_count: int = 0,
    wind_shift_replans_count: int = 0,
    rollout_calls: int = 0,
    fallback_steps: int = 0,
    wall_ms: float = 0.0,
    wind_shift_steps: list[int] | None = None,
    decision_steps: list[int] | None = None,
    step_24_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    burning = int((cell_state == 2).sum())
    burned = int((cell_state == 3).sum())
    suppressed = int((cell_state == 4).sum())
    affected = burning + burned + suppressed

    eff_cap = 0.0
    wasted_cap = 0.0
    burning_cap = 0.0
    travel_m = 0.0
    targets_sup = 0
    for uid in sorted(agent_states):
        st = agent_states[uid]
        travel_m += float(st.accumulated_travel_distance_m)
        targets_sup += int(st.targets_suppressed_count)
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            val = int(cell_state[r, c])
            if val == 4:
                eff_cap += cap
            elif val == 3:
                wasted_cap += cap
            elif val == 2:
                burning_cap += cap

    total_cap = eff_cap + wasted_cap + burning_cap
    eff_pct = (100.0 * eff_cap / total_cap) if total_cap > 0.0 else None
    sup_actions = sum(1 for ev in agent_events if ev.event_type.value == "SUPPRESSION_APPLIED")
    dispatch_events = sum(1 for ev in agent_events if ev.event_type.value == "ASSIGNMENT_CREATED")
    cooldown_events = sum(1 for ev in agent_events if ev.event_type.value == "COOLDOWN_STARTED")
    extinguished = completion_reason == "EXTINGUISHED_NO_ACTIVE_FIRE"

    return {
        "cell": label,
        "completion_reason": completion_reason,
        "extinguished": extinguished,
        "containment_time_min": float(elapsed_minutes) if extinguished else None,
        "burning_cells": burning,
        "burned_cells": burned,
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "suppression_actions": int(sup_actions),
        "targets_suppressed": int(targets_sup),
        "dispatch_events": int(dispatch_events),
        "cooldown_events": int(cooldown_events),
        "total_capacity_used": round(total_cap, 2),
        "effective_capacity": round(eff_cap, 2),
        "wasted_capacity": round(wasted_cap, 2),
        "burning_capacity": round(burning_cap, 2),
        "efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "replan_count": int(replan_count),
        "wind_shift_replans_count": int(wind_shift_replans_count),
        "rollout_calls": int(rollout_calls),
        "fallback_steps": int(fallback_steps),
        "travel_distance_m": round(travel_m, 1),
        "wall_time_ms": round(wall_ms, 1),
        "wind_shift_steps": list(wind_shift_steps or []),
        "decision_steps": list(decision_steps or []),
        "step_24_decision": step_24_decision,
    }


def _run_standalone(cp: Any, dataset: Any, policy: Any, label: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    cur = cp
    while not cur.completed:
        cur = advance_checkpoint_one_step(cur, dataset, override_dispatch_policy=policy)
    wall = (time.perf_counter() - t0) * 1000.0
    assert cur.controller_snapshot is not None
    return _extract_metrics(
        label,
        cur.current_state.cell_state,
        float(cur.current_state.elapsed_minutes),
        cur.controller_snapshot.states,
        cur.agent_events,
        completion_reason=cur.completion_reason.value,
        wall_ms=wall,
    )


def _run_2x2_cell(
    cp: Any,
    dataset: Any,
    label: str,
    *,
    follow_on_mode: str,
    replan_on_wind_shift: bool,
    replan_interval_steps: int,
    lookahead_steps: int = 6,
    max_candidates: int = 6,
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
    ws_steps = [
        int(rec.step)
        for rec in rh_res.step_records
        if any(w.startswith("WIND_SHIFT_REPLAN_TRIGGERED") for w in rec.warnings)
    ]
    dec_steps = [
        int(rec.step)
        for rec in rh_res.step_records
        if rec.step_mode.value != "STRIDE_FOLLOW_ON"
    ]
    step24_info = None
    for rec in rh_res.step_records:
        if rec.step == 24:
            step24_info = {
                "step": 24,
                "step_mode": rec.step_mode.value,
                "selected_candidate_id": rec.selected_candidate_id,
                "assigned_unit_ids": list(rec.assigned_unit_ids),
                "assigned_targets": [list(t) for t in rec.assigned_targets],
                "warnings": list(rec.warnings),
            }
            break
    return _extract_metrics(
        label,
        sim.final_state.cell_state,
        float(sim.final_state.elapsed_minutes),
        sim.final_agent_states,
        sim.agent_events,
        completion_reason=sim.metrics.completion_reason.value,
        replan_count=rh_res.optimization_steps_executed,
        wind_shift_replans_count=rh_res.wind_shift_replans_count,
        rollout_calls=rh_res.total_rollout_calls_executed,
        fallback_steps=rh_res.fallback_steps_count,
        wall_ms=rh_res.total_wall_time_ms,
        wind_shift_steps=ws_steps,
        decision_steps=dec_steps,
        step_24_decision=step24_info,
    )


def _run_2x2_block(
    cat: AuthoritativeCatalogue,
    scenario_id: str,
    *,
    replan_interval_steps: int,
    lookahead_steps: int = 6,
    cp_override: int | None = None,
    horizon_override: int | None = None,
) -> dict[str, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    cp_step = spec.checkpoint_step if cp_override is None else cp_override
    horizon = spec.horizon_steps if horizon_override is None else horizon_override
    seed = spec.default_seed

    cp0 = capture_simulation_checkpoint(
        ds,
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
        cp_k = advance_checkpoint_one_step(cp_k, ds, override_dispatch_policy=HoldIdleDispatchPolicy())

    matrix = [
        _run_2x2_cell(
            cp_k, ds, "A_NF_Fixed",
            follow_on_mode="nearest_feasible", replan_on_wind_shift=False,
            replan_interval_steps=replan_interval_steps, lookahead_steps=lookahead_steps,
        ),
        _run_2x2_cell(
            cp_k, ds, "B_RA_Fixed",
            follow_on_mode="risk_aware", replan_on_wind_shift=False,
            replan_interval_steps=replan_interval_steps, lookahead_steps=lookahead_steps,
        ),
        _run_2x2_cell(
            cp_k, ds, "C_NF_WindTrig",
            follow_on_mode="nearest_feasible", replan_on_wind_shift=True,
            replan_interval_steps=replan_interval_steps, lookahead_steps=lookahead_steps,
        ),
        _run_2x2_cell(
            cp_k, ds, "D_RA_WindTrig",
            follow_on_mode="risk_aware", replan_on_wind_shift=True,
            replan_interval_steps=replan_interval_steps, lookahead_steps=lookahead_steps,
        ),
    ]
    refs = [
        _run_standalone(cp_k, ds, HoldIdleDispatchPolicy(), "REF_HoldIdle_cp"),
        _run_standalone(cp_k, ds, NearestFeasibleDispatchPolicy(), "REF_NearestFeasible_cp"),
        _run_standalone(cp_k, ds, RiskAwareDispatchPolicy(), "REF_RiskAware_cp"),
    ]
    return {
        "scenario_id": scenario_id,
        "dataset_id": spec.dataset_id,
        "seed": seed,
        "checkpoint_step": cp_step,
        "horizon_steps": horizon,
        "replan_interval_steps": replan_interval_steps,
        "lookahead_steps": lookahead_steps,
        "matrix_2x2": matrix,
        "reference_baselines": refs,
    }


def _run_stochastic_2x2(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    seeds = [101, 102, 103]
    cp_step = 8
    horizon = 36
    stride = 10
    lookahead = 4
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp0 = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=SimulationConfig(
                seed=sd,
                horizon_steps=horizon,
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
        cp_k = cp0
        while not cp_k.completed and cp_k.next_step_index < cp_step:
            cp_k = advance_checkpoint_one_step(cp_k, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        for label, mode, ws in (
            ("A_NF_Fixed", "nearest_feasible", False),
            ("B_RA_Fixed", "risk_aware", False),
            ("C_NF_WindTrig", "nearest_feasible", True),
            ("D_RA_WindTrig", "risk_aware", True),
        ):
            m = _run_2x2_cell(
                cp_k, ds, label,
                follow_on_mode=mode, replan_on_wind_shift=ws,
                replan_interval_steps=stride, lookahead_steps=lookahead, max_candidates=4,
            )
            m["seed"] = sd
            rows.append(m)
    return {
        "scenario_id": "HIGH_WIND_SPREAD_STOCHASTIC_CRN",
        "spread_model": "StochasticNeighborBaselineSpread(spread_probability_per_step=0.22)",
        "step_indexed_crn": True,
        "seeds": seeds,
        "checkpoint_step": cp_step,
        "horizon_steps": horizon,
        "replan_interval_steps": stride,
        "lookahead_steps": lookahead,
        "matrix_2x2": rows,
    }


def _http_json(base_url: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _validate_live_execute_parity() -> dict[str, Any]:
    """Validate `/api/simulations/{id}/execute` for policy_mode='rolling_horizon' vs run_rolling_horizon()."""
    server = create_api_server("127.0.0.1", 0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, created = _http_json(
            base,
            "POST",
            "/api/simulations",
            {"scenario_id": "HIGH_WIND_SPREAD", "seed": 20261219, "horizon_steps": 36, "policy_mode": "rolling_horizon"},
        )
        assert code == 201
        sid = created["session_id"]
        code, executed = _http_json(base, "POST", f"/api/simulations/{sid}/execute", {})
        assert code == 200
        live = executed["live_run"]
        bundle_runs = {r["run_id"]: r for r in executed["scenario_bundle"]["runs"]}
        rh_bundle = bundle_runs["rolling_horizon"]

        live_m = live["final_metrics"]
        rh_m = rh_bundle["final_metrics"]
        live_d = live.get("containment_diagnostics", {})
        rh_d = rh_bundle.get("containment_diagnostics", {})
        exact_match = (
            live_m["burning_cells"] == rh_m["burning_cells"]
            and live_m["burned_cells"] == rh_m["burned_cells"]
            and live_m["suppressed_cells"] == rh_m["suppressed_cells"]
            and live_m["suppression_capacity_consumed_units"] == rh_m["suppression_capacity_consumed_units"]
            and live_d.get("effective_capacity_units") == rh_d.get("effective_capacity_units")
            and live_d.get("wasted_capacity_on_burned_units") == rh_d.get("wasted_capacity_on_burned_units")
        )
        # Check dispatch & suppression events near step 24
        step24_events = [
            ev for ev in live.get("agent_events", [])
            if 22 <= int(ev.get("step", -1)) <= 27
        ]
        return {
            "session_id": sid,
            "scenario_id": "HIGH_WIND_SPREAD",
            "horizon_steps": 36,
            "policy_mode": "rolling_horizon",
            "exact_live_vs_bundle_match": exact_match,
            "live_final_metrics": live_m,
            "bundle_rh_final_metrics": rh_m,
            "live_diagnostics": live_d,
            "bundle_rh_diagnostics": rh_d,
            "live_events_around_step_24": step24_events,
            "live_routes_count": len(live.get("routes", {})),
            "bundle_rh_routes_count": len(rh_bundle.get("routes", {})),
        }
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def _fmt_md(report: dict[str, Any]) -> str:
    lines = [
        "# FIRELINE Phase 7.3 Controlled 2x2 Comparison & Live Parity Report",
        "",
        f"- Generated UTC: `{report['generated_utc']}`",
        f"- Python: `{report['python_version']}` | Platform: `{report['platform']}`",
        "",
    ]
    for blk in report["deterministic_2x2"]:
        lines.extend([
            f"## {blk['scenario_id']} (cp={blk['checkpoint_step']}, H={blk['horizon_steps']}, stride={blk['replan_interval_steps']}, lookahead={blk['lookahead_steps']}, seed={blk['seed']})",
            "",
            "| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in blk["matrix_2x2"] + blk["reference_baselines"]:
            eff = f"{r['efficiency_pct']:.1f}%" if r["efficiency_pct"] is not None else "—"
            dsteps = ",".join(str(s) for s in r["decision_steps"]) if r["decision_steps"] else "—"
            lines.append(
                f"| `{r['cell']}` | `{r['completion_reason']}` | {r['burning_cells']} | {r['burned_cells']} | "
                f"{r['suppressed_cells']} | {r['affected_cells']} | {r['suppression_actions']} | "
                f"{r['effective_capacity']:.1f} | {r['wasted_capacity']:.1f} | {eff} | "
                f"{r['replan_count']} | {r['wind_shift_replans_count']} | {r['travel_distance_m']:.0f} | `{dsteps}` |"
            )
        lines.append("")

    sc = report["stochastic_crn_2x2"]
    lines.extend([
        f"## {sc['scenario_id']} (CRN={sc['step_indexed_crn']}, cp={sc['checkpoint_step']}, H={sc['horizon_steps']}, stride={sc['replan_interval_steps']})",
        "",
        "| Seed | Cell | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sc["matrix_2x2"]:
        eff = f"{r['efficiency_pct']:.1f}%" if r["efficiency_pct"] is not None else "—"
        lines.append(
            f"| {r['seed']} | `{r['cell']}` | {r['burning_cells']} | {r['burned_cells']} | "
            f"{r['suppressed_cells']} | {r['affected_cells']} | {r['suppression_actions']} | "
            f"{r['effective_capacity']:.1f} | {r['wasted_capacity']:.1f} | {eff} | "
            f"{r['replan_count']} | {r['wind_shift_replans_count']} | {r['travel_distance_m']:.0f} |"
        )
    lines.append("")

    lp = report["live_execute_parity"]
    lines.extend([
        "## Live `/api/simulations/{id}/execute` Parity Check",
        "",
        f"- Session: `{lp['session_id']}` | Scenario: `{lp['scenario_id']}` (H={lp['horizon_steps']})",
        f"- Exact `live_run` vs `scenario_bundle['rolling_horizon']` match: **`{lp['exact_live_vs_bundle_match']}`**",
        f"- Live metrics: `{lp['live_final_metrics']}`",
        f"- Bundle RH metrics: `{lp['bundle_rh_final_metrics']}`",
        f"- Live diagnostics: `{lp['live_diagnostics']}`",
        f"- Bundle RH diagnostics: `{lp['bundle_rh_diagnostics']}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    det_blocks = [
        _run_2x2_block(cat, "HIGH_WIND_SPREAD", replan_interval_steps=6),
        _run_2x2_block(cat, "HIGH_WIND_SPREAD", replan_interval_steps=10),
        _run_2x2_block(cat, "RESOURCE_CONTAINMENT", replan_interval_steps=6),
        _run_2x2_block(cat, "RESOURCE_CONTAINMENT", replan_interval_steps=10),
        _run_2x2_block(cat, "TERRAIN_BOUNDARIES", replan_interval_steps=6),
    ]
    stoch_block = _run_stochastic_2x2(cat)
    live_parity = _validate_live_execute_parity()
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "deterministic_2x2": det_blocks,
        "stochastic_crn_2x2": stoch_block,
        "live_execute_parity": live_parity,
    }
    json_p = RESULTS_DIR / "phase73_2x2_comparison.json"
    md_p = RESULTS_DIR / "phase73_2x2_comparison.md"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_p.write_text(_fmt_md(report), encoding="utf-8")
    print(_fmt_md(report))


if __name__ == "__main__":
    main()

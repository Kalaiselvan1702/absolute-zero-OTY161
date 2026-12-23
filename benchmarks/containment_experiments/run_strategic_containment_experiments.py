"""Controlled 5-strategy comparison for FIRELINE Strategic Containment Intelligence.

Compares from identical initial POST_STEP checkpoints, weather, resources, horizons & seeds:
  A. No intervention (HoldIdle)
  B. Nearest-feasible static dispatch (NearestFeasibleDispatchPolicy)
  C. Risk-aware static dispatch (RiskAwareDispatchPolicy)
  D. Existing tactical rolling horizon (strategic_layer_enabled=False, separate_anchors=False)
  E. Strategic + tactical rolling horizon (strategic_layer_enabled=True, H_strat=18, separate_anchors=True)

Evaluates:
  - HIGH_WIND_SPREAD (deterministic + paired stochastic CRN seeds 101, 102, 103)
  - RESOURCE_CONTAINMENT (deterministic)
  - TERRAIN_BOUNDARIES (real Ooty DEM/WorldCover, deterministic)
  - Physically wind-sensitive 180-deg reversal (real PhysicsInformedSpreadModel)

Outputs JSON and Markdown under benchmarks/containment_experiments/results/.
"""
from __future__ import annotations

import json
import platform
import sys
import threading
import time
import urllib.request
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
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    NearestFeasibleDispatchPolicy,
    PhysicsInformedSpreadModel,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    UnitSpec,
    UnitStatus,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.api.server import create_api_server  # noqa: E402
from fireline.contracts.weather import WeatherSeries  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)


def _metrics(
    label: str,
    cs: np.ndarray,
    elapsed_min: float,
    agent_states: Any,
    agent_events: tuple[Any, ...] | list[Any],
    grid: Any,
    init_aff: int,
    *,
    reason: str,
    replan_count: int = 0,
    ws_replans: int = 0,
    rollouts: int = 0,
    wall_ms: float = 0.0,
    vuln_layer: np.ndarray | None = None,
) -> dict[str, Any]:
    area_ha = float(grid.cell_area_ha)
    burning = int((cs == 2).sum())
    burned = int((cs == 3).sum())
    suppressed = int((cs == 4).sum())
    affected = burning + burned + suppressed
    eff = 0.0
    wasted = 0.0
    travel = 0.0
    active_u = 0
    for uid in sorted(agent_states):
        st = agent_states[uid]
        d = float(st.accumulated_travel_distance_m)
        travel += d
        if d > 0.0 or st.remaining_capacity_units < st.total_capacity_units:
            active_u += 1
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            if int(cs[r, c]) == 4:
                eff += cap
            elif int(cs[r, c]) == 3:
                wasted += cap
    tot_cap = eff + wasted
    eff_pct = (100.0 * eff / tot_cap) if tot_cap > 0.0 else None
    ext = reason == "EXTINGUISHED_NO_ACTIVE_FIRE"
    vuln_exp = None
    if vuln_layer is not None:
        m = (cs == 2) | (cs == 3) | (cs == 4)
        vuln_exp = round(float(np.where(np.isfinite(vuln_layer[m]), vuln_layer[m], 0.0).sum()), 2)
    return {
        "strategy": label,
        "completion_reason": reason,
        "extinguished": ext,
        "extinction_time_min": float(elapsed_min) if ext else None,
        "burning_cells": burning,
        "burned_cells": burned,
        "burned_area_ha": round(burned * area_ha, 2),
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "affected_area_ha": round(affected * area_ha, 2),
        "new_ignited_after_cp": max(0, affected - init_aff),
        "effective_capacity": round(eff, 2),
        "wasted_capacity": round(wasted, 2),
        "efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "travel_distance_m": round(travel, 1),
        "units_used": active_u,
        "units_total": len(agent_states),
        "protected_region_vuln_exposure": vuln_exp,
        "replan_count": int(replan_count),
        "wind_shift_replans": int(ws_replans),
        "rollout_calls": int(rollouts),
        "wall_time_ms": round(wall_ms, 1),
    }


def _run_pol(cp: Any, ds: Any, pol: Any, label: str, init_aff: int, vuln: np.ndarray | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cur = cp
    while not cur.completed:
        cur = advance_checkpoint_one_step(cur, ds, override_dispatch_policy=pol)
    wall = (time.perf_counter() - t0) * 1000.0
    assert cur.controller_snapshot is not None
    return _metrics(
        label, cur.current_state.cell_state, float(cur.current_state.elapsed_minutes),
        cur.controller_snapshot.states, cur.agent_events, ds.grid, init_aff,
        reason=cur.completion_reason.value, wall_ms=wall, vuln_layer=vuln,
    )


def _run_rh(
    cp: Any, ds: Any, label: str, init_aff: int, vuln: np.ndarray | None,
    *, strategic: bool, ws_trigger: bool, stride: int = 6, lookahead: int = 6,
    strat_h: int = 18, max_cands: int = 6,
) -> dict[str, Any]:
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=lookahead,
            replan_interval_steps=stride,
            candidate_gen_config=CandidateGenConfig(max_candidates=max_cands),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode="risk_aware",
            replan_on_wind_shift=ws_trigger,
            strategic_layer_enabled=strategic,
            strategic_horizon_steps=strat_h,
            separate_baseline_anchors=strategic,
        ),
    )
    sim = rh.simulation_result
    return _metrics(
        label, sim.final_state.cell_state, float(sim.final_state.elapsed_minutes),
        sim.final_agent_states, sim.agent_events, ds.grid, init_aff,
        reason=sim.metrics.completion_reason.value,
        replan_count=rh.optimization_steps_executed,
        ws_replans=rh.wind_shift_replans_count,
        rollouts=rh.total_rollout_calls_executed,
        wall_ms=rh.total_wall_time_ms,
        vuln_layer=vuln,
    )


def _run_block(cat: AuthoritativeCatalogue, scenario_id: str) -> dict[str, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    vuln = ds.layers["vulnerability"].data if "vulnerability" in ds.layers else None
    cp_step = spec.checkpoint_step
    horizon = spec.horizon_steps
    seed = spec.default_seed

    cp0 = capture_simulation_checkpoint(
        ds, at_step=0, boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(seed=seed, horizon_steps=horizon),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True, retain_history=True, **spec.engine_kwargs(),
    )
    cp_k = cp0
    while not cp_k.completed and cp_k.next_step_index < cp_step:
        cp_k = advance_checkpoint_one_step(cp_k, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    cs_k = cp_k.current_state.cell_state
    init_aff = int(((cs_k == 2) | (cs_k == 3) | (cs_k == 4)).sum())

    rows = [
        _run_pol(cp_k, ds, HoldIdleDispatchPolicy(), "A_NoIntervention", init_aff, vuln),
        _run_pol(cp_k, ds, NearestFeasibleDispatchPolicy(), "B_NearestFeasible_Static", init_aff, vuln),
        _run_pol(cp_k, ds, RiskAwareDispatchPolicy(), "C_RiskAware_Static", init_aff, vuln),
        _run_rh(cp_k, ds, "D_Tactical_RH", init_aff, vuln, strategic=False, ws_trigger=True),
        _run_rh(cp_k, ds, "E_Strategic_Tactical_RH", init_aff, vuln, strategic=True, ws_trigger=True),
    ]
    return {
        "scenario_id": scenario_id,
        "dataset_id": spec.dataset_id,
        "seed": seed,
        "checkpoint_step": cp_step,
        "horizon_steps": horizon,
        "initial_affected_at_cp": init_aff,
        "rows": rows,
    }


def _run_wind_reversal_physics_block(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    ds = cat.get_dataset("synthetic_dev_v0_1")
    vuln = ds.layers["vulnerability"].data if "vulnerability" in ds.layers else None
    df = ds.weather.records.copy()
    df["wind_speed_m_s"] = 9.0
    df["wind_direction_from_deg"] = np.where(df["step"] < 12, 90.0, 270.0)
    ds_w = replace(ds, weather=WeatherSeries(df, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))
    units = (
        UnitSpec("U_EAST", 30, 39, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
        UnitSpec("U_WEST", 30, 21, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
    )
    igns = [IgnitionEvent("c1", 30, 30, 0, 1.0, "SYNTH_WIND_SHIFT")]
    cp0 = capture_simulation_checkpoint(
        ds_w, at_step=0, boundary=CheckpointBoundary.POST_STEP, ignitions=igns, units=units,
        config=SimulationConfig(seed=42, horizon_steps=32, snapshot_interval=1, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(), enable_agents=True, retain_history=True,
    )
    cp10 = cp0
    while cp10.next_step_index < 10:
        cp10 = advance_checkpoint_one_step(cp10, ds_w, override_dispatch_policy=HoldIdleDispatchPolicy())
    cs = cp10.current_state.cell_state
    init_aff = int(((cs == 2) | (cs == 3) | (cs == 4)).sum())
    rows = [
        _run_pol(cp10, ds_w, HoldIdleDispatchPolicy(), "A_NoIntervention", init_aff, vuln),
        _run_pol(cp10, ds_w, NearestFeasibleDispatchPolicy(), "B_NearestFeasible_Static", init_aff, vuln),
        _run_pol(cp10, ds_w, RiskAwareDispatchPolicy(), "C_RiskAware_Static", init_aff, vuln),
        _run_rh(cp10, ds_w, "D_Tactical_RH_Fixed", init_aff, vuln, strategic=False, ws_trigger=False, stride=10),
        _run_rh(cp10, ds_w, "E_Strategic_RH_WindTrig", init_aff, vuln, strategic=True, ws_trigger=True, stride=10, strat_h=16),
    ]
    return {
        "scenario_id": "PHYSICS_180DEG_WIND_REVERSAL_AT_STEP12",
        "dataset_id": "synthetic_dev_v0_1 (modified weather: 90->270 deg @ step 12, 9 m/s)",
        "seed": 42,
        "checkpoint_step": 10,
        "horizon_steps": 32,
        "initial_affected_at_cp": init_aff,
        "rows": rows,
    }


def _run_stochastic_paired(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    vuln = ds.layers["vulnerability"].data if "vulnerability" in ds.layers else None
    seeds = [101, 102, 103]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp0 = capture_simulation_checkpoint(
            ds, at_step=0, boundary=CheckpointBoundary.POST_STEP,
            config=SimulationConfig(
                seed=sd, horizon_steps=36, snapshot_interval=1,
                allow_demonstration_scenarios=True, enable_agents=True,
            ),
            spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=0.22),
            dispatch_policy=HoldIdleDispatchPolicy(), enable_agents=True,
            step_indexed_crn=True, retain_history=True, **spec.engine_kwargs(),
        )
        cp8 = cp0
        while cp8.next_step_index < 8:
            cp8 = advance_checkpoint_one_step(cp8, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        cs = cp8.current_state.cell_state
        init_aff = int(((cs == 2) | (cs == 3) | (cs == 4)).sum())
        for label, fn in (
            ("A_NoIntervention", lambda: _run_pol(cp8, ds, HoldIdleDispatchPolicy(), "A_NoIntervention", init_aff, vuln)),
            ("B_NearestFeasible_Static", lambda: _run_pol(cp8, ds, NearestFeasibleDispatchPolicy(), "B_NearestFeasible_Static", init_aff, vuln)),
            ("C_RiskAware_Static", lambda: _run_pol(cp8, ds, RiskAwareDispatchPolicy(), "C_RiskAware_Static", init_aff, vuln)),
            ("D_Tactical_RH", lambda: _run_rh(cp8, ds, "D_Tactical_RH", init_aff, vuln, strategic=False, ws_trigger=True, stride=10, lookahead=4, max_cands=4)),
            ("E_Strategic_Tactical_RH", lambda: _run_rh(cp8, ds, "E_Strategic_Tactical_RH", init_aff, vuln, strategic=True, ws_trigger=True, stride=10, lookahead=4, strat_h=12, max_cands=4)),
        ):
            r = fn()
            r["seed"] = sd
            rows.append(r)

    summary: dict[str, dict[str, float]] = {}
    for strat in ("A_NoIntervention", "B_NearestFeasible_Static", "C_RiskAware_Static", "D_Tactical_RH", "E_Strategic_Tactical_RH"):
        sub = [r for r in rows if r["strategy"] == strat]
        summary[strat] = {
            "mean_affected": round(float(np.mean([r["affected_cells"] for r in sub])), 1),
            "std_affected": round(float(np.std([r["affected_cells"] for r in sub])), 1),
            "mean_burned": round(float(np.mean([r["burned_cells"] for r in sub])), 1),
            "mean_suppressed": round(float(np.mean([r["suppressed_cells"] for r in sub])), 2),
            "mean_wasted_cap": round(float(np.mean([r["wasted_capacity"] for r in sub])), 2),
            "mean_travel_m": round(float(np.mean([r["travel_distance_m"] for r in sub])), 1),
        }
    return {
        "scenario_id": "HIGH_WIND_SPREAD_STOCHASTIC_CRN_ISOTROPIC_BASELINE",
        "note": "Isotropic stochastic model only; NOT proof of wind-driven spread adaptation.",
        "seeds": seeds,
        "rows": rows,
        "summary_by_strategy": summary,
    }


def _live_trace_check() -> dict[str, Any]:
    srv = create_api_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    def req(m: str, p: str, b: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(b).encode() if b is not None else None
        r = urllib.request.Request(f"http://127.0.0.1:{port}{p}", data=data, headers={"Content-Type": "application/json"} if data else {}, method=m)
        with urllib.request.urlopen(r, timeout=180) as resp:
            return json.loads(resp.read().decode())
    try:
        s = req("POST", "/api/simulations", {"scenario_id": "HIGH_WIND_SPREAD", "seed": 20261219, "horizon_steps": 36, "policy_mode": "rolling_horizon"})
        ex = req("POST", f"/api/simulations/{s['session_id']}/execute", {})
        live = ex["live_run"]
        rh = {r["run_id"]: r for r in ex["scenario_bundle"]["runs"]}["rolling_horizon"]
        return {
            "session_id": s["session_id"],
            "exact_match": live["final_metrics"] == rh["final_metrics"],
            "live_diagnostics": live["containment_diagnostics"],
            "bundle_diagnostics": rh["containment_diagnostics"],
            "decision_trace": live["decision_trace"],
        }
    finally:
        srv.shutdown(); srv.server_close(); t.join(timeout=5)


def _render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# FIRELINE Strategic Containment Intelligence — 5-Strategy Experiment Report",
        "",
        f"- Generated UTC: `{rep['generated_utc']}` | Python `{rep['python_version']}`",
        "",
    ]
    for blk in rep["deterministic_blocks"]:
        lines.extend([
            f"## {blk['scenario_id']} (cp={blk['checkpoint_step']}, H={blk['horizon_steps']}, seed={blk['seed']})",
            "",
            "| Strategy | Status | Burn | Burned | Supp | Aff | NewIgn | EffCap | Wasted | Eff% | Travel(m) | Replans | WSRep | Rollouts |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in blk["rows"]:
            ep = f"{r['efficiency_pct']:.1f}%" if r["efficiency_pct"] is not None else "—"
            lines.append(
                f"| `{r['strategy']}` | `{r['completion_reason']}` | {r['burning_cells']} | {r['burned_cells']} | "
                f"{r['suppressed_cells']} | {r['affected_cells']} | {r['new_ignited_after_cp']} | "
                f"{r['effective_capacity']:.1f} | {r['wasted_capacity']:.1f} | {ep} | "
                f"{r['travel_distance_m']:.0f} | {r['replan_count']} | {r['wind_shift_replans']} | {r['rollout_calls']} |"
            )
        lines.append("")

    sc = rep["stochastic_crn_paired"]
    lines.extend([
        f"## {sc['scenario_id']} (seeds={sc['seeds']})",
        f"> {sc['note']}",
        "",
        "| Strategy | Mean Aff (±Std) | Mean Burned | Mean Supp | Mean Wasted | Mean Travel(m) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for st, m in sc["summary_by_strategy"].items():
        lines.append(
            f"| `{st}` | {m['mean_affected']} (±{m['std_affected']}) | {m['mean_burned']} | "
            f"{m['mean_suppressed']} | {m['mean_wasted_cap']} | {m['mean_travel_m']} |"
        )
    lines.append("")
    lt = rep["live_trace_check"]
    lines.extend([
        "## Live HTTP `rolling_horizon` Strategic Execution Check",
        f"- Session `{lt['session_id']}` | Exact match vs bundle: **`{lt['exact_match']}`**",
        f"- Live diagnostics: `{lt['live_diagnostics']}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    det = [
        _run_block(cat, "HIGH_WIND_SPREAD"),
        _run_block(cat, "RESOURCE_CONTAINMENT"),
        _run_block(cat, "TERRAIN_BOUNDARIES"),
        _run_wind_reversal_physics_block(cat),
    ]
    stoch = _run_stochastic_paired(cat)
    live = _live_trace_check()
    rep = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "deterministic_blocks": det,
        "stochastic_crn_paired": stoch,
        "live_trace_check": live,
    }
    (RESULTS_DIR / "strategic_containment_experiments.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (RESULTS_DIR / "strategic_containment_experiments.md").write_text(_render_md(rep), encoding="utf-8")
    print(_render_md(rep))


if __name__ == "__main__":
    main()

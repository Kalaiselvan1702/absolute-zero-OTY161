"""Reproducible paired benchmark for Phase 4 dynamic resource-demand estimation."""
from __future__ import annotations

from dataclasses import replace
import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import statistics
import sys
import time
import tracemalloc
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    PhysicsInformedSpreadModel,
    UnitSpec,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.optimization import (
    CandidateGenConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)
from fireline.simulation.checkpoint import thaw_nested

PAIRED_SEEDS: tuple[int, ...] = (20261219, 101, 202)
OUTPUT_JSON = Path(__file__).resolve().parent / "results.json"


def _make_spread_model(spec: Any, *, enable_spotting: bool | None = None) -> PhysicsInformedSpreadModel:
    base_sm = spec.make_spread_model()
    if enable_spotting is None or bool(base_sm.params.enable_spotting) == bool(enable_spotting):
        return base_sm
    return PhysicsInformedSpreadModel(
        params=replace(base_sm.params, enable_spotting=bool(enable_spotting)),
        input_mode=base_sm.input_mode,
        estimated_profile=base_sm.estimated_profile,
        fuel_moisture_multiplier=base_sm.fuel_moisture_multiplier,
    )


def _run_arm(
    cat: AuthoritativeCatalogue,
    scenario_id: str,
    *,
    seed: int,
    estimate_demand: bool,
    horizon_override: int | None = None,
    units_override: tuple[UnitSpec, ...] | None = None,
    start_at_checkpoint_step: bool = True,
    enable_spotting: bool | None = None,
    measure_mem: bool = False,
) -> dict[str, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    horizon = horizon_override if horizon_override is not None else spec.horizon_steps
    cp_step = min(int(spec.checkpoint_step), max(0, horizon - 1)) if start_at_checkpoint_step else 0
    kw = dict(spec.engine_kwargs())
    if units_override is not None:
        kw["units"] = units_override
    cfg = spec.make_sim_config(seed=seed, horizon_steps=horizon)
    ckpt0 = capture_simulation_checkpoint(
        ds,
        at_step=cp_step,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=_make_spread_model(spec, enable_spotting=enable_spotting),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        step_indexed_crn=True,
        retain_history=True,
        **kw,
    )
    rem_h = max(1, horizon - cp_step)
    rh_cfg = RollingHorizonConfig(
        lookahead_steps=min(8, rem_h),
        replan_interval_steps=6,
        candidate_gen_config=CandidateGenConfig(max_candidates=8, max_targets=8),
        error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
        follow_on_stride_policy_mode="risk_aware",
        replan_on_wind_shift=True,
        strategic_layer_enabled=True,
        strategic_horizon_steps=min(18, rem_h),
        separate_baseline_anchors=True,
        estimate_resource_demand=estimate_demand,
    )

    if measure_mem:
        t0 = time.perf_counter()
        rh = run_rolling_horizon(ds, initial_checkpoint=ckpt0, rolling_config=rh_cfg)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        mem_h = min(horizon, cp_step + 12)
        mem_cfg = spec.make_sim_config(seed=seed, horizon_steps=mem_h)
        ckpt_mem = capture_simulation_checkpoint(
            ds,
            at_step=cp_step,
            boundary=CheckpointBoundary.POST_STEP,
            config=mem_cfg,
            spread_model=_make_spread_model(spec, enable_spotting=enable_spotting),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            step_indexed_crn=True,
            retain_history=True,
            **kw,
        )
        mem_rem = max(1, mem_h - cp_step)
        mem_rh_cfg = replace(
            rh_cfg,
            lookahead_steps=min(8, mem_rem),
            strategic_horizon_steps=min(18, mem_rem),
        )
        tracemalloc.start()
        _ = run_rolling_horizon(ds, initial_checkpoint=ckpt_mem, rolling_config=mem_rh_cfg)
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kib = round(pk / 1024.0, 2)
    else:
        t0 = time.perf_counter()
        rh = run_rolling_horizon(ds, initial_checkpoint=ckpt0, rolling_config=rh_cfg)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        peak_kib = None

    m = rh.simulation_result.metrics
    hist = rh.resource_demand_history
    peak_req_units = max((h["estimated_required_abstract_units"] for h in hist), default=None)
    peak_req_cap = max((h["required_suppression_capacity_units"] for h in hist), default=None)
    final_d = rh.latest_resource_demand.to_summary_dict() if rh.latest_resource_demand else None
    init_d = thaw_nested(hist[0]) if hist else None

    return {
        "seed": seed,
        "checkpoint_step": cp_step,
        "horizon_steps": horizon,
        "estimate_resource_demand": estimate_demand,
        "spotting_enabled": bool(enable_spotting) if enable_spotting is not None else False,
        "wall_time_ms": round(wall_ms, 2),
        "peak_traced_kib": peak_kib,
        "affected_cells": int(m.total_affected_cells),
        "burned_cells": int(m.burned_cells),
        "burning_cells": int(m.burning_cells),
        "suppressed_cells": int(m.suppressed_cells),
        "capacity_consumed_units": round(float(m.suppression_capacity_consumed_units), 2),
        "rollout_calls": int(rh.total_rollout_calls_executed),
        "wind_shift_replans": int(rh.wind_shift_replans_count),
        "demand_evaluations": len(hist),
        "peak_required_abstract_units": peak_req_units,
        "peak_required_capacity_units": round(float(peak_req_cap), 2) if peak_req_cap is not None else None,
        "initial_demand_snapshot": init_d,
        "final_demand_snapshot": final_d,
    }


def _run_fleet_scaling(cat: AuthoritativeCatalogue) -> dict[str, list[dict[str, Any]]]:
    fleet_scaling: dict[str, list[dict[str, Any]]] = {}
    for sc_scale, h_ovr in (("TERRAIN_BOUNDARIES", 24), ("RESOURCE_CONTAINMENT", None)):
        spec_sc = cat.get_scenario_spec(sc_scale)
        ds_sc = cat.get_dataset(spec_sc.dataset_id)
        base_units = tuple(spec_sc.engine_kwargs().get("units") or ds_sc.units)
        fleet_8 = base_units + (
            UnitSpec("U05", 16, 16, 3.5, 90.0, 1.8, 10.0),
            UnitSpec("U06", 20, 40, 3.5, 90.0, 1.8, 10.0),
            UnitSpec("U07", 45, 22, 3.5, 90.0, 1.8, 10.0),
            UnitSpec("U08", 50, 18, 3.5, 90.0, 1.8, 10.0),
        )
        rows_sc = []
        for k_lbl, k_units in (("1_unit", base_units[:1]), ("4_units", base_units), ("8_units", fleet_8)):
            r = _run_arm(
                cat,
                sc_scale,
                seed=20261219,
                estimate_demand=True,
                horizon_override=h_ovr,
                units_override=k_units,
            )
            rows_sc.append(
                {
                    "fleet_label": k_lbl,
                    "configured": len(k_units),
                    "checkpoint_step": r["checkpoint_step"],
                    "initial_required_units": r["initial_demand_snapshot"]["estimated_required_abstract_units"],
                    "initial_deployable": r["initial_demand_snapshot"]["deployable_inventory_count"],
                    "initial_recommended": r["initial_demand_snapshot"]["recommended_deployment_count"],
                    "initial_shortfall_units": r["initial_demand_snapshot"]["shortfall_abstract_units"],
                    "final_affected": r["affected_cells"],
                    "final_suppressed": r["suppressed_cells"],
                }
            )
        fleet_scaling[sc_scale] = rows_sc
    return fleet_scaling


def _profile_demand_overhead(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    prof = cProfile.Profile()
    prof.enable()
    _ = _run_arm(cat, "TERRAIN_BOUNDARIES", seed=20261219, estimate_demand=True)
    prof.disable()
    sio = io.StringIO()
    ps = pstats.Stats(prof, stream=sio).sort_stats("cumulative")
    entries: list[dict[str, Any]] = []
    # Record top resource_demand & optimization/simulation hotspots cleanly
    for func, (cc, nc, tt, ct, _callers) in sorted(
        ps.stats.items(), key=lambda kv: kv[1][3], reverse=True
    )[:20]:
        entries.append(
            {
                "function": f"{Path(func[0]).name}:{func[1]}:{func[2]}",
                "calls": nc,
                "primitive_calls": cc,
                "tottime_ms": round(tt * 1000.0, 2),
                "cumtime_ms": round(ct * 1000.0, 2),
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling-and-profile-only", action="store_true")
    args = parser.parse_args()

    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()

    if args.scaling_and_profile_only and OUTPUT_JSON.exists():
        payload = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        payload["variable_fleet_scaling"] = _run_fleet_scaling(cat)
        payload["cprofile_terrain_boundaries_cumtime_top20"] = _profile_demand_overhead(cat)
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("UPDATED SCALING + CPROFILE:", OUTPUT_JSON, flush=True)
        print("Fleet scaling:", payload["variable_fleet_scaling"], flush=True)
        print("Top cProfile cumtime:", payload["cprofile_terrain_boundaries_cumtime_top20"][:8], flush=True)
        return

    curated_results: dict[str, Any] = {}
    for sc_id in ("WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"):
        # Warmup once on seed 20261219
        _ = _run_arm(cat, sc_id, seed=20261219, estimate_demand=True)

        off_rows = [
            _run_arm(cat, sc_id, seed=s, estimate_demand=False, measure_mem=(s == 20261219))
            for s in PAIRED_SEEDS
        ]
        on_rows = [
            _run_arm(cat, sc_id, seed=s, estimate_demand=True, measure_mem=(s == 20261219))
            for s in PAIRED_SEEDS
        ]

        med_off = statistics.median(r["wall_time_ms"] for r in off_rows)
        med_on = statistics.median(r["wall_time_ms"] for r in on_rows)
        overhead_pct = round(100.0 * (med_on - med_off) / max(med_off, 1e-6), 2)

        curated_results[sc_id] = {
            "off": off_rows,
            "on": on_rows,
            "summary": {
                "mean_affected_off": round(statistics.mean(r["affected_cells"] for r in off_rows), 2),
                "mean_affected_on": round(statistics.mean(r["affected_cells"] for r in on_rows), 2),
                "mean_burned_off": round(statistics.mean(r["burned_cells"] for r in off_rows), 2),
                "mean_burned_on": round(statistics.mean(r["burned_cells"] for r in on_rows), 2),
                "mean_burning_off": round(statistics.mean(r["burning_cells"] for r in off_rows), 2),
                "mean_burning_on": round(statistics.mean(r["burning_cells"] for r in on_rows), 2),
                "mean_suppressed": round(statistics.mean(r["suppressed_cells"] for r in on_rows), 2),
                "peak_required_units_range": [
                    min(r["peak_required_abstract_units"] for r in on_rows),
                    max(r["peak_required_abstract_units"] for r in on_rows),
                ],
                "initial_deployable_count": on_rows[0]["initial_demand_snapshot"]["deployable_inventory_count"],
                "initial_recommended_count": on_rows[0]["initial_demand_snapshot"]["recommended_deployment_count"],
                "initial_shortfall_units": on_rows[0]["initial_demand_snapshot"]["shortfall_abstract_units"],
                "final_required_units": on_rows[0]["final_demand_snapshot"]["estimated_required_abstract_units"],
                "median_runtime_ms_off": round(med_off, 2),
                "median_runtime_ms_on": round(med_on, 2),
                "runtime_overhead_pct": overhead_pct,
                "peak_traced_kib_off": off_rows[0]["peak_traced_kib"],
                "peak_traced_kib_on": on_rows[0]["peak_traced_kib"],
            },
        }
        print(
            f"[curated] {sc_id}: req_peak={curated_results[sc_id]['summary']['peak_required_units_range']}, "
            f"aff off/on={curated_results[sc_id]['summary']['mean_affected_off']}/"
            f"{curated_results[sc_id]['summary']['mean_affected_on']}, overhead={overhead_pct}%",
            flush=True,
        )

    # Spotting enabled vs disabled overhead + demand comparison on HIGH_WIND_SPREAD
    spotting_cmp: dict[str, Any] = {
        "spotting_disabled": curated_results["HIGH_WIND_SPREAD"],
    }
    off_sp = [
        _run_arm(
            cat,
            "HIGH_WIND_SPREAD",
            seed=s,
            estimate_demand=False,
            enable_spotting=True,
            measure_mem=(s == 20261219),
        )
        for s in PAIRED_SEEDS
    ]
    on_sp = [
        _run_arm(
            cat,
            "HIGH_WIND_SPREAD",
            seed=s,
            estimate_demand=True,
            enable_spotting=True,
            measure_mem=(s == 20261219),
        )
        for s in PAIRED_SEEDS
    ]
    med_off_sp = statistics.median(r["wall_time_ms"] for r in off_sp)
    med_on_sp = statistics.median(r["wall_time_ms"] for r in on_sp)
    spotting_cmp["spotting_enabled"] = {
        "off": off_sp,
        "on": on_sp,
        "summary": {
            "mean_affected_off": round(statistics.mean(r["affected_cells"] for r in off_sp), 2),
            "mean_affected_on": round(statistics.mean(r["affected_cells"] for r in on_sp), 2),
            "mean_burned_off": round(statistics.mean(r["burned_cells"] for r in off_sp), 2),
            "mean_burned_on": round(statistics.mean(r["burned_cells"] for r in on_sp), 2),
            "mean_suppressed": round(statistics.mean(r["suppressed_cells"] for r in on_sp), 2),
            "peak_required_units_range": [
                min(r["peak_required_abstract_units"] for r in on_sp),
                max(r["peak_required_abstract_units"] for r in on_sp),
            ],
            "initial_required_units": on_sp[0]["initial_demand_snapshot"]["estimated_required_abstract_units"],
            "initial_shortfall_units": on_sp[0]["initial_demand_snapshot"]["shortfall_abstract_units"],
            "median_runtime_ms_off": round(med_off_sp, 2),
            "median_runtime_ms_on": round(med_on_sp, 2),
            "runtime_overhead_pct": round(100.0 * (med_on_sp - med_off_sp) / max(med_off_sp, 1e-6), 2),
            "peak_traced_kib_off": off_sp[0]["peak_traced_kib"],
            "peak_traced_kib_on": on_sp[0]["peak_traced_kib"],
        },
    }
    print("[spotting] HIGH_WIND_SPREAD spotting_enabled done", flush=True)

    # Variable-fleet demand invariant check on TERRAIN_BOUNDARIES & RESOURCE_CONTAINMENT (1, 4, 8 units)
    fleet_scaling = _run_fleet_scaling(cat)
    cprof_top = _profile_demand_overhead(cat)

    payload = {
        "paired_seeds": list(PAIRED_SEEDS),
        "start_mode": "HoldIdleDispatchPolicy through scenario checkpoint_step, then RollingHorizon with strategic layer",
        "curated_scenarios": curated_results,
        "high_wind_spotting_comparison": spotting_cmp,
        "variable_fleet_scaling": fleet_scaling,
        "cprofile_terrain_boundaries_cumtime_top20": cprof_top,
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE:", OUTPUT_JSON)
    for sc_id, entry in curated_results.items():
        s = entry["summary"]
        print(
            f"  {sc_id:22s} | req_peak={s['peak_required_units_range']} final_req={s['final_required_units']} "
            f"| init_dep={s['initial_deployable_count']} init_rec={s['initial_recommended_count']} init_sf={s['initial_shortfall_units']} "
            f"| aff off/on={s['mean_affected_off']}/{s['mean_affected_on']} | overhead={s['runtime_overhead_pct']}%"
        )
    print("Spotting comparison (HIGH_WIND_SPREAD):", {k: v["summary"] for k, v in spotting_cmp.items()})
    print("Fleet scaling:", fleet_scaling)


if __name__ == "__main__":
    main()

"""Phase 9 Workstream F: Clean 3-pass CPU, wall-clock, and memory profiler for H=72/120/144.

Runs three strictly separated passes so profiler hooks never distort wall-clock or memory:
  - Pass A: Uninstrumented wall-clock timing (median, min, max, n) for RESOURCE_CONTAINMENT
            across H=72, H=120, H=144 (rolling_horizon) + SimulationSessionManager &
            frame/state serialization timing.
  - Pass B: cProfile + pstats exact top callers, ncalls, tottime, cumtime on H=144
            (covering freeze_event, dataclasses.replace, spread, strategic, serialization).
  - Pass C: tracemalloc peak & current/delta memory across H=72, H=120, H=144.
"""
from __future__ import annotations

import argparse
import cProfile
import gc
import io
import json
import pstats
import statistics
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fireline import (  # noqa: E402
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.api.sessions import SimulationSessionManager, _serialize_frame  # noqa: E402
from fireline.contracts.weather import (  # noqa: E402
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (  # noqa: E402
    ForecastWeatherRecord,
    WeatherContinuationPolicy,
    WeatherTimeline,
)
from fireline.data.weather_continuity import weather_timeline_from_dataset  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    ExtinctionCoordinatorConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
)
from fireline.simulation.horizon import (  # noqa: E402
    OperationalHorizonConfig,
    run_operational_horizon,
)


def _build_extended_timeline(base_ds: Any, *, horizon_steps: int) -> WeatherTimeline:
    base_tl = weather_timeline_from_dataset(
        base_ds, policy=WeatherContinuationPolicy.CONTINUE_FORECAST
    )
    last_obs = base_tl.observed[-1].weather_step if base_tl.observed else None
    spd = float(last_obs.wind_speed_m_s) if last_obs is not None else 6.0
    wdir = float(last_obs.wind_direction_from_deg) if last_obs is not None else 245.0
    fc_list: list[ForecastWeatherRecord] = []
    for obs in base_tl.observed:
        ws = obs.weather_step
        if int(ws.step) < horizon_steps:
            fc_list.append(
                ForecastWeatherRecord(
                    weather_step=replace(ws, provenance="PERF_BENCH_CAUSAL_FORECAST"),
                    forecast_id=f"perf_causal_{ws.step}",
                    issue_step=0,
                    valid_step=int(ws.step),
                    source="perf_benchmark_causal_forecast",
                    uncertainty_note="PERF_BENCHMARK_CAUSAL_LOOKAHEAD",
                )
            )
    for s in range(len(base_tl.observed), horizon_steps):
        fc_list.append(
            ForecastWeatherRecord(
                weather_step=WeatherStep(
                    step=s,
                    elapsed_minutes=s * 10,
                    temperature_c=27.0,
                    relative_humidity_pct=34.0,
                    wind_speed_m_s=spd,
                    wind_direction_from_deg=wdir,
                    wind_direction_to_deg=wind_from_deg_to_to_deg(wdir % 360.0),
                    wind_grid_vector=wind_from_deg_to_grid_vector(wdir % 360.0),
                    precipitation_mm_per_10min=0.0,
                    provenance="PERF_BENCH_FORECAST_FEED",
                ),
                forecast_id=f"perf_fc_{s}",
                issue_step=0,
                valid_step=s,
                source="perf_benchmark_forecast",
                uncertainty_note="PERF_BENCHMARK_FORECAST_CONTINUATION",
            )
        )
    return base_tl.with_forecasts(tuple(fc_list))


def _prepare_checkpoint_for_horizon(
    cat: AuthoritativeCatalogue,
    *,
    horizon_steps: int,
    seed: int = 20261219,
) -> tuple[Any, Any, Any, WeatherTimeline]:
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds = cat.get_dataset(spec.dataset_id)
    tl = _build_extended_timeline(ds, horizon_steps=horizon_steps)
    cfg = replace(
        spec.make_sim_config(seed=seed, horizon_steps=horizon_steps),
        max_operational_horizon_steps=288,
        weather_continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        weather_timeline=tl,
        **spec.engine_kwargs(),
    )
    while cp.next_step_index < spec.checkpoint_step:
        cp = advance_checkpoint_one_step(
            cp,
            ds,
            override_dispatch_policy=HoldIdleDispatchPolicy(),
            weather_timeline=tl,
        )
    return spec, ds, cp, tl


def _rh_config(*, adaptive: bool = False) -> RollingHorizonConfig:
    if adaptive:
        return RollingHorizonConfig(
            adaptive_multi_agent_mode=True,
            replan_interval_steps=6,
            strategic_layer_enabled=True,
            strategic_horizon_steps=18,
            schedule_logistics=True,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            coordinator_config=ExtinctionCoordinatorConfig(
                replan_interval_steps=6,
                strategic_layer_enabled=True,
                strategic_horizon_steps=18,
                wind_shift_angle_threshold_deg=35.0,
                wind_shift_speed_delta_m_s=1.5,
                schedule_logistics=True,
            ),
        )
    return RollingHorizonConfig(
        lookahead_steps=6,
        replan_interval_steps=6,
        strategic_layer_enabled=True,
        strategic_horizon_steps=18,
        separate_baseline_anchors=True,
        replan_on_wind_shift=True,
        follow_on_stride_policy_mode="risk_aware",
        candidate_gen_config=CandidateGenConfig(max_candidates=6),
        error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
    )


def _run_rh(ds: Any, cp: Any, tl: WeatherTimeline, horizon_steps: int, *, adaptive: bool = False) -> Any:
    return run_operational_horizon(
        ds,
        checkpoint=cp,
        target_horizon_steps=horizon_steps,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=horizon_steps,
            max_operational_horizon_steps=288,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        ),
        weather_timeline=tl,
        rolling_config=_rh_config(adaptive=adaptive),
    )


def _run_session_rolling_horizon(
    cat: AuthoritativeCatalogue,
    *,
    horizon_steps: int,
    tl: WeatherTimeline,
    seed: int = 20261219,
) -> tuple[dict[str, Any], float]:
    mgr = SimulationSessionManager(cat)
    created = mgr.create_session(
        "RESOURCE_CONTAINMENT",
        seed=seed,
        horizon_steps=horizon_steps,
        policy_mode="rolling_horizon",
        max_operational_horizon_steps=288,
        weather_timeline=tl,
    )
    sid = created["session_id"]
    out = mgr.execute_session(sid, include_comparison=False)
    t_ser0 = time.perf_counter()
    # Explicitly measure incremental serialization of all final snapshots
    sess = mgr._get_session(sid)
    ds = cat.get_dataset(sess.dataset_id)
    _ = [_serialize_frame(s, ds.grid.cell_area_ha) for s in sess.current_checkpoint.snapshots]
    ser_ms = (time.perf_counter() - t_ser0) * 1000.0
    return out, ser_ms


def pass_a_wall_clock(
    cat: AuthoritativeCatalogue,
    horizons: tuple[int, ...],
    *,
    reps: int,
) -> dict[str, Any]:
    print("=== PASS A: Uninstrumented Wall-Clock Timing ===", flush=True)
    results: dict[str, Any] = {}
    for h in horizons:
        _, ds, cp, tl = _prepare_checkpoint_for_horizon(cat, horizon_steps=h)
        # Warm-up run outside measured repetitions
        warm_out = _run_rh(ds, cp, tl, h, adaptive=False)
        rh_times_ms: list[float] = []
        last_out = warm_out
        for _ in range(reps):
            gc.collect()
            t0 = time.perf_counter()
            last_out = _run_rh(ds, cp, tl, h, adaptive=False)
            rh_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Also measure adaptive_multi_agent at H=144 (or all horizons)
        _ = _run_rh(ds, cp, tl, h, adaptive=True)
        adapt_times_ms: list[float] = []
        adapt_out = None
        for _ in range(reps):
            gc.collect()
            t0 = time.perf_counter()
            adapt_out = _run_rh(ds, cp, tl, h, adaptive=True)
            adapt_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Session rolling_horizon + frame serialization timing
        sess_times_ms: list[float] = []
        ser_times_ms: list[float] = []
        for _ in range(reps):
            gc.collect()
            t0 = time.perf_counter()
            _, ser_ms = _run_session_rolling_horizon(cat, horizon_steps=h, tl=tl)
            sess_times_ms.append((time.perf_counter() - t0) * 1000.0)
            ser_times_ms.append(ser_ms)

        cp_fin = last_out.checkpoint
        entry = {
            "horizon_steps": h,
            "reps": reps,
            "rh_wind_triggered_ms": {
                "median": round(statistics.median(rh_times_ms), 2),
                "min": round(min(rh_times_ms), 2),
                "max": round(max(rh_times_ms), 2),
                "samples": [round(x, 2) for x in rh_times_ms],
            },
            "rh_adaptive_ms": {
                "median": round(statistics.median(adapt_times_ms), 2),
                "min": round(min(adapt_times_ms), 2),
                "max": round(max(adapt_times_ms), 2),
                "samples": [round(x, 2) for x in adapt_times_ms],
            },
            "session_rolling_horizon_ms": {
                "median": round(statistics.median(sess_times_ms), 2),
                "min": round(min(sess_times_ms), 2),
                "max": round(max(sess_times_ms), 2),
            },
            "frame_serialization_ms": {
                "median": round(statistics.median(ser_times_ms), 2),
                "min": round(min(ser_times_ms), 2),
                "max": round(max(ser_times_ms), 2),
            },
            "counts": {
                "final_step": int(last_out.final_step),
                "simulation_events": len(cp_fin.simulation_events),
                "agent_events": len(cp_fin.agent_events),
                "snapshots": len(cp_fin.snapshots),
                "adaptive_final_step": int(adapt_out.final_step) if adapt_out is not None else None,
                "adaptive_sim_events": len(adapt_out.checkpoint.simulation_events) if adapt_out is not None else None,
                "adaptive_agent_events": len(adapt_out.checkpoint.agent_events) if adapt_out is not None else None,
                "checkpoint_digest": cp_fin.checkpoint_digest,
            },
        }
        results[f"H{h}"] = entry
        print(
            f"  H={h:3d} | RH_WindTrig median={entry['rh_wind_triggered_ms']['median']:8.1f} ms "
            f"[{entry['rh_wind_triggered_ms']['min']:.1f}..{entry['rh_wind_triggered_ms']['max']:.1f}] | "
            f"Adaptive median={entry['rh_adaptive_ms']['median']:8.1f} ms | "
            f"Session+Ser median={entry['session_rolling_horizon_ms']['median']:8.1f} ms "
            f"(frame_ser={entry['frame_serialization_ms']['median']:.1f} ms) | "
            f"sim_ev={entry['counts']['simulation_events']} ag_ev={entry['counts']['agent_events']} "
            f"snaps={entry['counts']['snapshots']} digest={entry['counts']['checkpoint_digest']}",
            flush=True,
        )
    return results


def _summarize_cprofile(pr: cProfile.Profile, top_n: int = 25) -> dict[str, Any]:
    ps = pstats.Stats(pr, stream=io.StringIO())
    rows: list[dict[str, Any]] = []
    tracked: dict[str, dict[str, Any]] = {}
    tracked_names = {
        "freeze_event",
        "thaw_event",
        "freeze_snapshot",
        "thaw_snapshot",
        "freeze_nested",
        "thaw_nested",
        "replace",
        "_replace",
        "__post_init__",
        "_build_checkpoint",
        "advance_checkpoint_one_step",
        "prepare_stage1_checkpoint",
        "project_causal_decision_checkpoint",
        "propose_spread",
        "assess_strategic_containment",
        "_serialize_frame",
        "rle_encode_u8",
    }
    for func, stat in ps.stats.items():
        filename, lineno, funcname = func
        cc, nc, tt, ct, _ = stat
        fname = Path(filename).name
        key = f"{fname}:{lineno}:{funcname}"
        rec = {
            "func": key,
            "ncalls": int(nc),
            "prim_calls": int(cc),
            "tottime_ms": round(tt * 1000.0, 2),
            "cumtime_ms": round(ct * 1000.0, 2),
        }
        rows.append(rec)
        if funcname in tracked_names:
            agg = tracked.setdefault(
                funcname,
                {"ncalls": 0, "tottime_ms": 0.0, "cumtime_ms": 0.0, "sites": []},
            )
            agg["ncalls"] += int(nc)
            agg["tottime_ms"] = round(agg["tottime_ms"] + tt * 1000.0, 2)
            agg["cumtime_ms"] = round(agg["cumtime_ms"] + ct * 1000.0, 2)
            agg["sites"].append(rec)

    top_cum = sorted(rows, key=lambda r: -r["cumtime_ms"])[:top_n]
    top_tot = sorted(rows, key=lambda r: -r["tottime_ms"])[:top_n]
    return {
        "top_cumulative": top_cum,
        "top_tottime": top_tot,
        "tracked_hotspots": tracked,
    }


def pass_b_cprofile(cat: AuthoritativeCatalogue, *, horizon_steps: int = 144) -> dict[str, Any]:
    print(f"\n=== PASS B: cProfile + pstats (H={horizon_steps}) ===", flush=True)
    _, ds, cp, tl = _prepare_checkpoint_for_horizon(cat, horizon_steps=horizon_steps)

    profiles: dict[str, Any] = {}
    for label, fn in (
        ("H144_WindTriggered_RH", lambda: _run_rh(ds, cp, tl, horizon_steps, adaptive=False)),
        ("H144_AdaptiveMultiAgent", lambda: _run_rh(ds, cp, tl, horizon_steps, adaptive=True)),
        (
            "H144_Session_RollingHorizon",
            lambda: _run_session_rolling_horizon(cat, horizon_steps=horizon_steps, tl=tl),
        ),
    ):
        gc.collect()
        pr = cProfile.Profile()
        t0 = time.perf_counter()
        pr.enable()
        fn()
        pr.disable()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        summary = _summarize_cprofile(pr, top_n=20)
        summary["profiled_wall_ms"] = round(wall_ms, 2)
        profiles[label] = summary
        print(f"\n  [{label}] profiled_wall_ms={wall_ms:.1f} ms", flush=True)
        print("    Top cumulative callers:", flush=True)
        for r in summary["top_cumulative"][:12]:
            print(
                f"      {r['func']:45s} ncalls={r['ncalls']:9d} "
                f"tot={r['tottime_ms']:8.1f}ms cum={r['cumtime_ms']:8.1f}ms",
                flush=True,
            )
        print("    Tracked hotspots (freeze/replace/spread/strategic/serialization):", flush=True)
        for name in (
            "freeze_event",
            "thaw_event",
            "freeze_snapshot",
            "thaw_snapshot",
            "replace",
            "_replace",
            "_build_checkpoint",
            "advance_checkpoint_one_step",
            "prepare_stage1_checkpoint",
            "propose_spread",
            "assess_strategic_containment",
            "_serialize_frame",
        ):
            h = summary["tracked_hotspots"].get(name)
            if h:
                print(
                    f"      {name:30s} ncalls={h['ncalls']:9d} "
                    f"tot={h['tottime_ms']:8.1f}ms cum={h['cumtime_ms']:8.1f}ms",
                    flush=True,
                )
    return profiles


def pass_c_tracemalloc(cat: AuthoritativeCatalogue, horizons: tuple[int, ...]) -> dict[str, Any]:
    print("\n=== PASS C: tracemalloc Peak & Delta Memory ===", flush=True)
    results: dict[str, Any] = {}
    for h in horizons:
        _, ds, cp, tl = _prepare_checkpoint_for_horizon(cat, horizon_steps=h)
        # Warm caches once outside tracemalloc window
        _ = _run_rh(ds, cp, tl, h, adaptive=False)
        gc.collect()

        tracemalloc.start(1)
        _ = _run_rh(ds, cp, tl, h, adaptive=False)
        cur_b, peak_b = tracemalloc.get_traced_memory()
        top_allocs = tracemalloc.take_snapshot().statistics("lineno")[:8]
        tracemalloc.stop()

        # Leak check across 2 consecutive runs on H<=72 (or smallest horizon)
        run1_cur_kib = None
        run2_cur_kib = None
        if h == min(horizons):
            gc.collect()
            tracemalloc.start(1)
            _ = _run_rh(ds, cp, tl, h, adaptive=False)
            c1, _ = tracemalloc.get_traced_memory()
            _ = _run_rh(ds, cp, tl, h, adaptive=False)
            c2, _ = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            run1_cur_kib = round(c1 / 1024.0, 2)
            run2_cur_kib = round(c2 / 1024.0, 2)

        entry = {
            "horizon_steps": h,
            "current_kib": round(cur_b / 1024.0, 2),
            "peak_kib": round(peak_b / 1024.0, 2),
            "peak_mib": round(peak_b / (1024.0 * 1024.0), 2),
            "run1_current_kib": run1_cur_kib,
            "run2_current_kib": run2_cur_kib,
            "top_retained_lineno": [str(s) for s in top_allocs],
        }
        results[f"H{h}"] = entry
        leak_str = (
            f" | run1->run2 cur={run1_cur_kib:.1f}->{run2_cur_kib:.1f} KiB"
            if run1_cur_kib is not None
            else ""
        )
        print(
            f"  H={h:3d} | peak={entry['peak_mib']:7.2f} MiB ({entry['peak_kib']:.1f} KiB) | "
            f"delta_current={entry['current_kib']:.1f} KiB{leak_str}",
            flush=True,
        )
        for st in top_allocs[:5]:
            print(f"    retained: {st}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", type=int, nargs="+", default=[72, 120, 144])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--passes",
        nargs="+",
        choices=("a", "b", "c"),
        default=["a", "b", "c"],
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "baseline_profile_h144.json",
    )
    args = parser.parse_args()

    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    horizons = tuple(int(h) for h in args.horizons)

    payload: dict[str, Any] = {}
    if args.out.exists():
        try:
            payload = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    if "a" in args.passes:
        payload["pass_a_wall_clock"] = pass_a_wall_clock(cat, horizons, reps=int(args.reps))
    if "b" in args.passes:
        payload["pass_b_cprofile"] = pass_b_cprofile(cat, horizon_steps=max(horizons))
    if "c" in args.passes:
        payload["pass_c_tracemalloc"] = pass_c_tracemalloc(cat, horizons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote profiling report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

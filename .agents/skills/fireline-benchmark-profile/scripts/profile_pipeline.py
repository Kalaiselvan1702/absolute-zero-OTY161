"""Stdlib-only CPU & memory profiler for FIRELINE sessions and optimization pipelines."""
from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
import tracemalloc
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fireline import (  # noqa: E402
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.api.sessions import SimulationSessionManager  # noqa: E402
from fireline.optimization import StrategicPlanConfig, assess_strategic_containment  # noqa: E402


def _run_workload(mode: str, scenario_id: str, horizon: int, seed: int) -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    if mode == "create":
        mgr.create_session(scenario_id, seed=seed, horizon_steps=horizon, policy_mode="rolling_horizon")
    elif mode == "rolling_horizon":
        s = mgr.create_session(scenario_id, seed=seed, horizon_steps=horizon, policy_mode="rolling_horizon")
        mgr.execute_session(s["session_id"], include_comparison=False)
    elif mode == "execute_with_bundle":
        s = mgr.create_session(scenario_id, seed=seed, horizon_steps=horizon, policy_mode="rolling_horizon")
        mgr.execute_session(s["session_id"], include_comparison=True)
    elif mode == "strategic":
        spec = cat.get_scenario_spec(scenario_id)
        ds = cat.get_dataset(spec.dataset_id)
        cp = capture_simulation_checkpoint(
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
        target_cp = min(spec.checkpoint_step, max(1, horizon - 1))
        while not cp.completed and cp.next_step_index < target_cp:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        causal = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp, ds))
        assess_strategic_containment(causal, ds, config=StrategicPlanConfig(strategic_horizon_steps=18))
    else:
        raise ValueError(f"Unknown mode: {mode!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="RESOURCE_CONTAINMENT")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument(
        "--mode",
        choices=("create", "rolling_horizon", "execute_with_bundle", "strategic"),
        default="rolling_horizon",
    )
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    # Warm-up dataset load outside profiled window
    AuthoritativeCatalogue().ensure_loaded()

    tracemalloc.start()
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    _run_workload(args.mode, args.scenario, args.horizon, args.seed)
    pr.disable()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    top_mem = tracemalloc.take_snapshot().statistics("lineno")[:10]
    tracemalloc.stop()

    print(f"MODE={args.mode} SCENARIO={args.scenario} HORIZON={args.horizon} SEED={args.seed}")
    print(f"WALL_MS={wall_ms:.1f} MEM_CURRENT_MB={cur_bytes / (1024 * 1024):.2f} MEM_PEAK_MB={peak_bytes / (1024 * 1024):.2f}")
    print("\n--- TOP CPU (cumulative) ---")
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(args.top)
    print(buf.getvalue())
    print("--- TOP MEMORY (lineno) ---")
    for stat in top_mem:
        print(stat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

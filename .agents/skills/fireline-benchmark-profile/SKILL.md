---
name: fireline-benchmark-profile
description: >-
  Repeatable stdlib-only CPU and memory profiling workflow for FIRELINE using
  cProfile, pstats, tracemalloc, and existing benchmark scripts. Use when
  investigating slow startup, slow simulation/optimization execution, high memory
  usage, cache growth, redundant rollouts, or before proposing any performance
  optimization.
---

# FIRELINE Benchmark & Profile

Profile before optimizing. Use only standard Python tools (`cProfile`, `pstats`, `tracemalloc`, `time.perf_counter`) and existing benchmark runners — do not install profiling dependencies or propose GPU/PyTorch/Triton rewrites without measured evidence.

## Quick Profiler Helper

Run the zero-dependency helper script:

```powershell
.\.venv\Scripts\python.exe .agents/skills/fireline-benchmark-profile/scripts/profile_pipeline.py --scenario RESOURCE_CONTAINMENT --horizon 24 --mode rolling_horizon
```

Modes: `create`, `rolling_horizon`, `execute_with_bundle`, `strategic`.
See [scripts/profile_pipeline.py](./scripts/profile_pipeline.py).

## CPU Profiling Checklist

Inspect top functions by `cumulative` and `tottime` plus call counts (`ncalls`):
- Candidate generation (`generate_candidate_plans`) and routing (`compute_single_source_routes`, `build_traversability_grid`).
- Counterfactual evaluation (`evaluate_candidates`, rollout counts).
- Simulation advancement (`advance_checkpoint_one_step`, `PhysicsInformedSpreadModel.propose_spread`).
- Strategic projection (`assess_strategic_containment`, DAG attribution).
- Serialization and API overhead (`_serialize_frame`, `rle_encode_u8`, `_extract_routes`).

## Memory Profiling Checklist

Inspect `tracemalloc` top allocations and peak bytes across repeated calls:
- Defensive array copies in `SimulationState` / `SimulationCheckpoint`.
- Retained snapshots, step checkpoints, or step optimization artifacts (`retain_step_checkpoints`, `retain_step_optimization_artifacts`).
- Repeated frame serialization (`O(H)` incremental vs `O(H^2)` rebuild).
- Cache growth (`_sessions`, `_comparison_memo`, `OpsAnalystService._cache`, `blackout_service` caches).
- Compare `current` vs `peak` memory across 2–3 repeated runs to detect leaks.

## Existing Benchmark Runners (Reuse, Do Not Duplicate)

- Phase 7.2.4 suite: `.\.venv\Scripts\python.exe -m benchmarks.phase_7_2_4.runner`
- Containment comparison: `.\.venv\Scripts\python.exe benchmarks/containment_experiments/run_containment_experiments.py`
- 2×2 factorial: `.\.venv\Scripts\python.exe benchmarks/containment_experiments/run_phase73_2x2_comparison.py`
- 5-strategy strategic comparison: `.\.venv\Scripts\python.exe benchmarks/containment_experiments/run_strategic_containment_experiments.py`

## 8-Step Optimization Procedure

1. Profile the unmodified code and save baseline metrics.
2. Identify the single dominant bottleneck (call count × cost).
3. Document input dimensions, time complexity, space complexity, and measured baseline runtime/peak memory.
4. Form **one** concrete optimization hypothesis.
5. Modify only the responsible code path.
6. Re-run the identical benchmark/profile command (separating warm-up from measured repetitions).
7. Verify exact numerical/behavioral equivalence against baseline outputs and run relevant regression tests.
8. Keep the change only if it is both correct and materially faster/leaner; revert speculative micro-tweaks that obscure readability.

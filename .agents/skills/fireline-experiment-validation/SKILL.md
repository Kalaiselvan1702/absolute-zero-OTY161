---
name: fireline-experiment-validation
description: >-
  Scientifically fair experiment protocol for comparing FIRELINE wildfire
  containment strategies using identical starting checkpoints, paired seeds,
  common random numbers, standardized metrics, and honest limitation reporting.
  Use when designing, running, or reviewing containment benchmarks, factorial
  comparisons, or claims that one policy outperforms another.
---

# FIRELINE Experiment Validation

Follow this protocol whenever comparing dispatch, optimization, or wind-adaptation strategies in `E:\Ooty Hacks 2026\absolute_zero_fireline_package`. Never cherry-pick seeds, never declare superiority from a single run, and never hide trade-offs.

## Mandatory Fair-Comparison Controls

Every compared strategy in a block must share the **exact same**:
- Initial `POST_STEP` checkpoint (`compute_full_checkpoint_state_digest` verified).
- Ignition event(s), terrain, land-cover/water mask, and fuel/moisture layers.
- Weather timeline (including exact wind-shift step if any).
- Unit fleet, capacities, rates, cooldowns, speeds, and movement constraints.
- Simulation horizon (`horizon_steps`, `step_minutes`).
- Paired RNG seeds with `step_indexed_crn=True` when using stochastic spread models.

## Required Comparison Arms

Include at minimum:
1. No intervention (`HoldIdleDispatchPolicy`).
2. Legacy static baseline (`NearestFeasibleDispatchPolicy`).
3. Static risk-aware dispatch (`RiskAwareDispatchPolicy`).
4. Tactical rolling horizon (`strategic_layer_enabled=False`).
5. Strategic-tactical rolling horizon (`strategic_layer_enabled=True`, `separate_baseline_anchors=True`).
6. Any proposed candidate strategy.

For wind-adaptation claims, use the directional `PhysicsInformedSpreadModel` with a realistic off-stride wind shift and at least one connected idle unit. Never cite isotropic `StochasticNeighborBaselineSpread` as evidence of wind-driven spread adaptation.

## Required Reported Metrics

| Metric | Unit / Note |
|---|---|
| Affected cells / area | count / ha (`burning + burned + suppressed`) |
| Burned cells / area | count / ha (terminal `BURNED`) |
| Residual active fire | count / ha (final `BURNING`) |
| Newly ignited cells after cp | count (`affected_end - affected_cp`) |
| Containment / extinction time | minutes (only when actually extinguished; else `HORIZON_REACHED`) |
| Effective & wasted capacity | units + efficiency `%` (capacity on `SUPPRESSED` vs `BURNED`) |
| Travel distance | metres |
| Unit utilization | active units / total units `%` |
| Replanning & wind-shift replans | counts + `rollout_calls` + `fallback_steps` |
| Protected-region exposure | report `UNAVAILABLE` honestly if no real asset catalogue is loaded |
| Variability | mean, std, and **full per-seed table** across paired seeds |

## Reporting Discipline

Explicitly separate:
1. **Observed simulation outputs** (measured directly from the engine).
2. **Model projections** (strategic/lookahead estimates, never ground truth).
3. **Statistical summaries** (descriptive means/std vs valid exact inference).
4. **Synthetic/estimated assumptions** (non-calibrated parameters, water-barrier fleet isolation, finite fleet capacity).

## Existing Experiment Suites

- Containment overview: `benchmarks/containment_experiments/run_containment_experiments.py`
- 2×2 policy × wind-shift factorial: `benchmarks/containment_experiments/run_phase73_2x2_comparison.py`
- 5-strategy strategic comparison: `benchmarks/containment_experiments/run_strategic_containment_experiments.py`
- Phase 7.2.4 pipeline benchmark: `benchmarks/phase_7_2_4/runner.py`

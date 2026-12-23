# FIRELINE Phase 7.2.4 — Offline Benchmark & Scientific Hardening Report

## 1. Executive Scope & Scientific Distinctions

- **Suite Version:** `phase_7_2_4_v1` (`profile=standard`)
- **Timestamp (UTC):** `2026-12-22T16:34:54.592940+00:00`
- **Pipeline Benchmarked:** `capture checkpoint -> generate candidates -> evaluate counterfactuals -> rank candidates`

This report strictly separates five distinct evidentiary categories:

1. **Software correctness:** Verified by unit and integration tests for immutability, canonical digests, authoritative dispatch validation, CRN step alignment, exact rational Holm arithmetic, and fail-closed ranking gates.
2. **Computational performance:** Measured via warm-up-separated descriptive wall-clock min/median/max timings on this host hardware across small, medium, and 64x64 8-unit/40-target stress grids.
3. **Synthetic scenario behaviour:** Observed candidate generation, cooperative suppression, water-barrier isolation, and empirical rollout metrics on synthetic test fixtures only.
4. **Statistical evidence under documented assumptions:** Exact paired sign-flip symmetry tests and exact conditional McNemar tests under step-indexed CRN pairing over finite synthetic seed sets with exact-rational Holm step-down control. Confirmatory inference is suppressed whenever Monte Carlo estimation, incomplete batches, deterministic rollouts, or single-seed runs occur.
5. **Real-world wildfire validation:** NOT PERFORMED. All datasets, fuel proxies, weather series, asset records, and suppression parameters are synthetic and uncalibrated against observed wildfires.

### Explicit Non-Claims

- No global optimality claim (candidate generation is first-step bounded/beam or pruned-target).
- No operational field readiness or approval claim (operational_certification is always False).
- No calibrated Ooty/Nilgiris wildfire accuracy claim.
- No lives saved or monetary damage prevented claim.
- No statistical power claim inferred from minimum attainable p-values.

## 2. Environment & Measurement Methodology

- **Python:** `3.13.12 (tags/v3.13.12:1cbe481, Feb  3 2026, 18:22:25) [MSC v.1944 64 bit (AMD64)]`
- **Platform:** `Windows-11-10.0.26200-SP0` (`cpu_count=12`)
- **Dependencies:** `fireline=0.1.0`, `numpy=2.5.5`, `scipy=1.18.1`, `pandas=3.1.2`, `rasterio=1.5.2`, `pyproj=3.8.0`, `shapely=2.2.0`, `pytest=9.2.0`
- **Git HEAD:** `573c82c8897db6e21446b1b67e90b4dcffb0b651` (branch `main`, dirty_entries=`11`)
- **Methodology:** `warmup_runs=1`, `measured_runs=3`, timer=`time.perf_counter`. Descriptive wall-clock milliseconds only; no machine-specific pass/fail latency thresholds.

## 3. Suite A — Candidate Generation Benchmarks

| Benchmark | Grid | Targets (Sel/Tot) | Search Mode | Cands | Distinct Tac | Anchors Merged | n | Median (ms) | Min / Max (ms) |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| `cgen_dev64_s01` | 64x64 | 1/1 | `EXACT_ENUMERATION` | 7/12 | 4 | False | 3 | 165.49 | 163.33 / 202.10 |
| `cgen_dev64_s04_det_small_targets` | 64x64 | 2/5 | `EXACT_ENUMERATION` | 12/12 | 9 | False | 3 | 251.36 | 245.80 / 259.19 |
| `cgen_dev64_s04_det_full_targets` | 64x64 | 5/5 | `EXACT_ENUMERATION` | 12/12 | 11 | False | 3 | 317.64 | 299.92 / 322.85 |
| `cgen_dev64_s04_stoch` | 64x64 | 8/11 | `EXACT_ENUMERATION` | 6/6 | 5 | False | 3 | 319.90 | 311.28 / 334.26 |
| `cgen_stress64_4t_8c` | 64x64 | 7/40 | `BOUNDED_HEURISTIC_BEAM` | 8/8 | 7 | False | 3 | 247.22 | 243.46 / 277.02 |
| `cgen_stress64_8t_16c` | 64x64 | 8/40 | `BOUNDED_HEURISTIC_BEAM` | 16/16 | 15 | False | 3 | 264.36 | 259.72 / 276.69 |
| `cgen_coop_2u` | 10x10 | 1/1 | `EXACT_ENUMERATION` | 7/24 | 4 | False | 3 | 4.84 | 4.43 / 5.47 |
| `cgen_water_barrier_disconnected` | 10x10 | 1/1 | `TRIVIAL_EMPTY_ONLY` | 1/8 | 1 | True | 3 | 1.96 | 1.95 / 2.02 |
| `cgen_zero_fire` | 64x64 | 0/0 | `TRIVIAL_EMPTY_ONLY` | 1/8 | 1 | True | 3 | 1.89 | 1.88 / 1.98 |

## 4. Suite B — Counterfactual Evaluation Benchmarks

| Benchmark | Model / CRN | H | R | Cands (Eval/Inc/Skip/In) | Calls | Complete | Truncated | n | Median (ms) | Min / Max (ms) |
|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `eval_dev64_s01_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 6 | 1 | 7/0/0/7 | 7 | True | False | 3 | 605.37 | 591.04 / 648.50 |
| `eval_dev64_s04_det_4c` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 6 | 1 | 4/0/0/4 | 4 | True | False | 3 | 1192.03 | 1075.87 / 1210.13 |
| `eval_dev64_s04_det_12c` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 6 | 1 | 12/0/0/12 | 12 | True | False | 3 | 3291.68 | 3189.90 / 3321.65 |
| `eval_stress64_4c_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 4 | 1 | 4/0/0/4 | 4 | True | False | 3 | 876.93 | 832.45 / 889.23 |
| `eval_stress64_16c_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 4 | 1 | 16/0/0/16 | 16 | True | False | 3 | 2339.10 | 2234.94 / 2354.90 |
| `eval_stress64_16c_budget_truncated` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 4 | 1 | 6/0/10/16 | 6 | False | True | 3 | 963.41 | 943.76 / 1085.54 |
| `eval_coop_2u_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 6 | 1 | 7/0/0/7 | 7 | True | False | 3 | 26.14 | 23.77 / 27.85 |
| `eval_water_barrier_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 4 | 1 | 1/0/0/1 | 1 | True | False | 3 | 9.83 | 9.74 / 10.54 |
| `eval_zero_fire_det` | `reduced_order_physics_mtt` (`DETERMINISTIC_PHYSICS_NO_RNG`) | 4 | 1 | 0/1/0/1 | 1 | False | False | 3 | 9.03 | 8.51 / 11.88 |
| `eval_dev64_s04_stoch_r1` | `stochastic_8_neighbor_baseline` (`VERIFIED_CELLWISE_STEP_INDEXED_CRN`) | 6 | 1 | 6/0/0/6 | 6 | True | False | 3 | 1724.45 | 1617.20 / 1735.82 |
| `eval_dev64_s04_stoch_r4` | `stochastic_8_neighbor_baseline` (`VERIFIED_CELLWISE_STEP_INDEXED_CRN`) | 6 | 4 | 6/0/0/6 | 24 | True | False | 3 | 6930.49 | 6813.81 / 7186.29 |
| `eval_dev64_s04_stoch_r4_budget_truncated` | `stochastic_8_neighbor_baseline` (`VERIFIED_CELLWISE_STEP_INDEXED_CRN`) | 6 | 4 | 2/0/4/6 | 8 | False | True | 3 | 2476.44 | 2347.05 / 2607.22 |
| `eval_dev64_s04_stoch_r8` | `stochastic_8_neighbor_baseline` (`VERIFIED_CELLWISE_STEP_INDEXED_CRN`) | 6 | 8 | 6/0/0/6 | 48 | True | False | 3 | 13189.16 | 13148.37 / 13241.95 |

## 5. Suite C — Ranking & Statistical Evidence

| Benchmark | Completeness | Applicability | Confirmatory | Official Eligible | Winner | K | MC Hyps | Holm Rej | n | Median (ms) | Min / Max (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `rank_dev64_s01_det` | `COMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | True | `cand_de92fd5fa589615b` | N/A | 0 | 0 | 3 | 4.06 | 3.95 / 4.18 |
| `rank_dev64_s04_det_12c` | `COMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | True | `cand_bb6d416dbc86e92b` | N/A | 0 | 0 | 3 | 8.19 | 8.08 / 8.66 |
| `rank_stress64_16c_det` | `COMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | True | `cand_cc8da2afaf3225d6` | N/A | 0 | 0 | 3 | 8.65 | 8.22 / 9.31 |
| `rank_stress64_budget_truncated_exploratory` | `INCOMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | False | `None` | N/A | 0 | 0 | 3 | 3.81 | 3.47 / 4.27 |
| `rank_coop_2u_det` | `COMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | True | `cand_957ddd0feea23fe6` | N/A | 0 | 0 | 3 | 3.85 | 3.74 / 3.89 |
| `rank_water_barrier_det` | `COMPLETE` | `NOT_APPLICABLE_DETERMINISTIC` | `SUPPRESSED` | True | `cand_2e38e77b22c314a4` | N/A | 0 | 0 | 3 | 0.28 | 0.28 / 0.29 |
| `rank_dev64_s04_stoch_r1` | `COMPLETE` | `NOT_APPLICABLE_SINGLE_SEED` | `SUPPRESSED` | True | `cand_8a3958009a4c4d7c` | N/A | 0 | 0 | 3 | 2.94 | 2.92 / 3.35 |
| `rank_dev64_s04_stoch_r4_exact` | `COMPLETE` | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | True | `cand_8a3958009a4c4d7c` | 30 | 0 | 0 | 3 | 8.44 | 8.25 / 9.23 |
| `rank_dev64_s04_stoch_r4_mc_suppressed` | `COMPLETE` | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `SUPPRESSED` | True | `cand_8a3958009a4c4d7c` | N/A | 11 | 0 | 3 | 10.88 | 9.88 / 10.96 |
| `rank_dev64_s04_stoch_r8_exact` | `COMPLETE` | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | True | `cand_8a3958009a4c4d7c` | 30 | 0 | 0 | 3 | 9.51 | 9.29 / 11.73 |

### Cooperative, Asset-Tier & Baseline Comparison Highlights

- **`rank_dev64_s01_det`**: rank-1 `cand_de92fd5fa589615b` (`ALTERNATIVE_ENGAGEMENT_CELL`, secondary=['COOPERATIVE_COALITION'], assignments=2, anchor_roles=[]), `new_exposed_crit_mean=None`, `new_ignited_area_ha_mean=0.0`, `non_containment_rate=0.0`, `containment_time_min=30.0`, relation=`DETERMINISTIC_STRICTLY_BETTER` (deciding `operational_costs.capacity_consumed_units`).
- **`rank_dev64_s04_det_12c`**: rank-1 `cand_bb6d416dbc86e92b` (`RESERVE_HOLD_IDLE_VARIANT`, secondary=['RESERVE_HOLD_IDLE_VARIANT'], assignments=1, anchor_roles=[]), `new_exposed_crit_mean=0.0`, `new_ignited_area_ha_mean=10.0`, `non_containment_rate=1.0`, `containment_time_min=60.0`, relation=`DETERMINISTIC_STRICTLY_BETTER` (deciding `operational_costs.travel_distance_m`), top5_exposed_criticality_means=[0.0, 0.8].
- **`rank_coop_2u_det`**: rank-1 `cand_957ddd0feea23fe6` (`ANCHOR_NEAREST_FEASIBLE`, secondary=['COOPERATIVE_COALITION'], assignments=2, anchor_roles=['nearest_feasible']), `new_exposed_crit_mean=None`, `new_ignited_area_ha_mean=0.0`, `non_containment_rate=0.0`, `containment_time_min=10.0`, relation=`IDENTICAL_TO_BASELINE` (deciding `None.None`); comparator `cand_2e38e77b22c314a4` (assignments=0) had `non_containment_rate=0.0`, `containment_time_min=20.0`.

## 6. Reproducibility, Order Invariance & Fail-Closed Gates

- **Deterministic pipeline repeat identical:** `True` (`dev64_s04_multi_ignition_det`)
- **Deterministic candidate & record input-order invariant:** `True`
- **Stochastic CRN pipeline repeat identical:** `True` (`dev64_s04_multi_ignition_stoch`, seeds=`[101, 102, 103, 104]`)
- **Stochastic candidate & record input-order invariant:** `True`
- **Combined candidate & record input-order invariant:** `True`
- **Deterministic budget-truncated batch rejected by default (`require_complete_batch=True`):** `True`
- **Stochastic multi-seed budget-truncated batch rejected by default (`require_complete_batch=True`):** `True`
- **Zero-fire `NOT_DETERMINABLE` batch rejected by default (`require_complete_batch=True`):** `True`
- **Zero-fire incomplete anchor rejected even under exploratory mode:** `True`

## 7. Replication Count & Seed Selection Sensitivity (Stochastic S04)

| Sweep | R | Seeds | Winner | Winner Category | Tie | Applicability | Confirmatory | K | Step-1 Attainable | Holm Rej | n | Eval Med (Min/Max ms) | Rank Med (Min/Max ms) |
|---|---:|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|
| `R1_seed_101` | 1 | `[101]` | `cand_8a3958009a4c4d7c` | `COOPERATIVE_COALITION` | False | `NOT_APPLICABLE_SINGLE_SEED` | `SUPPRESSED` | N/A | False | 0 | 3 | 1073.57 (1061.83/1115.51) | 2.19 (2.09/2.37) |
| `R4_seeds_101_104` | 4 | `[101, 102, 103, 104]` | `cand_8a3958009a4c4d7c` | `COOPERATIVE_COALITION` | False | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | 18 | False | 0 | 3 | 4577.72 (4430.28/4668.94) | 6.38 (5.55/7.26) |
| `R4_seeds_201_204` | 4 | `[201, 202, 203, 204]` | `cand_2e38e77b22c314a4` | `ANCHOR_NO_NEW_DISPATCH` | False | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | 18 | False | 0 | 3 | 4473.76 (4379.25/4593.44) | 6.47 (6.26/7.37) |
| `R8_seeds_101_108` | 8 | `[101, 102, 103, 104, 105, 106, 107, 108]` | `cand_8a3958009a4c4d7c` | `COOPERATIVE_COALITION` | False | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | 18 | False | 0 | 3 | 9832.88 (9185.81/9850.54) | 6.44 (6.29/6.73) |
| `R10_seeds_101_110` | 10 | `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]` | `cand_8a3958009a4c4d7c` | `COOPERATIVE_COALITION` | False | `APPLICABLE_STOCHASTIC_MULTI_SEED` | `ENABLED` | 18 | True | 3 | 3 | 11125.62 (11121.14/11969.61) | 6.72 (6.67/6.87) |

- **Distinct winners across sweeps:** `['cand_2e38e77b22c314a4', 'cand_8a3958009a4c4d7c']`
- **Disjoint R=4 seed sets agree on winner:** `False`
- **Note:** Sensitivity sweep measures empirical rank/winner variation across replication count R and disjoint CRN seed sets on synthetic data. Minimum attainable p-values and holm_step1_alpha_attainable reflect discrete sign-flip combinatorial bounds only, NEVER statistical power.

## 8. Known Integrity Limitations Documented for Review

### `LIMITATION_1_LEGACY_CHECKPOINT_DIGEST` — Legacy SimulationCheckpoint.checkpoint_digest omits dynamic controller/spread-model state

- **Details:** SimulationCheckpoint.checkpoint_digest (derived by _derive_checkpoint_digest in src/fireline/simulation/checkpoint.py) hashes simulation_id, boundary, step counters, causal_mode, step_indexed_crn, current_state arrays, ever_ignited_mask, completed, and active_ignition_ids, but does NOT cover controller_snapshot (unit positions, remaining capacities, cooldowns, assignments, suppression_effort), prepared_pre_dispatch, spread_model_snapshot dynamic fields (_edge_progress, _arrival_time, _wind_history), rng_state, config, or pending_ignitions_by_step. Phase 7.2.2/7.2.3.1 mitigated this at the optimization boundary via compute_full_checkpoint_state_digest() in src/fireline/optimization/_identity.py (stored in CandidateGenerationResult and DecisionContextIdentity), while SimulationCheckpoint.checkpoint_digest and ComparisonContext.checkpoint_digest still carry the legacy digest, and custom spread models without _CONFIG_ATTRS/_DYNAMIC_MUTABLE_ATTRS fall back to __dict__ hashing.
- **Protected module:** `src/fireline/simulation/checkpoint.py`
- **Requires separately authorized change:** `True`
- **Phase 7.2.4 disposition:** Documented only; checkpoint internals left unmodified per scope controls.

### `LIMITATION_2_HYPOTHESIS_RESULT_REENUMERATION` — Manually constructed statistical hypothesis objects can jointly forge quantized sum and exact p-value

- **Details:** CandidateMetricHypothesisResult.__post_init__ and CandidateRankingResult.__post_init__ (src/fireline/optimization/contracts.py) enforce exact rational formatting, lowest-terms reduction, power-of-two denominator divisibility, McNemar exact binomial consistency from (n_cb, n_bc), and Holm step-down order across the family. However, for PAIRED_SIGN_FLIP_SYMMETRY (EXACT_SIGN_FLIP_ENUMERATION), the result contracts do NOT independently re-enumerate raw sign-flip statistics or recompute quantized_paired_sum and exact_pvalue from RankedCandidateRecord.evaluation_record.replications. Therefore, a manually constructed (bypassing rank_evaluated_candidates) CandidateMetricHypothesisResult can jointly forge a consistent quantized_paired_sum and power-of-two exact_pvalue >= min_attainable_pvalue without raising a contract validation error.
- **Protected module:** `src/fireline/optimization/contracts.py`
- **Requires separately authorized change:** `True`
- **Phase 7.2.4 disposition:** Documented only; contracts left unmodified per scope controls.

## 9. Conclusions & Scope Boundaries

- **What was benchmarked:** End-to-end Phase 7.2 candidate generation, counterfactual evaluation (deterministic physics and step-indexed CRN stochastic neighbor baseline), lexicographic ranking, exact-rational Holm inference, budget truncation, disconnected water barriers, cooperative suppression, and zero-fire fail-closed handling.
- **What results establish:** Exact determinism on repeat runs, input-order invariance across evaluation and ranking, fail-closed rejection of incomplete/non-determinable batches, cooperative coalition advantage on synthetic burnout-threshold fixtures, and measurable sensitivity of stochastic rank/winner to seed choice at small replication counts (`R=4`).
- **What results do NOT establish:** Global multi-step optimality, statistical power, operational readiness, or physical accuracy against observed Ooty/Nilgiris wildfires.

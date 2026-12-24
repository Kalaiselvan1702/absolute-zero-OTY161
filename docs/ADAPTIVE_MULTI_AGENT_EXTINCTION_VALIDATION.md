# FIRELINE Phase 7: Adaptive Multi-Agent Extinction Optimiser — Validation & Swarm Evidence

> **Provenance & Scientific Boundaries:** All metrics, dispatch outcomes, sector classifications, terminal classifications, and timings in this document derive from software simulations executed offline in Python `3.13.12` using uncalibrated fire spread (`reduced_order_physics_mtt` or isotropic `stochastic_8_neighbor_baseline`), suppression thresholds, and synthetic/estimated terrain or resource profiles. Results do **NOT** constitute real-world Ooty/Nilgiris wildfire calibration or operational field certification. Protected asset exposure remains `UNAVAILABLE` unless an explicit asset catalogue is supplied.

---

## 1. Phase 7 Architecture & Swarm Workstreams

Executed with strict exclusive file ownership across specialized swarm agents coordinated against frozen interfaces in `src/fireline/optimization/extinction_contracts.py` ([PHASE7_SWARM_WORK_PLAN.md](PHASE7_SWARM_WORK_PLAN.md)):

| Module | Workstream Owner | Responsibility & Complexity |
| --- | --- | --- |
| `src/fireline/optimization/extinction_contracts.py` | Lead Orchestrator (`coordinator`) | Frozen shared contracts: `IncidentTerminalStatus`, `ExtendedTaskRole`, `FireSectorSummary`, `OperationalTaskDescriptor`, `OperationalTaskPlan`, `ResourceAssignmentDecision`, `UnassignedResourceExplanation`, `MultiAgentAssignmentPlan`, `ReplanTriggerEvent`, `UnifiedExtinctionDecision`. |
| `src/fireline/optimization/operational_tasks.py` | Agent 1 (`task-analyst`) | `OperationalTaskConfig` & `build_operational_task_plan(...)`: Moore-8 diagonal-safe surface fire fronts (`is_diagonal_corner_clear(..., require_both_orthogonal=True)`), dynamic wind/geometry sector partitioning (`FireSectorSummary`), role classification (`ExtendedTaskRole`), separated spread vs 4-connected crew components vs downwind spotting risk, and water/burned/suppressed/duplicate filtering. Complexity: $O(R C + B \log B + P)$ time, $O(R C)$ space. |
| `src/fireline/optimization/resource_assignment.py` | Agent 2 (`assigner`) | `ResourceAssignmentConfig` & `assign_resources_to_tasks(...)`: variable-fleet (zero 4/8 caps; tested up to $N=20$) capability-aware assignment using `OperationalResourcePackage`, single-counted crew+apparatus, Phase 6 depot/in-transit/water/recovery exclusions, single-source Dijkstra + Jonker-Volgenant matching (`scipy.optimize.linear_sum_assignment`), engagement conflict resolution, cooperative coalition rescue + diminishing returns via `resolve_cell_suppression_interval`, and explicit `UnassignedResourceExplanation` for every uncommitted resource. Complexity: $O(U R C \log(RC) + (U+T)^3 + T M U)$ time, $O(U T + R C)$ space. |
| `src/fireline/optimization/extinction_coordinator.py` | Agent 3 (`integrator`) | `ExtinctionCoordinatorConfig`, `CoordinatorStepContext`, `evaluate_replan_triggers(...)`, `classify_incident_terminal_status(...)`, `coordinate_extinction_step(...)`: strictly `CausalMode.CAUSAL_ONLY` + `STAGE1_PRE_DISPATCH`, shares one strategic projection per replan across `resource_demand` and `operational_tasks`, aligns depot logistics with multi-agent allocations, detects wind/spot/arrival/recovery/invalidation triggers (with empty-fleet deferral), and classifies 7 distinct terminal states (`EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `ACTIVE`). |
| `rolling_horizon.py`, `api/sessions.py`, `api/server.py`, `frontend/` | Lead Orchestrator (`coordinator`) | Exposed `RollingHorizonConfig.adaptive_multi_agent_mode=True`, `policy_mode="adaptive_multi_agent"`, `GET /api/simulations/{session_id}/extinction`, `session["extinction_decision"]`, TypeScript `UnifiedExtinctionDecisionPayload`, and `getSimulationExtinction`. |
| `tests/test_phase7_adaptive_extinction.py`, `benchmarks/adaptive_extinction_experiments/run_phase7_benchmarks.py` | Agent 4 (`validator`) | Independent Scenarios `A–Z`, §21 invariants, HTTP API parity tests, 5-arm × 10-block paired multi-seed benchmarks (325 runs), and `cProfile`/`tracemalloc` profiling. |

---

## 2. Integration Defects Discovered & Fixed During Swarm Audit

Independent auditing and adversarial testing surfaced three real cross-module defects that were reproduced, patched, and regression-verified:

1. **Refill Transit Target Assertion (`src/fireline/agents/controller.py`):**
   - *Cause:* Logistics-managed units entering `IN_TRANSIT_TO_WATER` had `status=UnitStatus.MOVING` with `assigned_target=None`, tripping `assert u.assigned_target is not None` in Stage 2 movement.
   - *Fix:* Guarded `execute_post_prepare_pre_spread` Stage 2 to skip `u.assigned_target is None` so `LogisticsRuntimeManager.step_advance` handles water-access transit safely in `step_post_spread`.
2. **Causal Spot-Ignition / Ignition Event Stripping (`src/fireline/simulation/engine.py` + `rolling_horizon.py`):**
   - *Cause:* `project_causal_decision_checkpoint` dropped `simulation_events=()`, preventing downstream demand, task, and adaptive triggers from observing realized `SPOT_IGNITION` / `IGNITION_ACCEPTED` events on `CAUSAL_ONLY` checkpoints; additionally, `RollingHorizonResult.latest_extinction_decision` retained pre-dispatch `ACTIVE` when the final step extinguished the last fire cell.
   - *Fix:* Retained strictly causal, already-realized `SPOT_IGNITION`, `IGNITION_ACCEPTED`, and `IGNITION_REJECTED` events with `ev.step <= checkpoint.next_step_index` (keeping `pending_ignitions_by_step=()`, `snapshots=()`, `agent_events=()`, and `history_retained=False`), and refreshed `latest_extinction_decision` terminal status via `classify_incident_terminal_status` upon completion.
3. **Tank-Empty Candidate Eligibility Discrepancy (`src/fireline/optimization/candidate_gen.py`):**
   - *Cause:* `generate_candidate_plans` allowed calibrated tank-empty units (`remaining_water_litres <= 1e-9` and `litres_per_suppression_unit is not None`) into tactical dispatch candidates, colliding with `apply_logistics_plan` routing the same unit to water refill (`ValueError: Forced dispatch unit ... is not AVAILABLE (status=MOVING)`).
   - *Fix:* Applied the `WATER_TANK_EMPTY_REQUIRES_REFILL` eligibility filter consistently in `generate_candidate_plans`, matching `dispatch.py` and `resource_assignment.py`.

---

## 3. Verification Results

| Check | Command | Observed Result |
| --- | --- | --- |
| Task Analyst Unit Tests | `.\.venv\Scripts\python.exe -m pytest tests\test_operational_tasks.py -q` | **`9 passed in 2.34s`** |
| Resource Assignment Unit Tests | `.\.venv\Scripts\python.exe -m pytest tests\test_resource_assignment.py -q` | **`10 passed in 2.27s`** |
| Phase 7 Adversarial A–Z & Invariants | `.\.venv\Scripts\python.exe -m pytest tests\test_phase7_adaptive_extinction.py -q` | **`16 passed in 9.58s`** |
| Phase 7.1–7.3 & Fullstack API Targeted | `.\.venv\Scripts\python.exe -m pytest tests\test_phase7_3_rolling_horizon.py tests\test_strategic_containment.py tests\test_fullstack_api.py tests\test_operational_tasks.py tests\test_resource_assignment.py -q` | **`58 passed in 108.89s`** |
| **Complete Offline Test Suite** | `.\.venv\Scripts\python.exe -m pytest -q` | **`508 passed, 2 warnings in 223.79s (0:03:43)`** (2 pre-existing `NotGeoreferencedWarning` in `test_raster_ingestion.py`; 0 failures, 0 skipped) |
| Frontend Production Build | `Push-Location frontend ; npm run build ; Pop-Location` (`tsc -b && vite build`) | **Exited 0 in `5.00s`** |

---

## 4. Paired Multi-Seed Benchmark & Profiling Summary

From [phase7_benchmark_report.md](../benchmarks/adaptive_extinction_experiments/results/phase7_benchmark_report.md) (`325` runs total across `A_NoIntervention`, `B_NearestFeasible_Static`, `C_RiskAware_Static`, `D_Strategic_Tactical_RH`, and `E_Adaptive_MultiAgent` from digest-verified identical initial `POST_STEP` checkpoints):

| Scenario Block (`n` paired seeds) | `A` Aff Mean | `B` Aff Mean | `C` Aff Mean | `D` Aff Mean | `E` Aff Mean | `E` Wasted Cap | `E vs D` Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `CONSTRAINED_COOPERATIVE_FLEET` (`n=5`) | 125.0 | 125.0 | 125.0 | **2.0** | **2.0** | **0.0** | Ties `D` (`5/5` ext); beats `C` (`-123.0`) |
| `MULTI_FRONT_CONCURRENT` (`n=5`) | 455.0 | 454.0 | 449.0 | 452.0 | **446.0** | **0.0** | **`5/5` wins** (`-6.0` vs `D`, `-3.0` vs `C`) |
| `WOODLAND_BASELINE` (`n=5`) | 462.0 | 453.0 | 434.0 | 443.0 | **418.0** | **0.0** | **`5/5` wins** (`-25.0` vs `D`, `-16.0` vs `C`) |
| `TERRAIN_BOUNDARIES` (`n=5`) | 431.0 | 423.0 | **241.0** | 291.0 | 261.0 | **0.0** | **`5/5` wins vs `D`** (`-30.0`, `5/5` ext); behind `C` (`+20.0`) |
| `HETEROGENEOUS_CAPABILITIES` (`n=5`) | 290.0 | 289.0 | 288.0 | 288.0 | **286.0** | **0.0** | **`5/5` wins** (`-2.0` vs `D` & `C`) |
| `SYNTHETIC_LOGISTICS_DEPOT_REFILL` (`n=5`) | 220.0 | 219.0 | 220.0 | 220.0 | **219.0** | **0.0** | **`5/5` wins** (`-1.0` vs `D` & `C`) |
| `RESOURCE_CONTAINMENT` (`n=5`) | 558.0 | 558.0 | 557.0 | **556.0** | 557.0 | **0.0** | Ties `C`, `0` wins / `5` losses vs `D` (`+1.0`) |
| `HIGH_WIND_SPREAD` (`n=5`) | 751.0 | 750.0 | 751.0 | **709.0** | 746.0 | **0.0** | Beats `C` (`-5.0`), behind `D` (`+37.0`) |
| `PHYSICS_180DEG_WIND_REVERSAL` (`n=5`) | 441.0 | 437.0 | **432.0** | 435.0 | 440.0 | **0.0** | Behind `D` (`+5.0`) & `C` (`+8.0`) |
| `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` (`n=20`) | 960.6 (±69.52) | 960.6 (±69.52) | 957.3 (±67.89) | **957.1 (±68.42)** | 958.5 (±69.24) | **0.0** | 5 wins / 3 ties / 12 losses vs `D` (mean Δ=`+1.4`) |

### `cProfile` & `tracemalloc` Measurements (`TERRAIN_BOUNDARIES` `H=36`, `replan_interval=6` & `N=12` Scaling)
- Unhooked median wall time (`TERRAIN_BOUNDARIES`): **`E_Adaptive_MultiAgent` = `4421.6 ms`** vs **`D_Strategic_Tactical_RH` = `5561.8 ms`** (~20.5% faster).
- Profiled `TERRAIN_BOUNDARIES_H36_AdaptiveMultiAgent` cold vs warm: `77521.3 ms` cold (`tracemalloc` peak **`7237.8 KiB`**), `77471.1 ms` warm (`7336.3 KiB`) vs `D` cold `8549.4 KiB` peak (`15.4%` lower peak heap than `D`). Top CPU hotspots in `E`: `coordinate_extinction_step` (`3.531 s`), `compute_single_source_routes` (`92` calls, `2.733 s`), `estimate_incident_resource_demand` (`1.470 s`), `assign_resources_to_tasks` (`1.468 s`), `assess_strategic_containment` (`0.358 s`).
- Fleet scaling (`N=12`, `H=16`): `38705.5 ms` profiled, `tracemalloc` current `2797.2 KiB` / peak **`9596.6 KiB`**.

---

## 5. Honest Scientific & Operational Limitations

1. **Deterministic Single-Step Bipartite Matching Trade-Off:** Because `E_Adaptive_MultiAgent` performs deterministic capability/marginal bipartite matching + cooperative rescue without evaluating counterfactual multi-step rollouts across alternative dispatch combinations, `D_Strategic_Tactical_RH` outperforms `E` on `HIGH_WIND_SPREAD` (`709.0` vs `746.0`) and `PHYSICS_180DEG_WIND_REVERSAL` (`435.0` vs `440.0`), while `E` maintains **`0.0` wasted capacity** across all 65 runs and achieves clear gains on `WOODLAND_BASELINE` (`-25.0`), `TERRAIN_BOUNDARIES` vs `D` (`-30.0`), `MULTI_FRONT_CONCURRENT` (`-6.0`), `HETEROGENEOUS_CAPABILITIES` (`-2.0`), `SYNTHETIC_LOGISTICS_DEPOT_REFILL` (`-1.0`), and `CONSTRAINED_COOPERATIVE_FLEET` (`2.0` aff, `5/5` extinguished vs `C`'s `125.0`).
2. **Duplicate Dijkstra Precomputation:** `estimate_incident_resource_demand` and `assign_resources_to_tasks` currently each compute single-source Dijkstra sweeps (`92` calls inside `TERRAIN_BOUNDARIES` `cProfile`). Sharing the per-unit route tables between demand and assignment is a straightforward future optimization.
3. **Horizon & Physics Scope:** `HIGH_WIND_SPREAD` uses a finite 72-step `WeatherSeries`; horizons beyond 72 require an extended weather series. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` uses isotropic `StochasticNeighborBaselineSpread` and must not be cited as wind-direction adaptation evidence.
4. **No Real-World Validation:** Suppression effort thresholds, travel speeds, water capacities, and depot timings remain uncalibrated simulation abstractions and never invent Ooty/Nilgiris asset or depot data.

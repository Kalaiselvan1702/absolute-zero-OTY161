# FIRELINE Phase 4: Environment-Driven Dynamic Incident Resource Demand Validation

**Status:** IMPLEMENTED AND VERIFIED  
**Scope:** Causal environment-driven dynamic incident resource-demand estimation integrated into Phase 7.3 rolling-horizon planning and live read-only HTTP session state (`GET /api/simulations/{session_id}/demand`).

> [!IMPORTANT]
> All demand counts and capacities reported by this module use the current abstract depletable `UnitSpec` contract and engine capacity units (`suppression_capacity_units`). They do **not** represent human firefighter headcounts, crew types, fire engines, helicopters, air tankers, water tenders, or calibrated real-world Ooty dispatch prescriptions. No unverified external data or preset unit count (`4`, `6`, `8`, `10`, `20`) is assumed or prescribed.

---

## 1. Architecture & strict separation of resource quantities

Implemented in [resource_demand.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/resource_demand.py) and re-exported in [optimization/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/__init__.py) and [fireline/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/__init__.py).

`ResourceDemandAssessment` explicitly separates seven non-interchangeable quantities (`InventoryAllocationBreakdown`, `ResourceShortfallReport`, `RecommendedUnitAssignment`):

1. **Available (configured) inventory (`configured_count`, `configured_unit_ids`):** Exact abstract `UnitSpec` units present in the scenario checkpoint (`AgentRuntimeState`).
2. **Estimated unconstrained incident demand (`estimated_required_abstract_units`, `[lower_bound, upper_bound]`, `required_suppression_capacity_units`):** Environment- and physics-derived workload (`OperationalTaskSpec` set) inside each Phase 2 / traversability partition, packed against local burnout/spread deadlines using a single-unit capability profile (`ReferenceUnitCapabilityProfile`). Never capped by or set to a preset fleet size.
3. **Currently deployable inventory (`deployable_count`, `deployable_unit_ids`):** Available idle units with `remaining_cooldown_minutes <= 1e-9`, `remaining_capacity_units >= min_dispatch_capacity_units`, and at least one Dijkstra-reachable, solo-burnout-feasible operationally necessary task.
4. **Optimal marginal deployment (`optimal_recommended_deployment`):** Greedy two-pass (multi-front coverage first, then remaining deployable units) assignment of currently deployable units sorted by `(expected_spread_prevented_cells + 0.35 * priority_score) / (1 + 0.08 * eta_minutes)`. Units with zero or negative net benefit remain idle with explicit `idle_deployable_unit_reasons`.
5. **Committed inventory (`committed_count`, `committed_unit_ids`):** Units currently `DISPATCHED`, `MOVING`, or `SUPPRESSING`.
6. **Unavailable inventory (`unavailable_count`, `unavailable_reasons`):** Exhausted, on `COOLDOWN`, or water/terrain/burnout-isolated units (`UNREACHABLE_ALL_TARGETS_WATER_OR_TERRAIN_BLOCKED`, `NO_BURNOUT_FEASIBLE_OR_CAPACITY_MATCHED_TASK`).
7. **Resource shortfall (`shortfall_abstract_units`, `shortfall_capacity_units`, `shortfall_by_partition`):** Honest deficit relative to deliverable configured capacity (`deployable + committed`) and per-partition concurrency constraints, plus explicit booleans `extinction_feasible_under_current_inventory` and `containment_feasible_under_current_inventory`.

---

## 2. Input & capability availability matrix

Every assessment audits and tags what the current dataset/checkpoint actually provides via `input_availability_matrix` and `confidence_status`:

| Signal / Layer | Resolved Provenance in Current Engine | Behavior When Absent |
| :--- | :--- | :--- |
| **Fire state & fuel remaining** | Authoritative `SimulationState` (`CellState`, `fuel_remaining`) | Required from simulation checkpoint |
| **Weather (wind speed & direction)** | Causal at current step from `FirelineDataset.weather` (`CAUSAL_WEATHER_SERIES:*`) or `EstimatedFuelWeatherProfile` (`ESTIMATED_PROFILE:*`) | Neutral wind factor (`1.0`), `0.0 m/s` speed, wider demand uncertainty bounds, sets `LOW_CONFIDENCE_MISSING_WEATHER` and adds `WEATHER_WIND_UNAVAILABLE` warning |
| **Elevation & directional slope** | `dataset.elevation_m` when attached | Neutral slope factor (`1.0`) |
| **Landcover & water masks** | `dataset.get_layer("landcover_code")`, `WATER_LANDCOVER_CODE == 80` partitions | Uniform traversable domain outside non-burnable cells |
| **Fuel load & moisture** | `dataset.fuel_load_kg_m2`, `dataset.fuel_moisture_pct`, or explicit estimated profile | Marks `SCENARIO_ESTIMATED_NO_FIELD_CALIBRATION`; never fabricates Ooty field calibration |
| **Canopy cover (spotting lofting)** | `dataset.get_layer("canopy_cover_fraction")` when attached | Uses WorldCover class proxy where present + emits `CANOPY_COVER_UNAVAILABLE` warning |
| **Protected assets** | Supplied verified `AssetDataset` (`rasterize_assets_to_grid`) | Marked `UNAVAILABLE` + warning; zero fabricated values |
| **Unit logistics & human crews** | Abstract depletable `UnitSpec` only (`ABSTRACT_DEPLETABLE_UNITSPEC_ONLY`) | No human headcount, apparatus count, shift/rest, or resupply delays claimed |

---

## 3. Mathematical demand methodology & complexity

### A. Fireline intensity, operational necessity & task pruning
- Burning cells are grouped into 8-connected fire fronts (`_find_connected_fire_fronts`) enforcing Phase 2 `is_diagonal_corner_clear(..., require_both_orthogonal=True)` across `CellState.NON_BURNABLE` / water cells.
- For each burning cell $i$, adjacent unburned-fuel edges $e_i$ (respecting Phase 2 diagonal corners) and Phase 7.3 causal strategic projection (`downstream_spread_by_cell`) determine whether the cell is **operationally necessary** (`e_i > 0` or `downstream > 0.05` or `asset_criticality > 0`) versus `SELF_EXTINGUISHING_LOW_PRIORITY` (eliminating interior already-ringed cells from unit demand).
- Required effort $E_i^{\text{rem}} = \max(0, \text{SuppressionConfig.required\_effort\_units}(f_i) - E_i^{\text{applied}})$.
- Head intensity proxy `compute_fireline_intensity_proxy_kw_per_m` is computed cleanly from causal wind, maximum downhill/uphill slope factor across neighbors, fuel load, and fuel moisture multiplier. This separates physical intensity from abstract suppression capacity units.

### B. Unconstrained partition-aware temporal deadline packing (`_derive_required_units_for_tasks`)
Inside each static traversability component $p$ (`get_static_traversability_components`, respecting `WATER_LANDCOVER_CODE == 80`):
1. Capacity lower bound: $K_p^{\text{cap}} = \lceil (\sum_{t \in T_p} E_t^{\text{rem}}) / (C_{\text{ref}} \cdot \eta_{\text{ref}}) \rceil$.
2. Earliest-deadline sequential packing: Tasks in $T_p$ are ordered by `(time_to_burnout_minutes, -priority_score, row, col)` with effective operational deadline $d_t = \max(1.0, \min(t_{\text{burnout}}, t_{\text{escape}}) / s_{\text{urg}} - m_{\text{safety}})$ where `safety_margin_min = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN` ($5.0$ min). Abstract partition units greedily reuse capacity across sequential tasks within cooldown + grid Euclidean travel + service duration, spawning another abstract unit whenever $t_{\text{finish}} > d_t$ or remaining capacity is exhausted.
3. Component demand $K_p = \max(K_p^{\text{cap}}, |H_p|)$ (for traversable $p > 0$), summed across partitions. Uncertainty `[lower, upper]` varies urgency scale (`[0.75, 1.35]`, widening to `[0.65, 1.55]` when weather is absent) and effective capacity efficiency (`[0.85, 1.15]`).
4. **Marginal diminishing-returns curve (`demand_versus_capacity_curve`):** Adds single reference abstract units up to `max_curve_units_cap` ($32$), stopping when all necessary tasks are covered or marginal spread prevented drops below `min_marginal_spread_prevented_cells` ($0.25$ cells).

### C. Hysteresis triggers (`should_recalculate_demand`) & strategic reuse
Recalculation triggers on: `INITIAL_DEMAND_ASSESSMENT`, `SPOT_IGNITION_TRIGGERED`, `WIND_SHIFT_TRIGGERED` ($\Delta\theta \ge 30^\circ$ or $\Delta v \ge 1.5\text{ m/s}$), `UNIT_AVAILABILITY_CHANGED`, `FIRE_EXTINGUISHED`, `NEW_ACTIVE_FIRE_DETECTED`, or `ACTIVE_PERIMETER_CHANGED` ($\ge 12\%$ relative change in burning cells), subject to `hysteresis_min_step_gap = 1`. Inside `run_rolling_horizon`, non-decision intermediate hysteresis calls reuse `last_strategic_assessment` (only recomputing a fresh strategic DAG on `WIND_SHIFT` or `SPOT_IGNITION` triggers).

### D. Computational complexity
- Per assessment: $O(|U_{\text{dep}}| \cdot |V| \log |V| + |F| \log |F|)$, where $|V| = R \times C$ is grid size ($4096$ cells for $64\times 64$), $|U_{\text{dep}}|$ is deployable unit count, and $|F|$ is active burning cell count. Memory is $O(|U_{\text{dep}}| \cdot |V|)$ transient route dicts and $O(|F|)$ task records.

---

## 4. Integration & modified files

- **New module:** [src/fireline/optimization/resource_demand.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/resource_demand.py)
- **Rolling-horizon integration:** [src/fireline/optimization/rolling_horizon.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/rolling_horizon.py) (`estimate_resource_demand`, `resource_demand_config`, `resource_demand_summary`, `latest_resource_demand`, `resource_demand_history`)
- **Backend API & session integration:** [src/fireline/api/sessions.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/api/sessions.py) and [src/fireline/api/server.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/api/server.py) (`GET /api/simulations/{session_id}/demand`, `resource_demand` summary inside session payloads, clean reset behavior)
- **Exports:** [src/fireline/optimization/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/__init__.py), [src/fireline/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/__init__.py)
- **Tests:** [tests/test_dynamic_resource_demand.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/tests/test_dynamic_resource_demand.py)
- **Benchmark harness & artifacts:** [benchmarks/resource_demand_experiments/run_demand_benchmark.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/benchmarks/resource_demand_experiments/run_demand_benchmark.py), [benchmarks/resource_demand_experiments/results.json](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/benchmarks/resource_demand_experiments/results.json)

---

## 5. Verification results

### A. Focused Phase 4 dynamic demand suite (`tests/test_dynamic_resource_demand.py` — Cases A–S + live API)
- `test_cases_a_b_small_vs_large_continuous_dense_fire` — PASS
- `test_cases_c_d_wind_single_front_vs_multiple_separate_fronts` — PASS
- `test_cases_e_f_g_dry_vs_moist_steep_vs_gentle_high_vs_low_continuity` — PASS
- `test_cases_h_i_water_partition_and_spot_ignition_new_task` — PASS
- `test_cases_j_k_l_depleted_cooldown_and_partially_unreachable_fleet` — PASS
- `test_cases_m_n_o_p_more_than_four_diminishing_returns_full_and_idle_deployment` — PASS
- `test_cases_q_r_time_dependent_containment_reduction_and_wind_shift_increase` — PASS
- `test_case_s_missing_weather_and_unavailable_inputs_honest_uncertainty` — PASS
- `test_live_api_demand_endpoint_and_session_lifecycle` — PASS

### B. Complete offline test suites (executed after final code edit)
- Targeted containment, API, water, spotting, rolling-horizon & demand suite:  
  `.\.venv\Scripts\python.exe -m pytest tests\test_dynamic_resource_demand.py tests\test_strategic_containment.py tests\test_fullstack_api.py tests\test_firebrand_spotting.py tests\test_water_firebreak_topology.py tests\test_phase7_3_rolling_horizon.py -q`  
  **Result:** `78 passed in 139.17s (0:02:19)` (0 failed, 0 skipped)
- Complete repository offline regression suite:  
  `.\.venv\Scripts\python.exe -m pytest -q`  
  **Result:** **`456 passed, 2 warnings in 261.45s (0:04:21)`** (the 2 warnings are pre-existing `rasterio.errors.NotGeoreferencedWarning` in `tests/test_raster_ingestion.py`).

---

## 6. Paired benchmarks, variable-fleet scaling & profiling (`results.json`)

Executed with paired CRN seeds `[20261219, 101, 202]`, advancing `HoldIdleDispatchPolicy` through each scenario's configured `checkpoint_step` before running strategic-tactical rolling-horizon (`lookahead_steps=8`, `strategic_horizon_steps=18`, `separate_baseline_anchors=True`) with `estimate_resource_demand=False` (`off`) vs `True` (`on`), using `tracemalloc` over a paired 12-step window (`cp_step..cp_step+12`).

### A. Curated scenarios (`off` vs `on`, horizon = 72)

| Scenario | Start `cp_step` | Affected (`off` / `on`) | Burned (`off` / `on`) | Remaining Burning (`off` / `on`) | Init Req / Dep / Shortfall | Peak Req Units (seeds) | Final Req Units | Median ms (`off` -> `on`) | Overhead % | Traced Peak KiB (`off` -> `on`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WOODLAND_BASELINE` | 12 | 426 / 426 | 389 / 389 | 29 / 29 | 6 / 2 / 4 | `[37, 37]` | 32 | 4162.46 -> 5680.85 | +36.48% | 5511.43 -> 5500.54 |
| `HIGH_WIND_SPREAD` | 12 | 718 / 718 | 685 / 685 | 25 / 25 | 13 / 1 / 12 | `[51, 51]` | 22 | 7124.99 -> 9337.44 | +31.05% | 5881.80 -> 5931.10 |
| `TERRAIN_BOUNDARIES` | 18 | 232 / 232 | 220 / 220 | 0 / 0 | 13 / 1 / 12 | `[25, 25]` | 0 (extinguished) | 4440.33 -> 5703.32 | +28.44% | 6129.12 -> 6157.08 |
| `RESOURCE_CONTAINMENT` | 12 | 556 / 556 | 540 / 540 | 8 / 8 | 9 / 0 / 9 | `[46, 46]` | 11 | 6273.98 -> 8325.74 | +32.70% | 4944.69 -> 4985.62 |

- **Non-interference invariant:** Across all 4 curated scenarios and all paired seeds, enabling dynamic demand estimation produced **bit-identical** fire containment counts (`affected`, `burned`, `burning`, `suppressed`, `rollout_calls`, `wind_shift_replans`).
- **Peak memory delta:** `< 155 KiB` across all runs (`~0.8%` peak `tracemalloc` delta on `HIGH_WIND_SPREAD` with spotting off).

### B. Spotting comparison on `HIGH_WIND_SPREAD` (`enable_spotting=False` vs `True`, seeds `[20261219, 101, 202]`)
- `spotting_disabled`: `mean_affected = 718.0`, `mean_burned = 685.0`, `peak_required_units = [51, 51]`, initial required = `13` (shortfall `12`), median runtime `7124.99 -> 9337.44 ms` (`+31.05%`).
- `spotting_enabled`: `mean_affected = 718.0`, `mean_burned = 683.67`, `peak_required_units = [47, 52]`, initial required = `14` (shortfall `13`, elevated by spot ignition on seed `20261219` at step 12), median runtime `8718.12 -> 10943.65 ms` (`+25.53%`), `peak_traced_kib`: `6913.70 -> 7067.66 KiB`.

### C. Variable fleet scaling invariant (`1`, `4`, `8` units, seed `20261219`)

| Scenario | Fleet | Configured | Init Required | Init Deployable | Init Recommended | Init Shortfall | Final Affected | Final Suppressed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TERRAIN_BOUNDARIES` ($H=24, cp=18$) | `1_unit` | 1 | **13** | 0 | 0 | 13 | 122 | 1 |
| `TERRAIN_BOUNDARIES` ($H=24, cp=18$) | `4_units` | 4 | **13** | 1 | 1 | 12 | 122 | 3 |
| `TERRAIN_BOUNDARIES` ($H=24, cp=18$) | `8_units` | 8 | **13** | 3 | 3 | 10 | 119 | 5 |
| `RESOURCE_CONTAINMENT` ($H=72, cp=12$) | `1_unit` | 1 | **9** | 0 | 0 | 9 | 558 | 0 |
| `RESOURCE_CONTAINMENT` ($H=72, cp=12$) | `4_units` | 4 | **9** | 0 | 0 | 9 | 556 | 8 |
| `RESOURCE_CONTAINMENT` ($H=72, cp=12$) | `8_units` | 8 | **9** | 2 | 1 | 7 | 517 | 18 |

This demonstrates directly that `estimated_required_abstract_units` (`13` on `TERRAIN_BOUNDARIES` at step 18; `9` on `RESOURCE_CONTAINMENT` at step 12) is **invariant to configured inventory size**, while `deployable`, `recommended`, `shortfall`, and downstream suppression scale smoothly as units are added.

### D. `cProfile` + `pstats` hotspot trace (`TERRAIN_BOUNDARIES`, seed `20261219`, `estimate_demand=True`)
- Total profiled `_run_arm` cumtime: `12611.72 ms` (`run_rolling_horizon`: `12556.35 ms`).
- `compute_single_source_routes` (`pathfinding.py:463`): `8667.39 ms` cumtime (`314` calls).
- `estimate_incident_resource_demand` (`resource_demand.py:700`): `2751.46 ms` cumtime across `31` calls (`40.89 ms` self time). Dominance comes from repeating per-unit Dijkstra routing over the `64x64` terrain when active perimeter or unit availability shifts. Future performance optimization can memoize single-source Dijkstra trees by `(position, movement_constraints_digest, occupied_hash)` within a checkpoint step.

---

## 7. Known scientific & operational limitations

1. **Abstract `UnitSpec` contract only:** No crew headcounts, agency resource types (Type 1/3/6 engine, hand crew, helicopter, dozer, VLAT), shift/rest rules, mutual-aid travel times, or resupply logistics exist yet.
2. **Solo suppression & uncalibrated heuristics:** `estimate_incident_resource_demand` uses solo burnout feasibility (`is_solo_action_burnout_feasible`) and reduced-order downstream spread proxies from strategic rollouts / unburned-edge risk; synergistic multi-unit attack on high-effort cells is not directly credited in individual task feasibility yet.
3. **Uncalibrated intensity & spotting inputs:** `fireline_intensity_kw_per_m` uses Phase 3 synthetic proxies and inherited abstract fuel/moisture maps (e.g., `SCENARIO_ESTIMATED_NO_FIELD_CALIBRATION`), not calibrated BehavePlus/FARSITE real-world suppression production tables.
4. **Sequential fleet invariance caveat on multi-unit runs:** At step 12/18 before dispatch divergence, `estimated_required_abstract_units` is strictly invariant to `configured_count` when configured units share identical capability medians; heterogeneous custom fleets slightly shift the empirical `ReferenceUnitCapabilityProfile` median.

---

## 8. Concrete next-stage roadmap (Phase 5 logistics & resource contracts)

To transition from abstract `UnitSpec` counts to operational multi-resource dispatch:
1. **Typed resource contracts (`contracts/units.py`):** Introduce immutable `ResourceTypeSpec` (e.g., `CREW_MODULE`, `ENGINE`, `TENDER`, `AIRCRAFT`) carrying headcount, apparatus count, shift/fatigue limits, water refill/resupply constraints, and fuel-specific line construction rates (m/min), keeping `UnitSpec` as an explicit adapter/compatibility layer.
2. **Regional depot & mutual-aid staging (`agents/staging.py`):** Model off-grid staging depots with road-network mobilization delay distributions so `shortfall_by_partition` can query mobilization lead times instead of assuming on-map spawn coordinates.
3. **Demand-coupled sector allocation & cooperative suppression:** Feed `OperationalTaskSpec` partition needs and `demand_versus_capacity_curve` directly into candidate generation (`candidate_gen.py`) when cooperative multi-unit tasks (`two_unit_suppression`) are enabled.

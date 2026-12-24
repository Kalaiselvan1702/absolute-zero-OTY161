# Phase 10 — Movement, Traversability & Dynamic Fleet Deployment Validation

**Workstreams:** Phase 10 Workstreams C & E (Dynamic Detection, Reserve Fleet Mobilisation & Realistic Movement/Logistics)  
**Calibration Status:** `UNCALIBRATED` *(all physical speed/slope/mobilisation presets carry explicit `UNCALIBRATED` provenance and literature sensitivity brackets from `docs/PHASE10_RESOURCE_MODEL_AND_CALIBRATION.md`)*  
**Grid Reference:** `100.0 m × 100.0 m` cells (`1.0 ha`), `100.0 m` orthogonal step, `141.421356 m` diagonal step, `600 s` (`10 min`) timestep.

---

## 1. Summary of Changes & Backward-Compatibility Contract

All changes are strictly additive or opt-in, preserving **100% backward compatibility** across all Phases 1–9 tests (`TraversabilityPolicy()` defaults `enable_terrain_cost_multipliers=False` and `phase10_terrain_physics=False`):

| Module | Additions & Responsibilities | Phases 1–9 Default Compatibility |
|---|---|---|
| [`src/fireline/agents/traversability.py`](../src/fireline/agents/traversability.py) | `MobilityMode`, `compute_tobler_campbell_foot_slope_multiplier`, `compute_vehicle_slope_multiplier`, `resolve_road_access_mask`, `StaticDijkstraDistanceMap`, `StaticDijkstraCache`, `DismountHandoffPlan`, `plan_vehicle_dismount_handoff` | When `enable_terrain_cost_multipliers=False` and `phase10_terrain_physics=False`, `_get_static_traversability_base` executes the exact Phase 1–9 uniform/legacy path unchanged. |
| [`src/fireline/agents/movement.py`](../src/fireline/agents/movement.py) | `MovementPhaseState`, `UnitTravelState`, `compute_maximum_step_distance_m`, `validate_route_against_traversability`, `create_travel_state`, `advance_travel_state`, `reroute_travel_state`, `build_unit_travel_state` | `advance_agent_movement` and `validate_route_continuity` preserve exact Phases 1–9 signatures and step semantics (`use_traversability_multipliers=False` default). |
| [`src/fireline/agents/dynamic_fleet.py`](../src/fireline/agents/dynamic_fleet.py) | `DetectionConfig`, `IgnitionDetectionRecord`, `UnitDeploymentTimeline`, `FleetInventoryLedger` (10 buckets, no 4-unit cap), `ReserveShortfallReport`, `DynamicFleetManager`, `build_synthetic_reserve_catalogue` | Curated Phases 1–9 scenarios (`WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `TERRAIN_BOUNDARIES`, `RESOURCE_CONTAINMENT`) remain untouched (`logistics=None`). |
| [`tests/test_phase10_fleet_and_movement.py`](../tests/test_phase10_fleet_and_movement.py) | 9 end-to-end test functions covering detection causality, finite reserves, 10-bucket ledger, Real Ooty honesty, slope/road/foot separation, dismount handoff, Dijkstra cache, continuous movement, water/pinch, rerouting, and checkpoint parity | Runs cleanly alongside existing Phase 2/6 logistics & topology test suites. |

---

## 2. Physics & Traversability Verification Tables

### 2.1 Foot vs. Vehicle Mobility Regimes (`phase10_terrain_physics=True`)

| Mobility Regime | Applicable Categories | Road Access Required | Max Slope Limit | Terrain Multiplier Formula (`enable_terrain_cost_multipliers=True`) |
|---|---|---|---|---|
| `FOOT` | `GROUND_CREW`, `WFM` (`SPECIALIST_SUPPRESSION_TEAM`) | No (off-road capable) | `40.0°` | `landcover_mult * exp(3.5 * tan(slope_deg))` (`1.0` on road, `1.50` flat timber, `1.35` shrub, `1.05` grass, `2.00` wetland) |
| `ROAD_ONLY_VEHICLE` | Type 1/3/4/5 `FIRE_ENGINE`, `WATER_TENDER` | Yes (`BLOCK_ROAD_REQUIRED` off-road) | `18.0°` engines / `14.0°` tenders | `road_cost_multiplier * (1.0 + 0.035 * slope_deg)` |
| `LIGHT_4X4_VEHICLE` | Type 6 Brush `FIRE_ENGINE` | No (off-road allowed; wetland `90` blocked) | `22.0°` | `offroad_vehicle_mult * (1.0 + 0.035 * slope_deg)` (`1.0` on road, `2.25` grass, `4.00` timber) |
| `HEAVY_DOZER` | `DOZER` (`SPECIALIST_SUPPRESSION_TEAM`) | No (off-road allowed; wetland `90` blocked) | `20.0°` | `offroad_vehicle_mult * (1.0 + 0.035 * slope_deg)` |

### 2.2 Tobler / Campbell Loaded Foot Slope Verification (`base_speed = 1.20 m/s` loaded, `1.40 m/s` Tobler path)

| Slope Angle (`deg`) | `tan(theta)` | Slope Multiplier `exp(3.5 * tan(theta))` | Effective On-Road Speed (`m/s` \| `m/600s`) | Effective Timber (`1.50×`) Speed (`m/s` \| `m/600s`) |
| :---: | :---: | :---: | :---: | :---: |
| `0°` | `0.0000` | `1.000` | `1.20 m/s` \| `720.0 m/600s` | `0.80 m/s` \| `480.0 m/600s` |
| `10°` | `0.1763` | `1.853` | `0.65 m/s` \| `388.5 m/600s` | `0.43 m/s` \| `259.0 m/600s` |
| `20°` | `0.3640` | `3.575` | `0.34 m/s` \| `201.4 m/600s` | `0.22 m/s` \| `134.3 m/600s` |
| `30°` | `0.5774` | `7.545` | `0.16 m/s` \| `95.4 m/600s` | `0.11 m/s` \| `63.6 m/600s` |
| `> 40°` | `> 0.8391` | `inf` (`BLOCK_SLOPE`) | Blocked (`traversable_mask = False`) | Blocked (`traversable_mask = False`) |

### 2.3 Continuous Movement & Mid-Route Rerouting Invariants (`src/fireline/agents/movement.py`)

1. **Speed Ceiling:** Every step enforces `maximum_distance = effective_speed_mps * elapsed_seconds`, where `effective_speed_mps = base_speed_mps / leg_multiplier` (`leg_multiplier >= 1.0`). Orthogonal legs are `100.0 m`; diagonal legs are `141.4213562373095 m`.
2. **Explicit Travel State (`UnitTravelState`):** Tracks `current_position`, `destination`, `planned_route`, `distance_remaining_m`, `effective_speed_mps`, `estimated_arrival_step`, `actual_arrival_step`, and `movement_state` (`IDLE`, `MOBILISING`, `TRAVELLING`, `ARRIVED`, `BLOCKED`).
3. **Mid-Route Rerouting Without Teleportation:** `reroute_travel_state(...)` starts strictly from `current_position`, preserves `accumulated_distance_m` across all reroutes, preserves sub-leg `leg_progress_m` only when the immediate next waypoint matches the previous route's active leg (never projecting forward progress onto a different heading), and validates the new route against water (`landcover_code == 80`) and diagonal corner-cutting (`can_step_diagonal`).

---

## 3. Static Single-Source Dijkstra Cache Complexity & Measured Speedup

### 3.1 Complexity Analysis

Let $R, C$ be grid rows and columns ($N = R \cdot C$), $G$ be the number of target goals queried per decision step, and $L$ be average path length ($\le R + C$).

- **Cold cache compute (`_compute_static_dijkstra_map`):** $O(N \log N)$ time and $O(N)$ memory (five read-only arrays: `distance_m`, `weighted_cost_m`, `parent_row`, `parent_col`, `path_len`).
- **Warm cache route query (`query_cached_static_routes`):** $O(G \cdot L)$ time, completely eliminating repeated $O(N \log N)$ heap expansions across rollouts, candidate generation, demand assessment, and multi-unit dispatch.
- **Cache key isolation:** `compute_traversability_digest` hashes `traversability_mask`, `cell_cost_multiplier`, `corner_cutting_rule`, `agent_category`, and `require_road_access`, guaranteeing zero cross-category leakage (e.g., `GROUND_CREW` vs. road-only `FIRE_ENGINE`) while keeping cache size strictly bounded by `OrderedDict` LRU (`max_entries=256`).

### 3.2 Measured Microbenchmark (`synthetic_dev_v0_1`, `64×64`, 8 target cells, 50 repeated calls)

Executed with `.\.venv\Scripts\python.exe` on `load_dev_dataset()` with `enable_terrain_cost_multipliers=True, phase10_terrain_physics=True`:

| Pathfinding Call Pattern (50 iterations, 8 goals) | Total Wall Time (`ms`) | Per-Call Time (`ms`) | Observed Speedup |
|---|---:|---:|---:|
| Uncached `compute_single_source_routes` | `902.86` | `18.06` | `1.0×` (baseline) |
| Cold `StaticDijkstraCache` (1st map build) | `36.63` | `36.63` | — |
| Warm `query_cached_static_routes` (50 hits) | `20.14` | `0.40` | **`44.8×`** |

---

## 4. Dynamic Detection, 10-Bucket Fleet Ledger & Real Ooty Honesty

### 4.1 Causal Detection Delay & Timeline Monotonicity

`DynamicFleetManager` enforces strict `CAUSAL_ONLY` detection gating:
- Before `detection_step = ignition_step + detection_delay_steps`, `get_causal_visible_burning_mask` hides undetected fire components and `request_reserve_mobilisation` / `record_incident_dispatch` reject pre-detection actions (`REJECTED_PRE_DETECTION` / `ValueError`).
- Every mobilised or dispatched unit tracks `UnitDeploymentTimeline` enforcing:
  $$\text{ignition\_step} \le \text{detection\_step} \le \text{dispatch\_step} \le \text{mobilisation\_start\_step} \le \text{departure\_step} \le \text{eta\_step}$$
  $$\text{departure\_step} \le \text{actual\_arrival\_step} \le \text{suppression\_start\_step}$$

### 4.2 Full 10-Category Inventory Ledger & Real Ooty Shortfalls

`FleetInventoryLedger` partitions `total_configured` (no 4-unit cap) across eight mutually exclusive state buckets (`initial_active + deployable_reserves + mobilising + travelling + committed + unavailable + fatigued_resting + refilling_maintenance == total_configured`) alongside `unfulfilled_external_requests`.

- **Finite Inventory:** Reserve mobilisation draws strictly from configured `ResourceDepot` stock (`LogisticsRuntimeManager`), enforces `mobilisation_delay_minutes` + physical travel ETA, and prevents duplicate `request_id` or double-booked unit requests.
- **Real Ooty (`REAL_OOTY_PUBLIC` / `REAL_PARTIAL_PUBLIC_LAYERS`) Honesty:** When `dataset.logistics is None` or configured depots/roads/stock cannot satisfy demand, `DynamicFleetManager` emits a `ReserveShortfallReport` with `shortfall`, `missing_category`, `estimated_lead_time_min=None` (when no infrastructure exists), and explicit `infeasible_reason` (e.g., `NO_CONFIGURED_RESERVE_INFRASTRUCTURE_REAL_OOTY`, `ROAD_ACCESS_OR_TERRAIN_UNREACHABLE`, `RESERVE_INVENTORY_EXHAUSTED`) without fabricating fire stations, roads, or water sources.
- **Opt-In Synthetic Reserve Catalogue (`build_synthetic_reserve_catalogue`):** Constructs explicit `SYNTHETIC` / `UNCALIBRATED` depots, water sources, `GROUND_CREW`, `TYPE_3_ENGINE`, `TYPE_6_BRUSH_ENGINE`, and `TACTICAL_TENDER_T1` packages for Phase 10 experiments without touching Phases 1–9 curated scenarios.

---

## 5. Verification Results & Remaining Limitations

### 5.1 Test Execution Summary

Command: `.\.venv\Scripts\python.exe -m pytest tests/test_phase10_fleet_and_movement.py tests/test_resource_logistics_and_staging.py tests/test_water_firebreak_topology.py tests/test_agents_traversability_and_pathfinding.py tests/test_agents_movement_and_dispatch.py -v`

- **Result:** `39 passed in 3.89s` (`9` new Phase 10 tests + `30` Phases 2/6 regression tests, zero failures, zero skipped assertions).

### 5.2 Remaining Scientific Limitations

1. **Uncalibrated Literature Parameters:** Tobler/Campbell slope multipliers, road vehicle speeds, and mobilisation delays are literature-grounded `UNCALIBRATED` estimates, not field-calibrated against Nilgiris/Ooty fire-service response logs.
2. **Isotropic Static Slope Impedance:** `TraversabilityGrid.cell_cost_multiplier` stores one isotropic scalar per cell, so downhill vs. uphill asymmetry along a given edge is approximated symmetrically using terrain steepness (`tan(slope_deg)`).
3. **No Aerial Graph Layer:** Ground and road graphs prohibit water traversal (`landcover_code == 80`); helicopter/aerial insertion remains unmodeled unless an explicit aerial transport graph is added in a future phase.
4. **Phases 1–9 Callers Unmodified:** Existing `pathfinding.py`, `dispatch.py`, and `catalogue.py` callers retain their exact Phases 1–9 behavior until Phase 10 optimizer/API integration enables `phase10_terrain_physics=True` and `StaticDijkstraCache` wiring.

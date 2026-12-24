# FIRELINE Phase 6: Operational Resource Logistics, Staging, Mobilisation, and Replenishment

> **Provenance & Scientific Boundaries:** This document records the software architecture, contracts, verification results, CPU/memory profiling measurements, and operational limitations of **FIRELINE Phase 6**. All logistics contracts, water capacities, refill extraction rates, mobilisation delays, and recovery gates are **scenario-configured or explicitly synthetic**. No depot inventories, vehicle locations, water reserves, or response times are fabricated for real-world Ooty / Nilgiris terrain (`configured: false` unless explicitly supplied in a scenario dataset).

---

## 1. Architecture Overview

Phase 6 extends the Phase 5 typed firefighting resource model (`OperationalResourcePackage`, `CrewSpec`, `ApparatusSpec`, `CapabilityContract`, `ResourceLifecycleState`) into an end-to-end, finite-resource operational logistics layer while preserving:

- **Python Backend Authority:** `MultiAgentController` owns `LogisticsRuntimeManager`, `advance_checkpoint_one_step` threads logistics decisions across decision intervals, and checkpoints isolate immutable state.
- **Zero Teleportation / Single-Location Ownership:** Every uniquely identified resource exists at exactly one `ResourceLocationKind` (`AT_INCIDENT`, `STAGING_DEPOT`, `IN_TRANSIT_TO_INCIDENT`, `IN_TRANSIT_TO_WATER`, `AT_WATER_ACCESS_POINT`, `RETURNING_TO_DEPOT`, or `RECOVERY_FACILITY`) and cannot occupy both a depot and incident runtime state simultaneously.
- **Hydrological & Terrain Fidelity:** Depot-to-incident mobilisation and unit-to-water refill routing reuse `find_shortest_path` + `TraversabilityPolicy` (`WATER_LANDCOVER_CODE == 80`, `CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR`, and per-unit `MovementConstraints`), bounded by a deterministic `RoutePlanCache`.
- **Causal & BLACKOUT Isolation:** Future logistics state and delayed ignitions never leak across causal decision boundaries; `BLACKOUT` causal replay remains strictly isolated.

---

## 2. Typed Staging, Depot, Water, and Recovery Contracts

Implemented in `src/fireline/contracts/logistics.py`, integrated with `FirelineDataset.logistics` (`src/fireline/contracts/dataset.py`), and exported via `fireline.contracts` and `fireline`:

| Symbol | Module | Role & Validation Guarantees |
| --- | --- | --- |
| `StagingStatus` | `contracts/logistics.py` | Explicit depot/water-source status (`OPERATIONAL`, `DEGRADED`, `CLOSED`, `DEPLETED`). |
| `ResourceLocationKind` | `contracts/logistics.py` | Exclusive physical location ownership enum. |
| `RecoveryKind` | `contracts/logistics.py` | Distinguishes `SUPPRESSION_COOLDOWN`, `VEHICLE_DOWNTIME`, `WATER_DEPLETION`, `CREW_RECOVERY`, `EQUIPMENT_MAINTENANCE`, and `OPERATIONAL_UNAVAILABILITY`. |
| `RecoveryPolicyConfig` | `contracts/logistics.py` | Per-resource duration, fatigue clearance requirement, and maintenance clearance gate. |
| `ResourceDepot` (`StagingLocation` alias) | `contracts/logistics.py` | Grid-placed depot (`row`, `col`), `ResourceCatalogue` inventory, default and per-category `mobilisation_delay_minutes`, optional `max_concurrent_mobilisations` bay limit, and `permitted_categories`. |
| `WaterSource` | `contracts/logistics.py` | Contiguous hydrological source cells with finite `available_water_litres` (no infinite refills unless `is_assumed_inexhaustible=True` explicitly in synthetic scenarios). |
| `WaterAccessPoint` | `contracts/logistics.py` | Explicit shoreline/hydrant extraction point linked to `source_id`, enforcing `extraction_rate_litres_per_min` and `permitted_apparatus_types` / equipment compatibility (`supports_package`). |
| `LogisticsNetworkConfig` | `contracts/logistics.py` | Validates uniqueness of depot IDs, water source/access IDs, nested resource/crew/apparatus/personnel IDs, and bounds/landcover rules against `FirelineDataset`. Preserves `road_layer_name: str | None` without inventing road networks. |

---

## 3. Resource Lifecycle State Transitions

`ResourceLifecycleState` (`src/fireline/contracts/resources.py`) extends Phase 5 with `RETURNING` and maps cleanly into legacy `UnitStatus` (`src/fireline/contracts/units.py`), with a critical controller fix in `MultiAgentController.step_post_spread` preventing ordinary cooldown timers from expiring units locked in `REFILLING` or `RECOVERING`:

```mermaid
stateDiagram-v2
    [*] --> STAGED
    STAGED --> AVAILABLE
    STAGED --> MOBILISING
    AVAILABLE --> MOBILISING
    AVAILABLE --> DISPATCHED
    AVAILABLE --> REFILLING
    AVAILABLE --> RECOVERING
    MOBILISING --> TRAVELLING
    MOBILISING --> AVAILABLE
    MOBILISING --> RETURNING
    TRAVELLING --> AVAILABLE
    TRAVELLING --> RETURNING
    TRAVELLING --> ENGAGING
    RETURNING --> AVAILABLE
    DISPATCHED --> TRAVELLING
    DISPATCHED --> ENGAGING
    DISPATCHED --> AVAILABLE
    ENGAGING --> COOLDOWN
    ENGAGING --> REFILLING
    ENGAGING --> RECOVERING
    COOLDOWN --> AVAILABLE
    REFILLING --> AVAILABLE
    REFILLING --> COOLDOWN
    REFILLING --> RECOVERING
    RECOVERING --> AVAILABLE
```

---

## 4. Mobilisation, Continuous Travel, and RoutePlanCache

Implemented in `src/fireline/agents/logistics.py` (`LogisticsRuntimeManager` and `RoutePlanCache`):

1. **Staging Check & Exclusion:** Only resources at `ResourceLocationKind.STAGING_DEPOT` in `AVAILABLE` state inside an `OPERATIONAL` depot within `max_concurrent_mobilisations` bays can be mobilised. Overlapping IDs between initial incident units and depot catalogues are rejected at `FirelineDataset` construction time.
2. **No Instantaneous Teleportation:** `request_mobilisation(...)` validates reachability under the unit's `MovementConstraints` (water traversal, slope threshold, diagonal corner clearance) and transitions the unit to `MOBILISING` for `depot.mobilisation_delay_for(category)` minutes before transitioning to `TRAVELLING`.
3. **Continuous Step Travel:** During `step_advance(...)`, travel distance advances by $\Delta d = 60 \cdot v_{\text{m/s}} \cdot \Delta t_{\text{avail,min}}$ along the planned `PlannedRoute` legs. Arrival occurs strictly when cumulative delay and leg traversal complete, promoting the unit from staging ownership into `incident_states`.
4. **Cancellation (`cancel_mobilisation`):** If still `MOBILISING` at the depot, cancellation restores `AVAILABLE` at the depot immediately; if already `TRAVELLING`, the unit transitions to `RETURNING` and routes back to its home depot rather than teleporting.
5. **Bounded `RoutePlanCache`:** 512-entry LRU (`OrderedDict`) keyed by `(id(dataset), start, goal, round(speed, 6), constraints, policy_params, fire_mask_blake2b_digest, sorted_occupied_cells)` avoiding quadratic re-planning across candidate steps while invalidating immediately on active perimeter or occupancy changes.

---

## 5. Water Extraction, Finite Depletion, and Calibration Discipline

- **Dispatch Guard (`src/fireline/agents/dispatch.py`):** Both `NearestFeasibleDispatchPolicy` and `RiskAwareDispatchPolicy` check `remaining_water_litres <= 1e-9` for calibrated units (`litres_per_suppression_unit is not None`) and exclude dry units with reason `WATER_TANK_EMPTY_REQUIRES_REFILL`.
- **Access & Apparatus Compatibility (`request_water_refill`):** Rejects uncalibrated resources (`NO_APPARATUS_FOR_REFILL`, `NO_CONFIGURED_WATER_TANK`, `APPARATUS_NOT_REFILL_COMPATIBLE`) cleanly. Routes compatible depleted units to the fastest reachable `WaterAccessPoint` with positive remaining source volume (`WATER_SOURCE_DEPLETED` and `NO_CONFIGURED_WATER_ACCESS_POINTS` handled explicitly).
- **Finite Extraction Math:** At `AT_WATER_ACCESS_POINT`, each simulation step extracts $\Delta V = \min(V_{\text{pending}}, r_{\text{extract}} \cdot \Delta t, V_{\text{source}})$ litres into the apparatus tank and subtracts $\Delta V$ from `WaterSourceRuntimeState.available_water_litres`. Once full or source-exhausted, the unit transitions back to `AVAILABLE` at the incident.

---

## 6. Recovery & Clearance Gates

Distinct from ordinary suppression `COOLDOWN`, `start_recovery(...)` and `step_advance(...)` enforce:

- Fixed recovery countdown (`recovery_remaining_minutes`) driven by `RecoveryPolicyConfig`.
- Non-timer human/safety gates (`maintenance_cleared`, `fatigue_cleared`). Even after countdown reaches `0`, units remain in `RECOVERING` with explicit reason `MAINTENANCE_CLEARANCE_REQUIRED` or `FATIGUE_CLEARANCE_REQUIRED` until `set_recovery_clearances(...)` clears the gate.

---

## 7. Demand Estimation & Bounded Logistics Scheduling

- **Demand Integration (`src/fireline/optimization/resource_demand.py`):**
  - Watches `logistics_manager.digest()` for `LOGISTICS_STATE_CHANGED` recomputation triggers.
  - Exposes `ResourceDemandAssessment.logistics_forecast` containing `staged_available_count`, `mobilising_count`, `travelling_incoming_count`, `refilling_count`, `recovering_count`, and per-unit `incoming_arrivals_within_horizon`.
  - **Strict Causal Inventory Separation:** Incoming staged resources NEVER inflate `deployable_count` before arrival; instead they feed arrival timelines and bounded wait-vs-immediate advisories (`WaitVsImmediateAdvisory`).
- **Bounded Scheduler (`src/fireline/optimization/logistics_scheduler.py`):**
  - `schedule_logistics_actions(...)` runs in $O(|R_{\text{staged}}| \cdot |T_{\text{bound}}| + |U_{\text{depleted}}| \cdot |A_{\text{water}}|)$ over at most 12 high-priority unserved/shortfall tasks, enforcing depot bays, terrain reachability, planning horizons, tank refill routing, idle-transit cancellation when `active_burning_cells_count == 0`, and optional execution via `MultiAgentController.apply_logistics_plan`.
  - Integrated into `run_rolling_horizon` (`RollingHorizonConfig.schedule_logistics`) and checkpoint execution (`advance_checkpoint_one_step(..., forced_logistics_plan=...)`).

---

## 8. API & Frontend Exposure

- **Terrain Catalogue (`src/fireline/api/catalogue.py`):** Adds `logistics` summary block reporting `configured: false` with empty `depots`, `water_sources`, and `water_access_points` for all curated scenarios (including `real_ooty_public_v1`).
- **Session Endpoint (`src/fireline/api/sessions.py` & `server.py`):** Adds `GET /api/simulations/{session_id}/logistics` returning authoritative per-resource positions, lifecycle states, routes, mobilisation ETA, remaining water, calibration status, refill/recovery progress, and unavailability reasons, plus `logistics_configured` on session payloads.
- **Frontend Contracts (`frontend/src/types/fireline.ts` & `frontend/src/api/client.ts`):** Added `'RETURNING'` to `ResourceLifecycleState`, `SessionLogisticsResource`, `SessionLogisticsPayload`, `SimulationSessionPayload.logistics_configured`, `TerrainPayloadRaw.logistics`, and `getSimulationLogistics`.

---

## 9. Modified & Added Files Inventory

| File | Scope |
| --- | --- |
| `src/fireline/contracts/logistics.py` | New Phase 6 depot, water source/access, recovery, and network contracts. |
| `src/fireline/contracts/resources.py` | Added `ResourceLifecycleState.RETURNING` and legal transitions. |
| `src/fireline/contracts/units.py` | Mapped `RETURNING -> UnitStatus.MOVING`. |
| `src/fireline/contracts/dataset.py`, `contracts/__init__.py`, `fireline/__init__.py` | Optional validated `FirelineDataset.logistics` and public exports. |
| `src/fireline/agents/logistics.py` | New `RoutePlanCache`, `LogisticsRuntimeManager`, events, refill & recovery logic. |
| `src/fireline/agents/controller.py` | Integrated `logistics_manager`, cloning, plan application, step advance & cooldown guard. |
| `src/fireline/agents/dispatch.py` | Added `WATER_TANK_EMPTY_REQUIRES_REFILL` feasibility guard. |
| `src/fireline/simulation/checkpoint.py`, `engine.py` | Added `logistics_digest` to checkpoint hashes and `forced_logistics_plan` to step execution. |
| `src/fireline/optimization/logistics_scheduler.py`, `__init__.py` | New bounded mobilisation/refill/cancellation/advisory scheduler. |
| `src/fireline/optimization/resource_demand.py`, `rolling_horizon.py` | Integrated `logistics_forecast` and `schedule_logistics` loop execution. |
| `src/fireline/api/catalogue.py`, `sessions.py`, `server.py` | Added terrain `logistics` block and `GET /api/simulations/{session_id}/logistics`. |
| `frontend/src/types/fireline.ts`, `frontend/src/api/client.ts` | Synchronized TypeScript contracts & client method `getSimulationLogistics`. |
| `tests/test_resource_logistics_and_staging.py` | Comprehensive Phase 6 regression tests covering Cases A–Y. |

---

## 10. Verification & Profiling Results

### Test Suites
- **Phase 6 & Core Resource / Rolling-Horizon Suite** (`.\.venv\Scripts\python.exe -m pytest tests\test_resource_logistics_and_staging.py tests\test_heterogeneous_resource_contracts.py tests\test_dynamic_resource_demand.py tests\test_agents_contracts_and_states.py tests\test_phase7_3_rolling_horizon.py -q`): **`48 passed in 58.05s`** (6 new multi-case Phase 6 test functions covering Cases A–Y).
- **Full-Stack API Regression Suite** (`.\.venv\Scripts\python.exe -m pytest tests\test_fullstack_api.py -q`): **`9 passed in 57.50s`**.
- **Complete Offline Regression Suite** (`.\.venv\Scripts\python.exe -m pytest -q`): **`473 passed, 2 warnings in 249.27s (0:04:09)`** (2 pre-existing `NotGeoreferencedWarning` in `tests/test_raster_ingestion.py`; 0 failures, 0 skipped).
- **Frontend Production Build** (`cd frontend && npm run build`, `tsc -b && vite build`): **Exited 0**, built cleanly in **4.89 s**.

### CPU & Memory Profiling (`cProfile` / `pstats` / `tracemalloc` / `time.perf_counter`)
Measured on a synthetic 32×32 terrain grid (water barrier wall `landcover == 80`, 4 incident resources with 1 depleted tank, 2 depots with 4 staged resources, 1 finite reservoir `WS1`, 2 access points `AP1`/`AP2`, 6 active ignitions):

| Operation | Measured Result | Notes |
| --- | --- | --- |
| `RoutePlanCache` (4 endpoint queries) | Cold: `1.082 ms` (`misses=4`) vs Hot: `0.0157 ms` (`hits=80`) | **`69.1x` speedup** on cache-hit queries |
| `schedule_logistics_actions` (cold vs warm) | Cold: `10.81 ms` (`misses=7`) vs Cached: `0.89 ms` (`hits=19`) | **`12.1x` speedup** with route cache reuse |
| `LogisticsRuntimeManager.step_advance` | `1.2687 ms` / step avg (10-step profile) | Negligible per-step simulation overhead |
| `estimate_incident_resource_demand` (with logistics) | `1552.785 ms` avg (10 calls inside `cProfile`) | Dominated by `propose_spread` (`4.821 s`) & `compute_single_source_routes` (`4.193 s`) |
| `tracemalloc` heap overhead (10-call loop) | Current: `638.5 KiB`, Peak: `841.1 KiB` | Bounded memory without unbounded cache growth |

---

## 11. Known Operational Limitations & Next-Stage Requirements

1. **No Real-World Ooty Logistics Inventory:** Unless external agency depot, hydrant, and apparatus telemetry are explicitly supplied in a scenario dataset, `real_ooty_public_v1` reports `configured: false` and operates solely with scenario-configured incident units.
2. **Road Network Layer Optional:** `LogisticsNetworkConfig.road_layer_name` validates optional configured road metadata if present; without a verified road graph, travel speeds remain bounded estimates (`ESTIMATED_SOFTWARE_TRAVERSABILITY_POLICY`) over terrain landcover and slope.
3. **Aerial / Multi-Hop Refill Tours Deferred:** Fixed-wing retardant bases, helicopter turnarounds, and multi-stop water-tender shuttle relays are not fabricated in this phase.
4. **Next Multi-Agent Optimization Phase Requirements:**
   - Include counterfactual depot pre-positioning branches in Phase 7.2/7.3 evaluation rather than relying solely on heuristic shortfall triggers.
   - Support coordinated multi-tanker water-shuttle pairing where ground engines are staged at access-restricted fronts without nearby `WaterAccessPoint` infrastructure.
   - Surface dedicated interactive staging depot and water-source overlays in the frontend map UI once backend logistics configurations are supplied for live scenarios.

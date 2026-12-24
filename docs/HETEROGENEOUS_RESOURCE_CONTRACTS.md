# FIRELINE Phase 5: Typed Firefighting Resource Contracts & Heterogeneous Fleet Architecture

**Status:** IMPLEMENTED AND VERIFIED  
**Scope:** Extensible, typed firefighting resource hierarchy (`PersonnelSpec`, `CrewSpec`, `ApparatusSpec`, `CapabilityContract`, `OperationalResourcePackage`, `ResourceCatalogue`, `ResourceLifecycleState`) integrated with `UnitSpec` backward compatibility, agent state & checkpoints, Phase 4 dynamic demand estimation, HTTP API serialization, and TypeScript frontend contracts.

> [!IMPORTANT]
> Physical capabilities that are not configured (headcount, apparatus tank capacity, calibration rates, fireline intensity thresholds) remain explicitly `None` (`UNKNOWN`) and are **never** fabricated or defaulted to zero. Legacy scenarios retain their existing abstract `UnitSpec` semantics without invented personnel counts.

---

## 1. Resource Architecture & Relationships

Implemented in [resources.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/resources.py) and re-exported from [units.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/units.py), [contracts/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/__init__.py), and [fireline/\_\_init\_\_.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/__init__.py).

| Contract | Purpose | Key Invariants |
| :--- | :--- | :--- |
| **`ResourceCategory`** | Enum of supported classifications | `ABSTRACT_LEGACY_UNIT`, `GROUND_CREW`, `FIRE_ENGINE`, `WATER_TENDER`, `SPECIALIST_SUPPRESSION_TEAM`, `CUSTOM_SUPPRESSION_RESOURCE` |
| **`PersonnelSpec`** | Staffing roles, qualifications, availability, fatigue | `headcount: int \| None` (`> 0` or `None`); `fatigue_fraction in [0, 1] \| None`; `recovery_minutes_remaining >= 0 \| None` |
| **`CrewSpec`** | Independent team definition | Holds `tuple[PersonnelSpec, ...]`, `nominal_headcount: int \| None`, `supported_task_categories`, `assigned_task_id`. Verifies `sum(personnel.headcount) == nominal_headcount` when both exist. |
| **`ApparatusSpec`** | Vehicle / pump equipment | Holds `apparatus_id`, `apparatus_type`, `transport_capacity_personnel`, `water_tank_capacity_litres`, `remaining_water_litres`, `refill_compatible`. Requires `0 <= remaining <= capacity` and rejects orphan `remaining_water_litres`. |
| **`CapabilityContract`** | Operational & physical ratings | Holds optional suppression, water, mobility, intensity, and crew-size parameters. Computes `unknown_capabilities` dynamically for all `None` attributes. |
| **`OperationalResourcePackage`** | Single deployable operational resource combining `CrewSpec`, optional `ApparatusSpec`, `CapabilityContract`, and `ResourceLifecycleState` | Enforces single counting, validates `crew.total_headcount <= apparatus.transport_capacity_personnel`, matches tank capacity consistency, and exposes `.to_unit_spec()`. |
| **`ResourceCatalogue`** | Deterministically sorted variable-size fleet container | Zero fixed fleet-size cap (`0..N`); enforces global uniqueness of `resource_id`, `crew_id`, `apparatus_id`, and `personnel_id`. |

---

## 2. Personnel & Apparatus Counting Rules (Zero Double-Counting)

1. **`OperationalResourcePackage.total_personnel_headcount`:** Counts distinct personnel **once** per operational package from `crew.total_headcount` (or `capabilities.crew_size`). Legacy `ABSTRACT_LEGACY_UNIT` entries always return `None`.
2. **One apparatus with crew stays one package:** A fire engine carrying 4 crew members contributes `total_operational_packages += 1`, `apparatus_count += 1`, `crew_count += 1`, and `known_personnel_headcount += 4`. Individual firefighters are never emitted as separate fleet packages.
3. **Cross-package uniqueness (`ResourceCatalogue.__post_init__`):** Any attempt to assign the same `crew_id`, `personnel_id`, or `apparatus_id` across two `OperationalResourcePackage` objects raises `ValueError`, preventing shared teams or trucks from being double-counted.
4. **Honest partial totals:** `exact_personnel_headcount` returns an integer **only** if every configured package has known headcount; otherwise it returns `None` alongside `known_personnel_headcount` and `packages_with_unknown_headcount`.

---

## 3. Lifecycle State Machine & Capacity Separation

Implemented `ResourceLifecycleState` alongside simulation-loop `UnitStatus`:
- **States:** `AVAILABLE`, `MOBILISING`, `TRAVELLING`, `ASSIGNED`, `SUPPRESSING`, `REFILLING`, `COOLDOWN`, `RECOVERING`, `UNAVAILABLE`.
- **Directed transitions (`LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS`):** Validated by `is_legal_resource_lifecycle_transition` and `validate_resource_lifecycle_transition` (raises `InvalidResourceLifecycleError`). Impossible shortcuts such as `COOLDOWN -> SUPPRESSING`, `RECOVERING -> SUPPRESSING`, `REFILLING -> SUPPRESSING`, `MOBILISING -> SUPPRESSING`, `UNAVAILABLE -> ASSIGNED`, and `AVAILABLE -> SUPPRESSING` are strictly rejected.
- **Separation from water and capacity:** `AgentRuntimeState` in [agents/contracts.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/agents/contracts.py) tracks `lifecycle_state`, `remaining_capacity_units`, and `remaining_water_litres` independently. A unit may be `AVAILABLE` with `remaining_water_litres == 0.0` (classified as `WATER_TANK_EMPTY` unavailable for water-dependent demand) or `UNAVAILABLE` with positive water reserves.
- **Calibrated vs uncalibrated water depletion ([controller.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/agents/controller.py)):** Suppression consumes `remaining_water_litres` only when `capabilities.litres_per_suppression_unit` is explicitly configured; uncalibrated tanks retain their exact configured litres without fabricated unit-to-litre guesses.

---

## 4. Schema & Backward-Compatibility Migration

1. **Legacy `UnitSpec` preservation ([units.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/units.py)):** Retains every positional and keyword constructor parameter unchanged, adding an optional trailing `resource_profile: OperationalResourcePackage | None = None` field and `.as_resource_package()` helper via `wrap_legacy_unit_spec()`.
2. **Dataset normalization ([dataset.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/dataset.py)):** `FirelineDataset` normalizes mixed `UnitSpec | OperationalResourcePackage` sequences via `.to_unit_spec()` and exposes `.resource_catalogue`.
3. **Checkpoint compatibility ([checkpoint.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/checkpoint.py), [agents/contracts.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/agents/contracts.py)):** `AgentRuntimeState.to_snapshot_dict()` preserves all existing keys and appends only primitive JSON-safe typed fields (`lifecycle_state`, `resource_category`, `is_abstract_legacy`, `personnel_headcount`, `apparatus_id`, `apparatus_type`, `water_tank_capacity_litres`, `remaining_water_litres`), keeping `freeze_snapshot` fast-path immutability intact.

---

## 5. Unknown Capabilities & Phase 4 Demand Integration

Extended [resource_demand.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/resource_demand.py) without modifying its environment-driven mathematical core:
- Preserves `estimated_required_abstract_units`, `required_suppression_capacity_units`, inventory counts, and shortfall reports.
- Pre-caches `spec.as_resource_package()` once per demand call (`ResourceCatalogue`), avoiding repeated construction across targets.
- Enforces `supported_task_categories`, `max_fireline_intensity_kw_per_m`, `effective_range_cells`, and `WATER_TANK_EMPTY` / `ON_REFILLING` / `ON_RECOVERING` deployability checks.
- Exposes `capability_mapping_status`, `configured_resource_summary`, `typed_demand_by_category`, `headcount_demand_estimate`, and `water_litres_demand_estimate`:
  - **Legacy abstract fleet (`ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING`):** Keeps `headcount_demand_estimate = None`, `water_litres_demand_estimate = None`, `typed_demand_by_category = {}`, and emits explicit missing-mapping warnings.
  - **Partial typed fleet without calibrated productivity (`PARTIAL_TYPED_RESOURCES_MISSING_PRODUCTIVITY_MAPPING`):** Emits category matches where known while keeping `headcount_demand_estimate = None`.
  - **Configured typed fleet (`CONFIGURED_TYPED_CAPABILITY_MAPPING`):** Proportionally splits necessary task workload across eligible configured categories (`typed_demand_by_category`) and estimates headcount / litres only when explicit crew sizes, provenance, and `litres_per_suppression_unit` mappings are present.

---

## 6. Backend API & Frontend Changes

- **[catalogue.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/api/catalogue.py):**
  - Replaced hardcoded `WEST`/`EAST` 2-value partition assumption in terrain unit serialization with dynamic `partition_name_by_code` (`MAIN`, `WEST`/`EAST`, or `COMP_N`).
  - Added `_serialize_terrain_unit` returning legacy fields plus `resource_category`, `is_abstract_legacy`, `lifecycle_state`, `personnel_headcount`, `crew_id`, `apparatus_id`, `apparatus_type`, `water_tank_capacity_litres`, `remaining_water_litres`, `supported_task_categories`, and `unknown_capabilities`.
  - Added `resource_catalogue_summary` to terrain payloads and replaced fixed `"U01–U04"` wording in dynamic provenance rows with `len(dataset.units)`.
- **[sessions.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/api/sessions.py):** Updated `_serialize_unit_snapshot` to pass typed resource & water runtime metadata to live session frames without altering existing keys.
- **Frontend ([fireline.ts](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/frontend/src/types/fireline.ts), [DigitalTwinMap.tsx](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/frontend/src/components/map/DigitalTwinMap.tsx), [CommandOverviewView.tsx](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/frontend/src/views/CommandOverviewView.tsx)):**
  - Added `ResourceCategory`, `ResourceLifecycleState`, widened `UnitSpec.partition` from `'WEST' | 'EAST'` to `string`, and added optional backend typed fields on `UnitSpec` and `UnitSnapshot`.
  - Replaced hardcoded `WEST`/`EAST` map overlay labels in `DigitalTwinMap.tsx` with dynamic `Object.entries(terrain.partition_stats)`.
  - Displayed honest `[Abstract]` vs configured category + real headcount/water tags (when non-null) on `CommandOverviewView.tsx` unit cards.

---

## 7. Verification & Profiling Results

### A. Automated Verification (after final edits)
- **Phase 5 suite (`tests/test_heterogeneous_resource_contracts.py` — Cases A–R + partial capability test):** 11 tests covering legacy preservation, multi-person crews, crew-apparatus single counting, 6-unit heterogeneous rolling horizon & candidate gen, duplicate IDs, unknown capabilities, water validation & separation from lifecycle states, calibrated vs uncalibrated water depletion, legal/illegal lifecycle transitions, split checkpoint continuation, HTTP demand & catalogue serialization, abstract vs typed demand & shortfalls, deterministic sorted loading, and scenario isolation.
- **Targeted regression run:** `.\.venv\Scripts\python.exe -m pytest tests\test_heterogeneous_resource_contracts.py tests\test_dynamic_resource_demand.py tests\test_fullstack_api.py tests\test_agents_contracts_and_states.py -q` → `31 passed in 64.65s` (prior to final proportional tie-split refinement).
- **Frontend build check:** `Push-Location frontend; npm run build; Pop-Location` (`tsc -b && vite build`) → **`0` errors, built in `5.19s`**.
- **Complete repository offline pytest suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`467 passed, 2 warnings in 227.74s (0:03:47)`** (only the 2 pre-existing `rasterio.errors.NotGeoreferencedWarning` notices in `tests/test_raster_ingestion.py`).

### B. CPU & Memory Profile (`TERRAIN_BOUNDARIES`, step=18 `STAGE1_PRE_DISPATCH`, 5 repetitions post-warmup)
Measured via stdlib `cProfile`, `pstats`, and `tracemalloc`:
- **`legacy_4_abstract` (4 `UnitSpec`):** median `77.32 ms` (`min=75.79 ms`, `max=78.32 ms`), peak `tracemalloc` = `1301.04 KiB`, `estimated_required_abstract_units = 13`, `status = ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING`, `headcount_demand_estimate = None`.
- **`typed_8_heterogeneous` (8 `OperationalResourcePackage` — 4 engines + 4 ground crews, 32 distinct personnel):** median `110.09 ms` (`min=109.49 ms`, `max=125.15 ms`), peak `tracemalloc` = `1424.67 KiB`, `estimated_required_abstract_units = 13`, `typed_demand_by_category = {'FIRE_ENGINE': 6, 'GROUND_CREW': 7}`, `headcount_demand_estimate = 52`.
- **`cProfile` 5-call cumulative breakdown (`typed_8_heterogeneous`):** total `1080.61 ms` (`compute_single_source_routes`: `806.18 ms`, `assess_strategic_containment`: `218.31 ms`). Resource-contract resolution and validation accounted for negligible overhead (`< 1%`, absent from top 10 cumulative hotspots).

---

## 8. Compatibility Limitations & Next-Phase Requirements

1. **No depot dispatch or live water refilling optimizer yet:** `ResourceLifecycleState.REFILLING` and `MOBILISING` are enforced at the contract and state-transition level, while multi-hop routing to water sources/depots and tank refilling actions belong to the subsequent depot logistics phase.
2. **Tick loop uses mapped `UnitStatus`:** During intra-step movement (`controller.py`), extended states (`MOBILISING`, `REFILLING`, `RECOVERING`) map onto `UnitStatus` transitions cleanly while preserving exact extended `lifecycle_state` on initial packages and `AgentRuntimeState`.
3. **Direct scenario CSV loading remains legacy-compatible:** `data/firefighting_units.csv` continues loading abstract `UnitSpec`s cleanly until regional typed resource manifests/JSON tables are supplied in the logistics phase.
4. **Next-stage logistics requirements:** Add regional `StagingDepotSpec` / water tender shuttle graphs, travel-delay mobilization from off-grid staging, tank-refill transition triggers in `controller.py`, and regional JSON/CSV typed inventory importers backed by `ResourceCatalogue`.

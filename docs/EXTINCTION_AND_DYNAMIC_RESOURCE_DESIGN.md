# FIRELINE — Next Stage 1: Extinction, Water Semantics & Dynamic Resource Architecture Design

> **Document Scope:** Read-only architecture audit and engineering design grounded in source code, raster assets, and execution traces of FIRELINE (`E:\Ooty Hacks 2026\absolute_zero_fireline_package`).  
> **Scientific Provenance & Honesty Notice:** Every simulated metric and capability assumption in this document reflects FIRELINE's uncalibrated software simulation models (`reduced_order_physics_mtt`, `stochastic_8_neighbor_baseline`) paired with either synthetic layers (`SYNTHETIC`) or real Copernicus DEM / ESA WorldCover boundaries combined with `ESTIMATED` fuel and weather parameters. No real-world operational dispatch certification or calibrated Nilgiris/Ooty fire behavior is claimed.

---

## 1. Confirmed Fleet-Size Constraints

### 1.1 Where Scenario Resources Are Defined

1. **Synthetic development scenarios (`WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `RESOURCE_CONTAINMENT` -> `synthetic_dev_v0_1`):**
   - Units are defined in [`data/firefighting_units.csv`](../data/firefighting_units.csv) (4 rows: `U01`, `U02`, `U03`, `U04`) and loaded dynamically via `df.itertuples()` in [`SyntheticDevAdapter.load`](../src/fireline/data/adapters.py#L276-L296).
2. **Real Ooty mask demo (`TERRAIN_BOUNDARIES` -> `real_ooty_public_v1`):**
   - `RealGeospatialAdapter` loads zero units (`units=()`), so [`AuthoritativeCatalogue`](../src/fireline/api/catalogue.py#L133-L139) injects a fixed 4-tuple via `_real_ooty_demo_units()`: `U01` at `(12, 12)`, `U02` at `(14, 50)`, `U03` at `(54, 10)`, `U04` at `(52, 48)`.
3. **BLACKOUT replay datasets (`resources.csv`):**
   - Separate evaluation-only schema [`BlackoutUnitSpec`](../src/fireline/optimization/belief_aware.py#L48-L65) (`unit_id`, `start_cell`, `start_row`, `start_col`, `speed_m_per_min`, `capacity_cells`, `cooldown_min`), strictly decoupled from live scenario simulation (`UnitSpec`).

### 1.2 Audit of Hard-Coded Limits vs. Variable-Fleet Support

An exhaustive search across backend and frontend code confirms that the **core simulation, routing, and optimization engine imposes NO global hard-coded 4-unit cap**, whereas **hard-4 assumptions are concentrated in catalogue metadata, UI typing/rendering, and combinatorial search caps**:

| Layer / Module | Actual Finding | Location |
|---|---|---|
| **Core state & engine** | Stores units in `dict[str, AgentRuntimeState]` keyed by arbitrary `unit_id`; loops dynamically over `agents.values()`. | [`src/fireline/agents/contracts.py`](../src/fireline/agents/contracts.py#L331-L360), [`src/fireline/agents/controller.py`](../src/fireline/agents/controller.py#L115-L150) |
| **Dispatch & pathfinding** | `NearestFeasibleDispatchPolicy` and `RiskAwareDispatchPolicy` iterate dynamically over `sorted(agents)`. Verified experimentally with `1`, `4`, and `8` units on `TERRAIN_BOUNDARIES`. | [`src/fireline/agents/dispatch.py`](../src/fireline/agents/dispatch.py#L150-L200), [`dispatch.py`](../src/fireline/agents/dispatch.py#L670-L715) |
| **Candidate generation** | Exact Cartesian enumeration runs when `(1 + |actions_u|)^U <= exact_enum_cap` (`256`); for larger fleets it automatically switches to `BOUNDED_HEURISTIC_BEAM` (`beam_width=6`, `max_expansions_per_beam_state=8`). Sessions cap `max_candidates=8`, `max_targets=8`. | [`src/fireline/optimization/contracts.py`](../src/fireline/optimization/contracts.py#L859-L885), [`src/fireline/optimization/candidate_gen.py`](../src/fireline/optimization/candidate_gen.py#L1395-L1475), [`src/fireline/api/sessions.py`](../src/fireline/api/sessions.py#L62-L65) |
| **API catalogue** | `_real_ooty_demo_units()` hard-codes 4 `UnitSpec` instances; `CuratedScenarioSpec.resource_config` strings assert `"4 fictional/demo units (U01–U04)"`; `_build_synthetic_terrain_payload()` sets `names = ["WEST", "EAST"]` for partitions; provenance metadata hardcodes `"firefighting_units (U01–U04)"`. | [`src/fireline/api/catalogue.py`](../src/fireline/api/catalogue.py#L133-L139), [`catalogue.py`](../src/fireline/api/catalogue.py#L357-L435), [`catalogue.py`](../src/fireline/api/catalogue.py#L580-L588), [`catalogue.py`](../src/fireline/api/catalogue.py#L636) |
| **Frontend types & map** | TypeScript `UnitSpec.partition` is narrowly typed as `'WEST' | 'EAST'` even though `real_ooty_public_v1` returns `'MAIN'`; `DigitalTwinMap.tsx` reads `terrain.partition_stats.WEST` and `.EAST` directly. | [`frontend/src/types/fireline.ts`](../frontend/src/types/fireline.ts#L284), [`frontend/src/components/map/DigitalTwinMap.tsx`](../frontend/src/components/map/DigitalTwinMap.tsx#L784-L793) |

**Variable-fleet empirical check (`TERRAIN_BOUNDARIES`, `H=24`, `lookahead=6`):** Replacing `units` with `k ∈ {1, 4, 8}` ran cleanly without code modifications:
- `units=1`: `cands=3`, `aff=166`, `supp=2`, `agents_in_res=1`
- `units=4`: `cands=6`, `aff=166`, `supp=4`, `agents_in_res=4`
- `units=8`: `cands=8`, `aff=162`, `supp=11`, `agents_in_res=8`

### 1.3 Resource Modeling Gaps (Types, Headcount, Apparatus, Staging/Depots, Water Supply)

Inspecting [`UnitSpec`](../src/fireline/contracts/units.py#L22-L87) reveals:
- **No resource-type taxonomy:** Every unit shares identical schema fields regardless of whether it models a hand crew, wildland engine, water tender, or aerial asset. Aerial/aviation capability could only be approximated crudely via `allow_water_traversal=True` and higher `max_traversable_slope_deg`.
- **No crew headcount or apparatus representation:** There are no `headcount`, `apparatus_count`, `unit_class`, or `water_tank_litres` fields; everything collapses into four uncalibrated synthetic scalars (`travel_speed_m_s`, `suppression_capacity_units`, `suppression_rate_units_per_min`, `cooldown_minutes`) tagged `operating_profile_provenance="SYNTHETIC_DEFAULT_DEMO_PROFILE"`.
- **No consumable resupply or regional staging/depot inventory:** `suppression_capacity_units` is strictly one-shot depletable (`remaining_capacity_units == 0` forces permanent `UNAVAILABLE`). Neither `FirelineDataset` nor `MultiAgentController` models staging depots, mobilization lead time (`mobilization_delay_minutes`), refill stations, or water-tender shuttling.

**Required extensions for dynamic / regional inventories:**
1. Extend `UnitSpec` with optional backward-compatible fields (`unit_type`, `headcount`, `apparatus_count`, `water_tank_litres`, `resupply_capable`, `home_depot_id`, `mobilization_delay_minutes`).
2. Add optional `StagingDepotSpec` / `ResourcePoolConfig` on `FirelineDataset` and `SimulationConfig` so unmobilized reserves start off-map or at depot coordinates cleanly with explicit ETA + mobilization delay instead of spawning mid-firebreak.

---

## 2. Water Spread and Crew-Accessibility Findings

### 2.1 Semantic Meaning of `landcover_code == 80` and Other Classes

In [`src/fireline/contracts/layers.py`](../src/fireline/contracts/layers.py#L10-L32) and [`src/fireline/data/worldcover.py`](../src/fireline/data/worldcover.py#L46-L64):
- `WATER_LANDCOVER_CODE = 80` corresponds **exclusively** to **Permanent water** in ESA WorldCover 2021.
- Other classes under default [`WorldCoverBurnabilityPolicy`](../src/fireline/data/worldcover.py#L33-L64):
  - **Always non-burnable (`0`):** `50` (Built-up), `70` (Snow/ice), `80` (Permanent water).
  - **Candidate burnable (`1`):** `10` (Tree cover), `20` (Shrubland), `30` (Grassland), `40` (Cropland).
  - **Conservatively excluded (`0` unless opted in):** `60` (Bare/sparse vegetation), `90` (Herbaceous wetland), `95` (Mangroves), `100` (Moss/lichen), plus unknown codes.

### 2.2 Crew Traversal vs. Fire Propagation Through Water

| Mechanism | Behavior on Water (`code == 80`) | Source Verification |
|---|---|---|
| **Crew traversal** | Blocked by `DEFAULT_BLOCKED_LANDCOVER_CODES = {70, 80, 95}` when `allow_water_traversal=False`. `50` (Built-up) has `burnable_mask == 0` yet remains traversable (`1.0×` cost). | [`traversability.py`](../src/fireline/agents/traversability.py#L28-L41), [`traversability.py`](../src/fireline/agents/traversability.py#L190-L201) |
| **Crew diagonal pinch rule** | `TraversabilityGrid.can_step_diagonal()` enforces `REQUIRE_BOTH_ORTHOGONAL_CLEAR` by default: both adjacent orthogonal cells must be traversable before diagonal movement `(r,c) -> (r±1, c±1)` is allowed. | [`traversability.py`](../src/fireline/agents/traversability.py#L99-L106) |
| **Orthogonal surface fire** | Blocked strictly. Water sets `burnable_mask=0`, `CellState.NON_BURNABLE` (immutable), `fuel_remaining=0`. Both `PhysicsInformedSpreadModel` and `StochasticNeighborBaselineSpread` exclude `NON_BURNABLE` and zero-fuel destinations. | [`spread_physics.py`](../src/fireline/simulation/spread_physics.py#L751), [`spread_physics.py`](../src/fireline/simulation/spread_physics.py#L803-L806), [`spread_baseline.py`](../src/fireline/simulation/spread_baseline.py#L75-L78) |
| **Diagonal surface fire (DEFECT)** | **Diagonal water bypass exists.** Neither `PhysicsInformedSpreadModel` nor `StochasticNeighborBaselineSpread` applies `REQUIRE_BOTH_ORTHOGONAL_CLEAR` on diagonal `(±1, ±1)` Moore links. Fire jumps diagonally between `(r,c)` and `(r+1,c+1)` even when BOTH orthogonal cells `(r,c+1)` and `(r+1,c)` are Permanent Water (`80`), while crews are strictly blocked from crossing the same gap. | [`spread_physics.py`](../src/fireline/simulation/spread_physics.py#L744-L765), [`spread_baseline.py`](../src/fireline/simulation/spread_baseline.py#L34-L42) |
| **Water endpoints** | Fire wraps freely around endpoints of finite water bodies whenever adjacent burnable fuel connects around the tip. | Confirmed in audit test #3 (`east_affected = 3`). |
| **Spotting / embers** | **Not modeled.** Zero long-range spotting or ember transport across water exists in either spread model. | Inspected [`spread_physics.py`](../src/fireline/simulation/spread_physics.py), [`physics_params.py`](../src/fireline/simulation/physics_params.py), [`spread_baseline.py`](../src/fireline/simulation/spread_baseline.py) |

### 2.3 Water Resolution, Continuity, and Real-Dataset Audit

1. **Native vs. Aligned Water Resolution ([`raster.py`](../src/fireline/data/raster.py#L56-L65)):**
   - Native ESA WorldCover (`esa_worldcover_2021_N09E075_window.tif`) has `1068 × 1058` pixels at `8.333e-5 deg` (~10 m).
   - `RasterAlignmentPolicy` aligns it to the `64 × 64` `100 m` grid using `categorical_resampling = "nearest"`, sampling single sub-pixels at each 100 m cell center. There is **no water-fraction band**, **no minimum-width channel metric**, and **no 4-connected barrier preservation**. Streams `< 100 m` wide can vanish completely or degrade into diagonal-only pixel chains.
2. **Actual Dataset Measurements (`audit_water_fleet_extinction.py`):**
   - `synthetic_dev_v0_1`: `127` water cells forming 1 thick continuous channel (`4-comp=1, 8-comp=1`) partitioning non-water land into `2` disconnected components (`WEST`, `EAST`), with `diag_water_pinches = 0`.
   - `real_ooty_public_v1`: `22` water cells forming `6` 4-connected (`4` 8-connected) clusters; all land remains 1 connected component (`non_water_4comp=1`), and **`diag_water_pinches = 2`**:
     - `(8, 34) <-> (9, 35)` pinched by water `(8, 35)` & `(9, 34)`
     - `(37, 20) <-> (38, 19)` pinched by water `(37, 19)` & `(38, 20)`

### 2.4 Reproducible Test Cases Verifying Water Behavior

Executed cleanly via `audit_water_fleet_extinction.py` (`7×7` synthetic grid, SE 8 m/s wind):
1. **Orthogonal water wall (`col=3` all `code=80`, ignition `(3,2)`):** `east_affected = 0`, `water_ignited = 0` (water blocks orthogonal spread and cannot ignite).
2. **Diagonal water barrier bypass (`r + c == 5` all `code=80`, ignition `(2,2)`):**
   - `PhysicsInformedSpreadModel`: **`SE_side_affected_physics = 20`** (fire hops diagonally `(2,2) -> (3,3)` across water `(2,3)` & `(3,2)`).
   - `StochasticNeighborBaselineSpread(0.95)`: **`SE_side_affected_stochastic = 28`** (same diagonal water bypass).
   - `TraversabilityGrid.can_step_diagonal(2, 2, 3, 3)`: **`False`** (firefighters blocked while fire crosses).
3. **Finite endpoint wraparound (`rows 1..5, col=3` = water; `rows 0, 6` open):** `east_affected = 3` (fire flanks around endpoints).

---

## 3. Exact Remaining-Fire Failure Analysis (`TERRAIN_BOUNDARIES`, `H=72`)

Running the live default `rolling_horizon` policy (`lookahead=8, max_candidates=8, max_targets=8, strategic_horizon=18, seed=20261219`) to step `72` (`720 min`) terminates with `CompletionReason.HORIZON_REACHED`: `affected=572`, `burned=527`, `suppressed=17`, `burning=28`, `unburned=2818`, `wasted_capacity=0.0`.

### 3.1 Census of the 28 Surviving `BURNING` Cells (`4` 8-Connected / `8` 4-Connected Regions)

All 28 burning cells sit on valid burnable landcover (`10` Tree, `30` Grassland, `40` Cropland) with `11.0%` moisture (below `40.0%` extinction moisture), **`0.00` accumulated suppression effort**, **all adjacent to traversable cells (`trav_adj=True`)**, and `fuel_remaining` between `0.021` and `0.961 kg/m²` (`t_rem_burnout = 0.4–19.2 min` at `0.05 kg/m²/min`):

| Region (8-conn) | Cells | Coords / Span | Landcover (`lc`) | Adjacent `UNBURNED` Edges | Max ROS (m/min) | Fuel Remaining (`kg/m²`) | Time to Burnout (`min`) | Min Dist to Fleet at `step=72` |
|---|---|---|---|---|---|---|---|---|
| **Region 1** | `3` | `(35,51), (36,52), (37,52)` | `[30]` | `3` | `11.19` | `0.228–0.961` | `4.6–19.2` | `1,746 m` |
| **Region 2** | `3` | `(43,57), (44,57), (45,57)` | `[30, 40]` | `9` | `15.00` | `0.548–0.748` | `11.0–15.0` | `1,487 m` |
| **Region 3** | `1` | `(48,51)` | `[30]` | `2` | `5.68` | `0.558` | `11.2` | `860 m` |
| **Region 4** | `21` | `r50–59, c43–50` (SE head flank) | `[10, 30, 40]` | `47` | **`27.86`** (`17.0°` upslope at `(57,47)`) | `0.021–0.933` | `0.4–18.7` | `0 m` (`U02` at `(55,46)`) |

### 3.2 Fleet State & Exact Root Cause at `step=72`

| Unit | Position | Status at `H=72` | Remaining / Total Capacity | Cooldown Remaining | Distance Traveled | Usable Solo Suppressions Left |
|---|---|---|---|---|---|---|
| `U01` | `(47, 26)` | `AVAILABLE` | `10.00 / 100.0` | `0.0 min` | `5,431.4 m` | **0** (`< 18.0` required effort; no cooperative `allow_multi_unit_same_target`) |
| `U02` | `(55, 46)` | `COOLDOWN` | `31.00 / 85.0` | `15.0 min` | `4,714.2 m` | **1** (`floor(31 / 18) = 1`, after cooldown ends) |
| `U03` | `(39, 34)` | `UNAVAILABLE` | `0.00 / 90.0` | `0.0 min` | `5,101.4 m` | **0** (tank permanently exhausted) |
| `U04` | `(50, 33)` | `AVAILABLE` | `8.00 / 80.0` | `0.0 min` | `3,479.9 m` | **0** (`< 18.0` required effort) |

**Root Cause Synthesis:**
1. **Total fleet capacity exhaustion (primary physical limit):** Across `U01–U04`, total initial capacity is `100 + 85 + 90 + 80 = 355.0` units, allowing at most `5 + 4 + 5 + 4 = 18` solo suppressions (`324.0` usable effort; `31.0` leftover fragment `< 18.0`). By `H=72`, `17` cells have been suppressed (`306.0` units spent cleanly with `0.0` waste), leaving only **1 solo suppression (`U02`)** against **`28` active burning cells (`504.0` effort minimum) with `61` open unburned adjacent perimeter edges** spreading downwind/upslope at up to `27.86 m/min`.
2. **Solo cutoff on sub-18 fragments:** `U01` (`10.0`) and `U04` (`8.0`) hold `18.0` combined usable units, yet default `DispatchConfig.allow_multi_unit_same_target=False` prevents them from teaming up on one cell.
3. **Horizon cutoff alone is NOT the cause of survival:** Continuing `TERRAIN_BOUNDARIES` past `H=72` confirms the fire **does not naturally burn out or extinguish**, because SE open fuel keeps feeding perimeter ignitions once suppression stops (`supp=18` max):
   - `H=96`: `aff=947, burned=915, burning=14, supp=18, HORIZON_REACHED`
   - `H=120`: `aff=1024, burned=1000, burning=6, supp=18, HORIZON_REACHED`
   - `H=144`: `aff=1121, burned=1101, burning=2, supp=18, HORIZON_REACHED`

---

## 4. Extinction and Horizon Lifecycle Design

### 4.1 Formal State-Model Distinction: Containment vs. Extinction

1. **Extinction (`CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE`, [`engine.py`](../src/fireline/simulation/engine.py#L578-L595)):**
   - Strictly true iff `burning_count == 0`, `not has_future_ignitions`, and `not model.has_active_fronts(next_state)` (no surviving detached `_edge_progress` links past natural burnout).
2. **Containment (topological isolation — currently conflated with extinction in Phase 7.2 `CONTAINED_WITHIN_HORIZON`):**
   - Today [`objectives.py`](../src/fireline/optimization/objectives.py#L135-L165) treats `CONTAINED_WITHIN_HORIZON` identically to `CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE`. Yet a fire surrounded completely by `NON_BURNABLE | BURNED | SUPPRESSED` (zero reachable `UNBURNED` fuel from active `BURNING` or `_edge_progress` sources) is **topologically contained** even before its last interior burning cells finish consuming remaining fuel (`t_burnout`).
   - **Required abstraction:** Track two orthogonal booleans in `SimulationMetrics` / `RolloutMetricRecord`:
     - `is_extinguished`: `burning_count == 0` and zero persisted fronts/future ignitions.
     - `is_topologically_contained`: connected burnable frontier reachable from active `BURNING` / `_edge_progress` (via legal non-pinched Moore-8 links) equals `0` (i.e. zero remaining `UNBURNED` exposure risk even if interior fuel is still burning down). Note: suppressed cells do **not** magically form continuous barriers unless checked cleanly across all 8 valid Moore edges.

### 4.2 Simulation Continuation & Horizon Extension

- **Current capabilities & limits:**
  - Engine already provides [`continue_simulation_from_checkpoint`](../src/fireline/simulation/engine.py#L1735) and [`advance_checkpoint_one_step`](../src/fireline/simulation/engine.py#L1395), and `SimulationSessionManager` validates `horizon_steps ∈ [1, 144]` ([`sessions.py`](../src/fireline/api/sessions.py#L649)) and `advance_session(..., steps ∈ [1, 144])` ([`sessions.py`](../src/fireline/api/sessions.py#L908)).
  - **Defect / Limitation identified:** `HIGH_WIND_SPREAD` (`weather_timeseries.csv`) only supplies `72` rows (`steps 0..71`). Creating a session with `horizon_steps=73` succeeds at boot, then fails mid-run at step `72` with `DatasetValidationError: MISSING_WIND_INPUT`. Meanwhile `TERRAIN_BOUNDARIES` uses `EstimatedFuelWeatherProfile` and runs through `144` steps (`24 h`) cleanly.
- **Horizon Lifecycle Design:**
  1. Validate `horizon_steps <= available_weather_steps` at `create_session` / `extend_session` whenever a finite `WeatherSeries` is active (never silently pad constant wind past dataset end).
  2. Add bounded session continuation (`POST /api/simulations/{id}/extend` accepting `additional_steps`, preserving existing `current_checkpoint` history while re-anchoring `original_horizon_steps` inside safety ceiling `MAX_HORIZON_STEPS = 288` steps / 48 h, resetting `completed=False` cleanly only if weather covers the extended horizon and fire remains active).
  3. Update UI timeline ticks ([`AnalyticsView.tsx`](../frontend/src/views/AnalyticsView.tsx#L404)) and session state defaults ([`CommandContext.tsx`](../frontend/src/state/CommandContext.tsx#L126)) from fixed `[0, 12, ..., 72]` to dynamic intervals matching actual `horizon_steps`.

---

## 5. Dynamic Resource-Estimation Architecture

Rather than prescribing a fixed `4`-unit fleet or arbitrarily boosting unit capacity, resource requirements must emerge endogenously from physical fire growth, travel physics, water/terrain barriers, burnout windows, and unit duty-cycle throughput on **`CausalMode.CAUSAL_ONLY` `STAGE1_PRE_DISPATCH` checkpoints**.

### 5.1 Core Inputs Extracted from Simulation State

Given `decision_ckpt` (`STAGE1_PRE_DISPATCH`, `CAUSAL_ONLY`), `FirelineDataset`, and [`assess_strategic_containment`](../src/fireline/optimization/strategic.py):
1. **Partitioned Fire & Frontier State:** Connected components $\{C_m\}$ of active `BURNING` + persisting `_edge_progress` cells mapped onto static traversability components `{P_k}` ([`get_static_traversability_components`](../src/fireline/agents/traversability.py)), distinguishing partition-trapped vs. terrain-accessible crews.
2. **Directional Growth & Heatload Exposure:** Per-link spread rate grid $\text{ROS}(u \to v)$ (`m/min` incorporating wind, directional slope, fuel remaining, moisture, landcover), active frontier cell count $B_k(t)$, open unburned neighbor perimeter edges $|\partial_{\text{unb}} C_m|$, and projected new ignitions over strategic horizon $\Delta H$ (`assess_strategic_containment` + `_compute_forward_dag_cut_impact`).
3. **Burnout Deadline & Required Effort Distribution:** Residual effort $e_{\text{rem}}(c) = E_{\text{req}}(c) - E_{\text{cur}}(c)$ vs. burnout deadline $t_{\text{burnout}}(c) = t + f(c)/\dot{f}$ and earliest Dijkstra ETA $\tau(u, c)$ (or depot ETA $\tau(d_j, c)$ + mobilization lag $t_{\text{mob}}(d_j)$) respecting water/slope barriers.
4. **Unit Duty-Cycle & Resupply Throughput:** For unit profile type $\phi$ (ground crew / engine / tender / aerial), compute effective single-cell service cycle time in partition $P_k$:
   $$T_{\text{cyc}}(\phi, P_k) = \bar{\tau}_{\text{approach}}(\phi, P_k) + \frac{\bar{e}_{\text{req}}}{r_\phi \eta_\phi} + T_{\text{cd}, \phi} + p_{\text{refill}}(\phi) \cdot \left(2\,\bar{\tau}_{\text{water/depot}}(\phi, P_k) + T_{\text{fill}, \phi}\right)$$
   giving sustained containment service rate $\mu_{\text{eff}}(\phi, P_k) = 1 / T_{\text{cyc}}(\phi, P_k)$ (`cells/min`) and remaining useful mission endurance (`floor(rem_cap / e_req)` without resupply, or tender-coupled endurance with resupply).

### 5.2 Emergent Demand Calculation (Zero Fixed Unit Count)

Inside each terrain partition $P_k$:
1. **Committed Fleet Supply Curve:** Track active + cooldown + uncommitted units currently inside $P_k$, producing step-by-step projected suppression capacity $S_k(t)$ and committed dispatch availability timeline `[available_at_t, rem_cap]`.
2. **Projected Unmet Frontier Deficit (`ResourceDemandEstimate`):**
   - Run unmitigated `CAUSAL_ONLY` strategic forecast + optimistic current-fleet rollout over horizon $H_d$ (clamped to `remaining_horizon_steps`).
   - Identify **unserved reachable frontier arrival rate** $\lambda_{\text{unmet}, k}(t)$ (`new ignitions/step` exceeding $\sum_{u \in P_k} \mu_{\text{eff}}(u)$) and **missed-burnout-window targets** (cells where no committed/idle unit in $P_k$ has $\tau(u, c) + e_{\text{rem}}/(r_u \eta_u) \le t_{\text{burnout}}(c) - \delta$).
   - **Demand Lower Bound (Analytical Deficit):** Compute minimum additional sustained rate $\Delta\mu_k = \max(0, \lambda_{\text{unmet}, k} - \mu_{\text{committed}, k})$ and capacity deficit $\Delta Q_k = \max(0, N_{\text{spread\_window}, k} \bar{e}_{\text{req}} - Q_{\text{rem}, k})$.
   - **Marginal Simulation-in-the-Loop Selection (Exact Check):** Evaluate candidate augmentation increments drawn from the regional depot/staging inventory (`0` reserves -> `+1`, `+2`, ..., up to depot pool exhaustion or budget cap) using the existing counterfactual evaluator against the `HoldCurrentFleet` baseline from the same immutable `STAGE1_PRE_DISPATCH` checkpoint. Stop adding resources as soon as **either**:
     1. `is_extinguished` or `is_topologically_contained` is achieved within horizon, **or**
     2. Marginal fire impact reduction per added unit falls below operational threshold $\theta$ (`Δaffected_area_ha < θ`), **or**
     3. No depot resource can physically reach active corridors in time (respecting water partitions & slopes).

### 5.3 Clean Integration Point in Existing Architecture

- **New pure advisory module:** `src/fireline/optimization/resource_demand.py` producing an immutable `DynamicResourceDemandAssessment` (`provenance_tag="MODEL_ESTIMATED_UNCALIBRATED"`, per-partition shortfalls, recommended staging mobilization plan, and counterfactual `Δaffected_ha`).
- **Controller / Session lifecycle (strictly explicit & non-cheating):** Regional units enter simulation ONLY when an explicit staging/depot mobilization step transitions them from `StagingDepotSpec` (preserving travel distance from depot coordinates and `mobilization_delay_minutes`) — never teleported onto fire fronts.

---

## 6. Source Files to Modify in Subsequent Phases

| Phase | Target File(s) | Exact Planned Responsibility |
|---|---|---|
| **P1 (Water Fix)** | [`src/fireline/simulation/spread_physics.py`](../src/fireline/simulation/spread_physics.py), [`spread_baseline.py`](../src/fireline/simulation/spread_baseline.py), [`src/fireline/data/raster.py`](../src/fireline/data/raster.py) | Apply `REQUIRE_BOTH_ORTHOGONAL_CLEAR` diagonal barrier check against `NON_BURNABLE` permanent water (`code == 80`) in Moore-8 propagation (preserving valid burned/suppressed flanking rules carefully); add sub-grid water-fraction & 4-connected barrier preservation diagnostics in `RasterAlignmentPolicy`. |
| **P2 (Resource Contracts)** | [`src/fireline/contracts/units.py`](../src/fireline/contracts/units.py), [`src/fireline/contracts/dataset.py`](../src/fireline/contracts/dataset.py), [`src/fireline/agents/controller.py`](../src/fireline/agents/controller.py), [`src/fireline/data/adapters.py`](../src/fireline/data/adapters.py) | Add optional `unit_type`, `headcount`, `apparatus_count`, `water_tank_litres`, `resupply_policy`, `home_depot_id`, `mobilization_delay_minutes`, `StagingDepotSpec`, and optional tender/water-resupply cycle support (`REFILLING`). |
| **P3 (Extinction & Horizon)** | [`src/fireline/simulation/metrics.py`](../src/fireline/simulation/metrics.py), [`src/fireline/optimization/contracts.py`](../src/fireline/optimization/contracts.py), [`src/fireline/optimization/objectives.py`](../src/fireline/optimization/objectives.py), [`src/fireline/api/sessions.py`](../src/fireline/api/sessions.py), [`src/fireline/api/server.py`](../src/fireline/api/server.py) | Separate `is_topologically_contained` vs. `is_extinguished`; add `POST /api/simulations/{id}/extend` with strict weather-horizon check (reject silent continuation past finite `weather_timeseries` rows); decouple session/catalogue from `"4 units (U01–U04)"` & `["WEST", "EAST"]` hardcodes. |
| **P4 (Dynamic Demand)** | New `src/fireline/optimization/resource_demand.py`, [`src/fireline/optimization/strategic.py`](../src/fireline/optimization/strategic.py), [`src/fireline/optimization/rolling_horizon.py`](../src/fireline/optimization/rolling_horizon.py) | Implement `DynamicResourceDemandAssessment`, partitioned unmet-deficit estimation, and counterfactual marginal-value depot mobilization loop with sector-decomposed beam search for larger fleets ($U > 6$). |
| **P5 (Frontend Parity)** | [`frontend/src/types/fireline.ts`](../frontend/src/types/fireline.ts), [`frontend/src/components/map/DigitalTwinMap.tsx`](../frontend/src/components/map/DigitalTwinMap.tsx), [`frontend/src/views/AnalyticsView.tsx`](../frontend/src/views/AnalyticsView.tsx), [`frontend/src/views/CommandOverviewView.tsx`](../frontend/src/views/CommandOverviewView.tsx) | Replace `'WEST' | 'EAST'` literal with dynamic `Record<string, PartitionStats>`, support dynamic `horizon_steps` ticks, and surface emergent demand / staging advisories & topological containment vs. extinction badges cleanly without redesign. |

---

## 7. Required Regression Tests

1. **Variable Fleet Scaling (`test_variable_fleet_support.py`):**
   - Verify `0`, `1`, `4`, `8`, and `12` heterogeneous `UnitSpec`s execute end-to-end through `SimulationSessionManager`, `generate_candidate_plans` (including automatic transition `EXACT_ENUMERATION -> BOUNDED_HEURISTIC_BEAM` above `256`), `run_rolling_horizon`, and JSON serialization with dynamic partition keys (`WEST`, `EAST`, `MAIN`, multi-basin).
2. **Water Semantics & Diagonal Bypass Fix (`test_water_barriers_and_resampling.py`):**
   - Assert permanent water (`code == 80`) blocks orthogonal spread, permits endpoint wraparound, and once P1 lands, blocks diagonal `(r,c)->(r+1,c+1)` ignition across pinched `(r,c+1)=(r+1,c)=80` water in **both** `PhysicsInformedSpreadModel` and `StochasticNeighborBaselineSpread` (matching `TraversabilityGrid.can_step_diagonal`), including regression cases around real Ooty pinches `(8,35)/(9,34)` and `(37,19)/(38,20)`.
   - Verify `RasterAlignmentPolicy` reports narrow-stream loss/fragmentation diagnostics when aligning 10 m WorldCover water onto 100 m cells.
3. **Extinction, Containment Separation & Horizon Lifecycle (`test_extinction_and_horizon_lifecycle.py`):**
   - Assert `HIGH_WIND_SPREAD` rejects `horizon_steps > 72` up front at `create_session` / `extend` (never failing silently or mid-run due to `MISSING_WIND_INPUT` or zero-wind fallback).
   - Verify `TERRAIN_BOUNDARIES` extended to `H=144` preserves deterministic checkpoint digests across split `0->72->144` continuation, while distinguishing `is_topologically_contained` from `is_extinguished` (`EXTINGUISHED_NO_ACTIVE_FIRE`).
4. **Dynamic Resource Demand Estimator (`test_dynamic_resource_demand.py`):**
   - Assert demand estimation respects water partitions (ground reserves staged behind uncrossable water yield `0` marginal value for trapped East fronts unless amphibious/aerial or moved across East depot).
   - Assert monotonically non-increasing marginal spread checks prevent mobilizing extra units when a small initial fleet already achieves topological containment or zero marginal spread reduction.
   - Verify strict `CAUSAL_ONLY` isolation and parent checkpoint digest immutability during counterfactual demand probing.

---

## 8. Risks and Dependencies

1. **Physics-change sensitivity across historical golden tests:** Fixing diagonal water bypass in `PhysicsInformedSpreadModel` and `StochasticNeighborBaselineSpread` alters outcomes near real Ooty pinches `(37,19)/(38,20)` and `(8,35)/(9,34)`; baseline golden snapshot assertions in existing tests must be audited and documented transparently with before/after physical equivalence explanations rather than hidden.
2. **Combinatorial search scaling for larger dynamic fleets ($U \ge 8$):** With `8+` active units simultaneously in one component, even `max_targets=8` produces a huge joint action space; `candidate_gen.py` will need sector-aware unit clustering (`beam_width` decoupled per burning region) alongside runtime profiling (`cProfile`) to preserve interactive session speed (`< 15s` full horizon).
3. **Resupply / Staging calibration risk:** Water-tender shuttling, refill rates, mobilization delays, and aerial drop capacities lack local Nilgiris operational calibration; all added resource parameters must retain explicit `SYNTHETIC` / `ESTIMATED` provenance tags and never be presented as verified district agency performance.
4. **Finite historical weather series:** Extending simulation horizons past `72` steps (`12 h`) on `synthetic_dev_v0_1` scenarios requires either explicit extended weather fixtures or explicit user-approved weather continuation profiles — never silent extrapolation past the final CSV timestamp.

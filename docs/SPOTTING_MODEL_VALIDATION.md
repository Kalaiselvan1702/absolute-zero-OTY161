# FIRELINE — Physics-Informed Firebrand Spotting Validation Report (Phase 3)

> **Scope & Status:** Phase 3 implements a separate, four-stage, deterministic/reproducible firebrand spotting model inside FIRELINE (`PhysicsSpreadParameters(enable_spotting=True)`), preserving Phase 2 direct surface Moore-8 diagonal water-barrier topology, zero spotting overhead when disabled (`enable_spotting=False`), BLACKOUT causality guarantees, and checkpoint immutability.

---

## 1. Scientific Grounding & Honest Literature Boundary

- **NWCG Fire Behavior Field Reference Guide (PMS 437 — Spotting Fire Behavior):** Distinguishes ember lofting/maximum spotting distance (Albini 1979/1981/1983 framework) from probability of ignition ($P_{\text{ig}}$) upon landing, governed by receiving fine fuel moisture and micro-environmental surface conditions.
- **Albini (1979, 1981, 1983):** Classical maximum spotting distance equations require stand tree species, tree height, diameter at breast height (DBH), torching duration, and particle terminal fall velocity / bark flake geometry. Because none of these attributes exist in FIRELINE datasets, this module implements an **explicitly tagged, reduced-order Albini/NWCG-inspired heuristic** calibrated for sensitivity analysis—**not** exact Albini nomograms.
- **Schroeder / NWCG PMS 437 Fuel Ignition:** Treats ignition upon arrival separately from transport distance, governed by receiving fine fuel moisture, fuel availability, fuel class, ambient temperature, relative humidity, and precipitation damping.
- **National Research Council Canada (`NR24-60/2021` — *National Guide for Wildland-Urban Interface Fires*):** Models spotting explicitly as a four-stage causal chain: **A. Firebrand Generation → B. Downwind Transport → C. Landing & Flight Viability → D. Receiving-Fuel Ignition**.

---

## 2. Explicit Input Availability Matrix

No tree heights, species, DBH, bark/firebrand particle dimensions, or wind gusts are fabricated when unavailable:

| Physical Input / Variable | `synthetic_dev_v0_1` | `real_ooty_public_v1` (with `CuratedScenarioSpec` profile) | Classification & Spotting Usage |
| :--- | :--- | :--- | :--- |
| **`elevation_m` (`DEM`)** | `SYNTHETIC` (`m`) | `MEASURED` (`m`, Copernicus DEM) | Used directly for downwind slope/elevation differential $\Delta z = z_{\text{dst}} - z_{\text{src}}$ in Stage B. |
| **`landcover_code`** | `SYNTHETIC` (`ESA WorldCover`) | `MEASURED` (`ESA WorldCover` 10→100 m mode) | Stages A, C & D: separates permanent water (`80`), built-up (`50`), bare (`60`), tree (`10`), shrub (`20`), grass (`30`), crop (`40`). |
| **`burnable_mask`** | `SYNTHETIC` (`{0,1}`) | `DERIVED` from `landcover_code` | Hard non-flammability check in Stage D (water & non-burnable never ignite). |
| **`fuel_load_kg_m2`** | `SYNTHETIC` (`kg/m²`) | `UNAVAILABLE raw` → `EXPLICIT_ESTIMATED_SCENARIO` profile | Stage A source heat-flux proxy $I_{\text{proxy}}$ & Stage D target fuel availability. |
| **`fuel_moisture_pct`** | `SYNTHETIC` (`%`) | `UNAVAILABLE raw` → `EXPLICIT_ESTIMATED_SCENARIO` profile | Stage A source damping & Stage D $P_{\text{ig}}$ moisture cutoff ($M_{\text{ext,spot}}$). |
| **`canopy_cover_fraction`** | `SYNTHETIC` (`[0..1]`) | **`UNAVAILABLE`** | Modulates tree/shrub convective lofting when present; transparently reports `"UNAVAILABLE"` and uses WorldCover proxy when absent. |
| **Wind (`wind_speed_m_s`, `wind_direction_from_deg`)** | `SYNTHETIC` (`WeatherSeries`, 10 m assumed) | Scenario `WeatherSeries` or `EstimatedFuelWeatherProfile` | Interval-current wind only (causal step $k$); governs $D_{\max}$, flight bearing `FROM→TO`, and flight time $t_{\text{flight}}$. |
| **Ambient `T`, `RH`, `precip_mm_per_10min`** | `SYNTHETIC` (`WeatherSeries`) | Present when scenario attaches `WeatherSeries`; absent in standalone profile mode | In-flight humidity cooling (`RH`), temperature preheating, and rain suppression (`precip`); gracefully neutral when `weather_step is None`. |
| **Derived quantities** | Local `ROS_head`, `I_proxy`, Bresenham water crossing distance $W_{\text{water,m}}$, Euclidean gap `D` | Same | Computed per step/candidate strictly in physical meters (`grid.cell_size_m`). |
| **Tree height, DBH, tree species, ember size/mass, atmospheric stability, wind gusts, solar shading** | **`UNAVAILABLE`** | **`UNAVAILABLE`** | Omitted cleanly; atmospheric turbulence/gust dispersion represented explicitly by sensitivity parameter `plume_angular_dispersion_deg_at_ref_wind`. |

---

## 3. Four-Stage Mathematical Formulation & Assumptions

Implemented in [spotting.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/spotting.py) and parameterized via `SpottingParameters` (default `enable_spotting=False` on `PhysicsSpreadParameters`):

1. **Stage A — Source Firebrand Generation (`execute_spotting_step`):**
   - Evaluates only interval-start active `BURNING` cells `(sr, sc)` before suppression cutoff $t_{\text{sup}}(sr,sc)$, computing Byram-style intensity proxy:
     $$I_{\text{proxy}}(sr,sc) = H_{\text{comb}} \cdot \min(w_{\text{avail}}, 4.0) \cdot \frac{\text{ROS}_{\text{head,eff}}(sr,sc)}{60}$$
     where $\text{ROS}_{\text{head,eff}}$ combines outgoing Moore-8 neighbor ROS with intrinsic shoreline head ROS so shore/island burning stands retain combustion flux even adjacent to water.
   - Mean firebrand rate $\lambda_{\text{gen}}$ scales monotonically with source vegetation lofting $F_{\text{veg,spot}}$, $I_{\text{proxy}}$, wind speed $U_{\text{eff}}$, source dryness $(1 - M_{\text{src}}/M_{\text{ext,spot}})_+^{0.5}$, and active interval fraction $f_{\text{active}}$; integer brand count is drawn as $N_{\text{brands}} \sim \text{Poisson}(\lambda_{\text{gen}})$ capped by `max_brands_per_burning_cell`.
   - Invalid source landcover codes or non-finite canopy fractions are rejected with `INVALID_SOURCE_VEGETATION`.

2. **Stage B — Downwind Transport (`compute_max_spotting_distance_m`):**
   - Maximum potential range in world meters (`cell_size_m` aware, no fixed `100–500 m` ceiling):
     $$D_{\max}(\text{m}) = \min\!\left(D_{\text{cap}}, \; D_{\text{scale}} \cdot F_{\text{veg,spot}}^{0.5} \cdot \left(\frac{I_{\text{proxy}}}{1000}\right)^{\beta_I} \cdot \left(\frac{U_{\text{eff}}}{U_{\text{ref}}}\right)^{\beta_U}\right)$$
   - Sampled transport distance follows a lognormal distribution truncated to $[D_{\min}, D_{\max}]$ (median fraction `0.38 * D_max`, so landing inside $D_{\max}$ dominates over extreme-tail hits), dispersed around downwind bearing `wind_direction_to_deg` by zero-mean angular scatter $\sigma_\theta$.
   - Terrain elevation differential $\Delta z = z_{\text{dst}} - z_{\text{src}}$ scales transport likelihood upward gently downhill and downward steeply uphill.

3. **Stage C — Landing & Water-Crossing Geometry (`trace_flight_path_geometry`, `compute_transport_likelihood_and_viability`):**
   - Discrete Bresenham ray walk across `(sr, sc) → (tr, tc)` counts crossed `WATER_LANDCOVER_CODE == 80` segments and estimates geometric water crossing distance $W_{\text{water,m}}$ proportionally to world chord length (zero fixed 2-cell/3-cell rule).
   - Combusting ember viability on landing decays with flight duration $t_{\text{flight}} = D / \max(U_{\text{eff}}, 0.75)$, atmospheric RH, and crossing evaporative cooling:
     $$P_{\text{viable}} = \exp\!\big(-k_{\text{burn}} t_{\text{flight}} - k_{\text{RH}} \text{RH} (t_{\text{flight}}/60) - k_{\text{water}} (W_{\text{water,m}}/1000)\big)$$

4. **Stage D — Receiving-Fuel Ignition (`compute_receiving_ignition_probability`):**
   - Rejects out-of-bounds, source-cell, already claimed/burning/burned/suppressed cells, permanent water (`TARGET_IS_WATER`), non-burnable (`TARGET_NON_BURNABLE`), zero fuel, rainfall $\ge 1.5\;\text{mm/10 min}$, or target moisture $\ge M_{\text{ext,spot}}$.
   - Receptive unburned cells evaluate Schroeder-inspired $P_{\text{ig}}$ from target moisture, fuel load, WorldCover target class, air temperature/precip factor, and landing viability; ignition draw occurs deterministically via cell-scoped `cell_rng`, logging `SPOT_IGNITION` vs. failed/rejected `FIREBRAND_EVENT` records separately from direct `CELL_IGNITED` events.

5. **Complexity & Causal RNG:**
   - **Time Complexity:** Zero overhead when `enable_spotting=False`; $O(|B_{\text{active}}| \cdot \bar{N}_{\text{brands}} \cdot \bar{L}_{\text{ray}})$ per interval when enabled.
   - **RNG & Checkpoint Determinism:** Consumes one integer seed per interval from the engine `rng` (or step-indexed CRN `_derive_step_rng`), then keys each source cell stream on `[step_spot_seed, sr, sc]` so counterfactual suppression of cell A does not alter ember draws of cell B, and `continue_simulation_from_checkpoint` matches full runs bit-for-bit.

---

## 4. Source Files Created and Modified

| File | Role |
| :--- | :--- |
| [spotting.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/spotting.py) | Four-stage firebrand spotting kernel, parameters, ray-geometry tracer, diagnostics, and explicit candidate evaluator. |
| [physics_params.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/physics_params.py) | Added `enable_spotting` (default `False`) and `spotting_params` to `PhysicsSpreadParameters` + `PARAMETER_PROVENANCE_CATALOG`. |
| [events.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/events.py) | Added dedicated `SimulationEventType.FIREBRAND_EVENT` and `SimulationEventType.SPOT_IGNITION`. |
| [metrics.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/metrics.py) | Added aggregate metrics (`potential_firebrand_events`, `successful_landings`, `successful_spot_ignitions`, `failed_ignition_attempts`, `spot_fires_across_water`, `spot_fires_across_non_burnable`). |
| [spread_physics.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/spread_physics.py) | Integrated Stage 5B spotting into `propose_spread`, cached static masks/dynamic counters in `_STATIC_CACHE_ATTRS`/`_DYNAMIC_MUTABLE_ATTRS`, updated `clone_runtime`, `get_spread_diagnostics`, `get_spotting_summary`, and `get_limitations`. |
| [engine.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/engine.py) | Emits `SPOT_IGNITION`/`FIREBRAND_EVENT` separately from direct `CELL_IGNITED`, forwards spotting metrics, and marks spotting runs stochastic in `crn_mode_label`. |
| [simulation/__init__.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/__init__.py), [__init__.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/__init__.py) | Public package exports for spotting types and helpers. |
| [test_firebrand_spotting.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/tests/test_firebrand_spotting.py) | 12 deterministic tests covering all Cases A–P, checkpoint split-run parity, CRN source isolation, and causal weather isolation. |
| [run_spotting_benchmark.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/benchmarks/spotting_experiments/run_spotting_benchmark.py), [results.json](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/benchmarks/spotting_experiments/results.json) | Reproducible paired-seed benchmark and sensitivity experiment runner + JSON evidence. |

---

## 5. Verification & Test Suite Results

- **Phase 3 Spotting Suite ([test_firebrand_spotting.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/tests/test_firebrand_spotting.py)):** **`12 passed in 17.25s`** (Cases A–P: disabled Phase 2 parity, weak wind/intensity, strong wind cross-water, wind away from bank, narrow vs. wide lake ordinary vs. extreme, dry vs. wet bank ignition rejection, built-up/water target rejection, beyond-$D_{\max}$ rejection & non-guaranteed ignition inside $D_{\max}$, unavailable canopy & invalid vegetation `-999`/`NaN`, `SimulationCheckpoint` split-run exact equality, paired-seed CRN source-cell independence, and poisoned future weather non-leakage).
- **Phase 7.1 Attribute Completeness Check:** `test_runtime_attribute_completeness_and_static_array_immutability` passed (`1 passed in 5.93s`).
- **Complete Offline Regression Suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`447 passed, 2 warnings in 955.47s (0:15:55)`** (the 2 warnings are pre-existing Rasterio `NotGeoreferencedWarning` notices in `tests/test_raster_ingestion.py`).

---

## 6. Paired Benchmark & Sensitivity Analysis

All paired experiments used identical `POST_STEP(0)` checkpoints, weather timelines, grids, and seeds `{20261219, 101, 202}` with `step_indexed_crn=True` (measured in [results.json](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/benchmarks/spotting_experiments/results.json)).

### 6.1 Curated Scenario Comparison (Mean across 3 Paired Seeds, `H=72`)

| Scenario | Mean Affected (`Off` → `On`) | Mean Burned (`Off` → `On`) | Mean Active Fire (`Off` → `On`) | Mean Spot Ignitions | Mean Cross-Water Spots | Mean Potential Firebrands |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WOODLAND_BASELINE` | `462.0 → 468.67` | `437.0 → 444.33` | `25.0 → 24.33` | `8.0` | `0.0` | `288.67` |
| `HIGH_WIND_SPREAD` | `751.0 → 753.33` | `722.0 → 723.0` | `29.0 → 30.33` | `13.67` | `0.0` | `517.33` |
| `TERRAIN_BOUNDARIES` | `431.0 → 583.0` | `405.0 → 530.0` | `26.0 → 53.0` | `64.33` | `2.0` | `1985.0` |
| `RESOURCE_CONTAINMENT` | `558.0 → 559.67` | `550.0 → 550.33` | `8.0 → 9.33` | `8.0` | `0.0` | `367.33` |

- **Honest per-seed variance (`TERRAIN_BOUNDARIES`):** Seeds `20261219`, `101`, `202` with spotting enabled produced `656`, `733`, and `360` total affected cells (`2`, `3`, and `1` cross-water spots; `431` when disabled). On `seed=202`, spotting ignited dry shore cells slightly earlier inside sub-step timing, shifting burnout boundaries around marginal cells so total extent ended lower (`360 < 431`). No parameter tuning was applied to force uniform expansion across every seed.

### 6.2 Mixed-Fuel 200 m River Crossing: Target Category Behavior (`32×32`, 3 Seeds)

- Direct surface spread (`enable_spotting=False`): `81` affected cells (`0` East-bank crossings).
- Spotting enabled: `585` affected cells across all 3 seeds (`54 / 64 / 78` spot ignitions; `32 / 34 / 48` across water).
- All-in-bounds viable landings & realized ignition fractions (pooled over 3 seeds, including already-burning/burned/water cells):
  - `10 Tree cover`: `9,176` landings → `85` spot ignitions (`0.93%`)
  - `20 Shrubland`: `5,447` landings → `50` spot ignitions (`0.92%`)
  - `30 Grassland`: `2,510` landings → `37` spot ignitions (`1.47%`)
  - `40 Cropland`: `1,171` landings → `24` spot ignitions (`2.05%`)
  - `50 Built-up`: `125` landings → **`0`** spot ignitions (`0.0%`, `TARGET_NON_BURNABLE`)
  - `80 Permanent water`: `1,703` landings → **`0`** spot ignitions (`0.0%`, `TARGET_IS_WATER`)

### 6.3 Parameter Sensitivity Analysis (3 Paired Seeds Each)

| Parameter | Low (`val` → mean spots / affected) | Nominal (`val` → mean spots / affected) | High (`val` → mean spots / affected) |
| :--- | :---: | :---: | :---: |
| `base_brands_per_cell_per_step` (`HIGH_WIND_SPREAD`) | `0.4` → `2.0 / 751.0` | `1.6` → `13.67 / 753.33` | `3.2` → `29.67 / 760.0` |
| `distance_scale_m` (`HIGH_WIND_SPREAD`) | `140.0` → `1.33 / 752.0` | `280.0` → `13.67 / 753.33` | `560.0` → `15.0 / 756.0` |
| `base_ignition_probability` (`HIGH_WIND_SPREAD`) | `0.30` → `5.33 / 752.67` | `0.65` → `13.67 / 753.33` | `0.90` → `17.33 / 753.0` |
| `spotting_moisture_extinction_pct` (`HIGH_WIND_SPREAD`) | `22.0` → `3.33 / 751.33` | `32.0` → `13.67 / 753.33` | `40.0` → `20.0 / 754.33` |
| `water_crossing_cooling_rate_per_km` (`HIGH_WIND_SPREAD`) | `0.15` → `13.67 / 753.33` (`0` water) | `0.55` → `13.67 / 753.33` (`0` water) | `1.25` → `13.67 / 753.33` (`0` water) |
| `water_crossing_cooling_rate_per_km` (`TERRAIN_BOUNDARIES`) | `0.15` → `64.33 / 583.0` (`2.0` cross-water) | `0.55` → `64.33 / 583.0` (`2.0` cross-water) | `1.25` → `63.67 / 582.0` (`1.67` cross-water) |

---

## 7. Runtime and Memory Overhead (`HIGH_WIND_SPREAD`, 72 Steps, 5 Seeds Post-Warmup)

Measured via `benchmarks/spotting_experiments/run_spotting_benchmark.py`:
- **Spotting Disabled (`enable_spotting=False`):** Median `882.94 ms` (`min=803.93 ms`, `max=916.94 ms`), peak `tracemalloc` `2001.10 KiB`.
- **Spotting Enabled (`enable_spotting=True`):** Median `1345.87 ms` (`min=1271.98 ms`, `max=1455.81 ms`), peak `tracemalloc` `2738.67 KiB`.
- **Measured Wall-Clock Overhead:** `+52.43%` (`~6.4 ms/step` across 72 steps on 64×64 grid, practical for offline simulations and rolling-horizon rollouts).

---

## 8. Known Scientific Limitations

1. **Reduced-Order Albini/Schroeder Approximation:** Stand-level tree height, species, DBH, bark/firebrand particle geometry, terminal fall velocity, atmospheric boundary-layer stability, and sub-step wind gusts are unavailable in FIRELINE datasets. This is not an exact Albini (1979/1983) implementation and parameters are uncalibrated against historical Ooty/Nilgiris spotting records.
2. **Coarse `100 m` Discretization:** World-unit transport displacements map to discrete `100 m × 100 m` cells (`1.0 ha`), smoothing sub-cell landing uncertainty and narrow water/fuel boundaries.
3. **Default Disabled in Live Baseline Sessions:** Curated demo scenario specs retain `enable_spotting=False` by default so baseline containment comparisons preserve Phase 2 determinism unless spotting is explicitly enabled for experiments.
4. **No Fleet Expansion Included:** Resource inventories and dynamic demand estimation belong to subsequent phases and were intentionally left untouched.

# Phase 10 — Physical Resource Modelling & Source-Backed Parameterisation

**Workstream:** Phase 10 Workstream D (Physical Resource Modelling & Source-Backed Parameterisation)  
**Calibration Status:** `UNCALIBRATED` *(all literature-derived and reduced-order software mappings below are uncalibrated against Nilgiris/Ooty field operations and historical Indian wildfire suppression logs; sensitivity ranges are mandatory)*  
**Target Simulation Grid:** `100 m × 100 m` cell (`10,000 m²` = `1.0 ha`; orthogonal neighbor distance `100.0 m`, diagonal neighbor distance `141.421 m`), `600 s` (`10 min`) timestep (`GridSpec`, `SimulationConfig`).

> [!IMPORTANT]
> **Scientific Integrity & Non-Calibration Notice:**  
> Published North American / international agency specifications (NWCG, NFPA, USFS) and peer-reviewed forestry studies provide **literature-grounded reference bounds**, **not** field-calibrated parameters for Ooty/Nilgiris vegetation, terrain, or Indian fire service apparatus. Every parameter table in this document carries `calibration_status = "UNCALIBRATED"` alongside explicit applicable conditions and uncertainty/sensitivity ranges.

---

## 1. Audit of Existing FIRELINE Resource Contracts & Baseline Discrepancies

Direct inspection of the repository shows that FIRELINE already provides rich typed resource and logistics schemas, while live simulation defaults still rely on uncalibrated abstract parameters:

| Module / File | Current Implementation & Default Values | Observed Gap vs. Physical Wildfire Operations |
|---|---|---|
| `data/firefighting_units.csv` (L1–5), `src/fireline/api/catalogue.py` (`_real_ooty_demo_units`) | 4 legacy `UnitSpec` units (`U01`–`U04`): `travel_speed_m_s = 3.2–4.0 m/s` (`11.5–14.4 km/h`), `suppression_capacity_units = 75–100`, `suppression_rate_units_per_min = 1.8–2.2 units/min`, `cooldown_minutes = 20–30 min`, `operating_profile_provenance = "SYNTHETIC_DEFAULT_DEMO_PROFILE"` | **Speed & rate mismatch:** `3.2–4.0 m/s` is sustained running speed for a loaded foot crew (real flat loaded firefighter foot speed is `1.1–1.3 m/s`, dropping to `0.3–0.9 m/s` on slope), yet slow for paved-road fire apparatus (`16.7–25.0 m/s`). At `1.8–2.2 units/min` against `18.0 units`, one unit suppresses an entire `1.0 ha` cell in `8.2–10.0 min` (`100 m / 600 s`), which is `1.75×–4.2×` faster than a 20-person Type 1 Hotshot crew in grass/timber (`35.2–57.0 m / 600 s`) and `3×–15×` faster under empirical large-fire derating. |
| `src/fireline/agents/suppression.py` (`SuppressionConfig`, L10–63) | `base_effort_threshold_units = 18.0`, `fuel_effort_scale_units_per_kg_m2 = 0.0`, `provenance_label = "SYNTHETIC_SOFTWARE_SUPPRESSION_BASELINE_UNCALIBRATED"` | Effort required per burning cell (`18.0 units`) is invariant to fuel load, fuel class (grass vs. timber/brush), slope, attack method (direct vs. indirect), and fireline intensity. |
| `src/fireline/agents/traversability.py` (`TraversabilityPolicy`, L27–57) | `enable_terrain_cost_multipliers = False` by default; `slope_penalty_per_deg = 0.02`; `landcover_cost_multipliers = {10: 1.25, 20: 1.15, 30: 1.00, 40: 1.00, 50: 1.00, 60: 1.00, 90: 1.50, 100: 1.50}` | Because `enable_terrain_cost_multipliers = False`, slope steepness and dense tree/shrub cover cause **zero** travel-speed degradation unless explicitly enabled, and `slope_penalty_per_deg = 0.02` is a linear placeholder rather than an exponential Tobler/USFS hiking curve. |
| `src/fireline/contracts/resources.py` (`ResourceCategory`, `CapabilityContract`, `OperationalResourcePackage`) | Supports `GROUND_CREW`, `FIRE_ENGINE`, `WATER_TENDER`, `SPECIALIST_SUPPRESSION_TEAM`, `CUSTOM_SUPPRESSION_RESOURCE`, `water_tank_capacity_litres`, `litres_per_suppression_unit`, `effective_range_cells`, `max_fireline_intensity_kw_per_m`, `crew_size`, `PersonnelSpec.fatigue_fraction` | Typed fields exist and enforce strict non-invention (`None` when unconfigured), but live catalogue scenarios instantiate legacy `UnitSpec` objects with `unknown_capabilities` (`crew_size=None`, `water_tank_capacity_litres=None`, `max_fireline_intensity_kw_per_m=None`). |
| `src/fireline/contracts/logistics.py` & `src/fireline/agents/logistics.py` | `LogisticsNetworkConfig` (`road_layer_name`, `depots`, `water_sources`, `water_access_points`, `recovery_policies`), `WaterAccessPoint.require_road_access`, `RecoveryKind.CREW_RECOVERY` / `VEHICLE_DOWNTIME` / `WATER_DEPLETION` | Full runtime support exists for finite depot mobilisation delays, water-tank depletion (`litres_per_suppression_unit`), finite water-source drafting (`extraction_rate_litres_per_min`), and recovery clearances—currently exercised only in targeted Phase 6/9 benchmarks, not default curated scenarios. |
| `src/fireline/simulation/spotting.py` (`compute_fireline_intensity_proxy_kw_per_m`, L463–475) | `I = 18000.0 * min(fuel_avail_kg_m2, 4.0) * (head_ros_m_per_min / 60.0)` | Evaluates Byram-style intensity using **total available cell fuel load** (`1.0–1.85 kg/m²`) rather than flaming-front surface fuel consumption ($w_a$). At `w = 1.0 kg/m²` and `ROS = 4.0 m/min`, `I = 1,200 kW/m`, immediately exceeding the `346 kW/m` hand-crew direct-attack threshold everywhere on head fire unless flanking ROS or surface-front fuel fraction is accounted for. |

---

## 2. Exact Unit Conversion Standards for FIRELINE (`100 m × 100 m`, `600 s`)

All conversions in this document use exact SI definitions:

| Quantity | Conversion Identity | FIRELINE Grid / Step Equivalent |
|---|---|---|
| Chain to meters | `1 chain = 66 ft = 20.1168 m` | `100 m` orthogonal cell edge = `4.9710 chains`; `141.421 m` diagonal = `7.0300 chains` |
| Chains/hour to m/600 s | `1 ch/h = 20.1168 m/h = 0.33528 m/min` | `1 ch/h = 3.3528 m / 600 s` (`0.03353` orthogonal cell-edges / step) |
| US gallon to litres | `1 US gal = 3.785411784 L` | `150 gal = 567.8 L`; `500 gal = 1,892.7 L`; `1,000 gal = 3,785.4 L`; `2,500 gal = 9,463.5 L`; `4,000 gal = 15,141.6 L` |
| GPM to L/min & L/600 s | `1 GPM = 3.785411784 L/min` | `10 GPM = 37.9 L/min (379 L/600s)`; `50 GPM = 189.3 L/min (1,893 L/600s)`; `150 GPM = 567.8 L/min (5,678 L/600s)` |
| Speed conversions | `1 m/s = 3.6 km/h = 60 m/min` | `1.0 m/s = 600 m / 600 s` (`6.0` orthogonal cells/step); `1.0 km/h = 0.2778 m/s = 166.7 m / 600 s` |
| Cell area | `100 m × 100 m = 10,000 m²` | `1.0 ha` per cell; `64 × 64` standard grid = `4,096 ha` (`40.96 km²`) |

---

## 3. Source-Backed Physical Resource Parameter Catalogue

Every record below carries `calibration_status = "UNCALIBRATED"`. Values distinguish **Agency Specifications / Handbook Baselines** from **Empirical Large-Fire Derating** and **Sensitivity Ranges**.

### 3.1 Ground Crews (`ResourceCategory.GROUND_CREW`)

#### A. Staffing, Handline Production Rates & Empirical Derating

| Parameter / Resource Class | Authoritative Baseline Value / Range | FIRELINE Grid Mapping (`m/h` -> `m/600s`) | Applicable Conditions | Uncertainty / Sensitivity Range | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|
| **Type 1 Crew (IHC) Staffing** | `20–22` personnel | `crew_size = 20` (`[18, 22]`) | Interagency Hotshot Crew; initial attack, heavy line construction, burnout | `[18, 22]` persons | NWCG PMS 200; Wildfire Today / NIFC IHC specs | `UNCALIBRATED` |
| **Type 2 / Type 2 IA Crew Staffing** | `20` personnel (standard module; `10` for half-module IA) | `crew_size = 20` (`[10, 20]`) | General handline construction, holding, mop-up | `[10, 20]` persons | NWCG PMS 200 / PMS 410-1 | `UNCALIBRATED` |
| **T1 IHC — Grass (FM 1–3), Direct** | `17 ch/h` (`12–21 ch/h`) | `342.0 m/h` -> **`57.0 m/600s`** (`40.2–70.4 m/600s`) = `0.57` cell-edges/step (`17.5 min` per `100 m` edge) | 20-person crew, direct edge attack, light grass, flat/moderate slope | `0.20×–1.00×` handbook under large-fire derating (`11.4–70.4 m/600s`) | NWCG PMS 410-1 / PMS 210; Broyles (2011) `1151-1805-SDTDC`; Holmes & Calkin (2013) | `UNCALIBRATED` |
| **T1 IHC — Chaparral (FM 4), Direct** | `6.6 ch/h` (`5–8 ch/h`) | `132.8 m/h` -> **`22.1 m/600s`** (`16.8–26.8 m/600s`) = `0.22` cell-edges/step (`45.2 min` per `100 m` edge) | 20-person crew, dense tall chaparral/heavy brush requiring cutting | `0.20×–1.00×` (`4.4–26.8 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T1 IHC — Brush/Slash (FM 5–6), Direct** | `16.5 ch/h` (`14–19 ch/h`) | `331.9 m/h` -> **`55.3 m/600s`** (`46.9–63.7 m/600s`) = `0.55` cell-edges/step | 20-person crew, moderate brush / dormant hardwood slash | `0.20×–1.00×` (`11.1–63.7 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T1 IHC — Timber Litter (FM 8–10), Direct** | `10.5 ch/h` (`9–12 ch/h`) | `211.2 m/h` -> **`35.2 m/600s`** (`30.2–40.2 m/600s`) = `0.35` cell-edges/step (`28.4 min` per `100 m` edge) | 20-person crew, closed timber litter & understory (`WorldCover 10` proxy) | `0.20×–1.00×` (`7.0–40.2 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T1 IHC — Indirect Line (FM 1–3 / FM 4 / FM 8–10)** | `9.5` (`7.7–11.3`) / `5.0` (`2.7–7.3`) / `6.9` (`6.0–7.8`) `ch/h` | `31.9` / `16.8` / `23.1 m/600s` | Wider cleared control lines away from active flame edge | `0.20×–1.00×` (`3.4–37.9 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T2 / T2 IA — Grass (FM 1–3), Direct** | `10.0 ch/h` (`5.0–15.0 ch/h`) | `201.2 m/h` -> **`33.5 m/600s`** (`16.8–50.3 m/600s`) = `0.34` cell-edges/step | 20-person Type 2 crew, direct attack in grass | `0.20×–1.00×` (`6.7–50.3 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T2 / T2 IA — Brush/Timber (FM 4–10), Direct** | `7.0 ch/h` (`6.2–7.9 ch/h`) | `140.8 m/h` -> **`23.5 m/600s`** (`20.8–26.5 m/600s`) = `0.24` cell-edges/step | 20-person Type 2 crew, brush & timber litter | `0.20×–1.00×` (`4.7–26.5 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **T2 / T2 IA — Indirect Line (All FM 1–10)** | `4.2 ch/h` (`2.7–5.7 ch/h`) | `84.5 m/h` -> **`14.1 m/600s`** (`9.1–19.1 m/600s`) = `0.14` cell-edges/step | 20-person Type 2 crew, indirect wide control line | `0.20×–1.00×` (`2.8–19.1 m/600s`) | NWCG PMS 410-1; Broyles (2011) | `UNCALIBRATED` |
| **Large-Fire Empirical Derating Multiplier** | `14%–93%` of handbook rates (handcrews often `~20%` average on extended campaigns) | Multiply handbook `m/600s` by `0.20–0.93` (nominal `0.50` for extended attack; `0.75–1.00` initial attack) | Extended-attack / large fires with fatigue, pullbacks, complex terrain, safety margins | `[0.14, 0.93]` | Holmes & Calkin (2013), `doi:10.1071/WF11098`; Katuwal et al. (2016); Hirsch & Martell (1996), `doi:10.1071/WF9960199` | `UNCALIBRATED` |
| **Hand-Crew Direct-Attack Intensity Limit** | `<= 346 kW/m` (`<= 100 BTU/ft/s`; `~1.2 m / 4 ft` flame length) | `max_fireline_intensity_kw_per_m = 346.0` | Direct head/flank attack with manual hand tools; above `346 kW/m` requires engines, dozers, aircraft, or indirect flank/fallback | `[250, 450] kW/m` | Byram (1959); Andrews & Rothermel (1982) Fire Characteristics Chart | `UNCALIBRATED` |

#### B. Ground Crew Foot Travel Speed, Slope Multipliers & Work-Rest Fatigue

| Parameter | Authoritative Value / Formula | FIRELINE Grid Mapping (`m/s` -> `m/600s`) | Applicable Conditions | Uncertainty / Sensitivity Range | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|
| **Tobler Hiking Function (On-Path)** | $W = 6 \exp(-3.5 \lvert s + 0.05\rvert)\text{ km/h}$, $s = \tan\theta$ | Flat (`0°`): `5.04 km/h` = **`1.40 m/s`** (`839 m/600s`); `+10°`: `0.75 m/s` (`453 m/600s`); `+20°`: `0.39 m/s` (`235 m/600s`); `+30°`: `0.19 m/s` (`111 m/600s`) | Established trails/paths, unweighted hiker | `±20%` pace variance | Tobler (1993), NCGIA TR 93-1 | `UNCALIBRATED` |
| **Tobler Off-Path Factor** | `0.60 × W_on_path` | Flat (`0°`): `3.02 km/h` = **`0.84 m/s`** (`504 m/600s`); `+10°`: `0.45 m/s` (`272 m/600s`); `+20°`: `0.23 m/s` (`141 m/600s`) | Unmanaged off-path terrain, rocks, dense vegetation | `[0.45, 0.75]` multiplier | Tobler (1993) | `UNCALIBRATED` |
| **Wildland Firefighter Loaded Foot Speed (USFS Empirical)** | Flat: `4.0–4.7 km/h`; `10–20%` (`5.7–11.3°`): `~3.2 km/h`; `20–40%` (`11.3–21.8°`): `~2.1 km/h`; `40–60%+` (`21.8–31°+`): `~1.0 km/h` | Flat: **`1.11–1.31 m/s`** (`667–783 m/600s`); `10–20%` uphill: **`0.89 m/s`** (`533 m/600s`); `20–40%`: **`0.58 m/s`** (`350 m/600s`); `40–60%+`: **`0.28 m/s`** (`167 m/600s`) | Loaded wildland crew (packs, tools, shelter, water); dense understory LiDAR roughness further reduces speed | `±25%` across vegetation density & fitness | Campbell, Dennison & Butler (2017), `doi:10.1071/WF17031`; Campbell et al. (2019), `doi:10.3390/fire2030040` | `UNCALIBRATED` |
| **Landcover Impedance Proxy (`WorldCover`)** | Dense tree/shrub/wetland slows off-path pace vs. grass/roads | Cost multiplier `c_lc`: Built-up/Road (`50`) `1.0`, Grass/Crop/Bare (`30,40,60`) `1.0–1.1`, Shrub (`20`) `1.3–1.6`, Tree (`10`) `1.4–1.8`, Wetland (`90`) `1.8–2.5` (current `TraversabilityPolicy`: `1.0 / 1.15 / 1.25 / 1.50` when enabled) | Mapped to `TraversabilityPolicy.landcover_cost_multipliers` (`cost_mult >= 1.0`) | `[1.0, 2.5]` | Tobler (1993) off-path `1/0.6 = 1.67`; Campbell et al. (2017) vegetation density | `UNCALIBRATED` |
| **Crew Max Traversable Slope** | Operational foot steepness limit (`~35–45°` = `70–100%` slope) | `max_traversable_slope_deg = 40.0°` (`[35°, 45°]`; cliff/scree >45° unsafe for line construction) | Off-road foot crews with hand tools | `[35°, 45°]` | USFS / NWCG safety & Campbell et al. (2017) | `UNCALIBRATED` |
| **Work / Rest Ratio & Shift Limits** | **2:1** (`2 h` work/travel : `1 h` rest/sleep); standard shift `<= 16 h` (`96` steps); rare exception cap `24 h` (`144` steps) | Over `H=72` (`12 h`), continuous work without rest accumulates fatigue; e.g., **duty cycle `0.67`** (`120 min` active -> `60 min` rest, or `20 min` tactical rest/cooldown per `40–60 min` continuous heavy digging) | Mandatory NWCG fatigue mitigation for crews & overhead | Rest duty `[0.25, 0.33]` of total shift | NWCG IRPG (PMS 461, `nwcg.gov/publications/461`); Red Book | `UNCALIBRATED` |
| **Fatigue Accumulation (`PersonnelSpec.fatigue_fraction`)** | Continuous active line work increases fatigue; sustained handbook rates assume short rest breaks (`~10–15 min/h`), while extended shift >8–12 h degrades output | Recommended `fatigue_fraction` step increment `+0.015` to `+0.025` per `600 s` active suppression (`0.0 -> 1.0` over `6.7–11.1 h`), triggering `RecoveryKind.CREW_RECOVERY` (`30–60 min` rest or `1:2` rest credit) at `fatigue_fraction >= 0.85` | Software model bridging `PersonnelSpec.fatigue_fraction` & NWCG 2:1 guidance (no physiological claim) | `[0.010, 0.030] / step` | NWCG PMS 461; Broyles (2011); Holmes & Calkin (2013) | `UNCALIBRATED` |

---

### 3.2 Fire Engines (`ResourceCategory.FIRE_ENGINE`)

#### A. Apparatus Typing, Tank, Pump, Hose Flow & Endurance (Mapped to `600 s`)

| Engine Type | Min Tank (`gal` -> `L`) | Typical Tank (`L`) | Min Pump (`GPM @ PSI` -> `L/min`) | Sustainable Wildland Nozzle Application (`L/min` & `L/600s`) | Tank Endurance at Sustainable Flow | Min Crew | Hose Reach (`ft` -> `m` -> cells) | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|---|---|---|
| **Type 1 (Structural)** | `300 gal` = **`1,135.6 L`** | `1,893–2,839 L` (`500–750 gal`) | `1,000 GPM @ 150 psi` = **`3,785 L/min`** | `114–284 L/min` (`30–75 GPM` 1.5" line) -> **`1,140–2,840 L/600s`** (or `568–946 L/min` WUI master) | `4.0–10.0 min` (`0.4–1.0` steps) on `1,136 L` (`10–25 min` on `2,839 L`) | `4` | Improved roads / WUI hydrants; `effective_range_cells = 1–2` | NWCG PMS 200; NFPA 1901/1900 | `UNCALIBRATED` |
| **Type 3 (Wildland Workhorse, 4×4)** | `500 gal` = **`1,892.7 L`** | `1,893–2,839 L` (`500–750 gal`) | `150 GPM @ 250 psi` = **`567.8 L/min`** | `57–114 L/min` (`15–30 GPM` 1" lateral) to `114–227 L/min` (`30–60 GPM` 1.5" trunk) -> **`570–2,270 L/600s`** (nominal `114 L/min` = `1,140 L/600s`) | **`8.3–33.2 min`** (`0.83–3.32` steps; nominal `16.6 min` = `1.66` steps) at `1,893 L` | `3` (typ. `3–5`) | `1,000 ft` (`305 m`) 1.5" + `500 ft` (`152 m`) 1" -> `effective_range_cells = 2–4` (progressive hose lay from road) | NWCG PMS 200; NFPA 1906/1900 | `UNCALIBRATED` |
| **Type 4 (Wildland Tanker/Engine)** | `750 gal` = **`2,839.1 L`** | `2,839–3,785 L` | `50 GPM @ 100 psi` = **`189.3 L/min`** | `57–114 L/min` -> **`570–1,140 L/600s`** | **`24.9–49.8 min`** (`2.5–5.0` steps) | `2` | `300 ft` (`91 m`) 1.5" + `300 ft` (`91 m`) 1" -> `effective_range_cells = 1–2` | NWCG PMS 200; NFPA 1906 | `UNCALIBRATED` |
| **Type 5 (Wildland Mid-Light)** | `400 gal` = **`1,514.2 L`** | `1,514–1,893 L` | `50 GPM @ 100 psi` = **`189.3 L/min`** | `57–114 L/min` -> **`570–1,140 L/600s`** | **`13.3–26.6 min`** (`1.3–2.7` steps) | `2` | `300 ft` (`91 m`) 1.5" + `300 ft` (`91 m`) 1" -> `effective_range_cells = 1–2` | NWCG PMS 200; NFPA 1906 | `UNCALIBRATED` |
| **Type 6 (Light Brush Rig, 4×4)** | `150 gal` = **`567.8 L`** | `568–1,136 L` (`150–300 gal`) | `50 GPM @ 100 psi` = **`189.3 L/min`** | `38–114 L/min` (`10–30 GPM` 1" line) -> **`380–1,140 L/600s`** (nominal `57 L/min` = `570 L/600s`) | **`5.0–15.0 min`** (`0.5–1.5` steps; nominal `10.0 min` = `1.0` step) at `568 L` | `2` (typ. `2–3`) | `300 ft` (`91 m`) 1.5" + `300 ft` (`91 m`) 1" -> `effective_range_cells = 1–2` | NWCG PMS 200; NFPA 1906 | `UNCALIBRATED` |

#### B. Fire Engine Mobility, Road/Slope Constraints, Intensity Limit & Refill

| Parameter | Authoritative Value / Range | FIRELINE Grid Mapping | Applicable Conditions | Uncertainty / Sensitivity Range | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|
| **Paved Road Travel Speed** | `60–90 km/h` | **`16.7–25.0 m/s`** (subject to road curvature/traffic) | Apparatus traveling on asphalt/paved roads (`landcover_code == 50` or configured `road_layer_name`) | `[12.0, 25.0] m/s` | Wildland emergency vehicle speed literature (Tuzvo / EU/US rural road studies) | `UNCALIBRATED` |
| **Dirt / Forest Road Travel Speed** | Medium Engine (Type 3/4): `~20 km/h`; Light Brush 4×4 (Type 6): `40–70 km/h` | Type 3/4: **`5.56 m/s`** (`3,333 m/600s`); Type 6: **`11.1–19.4 m/s`** (`6,667–11,667 m/600s`, conservative unimproved forest track `5.5–11.1 m/s`) | Graded/unimproved forest roads, dust, corrugations, tight curves | Type 3: `[3.5, 8.3] m/s`; Type 6: `[5.5, 16.7] m/s` | Wildland vehicle off-road vs. road transit literature | `UNCALIBRATED` |
| **Off-Road / No-Road Access** | Heavy/medium engines (Type 1, 3, 4) **cannot** leave roads (`0 m/s` off-road); UTVs/light brush `<= 10 km/h` (`<= 2.78 m/s`) only in open/sparse terrain | **Require `road_layer_name`** for Type 1/3/4 chassis; beyond road edge, crews dismount on foot (`1.1 m/s`) or extend progressive hose lays (`1–4` cells) | Prevents unrealistic cross-forest engine driving in dense timber/steep terrain | Dismount/hose reach `[1, 4]` cells | NFPA 1906; Tuzvo vehicle mobility study | `UNCALIBRATED` |
| **Slope Stability & Gradeability** | **NFPA 1901 (Structural):** `26.5°` static tilt, `~6%` (`3.4°`) highway grade; **NFPA 1906 (Wildland):** `30°` static tilt, `10%` (`5.7°`) stationary operational grade, `~30%` (`16.7°`) service climbing grade | Type 1: `max_traversable_slope_deg = 12°` (`[8°, 15°]`); Type 3/4/5: `18°` (`[15°, 22°]`); Type 6: `22°` (`[18°, 26°]`) — strictly below `30°` static rollover limit | Operational driving grades are substantially below static tilt-table failure angles | `[10°, 25°]` operational | NFPA 1901, NFPA 1906, NFPA 1900 | `UNCALIBRATED` |
| **Engine Direct-Attack Intensity Limit** | `<= 1,730 kW/m` (`<= 500 BTU/ft/s`; `~1.2–2.4 m / 4–8 ft` flame length) | `max_fireline_intensity_kw_per_m = 1730.0` | Direct/flank attack with water/Class A foam; above `1,730 kW/m` shifts to indirect / structure protection / air support | `[1,200, 2,000] kW/m` | Byram (1959); Andrews & Rothermel (1982) | `UNCALIBRATED` |
| **Refill Compatibility & Duration** | Must draft from `10 ft` lift (`NWCG`); Hydrant/Nurse fill up to `1,000 GPM` (`3,785 L/min`, poly-tank max `100 psi`); Field drafting `200–500 GPM` (`757–1,893 L/min`) | `refill_compatible = True`; `WaterAccessPoint.extraction_rate_litres_per_min`: **`750–1,900 L/min`** (drafting) to **`1,900–3,785 L/min`** (hydrant/nurse). Type 3 (`1,893 L`) pump fill = `0.5–2.5 min` + `2–4 min` hookup/prime/disconnect = **`3–7 min`** (`0.3–0.7` steps); Type 6 (`568 L`) = **`2–4 min`** | Requires `WaterAccessPoint` with `requires_pump=True`, `require_road_access=True`, and finite `WaterSource` reserve | Extraction rate `[380, 3,785] L/min`; hookup overhead `[2, 5] min` | NWCG PMS 200; Fire Apparatus poly-tank & drafting standards | `UNCALIBRATED` |

---

### 3.3 Water Tenders (`ResourceCategory.WATER_TENDER`)

Water tenders act primarily as **mobile water logistics / shuttle assets** (Support S1–S3) or **dual shuttle/pump-and-roll suppression support** (Tactical T1–T2).

| Tender Type | Tank Capacity (`gal` -> `L`) | Pump Flow (`GPM @ PSI` -> `L/min`) | Gravity Dump / Transfer Rate | NWCG Max Refill Time & Fill Rate | Travel Speed & Road Access | Min Crew | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|---|---|
| **Support Tender S1** | `4,000+ gal` = **`15,141.6+ L`** | `300 GPM @ 50 psi` = **`1,135.6 L/min`** | Gravity dump `1,000–1,700+ GPM` (`3,785–6,435 L/min`) -> `2–4 min` dump + `~2 min` maneuver; nurse transfer `300–500 GPM` (`1,136–1,893 L/min`) | `<= 30 min` (`>= 505 L/min` min; `1,000 GPM = 3,785 L/min` hydrant fill -> `4.0 min` + `2–3 min` hookup = `6–7 min`) | Paved/improved roads only (`13.9–22.2 m/s` paved, `4.5–5.6 m/s` graded gravel); **no off-road** (`max_slope <= 12°`); no pump-and-roll | `1` | NWCG PMS 200; NFPA 1906/1901; FireEngineering dump-chute tests | `UNCALIBRATED` |
| **Support Tender S2** | `2,500 gal` = **`9,463.5 L`** | `200 GPM @ 50 psi` = **`757.1 L/min`** | Gravity dump `60–90 s` (`3,785–6,435 L/min`) + `2 min` maneuver (`~3.5 min` total) | `<= 20 min` (`>= 473 L/min` min; `1,000–1,900 L/min` field -> `5–9.5 min`; `3,785 L/min` hydrant -> `2.5 min` + `2 min` = `4.5 min`) | Paved/graded roads (`4.5–5.6 m/s` forest road, `13.9–22.2 m/s` paved); `max_slope <= 14°`; no pump-and-roll | `1` | NWCG PMS 200; ISO/PIAL shuttle standards | `UNCALIBRATED` |
| **Support Tender S3** | `1,000 gal` = **`3,785.4 L`** | `200 GPM @ 50 psi` = **`757.1 L/min`** | `60–90 s` dump / `5.0 min` pumped transfer (`757 L/min`) | `<= 15 min` (`>= 252 L/min` min; `2.0–5.0 min` pump + `2 min` hookup = **`4–7 min`**) | Forest/rural roads (`5.6–8.3 m/s` dirt, `15–22 m/s` paved); `max_slope <= 16°`; no pump-and-roll | `1` | NWCG PMS 200 | `UNCALIBRATED` |
| **Tactical Tender T1** | `2,000 gal` = **`7,570.8 L`** | `250 GPM @ 150 psi` = **`946.4 L/min`** | `~2–3 min` gravity dump or `946 L/min` pump transfer; `57–227 L/min` direct fire attack (Class A foam + pump-and-roll) | `4–10 min` (`757–1,900 L/min` drafting + `2–3 min` hookup) | 4×4 / 6×6 forest roads (`5.5–8.3 m/s` dirt, `15–22 m/s` paved); `max_slope <= 18–20°`; pump-and-roll capable | `2` | NWCG PMS 200; NFPA 1906 | `UNCALIBRATED` |
| **Tactical Tender T2** | `1,000 gal` = **`3,785.4 L`** | `250 GPM @ 150 psi` = **`946.4 L/min`** | `~2 min` dump or `946 L/min` pump transfer; `57–227 L/min` direct attack | `2–6 min` (`757–1,900 L/min` drafting + `2–3 min` hookup) | 4×4 forest roads (`5.5–9.7 m/s` dirt); `max_slope <= 20°`; pump-and-roll capable | `2` | NWCG PMS 200; NFPA 1906 | `UNCALIBRATED` |

*Water Shuttle Cycle Formula (for Workstream E/C logistics modeling):*  
$$Q_{\text{shuttle}} = \frac{V_{\text{tank}}}{t_{\text{fill}} + t_{\text{travel, round-trip}} + t_{\text{dump/maneuver}}} \quad [\text{L/min}]$$
Example: A Support S2 tender (`9,464 L`) on a `3 km` forest-road round trip (`5.56 m/s` -> `9.0 min` round trip), `6.0 min` fill (`1,577 L/min` avg incl. hookup), and `3.5 min` dump/maneuver delivers `9,464 / 18.5 = 511.6 L/min` sustained (`5,116 L / 600 s`), supporting `~4` continuous `114 L/min` (`30 GPM`) Type 3 attack lines!

---

### 3.4 Specialist Suppression Teams (`ResourceCategory.SPECIALIST_SUPPRESSION_TEAM`)

| Team / Category | Personnel | Line Production / Operational Role (`m/h` -> `m/600s`) | Mobility & Terrain Limits | Intensity Limit & Notes | Uncertainty / Sensitivity Range | Authoritative Citation | `calibration_status` |
|---|---|---|---|---|---|---|---|
| **Wildland Fire Module (WFM)** | `7–10` persons | Tactical firing/burnout, holding, monitoring; manual line rate scales proportionally (`0.35–0.50×` 20-person T1 IHC): **`12.3–28.5 m/600s`** direct (timber–grass), **`8.1–16.0 m/600s`** indirect | Foot travel: **`1.11–1.31 m/s`** flat (`667–783 m/600s`), slope-attenuated per Campbell et al. (2017); `max_slope <= 40°` | Direct handline `<= 346 kW/m`; value lies in `STRATEGIC_CHOKEPOINT_DEFENSE` & controlled burnout (when modelled) | Line rate `[6, 35] m/600s` | NWCG PMS 200 | `UNCALIBRATED` |
| **Helitack Module (Ground Phase)** | `7–12` persons (typical module; up to `20` T1) | Ground line rate proportional to staffing (`0.35–0.60×` T1 IHC): **`12.3–34.2 m/600s`** direct (timber–grass) | Foot speed **`1.11–1.31 m/s`** flat once inserted; **note:** helicopter transit (`30–55 m/s` unobstructed airspeed) is **NOT implemented** in current ground graph (`TraversabilityGrid` blocks water/steep terrain) | Direct `<= 346 kW/m`; do not simulate aerial teleportation without an explicit `AERIAL` graph layer | Line rate `[8, 40] m/600s`; ground-only unless aerial contract added | NWCG PMS 200 | `UNCALIBRATED` |
| **Heavy Equipment / Dozer Team (Type 1/2/3)** | `2` persons (operator + swamper / HEQB) | Single-pass line rates: **Grass** `30–80 ch/h` (`604–1,609 m/h` -> **`100.6–268.2 m/600s`**, nom `184.4 m/600s`); **Brush** `10–45 ch/h` (`201–905 m/h` -> **`33.5–150.9 m/600s`**, nom `92.2 m/600s`); **Timber/Slash** `2–20 ch/h` (`40–402 m/h` -> **`6.7–67.1 m/600s`**, nom `36.9 m/600s`) | Lowbed transport on roads (`11–18 m/s`) + unloading delay (`15–30 min`), then off-road crawler working/tracking speed **`0.8–1.8 m/s`**; **strict slope limit** `<= 20°` (`[15°, 25°]`, ~`36%–47%` grade); blocked by rock/wetland (`90`) | Direct/flank attack up to **`1,730 kW/m`** (heat/smoke visibility & rollover limits apply) | Wide variance `[0.25×, 1.0×]` by rockiness, soil moisture, operator skill (Holmes & Calkin 2013) | NWCG PMS 200; USFS / Broyles / PMS 410-1 dozer tables | `UNCALIBRATED` |

---

## 4. Recommended `CapabilityContract` & `SuppressionConfig` Presets (All `UNCALIBRATED`)

To make these parameters directly consumable in FIRELINE without inventing magic numbers, we explicitly define how physical line construction and water knockdown map onto `SuppressionConfig.required_effort_units` (`base_effort_threshold_units = 18.0`, `fuel_effort_scale_units_per_kg_m2`) and `CapabilityContract`:

### 4.1 Mathematical Bridge to `100 m` Cells & `18.0` Effort Units

1. **Line-Building Resources (`GROUND_CREW`, `WFM`, `DOZER`):**  
   Suppose holding/containing one `100 m` burning cell face (`E_req = 18.0` base units) corresponds to `L_cell = 100.0 m` of control line (`1 unit = 5.556 m` of line). Then a crew producing $P$ (`m/600s`) delivers:
   $$\text{rate}_{\text{units/min}} = \frac{P\text{ [m/600s]}}{10\text{ min}} \times \frac{18.0\text{ units}}{100.0\text{ m}} = 0.018 \times P \text{ [m/600s]} \times \text{derate}$$
   For example, a **Type 1 IHC (20 persons)** in timber (`35.2 m/600s`) at `0.75×` initial-attack factor yields `0.018 * 35.2 * 0.75 = 0.475 units/min` (`37.9 min` / `3.8` steps to contain a `100 m` cell edge); in grass (`57.0 m/600s`) at `0.85×` yields `0.872 units/min` (`20.6 min` / `2.1` steps). Under heavy extended-fire derating (`0.25×` per Holmes & Calkin 2013), rate drops to `0.16–0.26 units/min` (`69–113 min` per cell unless crews form multi-unit coalitions or target flanks!).
2. **Water-Applying Apparatus (`FIRE_ENGINE`, `TACTICAL_TENDER`):**  
   If an engine discharges at sustainable flow $Q_{\text{app}}$ (`L/min`) and extinguishes a `100 m` active fire cell in `t_knockdown` (`min`), water consumed per cell is $W_{\text{cell}} = Q_{\text{app}} \cdot t_{\text{knockdown}}$ (`L`). Mapping `18.0 units` to $W_{\text{cell}}$ gives:
   $$\text{litres\_per\_suppression\_unit} = \frac{W_{\text{cell}}}{18.0}, \qquad \text{rate}_{\text{units/min}} = \frac{Q_{\text{app}}}{\text{litres\_per\_suppression\_unit}} = \frac{18.0}{t_{\text{knockdown}}}$$
   With nominal Type 3 engine flow $Q_{\text{app}} = 114\text{ L/min}$ (`30 GPM`) and `W_cell = 900 L` (`t_knockdown = 7.9 min`, `50 L/effort unit`, vs. current Phase 8/9 synthetic benchmark `20 L/effort unit` = `360 L/cell`), a `1,893 L` (`500 gal`) Type 3 engine can suppress **`2.1` cells** (`37.9 units`) before `REFILLING`. (Sensitivity range for `litres_per_suppression_unit`: `[20.0, 100.0] L/unit`, i.e., `360–1,800 L` per `1.0 ha` burning cell).

### 4.2 Reference Preset Table (`calibration_status = "UNCALIBRATED"`)

| Preset ID | `ResourceCategory` | `crew_size` | `travel_speed_m_s` (Nominal / Range) | `max_traversable_slope_deg` | `water_tank_capacity_litres` | `litres_per_suppression_unit` (Range) | `suppression_rate_units_per_min` (Range) | `suppression_capacity_units` (Pre-Refill / Shift) | `cooldown_minutes` (Duty / Tactical) | `effective_range_cells` | `max_fireline_intensity_kw_per_m` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `T1_IHC_CREW_20` | `GROUND_CREW` | `20` | `1.20` (`[0.84, 1.31]`) | `40.0` (`[35, 45]`) | `None` | `None` | `0.65` (`[0.20, 1.03]`) | `180.0` (`[90, 270]`, shift endurance) | `20.0` (`[15, 30]`, 2:1 rest cycles) | `0` (direct) / `1` | `346.0` (`[250, 450]`) |
| `T2_HAND_CREW_20` | `GROUND_CREW` | `20` | `1.11` (`[0.80, 1.25]`) | `40.0` (`[35, 45]`) | `None` | `None` | `0.42` (`[0.15, 0.65]`) | `144.0` (`[72, 216]`) | `20.0` (`[15, 30]`) | `0` / `1` | `346.0` (`[250, 450]`) |
| `TYPE_3_ENGINE` | `FIRE_ENGINE` | `4` (`[3, 5]`) | `5.56` dirt / `16.7` paved (`[3.5, 22.0]`) | `18.0` (`[15, 22]`) | `1893.0` (`[1893, 2839]`) | `50.0` (`[20.0, 100.0]`) | `2.28` (`[1.14, 3.80]`) | `37.9` per tank (`[18.9, 94.6]`, refillable) | `10.0` (`[5, 15]` hose stow; refill via logistics) | `2` (`[1, 4]` hose lay) | `1730.0` (`[1200, 2000]`) |
| `TYPE_6_BRUSH_ENGINE` | `FIRE_ENGINE` | `2` (`[2, 3]`) | `8.33` dirt / `19.4` paved (`[5.5, 25.0]`) | `22.0` (`[18, 26]`) | `568.0` (`[568, 1136]`) | `50.0` (`[20.0, 100.0]`) | `1.14` (`[0.76, 2.28]`) | `11.4` per tank (`[5.7, 28.4]`, refillable) | `5.0` (`[5, 10]`) | `1` (`[1, 2]`) | `1730.0` (`[1200, 2000]`) |
| `SUPPORT_TENDER_S2` | `WATER_TENDER` | `1` | `5.00` dirt / `16.7` paved (`[4.5, 22.0]`) | `14.0` (`[12, 16]`) | `9464.0` (`[3785, 15142]`) | Logistics shuttle only (`None` direct attack) | `N/A` (transfer `757–3785 L/min`) | Logistics reserve (`9,464 L`) | `5.0` (maneuver/hookup) | `0` (shuttle/drop tank) | `N/A` (non-attack support) |
| `TACTICAL_TENDER_T1` | `WATER_TENDER` | `2` | `5.56` dirt / `16.7` paved (`[4.5, 22.0]`) | `18.0` (`[15, 20]`) | `7571.0` (`[3785, 7571]`) | `50.0` (`[20.0, 100.0]`) | `2.28` (`[1.14, 3.80]`) | `151.4` per tank (refillable) | `10.0` | `1` | `1730.0` (`[1200, 2000]`) |
| `WFM_SPECIALIST_8` | `SPECIALIST_SUPPRESSION_TEAM` | `8` (`[7, 10]`) | `1.25` (`[0.90, 1.35]`) | `42.0` (`[35, 45]`) | `None` | `None` | `0.30` (`[0.12, 0.50]`) | `90.0` (`[54, 144]`) | `20.0` (`[15, 30]`) | `1` | `346.0` (direct) / indirect firing |
| `DOZER_TYPE_2` | `SPECIALIST_SUPPRESSION_TEAM` | `2` | `1.20` off-road (`[0.80, 1.80]`) | `20.0` (`[15, 25]`) | `None` | `None` | `1.50` (`[0.25, 3.50]`, timber–grass) | `270.0` (`[180, 360]`, fuel/shift) | `15.0` (`[10, 25]`) | `0` / `1` | `1730.0` (`[1200, 2000]`) |

---

## 5. Design Recommendations for Workstreams C–F

### Workstream C (Optimization, Dispatch & Rolling Horizon)
1. **Plan Multi-Step & Coalition Commitments:** Because realistic ground crews require `2–4` timesteps (`20–40 min`) to contain a `100 m` edge (`0.42–0.87 units/min` vs `18.0 units`), `ResourceAssignmentConfig` and `RollingHorizonConfig` must preserve multi-unit coalition rescue (`allow_multi_unit_same_target=True`) and avoid cancelling moving/suppressing units prematurely if burnout is >`1` step away.
2. **Enforce Intensity & Attack-Mode Gatekeeping:** Do not dispatch `GROUND_CREW` (`max_fireline_intensity_kw_per_m = 346.0`) onto head-fire cells above `346 kW/m`; steer handcrews to **flank suppression** or **indirect/chokepoint defense** while prioritizing `FIRE_ENGINE` (`<= 1,730 kW/m`) on higher-intensity flanks/WUI edges.
3. **Proactive Refill Scheduling:** For `Type 6` (`568 L`, ~`1` cell/tank) and `Type 3` (`1,893 L`, ~`2` cells/tank) engines, integrate refill travel + dwell (`3–7 min`) into rolling-horizon lookahead so engines do not stall empty mid-containment when `WaterAccessPoint` or `WATER_TENDER` support is needed.

### Workstream D -> E (Simulation Physics, Traversability & Logistics Runtime)
1. **Activate Terrain-Dependent Foot Speed (`TraversabilityPolicy`):** Enable `enable_terrain_cost_multipliers = True` for ground crews with an exponential Tobler/Campbell slope impedance multiplier ($\exp(3.5 \lvert \tan\theta + 0.05\rvert) / \exp(0.175)$) and `WorldCover` vegetation impedance (`1.0` open/road -> `1.5–1.8` dense forest), replacing the flat unscaled `3.2–4.0 m/s` legacy speeds.
2. **Decouple Road-Bound Apparatus from Off-Road Foot Crews:** Use `LogisticsNetworkConfig.road_layer_name` (or explicit `require_road_access`) so heavy/medium `FIRE_ENGINE` and `WATER_TENDER` chassis travel at road speeds (`5.5–16.7 m/s`) only along road/built-up cells, while engaging adjacent burning cells up to `effective_range_cells = 1–4` via progressive hose lays.
3. **Couple `SuppressionConfig` Fuel Scaling & Fireline Intensity Surface Fraction:** Calibrate `fuel_effort_scale_units_per_kg_m2 > 0` (e.g., `4.0–8.0 units / (kg/m²)`, sensitivity range `[0.0, 12.0]`) so heavy timber requires more line work than light grass, and ensure intensity gating uses flaming-front surface fuel consumption ($w_a$) rather than raw total stand fuel load (`spotting.py:473`), preventing false lockout of all handcrews at `4 m/min` ROS.
4. **Integrate Work/Rest (`2:1`) Fatigue into `LogisticsRuntimeManager`:** Map active suppression/travel minutes onto `PersonnelSpec.fatigue_fraction` and trigger `RecoveryKind.CREW_RECOVERY` when continuous active hours violate the NWCG 2:1 work/rest schedule, rather than relying solely on a static post-cell `cooldown_minutes`.

### Workstream F (Verification, Sensitivity Sweeps & Transparency)
1. **Mandatory Sensitivity Brackets:** Any benchmark claiming improved containment using typed resources must run paired common-random-numbers (`step_indexed_crn=True`) sweeps across:
   - Handcrew empirical derating `[0.20, 0.50, 0.85]` (Holmes & Calkin 2013),
   - Engine water efficiency `litres_per_suppression_unit` `[20.0, 50.0, 100.0] L/unit`, and
   - Terrain impedance `[off, Campbell/Tobler]`.
2. **Strict Provenance & Zero-Calibration Integrity:** Surface `calibration_status = "UNCALIBRATED"` and `OPERATIONAL_CERTIFICATION = False` in `ProvenanceView -> Scientific Scope & Limitations` for all typed-resource presets; never label NWCG/NFPA/Broyles-inspired inputs as field-validated for Ooty/Nilgiris.

---

## 6. Authoritative Source Registry

1. **NWCG PMS 200 — *NWCG Standards for Wildland Fire Resource Typing*:** Type 1–7 Engines, Support & Tactical Water Tenders, Hand Crews, Dozers, Helitack, Wildland Fire Modules. [https://www.nwcg.gov/publications/pms200](https://www.nwcg.gov/publications/pms200)
2. **NWCG PMS 461 — *Incident Response Pocket Guide (IRPG)* & *Interagency Standards for Fire and Fire Aviation Operations (Red Book)*:** 2:1 work/rest ratio, 16-hour shift guideline, 24-hour exception cap, human-factor risk management. [https://www.nwcg.gov/publications/461](https://www.nwcg.gov/publications/461)
3. **NWCG PMS 410-1 / PMS 210 — *Fireline Handbook* / *Wildland Fire Incident Management Field Guide*:** Sustained 20-person Type 1 & Type 2 handcrew line production rates in chains/hour across Fire Behavior Fuel Models 1–13. (USDA Forest Service / NWCG).
4. **Broyles, G. (2011).** *Fireline Production Rates*. USDA Forest Service, San Dimas Technology & Development Center, Report **1151-1805-SDTDC**.
5. **Hirsch, K. G., & Martell, D. L. (1996).** A review of initial attack fire crew productivity and effectiveness. *International Journal of Wildland Fire*, 6(4), 199–215. [https://doi.org/10.1071/WF9960199](https://doi.org/10.1071/WF9960199)
6. **Holmes, T. P., & Calkin, D. E. (2013).** Econometric analysis of fire suppression production functions for large wildland fires. *International Journal of Wildland Fire*, 22(2), 246–255. [https://doi.org/10.1071/WF11098](https://doi.org/10.1071/WF11098)
7. **Katuwal, H., Calkin, D. E., & Hand, M. S. (2016).** Production and efficiency of large wildland fire suppression effort: A stochastic frontier analysis. *Journal of Environmental Management*, 166, 227–236.
8. **NFPA 1906 (*Standard for Wildland Fire Apparatus*) / NFPA 1901 (*Automotive Fire Apparatus*) / consolidated NFPA 1900:** `30°` vs. `26.5°` side-slope static tilt stability, `10%–30%` gradeability, `10–500 GPM` wildland pump ratings, tank baffling, pump-and-roll safety. (National Fire Protection Association).
9. **Tobler, W. (1993).** *Three Presentations on Geographical Analysis and Modeling: Non-Isotropic Geographic Modeling* (NCGIA Technical Report 93-1). Exponential walking velocity function $W = 6\exp(-3.5\lvert s + 0.05\rvert)$ and `0.60` off-path factor.
10. **Campbell, M. J., Dennison, P. E., & Butler, B. W. (2017).** A LiDAR-based analysis of the effects of slope, vegetation density, and ground surface roughness on travel rates for wildland firefighter escape route mapping. *International Journal of Wildland Fire*, 26(10), 884–895. [https://doi.org/10.1071/WF17031](https://doi.org/10.1071/WF17031)
11. **Campbell, M. J., Page, W. G., Dennison, P. E., & Butler, B. W. (2019).** Escape Route Index: A spatially-explicit measure of wildland firefighter egress capacity. *Fire*, 2(3), 40. [https://doi.org/10.3390/fire2030040](https://doi.org/10.3390/fire2030040)
12. **Byram, G. M. (1959) & Andrews, P. L. / Rothermel, R. C. (1982).** Fireline intensity ($I = Hwr$) and Fire Characteristics ("Hauling") Chart operational suppression thresholds (`346 kW/m` hand crews, `1,730 kW/m` engines/dozers, `3,460 kW/m` extreme/crowning).

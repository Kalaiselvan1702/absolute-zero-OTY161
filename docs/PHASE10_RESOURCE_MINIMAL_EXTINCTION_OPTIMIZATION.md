# Phase 10 — Resource-Minimal Extinction Optimisation & Gate A Verification

**Workstream:** Phase 10 Workstream G (`src/fireline/optimization/resource_minimal_extinction.py`)  
**Calibration Status:** `UNCALIBRATED` *(all unit costs, water consumption rates, mobilisation delays, and speed curves carry explicit `UNCALIBRATED` provenance)*  

---

## 1. Objective Hierarchy & Scientific Honesty

`resource_minimal_extinction.py` evaluates candidate finite fleet configurations strictly from configured scenario/depot stock (`DynamicFleetManager`, `LogisticsNetworkConfig`) using `run_hcmapc_horizon`. It **never** spawns free units, **never** auto-deploys all reserves blindly, and **never** claims global optimality without an exhaustive proof.

### 1.1 Lexicographic & Pareto Objective (`ResourceMinimalObjectiveKey`)
1. **Primary Gate — Verified Extinction within Horizon:** `extinction_verified == True` (`burning_cells_final == 0`, `pending_ignitions_remaining == 0`, `terminal_status == IncidentTerminalStatus.EXTINGUISHED`), followed by `burning_cells_final` if infeasible.
2. **Operational Resource Costs (Minimized Lexicographically & via Pareto Frontier):**
   - `total_estimated_cost` (composite of `personnel_hours`, `apparatus_hours`, and `mobilisation_cost`),
   - `personnel_hours`,
   - `apparatus_hours`,
   - `water_consumed_litres`,
   - `mobilisation_cost`,
   - `travel_distance_m`,
   - `overdeployment_waste_units` (capacity applied to cells that still burned out).
3. **Containment & Speed Tie-Breakers:** `affected_area_ha`, `extinction_time_minutes`.

`pareto_dominates(a, b)` computes the non-dominated Pareto frontier across all evaluated fleet packages.

---

## 2. Minimum Feasible Fleet Selection (`evaluate_minimum_feasible_fleet`)

`evaluate_minimum_feasible_fleet` constructs (via `build_progressive_fleet_packages`) or accepts user-defined `FleetPackageSpec` alternatives ordered from small -> candidate -> larger configured pools:
- Small subset of initial units (`0` reserves)
- Full initial fleet (`0` reserves)
- Progressive reserve tiers (`2`, `4`, ..., up to full finite depot inventory)

Each package restricts `dataset.logistics` depots strictly to `pkg.reserve_ids` and evaluates identical initial conditions, weather, and `checkpoint_step` with `step_indexed_crn=True`.
- **Feasible case:** Returns the **minimum-cost feasible configuration among evaluated alternatives** (`optimality_scope = "MINIMUM_COST_FEASIBLE_AMONG_EVALUATED_ALTERNATIVES_NOT_GLOBAL_OPTIMALITY_PROOF"`).
- **Infeasible case:** Returns `feasible=False` and an explicit `FleetInfeasibilityReport` naming `best_terminal_status`, `best_verified_status`, `best_burning_cells_final`, `best_affected_area_ha`, `missing_capabilities`, and `ReserveShortfallReport` (e.g., on `real_ooty_public_v1` with zero configured depots or an isolated fire behind water).

---

## 3. Online Progressive Mobiliser (`OnlineProgressiveMobiliser`)

`OnlineProgressiveMobiliser` begins exclusively with the minimal configured initial active fleet (`initial_units`) and progressively triggers reserve mobilisations via `LogisticsAndRecoveryAgent` only when active unclaimed tasks or adjusted predicted perimeter growth (`+30 min` causal forecast minus inbound/on-scene pipeline relief) exceed active capacity.

---

## 4. Gate A Benchmark: `WOODLAND_BASELINE` (`cp=12`, `H=72`, `seed=20261219`)

All runs below start from the identical `WOODLAND_BASELINE` (`synthetic_dev_v0_1`, `S01_SINGLE_IGNITION`, `checkpoint_step=12`, `horizon_steps=72`, `seed=20261219`) checkpoint.

### 4.1 Baseline vs HC-MAPC & Resource-Minimal Extinction Comparison

| Strategy / Fleet Package | Resource Setup | `terminal_status` (`verified_status`) | Extinction Step / Time | Final Burn/Burned/Sup | Final Affected (`ha`) | `overdeploy_waste` | `water_used` / `refilled` (`L`) | `total_est_cost` (`mobs`) |
|---|---|---|---|---|---|---:|---:|---:|
| `no_new_dispatch` (idle baseline) | 4 legacy CSV (`U01..U04`) | `HORIZON_REACHED` | `N/A` | `25 / 437 / 0` | `462.0` | `0.0` | `N/A` | `N/A` |
| `rolling_horizon` (default) | 4 legacy CSV (`U01..U04`) | `HORIZON_REACHED` | `N/A` | `29 / 389 / 8` | `426.0` | `0.0` | `N/A` | `N/A` |
| `adaptive_multi_agent` (default) | 4 legacy CSV (`U01..U04`) | `HORIZON_REACHED` | `N/A` | `37 / 373 / 8` | `418.0` | `0.0` | `N/A` | `N/A` |
| `pkg_small_initial_only` | `1` initial (`SYN_INIT_GC_01`), `0` reserves | `HORIZON_REACHED` | `N/A` | `25 / 437 / 0` | `462.0` | `0.0` | `0.0 / 0.0` | `0.0` (`0`) |
| `pkg_initial_only` | `3` initial (`2 GC + 1 E3`), `0` reserves | `HORIZON_REACHED` | `N/A` | `24 / 403 / 14` | `441.0` | `0.0` | `12,606 / 11,031` | `1,760.0` (`0`) |
| **`pkg_1_candidate_reserves_2`** (**MFF Selected**) | `3` initial + `2` reserves | **`EXTINGUISHED` (`VERIFIED_EXTINCTION`)** | **Step 31 (`310m`)** | **`0 / 43 / 18`** | **`61.0`** | **`0.0`** | `12,558 / 9,409` | **`2,020.0`** (`2`) |
| **`OnlineProgressiveMobiliser`** | `3` initial + `7/9` progressive reserves (`2` held back) | **`EXTINGUISHED` (`VERIFIED_EXTINCTION`)** | **Step 23 (`230m`)** | **`0 / 23 / 15`** | **`38.0`** | **`0.0`** | `12,477 / —` | **`5,143.3`** (`7`) |
| **`run_hcmapc_horizon` (full synthetic pool)** | `3` initial + `9` configured reserves | **`EXTINGUISHED` (`VERIFIED_EXTINCTION`)** | **Step 24 (`240m`)** | **`0 / 24 / 16`** | **`40.0`** | **`0.0`** | `13,220 / 6,348` | **`9,470.0`** (`9` reserves) |

### 4.2 Trade-Offs & Remaining Scientific Limitations

1. **Cost vs. Area / Extinction Time Pareto Trade-Off:** `pkg_1_candidate_reserves_2` achieves `VERIFIED_EXTINCTION` at minimal operational cost (`$2,020`, `9.33` personnel-hours, `2.33` apparatus-hours, `61.0 ha` affected, `310 min`), whereas `OnlineProgressiveMobiliser` (`$5,143.33`, `7/9` reserves) cuts affected area to **`38.0 ha`** (`230 min`) while holding back `2` slow ground crews (`SYN_RES_GC_02`, `SYN_RES_GC_03`).
2. **Uncalibrated Literature Costs & Rates:** Hourly personnel/apparatus costs, mobilisation fees, and `litres_per_suppression_unit = 50.0` are `UNCALIBRATED` synthetic/literature values (`build_synthetic_reserve_catalogue`), not operational Nilgiris/Ooty agency billing or field suppression logs.
3. **Evaluated Scope Only:** `evaluate_minimum_feasible_fleet` guarantees minimum cost **among evaluated discrete fleet packages**, not mathematical global optimality across arbitrary continuous staffing/staging placements.
4. **No Aerial Suppression:** Ground and road-only apparatus remain strictly bound by `landcover_code == 80` water barriers and slope limits (`max_traversable_slope_deg`).

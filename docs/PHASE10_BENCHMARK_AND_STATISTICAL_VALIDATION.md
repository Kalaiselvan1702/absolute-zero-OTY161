# FIRELINE Phase 10 Dynamic Multi-Agent Extinction — Benchmark & Statistical Validation Report

- **Generated UTC:** `2026-12-24T18:48:25.117337+00:00` | **Python:** `3.13.12`
- **Total Evaluated Runs:** **180** across **13** scenarios × **6** policy arms | **Total Wall Runtime:** **433.60 s**
- **Calibration & Provenance Status:** `UNCALIBRATED` (`protected_region_vuln_exposure: UNAVAILABLE`). All scenarios using synthetic staging depots, water sources, or literature-grounded apparatus presets are explicitly tagged **`SYNTHETIC / UNCALIBRATED`**. Real Ooty (`real_ooty_public_v1`) uses measured Copernicus DEM / ESA WorldCover 2021 masks with explicit uncalibrated dry-season fuel/weather and **zero fabricated depots**.

> **Scientific Honesty & Inference Discipline:**
> 1. Paired stochastic comparisons (`STOCHASTIC_HIGH_WIND_CRN`, `n=15`: `5 DEV + 10 HELD_OUT`) use `StochasticNeighborBaselineSpread` with `step_indexed_crn=True`. Because this spread model is isotropic, **it cannot prove directional wind adaptation**; directional wind adaptation is evaluated separately on `WIND_REVERSAL_180DEG` and `HIGH_WIND_SPREAD_H72` using `PhysicsInformedSpreadModel`.
> 2. Deterministic physics blocks (`PhysicsInformedSpreadModel`) exhibit zero seed-to-seed variance across identical checkpoints (`std=0.0`); Cohen's `d_z` is honestly reported as `ZERO_DELTA_VARIANCE_DETERMINISTIC` and Wilcoxon tests at `n < 6` are flagged `UNDERPOWERED_N_LT_6`.
> 3. Fleet-size optimization (`evaluate_minimum_feasible_fleet`) reports the **minimum-cost feasible configuration among evaluated discrete alternatives** (`MINIMUM_COST_FEASIBLE_AMONG_EVALUATED_ALTERNATIVES_NOT_GLOBAL_OPTIMALITY_PROOF`), never claiming global optimality.

---

## 1. Gate A & Multi-Scenario Comparison Table (6 Policy Arms)

| Scenario (`tag`, `n`) | Arm | Ext Rate | Cont Rate | Aff Area (ha) | Burned (ha) | Rem Burn (ha) | Ext Time (m) | Total Cost | Water Cons/Repl (L) | Wall ms (Med) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 287.00 | 234.00 | 53.00 | — | 0.0 | 0/0 | 59.8 |
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 287.00 | 232.00 | 53.00 | — | 1090.7 | 1895/0 | 132.2 |
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 287.00 | 231.00 | 53.00 | — | 849.0 | 1565/0 | 853.0 |
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 287.00 | 231.00 | 53.00 | — | 849.0 | 1565/0 | 701.5 |
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 287.00 | 234.00 | 53.00 | — | 0.0 | 0/0 | 438.6 |
| `DELAYED_DETECTION_CAUSAL` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 284.00 | 227.00 | 51.00 | — | 6611.7 | 3033/568 | 645.5 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 242.00 | 197.00 | 45.00 | — | 0.0 | 0/0 | 61.1 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 242.00 | 195.00 | 45.00 | — | 141.4 | 720/0 | 76.8 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 240.00 | 189.00 | 45.00 | — | 329.3 | 2160/2000 | 554.4 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 240.00 | 189.00 | 45.00 | — | 431.8 | 2160/2000 | 441.0 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 241.00 | 194.00 | 44.00 | — | 239.3 | 1080/1000 | 370.4 |
| `DEPOT_AND_REPLENISHMENT` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 219.00 | 165.00 | 33.00 | — | 2158.3 | 13748/4968 | 544.6 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 339.00 | 303.00 | 36.00 | — | 0.0 | 0/0 | 83.8 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 339.00 | 301.00 | 36.00 | — | 1588.8 | 1895/0 | 138.3 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 339.00 | 300.00 | 36.00 | — | 826.7 | 1565/0 | 962.0 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 338.00 | 299.00 | 36.00 | — | 831.5 | 1565/0 | 772.4 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 339.00 | 302.00 | 35.00 | — | 125.2 | 1565/0 | 540.9 |
| `DYNAMIC_RESERVE_MOBILISATION` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 316.00 | 258.00 | 29.00 | — | 13736.7 | 20052/14214 | 1086.6 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 312.00 | 246.00 | 66.00 | — | 0.0 | 0/0 | 60.6 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 312.00 | 233.00 | 66.00 | — | 3860.3 | 10035/0 | 186.8 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 308.00 | 226.00 | 67.00 | — | 4618.4 | 8765/0 | 1140.6 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 308.00 | 226.00 | 67.00 | — | 4618.4 | 8765/0 | 981.9 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 312.00 | 246.00 | 66.00 | — | 0.0 | 0/0 | 536.4 |
| `HETEROGENEOUS_FLEET` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 305.00 | 223.00 | 67.00 | — | 2441.7 | 9665/0 | 628.6 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `A_NoIntervention` | 0.00 | 0.00 | 751.00 | 722.00 | 29.00 | — | 0.0 | UNTRACKED | 274.4 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 750.00 | 715.00 | 29.00 | — | 136.1 | UNTRACKED | 499.9 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `C_Fixed_RH` | 0.00 | 0.00 | 751.00 | 714.00 | 29.00 | — | 127.3 | UNTRACKED | 4218.5 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `D_WindTriggered_RH` | 0.00 | 0.00 | 751.00 | 714.00 | 29.00 | — | 132.1 | UNTRACKED | 3647.5 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 748.00 | 709.00 | 31.00 | — | 130.5 | UNTRACKED | 3202.7 |
| `HIGH_WIND_SPREAD_H72` (`SYNTHETIC_LEGACY_FLEET / UNCALIBRATED`, n=1) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 751.00 | 715.00 | 29.00 | — | 97.5 | UNTRACKED | 4807.2 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 439.00 | 402.00 | 37.00 | — | 0.0 | 0/0 | 71.1 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 434.00 | 376.00 | 40.00 | — | 1307.1 | 7200/0 | 231.2 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 437.00 | 379.00 | 38.00 | — | 1523.6 | 7200/0 | 841.2 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 437.00 | 379.00 | 38.00 | — | 1523.6 | 7200/0 | 751.4 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 439.00 | 382.00 | 37.00 | — | 1480.3 | 7200/0 | 834.1 |
| `MULTI_FRONT_FIRE` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 434.00 | 377.00 | 38.00 | — | 320.0 | 6850/0 | 579.2 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `A_NoIntervention` | 0.00 | 0.00 | 558.00 | 550.00 | 8.00 | — | 0.0 | 0/0 | 274.2 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 556.00 | 546.00 | 8.00 | — | 9509.9 | 1895/0 | 734.5 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `C_Fixed_RH` | 0.00 | 0.00 | 550.00 | 540.00 | 8.00 | — | 195.9 | 1565/0 | 7166.0 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `D_WindTriggered_RH` | 0.00 | 0.00 | 550.00 | 540.00 | 8.00 | — | 195.9 | 1565/0 | 6877.9 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 557.00 | 547.00 | 8.00 | — | 260.4 | 1565/0 | 3030.2 |
| `RESOURCE_CONTAINMENT_H72` (`SYNTHETIC / UNCALIBRATED`, n=1) | `F_Phase10_HCMAPC` | 1.00 | 1.00 | 79.00 | 51.00 | 0.00 | 320.0 | 9278.3 | 23694/6402 | 7181.0 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `A_NoIntervention` | 0.00 | 0.00 | 407.50 | 303.50 | 104.00 | — | 0.0 | 0/0 | 37.1 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `B_NearestFeasible_Static` | 0.20 | 0.20 | 271.10 | 182.40 | 71.90 | 50.0 | 1012.0 | 6048/0 | 113.2 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `C_Fixed_RH` | 0.20 | 0.20 | 255.10 | 164.80 | 73.50 | 50.0 | 1097.5 | 6048/0 | 752.2 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `D_WindTriggered_RH` | 0.20 | 0.20 | 270.50 | 174.50 | 79.20 | 50.0 | 1150.4 | 6048/0 | 514.9 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 335.60 | 214.90 | 101.20 | — | 1351.9 | 7020/0 | 627.2 |
| `STOCHASTIC_HIGH_WIND_CRN` (`SYNTHETIC / UNCALIBRATED`, n=10) | `F_Phase10_HCMAPC` | 0.20 | 0.20 | 268.80 | 180.40 | 72.50 | 65.0 | 176.0 | 5871/0 | 612.0 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `A_NoIntervention` | 0.00 | 0.00 | 431.00 | 405.00 | 26.00 | — | 0.0 | UNTRACKED | 218.2 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 423.00 | 385.00 | 26.00 | — | 282.1 | UNTRACKED | 667.4 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `C_Fixed_RH` | 1.00 | 1.00 | 236.00 | 219.00 | 0.00 | 640.0 | 305.0 | UNTRACKED | 1843.7 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `D_WindTriggered_RH` | 1.00 | 1.00 | 241.00 | 228.00 | 0.00 | 540.0 | 179.6 | UNTRACKED | 3216.4 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `E_Phase7_Adaptive` | 1.00 | 1.00 | 263.00 | 250.00 | 0.00 | 620.0 | 184.6 | UNTRACKED | 3591.9 |
| `TERRAIN_BOUNDARIES_H72` (`REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL`, n=1) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 403.00 | 358.00 | 26.00 | — | 140.8 | UNTRACKED | 8452.2 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 172.00 | 140.00 | 32.00 | — | 0.0 | 0/0 | 61.9 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 172.00 | 137.00 | 32.00 | — | 1843.7 | 1895/0 | 105.2 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 172.00 | 134.00 | 33.00 | — | 2287.6 | 1565/0 | 736.3 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 172.00 | 134.00 | 33.00 | — | 2504.2 | 1565/0 | 653.9 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 172.00 | 138.00 | 32.00 | — | 163.8 | 1565/0 | 555.5 |
| `WATER_BARRIER_CORRIDORS` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 172.00 | 135.00 | 32.00 | — | 2166.7 | 1565/0 | 434.6 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 441.00 | 399.00 | 42.00 | — | 0.0 | 0/0 | 132.0 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 441.00 | 397.00 | 42.00 | — | 1710.1 | 2465/0 | 284.8 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 435.00 | 392.00 | 40.00 | — | 772.6 | 1565/0 | 2116.6 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 441.00 | 396.00 | 42.00 | — | 774.6 | 1565/0 | 1829.3 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 441.00 | 397.00 | 42.00 | — | 135.0 | 1565/0 | 805.4 |
| `WIND_REVERSAL_180DEG` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 0.00 | 0.00 | 433.00 | 388.00 | 42.00 | — | 58.3 | 2419/0 | 1908.8 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `A_NoIntervention` | 0.00 | 0.00 | 934.00 | 856.00 | 78.00 | — | 0.0 | 0/0 | 484.2 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 932.00 | 852.00 | 78.00 | — | 13420.6 | 1895/0 | 1066.7 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `C_Fixed_RH` | 0.00 | 0.00 | 934.00 | 854.00 | 78.00 | — | 198.8 | 1565/0 | 9331.4 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `D_WindTriggered_RH` | 0.00 | 0.00 | 934.00 | 853.00 | 79.00 | — | 198.8 | 1565/0 | 8729.2 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 688.00 | 649.00 | 37.00 | — | 193.6 | 1565/0 | 5356.7 |
| `WOODLAND_BASELINE_EXTENDED_H108` (`SYNTHETIC / UNCALIBRATED`, n=1) | `F_Phase10_HCMAPC` | 1.00 | 1.00 | 40.00 | 24.00 | 0.00 | 240.0 | 9470.0 | 13220/6348 | 2687.6 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `A_NoIntervention` | 0.00 | 0.00 | 462.00 | 437.00 | 25.00 | — | 0.0 | 0/0 | 282.5 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `B_NearestFeasible_Static` | 0.00 | 0.00 | 460.00 | 433.00 | 25.00 | — | 8705.3 | 1895/0 | 547.9 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `C_Fixed_RH` | 0.00 | 0.00 | 462.00 | 435.00 | 25.00 | — | 198.8 | 1565/0 | 5644.1 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `D_WindTriggered_RH` | 0.00 | 0.00 | 460.00 | 433.00 | 25.00 | — | 199.8 | 1565/0 | 4843.7 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `E_Phase7_Adaptive` | 0.00 | 0.00 | 462.00 | 435.00 | 25.00 | — | 185.7 | 1565/0 | 2481.1 |
| `WOODLAND_BASELINE_H72_GATE_A` (`SYNTHETIC / UNCALIBRATED`, n=2) | `F_Phase10_HCMAPC` | 1.00 | 1.00 | 40.00 | 24.00 | 0.00 | 240.0 | 9470.0 | 13220/6348 | 2698.3 |

---

## 2. Paired Statistical Summaries (`F_Phase10_HCMAPC` vs Baselines, Dev vs Held-Out & Stochastic CRN)

| Stratum / Block | Pair (`F vs Baseline`) | Metric | n | W/T/L | ΔMean (95% Boot CI) | 95% t-CI | ΔMed (IQR) | Wilcoxon p (Note) | Cohen's d_z | Rank-Biserial r |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 10 | 10/0/0 | -138.70 [-207.41, -67.09] | [-225.46, -51.94] | -128.00 (201.50) | 0.001953 (EXACT_OR_ASYMPTOTIC_VALID) | -1.144 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 10 | 2/8/0 | +0.20 [0.00, 0.50] | [-0.10, 0.50] | +0.00 (0.00) | 0.500000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.474 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 10 | 0/2/8 | +176.00 [104.00, 256.00] | [79.48, 272.52] | +200.00 (160.00) | 0.007812 (EXACT_OR_ASYMPTOTIC_VALID) | 1.304 | -1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 10 | 4/2/4 | -2.30 [-39.00, 33.20] | [-44.15, 39.55] | +0.00 (3.00) | 0.921875 (EXACT_OR_ASYMPTOTIC_VALID) | -0.039 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 10 | 0/10/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 10 | 10/0/0 | -836.01 [-1012.85, -629.48] | [-1071.30, -600.72] | -955.93 (206.28) | 0.001953 (EXACT_OR_ASYMPTOTIC_VALID) | -2.542 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 10 | 3/1/6 | +13.70 [-31.10, 71.81] | [-49.53, 76.93] | +4.50 (18.50) | 0.570312 (EXACT_OR_ASYMPTOTIC_VALID) | 0.155 | -0.333 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 10 | 0/10/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 10 | 10/0/0 | -921.53 [-1118.37, -677.22] | [-1186.61, -656.44] | -1063.42 (197.99) | 0.001953 (EXACT_OR_ASYMPTOTIC_VALID) | -2.487 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 10 | 2/1/7 | -1.70 [-24.20, 15.70] | [-27.03, 23.63] | +5.50 (17.25) | 0.496094 (EXACT_OR_ASYMPTOTIC_VALID) | -0.048 | -0.556 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 10 | 0/10/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 10 | 10/0/0 | -974.39 [-1168.86, -698.72] | [-1253.40, -695.39] | -1120.39 (103.83) | 0.001953 (EXACT_OR_ASYMPTOTIC_VALID) | -2.498 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 10 | 7/0/3 | -66.80 [-134.10, 6.30] | [-152.57, 18.97] | -56.50 (164.50) | 0.111328 (EXACT_OR_ASYMPTOTIC_VALID) | -0.557 | +0.400 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 10 | 2/8/0 | +0.20 [0.00, 0.50] | [-0.10, 0.50] | +0.00 (0.00) | 0.500000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.474 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_ALL` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 10 | 10/0/0 | -1175.92 [-1276.77, -1061.99] | [-1303.60, -1048.23] | -1224.21 (233.72) | 0.001953 (EXACT_OR_ASYMPTOTIC_VALID) | -6.588 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 4 | 4/0/0 | -97.25 [-215.25, -8.00] | [-277.47, 82.97] | -69.50 (148.75) | 0.125000 (UNDERPOWERED_N_LT_6) | -0.859 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 4 | 0/4/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 4 | 0/0/4 | +220.00 [120.00, 300.00] | [59.82, 380.18] | +240.00 (60.00) | 0.125000 (UNDERPOWERED_N_LT_6) | 2.186 | -1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 4 | 2/1/1 | -32.00 [-96.75, 1.25] | [-134.92, 70.92] | -0.50 (33.50) | 0.750000 (UNDERPOWERED_N_LT_6) | -0.495 | +0.333 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 4 | 0/4/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 4 | 4/0/0 | -978.16 [-1083.09, -895.45] | [-1152.74, -803.58] | -955.93 (86.39) | 0.125000 (UNDERPOWERED_N_LT_6) | -8.915 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 4 | 1/0/3 | +8.75 [-0.50, 15.50] | [-5.39, 22.89] | +10.50 (10.25) | 0.250000 (UNDERPOWERED_N_LT_6) | 0.985 | -0.500 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 4 | 0/4/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 4 | 4/0/0 | -1077.12 [-1162.08, -1005.86] | [-1223.14, -931.10] | -1063.42 (78.98) | 0.125000 (UNDERPOWERED_N_LT_6) | -11.738 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 4 | 0/0/4 | +11.00 [5.50, 16.50] | [0.21, 21.79] | +10.50 (9.00) | 0.125000 (UNDERPOWERED_N_LT_6) | 1.622 | -1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 4 | 0/4/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 4 | 4/0/0 | -1124.02 [-1171.21, -1080.44] | [-1204.07, -1043.96] | -1120.39 (34.45) | 0.125000 (UNDERPOWERED_N_LT_6) | -22.341 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 4 | 3/0/1 | -51.00 [-113.50, 6.00] | [-169.71, 67.71] | -37.00 (87.00) | 0.375000 (UNDERPOWERED_N_LT_6) | -0.684 | +0.500 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 4 | 0/4/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_DEV` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 4 | 4/0/0 | -1155.99 [-1244.44, -1069.28] | [-1331.81, -980.17] | -1135.12 (138.78) | 0.125000 (UNDERPOWERED_N_LT_6) | -10.462 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 6 | 6/0/0 | -166.33 [-260.67, -74.00] | [-301.09, -31.57] | -150.00 (172.75) | 0.031250 (EXACT_OR_ASYMPTOTIC_VALID) | -1.295 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 6 | 2/4/0 | +0.33 [0.00, 0.67] | [-0.21, 0.88] | +0.00 (0.75) | 0.500000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.645 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 6 | 0/2/4 | +146.67 [40.00, 266.67] | [-16.27, 309.61] | +120.00 (200.00) | 0.125000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.945 | -1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 6 | 2/1/3 | +17.50 [-11.00, 57.51] | [-34.69, 69.69] | +1.00 (15.50) | 0.625000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.352 | -0.200 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 6 | 0/6/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 6 | 6/0/0 | -741.24 [-1014.14, -460.38] | [-1161.75, -320.72] | -894.18 (641.37) | 0.031250 (EXACT_OR_ASYMPTOTIC_VALID) | -1.850 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 6 | 2/1/3 | +17.00 [-56.00, 111.67] | [-107.10, 141.10] | +1.00 (80.75) | 1.000000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.144 | -0.200 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 6 | 0/6/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 6 | 6/0/0 | -817.80 [-1135.78, -504.57] | [-1298.53, -337.07] | -1012.70 (718.90) | 0.031250 (EXACT_OR_ASYMPTOTIC_VALID) | -1.785 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 6 | 2/1/3 | -10.17 [-49.01, 17.67] | [-57.26, 36.92] | +1.00 (38.75) | 1.000000 (EXACT_OR_ASYMPTOTIC_VALID) | -0.227 | -0.200 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 6 | 0/6/0 | +0.00 [0.00, 0.00] | [0.00, 0.00] | +0.00 (0.00) | 1.000000 (ALL_ZERO_DIFFERENCES) | 0.000 | +0.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 6 | 6/0/0 | -874.65 [-1209.47, -539.82] | [-1391.38, -357.92] | -1132.51 (737.72) | 0.031250 (EXACT_OR_ASYMPTOTIC_VALID) | -1.776 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 6 | 4/0/2 | -77.33 [-175.36, 32.04] | [-233.72, 79.05] | -99.50 (199.25) | 0.218750 (EXACT_OR_ASYMPTOTIC_VALID) | -0.519 | +0.333 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 6 | 2/4/0 | +0.33 [0.00, 0.67] | [-0.21, 0.88] | +0.00 (0.75) | 0.500000 (EXACT_OR_ASYMPTOTIC_VALID) | 0.645 | +1.000 |
| `STOCHASTIC_HIGH_WIND_CRN_HELD_OUT` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 6 | 6/0/0 | -1189.20 [-1343.37, -1014.15] | [-1422.67, -955.73] | -1275.48 (279.47) | 0.031250 (EXACT_OR_ASYMPTOTIC_VALID) | -5.345 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 14 | 12/2/0 | -126.71 [-260.43, -23.35] | [-272.61, 19.18] | -9.00 (97.25) | 0.002209 (EXACT_OR_ASYMPTOTIC_VALID) | -0.501 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 14 | 2/12/0 | +0.14 [0.00, 0.36] | [-0.07, 0.35] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.393 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 14 | 0/0/14 | +3386.49 [1282.69, 5852.70] | [770.46, 6002.51] | +1239.16 (5329.17) | 0.000973 (EXACT_OR_ASYMPTOTIC_VALID) | 0.747 | -1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 14 | 9/3/2 | -107.36 [-254.55, -6.71] | [-253.12, 38.41] | -5.00 (23.00) | 0.011198 (EXACT_OR_ASYMPTOTIC_VALID) | -0.425 | +0.636 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 14 | 2/12/0 | +0.14 [0.00, 0.36] | [-0.07, 0.35] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.393 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 14 | 9/0/5 | +629.59 [-1049.46, 2951.06] | [-1648.90, 2908.08] | -906.08 (1748.71) | 0.583008 (EXACT_OR_ASYMPTOTIC_VALID) | 0.160 | +0.286 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 14 | 9/2/3 | -95.43 [-252.72, 0.72] | [-243.19, 52.33] | -3.00 (16.50) | 0.156337 (EXACT_OR_ASYMPTOTIC_VALID) | -0.373 | +0.500 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 14 | 2/12/0 | +0.14 [0.00, 0.36] | [-0.07, 0.35] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.393 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 14 | 9/0/5 | +2177.87 [-56.78, 4837.53] | [-687.22, 5042.97] | -417.57 (5850.76) | 0.683165 (EXACT_OR_ASYMPTOTIC_VALID) | 0.439 | +0.286 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 14 | 8/2/4 | -95.00 [-251.43, 1.14] | [-242.72, 52.72] | -3.00 (20.75) | 0.238593 (EXACT_OR_ASYMPTOTIC_VALID) | -0.371 | +0.333 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 14 | 2/12/0 | +0.14 [0.00, 0.36] | [-0.07, 0.35] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.393 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 14 | 9/0/5 | +2140.78 [-130.35, 4698.21] | [-734.29, 5015.85] | -526.89 (5875.29) | 0.714844 (EXACT_OR_ASYMPTOTIC_VALID) | 0.430 | +0.286 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 14 | 11/1/2 | -95.64 [-204.14, -12.92] | [-208.67, 17.39] | -7.50 (52.50) | 0.009672 (EXACT_OR_ASYMPTOTIC_VALID) | -0.489 | +0.692 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 14 | 2/12/0 | +0.14 [0.00, 0.36] | [-0.07, 0.35] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.393 | +1.000 |
| `POOLED_DEV_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 14 | 7/0/7 | +2803.82 [581.87, 5362.09] | [-22.80, 5630.44] | +942.99 (6645.33) | 0.135254 (EXACT_OR_ASYMPTOTIC_VALID) | 0.573 | +0.000 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 16 | 15/1/0 | -124.75 [-210.26, -52.06] | [-212.74, -36.76] | -25.50 (194.25) | 0.000652 (EXACT_OR_ASYMPTOTIC_VALID) | -0.755 | +1.000 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 16 | 4/12/0 | +0.25 [0.06, 0.50] | [0.01, 0.49] | +0.00 (0.25) | 0.045500 (EXACT_OR_ASYMPTOTIC_VALID) | 0.559 | +1.000 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 16 | 0/2/14 | +2953.91 [1031.82, 5076.23] | [634.23, 5273.58] | +360.00 (3358.55) | 0.000982 (EXACT_OR_ASYMPTOTIC_VALID) | 0.679 | -1.000 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 16 | 10/3/3 | -54.75 [-141.88, 8.94] | [-138.64, 29.14] | -5.00 (23.00) | 0.063949 (EXACT_OR_ASYMPTOTIC_VALID) | -0.348 | +0.538 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 16 | 2/14/0 | +0.12 [0.00, 0.31] | [-0.06, 0.31] | +0.00 (0.00) | 0.157299 (EXACT_OR_ASYMPTOTIC_VALID) | 0.366 | +1.000 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 16 | 11/0/5 | +743.48 [-597.35, 2618.14] | [-1122.06, 2609.02] | -243.48 (1433.55) | 0.534857 (EXACT_OR_ASYMPTOTIC_VALID) | 0.212 | +0.375 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 16 | 10/2/4 | -42.44 [-142.69, 33.02] | [-136.93, 52.05] | -3.00 (36.50) | 0.208725 (EXACT_OR_ASYMPTOTIC_VALID) | -0.239 | +0.429 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 16 | 2/13/1 | +0.06 [-0.12, 0.31] | [-0.17, 0.30] | +0.00 (0.00) | 0.563703 (EXACT_OR_ASYMPTOTIC_VALID) | 0.141 | +0.333 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 16 | 11/0/5 | +1848.05 [-186.27, 4307.70] | [-646.84, 4342.93] | -243.48 (3928.61) | 0.958754 (EXACT_OR_ASYMPTOTIC_VALID) | 0.395 | +0.375 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 16 | 10/2/4 | -53.12 [-136.96, 13.38] | [-139.16, 32.91] | -3.00 (24.00) | 0.176687 (EXACT_OR_ASYMPTOTIC_VALID) | -0.329 | +0.429 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 16 | 2/13/1 | +0.06 [-0.12, 0.25] | [-0.17, 0.30] | +0.00 (0.00) | 0.563703 (EXACT_OR_ASYMPTOTIC_VALID) | 0.141 | +0.333 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 16 | 11/0/5 | +1814.14 [-182.17, 4186.94] | [-689.45, 4317.72] | -290.51 (3903.52) | 0.958754 (EXACT_OR_ASYMPTOTIC_VALID) | 0.386 | +0.375 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 16 | 12/1/3 | -80.75 [-168.44, -3.86] | [-175.06, 13.56] | -15.00 (163.00) | 0.053474 (EXACT_OR_ASYMPTOTIC_VALID) | -0.456 | +0.600 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 16 | 4/11/1 | +0.19 [-0.06, 0.44] | [-0.10, 0.48] | +0.00 (0.25) | 0.179712 (EXACT_OR_ASYMPTOTIC_VALID) | 0.345 | +0.600 |
| `POOLED_HELD_OUT_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 16 | 9/0/7 | +2279.57 [192.86, 4802.36] | [-246.55, 4805.69] | -60.19 (4669.68) | 0.252228 (EXACT_OR_ASYMPTOTIC_VALID) | 0.481 | +0.125 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `affected_area_ha` | 30 | 27/3/0 | -125.67 [-201.54, -62.50] | [-202.85, -48.48] | -23.00 (156.75) | 0.000006 (EXACT_OR_ASYMPTOTIC_VALID) | -0.608 | +1.000 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `verified_extinction_rate` | 30 | 6/24/0 | +0.20 [0.07, 0.37] | [0.05, 0.35] | +0.00 (0.00) | 0.014306 (EXACT_OR_ASYMPTOTIC_VALID) | 0.492 | +1.000 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__A_NoIntervention` | `total_estimated_cost` | 30 | 0/2/28 | +3155.78 [1641.06, 4761.90] | [1525.89, 4785.67] | +360.00 (5423.55) | 0.000004 (EXACT_OR_ASYMPTOTIC_VALID) | 0.723 | -1.000 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `affected_area_ha` | 30 | 19/6/5 | -79.30 [-164.15, -15.23] | [-155.92, -2.68] | -5.00 (23.00) | 0.002010 (EXACT_OR_ASYMPTOTIC_VALID) | -0.387 | +0.583 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `verified_extinction_rate` | 30 | 4/26/0 | +0.13 [0.03, 0.27] | [0.00, 0.26] | +0.00 (0.00) | 0.045500 (EXACT_OR_ASYMPTOTIC_VALID) | 0.386 | +1.000 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__B_NearestFeasible_Static` | `total_estimated_cost` | 30 | 20/0/10 | +690.33 [-493.21, 2104.62] | [-672.68, 2053.34] | -521.80 (1678.28) | 0.416423 (EXACT_OR_ASYMPTOTIC_VALID) | 0.189 | +0.333 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `affected_area_ha` | 30 | 19/4/7 | -67.17 [-149.54, -1.49] | [-147.55, 13.22] | -3.00 (22.50) | 0.051427 (EXACT_OR_ASYMPTOTIC_VALID) | -0.312 | +0.462 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `verified_extinction_rate` | 30 | 4/25/1 | +0.10 [-0.03, 0.23] | [-0.05, 0.25] | +0.00 (0.00) | 0.179712 (EXACT_OR_ASYMPTOTIC_VALID) | 0.248 | +0.600 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__C_Fixed_RH` | `total_estimated_cost` | 30 | 20/0/10 | +2001.96 [402.19, 3780.85] | [234.49, 3769.44] | -243.48 (5880.90) | 0.703474 (EXACT_OR_ASYMPTOTIC_VALID) | 0.423 | +0.333 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `affected_area_ha` | 30 | 18/4/8 | -72.67 [-154.02, -6.17] | [-150.35, 5.01] | -3.00 (23.25) | 0.065146 (EXACT_OR_ASYMPTOTIC_VALID) | -0.349 | +0.385 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `verified_extinction_rate` | 30 | 4/25/1 | +0.10 [-0.03, 0.23] | [-0.05, 0.25] | +0.00 (0.00) | 0.179712 (EXACT_OR_ASYMPTOTIC_VALID) | 0.248 | +0.600 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__D_WindTriggered_RH` | `total_estimated_cost` | 30 | 20/0/10 | +1966.57 [345.84, 3768.21] | [192.97, 3740.17] | -337.55 (5901.44) | 0.703496 (EXACT_OR_ASYMPTOTIC_VALID) | 0.414 | +0.333 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `affected_area_ha` | 30 | 23/2/5 | -87.70 [-157.08, -29.76] | [-155.98, -19.42] | -8.00 (125.50) | 0.002183 (EXACT_OR_ASYMPTOTIC_VALID) | -0.480 | +0.643 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `verified_extinction_rate` | 30 | 6/23/1 | +0.17 [0.00, 0.33] | [-0.01, 0.34] | +0.00 (0.00) | 0.058782 (EXACT_OR_ASYMPTOTIC_VALID) | 0.361 | +0.714 |
| `POOLED_ALL_SCENARIOS` | `F_Phase10_HCMAPC__vs__E_Phase7_Adaptive` | `total_estimated_cost` | 30 | 16/0/14 | +2524.22 [957.72, 4234.80] | [755.41, 4293.03] | -38.38 (6710.14) | 0.047115 (EXACT_OR_ASYMPTOTIC_VALID) | 0.533 | +0.067 |

---

## 3. Fleet-Size & Minimal Package Experiments (§15.3, No 4/8-Unit Ceiling)

| Group | Package ID | Init/Res/Total | Mob | Selected | Pareto | Ext Verified | Status | Aff (ha) | Ext Time (m) | Total Cost | Personnel/Apparatus (h) | Water Cons (L) |
|---|---|---:|---:|:---:|:---:|:---:|---|---:|---:|---:|---:|---:|
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_01_1_unit` | 1/0/1 | 0 | no | no | NO | `HORIZON_REACHED` | 462.0 | — | 0.0 | 0.00/0.00 | 0 |
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_02_3_init_only` | 3/0/3 | 0 | no | no | NO | `HORIZON_REACHED` | 441.0 | — | 1760.0 | 14.67/3.67 | 12606 |
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_03_init3_plus_2res` | 3/2/5 | 2 | no | no | NO | `HORIZON_REACHED` | 448.0 | — | 9160.0 | 114.67/3.67 | 12455 |
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_04_init3_plus_4res` | 3/4/7 | 4 | YES | YES | YES | `EXTINGUISHED` | 66.0 | 310.0 | 8586.7 | 99.33/1.50 | 7711 |
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_05_init3_plus_6res` | 3/6/9 | 6 | no | YES | YES | `EXTINGUISHED` | 60.0 | 320.0 | 10345.0 | 99.00/5.50 | 11630 |
| `WOODLAND_GATE_A_1_TO_12_UNITS` | `wb_pkg_06_init3_plus_9res` | 3/9/12 | 9 | no | YES | YES | `EXTINGUISHED` | 40.0 | 240.0 | 9470.0 | 72.67/3.17 | 13220 |
| `WOODLAND_16_UNIT_NO_CAP_POOL` | `wb_pkg_07_init4_plus_12res` | 4/12/16 | 7 | YES | YES | YES | `EXTINGUISHED` | 30.0 | 190.0 | 4438.3 | 9.67/3.00 | 9643 |
| `HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS` | `het_02_engines_only_3` | 3/0/3 | 0 | no | YES | NO | `HORIZON_REACHED` | 367.0 | — | 0.0 | 0.00/0.00 | 3932 |
| `HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS` | `het_01_crews_only_4` | 4/0/4 | 0 | no | YES | NO | `HORIZON_REACHED` | 370.0 | — | 4766.7 | 73.33/0.00 | 0 |
| `HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS` | `het_03_mixed_5` | 5/0/5 | 0 | no | YES | NO | `HORIZON_REACHED` | 365.0 | — | 2716.7 | 40.67/0.33 | 9665 |
| `HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS` | `het_04_specialist_6` | 6/0/6 | 0 | no | YES | NO | `HORIZON_REACHED` | 357.0 | — | 2766.7 | 42.00/0.17 | 9335 |
| `HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS` | `het_05_large_11` | 11/0/11 | 0 | no | YES | NO | `HORIZON_REACHED` | 336.0 | — | 2458.3 | 35.00/0.83 | 19096 |
| `MOBILISATION_TIMING_DELAY_SWEEP` | `timing_delay_5m_cap4` | 3/4/7 | 4 | YES | YES | YES | `EXTINGUISHED` | 47.0 | 300.0 | 5600.0 | 50.00/2.50 | 10990 |
| `MOBILISATION_TIMING_DELAY_SWEEP` | `timing_delay_15m_cap4` | 3/4/7 | 4 | YES | YES | YES | `EXTINGUISHED` | 47.0 | 300.0 | 6033.3 | 56.67/2.50 | 10990 |
| `INITIAL_STAGING_GEOMETRY_SWEEP` | `staging_proximate_east_3` | 3/0/3 | 0 | no | YES | NO | `HORIZON_REACHED` | 460.0 | — | 491.7 | 7.00/0.17 | 2465 |
| `INITIAL_STAGING_GEOMETRY_SWEEP` | `staging_water_split_west_east_3` | 3/0/3 | 0 | no | YES | NO | `HORIZON_REACHED` | 462.0 | — | 80.0 | 0.67/0.17 | 1571 |
| `REAL_OOTY_FINITE_INFEASIBILITY` | `ooty_1_tiny_crew_zero_depots` | 1/0/1 | 0 | no | YES | NO | `HORIZON_REACHED` | 57.0 | — | 0.0 | 0.00/0.00 | 0 |

---

## 4. Causal Audits, Water-Barrier Isolation & Progressive Mobilisation Verification

- **Delayed Detection (`detection_delay_steps=6`):** `{"detection_delay_steps": 6, "ignition_step": 0, "detection_step": 6, "step5_is_detected": false, "step5_causal_visible_burning": 0, "step5_reserve_request_status": "REJECTED_PRE_DETECTION", "step6_is_detected": true, "step6_causal_visible_burning": 22, "causal_isolation_verified": true}`
- **Water-Barrier Crossing Exclusion (`col=11`):** `{"water_barrier_col": 11, "west_units_travel_m": 0.0, "west_units_stayed_west": true, "west_corridor_fire_spread_cells": 0, "east_fire_extinguished": false, "crossing_exclusion_verified": true}`
- **OnlineProgressiveMobiliser Audit:** `{"initial_units_count": 2, "total_configured_reserves": 7, "reserves_mobilised_ids": ["SYN_RES_E3_02", "SYN_RES_E3_01", "SYN_RES_E6_02", "SYN_RES_WT_01", "SYN_RES_E6_01", "SYN_RES_GC_01", "SYN_RES_GC_02"], "reserves_held_back_ids": [], "extinction_verified": false, "affected_area_ha": 316.0, "total_estimated_cost": 13736.67}`

---

## 5. Computational Performance (`cProfile`, `tracemalloc`, Fleet Scaling U=2..16)

| Workload | Wall Time (ms) | `tracemalloc` Current / Peak (KiB) | `prediction` ms | `coordination` ms | `replanning` ms | `pathfinding` ms | `sim_engine` ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WOODLAND_BASELINE_H72_F_HCMAPC` | 5730.1 | 241.8 / 13785.0 | 107.1 | 142.4 | 0.0 | 3369.2 | 40.0 |
| `WOODLAND_BASELINE_H72_D_WindTriggered_RH` | 3547.4 | 1282.3 / 83848.6 | 1.6 | 7.3 | 43.5 | 814.5 | 302.8 |
| `MULTI_FRONT_H20_F_HCMAPC` | 914.4 | 259.1 / 2559.7 | 34.9 | 117.5 | 0.0 | 284.9 | 83.5 |

### Fleet-Size Scaling (`32×32`, `H=20`, `F_Phase10_HCMAPC`, U=2..16)

| Fleet Size (Units) | Wall Median (ms) | Min / Max (ms) | `tracemalloc` Peak (KiB) | Steps Executed | Extinction Verified |
|---:|---:|---:|---:|---:|:---:|
| 2 | 386.9 | 384.6 / 389.1 | 2657.1 | 18 | NO |
| 4 | 664.9 | 651.4 / 678.5 | 3241.4 | 18 | NO |
| 8 | 1241.8 | 1241.5 / 1242.1 | 5939.0 | 18 | NO |
| 12 | 1991.6 | 1966.1 / 2017.1 | 6486.8 | 18 | NO |
| 16 | 2583.2 | 2546.4 / 2619.9 | 10503.7 | 18 | NO |

---

## 6. Honest Failures, Excluded Runs & Scientific Limitations

- **Failed/Excluded Probe (`HIGH_WIND_SPREAD_SYNTHETIC_BUNDLE_PROBE`, `F_Phase10_HCMAPC`, seed=20261219):** `ValueError: Forced dispatch engagement cell (21, 31) for unit 'SYN_RES_GC_01' conflicts with cell occupied/reserved by unit 'SYN_RES_GC_03'.` — Excluded from paired HIGH_WIND_SPREAD_H72 matrix; baseline HIGH_WIND_SPREAD_H72 runs cleanly on configured dataset units (U01..U04).
- **Failed/Excluded Probe (`FLEET_EXP_MOBILISATION_TIMING_DELAY_SWEEP`, `F_Phase10_HCMAPC`, seed=20261219):** `ValueError: Forced dispatch engagement cell (29, 23) for unit 'SYN_RES_GC_01' conflicts with cell occupied/reserved by unit 'SYN_RES_GC_02'.` — Excluded package group MOBILISATION_TIMING_DELAY_SWEEP due to runtime exception.
- **`TERRAIN_BOUNDARIES_H72` (`real_ooty_public_v1`):** `F_Phase10_HCMAPC` terminates at `HORIZON_REACHED` (`403.0 ha` affected) whereas `D_WindTriggered_RH` and `E_Phase7_Adaptive` extinguish (`291.0` / `263.0 ha`). Under `phase10_terrain_physics=True`, ground/engine slope & intensity safety constraints + fatigue tracking restrict direct attack on steep Ooty DEM cells when zero synthetic depots or aerial assets are fabricated (`REAL_OOTY_PUBLIC` strict non-fabrication policy).
- **`HIGH_WIND_SPREAD_H72` (legacy `U01..U04`):** Because 54.3% of legacy capacity (`U01`, `U03`) is water-isolated West and `HIGH_WIND_SPREAD + synthetic_bundle` hits an engagement-cell occupancy conflict (`SYN_RES_GC_01` vs `SYN_RES_GC_03` at `(21, 31)`), legacy units cannot contain the wind-driven fire within `H=72` (`HORIZON_REACHED`).
- **Uncalibrated Parameters:** Spread rates, fuel/moisture curves, `litres_per_suppression_unit = 50.0`, personnel/apparatus hourly rates, and depot mobilisation delays are **SYNTHETIC / UNCALIBRATED** and must not be represented as operational field predictions for Ooty/Nilgiris.

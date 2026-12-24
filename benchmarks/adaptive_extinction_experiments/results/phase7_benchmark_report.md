# FIRELINE Phase 7 Adaptive Multi-Agent Extinction — Benchmark & Profiling Report

- Generated UTC: `2026-12-24T05:25:27.764814+00:00` | Python `3.13.12`
- **Scientific Honesty Notice:** All metrics reflect uncalibrated software simulation models (`reduced_order_physics_mtt` or isotropic `stochastic_8_neighbor_baseline`) with synthetic or estimated fuel/weather inputs. Stochastic CRN blocks are explicitly separated from directional physics wind-shift tests.

## Summary by Scenario & Strategy

### CONSTRAINED_COOPERATIVE_FLEET

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 125.0 (±0.0) | 125.0 (0.0) | 77.0 | 0.0 | 48.0 | 0.0 | 0.0 | 54.6 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 125.0 (±0.0) | 125.0 (0.0) | 77.0 | 0.0 | 48.0 | 42.0 | 700.0 | 116.7 | 0/5 |
| `C_RiskAware_Static` | 5 | 125.0 (±0.0) | 125.0 (0.0) | 77.0 | 0.0 | 48.0 | 0.0 | 0.0 | 197.9 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 2.0 (±0.0) | 2.0 (0.0) | 0.0 | 2.0 | 0.0 | 0.0 | 941.4 | 27.5 | 5/5 |
| `E_Adaptive_MultiAgent` | 5 | 2.0 (±0.0) | 2.0 (0.0) | 0.0 | 2.0 | 0.0 | 0.0 | 941.4 | 29.0 | 5/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=0, ties=5, losses=0, mean Δaffected=0.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-123.0

### HETEROGENEOUS_CAPABILITIES

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 290.0 (±0.0) | 290.0 (0.0) | 232.0 | 0.0 | 58.0 | 0.0 | 0.0 | 109.6 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 289.0 (±0.0) | 289.0 (0.0) | 223.0 | 9.0 | 57.0 | 73.95 | 2407.1 | 491.8 | 0/5 |
| `C_RiskAware_Static` | 5 | 288.0 (±0.0) | 288.0 (0.0) | 217.0 | 18.0 | 53.0 | 0.0 | 5521.3 | 496.7 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 288.0 (±0.0) | 288.0 (0.0) | 216.0 | 17.0 | 55.0 | 0.0 | 6769.8 | 862.7 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 286.0 (±0.0) | 286.0 (0.0) | 218.0 | 14.0 | 54.0 | 0.0 | 3531.4 | 874.9 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-2.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-2.0

### HIGH_WIND_SPREAD

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 722.0 | 0.0 | 29.0 | 0.0 | 0.0 | 1195.5 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 750.0 (±0.0) | 750.0 (0.0) | 715.0 | 6.0 | 29.0 | 52.0 | 8298.3 | 3266.8 | 0/5 |
| `C_RiskAware_Static` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 714.0 | 8.0 | 29.0 | 0.0 | 9246.8 | 3989.6 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 709.0 (±0.0) | 709.0 (0.0) | 676.0 | 8.0 | 25.0 | 0.0 | 8564.0 | 6877.5 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 746.0 (±0.0) | 746.0 (0.0) | 711.0 | 8.0 | 27.0 | 0.0 | 11417.0 | 6518.3 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=0, ties=0, losses=5, mean Δaffected=37.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-5.0

### HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 20 | 960.6 (±69.52) | 965.0 (86.25) | 824.0 | 0.0 | 136.6 | 0.0 | 0.0 | 307.9 | 0/20 |
| `B_NearestFeasible_Static` | 20 | 960.6 (±69.52) | 965.0 (86.25) | 820.65 | 3.4 | 136.55 | 52.1 | 7403.4 | 1174.0 | 0/20 |
| `C_RiskAware_Static` | 20 | 957.3 (±67.89) | 965.0 (81.5) | 813.25 | 7.9 | 136.15 | 0.0 | 12305.4 | 1169.5 | 0/20 |
| `D_Strategic_Tactical_RH` | 20 | 957.1 (±68.42) | 964.5 (81.5) | 813.65 | 7.85 | 135.6 | 0.0 | 13508.1 | 2359.5 | 0/20 |
| `E_Adaptive_MultiAgent` | 20 | 958.5 (±69.24) | 964.5 (87.5) | 815.1 | 7.2 | 136.2 | 0.0 | 17034.3 | 2981.4 | 0/20 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=20`): wins=5, ties=3, losses=12, mean Δaffected=1.4
- Paired `E_vs_C_RiskAware_Static` (`n=20`): wins=4, ties=6, losses=10, mean Δaffected=1.2

### MULTI_FRONT_CONCURRENT

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 455.0 (±0.0) | 455.0 (0.0) | 416.0 | 0.0 | 39.0 | 0.0 | 0.0 | 182.1 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 454.0 (±0.0) | 454.0 (0.0) | 397.0 | 17.0 | 40.0 | 16.55 | 2889.9 | 925.6 | 0/5 |
| `C_RiskAware_Static` | 5 | 449.0 (±0.0) | 449.0 (0.0) | 396.0 | 17.0 | 36.0 | 0.0 | 10111.3 | 881.2 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 452.0 (±0.0) | 452.0 (0.0) | 401.0 | 17.0 | 34.0 | 0.0 | 8694.1 | 1711.1 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 446.0 (±0.0) | 446.0 (0.0) | 394.0 | 20.0 | 32.0 | 0.0 | 11101.2 | 1426.5 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-6.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-3.0

### PHYSICS_180DEG_WIND_REVERSAL

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 441.0 (±0.0) | 441.0 (0.0) | 399.0 | 0.0 | 42.0 | 0.0 | 0.0 | 240.4 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 437.0 (±0.0) | 437.0 (0.0) | 389.0 | 8.0 | 40.0 | 54.25 | 2882.8 | 699.0 | 0/5 |
| `C_RiskAware_Static` | 5 | 432.0 (±0.0) | 432.0 (0.0) | 381.0 | 10.0 | 41.0 | 0.0 | 8194.1 | 777.0 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 435.0 (±0.0) | 435.0 (0.0) | 382.0 | 10.0 | 43.0 | 0.0 | 8259.8 | 1429.4 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 440.0 (±0.0) | 440.0 (0.0) | 388.0 | 10.0 | 42.0 | 0.0 | 9977.0 | 1605.3 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=0, ties=0, losses=5, mean Δaffected=5.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=0, ties=0, losses=5, mean Δaffected=8.0

### RESOURCE_CONTAINMENT

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 550.0 | 0.0 | 8.0 | 0.0 | 0.0 | 1025.3 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 545.0 | 5.0 | 8.0 | 70.0 | 10322.5 | 2862.7 | 0/5 |
| `C_RiskAware_Static` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 0.0 | 6711.3 | 3582.0 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 556.0 (±0.0) | 556.0 (0.0) | 540.0 | 8.0 | 8.0 | 0.0 | 6694.1 | 6521.7 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 0.0 | 11564.0 | 5699.3 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=0, ties=0, losses=5, mean Δaffected=1.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=0, ties=5, losses=0, mean Δaffected=0.0

### SYNTHETIC_LOGISTICS_DEPOT_REFILL

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 176.0 | 0.0 | 44.0 | 0.0 | 0.0 | 97.9 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 219.0 (±0.0) | 219.0 (0.0) | 171.0 | 3.0 | 45.0 | 0.0 | 300.0 | 277.9 | 0/5 |
| `C_RiskAware_Static` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 173.0 | 3.0 | 44.0 | 0.0 | 741.4 | 285.3 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 168.0 | 8.0 | 44.0 | 0.0 | 3148.5 | 544.7 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 219.0 (±0.0) | 219.0 (0.0) | 171.0 | 4.0 | 44.0 | 0.0 | 1665.7 | 537.7 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-1.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-1.0

### TERRAIN_BOUNDARIES

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 431.0 (±0.0) | 431.0 (0.0) | 405.0 | 0.0 | 26.0 | 0.0 | 0.0 | 827.2 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 423.0 (±0.0) | 423.0 (0.0) | 385.0 | 12.0 | 26.0 | 139.0 | 18511.3 | 2395.1 | 0/5 |
| `C_RiskAware_Static` | 5 | 241.0 (±0.0) | 241.0 (0.0) | 228.0 | 13.0 | 0.0 | 0.0 | 11732.6 | 1907.5 | 5/5 |
| `D_Strategic_Tactical_RH` | 5 | 291.0 (±0.0) | 291.0 (0.0) | 277.0 | 14.0 | 0.0 | 0.0 | 12015.4 | 5561.8 | 5/5 |
| `E_Adaptive_MultiAgent` | 5 | 261.0 (±0.0) | 261.0 (0.0) | 247.0 | 14.0 | 0.0 | 0.0 | 12888.2 | 4421.6 | 5/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-30.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=0, ties=0, losses=5, mean Δaffected=20.0

### WOODLAND_BASELINE

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 462.0 (±0.0) | 462.0 (0.0) | 437.0 | 0.0 | 25.0 | 0.0 | 0.0 | 790.5 | 0/5 |
| `B_NearestFeasible_Static` | 5 | 453.0 (±0.0) | 453.0 (0.0) | 422.0 | 6.0 | 25.0 | 52.0 | 8488.2 | 1838.7 | 0/5 |
| `C_RiskAware_Static` | 5 | 434.0 (±0.0) | 434.0 (0.0) | 402.0 | 8.0 | 24.0 | 0.0 | 9536.8 | 2177.5 | 0/5 |
| `D_Strategic_Tactical_RH` | 5 | 443.0 (±0.0) | 443.0 (0.0) | 413.0 | 8.0 | 22.0 | 0.0 | 11178.2 | 4383.5 | 0/5 |
| `E_Adaptive_MultiAgent` | 5 | 418.0 (±0.0) | 418.0 (0.0) | 373.0 | 8.0 | 37.0 | 0.0 | 10329.6 | 4124.8 | 0/5 |

- Paired `E_vs_D_Strategic_Tactical_RH` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-25.0
- Paired `E_vs_C_RiskAware_Static` (`n=5`): wins=5, ties=0, losses=0, mean Δaffected=-16.0

## CPU (`cProfile`) & Memory (`tracemalloc`) Profiling

| Workload | Wall ms | Current KiB | Peak KiB | Top Cumulative Function |
|---|---:|---:|---:|---|
| `TERRAIN_BOUNDARIES_H36_StrategicRH_cold` | 69334.5 | 651.6 | 8549.4 | `run_phase7_benchmarks.py:819:<lambda>` |
| `TERRAIN_BOUNDARIES_H36_AdaptiveMultiAgent_cold` | 77521.3 | 1003.5 | 7237.8 | `run_phase7_benchmarks.py:832:<lambda>` |
| `TERRAIN_BOUNDARIES_H36_AdaptiveMultiAgent_warm` | 77471.1 | 1101.7 | 7336.3 | `run_phase7_benchmarks.py:844:<lambda>` |
| `FLEET_SCALING_N12_H16_AdaptiveMultiAgent` | 38705.5 | 2797.2 | 9596.6 | `run_phase7_benchmarks.py:871:<lambda>` |

## Remaining Scientific Limitations
1. Uncalibrated physical fire behavior, suppression effort thresholds, and logistics delays; results do not certify field operations.
2. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` uses isotropic `StochasticNeighborBaselineSpread` (`step_indexed_crn=True`), which is NOT evidence of directional wind adaptation.
3. `HIGH_WIND_SPREAD` finite `WeatherSeries` is capped at 72 steps (`12 h`).
4. `protected_region_vuln_exposure` is reported as `UNAVAILABLE` unless an explicit asset catalogue is loaded.

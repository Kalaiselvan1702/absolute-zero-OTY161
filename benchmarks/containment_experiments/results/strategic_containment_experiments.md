# FIRELINE Strategic Containment Intelligence — 5-Strategy Experiment Report

- Generated UTC: `2026-12-23T00:13:01.413639+00:00` | Python `3.13.12`

## HIGH_WIND_SPREAD (cp=12, H=72, seed=20261219)

| Strategy | Status | Burn | Burned | Supp | Aff | NewIgn | EffCap | Wasted | Eff% | Travel(m) | Replans | WSRep | Rollouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | `HORIZON_REACHED` | 29 | 722 | 0 | 751 | 720 | 0.0 | 0.0 | — | 0 | 0 | 0 | 0 |
| `B_NearestFeasible_Static` | `HORIZON_REACHED` | 29 | 715 | 6 | 750 | 719 | 108.0 | 52.0 | 67.5% | 8298 | 0 | 0 | 0 |
| `C_RiskAware_Static` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 720 | 144.0 | 0.0 | 100.0% | 9247 | 0 | 0 | 0 |
| `D_Tactical_RH` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 720 | 144.0 | 16.0 | 90.0% | 8740 | 10 | 1 | 22 |
| `E_Strategic_Tactical_RH` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 720 | 144.0 | 0.0 | 100.0% | 9312 | 10 | 1 | 30 |

## RESOURCE_CONTAINMENT (cp=12, H=72, seed=20261219)

| Strategy | Status | Burn | Burned | Supp | Aff | NewIgn | EffCap | Wasted | Eff% | Travel(m) | Replans | WSRep | Rollouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | `HORIZON_REACHED` | 8 | 550 | 0 | 558 | 540 | 0.0 | 0.0 | — | 0 | 0 | 0 | 0 |
| `B_NearestFeasible_Static` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 540 | 90.0 | 70.0 | 56.2% | 10322 | 0 | 0 | 0 |
| `C_RiskAware_Static` | `HORIZON_REACHED` | 8 | 541 | 8 | 557 | 539 | 144.0 | 0.0 | 100.0% | 6711 | 0 | 0 | 0 |
| `D_Tactical_RH` | `HORIZON_REACHED` | 8 | 543 | 7 | 558 | 540 | 126.0 | 34.0 | 78.8% | 17545 | 10 | 1 | 25 |
| `E_Strategic_Tactical_RH` | `HORIZON_REACHED` | 8 | 540 | 8 | 556 | 538 | 144.0 | 0.0 | 100.0% | 6694 | 10 | 1 | 22 |

## TERRAIN_BOUNDARIES (cp=18, H=72, seed=20261219)

| Strategy | Status | Burn | Burned | Supp | Aff | NewIgn | EffCap | Wasted | Eff% | Travel(m) | Replans | WSRep | Rollouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | `HORIZON_REACHED` | 74 | 1156 | 0 | 1230 | 1138 | 0.0 | 0.0 | — | 0 | 0 | 0 | 0 |
| `B_NearestFeasible_Static` | `HORIZON_REACHED` | 75 | 1121 | 9 | 1205 | 1113 | 162.0 | 193.0 | 45.6% | 15830 | 0 | 0 | 0 |
| `C_RiskAware_Static` | `HORIZON_REACHED` | 72 | 1132 | 17 | 1221 | 1129 | 306.0 | 0.0 | 100.0% | 13526 | 0 | 0 | 0 |
| `D_Tactical_RH` | `HORIZON_REACHED` | 75 | 1125 | 16 | 1216 | 1124 | 288.0 | 67.0 | 81.1% | 20892 | 9 | 0 | 12 |
| `E_Strategic_Tactical_RH` | `HORIZON_REACHED` | 65 | 1008 | 17 | 1090 | 998 | 306.0 | 0.0 | 100.0% | 17195 | 9 | 0 | 30 |

## PHYSICS_180DEG_WIND_REVERSAL_AT_STEP12 (cp=10, H=32, seed=42)

| Strategy | Status | Burn | Burned | Supp | Aff | NewIgn | EffCap | Wasted | Eff% | Travel(m) | Replans | WSRep | Rollouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | `HORIZON_REACHED` | 42 | 399 | 0 | 441 | 401 | 0.0 | 0.0 | — | 0 | 0 | 0 | 0 |
| `B_NearestFeasible_Static` | `HORIZON_REACHED` | 40 | 389 | 8 | 437 | 397 | 144.0 | 54.2 | 72.6% | 2883 | 0 | 0 | 0 |
| `C_RiskAware_Static` | `HORIZON_REACHED` | 41 | 381 | 10 | 432 | 392 | 180.0 | 0.0 | 100.0% | 8194 | 0 | 0 | 0 |
| `D_Tactical_RH_Fixed` | `HORIZON_REACHED` | 43 | 386 | 10 | 439 | 399 | 180.0 | 20.0 | 90.0% | 7104 | 3 | 0 | 8 |
| `E_Strategic_RH_WindTrig` | `HORIZON_REACHED` | 43 | 382 | 10 | 435 | 395 | 180.0 | 0.0 | 100.0% | 8260 | 4 | 1 | 8 |

## HIGH_WIND_SPREAD_STOCHASTIC_CRN_ISOTROPIC_BASELINE (seeds=[101, 102, 103])
> Isotropic stochastic model only; NOT proof of wind-driven spread adaptation.

| Strategy | Mean Aff (±Std) | Mean Burned | Mean Supp | Mean Wasted | Mean Travel(m) |
|---|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 1440.7 (±88.2) | 1285.0 | 0.0 | 0.0 | 0.0 |
| `B_NearestFeasible_Static` | 1441.0 (±88.2) | 1280.0 | 5.33 | 50.25 | 8006.4 |
| `C_RiskAware_Static` | 1441.0 (±88.2) | 1277.3 | 8.0 | 0.0 | 11943.5 |
| `D_Tactical_RH` | 1441.0 (±87.8) | 1277.3 | 8.0 | 0.0 | 11998.7 |
| `E_Strategic_Tactical_RH` | 1429.0 (±89.5) | 1265.0 | 8.0 | 0.0 | 12620.6 |

## Live HTTP `rolling_horizon` Strategic Execution Check
- Session `sim_sess_ade8089672d5` | Exact match vs bundle: **`True`**
- Live diagnostics: `{'effective_capacity_units': 144.0, 'wasted_capacity_on_burned_units': 0.0, 'capacity_on_burning_units': 0.0, 'total_capacity_tracked_units': 144.0, 'capacity_efficiency_pct': 100.0, 'total_travel_distance_m': 8922.5, 'dispatch_events': 8, 'cooldown_events': 8, 'replan_count': 4, 'wind_shift_replans_count': 1, 'optimization_steps_executed': 4, 'fallback_steps_count': 0, 'total_rollout_calls_executed': 18}`

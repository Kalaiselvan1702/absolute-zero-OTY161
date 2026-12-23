# FIRELINE Phase 7.3 Controlled 2x2 Comparison & Live Parity Report

- Generated UTC: `2026-12-22T23:47:30.024617+00:00`
- Python: `3.13.12` | Platform: `Windows-11-10.0.26200-SP0`

## HIGH_WIND_SPREAD (cp=12, H=72, stride=6, lookahead=6, seed=20261219)

| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_NF_Fixed` | `HORIZON_REACHED` | 29 | 716 | 6 | 751 | 17 | 108.0 | 52.0 | 67.5% | 10 | 0 | 7697 | `12,18,24,30,36,42,48,54,60,66` |
| `B_RA_Fixed` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 18 | 144.0 | 16.0 | 90.0% | 10 | 0 | 8740 | `12,18,24,30,36,42,48,54,60,66` |
| `C_NF_WindTrig` | `HORIZON_REACHED` | 29 | 716 | 6 | 751 | 17 | 108.0 | 52.0 | 67.5% | 10 | 1 | 7697 | `12,18,24,30,36,42,48,54,60,66` |
| `D_RA_WindTrig` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 18 | 144.0 | 16.0 | 90.0% | 10 | 1 | 8740 | `12,18,24,30,36,42,48,54,60,66` |
| `REF_HoldIdle_cp` | `HORIZON_REACHED` | 29 | 722 | 0 | 751 | 0 | 0.0 | 0.0 | — | 0 | 0 | 0 | `—` |
| `REF_NearestFeasible_cp` | `HORIZON_REACHED` | 29 | 715 | 6 | 750 | 19 | 108.0 | 52.0 | 67.5% | 0 | 0 | 8298 | `—` |
| `REF_RiskAware_cp` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 15 | 144.0 | 0.0 | 100.0% | 0 | 0 | 9247 | `—` |

## HIGH_WIND_SPREAD (cp=12, H=72, stride=10, lookahead=6, seed=20261219)

| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_NF_Fixed` | `HORIZON_REACHED` | 29 | 713 | 6 | 748 | 18 | 108.0 | 52.0 | 67.5% | 6 | 0 | 8522 | `20,30,40,50,60,70` |
| `B_RA_Fixed` | `HORIZON_REACHED` | 30 | 714 | 7 | 751 | 17 | 126.0 | 25.6 | 83.1% | 6 | 0 | 12144 | `20,30,40,50,60,70` |
| `C_NF_WindTrig` | `HORIZON_REACHED` | 29 | 713 | 6 | 748 | 18 | 108.0 | 52.0 | 67.5% | 7 | 1 | 8522 | `20,24,30,40,50,60,70` |
| `D_RA_WindTrig` | `HORIZON_REACHED` | 30 | 714 | 7 | 751 | 17 | 126.0 | 25.6 | 83.1% | 7 | 1 | 12144 | `20,24,30,40,50,60,70` |
| `REF_HoldIdle_cp` | `HORIZON_REACHED` | 29 | 722 | 0 | 751 | 0 | 0.0 | 0.0 | — | 0 | 0 | 0 | `—` |
| `REF_NearestFeasible_cp` | `HORIZON_REACHED` | 29 | 715 | 6 | 750 | 19 | 108.0 | 52.0 | 67.5% | 0 | 0 | 8298 | `—` |
| `REF_RiskAware_cp` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 15 | 144.0 | 0.0 | 100.0% | 0 | 0 | 9247 | `—` |

## RESOURCE_CONTAINMENT (cp=12, H=72, stride=6, lookahead=6, seed=20261219)

| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_NF_Fixed` | `HORIZON_REACHED` | 8 | 543 | 7 | 558 | 15 | 126.0 | 34.0 | 78.8% | 10 | 0 | 17338 | `12,18,24,30,36,42,48,54,60,66` |
| `B_RA_Fixed` | `HORIZON_REACHED` | 8 | 543 | 7 | 558 | 16 | 126.0 | 34.0 | 78.8% | 10 | 0 | 17545 | `12,18,24,30,36,42,48,54,60,66` |
| `C_NF_WindTrig` | `HORIZON_REACHED` | 8 | 543 | 7 | 558 | 15 | 126.0 | 34.0 | 78.8% | 10 | 1 | 17338 | `12,18,24,30,36,42,48,54,60,66` |
| `D_RA_WindTrig` | `HORIZON_REACHED` | 8 | 543 | 7 | 558 | 16 | 126.0 | 34.0 | 78.8% | 10 | 1 | 17545 | `12,18,24,30,36,42,48,54,60,66` |
| `REF_HoldIdle_cp` | `HORIZON_REACHED` | 8 | 550 | 0 | 558 | 0 | 0.0 | 0.0 | — | 0 | 0 | 0 | `—` |
| `REF_NearestFeasible_cp` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 17 | 90.0 | 70.0 | 56.2% | 0 | 0 | 10322 | `—` |
| `REF_RiskAware_cp` | `HORIZON_REACHED` | 8 | 541 | 8 | 557 | 14 | 144.0 | 0.0 | 100.0% | 0 | 0 | 6711 | `—` |

## RESOURCE_CONTAINMENT (cp=12, H=72, stride=10, lookahead=6, seed=20261219)

| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_NF_Fixed` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 17 | 90.0 | 70.0 | 56.2% | 6 | 0 | 10322 | `20,30,40,50,60,70` |
| `B_RA_Fixed` | `HORIZON_REACHED` | 10 | 539 | 8 | 557 | 17 | 144.0 | 10.2 | 93.4% | 6 | 0 | 11264 | `20,30,40,50,60,70` |
| `C_NF_WindTrig` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 17 | 90.0 | 70.0 | 56.2% | 7 | 1 | 10322 | `20,24,30,40,50,60,70` |
| `D_RA_WindTrig` | `HORIZON_REACHED` | 10 | 539 | 8 | 557 | 17 | 144.0 | 10.2 | 93.4% | 7 | 1 | 11264 | `20,24,30,40,50,60,70` |
| `REF_HoldIdle_cp` | `HORIZON_REACHED` | 8 | 550 | 0 | 558 | 0 | 0.0 | 0.0 | — | 0 | 0 | 0 | `—` |
| `REF_NearestFeasible_cp` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 17 | 90.0 | 70.0 | 56.2% | 0 | 0 | 10322 | `—` |
| `REF_RiskAware_cp` | `HORIZON_REACHED` | 8 | 541 | 8 | 557 | 14 | 144.0 | 0.0 | 100.0% | 0 | 0 | 6711 | `—` |

## TERRAIN_BOUNDARIES (cp=18, H=72, stride=6, lookahead=6, seed=20261219)

| Cell | Status | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) | DecSteps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_NF_Fixed` | `HORIZON_REACHED` | 53 | 975 | 10 | 1038 | 36 | 180.0 | 175.0 | 50.7% | 9 | 0 | 16430 | `18,24,30,36,42,48,54,60,66` |
| `B_RA_Fixed` | `HORIZON_REACHED` | 75 | 1125 | 16 | 1216 | 37 | 288.0 | 67.0 | 81.1% | 9 | 0 | 20892 | `18,24,30,36,42,48,54,60,66` |
| `C_NF_WindTrig` | `HORIZON_REACHED` | 53 | 975 | 10 | 1038 | 36 | 180.0 | 175.0 | 50.7% | 9 | 0 | 16430 | `18,24,30,36,42,48,54,60,66` |
| `D_RA_WindTrig` | `HORIZON_REACHED` | 75 | 1125 | 16 | 1216 | 37 | 288.0 | 67.0 | 81.1% | 9 | 0 | 20892 | `18,24,30,36,42,48,54,60,66` |
| `REF_HoldIdle_cp` | `HORIZON_REACHED` | 74 | 1156 | 0 | 1230 | 0 | 0.0 | 0.0 | — | 0 | 0 | 0 | `—` |
| `REF_NearestFeasible_cp` | `HORIZON_REACHED` | 75 | 1121 | 9 | 1205 | 35 | 162.0 | 193.0 | 45.6% | 0 | 0 | 15830 | `—` |
| `REF_RiskAware_cp` | `HORIZON_REACHED` | 72 | 1132 | 17 | 1221 | 26 | 306.0 | 0.0 | 100.0% | 0 | 0 | 13526 | `—` |

## HIGH_WIND_SPREAD_STOCHASTIC_CRN (CRN=True, cp=8, H=36, stride=10)

| Seed | Cell | Burn | Burned | Supp | Aff | SupAct | EffCap | Wasted | Eff% | Replans | WSRep | Travel(m) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | `A_NF_Fixed` | 141 | 1291 | 7 | 1439 | 16 | 126.0 | 16.3 | 88.5% | 3 | 0 | 7515 |
| 101 | `B_RA_Fixed` | 141 | 1291 | 8 | 1440 | 16 | 144.0 | 4.3 | 97.1% | 3 | 0 | 12502 |
| 101 | `C_NF_WindTrig` | 141 | 1291 | 7 | 1439 | 16 | 126.0 | 16.3 | 88.5% | 4 | 1 | 7515 |
| 101 | `D_RA_WindTrig` | 141 | 1291 | 8 | 1440 | 15 | 144.0 | 0.0 | 100.0% | 4 | 1 | 13851 |
| 102 | `A_NF_Fixed` | 159 | 1171 | 4 | 1334 | 16 | 72.0 | 70.8 | 48.6% | 3 | 0 | 8498 |
| 102 | `B_RA_Fixed` | 159 | 1167 | 8 | 1334 | 15 | 144.0 | 0.0 | 100.0% | 3 | 0 | 12154 |
| 102 | `C_NF_WindTrig` | 160 | 1151 | 5 | 1316 | 17 | 90.0 | 64.6 | 56.2% | 4 | 1 | 8474 |
| 102 | `D_RA_WindTrig` | 159 | 1167 | 8 | 1334 | 14 | 144.0 | 0.0 | 100.0% | 4 | 1 | 12971 |
| 103 | `A_NF_Fixed` | 167 | 1379 | 4 | 1550 | 14 | 72.0 | 76.2 | 48.6% | 3 | 0 | 8040 |
| 103 | `B_RA_Fixed` | 167 | 1375 | 8 | 1550 | 16 | 144.0 | 0.0 | 100.0% | 3 | 0 | 10198 |
| 103 | `C_NF_WindTrig` | 167 | 1379 | 4 | 1550 | 14 | 72.0 | 76.2 | 48.6% | 4 | 1 | 8040 |
| 103 | `D_RA_WindTrig` | 167 | 1374 | 8 | 1549 | 14 | 144.0 | 0.0 | 100.0% | 4 | 1 | 9174 |

## Live `/api/simulations/{id}/execute` Parity Check

- Session: `sim_sess_61de7d21f1f2` | Scenario: `HIGH_WIND_SPREAD` (H=36)
- Exact `live_run` vs `scenario_bundle['rolling_horizon']` match: **`True`**
- Live metrics: `{'burning_cells': 39, 'burned_cells': 305, 'suppressed_cells': 8, 'total_affected_cells': 352, 'burned_area_ha': 305.0, 'suppressed_area_ha': 8.0, 'suppression_capacity_consumed_units': 144.0, 'targets_suppressed_count': 8, 'fuel_consumed_mass_kg_informational': 4472759.2, 'fuel_mass_within_tolerance': True, 'fuel_mass_conservation_error_kg': 0.0}`
- Bundle RH metrics: `{'burning_cells': 39, 'burned_cells': 305, 'suppressed_cells': 8, 'total_affected_cells': 352, 'burned_area_ha': 305.0, 'suppressed_area_ha': 8.0, 'suppression_capacity_consumed_units': 144.0, 'targets_suppressed_count': 8, 'fuel_consumed_mass_kg_informational': 4472759.2, 'fuel_mass_within_tolerance': True, 'fuel_mass_conservation_error_kg': 0.0}`
- Live diagnostics: `{'effective_capacity_units': 144.0, 'wasted_capacity_on_burned_units': 0.0, 'capacity_on_burning_units': 0.0, 'total_capacity_tracked_units': 144.0, 'capacity_efficiency_pct': 100.0, 'total_travel_distance_m': 8439.7, 'dispatch_events': 8, 'cooldown_events': 8, 'replan_count': 4, 'wind_shift_replans_count': 1, 'optimization_steps_executed': 4, 'fallback_steps_count': 0, 'total_rollout_calls_executed': 18}`
- Bundle RH diagnostics: `{'effective_capacity_units': 144.0, 'wasted_capacity_on_burned_units': 0.0, 'capacity_on_burning_units': 0.0, 'total_capacity_tracked_units': 144.0, 'capacity_efficiency_pct': 100.0, 'total_travel_distance_m': 8439.7, 'dispatch_events': 8, 'cooldown_events': 8, 'replan_count': 4, 'wind_shift_replans_count': 1, 'optimization_steps_executed': 4, 'fallback_steps_count': 0, 'total_rollout_calls_executed': 18}`

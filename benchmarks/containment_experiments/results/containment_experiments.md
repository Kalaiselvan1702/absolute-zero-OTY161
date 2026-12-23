# FIRELINE Containment Experiments Report (Stage 5)

- Generated UTC: `2026-12-22T23:10:02.279670+00:00`
- Python: `3.13.12` | Platform: `Windows-11-10.0.26200-SP0`
- Notice: Synthetic/estimated demonstration experiments only — NOT validated real-world Ooty wildfire predictions.

## HIGH_WIND_SPREAD (`synthetic_dev_v0_1`, seed=20261219, cp=12, H=72)

| Strategy | Reason | Burn | Burned | Supp | Affected | Cap Used | Eff Cap | Wasted | Eff% | Util% | Travel (m) | Replans | WS Replans | Rollouts | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HoldIdle_step0` | `HORIZON_REACHED` | 29 | 722 | 0 | 751 | 0.0 | 0.0 | 0.0 | — | 0% | 0 | 0 | 0 | 0 | 1880 |
| `B_NearestFeasible_step0` | `EXTINGUISHED_NO_ACTIVE_FIRE` | 0 | 0 | 1 | 1 | 18.0 | 18.0 | 0.0 | 100.0% | 25% | 3063 | 0 | 0 | 0 | 102 |
| `B2_RiskAware_step0` | `EXTINGUISHED_NO_ACTIVE_FIRE` | 0 | 0 | 1 | 1 | 18.0 | 18.0 | 0.0 | 100.0% | 25% | 3063 | 0 | 0 | 0 | 95 |
| `C_NearestFeasible_cp12` | `HORIZON_REACHED` | 29 | 715 | 6 | 750 | 160.0 | 108.0 | 52.0 | 67.5% | 50% | 8298 | 0 | 0 | 0 | 6670 |
| `D_StaticPhase72_NF_cp12` | `HORIZON_REACHED` | 21 | 666 | 6 | 693 | 160.0 | 108.0 | 52.0 | 67.5% | 50% | 7720 | 1 | 0 | 6 | 10228 |
| `E_RiskAware_cp12` | `HORIZON_REACHED` | 29 | 714 | 8 | 751 | 144.0 | 144.0 | 0.0 | 100.0% | 50% | 12620 | 0 | 0 | 0 | 9526 |
| `F_Phase73_Fixed_NF_cp12` | `HORIZON_REACHED` | 25 | 676 | 7 | 708 | 160.0 | 126.0 | 34.0 | 78.8% | 50% | 9127 | 10 | 0 | 18 | 11504 |
| `G_Phase73_WindAdaptive_RA_cp12` | `HORIZON_REACHED` | 27 | 687 | 8 | 722 | 160.0 | 144.0 | 16.0 | 90.0% | 50% | 15690 | 10 | 1 | 30 | 15869 |

## RESOURCE_CONTAINMENT (`synthetic_dev_v0_1`, seed=20261219, cp=12, H=72)

| Strategy | Reason | Burn | Burned | Supp | Affected | Cap Used | Eff Cap | Wasted | Eff% | Util% | Travel (m) | Replans | WS Replans | Rollouts | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HoldIdle_step0` | `HORIZON_REACHED` | 8 | 550 | 0 | 558 | 0.0 | 0.0 | 0.0 | — | 0% | 0 | 0 | 0 | 0 | 1897 |
| `B_NearestFeasible_step0` | `EXTINGUISHED_NO_ACTIVE_FIRE` | 0 | 0 | 2 | 2 | 36.0 | 36.0 | 0.0 | 100.0% | 50% | 5387 | 0 | 0 | 0 | 228 |
| `B2_RiskAware_step0` | `EXTINGUISHED_NO_ACTIVE_FIRE` | 0 | 0 | 2 | 2 | 36.0 | 36.0 | 0.0 | 100.0% | 50% | 5387 | 0 | 0 | 0 | 223 |
| `C_NearestFeasible_cp12` | `HORIZON_REACHED` | 8 | 545 | 5 | 558 | 160.0 | 90.0 | 70.0 | 56.2% | 50% | 10322 | 0 | 0 | 0 | 6680 |
| `D_StaticPhase72_NF_cp12` | `HORIZON_REACHED` | 8 | 542 | 7 | 557 | 160.0 | 126.0 | 34.0 | 78.8% | 50% | 8814 | 1 | 0 | 6 | 11687 |
| `E_RiskAware_cp12` | `HORIZON_REACHED` | 10 | 539 | 8 | 557 | 144.0 | 144.0 | 0.0 | 100.0% | 50% | 11040 | 0 | 0 | 0 | 8248 |
| `F_Phase73_Fixed_NF_cp12` | `HORIZON_REACHED` | 8 | 542 | 7 | 557 | 160.0 | 126.0 | 34.0 | 78.7% | 50% | 8514 | 10 | 0 | 18 | 13671 |
| `G_Phase73_WindAdaptive_RA_cp12` | `HORIZON_REACHED` | 8 | 541 | 8 | 557 | 160.0 | 144.0 | 16.0 | 90.0% | 50% | 11238 | 10 | 1 | 30 | 16723 |

## TERRAIN_BOUNDARIES (`real_ooty_public_v1`, seed=20261219, cp=18, H=72)

| Strategy | Reason | Burn | Burned | Supp | Affected | Cap Used | Eff Cap | Wasted | Eff% | Util% | Travel (m) | Replans | WS Replans | Rollouts | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HoldIdle_step0` | `HORIZON_REACHED` | 74 | 1156 | 0 | 1230 | 0.0 | 0.0 | 0.0 | — | 0% | 0 | 0 | 0 | 0 | 2253 |
| `B_NearestFeasible_step0` | `HORIZON_REACHED` | 77 | 1126 | 10 | 1213 | 355.0 | 180.0 | 175.0 | 50.7% | 100% | 16760 | 0 | 0 | 0 | 6197 |
| `B2_RiskAware_step0` | `HORIZON_REACHED` | 75 | 1132 | 17 | 1224 | 306.0 | 306.0 | 0.0 | 100.0% | 100% | 16333 | 0 | 0 | 0 | 17517 |
| `C_NearestFeasible_cp18` | `HORIZON_REACHED` | 75 | 1121 | 9 | 1205 | 355.0 | 162.0 | 193.0 | 45.6% | 100% | 15830 | 0 | 0 | 0 | 5290 |
| `D_StaticPhase72_NF_cp18` | `HORIZON_REACHED` | 74 | 1125 | 8 | 1207 | 355.0 | 144.0 | 211.0 | 40.6% | 100% | 15995 | 1 | 0 | 6 | 7163 |
| `E_RiskAware_cp18` | `HORIZON_REACHED` | 76 | 1122 | 17 | 1215 | 306.0 | 306.0 | 0.0 | 100.0% | 100% | 17640 | 0 | 0 | 0 | 13228 |
| `F_Phase73_Fixed_NF_cp18` | `HORIZON_REACHED` | 52 | 955 | 12 | 1019 | 355.0 | 216.0 | 139.0 | 60.8% | 100% | 19292 | 9 | 0 | 30 | 10949 |
| `G_Phase73_WindAdaptive_RA_cp18` | `HORIZON_REACHED` | 58 | 974 | 16 | 1048 | 342.5 | 288.0 | 54.5 | 84.1% | 100% | 38372 | 9 | 0 | 48 | 19881 |

## SYNTHETIC_DUAL_PARTITION_WEST_EAST (`synthetic_dev_v0_1`, seed=20261219, cp=12, H=48)

| Strategy | Reason | Burn | Burned | Supp | Affected | Cap Used | Eff Cap | Wasted | Eff% | Util% | Travel (m) | Replans | WS Replans | Rollouts | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_HoldIdle_step0` | `HORIZON_REACHED` | 170 | 3151 | 0 | 3321 | 0.0 | 0.0 | 0.0 | — | 0% | 0 | 0 | 0 | 0 | 2869 |
| `C_NearestFeasible_cp12` | `HORIZON_REACHED` | 169 | 3143 | 10 | 3322 | 338.7 | 180.0 | 158.7 | 53.1% | 100% | 16264 | 0 | 0 | 0 | 9973 |
| `E_RiskAware_cp12` | `HORIZON_REACHED` | 170 | 3133 | 17 | 3320 | 306.0 | 306.0 | 0.0 | 100.0% | 100% | 32742 | 0 | 0 | 0 | 11163 |

## HIGH_WIND_SPREAD_STOCHASTIC_CRN (`StochasticNeighborBaselineSpread(spread_probability_per_step=0.22)`, CRN=True, cp=8)

| Seed | Policy | Burn | Burned | Supp | Affected | Cap Used | Eff% | Wasted |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | `HoldIdle` | 144 | 2010 | 0 | 2154 | 0.0 | — | 0.0 |
| 101 | `NearestFeasible_cp8` | 144 | 2004 | 7 | 2155 | 156.1 | 80.7% | 30.1 |
| 101 | `RiskAware_cp8` | 144 | 2004 | 8 | 2156 | 144.0 | 100.0% | 0.0 |
| 102 | `HoldIdle` | 112 | 1831 | 0 | 1943 | 0.0 | — | 0.0 |
| 102 | `NearestFeasible_cp8` | 112 | 1827 | 4 | 1943 | 160.0 | 45.0% | 88.0 |
| 102 | `RiskAware_cp8` | 112 | 1823 | 8 | 1943 | 144.0 | 100.0% | 0.0 |
| 103 | `HoldIdle` | 138 | 2070 | 0 | 2208 | 0.0 | — | 0.0 |
| 103 | `NearestFeasible_cp8` | 138 | 2065 | 5 | 2208 | 158.7 | 56.7% | 68.7 |
| 103 | `RiskAware_cp8` | 138 | 2073 | 8 | 2219 | 144.0 | 100.0% | 0.0 |

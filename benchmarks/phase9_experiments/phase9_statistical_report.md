# FIRELINE Phase 9 Statistical Benchmarking & Reproducibility Report

- Generated UTC: `2026-12-24T10:39:35.021687+00:00` | Python `3.13.12`
- Total evaluated rows: **710** across **23** scenario/horizon blocks (Phase 8 reused: **460** rows / 19 blocks; Phase 9 targeted CRN: **250** rows / 4 blocks).
- Total Phase 9 targeted simulation runtime: **0.00 s** | Total script runtime: **10.10 s**.

> **Scientific Honesty & Provenance Notice:** All simulations use uncalibrated spread/suppression models (`PhysicsInformedSpreadModel` or isotropic `StochasticNeighborBaselineSpread` with `step_indexed_crn=True`). Isotropic stochastic CRN blocks are NEVER evidence of directional wind adaptation. `protected_region_vuln_exposure` is `UNAVAILABLE`. Deterministic blocks (`std=0` across seeds) with `n <= 5` cannot achieve two-sided Wilcoxon `p < 0.05` (minimum exact `p = 0.0625` at `n=5`, `0.50` at `n=2`).

## 1. Pooled Paired Comparisons (Key Strata)

| Stratum | Pair (`A vs B`) | n | Wins/Ties/Losses (`A<B` Aff) | ΔAffected Mean (95% Boot CI) | ΔAffected 95% t-CI | Med (IQR) | Wilcoxon p | Cohen's d_z | Rank-Biserial r |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `POOLED_ALL_COMBINED` | `E_Adaptive_MultiAgent__vs__A_NoIntervention` | 142 | 97/36/9 | -35.15 [-50.21, -21.25] | [-49.48, -20.83] | -1.00 (12.25) | 0.000000 | -0.407 | +0.830 |
| `POOLED_ALL_COMBINED` | `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` | 142 | 64/45/33 | -17.08 [-33.54, -2.27] | [-33.42, -0.75] | +0.00 (2.75) | 0.038318 | -0.173 | +0.320 |
| `POOLED_ALL_COMBINED` | `E_Adaptive_MultiAgent__vs__C_Fixed_RH` | 142 | 35/32/75 | +8.24 [2.13, 14.27] | [2.00, 14.48] | +1.00 (8.00) | 0.000005 | 0.219 | -0.364 |
| `POOLED_ALL_COMBINED` | `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` | 142 | 34/32/76 | +16.04 [7.49, 26.43] | [6.00, 26.07] | +1.00 (12.00) | 0.000000 | 0.265 | -0.382 |
| `POOLED_ALL_COMBINED` | `D_WindTriggered_RH__vs__A_NoIntervention` | 142 | 111/30/1 | -51.19 [-66.73, -37.41] | [-66.45, -35.93] | -7.50 (67.50) | 0.000000 | -0.556 | +0.982 |
| `POOLED_ALL_COMBINED` | `D_WindTriggered_RH__vs__B_NearestFeasible_Static` | 142 | 98/18/26 | -33.12 [-47.25, -21.68] | [-45.89, -20.35] | -4.00 (19.00) | 0.000000 | -0.430 | +0.581 |
| `POOLED_STOCHASTIC_CRN_ALL` | `E_Adaptive_MultiAgent__vs__A_NoIntervention` | 60 | 30/27/3 | -32.17 [-49.99, -16.33] | [-50.10, -14.24] | -0.50 (42.25) | 0.000004 | -0.464 | +0.818 |
| `POOLED_STOCHASTIC_CRN_ALL` | `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` | 60 | 22/26/12 | -8.40 [-21.44, 3.15] | [-21.18, 4.38] | +0.00 (8.25) | 0.111775 | -0.170 | +0.294 |
| `POOLED_STOCHASTIC_CRN_ALL` | `E_Adaptive_MultiAgent__vs__C_Fixed_RH` | 60 | 8/12/40 | +21.53 [11.53, 32.19] | [11.08, 31.98] | +9.50 (34.25) | 0.000005 | 0.532 | -0.667 |
| `POOLED_STOCHASTIC_CRN_ALL` | `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` | 60 | 9/12/39 | +17.28 [7.88, 26.92] | [7.39, 27.17] | +8.50 (28.00) | 0.000007 | 0.451 | -0.625 |
| `POOLED_STOCHASTIC_CRN_ALL` | `D_WindTriggered_RH__vs__A_NoIntervention` | 60 | 49/10/1 | -49.45 [-68.65, -32.46] | [-68.35, -30.55] | -16.00 (71.50) | 0.000000 | -0.676 | +0.960 |
| `POOLED_STOCHASTIC_CRN_ALL` | `D_WindTriggered_RH__vs__B_NearestFeasible_Static` | 60 | 43/11/6 | -25.68 [-39.89, -13.62] | [-39.59, -11.78] | -7.50 (35.00) | 0.000006 | -0.477 | +0.755 |
| `POOLED_PHASE9_TARGETED_ALL` | `E_Adaptive_MultiAgent__vs__A_NoIntervention` | 50 | 34/14/2 | -55.58 [-78.32, -34.66] | [-78.96, -32.20] | -14.00 (74.50) | 0.000000 | -0.675 | +0.889 |
| `POOLED_PHASE9_TARGETED_ALL` | `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` | 50 | 21/18/11 | -26.16 [-46.20, -7.44] | [-46.10, -6.22] | +0.00 (34.00) | 0.010652 | -0.373 | +0.312 |
| `POOLED_PHASE9_TARGETED_ALL` | `E_Adaptive_MultiAgent__vs__C_Fixed_RH` | 50 | 14/3/33 | +13.90 [-2.50, 30.24] | [-2.86, 30.66] | +12.00 (44.50) | 0.013237 | 0.236 | -0.404 |
| `POOLED_PHASE9_TARGETED_ALL` | `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` | 50 | 15/3/32 | +16.56 [5.06, 28.64] | [4.17, 28.95] | +11.50 (33.50) | 0.003187 | 0.380 | -0.362 |
| `POOLED_PHASE9_TARGETED_ALL` | `D_WindTriggered_RH__vs__A_NoIntervention` | 50 | 43/7/0 | -72.14 [-94.94, -51.02] | [-94.37, -49.91] | -36.00 (117.00) | 0.000000 | -0.922 | +1.000 |
| `POOLED_PHASE9_TARGETED_ALL` | `D_WindTriggered_RH__vs__B_NearestFeasible_Static` | 50 | 37/3/10 | -42.72 [-60.70, -26.54] | [-61.14, -24.30] | -19.00 (92.00) | 0.000007 | -0.659 | +0.575 |
| `POOLED_PHASE8_ALL_BLOCKS` | `E_Adaptive_MultiAgent__vs__A_NoIntervention` | 92 | 63/22/7 | -24.05 [-42.86, -7.38] | [-42.05, -6.05] | -1.00 (3.00) | 0.000000 | -0.277 | +0.800 |
| `POOLED_PHASE8_ALL_BLOCKS` | `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` | 92 | 43/27/22 | -12.15 [-35.92, 10.96] | [-35.13, 10.82] | +0.00 (2.00) | 0.493247 | -0.110 | +0.323 |
| `POOLED_PHASE8_ALL_BLOCKS` | `E_Adaptive_MultiAgent__vs__C_Fixed_RH` | 92 | 21/29/42 | +5.16 [2.12, 9.09] | [1.63, 8.70] | +0.00 (3.00) | 0.000565 | 0.302 | -0.333 |
| `POOLED_PHASE8_ALL_BLOCKS` | `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` | 92 | 19/29/44 | +15.75 [3.88, 30.93] | [1.63, 29.87] | +0.00 (4.00) | 0.000023 | 0.231 | -0.397 |
| `POOLED_PHASE8_ALL_BLOCKS` | `D_WindTriggered_RH__vs__A_NoIntervention` | 92 | 68/23/1 | -39.80 [-60.77, -21.73] | [-59.94, -19.67] | -3.00 (13.00) | 0.000000 | -0.409 | +0.971 |
| `POOLED_PHASE8_ALL_BLOCKS` | `D_WindTriggered_RH__vs__B_NearestFeasible_Static` | 92 | 61/15/16 | -27.90 [-44.65, -12.68] | [-45.02, -10.78] | -1.00 (4.00) | 0.000000 | -0.338 | +0.584 |

## 2. Per-Block Strategy Metrics & Paired Significance

### CONSTRAINED_COOPERATIVE_FLEET__H16_SYNTH (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 125.00±0.00 [125.0,125.0] | 125.0 (0.0) | 77.0 | 48.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 53.3 |
| `B_NearestFeasible_Static` | 125.00±0.00 [125.0,125.0] | 125.0 (0.0) | 77.0 | 48.0 | 0.0 (0.0) | 0.0/42.0 | 700.0 | UNTRACKED(P8) | 0.00 | 0.00 | 116.5 |
| `C_Fixed_RH` | 2.00±0.00 [2.0,2.0] | 2.0 (0.0) | 0.0 | 0.0 | 2.0 (2.0) | 36.0/0.0 | 941.4 | UNTRACKED(P8) | 1.00 | 1.00 | 18.2 |
| `D_WindTriggered_RH` | 2.00±0.00 [2.0,2.0] | 2.0 (0.0) | 0.0 | 0.0 | 2.0 (2.0) | 36.0/0.0 | 941.4 | UNTRACKED(P8) | 1.00 | 1.00 | 18.1 |
| `E_Adaptive_MultiAgent` | 2.00±0.00 [2.0,2.0] | 2.0 (0.0) | 0.0 | 0.0 | 2.0 (2.0) | 36.0/0.0 | 941.4 | UNTRACKED(P8) | 1.00 | 1.00 | 17.9 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-123.00`, Boot95%=`[-123.0, -123.0]`, t95%=`[-123.0, -123.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-123.00`, Boot95%=`[-123.0, -123.0]`, t95%=`[-123.0, -123.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`

### HETEROGENEOUS_CAPABILITIES__H18_SYNTH (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 290.00±0.00 [290.0,290.0] | 290.0 (0.0) | 232.0 | 58.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 108.4 |
| `B_NearestFeasible_Static` | 289.00±0.00 [289.0,289.0] | 289.0 (0.0) | 223.0 | 57.0 | 9.0 (9.0) | 162.0/74.0 | 2407.1 | UNTRACKED(P8) | 0.00 | 0.00 | 497.8 |
| `C_Fixed_RH` | 288.00±0.00 [288.0,288.0] | 288.0 (0.0) | 216.0 | 55.0 | 17.0 (17.0) | 306.0/0.0 | 6328.4 | UNTRACKED(P8) | 0.00 | 0.00 | 787.5 |
| `D_WindTriggered_RH` | 287.00±0.00 [287.0,287.0] | 287.0 (0.0) | 216.0 | 53.0 | 18.0 (18.0) | 324.0/0.0 | 5504.2 | UNTRACKED(P8) | 0.00 | 0.00 | 727.5 |
| `E_Adaptive_MultiAgent` | 289.00±0.00 [289.0,289.0] | 289.0 (0.0) | 222.0 | 56.0 | 11.0 (11.0) | 198.0/0.0 | 3124.3 | UNTRACKED(P8) | 0.00 | 0.00 | 755.5 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+1.00`, Boot95%=`[1.0, 1.0]`, t95%=`[1.0, 1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+2.00`, Boot95%=`[2.0, 2.0]`, t95%=`[2.0, 2.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### HIGH_WIND_SPREAD__H120_CONTINUE_FORECAST (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 1545.00±0.00 [1545.0,1545.0] | 1545.0 (0.0) | 1531.0 | 14.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 3624.4 |
| `B_NearestFeasible_Static` | 1544.00±0.00 [1544.0,1544.0] | 1544.0 (0.0) | 1524.0 | 14.0 | 6.0 (6.0) | 108.0/52.0 | 8298.3 | UNTRACKED(P8) | 0.00 | 0.00 | 10532.8 |
| `C_Fixed_RH` | 1545.00±0.00 [1545.0,1545.0] | 1545.0 (0.0) | 1523.0 | 14.0 | 8.0 (8.0) | 144.0/16.0 | 8739.7 | UNTRACKED(P8) | 0.00 | 0.00 | 14138.9 |
| `D_WindTriggered_RH` | 1525.00±0.00 [1525.0,1525.0] | 1525.0 (0.0) | 1504.0 | 13.0 | 8.0 (8.0) | 144.0/0.0 | 8564.0 | UNTRACKED(P8) | 0.00 | 0.00 | 18145.5 |
| `E_Adaptive_MultiAgent` | 1541.00±0.00 [1541.0,1541.0] | 1541.0 (0.0) | 1520.0 | 13.0 | 8.0 (8.0) | 144.0/0.0 | 11417.0 | UNTRACKED(P8) | 0.00 | 0.00 | 14766.8 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`2/0/0`, Δmean=`-4.00`, Boot95%=`[-4.0, -4.0]`, t95%=`[-4.0, -4.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`2/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`2/0/0`, Δmean=`-4.00`, Boot95%=`[-4.0, -4.0]`, t95%=`[-4.0, -4.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+16.00`, Boot95%=`[16.0, 16.0]`, t95%=`[16.0, 16.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### HIGH_WIND_SPREAD__H120_PAUSE_WEATHER_EXHAUSTED (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 722.0 | 29.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 1110.0 |
| `B_NearestFeasible_Static` | 750.00±0.00 [750.0,750.0] | 750.0 (0.0) | 715.0 | 29.0 | 6.0 (6.0) | 108.0/52.0 | 8298.3 | UNTRACKED(P8) | 0.00 | 0.00 | 3352.3 |
| `C_Fixed_RH` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 714.0 | 29.0 | 8.0 (8.0) | 144.0/0.0 | 8956.9 | UNTRACKED(P8) | 0.00 | 0.00 | 6671.6 |
| `D_WindTriggered_RH` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 714.0 | 29.0 | 8.0 (8.0) | 144.0/0.0 | 9788.2 | UNTRACKED(P8) | 0.00 | 0.00 | 5870.6 |
| `E_Adaptive_MultiAgent` | 748.00±0.00 [748.0,748.0] | 748.0 (0.0) | 709.0 | 31.0 | 8.0 (8.0) | 144.0/0.0 | 8974.0 | UNTRACKED(P8) | 0.00 | 0.00 | 5323.7 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-2.00`, Boot95%=`[-2.0, -2.0]`, t95%=`[-2.0, -2.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`

### HIGH_WIND_SPREAD__H144_CONTINUE_SYNTHETIC (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 1996.00±0.00 [1996.0,1996.0] | 1996.0 (0.0) | 1995.0 | 1.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 5752.6 |
| `B_NearestFeasible_Static` | 1995.00±0.00 [1995.0,1995.0] | 1995.0 (0.0) | 1988.0 | 1.0 | 6.0 (6.0) | 108.0/52.0 | 8298.3 | UNTRACKED(P8) | 0.00 | 0.00 | 17210.5 |
| `C_Fixed_RH` | 1996.00±0.00 [1996.0,1996.0] | 1996.0 (0.0) | 1987.0 | 1.0 | 8.0 (8.0) | 144.0/16.0 | 8739.7 | UNTRACKED(P8) | 0.00 | 0.00 | 21169.0 |
| `D_WindTriggered_RH` | 1981.00±0.00 [1981.0,1981.0] | 1981.0 (0.0) | 1972.0 | 1.0 | 8.0 (8.0) | 144.0/0.0 | 8564.0 | UNTRACKED(P8) | 0.00 | 0.00 | 27094.8 |
| `E_Adaptive_MultiAgent` | 1999.00±0.00 [1999.0,1999.0] | 1999.0 (0.0) | 1990.0 | 1.0 | 8.0 (8.0) | 144.0/0.0 | 11417.0 | UNTRACKED(P8) | 0.00 | 0.00 | 21703.3 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`0/0/2`, Δmean=`+3.00`, Boot95%=`[3.0, 3.0]`, t95%=`[3.0, 3.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`0/0/2`, Δmean=`+4.00`, Boot95%=`[4.0, 4.0]`, t95%=`[4.0, 4.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+3.00`, Boot95%=`[3.0, 3.0]`, t95%=`[3.0, 3.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+18.00`, Boot95%=`[18.0, 18.0]`, t95%=`[18.0, 18.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### HIGH_WIND_SPREAD__H72_BASELINE (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 722.0 | 29.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 1149.9 |
| `B_NearestFeasible_Static` | 750.00±0.00 [750.0,750.0] | 750.0 (0.0) | 715.0 | 29.0 | 6.0 (6.0) | 108.0/52.0 | 8298.3 | UNTRACKED(P8) | 0.00 | 0.00 | 3298.8 |
| `C_Fixed_RH` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 714.0 | 29.0 | 8.0 (8.0) | 144.0/0.0 | 8956.9 | UNTRACKED(P8) | 0.00 | 0.00 | 6650.2 |
| `D_WindTriggered_RH` | 751.00±0.00 [751.0,751.0] | 751.0 (0.0) | 714.0 | 29.0 | 8.0 (8.0) | 144.0/0.0 | 9788.2 | UNTRACKED(P8) | 0.00 | 0.00 | 5739.9 |
| `E_Adaptive_MultiAgent` | 748.00±0.00 [748.0,748.0] | 748.0 (0.0) | 709.0 | 31.0 | 8.0 (8.0) | 144.0/0.0 | 8974.0 | UNTRACKED(P8) | 0.00 | 0.00 | 5320.0 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-2.00`, Boot95%=`[-2.0, -2.0]`, t95%=`[-2.0, -2.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`

### HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS__H28_ISOTROPIC_CRN (`PHASE8_VERIFIED`, n=20)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 960.60±71.33 [928.0,989.3] | 965.0 (86.2) | 824.0 | 136.6 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 312.5 |
| `B_NearestFeasible_Static` | 960.60±71.33 [929.8,991.5] | 965.0 (86.2) | 820.6 | 136.6 | 3.4 (3.4) | 61.2/52.1 | 7403.4 | UNTRACKED(P8) | 0.00 | 0.00 | 1196.0 |
| `C_Fixed_RH` | 957.95±70.46 [927.2,989.1] | 965.0 (81.8) | 813.6 | 136.6 | 7.8 (7.8) | 139.5/1.5 | 11634.1 | UNTRACKED(P8) | 0.00 | 0.00 | 2314.0 |
| `D_WindTriggered_RH` | 957.60±70.27 [926.9,986.8] | 964.5 (82.8) | 813.7 | 136.0 | 7.9 (7.9) | 142.2/0.0 | 13613.1 | UNTRACKED(P8) | 0.00 | 0.00 | 1968.5 |
| `E_Adaptive_MultiAgent` | 960.80±72.10 [928.5,991.3] | 968.0 (86.2) | 816.0 | 137.0 | 7.8 (7.8) | 140.4/0.0 | 14183.3 | UNTRACKED(P8) | 0.00 | 0.00 | 2168.9 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=20`): W/T/L=`6/13/1`, Δmean=`+0.20`, Boot95%=`[-2.4512, 4.2512]`, t95%=`[-3.5736, 3.9736]`, Wilcoxon p=`0.235885` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.025`, r_rb=`+0.714`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=20`): W/T/L=`6/13/1`, Δmean=`+0.20`, Boot95%=`[-2.45, 4.25]`, t95%=`[-3.5736, 3.9736]`, Wilcoxon p=`0.235885` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.025`, r_rb=`+0.714`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=20`): W/T/L=`4/9/7`, Δmean=`+2.85`, Boot95%=`[-0.4512, 7.15]`, t95%=`[-1.2365, 6.9365]`, Wilcoxon p=`0.245871` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.326`, r_rb=`-0.273`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=20`): W/T/L=`4/9/7`, Δmean=`+3.20`, Boot95%=`[0.3, 7.4525]`, t95%=`[-0.6522, 7.0522]`, Wilcoxon p=`0.098323` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.389`, r_rb=`-0.273`

### MODERATE_CONTAINMENT_STOCHASTIC_CRN_20SEEDS__H24_ISOTROPIC_CRN (`PHASE9_TARGETED`, n=20)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 428.90±63.81 [400.4,453.3] | 440.0 (62.5) | 316.2 | 112.7 | 0.0 (0.0) | 0.0/0.0 | 0.0 | 0/0 | 0.00 | 0.00 | 171.8 |
| `B_NearestFeasible_Static` | 367.95±131.34 [310.0,419.0] | 418.0 (99.8) | 243.7 | 105.2 | 19.1 (19.1) | 343.8/0.0 | 1557.8 | 6876/0 | 0.05 | 0.05 | 711.8 |
| `C_Fixed_RH` | 295.45±128.44 [236.6,347.6] | 334.0 (129.0) | 185.7 | 91.3 | 18.4 (18.4) | 331.2/0.0 | 4858.4 | 6624/0 | 0.10 | 0.10 | 1233.7 |
| `D_WindTriggered_RH` | 306.30±128.90 [249.0,358.6] | 353.5 (126.2) | 193.6 | 94.3 | 18.4 (18.4) | 331.2/0.0 | 6805.8 | 6624/0 | 0.10 | 0.10 | 1020.6 |
| `E_Adaptive_MultiAgent` | 338.65±143.18 [271.8,396.0] | 387.0 (99.5) | 220.2 | 99.8 | 18.6 (18.6) | 334.8/0.0 | 8165.8 | 6696/0 | 0.10 | 0.10 | 1164.3 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=20`): W/T/L=`19/0/1`, Δmean=`-90.25`, Boot95%=`[-134.9013, -55.2938]`, t95%=`[-135.1868, -45.3132]`, Wilcoxon p=`0.000103` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`-0.940`, r_rb=`+0.900`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=20`): W/T/L=`13/1/6`, Δmean=`-29.30`, Boot95%=`[-64.6137, 5.2025]`, t95%=`[-66.8727, 8.2727]`, Wilcoxon p=`0.048579` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`-0.365`, r_rb=`+0.368`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=20`): W/T/L=`3/1/16`, Δmean=`+43.20`, Boot95%=`[18.4475, 68.0012]`, t95%=`[15.6862, 70.7138]`, Wilcoxon p=`0.003762` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.735`, r_rb=`-0.684`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=20`): W/T/L=`4/1/15`, Δmean=`+32.35`, Boot95%=`[7.9488, 56.5012]`, t95%=`[5.3926, 59.3074]`, Wilcoxon p=`0.007895` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.562`, r_rb=`-0.579`

### MULTI_FRONT_CONCURRENT__H20_SYNTH (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 455.00±0.00 [455.0,455.0] | 455.0 (0.0) | 416.0 | 39.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 184.7 |
| `B_NearestFeasible_Static` | 454.00±0.00 [454.0,454.0] | 454.0 (0.0) | 397.0 | 40.0 | 17.0 (17.0) | 306.0/16.6 | 2889.9 | UNTRACKED(P8) | 0.00 | 0.00 | 906.4 |
| `C_Fixed_RH` | 449.00±0.00 [449.0,449.0] | 449.0 (0.0) | 397.0 | 33.0 | 19.0 (19.0) | 342.0/0.0 | 8321.3 | UNTRACKED(P8) | 0.00 | 0.00 | 1254.8 |
| `D_WindTriggered_RH` | 450.00±0.00 [450.0,450.0] | 450.0 (0.0) | 399.0 | 35.0 | 16.0 (16.0) | 288.0/0.0 | 11257.0 | UNTRACKED(P8) | 0.00 | 0.00 | 1183.7 |
| `E_Adaptive_MultiAgent` | 452.00±0.00 [452.0,452.0] | 452.0 (0.0) | 396.0 | 37.0 | 19.0 (19.0) | 342.0/0.0 | 8952.7 | UNTRACKED(P8) | 0.00 | 0.00 | 1241.2 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-3.00`, Boot95%=`[-3.0, -3.0]`, t95%=`[-3.0, -3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-2.00`, Boot95%=`[-2.0, -2.0]`, t95%=`[-2.0, -2.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+3.00`, Boot95%=`[3.0, 3.0]`, t95%=`[3.0, 3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+2.00`, Boot95%=`[2.0, 2.0]`, t95%=`[2.0, 2.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### PHYSICS_180DEG_WIND_REVERSAL__H32_DIRECTIONAL_SHIFT (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 441.00±0.00 [441.0,441.0] | 441.0 (0.0) | 399.0 | 42.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 232.9 |
| `B_NearestFeasible_Static` | 437.00±0.00 [437.0,437.0] | 437.0 (0.0) | 389.0 | 40.0 | 8.0 (8.0) | 144.0/54.2 | 2882.8 | UNTRACKED(P8) | 0.00 | 0.00 | 685.9 |
| `C_Fixed_RH` | 438.00±0.00 [438.0,438.0] | 438.0 (0.0) | 385.0 | 43.0 | 10.0 (10.0) | 180.0/0.0 | 6738.5 | UNTRACKED(P8) | 0.00 | 0.00 | 1367.9 |
| `D_WindTriggered_RH` | 437.00±0.00 [437.0,437.0] | 437.0 (0.0) | 386.0 | 41.0 | 10.0 (10.0) | 180.0/0.0 | 9949.8 | UNTRACKED(P8) | 0.00 | 0.00 | 1073.6 |
| `E_Adaptive_MultiAgent` | 441.00±0.00 [441.0,441.0] | 441.0 (0.0) | 388.0 | 43.0 | 10.0 (10.0) | 180.0/0.0 | 9187.0 | UNTRACKED(P8) | 0.00 | 0.00 | 1205.8 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/0/5`, Δmean=`+4.00`, Boot95%=`[4.0, 4.0]`, t95%=`[4.0, 4.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+3.00`, Boot95%=`[3.0, 3.0]`, t95%=`[3.0, 3.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+4.00`, Boot95%=`[4.0, 4.0]`, t95%=`[4.0, 4.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### RESOURCE_CONTAINMENT__H120_CONTINUE_FORECAST (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 928.00±0.00 [928.0,928.0] | 928.0 (0.0) | 899.0 | 29.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 2627.4 |
| `B_NearestFeasible_Static` | 928.00±0.00 [928.0,928.0] | 928.0 (0.0) | 894.0 | 29.0 | 5.0 (5.0) | 90.0/70.0 | 10322.5 | UNTRACKED(P8) | 0.00 | 0.00 | 7456.1 |
| `C_Fixed_RH` | 920.00±0.00 [920.0,920.0] | 920.0 (0.0) | 886.0 | 27.0 | 7.0 (7.0) | 126.0/34.0 | 17450.9 | UNTRACKED(P8) | 0.00 | 0.00 | 11791.7 |
| `D_WindTriggered_RH` | 927.00±0.00 [927.0,927.0] | 927.0 (0.0) | 887.0 | 32.0 | 8.0 (8.0) | 144.0/0.0 | 6694.1 | UNTRACKED(P8) | 0.00 | 0.00 | 14627.8 |
| `E_Adaptive_MultiAgent` | 928.00±0.00 [928.0,928.0] | 928.0 (0.0) | 888.0 | 32.0 | 8.0 (8.0) | 144.0/0.0 | 11564.0 | UNTRACKED(P8) | 0.00 | 0.00 | 12683.4 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`0/2/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`0/2/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+8.00`, Boot95%=`[8.0, 8.0]`, t95%=`[8.0, 8.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+1.00`, Boot95%=`[1.0, 1.0]`, t95%=`[1.0, 1.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### RESOURCE_CONTAINMENT__H120_PAUSE_WEATHER_EXHAUSTED (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 558.00±0.00 [558.0,558.0] | 558.0 (0.0) | 550.0 | 8.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 1035.2 |
| `B_NearestFeasible_Static` | 558.00±0.00 [558.0,558.0] | 558.0 (0.0) | 545.0 | 8.0 | 5.0 (5.0) | 90.0/70.0 | 10322.5 | UNTRACKED(P8) | 0.00 | 0.00 | 2929.7 |
| `C_Fixed_RH` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 10739.7 | UNTRACKED(P8) | 0.00 | 0.00 | 5811.7 |
| `D_WindTriggered_RH` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 7135.5 | UNTRACKED(P8) | 0.00 | 0.00 | 5535.3 |
| `E_Adaptive_MultiAgent` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 12274.0 | UNTRACKED(P8) | 0.00 | 0.00 | 5027.5 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`

### RESOURCE_CONTAINMENT__H144_CONTINUE_SYNTHETIC (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 1530.00±0.00 [1530.0,1530.0] | 1530.0 (0.0) | 1530.0 | 0.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 1.00 | 1.00 | 4393.6 |
| `B_NearestFeasible_Static` | 1530.00±0.00 [1530.0,1530.0] | 1530.0 (0.0) | 1525.0 | 0.0 | 5.0 (5.0) | 90.0/70.0 | 10322.5 | UNTRACKED(P8) | 1.00 | 1.00 | 12510.9 |
| `C_Fixed_RH` | 1528.00±0.00 [1528.0,1528.0] | 1528.0 (0.0) | 1521.0 | 0.0 | 7.0 (7.0) | 126.0/34.0 | 17450.9 | UNTRACKED(P8) | 1.00 | 1.00 | 17373.5 |
| `D_WindTriggered_RH` | 1529.00±0.00 [1529.0,1529.0] | 1529.0 (0.0) | 1521.0 | 0.0 | 8.0 (8.0) | 144.0/0.0 | 6694.1 | UNTRACKED(P8) | 1.00 | 1.00 | 22005.5 |
| `E_Adaptive_MultiAgent` | 1530.00±0.00 [1530.0,1530.0] | 1530.0 (0.0) | 1522.0 | 0.0 | 8.0 (8.0) | 144.0/0.0 | 11564.0 | UNTRACKED(P8) | 1.00 | 1.00 | 18145.7 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`0/2/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`0/2/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+2.00`, Boot95%=`[2.0, 2.0]`, t95%=`[2.0, 2.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+1.00`, Boot95%=`[1.0, 1.0]`, t95%=`[1.0, 1.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### RESOURCE_CONTAINMENT__H72_BASELINE (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 558.00±0.00 [558.0,558.0] | 558.0 (0.0) | 550.0 | 8.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 988.9 |
| `B_NearestFeasible_Static` | 558.00±0.00 [558.0,558.0] | 558.0 (0.0) | 545.0 | 8.0 | 5.0 (5.0) | 90.0/70.0 | 10322.5 | UNTRACKED(P8) | 0.00 | 0.00 | 2821.9 |
| `C_Fixed_RH` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 10739.7 | UNTRACKED(P8) | 0.00 | 0.00 | 5810.8 |
| `D_WindTriggered_RH` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 7135.5 | UNTRACKED(P8) | 0.00 | 0.00 | 5504.0 |
| `E_Adaptive_MultiAgent` | 557.00±0.00 [557.0,557.0] | 557.0 (0.0) | 541.0 | 8.0 | 8.0 (8.0) | 144.0/0.0 | 12274.0 | UNTRACKED(P8) | 0.00 | 0.00 | 5000.2 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`

### SYNTHETIC_LOGISTICS_DEPOT_REFILL__H20_SYNTH (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 176.0 | 44.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 91.8 |
| `B_NearestFeasible_Static` | 219.00±0.00 [219.0,219.0] | 219.0 (0.0) | 171.0 | 45.0 | 3.0 (3.0) | 54.0/0.0 | 300.0 | UNTRACKED(P8) | 0.00 | 0.00 | 308.5 |
| `C_Fixed_RH` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 168.0 | 44.0 | 8.0 (8.0) | 144.0/0.0 | 3148.5 | UNTRACKED(P8) | 0.00 | 0.00 | 519.3 |
| `D_WindTriggered_RH` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 168.0 | 44.0 | 8.0 (8.0) | 144.0/0.0 | 3148.5 | UNTRACKED(P8) | 0.00 | 0.00 | 451.5 |
| `E_Adaptive_MultiAgent` | 219.00±0.00 [219.0,219.0] | 219.0 (0.0) | 171.0 | 44.0 | 4.0 (4.0) | 72.0/0.0 | 1689.9 | UNTRACKED(P8) | 0.00 | 0.00 | 432.0 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`

### SYNTHETIC_LOGISTICS_DEPOT_REFILL_P9__H20_SYNTH_WATER_TRACKED (`PHASE9_TARGETED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 176.0 | 44.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | 0/0 | 0.00 | 0.00 | 146.8 |
| `B_NearestFeasible_Static` | 219.00±0.00 [219.0,219.0] | 219.0 (0.0) | 171.0 | 45.0 | 3.0 (3.0) | 54.0/0.0 | 300.0 | 1080/0 | 0.00 | 0.00 | 443.5 |
| `C_Fixed_RH` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 168.0 | 44.0 | 8.0 (8.0) | 144.0/0.0 | 3148.5 | 2880/2000 | 0.00 | 0.00 | 691.1 |
| `D_WindTriggered_RH` | 220.00±0.00 [220.0,220.0] | 220.0 (0.0) | 168.0 | 44.0 | 8.0 (8.0) | 144.0/0.0 | 3148.5 | 2880/2000 | 0.00 | 0.00 | 684.1 |
| `E_Adaptive_MultiAgent` | 219.00±0.00 [219.0,219.0] | 219.0 (0.0) | 171.0 | 44.0 | 4.0 (4.0) | 72.0/0.0 | 1689.9 | 1440/1000 | 0.00 | 0.00 | 664.1 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`

### TERRAIN_BOUNDARIES__H72_ESTIMATED_REAL_MASKS (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 431.00±0.00 [431.0,431.0] | 431.0 (0.0) | 405.0 | 26.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 848.0 |
| `B_NearestFeasible_Static` | 423.00±0.00 [423.0,423.0] | 423.0 (0.0) | 385.0 | 26.0 | 12.0 (12.0) | 216.0/139.0 | 18511.3 | UNTRACKED(P8) | 0.00 | 0.00 | 2401.1 |
| `C_Fixed_RH` | 72.00±0.00 [72.0,72.0] | 72.0 (0.0) | 57.0 | 15.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 6.9 |
| `D_WindTriggered_RH` | 72.00±0.00 [72.0,72.0] | 72.0 (0.0) | 57.0 | 15.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 6.4 |
| `E_Adaptive_MultiAgent` | 72.00±0.00 [72.0,72.0] | 72.0 (0.0) | 57.0 | 15.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 6.5 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-359.00`, Boot95%=`[-359.0, -359.0]`, t95%=`[-359.0, -359.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-351.00`, Boot95%=`[-351.0, -351.0]`, t95%=`[-351.0, -351.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/5/0`, Δmean=`+0.00`, Boot95%=`[0.0, 0.0]`, t95%=`[0.0, 0.0]`, Wilcoxon p=`1.000000` (ALL_ZERO_DIFFERENCES), d_z=`0.000`, r_rb=`+0.000`

### TERRAIN_BOUNDARIES_CAUSAL__H72_CAUSAL_ESTIMATED_PROFILE (`PHASE9_TARGETED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 431.00±0.00 [431.0,431.0] | 431.0 (0.0) | 405.0 | 26.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | 0/0 | 0.00 | 0.00 | 1233.4 |
| `B_NearestFeasible_Static` | 423.00±0.00 [423.0,423.0] | 423.0 (0.0) | 385.0 | 26.0 | 12.0 (12.0) | 216.0/139.0 | 18511.3 | 0/0 | 0.00 | 0.00 | 3061.3 |
| `C_Fixed_RH` | 370.00±0.00 [370.0,370.0] | 370.0 (0.0) | 326.0 | 26.0 | 18.0 (18.0) | 324.0/31.0 | 20215.4 | 0/0 | 0.00 | 0.00 | 5787.0 |
| `D_WindTriggered_RH` | 291.00±0.00 [291.0,291.0] | 291.0 (0.0) | 277.0 | 0.0 | 14.0 (14.0) | 252.0/0.0 | 12015.4 | 0/0 | 1.00 | 1.00 | 6952.2 |
| `E_Adaptive_MultiAgent` | 263.00±0.00 [263.0,263.0] | 263.0 (0.0) | 250.0 | 0.0 | 13.0 (13.0) | 234.0/0.0 | 12688.2 | 0/0 | 1.00 | 1.00 | 5178.4 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-168.00`, Boot95%=`[-168.0, -168.0]`, t95%=`[-168.0, -168.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`5/0/0`, Δmean=`-160.00`, Boot95%=`[-160.0, -160.0]`, t95%=`[-160.0, -160.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-107.00`, Boot95%=`[-107.0, -107.0]`, t95%=`[-107.0, -107.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`5/0/0`, Δmean=`-28.00`, Boot95%=`[-28.0, -28.0]`, t95%=`[-28.0, -28.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`

### WATER_BOTTLENECK_STOCHASTIC_CRN_20SEEDS__H22_ISOTROPIC_WATER_CRN (`PHASE9_TARGETED`, n=20)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 324.55±27.14 [312.9,335.1] | 325.5 (23.8) | 242.8 | 81.8 | 0.0 (0.0) | 0.0/0.0 | 0.0 | 0/0 | 0.00 | 0.00 | 132.2 |
| `B_NearestFeasible_Static` | 314.20±36.36 [298.3,329.3] | 322.5 (39.5) | 230.8 | 82.5 | 1.0 (1.0) | 18.0/0.0 | 174.1 | 360/0 | 0.00 | 0.00 | 440.9 |
| `C_Fixed_RH` | 299.55±37.52 [284.0,316.6] | 298.5 (45.2) | 210.1 | 82.3 | 7.1 (7.1) | 127.8/0.0 | 2329.5 | 2556/1020 | 0.00 | 0.00 | 1100.2 |
| `D_WindTriggered_RH` | 301.80±38.21 [285.3,318.5] | 302.0 (47.8) | 211.4 | 83.4 | 7.0 (7.0) | 125.1/0.0 | 2928.7 | 2502/1020 | 0.00 | 0.00 | 799.0 |
| `E_Adaptive_MultiAgent` | 318.10±33.90 [303.4,331.7] | 322.0 (37.2) | 234.9 | 81.3 | 1.8 (1.8) | 32.4/0.0 | 1168.3 | 648/400 | 0.00 | 0.00 | 885.5 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=20`): W/T/L=`5/14/1`, Δmean=`-6.45`, Boot95%=`[-15.3513, -0.55]`, t95%=`[-14.8667, 1.9667]`, Wilcoxon p=`0.046399` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`-0.359`, r_rb=`+0.667`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=20`): W/T/L=`3/12/5`, Δmean=`+3.90`, Boot95%=`[-4.0012, 13.1537]`, t95%=`[-5.4306, 13.2306]`, Wilcoxon p=`0.483303` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.196`, r_rb=`-0.250`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=20`): W/T/L=`1/2/17`, Δmean=`+18.55`, Boot95%=`[6.9988, 28.6012]`, t95%=`[6.3736, 30.7264]`, Wilcoxon p=`0.003041` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.713`, r_rb=`-0.889`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=20`): W/T/L=`1/2/17`, Δmean=`+16.30`, Boot95%=`[5.0462, 27.7]`, t95%=`[3.7592, 28.8408]`, Wilcoxon p=`0.002846` (EXACT_OR_ASYMPTOTIC_VALID), d_z=`0.608`, r_rb=`-0.889`

### WOODLAND_BASELINE__H120_CONTINUE_FORECAST (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 736.00±0.00 [736.0,736.0] | 736.0 (0.0) | 706.0 | 30.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 2234.3 |
| `B_NearestFeasible_Static` | 640.00±0.00 [640.0,640.0] | 640.0 (0.0) | 620.0 | 14.0 | 6.0 (6.0) | 108.0/52.0 | 8488.2 | UNTRACKED(P8) | 0.00 | 0.00 | 5692.5 |
| `C_Fixed_RH` | 722.00±0.00 [722.0,722.0] | 722.0 (0.0) | 685.0 | 29.0 | 8.0 (8.0) | 144.0/16.0 | 10312.5 | UNTRACKED(P8) | 0.00 | 0.00 | 8968.6 |
| `D_WindTriggered_RH` | 640.00±0.00 [640.0,640.0] | 640.0 (0.0) | 617.0 | 15.0 | 8.0 (8.0) | 144.0/0.0 | 11178.2 | UNTRACKED(P8) | 0.00 | 0.00 | 11060.0 |
| `E_Adaptive_MultiAgent` | 788.00±0.00 [788.0,788.0] | 788.0 (0.0) | 748.0 | 32.0 | 8.0 (8.0) | 144.0/0.0 | 10329.6 | UNTRACKED(P8) | 0.00 | 0.00 | 10567.0 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`0/0/2`, Δmean=`+52.00`, Boot95%=`[52.0, 52.0]`, t95%=`[52.0, 52.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`0/0/2`, Δmean=`+148.00`, Boot95%=`[148.0, 148.0]`, t95%=`[148.0, 148.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+66.00`, Boot95%=`[66.0, 66.0]`, t95%=`[66.0, 66.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+148.00`, Boot95%=`[148.0, 148.0]`, t95%=`[148.0, 148.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### WOODLAND_BASELINE__H120_PAUSE_WEATHER_EXHAUSTED (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 462.00±0.00 [462.0,462.0] | 462.0 (0.0) | 437.0 | 25.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 810.7 |
| `B_NearestFeasible_Static` | 453.00±0.00 [453.0,453.0] | 453.0 (0.0) | 422.0 | 25.0 | 6.0 (6.0) | 108.0/52.0 | 8488.2 | UNTRACKED(P8) | 0.00 | 0.00 | 1897.0 |
| `C_Fixed_RH` | 453.00±0.00 [453.0,453.0] | 453.0 (0.0) | 421.0 | 24.0 | 8.0 (8.0) | 144.0/0.0 | 9946.8 | UNTRACKED(P8) | 0.00 | 0.00 | 4700.1 |
| `D_WindTriggered_RH` | 449.00±0.00 [449.0,449.0] | 449.0 (0.0) | 416.0 | 25.0 | 8.0 (8.0) | 144.0/0.0 | 10871.1 | UNTRACKED(P8) | 0.00 | 0.00 | 4150.0 |
| `E_Adaptive_MultiAgent` | 461.00±0.00 [461.0,461.0] | 461.0 (0.0) | 432.0 | 25.0 | 4.0 (4.0) | 72.0/0.0 | 4028.4 | UNTRACKED(P8) | 0.00 | 0.00 | 4277.3 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/0/5`, Δmean=`+8.00`, Boot95%=`[8.0, 8.0]`, t95%=`[8.0, 8.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+8.00`, Boot95%=`[8.0, 8.0]`, t95%=`[8.0, 8.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+12.00`, Boot95%=`[12.0, 12.0]`, t95%=`[12.0, 12.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### WOODLAND_BASELINE__H144_CONTINUE_SYNTHETIC (`PHASE8_VERIFIED`, n=2)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 1468.00±0.00 [1468.0,1468.0] | 1468.0 (0.0) | 1465.0 | 3.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 3952.9 |
| `B_NearestFeasible_Static` | 1106.00±0.00 [1106.0,1106.0] | 1106.0 (0.0) | 1092.0 | 8.0 | 6.0 (6.0) | 108.0/52.0 | 8488.2 | UNTRACKED(P8) | 0.00 | 0.00 | 9279.5 |
| `C_Fixed_RH` | 1457.00±0.00 [1457.0,1457.0] | 1457.0 (0.0) | 1446.0 | 3.0 | 8.0 (8.0) | 144.0/16.0 | 10312.5 | UNTRACKED(P8) | 0.00 | 0.00 | 14605.5 |
| `D_WindTriggered_RH` | 1105.00±0.00 [1105.0,1105.0] | 1105.0 (0.0) | 1090.0 | 7.0 | 8.0 (8.0) | 144.0/0.0 | 11178.2 | UNTRACKED(P8) | 0.00 | 0.00 | 17717.0 |
| `E_Adaptive_MultiAgent` | 1551.00±0.00 [1551.0,1551.0] | 1551.0 (0.0) | 1543.0 | 0.0 | 8.0 (8.0) | 144.0/0.0 | 10329.6 | UNTRACKED(P8) | 1.00 | 1.00 | 15779.2 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=2`): W/T/L=`0/0/2`, Δmean=`+83.00`, Boot95%=`[83.0, 83.0]`, t95%=`[83.0, 83.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=2`): W/T/L=`0/0/2`, Δmean=`+445.00`, Boot95%=`[445.0, 445.0]`, t95%=`[445.0, 445.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+94.00`, Boot95%=`[94.0, 94.0]`, t95%=`[94.0, 94.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=2`): W/T/L=`0/0/2`, Δmean=`+446.00`, Boot95%=`[446.0, 446.0]`, t95%=`[446.0, 446.0]`, Wilcoxon p=`0.500000` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

### WOODLAND_BASELINE__H72_BASELINE (`PHASE8_VERIFIED`, n=5)

| Strategy | Aff Mean±Std (95% Boot CI) | Med (IQR) | Burned | Rem Burn | Supp (Cnt) | Eff/Wasted Cap | Travel (m) | Water Cons/Repl (L) | Ext | Cont | Wall ms (Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 462.00±0.00 [462.0,462.0] | 462.0 (0.0) | 437.0 | 25.0 | 0.0 (0.0) | 0.0/0.0 | 0.0 | UNTRACKED(P8) | 0.00 | 0.00 | 754.6 |
| `B_NearestFeasible_Static` | 453.00±0.00 [453.0,453.0] | 453.0 (0.0) | 422.0 | 25.0 | 6.0 (6.0) | 108.0/52.0 | 8488.2 | UNTRACKED(P8) | 0.00 | 0.00 | 1835.7 |
| `C_Fixed_RH` | 453.00±0.00 [453.0,453.0] | 453.0 (0.0) | 421.0 | 24.0 | 8.0 (8.0) | 144.0/0.0 | 9946.8 | UNTRACKED(P8) | 0.00 | 0.00 | 4602.0 |
| `D_WindTriggered_RH` | 449.00±0.00 [449.0,449.0] | 449.0 (0.0) | 416.0 | 25.0 | 8.0 (8.0) | 144.0/0.0 | 10871.1 | UNTRACKED(P8) | 0.00 | 0.00 | 4069.5 |
| `E_Adaptive_MultiAgent` | 461.00±0.00 [461.0,461.0] | 461.0 (0.0) | 432.0 | 25.0 | 4.0 (4.0) | 72.0/0.0 | 4028.4 | UNTRACKED(P8) | 0.00 | 0.00 | 4222.5 |

- `E_Adaptive_MultiAgent__vs__A_NoIntervention` (`n=5`): W/T/L=`5/0/0`, Δmean=`-1.00`, Boot95%=`[-1.0, -1.0]`, t95%=`[-1.0, -1.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`+1.000`
- `E_Adaptive_MultiAgent__vs__B_NearestFeasible_Static` (`n=5`): W/T/L=`0/0/5`, Δmean=`+8.00`, Boot95%=`[8.0, 8.0]`, t95%=`[8.0, 8.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__C_Fixed_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+8.00`, Boot95%=`[8.0, 8.0]`, t95%=`[8.0, 8.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`
- `E_Adaptive_MultiAgent__vs__D_WindTriggered_RH` (`n=5`): W/T/L=`0/0/5`, Δmean=`+12.00`, Boot95%=`[12.0, 12.0]`, t95%=`[12.0, 12.0]`, Wilcoxon p=`0.062500` (UNDERPOWERED_N_LT_6), d_z=`ZERO_DELTA_VARIANCE_DETERMINISTIC`, r_rb=`-1.000`

## 3. Horizon & Weather Stop Distribution Across All 710 Runs

| Strategy | Completion Reasons | Terminal Statuses |
|---|---|---|
| `A_NoIntervention` | `{'EXTINGUISHED_NO_ACTIVE_FIRE': 2, 'HORIZON_REACHED': 125, 'WEATHER_INPUT_EXHAUSTED': 15}` | `{'EXTINGUISHED': 2, 'HORIZON_REACHED': 125, 'WEATHER_INPUT_EXHAUSTED': 15}` |
| `B_NearestFeasible_Static` | `{'EXTINGUISHED_NO_ACTIVE_FIRE': 3, 'HORIZON_REACHED': 124, 'WEATHER_INPUT_EXHAUSTED': 15}` | `{'EXTINGUISHED': 3, 'HORIZON_REACHED': 124, 'WEATHER_INPUT_EXHAUSTED': 15}` |
| `C_Fixed_RH` | `{'EXTINGUISHED_NO_ACTIVE_FIRE': 9, 'HORIZON_REACHED': 113, 'WEATHER_INPUT_EXHAUSTED': 20}` | `{'EXTINGUISHED': 9, 'HORIZON_REACHED': 113, 'WEATHER_INPUT_EXHAUSTED': 20}` |
| `D_WindTriggered_RH` | `{'EXTINGUISHED_NO_ACTIVE_FIRE': 14, 'HORIZON_REACHED': 108, 'WEATHER_INPUT_EXHAUSTED': 20}` | `{'EXTINGUISHED': 14, 'HORIZON_REACHED': 108, 'WEATHER_INPUT_EXHAUSTED': 20}` |
| `E_Adaptive_MultiAgent` | `{'EXTINGUISHED_NO_ACTIVE_FIRE': 16, 'HORIZON_REACHED': 106, 'WEATHER_INPUT_EXHAUSTED': 20}` | `{'EXTINGUISHED': 16, 'HORIZON_REACHED': 106, 'WEATHER_INPUT_EXHAUSTED': 20}` |

## 4. Memory (`tracemalloc`) & Runtime Notes

- Phase 8 H=144 `RESOURCE_CONTAINMENT` (`tracemalloc` peak across 3 workloads): `[{'label': 'RESOURCE_CONTAINMENT_H144_WindTriggered_RH', 'wall_time_ms': 33006.7, 'tracemalloc_current_kib': 565.8, 'tracemalloc_peak_kib': 372898.3}, {'label': 'RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_cold', 'wall_time_ms': 38404.9, 'tracemalloc_current_kib': 837.7, 'tracemalloc_peak_kib': 372934.2}, {'label': 'RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_warm', 'wall_time_ms': 39308.2, 'tracemalloc_current_kib': 835.3, 'tracemalloc_peak_kib': 372932.2}]`
- Phase 9 H=24 `MODERATE_CONTAINMENT` sample (`tracemalloc`): `{'label': 'MODERATE_CONTAINMENT_H24_AdaptiveMultiAgent_seed1001', 'wall_time_ms': 7022.2, 'tracemalloc_current_kib': 14193.2, 'tracemalloc_peak_kib': 17483.6}`

## 5. Honest Failures, Trade-Offs & Limitations

- **HIGH_WIND_OVERRUN** (`HIGH_WIND_SPREAD__H144_CONTINUE_SYNTHETIC (Phase 8, n=2)`): Under sustained wind with 2 reachable units (2 water-isolated), all 5 arms hit HORIZON_REACHED with 0% extinction. E_Adaptive_MultiAgent affected=1999.0 vs D_WindTriggered_RH=1981.0 (+18 cells) and A_NoIntervention=1996.0 (+3 cells). *Root cause:* Verified in phase7_gap_analysis.json: U01 and U03 remain water-isolated (`NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL`) and E's greedy bipartite dispatch diverges from D's rollout-selected targets at step 14, increasing travel distance to 11417 m vs D's 8564 m.
- **HIGH_WIND_OVERRUN_STOCHASTIC_CRN** (`HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS__H28_ISOTROPIC_CRN (Phase 8, n=20)`): Fast isotropic stochastic fire (p=0.22) overruns 2 reachable units across all arms (0% extinction). E mean affected=960.8 vs A=960.6 and D=957.6. *Root cause:* High spread probability relative to 2-unit suppression capacity yields mostly ties vs A and slight regression vs D/C.
- **WATER_AND_LOGISTICS_BOTTLENECK** (`WATER_BOTTLENECK_STOCHASTIC_CRN_20SEEDS__H22_ISOTROPIC_WATER_CRN (Phase 9, n=20) & SYNTHETIC_LOGISTICS_DEPOT_REFILL_P9 (Phase 9, n=5)`): When incident units start with dry/small tanks (0 L / 300 L) and depot mobilization faces a 10 min delay + water-barrier routing, water replenishment competes with immediate head-fire attack; Phase 8 also reported 0.0 L water due to reading a non-existent `rec.water_consumed_litres` attribute, corrected in Phase 9 via `lpu * capacity_consumed_units` + `water_sources.total_extracted_litres`. *Root cause:* Transit time to WaterAccessPoint + depot mobilization delay (`DEP_ENG` ROUTE_BLOCKED at step 3 in depot scenario).
- **HORIZON_REACHED_VS_FULL_EXTINCTION_TRADEOFF** (`WOODLAND_BASELINE__H144_CONTINUE_SYNTHETIC (Phase 8, n=2)`): E_Adaptive_MultiAgent achieves 100% EXTINGUISHED (0 burning cells remaining) at H=144, whereas D/C/B/A remain HORIZON_REACHED with active burning cells; HOWEVER E incurs higher total affected area (1551.0 vs D's 1105.0). *Root cause:* Flanking/corridor suppression pattern extinguishes remaining head cells later after letting perimeter expand.
- **WEATHER_EXHAUSTION_VS_CAUSAL_CONTINUITY** (`TERRAIN_BOUNDARIES__H72_ESTIMATED_REAL_MASKS (Phase 8) vs TERRAIN_BOUNDARIES_CAUSAL__H72_CAUSAL_ESTIMATED_PROFILE (Phase 9)`): Phase 8 passed `weather_timeline=None` on real_ooty_public_v1, causing C/D/E to halt immediately at step 18 (`WEATHER_INPUT_EXHAUSTED`, 72.0 affected). Phase 9 supplies the explicit `EXPLICIT_ESTIMATED_REAL_PROFILE` causal WeatherTimeline over steps 0..71, yielding 5/5 EXTINGUISHED for D (291.0) and E (263.0). *Root cause:* OperationalHorizonConfig strictly pauses when causal forecast records are absent rather than fabricating weather.
- **PHASE7_TRACE_DIAGNOSTIC_SUMMARY** (`phase7_gap_analysis.json`): Step-by-step trace across HIGH_WIND_SPREAD, PHYSICS_180DEG_WIND_REVERSAL, and RESOURCE_CONTAINMENT confirms zero wasted capacity for C/D/E (100% efficiency) vs B_NearestFeasible_Static (52-139 wasted capacity). *Root cause:* E's 38-44 replans vs D's 10 replans introduce assignment oscillation (`ACTIVE_PERIMETER_CHANGED`) on fast-moving fronts without rollout lookahead.

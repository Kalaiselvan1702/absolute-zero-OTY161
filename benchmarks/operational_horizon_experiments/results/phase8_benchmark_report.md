# FIRELINE Phase 8 Operational Horizon, Weather Continuity & Verified Extinction — Benchmark Report

- Generated UTC: `2026-12-24T10:08:32.159339+00:00` | Python `3.13.12`
- **Scientific Honesty Notice:** Extended-horizon (`H=120`, `H=144`) forecast and synthetic continuation runs test algorithmic horizon continuity, weather-exhaustion pause/resume, and terminal state classification using uncalibrated software simulation models and synthetic future weather inputs; they do NOT constitute validated real-world Ooty wildfire forecasts.

## Summary by Scenario, Horizon Mode & Strategy

### CONSTRAINED_COOPERATIVE_FLEET__H16_SYNTH

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 125.0 (±0.0) | 125.0 (0.0) | 77.0 | 0.0 | 48.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 53.3 |
| `B_NearestFeasible_Static` | 5 | 125.0 (±0.0) | 125.0 (0.0) | 77.0 | 0.0 | 48.0 | 700.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 116.5 |
| `C_Fixed_RH` | 5 | 2.0 (±0.0) | 2.0 (0.0) | 0.0 | 2.0 | 0.0 | 941.4 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 18.2 |
| `D_WindTriggered_RH` | 5 | 2.0 (±0.0) | 2.0 (0.0) | 0.0 | 2.0 | 0.0 | 941.4 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 18.1 |
| `E_Adaptive_MultiAgent` | 5 | 2.0 (±0.0) | 2.0 (0.0) | 0.0 | 2.0 | 0.0 | 941.4 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 17.9 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-123.0, med=-123.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-123.0, med=-123.0, std=0.0

### HETEROGENEOUS_CAPABILITIES__H18_SYNTH

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 290.0 (±0.0) | 290.0 (0.0) | 232.0 | 0.0 | 58.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 108.4 |
| `B_NearestFeasible_Static` | 5 | 289.0 (±0.0) | 289.0 (0.0) | 223.0 | 9.0 | 57.0 | 2407.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 497.8 |
| `C_Fixed_RH` | 5 | 288.0 (±0.0) | 288.0 (0.0) | 216.0 | 17.0 | 55.0 | 6328.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 787.5 |
| `D_WindTriggered_RH` | 5 | 287.0 (±0.0) | 287.0 (0.0) | 216.0 | 18.0 | 53.0 | 5504.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 727.5 |
| `E_Adaptive_MultiAgent` | 5 | 289.0 (±0.0) | 289.0 (0.0) | 222.0 | 11.0 | 56.0 | 3124.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 755.5 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=2.0, med=2.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=1.0, med=1.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

### HIGH_WIND_SPREAD__H120_CONTINUE_FORECAST

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 1545.0 (±0.0) | 1545.0 (0.0) | 1531.0 | 0.0 | 14.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3624.4 |
| `B_NearestFeasible_Static` | 2 | 1544.0 (±0.0) | 1544.0 (0.0) | 1524.0 | 6.0 | 14.0 | 8298.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10532.8 |
| `C_Fixed_RH` | 2 | 1545.0 (±0.0) | 1545.0 (0.0) | 1523.0 | 8.0 | 14.0 | 8739.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14138.9 |
| `D_WindTriggered_RH` | 2 | 1525.0 (±0.0) | 1525.0 (0.0) | 1504.0 | 8.0 | 13.0 | 8564.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 18145.5 |
| `E_Adaptive_MultiAgent` | 2 | 1541.0 (±0.0) | 1541.0 (0.0) | 1520.0 | 8.0 | 13.0 | 11417.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14766.8 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=16.0, med=16.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=2, ties=0, losses=0, Δaffected mean=-4.0, med=-4.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=2, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=2, ties=0, losses=0, Δaffected mean=-4.0, med=-4.0, std=0.0

### HIGH_WIND_SPREAD__H120_PAUSE_WEATHER_EXHAUSTED

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 722.0 | 0.0 | 29.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1110.0 |
| `B_NearestFeasible_Static` | 5 | 750.0 (±0.0) | 750.0 (0.0) | 715.0 | 6.0 | 29.0 | 8298.3 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 3352.3 |
| `C_Fixed_RH` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 714.0 | 8.0 | 29.0 | 8956.9 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 6671.6 |
| `D_WindTriggered_RH` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 714.0 | 8.0 | 29.0 | 9788.2 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5870.6 |
| `E_Adaptive_MultiAgent` | 5 | 748.0 (±0.0) | 748.0 (0.0) | 709.0 | 8.0 | 31.0 | 8974.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5323.7 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-2.0, med=-2.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0

### HIGH_WIND_SPREAD__H144_CONTINUE_SYNTHETIC

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 1996.0 (±0.0) | 1996.0 (0.0) | 1995.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5752.6 |
| `B_NearestFeasible_Static` | 2 | 1995.0 (±0.0) | 1995.0 (0.0) | 1988.0 | 6.0 | 1.0 | 8298.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 17210.5 |
| `C_Fixed_RH` | 2 | 1996.0 (±0.0) | 1996.0 (0.0) | 1987.0 | 8.0 | 1.0 | 8739.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 21169.0 |
| `D_WindTriggered_RH` | 2 | 1981.0 (±0.0) | 1981.0 (0.0) | 1972.0 | 8.0 | 1.0 | 8564.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 27094.8 |
| `E_Adaptive_MultiAgent` | 2 | 1999.0 (±0.0) | 1999.0 (0.0) | 1990.0 | 8.0 | 1.0 | 11417.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 21703.3 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=18.0, med=18.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=3.0, med=3.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=4.0, med=4.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=3.0, med=3.0, std=0.0

### HIGH_WIND_SPREAD__H72_BASELINE

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 722.0 | 0.0 | 29.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1149.9 |
| `B_NearestFeasible_Static` | 5 | 750.0 (±0.0) | 750.0 (0.0) | 715.0 | 6.0 | 29.0 | 8298.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3298.8 |
| `C_Fixed_RH` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 714.0 | 8.0 | 29.0 | 8956.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 6650.2 |
| `D_WindTriggered_RH` | 5 | 751.0 (±0.0) | 751.0 (0.0) | 714.0 | 8.0 | 29.0 | 9788.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5739.9 |
| `E_Adaptive_MultiAgent` | 5 | 748.0 (±0.0) | 748.0 (0.0) | 709.0 | 8.0 | 31.0 | 8974.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5320.0 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-2.0, med=-2.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0

### HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS__H28_ISOTROPIC_CRN

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 20 | 960.6 (±69.52) | 965.0 (86.25) | 824.0 | 0.0 | 136.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 312.5 |
| `B_NearestFeasible_Static` | 20 | 960.6 (±69.52) | 965.0 (86.25) | 820.65 | 3.4 | 136.55 | 7403.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1196.0 |
| `C_Fixed_RH` | 20 | 957.95 (±68.67) | 965.0 (81.75) | 813.6 | 7.75 | 136.6 | 11634.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2314.0 |
| `D_WindTriggered_RH` | 20 | 957.6 (±68.49) | 964.5 (82.75) | 813.7 | 7.9 | 136.0 | 13613.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1968.5 |
| `E_Adaptive_MultiAgent` | 20 | 960.8 (±70.28) | 968.0 (86.25) | 816.0 | 7.8 | 137.0 | 14183.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2168.9 |

- Paired `E_vs_D_WindTriggered_RH` (`n=20`): wins=4, ties=9, losses=7, Δaffected mean=3.2, med=0.0, std=8.02
- Paired `E_vs_C_Fixed_RH` (`n=20`): wins=4, ties=9, losses=7, Δaffected mean=2.85, med=0.0, std=8.51
- Paired `E_vs_B_NearestFeasible_Static` (`n=20`): wins=6, ties=13, losses=1, Δaffected mean=0.2, med=0.0, std=7.86
- Paired `E_vs_A_NoIntervention` (`n=20`): wins=6, ties=13, losses=1, Δaffected mean=0.2, med=0.0, std=7.86

### MULTI_FRONT_CONCURRENT__H20_SYNTH

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 455.0 (±0.0) | 455.0 (0.0) | 416.0 | 0.0 | 39.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 184.7 |
| `B_NearestFeasible_Static` | 5 | 454.0 (±0.0) | 454.0 (0.0) | 397.0 | 17.0 | 40.0 | 2889.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 906.4 |
| `C_Fixed_RH` | 5 | 449.0 (±0.0) | 449.0 (0.0) | 397.0 | 19.0 | 33.0 | 8321.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1254.8 |
| `D_WindTriggered_RH` | 5 | 450.0 (±0.0) | 450.0 (0.0) | 399.0 | 16.0 | 35.0 | 11257.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1183.7 |
| `E_Adaptive_MultiAgent` | 5 | 452.0 (±0.0) | 452.0 (0.0) | 396.0 | 19.0 | 37.0 | 8952.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1241.2 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=2.0, med=2.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=3.0, med=3.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-2.0, med=-2.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-3.0, med=-3.0, std=0.0

### PHYSICS_180DEG_WIND_REVERSAL__H32_DIRECTIONAL_SHIFT

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 441.0 (±0.0) | 441.0 (0.0) | 399.0 | 0.0 | 42.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 232.9 |
| `B_NearestFeasible_Static` | 5 | 437.0 (±0.0) | 437.0 (0.0) | 389.0 | 8.0 | 40.0 | 2882.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 685.9 |
| `C_Fixed_RH` | 5 | 438.0 (±0.0) | 438.0 (0.0) | 385.0 | 10.0 | 43.0 | 6738.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1367.9 |
| `D_WindTriggered_RH` | 5 | 437.0 (±0.0) | 437.0 (0.0) | 386.0 | 10.0 | 41.0 | 9949.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1073.6 |
| `E_Adaptive_MultiAgent` | 5 | 441.0 (±0.0) | 441.0 (0.0) | 388.0 | 10.0 | 43.0 | 9187.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1205.8 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=4.0, med=4.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=3.0, med=3.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=4.0, med=4.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0

### RESOURCE_CONTAINMENT__H120_CONTINUE_FORECAST

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 928.0 (±0.0) | 928.0 (0.0) | 899.0 | 0.0 | 29.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2627.4 |
| `B_NearestFeasible_Static` | 2 | 928.0 (±0.0) | 928.0 (0.0) | 894.0 | 5.0 | 29.0 | 10322.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7456.1 |
| `C_Fixed_RH` | 2 | 920.0 (±0.0) | 920.0 (0.0) | 886.0 | 7.0 | 27.0 | 17450.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11791.7 |
| `D_WindTriggered_RH` | 2 | 927.0 (±0.0) | 927.0 (0.0) | 887.0 | 8.0 | 32.0 | 6694.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14627.8 |
| `E_Adaptive_MultiAgent` | 2 | 928.0 (±0.0) | 928.0 (0.0) | 888.0 | 8.0 | 32.0 | 11564.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12683.3 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=1.0, med=1.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=8.0, med=8.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=0, ties=2, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=0, ties=2, losses=0, Δaffected mean=0.0, med=0.0, std=0.0

### RESOURCE_CONTAINMENT__H120_PAUSE_WEATHER_EXHAUSTED

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 550.0 | 0.0 | 8.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1035.2 |
| `B_NearestFeasible_Static` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 545.0 | 5.0 | 8.0 | 10322.5 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 2929.7 |
| `C_Fixed_RH` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 10739.7 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5811.7 |
| `D_WindTriggered_RH` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 7135.5 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5535.3 |
| `E_Adaptive_MultiAgent` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 12274.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 5027.5 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

### RESOURCE_CONTAINMENT__H144_CONTINUE_SYNTHETIC

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 1530.0 (±0.0) | 1530.0 (0.0) | 1530.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 4393.6 |
| `B_NearestFeasible_Static` | 2 | 1530.0 (±0.0) | 1530.0 (0.0) | 1525.0 | 5.0 | 0.0 | 10322.5 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 12510.9 |
| `C_Fixed_RH` | 2 | 1528.0 (±0.0) | 1528.0 (0.0) | 1521.0 | 7.0 | 0.0 | 17450.9 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 17373.4 |
| `D_WindTriggered_RH` | 2 | 1529.0 (±0.0) | 1529.0 (0.0) | 1521.0 | 8.0 | 0.0 | 6694.1 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 22005.5 |
| `E_Adaptive_MultiAgent` | 2 | 1530.0 (±0.0) | 1530.0 (0.0) | 1522.0 | 8.0 | 0.0 | 11564.0 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 18145.7 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=1.0, med=1.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=2.0, med=2.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=0, ties=2, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=0, ties=2, losses=0, Δaffected mean=0.0, med=0.0, std=0.0

### RESOURCE_CONTAINMENT__H72_BASELINE

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 550.0 | 0.0 | 8.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 988.9 |
| `B_NearestFeasible_Static` | 5 | 558.0 (±0.0) | 558.0 (0.0) | 545.0 | 5.0 | 8.0 | 10322.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2821.9 |
| `C_Fixed_RH` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 10739.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5810.8 |
| `D_WindTriggered_RH` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 7135.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5504.0 |
| `E_Adaptive_MultiAgent` | 5 | 557.0 (±0.0) | 557.0 (0.0) | 541.0 | 8.0 | 8.0 | 12274.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5000.2 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

### SYNTHETIC_LOGISTICS_DEPOT_REFILL__H20_SYNTH

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 176.0 | 0.0 | 44.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 91.8 |
| `B_NearestFeasible_Static` | 5 | 219.0 (±0.0) | 219.0 (0.0) | 171.0 | 3.0 | 45.0 | 300.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 308.5 |
| `C_Fixed_RH` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 168.0 | 8.0 | 44.0 | 3148.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 519.3 |
| `D_WindTriggered_RH` | 5 | 220.0 (±0.0) | 220.0 (0.0) | 168.0 | 8.0 | 44.0 | 3148.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 451.5 |
| `E_Adaptive_MultiAgent` | 5 | 219.0 (±0.0) | 219.0 (0.0) | 171.0 | 4.0 | 44.0 | 1689.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 432.0 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

### TERRAIN_BOUNDARIES__H72_ESTIMATED_REAL_MASKS

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 431.0 (±0.0) | 431.0 (0.0) | 405.0 | 0.0 | 26.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 848.0 |
| `B_NearestFeasible_Static` | 5 | 423.0 (±0.0) | 423.0 (0.0) | 385.0 | 12.0 | 26.0 | 18511.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2401.1 |
| `C_Fixed_RH` | 5 | 72.0 (±0.0) | 72.0 (0.0) | 57.0 | 0.0 | 15.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 6.9 |
| `D_WindTriggered_RH` | 5 | 72.0 (±0.0) | 72.0 (0.0) | 57.0 | 0.0 | 15.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 6.4 |
| `E_Adaptive_MultiAgent` | 5 | 72.0 (±0.0) | 72.0 (0.0) | 57.0 | 0.0 | 15.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 6.5 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=5, losses=0, Δaffected mean=0.0, med=0.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-351.0, med=-351.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-359.0, med=-359.0, std=0.0

### WOODLAND_BASELINE__H120_CONTINUE_FORECAST

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 736.0 (±0.0) | 736.0 (0.0) | 706.0 | 0.0 | 30.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2234.3 |
| `B_NearestFeasible_Static` | 2 | 640.0 (±0.0) | 640.0 (0.0) | 620.0 | 6.0 | 14.0 | 8488.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5692.5 |
| `C_Fixed_RH` | 2 | 722.0 (±0.0) | 722.0 (0.0) | 685.0 | 8.0 | 29.0 | 10312.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8968.6 |
| `D_WindTriggered_RH` | 2 | 640.0 (±0.0) | 640.0 (0.0) | 617.0 | 8.0 | 15.0 | 11178.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 11060.0 |
| `E_Adaptive_MultiAgent` | 2 | 788.0 (±0.0) | 788.0 (0.0) | 748.0 | 8.0 | 32.0 | 10329.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10567.0 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=148.0, med=148.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=66.0, med=66.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=148.0, med=148.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=52.0, med=52.0, std=0.0

### WOODLAND_BASELINE__H120_PAUSE_WEATHER_EXHAUSTED

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 462.0 (±0.0) | 462.0 (0.0) | 437.0 | 0.0 | 25.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 810.7 |
| `B_NearestFeasible_Static` | 5 | 453.0 (±0.0) | 453.0 (0.0) | 422.0 | 6.0 | 25.0 | 8488.2 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1897.0 |
| `C_Fixed_RH` | 5 | 453.0 (±0.0) | 453.0 (0.0) | 421.0 | 8.0 | 24.0 | 9946.8 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 4700.1 |
| `D_WindTriggered_RH` | 5 | 449.0 (±0.0) | 449.0 (0.0) | 416.0 | 8.0 | 25.0 | 10871.1 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 4150.0 |
| `E_Adaptive_MultiAgent` | 5 | 461.0 (±0.0) | 461.0 (0.0) | 432.0 | 4.0 | 25.0 | 4028.4 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 4277.3 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=12.0, med=12.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=8.0, med=8.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=8.0, med=8.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

### WOODLAND_BASELINE__H144_CONTINUE_SYNTHETIC

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 2 | 1468.0 (±0.0) | 1468.0 (0.0) | 1465.0 | 0.0 | 3.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3952.9 |
| `B_NearestFeasible_Static` | 2 | 1106.0 (±0.0) | 1106.0 (0.0) | 1092.0 | 6.0 | 8.0 | 8488.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 9279.5 |
| `C_Fixed_RH` | 2 | 1457.0 (±0.0) | 1457.0 (0.0) | 1446.0 | 8.0 | 3.0 | 10312.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14605.5 |
| `D_WindTriggered_RH` | 2 | 1105.0 (±0.0) | 1105.0 (0.0) | 1090.0 | 8.0 | 7.0 | 11178.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 17717.0 |
| `E_Adaptive_MultiAgent` | 2 | 1551.0 (±0.0) | 1551.0 (0.0) | 1543.0 | 8.0 | 0.0 | 10329.6 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 15779.2 |

- Paired `E_vs_D_WindTriggered_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=446.0, med=446.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=94.0, med=94.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=445.0, med=445.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=2`): wins=0, ties=0, losses=2, Δaffected mean=83.0, med=83.0, std=0.0

### WOODLAND_BASELINE__H72_BASELINE

| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoIntervention` | 5 | 462.0 (±0.0) | 462.0 (0.0) | 437.0 | 0.0 | 25.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 754.6 |
| `B_NearestFeasible_Static` | 5 | 453.0 (±0.0) | 453.0 (0.0) | 422.0 | 6.0 | 25.0 | 8488.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1835.7 |
| `C_Fixed_RH` | 5 | 453.0 (±0.0) | 453.0 (0.0) | 421.0 | 8.0 | 24.0 | 9946.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4602.0 |
| `D_WindTriggered_RH` | 5 | 449.0 (±0.0) | 449.0 (0.0) | 416.0 | 8.0 | 25.0 | 10871.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4069.5 |
| `E_Adaptive_MultiAgent` | 5 | 461.0 (±0.0) | 461.0 (0.0) | 432.0 | 4.0 | 25.0 | 4028.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4222.5 |

- Paired `E_vs_D_WindTriggered_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=12.0, med=12.0, std=0.0
- Paired `E_vs_C_Fixed_RH` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=8.0, med=8.0, std=0.0
- Paired `E_vs_B_NearestFeasible_Static` (`n=5`): wins=0, ties=0, losses=5, Δaffected mean=8.0, med=8.0, std=0.0
- Paired `E_vs_A_NoIntervention` (`n=5`): wins=5, ties=0, losses=0, Δaffected mean=-1.0, med=-1.0, std=0.0

## Extended-Horizon (`H=144`) CPU (`cProfile`) & Memory (`tracemalloc`) Profiling

| Workload | Wall ms | Current KiB | Peak KiB | Weather ms | Ckpt/Horiz ms | Coord/RH ms | Demand ms | Logistics ms | Spotting ms | Step/Physics ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RESOURCE_CONTAINMENT_H144_WindTriggered_RH` | 33006.7 | 565.8 | 372898.3 | 140.41 | 6323.78 | 170.08 | 273.59 | 0.0 | 3.83 | 1043.11 |
| `RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_cold` | 38404.9 | 837.7 | 372934.2 | 486.37 | 6496.25 | 1272.33 | 190.08 | 0.0 | 2.19 | 2091.31 |
| `RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_warm` | 39308.2 | 835.3 | 372932.2 | 505.28 | 6484.43 | 1319.18 | 197.64 | 0.0 | 2.23 | 2221.34 |

## Remaining Scientific Limitations
1. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` uses isotropic `StochasticNeighborBaselineSpread` (`step_indexed_crn=True`), which is NOT evidence of directional wind adaptation.
2. `synthetic_dev_v0_1` observed weather terminates at step 71 (72 steps); `H=120`/`H=144` runs use explicit synthetic/forecast test feeds and never represent real Ooty weather.
3. `TERRAIN_BOUNDARIES` uses real Copernicus DEM / ESA WorldCover masks with an explicit estimated fuel/weather profile (`allow_on_real_dataset=False` strictly blocks auto-synthetic continuation on `real_ooty_public_v1`).
4. `protected_region_vuln_exposure` is reported as `UNAVAILABLE` without an explicit asset catalogue.

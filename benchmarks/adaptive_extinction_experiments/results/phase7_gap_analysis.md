# FIRELINE Phase 7 Empirical Performance Gap Analysis (§13)

- Generated UTC: `2026-12-24T06:42:02.458491+00:00`
- Diagnostic scope: strictly read-only trace from identical `POST_STEP` checkpoints comparing `C_RiskAware_Static`, `D_Strategic_Tactical_RH`, and `E_Adaptive_MultiAgent`.

## HIGH_WIND_SPREAD (`cp_step=12`, `horizon=72`, `digest=ckptfull_82e53ef8e35cf5e0b154bdd6`)

| Strategy | Affected | Burned | Supp | Rem Burn | Dispatches | Suppressions | Idle-Avail Steps | Mean ETA (m) | Travel (m) | Wasted Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_RiskAware_Static` | 751 | 714 | 8 | 29 | 8 | 8 | 52 | None | 9246.8 | 0.0 |
| `D_Strategic_Tactical_RH` | 709 | 676 | 8 | 25 | 8 | 8 | 52 | None | 8564.0 | 0.0 |
| `E_Adaptive_MultiAgent` | 746 | 711 | 8 | 27 | 9 | 8 | 51 | None | 11417.0 | 0.0 |

- First divergence `E vs D`: `{'step': 14, 'a_dispatches': [], 'b_dispatches': [{'step': 14, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U04', 'target': [29, 30], 'meta': {}}], 'a_affected_after': 51, 'b_affected_after': 51, 'a_burning_after': 20, 'b_burning_after': 20}`
- First divergence `E vs C`: `{'step': 14, 'a_dispatches': [], 'b_dispatches': [{'step': 14, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U04', 'target': [29, 30], 'meta': {}}], 'a_affected_after': 51, 'b_affected_after': 51, 'a_burning_after': 20, 'b_burning_after': 20}`

### Step-by-Step Comparison (`D` vs `E`)

| Step | Wind | D Mode / Triggers | D Dispatches | D Aff | E Mode / Triggers | E Dispatches | E Aff |
|---:|---|---|---|---|---|---:|---|
| 12 | 75.6deg/4.21m/s | `OPTIMIZED (CONTAINMENT_MARGINAL_IMPACT_OPTIMIZED)` | `U02->[23, 31](?m)` | 34 | `OPTIMIZED ['INITIAL_DECISION']` | `U02->[23, 31](?m)` | 34 |
| 13 | 74.7deg/4.1m/s | `STRIDE_FOLLOW_ON ()` | `-` | 42 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 42 |
| 14 | 72.7deg/4.19m/s | `STRIDE_FOLLOW_ON ()` | `U04->[29, 30](?m)` | 51 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 51 |
| 15 | 74.7deg/4.21m/s | `STRIDE_FOLLOW_ON ()` | `-` | 53 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(14->20)']` | `-` | 53 |
| 16 | 72.3deg/4.38m/s | `STRIDE_FOLLOW_ON ()` | `-` | 62 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(20->16)']` | `-` | 62 |
| 17 | 75.1deg/4.16m/s | `STRIDE_FOLLOW_ON ()` | `-` | 68 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(16->18)']` | `-` | 69 |
| 18 | 74.3deg/4.29m/s | `OPTIMIZED (STRATEGIC_CORRIDOR_TIEBREAK)` | `U02->[26, 33](?m)` | 78 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U02->[30, 30](?m)` | 78 |
| 19 | 75.0deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `-` | 86 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(16->24)']` | `-` | 86 |
| 20 | 75.0deg/3.67m/s | `STRIDE_FOLLOW_ON ()` | `U04->[31, 29](?m)` | 102 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(24->19)']` | `-` | 102 |
| 21 | 74.5deg/4.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 110 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(19->31)']` | `U04->[27, 22](?m)` | 110 |
| 22 | 72.5deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `-` | 122 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 122 |
| 23 | 75.2deg/3.7m/s | `STRIDE_FOLLOW_ON ()` | `U02->[21, 32](?m)` | 136 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U02->[27, 33](?m)` | 138 |
| 24 | 244.4deg/4.43m/s | `TRIVIAL_SINGLE_CANDIDATE (TRIVIAL_SINGLE_CANDIDATE)` | `-` | 148 | `OPTIMIZED ['WIND_SHIFT_TRIGGERED(d_ang=169.2,d_spd=0.73)', 'UNIT_AVAILABILITY_CHANGED', 'COMMITTED_ASSIGNMENT_RELEASED', 'ACTIVE_PERIMETER_CHANGED(30->34)']` | `U04->[22, 23](?m)` | 152 |
| 25 | 244.4deg/4.71m/s | `STRIDE_FOLLOW_ON ()` | `U04->[32, 28](?m)` | 164 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(34->39)']` | `-` | 170 |
| 26 | 248.4deg/4.47m/s | `STRIDE_FOLLOW_ON ()` | `-` | 189 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 194 |
| 27 | 251.0deg/3.97m/s | `STRIDE_FOLLOW_ON ()` | `-` | 207 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(41->54)']` | `U02->[26, 35](?m)` | 216 |
| 28 | 250.7deg/4.13m/s | `STRIDE_FOLLOW_ON ()` | `U02->[24, 36](?m)` | 225 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 233 |
| 29 | 254.0deg/4.28m/s | `STRIDE_FOLLOW_ON ()` | `-` | 241 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `U04->[19, 24](?m)` | 249 |
| 30 | 252.1deg/3.9m/s | `OPTIMIZED (CONTAINMENT_MARGINAL_IMPACT_OPTIMIZED)` | `U04->[25, 36](?m)` | 260 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 269 |
| 31 | 254.2deg/3.73m/s | `STRIDE_FOLLOW_ON ()` | `-` | 275 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 285 |
| 32 | 254.6deg/3.89m/s | `STRIDE_FOLLOW_ON ()` | `-` | 293 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 308 |
| 33 | 252.2deg/3.72m/s | `STRIDE_FOLLOW_ON ()` | `-` | 310 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 322 |
| 34 | 260.6deg/3.88m/s | `STRIDE_FOLLOW_ON ()` | `-` | 329 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(50->43)']` | `U04->[16, 27](?m)` | 341 |
| 35 | 254.3deg/3.67m/s | `STRIDE_FOLLOW_ON ()` | `-` | 341 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(43->49)']` | `-` | 353 |
| 36 | 259.6deg/3.59m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 355 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(49->37)']` | `-` | 367 |
| 37 | 256.1deg/3.54m/s | `STRIDE_FOLLOW_ON ()` | `-` | 373 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 385 |
| 38 | 257.1deg/3.06m/s | `STRIDE_FOLLOW_ON ()` | `-` | 386 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 396 |
| 39 | 257.7deg/3.46m/s | `STRIDE_FOLLOW_ON ()` | `-` | 400 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U04->[14, 25](?m)` | 408 |
| 40 | 257.2deg/3.46m/s | `STRIDE_FOLLOW_ON ()` | `-` | 414 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 423 |
| 41 | 254.4deg/3.13m/s | `STRIDE_FOLLOW_ON ()` | `-` | 424 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 434 |
| 42 | 252.3deg/3.17m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 437 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 447 |
| 43 | 255.8deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 452 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 458 |
| 44 | 251.4deg/3.2m/s | `STRIDE_FOLLOW_ON ()` | `-` | 467 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 472 |
| 45 | 248.9deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 474 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(27->32)']` | `-` | 479 |
| 46 | 245.9deg/2.96m/s | `STRIDE_FOLLOW_ON ()` | `-` | 492 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(32->28)']` | `-` | 497 |
| 47 | 242.9deg/2.91m/s | `STRIDE_FOLLOW_ON ()` | `-` | 497 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 503 |
| 48 | 246.2deg/3.05m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 506 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 513 |
| 49 | 242.0deg/3.09m/s | `STRIDE_FOLLOW_ON ()` | `-` | 516 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 525 |
| 50 | 241.2deg/3.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 534 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(27->31)']` | `-` | 545 |
| 51 | 240.3deg/3.13m/s | `STRIDE_FOLLOW_ON ()` | `-` | 539 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(31->38)']` | `-` | 550 |
| 52 | 237.6deg/3.1m/s | `STRIDE_FOLLOW_ON ()` | `-` | 542 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(38->27)']` | `-` | 556 |
| 53 | 236.8deg/2.93m/s | `STRIDE_FOLLOW_ON ()` | `-` | 553 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 569 |
| 54 | 236.4deg/3.06m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 560 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(25->22)']` | `-` | 578 |
| 55 | 234.8deg/3.24m/s | `STRIDE_FOLLOW_ON ()` | `-` | 573 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 592 |
| 56 | 233.7deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 579 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(23->27)']` | `-` | 598 |
| 57 | 231.5deg/3.52m/s | `STRIDE_FOLLOW_ON ()` | `-` | 590 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(27->20)']` | `-` | 610 |
| 58 | 234.8deg/3.25m/s | `STRIDE_FOLLOW_ON ()` | `-` | 597 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 617 |
| 59 | 232.2deg/3.76m/s | `STRIDE_FOLLOW_ON ()` | `-` | 603 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 627 |
| 60 | 232.8deg/3.43m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 609 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 633 |
| 61 | 234.6deg/3.61m/s | `STRIDE_FOLLOW_ON ()` | `-` | 620 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 646 |
| 62 | 234.1deg/3.57m/s | `STRIDE_FOLLOW_ON ()` | `-` | 629 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(18->22)']` | `-` | 653 |
| 63 | 233.6deg/3.76m/s | `STRIDE_FOLLOW_ON ()` | `-` | 634 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 659 |
| 64 | 236.5deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `-` | 642 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(24->21)']` | `-` | 672 |
| 65 | 234.7deg/3.88m/s | `STRIDE_FOLLOW_ON ()` | `-` | 655 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 684 |
| 66 | 234.4deg/3.82m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 660 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(21->26)']` | `-` | 691 |
| 67 | 236.5deg/4.17m/s | `STRIDE_FOLLOW_ON ()` | `-` | 672 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 704 |
| 68 | 241.8deg/4.03m/s | `STRIDE_FOLLOW_ON ()` | `-` | 678 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 712 |
| 69 | 239.4deg/4.38m/s | `STRIDE_FOLLOW_ON ()` | `-` | 688 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 726 |
| 70 | 243.0deg/4.44m/s | `STRIDE_FOLLOW_ON ()` | `-` | 701 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(23->31)']` | `-` | 737 |
| 71 | 243.7deg/4.62m/s | `STRIDE_FOLLOW_ON ()` | `-` | 709 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 746 |

## PHYSICS_180DEG_WIND_REVERSAL (`cp_step=10`, `horizon=32`, `digest=ckptfull_80b3e48ab50dbc1c183679f1`)

| Strategy | Affected | Burned | Supp | Rem Burn | Dispatches | Suppressions | Idle-Avail Steps | Mean ETA (m) | Travel (m) | Wasted Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_RiskAware_Static` | 432 | 381 | 10 | 41 | 10 | 10 | 5 | None | 8194.1 | 0.0 |
| `D_Strategic_Tactical_RH` | 435 | 382 | 10 | 43 | 10 | 10 | 4 | None | 8259.8 | 0.0 |
| `E_Adaptive_MultiAgent` | 440 | 388 | 10 | 42 | 10 | 10 | 4 | None | 9977.0 | 0.0 |

- First divergence `E vs D`: `{'step': 10, 'a_dispatches': [{'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_EAST', 'target': [33, 28], 'meta': {}}, {'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_WEST', 'target': [27, 27], 'meta': {}}], 'b_dispatches': [{'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_WEST', 'target': [27, 27], 'meta': {}}], 'a_affected_after': 52, 'b_affected_after': 52, 'a_burning_after': 27, 'b_burning_after': 27}`
- First divergence `E vs C`: `{'step': 10, 'a_dispatches': [{'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_EAST', 'target': [33, 28], 'meta': {}}, {'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_WEST', 'target': [27, 27], 'meta': {}}], 'b_dispatches': [{'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_WEST', 'target': [32, 22], 'meta': {}}, {'step': 10, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U_EAST', 'target': [34, 26], 'meta': {}}], 'a_affected_after': 52, 'b_affected_after': 52, 'a_burning_after': 27, 'b_burning_after': 26}`

### Step-by-Step Comparison (`D` vs `E`)

| Step | Wind | D Mode / Triggers | D Dispatches | D Aff | E Mode / Triggers | E Dispatches | E Aff |
|---:|---|---|---|---|---|---:|---|
| 10 | 90.0deg/9.0m/s | `OPTIMIZED (STRATEGIC_CORRIDOR_TIEBREAK)` | `U_WEST->[27, 27](?m)` | 52 | `OPTIMIZED ['INITIAL_DECISION']` | `U_EAST->[33, 28](?m); U_WEST->[27, 27](?m)` | 52 |
| 11 | 90.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_EAST->[32, 21](?m)` | 66 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(21->27)']` | `-` | 66 |
| 12 | 270.0deg/9.0m/s | `TRIVIAL_SINGLE_CANDIDATE (TRIVIAL_SINGLE_CANDIDATE)` | `-` | 73 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(27->34)', 'WIND_SHIFT_DEFERRED_NO_UNITS']` | `-` | 72 |
| 13 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 85 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(34->28)']` | `-` | 82 |
| 14 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_WEST->[33, 31](?m)` | 99 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(28->24)']` | `U_EAST->[34, 29](?m); U_WEST->[27, 30](?m)` | 96 |
| 15 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_EAST->[27, 31](?m)` | 116 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 113 |
| 16 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 133 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(26->36)']` | `-` | 130 |
| 17 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 154 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(36->43)']` | `U_EAST->[34, 32](?m); U_WEST->[27, 33](?m)` | 151 |
| 18 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_WEST->[32, 33](?m)` | 174 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 169 |
| 19 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_EAST->[22, 29](?m)` | 190 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 188 |
| 20 | 270.0deg/9.0m/s | `TRIVIAL_SINGLE_CANDIDATE (TRIVIAL_SINGLE_CANDIDATE)` | `-` | 217 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U_EAST->[27, 36](?m)` | 216 |
| 21 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_WEST->[34, 35](?m)` | 238 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U_WEST->[25, 35](?m)` | 239 |
| 22 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 261 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 260 |
| 23 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_EAST->[20, 35](?m)` | 284 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 284 |
| 24 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_WEST->[39, 32](?m)` | 301 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(57->64)']` | `U_EAST->[39, 32](?m); U_WEST->[19, 35](?m)` | 301 |
| 25 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 322 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(64->53)']` | `-` | 323 |
| 26 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 343 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 345 |
| 27 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `U_EAST->[19, 37](?m)` | 361 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 365 |
| 28 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 380 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 384 |
| 29 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 397 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 402 |
| 30 | 270.0deg/9.0m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 420 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 425 |
| 31 | 270.0deg/9.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 435 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 440 |

## RESOURCE_CONTAINMENT (`cp_step=12`, `horizon=72`, `digest=ckptfull_61ae5437abbbc16774696c16`)

| Strategy | Affected | Burned | Supp | Rem Burn | Dispatches | Suppressions | Idle-Avail Steps | Mean ETA (m) | Travel (m) | Wasted Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_RiskAware_Static` | 557 | 541 | 8 | 8 | 8 | 8 | 53 | None | 6711.3 | 0.0 |
| `D_Strategic_Tactical_RH` | 556 | 540 | 8 | 8 | 8 | 8 | 53 | None | 6694.1 | 0.0 |
| `E_Adaptive_MultiAgent` | 557 | 541 | 8 | 8 | 8 | 8 | 52 | None | 11564.0 | 0.0 |

- First divergence `E vs D`: `{'step': 18, 'a_dispatches': [{'step': 18, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U04', 'target': [43, 42], 'meta': {}}], 'b_dispatches': [], 'a_affected_after': 48, 'b_affected_after': 48, 'a_burning_after': 14, 'b_burning_after': 14}`
- First divergence `E vs C`: `{'step': 18, 'a_dispatches': [{'step': 18, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U04', 'target': [43, 42], 'meta': {}}], 'b_dispatches': [{'step': 18, 'type': 'ASSIGNMENT_CREATED', 'unit_id': 'U04', 'target': [45, 42], 'meta': {}}], 'a_affected_after': 48, 'b_affected_after': 48, 'a_burning_after': 14, 'b_burning_after': 14}`

### Step-by-Step Comparison (`D` vs `E`)

| Step | Wind | D Mode / Triggers | D Dispatches | D Aff | E Mode / Triggers | E Dispatches | E Aff |
|---:|---|---|---|---|---|---:|---|
| 12 | 75.6deg/4.21m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 21 | `OPTIMIZED ['INITIAL_DECISION']` | `-` | 21 |
| 13 | 74.7deg/4.1m/s | `STRIDE_FOLLOW_ON ()` | `U04->[44, 44](?m)` | 26 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(9->5)']` | `U04->[44, 44](?m)` | 26 |
| 14 | 72.7deg/4.19m/s | `STRIDE_FOLLOW_ON ()` | `U02->[17, 21](?m)` | 31 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(5->9)']` | `U02->[17, 21](?m)` | 31 |
| 15 | 74.7deg/4.21m/s | `STRIDE_FOLLOW_ON ()` | `-` | 33 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(9->11)']` | `-` | 33 |
| 16 | 72.3deg/4.38m/s | `STRIDE_FOLLOW_ON ()` | `-` | 36 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 36 |
| 17 | 75.1deg/4.16m/s | `STRIDE_FOLLOW_ON ()` | `-` | 43 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(12->9)']` | `-` | 43 |
| 18 | 74.3deg/4.29m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 48 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(9->12)']` | `U04->[43, 42](?m)` | 48 |
| 19 | 75.0deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `U04->[45, 42](?m)` | 55 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(12->14)']` | `-` | 54 |
| 20 | 75.0deg/3.67m/s | `STRIDE_FOLLOW_ON ()` | `U02->[15, 20](?m)` | 58 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(14->16)']` | `U02->[15, 20](?m)` | 57 |
| 21 | 74.5deg/4.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 67 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(16->12)']` | `-` | 67 |
| 22 | 72.5deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `-` | 78 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(12->17)']` | `-` | 78 |
| 23 | 75.2deg/3.7m/s | `STRIDE_FOLLOW_ON ()` | `-` | 87 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(17->24)']` | `U04->[24, 22](?m)` | 87 |
| 24 | 244.4deg/4.43m/s | `OPTIMIZED (STRATEGIC_CORRIDOR_TIEBREAK)` | `U02->[15, 22](?m); U04->[45, 41](?m)` | 100 | `OPTIMIZED ['WIND_SHIFT_TRIGGERED(d_ang=169.2,d_spd=0.73)', 'UNIT_AVAILABILITY_CHANGED']` | `U02->[15, 22](?m)` | 99 |
| 25 | 244.4deg/4.71m/s | `STRIDE_FOLLOW_ON ()` | `-` | 115 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(22->25)']` | `-` | 114 |
| 26 | 248.4deg/4.47m/s | `STRIDE_FOLLOW_ON ()` | `-` | 131 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(25->33)']` | `-` | 131 |
| 27 | 251.0deg/3.97m/s | `STRIDE_FOLLOW_ON ()` | `-` | 146 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(33->41)']` | `-` | 146 |
| 28 | 250.7deg/4.13m/s | `STRIDE_FOLLOW_ON ()` | `U02->[20, 27](?m)` | 165 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `U02->[24, 26](?m)` | 164 |
| 29 | 254.0deg/4.28m/s | `STRIDE_FOLLOW_ON ()` | `U04->[46, 40](?m)` | 183 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'ACTIVE_PERIMETER_CHANGED(40->46)']` | `U04->[24, 27](?m)` | 182 |
| 30 | 252.1deg/3.9m/s | `TRIVIAL_SINGLE_CANDIDATE (TRIVIAL_SINGLE_CANDIDATE)` | `-` | 196 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED', 'COMMITTED_TARGET_EXTINGUISHED_OR_BURNED']` | `-` | 195 |
| 31 | 254.2deg/3.73m/s | `STRIDE_FOLLOW_ON ()` | `-` | 213 | `OPTIMIZED ['COMMITTED_TARGET_EXTINGUISHED_OR_BURNED', 'ACTIVE_PERIMETER_CHANGED(44->38)']` | `-` | 214 |
| 32 | 254.6deg/3.89m/s | `STRIDE_FOLLOW_ON ()` | `-` | 226 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(38->48)']` | `-` | 227 |
| 33 | 252.2deg/3.72m/s | `STRIDE_FOLLOW_ON ()` | `-` | 245 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 246 |
| 34 | 260.6deg/3.88m/s | `STRIDE_FOLLOW_ON ()` | `-` | 255 | `OPTIMIZED ['UNIT_AVAILABILITY_CHANGED']` | `-` | 256 |
| 35 | 254.3deg/3.67m/s | `STRIDE_FOLLOW_ON ()` | `-` | 276 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(44->35)']` | `-` | 277 |
| 36 | 259.6deg/3.59m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 293 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(35->47)']` | `-` | 294 |
| 37 | 256.1deg/3.54m/s | `STRIDE_FOLLOW_ON ()` | `-` | 306 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 307 |
| 38 | 257.1deg/3.06m/s | `STRIDE_FOLLOW_ON ()` | `-` | 322 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 323 |
| 39 | 257.7deg/3.46m/s | `STRIDE_FOLLOW_ON ()` | `-` | 334 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(46->39)']` | `-` | 335 |
| 40 | 257.2deg/3.46m/s | `STRIDE_FOLLOW_ON ()` | `-` | 345 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 346 |
| 41 | 254.4deg/3.13m/s | `STRIDE_FOLLOW_ON ()` | `-` | 361 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 362 |
| 42 | 252.3deg/3.17m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 373 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 374 |
| 43 | 255.8deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 386 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 387 |
| 44 | 251.4deg/3.2m/s | `STRIDE_FOLLOW_ON ()` | `-` | 396 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 397 |
| 45 | 248.9deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 403 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(38->31)', 'PERIODIC_STRIDE_BOUNDARY']` | `-` | 404 |
| 46 | 245.9deg/2.96m/s | `STRIDE_FOLLOW_ON ()` | `-` | 415 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(31->26)']` | `-` | 416 |
| 47 | 242.9deg/2.91m/s | `STRIDE_FOLLOW_ON ()` | `-` | 423 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 424 |
| 48 | 246.2deg/3.05m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 432 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(27->23)']` | `-` | 433 |
| 49 | 242.0deg/3.09m/s | `STRIDE_FOLLOW_ON ()` | `-` | 443 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 444 |
| 50 | 241.2deg/3.0m/s | `STRIDE_FOLLOW_ON ()` | `-` | 448 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 449 |
| 51 | 240.3deg/3.13m/s | `STRIDE_FOLLOW_ON ()` | `-` | 452 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 453 |
| 52 | 237.6deg/3.1m/s | `STRIDE_FOLLOW_ON ()` | `-` | 459 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(22->16)']` | `-` | 460 |
| 53 | 236.8deg/2.93m/s | `STRIDE_FOLLOW_ON ()` | `-` | 470 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 471 |
| 54 | 236.4deg/3.06m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 476 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(15->20)']` | `-` | 477 |
| 55 | 234.8deg/3.24m/s | `STRIDE_FOLLOW_ON ()` | `-` | 478 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 479 |
| 56 | 233.7deg/3.07m/s | `STRIDE_FOLLOW_ON ()` | `-` | 486 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(19->16)']` | `-` | 487 |
| 57 | 231.5deg/3.52m/s | `STRIDE_FOLLOW_ON ()` | `-` | 493 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(16->13)']` | `-` | 494 |
| 58 | 234.8deg/3.25m/s | `STRIDE_FOLLOW_ON ()` | `-` | 497 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(13->15)']` | `-` | 498 |
| 59 | 232.2deg/3.76m/s | `STRIDE_FOLLOW_ON ()` | `-` | 503 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 504 |
| 60 | 232.8deg/3.43m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 508 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(15->13)']` | `-` | 509 |
| 61 | 234.6deg/3.61m/s | `STRIDE_FOLLOW_ON ()` | `-` | 513 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 514 |
| 62 | 234.1deg/3.57m/s | `STRIDE_FOLLOW_ON ()` | `-` | 516 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(14->11)']` | `-` | 517 |
| 63 | 233.6deg/3.76m/s | `STRIDE_FOLLOW_ON ()` | `-` | 521 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 522 |
| 64 | 236.5deg/3.83m/s | `STRIDE_FOLLOW_ON ()` | `-` | 528 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 529 |
| 65 | 234.7deg/3.88m/s | `STRIDE_FOLLOW_ON ()` | `-` | 531 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(11->13)']` | `-` | 532 |
| 66 | 234.4deg/3.82m/s | `OPTIMIZED (HOLD_NO_POSITIVE_MARGINAL_BENEFIT)` | `-` | 534 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(13->11)']` | `-` | 535 |
| 67 | 236.5deg/4.17m/s | `STRIDE_FOLLOW_ON ()` | `-` | 538 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(11->9)']` | `-` | 539 |
| 68 | 241.8deg/4.03m/s | `STRIDE_FOLLOW_ON ()` | `-` | 544 | `EXPLORATORY_RANKED ['HOLD_STEADY_WITHIN_STRIDE']` | `-` | 545 |
| 69 | 239.4deg/4.38m/s | `STRIDE_FOLLOW_ON ()` | `-` | 551 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(9->11)']` | `-` | 552 |
| 70 | 243.0deg/4.44m/s | `STRIDE_FOLLOW_ON ()` | `-` | 553 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(11->15)']` | `-` | 554 |
| 71 | 243.7deg/4.62m/s | `STRIDE_FOLLOW_ON ()` | `-` | 556 | `OPTIMIZED ['ACTIVE_PERIMETER_CHANGED(15->11)']` | `-` | 557 |

## HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS (Seeds 1001..1020)

- `C_RiskAware_Static` mean affected: **957.3** (mean dispatches=9.2, suppressions=7.9, travel=12305.4 m)
- `D_Strategic_Tactical_RH` mean affected: **957.1** (mean dispatches=9.7, suppressions=7.85, travel=13508.1 m)
- `E_Adaptive_MultiAgent` mean affected: **958.5** (mean dispatches=10.25, suppressions=7.2, travel=17034.3 m)
- Mean delta `E - D`: **+1.40** cells; `E - C`: **+1.20** cells

| Seed | C Aff | D Aff | E Aff | E-D | E-C | D Disp | E Disp | D Travel | E Travel | 1st Div Step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1001 | 944 | 941 | 945 | +4 | +1 | 10 | 8 | 15853.9 | 13361.0 | 8 |
| 1002 | 914 | 914 | 905 | -9 | -9 | 8 | 10 | 13792.4 | 16112.5 | 8 |
| 1003 | 1070 | 1074 | 1075 | +1 | +5 | 10 | 11 | 12598.3 | 19892.4 | 8 |
| 1004 | 1019 | 1017 | 1019 | +2 | +0 | 9 | 12 | 12464.0 | 17061.0 | 8 |
| 1005 | 965 | 965 | 965 | +0 | +0 | 8 | 10 | 15061.0 | 17126.7 | 8 |
| 1006 | 1004 | 1004 | 1006 | +2 | +2 | 11 | 8 | 14064.0 | 15136.8 | 8 |
| 1007 | 907 | 907 | 912 | +5 | +5 | 9 | 12 | 14243.9 | 19923.8 | 8 |
| 1008 | 964 | 963 | 964 | +1 | +0 | 9 | 12 | 12681.1 | 17719.6 | 8 |
| 1009 | 909 | 905 | 900 | -5 | -9 | 12 | 11 | 15940.9 | 16699.5 | 8 |
| 1010 | 911 | 911 | 917 | +6 | +6 | 10 | 9 | 14639.6 | 17643.9 | 8 |
| 1011 | 1003 | 1003 | 1004 | +1 | +1 | 10 | 10 | 13171.1 | 14663.9 | 8 |
| 1012 | 969 | 971 | 972 | +1 | +3 | 10 | 12 | 15032.5 | 19992.4 | 8 |
| 1013 | 965 | 964 | 963 | -1 | -2 | 10 | 9 | 10912.5 | 17775.2 | 8 |
| 1014 | 807 | 807 | 806 | -1 | -1 | 10 | 10 | 13081.1 | 16343.9 | 10 |
| 1015 | 1081 | 1082 | 1081 | -1 | +0 | 10 | 8 | 13386.9 | 13005.4 | 8 |
| 1016 | 810 | 810 | 810 | +0 | +0 | 9 | 11 | 15626.7 | 17268.1 | 8 |
| 1017 | 992 | 992 | 1003 | +11 | +11 | 9 | 11 | 9256.9 | 19502.4 | 8 |
| 1018 | 989 | 989 | 989 | +0 | +0 | 10 | 11 | 13422.5 | 19782.3 | 8 |
| 1019 | 951 | 951 | 954 | +3 | +3 | 10 | 10 | 12736.8 | 16135.3 | 10 |
| 1020 | 972 | 972 | 980 | +8 | +8 | 10 | 10 | 12195.3 | 15539.6 | 8 |

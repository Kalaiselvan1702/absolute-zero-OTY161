# Phase 10 Failure Root-Cause Audit & Baseline Profiler (`WOODLAND_BASELINE` & Benchmark Suite)

**Scope & Provenance Notice:** Read-only forensic audit of the live FIRELINE backend execution path (`src/fireline/api/catalogue.py`, `sessions.py`, `simulation/`, `agents/`, `optimization/`). All spread metrics, timing measurements, and ablations were reproduced directly via `SimulationSessionManager` using `seed=20261219`, `step_minutes=10`, `horizon_steps=72`, and `CALIBRATION_STATUS = UNCALIBRATED_REDUCED_ORDER_PHYSICS_INFORMED` (`protected_region_vuln_exposure: UNAVAILABLE`).

---

## 1. Executive Summary & Root-Cause Taxonomy

Under default live session settings (`checkpoint_step=12`, `horizon_steps=72`, `data/firefighting_units.csv`), **`WOODLAND_BASELINE` reaches Step 31 with only `1` burning cell remaining (`68–69 ha` affected) yet fails to extinguish**, regrowing to **`426.0 ha` (`rolling_horizon`)** and **`418.0 ha` (`adaptive_multi_agent`)** by Step 72—nearly indistinguishable from no intervention (**`462.0 ha`**, `no_new_dispatch`). `HIGH_WIND_SPREAD` (`718–746 ha` vs `751 ha` idle) and `RESOURCE_CONTAINMENT` (`556–557 ha` vs `558 ha` idle) fail identically; only `TERRAIN_BOUNDARIES` extinguishes (`232–263 ha`, because all 4 real-Ooty demo units can reach its single land component and fuel is fixed at `1.0 kg/m²`).

Forensic causal ablations prove that failed extinction in `WOODLAND_BASELINE` is **not a single bug**, nor is it caused by wasted partial suppression capacity (`0.0` wasted units in both `rolling_horizon` and `adaptive_multi_agent`): it is an **interaction of three distinct failure classes**:

| Failure Class | Mechanism in `WOODLAND_BASELINE` | Quantitative Evidence |
| :--- | :--- | :--- |
| **1. Scenario / Topology / Inventory Infeasibility** | **Water corridor isolates 54.3% of fleet capacity**: `synthetic_dev_v0_1` (`64×64`) splits into Component 1 (WEST, `1158` cells: `U01` `100` + `U03` `90` = `190` units) and Component 2 (EAST, `2811` cells, `2746` burnable: `U02` `85` + `U04` `75` = `160` units, plus **all** ignitions). After `4` solo suppressions each (`4 × 18.0 = 72.0`), `U02` and `U04` retain **`13.0`** and **`3.0`** stranded units (`< 18.0`), with `logistics_configured=False` (no refill, no depot mobilisation). | Even if `U02` and `U04` capacities are doubled (`170` / `150`, Ablation `B1`/`B2`), **both `rolling_horizon` (`330 ha`) and `adaptive_multi_agent` (`331 ha`) still fail** (`HORIZON_REACHED`), because `25–30 min` per-cell cooldown caps 2-unit East throughput at `~0.47 cells/step`. |
| **2. Operational / Policy Timing & Algorithmic Weaknesses** | **(a) `120 min` checkpoint hold-idle delay**: `sessions.py:981-983, 1049-1051` force `HoldIdleDispatchPolicy` for `step < checkpoint_step (12)`. During Steps `0–11`, `1` cell spreads to `6` burning cells. **(b) Rolling-horizon lookahead & stride myopia**: `rolling_horizon` (`8`-step lookahead, `6`-step stride with `RiskAwareDispatchPolicy` follow-on) fails even when all 4 units start on Component 2 (`A1`: `381 ha` affected), whereas `adaptive_multi_agent` extinguishes (`A2`: **`54 ha` at Step 31**). | Removing checkpoint hold (`cp=0`, Ablation) makes **both** `rolling_horizon` and `adaptive_multi_agent` extinguish at **Step 3 (`1.0 ha`, `0` burned)**—matching `nearest_feasible` (which runs from Step 0 and ignores `checkpoint_step`). Any `cp >= 1` (`cp=1..12`) causes `HORIZON_REACHED` (`240–439 ha`). |
| **3. Modeling / Contract & Classifier Gaps** | **(a) Flat indivisible suppression (`18.0` units/cell)** (`suppression.py:10, 39`): ignores fuel load (`0.029–2.007 kg/m²`), strands sub-18 remainders (`16.0` combined) while `allow_multi_unit_same_target=False` in `DispatchConfig` prevents pooling `13 + 3` (`16 < 18` here, though cooperative tasks exist in `operational_tasks.py`, they are inactive for sub-18 remainders). **(b) Terrain speed multipliers disabled** (`traversability.py:42`): ground units travel at constant flat `192–240 m/min` (`11.5–14.4 km/h`). **(c) Terminal status mislabeling**: at Step 31 when `U02`/`U04` are in cooldown and `U01`/`U03` are across water, `classify_incident_terminal_status` (`extinction_coordinator.py:782-795`) labels the incident `UNREACHABLE` instead of `RESOURCE_LIMITED`. | `wrap_legacy_unit_spec` (`resources.py:725-777`) leaves `water_tank_capacity_litres=None`, `litres_per_suppression_unit=None`, `crew_size=None`, and `logistics=None`. |

---

## 2. Reconstructed Live Execution Path

### 2.1 End-to-End API & Simulation Loop (`src/fireline/`)

```text
GET/POST /api/scenarios/{id} / create_session / execute_session
  └─ catalogue.py: get_scenario_spec() / ensure_loaded()
       ├─ synthetic_dev_v0_1 -> WOODLAND_BASELINE, HIGH_WIND_SPREAD, RESOURCE_CONTAINMENT
       │    units = data/firefighting_units.csv (U01..U04, ABSTRACT_LEGACY_UNIT, logistics=None)
       └─ real_ooty_public_v1 -> TERRAIN_BOUNDARIES
            units = _real_ooty_demo_units() (catalogue.py:134-140), fuel_policy=ABSTRACT_DEMO_FUEL (1.0 kg/m²)

sessions.py: execute_session() [L2185] -> loops horizon_steps (72) calling _advance_one_locked() [L931]
  │
  ├─ Pre-checkpoint gating (CRITICAL ASYMMETRY):
  │    ├─ nearest_feasible [L976-977]: dispatches from step 0 (NO checkpoint hold)
  │    ├─ adaptive_multi_agent [L981-983]: if step_idx < checkpoint_step -> HoldIdleDispatchPolicy()
  │    └─ rolling_horizon / rolling_horizon_fixed [L1049-1051]:
  │         if step_idx < checkpoint_step -> advance_checkpoint_one_step(..., HoldIdleDispatchPolicy())
  │
  ├─ Policy Dispatch Selection (step_idx >= checkpoint_step):
  │    ├─ rolling_horizon:
  │    │    ├─ Every stride (step_idx % 6 == 0, or wind_shift) -> _run_phase72_at_stage1() [L449]:
  │    │    │    1. project_causal_decision_checkpoint(CAUSAL_ONLY) [engine.py]
  │    │    │    2. assess_strategic_containment(horizon=18) [strategic.py:451] -> 18-step hold rollout + DAG attribution
  │    │    │    3. estimate_incident_resource_demand() [resource_demand.py:746]
  │    │    │    4. generate_candidate_plans(max_candidates=8, max_targets=8) [candidate_gen.py:380]
  │    │    │    5. evaluate_candidates(lookahead=8, NearestFeasible rollouts) [evaluator.py:136]
  │    │    │    6. select_containment_candidate() [rolling_horizon.py:669] -> explicit overrides or HOLD
  │    │    └─ Non-stride steps -> advance_checkpoint_one_step(..., RiskAwareDispatchPolicy()) [L1161]
  │    │         (or HoldIdleDispatchPolicy under rolling_horizon_fixed)
  │    └─ adaptive_multi_agent:
  │         └─ coordinate_extinction_step() [extinction_coordinator.py] on EVERY step >= checkpoint_step:
  │              evaluate_replan_triggers() -> assess_strategic_containment() -> operational_tasks ->
  │              resource_demand -> resource_assignment -> classify_incident_terminal_status()
  │
  └─ Single-Interval Physics & Agent Kernel: engine.py: _execute_single_interval() [L356]
       ├─ 1. controller.prepare_pre_dispatch() -> snapshots _units_in_cooldown_at_step_start
       ├─ 2. controller.execute_post_prepare_pre_spread() [L728]:
       │      ├─ policy.plan_dispatch() -> find_shortest_path / compute_single_source_routes [pathfinding.py:463]
       │      ├─ advance_agent_movement() [movement.py] -> sub-step continuous arrival at engagement_cell (dist <= 1 cell)
       │      └─ post-arrival suppress_windows -> resolve_cell_suppression_interval() [suppression.py]
       ├─ 3. spread_physics.py: propose_spread() [L1041] -> 8-neighbor MTT ROS (10m regional wind, slope, fuel, moisture)
       ├─ 4. fuel.py: integrate_interval_fuel_consumption() -> natural burnout takes precedence over suppression at t_burnout <= t_sup
       └─ 5. controller.step_post_spread() -> decrements cooldown ONLY for _units_in_cooldown_at_step_start [L1257-1290]
```

### 2.2 Key Architectural Invariants Affecting Outcomes
- **No suppression prior to physical arrival:** `controller.py:920-954` strictly splits an interval into `[step_start, arrival]` movement and `[arrival, step_end]` suppression (`UnitStatus.SUPPRESSING`), emitting `TARGET_SUPPRESSED` only once `cumulative_effort >= 18.0`.
- **Single-cell cooldown cycle:** `controller.py:242-265` calls `_release_target(..., enter_cooldown=True)` after every single `TARGET_SUPPRESSED` event, forcing the full `cooldown_duration_minutes` (`20–30 min`, spanning `2–3` 10-min intervals because `step_post_spread` only decrements units that started the step already in `COOLDOWN`, `controller.py:1257-1290`).
- **Lookahead vs follow-on mismatch (`rolling_horizon`):** `evaluator.py` evaluates `8`-step candidate rollouts using `NearestFeasibleDispatchPolicy` (`rolling_horizon.py:1302`), whereas live execution switches to `RiskAwareDispatchPolicy` on non-replan steps (`sessions.py:1161`).

---

## 3. Baseline Scenario Configs, Initial Fleet & Reproduced `H=72` Metrics

### 3.1 Scenario Parameters (`src/fireline/api/catalogue.py`, `seed=20261219`, `step_minutes=10`, `H=72`)

| Scenario ID | Dataset | Engine Scenario | `checkpoint_step` | `wind_shift_step` | `fuel_moisture_mult` | Ignitions `(row, col, step, int)` | Ignition Fuel / Burnout (`0.05 kg/m²/min`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `WOODLAND_BASELINE` | `synthetic_dev_v0_1` | `S01_SINGLE_IGNITION` | `12` (`120m`) | `None` | `1.00` | `(31,29)` @ step 0 (`1.0`) | `1.337 kg/m²`, `16.43%` MC, `26.7 min` |
| `HIGH_WIND_SPREAD` | `synthetic_dev_v0_1` | `S02_WIND_SHIFT` | `12` (`120m`) | `24` (`240m`) | `0.85` | `(25,30)` @ step 0 (`1.0`) | `1.434 kg/m²`, `19.00%` MC, `28.7 min` |
| `TERRAIN_BOUNDARIES` | `real_ooty_public_v1` | `None` | `18` (`180m`) | `None` | `1.00` (`1.0 kg/m²` demo) | `(42,8)` @ step 0 (`1.0`) | `1.000 kg/m²`, MC `None`, `20.0 min` |
| `RESOURCE_CONTAINMENT` | `synthetic_dev_v0_1` | `S04_MULTI_IGNITION_CORRECTED_DEMO` | `12` (`120m`) | `None` | `1.00` | `(20,19)` @ 0 (`1.0`), `(43,46)` @ 6 (`0.75`) | `1.406 kg/m²` (`28.1m`), `1.113 kg/m²` (`22.3m`) |

*Synthetic weather series (`synthetic_dev_v0_1`, 72 steps):* wind speed `2.91–4.71 m/s`; step 0: `3.85 m/s` from `66.8°` (`21.3°C`, RH `63.5%`); step 12: `4.21 m/s` from `75.6°` (`24.9°C`, RH `43.6%`); step 24 (shift): `4.43 m/s` from `244.4°` (`25.7°C`, RH `38.1%`); step 31: `3.73 m/s` from `254.2°`.
*Grid topology (`synthetic_dev_v0_1`, `64×64 = 4096` cells):* `3904` burnable, `192` non-burnable (`127` water `code=80`, `65` built-up `code=50`), `3969` static traversable (`0` cells with `slope > 45°`). Component 0 = `127` water cells; **Component 1 (WEST) = `1158` cells** (`U01`, `U03`); **Component 2 (EAST) = `2811` cells, `2746` burnable** (`U02`, `U04`, and **all** ignitions in all 3 synthetic scenarios). East burnable fuel load min/mean/max = `0.029 / 1.026 / 2.007 kg/m²` (`0.6 / 20.5 / 40.1 min` burnout), moisture min/mean/max = `11.66 / 19.83 / 30.71%`.

### 3.2 Initial Unit Fleet Specifications (`water_cap=None`, `logistics_configured=False`, `pkg=ABSTRACT_LEGACY_UNIT`)

| Unit | Synthetic Pos (Comp) | Synthetic Speed (`m/s` \| `m/min`) | Synthetic Cap / Rate (`u/min`) / Cooldown | Real-Ooty Pos (`TERRAIN_BOUNDARIES`) | Real-Ooty Speed / Cap / Rate / Cooldown |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `U01` | `(8, 8)` (Comp 1 WEST) | `4.0 m/s` \| `240.0 m/min` | `100.0` / `2.2` / `20.0 min` | `(12, 12)` | `3.8 m/s` (`228 m/min`) / `100` / `2.2` / `20m` |
| `U02` | `(8, 55)` (Comp 2 EAST) | `3.5 m/s` \| `210.0 m/min` | `85.0` / `2.0` / `25.0 min` | `(14, 50)` | `3.5 m/s` (`210 m/min`) / `85` / `2.0` / `25m` |
| `U03` | `(55, 9)` (Comp 1 WEST) | `3.8 m/s` \| `228.0 m/min` | `90.0` / `2.1` / `20.0 min` | `(54, 10)` | `3.6 m/s` (`216 m/min`) / `90` / `2.1` / `20m` |
| `U04` | `(55, 55)` (Comp 2 EAST, `lc=50`) | `3.2 m/s` \| `192.0 m/min` | `75.0` / `1.8` / `30.0 min` | `(52, 48)` | `3.4 m/s` (`204 m/min`) / `80` / `1.9` / `25m` |

### 3.3 Reproduced `H=72` Outcome Metrics at Steps `0, 31, 69, 72`

Values reported as `burning / burned / suppressed / affected (ha)`.

| Scenario | Policy | Step 0 | Step 31 | Step 69 | Step 72 (Final) | Completion Status | `eff_cap` / `wasted` (`cap_eff%`) | `travel_m` | Replans / OptSteps / Rollouts |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`WOODLAND_BASELINE`** | `rolling_horizon` | `1/0/0/1` | `1/60/8/69` | `30/355/8/393` | **`29/389/8/426`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `10371.1` | `10 / 10 / 28` |
| `WOODLAND_BASELINE` | `adaptive_multi_agent` | `1/0/0/1` | `1/59/8/68` | `36/336/8/380` | **`37/373/8/418`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `10329.6` | `39 / 39 / 0` |
| `WOODLAND_BASELINE` | `nearest_feasible` | `1/0/0/1` | *done @ Step 2* | *done @ Step 2* | **`0/0/1/1`** (Step 3) | `EXTINGUISHED_NO_ACTIVE_FIRE` | `18.0 / 0.0 (100.0%)` | `3411.3` | `0 / 0 / 0` |
| `WOODLAND_BASELINE` | `no_new_dispatch` | `1/0/0/1` | `10/76/0/86` | `23/412/0/435` | **`25/437/0/462`** | `HORIZON_REACHED` | `0.0 / 0.0 (N/A)` | `0.0` | `0 / 0 / 0` |
| **`HIGH_WIND_SPREAD`** | `rolling_horizon` | `1/0/0/1` | `47/204/7/258` | `23/658/8/689` | **`25/685/8/718`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `8964.0` | `10 / 10 / 32` |
| `HIGH_WIND_SPREAD` | `adaptive_multi_agent` | `1/0/0/1` | `51/212/6/269` | `23/681/8/712` | **`27/711/8/746`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `11417.0` | `39 / 39 / 0` |
| `HIGH_WIND_SPREAD` | `nearest_feasible` | `1/0/0/1` | *done early* | *done early* | **`0/0/1/1`** | `EXTINGUISHED_NO_ACTIVE_FIRE` | `18.0 / 0.0 (100.0%)` | `3062.7` | `0 / 0 / 0` |
| `HIGH_WIND_SPREAD` | `no_new_dispatch` | `1/0/0/1` | `54/222/0/276` | `23/690/0/713` | **`29/722/0/751`** | `HORIZON_REACHED` | `0.0 / 0.0 (N/A)` | `0.0` | `0 / 0 / 0` |
| **`TERRAIN_BOUNDARIES`** | `rolling_horizon` | `1/0/0/1` | `15/179/6/200` | *done @ Step 50* | **`0/220/12/232`** (Step 50) | `EXTINGUISHED_NO_ACTIVE_FIRE` | `216.0 / 0.0 (100.0%)` | `11274.0` | `6 / 6 / 21` |
| `TERRAIN_BOUNDARIES` | `adaptive_multi_agent` | `1/0/0/1` | `15/178/7/200` | *done @ Step 62* | **`0/250/13/263`** (Step 62) | `EXTINGUISHED_NO_ACTIVE_FIRE` | `234.0 / 0.0 (100.0%)` | `12688.2` | `30 / 30 / 0` |
| `TERRAIN_BOUNDARIES` | `nearest_feasible` | `1/0/0/1` | `15/99/12/126` | *done @ Step 64* | **`0/194/15/209`** (Step 64) | `EXTINGUISHED_NO_ACTIVE_FIRE` | `270.0 / 85.0 (76.1%)` | `20357.0` | `0 / 0 / 0` |
| `TERRAIN_BOUNDARIES` | `no_new_dispatch` | `1/0/0/1` | `17/187/0/204` | `12/383/0/395` | **`26/405/0/431`** | `HORIZON_REACHED` | `0.0 / 0.0 (N/A)` | `0.0` | `0 / 0 / 0` |
| **`RESOURCE_CONTAINMENT`** | `rolling_horizon` | `1/0/0/1` | `39/149/8/196` | `11/525/8/544` | **`8/540/8/556`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `6611.3` | `10 / 10 / 24` |
| `RESOURCE_CONTAINMENT` | `adaptive_multi_agent` | `1/0/0/1` | `38/149/8/195` | `11/526/8/545` | **`8/541/8/557`** | `HORIZON_REACHED` | `144.0 / 0.0 (100.0%)` | `11564.0` | `41 / 41 / 0` |
| `RESOURCE_CONTAINMENT` | `nearest_feasible` | `1/0/0/1` | *done early* | *done early* | **`0/0/2/2`** | `EXTINGUISHED_NO_ACTIVE_FIRE` | `36.0 / 0.0 (100.0%)` | `5387.0` | `0 / 0 / 0` |
| `RESOURCE_CONTAINMENT` | `no_new_dispatch` | `1/0/0/1` | `40/161/0/201` | `11/535/0/546` | **`8/550/0/558`** | `HORIZON_REACHED` | `0.0 / 0.0 (N/A)` | `0.0` | `0 / 0 / 0` |

*Additional `WOODLAND_BASELINE` comparison bundle policies (`H=72`):*
- `rolling_horizon_fixed`: Step 31 `78.0 ha`, Step 69 `371.0 ha`, Step 72 `20/366/8/394`, `eff_cap=144.0`, **`wasted_cap=16.0`**, `travel=11329.6 m` (`HORIZON_REACHED`).
- `risk_aware_dispatch`: Step 31 `79.0 ha`, Step 69 `408.0 ha`, Step 72 `24/402/8/434`, `eff_cap=144.0`, `wasted=0.0`, `travel=9536.8 m` (`HORIZON_REACHED`).
- `dispatch_from_checkpoint`: Step 31 `85.0 ha`, Step 69 `435.0 ha`, Step 72 `25/430/7/462`, `eff_cap=126.0`, **`wasted_cap=34.0`**, `travel=8671.1 m` (`HORIZON_REACHED`).

---

## 4. Chronological Unit-by-Unit Trace (`WOODLAND_BASELINE`, `seed=20261219`)

### 4.1 `nearest_feasible` (Pre-checkpoint control baseline — Immediate Dispatch)
- **Step 0 (`t=0.0m`):** Ignition `(31,29)` (`1.337 kg/m²`, natural burnout `26.7 min`). `U01/U03` blocked across water; `U02@(8,55)` immediately assigned to `(31,29)` via engagement cell `(30,30)` (`eta=16.2441 min`, `dist=3411.27 m`), departs Step 0.
- **Step 1 (`t=16.2m`):** `U02` arrives at `(30,30)` (`10.5 min` before `(31,29)`'s `26.7 min` burnout), begins `SUPPRESSING` at `2.0 u/min` (`7.6` units applied by `20.0m`).
- **Step 2 (`t=25.2m`):** `U02` reaches `18.0/18.0` effort on `(31,29)` at `t=25.2m` (`1.5m` prior to natural burnout), `TARGET_SUPPRESSED`, enters `25.0m` cooldown. **Fire extinguished (`0/0/1/1`, Step 3 terminal check).**

### 4.2 `rolling_horizon` (Live Default Strategy)

| Step (`t`) | Incident State (`burn/burned/sup/aff`) | `U01` (`(8,8)`, WEST) & `U03` (`(55,9)`, WEST) | `U02` (`(8,55)`, EAST, `85.0`, `2.0/m`, `cd=25m`) | `U04` (`(55,55)`, EAST, `75.0`, `1.8/m`, `cd=30m`) |
| :--- | :--- | :--- | :--- | :--- |
| **0–11** (`0–110m`) | `1/0/0/1` -> `6` burning at step 12 entry | Forced `HoldIdle` (`step < 12`) | Forced `HoldIdle` (`step < 12`); `U02` sits idle `120 min` while `3411 m` travel is only `16.2m` | Forced `HoldIdle` (`step < 12`) |
| **12** (`120.0m`) | `6` -> `9` burning | `NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL` (`water` isolation) | **RH Replan #1 (`rollouts=8`, `marg_saved=1.0 ha`)**: assigned `tgt=(33,26)`, `eng=(33,27)`, `eta=18.26m` (`CANDIDATE_GEN_FEASIBLE`) | Assigned `tgt=(34,26)`, `eng=(35,26)`, `eta=19.42m` (`CANDIDATE_GEN_FEASIBLE`) |
| **13–14** (`138–149m`) | Growing (`9` -> `10`) | Idle (unreachable) | Arrives `(33,27)` at `138.3m`; suppresses `(33,26)` at **`147.3m`** (`cap=67.0`, `sup=1`, `cd=25m`) | Arrives `(35,26)` at `139.4m`; suppresses `(34,26)` at **`149.4m`** (`cap=57.0`, `sup=1`, `cd=30m`) |
| **15–17** (`150–180m`) | Unattended growth (`12` burning by Step 18 entry) | Idle (unreachable) | `COOLDOWN` (`150–180m`), completes at `180.0m` | `COOLDOWN` (`150–180m`), completes at `180.0m` |
| **18–19** (`180–194m`) | `12` -> `10` | Idle (unreachable) | **RH Replan #2 (`rollouts=8`, `marg_saved=4.0 ha`)**: assigned `(30,28)` (`eng=(31,27)`, `eta=0.95m`); arrives `181.0m`; suppresses **`190.0m`** (`cap=49.0`, `sup=2`, `cd=25m`) | Assigned `(30,24)` (`eng=(29,24)`, `eta=4.17m`); arrives `184.2m`; suppresses **`194.2m`** (`cap=39.0`, `sup=2`, `cd=30m`) |
| **20–21** (`200–220m`) | `11` burning | Idle (unreachable) | `COOLDOWN` completes `220.0m` | `COOLDOWN` through `230.0m` |
| **22–24** (`220–242.8m`) | `11` -> `7` burning, `46` burned | Idle (unreachable) | **Stride follow-on `RiskAware`**: assigned `(29,24)` (`eng=(30,25)`, `eta=1.15m`, `score=0.992`), suppresses **`230.1m`** (`cap=31.0`, `sup=3`, `cd=25m` -> completes `270m`) | Cooldown ends `230.0m`; `RiskAware` assigns `(34,22)` (`eng=(34,23)`, `eta=2.82m`, `score=0.648`), suppresses **`242.8m`** (`cap=21.0`, `sup=3`, `cd=30m` -> completes `280m`) |
| **24** (`240m`) | Wind shifts `75.6° -> 244.4°` (`4.43 m/s`) | — | **RH Replan #3** (`rollouts=0`): both East units in cooldown, `dispatches=[]` | In cooldown |
| **27–30** (`270–292m`) | `5` -> `3` burning (`57` burned) | Idle (unreachable) | `RiskAware` assigns `(37,27)` (`eng=(36,26)`, `eta=3.05m`), suppresses **`282.1m`** (`cap=13.0/85.0`, `sup=4`, `cd=25m`) | `RiskAware` assigns `(31,20)` (`eng=(31,21)`, `eta=1.99m`), suppresses **`292.0m`** (`cap=3.0/75.0`, `sup=4`, `cd=30m`) |
| **31** (`310.0m`) | **`1/60/8/69` (`1` burning cell left)** | `AVAIL` `100.0` / `90.0` (blocked) | **`COOLDOWN` (`cd=5.0m`, `cap=13.0 < 18.0`)** | **`COOLDOWN` (`cd=20.0m`, `cap=3.0 < 18.0`)** |
| **32–72** (`320–720m`) | Regrowth: `1` -> `2` (`32`) -> `5` (`33`) -> `30` (`69`) -> **`29/389/8/426`** | Idle (unreachable) | `AVAIL` at `320m` with **`13.0` stranded units** -> `BURNOUT_INFEASIBLE`; zero dispatches steps `32–71`; RH steps `36..66` emit `HOLD_NO_POSITIVE_MARGINAL_BENEFIT` (`rollouts=2` each) | `AVAIL` at `330m` with **`3.0` stranded units** -> `BURNOUT_INFEASIBLE`; stationary at `(31,21)` |

### 4.3 `adaptive_multi_agent` Difference Trace (`WOODLAND_BASELINE`)
- **Steps 0–21:** Identical dispatch outcomes at Steps 12 (`(33,26)`, `(34,26)`) and 18 (`(30,28)`, `(30,24)`), though `coordinate_extinction_step` runs replanning checks almost every step (`39` replans vs `10`).
- **Steps 22–29:** At Step 22 `U02` takes `HEAD_FIRE (29,24)` (`score=74.939`, suppresses `230.1m`); at Step 23 `U04` diverges from `rolling_horizon` to `CHOKEPOINT_PROTECTION (37,26)` (`score=22.446`, suppresses `243.9m`); at Step 27 `U02` takes `(30,23)` (`279.5m`, `cap=13.0`, `sup=4`); at Step 28 `U04` takes `(29,23)` (`293.6m`, `cap=3.0`, `sup=4`).
- **Step 31:** Reaches **`1/59/8/68`** with `U02@(30,24) AVAIL (cap=13.0)` and `U04@(30,23) COOLDOWN (cap=3.0, cd=20.0)`. Both units remain stranded at `13.0` and `3.0` (`< 18.0`); fire regrows to `36/336/8/380` (Step 69) and **`37/373/8/418`** (Step 72).

---

## 5. Causal Ablation Matrix (`WOODLAND_BASELINE`, `seed=20261219`, `H=72`)

### 5.1 Checkpoint Delay Sweep (`checkpoint_step` Varied)
| `checkpoint_step` | `rolling_horizon` Outcome (`burned / sup / aff`) | `adaptive_multi_agent` Outcome (`burned / sup / aff`) |
| :---: | :--- | :--- |
| **`0` (`0 min`)** | **`EXTINGUISHED` @ Step 3 (`0 / 1 / 1`)** | **`EXTINGUISHED` @ Step 3 (`0 / 1 / 1`)** |
| `1` (`10 min`) | `HORIZON_REACHED` @ 72 (`377 / 7 / 411`) | `HORIZON_REACHED` @ 72 (`373 / 8 / 418`) |
| `2` (`20 min`) | `HORIZON_REACHED` @ 72 (`211 / 7 / 240`) | `HORIZON_REACHED` @ 72 (`373 / 8 / 418`) |
| `3` (`30 min`) | `HORIZON_REACHED` @ 72 (`360 / 7 / 387`) | `HORIZON_REACHED` @ 72 (`373 / 8 / 418`) |
| `6` (`60 min`) | `HORIZON_REACHED` @ 72 (`379 / 6 / 411`) | `HORIZON_REACHED` @ 72 (`373 / 8 / 418`) |
| `12` (`120 min`, default) | `HORIZON_REACHED` @ 72 (`389 / 8 / 426` session; `403 / 6 / 439` alt config) | `HORIZON_REACHED` @ 72 (`373 / 8 / 418`) |

*Note on `cp=1`:* `(31,29)` burns out at `26.74m`; holding idle for `10m` delays `U02` arrival to `26.24m`, leaving `0.50m` (`1.0` unit effort) before burnout—too late to stop first-step spread to neighbors or finish suppression before burnout.

### 5.2 Topology vs. Capacity Decoupling (`cp=12`, `H=72`) & Extended Burnout (`H=576`)
| Experiment | Configuration Change | Outcome (`steps`, `burn / burned / sup / aff`) | Diagnosis Proven |
| :--- | :--- | :--- | :--- |
| **`A1`** (`rolling_horizon`) | `U01` & `U03` moved onto East Component 2 (orig caps `100/85/90/75`) | **`HORIZON_REACHED` (72, `20 / 343 / 18 / 381`)** | **Pure algorithmic failure of `rolling_horizon`**: sufficient fleet exists on East (`17–18` suppressions sufficient), yet 8-step lookahead + `RiskAware` stride fails. |
| **`A2`** (`adaptive_multi_agent`) | `U01` & `U03` moved onto East Component 2 (orig caps `100/85/90/75`) | **`EXTINGUISHED_NO_ACTIVE_FIRE` (Step 31, `0 / 37 / 17 / 54`)** | Proves **topology trap (water separation of `U01/U03`) + `rolling_horizon` myopia** jointly block extinction; with all 4 units East, AMA achieves full extinction cleanly at Step 31. |
| **`B1`** (`rolling_horizon`) | Original positions (`U01/U03` West), **2× East capacities** (`U02=170`, `U04=150`) | **`HORIZON_REACHED` (72, `25 / 288 / 17 / 330`)** | Proves **total capacity is NOT the sole bottleneck**: even with double East capacity (`320` vs `160`), `2`-unit `25–30 min` per-cell cooldown limits rate too severely to catch the front. |
| **`B2`** (`adaptive_multi_agent`) | Original positions (`U01/U03` West), **2× East capacities** (`U02=170`, `U04=150`) | **`HORIZON_REACHED` (72, `32 / 282 / 17 / 331`)** | Confirms **concurrency / cooldown rate bottleneck** independently of optimization quality. |
| **`H=576` Idle** (`CONTINUE_SYNTHETIC`) | `no_new_dispatch` with synthetic weather extended past 72 steps | **`EXTINGUISHED_NO_ACTIVE_FIRE` (Step 175, `0 / 1521 / 0 / 1521`)** | Proves the physical simulation CAN burn out completely once active fronts hit boundaries / unburnable / burned interior. (`H=288` with strict `H=72` weather stops at `WEATHER_INPUT_EXHAUSTED` at Step 72.) |

---

## 6. Quantitative Answers to the 17 Forensic Questions (`#145`)

### 1. Is the initial fleet insufficient?
**Verdict: Conditional YES for the default West/East split after `cp=12`; NO if all 4 units are reachable or if dispatched at `cp=0`.**
- **Quantitative evidence:** Nominal total capacity is `350.0` units (`19` solo suppressions at `18.0/cell`), **but `U01 (100)` + `U03 (90)` = `190.0` units (`54.3%`) are trapped on WEST Component 1** across a `127`-cell `code=80` water barrier (`synthetic_dev_v0_1`). Only `U02 (85)` + `U04 (75)` = `160.0` usable units (`8` complete solo suppressions max: `4 + 4`) operate on EAST Component 2. In `A2` (`cp=12`, all 4 units East), `17` suppressions (`306` units) extinguish the fire at Step 31 (`54 ha`). In `B1`/`B2` (2× East capacity `320`, only 2 East units), both policies still fail (`330–331 ha`) because `2` units with `25–30 min` per-cell cooldowns cannot exceed `~0.47 cells/step`.
- **Code refs:** `data/firefighting_units.csv:1-5`; `src/fireline/agents/suppression.py:10`; `src/fireline/agents/traversability.py:42-48`.

### 2. Is detection late?
**Verdict: Detection at `t=0` is instantaneous, but policy action is artificially delayed `120 min` (`180 min` in Ooty) by `checkpoint_step` gating.**
- **Quantitative evidence:** Step 0 immediately registers burning ignition `(31,29)` (`step=0`). However, `sessions.py` forces `HoldIdleDispatchPolicy` before `checkpoint_step=12` (`120 min` in `WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `RESOURCE_CONTAINMENT`; `18` = `180 min` in `TERRAIN_BOUNDARIES`). By Step 12, `WOODLAND_BASELINE` has already grown from `1` cell (`1.337 kg/m²`, `26.7 min` burnout) to `6` burning cells across `2` fronts (`req_cap=108.0` vs `1` cell / `18.0` at Step 0).
- **Code refs:** `src/fireline/api/catalogue.py:375-463`; `src/fireline/api/sessions.py:981-983` (`adaptive_multi_agent`), `1049-1051` (`rolling_horizon`), `1164-1166` (`dispatch_from_checkpoint`) vs `976-977` (`nearest_feasible`, no gate).

### 3. Are decisions made only after the fire has already spread?
**Verdict: YES for all optimized/adaptive policies (`cp=12`), whereas `nearest_feasible` dispatches at Step 0.**
- **Quantitative evidence:** Under `nearest_feasible`, `U02` receives `ASSIGNMENT_CREATED` at `step=0, t=0.0m` (`eta=16.24m`), arrives `138.3m` earlier (`t=16.2m`), and extinguishes `(31,29)` at `step=2, t=25.2m` (`0` cells burned). Under `rolling_horizon` and `adaptive_multi_agent`, `0` dispatches occur during Steps `0–11`; Step 12 (`t=120m`) executes only after `6` cells are already burning and fire has crossed `2` flanks. Even `cp=1` (`10 min` delay) raises final affected area from `1 ha` to `411–418 ha`.
- **Code refs:** `src/fireline/api/sessions.py:976-983, 1049-1051, 1164-1166`; `src/fireline/simulation/engine.py:2422` (`advance_checkpoint_one_step`).

### 4. Does the optimiser understand future fire-front movement?
**Verdict: Partially (`18`-step hold-idle DAG + `8`-step rollouts), but `rolling_horizon` exhibits severe short-horizon myopia and evaluation/execution mismatch.**
- **Quantitative evidence:**
  1. `assess_strategic_containment` (`strategic.py:451`) runs an `18`-step no-intervention (`HoldIdle`) rollout (`sessions.py:101`) to build a directional spread DAG (`downstream_spread_area`). This captures unobstructed spread well.
  2. However, `rolling_horizon` (`evaluator.py:136`) scores candidate dispatches over only **`8` steps** (`_DEFAULT_RH_LOOKAHEAD_STEPS=8`, `sessions.py:98`) using **`NearestFeasibleDispatchPolicy` inside rollouts** (`rolling_horizon.py:1302`), while live execution uses **`RiskAwareDispatchPolicy`** on the `5` non-replan steps of each `6`-step stride (`sessions.py:1161`).
  3. At Steps `36..66` (`WOODLAND_BASELINE`), `rolling_horizon` logs `HOLD_NO_POSITIVE_MARGINAL_BENEFIT` (`marg_saved_ha=0.0`, `rollouts=2` because East units are stranded), and in Ablation `A1` (`4` East units), `rolling_horizon` fails (`381 ha`) where `adaptive_multi_agent` (strategic + tactical per-step task allocation) extinguishes (`54 ha`). Neither explicitly plans multi-step containment line closure (`firebreak` completion).
- **Code refs:** `src/fireline/api/sessions.py:97-101, 449-580, 1161`; `src/fireline/optimization/strategic.py:349-451`; `src/fireline/optimization/rolling_horizon.py:669-767, 1244-1302`; `src/fireline/optimization/evaluator.py:136`.

### 5. Are resources positioned poorly?
**Verdict: YES—severely (`54.3%` of fleet capacity is structurally isolated behind water).**
- **Quantitative evidence:** In `synthetic_dev_v0_1`, the `127`-cell water corridor disconnects WEST Component 1 (`U01@(8,8)` cap `100`, `U03@(55,9)` cap `90`) from EAST Component 2 (`U02@(8,55)` cap `85`, `U04@(55,55)` cap `75`). All ignitions in `WOODLAND_BASELINE (31,29)`, `HIGH_WIND_SPREAD (25,30)`, and `RESOURCE_CONTAINMENT (20,19; 43,46)` lie in Component 2. Additionally, `U04@(55,55)` spawns on a non-burnable built-up cell (`lc=50`, traversable). `U01` and `U03` remain at `(8,8)` and `(55,9)` with `0.0 m` traveled across all `72` steps in all 3 synthetic scenarios.
- **Code refs:** `data/firefighting_units.csv:1-5`; `src/fireline/agents/traversability.py:42-48, 187-240`.

### 6. Are travel estimates realistic?
**Verdict: NO—terrain and slope travel penalties are disabled by default, making travel speed unrealistically uniform (`11.5–14.4 km/h` straight octile).**
- **Quantitative evidence:** `TraversabilityPolicy` defines `slope_penalty_per_deg = 0.02` (`traversability.py:43`), **but defaults `enable_terrain_cost_multipliers: bool = False`** (`traversability.py:42`). Both `build_traversability_grid` (`traversability.py:187, 212`) and `pathfinding.py:130, 275` apply multiplier `1.0` to all unblocked cells. Thus `U01–U04` move across wildland forests and steep terrain at flat speeds `192–240 m/min` (`3.2–4.0 m/s`), reaching `(31,29)` from `3411 m` away in `16.24 min`. ETA estimates in `pathfinding` match the actual engine `movement.py` speed (`0` discrepancy between planned ETA and arrival time, e.g. `18.26m -> t=138.3m`), so estimates are *internally consistent* with the engine, yet *physically optimistic* for wildland terrain.
- **Code refs:** `src/fireline/agents/traversability.py:42-48, 187, 212`; `src/fireline/agents/pathfinding.py:119-145, 275, 463`; `src/fireline/agents/movement.py:1-161`.

### 7. Are units idle despite useful tasks existing?
**Verdict: YES in three distinct regimes: (i) forced `0–11` hold-idle, (ii) `U01/U03` water-locked while un-redeployed, and (iii) post-Step-30 stranded units (`13.0`/`3.0` remaining) unable to work solo or pool.**
- **Quantitative evidence:**
  - Steps `0–11`: `U02` and `U04` sit idle for `120 min` despite valid ignition `(31,29)` and `16.2m` ETA.
  - Steps `0–72`: `U01` (`100`) and `U03` (`90`) emit `NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL` every decision step while `21–36` East tasks exist.
  - Steps `32–72`: `U02` (`13.0` cap) and `U04` (`3.0` cap) revert to `AVAILABLE` at `320m`/`330m` and sit idle for `390–400 min` while `1–42` active burning cells spread, because every single burning cell demands `18.0` effort (`BURNOUT_INFEASIBLE` / `NO_BURNOUT_FEASIBLE_OR_CAPACITY_MATCHED_TASK`) and `DispatchConfig` sets `allow_multi_unit_same_target=False` (`dispatch.py:42`) (even though `13+3=16 < 18` here, cooperative partial progress or multi-unit pooling is blocked in `RiskAware` / `rolling_horizon`).
- **Code refs:** `src/fireline/api/sessions.py:981-983, 1049-1051`; `src/fireline/agents/dispatch.py:39-47, 617-637`; `src/fireline/agents/suppression.py:10`.

### 8. Does suppression begin before physical arrival?
**Verdict: NO — physical arrival invariant is strictly enforced.**
- **Quantitative evidence:** Every dispatch trace (`nearest_feasible`, `rolling_horizon`, `adaptive_multi_agent`) follows `ASSIGNMENT_CREATED -> MOVEMENT_STARTED -> AGENT_ARRIVED -> SUPPRESSION_STARTED -> TARGET_SUPPRESSED`. For example, `U02` departs at `t=120.0m`, arrives `(33,27)` at `t=138.3m`, suppresses only during the remaining `1.7m` of Step 13 (`3.4` units) plus `7.3m` of Step 14 (`14.6` units), reaching `18.0` at `t=147.3m`.
- **Code refs:** `src/fireline/agents/controller.py:920-954`; `src/fireline/agents/movement.py:1-161`.

### 9. Are resource capacities incorrectly calibrated?
**Verdict: YES — both unit capacities and cell effort thresholds are uncalibrated abstract constants (`ABSTRACT_LEGACY_UNIT`), and `18.0` flat effort per cell causes fatal remainder stranding.**
- **Quantitative evidence:**
  - Every `100m×100m` (`1.0 ha`) cell requires exactly **`DEFAULT_BASE_EFFORT_THRESHOLD_UNITS = 18.0`** regardless of fuel load (`0.029` to `2.007 kg/m²` in East Component 2), because `fuel_effort_scale_units_per_kg_m2 = 0.0` (`suppression.py:10, 27-44`).
  - Unit capacities in `data/firefighting_units.csv` (`100, 85, 90, 75`) are not integer multiples of `18.0` (`85 = 4×18 + 13`; `75 = 4×18 + 3`), permanently stranding `13.0 + 3.0 = 16.0` capacity (`10.0%` of East capacity) at Step 30 with `0` partial mitigation allowed when `is_solo_action_burnout_feasible` gates dispatch (`dispatch.py:617-637`).
  - `wrap_legacy_unit_spec` (`resources.py:725-777`) leaves `water_tank_capacity_litres=None`, `litres_per_suppression_unit=None`, `max_fireline_intensity_kw_per_m=None`, and `crew_size=None`.
- **Code refs:** `src/fireline/agents/suppression.py:10, 27-44`; `src/fireline/contracts/resources.py:725-777`; `src/fireline/agents/dispatch.py:617-637`.

### 10. Does water consumption match actual application?
**Verdict: NOT ACTIVE on all default scenarios (`water_cap=None`, `lpu=None`)—water accounting is completely bypassed unless typed logistics units are supplied.**
- **Quantitative evidence:** In `controller.py:988-1002`, water consumption executes `next_water_rem = max(0.0, float(next_water_rem) - cap_used * lpu)` only when both `remaining_water_litres` and `litres_per_suppression_unit` are non-`None`. For all 4 default scenarios (`synthetic_dev_v0_1` & `real_ooty_public_v1`), `wrap_legacy_unit_spec` sets both to `None`, so water never limits or tracks suppression (`water_litres_demand_estimate=None` in `resource_demand`).
- **Code refs:** `src/fireline/agents/controller.py:988-1002`; `src/fireline/contracts/resources.py:725-777`.

### 11. Are cooldowns excessive or insufficiently modelled?
**Verdict: Excessive per-cell recovery trigger AND discrete step-quantized penalty (`2–3` full steps per single cell).**
- **Quantitative evidence:**
  - `controller.py:242-265` triggers the full `cooldown_duration_minutes` (`20–30 min`) after **every single cell suppressed (`18.0` units = `9–10 min` work)** rather than accumulating fatigue continuously across work time.
  - Because `step_post_spread` (`controller.py:1257-1290`) only decrements `cooldown_remaining_minutes` for units in `_units_in_cooldown_at_step_start` (checked at step start), a `TARGET_SUPPRESSED` event at `t=147.3m` (`U02`, `25m` cooldown) locks `U02` for the remainder of Step 14 (`2.7m`) PLUS 3 full ticks (`15, 16, 17`: `30m`), becoming available only at `t=180.0m` (`32.7 min` total wall downtime for `9.0 min` of suppression!). Similarly `U04` (`30m` cooldown, e.g. `149.4m -> 180.0m` or `242.8m -> 280.0m` = `37.2 min` downtime).
  - Ablation `B1`/`B2` (2× East capacity, same cooldowns) still fails (`330–331 ha`), proving per-cell cooldown downtime is a first-order throughput bottleneck.
- **Code refs:** `src/fireline/agents/controller.py:242-265, 1257-1290`.

### 12. Is replenishment available and correctly scheduled?
**Verdict: NO — replenishment is completely absent (`logistics_configured=False`) in all 4 curated scenarios.**
- **Quantitative evidence:** Although `agents/logistics.py` and `optimization/logistics_scheduler.py` implement depot mobilisation and water refill when a `LogisticsConfig` is attached, `catalogue.py` configures `logistics=None` across `WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `TERRAIN_BOUNDARIES`, and `RESOURCE_CONTAINMENT`. Consequently `U02` (`13.0` remaining at Step 30) and `U04` (`3.0` remaining at Step 30) can never refill capacity or water, leaving `U02`/`U04` permanently useless from Step 31 to Step 72.
- **Code refs:** `src/fireline/api/catalogue.py:375-463`; `src/fireline/agents/logistics.py`; `src/fireline/optimization/logistics_scheduler.py`.

### 13. Does the system identify when new resources are required?
**Verdict: Diagnostic layer (`resource_demand.py`) YES; `extinction_coordinator` Step-31 terminal classification has an ordering bug (`UNREACHABLE` masks `RESOURCE_LIMITED`).**
- **Quantitative evidence:**
  - `estimate_incident_resource_demand` (`resource_demand.py:746`) accurately identifies deficits on `WOODLAND_BASELINE` / `rolling_horizon`:
    - Step 12: `req_units=6`, `req_cap=108.0`, `deployable=['U02','U04'] (160.0)`, `unavail={'U01','U03': UNREACHABLE_ALL_TARGETS_WATER_OR_TERRAIN_BLOCKED}`, `shortfall_units=4` (`CONCURRENT_WORKLOAD_DEFICIT_4_ABSTRACT_UNITS`), `extinction_feasible=False`.
    - Step 31: `req_units=1`, `req_cap=18.0`, `deployable=[]`, `shortfall_units=1`, `shortfall_cap=18.0` (`2_UNIT(S)_ON_COOLDOWN`, `2_UNIT(S)_UNREACHABLE...`, `SUPPRESSION_CAPACITY_DEFICIT_18.0_UNITS`).
    - Step 69 / 72: `req_units=21` (`378.0`) / `28` (`504.0`), `shortfall_cap=378.0` / `504.0`.
  - **Defect in `extinction_coordinator.py:782-795`:** At Step 31 (`1` burning cell on Component 2), `classify_incident_terminal_status` checks `has_unreachable_reason and usable_or_pipeline == 0` **before** resource/cooldown depletion, misclassifying the incident as `terminal=UNREACHABLE ("Active fire is isolated behind water/terrain barriers")` even though `U02` & `U04` are on Component 2 and already suppressed `8` cells there!
- **Code refs:** `src/fireline/optimization/resource_demand.py:746-1771`; `src/fireline/optimization/extinction_coordinator.py:692-835 (esp. 782-795)`.

### 14. Does mobilisation happen early enough?
**Verdict: NO — depot mobilisation is not configured (`logistics_configured=False`), and active fleet dispatch is delayed 120–180 min by `checkpoint_step`.**
- **Quantitative evidence:** Zero external reinforcements can mobilise in any curated scenario (`recommended_deployment_count` from demand diagnostics is advisory only, not wired into depot reinforcement spawning without `logistics` setup). Existing fleet mobilisation waits until `step=12` (`120 min`) for `rolling_horizon`/`adaptive_multi_agent` vs `step=0` (`0 min`) for `nearest_feasible`.
- **Code refs:** `src/fireline/api/catalogue.py:375-463`; `src/fireline/api/sessions.py:981-983, 1049-1051`; `src/fireline/agents/logistics.py`.

### 15. Are task assignments stale or duplicated?
**Verdict: Not duplicated or stale (`0.0` wasted capacity in RH & AMA), because burnout-feasibility checks and single-unit locks prevent mid-burnout overlap; however, high-churn `REPLAN_HELD_STEADY` / `NO_COMPATIBLE_BENEFICIAL_RESOURCE_AVAILABLE` events spam logs.**
- **Quantitative evidence:**
  - `WOODLAND_BASELINE` (`rolling_horizon` & `adaptive_multi_agent`) records **`0.0` wasted capacity (`100.0%` capacity efficiency)** across all `8` suppressions (`144.0/144.0`). `nearest_feasible` wastes `85.0` units ONLY in `TERRAIN_BOUNDARIES` (`270.0` effective / `355.0` consumed = `76.1%`) because it lacks burnout-feasibility filtering (`is_solo_action_burnout_feasible`, `dispatch.py:617-637`), and `dispatch_from_checkpoint` wastes `34.0` units (`WOODLAND_BASELINE`).
  - Conversely, `controller` / `extinction_coordinator` emits `1004` (`rolling_horizon`) and `731` (`adaptive_multi_agent`) agent events dominated by repeated per-step `ASSIGNMENT_REJECTED` (`NO_FEASIBLE_ROUTE_OR_ENGAGEMENT_CELL`, `NO_COMPATIBLE_BENEFICIAL_RESOURCE_AVAILABLE`, `BURNOUT_INFEASIBLE`). In `adaptive_multi_agent`, `replan_triggers` fires on `39/60` steps (`65%`) primarily on `ACTIVE_PERIMETER_CHANGED` / `UNIT_AVAILABILITY_CHANGED` even when zero deployable units exist (`Steps 31–71`).
- **Code refs:** `src/fireline/agents/dispatch.py:39-47, 617-637`; `src/fireline/optimization/extinction_coordinator.py:523-568` (`evaluate_replan_triggers`).

### 16. Does the algorithm optimise containment while ignoring extinction?
**Verdict: YES for `rolling_horizon` (and partially `objectives.py` / `ranking.py`); `adaptive_multi_agent` prioritizes extinction tasks but lacks cooperative sub-threshold rescue or logistics.**
- **Quantitative evidence:**
  - `ranking.py:94-169` (`objectives.py`) ranks policies lexicographically: `asset_exposure` (inactive when `UNAVAILABLE`) -> **`new_ignited_area_ha`** -> `non_containment_rate` + `restricted_containment_time_minutes` -> **`final_active_burning_area_ha`** (Tier 4!) -> `operational_costs`.
  - `rolling_horizon.py:669-767` (`select_containment_candidate`) minimizes `8`-step `new_ignited_area_ha` and breaks ties with strategic downstream spread, falling back to **`HOLD_NO_POSITIVE_MARGINAL_BENEFIT`** whenever `new_ignited_area_ha` isn't strictly improved within `8` steps (`rolling_horizon.py:732-748`). In `WOODLAND_BASELINE` Step 24–30, `rolling_horizon` issues `dispatches=[]` on stride steps while greedy `RiskAware` handles Steps 22–28; in Ablation `A1` (`4` units on East, `cp=12`), `rolling_horizon` fails (`381 ha`) while `adaptive_multi_agent` (`coordinate_extinction_step`) reaches `EXTINGUISHED` at Step 31 (`54 ha`).
  - Furthermore, `classify_incident_terminal_status` (`extinction_coordinator.py:750-775`) treats `CONTAINED` (0 reachable unburned) separately from `EXTINGUISHED` (0 burning).
- **Code refs:** `src/fireline/optimization/ranking.py:94-169`; `src/fireline/optimization/rolling_horizon.py:669-767`; `src/fireline/optimization/extinction_coordinator.py:692-835, 978-1294`.

### 17. Is the physical simulation capable of burning out under the current conditions?
**Verdict: YES — fuel conservation and natural burnout strictly operate, and an idle fire burns itself out once its front exhausts contiguous fuel.**
- **Quantitative evidence:**
  - `fuel.py:259-279` enforces `t_burnout = t_ign + fuel_remaining / 0.05` and prioritizes `BURNED` whenever `t_burnout <= min(t_end, t_sup) + 1e-12`. At `WOODLAND_BASELINE` ignition `(31,29)` (`1.337 kg/m²`), single-cell burnout occurs at `26.74 min`; across East Component 2, cell burnouts range `0.6–40.1 min` (`mean=20.5 min`).
  - Under `H=72` (`720 min`), fire still has `2,315–2,322` reachable unburned East cells left (`ext_coordinator` Step 72), so it stops only at `HORIZON_REACHED`. Under extended horizon `H=576` (`CONTINUE_SYNTHETIC` weather, `no_new_dispatch`), the fire **self-extinguishes (`EXTINGUISHED_NO_ACTIVE_FIRE`) at Step 175 (`1750 min`) after burning `1521` cells (`1521.0 ha`)** as fronts hit map edges and `code=80/50` barriers.
- **Code refs:** `src/fireline/simulation/fuel.py:259-279`; `src/fireline/simulation/state.py:118-126`; `src/fireline/simulation/spread_physics.py:725-726` (`PERSIST_PAST_BOUNDARY`, `allow_substep_chaining=True`).

---

## 7. Baseline Runtime, CPU, Coordination & Memory Profiling (`WOODLAND_BASELINE`, `H=72`)

### 7.1 Uninstrumented Wall-Clock Timing (`time.perf_counter`, `1` session run each)

| Workload / Policy | Create (`ms`) | Execute (`ms`) | Total Wall (`ms`) | Replans / Decisions |
| :--- | :---: | :---: | :---: | :---: |
| `nearest_feasible` (extinguishes Step 3) | `8.1` | `39.7` | **`47.9`** | `0` |
| `risk_aware_dispatch` | `8.5` | `41.8` | **`50.4`** | `0` |
| `no_new_dispatch` | `7.9` | `435.6` | **`443.5`** | `0` |
| `dispatch_from_checkpoint` | `12.2` | `1106.0` | **`1118.2`** | `0` |
| `rolling_horizon_fixed` | `9.5` | `2354.1` | **`2363.6`** | `10` |
| `rolling_horizon` | `8.1` | `2829.0` | **`2837.1`** | `10` (`28` rollouts) |
| `adaptive_multi_agent` | `9.7` | `3807.1` | **`3816.8`** | `60` calls (`39` replans) |
| `get_scenario_bundle` (all 6 comparison runs) | — | — | **`11274.4`** | `6` policies combined |

### 7.2 `cProfile` CPU Hotspot Breakdown (No `tracemalloc` Distortion)

1. **`rolling_horizon` (`WOODLAND_BASELINE`, `H=72`, `5045.9 ms` wall, `4.965 s` CPU):**
   - `_run_phase72_at_stage1`: **`2.249 s` (`45.0%`)** — dominates total budget via `10` stride calls (`8` candidate evaluations × `8`-step lookahead rollouts = `28` `run_simulation_from_checkpoint` invocations).
   - `pathfinding.py:463` (`compute_single_source_routes`, Dijkstra over `64×64` grid): **`2.060 s` (`41.5%`, `207` calls)** — recomputed redundantly inside rollouts, candidate generation, demand estimation, and live dispatch!
   - `evaluator.py:136` (`evaluate_candidates`): **`1.612 s` (`32.5%`)**.
   - `candidate_gen.py:380` (`generate_candidate_plans`): **`0.565 s` (`11.4%`)**.
   - `strategic.py:451` (`assess_strategic_containment`): **`0.561 s` (`11.3%`)**.
   - `resource_demand.py:746` (`estimate_incident_resource_demand`): **`0.545 s` (`11.0%`)**.
2. **`adaptive_multi_agent` (`WOODLAND_BASELINE`, `H=72`, `5831.4 ms` wall, `5.758 s` CPU):**
   - `extinction_coordinator.py` (`coordinate_extinction_step`): **`5.108 s` (`88.7%`, `60` calls)**.
   - `strategic.py:451` (`assess_strategic_containment`): **`2.192 s` (`38.1%`, `39` calls)** — **re-runs an 18-step forward spread rollout `39` separate times** on nearly every step after Step 12, even when `U02`/`U04` have `< 18.0` remaining capacity (`Steps 31–71`)!
   - `pathfinding.py:463` (`compute_single_source_routes`): **`1.620 s` (`28.1%`, `176` calls)**.
   - `resource_demand.py:746`: **`1.548 s` (`26.9%`, `39` calls)**.
   - `extinction_coordinator.py:692` (`classify_incident_terminal_status`): **`0.608 s` (`10.6%`, `61` calls)**.
   - `resource_assignment.py` (`assign_resources_to_tasks`): **`0.510 s` (`8.9%`, `39` calls)**.

### 7.3 Stdlib `profile_pipeline.py` Memory & Call-Volume Profile (`cProfile` + `tracemalloc`)
- **`strategic` baseline (`cp=12` only):** `WALL_MS=907.9`, `MEM_CURRENT_MB=0.36`, `MEM_PEAK_MB=4.36` (`113,041` calls; `propose_spread` `30` calls `0.445s`).
- **`rolling_horizon` (`H=72`):** `WALL_MS=69421.5` (inflated by `tracemalloc` per-dict tracking across `6,974,877` calls), **`MEM_CURRENT_MB=5.28`, `MEM_PEAK_MB=11.63`**.
  - Top retained allocations: `src/fireline/agents/contracts.py:143–149` (`AgentEvent` records: **`2,681 KiB` across ~20,365 objects** — event log spam on rejections), `src/fireline/agents/pathfinding.py:566, 577–578, 596` (`~1,047 KiB` route dicts/grids), `src/fireline/agents/dispatch.py:378` (`139 KiB`).
- **Complexity note:** Recomputing Dijkstra (`O(V log V)`, `V=4096`) `176–207` times and re-simulating `18`-step strategic rollouts `39` times scales linearly with horizon (`O(H · R · V log V)` for `R` replans), even when static traversability components and unit positions (`U01..U04` stationary after Step 30) have not changed. Static component reachability is `O(V)` once per scenario, and static Dijkstra distance maps from idle unit coordinates could be memoized across steps.

---

## 8. Actionable Recommendations for Workstreams B–G

1. **Workstream B (Scenario / Topology / Calibration Audit & Baseline Integrity):**
   - Treat `synthetic_dev_v0_1` (`U01/U03` across water from East ignitions) and `cp=12` (`120 min` hold) as an **explicitly separated resource-isolated scenario** rather than silently tuning physics or teleporting units. If evaluating optimizer skill independently of the West/East water trap or checkpoint hold, use paired comparison matrices (`cp=0` vs `cp=12`, and component-reachable fleet variants `A1/A2`), preserving `WOODLAND_BASELINE` immutable for regression.
2. **Workstream C (Suppression, Cooldown, Terrain Travel & Logistics Calibration):**
   - Model suppression effort proportionally to local fuel load/intensity (`fuel_effort_scale_units_per_kg_m2`) or support multi-unit/cooperative partial work so sub-`18.0` remainders (`13.0 + 3.0`) are never needlessly stranded when cooperative effort suffices.
   - Replace per-cell full-cooldown reset (`_release_target -> enter_cooldown`) with accumulated continuous work-fatigue cooldowns (or shift-based duty cycles), and audit `step_post_spread` off-by-one quantization (`25m` becoming `32.7m` real wall downtime).
   - Wire `enable_terrain_cost_multipliers` and realistic `water_tank_capacity_litres` / `logistics` replenishment cleanly where scenarios configure them.
3. **Workstream D (Algorithmic Containment & Extinction Optimization — `rolling_horizon` & `adaptive_multi_agent`):**
   - Fix `rolling_horizon`'s Ablation `A1` failure (`381 ha` vs AMA `54 ha`): eliminate the rollout/execution policy mismatch (`NearestFeasible` inside 8-step lookahead vs `RiskAware` live follow-on), increase or adapt lookahead / incorporate perimeter-closure & extinction progress terms (`final_active_burning_area_ha` / spread-rate reduction) rather than purely short-term `new_ignited_area_ha` tie-breaking that falls back to `HOLD_NO_POSITIVE_MARGINAL_BENEFIT`.
   - Early-exit `adaptive_multi_agent` replan triggers (`evaluate_replan_triggers`) when zero units are capable of completing *any* solo or cooperative task (e.g., all reachable units `< min_task_effort` and no replenishment exists), avoiding `28+` useless `39`-step strategic rollouts.
4. **Workstream E (Terminal Classification & Diagnostics):**
   - Fix `classify_incident_terminal_status` (`extinction_coordinator.py:782-795`) ordering: check reachable fleet capacity/cooldown depletion **before** emitting `UNREACHABLE` when a component actually has previously engaged units (`U02/U04` exhausted on Component 2), so Step 31 reports `RESOURCE_LIMITED` rather than falsely claiming the fire is behind water barriers.
5. **Workstream F (Performance & Memory Optimization):**
   - Memoize static single-source Dijkstra / component reachability keyed on `(static_topology_hash, source_cell)` (`traversability` is invariant when `enable_terrain_cost_multipliers=False` and fire avoidance only rejects burning cells at target/path check) to eliminate most of the **`1.62–2.06 s` (`28–42%` CPU)** `compute_single_source_routes` bottleneck.
   - Deduplicate or throttle repeated `ASSIGNMENT_REJECTED` event emissions (`2.68 MB` peak in `contracts.py:143-149`) and cache unchanged `assess_strategic_containment` rollouts when no dispatch changed the fire state since the previous `HoldIdle` projection.
6. **Workstream G (API / Frontend Provenance & Honesty):**
   - Surface `shortfall` / `UNREACHABLE` vs `RESOURCE_LIMITED` vs `cp=12` pre-checkpoint hold gating explicitly in session metrics so UI users see *why* `WOODLAND_BASELINE` (`U01/U03` isolated, `U02/U04` depleted at `13/3`) failed after Step 31 rather than assuming optimizer inactivity.

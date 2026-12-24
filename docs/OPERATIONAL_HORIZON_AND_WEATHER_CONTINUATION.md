# FIRELINE Phase 8 — Operational Horizon Extension, Weather Continuity, and Verified Extinction Validation

## 1. Executive Summary & Scientific Integrity Statement

Phase 8 extends FIRELINE beyond the fixed `72`-step (`12 h` at `10 min/step`) window via bounded operational horizons, explicit multi-category weather continuity, causal forecast masking, resumable checkpoint continuation, complete 8-state terminal incident classification, and empirical Phase 7 vs. Phase 7.3 vs. Phase 8 benchmark/profiling validation.

**Explicit Scientific Boundaries:**
- **No fabricated environmental forcing:** Phase 8 rejects missing, `NaN`, infinite, or `-999` weather inputs cleanly and never silently extrapolates the last observed wind/weather record past available coverage.
- **No automatic synthetic continuation on real Ooty terrain:** `real_ooty_public_v1` / `TERRAIN_BOUNDARIES` strictly rejects `CONTINUE_SYNTHETIC` (`is_real_dataset=True` + `SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET`) unless a synthetic experiment opt-in (`allow_on_real_dataset=True`) is supplied explicitly.
- **No operational certification or real-world Ooty claims:** All extended-horizon (`H=120`, `H=144`) forecast and seeded synthetic continuation benchmarks test algorithmic horizon continuity and physics/optimization behaviour on uncalibrated software models (`asset exposure = UNAVAILABLE`, `calibration_status = uncalibrated`).
- **No unlimited loops:** Every horizon configuration enforces bounded integer limits (`1 <= horizon_steps <= max_operational_horizon_steps <= HARD_MAX_OPERATIONAL_HORIZON_STEPS = 1440`).

---

## 2. Weather Provenance & Input Contracts (`src/fireline/contracts/weather_continuity.py`, `src/fireline/data/weather_continuity.py`)

### 2.1 Three Explicit Weather Categories (`WeatherInputCategory`)

| Category | Contract Class | Required Timing & Provenance Metadata | Synthetic Status |
|---|---|---|---|
| `OBSERVED` | `ObservedWeatherRecord` | `valid_step`, optional `observation_step`, `observation_time_utc`, `valid_interval_start_min`, `valid_interval_end_min`, `source`, `spatial_coverage`, `variables_available`, `quality_flag`, `missing_variables` | Rejects synthetic provenance/source labels (`is_synthetic=False`) |
| `FORECAST` | `ForecastWeatherRecord` | `forecast_id`, `issue_step`, `valid_step >= issue_step`, computed `lead_steps = valid_step - issue_step`, `issue_time_utc`, `valid_time_utc`, `source`, `uncertainty_wind_speed_std`, `uncertainty_wind_dir_std_deg`, `uncertainty_note` | Forecast uncertainty explicitly attached |
| `SYNTHETIC_FUTURE` | `SyntheticWeatherConfig` | Explicit `seed`, `start_step`, `initial_wind_speed_m_s`, `initial_wind_direction_from_deg`, `wind_speed_drift_std_m_s`, `wind_dir_drift_std_deg`, `shift_schedule`, `uncertainty_note`, `allow_on_real_dataset=False` default | Always marked `is_synthetic=True` (`allow_on_real_dataset=False` default) |

### 2.2 Forecast Causality & Precedence Rules (`resolve_weather_for_step`, `project_causal_weather_timeline`)

When `causal_only=True` at decision step $k = \text{decision\_step}$:
1. `OBSERVED`: eligible only when `valid_step <= k`. Future observations (`valid_step > k`) are strictly stripped by `project_causal_weather_timeline`.
2. `FORECAST`: eligible only when `issue_step <= k` and `valid_step >= step`. Future-issued forecasts (`issue_step > k`) are strictly stripped; when multiple causal forecasts cover the same `valid_step`, the latest causal issuance (`max(issue_step)`) takes precedence.
3. Precedence order (`WeatherContinuationPolicy`):
   - `CONTINUE_OBSERVED`: uses valid observed record for `step`, otherwise pauses with `WeatherMissingReport`.
   - `CONTINUE_FORECAST`: uses valid observed record, else latest causal valid forecast, else pauses.
   - `CONTINUE_SYNTHETIC`: uses valid observed, else valid causal forecast, else `generate_synthetic_weather_step(...)` (blocked on `is_real_dataset=True` unless `allow_on_real_dataset=True`).
   - `PAUSE_WEATHER_UNAVAILABLE`: halts cleanly whenever observed records do not cover `step`.

### 2.3 Missing / Sentinel Handling (`validate_weather_variables`)

- Wind (`wind_speed_m_s`, `wind_direction_from_deg`) is validated strictly: rejects `None`, `NaN`, `±Inf`, values `<= -900` (such as `-999` sentinels), negative speeds, and directions outside finite bounds.
- Humidity (`[0, 100]%`) and temperature (`> -100°C` and `< 100°C`) are checked whenever `require_humidity=True` / `require_temperature=True` (configured via `SimulationConfig`, `WeatherTimeline`, or `OperationalHorizonConfig`).
- Missing/invalid weather produces `WeatherResolutionStatus.WEATHER_INPUT_EXHAUSTED` with a structured `WeatherMissingReport` (`step`, `elapsed_start_min`, `elapsed_end_min`, `missing_variables`, `reason_code`, `detail`, `attempted_policies`) rather than silent clipping or zero substitution.
- `WeatherTimeline.timeline_digest` computes a deterministic SHA-256 hash across observed records, forecast records, synthetic config, policy, and requirement flags so per-step coordinator triggers detect live weather timeline updates.

---

## 3. Bounded Operational Horizon Lifecycle & Resumability (`src/fireline/simulation/horizon.py`, `src/fireline/simulation/engine.py`)

### 3.1 Configuration & Hard Bounds
- `HARD_MAX_OPERATIONAL_HORIZON_STEPS = 1440` (`src/fireline/simulation/state.py`), corresponding to 240 hours (10 days) at `10 min/step`.
- `SimulationConfig` adds `max_operational_horizon_steps: int = 288`, `weather_continuation_policy: WeatherContinuationPolicy | None = None`, `require_humidity_input: bool = False`, `require_temperature_input: bool = False`, `strict_weather_continuity: bool = False`.
- `OperationalHorizonConfig` enforces `1 <= initial_horizon_steps <= max_operational_horizon_steps <= HARD_MAX_OPERATIONAL_HORIZON_STEPS`.

### 3.2 State Preservation Across Extensions & Pauses
- `extend_checkpoint_horizon(checkpoint, *, new_horizon_steps=..., additional_steps=..., max_operational_horizon_steps=..., additional_ignitions=())`:
  - Accepts only `POST_STEP` factual (`causal_mode != CausalMode.CAUSAL_ONLY`) checkpoints.
  - Refuses to revive simulations already terminated with `CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE` (and no active fire, persisting fronts, or remaining scheduled ignitions).
  - Preserves 100% of simulation state without replaying from step 0: `current_state` (burnable/burned/burning/suppressed cells, fuel arrays, suppression effort), `spread_model_snapshot` (spotting history, persisting fronts, arrival times), `rng_bit_generator_type`/`rng_state` (sequential + step-indexed CRN seed), `pending_ignitions_by_step` (plus optional `additional_ignitions` validation), `controller_snapshot` (unit locations, water levels, cooldowns, recovery timers, accumulated travel/capacity), and `logistics_manager` (depots, water sources, routes, in-transit mobilisation state).
- `resume_weather_paused_checkpoint(checkpoint, dataset, *, weather_timeline, ...)`:
  - Validates `checkpoint.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED`, verifies via `resolve_weather_for_step` that valid forcing now exists at `checkpoint.next_step_index`, clears `weather_missing_report`, unpauses `completed=False`, and allows clean continuation from exact step $k$.
- `run_operational_horizon(...)`:
  - Supports both plain dispatch policies and closed-loop `RollingHorizonConfig` (including `adaptive_multi_agent_mode=True` carrying `CoordinatorStepContext` and `ResourceDemandAssessment` seamlessly across pauses/extensions).
  - Stops safely on `CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE`, `CompletionReason.WEATHER_INPUT_EXHAUSTED`, or `CompletionReason.HORIZON_REACHED` (`effective_horizon_limit`).

---

## 4. Causal Optimization & Complete Terminal State Semantics

### 4.1 Causal Weather Propagation Across All Planning Layers
- `engine.py`: `_resolve_interval_weather(..., decision_step=start_step, causal_only=causal_only)` enforces causal weather masking inside counterfactual `run_simulation_from_checkpoint(..., causal_only=True)` rollouts and stops lookahead cleanly on weather exhaustion instead of crashing with `MISSING_WIND_INPUT`.
- `strategic.py`: `assess_strategic_containment` / `_project_one_hold_trajectory` resolves interval weather with `causal_only=True, decision_step=start_step` across its multi-step HoldIdle projection.
- `resource_demand.py`, `operational_tasks.py`, `extinction_coordinator.py`, `evaluator.py`, `rolling_horizon.py`: all thread `weather_timeline` causally, with `rolling_horizon.py` and `sessions.py` clamping lookahead length to `max(1, causal_cov.contiguous_horizon_steps)` via `summarize_weather_coverage(..., requested_horizon_steps=step_k + eff_lookahead, decision_step=step_k, causal_only=True)`, and `objectives.py` mapping lookahead `CompletionReason.WEATHER_INPUT_EXHAUSTED` cleanly to `ContainmentStatus.NOT_DETERMINABLE`.

### 4.2 Eight-State `IncidentTerminalStatus` Precedence (`classify_incident_terminal_status`)
`src/fireline/optimization/extinction_coordinator.py` classifies incidents into 8 non-conflated terminal/active states:
1. `EXTINGUISHED`: `burning_cnt == 0`, no persisting fronts, no known future scheduled ignitions -> `extinction_verified=True`.
2. `WEATHER_INPUT_EXHAUSTED`: prioritized whenever `checkpoint.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED` (even if topologically contained or at initial horizon) -> `extinction_verified=False`.
3. `CONTAINED`: zero reachable unburned fuel cells across diagonal-safe Moore-8 spread with active interior fire/fronts (`extinction_verified=False`).
4. `HORIZON_REACHED`: bounded horizon limit reached with remaining uncontained active fire/fuel.
5. `UNSAFE_TO_ATTACK`: all necessary tasks exceed crew safety/intensity or burnout limits.
6. `UNREACHABLE`: active fire isolated behind permanent water or terrain barriers for all available units/depots.
7. `RESOURCE_LIMITED`: zero deliverable capacity/usable pipeline against active demand; triggers `RESOURCE_LIMITED_HOLD_UNTIL_WAKEUP` in `evaluate_replan_triggers` to suppress futile stride/perimeter replans until a capability/state wakeup arrives (`DEPOT_UNIT_ARRIVED`, `REFILL_COMPLETED`, `RECOVERY_COMPLETED`, `UNIT_AVAILABILITY_CHANGED`, `WIND_SHIFT_TRIGGERED`, `SPOT_IGNITION_TRIGGERED`, `REALIZED_IGNITION_DETECTED`, `WEATHER_TIMELINE_UPDATED`, etc.).
8. `ACTIVE`: incident actively suppressed/tracked with viable resources remaining.

---

## 5. Phase 7 Empirical Gap Analysis (§13 Investigation)

Empirical step-by-step tracing (`benchmarks/adaptive_extinction_experiments/analyze_phase7_gap.py` -> `results/phase7_gap_analysis.{json,md}`) comparing `C_RiskAware_Static`, `D_Strategic_Tactical_RH`, and `E_Adaptive_MultiAgent` from identical `POST_STEP` checkpoints identified three specific reasons `E_Adaptive_MultiAgent` trails `D_Strategic_Tactical_RH` in several scenarios:

| Scenario & Setup | C (`RiskAware`) Aff | D (`WindTriggered_RH`) Aff | E (`Adaptive_MultiAgent`) Aff | Travel (`D` -> `E`) | Observed Mechanism Behind Gap |
|---|---:|---:|---:|---:|---|
| `HIGH_WIND_SPREAD` (`cp=12`, `H=72`) | `751` | `709` | `746` (`+37` vs `D`) | `8,564 m` -> `11,417 m` | `E` held `U04` idle from step `14` to `21` (`HOLD_STEADY_WITHIN_STRIDE`, `<12%` perimeter delta) while `D` immediately suppressed `[29,30]`; after step-24 `169.2°` shift `E` chased NW flank chokepoints instead of eastern head cells |
| `PHYSICS_180DEG_WIND_REVERSAL` (`cp=10`, `H=32`) | `432` | `435` | `440` (`+5` vs `D`) | `8,260 m` -> `9,977 m` | `E` matched immediate shoulders post-reversal with long `2.2 km` / `1.8 km` shoulder marches at step `24`, leaving advancing east-center columns `[31..37]` burning before step-28 burnout infeasibility |
| `RESOURCE_CONTAINMENT` (`cp=12`, `H=72`) | `557` | `556` | `557` (`+1` vs `D`) | `6,694 m` -> `11,564 m` (`+72.8%`) | At step `23`, `E` dispatched `U04` across `3,062.7 m` (`eta=15.95 min`) from SE front to NW `SEPARATE_FRONT` cell `[24,22]` because `18`-step DAG `saved=16.186` outweighed `0.06 * eta = 0.96`, abandoning local SE head cells |
| `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` (`cp=8`, `H=28`) | `957.3` | `957.1` | `958.5` (`+1.40` vs `D`) | `13,508 m` -> `17,034 m` (`+26.1%`) | Across 20 paired seeds (`1001..1020`), `E` triggered `10.25` dispatches (vs `D=9.70`) with higher cancellation churn -> fewer completed suppressions (`7.20` vs `D=7.85`) under stochastic burnout |

---

## 6. Authoritative Backend API & Minimal UI Controls

- **`src/fireline/api/sessions.py` & `server.py`:**
  - `POST /api/simulations`: accepts bounded `max_operational_horizon_steps` (`<= 1440`) and `weather_continuation_policy`; preserves strict `max_val=144` default validation when `max_operational_horizon_steps` is omitted and keeps per-session weather isolated from shared `FirelineDataset` instances.
  - `POST /api/simulations/{id}/extend`: extends active/horizon-reached sessions up to `max_operational_horizon_steps` without resetting simulation state; rejects `EXTINGUISHED_NO_ACTIVE_FIRE` with HTTP `409`.
  - `POST /api/simulations/{id}/weather`: accepts JSON timelines/records up to `WEATHER_UPLOAD_MAX_BODY_BYTES = 262_144` bytes; unpauses `PAUSED_WEATHER_UNAVAILABLE` back to `READY` when valid weather covers `current_step`; enforces strict sentinel rejection (`HTTP 400`) and blocks `CONTINUE_SYNTHETIC` on `real_ooty_public_v1` (`HTTP 400`).
  - Returns HTTP `409` on `advance`/`execute` while `PAUSED_WEATHER_UNAVAILABLE`.
  - Serializes `operational_horizon_steps`, `max_operational_horizon_steps`, `weather_continuation_policy`, `weather_missing_report`, `weather_coverage`, `pause_reason`, `terminal_status`, `terminal_reason_detail`.
- **Frontend (`frontend/src/types/fireline.ts`, `api/client.ts`, `state/CommandContext.tsx`, `components/layout/PlaybackBar.tsx`, `views/CommandOverviewView.tsx`, `utils/format.ts`):**
  - Handles `PAUSED_WEATHER_UNAVAILABLE` explicitly (`Weather Exhausted` badge, timeline pause, alert card explaining halt without extrapolation) and adds `+24 Steps` bounded horizon extension control when unextinguished below `max_operational_horizon_steps`.

---

## 7. Multi-Strategy Paired Benchmarks & Extended Horizon Results (`benchmarks/operational_horizon_experiments/results/`)

Generated from `benchmarks/operational_horizon_experiments/run_phase8_benchmarks.py` (**460 rows** across 9 scenario blocks + 20-seed isotropic stochastic CRN + `H=120`/`H=144` extended horizons + `H=144` `cProfile`/`tracemalloc`). Exact excerpts from `phase8_benchmark_report.md`:

### 7.1 Extended Horizon Outcomes (`WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `RESOURCE_CONTAINMENT`)

| Scenario | Horizon Mode | Strategy | n | Aff Mean | Rem Burn | WxExh Rate | Ext Rate | Wall ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `WOODLAND_BASELINE` | `H72_BASELINE` | `A_NoIntervention` / `B` / `C` / `D` / `E` | 5 | `462` / `453` / `453` / `449` / `461` | `25` / `25` / `24` / `25` / `25` | `0.0` | `0.0` | `755`..`4602` |
| `WOODLAND_BASELINE` | `H120_PAUSE_WEATHER_EXHAUSTED` | `A` / `B` / `C` / `D` / `E` | 5 | `462` / `453` / `453` / `449` / `461` | `25` / `25` / `24` / `25` / `25` | `1.0` | `0.0` | `811`..`4700` |
| `WOODLAND_BASELINE` | `H120_CONTINUE_FORECAST` | `A` / `B` / `C` / `D` / `E` | 2 | `736` / `640` / `722` / `640` / `788` | `30` / `14` / `29` / `15` / `32` | `0.0` | `0.0` | `2234`..`11060` |
| `WOODLAND_BASELINE` | `H144_CONTINUE_SYNTHETIC` | `A` / `B` / `C` / `D` / `E` | 2 | `1468` / `1106` / `1457` / `1105` / `1551` | `3` / `8` / `3` / `7` / `0` | `0.0` | `0.0` (`E`: `1.0`) | `3953`..`17717` |
| `HIGH_WIND_SPREAD` | `H72_BASELINE` | `A` / `B` / `C` / `D` / `E` | 5 | `751` / `750` / `751` / `751` / `748` | `29` / `29` / `29` / `29` / `31` | `0.0` | `0.0` | `1150`..`6650` |
| `HIGH_WIND_SPREAD` | `H120_PAUSE_WEATHER_EXHAUSTED` | `A` / `B` / `C` / `D` / `E` | 5 | `751` / `750` / `751` / `751` / `748` | `29` / `29` / `29` / `29` / `31` | `1.0` | `0.0` | `1110`..`6672` |
| `HIGH_WIND_SPREAD` | `H120_CONTINUE_FORECAST` | `A` / `B` / `C` / `D` / `E` | 2 | `1545` / `1544` / `1545` / `1525` / `1541` | `14` / `14` / `14` / `13` / `13` | `0.0` | `0.0` | `3624`..`18146` |
| `HIGH_WIND_SPREAD` | `H144_CONTINUE_SYNTHETIC` | `A` / `B` / `C` / `D` / `E` | 2 | `1996` / `1995` / `1996` / `1981` / `1999` | `1` | `0.0` | `0.0` | `5753`..`27095` |
| `RESOURCE_CONTAINMENT` | `H72_BASELINE` | `A` / `B` / `C` / `D` / `E` | 5 | `558` / `558` / `557` / `557` / `557` | `8` | `0.0` | `0.0` | `989`..`5811` |
| `RESOURCE_CONTAINMENT` | `H120_PAUSE_WEATHER_EXHAUSTED` | `A` / `B` / `C` / `D` / `E` | 5 | `558` / `558` / `557` / `557` / `557` | `8` | `1.0` | `0.0` | `1035`..`5812` |
| `RESOURCE_CONTAINMENT` | `H120_CONTINUE_FORECAST` | `A` / `B` / `C` / `D` / `E` | 2 | `928` / `928` / `920` / `927` / `928` | `29`..`32` | `0.0` | `0.0` | `2627`..`14628` |
| `RESOURCE_CONTAINMENT` | `H144_CONTINUE_SYNTHETIC` | `A` / `B` / `C` / `D` / `E` | 2 | `1530` / `1530` / `1528` / `1529` / `1530` | `0` | `0.0` | `1.0` | `4394`..`22006` |

### 7.2 Specialized & Real-Terrain Blocks
- **`CONSTRAINED_COOPERATIVE_FLEET` (`H=16`, `n=5`):** `A`/`B` failed (`125.0` affected, `0.0` extinguished); `C`, `D`, and `E` all achieved **`2.0` affected, `0.0` burned, `1.0` extinction rate**.
- **`SYNTHETIC_LOGISTICS_DEPOT_REFILL` (`H=20`, `n=5`):** `E` tied `B` at `219.0` affected (`1689.9 m` travel), outperforming `C` and `D` (`220.0`, `3148.5 m`).
- **`MULTI_FRONT_CONCURRENT` (`H=20`, `n=5`):** `C` led (`449.0` affected), `D` (`450.0`), `E` (`452.0`, `-2.0` vs `B`, `-3.0` vs `A`).
- **`TERRAIN_BOUNDARIES` (`H=72`, `n=5`, explicit estimated real masks):** `A` (`431.0`), `B` (`423.0`); when evaluated against the Phase 8 strict weather-timeline guard without causal lookahead forecasts, `C`/`D`/`E` paused cleanly at step 12 (`affected=72.0`, `WxExh Rate=1.0`, zero silent extrapolation).
- **`HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` (`H=28`, `n=20`, isotropic CRN):** `A` (`960.6 ± 69.52`), `B` (`960.6 ± 69.52`), `C` (`957.95 ± 68.67`), `D` (`957.6 ± 68.49`), `E` (`960.8 ± 70.28`, `E vs D`: `4` wins / `9` ties / `7` losses, Δaffected mean `+3.2`).

### 7.3 Extended-Horizon (`H=144`) `cProfile` & `tracemalloc` Profiling (`RESOURCE_CONTAINMENT`)

| Workload | Wall ms | `tracemalloc` Current (KiB) | `tracemalloc` Peak (KiB) | Weather ms | Ckpt/Horizon ms | Coord/RH ms | Step/Physics ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RESOURCE_CONTAINMENT_H144_WindTriggered_RH` | `33,006.7` | `565.8` | `372,898.3` | `140.41` | `6,323.78` | `170.08` | `1,043.11` |
| `RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_cold` | `38,404.9` | `837.7` | `372,934.2` | `486.37` | `6,496.25` | `1,272.33` | `2,091.31` |
| `RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_warm` | `39,308.2` | `835.3` | `372,932.2` | `505.28` | `6,484.43` | `1,319.18` | `2,221.34` |

- **Primary CPU bottleneck identified at extended horizon:** `dataclasses.replace` (`~1.65M–1.78M` calls, `~13.5–14.4s` cumulative = `~36%` of total wall time) via `freeze_event` / `_build_checkpoint` (`264` calls) re-copying the growing `O(H)` `simulation_events` history at every step (`O(H^2)` aggregate event-freezing work).
- **Memory stability:** `tracemalloc` current residual after cold/warm `H=144` runs remained `837.7 KiB` -> `835.3 KiB` (no unbounded cache/session growth), while peak allocation reached `~364 MiB` (`372,934 KiB`) during rollout/checkpoint construction.
- **Weather resolution cost:** `weather_continuity.py` accounted for `140.41 ms` (`0.4%`) in `WindTriggered_RH` and `486–505 ms` (`1.3%`) in `AdaptiveMultiAgent`.

---

## 8. Implementation Inventory & Verification Commands

### New Files Added
- `src/fireline/contracts/weather_continuity.py`
- `src/fireline/data/weather_continuity.py`
- `src/fireline/simulation/horizon.py`
- `tests/test_weather_continuity.py`
- `tests/test_operational_horizon.py`
- `tests/test_phase8_operational_horizon.py` (Cases A–Y)
- `benchmarks/operational_horizon_experiments/run_phase8_benchmarks.py` (+ `results/phase8_benchmark_results.json`, `results/per_seed_results.csv`, `results/phase8_benchmark_report.md`)
- `benchmarks/adaptive_extinction_experiments/analyze_phase7_gap.py` (+ `results/phase7_gap_analysis.{json,md}`)
- `docs/PHASE8_SWARM_WORK_PLAN.md`
- `docs/OPERATIONAL_HORIZON_AND_WEATHER_CONTINUATION.md`

### Modified Existing Files
- Contracts/Data/Simulation: `src/fireline/__init__.py`, `src/fireline/contracts/__init__.py`, `src/fireline/contracts/dataset.py`, `src/fireline/simulation/__init__.py`, `src/fireline/simulation/state.py`, `src/fireline/simulation/events.py`, `src/fireline/simulation/checkpoint.py`, `src/fireline/simulation/engine.py`
- Optimization: `src/fireline/optimization/__init__.py`, `src/fireline/optimization/extinction_contracts.py`, `src/fireline/optimization/extinction_coordinator.py`, `src/fireline/optimization/strategic.py`, `src/fireline/optimization/evaluator.py`, `src/fireline/optimization/objectives.py`, `src/fireline/optimization/resource_demand.py`, `src/fireline/optimization/operational_tasks.py`, `src/fireline/optimization/rolling_horizon.py`
- API & Frontend: `src/fireline/api/catalogue.py`, `src/fireline/api/sessions.py`, `src/fireline/api/server.py`, `frontend/src/types/fireline.ts`, `frontend/src/api/client.ts`, `frontend/src/state/CommandContext.tsx`, `frontend/src/components/layout/PlaybackBar.tsx`, `frontend/src/views/CommandOverviewView.tsx`, `frontend/src/utils/format.ts`
- Docs index: `docs/ARCHITECTURE_INDEX.md`

---

## 9. Remaining Limitations

1. Extended-horizon (`H=120`, `H=144`) forecast/synthetic benchmarks use synthetic or synthetic-derived forcing feeds and uncalibrated physics parameters; they demonstrate horizon continuity and stop/resume mechanics, NOT empirical wildfire calibration.
2. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` relies on isotropic `StochasticNeighborBaselineSpread` (`step_indexed_crn=True`), which cannot validate directional wind-shift responsiveness.
3. Protected-asset exposure remains `UNAVAILABLE` unless the caller explicitly injects an `AssetDataset`.
4. `AdaptiveMultiAgent` coordination currently prioritizes long-horizon strategic corridor scores with a linear ETA penalty and coarse perimeter hysteresis, leaving clear algorithmic headroom against `WindTriggered_RH` in wind-driven single/multi-front scenarios (documented in §5).
5. `O(H^2)` `freeze_event` / `dataclasses.replace` event-list re-freezing inside `_build_checkpoint` remains the single largest CPU cost when running `retain_history=True` across `H >= 144` steps.

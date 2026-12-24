# FIRELINE Phase 8: Operational Horizon Extension, Weather Continuity & Verified Extinction — Swarm Work Plan

## 1. Governance & Baseline
- **Baseline:** `508 passed, 2 warnings` (Phases 1–7 complete) + clean `frontend` production build.
- **Execution Mode:** `/swarm` (Jio Google AI Pro entitlement only; no `/boost`, no external paid APIs, no Adaption credits, no commits/pushes/resets).
- **Rules & Skills:** `AGENTS.md`, `.agents/rules/fireline-*.md`, `/fireline-containment-optimization`, `/fireline-experiment-validation`, `/fireline-benchmark-profile`.

## 2. Frozen Shared Contracts & Integration Interfaces

Already frozen by Lead:
- `CompletionReason.WEATHER_INPUT_EXHAUSTED` (`src/fireline/simulation/events.py`) alongside `HORIZON_REACHED` and `EXTINGUISHED_NO_ACTIVE_FIRE`.
- `IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED` (`src/fireline/optimization/extinction_contracts.py`) alongside `EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `ACTIVE`.

Target typed modules & interfaces:
1. **`src/fireline/contracts/weather_continuity.py` (Agent 1 — frozen interface names):**
   - `WeatherInputCategory`: `OBSERVED`, `FORECAST`, `SYNTHETIC_FUTURE`
   - `WeatherContinuationPolicy`: `CONTINUE_OBSERVED`, `CONTINUE_FORECAST`, `CONTINUE_SYNTHETIC`, `PAUSE_WEATHER_UNAVAILABLE`
   - `WeatherContinuationStatus`: `CONTINUE_OBSERVED`, `CONTINUE_FORECAST`, `CONTINUE_SYNTHETIC`, `PAUSE_WEATHER_UNAVAILABLE`, `WEATHER_INPUT_EXHAUSTED`
   - `ObservedWeatherRecord`, `ForecastWeatherRecord` (`issue_step`, `issue_time_utc`, `valid_step`, `valid_time_utc`, `lead_steps`, `lead_minutes`, `uncertainty`, `missing_variables`), `SyntheticWeatherConfig` (`seed`, `allow_on_real_dataset=False`, deterministic drift/wind-shift schedule, explicit synthetic provenance), `WeatherMissingReport`, `WeatherResolutionResult`, `WeatherCoverageSummary`, `WeatherTimeline`.
2. **`src/fireline/data/weather_continuity.py` (Agent 1):**
   - `resolve_weather_for_step(...)`, `project_causal_weather_timeline(...)` (enforcing `issue_step <= checkpoint_step` on forecasts and blocking `valid_step > checkpoint_step` observations), `generate_synthetic_weather_step(...)`, `validate_weather_variables(...)` (rejecting missing/`NaN`/`Inf`/`-999` values for wind and required humidity/temperature), `weather_timeline_from_dataset(...)`.
3. **Horizon Extension & Checkpoint State Preservation (`src/fireline/simulation/horizon.py` + Lead integration in `engine.py`/`checkpoint.py`/`rolling_horizon.py`/`sessions.py`/`server.py`):**
   - Configurable `SimulationConfig.max_operational_horizon_steps` (bounded finite ceiling, default `288`, never unlimited).
   - Explicit `extend_checkpoint_horizon(...)` & `run_operational_horizon(...)` preserving cells, fuel, suppression effort, spotting runtime, RNG state, pending ignitions, controller state, units/capacities/water/recovery, depot inventories, water sources, routes, mobilisation, demand, and rolling-horizon context.
   - Safe incomplete pause on `WEATHER_INPUT_EXHAUSTED` preserving exact `POST_STEP` checkpoint + `WeatherMissingReport`, resumable only when valid weather input or permitted synthetic continuation is supplied.
   - HTTP API `/api/simulations/{session_id}/extend` + `/api/simulations/{session_id}/weather` + session payload fields (`operational_horizon_steps`, `max_operational_horizon_steps`, `weather_input_source`, `weather_coverage`, `continuation_available`, `pause_reason`, `terminal_status`, `extinction_verified`, `missing_weather_report`).

## 3. Swarm Roster & Exclusive File Ownership

| Worker Name | Workstream | Owned Files (Exclusive Write) | Strictly Forbidden to Modify |
| --- | --- | --- | --- |
| `coordinator` (Lead) | Plan, shared enum/contract integration, `dataset.py`, `state.py`, `checkpoint.py`, `engine.py`, `rolling_horizon.py`, `extinction_coordinator.py`, `api/catalogue.py`, `api/sessions.py`, `api/server.py`, `frontend/`, final doc | Integration files above, `docs/PHASE8_SWARM_WORK_PLAN.md`, `docs/OPERATIONAL_HORIZON_AND_WEATHER_CONTINUATION.md` | Parallel worker modules before completion |
| `weather-architect` (Agent 1) | Weather input, forecast & continuity contracts + resolver + unit tests | `src/fireline/contracts/weather_continuity.py`, `src/fireline/data/weather_continuity.py`, `tests/test_weather_continuity.py` | `engine.py`, `checkpoint.py`, `rolling_horizon.py`, `sessions.py`, `server.py`, `dataset.py` |
| `horizon-auditor` (Agent 2) | Stage A: Read-only lifecycle & state audit -> Stage B: Horizon extension & session continuation helpers + unit tests | Stage A: board audit. Stage B: `src/fireline/simulation/horizon.py`, `tests/test_operational_horizon.py` | `engine.py`, `checkpoint.py`, `rolling_horizon.py`, `sessions.py`, `server.py`, `weather_continuity.py` |
| `causal-auditor` (Agent 3) | Causal weather/forecast/spotting/extinction audit + empirical Phase 7 performance gap diagnostic script & report | Read-only audit on board + `benchmarks/adaptive_extinction_experiments/analyze_phase7_gap.py` (+ JSON/MD outputs in `results/`) | Any file under `src/`, `frontend/`, or pre-existing `tests/` |
| `phase8-validator` (Agent 4) | Independent regression Cases A–Y + end-to-end 9-block / 20-seed benchmarks + `cProfile`/`tracemalloc` profiling | `tests/test_phase8_operational_horizon.py`, `benchmarks/operational_horizon_experiments/run_phase8_benchmarks.py` (+ outputs under `benchmarks/operational_horizon_experiments/`) | Any file under `src/`, `frontend/`, or pre-existing `tests/` |
| `monitor` | Stall monitoring | None | All repository files |

## 4. Dependency Graph & Staging
1. **Stage 0 (Lead — COMPLETE):** Freeze `CompletionReason.WEATHER_INPUT_EXHAUSTED`, `IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED`, and `PHASE8_SWARM_WORK_PLAN.md`.
2. **Stage 1 (Parallel Fan-Out):**
   - `weather-architect` builds `contracts/weather_continuity.py`, `data/weather_continuity.py`, and `tests/test_weather_continuity.py`.
   - `horizon-auditor` performs Stage A audit across `state.py`, `checkpoint.py`, `engine.py`, `rolling_horizon.py`, `catalogue.py`, `sessions.py` and posts exact `horizon.py` + integration spec.
   - `causal-auditor` runs the causal & extinction verification audit AND executes `analyze_phase7_gap.py` across `HIGH_WIND_SPREAD`, `PHYSICS_180DEG_WIND_REVERSAL`, `RESOURCE_CONTAINMENT`, and stochastic high-wind CRN runs to explain Phase 7 trade-offs with quantitative evidence.
   - `phase8-validator` prepares the A–Y test plan and benchmark design against frozen specs.
3. **Stage 2 (Lead Wiring + Horizon Module):**
   - Lead integrates `weather_continuity`, `SimulationConfig` horizon fields, `FirelineDataset.weather_timeline`, `engine.py`, `checkpoint.py`, `rolling_horizon.py`, `extinction_coordinator.py`, `api/catalogue.py`, `api/sessions.py`, `api/server.py`, and minimal frontend status exposure.
   - `horizon-auditor` writes `src/fireline/simulation/horizon.py` & `tests/test_operational_horizon.py`.
4. **Stage 3 (Independent Verification & Benchmarks):**
   - `phase8-validator` implements & executes `tests/test_phase8_operational_horizon.py` (Cases A–Y + API parity) and `run_phase8_benchmarks.py` (9 scenario blocks, 20-seed stochastic paired runs, extinction success counts, weather exhaustion metrics, `cProfile`/`tracemalloc`).
   - Full `pytest -q` + `frontend` `npm run build` + final Deliverable `docs/OPERATIONAL_HORIZON_AND_WEATHER_CONTINUATION.md`.

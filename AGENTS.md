# FIRELINE Root Engineering Rules

Workspace-wide governance for `E:\Ooty Hacks 2026\absolute_zero_fireline_package`. Keep changes minimal, reproducible, scientifically honest, and offline-capable. See [docs/ARCHITECTURE_INDEX.md](docs/ARCHITECTURE_INDEX.md) for module paths and `.agents/rules/` for domain-scoped rules.

## A. Architecture

- The Python backend (`src/fireline/`) is the single authoritative simulation, optimization, replay, and state engine.
- The frontend (`frontend/`) consumes authoritative backend HTTP responses via `frontend/src/api/client.ts` and `frontend/src/adapters/HttpFirelineAdapter.ts`.
- Never silently substitute synthetic, hardcoded, or static offline fixture values when the backend is unavailable or returns an error.
- Keep core simulation, optimization, and BLACKOUT replay operational offline without external APIs or paid credentials.
- Reuse existing engine, checkpoint, agent, optimization, and API modules instead of creating parallel implementations.
- Preserve existing HTTP API contracts (`src/fireline/api/server.py`, `sessions.py`, `catalogue.py`, `blackout_service.py`) and strict `Host`/CORS/RFC-8259 JSON/error-sanitization protections.
- Keep `BLACKOUT` observation replay, forecasting, and advisory strictly separate from ordinary synthetic simulation scenarios.

## B. Simulation Contract

- Standard grid: `64×64` cells, `100 m` resolution (`1.0 ha`/cell), `10 min` timestep (scenario-specific overrides must come from `GridSpec` / `SimulationConfig`, never hardcoded assumptions).
- Canonical `CellState` (`src/fireline/simulation/state.py`):
  - `0 = NON_BURNABLE` (immutable; zero fuel)
  - `1 = UNBURNED` (may transition to `BURNING` only)
  - `2 = BURNING` (may transition to `BURNING`, `BURNED`, or `SUPPRESSED`)
  - `3 = BURNED` (terminal; never re-ignites)
  - `4 = SUPPRESSED` (terminal; never re-ignites)
- Never assume a display label or UI chart metric equals underlying physical state; read directly from `SimulationState` / `AgentRuntimeState` / `RolloutMetricRecord`.

## C. Scientific Integrity

- Always distinguish **measured**, **observed**, **derived**, **estimated**, and **synthetic** values and provenance labels.
- Never fabricate model calibration, real-world Ooty/Nilgiris wildfire accuracy, protected-asset data, confidence scores, or operational certification claims.
- Never force extinction or alter physical suppression parameters arbitrarily to make a strategy appear better.
- Preserve honest readiness/uncertainty tags (`LOW_CONFIDENCE`, `PRIOR_ONLY`, `UNAVAILABLE`, `EXPERIMENTAL_SYNTHETIC_FUEL_ASSUMPTION`, `HORIZON_REACHED`).

## D. Algorithm Correctness

- Optimization must improve actual wildfire containment outcomes (affected/burned area, new spread, residual active fire, exposure where available), not merely capacity utilization or suppression count.
- Compare every proposed strategy against both a no-intervention (`HoldIdleDispatchPolicy`) baseline and an appropriate static baseline from identical initial checkpoints, weather, resources, and horizons.
- Use common random numbers (`step_indexed_crn=True`) where supported; report mean, variability, and per-seed results (never cherry-pick a single favorable seed).
- Explicitly explain travel, capacity, and cooldown trade-offs.
- Profile before optimizing; state time and space complexity for meaningful algorithmic changes.

## E. Causality

- `BLACKOUT` must strictly enforce `0 <= event_step <= available_step <= checkpoint_step`. Never consume future packets or conflate `event_step` (measurement) with `available_step` (arrival).
- Calibration truth (`calibration_truth.csv`) and blind scenario labels are evaluation-only and must never enter online features, API responses, caches, or frontend bundles.
- Strategic projections (`src/fireline/optimization/strategic.py`) and Phase 7.2/7.3 counterfactuals must run strictly on `CausalMode.CAUSAL_ONLY` checkpoints and never mutate factual checkpoints.

## F. Firefighting Constraints

- No suppression before unit arrival at a valid engagement cell.
- No teleportation, no unlimited capacity, no water-barrier crossing (`landcover_code == 80`), and no ignoring `COOLDOWN`, slope, or occupancy constraints.
- Share burnout-feasibility checks consistently across `RiskAwareDispatchPolicy`, Phase 7.2 candidate generation, and Phase 7.3 selection (preserving cooperative multi-unit feasibility when enabled).
- Distinguish **recommendations** (strategic corridors, candidate rankings) from **committed dispatches** (`ASSIGNMENT_CREATED` events) and **executed outcomes** (`TARGET_SUPPRESSED`).
- Suppressed cells do not automatically form continuous firebreaks. **Containment** and **extinction** are distinct states.

## G. Performance

- Profile with stdlib tools (`cProfile`, `pstats`, `tracemalloc`) before optimizing.
- Measure both runtime and memory; prefer justified algorithmic complexity improvements over micro-tweaks.
- Avoid redundant rollouts, quadratic frame serialization, and unbounded caches; preserve cache isolation and RNG/checkpoint determinism.
- Add no unnecessary dependencies; retain CPU/offline compatibility. Do not introduce CUDA, PyTorch, Triton, mixed precision, or GPU-only dependencies without measured workload evidence.

## H. Verification

Every meaningful algorithm change requires:
1. Reproduction of original behavior.
2. Root-cause identification.
3. Mathematical or computational explanation (including complexity).
4. Focused regression test(s).
5. Fair benchmark/experiment comparison.
6. Relevant API/integration verification.
7. Documentation of remaining scientific limitations.

Use the repository virtual environment (`.\.venv\Scripts\python.exe`). Do not weaken assertions or delete failing tests.

## I. Git & Workspace Safety

- Never commit, push, reset, rebase, stash, or discard user work unless explicitly asked.
- Never delete raw challenge datasets, regression fixtures, or reproducibility artifacts.
- Preserve all pre-existing modified and untracked files.
- Never expose credentials, API keys, or local filesystem paths in responses, logs, or frontend bundles.
- Avoid concurrent writers editing the same file.

# FIRELINE Phase 9 — Final Integrated Validation & Release Decision

**Decision:** **CONDITIONAL GO**  
**Validation Date (UTC):** `2026-12-24`  
**Environment:** Windows, Python `3.13.12` (`.venv`), Node/Vite offline build (`tsc -b && vite build`), offline Playwright/Chromium & Edge headless QA (`0` console/page errors), zero network calls, zero paid/Adaption credits spent.

---

## 1. Executive Summary

FIRELINE Phases 1–9 have been audited, hardened, benchmarked, visually redesigned, and verified end to end across backend simulation/optimization/causal replay, HTTP API contracts, offline performance, statistical paired CRN runs, and the React 19 / Tailwind v4 digital-twin UI:

| Gate | Command / Artifact | Verified Outcome |
|---|---|---|
| **Full Offline Test Suite** | `.\.venv\Scripts\python.exe -m pytest -q` (post all edits) | **`568 passed, 0 failed, 0 skipped, 2 warnings` in `316.79s`** (`532` Phases 1–8 + `36` Phase 9 tests; the 2 warnings are pre-existing `rasterio` `NotGeoreferencedWarning` in `tests/test_raster_ingestion.py`) |
| **Phase 9 Targeted Suites** | `test_phase9_{invariants,performance,e2e_api,api_hardening}.py` | **`36 passed`** (`12` + `6` + `5` + `13`) |
| **Frontend Typecheck & Build** | `npm run typecheck` + `npm run build` | Exit `0` (`tsc --noEmit` clean; `vite build` `2074 modules`, `7.77s`; non-blocking chunk-size note `944.49 kB`) |
| **Live Full-Stack Browser QA** | `http://127.0.0.1:8787` + `http://127.0.0.1:5173/` (`1440×900`, `768×1024`, `390×844`, `375×812`) | `0` console errors, `0` page errors, `scrollWidth === viewportWidth` across all viewports |
| **Performance Optimization (`H=144`)** | `benchmarks/phase9_experiments/perf/after_profile_h144.json` vs `#97` baseline | Uninstrumented wall-clock **`-45.1%` to `-47.6%`** (`RH_WindTrig` `27,158.6 -> 14,716.87 ms`), `tracemalloc` peak **`-50.5%`** (`361.30 -> 178.89 MiB`), `freeze_event` calls **`1,029,647 -> 5,399`**, identical `checkpoint_digest`s |
| **Paired Statistical Corpus** | `benchmarks/phase9_experiments/phase9_statistical_report.md` | **`710` rows / `23` blocks / `2,160` paired comparisons** (`460` Phase 8 reused + `250` Phase 9 CRN rows) |

---

## 2. Workstream Outcomes

### Workstream A — Causal Architecture & External Data Policy (Audit + API Hardening)
- **Weather Continuity & Causal Horizon (`contracts/weather_continuity.py`, `data/weather_continuity.py`, `simulation/engine.py`, `simulation/horizon.py`, `api/sessions.py`):**
  - Observed, forecast, and synthetic future weather carry explicit `issue_step`, `valid_step`, `lead_steps`, and `is_synthetic` provenance metadata.
  - Forecast selection enforces `issue_step <= effective_decision_step`, invalid/sentinel (`<= -900`) inputs fail closed without clipping/zeroing, `CONTINUE_SYNTHETIC` blocks real datasets unless `allow_on_real_dataset=True`, and exhausted weather pauses cleanly (`PAUSED_WEATHER_UNAVAILABLE`, HTTP `409` on advance/execute while paused) until `POST /api/simulations/{id}/weather`.
  - **Audit Defects Repaired (`src/fireline/api/sessions.py`, `src/fireline/simulation/horizon.py`, `tests/test_phase9_api_hardening.py`):**
    1. `update_session_weather` now validates `timeline`, `records`, `observed`, `forecasts`, and `synthetic_config` shapes and returns HTTP `400 INVALID_REQUEST` instead of HTTP `500` on malformed JSON payloads.
    2. `_compute_session_weather_coverage` and `run_operational_horizon` now pass `causal_only=True, decision_step=...` to `summarize_weather_coverage`, preventing future-issued forecasts (`issue_step > cur_step`) from entering decision-time UI coverage telemetry.
- **Checkpoints & Optimization Isolation (`simulation/checkpoint.py`, `optimization/*.py`):**
  - `project_causal_decision_checkpoint` strips future pending ignitions (`CausalMode.CAUSAL_ONLY`); `SimulationCheckpoint` freezes nested arrays/mappings and isolates RNG via `restore_rng()`; counterfactual rollouts and dispatch never mutate factual branches.
- **BLACKOUT & OPS Analyst Isolation (`data/blackout_replay.py`, `api/blackout_service.py`, `analyst/*.py`):**
  - `0 <= event_step <= available_step <= checkpoint_step` enforced at replay and API levels; `calibration_truth.csv` is strictly excluded from online observation snapshots and frontend bundles (`FORBIDDEN_FIXTURE_KEYS` guard); `AdaptionSettings.enabled` defaults to `False` with `503` fail-closed behavior and zero offline credit usage.
- **Local vs. External Ooty Data Inventory:**
  - **Locally present (`data/`):** Copernicus DEM GLO-30 (`data/raw/real/copernicus/copernicus_dem_N11E076_window.tif`), ESA WorldCover 2021 (`data/raw/real/worldcover/esa_worldcover_2021_N09E075_window.tif`), aligned `real_aligned_64x64.npz`, `acquisition_manifest.json`, `real_reproducibility_manifest.json`, and `aoi_anchor_only.geojson`.
  - **Not locally bundled / no hidden runtime downloads:** ERA5-Land, IMD, VIIRS/MODIS FIRMS (`scripts/download_firms_archive.py` requires user `NASA_FIRMS_MAP_KEY`), SRTM, and OSM. Runtime loading uses strictly local offline files.

### Workstream B — Physics, Water Barriers, Spotting, Logistics & 8 Terminal States
Verified by `tests/test_phase9_invariants.py` (**`12 passed in 9.20s`**) and full suite:
1. **Water-Barrier Topology:** `landcover_code == 80` is permanently non-flammable in both `PhysicsInformedSpreadModel` and `StochasticNeighborBaselineSpread`; orthogonal and diagonal corner-pinch spread (including Ooty pinch pairs `(8,35)/(9,34)` and `(37,19)/(38,20)`) is blocked while continuous open-fuel endpoint wrap-around remains permitted.
2. **Physics-Informed 4-Stage Spotting (`simulation/spotting.py`):** Explicitly separates generation, transport, landing, and receptive ignition (`INVALID_SOURCE_VEGETATION`, `TARGET_IS_WATER`, `TARGET_NON_BURNABLE`, `MOISTURE_AT_OR_ABOVE_SPOTTING_EXTINCTION`, `PRECIPITATION_SUPPRESSION`), yielding zero cross-lake jumps across 800 m water under calm/low-intensity fire.
3. **Resource Logistics, Water & Fatigue Constraints (`agents/controller.py`, `dispatch.py`, `pathfinding.py`, `contracts/resources.py`):** Enforces finite tank depletion/refill, depot staging bay capacity, continuous travel without teleportation, `RECOVERING` (`CREW_FATIGUE_CLEARANCE_REQUIRED`), `COOLDOWN`, and water/diagonal-pinch exclusion.
4. **8-State Terminal Contract Sync (`optimization/extinction_contracts.py` `IncidentTerminalStatus`):** `EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`, and `ACTIVE` match 1:1 across backend enums, `api/sessions.py`, and `frontend/src/types/fireline.ts`, explicitly keeping `CONTAINED` distinct from `EXTINGUISHED` (`extinction_verified=False`).

### Workstream C — Paired CRN Statistical Benchmarking
Artifacts in [benchmarks/phase9_experiments/](../benchmarks/phase9_experiments/phase9_statistical_report.md): `phase9_statistical_summary.json`, `phase9_paired_comparisons.csv` (`2,160` paired comparison rows), `phase9_targeted_per_seed.csv` (`250` Phase 9 rows added alongside `460` Phase 8 rows).

Key pooled paired findings on `affected_cells` (negative $\Delta$ = Strategy A reduces affected area vs. Strategy B):

| Stratum | Pair (`A vs B`) | n | W / T / L | ΔMean (95% Boot CI) | Wilcoxon p | Cohen's $d_z$ |
|---|---|---:|---:|---:|---:|---:|
| `POOLED_ALL_COMBINED` | `E_Adaptive` vs `A_NoIntervention` | 142 | 97 / 36 / 9 | -35.15 `[-50.21, -21.25]` | `< 0.000001` | -0.407 |
| `POOLED_ALL_COMBINED` | `E_Adaptive` vs `B_NearestFeasible` | 142 | 64 / 45 / 33 | -17.08 `[-33.54, -2.27]` | `0.038318` | -0.173 |
| `POOLED_ALL_COMBINED` | `E_Adaptive` vs `C_Fixed_RH` | 142 | 35 / 32 / 75 | +8.24 `[2.13, 14.27]` | `0.000005` | +0.219 |
| `POOLED_ALL_COMBINED` | `E_Adaptive` vs `D_WindTriggered_RH` | 142 | 34 / 32 / 76 | +16.04 `[7.49, 26.43]` | `< 0.000001` | +0.265 |
| `POOLED_STOCHASTIC_CRN_ALL` | `D_WindTriggered_RH` vs `A_NoIntervention` | 60 | 49 / 10 / 1 | -49.45 `[-68.65, -32.46]` | `< 0.000001` | -0.676 |
| `POOLED_STOCHASTIC_CRN_ALL` | `D_WindTriggered_RH` vs `B_NearestFeasible` | 60 | 43 / 11 / 6 | -25.68 `[-39.89, -13.62]` | `0.000006` | -0.477 |
| `TERRAIN_BOUNDARIES_CAUSAL` (H=72) | `E_Adaptive` vs `D_WindTriggered_RH` | 5 | 5 / 0 / 0 | `263.0` vs `291.0` (`5/5` Ext) | `0.0625` (n=5) | det |

**Water tracking repair:** Phase 8 logged `0.0 L` (`water_consumed_litres` absent on outcome records); Phase 9 reports exact `lpu * capacity_consumed_units` & `water_sources.total_extracted_litres` (e.g., `SYNTHETIC_LOGISTICS_DEPOT_REFILL_P9`: `E=1440/1000 L` vs `C/D=2880/2000 L`; `WATER_BOTTLENECK_CRN`: `E=648/400 L` vs `D=2502/1020 L`).

### Workstreams D & E — UI/UX Transformation & Live Full-Stack Browser QA
- Persisted `ui-ux-pro-max` design system (`design-system/fireline-digital-twin/MASTER.md` + `pages/command-twin.md`) and documented full Before/After audit (`docs/PHASE9_UI_UX_AUDIT_AND_DESIGN.md`).
- Implemented `WeatherUpdateModal.tsx` (accessible dialog wired to `POST /api/simulations/{id}/weather` for `PAUSED_WEATHER_UNAVAILABLE` recovery and policy updates), `TerminalStatusBadge.tsx` (all 8 states with explicit `CONTAINED != EXTINGUISHED` framing + on-demand `/extinction` & `/logistics`), observed-solid vs forecast-dashed Recharts curves with non-fabricated uncertainty bands (`AnalyticsView.tsx`), BLACKOUT causal projection chart (`BlackoutView.tsx`), 3D engagement-cell rings & responsive fixes (`DigitalTwin3DCanvas.tsx`, `DigitalTwinMap.tsx`, `PlaybackBar.tsx`, `Run Full` advancing `currentStep` to the final executed step).
- Verified live full-stack API & browser execution (`tests/test_phase9_e2e_api.py` `5 passed in 55.32s`; Edge headless screenshots in `benchmarks/phase9_experiments/visual_evidence/{before,after}/` with `0` console errors and exact `scrollWidth === viewportWidth` at `1440`, `768`, `390`, `375px`).

### Workstream F — Extended-Horizon Performance & Memory Hardening
Root cause in `src/fireline/simulation/checkpoint.py` and `src/fireline/simulation/engine.py`: per-step checkpoint advancement thawed and re-froze the growing `0..k` event/snapshot prefix every step ($O(H^2 \cdot \bar{e})$ time & retained memory). Replacing prefix re-copying with arbitrary-depth structural immutability checks, thread-safe `ContextVar` verified-tuple fast paths, and $O(1)$ tail freezing + immutable prefix sharing yielded (`RESOURCE_CONTAINMENT`):

| Horizon | Metric | Baseline | Optimized | Delta | Digest Identical |
|---|---|---:|---:|---:|:---:|
| `H=72` | `RH_WindTrig` median wall-clock | `7,721.5 ms` | `5,445.25 ms` | **-29.5%** | `8e26ad356c49205f` |
| `H=72` | `Adaptive` median wall-clock | `8,221.4 ms` | `3,992.86 ms` | **-51.4%** | Yes |
| `H=72` | `tracemalloc` peak (`RH_WindTrig`) | `127.18 MiB` | `84.96 MiB` | **-33.2%** | — |
| `H=120` | `RH_WindTrig` median wall-clock | `18,562.6 ms` | `9,819.33 ms` | **-47.1%** | `fe6d670b659ed8a3` |
| `H=120` | `Adaptive` median wall-clock | `16,313.0 ms` | `8,185.24 ms` | **-49.8%** | Yes |
| `H=120` | `tracemalloc` peak (`RH_WindTrig`) | `269.86 MiB` | `149.52 MiB` | **-44.6%** | — |
| `H=144` | `RH_WindTrig` median wall-clock | `27,158.6 ms` | `14,716.87 ms` | **-45.8%** | `3f393b7c987ce592` |
| `H=144` | `Adaptive` median wall-clock | `22,700.9 ms` | `12,458.70 ms` | **-45.1%** | Yes |
| `H=144` | `Session+Ser` median wall-clock | `21,410.4 ms` | `11,213.03 ms` | **-47.6%** | Yes |
| `H=144` | `cProfile` `freeze_event` calls | `1,029,647` | `5,399` | **191× fewer** | — |
| `H=144` | `tracemalloc` peak (`RH_WindTrig`) | `361.30 MiB` | `178.89 MiB` | **-50.5%** | — |

Parity & structural-sharing bounds verified by `tests/test_phase9_performance.py` (`6 passed`).

---

## 3. Known Scientific Limitations & Release Conditions

- **Physics Calibration Disclosure:** FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions.
- **Protected-Region Vulnerability Disclosure:** Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions.

1. **Strategy Trade-off (`E_Adaptive_MultiAgent` vs. `D_WindTriggered_RH`):** While `E_Adaptive_MultiAgent` beats no-intervention (`p < 0.000001`) and static `NearestFeasible` (`p = 0.0383`) across `n=142` pooled trials and achieves `5/5 EXTINGUISHED` on `TERRAIN_BOUNDARIES_CAUSAL`, its greedy dispatch trails counterfactual rollout `D_WindTriggered_RH` (`+16.04` affected cells pooled, `p < 0.000001`, notably on containable isotropic stochastic fronts: `MODERATE_CONTAINMENT` `+32.35`, `WATER_BOTTLENECK` `+16.30`). **Condition:** Never present `E_Adaptive_MultiAgent` as uniformly superior across all regimes.
2. **Uncalibrated Physics & Synthetic Baselines:** Spread/suppression parameters and asset vulnerability exposure (`protected_region_vuln_exposure: UNAVAILABLE`) remain uncalibrated against real Nilgiris/Ooty fire behavior; BLACKOUT forecasts stay marked `PRIOR_ONLY` / `NOT_DIRECTLY_LABELLED`.
3. **Artifact & Build Notes:** `phase9_statistical_report.md` header records `0.00 s` simulation wall time because it was regenerated via `--recompute-only` over the saved `250`-row `phase9_targeted_per_seed.csv` (summed simulation durations in CSV = `280.05 s`); `baseline_profile_h144.json` persists `pass_c_tracemalloc` while baseline Pass A/B figures come from pre-edit `profile_h144.py` execution; `npm run build` updated `frontend/dist/`.
4. **Non-Blocking Code Nuances:** `extinction_coordinator.py:1188-1208` fallback omits `weather_timeline` when `last_demand`/`last_task_plan` are missing alongside `last_decision`; `ObservedWeatherRecord.__post_init__` allows `"SYNTHETIC"` strings in provenance/source (resolution marks `is_synthetic=True`).

**Verdict:** **CONDITIONAL GO** — approved for offline demonstration, benchmark scrutiny, and UI operation subject strictly to the causal, calibration, and strategy-trade-off disclosures above.

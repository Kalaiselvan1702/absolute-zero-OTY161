# Phase 9 — UI/UX Audit, Design System & Component Architecture

**Status:** Stage 2 Implemented & Visually Verified (`npm run typecheck`, `npm run build`, and live Edge headless QA across `1440×900`, `768×1024`, `390×844`, and `375×812` passing with `0` console/page errors)  
**Scope:** `design-system/`, `frontend/`, `docs/PHASE9_UI_UX_AUDIT_AND_DESIGN.md`  
**Authoritative Backend Contract:** `src/fireline/api/{server.py,sessions.py,catalogue.py,blackout_service.py}` (read-only; zero client-side simulation or mocked fallback)

---

## 8.1 Frontend Audit & Identified Defects

### Audit Methodology
Every source file under `frontend/src/` (`App.tsx`, `main.tsx`, `index.css`, `index.html`, `api/client.ts`, `adapters/*`, `state/CommandContext.tsx`, `types/fireline.ts`, `utils/*`, `components/layout/*`, `components/map/*`, `components/blackout/*`, `components/shared/*`, `views/*`) was inspected alongside the live Python API contracts in `src/fireline/api/sessions.py` and `src/fireline/contracts/weather_continuity.py`.

### Verified Strengths (To Preserve)
1. **Strict Authoritative Backend Binding:** `HttpFirelineAdapter` + `FirelineApiClient` enforce live `/api/health`, `/api/scenarios`, `/api/simulations`, and `/api/blackout/replay` calls with zero silent fallback to `StaticFixtureAdapter`.
2. **Fail-Closed Dataset Compatibility & Truth Isolation:** `checkDatasetCompatibility` verifies `dataset_id`, `grid_rows`, `grid_cols`, `cell_size_m`, `crs`, affine `transform`, `burnable_mask_sha256`, and `water_mask_sha256` before rendering simulation overlays; `validateBlackoutSnapshot` recursively rejects forbidden truth keys (`calibration_truth`, `burning_now`, `affected_now`, etc.).
3. **Zero-Dependency Offline 2D/3D Renderers:** Both `DigitalTwinMap.tsx` (640×640 Canvas 2D + SVG vector overlay) and `DigitalTwin3DCanvas.tsx` (Canvas 2D painter's algorithm heightfield) operate strictly offline on the exact 64×64 grid with `burnable_mask` clipping.

### Identified Defects (Prioritized)

| ID | Severity | Area / File(s) | Observed Defect & Root Cause | Planned Fix (Stage 2) |
|---|---|---|---|---|
| **D-01** | **Critical** | `api/client.ts`, `state/CommandContext.tsx`, `components/layout/PlaybackBar.tsx`, `views/CommandOverviewView.tsx` | **Missing Interactive Weather Update Modal/Drawer:** `firelineApiClient.updateSimulationWeather` (L431–446) exists, and `PlaybackBar.tsx` exposes `+24 Steps` (`extendHorizon`) which can transition a session into `PAUSED_WEATHER_UNAVAILABLE`, yet there is **no UI modal/drawer** and no `CommandContext` action to inspect `weatherMissingReport`, view `weatherCoverage`, switch `continuation_policy`, or submit observed/forecast/synthetic-opt-in weather records to resume from pause. | Implement `WeatherUpdateModal.tsx` + `updateSessionWeather` in `CommandContext.tsx`, triggered from `PlaybackBar.tsx` and the `PAUSED_WEATHER_UNAVAILABLE` alert banner. |
| **D-02** | **High** | `views/CommandOverviewView.tsx`, `views/ContainmentView.tsx`, `state/CommandContext.tsx` | **Incomplete Terminal 8-State Clarity (`Containment != Extinction`):** `types/fireline.ts` defines all 8 `IncidentTerminalStatus` values (`EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`, `ACTIVE`) and `client.ts` exposes `getSimulationExtinction` + `getSimulationLogistics`, but the UI only checks `EXTINGUISHED_NO_ACTIVE_FIRE` and `WEATHER_INPUT_EXHAUSTED`. `CONTAINED` is never surfaced separately from `EXTINGUISHED`, nor are `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, or `HORIZON_REACHED` clearly explained. | Add a dedicated `TerminalStatusBadge` & `IncidentStatusPanel` displaying all 8 `IncidentTerminalStatus` states distinctly (`CONTAINED != EXTINGUISHED`), plus on-demand `/extinction` & `/logistics` inspection in `ContainmentView.tsx` / `CommandOverviewView.tsx`. |
| **D-03** | **High** | `views/AnalyticsView.tsx`, `state/CommandContext.tsx` | **Missing Observed vs. Dashed Forecast Series & Uncertainty Bands:** `AnalyticsView.tsx` plots `terrain.weather` (static 72-step dataset) as uniform solid lines. It does not reflect extended horizons (`>72` steps), does not distinguish `OBSERVED` (solid) vs `FORECAST` / `SYNTHETIC_FUTURE` (dashed) segments via `sessionMeta.weatherCoverage` or submitted weather records, and never renders uncertainty bands when forecast uncertainty std devs exist. | Enhance `AnalyticsView.tsx` to track session weather timeline provenance (`OBSERVED` solid vs `FORECAST`/`SYNTHETIC` dashed) with explicit transition `ReferenceLine` and Recharts `<Area>` uncertainty bands (only when backend/forecast uncertainty std is available; never fabricated). |
| **D-04** | **Medium** | `views/BlackoutView.tsx` | **No Causal Horizon Chart in BLACKOUT Intel:** `BlackoutView.tsx` displays spatial maps and an advisory table, but lacks a Recharts causal horizon visual summarizing reconstructed checkpoint beliefs (`P(burning)`, `P(affected)`) vs causal `+30m` / `+60m` newly affected projections (dashed + `PRIOR_ONLY` / `NOT_DIRECTLY_LABELLED` honesty markers) and the `p10–p90` particle advisory uncertainty interval. | Add a compact causal Recharts horizon & particle uncertainty card in `BlackoutView.tsx` driven strictly by `BlackoutSnapshotPayload`. |
| **D-05** | **Medium** | `components/map/DigitalTwin3DCanvas.tsx` | **3D Spatial Clarity & Mobile Chrome Overlap:** 3D mode renders route polylines without engagement-target rings (`engagement_cell`), omits a compact step-synced wind direction readout inside the 3D viewport (when `WindCompass` is in the side rail below `xl`), and its top-left 330px notice + bottom-left control bar can crowd/overlap on `768px` and `375px` screens. | Draw 3D engagement-cell rings, add a compact 3D wind badge, make the 3D honesty notice collapsible on `< sm`, and wrap 3D controls cleanly for 375px/768px. |
| **D-06** | **Medium** | `components/map/DigitalTwinMap.tsx`, `components/map/CellInspector.tsx` | **Mobile (`375px`) `CellInspector` Occludes Map Square:** At `< sm`, `CellInspector` overlays `inset-x-2 bottom-2 top-2` inside the `aspect-square` map container, hiding most of the 64×64 grid when inspecting a cell. | On `< sm`, render `CellInspector` cleanly docked immediately below the map canvas (or compact dismissible card outside the grid) while preserving floating right-edge placement on `sm+`. |
| **D-07** | **Medium** | `components/layout/PlaybackBar.tsx`, `components/layout/TopBar.tsx` | **Responsive Transport & Header Wrapping (`375px` / `768px`):** In `PlaybackBar.tsx`, adding `Run Full`, `+24 Steps`, `Weather Exhausted`, and a Weather Update button on a single flex row will overflow or wrap unevenly at `375px` and `768px`. | Group secondary horizon/weather actions into a clean wrapping action cluster with `>= 36px` touch targets, `cursor-pointer`, and visible `:focus-visible` outlines. |
| **D-08** | **Low** | `views/ProvenanceView.tsx`, `views/ContainmentView.tsx` | **Table Density & Keyboard Row Affordance:** In `ContainmentView.tsx`, candidate table rows (`<tr>`) use `onClick` without `tabIndex={0}` / `onKeyDown` (`Enter`/`Space`), limiting keyboard-only selection. | Add keyboard row activation (`tabIndex={0}`, `onKeyDown`, `aria-selected`) to candidate ranking rows. |

---

## 8.2 Design System Rationale

Using `ui-ux-pro-max` (`--design-system --persist --density 8 --variance 7 -p "FIRELINE Digital Twin"`), `--stack react`, `--domain chart`, and `--domain ux`, we persisted `design-system/fireline-digital-twin/MASTER.md` and created domain overrides in `design-system/fireline-digital-twin/pages/command-twin.md`:

1. **High-Density Command Layout (Density 8/10, Variance 7/10):** Spatial digital twin occupies the primary viewport (`flex-1`), flanked by a `308–328px` operational telemetry rail (`lg+`) and bounded `44–56px` chrome bars.
2. **Offline-First Font & Token Discipline:** Generic Google Font CDN imports and `#22C55E` green from the CLI template are overridden in `pages/command-twin.md` and `frontend/src/index.css` to use local system/monospace stacks (`Segoe UI`, `Cascadia Code`/`Consolas`) and FIRELINE's four-family non-overlapping semantic palette:
   - **Tactical Teal (`#55B7AA` / `#70CFC2`):** Interactive actions, suppression cells, containment status.
   - **Thermal Ember (`#F0B44C` / `#EA6A25` / `#DC3E36`):** Active burning, ignition origins, burned scar (`#6C2824`).
   - **Water / Barrier (`#1A4769` / `#60A9D8`):** Non-burnable water corridors (`landcover_code === 80`).
   - **Provenance Badges:** Distinct icon + label + background contrast >= 4.5:1 (`MEASURED`, `OBSERVED`, `DERIVED`, `ESTIMATED`, `SYNTHETIC`, `EVALUATION_ONLY`, `UNKNOWN`).
3. **Chart Accessibility & Honesty (`--domain chart`):**
   - Solid strokes strictly for `OBSERVED` / deterministic series; dashed strokes (`strokeDasharray="6 4"`) for `FORECAST` / `SYNTHETIC_FUTURE` / baseline comparison series.
   - Confidence/uncertainty bands rendered at 15% opacity **only** when quantitative uncertainty bounds exist from backend data (`uncertainty_wind_speed_std`, `uncertainty_wind_dir_std_deg`, or `delta_p10_p90`).
4. **Modal & Drawer Accessibility (`--domain ux`):**
   - All dialogs (`ScenarioPickerModal`, `WeatherUpdateModal`, `LayerControlPanel`) implement `role="dialog"`, `aria-modal="true"`, `Escape` dismissal, Tab focus trapping, focus restoration on close, and visible `:focus-visible` rings.

---

## 8.3 Component & State Architecture

### Updated Data & Action Flow
```text
FirelineApiClient (src/api/client.ts)
  ├── createSimulation / advanceSimulation / executeSimulation / resetSimulation
  ├── extendSimulationHorizon(sessionId, { additionalSteps })
  ├── updateSimulationWeather(sessionId, payload)   ──▶  [NEW] CommandContext.updateSessionWeather
  ├── getSimulationExtinction(sessionId)            ──▶  [NEW] On-demand Terminal 8-State & Extinction details
  └── getSimulationLogistics(sessionId)             ──▶  [NEW] On-demand Fleet Depots / Water / Recovery details
```

### Planned Component Changes (Stage 2)
1. **`frontend/src/state/CommandContext.tsx`**:
   - Add `updateSessionWeather(payload)` calling `firelineApiClient.updateSimulationWeather`, updating `sessionMeta`, `activeRun`, and storing session-submitted weather steps (`sessionWeatherUpdates`) with explicit provenance (`OBSERVED` | `FORECAST` | `SYNTHETIC_FUTURE`) and uncertainty std fields so `AnalyticsView` reflects live weather updates immediately.
   - Expose `weatherModalOpen` / `setWeatherModalOpen` (or manage clean trigger state) and `refreshExtinctionLogistics` on-demand helper.
2. **`frontend/src/components/layout/WeatherUpdateModal.tsx`** *(New)*:
   - Accessible modal allowing operators to:
     - Inspect `sessionMeta.weatherMissingReport` (`first_missing_step`, `missing_variables`, `reason_code`) and `sessionMeta.weatherCoverage` (`observed_count`, `forecast_count`, `synthetic_count`, `covered_until_step`).
     - Select `continuation_policy` (`CONTINUE_OBSERVED`, `CONTINUE_FORECAST`, `CONTINUE_SYNTHETIC`, `PAUSE_WEATHER_UNAVAILABLE`).
     - Add/edit weather records (`step`, `category: OBSERVED | FORECAST`, `wind_speed_m_s`, `wind_direction_from_deg`, `temperature_c`, `relative_humidity_pct`, `uncertainty_wind_speed_std`, `uncertainty_wind_dir_std_deg`) or configure `synthetic_config` (explicitly enforcing the backend's `allow_on_real_dataset` warning/opt-in on `real_ooty_public_v1`).
     - Quick-fill helper to populate valid forecast intervals starting at `first_missing_step` (strictly labelled as operator-entered forecast/observed input, never silently auto-submitted).
     - Submit to `POST /api/simulations/{id}/weather` and display inline backend validation errors (`HTTP 400` sentinel/range rejections) cleanly inside the dialog.
3. **`frontend/src/components/shared/TerminalStatusBadge.tsx`** *(New)*:
   - Renders all 8 `IncidentTerminalStatus` states (`EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`, `ACTIVE`) with explicit `CONTAINED != EXTINGUISHED` tooltips and descriptions.
4. **`frontend/src/components/layout/PlaybackBar.tsx`**:
   - Add `Weather` button (highlighting amber badge when `PAUSED_WEATHER_UNAVAILABLE` or when `weatherCoverage.covers_requested_horizon === false`) opening `WeatherUpdateModal`.
   - Clean responsive grouping for `375px` / `768px` / `1280px` / `1440px`.
5. **`frontend/src/views/CommandOverviewView.tsx`**:
   - Render `TerminalStatusBadge` + terminal reason detail in the Fire Status card.
   - Surface actionable `Update Weather & Resume` CTA inside the `WEATHER_INPUT_EXHAUSTED` alert card.
   - Add compact collapsible `Extinction & Logistics` panel fetching `/extinction` & `/logistics` on demand.
6. **`frontend/src/views/AnalyticsView.tsx`**:
   - Merge `terrain.weather` with any session weather updates (`sessionWeatherUpdates`) and `sessionMeta.weatherCoverage` to render:
     - Solid `OBSERVED` line + dashed `FORECAST` / `SYNTHETIC` line (`strokeDasharray="6 4"`)
     - Recharts `<Area>` uncertainty band (15% opacity) wherever forecast std dev exists (`wind_speed ± std`, `wind_dir ± std`), or honest `Deterministic / No uncertainty band` label when absent
     - Explicit `Weather Coverage` transition `ReferenceLine` (`Observed → Forecast` / `Exhausted`).
7. **`frontend/src/views/BlackoutView.tsx`**:
   - Add a causal Recharts `Checkpoint & +30/+60m Horizon` panel showing solid current-state expected affected burnable cells (`T`) vs dashed `+30m`/`+60m` newly affected projections (`PRIOR_ONLY` / `NOT_DIRECTLY_LABELLED`) plus `experimental_particle_summary` `p10–p90` interval.
8. **`frontend/src/components/map/DigitalTwinMap.tsx` & `DigitalTwin3DCanvas.tsx`**:
   - 3D engagement-cell target rings, compact step-synced 3D wind vector pill, collapsible mobile 3D notice, and non-occluding mobile `CellInspector` layout.

---

## 8.4 Visual Verification Evidence (Before vs. After)

> Live full-stack captures by `e2e-qa` (`benchmarks/phase9_experiments/visual_evidence/{before,after}/`) on `http://127.0.0.1:8787` + `http://127.0.0.1:5173/`.

### Before Implementation (Baseline)
- **Desktop 1440×900 (Overview / Twin 2D & 3D):** `before_overview.png`, `before_twin_2d.png`, `before_twin_3d.png` — `Run Full` left `PlaybackBar` pinned at `Step 00/72`, no `WeatherUpdateModal` existed, and no 8-state terminal badge or 3D route target ring was rendered.
- **Containment / Analytics / BLACKOUT / Provenance:** `before_containment.png`, `before_analytics.png`, `before_blackout_intel.png`, `before_provenance_data.png` — `AnalyticsView` plotted uniform solid weather lines without forecast uncertainty bands, and `BlackoutView` lacked a causal horizon chart.
- **Tablet 768×1024 & Mobile 390×844:** `before_tablet_768.png`, `before_mobile_390.png` — `PlaybackBar` collided `Step 00/00 (0 min)` over `0.5x` at `768px` and clipped `Step` off-screen at `390px`.

### After Implementation (Phase 9 Polish)
- **Desktop 1440×900 (`after_overview.png`, `after_twin_2d.png`, `after_twin_3d.png`, `after_weather_modal.png`):**
  - `Run Full` advances `currentStep` to the final executed step (`Step 72/72 (12h 00m)`) while keeping `0..72` scrubbable.
  - `TerminalStatusBadge` displays `Horizon End` / `Active` / `Contained ≠ Ext.` / `Extinguished` / `Wx Exhausted` cleanly alongside on-demand `8-State & Logistics` diagnostics (`/extinction`, `/logistics`).
  - `WeatherUpdateModal` renders cleanly on `PAUSED_WEATHER_UNAVAILABLE` at Step 72, submitting `POST /api/simulations/{id}/weather` (`Covered Until: Step 95 | Obs/Fc/Synth: 0/24/0`, `READY`).
  - 3D heightfield renders route engagement target rings, `< xl` wind badge, and responsive controls.
- **Containment / Analytics / BLACKOUT / Provenance (`after_containment.png`, `after_analytics.png`, `after_blackout_intel.png`, `after_provenance_data.png`):**
  - `ContainmentView` adds `TerminalStatusBadge` and keyboard-operable candidate rows (`tabIndex`, `Enter`/`Space`, `aria-selected`).
  - `AnalyticsView` renders `OBSERVED` solid vs `FORECAST`/`SYNTHETIC`/`ESTIMATED` dashed Recharts series with `±1σ` `<Area>` uncertainty bands when supplied by forecast records, plus the `Weather Continuity & Coverage` strip.
  - `BlackoutView` renders the strictly causal `Causal Belief & Horizon Projection` chart (`E[Burning]` / `E[Affected]` at checkpoint `T` solid vs `PRIOR_ONLY` `+30m`/`+60m` dashed with `NOT_DIRECTLY_LABELLED / NOT_VALIDATED` label).
- **Tablet 768×1024 & Mobile 390×844 / 375×812 (`after_tablet_768.png`, `after_mobile_390.png`, `after_mobile_375.png`):**
  - `PlaybackBar` stacks cleanly below `xl` (`1280px`) with exact `scrollWidth === viewportWidth` (`768`, `390`, `375`), zero horizontal overflow, zero clipping, and non-occluding `< sm` `CellInspector`.

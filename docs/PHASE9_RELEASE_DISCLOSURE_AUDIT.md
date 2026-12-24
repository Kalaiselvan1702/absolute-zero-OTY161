# FIRELINE Phase 9 — Release Disclosure & Scientific Transparency Audit

**Decision:** **CONDITIONAL GO** *(retained — unchanged)*  
**Date (UTC):** `2026-12-24`  
**Capabilities Used:** `/swarm`, `/ui-ux-pro-max`, `/generative_ui`, `/ui-styling`, `/browser`

---

## 1. Required Verbatim Disclosures

1. **Physics Calibration Limitation (`UNCALIBRATED` / `EXPERIMENTAL`):**
   > "FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions."

2. **Protected-Region Vulnerability Limitation (`UNAVAILABLE`):**
   > "Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions."

---

## 2. Scientific Disclosure & Zero-Substitution Audit

### Backend & Static Contract Fixes (`src/fireline/api/`, `README.md`, `docs/`)
- **`src/fireline/api/catalogue.py`:**
  - Audit identified `_build_real_ooty_terrain_payload()` serialized `"vulnerability_score_s01_proxy"` using `np.zeros_like(elev)` (`4,096` literal `0.0` floats) despite declaring `ASSET_AND_EXPOSURE_DATA_UNAVAILABLE`, creating a zero-substitution hazard for downstream consumers. Replaced with `[None] * int(elev.size)` (JSON `null` -> `NaN` in typed `Float32Array` buffers) and added `"protected_assets_catalogue"` (`kind: "UNKNOWN"`, `provenance: "UNAVAILABLE"`, `source_name: "UNAVAILABLE"`, `coverage_pct: 0.0`) to Real Ooty and synthetic `layer_provenance`.
- **`src/fireline/api/sessions.py`:**
  - Added `_disclosure_metadata()` returning `calibration_status: "UNCALIBRATED"`, `asset_exposure_status`, and `protected_region_vuln_exposure` (`"UNAVAILABLE"` when `ASSET_EXPOSURE_DATA_UNAVAILABLE`) across `_serialize_session()` (top-level session & `live_run`), `_compute_comparison_bundle()`, and `_run_phase72_at_stage1()`.
- **`src/fireline/api/server.py`:**
  - Independent full-suite verification detected a Windows TCP `WinError 10054` socket reset race when `pause`, `resume`, and `reset` POST handlers returned without draining `{}` bodies. Added `self._read_json_body(allow_empty=True)` across those three handlers, verified across two consecutive 19-test API runs and full `pytest -q`.
- **Documentation (`README.md`, `docs/ARCHITECTURE_INDEX.md`, `docs/PHASE9_FINAL_INTEGRATED_VALIDATION.md`):**
  - Added verbatim Disclosures 1 & 2 to `README.md` (`### Scientific Disclosures`) and `docs/PHASE9_FINAL_INTEGRATED_VALIDATION.md` (`## 3. Known Scientific Limitations & Release Conditions`), retaining `CONDITIONAL GO`; fixed `-BLACKOUT` bullet formatting in `docs/ARCHITECTURE_INDEX.md`.
- **Benchmarks Preservation:** `git diff --stat -- benchmarks/` is empty; `benchmarks/{adaptive_extinction_experiments,operational_horizon_experiments,phase9_experiments}/` remain completely untouched.

---

## 3. Design Direction (`ui-ux-pro-max`, `generative_ui`, `ui-styling`)

- **`ui-ux-pro-max` Guidance ([release-disclosures.md](../design-system/fireline-digital-twin/pages/release-disclosures.md)):**
  - Queries (`"progressive disclosure"`, `"badge chip label wraps"`, `"empty state unavailable metric"`, `"tooltip accordion keyboard accessible"`, `"dark mode contrast"`, `"warning alert info"`) guided restrained non-intrusive disclosure chrome: single-line `whitespace-nowrap` semantic chips (`EXPERIMENTAL`, `UNCALIBRATED`, `UNAVAILABLE`), informative non-blank empty states, native `<button type="button" aria-expanded aria-controls>` accordions (collapsed by default outside `ProvenanceView` to avoid banner spam), keyboard-accessible click popovers instead of hover-only `title` attributes, and WCAG AA contrast (`#B8C6D0` on `#202C36` slate for `UNAVAILABLE` vs `#F5C975` on `#2B2111` amber for `UNCALIBRATED`/`EXPERIMENTAL`).
- **Generative UI Artifact (`/generative_ui`):**
  - Created standalone interactive HTML explorer artifact `fireline_release_disclosure_matrix.html` using semantic host theme tokens (`var(--background)`, `var(--card)`, `var(--warning)`, etc.), presenting both verbatim disclosures, the zero-substitution contract, and a filterable surface coverage matrix across views, legends/tooltips, backend contracts, and docs.
- **Frontend Styling & Integration ([ScientificDisclosure.tsx](../frontend/src/components/shared/ScientificDisclosure.tsx)):**
  - Shared `ScientificStatusBadge`, `ScientificDisclosureNote`, `AccessibleCaveatButton` (portaled via `createPortal(..., document.body)` at `z-[70]` with viewport-clamped `computePopoverPosition`, `Escape` dismissal, outside-click handling, and focus restoration), and `UnavailableMetricSlot`.

---

## 4. Integrated Disclosure Locations Across FIRELINE UI

| Location / File(s) | Disclosure & UI Treatment Implemented | Verified State / Zero-Guard |
|---|---|---|
| **Chrome & Navigation** (`SidebarNav.tsx`, `TopBar.tsx`, `Badges.tsx`, `colorScales.ts`) | Removed loose `"Operational wildfire digital twin"` wording; added TopBar `"Provenance and calibration disclosures"` `(i)` popover linking to `ProvenanceView` + neutral `UNAVAILABLE` badge styling | Verified across `1440×900`, `768×1024`, `375×812` |
| **Command Overview** (`CommandOverviewView.tsx`) | Renamed landmark to `"Simulation summary and fleet status"`; surfaced `Protected-region exposure: UNAVAILABLE` via `UnavailableMetricSlot` in Mode B, `Fire Status`, and `8-State & Logistics`; added 1 compact collapsed `ScientificDisclosureNote` (`EXPERIMENTAL`, `UNCALIBRATED`) | Never displays `0` for `protected_region_vuln_exposure`; Real Ooty Mode B/C show `UNAVAILABLE` |
| **Plan / Containment** (`ContainmentView.tsx`) | Added `UNCALIBRATED` header chip; surfaced `"Tier 1 Protected-Region Exposure: UNAVAILABLE"` in both `Candidate Ranking` and `Selected vs Baselines`; added `UNAVAILABLE` badge to `Tier 1 Assets` in contract strip; upgraded `Limitations, Calibration & Exposure Scope` with verbatim Disclosures 1 & 2 | Asset exposure disabled cleanly when `ASSET_EXPOSURE_DATA_UNAVAILABLE` |
| **Analytics** (`AnalyticsView.tsx`) | Added `UNCALIBRATED` header chip; added `UNCALIBRATED` + accessible caveat on `Heuristic Ignition Risk (Step 0)`; added `UNAVAILABLE` protected-region exposure disclosure in `Forecast Confidence` & collapsible note; no fabricated exposure charts | Only real progression, forcing, strategy & heuristic risk charts rendered |
| **Intel / BLACKOUT** (`BlackoutView.tsx`) | Added `EXPERIMENTAL` header badge, `AccessibleCaveatButton` on `Advisory only`, visible `manifest.limitations`, `Protected-region exposure: UNAVAILABLE`, and verbatim Disclosures 1 & 2 inside right panel & audit accordion | Causal `available_step <= checkpoint_step` & truth isolation preserved |
| **Data & Trust / Provenance** (`ProvenanceView.tsx`) | Default-open (`#provenance-release-disclosures`) card presenting both verbatim disclosures; added `Protected-region vulnerability exposure: UNAVAILABLE` to `Major Limitations`; `protected_assets_catalogue` & Section 5 render `UNAVAILABLE` across all modes | Verified in Mode A (`synthetic_dev_v0_1`) and Mode B/C (`real_ooty_public_v1`) |
| **Map Legend, Layers, Inspector & Scenarios** (`MapLegend.tsx`, `LayerControlPanel.tsx`, `CellInspector.tsx`, `ScenarioPickerModal.tsx`) | Replaced misleading green tint on Mode B/C `Vulnerability Proxy: N/A` with neutral `UNAVAILABLE` badge; separated Mode A `S01 Vuln. Proxy` (`EXPERIMENTAL`) from `Protected-Region Exposure: UNAVAILABLE` with keyboard/click caveats; added scenario-picker disclosure note | Zero `0.0` leakage on Real Ooty (`null -> NaN -> UNAVAILABLE`) |

---

## 5. Verification Results (Tests, Builds & Live `/browser` QA)

### Automated Backend & Frontend Checks (Post Final Edit)
- **Full Offline Pytest (`.\.venv\Scripts\python.exe -m pytest -q`):** **`573 passed, 0 failed, 0 skipped, 2 warnings in 300.16s (0:05:00)`** (`tests/test_phase9_disclosure_contracts.py` [5], `test_phase9_e2e_api.py` [5], `test_phase9_api_hardening.py` [13], `test_phase9_invariants.py` [12], `test_phase9_performance.py` [6], plus all 532 Phases 1–8 tests; 2 pre-existing `rasterio` `NotGeoreferencedWarning` in `tests/test_raster_ingestion.py`).
- **Frontend Build (`Push-Location frontend ; npm run typecheck ; npm run build ; Pop-Location`):** **Exit `0`** (`tsc --noEmit` clean; `vite build` transformed `2075` modules in `4.98s`).

### Live `/browser` QA (`http://127.0.0.1:5173/` backed by `127.0.0.1:8787`)
1. **Console & Network:** `0` console errors; `0` failed API requests (`status >= 400`) across both initial full pass (`50` tracked requests) and post-fix re-verification pass (`49` tracked requests).
2. **Functional Workflows:** Tested Scenario Picker (`Mode B Real Ooty Terrain` & `Mode C Real + Est. Sim` -> verified `UNAVAILABLE`, zero `0.0` substitution), step advance, and `Run Full` on `RESOURCE_CONTAINMENT` -> cleanly reached `Step 72/72 (12h 00m)` (`556 ha` total affected, `8 ha` suppressed, `8 ha` burning, `Horizon End`).
3. **Browser-Caught Defects Fixed & Re-Verified:**
   - **Initial QA defect:** Inline `(i)` caveat popovers inside right-hand rail and `CellInspector` clipped horizontally inside overflow containers on `1440×900`, and the TopBar popover at `375×812` mobile extended behind fixed bottom chrome (`nav` at `y=617`, `footer` at `y=678.7`).
   - **Fix (`ScientificDisclosure.tsx` `#120`) & Post-Fix Verification:** Portaled `AccessibleCaveatButton` to `document.body` (`z-[70]`, viewport-clamped). Re-check confirmed:
     - Desktop `1440×900` right-hand rail popover: `{ x: 1118, y: 272, width: 280, height: 143.53 }` (no clipping).
     - Desktop `1440×900` `CellInspector` Risk Index & S01 popovers: `{ x: 689..969 }` and `{ x: 664..944 }` (`withinViewport: true`, no clipping).
     - Mobile `375×812` TopBar popover: `{ x: 12, y: 41, width: 351.20, height: 329.31 }` — bottom `370.31` clears fixed bottom nav (`590.75`) by `220.44px` with zero horizontal overflow (`htmlBox.width = 375.20` at DPR subpixel rounding).
     - Tablet `768×1024`: clean `768px` width match (`horizontalScrolled = false`), readable accordions and popovers.
4. **Browser Evidence Screenshots (`browser_evidence/a6df4e8b-e2ed-4d37-8457-fbef20f750b5/`):**
   - `browser_sandbox/screenshots/step_6_shot_1.png`, `step_10_shot_1.png`, `step_19_shot_1.png`, `step_24_shot_1.png`, `step_32_shot_1.png`, `step_39_shot_1.png`, `step_41_shot_1.png`, `step_47_shot_1.png`, `step_49_shot_1.png`, `step_51_shot_1.png`, `step_53_shot_2.png`
   - Post-fix re-verified screenshots: `browser_sandbox/screenshots/step_80_shot_1.png`, `step_80_shot_2.png`, `step_93_shot_1.png`, `step_93.png`, `final_step_93.png`

---

## 6. Remaining Scientific Limitations & Release Verdict

1. Spread, spotting, and suppression parameters remain uncalibrated against observed Nilgiris/Ooty wildfires; simulation outputs are experimental estimates only.
2. `protected_region_vuln_exposure` (`ASSET_EXPOSURE_DATA_UNAVAILABLE`) remains **`UNAVAILABLE`** until validated protected-asset inventories and exposure models exist.
3. Static `frontend/public/fixtures/{manifest.json,mission01_evidence.json,real_ooty_terrain.json}` are preserved as non-deleted historical snapshots explicitly annotated with `fixture_status: "LEGACY_EXPERIMENTAL_SNAPSHOT"`, `calibration_status: "UNCALIBRATED"`, and `protected_region_vuln_exposure: "UNAVAILABLE"`.

---

## 7. Zero-Substitution Semantics Audit (`JSON null` → `Float32Array`, Coverage & Historical Fixtures)

A dedicated adversarial audit tested the claim that `JSON null` values naturally become `NaN` in `Float32Array` buffers and inspected `coverage_pct: 0.0` plus historical static fixtures end to end:

### 7.1 JavaScript `Float32Array` Conversion & Rendering Pipeline
- **Verified JS Trap:** In Node/V8 ECMAScript semantics, `new Float32Array([null])[0]` evaluates to **`0`** (`ToNumber(null) === +0`), **not** `NaN` (`Number.isNaN(new Float32Array([null])[0]) === false`). Explicit sanitization is therefore mandatory before or during typed-array construction.
- **Pipeline Hardening Applied:**
  1. **Backend JSON Serialization ([catalogue.py](../src/fireline/api/catalogue.py), [blackout_service.py](../src/fireline/api/blackout_service.py)):** `_build_real_ooty_terrain_payload` emits `4,096` `None`s (JSON `null`) for `vulnerability_score_s01_proxy` and `calibration_status: "UNCALIBRATED"` / `protected_region_vuln_exposure: "UNAVAILABLE"` at terrain and BLACKOUT replay top levels. In `blackout_service._extract_terrain_elevation_slope`, cells with non-finite raw elevation (`NaN` / `-999` sentinel) are masked back to `None` in `terrain_slope_deg` after `nanmedian` gradient computation so missing elevation never yields synthetic slope values.
  2. **Typed-Array Construction ([format.ts](../frontend/src/utils/format.ts)):** `toFloat32(arr)` returns empty `Float32Array(0)` on missing arrays and maps every non-numeric or non-finite input (`typeof v !== 'number' || !Number.isFinite(v)`) explicitly to `NaN` while preserving legitimate measured `0`s. `hasFiniteValues(arr)` was added, and `finiteRange(arr)` returns `[NaN, NaN]` when no element is finite rather than fabricating `[0, 1]`.
  3. **2D/3D Map, Legends & BLACKOUT ([colorScales.ts](../frontend/src/utils/colorScales.ts), [DigitalTwinMap.tsx](../frontend/src/components/map/DigitalTwinMap.tsx), [DigitalTwin3DCanvas.tsx](../frontend/src/components/map/DigitalTwin3DCanvas.tsx), [MapLegend.tsx](../frontend/src/components/map/MapLegend.tsx), [BlackoutView.tsx](../frontend/src/views/BlackoutView.tsx)):** `sampleRamp(stops, t)` guards `!Number.isFinite(t)` by returning `UNAVAILABLE_CELL_RGB` (`[32, 38, 46]`, distinct from `VULNERABILITY_RAMP[0]` `[20, 32, 44]` and never falling through to max-stop colors); `computeHillshade` and `terrain`/`slope`/`fuel`/`moisture`/`risk`/`vulnerability` branches check `Number.isFinite`; `DigitalTwin3DCanvas` guards hover elevation readouts (`'N/A'` instead of `'NaN m'`) and `[NaN, NaN]` ranges; `MapLegend` displays an `UNAVAILABLE` badge instead of fabricated `0..1` or `0..100` ticks when finite values are absent; `BlackoutView` 3D mode guards non-finite `thermal_conflict_score` values.

### 7.2 Coverage Metadata Semantics (`protected_assets_catalogue`)
- **Finding:** `protected_assets_catalogue` previously emitted `kind: "UNKNOWN"` and `coverage_pct: 0.0`, which represented **unavailable/unmeasured inventory** rather than a measured `0%` spatial observation, causing `ProvenanceView` to display `0%` coverage and drag average dataset coverage down to `75% (3/4)` (`synthetic_dev_v0_1`) and `83% (5/6)` (`real_ooty_public_v1`).
- **Fix ([catalogue.py](../src/fireline/api/catalogue.py), [ProvenanceView.tsx](../frontend/src/views/ProvenanceView.tsx), [fireline.ts](../frontend/src/types/fireline.ts)):** Set `protected_assets_catalogue` to `kind: "UNAVAILABLE"`, `provenance: "UNAVAILABLE"`, `source_name: "UNAVAILABLE"`, `coverage_pct: None`, `nodata_pct: None`, and `coverage_status: "UNAVAILABLE"`, keeping legitimate measured `0.0%` coverage untouched on available layers. `ProvenanceView` excludes unavailable/null rows from `coverageValues` (`100%` across `3/3` and `5/5` reported layers) and renders `UNAVAILABLE` status and coverage badges.

### 7.3 Historical Static Fixtures Preserved & Annotated
- **Preserved without deletion:** [manifest.json](../frontend/public/fixtures/manifest.json), [mission01_evidence.json](../frontend/public/fixtures/mission01_evidence.json), and [real_ooty_terrain.json](../frontend/public/fixtures/real_ooty_terrain.json) (plus [export_real_ooty.py](../frontend/scripts/export_real_ooty.py) and [StaticFixtureAdapter.ts](../frontend/src/adapters/StaticFixtureAdapter.ts)).
- **Hardening Applied:** Replaced `4,096` literal `0.0` floats in `real_ooty_terrain.json` (`layers.vulnerability_score_s01_proxy`) with `4,096` `null`s; added `protected_assets_catalogue` `UNAVAILABLE` provenance; added top-level `fixture_status: "LEGACY_EXPERIMENTAL_SNAPSHOT"`, `calibration_status: "UNCALIBRATED"`, `protected_region_vuln_exposure: "UNAVAILABLE"`, and explicit `legacy_note` markers to all 3 static fixtures; hardened `StaticFixtureAdapter.loadTerrain` to force `vulnerability_score_s01_proxy` to `NaN`-filled `Float32Array(total)` on non-synthetic or `ASSET_AND_EXPOSURE_DATA_UNAVAILABLE` datasets even on archived `0.0` inputs.

### 7.4 Post-Fix Test, Build & Real Ooty `/browser` Evidence
- **Regression Tests ([test_phase9_disclosure_contracts.py](../tests/test_phase9_disclosure_contracts.py)):** **`7 passed in 5.23s`**, including Node/`esbuild` test `test_frontend_typed_array_null_to_nan_and_fixture_guards` verifying `new Float32Array([null])[0] === 0` vs `toFloat32([null, undefined, NaN, 0, 12.5])`, `hasFiniteValues`/`finiteRange`, `sampleRamp(..., NaN)` -> `[32, 38, 46]`, and `StaticFixtureAdapter.loadTerrain('real_ooty_public_v1')`; plus `test_blackout_extract_terrain_elevation_slope_masks_missing_elevation` and `verify_geospatial_invariants.py` (`10/10` passed).
- **Full Offline Backend Pytest:** `.\.venv\Scripts\python.exe -m pytest -q` -> **`575 passed, 0 failed, 0 skipped, 2 warnings in 302.61s`** (Exit `0`).
- **Frontend Build:** `npm run typecheck` (`tsc --noEmit`) and `npm run build` (`vite build`, `2075` modules, `4.59s`) -> Exit `0`.
- **Live `/browser` Inspection (Real Ooty Modes B & C, Desktop `1440×900` & Mobile `375×812`):**
  - `0` console errors and `0` failed API calls (including `GET /api/terrain/real_ooty_public_v1` `HTTP 200`).
  - `Layers` dialog disables `Protected-Region Vuln.` (`UNAVAILABLE`); switching from Mode A `Vulnerability Proxy` into Mode B or Mode C automatically resets to `Copernicus DEM + WC 2021` rather than showing a proxy legend.
  - Mode B & Mode C `CellInspector` (burnable/non-burnable cells on desktop and mobile) shows `Protected-Region Vuln.: UNAVAILABLE` (never `0.0`); Mode B 3D hover shows valid elevation (`2213 m`, zero `"NaN m"`).
  - Mode B `ProvenanceView` (`1440×900` and `375×812`) displays `100% mean across 5 reported layers · 5/5 layers at 100% grid coverage` and `protected_assets_catalogue` Origin/Coverage `UNAVAILABLE` (never `0%` or `UNKNOWN`).
  - Mode C advanced cleanly (`Step 00/00 -> Step 02/02 (20 min)`, `4 ha` affected) with `0` console errors.
  - Host-verified latest screenshot: `C:/Users/admin/.gemini/antigravity/brain/461a816e-1857-42ab-8934-9c0edd2b6c32/browser_evidence/a6df4e8b-e2ed-4d37-8457-fbef20f750b5/final_step_132.png`.

**Release Decision:** **CONDITIONAL GO** — retained unchanged with all zero-substitution, null-safety, coverage semantics, offline test, build, and live browser gates passing.

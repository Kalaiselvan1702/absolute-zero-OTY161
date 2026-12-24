# FIRELINE Phase 10 Part B — Global Disclosure UI Consolidation & Refinement

**Date (UTC):** `2026-12-24`  
**Scope:** Phase 10 Part B (`UI-1` / `UI-2` / `UI-3`) Global Disclosure UI Consolidation (`frontend/src/`)  
**Specification:** [global-disclosure-cleanup.md](../design-system/fireline-digital-twin/pages/global-disclosure-cleanup.md)  
**Predecessor Audit:** [PHASE9_RELEASE_DISCLOSURE_AUDIT.md](./PHASE9_RELEASE_DISCLOSURE_AUDIT.md)

---

## 1. Original Problem: Alert Fatigue & Distributed Caution Sprawl

Phase 9 established strict scientific transparency and zero-substitution `null`/`NaN` contracts across the FIRELINE Digital Twin, but implemented them by embedding `ScientificDisclosureNote`, `ScientificStatusBadge`, `UnavailableMetricSlot`, and `AccessibleCaveatButton` across every view, drawer, legend, modal, and inspector:

- **Repeated Amber Disclosure Panels:** Collapsible amber/warning cards (`ScientificDisclosureNote`) appeared in `ScenarioPickerModal`, `CommandOverviewView` (`8-State & Logistics` rail), `ContainmentView` (`Limitations, Calibration & Exposure Scope`), `AnalyticsView`, `BlackoutView`, and `ProvenanceView` (`Scientific Release Disclosures`), alongside a duplicate `Major Limitations` summary card in `ProvenanceView`.
- **Repeated Caution Badges & Warning Triangles:** `UNCALIBRATED`, `EXPERIMENTAL`, and `UNAVAILABLE` amber/slate badges (`ScientificStatusBadge` with `AlertTriangle` / `Ban` glyphs) were pinned to view headers, scenario cards, layer buttons, legend titles, risk cards, forecast cards, and missing-feature lists.
- **Duplicate `(i)` Caveat Popovers:** Seven `AccessibleCaveatButton` triggers were scattered across `TopBar`, `MapLegend`, `CellInspector`, `AnalyticsView`, and `BlackoutView`, repeating identical calibration and protected-region vulnerability caveats and creating visual noise that competed with genuine incident-level operational alerts (`PAUSED_WEATHER_UNAVAILABLE`, `RAW_S04_IGNITION_WATER`, `RESOURCE_LIMITED`, `UNREACHABLE`, and backend connectivity errors).

Phase 10 Part B consolidates all **general scientific scope, calibration, and non-operational release disclaimers** into one canonical interactive destination plus one quiet global header indicator, without altering any underlying Phase 9 scientific semantics, provenance metadata, or operational warnings.

---

## 2. Canonical Disclosure Location (`Data & Provenance -> Scientific Scope & Limitations`)

All general scientific scope and calibration disclaimers now live in a single canonical section inside `Data & Provenance` ([ProvenanceView.tsx](../frontend/src/views/ProvenanceView.tsx)), implemented by `ScientificScopeExplorer` ([ScientificDisclosure.tsx](../frontend/src/components/shared/ScientificDisclosure.tsx)):

- **Anchor & Accessibility:** `<section id="scientific-scope-limitations" tabIndex={-1} aria-labelledby="scope-limitations-heading">` with neutral surface styling (`border-border-strong bg-card`), `scroll-mt-4`, and `:focus-visible` outline.
- **Merged Summary Structure:** Overlapping Phase 9 Card #6 (`Major Limitations`) and `Scientific Release Disclosures` were merged into `#scientific-scope-limitations`. The top provenance summary grid was rebalanced cleanly from 6 cards to **5 cards** (`3 + 2` across `lg:col-span-2` and `lg:col-span-3`), eliminating trailing empty grid cells across `1440×900`, `768×1024`, and `375×812`.
- **Interactive Category Filter Tabs (`role="tablist"`):**
  - `All` (default — keeps both verbatim Phase 9 notices immediately visible upon opening `Data & Provenance`)
  - `Physics & Calibration`
  - `Protected Regions`
  - `Scope & Non-Claims`
- **Live Operational Readout Strip (non-fabricated, read from `CommandContext`):** Displays `Active Mode` (`MODE_A_SYNTHETIC` / `MODE_B_REAL_CONTEXT` / `MODE_C_REAL_DEMO_SIM`), `Model Calibration` (`Uncalibrated`), `Protected-Region Exposure` (`— (Unavailable)` when `effective_asset_tier_enabled === false`), and `Scope / Validation` counts (`missingFeaturesCount` gaps, `nonClaimsCount` limits, `validationFindingsCount` checks), plus direct jump buttons to Section 5 (`Inspect N missing predictive features`) and Section 6 (`Read N explicit non-claims`).
- **Exact Verbatim Phase 9 Notices Preserved (`DISCLOSURE_PHYSICS_CALIBRATION` & `DISCLOSURE_PROTECTED_REGION_VULN`):**
  1. **Physics Calibration Limitation:**
     > FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions.
  2. **Protected-Region Vulnerability Limitation:**
     > Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions.
- **Diagnostic Findings Kept Strictly Separate:** `Dataset Validation Status` (Card #4), the `Data-Quality Warnings` callout (`topWarnings`), and Audit Accordion `1. Detailed dataset validation` remain separate below `#scientific-scope-limitations` so genuine dataset anomalies (e.g., `SCENARIO_IGNITION_NON_BURNABLE`, `ASPECT_SIGN_MISMATCH`, `WATER_CORRIDOR_PARTITION`, `PARTIAL_REAL_INPUTS`) are never conflated with general release caveats.

---

## 3. Single Minimal Global Indicator (`TopBar.tsx`)

The `TopBar` header ([TopBar.tsx](../frontend/src/components/layout/TopBar.tsx)) replaces the previous `AccessibleCaveatButton` popover and `UNCALIBRATED`/`UNAVAILABLE` badges with **one** minimal global icon button:

- **Visual Form:** Native `<button type="button">` rendering a `16px` (`h-4 w-4 shrink-0`, `strokeWidth={1.75}`) outlined `Info` icon inside an `h-8 w-8` hit target in muted secondary slate (`text-text-secondary hover:bg-elevated/60 hover:text-text-primary`), with **zero** amber background fill, **zero** warning triangle, **zero** caution badge, and **zero** popover.
- **Accessibility & Focus:** Exposes both `title="Scientific scope and limitations"` and `aria-label="Scientific scope and limitations"`, marks `aria-hidden="true"` on the decorative `Info` SVG, sets `aria-current={activeView === 'provenance' ? 'page' : undefined}`, and provides an explicit `:focus-visible` ring (`focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-bright`).
- **Global Availability & Navigation:** Placed outside `{!isIntelView && ...}` so it remains available across all 5 views (`twin`, `containment`, `analytics`, `blackout`, `provenance`). Clicking invokes `openScientificScope()` in [CommandContext.tsx](../frontend/src/state/CommandContext.tsx), which switches `activeView` to `'provenance'` and increments `provenanceFocusNonce` so `ProvenanceView` scrolls `#scientific-scope-limitations` into view (respecting `prefers-reduced-motion: reduce`) and moves focus (`preventScroll: true`) to the section.

---

## 4. Components Changed & Exact Repeated Disclosure Elements Removed

Automated search across `frontend/src/` confirms **0 remaining occurrences** of `AccessibleCaveatButton`, `ScientificDisclosureNote`, `ScientificStatusBadge`, or `UnavailableMetricSlot`.

| Component / File | Removed / Replaced Disclosure Elements | Retained / Updated Elements |
|---|---|---|
| [CommandContext.tsx](../frontend/src/state/CommandContext.tsx) | — | Added `provenanceFocusNonce` and `openScientificScope()` to navigate to `provenance` and scroll/focus `#scientific-scope-limitations`. |
| [ScientificDisclosure.tsx](../frontend/src/components/shared/ScientificDisclosure.tsx) | Retired and removed `ScientificStatusBadge`, `AccessibleCaveatButton`, `UnavailableMetricSlot`, and `ScientificDisclosureNote` exports completely. | Retained verbatim `DISCLOSURE_PHYSICS_CALIBRATION` and `DISCLOSURE_PROTECTED_REGION_VULN`; added `ScientificScopeExplorer` (imported only by `ProvenanceView.tsx`). |
| [TopBar.tsx](../frontend/src/components/layout/TopBar.tsx) | Removed `AccessibleCaveatButton` popover, `UNCALIBRATED`/`UNAVAILABLE` badges, and `ScientificDisclosure` imports. | Added single 16px muted `Info` button across all 5 views; preserved `Live`/`Offline` status and genuine data-origin pill (`prov.shortLabel` / `prov.compactMobile`). |
| [SidebarNav.tsx](../frontend/src/components/layout/SidebarNav.tsx) | Removed `"(experimental, uncalibrated)"` clutter from `twin` tooltip description. | Updated `twin` tooltip (`Simulated wildfire digital twin, fleet positions, and playback`) and `provenance` tooltip (`Data provenance, validation, and scientific scope & limitations`); preserved `warningCount` diagnostic badge. |
| [ScenarioPickerModal.tsx](../frontend/src/components/layout/ScenarioPickerModal.tsx) | Removed `<ScientificDisclosureNote id="scenario-picker-release" ...>` banner and per-card `<ScientificStatusBadge kind="UNCALIBRATED" compact />`. | Preserved genuine data-origin pills (`prov.shortLabel`), `Active` badge, specs, expandable technical config, and `Static Terrain Context — Real Ooty`. |
| [DigitalTwinMap.tsx](../frontend/src/components/map/DigitalTwinMap.tsx) & [DigitalTwin3DCanvas.tsx](../frontend/src/components/map/DigitalTwin3DCanvas.tsx) | Replaced `"Experimental offline 3D terrain heightfield..."` button `title` and `"Experimental 3D terrain..."` canvas `aria-label`. | Kept `"Offline 3D terrain heightfield (same exact 64×64 dataset)"` and `"3D terrain heightfield visualization..."`; preserved `compatibility` fail-closed error, Mode B/C notice bar, and `RAW S04` marker. |
| [LayerControlPanel.tsx](../frontend/src/components/map/LayerControlPanel.tsx) | Removed `<ScientificStatusBadge kind="UNAVAILABLE" compact />` and the extra uncalibrated-proxy caveat paragraph. | Disabled `Protected-Region Vuln.` (`isReal`) displays muted `—` (`aria-label="Unavailable (not 0)"`) with concise `Mode A S01 proxy only`; preserved all `ProvenanceBadge` chips. |
| [MapLegend.tsx](../frontend/src/components/map/MapLegend.tsx) | Removed `<ScientificStatusBadge kind="EXPERIMENTAL" compact />`, `<ScientificStatusBadge kind="UNAVAILABLE" compact />`, and both `<AccessibleCaveatButton>` instances. | Renders unavailable continuous layers as `{info.title}: —` in neutral muted slate (`text-text-muted`, never teal); retains concise `Vulnerability Proxy (S01)` and `Heuristic Risk (Not Prob.)` labels. |
| [CellInspector.tsx](../frontend/src/components/map/CellInspector.tsx) | Removed both `<AccessibleCaveatButton>` instances and `<ScientificStatusBadge kind="UNAVAILABLE" compact />`. | Mode B/C `Protected-Region Vuln.` renders neutral `—` (`aria-label="Protected-region vulnerability unavailable"`, never `0`); renamed `Risk Index (Uncalib.)` to `Risk Index`; preserved `ProvenanceBadge` and finite checks. |
| [CommandOverviewView.tsx](../frontend/src/views/CommandOverviewView.tsx) | Removed all 3 `<UnavailableMetricSlot>` blocks (Mode B card, `Fire Status`, `8-State & Logistics` drawer) and `<ScientificDisclosureNote id="twin-rail-release" ...>`. | Replaced `Protected-region exposure` value slots with neutral `—` (`aria-label="Unavailable (not 0)"`); preserved `activeAlerts`, `PAUSED_WEATHER_UNAVAILABLE`, `TerminalStatusBadge`, `Contained ≠ Extinguished`, and fleet telemetry. |
| [ContainmentView.tsx](../frontend/src/views/ContainmentView.tsx) | Removed header `UNCALIBRATED` badge, table `<UnavailableMetricSlot>`, amber `<ScientificDisclosureNote id="containment-limitations" ...>`, and `Tier 1 Assets` `UNAVAILABLE` caution badge. | Replaced `Tier 1 Protected-Region Exposure` and `Tier 1 Assets` with neutral `—`; replaced amber card with a plain `border-border-subtle` method-scope row linking via `openScientificScope()`; preserved `DERIVED` / chart `ProvenanceBadge`s and `TerminalStatusBadge`. |
| [AnalyticsView.tsx](../frontend/src/views/AnalyticsView.tsx) | Removed header `UNCALIBRATED` badge, Mode B `UNAVAILABLE` badge + long disclosure wall, risk-box `UNCALIBRATED` + `(i)` + amber box styling, `Forecast Confidence` `EXPERIMENTAL` + `<UnavailableMetricSlot>`, and `<ScientificDisclosureNote id="analytics-release" ...>`. | Restyled `risk_semantics` to neutral `border-border-subtle bg-surface`; preserved `ProvenanceBadge`s, Mode B context notice, `Early stop`, `First missing: S...`, `Update Weather`, and `Open Intel →` card. |
| [BlackoutView.tsx](../frontend/src/views/BlackoutView.tsx) | Removed header `EXPERIMENTAL` badge, `(i)` next to `Advisory only`, `<ScientificDisclosureNote id="blackout-release" ...>`, and `<UnavailableMetricSlot>` in `Provenance, Limitations & Audit Hashes`. | Replaced with clean `Protected-region exposure: —`; preserved `Truth Isolated`, `LOW_CONFIDENCE`, `PRIOR_ONLY`, `NOT_DIRECTLY_LABELLED`, `Late Packets Excl.`, `Advisory only`, and `OpsAnalystPanel`. |
| [ProvenanceView.tsx](../frontend/src/views/ProvenanceView.tsx) | Removed Card #6 (`Major Limitations`), separate `ScientificDisclosureNote`, and Section 5 `UNAVAILABLE` caution badge wall + duplicated `DISCLOSURE_PROTECTED_REGION_VULN`. | Unified heading to `Data & Provenance`, integrated `ScientificScopeExplorer` (`#scientific-scope-limitations`), rebalanced grid to 5 summary cards (`3 + 2`), kept `Dataset Validation Status` + `Data-Quality Warnings` separate, and rendered Section 5 gap as `— · Unavailable offline` while preserving Section 2 `protected_assets_catalogue` `UNAVAILABLE` table provenance. |
| Unchanged Supporting Components | *Zero general disclosure edits required* in `PlaybackBar.tsx`, `Badges.tsx`, `TerminalStatusBadge.tsx`, `OpsAnalystPanel.tsx`. | All genuine data-origin pills, 8 terminal states, unit status pills, and AI non-command/service alerts remain intact. |

---

## 5. Preserved Operational Warnings & Phase 9 `null`/`NaN` Semantics

### Preserved Operational Warnings & Origin Provenance
- **Weather Exhaustion & Pause Controls:** `PAUSED_WEATHER_UNAVAILABLE`, `PlaybackBar` `Wx Paused`, `CommandOverviewView` `Weather Paused` alert + `Update Weather & Resume`, `AnalyticsView` `Early stop` + `First missing: S...` + `Update Weather`, and `WeatherUpdateModal` (`Real Ooty Terrain Synthetic Guard`).
- **Terminal & Resource Incident States:** All 8 `TerminalStatusBadge` states (`EXTINGUISHED`, `CONTAINED` with `Contained ≠ Extinguished` notice, `ACTIVE`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`), `UnitStatusPill` (`AVAILABLE`, `DISPATCHED`, `MOVING`, `SUPPRESSING`, `COOLDOWN`, `UNAVAILABLE`), `CommandOverviewView` `activeAlerts` (`RAW S04`, `Wind shift active`, `Containment dispatch active`), and `8-State & Logistics` diagnostics.
- **API, Compatibility & Data-Quality Diagnostics:** `BackendDisconnectedPanel`, `BackendDisconnectedBanner`, `Request Error` (`role="alert"`), `DigitalTwinMap` fail-closed `compatibility` error, `BlackoutView` replay errors, `ProvenanceView` `Data-Quality Warnings` (`validation_findings` `ERROR`/`WARNING`), and `SidebarNav` `warningCount` badge.
- **BLACKOUT Readiness & AI Safety:** `Truth Isolated`, `LOW_CONFIDENCE`, `PRIOR_ONLY`, `NOT_DIRECTLY_LABELLED`, `Late Packets Excl.`, `Advisory only`, and `OpsAnalystPanel` (`OPTIONAL · READ-ONLY`, `AI-GENERATED EXPLANATION — NOT A DISPATCH COMMAND`, `DISABLED` / `BACKEND_UNAVAILABLE` / `OFFLINE_OR_UNAVAILABLE`).
- **Genuine Data-Origin Pills:** `TopBar` and `ScenarioPickerModal` `prov.shortLabel` / `prov.compactMobile`, `CommandOverviewView` `MEASURED` & `prov.compactMobile`, `PlaybackBar` `EST`, and `ProvenanceBadge` (`MEASURED`, `OBSERVED`, `DERIVED`, `ESTIMATED`, `SYNTHETIC`, `EVALUATION_ONLY`, and `UNAVAILABLE` table row origin).

### Preserved Phase 9 `null` / `NaN` Zero-Substitution Contract
- Missing or unavailable fields (`vulnerability_score_s01_proxy` in Real Ooty Mode B/C, `protected_region_vuln_exposure`, `coverage_pct: null`) never coerce to `0`, `0.0`, `0 ha`, or `0%`.
- Frontend typed-array ingestion (`toFloat32`, `hasFiniteValues`, `finiteRange`, `UNAVAILABLE_CELL_RGB`), `StaticFixtureAdapter` guards, and `CellInspector` `Number.isFinite(...)` checks remain intact.
- Unavailable metric slots render neutral `—` placeholders (`text-text-muted`, `aria-label="Unavailable (not 0)"`), `MapLegend` unavailable layer labels use muted slate (`text-text-muted`, never teal), and `ProvenanceView` Section 2 preserves the `protected_assets_catalogue` row with `ProvenanceBadge kind="UNAVAILABLE"` and `UNAVAILABLE` coverage cell.

---

## 6. Before/After Visual Evidence & Verification Summary

### Automated Checks (Verified Post-Edit)
- **Distributed Disclosure Symbol Sweep (`Select-String` across `frontend/src/`):** `0` matches for `AccessibleCaveatButton|ScientificDisclosureNote|ScientificStatusBadge|UnavailableMetricSlot`.
- **Frontend Typecheck & Production Build (`Push-Location frontend ; npm run typecheck ; npm run build ; Pop-Location`):**
  - `tsc --noEmit` exited `0`.
  - `tsc -b && vite build` exited `0` (`✓ 2075 modules transformed`, `✓ built in 5.24s`; `dist/index.html` `0.63 kB`, `dist/assets/index-ByrYtgeS.css` `57.90 kB`, `dist/assets/DigitalTwin3DCanvas-C4jeI6VX.js` `14.81 kB`, `dist/assets/index-H3KZleJg.js` `961.01 kB`).
- **Phase 9 Disclosure Contract Suite (`.\.venv\Scripts\python.exe -m pytest tests/test_phase9_disclosure_contracts.py -q`):** **`7 passed in 5.52s`** (exit `0`).

### Before vs. After Visual Evidence (`/browser` QA across `1440×900`, `768×1024`, `375×812`)
Live browser verification of the Part B build across desktop (`1440×900`), tablet (`768×1024`), and mobile (`375×812`) viewports recorded **`0` console errors**, **`0` failed API calls**, and **`0` horizontal overflow**, confirming the visual cleanup captured in the paired screenshots:

| Surface / Viewport | BEFORE (Phase 9) | AFTER (Phase 10 Part B) |
|---|---|---|
| **Command Twin & Inspector (`1440×900`)** | `browser_evidence/a6df4e8b-e2ed-4d37-8457-fbef20f750b5/browser_sandbox/screenshots/step_10_shot_1.png` — `Protected-region exposure UNAVAILABLE (i)` clipped popover + amber `EXPERIMENTAL` `UNCALIBRATED` collapsible note in right rail. | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_4_shot_1.png` — Single muted 16px `Info` button in `TopBar`, clean `Protected-region exposure —` row, neutral `CellInspector`, and preserved `SYNTHETIC` origin badges. |
| **Analytics (`1440×900`)** | — *(distributed `UNCALIBRATED` header chip, `(i)` risk caveat, and bottom amber disclosure box)* | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_6.png` — Clean `Simulation Analytics` header (`SYNTHETIC`), preserved `DERIVED` / `First missing: S1` / `Update Weather`, zero disclosure wall. |
| **Containment Plan (`1440×900`)** | `browser_evidence/a6df4e8b-e2ed-4d37-8457-fbef20f750b5/browser_sandbox/screenshots/step_39_shot_1.png`, `step_41_shot_1.png` — Large amber `EXPERIMENTAL` `UNCALIBRATED` `UNAVAILABLE` `Limitations, Calibration & Exposure Scope` banner. | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_21.png` — Clean `Containment Strategy` header (`DERIVED`, `Horizon End`), `Tier 1 Protected-Region Exposure —`, zero amber disclosure banner. |
| **BLACKOUT Intel (`1440×900`)** | `browser_evidence/a6df4e8b-e2ed-4d37-8457-fbef20f750b5/browser_sandbox/screenshots/step_47_shot_1.png`, `step_49_shot_1.png` — `(i)` trigger beside `Advisory only` and tall amber `EXPERIMENTAL` `UNCALIBRATED` `UNAVAILABLE` `Experimental PRIOR_ONLY replay` box. | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_21_shot_1.png` — Clean `Advisory only` badge and preserved `Truth Isolated`, `LOW_CONFIDENCE`, `PRIOR_ONLY`, and `NOT_DIRECTLY_LABELLED` tags, plus `TopBar` `Info` shortcut. |
| **Canonical `Data & Provenance` (`1440×900`)** | — *(split `Major Limitations` card + `Scientific Release Disclosures` block + Section 5 `UNAVAILABLE` badge wall)* | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_10_shot_1.png`, `step_14_shot_1.png` — Unified `#scientific-scope-limitations` explorer (`All \| Physics & Calibration \| Protected Regions \| Scope & Non-Claims`), both verbatim notices, live mode/gap/check strip, and separate `Data-Quality Warnings` + 6 audit accordions (`Mode A` & `Mode B`). |
| **Tablet (`768×1024`) & Mobile (`375×812`)** | — | `browser_evidence/dc90b37e-75c5-409b-b9ba-b84ab59c489e/browser_sandbox/screenshots/step_23_shot_1.png` (`768×1024` Twin Step 72/72), `step_25.png` (`375×812` Twin), `step_30.png` (`375×812` `ProvenanceView` `#scientific-scope-limitations`) — Clean single-row `TopBar` `Info` button, zero clipping, zero horizontal overflow. |

---

## 7. Remaining Scope Limitations & Part C Alignment

1. **No Real-World Calibration:** FIRELINE wildfire spread parameters, fuel estimates, and suppression/resource parameters remain `UNCALIBRATED` against observed wildfire events; outputs must be interpreted strictly as experimental estimates rather than validated operational predictions.
2. **Protected-Region Exposure Unavailable:** `protected_region_vuln_exposure` remains `UNAVAILABLE` (`ASSET_EXPOSURE_DATA_UNAVAILABLE`, Tier 1 disabled offline, Mode A `S01` strictly a synthetic environmental proxy).
3. **Upcoming Part C Integration Contract:** Upcoming Phase 10 Part C integration (predictive fire intelligence, physical crew/engine/tender productivity, water hydraulics, NWCG 2:1 fatigue dynamics, and dynamic reserve mobilisation) will preserve this restrained disclosure architecture—surfacing `UNCALIBRATED` parameter provenance and scope boundaries inside `Data & Provenance -> Scientific Scope & Limitations` (`#scientific-scope-limitations`) and reporting only factual operational telemetry/shortfalls in tactical views without reintroducing per-view caution badge or banner sprawl.

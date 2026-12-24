# FIRELINE Digital Twin — Part B Global Disclosure UI Consolidation Specification

> **Hierarchy & Scope:** Overrides distributed disclosure-banner, caution-badge, and per-component `(i)` popover placement in `./release-disclosures.md` for Phase 10 Part B (`UI-1` / `UI-2`), while inheriting offline-safe typography and domain color restraint from `./command-twin.md`, base layout tokens from `../MASTER.md`, and verbatim disclosure text and zero-substitution `null`/`NaN` semantics from `./release-disclosures.md` and `tests/test_phase9_disclosure_contracts.py`.
> **Implementation Ownership:** Authoritative UI/UX specification for Part B edits in `frontend/src/`. Keep the implementation 100% offline-capable (no external font CDNs, no runtime icon fetches, no fabricated client-side data, no new npm dependencies).

---

## 1. Design Intelligence & Search Grounding (`ui-ux-pro-max` + `ui-styling` + `generative_ui`)

Executed via `.\.venv\Scripts\python.exe .agents/skills/ui-ux-pro-max/scripts/search.py`:

| Query | Domain / Stack | Outcome & Verified Guidance |
|---|---|---|
| `"alert fatigue minimal indicator" --domain ux` | `ux` | **1 result — `Focus States` (High):** Every interactive control (including compact header icon triggers and modal controls) MUST keep a visible keyboard focus ring (`outline: 2px solid ...` / `focus-visible:ring-2`); never remove outlines without replacement. |
| `"alert minimal" --domain ux` | `ux` | **0 results** in `ux-guidelines.csv`. |
| `"information icon tooltip accessibility" --domain ux` | `ux` | **3 results — `Color Only` (High):** Never convey meaning by color alone; pair icon + accessible text/title. **`Redundant Entry` (Medium):** WCAG 2.2 A avoids repeating identical information unnecessarily across a workflow. **`Alt Text` (High):** Standalone icons conveying meaning require accessible text alternatives. |
| `"icon button accessible label" --domain icons` | `icons` | **3 results — `icon-context-accessibility`:** Contextual icon semantics — set `aria-hidden="true"` on decorative icons beside visible text; give standalone interactive icon controls an explicit accessible name (`aria-label`) and keep one visual icon family per surface (`lucide-react` in FIRELINE). |
| `"progressive disclosure clean header" --domain ux` | `ux` | **1 result — `Heading Line Balance` (Medium):** Bound text measure (`max-inline-size`) and allow natural-wrap fallback rather than forced `<br>` breaks. |
| `"subtle neutral badge" --stack react` | `react` | **0 results** in `stacks/react.csv`. Retried `"badge" --stack html-tailwind` (**0 results**) and `"badge" --stack shadcn` (**0 results**). |
| `"chip badge overflow nowrap" --stack html-tailwind` | `html-tailwind` | **3 results — `Compact label layout` (High):** Use `flex flex-wrap gap-2`, `whitespace-nowrap`, `min-w-0` for single-line pills/badges and `shrink-0` on icons so compact headers never clip or wrap pills onto two lines. |
| `"tooltip" --domain ux` | `ux` | **0 results** in `ux-guidelines.csv`. |

**Verified Fallback Declaration (`ui-ux-pro-max` Query Contract):** Because `stacks/react.csv`, `stacks/shadcn.csv`, and `ux-guidelines.csv` returned 0 results for `"subtle neutral badge"`, `"badge"`, `"alert minimal"`, and `"tooltip"`, general React + Tailwind CSS (`ui-styling`) + WCAG 2.2 AA/AAA contrast and keyboard-focus standards are applied alongside the verified `Focus States`, `Color Only`, `Redundant Entry`, `icon-context-accessibility`, and `Compact label layout` rules above.

---

## 2. Core Consolidation Architecture

Phase 9 distributed `ScientificDisclosureNote`, `ScientificStatusBadge`, `UnavailableMetricSlot`, and `AccessibleCaveatButton` across every view, modal, legend, and inspector, introducing visual alert fatigue (14+ caution badges/banners and 7 duplicate `(i)` buttons). Phase 10 Part B consolidates all **general scientific scope and calibration disclosures** into **one canonical destination** plus **one quiet global header indicator**:

```
TopBar (all views)
  └─ Single minimal outlined Info icon (16px, muted secondary color, no amber box, no popover)
       └─ click / Enter / Space ──▶ navigates to ProvenanceView & focuses #scientific-scope-limitations

ProvenanceView ("Data & Provenance" / Sidebar "Data")
  ├─ Top Summary Grid (5 operational/provenance cards — Major Limitations merged out)
  ├─ Canonical Section: #scientific-scope-limitations ("Scientific Scope & Limitations")
  │    └─ Interactive Explorer Card (filter tabs: All | Physics & Calibration | Protected Regions | Scope & Non-Claims)
  ├─ Separate Section: Data-Quality Warnings (validation_findings ERROR/WARNING — never merged with general scope!)
  └─ Separate Collapsible Audit Accordions (Sections 1–6)
```

### 2.1 Verbatim Text & Constant Alignment

`frontend/src/components/shared/ScientificDisclosure.tsx` and `tests/test_phase9_disclosure_contracts.py` verify the exact Phase 9 verbatim strings (`CALIBRATION_DISCLOSURE` / `DISCLOSURE_PHYSICS_CALIBRATION` and `PROTECTED_REGION_DISCLOSURE` / `DISCLOSURE_PROTECTED_REGION_VULN`). Retain these exact constants (moved to `frontend/src/utils/disclosures.ts` or kept in `ScientificDisclosure.tsx` with unused UI widgets removed):

- **`DISCLOSURE_PHYSICS_CALIBRATION`:**
  > FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions.
- **`DISCLOSURE_PROTECTED_REGION_VULN`:**
  > Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions.

Both strings MUST appear verbatim inside `Data & Provenance -> Scientific Scope & Limitations`.

---

## 3. Single Minimal Global Indicator (`TopBar.tsx`)

Replace the `AccessibleCaveatButton` popover + caveat badges in `TopBar.tsx` with a single quiet icon navigation button:

| Property | Specification |
|---|---|
| **Component & Icon** | Native `<button type="button">` rendering `<Info className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />` (`16×16px` visual glyph; `h-8 w-8` hit target so layout stays single-row `md:h-14` without cramping). |
| **Visual Restraint** | Muted secondary theme color (`text-text-secondary hover:text-text-primary hover:bg-elevated/60`), transparent resting background, **zero** amber fill (`#2B2111`), **zero** warning triangle (`AlertTriangle`), **zero** large badge, **zero** popover. |
| **Tooltip & ARIA** | `title="Scientific scope and limitations"` and `aria-label="Scientific scope and limitations"`; set `aria-current="location"` or subtle active ring only when already viewing `#scientific-scope-limitations`. |
| **Keyboard & Focus** | Native `<button>` focusable in header tab order; inherits `:focus-visible { outline: 2px solid var(--color-accent-bright); outline-offset: 2px; }` (`index.css`), meeting WCAG `Focus States` (`>= 3:1` perimeter contrast). |
| **Global Visibility** | Rendered on the right cluster of `TopBar` across **all** views (`twin`, `containment`, `analytics`, `blackout`, `provenance`) — move it **outside** `{!isIntelView && ...}` so BLACKOUT Intel also has the global shortcut while the twin data-origin pill stays hidden on BLACKOUT. |
| **Click Action** | Calls a `CommandContext` helper (`openScientificScope()`) that sets `activeView = 'provenance'` and triggers focus + smooth scroll (instant under `prefers-reduced-motion: reduce`) to `#scientific-scope-limitations`. |

**Hard Rule:** **ZERO** duplicate caveat `(i)` icons (`AccessibleCaveatButton`) anywhere else in the app (no `(i)` on `MapLegend`, `CellInspector`, `CommandOverviewView`, `ContainmentView`, `AnalyticsView`, `BlackoutView`, or `UnavailableMetricSlot`).

---

## 4. Canonical Disclosure Location: `Data & Provenance -> Scientific Scope & Limitations`

In `ProvenanceView.tsx`:

1. **Merge Overlapping Disclosures:**
   - Remove the standalone Card #6 (`Major Limitations`, lines 288–301) from the top summary grid and remove the separate `ScientificDisclosureNote` (`provenance-release-disclosures`, lines 304–332).
   - Rebalance the top summary grid from 6 cards to **5 cards** (`grid gap-3.5 sm:grid-cols-2 lg:grid-cols-6` where the first 3 cards span `lg:col-span-2` and the bottom 2 cards span `lg:col-span-3`, OR `lg:grid-cols-5` / 2-row 3+2 clean grid) so there is zero empty grid slot at `768px`, `1280px`, and `1440px`.
2. **Place Unified Canonical Section (`#scientific-scope-limitations`):**
   - `<section id="scientific-scope-limitations" tabIndex={-1} aria-labelledby="scope-limitations-heading" className="scroll-mt-4 rounded-xl border border-border-strong bg-card p-4 sm:p-5 focus:outline-none">`
   - Heading: **`Scientific Scope & Limitations`** (neutral slate surface `bg-card` + subtle `border-border-strong`, **not** a loud full-card amber warning wall).
   - Unify the view title consistency: `TopBar` shows `'Data & Provenance'` (`VIEW_LABEL.provenance`); align `ProvenanceView` `<h2>` to **`Data & Provenance`** (and `SidebarNav` tooltip to `"Data provenance, scientific scope & limitations, validation findings, and audit records"`).
3. **Interactive Central `Scientific Scope & Limitations` Card / `/generative_ui` Explorer Alignment:**
   - Design the card as a compact, single-panel interactive explorer (implementable directly in React + Tailwind inside `ProvenanceView.tsx` and structurally aligned with `/generative_ui` interactive widget rules):
     - **Compact Single Filter Strip (`flex flex-wrap gap-1.5`):** 4 keyboard-accessible filter pills (`role="tablist"` or `aria-pressed` buttons):
       1. `All` (default — shows both verbatim blocks + concise material scope summary so tests/users opening `ProvenanceView` immediately see both verbatim disclosures!)
       2. `Physics & Calibration` (`DISCLOSURE_PHYSICS_CALIBRATION` + active dataset/model context)
       3. `Protected Regions` (`DISCLOSURE_PROTECTED_REGION_VULN` + `ASSET_EXPOSURE_DATA_UNAVAILABLE` / Tier 1 disabled status + zero-substitution `null`/`NaN` → `—` rule)
       4. `Scope & Non-Claims` (material limits: not calibrated to Ooty/Nilgiris wildfires, not certified for operational dispatch or life safety, missing predictive features count linking to Section 5, non-claims count linking to Section 6)
     - **Live State Readout Strip (non-fabricated, read directly from context):**
       - Active Mode (`MODE_A_SYNTHETIC` / `MODE_B_REAL_CONTEXT` / `MODE_C_REAL_DEMO_SIM`)
       - Calibration Status: `UNCALIBRATED` (muted pill, not amber warning banner)
       - Protected-Region Exposure: `— (Unavailable offline)` (`effective_asset_tier_enabled === false`)
       - Missing Features: `{missingFeatureEntries.length}` (button jumps/expands Section 5)
       - Non-Claims: `{manifest.non_claims.length}` (button jumps/expands Section 6)
     - **`/generative_ui` Alignment Constraints (if exported/previewed as a standalone or inline HTML artifact):**
       - Use semantic CSS variables (`bg-[var(--card)]`, `text-[var(--foreground)]`, `text-[var(--muted-foreground)]`, `border-[var(--border)]`) with no hardcoded `:root` fallbacks or host-internal tokens.
       - Never use `h-screen` / `min-h-screen` / `100vh` / fixed-height nested `overflow-y-auto` lists inside inline widgets; keep controls to one compact filter strip; respect `prefers-reduced-motion` and `>= 12px` minimum font size.
       - Inside the FIRELINE React app itself, keep 100% offline Tailwind v4 tokens (`src/index.css`), zero external `<script>`/`<link>` CDN dependencies.
4. **Keep Genuine Data-Quality & Diagnostic Findings Strictly Separate:**
   - Card #4 (`Dataset Validation Status` — `errorCount`, `warningCount`, `infoCount`), the `Data-Quality Warnings` callout (`topWarnings`), and `AuditAccordion` #1 (`1. Detailed dataset validation`) remain completely separate sections below `Scientific Scope & Limitations`.
   - Operational/dataset validation warnings (e.g., `RAW_S04_IGNITION_WATER`, missing real-weather observations) are diagnostic data facts and MUST NOT be merged into general release disclaimers.

---

## 5. File-by-File Cleanup & Removal Inventory

Every audited file in `frontend/src/` and its exact Part B action:

| File | Exact Elements to Remove / Replace | Exact Elements to Preserve |
|---|---|---|
| `components/layout/TopBar.tsx` | **Remove** `AccessibleCaveatButton` (lines 140–170), its popover JSX, `DISCLOSURE_PHYSICS_CALIBRATION`, `DISCLOSURE_PROTECTED_REGION_VULN`, and `ScientificStatusBadge` imports (`UNCALIBRATED`, `UNAVAILABLE`). **Add** single minimal `Info` button (`16px`, muted `text-text-secondary`, `title="Scientific scope and limitations"`, `aria-label="Scientific scope and limitations"`, visible on all views including `blackout`, clicking calls `openScientificScope()`). | `FIRELINE` brand, `VIEW_LABEL`, `Scenarios` button & `<select>`, `Live`/`Offline` indicator, and genuine data-origin pill (`prov.shortLabel` / `prov.compactMobile`) on non-BLACKOUT views. |
| `components/layout/SidebarNav.tsx` | **Clean** line 18 `twin` `description` tooltip string (`"(experimental, uncalibrated)"` → `"Simulated wildfire digital twin, fleet positions, and playback"`). Update `provenance` `description` to mention `"scientific scope & limitations"`. | `warningCount` badge on `provenance` nav item (lines 99–105 — genuine data-quality diagnostic count). |
| `components/layout/ScenarioPickerModal.tsx` | **Remove** `<ScientificDisclosureNote id="scenario-picker-release" ...>` (lines 157–167) and `<ScientificStatusBadge kind="UNCALIBRATED" compact />` on every scenario card (line 196). Remove unused disclosure imports. | Genuine data-origin pill (`prov.shortLabel` on lines 191–195), `Active` badge, scenario specs, expandable technical config, and `Static Terrain Context — Real Ooty` card. |
| `components/layout/PlaybackBar.tsx` | *No changes needed* (contains zero general scientific disclosure UI). | `Wx Paused` (`PAUSED_WEATHER_UNAVAILABLE`) button, `+24`, `Run Full`, `Weather` button, Mode C `EST` wind pill, Mode B `Wind N/A`. |
| `components/map/DigitalTwinMap.tsx` | **Clean** 3D button hover `title` (line 750) from `"Experimental offline 3D terrain heightfield..."` to `"Offline 3D terrain heightfield (same exact 64×64 dataset)"`. | 3-mode switcher (`Synthetic`, `Real Terrain`, `Real + Est. Sim`), fail-closed `compatibility` error banner, Mode B/C context notice strip, `RAW S04 (WATER)` map marker, routes/units/wind overlays. |
| `components/map/DigitalTwin3DCanvas.tsx` | **Clean** canvas `aria-label` (line 664) `"Experimental 3D terrain..."` → `"3D terrain heightfield visualization..."`. | Top-left `3D Heightfield ({exaggeration}×)` relief-exaggeration honesty note (explains display-only Z-exaggeration, not a general calibration banner), `UNAVAILABLE_CELL_RGB` rendering. |
| `components/map/LayerControlPanel.tsx` | **Remove** `<ScientificStatusBadge kind="UNAVAILABLE" compact />` (line 206) and the extra uncalibrated-proxy paragraph (lines 213–215). On the disabled `Protected-Region Vuln.` button (`isReal`), render a quiet muted `—` indicator (`<span className="font-mono text-[11px] text-text-dim shrink-0" aria-label="Unavailable">—</span>`) with `note: 'Mode A S01 proxy only'`. | `ProvenanceBadge` (`MEASURED`, `SYNTHETIC`, `DERIVED`, `ESTIMATED`), `disabled={isReal}` on `vulnerability`, tactical overlay checkboxes, BLACKOUT Intel shortcut. |
| `components/map/MapLegend.tsx` | **Remove** `<ScientificStatusBadge kind="EXPERIMENTAL" compact />` (line 170), `<ScientificStatusBadge kind="UNAVAILABLE" compact />` (line 196), BOTH `<AccessibleCaveatButton>` instances (lines 180, 198), and disclosure imports. When `info.unavailable` is true, render `{info.title}: —` in neutral muted slate (`text-text-muted`, **never** `text-[#7DD9BE]`!). Keep concise Mode A label `Vulnerability Proxy (S01)`. | Burning/Burned/Suppressed/Water swatches, `hasFiniteValues` / `finiteRange` checks, `Heuristic Risk (Not Prob.)` label, uniform-moisture readout. |
| `components/map/CellInspector.tsx` | **Remove** BOTH `<AccessibleCaveatButton>` instances (lines 176, 196), `<ScientificStatusBadge kind="UNAVAILABLE" compact />` (line 213), and disclosure imports. In Modes B/C for `Protected-Region Vuln.`, render clean neutral `<span className="text-text-muted" aria-label="Unavailable (not 0)">—</span>` (never `0`!). Rename `Risk Index (Uncalib.)` → `Risk Index` (retaining `Heuristic index 0–100` in `title` or plain value). | `ProvenanceBadge` (`SYNTHETIC`, `MEASURED`, `ESTIMATED`), `CellState` readout, `Number.isFinite(...) ? ... : '—'` zero-substitution formatting, `Open Intel →` link, `Mask SHA-256`. |
| `components/shared/ScientificDisclosure.tsx` | **Retire/Remove** `ScientificStatusBadge`, `AccessibleCaveatButton`, `UnavailableMetricSlot`, and `ScientificDisclosureNote` from all non-Provenance surfaces (delete unused component exports or replace file with `utils/disclosures.ts` exporting only the two verbatim constants `DISCLOSURE_PHYSICS_CALIBRATION` and `DISCLOSURE_PROTECTED_REGION_VULN`, plus a dedicated `ScientificScopeCard` imported **only** by `ProvenanceView.tsx`). | Verbatim `DISCLOSURE_PHYSICS_CALIBRATION` and `DISCLOSURE_PROTECTED_REGION_VULN` constants. |
| `components/shared/Badges.tsx` | *No changes needed* (genuine data-origin `ProvenanceBadge` and operational `UnitStatusPill`). | All `ProvenanceBadge` variants and `UnitStatusPill` operational statuses (`UNAVAILABLE` unit status is operational, not scientific disclosure). |
| `components/shared/TerminalStatusBadge.tsx` | *No changes needed* (all 8 operational incident terminal statuses). | `EXTINGUISHED`, `CONTAINED`, `ACTIVE`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`. |
| `views/CommandOverviewView.tsx` | **Remove** `<UnavailableMetricSlot label="Protected-region exposure" compact />` at lines 238 (Mode B card), 325 (Fire Status card), and 649 (8-State & Logistics drawer). **Remove** `<ScientificDisclosureNote id="twin-rail-release" ...>` (lines 675–688). Remove disclosure imports. | Mode B `ProvenanceBadge`, `Fire Status` data-origin pill (`prov.compactMobile`), `TerminalStatusBadge`, `Contained ≠ Extinguished` notice, `activeAlerts` (`RAW S04`, `Wind shift active`, `Containment dispatch active`, `Weather Paused` + `Update Weather & Resume`), `Fleet Units` capacity/cooldown/water telemetry, `8-State & Logistics` operational diagnostics, `View Containment Plan` CTA. |
| `views/ContainmentView.tsx` | **Remove** `<ScientificStatusBadge kind="UNCALIBRATED" compact />` in header (line 238), `<UnavailableMetricSlot>` in Candidate Ranking header (line 363), `<ScientificDisclosureNote id="containment-limitations" ...>` amber card (lines 763–782), and `<ScientificStatusBadge kind="UNAVAILABLE" compact />` in tech contract strip (line 826). In `Selected vs Baselines` `<dl>` (line 561) and `Tier 1 Assets` contract box (line 826), render clean neutral `—` (`text-text-muted`, never `0`!) when `effective_asset_tier_enabled === false`. | `ProvenanceBadge kind="DERIVED"` & chart `ProvenanceBadge`s, `TerminalStatusBadge`, `No Containment Plan Available` empty state, `Recommended Strategy`, `Candidate Ranking` table, `Selected vs Baselines`, Recharts comparison charts, collapsible `Ranking Method, Comparison Contract & Benchmark Details` (`operational_certification: FALSE`, `Tier 1 · Asset Exposure` disabled explanation). |
| `views/AnalyticsView.tsx` | **Remove** `<ScientificStatusBadge kind="UNCALIBRATED" compact />` in header (line 339), `<ScientificStatusBadge kind="UNAVAILABLE" compact />` + `{DISCLOSURE_PROTECTED_REGION_VULN}` in Mode B notice (lines 389, 394), `<ScientificStatusBadge kind="UNCALIBRATED" compact />` + `<AccessibleCaveatButton>` in `Heuristic Ignition Risk (Step 0)` (lines 1060, 1065) and restyle the `risk_semantics` row from amber warning box (`border-[#856124] bg-[#2C2213]`) to neutral surface (`border-border-subtle bg-surface text-text-muted`), `<ScientificStatusBadge kind="EXPERIMENTAL" compact />` + `<UnavailableMetricSlot>` in `Forecast Confidence` card (lines 1132, 1143), and `<ScientificDisclosureNote id="analytics-release" ...>` (lines 1157–1171). | `ProvenanceBadge`s (`mainProv`, `DERIVED`, `ESTIMATED`, `MEASURED`, `SYNTHETIC`), Mode B context-only explanation, `Early stop` notice, `First missing: S...` weather coverage indicator, `Update Weather` button, all progression/strategy/utilisation/weather/landcover/risk charts, `Open Intel →` card (`LOW_CONFIDENCE` / `PRIOR_ONLY` labels). |
| `views/BlackoutView.tsx` | **Remove** `<ScientificStatusBadge kind="EXPERIMENTAL" compact />` in header (line 588), `<AccessibleCaveatButton>` next to `Advisory only` (line 957), `<ScientificDisclosureNote id="blackout-release" ...>` (lines 1027–1044), and `<UnavailableMetricSlot>` in `Provenance, Limitations & Audit Hashes` accordion (line 1070 — replace with clean neutral key-value line `Protected-region exposure: —`). | `Truth Isolated`, `Blind Inference · No Labels`, `LOW_CONFIDENCE` / `PRIOR_ONLY` readiness cards, `NOT_DIRECTLY_LABELLED` pill, `Late Packets Excl.`, `Advisory only` neutral pill, `Causal Weather`, `OpsAnalystPanel`. |
| `components/blackout/OpsAnalystPanel.tsx` | *Preserve as-is* (AI-generated non-command disclaimer and `DISABLED`/`BACKEND_UNAVAILABLE`/`OFFLINE_OR_UNAVAILABLE` errors are AI-safety & service errors, not general simulation disclosures). | `OPTIONAL · READ-ONLY`, `AI-GENERATED EXPLANATION — NOT A DISPATCH COMMAND`, error alerts. |
| `views/ProvenanceView.tsx` | **Merge** Card #6 (`Major Limitations`, lines 288–301) and `ScientificDisclosureNote` (`provenance-release-disclosures`, lines 304–332) into one canonical interactive **`Scientific Scope & Limitations`** section (`id="scientific-scope-limitations"`, `tabIndex={-1}`). Rebalance top summary grid to 5 cards (`3 + 2`). In Section 5 (`missing-features`, lines 699–717), remove `<ScientificStatusBadge kind="UNAVAILABLE" compact />` caution badge and duplicated full `DISCLOSURE_PROTECTED_REGION_VULN` wall, rendering a clean neutral feature-gap entry (`protected_assets_catalogue / protected_region_vuln_exposure` with status `— · Unavailable offline`). Unify `<h2>` to `Data & Provenance`. | Summary cards 1–5 (`Selected Scenario Provenance`, `Terrain Source`, `Environmental Inputs`, `Dataset Validation Status`, `Spatial & Layer Coverage`), `Data-Quality Warnings` callout (`topWarnings`), all 6 `AuditAccordion`s, `ProvenanceBadge kind="UNAVAILABLE"` and `UNAVAILABLE` coverage cell in Section 2 table (`coverage_pct === null`, never `0%`). |
| `state/CommandContext.tsx` | **Add** `provenanceFocusNonce: number` and `openScientificScope: () => void` (sets `activeView('provenance')` and increments `provenanceFocusNonce`; `ProvenanceView` observes `provenanceFocusNonce` to scroll & focus `#scientific-scope-limitations`). | All session, compatibility, diagnostics, and weather-pause state. |

---

## 6. Preservation Contract (Hard Invariants)

Part B implementation MUST NOT remove or weaken any of the following:

1. **Genuine Data-Origin Pills:**
   - `TopBar`: `prov.shortLabel` / `prov.compactMobile` (`Synthetic Simulation`, `Real Terrain Context`, `Real Terrain · Est. Conditions`).
   - `ScenarioPickerModal`: `prov.shortLabel` per scenario card.
   - `CommandOverviewView`: `MEASURED` badge on Mode B card, `prov.compactMobile` in `Fire Status`, `EST` on Mode C wind readout.
   - `LayerControlPanel`, `CellInspector`, `ContainmentView`, `AnalyticsView`, `ProvenanceView`: `ProvenanceBadge` (`MEASURED`, `OBSERVED`, `DERIVED`, `ESTIMATED`, `SYNTHETIC`, `EVALUATION_ONLY`, `UNAVAILABLE` layer row origin).
2. **Phase 9 Zero-Substitution `null` / `NaN` Semantics:**
   - `toFloat32` (`null` → `NaN`), `hasFiniteValues`, `finiteRange`, `UNAVAILABLE_CELL_RGB` (`[32, 38, 46]`), and `StaticFixtureAdapter` `real_ooty_public_v1` guards remain untouched (`tests/test_phase9_disclosure_contracts.py` must continue passing 100%).
   - Unavailable metric slots (e.g., Mode B/C `Protected-Region Vuln.` in `CellInspector`, `Tier 1 Protected-Region Exposure` / `Tier 1 Assets` in `ContainmentView`) render a clean neutral `—` placeholder (with accessible label `"Unavailable"`), **never** `0`, `0.0`, `0 ha`, or `0%`.
   - `MapLegend` unavailable layer label MUST use neutral muted slate (`text-text-muted`), never teal/green (`text-[#7DD9BE]`).
3. **Genuine Operational Incident Warnings & Safety Notices:**
   - Weather exhaustion / pause: `PAUSED_WEATHER_UNAVAILABLE`, `PlaybackBar` `Wx Paused`, `CommandOverviewView` `Weather Paused` alert + `Update Weather & Resume` CTA, `WeatherUpdateModal` missing report & `Real Ooty Terrain Synthetic Guard`.
   - API / backend errors: `App.tsx` `BackendDisconnectedPanel`, `BackendDisconnectedBanner`, `Request Error` (`role="alert"`), `DigitalTwinMap` fail-closed `compatibility` error, `BlackoutView` replay error.
   - Resource / tactical / safety states: `TerminalStatusBadge` (`RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `WEATHER_INPUT_EXHAUSTED`, `HORIZON_REACHED`, `CONTAINED` ≠ `EXTINGUISHED`), `UnitStatusPill` (`COOLDOWN`, `UNAVAILABLE`), `CommandOverviewView` `activeAlerts` (`RAW S04`, `Wind shift active`, `Containment dispatch active`) & `8-State & Logistics`, `AnalyticsView` `Early stop` & `First missing: S...`, `ProvenanceView` `Data-Quality Warnings` (`validation_findings` `ERROR`/`WARNING`) & `SidebarNav` `warningCount`, and `OpsAnalystPanel` AI non-command safety notice & service error alerts.

---

## 7. Implementation Verification Checklist (For Part B Execution)

- [ ] Only **one** minimal outlined `Info` icon (`16px`, muted secondary color, no amber fill, no triangle, no popover) exists in `TopBar.tsx`, visible on all 5 views, with `title="Scientific scope and limitations"` and `:focus-visible` ring, navigating straight to `ProvenanceView` `#scientific-scope-limitations`.
- [ ] **Zero** `AccessibleCaveatButton`, `ScientificDisclosureNote`, `ScientificStatusBadge`, or `UnavailableMetricSlot` remain outside `ProvenanceView.tsx`.
- [ ] `ProvenanceView.tsx` contains the single canonical `Scientific Scope & Limitations` interactive explorer (`#scientific-scope-limitations`) preserving verbatim `DISCLOSURE_PHYSICS_CALIBRATION` and `DISCLOSURE_PROTECTED_REGION_VULN`, while keeping `Dataset Validation Status` and `Data-Quality Warnings` visually separate.
- [ ] All unavailable metric slots display clean neutral `—` (never `0` or `0.0`); all genuine data-origin pills and operational warnings remain intact.
- [ ] `Push-Location frontend ; npm run typecheck ; npm run build ; Pop-Location` exits `0`, and `.\.venv\Scripts\python.exe -m pytest tests/test_phase9_disclosure_contracts.py -q` exits `0`.

# FIRELINE Digital Twin — Release Disclosures & Unavailable-Metric UX Specification

> **Hierarchy & Scope:** Overrides/extends `../MASTER.md` and `./command-twin.md` for scientific release disclosures, uncertainty/experimental badges, accessible caveats, and strict `UNAVAILABLE` metric handling across all FIRELINE views.
> **Implementation Ownership:** This document is the authoritative UI/UX design contract for Workstream 3/4 edits in `frontend/src/` and `docs/`. Keep all implementations 100% offline-capable (no external font CDNs, no runtime icon fetches, no fabricated client-side data).

---

## 1. Design Intelligence & Search Grounding (`ui-ux-pro-max` + `ui-styling`)

Executed via `.\.venv\Scripts\python.exe .agents/skills/ui-ux-pro-max/scripts/search.py`:

| Query | Domain / Stack | Outcome & Verified Guidance |
|---|---|---|
| `"disclosure banner scientific caveat" --domain ux` | `ux` | **0 results** in local CSV. Retried narrower queries below. |
| `"progressive disclosure" --domain ux` | `ux` | **1 result — Heading Line Balance:** Bound measure (`max-inline-size`), allow natural-wrap fallback, never force `<br>` breaks. |
| `"badge chip label wraps" --domain ux` | `ux` | **3 results — Compact Label Overflow (High):** Keep badge/pill labels on one line (`whitespace-nowrap`), bound only unpredictable text with `min-w-0`, and expose full detail to keyboard, pointer, and touch users (never hover-only `title` tooltips). **Contextual Live Badge Updates (High):** Do not make every badge a competing `aria-live` region; reserve `role="status"`/`aria-atomic="true"` for meaningful async updates only. |
| `"empty state unavailable metric" --domain ux` | `ux` | **3 results — Empty States (Medium):** Never render blank whitespace or silent zeroes; display a clear explanation + actionable next step (e.g., switch scenario, run full simulation, inspect provenance). **Active State / Deep Linking:** Visually distinguish active/pressed states. |
| `"tooltip accordion keyboard accessible" --domain ux` | `ux` | **3 results — Compact Control Semantics (Critical):** Never use clickable `<div>`s or hover-only reveal; use native `<button type="button">` with `aria-expanded` / `aria-pressed` and matching accessible names. **ARIA Labels & Keyboard Navigation (High):** Tab order matches visual order, zero keyboard traps, visible focus on every operable control. |
| `"dark mode status badge contrast" --stack react` | `react` | **0 results** in `stacks/react.csv`. Retried `"badge status" --stack html-tailwind` (**0 results**). Per `ui-ux-pro-max` contract, no verified stack CSV match exists; general React + Tailwind + WCAG 2.2 AA/AAA contrast verification is applied below. |
| `"dark mode contrast" --domain ux` | `ux` | **3 results — Contrast Readability & Color Contrast (High):** Maintain `>= 4.5:1` for normal body text on dark surfaces (never dim gray on gray). **Focus Appearance (Medium):** Use at least a `2px` perimeter with `>= 3:1` contrast (`outline: 2px solid ...; outline-offset: 2px`). |
| `"dark mode" --domain style` | `style` | **1 result — Dark Mode (OLED):** Low-emission dark surfaces, minimal glow, visible focus, `prefers-reduced-motion`, `>= 4.5:1` (target `7:1+` for primary/badge text). |
| `"warning alert info" --domain icons` | `icons` | **3 results:** Recommends Phosphor (`WarningCircle`, `Warning`, `Bell`) with contextual semantics (`aria-hidden="true"` beside visible text; accessible name on interactive icon triggers). **Repo Alignment:** `frontend/package.json` standardizes on `lucide-react@^0.511.0`; retain `lucide-react` (`FlaskConical`, `AlertTriangle`, `Ban`, `Info`, `ChevronDown`, `ChevronUp`, `ShieldOff`) to avoid mixing icon families or adding dependencies while strictly enforcing the same contextual ARIA semantics. |

---

## 2. Canonical Verbatim Release Disclosures

Workstream 3/4 MUST use these exact verbatim strings where full disclosures are rendered (and the exact collapsed headlines where space-constrained inline cards are used). Never fabricate calibration claims, Ooty/Nilgiris accuracy numbers, or operational certifications.

### Disclosure 1 — Physics Calibration & Experimental Status

- **Collapsed Card Headline (1-line scannable):**
  `Experimental & Uncalibrated Physics — Not empirically calibrated to Ooty/Nilgiris wildfires; not certified for operational dispatch or life safety.`
- **Full Verbatim Text (`DISCLOSURE_PHYSICS_CALIBRATION`):**
  > **Experimental & Uncalibrated Physics Model:** All wildfire spread rates, spotting transport, fuel-consumption rates, and suppression-effectiveness parameters in FIRELINE are uncalibrated software approximations operating on synthetic or estimated inputs. They have **not** been empirically calibrated against historical Ooty/Nilgiris wildfire behavior, fireline intensity measurements, or field crew production rates, and must **not** be used for real-world operational dispatch, evacuation, or life-safety decisions.

### Disclosure 2 — Protected-Region Vulnerability & Asset Exposure

- **Collapsed Card Headline (1-line scannable):**
  `Protected-Region Vulnerability Unavailable — Authoritative protected-asset footprints are absent offline; exposure metrics are UNAVAILABLE (never 0).`
- **Full Verbatim Text (`DISCLOSURE_PROTECTED_REGION_VULNERABILITY`):**
  > **Protected-Region Vulnerability & Asset Exposure Unavailable:** Authoritative protected-region boundaries, ecological receptor inventories, and community asset catalogues are **UNAVAILABLE** in this offline release (`ASSET_EXPOSURE_DATA_UNAVAILABLE`, `effective_asset_tier_enabled = false`). Consequently, `protected_region_vuln_exposure` cannot be computed and Tier 1 (Asset Exposure) is disabled in containment ranking. Missing exposure is never coerced to `0`, `0.0`, or a synthetic risk/vulnerability map; where shown in Synthetic Mode A (`S01`), the `Vulnerability Proxy (S01)` layer is strictly an uncalibrated scenario-conditional proxy (`0–100`), not real Ooty protected-region exposure.

---

## 3. Semantic Tokens & Badge Specifications

All colors integrate with `frontend/src/index.css` (`--color-void: #0a0f15`, `--color-surface: #101822`, `--color-card: #151f2b`, `--color-elevated: #1a2634`) and respect `command-twin.md` domain color restraint (never use bright green `#22C55E`, thermal fire orange/crimson `#EA6A25`/`#DC3E36`, or suppression teal `#55B7AA` for caveats/unavailable metrics).

### 3.1 `ScientificStatusBadge` Variants

| Badge | `lucide-react` Icon (`aria-hidden="true"`) | Text Hex | Fill Hex | Border Hex | Verified Contrast | Semantic Meaning |
|---|---|---|---|---|---|---|
| `EXPERIMENTAL` | `FlaskConical` | `#F2C36B` | `#2B2111` | `#856124` | Text/Bg **9.63:1**; Border/Card **2.96:1** | Reduced-order / prototype physics, 3D viewer, or particle advisory (`PRIOR_ONLY` / unvalidated). |
| `UNCALIBRATED` | `AlertTriangle` | `#F5C975` | `#2B2111` | `#8C6423` | Text/Bg **10.16:1**; Border/Card **3.14:1** | Parameters, risk indices (`0–100`), or spread/suppression outputs lack empirical Ooty/Nilgiris calibration. |
| `UNAVAILABLE` | `Ban` | `#B8C6D0` | `#202C36` | `#5A6E7F` | Text/Bg **8.15:1**; Border/Card **3.15:1** (Card) / **3.38:1** (Surface) | Authoritative input or metric is missing offline (e.g., `protected_region_vuln_exposure`, Mode B weather/sim). Neutral slate — visually distinct from `EXTINGUISHED` teal and `ERROR` crimson. |

**Badge Layout Rules (`ui-ux-pro-max` Compact Label Overflow):**
- Classes: `inline-flex shrink-0 items-center gap-1 rounded-md border font-sans font-semibold tracking-[0.02em] whitespace-nowrap`
- Sizing: `compact` = `px-1.5 py-0.5 text-[10px] leading-tight`; `default` = `px-2 py-0.5 text-[11px] leading-tight`.
- Badge text MUST NEVER wrap onto two lines. Icons (`h-3 w-3 shrink-0`, `strokeWidth={2}`) MUST carry `aria-hidden="true"` because the visible badge text supplies the accessible label.

### 3.2 Surface Contrast Rules for Disclosure Copy

- Primary disclosure headings: `--color-text-primary` (`#EDF2F4`).
- Disclosure body & verbatim caveat text: `--color-text-secondary` (`#B4C1CA` — **9.04:1** on `#151F2B` card, **9.71:1** on `#101822` surface, **9.85:1** on `#1B150C` amber notice card).
- Secondary metadata / contract codes: `--color-text-muted` (`#93A4B0` — **6.48:1** on `#151F2B`).
- **Forbidden for disclosure body text:** `--color-text-dim` (`#7F919E`, **5.10:1** on card, approaches threshold on elevated tints) — reserve `--color-text-dim` strictly for tertiary hashes/timestamps.

---

## 4. Restrained Component Architecture

Do NOT add global top-of-page warning banners or stacked full-width alert walls. Use three composable, restrained components modeled on `AuditAccordion` (`ProvenanceView.tsx`) and `Badges.tsx`:

### 4.1 `ScientificDisclosureNote` (Compact Collapsible Disclosure Card)

- **Props Contract:**
  - `id: string` (unique suffix for `aria-controls` / `aria-labelledby`)
  - `badges: Array<'EXPERIMENTAL' | 'UNCALIBRATED' | 'UNAVAILABLE'>`
  - `title: string` (short collapsed headline; `min-w-0` shrinkable)
  - `summary?: string` (optional 1–2 line summary shown only when `variant === 'card'`; omitted when `variant === 'inline'`)
  - `detail: string | ReactNode` (full verbatim Disclosure 1 and/or Disclosure 2 copy + provenance metadata)
  - `defaultOpen?: boolean` (MUST be `false` everywhere except `ProvenanceView`, where verbatim disclosures may default open)
  - `variant?: 'inline' | 'card'` (`'inline'` = 1-row `~36–44px` compact strip for side rails/drawers; `'card'` = `rounded-xl border border-[#7C5A21]/70 bg-[#1B150C]` or slate `#16202A` for `UNAVAILABLE`-only cards)
  - `actionLabel?: string` + `onAction?: () => void` (optional deep-link e.g. `"View Provenance →"`)
- **DOM & ARIA Contract:**
  - Outer container: `<aside aria-labelledby={`disc-title-${id}`}>` (static landmark/note; **never** `role="alert"` or `aria-live="polite"`, preventing screen-reader announcement storms when switching tabs).
  - Toggle control: Native `<button type="button" aria-expanded={open} aria-controls={`disc-panel-${id}`}>`. Never use a clickable `<div>`.
  - Expandable region: `<div id={`disc-panel-${id}`}>` rendered when `open === true` with border-top separator (`border-t border-border-subtle/70 pt-2.5 mt-2.5`).
  - Focus ring: Inherits `:focus-visible { outline: 2px solid var(--color-accent-bright); outline-offset: 2px; }` (**9.02:1** on `#151F2B` card, **9.69:1** on `#101822` surface).
  - Motion: Instant or `150ms` border/color transition; zero layout-shifting `transform: scale()` hovers; honors `prefers-reduced-motion: reduce`.

### 4.2 `AccessibleCaveatButton` (Keyboard- & Touch-Safe Replacement for Hover-Only `title` Tooltips)

Currently `TopBar.tsx`, `MapLegend.tsx`, `CellInspector.tsx`, `TerminalStatusBadge.tsx`, `ContainmentView.tsx`, `AnalyticsView.tsx`, and `BlackoutView.tsx` rely on native `title="..."` attributes for critical scientific caveats (e.g., `"Heuristic index 0-100 — NOT a calibrated wildfire probability"`, `"Mode A S01 only"`). Per `ui-ux-pro-max` (*Compact Label Overflow*: "expose full text to keyboard pointer and touch users; Don't: use a hover-only tooltip"), replace or supplement `title` caveats with `AccessibleCaveatButton`:

- **Anatomy:**
  - Native `<button type="button" aria-expanded={open} aria-controls={popoverId} aria-label={accessibleLabel}>` rendering `<Info className="h-3.5 w-3.5" aria-hidden="true" />` (hit target `min-h-[32px] min-w-[32px]` on `md+`, `min-h-[36px] min-w-[36px]` on `< sm`).
  - Clicking, pressing `Enter`, or pressing `Space` toggles a high-contrast disclosure popover (`id={popoverId}`, `role="region"`, `aria-label={accessibleLabel}`) styled `rounded-lg border border-[#5A6E7F] bg-[#101822] p-3 text-[12px] leading-snug text-text-secondary shadow-xl shadow-black/60`.
  - Dismissible via `Escape` key (returning focus to the trigger button) or outside pointer click.
  - Viewport-safe positioning: `max-w-[min(320px,calc(100vw-24px))]`; on `< sm` (`375px`), renders inline below the parent row (`w-full`) rather than an edge-clipping floating tooltip.

### 4.3 `UnavailableMetricSlot` (Explicit Non-Zero Empty / Unavailable Display)

- **Anatomy:** Compact inline or card slot rendering `<ScientificStatusBadge kind="UNAVAILABLE" />` + explicit reason (`Protected-region exposure unavailable`) + optional `AccessibleCaveatButton` carrying Disclosure 2.
- **Used in:** `ContainmentView` Tier 1 slot & contract strip, `CellInspector` `Vuln. Proxy` row (Modes B/C), `MapLegend` (`vulnerability` in Modes B/C), and `ProvenanceView` Missing Features.

---

## 5. Strict `UNAVAILABLE` Contract for `protected_region_vuln_exposure`

Because authoritative protected-region / ecological / community-asset footprints are absent offline (`ASSET_EXPOSURE_DATA_UNAVAILABLE`, `effective_asset_tier_enabled === false`), every UI surface referencing `protected_region_vuln_exposure`, `new_exposed_criticality_sum`, `new_exposed_assets_count`, or protected-region vulnerability MUST obey these hard rules:

| **BANNED (Never Render)** | **REQUIRED (Always Render)** |
|---|---|
| Rendering `0`, `0.0`, `0 ha`, `0 assets`, or `0%` when asset/protected-region data is missing. | Render `UNAVAILABLE` (`ScientificStatusBadge kind="UNAVAILABLE"`) or `N/A (Asset data unavailable)`. |
| Rendering `-`, `—`, blank whitespace, or silently omitting Tier 1 / `protected_region_vuln_exposure` without explanation. | Render Tier 1 / `Protected-Region Exposure` explicitly as `UNAVAILABLE` with Disclosure 2 explanation available on click/keyboard. |
| Styling missing exposure with teal/green (`OK`, `Protected`, `Safe`, `Low Risk`) or crimson crash errors. | Use neutral slate `UNAVAILABLE` palette (`#B8C6D0` on `#202C36`, border `#5A6E7F`). |
| Substituting `vulnerability_score_s01_proxy` (Mode A `S01` heuristic proxy) as real Ooty protected-region exposure, or plotting `0` series in Recharts bar/line charts. | Disable `vulnerability` layer in Modes B & C with `UNAVAILABLE` badge; in Mode A `S01`, label explicitly `Vulnerability Proxy (S01 · Uncalibrated 0–100)` and never label as protected-region exposure. |
| Fabricating protected-area polygons, buffer rings, or confidence intervals on the map or in `BlackoutView`. | Omit fabricated layers; display Disclosure 2 inside `ProvenanceView` and `ContainmentView`. |

---

## 6. Anti-Banner-Spam Placement Matrix Across All Views

**Global Restraint Invariant:**
1. **`TopBar.tsx`:** Remains single-row (`min-h-12 md:h-14`). Do **not** add a full-width top alert banner above or below `TopBar`.
2. **Per-View Cap:** Maximum **1** collapsed `ScientificDisclosureNote` per view/panel (except `ProvenanceView`, which is the dedicated governance/audit view).
3. **Map First:** Never place a multi-line disclosure box over the `64×64` `DigitalTwinMap` canvas or push the map below the fold.

| Surface / Component | Current Gap Observed | Placement & Component Spec (No Banner Spam) | Disclosures Covered |
|---|---|---|---|
| **1. `TopBar.tsx`** | Provenance pill uses hover-only `title="..."` (`#124-137`); no keyboard/touch caveat access. | Keep single compact provenance pill; pair with `AccessibleCaveatButton` (`aria-label="Provenance and calibration caveats"`) opening a concise popover with mode provenance + collapsed Disclosure 1 summary and `"Open Provenance →"` button. | Disclosure 1 (summary) |
| **2. `CommandOverviewView.tsx`** | Right rail (`308px`/`328px`) shows `Fire Status`, `Baseline vs Optimised`, `Events`, `Fleet Units`, `8-State & Logistics` with zero calibration or protected-region exposure disclosure. | Add **one** `variant="inline"`, `defaultOpen={false}` `ScientificDisclosureNote` (`EXPERIMENTAL`, `UNCALIBRATED`) docked at the bottom of the aside rail just above the keyboard-hint footer (`"Space play · ←/→ step · R reset"`). Inside `8-State & Logistics` expanded drawer (when open), add a 1-row `UnavailableMetricSlot` for `Protected-Region Exposure: UNAVAILABLE`. | Disclosure 1 (inline expandable) + Disclosure 2 (in diagnostics) |
| **3. `ContainmentView.tsx`** | Header has `DERIVED` + `TerminalStatusBadge` only; `Limitations & Uncertainty` card (`#728-741`) lacks verbatim calibration & Ooty non-certification wording; `Tier 1 Assets` (`#769`) shows plain text `UNAVAILABLE` without Disclosure 2 explanation or badge; `Selected vs Baselines` omits Tier 1 status. | **(a)** Add `UNCALIBRATED` badge in header beside `DERIVED`.<br>**(b)** In `Selected vs Baselines` `<dl>`, add `Protected-region exposure` row rendering `<UnavailableMetricSlot />` (`UNAVAILABLE` badge + `AccessibleCaveatButton` for Disclosure 2 — never `0`).<br>**(c)** In Contract Strip (`#769`), upgrade `Tier 1 Assets` value to `<ScientificStatusBadge kind="UNAVAILABLE" compact />`.<br>**(d)** Upgrade `Limitations & Uncertainty` card (`#728`) into a `ScientificDisclosureNote` (`variant="card"`, `defaultOpen={false}`, badges `EXPERIMENTAL`, `UNCALIBRATED`, `UNAVAILABLE`) with concise 2-line summary visible and expandable verbatim Disclosure 1 + Disclosure 2. | Disclosure 1 + Disclosure 2 (strict `UNAVAILABLE` Tier 1) |
| **4. `AnalyticsView.tsx`** | Header has only `mainProv`; Mode B notice explains missing simulation but omits protected-region unavailability; `Heuristic Ignition Risk (Step 0)` (`#1055-1064`) relies on hover `title` for raw semantics; bottom forecast card (`#1105-1129`) lacks `UNCALIBRATED` / `EXPERIMENTAL` badges. | **(a)** Add `UNCALIBRATED` badge in header.<br>**(b)** Upgrade `Heuristic Ignition Risk (Step 0)` callout (`#1059`) to include `<ScientificStatusBadge kind="UNCALIBRATED" compact />` + `AccessibleCaveatButton` (Disclosure 1).<br>**(c)** In Mode B context notice (`#387`), append 1 concise sentence: `Protected-region vulnerability exposure is UNAVAILABLE offline.`<br>**(d)** In `Forecast Confidence & Causal Replay` footer card (`#1105`), pair with `<ScientificStatusBadge kind="EXPERIMENTAL" compact />` and expand-on-click Disclosure 1 summary. | Disclosure 1 + Disclosure 2 (Mode B / risk context) |
| **5. `BlackoutView.tsx`** | Header has `Truth Isolated` & `Blind Inference` (`#529-540`), readiness cards show `LOW_CONFIDENCE` / `PRIOR_ONLY` (`#584-595`), but lacks explicit `EXPERIMENTAL` / `UNCALIBRATED` badge and Disclosure 1/2 context; right-panel cell inspector uses hover-only `title` on `Advisory only` (`#880`). | **(a)** Add `<ScientificStatusBadge kind="EXPERIMENTAL" compact />` in header next to `Truth Isolated`.<br>**(b)** Replace `title` on `Advisory only` (`#880`) with `AccessibleCaveatButton` explaining non-mutating experimental advisory (`PRIOR_ONLY`, uncalibrated).<br>**(c)** Inside `Provenance, Limitations & Audit Hashes` accordion (`#942-964`), include a `Protected-region exposure: UNAVAILABLE` line + verbatim Disclosure 1 & Disclosure 2 summary so the main map & causal projection chart remain completely uncrowded. | Disclosure 1 + Disclosure 2 (in audit drawer) |
| **6. `ProvenanceView.tsx`** | Card #6 (`Major Limitations`, `#297-311`) summarizes 3 bullets (`Not calibrated to observed Ooty wildfires`), and Section 6 lists `non_claims`, but verbatim Disclosure 1 and Disclosure 2 + `protected_region_vuln_exposure` contract are not surfaced in one canonical place. | Add a dedicated **Scientific Release Disclosures** `ScientificDisclosureNote` (`variant="card"`, `defaultOpen={true}` in ProvenanceView only!) directly beneath the 6 summary cards containing **verbatim Disclosure 1** (`EXPERIMENTAL`, `UNCALIBRATED`) and **verbatim Disclosure 2** (`UNAVAILABLE`), plus explicit `protected_region_vuln_exposure: ASSET_EXPOSURE_DATA_UNAVAILABLE` entry in Section 5 (`Missing predictive features`). | Verbatim Disclosure 1 + Verbatim Disclosure 2 |
| **7. `MapLegend.tsx` & `LayerControlPanel.tsx`** | `MapLegend.tsx` (`#58-66`) shows `Vulnerability Proxy: N/A` as green/teal text (`text-[#7DD9BE]`, `#125`) in Modes B/C — **dangerous false-safe hue!** `LayerControlPanel.tsx` (`#86-92`) marks `vulnerability` as `UNKNOWN` in real modes with hover-only `title="Mode A S01 only"`. | **(a) `MapLegend.tsx`:** When `baseLayer === 'vulnerability'` and `dataMode !== 'MODE_A_SYNTHETIC'`, render `Protected-Region Vulnerability:` + `<ScientificStatusBadge kind="UNAVAILABLE" compact />` (remove `text-[#7DD9BE]`!). In Mode A `S01`, label `Vulnerability Proxy (S01 · Uncalib.)` + `EXPERIMENTAL` badge.<br>**(b) `LayerControlPanel.tsx`:** Change `vulnerability` mask kind in real modes from `'UNKNOWN'` to `UNAVAILABLE` badge (`disabled={isReal}`), replace hover-only `title` with visible sub-label `Protected-region data unavailable offline`, and add a 1-line `variant="inline"` footer caption under `Masks & Derived Risk`: `Risk & vulnerability layers are uncalibrated proxies — not real exposure.` | Disclosure 1 + Disclosure 2 (color/label safety) |
| **8. `CellInspector.tsx` & Tooltips** | `Risk Index*` (`#168`) and `Vuln. Proxy` (`#179`) rely on hover-only `title="..."`; Mode B/C `Vuln. Proxy` shows plain `'N/A'` (`#185`). | **(a)** Add `AccessibleCaveatButton` next to `Risk Index` (Disclosure 1: uncalibrated `0–100` heuristic) and `Vuln. Proxy` (Disclosure 2).<br>**(b)** In Modes B/C, replace plain `'N/A'` on `Vuln. Proxy` with `<ScientificStatusBadge kind="UNAVAILABLE" compact />`. In Mode A, display `${vuln.toFixed(1)} / 100` with `(S01 proxy)` sub-note. | Disclosure 1 + Disclosure 2 |
| **9. Empty States** | `ContainmentView` no-opt state (`#116-148`), `CommandOverviewView` Mode B fleet (`#421-425`), `AnalyticsView` Mode B (`#387-397`). | Keep empty states informative and action-oriented (`ui-ux-pro-max` Empty States): never render blank cards or `0` placeholders. Include `UNAVAILABLE` badge where data is intentionally absent (`Mode B` fleet/simulation, `Tier 1` protected-region exposure) and preserve primary action buttons (`Run Full Simulation`, `Open Resource-Constrained Containment`, `Run with Estimated Conditions`). | Disclosure 2 + Honest mode isolation |

---

## 7. Responsive Layout & Touch Contracts

| Breakpoint | Layout & Component Behavior |
|---|---|
| **`1440×900` (Desktop Wide)** | `CommandOverviewView` `328px` rail keeps `ScientificDisclosureNote` (`variant="inline"`, collapsed) visible below `Fleet Units` without pushing `Fire Status` or `Baseline vs Optimised` off-screen. `AccessibleCaveatButton` popovers anchor inside the panel (`max-w-[320px]`) without clipping `TopBar` or map edges. |
| **`1280×800` (Laptop)** | `308px` rail accommodates `ScientificDisclosureNote` (`inline` header wraps badge + 1-line title cleanly; toggle button stays right-aligned `shrink-0`). `ContainmentView` & `ProvenanceView` 2-col/3-col grids stay balanced with zero clipped badges. |
| **`768×1024` (Tablet)** | Stacked Twin workspace; `ContainmentView` ranking table and `ProvenanceView` audit tables remain `overflow-x-auto` with `whitespace-nowrap` on `UNAVAILABLE` / `UNCALIBRATED` / `EXPERIMENTAL` badges so table columns never crush badge text. |
| **`375×812` (Mobile)** | Zero horizontal overflow (`scrollWidth === viewportWidth`). On `< sm`: badge + title stack (`flex-wrap`) while keeping each badge `whitespace-nowrap`; disclosure toggle & `AccessibleCaveatButton` expand hit targets to `>= 36×36px` (`min-h-9`); `AccessibleCaveatButton` renders its caveat panel **inline below the row (`w-full`)** instead of floating off-screen; `CellInspector` remains docked below the `64×64` map square. |

---

## 8. Pre-Implementation Verification Checklist for Workstream 3/4

- [ ] No `0`, `0.0`, `-`, or blank cell used anywhere for `protected_region_vuln_exposure` / Tier 1 Asset Exposure; `UNAVAILABLE` badge rendered in neutral slate (`#B8C6D0` on `#202C36`, border `#5A6E7F`).
- [ ] `MapLegend.tsx` does NOT style `Vulnerability Proxy: N/A` in `text-[#7DD9BE]` (teal/green false-safe color removed).
- [ ] Every hover-only `title="..."` scientific caveat (`TopBar`, `CellInspector`, `MapLegend`, `LayerControlPanel`, `ContainmentView`, `AnalyticsView`, `BlackoutView`) has a keyboard- & touch-accessible `AccessibleCaveatButton` or `ScientificDisclosureNote`.
- [ ] All interactive disclosure triggers use native `<button type="button">` with `aria-expanded` and `aria-controls`; `Escape` dismisses open caveat popovers and restores focus.
- [ ] Normal disclosure text uses `--color-text-secondary` (`#B4C1CA`, `>= 9.0:1`) or `--color-text-primary` (`#EDF2F4`), never `--color-text-dim`.
- [ ] Zero new npm packages added; all icons imported from `lucide-react` with `aria-hidden="true"` when paired with visible labels.
- [ ] `npm run typecheck`, `npm run build`, and `1440` / `1280` / `768` / `375px` visual/overflow checks pass with zero console errors.

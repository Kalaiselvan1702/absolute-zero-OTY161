# FIRELINE — Production-Grade Digital Twin UI/UX Refinement

## Mission

Refine the **existing FIRELINE frontend** into a professional, production-quality wildfire command-and-control digital twin. This is a visual, interaction, information-architecture, and usability refinement of the existing product—not a new application, not a generic AI dashboard, and not a replacement for the Python engine.

The design should feel like a serious geospatial emergency-operations product: precise, calm under pressure, information-dense but legible, scientifically honest, and visually memorable. Avoid generic AI-generated dashboard patterns, decorative gradients, excessive glassmorphism, oversized cards, neon accents, fake telemetry, and clutter.

## Required source documents — authoritative constraints

Read both supplied PDFs before changing the frontend:

1. `PS1_1(1).pdf` — original Mission 01: THE FIRELINE.
2. `PS1_THE_BLACKOUT_Participant_Release(1).pdf` — Mission 01 / 12th-Hour Bonus Mission: THE BLACKOUT.

Preserve every applicable requirement from both:

### Original FIRELINE mission
- Existing 64 × 64 spatial grid.
- 100 m cell resolution.
- 10-minute simulation interval.
- Physics-based fire simulation using terrain, vegetation/fuel, moisture, wind, and weather inputs.
- Predictive intelligence and vulnerable-region/risk analysis.
- Multi-agent firefighting coordination, including movement, capacity, and cooldown constraints.
- Resource optimisation and baseline-versus-optimised comparisons.
- Interactive visualisation of fire progression, risk, unit movement, routes, and containment.
- Quantitative performance reporting: burned area, containment time, resource use, travel distance, and adaptability.
- Core functionality must work offline. Software-only solution.

### THE BLACKOUT mission
- Reconstruct hidden wildfire state from incomplete and conflicting observations.
- Detect and manage unreliable multi-source sensor data under changing conditions.
- Show cell-level probability estimates for active burning, cumulative affected state, and new spread at 30 and 60 minutes.
- Show uncertainty; do not present estimates as known truth.
- At every checkpoint, only use packets with `available_step <= checkpoint_step`. Distinguish measurement `event_step` from packet `available_step`.
- Keep CAL01 development/evaluation truth separate from inference and blind-scenario runtime data.
- Process BLIND01 and BLIND02 at their supplied checkpoints without exposing their labels or future information.
- Keep existing firefighting units and operational constraints unchanged.
- Preserve offline operation.
- Clearly communicate that the challenge is a synthetic benchmark, not a field-certified wildfire forecast.

The UI must make these rules visible where relevant. It must never imply that a synthetic/estimated layer is measured Ooty data, or that a forecast probability is a deterministic fact.

## Workspace and strict scope

Repository: `E:\Ooty Hacks 2026\absolute_zero_fireline_package`

Frontend directory: `frontend/`

**This task may modify files inside `frontend/` only.**

Do not modify:
- `src/fireline/**` or any Python backend file.
- `tests/**`.
- `data/**`, `benchmarks/**`, or challenge source datasets.
- Phase 7.1, 7.2, or 7.3 implementation/contracts.
- Existing backend integration work.

Do not change simulation logic, numerical results, scenario definitions, grid alignment, masks, routes, unit capabilities, optimisation rankings, or data provenance to make visuals look better.

Before editing:
1. Inspect `git status --short`, `git diff`, and current `HEAD`.
2. Preserve all pre-existing tracked modifications and untracked files.
3. Inspect the current `frontend/` implementation, package scripts, design tokens, screenshots, and browser behaviour. Do not assume the older MVP plan is identical to the current code.
4. Identify the current data modes and fixture/adapter boundaries.
5. Produce a concise UI audit and implementation plan before writing. Then implement the approved scope in the same task without expanding into backend work.

One frontend writer only. Backend work may continue separately, but this task must not touch backend files or shared contracts.

## Design direction: premium emergency operations centre

### Visual identity

Create a distinctive, restrained visual system inspired by professional emergency operations centres, geospatial command systems, and high-end scientific instrumentation.

Recommended direction: dark operational shell with a high-clarity map canvas, carefully controlled thermal colours, and disciplined neutral surfaces. The map and operational data are the visual priority—not decorative UI.

Suggested semantic palette (refine after inspecting current implementation):
- App background: deep blue-charcoal, approximately `#0B1117`.
- Primary panel: `#121C25`.
- Elevated panel: `#192630`.
- Hairline/border: `#293743`.
- Primary text: `#EDF2F4`.
- Secondary text: `#A2AFB8`.
- Muted text: `#74838E`.
- Primary interaction/accent: restrained teal, approximately `#55B7AA`.
- Fire progression: clear ordered amber → orange → red/crimson semantics; reserve the brightest red for critical active-fire/front states.
- Water/non-burnable: distinct cool blue/slate family.
- Suppression/success: restrained teal/cyan, not the same colour as fire.
- Warning: amber. Error/critical: red. Informational: blue/cyan.
- Terrain/land-cover colours should be desaturated enough that fire, units, and selected layers remain legible.

These are starting tokens, not a requirement to force exact hex values. Check contrast and colour-blind distinguishability. Never rely on colour alone: pair critical states with shape, icon, border, label, or pattern.

Avoid using red and green as the only pair distinguishing two states. Avoid using red as a generic brand accent everywhere; red/orange should retain operational fire meaning.

### Typography

Use a restrained typographic system:
- UI/body: existing locally available sans-serif, preferably a clean modern system/Inter-like stack.
- Telemetry/numeric values: tabular numerals; use a locally available monospace only for dense identifiers, timestamps, coordinates, hashes, and technical values.
- No external Google Fonts or runtime font downloads. Offline is mandatory.
- Recommended hierarchy: page title 22–28 px; section title 16–18 px; body 14–15 px; dense table data no smaller than 12–13 px; KPI values 26–32 px; labels typically 12 px or larger.
- Use weight, spacing, and alignment to establish hierarchy—not giant headings or excessive bold text.
- Keep line lengths and label density readable. Numeric telemetry must align consistently.

### Spacing, shape, elevation

- Use a consistent 4/8 px spacing scale.
- Prefer 8–12 px corner radii for working panels; use larger radii sparingly.
- Fine borders and subtle elevation; avoid heavy shadows, excessive outlines, and translucent glass cards.
- Align cards, toolbars, legends, labels, and panel edges to a strict grid.
- Establish consistent component heights and control sizes.
- Use whitespace to separate sections; do not solve density by shrinking all text.

## Information architecture and screen refinement

Preserve the existing FIRELINE four-view architecture unless the audit identifies a compelling functional issue:

1. **Twin / Command Overview** — primary operational workspace.
2. **Containment Intelligence / Plan** — strategy and baseline comparisons.
3. **Analytics & Exposure / Charts** — progression, risk, weather, and operational performance.
4. **Provenance & Data Quality / Data** — source quality, coverage, missingness, uncertainty, and non-claims.

Do not redesign into a generic SaaS KPI dashboard. The digital twin map must remain the dominant workspace.

### Command shell

- Strong but compact top command bar: FIRELINE identity, current mission, active data mode, scenario/checkpoint, offline/system status, and clearly visible provenance status.
- Navigation should be obvious, compact, and consistent.
- Maintain a coherent map viewport with predictable controls and legible labels.
- Keep the playback/timeline controls accessible without covering the map or important layers.
- Make the layout work at 1440×900 and 1280×800 at minimum; also verify 1024px/tablet and narrow screens with deliberate stacking rather than clipped overlays.

### Twin / Command Overview

- Map is the main anchor (target roughly 60–70% of the available operational canvas on desktop, subject to actual viewport and existing components).
- KPI strip should show only high-value operational metrics with units and provenance.
- Fleet status should be concise and scannable; distinguish available, moving, suppressing, cooldown, and unavailable.
- Alerts should prioritise severity and time, with no decorative noise.
- Layer controls should be grouped into meaningful categories and not obscure the map.
- Cell inspector should provide clear cell identity, state, source/estimated status, relevant terrain attributes, and uncertainty where available.
- Wind indication must distinguish meteorological wind-from direction from propagation direction if both are displayed.
- Timeline should clearly express simulation step/time, playback state, speed, ignition/wind-shift/dispatch events, and checkpoint markers.

### Containment Intelligence

- Make the selected recommendation and its rationale immediately understandable.
- Show the five-tier lexicographic objective hierarchy in its true order.
- Explain why a candidate wins at the first decisive tier; do not invent a weighted overall score.
- Show baseline comparisons under equivalent conditions.
- Distinguish unavailable/null metrics from zero.
- Preserve statistical status and suppress confirmatory claims when the backend marks them suppressed.

### Analytics & Exposure

- Improve chart legibility, axis labels, units, gridlines, hover detail, and legend hierarchy.
- Avoid misleading dual axes or truncated scales.
- Show time windows and scenario identity on every chart.
- Distinguish measured/observed values, model estimates, derived metrics, and synthetic fixtures.
- Show forecast horizon as +30 min / +60 min, not as ambiguous “T+3/T+6” alone.

### Provenance & Data Quality

- Make data lineage, coverage, missingness, sensor-source quality, and known limitations easy to inspect.
- Use clear provenance classes such as `MEASURED`, `OBSERVED`, `DERIVED`, `ESTIMATED`, `SYNTHETIC`, `UNKNOWN`, and `EVALUATION ONLY` only where semantically accurate.
- Clearly distinguish `event_step` and `available_step` in sensor diagnostics.
- Explain that blind scenarios do not expose evaluation truth.
- Do not claim calibration, real-world validity, global optimality, or operational certification unless the data actually supports it.

## Optional 3D digital twin — enhancement, not replacement

Add an optional **2D / 3D** view mode only if it can be implemented reliably within the existing frontend architecture.

### Non-negotiable rules
- 2D remains the default, authoritative, fully functional view.
- 3D is a visualisation of the exact same current dataset, selected scenario, checkpoint, fire frame, unit states, routes, layers, and masks. It must not invent data or create a second simulation.
- No external map tiles, terrain APIs, satellite services, CDNs, or network dependencies.
- Use only locally available terrain/elevation and the existing grid transform/CRS metadata. Do not fabricate elevation or use a decorative terrain texture as data.
- Respect `burnable_mask` and authoritative water/built-up/non-burnable classes. Fire cells, burned surfaces, heat/glow, contours, and other fire overlays must never leak over non-burnable cells.
- Respect the three current geospatial modes and their dataset identities:
  - Mode A: Synthetic Dev — synthetic terrain and synthetic simulation only.
  - Mode B: Real Ooty Context Only — real context layers, no synthetic fire/unit/route overlays.
  - Mode C: Real Ooty Mask + Estimated Demo Simulation — matching real mask with explicitly estimated fuel/moisture/weather and synthetic demo ignition/fleet provenance.
- Never mix Mode A overlays with Mode B terrain. Preserve fail-closed dataset identity checks.
- Label vertical exaggeration and any rendering simplification. Never imply 3D perspective improves scientific accuracy.

### 3D implementation expectations
- Inspect existing dependencies first. Prefer a small, locally bundled Three.js implementation with lazy loading if no existing 3D stack is present. Do not add a heavy rendering framework without a measured reason.
- Build the terrain as a mesh/height field using the actual 64×64 elevation grid. Keep the same 100 m cell geometry and geospatial alignment.
- Represent fire/affected/suppressed cells using faithful cell overlays, restrained emissive materials, or thin extrusions; avoid cartoon flames or cinematic effects that obscure cell truth.
- Render firefighting units and routes as clearly distinguishable overlays, respecting route geometry and traversability.
- Add useful camera controls: orbit, pan, zoom, reset-to-north/top-down, and a modest vertical-exaggeration control if scientifically labelled.
- Synchronise selected cell, step, playback, scenario, layers, and provenance between 2D and 3D.
- Add a clear loading state and graceful fallback to 2D if WebGL is unavailable, context is lost, or performance is poor.
- Lazy-load 3D only after the user selects it; unload/dispose GPU resources when leaving the view.
- Keep keyboard access and provide an accessible 2D alternative for all essential information.
- If 3D quality, performance, or alignment cannot be guaranteed, ship the polished 2D experience first and leave 3D behind a clearly marked experimental opt-in. Do not compromise the core map.

## Functional and scientific constraints

- Do not change the canonical 64×64 grid, 100 m resolution, 10-minute step, 72-step horizon, scenario identities, or data transforms.
- Do not change the fire engine, resource rules, routes, optimisation objective ordering, or results.
- Preserve exact pixel-to-cell inspection and the existing authoritative raster masks.
- Burnability and agent traversability remain different concepts.
- Water and other non-burnable cells must reject ignition/spread and be protected from every visual fire effect.
- Preserve the current synthetic/real three-mode geospatial separation and identity fail-closed behaviour.
- Do not fabricate live API integration. If data is static fixture output, visibly say so. If a backend/API is unavailable, do not simulate a live connection badge.
- As BLACKOUT data integration evolves, UI contracts should be ready to display `P(burning)`, `P(affected)`, `P(newly affected +30m)`, `P(newly affected +60m)`, uncertainty, source disagreement, and observation availability—but do not populate these with fabricated probability values. Use explicit empty/not-yet-available states until actual backend outputs exist.
- CAL01 evaluation truth must be identifiable as evaluation-only and must never be presented as operational observations. BLIND01/BLIND02 must not show hidden labels.
- The operational core and frontend must remain offline-capable.

## Interaction quality

- Every visible control must work; remove or label nonfunctional controls rather than leaving dead affordances.
- Provide clear hover, focus, active, selected, disabled, loading, empty, and error states.
- Support keyboard focus, sufficient contrast, readable tooltips, and non-colour status cues.
- Avoid excessive animations; use motion only to communicate changing operational state. Respect reduced-motion preferences.
- Prevent text truncation, tooltip clipping, overlapping map banners, controls hidden behind viewport edges, or dropdowns that obscure critical data.
- Ensure map controls and legends do not cover unit labels, routes, compass, or selected-cell detail.

## Performance and offline requirements

- Keep the current 2D renderer fast and deterministic for 4,096 cells and 72 frames.
- Avoid unnecessary re-renders during playback; profile expensive layers.
- Use memoisation/canvas drawing carefully without compromising correctness.
- Bundle all required fonts, icons, libraries, textures, and assets locally.
- No runtime web requests. Verify with network disabled if possible.
- If adding 3D, measure bundle size and frame performance; lazy-load and provide fallback.

## Required implementation workflow

1. **Audit first:** inspect existing UI, screenshots, CSS tokens, components, three-mode behaviour, and known layout bugs.
2. **Design system:** define semantic tokens for colour, typography, spacing, radii, borders, shadows, chart palette, map palette, and status states.
3. **Information hierarchy:** refine command shell, map workspace, panels, charts, tables, provenance views, and responsive behaviour.
4. **Implement polish:** apply consistent reusable components; avoid one-off styling hacks.
5. **Optional 3D:** implement only after the 2D visual and functional audit passes.
6. **Regression:** preserve all existing 2D functionality, geospatial mode boundaries, mask clipping, dataset identity checks, layer toggles, playback, cell inspection, and scenario switching.
7. **Visual QA:** browser-test at 1440×900, 1280×800, 1024×768, and a narrow/mobile width. Capture screenshots of all four views and all three data modes. Check overlays, text, map sizing, dropdowns, tooltips, scrolling, and focus states.
8. **Build QA:** run frontend type-check, lint if configured, unit tests if configured, and production build. Verify no console/runtime errors.
9. **Offline QA:** verify app loads and all core views work with network disconnected; no remote requests.
10. **Report:** list exact files changed, before/after screenshots, design tokens, interaction changes, any 3D implementation and its limitations, QA dimensions, tests/build output, bundle-size impact, offline verification, and Git status.

## Acceptance criteria

- Frontend feels like a cohesive, professionally designed geospatial emergency-operations product—not a generic AI-generated dashboard.
- Clear typography hierarchy and consistent spacing; no tiny unreadable labels or arbitrary font sizing.
- Strong colour semantics for fire, water, suppression, uncertainty, warning, and provenance.
- Map remains the central operational workspace and is readable at target desktop resolutions.
- All four existing views are visually coherent and functionally intact.
- All three geospatial modes remain strictly separated and clearly labelled.
- No visual fire/glow/contour leakage onto non-burnable cells.
- Every visible metric is traceable to a real fixture/backend output or explicitly marked unavailable/estimated/synthetic.
- 3D, if delivered, is optional, lazy-loaded, data-faithful, offline, and never required for core operation.
- Existing backend, datasets, tests, and mission constraints remain untouched.
- Type-check and production build pass; browser QA shows no blocking defects.

## Final instruction

Prioritise correctness, legibility, coherence, and operational usability over visual spectacle. A judge should immediately understand the map, current fire state, data confidence, available resources, recommended action, and why that action was selected. The UI must make uncertainty and provenance visible without overwhelming the operator.

Do not report success based only on a successful build. Provide screenshots and evidence for the visual and functional acceptance criteria.

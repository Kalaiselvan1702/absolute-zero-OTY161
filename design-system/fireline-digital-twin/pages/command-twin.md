# FIRELINE Command Twin — Domain Overrides

> Overrides generic defaults in `../MASTER.md` to enforce FIRELINE's offline-first, scientifically honest geospatial command contract.

## 1. Offline-Safe Typography (Overrides Google Fonts CDN)

External font CDNs (`fonts.googleapis.com`) are strictly forbidden in offline/air-gapped execution. Retain the local stack in `frontend/src/index.css`:
- `--font-sans`: `"Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif`
- `--font-mono`: `"Cascadia Code", "Consolas", ui-monospace, SFMono-Regular, Menlo, monospace`
- All numeric metrics, coordinates, step counters, and areas MUST use `.tabular-nums`.

## 2. Domain-Specific Semantic Color Restraint (Overrides `#22C55E` Generic Accent)

Generic bright green (`#22C55E`) conflicts with vegetation landcover and confuses suppression vs. unburned fuel. Use FIRELINE's four-family non-overlapping palette:
- **Interaction & Suppression (Teal):** `--color-accent: #55B7AA`, `--color-accent-bright: #70CFC2`, `--color-suppress: #3AA99C`
- **Active Thermal Fire (Amber/Orange/Crimson):** `--color-fire-ember: #F0B44C`, `--color-fire-active: #EA6A25`, `--color-fire-core: #DC3E36`, `--color-fire-burned: #6C2824`
- **Water / Non-Burnable Barrier (Cool Blue):** `--color-water-deep: #1A4769`, `--color-water-edge: #60A9D8`
- **BLACKOUT Probabilities (Color-Blind-Safe Cividis):** `PROBABILITY_CIVIDIS_RAMP`, `ENTROPY_RAMP`, `CONFLICT_RAMP`

## 3. Terminal 8-State & Provenance Visual Grammar

- `CONTAINED` MUST use calm tactical teal/blue-green (`#55B7AA` / `#64B0E0`) and explicitly state interior fire remains active (`!= EXTINGUISHED`).
- `EXTINGUISHED` MUST use verified emerald/teal (`#4CC0A0`) only when `burning_cells === 0`, zero persisting fronts, and zero pending ignitions.
- `WEATHER_INPUT_EXHAUSTED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, and `HORIZON_REACHED` MUST use distinct amber/crimson warning badges with actionable recovery or honest limitation text.

## 4. Responsive Breakpoint Targets

- `1440×900` (Desktop Wide): Floating `WindCompass` (`xl:block`), full side rail (`328px`), horizontal `PlaybackBar`.
- `1280×800` (Laptop): Compact side rail (`308px`), full `DigitalTwinMap` canvas, zero clipping on `LayerControlPanel` or `CellInspector`.
- `768×1024` (Tablet): Stacked workspace (`DigitalTwinMap` above scrollable summary rail), responsive 2-column grids, scrollable wide audit tables.
- `375×812` (Mobile): Bottom-docked `SidebarNav`, non-occluding `CellInspector` sheet/card below map square, wrapped transport controls with >= 36px touch targets and zero horizontal page overflow.

# FIRELINE Data Inventory & Cleanup Report

All repository datasets, static exports, fixtures, benchmarks, and external BLACKOUT inputs are audited and classified below into the 7 required categories.

**Cleanup policy executed:** Zero raw official challenge data, regression fixtures, historical validation inputs, or pre-existing user files were deleted. Instead, confusing development scenarios (`S03_DRY_FUEL`, raw water-collision `S04_MULTI_IGNITION`, and static fixture manifests) were **removed from the normal user-facing scenario catalogue** served by `GET /api/scenarios` (`src/fireline/api/catalogue.py`), which now exposes **exactly 4 curated sample scenarios**:

1. `WOODLAND_BASELINE` — **Baseline Woodland Fire** (`SYNTHETIC DEMONSTRATION`)
2. `HIGH_WIND_SPREAD` — **High Wind Spread** (`SYNTHETIC DEMONSTRATION`)
3. `TERRAIN_BOUNDARIES` — **Terrain and Non-Burnable Boundaries** (`SYNTHETIC DEMONSTRATION` on measured real Ooty mask)
4. `RESOURCE_CONTAINMENT` — **Resource-Constrained Containment** (`SYNTHETIC DEMONSTRATION`)

---

## 1. User-Facing Demonstration Scenarios (Live Backend Catalogue)

Served authoritatively from `src/fireline/api/catalogue.py` (`GET /api/scenarios`, executed via `POST /api/simulations`):

| Scenario ID | Display Name | Underlying Engine Config | Dataset |
|---|---|---|---|
| `WOODLAND_BASELINE` | Baseline Woodland Fire | `S01_SINGLE_IGNITION`, moisture `×1.00`, seed `20261219` | `synthetic_dev_v0_1` |
| `HIGH_WIND_SPREAD` | High Wind Spread | `S02_WIND_SHIFT`, moisture `×0.85`, shift step `24`, seed `20261219` | `synthetic_dev_v0_1` |
| `TERRAIN_BOUNDARIES` | Terrain and Non-Burnable Boundaries | `EXPLICIT_ESTIMATED_SCENARIO`, real water/built-up mask, ignition `(42, 8)` | `real_ooty_public_v1` |
| `RESOURCE_CONTAINMENT` | Resource-Constrained Containment | `S04_MULTI_IGNITION_CORRECTED_DEMO`, West/East partition, `U01–U04` | `synthetic_dev_v0_1` |

## 2. Real Ooty Geographic Context (Measured — Preserved)

- `data/raw/real/copernicus/copernicus_dem_N11E076_window.tif` (`332,818` bytes) — Copernicus DEM GLO-30 window.
- `data/raw/real/worldcover/esa_worldcover_2021_N09E075_window.tif` (`105,443` bytes) — ESA WorldCover 2021 v200 window (`22` permanent water `code=80`, `672` built-up `code=50`).
- `data/raw/real/acquisition_manifest.json` (`1,335` bytes) — acquisition provenance.
- `data/processed/real/real_aligned_64x64.npz` (`46,212` bytes) — aligned canonical 64×64 EPSG:32643 real Ooty bundle.
- `data/manifests/real_reproducibility_manifest.json` (`14,371` bytes) — SHA-256 alignment manifest.
- `data/aoi_anchor_only.geojson` (`888` bytes) — approximate Ooty AOI anchor.
- `frontend/public/fixtures/real_ooty_basemap.png` (`447,998` bytes) — georeferenced local display basemap PNG (served for Mode B/C visual context).

## 3. Synthetic Ooty Demonstrations (Engine Inputs — Preserved, Filtered by API)

- `data/fireline_dev_64x64.npz` (`133,290` bytes) — synthetic 64×64 development terrain/fuel bundle.
- `data/weather_timeseries.csv` (`5,452` bytes) — 72-step synthetic regional weather forcing.
- `data/firefighting_units.csv` (`253` bytes) — 4 fictional firefighting units (`U01–U04`).
- `data/scenarios.json` (`1,767` bytes) — underlying raw scenario config (contains `S01`–`S04`; `S03_DRY_FUEL` and raw water-ignition `S04_MULTI_IGNITION` are **hidden** from the live API catalogue).
- `data/rasters/*.tif` (`6` GeoTIFFs, ~`76–15` KB each) — synthetic development raster mirrors.
- `data/dataset_summary.json`, `data/metadata.json`, `data/source_manifest.json`, `data/synthetic_preview.png`.

## 4. BLACKOUT Evaluation Datasets (External, Read-Only, Truth-Isolated)

Stored outside Git and loaded directly by `src/fireline/api/blackout_service.py`:

- `C:\Users\admin\Downloads\PS1_THE_BLACKOUT_Wind_Shift_Datasets` (nested `core_reference/` layout).
- `C:\Users\admin\Downloads\BLACKOUT_CAL01_HARNESS_INPUT` (flattened working copy, verified bit-for-bit identical SHA-256).
- `calibration_truth.csv` is loaded strictly inside temporary server-side pipeline calibration and immediately discarded — never exposed in API responses or frontend bundles.

## 5. Internal Regression Fixtures (Archived Offline — Not Used by Live App)

Retained strictly on disk so existing offline tests (`test_adaption_ops_analyst.py` and snapshot checks) continue passing without silent substitution into the live UI:

- `frontend/public/fixtures/blackout/*.json` (`15` scenario-checkpoint snapshots + `manifest.json`, ~`3.8 MB` total).
- `frontend/public/fixtures/scenarios/*.json` (`S01`, `S02`, `S03_DRY_FUEL`, `S04_MULTI_IGNITION_CORRECTED_DEMO`, `REAL_OOTY_SW_ESTIMATED_DEMO` — hidden from live frontend; `getFirelineAdapter()` strictly uses `HttpFirelineAdapter`).
- `frontend/public/fixtures/terrain.json`, `real_ooty_terrain.json`, `manifest.json`.
- `frontend/public/fixtures/mission01_evidence.json` (`7,806` bytes) — real imagery attribution metadata read server-side by `AuthoritativeCatalogue.get_evidence_payload()`.

## 6. Benchmarks & Research Experiments

- `benchmarks/phase_7_2_4/` — Phase 7.2.4 CRN, reproducibility, and seed-sensitivity benchmark runner, results JSON, and Markdown report.

## 7. Generated Reports & Exports (Outside Git)

- `E:\Ooty Hacks 2026\FIRELINE_BLACKOUT_DELIVERY_ARTIFACTS\` — `delivery_manifest.json`, `DELIVERY_REPORT.md`, `cal01_current_state_oof.csv`, `cal01_forecast_oof.csv`, `blind01_forecasts.csv`, `blind02_forecasts.csv`, `advisory_comparisons.json`, `historical_transitions_grouped_cv.json`.

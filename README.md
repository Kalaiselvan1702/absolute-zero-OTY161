# Absolute Zero — FIRELINE Development Dataset v0.1

## Important provenance warning

This package contains a **reproducible synthetic development dataset**. The 64×64 terrain, vegetation mosaic, fuel-load proxies, fuel-moisture values, weather series, ignition scenarios and firefighting-unit capabilities were procedurally generated. They are **not measured Ooty/Nilgiris observations** and must not be described as a validated real-world digital twin dataset.

The geographic anchor is an approximate 6.4 km × 6.4 km window centred near Ooty (11.4100° N, 76.6950° E), projected to UTM Zone 43N. The coordinates are included to make later public-source clipping convenient. They do not make the synthetic rasters geographically true.

Use this pack now to develop the ingestion contract, simulator, agents, optimisation, dashboard and reproducible tests. Then use `scripts/download_public_layers.py` to replace elevation and land-cover with real public-source layers when internet access is available. Fuel properties and local weather still require measured/source data or explicitly documented assumptions.

## Fixed problem constraints represented

- Grid: 64 rows × 64 columns
- Cell: 100 m × 100 m
- Total nominal area: 40.96 km² = 4,096 ha
- Simulation interval: 10 minutes
- Weather series: 72 steps = 12 hours
- Four fictional test firefighting units
- Four synthetic ignition scenarios

## Contents

```text
absolute_zero_fireline_package/
├── data/
│   ├── fireline_dev_64x64.npz
│   ├── metadata.json
│   ├── dataset_summary.json
│   ├── weather_timeseries.csv
│   ├── firefighting_units.csv
│   ├── scenarios.json
│   ├── aoi_anchor_only.geojson
│   ├── rasters/                 # Synthetic GeoTIFF layers
│   └── source_data/             # Destination for downloaded real layers
├── scripts/
│   ├── generate_dev_dataset.py
│   ├── validate_dataset.py
│   ├── download_public_layers.py
│   └── download_firms_archive.py
├── docs/
│   ├── DATA_DICTIONARY.md
│   └── REAL_DATA_ACQUISITION.md
├── prompts/
│   └── ANTIGRAVITY_PHASE_PROMPTS.md
├── requirements.txt
└── requirements-gis.txt
```

## Quick start on Windows

Recommended: Python 3.12+ for the geospatial stack (this workspace's `.venv` is verified on Python 3.13.12 with all required GIS and test wheels installed).

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python scripts/validate_dataset.py
python -m pytest -q
```

To regenerate the same synthetic dataset (do **not** overwrite during normal development):

```powershell
python scripts/generate_dev_dataset.py
```

The fixed random seed is recorded in `data/metadata.json`.

## Phase 1 Architecture Overview

The offline core data foundation lives under `src/fireline/`, strictly separated from raw files, future simulation kernels, and the UI:

```text
src/fireline/
├── config.py                  # Grid/time constants (64x64, 100 m, 10 min, 72 steps) & DatasetLoadConfig
├── contracts/
│   ├── provenance.py          # ProvenanceKind, LayerProvenance
│   ├── grid.py                # GridSpec (CRS, north-up affine transform, bounds, horizon)
│   ├── layers.py              # Layer2D (read-only defensive array copy), WorldCover labels
│   ├── weather.py             # WeatherSeries, WeatherStep, wind FROM->TO vector conversion
│   ├── units.py               # UnitSpec, UnitStatus
│   ├── scenarios.py           # IgnitionPolicy, IgnitionSpec, ScenarioEvent, ScenarioSpec
│   ├── validation.py          # ValidationFinding, FindingSeverity, CapabilityRequirement
│   └── dataset.py             # FirelineDataset (canonical container, capability checks, masking)
└── data/
    ├── validators.py          # Structural validation + Phase 0 anomaly diagnostics
    ├── adapters.py            # DatasetAdapter Protocol, AdapterRegistry, SyntheticDevAdapter
    └── loader.py              # Deterministic load_dataset() / load_dev_dataset() entry points
```

## Loading the Canonical Dataset in Python

```python
from fireline import (
    CapabilityRequirement,
    load_dev_dataset,
    wind_from_deg_to_grid_vector,
)

ds = load_dev_dataset()

print(ds.grid.shape, ds.grid.cell_size_m, ds.grid.horizon_minutes)  # (64, 64) 100.0 720
print(ds.provenance_summary())

# Effective fuel strictly masked by burnable_mask (raw fuel_load_kg_m2 remains untouched)
effective_fuel = ds.effective_fuel_load()

# Capability check for downstream modules
cap = ds.check_capabilities(
    CapabilityRequirement(
        component_name="physics_kernel",
        required_layers=("elevation_m", "fuel_load_kg_m2", "fuel_moisture_pct", "burnable_mask"),
        requires_weather=True,
    )
)
assert cap.satisfied

# Meteorological FROM -> propagation TO grid vector (drow, dcol)
step0 = ds.weather.get_step(0)
print(step0.wind_direction_from_deg, "->", step0.wind_direction_to_deg, step0.wind_grid_vector)
```

Custom or future organiser/add-on datasets can register an adapter implementing `DatasetAdapter` via `AdapterRegistry.register(...)` and populate `extra_layers` / `extra_tables` without altering core engine modules.

## Data Provenance & Validation Conventions

- Every spatial layer, weather series, and unit record carries a `LayerProvenance` tag using `ProvenanceKind` (`SYNTHETIC`, `MEASURED`, `DERIVED`, `ESTIMATED`, `UNKNOWN`).
- Missing real-world files fail loudly (`FileNotFoundError`) and are **never** silently replaced with synthetic data. Setting `DatasetLoadConfig(forbid_synthetic=True)` explicitly rejects synthetic adapters.
- **Read-only preservation:** `Layer2D.data` stores a write-protected copy (`write=False`). Original files under `data/` are never mutated.
- **Wind direction convention:** `wind_direction_from_deg` is meteorological **FROM** (clockwise from true North). Propagation vectors use `TO = (FROM + 180) % 360`, mapped on the north-up raster (`+drow = South`, `+dcol = East`) as `(drow, dcol) = (-cos(TO), sin(TO))`.
- **Temporal horizon convention:** The 72 weather records (`step = 0..71`, `elapsed_minutes = 0..710`) represent **interval-start** forcing over `[10k, 10(k+1))` minutes, spanning a total `720`-minute (`12`-hour) simulation horizon.

## Known Synthetic Dataset Limitations & Anomaly Diagnostics

`validate_dataset()` preserves raw arrays verbatim and emits structured `ValidationFinding` diagnostics for all four verified Phase 0 findings:

1. **`ASPECT_SIGN_MISMATCH` (`WARNING`):** Raw `aspect_deg` from `scripts/generate_dev_dataset.py` uses `atan2(-dzdx, dzdy_north)` instead of standard downslope `atan2(-dzdx, -dzdy_north)` (~95° mean error). Physics propagation (Phase 4) must derive directional slope directly from `elevation_m`.
2. **`WATER_CORRIDOR_PARTITION` (`WARNING`) & `UNIT_ON_NON_BURNABLE_LANDCOVER` (`INFO`):** Permanent water (`code=80`) spans all 64 rows, partitioning non-water terrain into West (`U01`, `U03`, 1,158 cells) and East (`U02`, `U04`, 2,811 cells) 8-connected components; `U04` also starts on Built-up (`code=50`). Fire burnability and agent traversability remain decoupled.
3. **`SCENARIO_IGNITION_NON_BURNABLE` (`WARNING`):** Raw `S04_MULTI_IGNITION` ignition `(20, 18)` lands on water (`code=80`). Default policy is `IgnitionPolicy.STRICT_REJECT`; a separate documented demo variant (`S04_MULTI_IGNITION_CORRECTED_DEMO`) is exposed in `dataset.demonstration_scenarios` without modifying `data/scenarios.json`.
4. **`NON_BURNABLE_FUEL_NOISE` & `NON_BURNABLE_CANOPY_NOISE` (`WARNING`):** 96/192 non-burnable cells have small positive synthetic fuel noise and 87/192 have canopy noise. Use `dataset.effective_fuel_load()` to enforce `burnable_mask == 0` as authoritative.

## Validation & Testing

```powershell
# Package structural check (original script)
python scripts/validate_dataset.py

# Full Phase 1 automated test suite
python -m pytest -q
```

## Source-data upgrade

See `docs/REAL_DATA_ACQUISITION.md`. The real-source downloader uses public Copernicus DEM GLO-30 and ESA WorldCover 2021 COGs to produce real elevation and land-cover arrays on the same 64×64 grid. NASA FIRMS requires a free MAP_KEY for API queries. ERA5-Land is accessible through the Copernicus Climate Data Store; account/API access is required for programmatic downloads.

A real DEM and real land-cover layer do not automatically provide real fuel load, fuel moisture, canopy fuel properties, fire perimeters or 10-minute fire-front truth. Keep those as separate provenance-tagged variables until reliable measurements are available.

## Scientific use and limitations

- Copernicus DEM GLO-30 is a digital surface model; vegetation/buildings can influence elevation values.
- WorldCover is land-cover classification, not a fuel-load map.
- FIRMS records are satellite thermal-anomaly/active-fire detections, not continuous fire perimeters and not guaranteed 100 m labels.
- ERA5-Land has a much coarser grid than the FIRELINE 100 m cells; use it as regional weather forcing, not invented per-cell weather measurements.
- Synthetic values are suitable for code-path testing, controlled scenarios and sensitivity analysis only.
- No physical spread model can be claimed as calibrated until its input assumptions and parameters are supported by relevant data and validation.

### Scientific Disclosures

- **Physics Calibration:** FIRELINE uses physics-informed wildfire simulation models, but the model parameters have not yet been sufficiently calibrated against real-world wildfire observations. Simulation outputs should therefore be interpreted as experimental estimates, not validated real-world predictions.
- **Protected-Region Vulnerability Exposure:** Protected-region vulnerability exposure is currently unavailable. FIRELINE does not yet provide a validated quantitative assessment of exposure or risk to protected regions.
- **Further Architecture & Phase 9 Validation:** See [docs/ARCHITECTURE_INDEX.md](docs/ARCHITECTURE_INDEX.md) and [docs/PHASE9_FINAL_INTEGRATED_VALIDATION.md](docs/PHASE9_FINAL_INTEGRATED_VALIDATION.md).

## Attribution sources

- Copernicus DEM: https://registry.opendata.aws/copernicus-dem/
- ESA WorldCover: https://esa-worldcover.org/en/data-access
- NASA FIRMS: https://firms.modaps.eosdis.nasa.gov/
- ERA5-Land: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
- Tamil Nadu Forest Department forest-fire management guide: https://www.forests.tn.gov.in/frontend/gos/Guide_Book_on_Forest_Fire_Management0.pdf

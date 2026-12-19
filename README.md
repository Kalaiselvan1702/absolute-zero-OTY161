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

Recommended: Python 3.12 for the geospatial stack. Keep any existing Python 3.14 installation; install Python 3.12 side-by-side if GIS wheels cause compatibility issues.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/validate_dataset.py
```

To regenerate the same synthetic dataset:

```powershell
python scripts/generate_dev_dataset.py
```

The fixed random seed is recorded in `data/metadata.json`.

## Use in Python

```python
import numpy as np
from pathlib import Path

root = Path(".")
data = np.load(root / "data" / "fireline_dev_64x64.npz")

elevation = data["elevation_m"]
landcover = data["landcover_code"]
fuel_load_proxy = data["fuel_load_kg_m2"]
fuel_moisture = data["fuel_moisture_pct"]
burnable_mask = data["burnable_mask"]

assert elevation.shape == (64, 64)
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

## Attribution sources

- Copernicus DEM: https://registry.opendata.aws/copernicus-dem/
- ESA WorldCover: https://esa-worldcover.org/en/data-access
- NASA FIRMS: https://firms.modaps.eosdis.nasa.gov/
- ERA5-Land: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
- Tamil Nadu Forest Department forest-fire management guide: https://www.forests.tn.gov.in/frontend/gos/Guide_Book_on_Forest_Fire_Management0.pdf

# Replace synthetic terrain/land-cover with public source layers

## Honest scope

The current development NPZ is fully synthetic. This guide provides an upgrade path to a geospatially grounded development twin anchored near Ooty. Do not call the current synthetic arrays real data.

The default approximate anchor is 11.4100° N, 76.6950° E; the 6.4 km × 6.4 km projected grid is in EPSG:32643. Inspect the resulting AOI in QGIS and adjust the centre to a forested patch before claiming it represents a specific forest management unit. The approximate anchor may include mixed land cover and is not an official forest boundary.

## 1. Copernicus DEM GLO-30

Source: https://registry.opendata.aws/copernicus-dem/

Public S3 bucket: `copernicus-dem-30m` (anonymous access; coverage is public but a small number of tiles may be withheld). The Ooty anchor falls in the nominal one-degree tile prefix `Copernicus_DSM_COG_10_N11_00_E076_00_DEM/`. The included script discovers the TIFF object under this prefix rather than assuming a fixed object suffix.

The product is a DSM, not a bare-earth DTM. It can include vegetation and built structures. Cite the Copernicus DEM licence and access date when using it.

## 2. ESA WorldCover 2021 v200

Source: https://esa-worldcover.org/en/data-access

Public S3 bucket: `esa-worldcover`, prefix `v200/2021/map/`. The Ooty anchor falls in the nominal 3×3-degree tile N09E075. The script searches the bucket for the corresponding Map GeoTIFF and reads only the target area through GDAL `/vsis3/`/COG access where supported.

WorldCover is land-cover classification, not measured fuel-load or fuel-moisture data. Cite the ESA WorldCover 2021 v200 product and include its requested attribution: © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.

## 3. Run the public raster fetcher

Install dependencies in a Python 3.12 environment:

```powershell
python -m pip install -r requirements-gis.txt
python scripts/download_public_layers.py
```

The script writes:

- `data/source_data/real_terrain_landcover_64x64.npz`
- `data/source_data/real_layers_source_manifest.json`

The output includes real elevation, derived slope/aspect, and real land-cover class codes, if the public source objects are accessible. It does not generate observed fuel moisture, fuel load or fire history.

If the `/vsis3/` read fails, check that the local GDAL/Rasterio build supports S3 virtual files. Do not silently fall back to synthetic data. You may use AWS CLI to inspect/list the public buckets, or use ESA's official viewer/download workflow.

## 4. NASA FIRMS historical fire detections

Sources:

- Main: https://firms.modaps.eosdis.nasa.gov/
- Free MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/map_key/
- Area API: https://firms.modaps.eosdis.nasa.gov/api/area

Get a free MAP_KEY and set it in PowerShell (do not commit it):

```powershell
$env:FIRMS_MAP_KEY = "YOUR_KEY"
python scripts/download_firms_archive.py --start 2023-03-01 --end 2023-03-31 --source VIIRS_NOAA21_SP
```

The script defaults to a small bbox around the Ooty anchor. Change `--bbox west,south,east,north` after confirming the chosen AOI. Use appropriate product availability dates for the chosen sensor.

FIRMS detections are hotspot observations. They are not continuous flame-front boundaries, exact ignition times or complete labels for every 100 m cell. Filter quality/confidence and aggregate with care. NASA's archive download service is also available for larger archival queries.

## 5. ERA5-Land weather

Source: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land

Use the CDS interface/API to retrieve a small area and time window around the selected AOI. Select, as available:

- 2 metre temperature (`t2m`)
- 10 metre U wind (`u10`)
- 10 metre V wind (`v10`)
- total precipitation (`tp`)
- volumetric soil water layer 1 (`swvl1`)

ERA5-Land is hourly and approximately 0.1° (~9 km) spatial grid. The model grid here is 100 m. Therefore use ERA5-Land as coarse regional weather forcing, not as observed weather for every simulation cell. Interpolate/hold between hourly samples for 10-minute simulation steps, documenting the method. Compute wind speed/direction from u10/v10 with a consistent meteorological convention.

CDS programmatic retrieval requires a user account and API credentials. Never place the user's `.cdsapirc` or tokens in the repository.

## 6. India-specific supporting sources

- Forest Survey of India archival fire data: https://fsiforestfire.gov.in/ArchivalData/Search
- Tamil Nadu Forest Department forest-fire management guide: https://www.forests.tn.gov.in/frontend/gos/Guide_Book_on_Forest_Fire_Management0.pdf
- NRSC/Bhuvan: https://bhuvan.nrsc.gov.in/

Inspect the terms, time coverage and spatial resolution of each product before incorporating it. Some regional fire-regime products are much coarser than 100 m and should be used only as context.

## 7. Data provenance contract

For every layer, record:

- source name and stable URL;
- product/version;
- access date;
- acquisition or observation period;
- native resolution and CRS;
- target CRS, grid transform and resampling method;
- units and nodata convention;
- whether the layer is measured, derived, estimated or synthetic;
- known limitations and license/attribution.

Keep all raw source files separate from processed data. Keep synthetic development layers in a separate folder. Never merge them into one unlabeled raster stack.

# FIRELINE data dictionary

## `fireline_dev_64x64.npz`

All arrays are 64×64 except scalar grid metadata. **Every layer in this NPZ is synthetic.**

| Array | dtype | Unit / coding | Meaning |
|---|---|---|---|
| `elevation_m` | float32 | metres | Synthetic surface elevation field |
| `slope_deg` | float32 | degrees | Derived from synthetic elevation |
| `aspect_deg` | float32 | degrees clockwise from north | Derived terrain aspect |
| `landcover_code` | uint8 | ESA WorldCover code vocabulary | Synthetic categorical mosaic; not ESA data |
| `fuel_load_kg_m2` | float32 | kg/m² | Synthetic class-based fuel proxy |
| `fuel_moisture_pct` | float32 | percent | Synthetic moisture parameter |
| `canopy_cover_fraction` | float32 | 0–1 | Synthetic canopy-cover proxy |
| `burnable_mask` | uint8 | 0/1 | Derived from synthetic land-cover classes |
| `latitude` | float64 | decimal degrees | Cell-centre geographic anchor coordinates |
| `longitude` | float64 | decimal degrees | Cell-centre geographic anchor coordinates |
| `grid_rows` | int16 | index | Row indexes |
| `grid_cols` | int16 | index | Column indexes |
| `cell_size_m` | float64 scalar | metres | 100 |

### Land-cover code vocabulary

| Code | ESA WorldCover label | Use in the synthetic example |
|---:|---|---|
| 10 | Tree cover | High fuel proxy |
| 20 | Shrubland | Medium-high fuel proxy |
| 30 | Grassland | Lower fuel proxy |
| 40 | Cropland | Low/medium fuel proxy |
| 50 | Built-up | Non-burnable in this example |
| 60 | Bare/sparse vegetation | Very low fuel proxy |
| 80 | Permanent water | Non-burnable |

This code vocabulary mirrors WorldCover class identifiers but does not imply the array was derived from WorldCover.

## `weather_timeseries.csv`

Exactly 72 rows at 10-minute intervals (12 hours). All rows are synthetic scenario forcing.

| Field | Unit | Meaning |
|---|---|---|
| `step` | integer | 0–71 |
| `elapsed_minutes` | minutes | step × 10 |
| `temperature_c` | °C | Synthetic air temperature |
| `relative_humidity_pct` | % | Synthetic relative humidity |
| `wind_speed_m_s` | m/s | Synthetic wind speed |
| `wind_direction_from_deg` | degrees from north | Meteorological direction wind comes FROM |
| `precipitation_mm_per_10min` | mm/10 min | Synthetic precipitation forcing (zero in this test pack) |
| `provenance` | text | `SYNTHETIC_SCENARIO_NOT_OBSERVATION` |

A deliberate wind-direction shift is included after step 24 to test dynamic adaptation.

## `firefighting_units.csv`

Four fictional software-test units. Speeds and capacities are illustrative, not based on real firefighting fleet specifications.

## `scenarios.json`

Four controlled ignition scenarios: single ignition, wind shift, dry-fuel sensitivity and multi-ignition. These are synthetic scenarios, not historical wildfire events.

## Grid convention

- CRS: EPSG:32643 (WGS 84 / UTM zone 43N)
- Grid: 64 rows × 64 columns
- Cell size: 100 m
- Cell area: 1 ha
- Total nominal area: 4,096 ha
- Raster row 0 is at the northern/top edge; columns increase eastward.
- Cell coordinate arrays store cell-centre latitude/longitude.

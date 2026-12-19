#!/usr/bin/env python3
"""Generate a reproducible SYNTHETIC 64x64 Fireline development dataset.

This dataset is deliberately synthetic. It is not a measured representation of
Ooty/Nilgiris terrain, vegetation, fuel moisture, or weather. Use it to develop
and test software contracts and algorithms. Replace the relevant layers with
real, licensed sources before describing the product as a geographically
validated digital twin.
"""
from __future__ import annotations
import json, csv, math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from affine import Affine
import rasterio
from rasterio.crs import CRS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RASTERS = DATA / "rasters"
RASTERS.mkdir(parents=True, exist_ok=True)
SEED = 20261219
N = 64
CELL_M = 100.0
# Approximate Ooty/Nilgiris anchor for a future real-data AOI. Synthetic layers
# are NOT observations at this location.
CENTER_LAT = 11.4100
CENTER_LON = 76.6950
CRS_UTM = "EPSG:32643"

rng = np.random.default_rng(SEED)
transformer_fwd = Transformer.from_crs("EPSG:4326", CRS_UTM, always_xy=True)
transformer_inv = Transformer.from_crs(CRS_UTM, "EPSG:4326", always_xy=True)
center_x, center_y = transformer_fwd.transform(CENTER_LON, CENTER_LAT)
left = center_x - (N * CELL_M / 2)
top = center_y + (N * CELL_M / 2)
transform = Affine(CELL_M, 0, left, 0, -CELL_M, top)
rows, cols = np.indices((N, N))
x = (cols + 0.5 - N/2) * CELL_M
y = (N/2 - rows - 0.5) * CELL_M

# Smooth, multi-scale synthetic hill/ridge field; dimensions and range are
# plausible for a test surface but are not copied from real DEM observations.
noise_a = gaussian_filter(rng.normal(0, 1, (N, N)), sigma=7)
noise_b = gaussian_filter(rng.normal(0, 1, (N, N)), sigma=2.5)
noise_c = gaussian_filter(rng.normal(0, 1, (N, N)), sigma=1.0)
ridge = 95*np.sin((x/2400) + 0.35*np.sin(y/1800)) + 55*np.cos(y/1900)
valley = -115*np.exp(-(((x+900)/950)**2 + ((y-500)/1500)**2))
elevation = 2150 + 105*noise_a/(noise_a.std()+1e-9) + 22*noise_b/(noise_b.std()+1e-9) + 6*noise_c + ridge + valley
# keep deterministic and plausible; still explicitly synthetic
emin, emax = float(elevation.min()), float(elevation.max())
elevation = 1800 + (elevation-emin)/(emax-emin) * 650
# derivatives: x increases east, y increases north
# array row decreases north, so dy derivative uses negative row axis
dzdy, dzdx = np.gradient(elevation, CELL_M, CELL_M)
# np.gradient first component grows southward; convert to north derivative
dzdy = -dzdy
slope = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))
aspect = (np.degrees(np.arctan2(-dzdx, dzdy)) + 360) % 360

# Spatially coherent categorical land-cover mosaic using ESA WorldCover class
# codes. These values are simulated, not sourced from ESA WorldCover.
veg_noise = gaussian_filter(rng.normal(size=(N, N)), sigma=4)
veg_noise = (veg_noise - veg_noise.mean())/(veg_noise.std()+1e-9)
moist_zone = np.exp(-(((cols-17)/5.0)**2 + ((rows-44)/15.0)**2))
landcover = np.full((N,N), 10, dtype=np.uint8)  # tree cover default
landcover[(veg_noise > 0.65) & (rows < 49)] = 20
landcover[(veg_noise > 1.15)] = 30
landcover[(veg_noise < -1.0) & (rows > 32)] = 60
landcover[(cols > 49) & (rows > 47) & (veg_noise > -0.3)] = 40
# small built-up cluster and narrow water corridor for non-burnable cells
built = ((cols-54)**2/22 + (rows-53)**2/17) < 1
landcover[built] = 50
water = (np.abs(cols - (12 + 0.20*rows + 2*np.sin(rows/8))) < 1.0)
landcover[water] = 80

# Synthetic fuel parameters. Class-based proxy values, deliberately uncertain.
base_fuel = {10:1.35, 20:0.78, 30:0.32, 40:0.42, 50:0.0, 60:0.08, 80:0.0}
fuel_load = np.zeros((N,N), dtype=np.float32)
for code, base in base_fuel.items():
    mask = landcover == code
    fuel_load[mask] = np.maximum(0, base + rng.normal(0, max(0.02, base*0.15), mask.sum()))
# moisture: spatial gradient + vegetation effect + controlled noise
fuel_moisture = 19 + 5*moist_zone + 2.5*(elevation-elevation.mean())/elevation.std() + rng.normal(0, 1.8, (N,N))
fuel_moisture = np.clip(fuel_moisture, 7, 38).astype(np.float32)
fuel_moisture[landcover == 80] = 100.0
canopy_cover = np.zeros((N,N), dtype=np.float32)
canopy_cover[landcover == 10] = 0.68
canopy_cover[landcover == 20] = 0.27
canopy_cover[landcover == 30] = 0.06
canopy_cover[landcover == 40] = 0.12
canopy_cover += rng.normal(0,0.035,(N,N))
canopy_cover = np.clip(canopy_cover, 0, 0.95).astype(np.float32)
burnable = np.isin(landcover, [10,20,30,40,60]).astype(np.uint8)

# geographic coordinate grids at cell centres
lon_grid = np.zeros((N,N), dtype=np.float64)
lat_grid = np.zeros((N,N), dtype=np.float64)
for r in range(N):
    for c in range(N):
        xx, yy = transform * (c+0.5, r+0.5)
        lon_grid[r,c], lat_grid[r,c] = transformer_inv.transform(xx,yy)

# 12h environmental forcing at 10-minute intervals: scenario data, not ERA5.
steps = 72
t = np.arange(steps)
phase = 2*np.pi*t/steps
temp = 23.5 + 3.0*np.sin(phase - 0.8) + 0.8*np.sin(phase*2)
rh = 54 - 14*np.sin(phase - 0.4) + 4*np.cos(phase*2)
wind_speed = 3.2 + 1.0*np.sin(phase+0.5) + rng.normal(0,0.15,steps)
wind_speed = np.clip(wind_speed, 0.6, 7.5)
wind_direction = (65 + 9*np.sin(phase) + rng.normal(0,2,steps)) % 360
# deliberate wind-shift event after 4h for dynamic scenario
wind_direction[24:] = (245 + 12*np.sin(np.arange(steps-24)*2*np.pi/(steps-24)) + rng.normal(0,2,steps-24)) % 360
wind_speed[24:] += 0.8
precip = np.zeros(steps)
weather_rows=[]
for i in range(steps):
    weather_rows.append({
        "step":int(i), "elapsed_minutes":int(i*10),
        "temperature_c":round(float(temp[i]),3),
        "relative_humidity_pct":round(float(np.clip(rh[i],20,90)),3),
        "wind_speed_m_s":round(float(wind_speed[i]),3),
        "wind_direction_from_deg":round(float(wind_direction[i]),3),
        "precipitation_mm_per_10min":float(precip[i]),
        "provenance":"SYNTHETIC_SCENARIO_NOT_OBSERVATION"
    })
with (DATA/"weather_timeseries.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(weather_rows[0].keys())); w.writeheader(); w.writerows(weather_rows)

# fire unit records; abstract test capacities, not real fleet specifications
units=[
 {"unit_id":"U01","row":8,"col":8,"travel_speed_m_s":4.0,"suppression_capacity_units":100,"suppression_rate_units_per_min":2.2,"cooldown_minutes":20,"status":"AVAILABLE"},
 {"unit_id":"U02","row":8,"col":55,"travel_speed_m_s":3.5,"suppression_capacity_units":85,"suppression_rate_units_per_min":2.0,"cooldown_minutes":25,"status":"AVAILABLE"},
 {"unit_id":"U03","row":55,"col":9,"travel_speed_m_s":3.8,"suppression_capacity_units":90,"suppression_rate_units_per_min":2.1,"cooldown_minutes":20,"status":"AVAILABLE"},
 {"unit_id":"U04","row":55,"col":55,"travel_speed_m_s":3.2,"suppression_capacity_units":75,"suppression_rate_units_per_min":1.8,"cooldown_minutes":30,"status":"AVAILABLE"},
]
with (DATA/"firefighting_units.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(units[0].keys())); w.writeheader(); w.writerows(units)

scenarios={
 "dataset_status":"SYNTHETIC_DEVELOPMENT_SCENARIOS_NOT_REAL_FIRE_EVENTS",
 "simulation_interval_minutes":10,
 "horizon_steps":72,
 "scenarios":[
  {"scenario_id":"S01_SINGLE_IGNITION","description":"Single central ignition under evolving regional weather.","ignitions":[{"row":31,"col":29,"step":0,"intensity":1.0}],"weather_profile":"weather_timeseries.csv"},
  {"scenario_id":"S02_WIND_SHIFT","description":"Single ignition with wind direction changing after step 24.","ignitions":[{"row":25,"col":30,"step":0,"intensity":1.0}],"weather_profile":"weather_timeseries.csv","events":[{"step":24,"type":"WIND_DIRECTION_SHIFT","note":"Already represented in weather_timeseries.csv; event is explanatory."}]},
  {"scenario_id":"S03_DRY_FUEL","description":"Synthetic drier-fuel sensitivity case; apply configured moisture multiplier 0.70.","ignitions":[{"row":40,"col":20,"step":0,"intensity":1.0}],"overrides":{"fuel_moisture_multiplier":0.70}},
  {"scenario_id":"S04_MULTI_IGNITION","description":"Two ignition points to exercise multi-agent coordination.","ignitions":[{"row":20,"col":18,"step":0,"intensity":1.0},{"row":43,"col":46,"step":6,"intensity":0.75}]}
 ]
}
(DATA/"scenarios.json").write_text(json.dumps(scenarios,indent=2),encoding="utf-8")

# archive NPZ data contract
np.savez_compressed(DATA/"fireline_dev_64x64.npz",
    elevation_m=elevation.astype(np.float32), slope_deg=slope.astype(np.float32), aspect_deg=aspect.astype(np.float32),
    landcover_code=landcover, fuel_load_kg_m2=fuel_load, fuel_moisture_pct=fuel_moisture,
    canopy_cover_fraction=canopy_cover, burnable_mask=burnable,
    latitude=lat_grid, longitude=lon_grid,
    grid_rows=np.arange(N,dtype=np.int16), grid_cols=np.arange(N,dtype=np.int16),
    cell_size_m=np.array(CELL_M),
)

# GeoTIFF layers (all synthetic, projected UTM 43N)
rasters = {
 "elevation_synthetic_m.tif":(elevation.astype(np.float32), "float32", -9999.0),
 "slope_synthetic_deg.tif":(slope.astype(np.float32), "float32", -9999.0),
 "aspect_synthetic_deg.tif":(aspect.astype(np.float32), "float32", -9999.0),
 "landcover_synthetic_code.tif":(landcover.astype(np.uint8), "uint8", 0),
 "fuel_load_proxy_synthetic_kg_m2.tif":(fuel_load.astype(np.float32), "float32", -9999.0),
 "fuel_moisture_synthetic_pct.tif":(fuel_moisture.astype(np.float32), "float32", -9999.0),
}
for name,(arr,dtype,nodata) in rasters.items():
    with rasterio.open(RASTERS/name,"w",driver="GTiff",height=N,width=N,count=1,dtype=dtype,crs=CRS_UTM,transform=transform,nodata=nodata,compress="deflate") as ds:
        ds.write(arr,1)
        ds.update_tags(AREA_NAME="Synthetic development grid anchored near Ooty; NOT real geospatial observations",PROVENANCE="SYNTHETIC")

# metadata and AOI polygon in lon/lat for display only; polygon is a nominal extent.
left_lon, bottom_lat = transformer_inv.transform(left, top-N*CELL_M)
right_lon, top_lat = transformer_inv.transform(left+N*CELL_M, top)
metadata={
 "dataset_name":"Absolute Zero Fireline Development Dataset v0.1",
 "status":"SYNTHETIC_DEVELOPMENT_DATASET",
 "warning":"All raster values and weather series in this package are synthetic. The geographic anchor is approximate and does not make these layers real measurements of Ooty/Nilgiris.",
 "seed":SEED,"grid":{"rows":N,"cols":N,"cell_size_m":CELL_M,"simulation_interval_minutes":10,"horizon_steps":steps,"crs":CRS_UTM,"transform":[transform.a,transform.b,transform.c,transform.d,transform.e,transform.f]},
 "anchor":{"name":"Approximate Ooty / Nilgiris development anchor","center_latitude":CENTER_LAT,"center_longitude":CENTER_LON,"note":"Use only to prepare a future AOI for clipping real sources; current raster data are synthetic."},
 "extent_lonlat":{"west":left_lon,"south":bottom_lat,"east":right_lon,"north":top_lat},
 "arrays":{"elevation_m":"synthetic surface elevation (m)","slope_deg":"derived from synthetic elevation (degrees)","aspect_deg":"derived aspect (degrees clockwise from north)","landcover_code":"synthetic classes using ESA WorldCover class-code vocabulary; not ESA observations","fuel_load_kg_m2":"invented class-based fuel proxy for software testing only","fuel_moisture_pct":"synthetic moisture parameter for sensitivity testing only","canopy_cover_fraction":"synthetic canopy cover proxy","burnable_mask":"derived synthetic mask; 1=burnable"},
 "landcover_codes":{"10":"Tree cover","20":"Shrubland","30":"Grassland","40":"Cropland","50":"Built-up","60":"Bare/sparse vegetation","80":"Permanent water"},
 "weather_provenance":"SYNTHETIC deterministic 72-step scenario; not ERA5/observed weather.",
 "units_provenance":"Synthetic test-unit capabilities; not real firefighting fleet specifications.",
 "fire_events_provenance":"Scenarios are synthetic ignition setups; not historical fire observations.",
 "reproducibility":"Run python scripts/generate_dev_dataset.py to regenerate with the same seed.",
 "real_data_replacement":"Use scripts/download_public_layers.py after installing dependencies and having internet access. See docs/REAL_DATA_ACQUISITION.md."
}
(DATA/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")

# AOI GeoJSON polygon (approximate geospatial anchor only)
geojson={"type":"FeatureCollection","name":"synthetic_development_extent_not_real_data","features":[{"type":"Feature","properties":{"status":"SYNTHETIC_ANCHOR_ONLY","note":"Do not interpret synthetic arrays as actual measured layers."},"geometry":{"type":"Polygon","coordinates":[[[left_lon,bottom_lat],[right_lon,bottom_lat],[right_lon,top_lat],[left_lon,top_lat],[left_lon,bottom_lat]]]}}]}
(DATA/"aoi_anchor_only.geojson").write_text(json.dumps(geojson,indent=2),encoding="utf-8")

# data quality summary
summary={
 "shape":[N,N],"cells":N*N,"cell_area_hectares":1.0,"total_area_hectares":N*N,
 "elevation_min_m":round(float(elevation.min()),2),"elevation_max_m":round(float(elevation.max()),2),
 "slope_min_deg":round(float(slope.min()),2),"slope_max_deg":round(float(slope.max()),2),
 "burnable_cell_fraction":round(float(burnable.mean()),4),
 "landcover_cell_counts":{str(int(k)):int((landcover==k).sum()) for k in np.unique(landcover)},
 "fuel_load_proxy_min_kg_m2":round(float(fuel_load.min()),4),"fuel_load_proxy_max_kg_m2":round(float(fuel_load.max()),4),
 "fuel_moisture_min_pct":round(float(fuel_moisture[burnable==1].min()),2),"fuel_moisture_max_pct":round(float(fuel_moisture[burnable==1].max()),2),
 "weather_steps":steps,"unit_count":len(units),"all_values_finite":bool(np.isfinite(elevation).all() and np.isfinite(slope).all() and np.isfinite(fuel_load).all() and np.isfinite(fuel_moisture).all())
}
(DATA/"dataset_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))

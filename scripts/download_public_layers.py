#!/usr/bin/env python3
"""Fetch and resample public Copernicus DEM + ESA WorldCover layers.

The script uses anonymous public AWS S3 access through GDAL's /vsis3/ driver.
It only reads the AOI-sized window from the COG; it does not sync entire global
products. Requires internet access and rasterio built with /vsis3 support.

AOI defaults to the approximate Ooty anchor recorded in data/metadata.json.
The 64x64 target grid matches the development pack. Outputs are REAL public
source rasters if and only if the source tiles are found and read successfully.
"""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path
import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.transform import Affine
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "data" / "metadata.json").read_text(encoding="utf-8"))
GRID = META["grid"]
N = int(GRID["rows"]); CELL = float(GRID["cell_size_m"]); CRS = GRID["crs"]
CENTER_LAT = float(META["anchor"]["center_latitude"])
CENTER_LON = float(META["anchor"]["center_longitude"])


def find_s3_key(bucket: str, prefix: str, predicate):
    client = boto3.client("s3", region_name="eu-central-1", config=Config(signature_version=UNSIGNED))
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
        if token: kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if predicate(key):
                return key
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "source_data"))
    parser.add_argument("--center-lat", type=float, default=CENTER_LAT)
    parser.add_argument("--center-lon", type=float, default=CENTER_LON)
    parser.add_argument("--cell-size-m", type=float, default=CELL)
    parser.add_argument("--size", type=int, default=N)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    size = args.size; cell = args.cell_size_m
    fwd = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    cx, cy = fwd.transform(args.center_lon, args.center_lat)
    transform = Affine(cell, 0, cx-size*cell/2, 0, -cell, cy+size*cell/2)

    # Copernicus DEM tile prefix: one-degree tile N11/E076 for the default AOI.
    lat_floor = math.floor(args.center_lat); lon_floor = math.floor(args.center_lon)
    dem_prefix = f"Copernicus_DSM_COG_10_N{lat_floor:02d}_00_E{lon_floor:03d}_00_DEM/"
    dem_bucket = "copernicus-dem-30m"
    dem_key = find_s3_key(dem_bucket, dem_prefix, lambda k: k.lower().endswith((".tif", ".tiff")))
    dem_resolution_note = "GLO-30 (nominal 30 m)"
    if not dem_key:
        # GLO-30 Public is not complete worldwide. Try the global GLO-90 tile.
        dem_bucket = "copernicus-dem-90m"
        dem_prefix_90 = f"Copernicus_DSM_COG_30_N{lat_floor:02d}_00_E{lon_floor:03d}_00_DEM/"
        dem_key = find_s3_key(dem_bucket, dem_prefix_90, lambda k: k.lower().endswith((".tif", ".tiff")))
        dem_prefix = dem_prefix_90
        dem_resolution_note = "GLO-90 (nominal 90 m fallback)"
    if not dem_key:
        raise RuntimeError(f"Could not locate Copernicus DEM COG in GLO-30 or GLO-90 for tile N{lat_floor:02d}/E{lon_floor:03d}. Check tileList.txt and source availability.")

    # ESA WorldCover map is distributed in 3x3 degree tiles. N09E075 covers
    # 9-12 N and 75-78 E for the default Ooty anchor.
    wc_lat = (lat_floor // 3) * 3
    wc_lon = (lon_floor // 3) * 3
    wc_tile = f"N{wc_lat:02d}E{wc_lon:03d}"
    wc_prefix = "v200/2021/map/"
    wc_key = find_s3_key("esa-worldcover", wc_prefix, lambda k: wc_tile in k and k.lower().endswith(".tif") and "map" in k.lower())
    if not wc_key:
        raise RuntimeError(f"Could not locate ESA WorldCover tile {wc_tile} in s3://esa-worldcover/{wc_prefix}. Use the official tile grid/download interface to confirm the tile key.")

    # GDAL virtual S3 access. Anonymous public reads only.
    os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
    os.environ["AWS_REGION"] = "eu-central-1"
    os.environ["AWS_DEFAULT_REGION"] = "eu-central-1"
    dem_uri = f"/vsis3/{dem_bucket}/{dem_key}"
    wc_uri = f"/vsis3/esa-worldcover/{wc_key}"
    profile = {"crs": CRS, "transform": transform, "width": size, "height": size}
    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", AWS_REGION="eu-central-1"):
        with rasterio.open(dem_uri) as src:
            with WarpedVRT(src, crs=CRS, transform=transform, width=size, height=size, resampling=Resampling.bilinear) as vrt:
                elevation = vrt.read(1).astype(np.float32)
                dem_nodata = vrt.nodata
        with rasterio.open(wc_uri) as src:
            with WarpedVRT(src, crs=CRS, transform=transform, width=size, height=size, resampling=Resampling.mode) as vrt:
                landcover = vrt.read(1).astype(np.uint16)
                wc_nodata = vrt.nodata

    if dem_nodata is not None: elevation[elevation == dem_nodata] = np.nan
    if wc_nodata is not None: landcover[landcover == wc_nodata] = 0
    if not np.isfinite(elevation).all():
        raise RuntimeError("Real DEM window contains nodata cells. Enlarge/shift AOI or inspect source coverage; do not silently fill with synthetic elevations.")

    # Derive terrain variables from real DEM using 100 m grid spacing.
    dzdy_south, dzdx = np.gradient(elevation, cell, cell)
    dzdy_north = -dzdy_south
    slope = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy_north**2))).astype(np.float32)
    aspect = ((np.degrees(np.arctan2(-dzdx, dzdy_north)) + 360) % 360).astype(np.float32)
    np.savez_compressed(out / "real_terrain_landcover_64x64.npz",
        elevation_m=elevation, slope_deg=slope, aspect_deg=aspect, landcover_code=landcover)
    tags = {"dem_bucket":dem_bucket,"dem_resolution":dem_resolution_note,"dem_key":dem_key,"worldcover_bucket":"esa-worldcover","worldcover_key":wc_key,
            "grid_crs":CRS,"grid_transform":list(transform)[:6],"status":"REAL_PUBLIC_SOURCE_LAYERS",
            "note":"Elevation and land-cover are sourced from public COGs; fuel moisture/load/weather are not supplied by these two sources."}
    (out / "real_layers_source_manifest.json").write_text(json.dumps(tags,indent=2),encoding="utf-8")
    print(json.dumps(tags,indent=2))
    print("Created:", out / "real_terrain_landcover_64x64.npz")

if __name__ == "__main__":
    main()

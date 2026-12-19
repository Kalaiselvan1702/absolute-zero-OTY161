"""Optional public-source acquisition helper for Copernicus DEM and ESA WorldCover.

Reuses the exact public AWS S3 source identifiers documented in
scripts/download_public_layers.py and docs/REAL_DATA_ACQUISITION.md, storing
AOI-window GeoTIFFs in their NATIVE CRS and resolution under data/raw/real/.
Never falls back to synthetic data if public access fails.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import rasterio
from affine import Affine
from botocore import UNSIGNED
from botocore.config import Config
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from fireline.contracts.grid import GridSpec
from fireline.data.raster import grid_bounds


def _find_s3_key(bucket: str, prefix: str, predicate) -> str | None:
    client = boto3.client(
        "s3",
        region_name="eu-central-1",
        config=Config(signature_version=UNSIGNED, connect_timeout=15, read_timeout=30),
    )
    token = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if predicate(key):
                return key
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    return None


def _download_cog_window_native(
    s3_uri: str,
    target_bounds_lonlat: tuple[float, float, float, float],
    output_path: Path,
    *,
    buffer_deg: float = 0.015,
) -> dict[str, Any]:
    """Read a buffered AOI window from a remote COG in native CRS/resolution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buffered = (
        target_bounds_lonlat[0] - buffer_deg,
        target_bounds_lonlat[1] - buffer_deg,
        target_bounds_lonlat[2] + buffer_deg,
        target_bounds_lonlat[3] + buffer_deg,
    )
    os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
    os.environ["AWS_REGION"] = "eu-central-1"
    os.environ["AWS_DEFAULT_REGION"] = "eu-central-1"
    with rasterio.Env(
        AWS_NO_SIGN_REQUEST="YES",
        AWS_REGION="eu-central-1",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    ):
        with rasterio.open(s3_uri) as src:
            src_bounds = transform_bounds("EPSG:4326", src.crs, *buffered, densify_pts=21)
            win = from_bounds(*src_bounds, transform=src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=win)
            win_transform: Affine = src.window_transform(win)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                height=int(data.shape[0]),
                width=int(data.shape[1]),
                count=1,
                transform=win_transform,
                compress="deflate",
            )
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(data, 1)
                dst.update_tags(
                    SOURCE_URI=s3_uri,
                    ACQUIRED_UTC=datetime.now(timezone.utc).isoformat(),
                    PROVENANCE="MEASURED_PUBLIC_SOURCE_WINDOW",
                )
            return {
                "output_path": str(output_path),
                "crs": src.crs.to_string(),
                "native_resolution": [abs(float(src.transform.a)), abs(float(src.transform.e))],
                "shape": [int(data.shape[0]), int(data.shape[1])],
                "dtype": str(data.dtype),
                "nodata": src.nodata,
            }


def acquire_public_geotiffs(
    grid: GridSpec,
    *,
    raw_real_dir: str | Path,
) -> dict[str, Any]:
    """Download native-resolution Copernicus DEM & ESA WorldCover AOI windows."""
    out_root = Path(raw_real_dir)
    bounds_utm = grid_bounds(grid)
    lonlat_bounds = transform_bounds(grid.crs, "EPSG:4326", *bounds_utm, densify_pts=21)

    center_x = (bounds_utm[0] + bounds_utm[2]) / 2.0
    center_y = (bounds_utm[1] + bounds_utm[3]) / 2.0
    inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    center_lon, center_lat = inv.transform(center_x, center_y)

    lat_floor = math.floor(center_lat)
    lon_floor = math.floor(center_lon)

    results: dict[str, Any] = {
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_bounds_lonlat": list(lonlat_bounds),
        "center_lonlat": [center_lon, center_lat],
        "sources": {},
        "errors": {},
    }

    # 1. Copernicus DEM GLO-30 (fallback GLO-90)
    # Explicitly exclude AUXFILES/ (EDM, HEM, FLM, WBM) and select the actual *_DEM.tif!
    def _is_dem_cog(key: str) -> bool:
        upper = key.upper()
        return (
            "/AUXFILES/" not in upper
            and upper.endswith("_DEM.TIF")
        )

    try:
        dem_bucket = "copernicus-dem-30m"
        dem_prefix = f"Copernicus_DSM_COG_10_N{lat_floor:02d}_00_E{lon_floor:03d}_00_DEM/"
        dem_key = _find_s3_key(dem_bucket, dem_prefix, _is_dem_cog)
        dem_res_note = "GLO-30 (nominal 30 m)"
        if not dem_key:
            dem_bucket = "copernicus-dem-90m"
            dem_prefix = f"Copernicus_DSM_COG_30_N{lat_floor:02d}_00_E{lon_floor:03d}_00_DEM/"
            dem_key = _find_s3_key(dem_bucket, dem_prefix, _is_dem_cog)
            dem_res_note = "GLO-90 (nominal 90 m fallback)"
        if not dem_key:
            raise RuntimeError(
                f"No Copernicus DEM elevation COG (*_DEM.tif) found for N{lat_floor:02d}/E{lon_floor:03d}."
            )
        dem_uri = f"/vsis3/{dem_bucket}/{dem_key}"
        dem_out = out_root / "copernicus" / f"copernicus_dem_N{lat_floor:02d}E{lon_floor:03d}_window.tif"
        dem_info = _download_cog_window_native(dem_uri, lonlat_bounds, dem_out)
        if not str(dem_info["dtype"]).startswith("float"):
            raise RuntimeError(
                f"Downloaded Copernicus DEM {dem_key} has unexpected non-float dtype {dem_info['dtype']}."
            )
        dem_info.update(
            {"bucket": dem_bucket, "s3_key": dem_key, "product_note": dem_res_note}
        )
        results["sources"]["copernicus_dem"] = dem_info
    except Exception as exc:  # report exact external error without fabricating
        results["errors"]["copernicus_dem"] = f"{type(exc).__name__}: {exc}"

    # 2. ESA WorldCover 2021 v200
    try:
        wc_lat = (lat_floor // 3) * 3
        wc_lon = (lon_floor // 3) * 3
        wc_tile = f"N{wc_lat:02d}E{wc_lon:03d}"
        wc_prefix = "v200/2021/map/"
        wc_key = _find_s3_key(
            "esa-worldcover",
            wc_prefix,
            lambda k: wc_tile in k and k.lower().endswith(".tif") and "map" in k.lower(),
        )
        if not wc_key:
            raise RuntimeError(
                f"No ESA WorldCover 2021 tile found for {wc_tile} under s3://esa-worldcover/{wc_prefix}."
            )
        wc_uri = f"/vsis3/esa-worldcover/{wc_key}"
        wc_out = out_root / "worldcover" / f"esa_worldcover_2021_{wc_tile}_window.tif"
        wc_info = _download_cog_window_native(wc_uri, lonlat_bounds, wc_out)
        wc_info.update(
            {"bucket": "esa-worldcover", "s3_key": wc_key, "tile": wc_tile}
        )
        results["sources"]["esa_worldcover_2021"] = wc_info
    except Exception as exc:  # report exact external error without fabricating
        results["errors"]["esa_worldcover_2021"] = f"{type(exc).__name__}: {exc}"

    manifest_file = out_root / "acquisition_manifest.json"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

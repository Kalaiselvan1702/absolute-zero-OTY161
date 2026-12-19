"""End-to-end offline tests for RealGeospatialAdapter, provenance, and Phase 1 regression."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine

from fireline import (
    CapabilityRequirement,
    DatasetValidationError,
    Era5IngestionConfig,
    Era5PrecipitationSemantics,
    LayerProvenance,
    ProvenanceKind,
    RealGeospatialConfig,
    load_canonical_grid_spec,
    load_dev_dataset,
    load_real_dataset,
)


def _write_fixture_raster(path: Path, arr: np.ndarray, crs: str, transform: Affine, nodata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=int(arr.shape[0]),
        width=int(arr.shape[1]),
        count=1,
        dtype=str(arr.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)


def test_real_geospatial_adapter_end_to_end_and_manifest(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    raw_dir = tmp_path / "raw_real"
    out_dir = tmp_path / "processed_real"

    rows, cols = np.indices(grid.shape)
    elev = (1900.0 + 5.0 * cols - 3.0 * rows).astype(np.float32)
    _write_fixture_raster(raw_dir / "copernicus" / "dem.tif", elev, grid.crs, t, -9999.0)

    lc = np.full(grid.shape, 10, dtype=np.uint8)
    lc[:, :5] = 80
    lc[50:, 50:] = 50
    _write_fixture_raster(raw_dir / "worldcover" / "wc.tif", lc, grid.crs, t, 0)

    (raw_dir / "firms").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "latitude": 11.41,
                "longitude": 76.695,
                "acq_date": "2023-03-10",
                "acq_time": "0930",
                "confidence": "n",
                "frp": 8.4,
            }
        ]
    ).to_csv(raw_dir / "firms" / "hotspots.csv", index=False)

    (raw_dir / "era5_land").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "timestamp_utc": "2023-03-10T09:00:00Z",
                "t2m": 296.15,
                "d2m": 286.15,
                "u10": 2.0,
                "v10": -1.0,
                "tp": 0.0,
            },
            {
                "timestamp_utc": "2023-03-10T10:00:00Z",
                "t2m": 297.15,
                "d2m": 285.15,
                "u10": 3.0,
                "v10": -1.0,
                "tp": 0.0,
            },
        ]
    ).to_csv(raw_dir / "era5_land" / "weather.csv", index=False)

    cfg = RealGeospatialConfig(
        target_grid=grid,
        derive_terrain=True,
        derive_burnable_mask=True,
        era5_config=Era5IngestionConfig(
            precipitation_semantics=Era5PrecipitationSemantics.DEACCUMULATED_HOURLY,
            precipitation_units="m",
        ),
        forbid_synthetic=True,
        processed_output_dir=out_dir,
    )
    ds = load_real_dataset(raw_dir, config=cfg)

    assert ds.has_layer("elevation_m")
    assert ds.has_layer("slope_deg")
    assert ds.has_layer("aspect_deg")
    assert ds.has_layer("landcover_code")
    assert ds.has_layer("burnable_mask")
    assert ds.weather is not None
    assert "firms_observations" in ds.extra_tables
    assert "era5_land_raw" in ds.extra_tables

    # Provenance checks
    summary = ds.provenance_summary()
    assert summary["elevation_m"] == "MEASURED"
    assert summary["landcover_code"] == "MEASURED"
    assert summary["slope_deg"] == "DERIVED"
    assert summary["aspect_deg"] == "DERIVED"
    assert summary["burnable_mask"] == "DERIVED"
    assert summary["weather"] == "ESTIMATED"
    assert "SYNTHETIC" not in summary.values()

    # Honest capability reporting: fuel layers must remain absent!
    cap = ds.check_capabilities(
        CapabilityRequirement(
            component_name="physics_fire_spread",
            required_layers=("elevation_m", "fuel_load_kg_m2", "fuel_moisture_pct"),
            forbid_synthetic=True,
        )
    )
    assert not cap.satisfied
    assert cap.missing_layers == ("fuel_load_kg_m2", "fuel_moisture_pct")

    # Manifest written with source checksums
    manifest_file = out_dir / "reproducibility_manifest.json"
    npz_file = out_dir / "real_aligned_64x64.npz"
    assert manifest_file.is_file()
    assert npz_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert "elevation_m" in manifest["source_files"]
    assert len(manifest["source_files"]["elevation_m"]["sha256"]) == 64
    assert manifest["provenance_summary"]["slope_deg"] == "DERIVED"


def test_real_adapter_forbids_synthetic_and_missing_required_layers(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    tif = tmp_path / "copernicus" / "syn_dem.tif"
    _write_fixture_raster(tif, np.full(grid.shape, 2000.0, dtype=np.float32), grid.crs, t, -9999.0)

    syn_prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="fake", units="m")
    with pytest.raises(DatasetValidationError) as exc_syn:
        load_real_dataset(
            tmp_path,
            config=RealGeospatialConfig(
                target_grid=grid,
                elevation_path=tif,
                elevation_provenance=syn_prov,
                forbid_synthetic=True,
            ),
        )
    assert any(f.code == "SYNTHETIC_DATA_FORBIDDEN" for f in exc_syn.value.findings)

    with pytest.raises(DatasetValidationError) as exc_req:
        load_real_dataset(
            tmp_path / "empty_dir",
            config=RealGeospatialConfig(
                target_grid=grid,
                required_layers=("elevation_m", "landcover_code"),
                forbid_synthetic=True,
            ),
        )
    assert any(f.code == "MISSING_REQUIRED_REAL_LAYER" for f in exc_req.value.findings)


def test_phase1_dev_loader_regression() -> None:
    ds = load_dev_dataset()
    assert ds.grid.shape == (64, 64)
    assert len(ds.layers) == 10
    assert ds.weather is not None and ds.weather.num_steps == 72


def test_copernicus_dem_separates_source_date_download_and_processing(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    raw_dir = tmp_path / "raw_real"
    dem_path = raw_dir / "copernicus" / "copernicus_dem_N11E076_window.tif"
    dem_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=1,
        dtype="float32",
        crs=grid.crs,
        transform=t,
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((64, 64), 2200.0, dtype=np.float32), 1)
        dst.update_tags(
            SOURCE_URI="/vsis3/copernicus-dem-30m/Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif",
            ACQUIRED_UTC="2026-12-19T14:39:34+00:00",
        )
    (raw_dir / "acquisition_manifest.json").write_text(
        json.dumps(
            {
                "acquired_at_utc": "2026-12-19T14:39:34+00:00",
                "sources": {
                    "copernicus_dem": {
                        "crs": "EPSG:4326",
                        "native_resolution": [0.0002777777777777778, 0.0002777777777777778],
                        "s3_key": "Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif",
                        "product_note": "GLO-30 (nominal 30 m)",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    ds = load_real_dataset(
        raw_dir,
        config=RealGeospatialConfig(target_grid=grid, derive_terrain=True, forbid_synthetic=True),
    )
    assert ds.elevation_m is not None and ds.slope_deg is not None and ds.aspect_deg is not None
    ep = ds.elevation_m.provenance
    sp = ds.slope_deg.provenance
    assert "2010-12 to 2015-01" in (ep.source_date or "")
    assert ep.acquisition_timestamp == "2026-12-19T14:39:34+00:00"
    assert ep.processing_timestamp is not None
    assert ep.source_date != ep.acquisition_timestamp
    assert ep.acquisition_timestamp != ep.processing_timestamp
    assert ep.native_crs == "EPSG:4326"
    assert ep.target_crs == "EPSG:32643"
    assert "100.0 m x 100.0 m" in (ep.target_resolution or "")
    assert "Digital Surface Model (DSM)" in ep.limitations
    assert "Digital Surface Model (DSM)" in sp.limitations
    assert sp.source_date == ep.source_date
    assert sp.acquisition_timestamp == ep.acquisition_timestamp
    assert sp.processing_timestamp is not None

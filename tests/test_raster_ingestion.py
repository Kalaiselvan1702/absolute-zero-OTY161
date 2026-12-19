"""Offline tests for GeoTIFF inspection, CRS reprojection, resampling, and coverage.

All raster arrays created in these tests are controlled temporary test fixtures,
NOT real geographic observations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import transform_bounds

from fireline import (
    DatasetValidationError,
    LayerProvenance,
    ProvenanceKind,
    RasterAlignmentPolicy,
    align_raster_to_grid,
    grid_bounds,
    inspect_raster,
    load_canonical_grid_spec,
)


def _write_gtiff(
    path: Path,
    arr: np.ndarray,
    *,
    crs: str | None,
    transform: Affine,
    nodata: float | int | None = None,
) -> Path:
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
    return path


def test_inspect_raster_metadata_and_error_cases(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    good = _write_gtiff(
        tmp_path / "good.tif",
        np.full((64, 64), 2100.0, dtype=np.float32),
        crs=grid.crs,
        transform=t,
        nodata=-9999.0,
    )
    meta = inspect_raster(good)
    assert meta.width == 64 and meta.height == 64
    assert meta.crs == grid.crs
    assert meta.resolution_x == pytest.approx(100.0)
    assert meta.resolution_y == pytest.approx(100.0)
    assert meta.nodata == -9999.0

    # Missing CRS rejected
    no_crs = _write_gtiff(
        tmp_path / "no_crs.tif",
        np.ones((16, 16), dtype=np.float32),
        crs=None,
        transform=Affine(100.0, 0.0, 0.0, 0.0, -100.0, 1600.0),
    )
    with pytest.raises(DatasetValidationError) as exc_crs:
        inspect_raster(no_crs, require_crs=True)
    assert any(f.code == "RASTER_MISSING_CRS" for f in exc_crs.value.findings)

    # Degenerate zero-scale transform rejected
    bad_t = _write_gtiff(
        tmp_path / "bad_transform.tif",
        np.ones((16, 16), dtype=np.float32),
        crs=grid.crs,
        transform=Affine(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    with pytest.raises(DatasetValidationError) as exc_t:
        inspect_raster(bad_t)
    assert any(f.code == "RASTER_INVALID_TRANSFORM" for f in exc_t.value.findings)


def test_continuous_reprojection_and_bilinear_alignment(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    left, bottom, right, top = grid_bounds(grid)
    w, s, e, n = transform_bounds(grid.crs, "EPSG:4326", left, bottom, right, top, densify_pts=21)
    pad = 0.01
    src_w, src_s, src_e, src_n = w - pad, s - pad, e + pad, n + pad
    rows, cols = 80, 80
    dx = (src_e - src_w) / cols
    dy = (src_n - src_s) / rows
    src_transform = Affine(dx, 0.0, src_w, 0.0, -dy, src_n)

    # Smooth synthetic test-fixture elevation surface in EPSG:4326
    r_idx, c_idx = np.indices((rows, cols))
    lon = src_w + (c_idx + 0.5) * dx
    lat = src_n - (r_idx + 0.5) * dy
    elev = (2000.0 + 1000.0 * (lon - src_w) + 500.0 * (lat - src_s)).astype(np.float32)

    tif = _write_gtiff(
        tmp_path / "fixture_dem_4326.tif",
        elev,
        crs="EPSG:4326",
        transform=src_transform,
        nodata=-9999.0,
    )
    prov = LayerProvenance(kind=ProvenanceKind.MEASURED, source_name="test_fixture_dem", units="m")
    layer, report, findings = align_raster_to_grid(
        tif,
        grid,
        layer_name="elevation_m",
        units="m",
        is_categorical=False,
        provenance=prov,
        resampling="bilinear",
    )
    assert layer.shape == (64, 64)
    assert layer.dtype == np.float32
    assert layer.units == "m"
    assert report.reprojected is True
    assert report.resampling_method == "bilinear"
    assert report.coverage_pct == pytest.approx(100.0)
    assert report.nodata_pct == pytest.approx(0.0)
    assert layer.provenance.native_crs == "EPSG:4326"
    assert layer.provenance.resampling_method == "bilinear"
    assert not findings

    # Spot-check interpolated centre value against analytical plane
    cx = left + 32.5 * 100.0
    cy = top - 32.5 * 100.0
    inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    clon, clat = inv.transform(cx, cy)
    expected = 2000.0 + 1000.0 * (clon - src_w) + 500.0 * (clat - src_s)
    assert float(layer.data[32, 32]) == pytest.approx(expected, abs=0.5)


def test_categorical_resampling_preserves_classes_and_blocks_bilinear(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    # Finer 128x128 categorical fixture (50 m cells) aligned to target grid
    fine_t = Affine(50.0, 0.0, t.c, 0.0, -50.0, t.f)
    cats = np.full((128, 128), 10, dtype=np.uint8)
    cats[:, 64:] = 80
    cats[:32, :64] = 30
    tif = _write_gtiff(
        tmp_path / "fixture_lc.tif",
        cats,
        crs=grid.crs,
        transform=fine_t,
        nodata=0,
    )
    prov = LayerProvenance(kind=ProvenanceKind.MEASURED, source_name="test_fixture_lc", units="class")

    # Bilinear/cubic must be rejected for categorical data
    for bad_method in ("bilinear", "cubic"):
        with pytest.raises(DatasetValidationError) as exc:
            align_raster_to_grid(
                tif,
                grid,
                layer_name="landcover_code",
                units="class",
                is_categorical=True,
                provenance=prov,
                resampling=bad_method,
            )
        assert any(f.code == "INVALID_CATEGORICAL_RESAMPLING" for f in exc.value.findings)

    # Nearest preserves exact integer codes with zero fractional/intermediate values
    layer, report, _ = align_raster_to_grid(
        tif,
        grid,
        layer_name="landcover_code",
        units="class",
        is_categorical=True,
        provenance=prov,
        resampling="nearest",
    )
    assert layer.dtype == np.uint8
    assert set(int(v) for v in np.unique(layer.data)) == {10, 30, 80}
    assert report.coverage_pct == pytest.approx(100.0)


def test_disjoint_extent_partial_coverage_and_nodata_propagation(tmp_path: Path) -> None:
    grid = load_canonical_grid_spec()
    t = Affine(*grid.transform)
    prov = LayerProvenance(kind=ProvenanceKind.MEASURED, source_name="test_fixture", units="m")

    # Disjoint extent -> RASTER_NO_OVERLAP
    far_tif = _write_gtiff(
        tmp_path / "far.tif",
        np.ones((16, 16), dtype=np.float32),
        crs=grid.crs,
        transform=Affine(100.0, 0.0, t.c + 50_000.0, 0.0, -100.0, t.f),
    )
    with pytest.raises(DatasetValidationError) as exc_ov:
        align_raster_to_grid(
            far_tif,
            grid,
            layer_name="elevation_m",
            units="m",
            is_categorical=False,
            provenance=prov,
        )
    assert any(f.code == "RASTER_NO_OVERLAP" for f in exc_ov.value.findings)

    # Half-width raster with explicit nodata block -> partial coverage warning & error mode
    arr = np.full((64, 32), 2000.0, dtype=np.float32)
    arr[0:8, 0:8] = -9999.0
    half_tif = _write_gtiff(
        tmp_path / "half.tif",
        arr,
        crs=grid.crs,
        transform=t,
        nodata=-9999.0,
    )
    layer, report, findings = align_raster_to_grid(
        half_tif,
        grid,
        layer_name="elevation_m",
        units="m",
        is_categorical=False,
        provenance=prov,
        policy=RasterAlignmentPolicy(partial_coverage_action="warn", min_coverage_pct=95.0),
    )
    assert report.pixel_aligned is True
    assert report.coverage_pct < 50.0
    assert report.nodata_pct > 50.0
    assert layer.valid_mask is not None
    assert np.isnan(layer.data[~layer.valid_mask]).all()
    assert any(f.code == "RASTER_PARTIAL_COVERAGE" for f in findings)

    with pytest.raises(DatasetValidationError) as exc_cov:
        align_raster_to_grid(
            half_tif,
            grid,
            layer_name="elevation_m",
            units="m",
            is_categorical=False,
            provenance=prov,
            policy=RasterAlignmentPolicy(partial_coverage_action="error", min_coverage_pct=95.0),
        )
    assert any(f.code == "RASTER_INSUFFICIENT_COVERAGE" for f in exc_cov.value.findings)

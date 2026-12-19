"""Georeferenced raster inspection, reprojection, and alignment onto GridSpec."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)

_CATEGORICAL_METHODS: dict[str, Resampling] = {
    "nearest": Resampling.nearest,
    "mode": Resampling.mode,
}

_CONTINUOUS_METHODS: dict[str, Resampling] = {
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "nearest": Resampling.nearest,
}

_ALL_METHODS: dict[str, Resampling] = {
    **_CONTINUOUS_METHODS,
    **_CATEGORICAL_METHODS,
}


@dataclass(frozen=True)
class RasterMetadata:
    """Metadata summary read directly from a georeferenced raster file."""

    path: str
    driver: str
    width: int
    height: int
    band_count: int
    dtype: str
    crs: str | None
    transform: tuple[float, float, float, float, float, float]
    bounds: tuple[float, float, float, float]
    resolution_x: float
    resolution_y: float
    nodata: float | int | None
    tags: dict[str, str]


@dataclass(frozen=True)
class RasterAlignmentPolicy:
    """Policy governing resampling rules, CRS validation, and coverage checks."""

    categorical_resampling: str = "nearest"
    continuous_resampling: str = "bilinear"
    min_coverage_pct: float = 95.0
    partial_coverage_action: str = "warn"
    require_crs: bool = True
    require_overlap: bool = True

    def __post_init__(self) -> None:
        if self.categorical_resampling not in _CATEGORICAL_METHODS:
            raise ValueError(
                f"categorical_resampling must be one of {sorted(_CATEGORICAL_METHODS)}, "
                f"got {self.categorical_resampling!r}"
            )
        if self.continuous_resampling not in _CONTINUOUS_METHODS:
            raise ValueError(
                f"continuous_resampling must be one of {sorted(_CONTINUOUS_METHODS)}, "
                f"got {self.continuous_resampling!r}"
            )
        if self.partial_coverage_action not in {"warn", "error"}:
            raise ValueError(
                f"partial_coverage_action must be 'warn' or 'error', "
                f"got {self.partial_coverage_action!r}"
            )
        if not (0.0 <= self.min_coverage_pct <= 100.0):
            raise ValueError(
                f"min_coverage_pct must be in [0, 100], got {self.min_coverage_pct}"
            )


@dataclass(frozen=True)
class RasterAlignmentReport:
    """Structured audit report produced for every aligned raster layer."""

    layer_name: str
    source_path: str
    source_crs: str
    target_crs: str
    source_resolution: tuple[float, float]
    target_resolution: tuple[float, float]
    resampling_method: str
    coverage_pct: float
    nodata_pct: float
    valid_cells: int
    total_cells: int
    reprojected: bool
    pixel_aligned: bool


def grid_bounds(grid: GridSpec) -> tuple[float, float, float, float]:
    """Return (left, bottom, right, top) bounds of a north-up GridSpec."""
    t = Affine(*grid.transform)
    left = t.c
    top = t.f
    right = left + grid.cols * t.a
    bottom = top + grid.rows * t.e  # t.e is negative for north-up
    return (left, bottom, right, top)


def _bounds_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return (a[0] < b[2]) and (a[2] > b[0]) and (a[1] < b[3]) and (a[3] > b[1])


def inspect_raster(
    path: str | Path,
    *,
    require_crs: bool = True,
) -> RasterMetadata:
    """Inspect a local georeferenced raster and validate CRS and affine transform."""
    raster_path = Path(path)
    if not raster_path.is_file():
        raise FileNotFoundError(f"Raster file not found: {raster_path}")

    with rasterio.open(raster_path) as src:
        crs_str = src.crs.to_string() if src.crs is not None else None
        if require_crs and crs_str is None:
            raise DatasetValidationError(
                f"Raster {raster_path.name!r} is missing a CRS definition.",
                findings=(
                    ValidationFinding(
                        code="RASTER_MISSING_CRS",
                        severity=FindingSeverity.ERROR,
                        component="raster",
                        message=(
                            f"Raster {raster_path} has no CRS. Georeferenced CRS is "
                            "required for canonical grid alignment."
                        ),
                        details={"path": str(raster_path)},
                    ),
                ),
            )

        t = src.transform
        det = abs(float(t.determinant))
        missing_geotransform = (
            t == Affine.identity()
            and not src.gcps[0]
            and src.rpcs is None
        )
        if (
            missing_geotransform
            or not np.isfinite(det)
            or det <= 1e-18
            or abs(float(t.a)) <= 1e-18
            or abs(float(t.e)) <= 1e-18
        ):
            raise DatasetValidationError(
                f"Raster {raster_path.name!r} has a missing, degenerate, or non-invertible affine transform.",
                findings=(
                    ValidationFinding(
                        code="RASTER_INVALID_TRANSFORM",
                        severity=FindingSeverity.ERROR,
                        component="raster",
                        message=(
                            f"Raster {raster_path} affine transform {tuple(t)[:6]} is "
                            "missing, degenerate, or non-invertible."
                        ),
                        details={"path": str(raster_path), "transform": list(t)[:6]},
                    ),
                ),
            )

        res_x = abs(float(t.a))
        res_y = abs(float(t.e))
        b = src.bounds
        return RasterMetadata(
            path=str(raster_path),
            driver=str(src.driver),
            width=int(src.width),
            height=int(src.height),
            band_count=int(src.count),
            dtype=str(src.dtypes[0]),
            crs=crs_str,
            transform=(float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f)),
            bounds=(float(b.left), float(b.bottom), float(b.right), float(b.top)),
            resolution_x=res_x,
            resolution_y=res_y,
            nodata=src.nodata,
            tags={str(k): str(v) for k, v in src.tags().items()},
        )


def _select_resampling(
    *,
    is_categorical: bool,
    requested: str | None,
    policy: RasterAlignmentPolicy,
    layer_name: str,
) -> tuple[str, Resampling]:
    method_name = requested or (
        policy.categorical_resampling if is_categorical else policy.continuous_resampling
    )
    if is_categorical and method_name not in _CATEGORICAL_METHODS:
        raise DatasetValidationError(
            f"Categorical layer {layer_name!r} cannot use {method_name!r} resampling. "
            f"Allowed: {sorted(_CATEGORICAL_METHODS)}.",
            findings=(
                ValidationFinding(
                    code="INVALID_CATEGORICAL_RESAMPLING",
                    severity=FindingSeverity.ERROR,
                    component="raster",
                    message=(
                        f"Refused {method_name!r} resampling for categorical layer {layer_name!r}. "
                        "Use 'nearest' or 'mode' to avoid inventing fractional category codes."
                    ),
                    details={"layer": layer_name, "resampling": method_name},
                ),
            ),
        )
    if not is_categorical and method_name not in _CONTINUOUS_METHODS:
        raise DatasetValidationError(
            f"Continuous layer {layer_name!r} cannot use {method_name!r} resampling. "
            f"Allowed: {sorted(_CONTINUOUS_METHODS)}.",
            findings=(
                ValidationFinding(
                    code="INVALID_CONTINUOUS_RESAMPLING",
                    severity=FindingSeverity.ERROR,
                    component="raster",
                    message=(
                        f"Unsupported continuous resampling method {method_name!r} "
                        f"for layer {layer_name!r}."
                    ),
                    details={"layer": layer_name, "resampling": method_name},
                ),
            ),
        )
    return method_name, _ALL_METHODS[method_name]


def align_raster_to_grid(
    path: str | Path,
    grid: GridSpec,
    *,
    layer_name: str,
    units: str,
    is_categorical: bool,
    provenance: LayerProvenance,
    band: int = 1,
    resampling: str | None = None,
    policy: RasterAlignmentPolicy | None = None,
    nodata_override: float | int | None = None,
    dtype_override: np.dtype | type | str | None = None,
) -> tuple[Layer2D, RasterAlignmentReport, list[ValidationFinding]]:
    """Inspect, validate, reproject, and align a local raster onto GridSpec."""
    pol = policy or RasterAlignmentPolicy()
    findings: list[ValidationFinding] = []
    meta = inspect_raster(path, require_crs=pol.require_crs)
    if meta.crs is None:
        raise DatasetValidationError(
            f"Cannot align raster {path!r} without CRS.",
            findings=(
                ValidationFinding(
                    code="RASTER_MISSING_CRS",
                    severity=FindingSeverity.ERROR,
                    component="raster",
                    message=f"Raster {path} has no CRS.",
                ),
            ),
        )

    method_name, resampling_enum = _select_resampling(
        is_categorical=is_categorical,
        requested=resampling,
        policy=pol,
        layer_name=layer_name,
    )

    src_crs = CRS.from_user_input(meta.crs)
    dst_crs = CRS.from_user_input(grid.crs)
    dst_transform = Affine(*grid.transform)
    dst_bounds = grid_bounds(grid)

    src_bounds_in_dst = transform_bounds(src_crs, dst_crs, *meta.bounds, densify_pts=21)
    if pol.require_overlap and not _bounds_overlap(src_bounds_in_dst, dst_bounds):
        raise DatasetValidationError(
            f"Raster {layer_name!r} does not spatially overlap the target GridSpec.",
            findings=(
                ValidationFinding(
                    code="RASTER_NO_OVERLAP",
                    severity=FindingSeverity.ERROR,
                    component="raster",
                    message=(
                        f"Source bounds (in {grid.crs}) {src_bounds_in_dst} do not overlap "
                        f"target grid bounds {dst_bounds}."
                    ),
                    details={
                        "layer": layer_name,
                        "source_bounds_in_target_crs": list(src_bounds_in_dst),
                        "target_bounds": list(dst_bounds),
                    },
                ),
            ),
        )

    reprojected = bool(src_crs != dst_crs)
    target_res_x = abs(float(dst_transform.a))
    target_res_y = abs(float(dst_transform.e))
    src_transform = Affine(*meta.transform)
    pixel_aligned = bool(
        (not reprojected)
        and bool(np.isclose(meta.resolution_x, target_res_x, rtol=1e-6, atol=1e-6))
        and bool(np.isclose(meta.resolution_y, target_res_y, rtol=1e-6, atol=1e-6))
        and bool(np.isclose((src_transform.c - dst_transform.c) % target_res_x, 0.0, atol=1e-6))
        and bool(np.isclose((src_transform.f - dst_transform.f) % target_res_y, 0.0, atol=1e-6))
    )

    with rasterio.open(path) as src:
        if not (1 <= band <= src.count):
            raise ValueError(
                f"Requested band {band} out of range for raster with {src.count} band(s)."
            )
        src_data = src.read(band)
        src_nodata = nodata_override if nodata_override is not None else src.nodata

        # Compute explicit source validity mask so outside-extent cells are NEVER
        # confused with valid zero values (critical for categorical rasters).
        if src_nodata is not None:
            if np.issubdtype(src_data.dtype, np.floating) and np.isnan(src_nodata):
                src_valid = np.isfinite(src_data).astype(np.uint8)
            else:
                src_valid = (src_data != src_nodata).astype(np.uint8)
                if np.issubdtype(src_data.dtype, np.floating):
                    src_valid &= np.isfinite(src_data).astype(np.uint8)
        else:
            if np.issubdtype(src_data.dtype, np.floating):
                src_valid = np.isfinite(src_data).astype(np.uint8)
            else:
                src_valid = np.ones(src_data.shape, dtype=np.uint8)

        if is_categorical:
            dst_dtype = np.dtype(dtype_override) if dtype_override is not None else src_data.dtype
            if not np.issubdtype(dst_dtype, np.integer):
                raise DatasetValidationError(
                    f"Categorical layer {layer_name!r} must use integer dtype, got {dst_dtype}.",
                    findings=(
                        ValidationFinding(
                            code="INVALID_CATEGORICAL_DTYPE",
                            severity=FindingSeverity.ERROR,
                            component="raster",
                            message=f"Expected integer dtype for categorical layer, got {dst_dtype}.",
                        ),
                    ),
                )
            dst_nodata_val = int(src_nodata) if src_nodata is not None else 0
            dst_arr = np.full(grid.shape, dst_nodata_val, dtype=dst_dtype)
            reproject(
                source=src_data.astype(dst_dtype, copy=False),
                destination=dst_arr,
                src_transform=src_transform,
                src_crs=src_crs,
                src_nodata=src_nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=dst_nodata_val,
                resampling=resampling_enum,
                init_dest_nodata=True,
            )

            # Reproject binary footprint via nearest-neighbour so outside-extent cells
            # are masked strictly even if src_nodata is None or equals a valid class.
            footprint_dst = np.zeros(grid.shape, dtype=np.uint8)
            reproject(
                source=src_valid,
                destination=footprint_dst,
                src_transform=src_transform,
                src_crs=src_crs,
                src_nodata=0,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
                init_dest_nodata=True,
            )
            valid_mask = footprint_dst == 1
            if src_nodata is not None:
                valid_mask &= dst_arr != dst_nodata_val
            nodata_policy_str = (
                f"src_nodata={src_nodata}, dst_nodata={dst_nodata_val}, footprint_masked=True"
            )
            layer_nodata: float | int | None = dst_nodata_val
        else:
            dst_dtype = np.dtype(dtype_override) if dtype_override is not None else np.dtype(np.float32)
            dst_arr = np.full(grid.shape, np.nan, dtype=dst_dtype)
            src_float = src_data.astype(dst_dtype, copy=True)
            if src_nodata is not None and not (
                isinstance(src_nodata, float) and np.isnan(src_nodata)
            ):
                src_float[src_data == src_nodata] = np.nan

            reproject(
                source=src_float,
                destination=dst_arr,
                src_transform=src_transform,
                src_crs=src_crs,
                src_nodata=np.nan,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=resampling_enum,
                init_dest_nodata=True,
            )
            valid_mask = np.isfinite(dst_arr)
            nodata_policy_str = f"src_nodata={src_nodata}, dst_nodata=NaN"
            layer_nodata = float("nan")

    valid_cells = int(valid_mask.sum())
    total_cells = int(grid.cell_count)
    coverage_pct = 100.0 * valid_cells / total_cells
    nodata_pct = max(0.0, 100.0 - coverage_pct)

    if coverage_pct < 100.0:
        sev = FindingSeverity.WARNING
        code = "RASTER_PARTIAL_COVERAGE"
        msg = (
            f"Layer {layer_name!r} covers {coverage_pct:.2f}% of target grid "
            f"({valid_cells}/{total_cells} cells valid, {nodata_pct:.2f}% nodata)."
        )
        finding = ValidationFinding(
            code=code,
            severity=sev,
            component="raster",
            message=msg,
            details={
                "layer": layer_name,
                "coverage_pct": round(coverage_pct, 4),
                "nodata_pct": round(nodata_pct, 4),
                "valid_cells": valid_cells,
                "total_cells": total_cells,
                "min_coverage_pct": pol.min_coverage_pct,
                "source_resolution": [meta.resolution_x, meta.resolution_y],
                "target_resolution": [target_res_x, target_res_y],
                "reprojected": reprojected,
                "resampling_method": method_name,
            },
        )
        findings.append(finding)
        if coverage_pct < pol.min_coverage_pct and pol.partial_coverage_action == "error":
            raise DatasetValidationError(
                f"Layer {layer_name!r} coverage {coverage_pct:.2f}% is below required "
                f"minimum {pol.min_coverage_pct:.2f}%.",
                findings=(
                    ValidationFinding(
                        code="RASTER_INSUFFICIENT_COVERAGE",
                        severity=FindingSeverity.ERROR,
                        component="raster",
                        message=(
                            f"Layer {layer_name!r} coverage {coverage_pct:.2f}% < "
                            f"min_coverage_pct {pol.min_coverage_pct:.2f}%."
                        ),
                        details=finding.details,
                    ),
                ),
            )

    steps = list(provenance.processing_steps)
    steps.append(
        f"align_raster_to_grid(src_crs={meta.crs}, dst_crs={grid.crs}, "
        f"resampling={method_name}, reprojected={reprojected}, pixel_aligned={pixel_aligned})"
    )
    native_res_str = provenance.native_resolution or (
        f"{meta.resolution_x:.6g} x {meta.resolution_y:.6g} (native CRS units)"
    )
    processing_ts = datetime.now(timezone.utc).isoformat()
    updated_prov = replace(
        provenance,
        native_crs=provenance.native_crs or meta.crs,
        native_resolution=native_res_str,
        target_crs=grid.crs,
        target_resolution=f"{target_res_x:.1f} m x {target_res_y:.1f} m",
        processing_timestamp=processing_ts,
        resampling_method=method_name,
        nodata_policy=nodata_policy_str,
        processing_steps=tuple(steps),
        coverage_pct=round(coverage_pct, 4),
        nodata_pct=round(nodata_pct, 4),
    )

    layer = Layer2D(
        name=layer_name,
        data=dst_arr,
        units=units,
        provenance=updated_prov,
        is_categorical=is_categorical,
        nodata_value=layer_nodata,
        valid_mask=valid_mask,
    )
    report = RasterAlignmentReport(
        layer_name=layer_name,
        source_path=str(path),
        source_crs=meta.crs,
        target_crs=grid.crs,
        source_resolution=(meta.resolution_x, meta.resolution_y),
        target_resolution=(target_res_x, target_res_y),
        resampling_method=method_name,
        coverage_pct=round(coverage_pct, 4),
        nodata_pct=round(nodata_pct, 4),
        valid_cells=valid_cells,
        total_cells=total_cells,
        reprojected=reprojected,
        pixel_aligned=pixel_aligned,
    )
    return layer, report, findings

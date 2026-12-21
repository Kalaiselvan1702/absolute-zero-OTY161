"""Terrain derivative utilities (slope and standard downslope aspect).

Mathematical formulation on a north-up regular grid with cell spacings (dx, dy):
    Let z(r, c) be elevation in metres, where row r increases Southward and
    column c increases Eastward.

    Using numpy.gradient(z, dy, dx) (central second-order finite differences in
    the interior, first-order one-sided differences along edges; any stencil
    touching NaN yields NaN):
        dz/dy_south, dz/dx = gradient(z, dy, dx)
        dz/dy_north = -dz/dy_south

    Slope magnitude (degrees):
        slope_deg = degrees(arctan(hypot(dz/dx, dz/dy_north)))

    Standard downslope aspect (degrees clockwise from true North):
        Steepest descent vector in (East, North) is (-dz/dx, -dz/dy_north).
        aspect_deg = (degrees(arctan2(-dz/dx, -dz/dy_north)) + 360) % 360
        - 0°   = North-facing (descends North, rises South)
        - 90°  = East-facing  (descends East,  rises West)
        - 180° = South-facing (descends South, rises North)
        - 270° = West-facing  (descends West,  rises East)

    Valid flat cells (gradient magnitude < 1e-12) are assigned slope_deg = 0.0
    and aspect_deg = 0.0 explicitly; invalid/nodata cells are NaN with
    valid_mask = False.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import FindingSeverity, ValidationFinding

_FLAT_GRADIENT_EPS = 1e-12


def derive_slope_and_aspect(
    elevation: Layer2D,
    grid: GridSpec,
) -> tuple[Layer2D, Layer2D, list[ValidationFinding]]:
    """Derive slope_deg and downslope aspect_deg from a georeferenced elevation layer."""
    if elevation.shape != grid.shape:
        raise ValueError(
            f"Elevation layer shape {elevation.shape} does not match grid shape {grid.shape}."
        )

    dx = abs(float(grid.transform[0]))
    dy = abs(float(grid.transform[4]))
    if dx <= 0 or dy <= 0:
        raise ValueError(f"Invalid grid pixel spacing derived from transform: dx={dx}, dy={dy}")

    z = elevation.data.astype(np.float64, copy=True)
    if elevation.valid_mask is not None:
        z[~elevation.valid_mask] = np.nan

    # np.gradient first axis increases with row index (South on a north-up grid).
    dzdy_south, dzdx = np.gradient(z, dy, dx)
    dzdy_north = -dzdy_south

    grad_mag = np.hypot(dzdx, dzdy_north)
    # Central differences skip the centre pixel, so mask both invalid elevation
    # cells and any stencil neighbor touching NaN.
    valid_mask = np.isfinite(z) & np.isfinite(grad_mag)

    slope_arr = np.full(grid.shape, np.nan, dtype=np.float32)
    aspect_arr = np.full(grid.shape, np.nan, dtype=np.float32)

    slope_arr[valid_mask] = np.degrees(np.arctan(grad_mag[valid_mask])).astype(np.float32)
    # Steepest descent direction (-dzdx, -dzdy_north), clockwise from North.
    raw_aspect = (
        np.degrees(np.arctan2(-dzdx[valid_mask], -dzdy_north[valid_mask])) + 360.0
    ) % 360.0
    aspect_arr[valid_mask] = raw_aspect.astype(np.float32)

    flat_mask = valid_mask & (grad_mag < _FLAT_GRADIENT_EPS)
    slope_arr[flat_mask] = 0.0
    aspect_arr[flat_mask] = 0.0

    coverage_pct = round(100.0 * float(valid_mask.mean()), 4)
    nodata_pct = round(max(0.0, 100.0 - coverage_pct), 4)
    src_prov = elevation.provenance
    if src_prov.kind == ProvenanceKind.SYNTHETIC:
        derived_kind = ProvenanceKind.SYNTHETIC
    elif src_prov.kind == ProvenanceKind.ESTIMATED:
        derived_kind = ProvenanceKind.ESTIMATED
    else:
        derived_kind = ProvenanceKind.DERIVED
    step_tag = "finite_difference_terrain_derivatives(downslope_clockwise_from_north)"
    processing_ts = datetime.now(timezone.utc).isoformat()
    target_res_str = f"{dx:.1f} m x {dy:.1f} m"

    slope_prov = LayerProvenance(
        kind=derived_kind,
        source_name=f"Derived from {src_prov.source_name}",
        source_identifier=src_prov.source_identifier,
        source_url=src_prov.source_url,
        product_version=src_prov.product_version,
        source_date=src_prov.source_date,
        access_date=src_prov.access_date,
        acquisition_timestamp=src_prov.acquisition_timestamp,
        processing_timestamp=processing_ts,
        units="degrees",
        native_crs=src_prov.native_crs or grid.crs,
        native_resolution=src_prov.native_resolution or target_res_str,
        target_crs=grid.crs,
        target_resolution=target_res_str,
        resampling_method="none (derived on target grid)",
        nodata_policy="NaN propagated from elevation nodata stencils",
        processing_steps=(*src_prov.processing_steps, step_tag),
        coverage_pct=coverage_pct,
        nodata_pct=nodata_pct,
        limitations=(
            "Finite-difference slope computed on target cell spacing (central interior, "
            "one-sided edges). Inherits Digital Surface Model (DSM) artifacts from source elevation."
        ),
        attribution=src_prov.attribution,
        license_name=src_prov.license_name,
    )
    aspect_prov = LayerProvenance(
        kind=derived_kind,
        source_name=f"Derived from {src_prov.source_name}",
        source_identifier=src_prov.source_identifier,
        source_url=src_prov.source_url,
        product_version=src_prov.product_version,
        source_date=src_prov.source_date,
        access_date=src_prov.access_date,
        acquisition_timestamp=src_prov.acquisition_timestamp,
        processing_timestamp=processing_ts,
        units="degrees",
        native_crs=src_prov.native_crs or grid.crs,
        native_resolution=src_prov.native_resolution or target_res_str,
        target_crs=grid.crs,
        target_resolution=target_res_str,
        resampling_method="none (derived on target grid)",
        nodata_policy="NaN propagated from elevation nodata stencils",
        processing_steps=(*src_prov.processing_steps, step_tag),
        coverage_pct=coverage_pct,
        nodata_pct=nodata_pct,
        limitations=(
            "Standard downslope aspect: 0=N, 90=E, 180=S, 270=W (clockwise from true North). "
            "Flat valid cells (|grad| < 1e-12) are assigned aspect=0.0 degrees. "
            "Inherits Digital Surface Model (DSM) artifacts from source elevation."
        ),
        attribution=src_prov.attribution,
        license_name=src_prov.license_name,
    )

    slope_layer = Layer2D(
        name="slope_deg",
        data=slope_arr,
        units="degrees",
        provenance=slope_prov,
        is_categorical=False,
        nodata_value=float("nan"),
        derived_from=(elevation.name,),
        valid_mask=valid_mask,
    )
    aspect_layer = Layer2D(
        name="aspect_deg",
        data=aspect_arr,
        units="degrees",
        provenance=aspect_prov,
        is_categorical=False,
        nodata_value=float("nan"),
        derived_from=(elevation.name,),
        valid_mask=valid_mask,
    )

    findings: list[ValidationFinding] = []
    if not bool(valid_mask.all()):
        input_nodata = (
            int((~elevation.valid_mask).sum())
            if elevation.valid_mask is not None
            else int((~np.isfinite(elevation.data)).sum())
        )
        output_nodata = int((~valid_mask).sum())
        findings.append(
            ValidationFinding(
                code="TERRAIN_NODATA_BOUNDARY_PROPAGATED",
                severity=FindingSeverity.INFO,
                component="terrain",
                message=(
                    f"Terrain derivative finite-difference stencil propagated "
                    f"{input_nodata} elevation nodata cell(s) to {output_nodata} "
                    "slope/aspect nodata cell(s)."
                ),
                details={
                    "input_nodata_cells": input_nodata,
                    "output_nodata_cells": output_nodata,
                    "coverage_pct": coverage_pct,
                },
            )
        )
    return slope_layer, aspect_layer, findings

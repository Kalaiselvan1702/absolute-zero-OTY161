"""Optional protected-asset & infrastructure contracts and spatial rasterization."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import Transformer
from shapely import box, wkt
from shapely.geometry import Point, shape as shapely_shape
from shapely.ops import transform as shapely_transform

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)


@dataclass(frozen=True)
class AssetRecord:
    """Single supplied protected zone, settlement, or infrastructure asset."""

    asset_id: str
    asset_type: str
    name: str
    priority_criticality: float
    source_name: str
    provenance: LayerProvenance
    geometry_wkt: str | None = None
    source_crs: str | None = None
    row: int | None = None
    col: int | None = None
    buffer_m: float = 100.0
    exposure_threshold_minutes: float | None = None

    def __post_init__(self) -> None:
        if not self.asset_id or not self.asset_id.strip():
            raise ValueError("AssetRecord.asset_id must be non-empty")
        if not self.asset_type or not self.asset_type.strip():
            raise ValueError("AssetRecord.asset_type must be non-empty")
        if not (0.0 <= float(self.priority_criticality) <= 1.0):
            raise ValueError(
                f"priority_criticality must be in [0, 1], got {self.priority_criticality}"
            )
        if not math.isfinite(self.buffer_m) or self.buffer_m < 0.0:
            raise ValueError(f"buffer_m must be finite and >= 0, got {self.buffer_m}")
        if self.exposure_threshold_minutes is not None and (
            not math.isfinite(self.exposure_threshold_minutes)
            or self.exposure_threshold_minutes < 0.0
        ):
            raise ValueError(
                f"exposure_threshold_minutes must be >= 0, got {self.exposure_threshold_minutes}"
            )
        has_geom = self.geometry_wkt is not None and bool(self.geometry_wkt.strip())
        has_rc = self.row is not None and self.col is not None
        if not has_geom and not has_rc:
            raise ValueError(
                f"AssetRecord {self.asset_id!r} must supply either geometry_wkt or (row, col)."
            )
        if has_geom and not self.source_crs:
            raise ValueError(
                f"AssetRecord {self.asset_id!r} with geometry_wkt must declare source_crs."
            )


@dataclass(frozen=True)
class AssetDataset:
    """Validated collection of genuinely supplied protected assets."""

    dataset_name: str
    records: tuple[AssetRecord, ...]
    provenance: LayerProvenance

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for rec in self.records:
            if rec.asset_id in seen:
                raise DatasetValidationError(
                    f"Duplicate asset_id detected in AssetDataset: {rec.asset_id!r}",
                    findings=(
                        ValidationFinding(
                            code="DUPLICATE_ASSET_ID",
                            severity=FindingSeverity.ERROR,
                            component="prediction.assets",
                            message=f"Duplicate asset_id {rec.asset_id!r}.",
                        ),
                    ),
                )
            seen.add(rec.asset_id)


@dataclass(frozen=True)
class RasterizedAssets:
    """Spatially aligned asset priority masks and per-asset footprint indices."""

    direct_criticality_map: np.ndarray
    buffered_criticality_map: np.ndarray
    asset_presence_mask: np.ndarray
    per_asset_footprints: dict[str, tuple[tuple[int, int], ...]]
    per_asset_buffers: dict[str, tuple[tuple[int, int], ...]]


def load_assets_from_geojson(
    path: str | Path,
    provenance: LayerProvenance,
    *,
    dataset_name: str = "supplied_protected_assets",
    source_crs: str = "EPSG:4326",
    default_buffer_m: float = 100.0,
) -> AssetDataset:
    """Load real protected-area / infrastructure GeoJSON FeatureCollection."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    crs_name = source_crs
    if "crs" in payload and isinstance(payload["crs"], dict):
        props = payload["crs"].get("properties", {})
        if "name" in props:
            crs_name = str(props["name"])

    records: list[AssetRecord] = []
    for idx, feat in enumerate(payload.get("features", [])):
        props = dict(feat.get("properties") or {})
        geom = shapely_shape(feat["geometry"])
        records.append(
            AssetRecord(
                asset_id=str(props.get("asset_id") or props.get("id") or f"asset_{idx}"),
                asset_type=str(props.get("asset_type") or props.get("type") or "protected_asset"),
                name=str(props.get("name") or props.get("asset_id") or f"Asset {idx}"),
                priority_criticality=float(props.get("priority_criticality", 0.5)),
                source_name=provenance.source_name,
                provenance=provenance,
                geometry_wkt=geom.wkt,
                source_crs=str(props.get("source_crs") or crs_name),
                buffer_m=float(props.get("buffer_m", default_buffer_m)),
                exposure_threshold_minutes=(
                    float(props["exposure_threshold_minutes"])
                    if props.get("exposure_threshold_minutes") is not None
                    else None
                ),
            )
        )
    return AssetDataset(dataset_name=dataset_name, records=tuple(records), provenance=provenance)


def load_assets_from_dataframe(
    df: pd.DataFrame,
    provenance: LayerProvenance,
    *,
    dataset_name: str = "supplied_protected_assets",
    default_crs: str | None = None,
    default_buffer_m: float = 100.0,
) -> AssetDataset:
    """Load AssetDataset from a pandas DataFrame with (row, col) or WKT geometries."""
    records: list[AssetRecord] = []
    for idx, row_ser in df.iterrows():
        has_wkt = "geometry_wkt" in df.columns and pd.notna(row_ser["geometry_wkt"])
        has_rc = (
            "row" in df.columns
            and "col" in df.columns
            and pd.notna(row_ser["row"])
            and pd.notna(row_ser["col"])
        )
        records.append(
            AssetRecord(
                asset_id=str(row_ser.get("asset_id", f"asset_{idx}")),
                asset_type=str(row_ser.get("asset_type", "protected_asset")),
                name=str(row_ser.get("name", row_ser.get("asset_id", f"Asset {idx}"))),
                priority_criticality=float(row_ser.get("priority_criticality", 0.5)),
                source_name=provenance.source_name,
                provenance=provenance,
                geometry_wkt=str(row_ser["geometry_wkt"]) if has_wkt else None,
                source_crs=(
                    str(row_ser.get("source_crs") or default_crs) if has_wkt else None
                ),
                row=int(row_ser["row"]) if has_rc else None,
                col=int(row_ser["col"]) if has_rc else None,
                buffer_m=float(row_ser.get("buffer_m", default_buffer_m)),
                exposure_threshold_minutes=(
                    float(row_ser["exposure_threshold_minutes"])
                    if "exposure_threshold_minutes" in df.columns
                    and pd.notna(row_ser["exposure_threshold_minutes"])
                    else None
                ),
            )
        )
    return AssetDataset(dataset_name=dataset_name, records=tuple(records), provenance=provenance)


def rasterize_assets_to_grid(
    assets: AssetDataset,
    grid: GridSpec,
    *,
    forbid_synthetic: bool = False,
) -> RasterizedAssets:
    """Align supplied AssetDataset geometries/cells cleanly onto canonical GridSpec."""
    if forbid_synthetic:
        if assets.provenance.is_synthetic or any(r.provenance.is_synthetic for r in assets.records):
            raise DatasetValidationError(
                "Refused synthetic asset dataset while forbid_synthetic=True.",
                findings=(
                    ValidationFinding(
                        code="SYNTHETIC_ASSETS_FORBIDDEN",
                        severity=FindingSeverity.ERROR,
                        component="prediction.assets",
                        message="AssetDataset carries SYNTHETIC provenance.",
                    ),
                ),
            )

    rows, cols = grid.shape
    t = Affine(*grid.transform)
    # Build cell polygons once in grid.crs for exact vector-to-raster intersection.
    cell_boxes = [
        [
            box(
                t.c + c * t.a,
                t.f + (r + 1) * t.e,
                t.c + (c + 1) * t.a,
                t.f + r * t.e,
            )
            for c in range(cols)
        ]
        for r in range(rows)
    ]

    direct_crit = np.zeros((rows, cols), dtype=np.float32)
    buffered_crit = np.zeros((rows, cols), dtype=np.float32)
    presence = np.zeros((rows, cols), dtype=bool)
    footprints: dict[str, tuple[tuple[int, int], ...]] = {}
    buffers: dict[str, tuple[tuple[int, int], ...]] = {}
    transformers: dict[str, Transformer] = {}

    for rec in assets.records:
        fp_cells: list[tuple[int, int]] = []
        buf_cells: list[tuple[int, int]] = []

        if rec.geometry_wkt is not None:
            geom = wkt.loads(rec.geometry_wkt)
            assert rec.source_crs is not None
            if rec.source_crs != grid.crs:
                if rec.source_crs not in transformers:
                    transformers[rec.source_crs] = Transformer.from_crs(
                        rec.source_crs, grid.crs, always_xy=True
                    )
                geom = shapely_transform(transformers[rec.source_crs].transform, geom)
            geom_buf = geom.buffer(float(rec.buffer_m)) if rec.buffer_m > 0.0 else geom
        else:
            assert rec.row is not None and rec.col is not None
            if not grid.in_bounds(rec.row, rec.col):
                raise DatasetValidationError(
                    f"Asset {rec.asset_id!r} coordinate ({rec.row}, {rec.col}) out of grid bounds {grid.shape}."
                )
            cx = t.c + (rec.col + 0.5) * t.a
            cy = t.f + (rec.row + 0.5) * t.e
            geom = Point(cx, cy)
            geom_buf = geom.buffer(float(rec.buffer_m)) if rec.buffer_m > 0.0 else geom

        minx, miny, maxx, maxy = geom_buf.bounds
        c0 = max(0, int(math.floor((minx - t.c) / t.a)))
        c1 = min(cols - 1, int(math.ceil((maxx - t.c) / t.a)))
        r0 = max(0, int(math.floor((maxy - t.f) / t.e)))
        r1 = min(rows - 1, int(math.ceil((miny - t.f) / t.e)))

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                cbox = cell_boxes[r][c]
                if cbox.intersects(geom):
                    fp_cells.append((r, c))
                    buf_cells.append((r, c))
                    presence[r, c] = True
                    direct_crit[r, c] = max(direct_crit[r, c], np.float32(rec.priority_criticality))
                    buffered_crit[r, c] = max(buffered_crit[r, c], np.float32(rec.priority_criticality))
                elif cbox.intersects(geom_buf):
                    buf_cells.append((r, c))
                    buffered_crit[r, c] = max(buffered_crit[r, c], np.float32(rec.priority_criticality))

        footprints[rec.asset_id] = tuple(sorted(set(fp_cells)))
        buffers[rec.asset_id] = tuple(sorted(set(buf_cells)))

    return RasterizedAssets(
        direct_criticality_map=direct_crit,
        buffered_criticality_map=buffered_crit,
        asset_presence_mask=presence,
        per_asset_footprints=footprints,
        per_asset_buffers=buffers,
    )

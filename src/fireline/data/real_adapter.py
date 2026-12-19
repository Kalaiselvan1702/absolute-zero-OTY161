"""Replaceable RealGeospatialAdapter and reproducible processed-bundle writer."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.config import DEFAULT_DATA_DIR, DatasetLoadConfig
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherSeries
from fireline.data.era5 import Era5IngestionConfig, load_era5_land
from fireline.data.firms import load_firms_csv
from fireline.data.raster import (
    RasterAlignmentPolicy,
    RasterAlignmentReport,
    align_raster_to_grid,
    inspect_raster,
)
from fireline.data.terrain import derive_slope_and_aspect
from fireline.data.validators import validate_dataset
from fireline.data.worldcover import (
    WorldCoverBurnabilityPolicy,
    derive_burnable_mask_from_worldcover,
    validate_worldcover_layer,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_canonical_grid_spec(metadata_path: Path | None = None) -> GridSpec:
    """Load the authoritative GridSpec from metadata.json (never guessed)."""
    meta_file = metadata_path or (DEFAULT_DATA_DIR / "metadata.json")
    if not meta_file.is_file():
        raise FileNotFoundError(
            f"Canonical grid metadata file not found: {meta_file}. "
            "Pass target_grid explicitly via RealGeospatialConfig."
        )
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    g = meta["grid"]
    return GridSpec(
        rows=int(g["rows"]),
        cols=int(g["cols"]),
        cell_size_m=float(g["cell_size_m"]),
        step_minutes=int(g["simulation_interval_minutes"]),
        horizon_steps=int(g["horizon_steps"]),
        crs=str(g["crs"]),
        transform=tuple(float(v) for v in g["transform"]),
    )


def _read_acquisition_context(path: Path, source_key: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Read GeoTIFF tags and sibling acquisition_manifest.json (strictly read-only)."""
    tags: dict[str, str] = {}
    if path.is_file():
        try:
            tags = inspect_raster(path, require_crs=False).tags
        except Exception:
            tags = {}

    manifest_entry: dict[str, Any] = {}
    for candidate in (
        path.parent.parent / "acquisition_manifest.json",
        path.parent / "acquisition_manifest.json",
    ):
        if candidate.is_file():
            try:
                manifest = json.loads(candidate.read_text(encoding="utf-8"))
                entry = manifest.get("sources", {}).get(source_key, {})
                if isinstance(entry, dict):
                    manifest_entry = dict(entry)
                    if "acquired_at_utc" in manifest and "acquired_at_utc" not in manifest_entry:
                        manifest_entry["acquired_at_utc"] = manifest["acquired_at_utc"]
                    break
            except Exception:
                continue
    return tags, manifest_entry


def default_copernicus_dem_provenance(path: Path) -> LayerProvenance:
    """Build Copernicus DEM provenance separating source period, download, and processing."""
    tags, acq = _read_acquisition_context(path, "copernicus_dem")
    s3_key = acq.get("s3_key")
    source_uri = tags.get("SOURCE_URI", "")
    is_glo90 = ("copernicus-dem-90m" in source_uri.lower()) or ("cog_30_" in str(s3_key).lower()) or ("glo-90" in str(acq.get("product_note", "")).lower())

    product_name = "Copernicus DEM GLO-90 Public" if is_glo90 else "Copernicus DEM GLO-30 Public"
    product_ver = "DGED / COG 30 (3 arcsec)" if is_glo90 else "DGED / COG 10 (1 arcsec)"
    native_res_vals = acq.get("native_resolution")
    if isinstance(native_res_vals, list) and len(native_res_vals) == 2:
        native_res_str = (
            f"{'~90 m (3 arcsec)' if is_glo90 else '~30 m (1 arcsec)'}; "
            f"{native_res_vals[0]:.9f} deg x {native_res_vals[1]:.9f} deg"
        )
    else:
        native_res_str = "~90 m (3 arcsec)" if is_glo90 else "~30 m (1 arcsec)"

    acquired_utc = tags.get("ACQUIRED_UTC") or acq.get("acquired_at_utc")
    access_date = str(acquired_utc)[:10] if acquired_utc else None

    return LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name=product_name,
        source_identifier=str(s3_key) if s3_key else path.name,
        source_url="https://registry.opendata.aws/copernicus-dem/",
        product_version=product_ver,
        # Official TanDEM-X / WorldDEM radar acquisition epoch — NEVER download time.
        source_date="2010-12 to 2015-01 (TanDEM-X / WorldDEM radar acquisition period)",
        access_date=access_date,
        acquisition_timestamp=str(acquired_utc) if acquired_utc else None,
        native_crs=str(acq.get("crs")) if acq.get("crs") else None,
        units="m",
        native_resolution=native_res_str,
        limitations=(
            "Copernicus DEM is a Digital Surface Model (DSM), not a bare-earth DTM; "
            "vegetation canopy and built structures may influence elevation values. "
            "source_date reflects the radar acquisition period, distinct from download "
            "(acquisition_timestamp) and local alignment (processing_timestamp)."
        ),
        attribution="© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 (Copernicus DEM)",
        license_name="Copernicus DEM Licence (free, full and open access)",
    )


def default_worldcover_provenance(path: Path) -> LayerProvenance:
    """Build ESA WorldCover 2021 provenance separating epoch, download, and processing."""
    tags, acq = _read_acquisition_context(path, "esa_worldcover_2021")
    s3_key = acq.get("s3_key")
    native_res_vals = acq.get("native_resolution")
    if isinstance(native_res_vals, list) and len(native_res_vals) == 2:
        native_res_str = (
            f"10 m ({native_res_vals[0]:.9f} deg x {native_res_vals[1]:.9f} deg)"
        )
    else:
        native_res_str = "10 m"

    acquired_utc = tags.get("ACQUIRED_UTC") or acq.get("acquired_at_utc")
    access_date = str(acquired_utc)[:10] if acquired_utc else None

    return LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name="ESA WorldCover 2021 v200",
        source_identifier=str(s3_key) if s3_key else path.name,
        source_url="https://esa-worldcover.org/en/data-access",
        product_version="v200",
        source_date="2021 (Sentinel-1 & Sentinel-2 annual epoch)",
        access_date=access_date,
        acquisition_timestamp=str(acquired_utc) if acquired_utc else None,
        native_crs=str(acq.get("crs")) if acq.get("crs") else None,
        units="ESA WorldCover class code",
        native_resolution=native_res_str,
        limitations=(
            "Land-cover classification only; NOT a direct fuel-load or fuel-moisture map."
        ),
        attribution=(
            "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
            "(2021) processed by ESA WorldCover consortium."
        ),
        license_name="CC BY 4.0",
    )


@dataclass(frozen=True)
class RasterInputSpec:
    """Explicit specification for aligning an additional georeferenced raster."""

    path: Path
    layer_name: str
    units: str
    is_categorical: bool
    provenance: LayerProvenance
    band: int = 1
    resampling: str | None = None
    nodata_override: float | int | None = None


@dataclass(frozen=True)
class RealGeospatialConfig:
    """Configuration controlling real-world geospatial dataset ingestion."""

    target_grid: GridSpec | None = None
    elevation_path: Path | None = None
    elevation_provenance: LayerProvenance | None = None
    landcover_path: Path | None = None
    landcover_provenance: LayerProvenance | None = None
    firms_csv_path: Path | None = None
    era5_path: Path | None = None
    era5_interpolation: str = "linear_uv"
    era5_config: Era5IngestionConfig | None = None
    extra_rasters: dict[str, RasterInputSpec] = field(default_factory=dict)
    required_layers: tuple[str, ...] = ()
    derive_terrain: bool = True
    derive_burnable_mask: bool = True
    worldcover_policy: WorldCoverBurnabilityPolicy = field(
        default_factory=WorldCoverBurnabilityPolicy
    )
    alignment_policy: RasterAlignmentPolicy = field(default_factory=RasterAlignmentPolicy)
    forbid_synthetic: bool = True
    strict_weather_horizon: bool = False
    processed_output_dir: Path | None = None
    manifest_path: Path | None = None


def _discover_first(directory: Path, patterns: tuple[str, ...]) -> Path | None:
    if not directory.is_dir():
        return None
    for pat in patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return matches[0]
    return None


def write_processed_dataset_bundle(
    dataset: FirelineDataset,
    *,
    output_dir: Path,
    source_files: dict[str, Path],
    alignment_reports: list[RasterAlignmentReport],
    manifest_path: Path | None = None,
) -> tuple[Path, Path]:
    """Deterministically export aligned layers + reproducibility manifest JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "real_aligned_64x64.npz"
    arrays: dict[str, np.ndarray] = {}
    for name, layer in sorted(dataset.layers.items()):
        arrays[name] = layer.data
        if layer.valid_mask is not None:
            arrays[f"{name}__valid_mask"] = layer.valid_mask.astype(np.uint8)
    for name, layer in sorted(dataset.extra_layers.items()):
        arrays[f"extra__{name}"] = layer.data
        if layer.valid_mask is not None:
            arrays[f"extra__{name}__valid_mask"] = layer.valid_mask.astype(np.uint8)
    arrays["cell_size_m"] = np.array(dataset.grid.cell_size_m, dtype=np.float64)
    np.savez_compressed(npz_path, **arrays)

    actual_manifest_path = manifest_path or (output_dir / "reproducibility_manifest.json")
    actual_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    source_checksums = {
        label: {"path": str(p), "sha256": _sha256_file(p), "bytes": int(p.stat().st_size)}
        for label, p in sorted(source_files.items())
        if p.is_file()
    }
    manifest: dict[str, Any] = {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset.dataset_name,
        "dataset_status": dataset.dataset_status,
        "processed_npz": str(npz_path),
        "processed_npz_sha256": _sha256_file(npz_path),
        "grid": {
            "rows": dataset.grid.rows,
            "cols": dataset.grid.cols,
            "cell_size_m": dataset.grid.cell_size_m,
            "step_minutes": dataset.grid.step_minutes,
            "horizon_steps": dataset.grid.horizon_steps,
            "crs": dataset.grid.crs,
            "transform": list(dataset.grid.transform),
        },
        "source_files": source_checksums,
        "alignment_reports": [
            {
                "layer_name": r.layer_name,
                "source_path": r.source_path,
                "source_crs": r.source_crs,
                "target_crs": r.target_crs,
                "source_resolution": list(r.source_resolution),
                "target_resolution": list(r.target_resolution),
                "resampling_method": r.resampling_method,
                "coverage_pct": r.coverage_pct,
                "nodata_pct": r.nodata_pct,
                "valid_cells": r.valid_cells,
                "total_cells": r.total_cells,
                "reprojected": r.reprojected,
                "pixel_aligned": r.pixel_aligned,
            }
            for r in alignment_reports
        ],
        "layer_provenance": {
            name: layer.provenance.to_dict()
            for name, layer in sorted(dataset.layers.items())
        },
        "extra_layer_provenance": {
            name: layer.provenance.to_dict()
            for name, layer in sorted(dataset.extra_layers.items())
        },
        "weather_provenance": (
            dataset.weather.provenance.to_dict()
            if dataset.weather is not None and dataset.weather.provenance is not None
            else None
        ),
        "provenance_summary": dataset.provenance_summary(),
        "diagnostics": [
            {
                "code": f.code,
                "severity": f.severity.value,
                "component": f.component,
                "message": f.message,
                "details": f.details,
            }
            for f in dataset.diagnostics
        ],
    }
    actual_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return npz_path, actual_manifest_path


class RealGeospatialAdapter:
    """Adapter mapping real local GeoTIFF, FIRMS CSV, and ERA5-Land files to FirelineDataset.

    Never fabricates missing fuel-load, fuel-moisture, canopy, ignition, or weather
    observations and never silently substitutes synthetic layers when forbid_synthetic=True.
    """

    name: str = "real_geospatial"

    def load(
        self,
        source_path: Path,
        config: DatasetLoadConfig | RealGeospatialConfig | None = None,
    ) -> FirelineDataset:
        root = Path(source_path)
        if isinstance(config, RealGeospatialConfig):
            rcfg = config
        elif isinstance(config, DatasetLoadConfig):
            rcfg = RealGeospatialConfig(
                forbid_synthetic=config.forbid_synthetic,
                strict_weather_horizon=config.strict_weather_horizon,
            )
        else:
            rcfg = RealGeospatialConfig()

        grid = rcfg.target_grid or load_canonical_grid_spec()

        # Resolve paths either explicitly or via standard subdirectory discovery.
        elev_path = rcfg.elevation_path or _discover_first(
            root / "copernicus", ("*.tif", "*.tiff")
        )
        lc_path = rcfg.landcover_path or _discover_first(
            root / "worldcover", ("*.tif", "*.tiff")
        )
        firms_path = rcfg.firms_csv_path or _discover_first(root / "firms", ("*.csv",))
        era5_path = rcfg.era5_path or _discover_first(
            root / "era5_land", ("*.csv", "*.json", "*.npz")
        )

        layers: dict[str, Layer2D] = {}
        extra_layers: dict[str, Layer2D] = {}
        extra_tables: dict[str, pd.DataFrame] = {}
        weather: WeatherSeries | None = None
        findings: list[ValidationFinding] = []
        alignment_reports: list[RasterAlignmentReport] = []
        source_files: dict[str, Path] = {}
        metadata: dict[str, Any] = {
            "source_root": str(root),
            "forbid_synthetic": rcfg.forbid_synthetic,
            "data_origin": "REAL_LOCAL_GEOSPATIAL_SOURCES",
        }

        if elev_path is not None:
            source_files["elevation_m"] = Path(elev_path)
            elev_prov = rcfg.elevation_provenance or default_copernicus_dem_provenance(
                Path(elev_path)
            )
            elev_layer, elev_rep, elev_findings = align_raster_to_grid(
                elev_path,
                grid,
                layer_name="elevation_m",
                units="m",
                is_categorical=False,
                provenance=elev_prov,
                policy=rcfg.alignment_policy,
            )
            layers["elevation_m"] = elev_layer
            alignment_reports.append(elev_rep)
            findings.extend(elev_findings)

            if rcfg.derive_terrain:
                slope_layer, aspect_layer, terrain_findings = derive_slope_and_aspect(
                    elev_layer, grid
                )
                layers["slope_deg"] = slope_layer
                layers["aspect_deg"] = aspect_layer
                findings.extend(terrain_findings)

        if lc_path is not None:
            source_files["landcover_code"] = Path(lc_path)
            lc_prov = rcfg.landcover_provenance or default_worldcover_provenance(Path(lc_path))
            lc_layer, lc_rep, lc_findings = align_raster_to_grid(
                lc_path,
                grid,
                layer_name="landcover_code",
                units="ESA WorldCover class code",
                is_categorical=True,
                provenance=lc_prov,
                policy=rcfg.alignment_policy,
            )
            layers["landcover_code"] = lc_layer
            alignment_reports.append(lc_rep)
            findings.extend(lc_findings)

            if rcfg.derive_burnable_mask:
                bm_layer, bm_findings = derive_burnable_mask_from_worldcover(
                    lc_layer, policy=rcfg.worldcover_policy
                )
                layers["burnable_mask"] = bm_layer
                findings.extend(bm_findings)
            else:
                findings.extend(validate_worldcover_layer(lc_layer))

        for key, spec in rcfg.extra_rasters.items():
            source_files[f"extra:{key}"] = Path(spec.path)
            extra_layer, extra_rep, extra_findings = align_raster_to_grid(
                spec.path,
                grid,
                layer_name=spec.layer_name,
                units=spec.units,
                is_categorical=spec.is_categorical,
                provenance=spec.provenance,
                band=spec.band,
                resampling=spec.resampling,
                policy=rcfg.alignment_policy,
                nodata_override=spec.nodata_override,
            )
            extra_layers[spec.layer_name] = extra_layer
            alignment_reports.append(extra_rep)
            findings.extend(extra_findings)

        if firms_path is not None:
            source_files["firms_observations"] = Path(firms_path)
            firms_df, firms_prov, firms_findings = load_firms_csv(firms_path, grid=grid)
            extra_tables["firms_observations"] = firms_df
            metadata["firms_provenance"] = firms_prov.to_dict()
            findings.extend(firms_findings)

        if era5_path is not None:
            source_files["era5_land"] = Path(era5_path)
            weather, era5_raw, era5_findings = load_era5_land(
                era5_path,
                grid,
                config=rcfg.era5_config,
                interpolation=rcfg.era5_interpolation if rcfg.era5_config is None else None,
            )
            extra_tables["era5_land_raw"] = era5_raw
            findings.extend(era5_findings)

        # Fail loudly if caller requires layers that are absent.
        present_names = set(layers) | set(extra_layers)
        missing_required = [name for name in rcfg.required_layers if name not in present_names]
        if missing_required:
            raise DatasetValidationError(
                f"Required real geospatial layer(s) missing: {missing_required}.",
                findings=(
                    ValidationFinding(
                        code="MISSING_REQUIRED_REAL_LAYER",
                        severity=FindingSeverity.ERROR,
                        component="real_adapter",
                        message=(
                            f"Missing required real layer(s): {missing_required}. "
                            "Synthetic substitution is disabled."
                        ),
                        details={"missing_layers": missing_required},
                    ),
                ),
            )

        # Enforce strict no-synthetic policy when enabled.
        if rcfg.forbid_synthetic:
            for lname, layer in {**layers, **extra_layers}.items():
                if layer.provenance.is_synthetic:
                    raise DatasetValidationError(
                        f"Synthetic layer {lname!r} forbidden under forbid_synthetic=True.",
                        findings=(
                            ValidationFinding(
                                code="SYNTHETIC_DATA_FORBIDDEN",
                                severity=FindingSeverity.ERROR,
                                component="real_adapter",
                                message=f"Layer {lname!r} carries SYNTHETIC provenance.",
                                details={"layer": lname},
                            ),
                        ),
                    )
            if (
                weather is not None
                and weather.provenance is not None
                and weather.provenance.is_synthetic
            ):
                raise DatasetValidationError(
                    "Synthetic weather series forbidden under forbid_synthetic=True.",
                    findings=(
                        ValidationFinding(
                            code="SYNTHETIC_DATA_FORBIDDEN",
                            severity=FindingSeverity.ERROR,
                            component="real_adapter",
                            message="Weather series carries SYNTHETIC provenance.",
                        ),
                    ),
                )

        # Honest capability gap diagnostics for absent real-world inputs.
        expected_sim_layers = ("fuel_load_kg_m2", "fuel_moisture_pct", "canopy_cover_fraction")
        missing_optional = [name for name in expected_sim_layers if name not in present_names]
        if missing_optional:
            findings.append(
                ValidationFinding(
                    code="MISSING_REAL_CAPABILITY",
                    severity=FindingSeverity.INFO,
                    component="real_adapter",
                    message=(
                        f"Real dataset does not supply {missing_optional}. "
                        "These layers remain honestly absent (no fabricated values)."
                    ),
                    details={"missing_optional_layers": missing_optional},
                )
            )
        if weather is None:
            findings.append(
                ValidationFinding(
                    code="MISSING_REAL_CAPABILITY",
                    severity=FindingSeverity.INFO,
                    component="real_adapter",
                    message="Real dataset has no weather forcing attached (ERA5-Land not provided).",
                    details={"missing_component": "weather"},
                )
            )

        metadata["alignment_reports"] = [
            {
                "layer_name": r.layer_name,
                "source_crs": r.source_crs,
                "target_crs": r.target_crs,
                "source_resolution": list(r.source_resolution),
                "target_resolution": list(r.target_resolution),
                "resampling_method": r.resampling_method,
                "coverage_pct": r.coverage_pct,
                "nodata_pct": r.nodata_pct,
                "reprojected": r.reprojected,
                "pixel_aligned": r.pixel_aligned,
            }
            for r in alignment_reports
        ]

        dataset = FirelineDataset(
            dataset_name="FIRELINE Real Geospatial Dataset",
            dataset_status="REAL_PARTIAL_PUBLIC_LAYERS",
            grid=grid,
            layers=layers,
            weather=weather,
            units=(),
            scenarios={},
            extra_layers=extra_layers,
            extra_tables=extra_tables,
            metadata=metadata,
        )

        validation_findings = validate_dataset(
            dataset,
            strict_weather_horizon=rcfg.strict_weather_horizon,
            raise_on_error=True,
        )
        dataset = dataset.with_diagnostics((*findings, *validation_findings))

        if rcfg.processed_output_dir is not None:
            npz_path, manifest_path = write_processed_dataset_bundle(
                dataset,
                output_dir=Path(rcfg.processed_output_dir),
                source_files=source_files,
                alignment_reports=alignment_reports,
                manifest_path=Path(rcfg.manifest_path) if rcfg.manifest_path else None,
            )
            dataset = FirelineDataset(
                dataset_name=dataset.dataset_name,
                dataset_status=dataset.dataset_status,
                grid=dataset.grid,
                layers=dataset.layers,
                weather=dataset.weather,
                units=dataset.units,
                scenarios=dataset.scenarios,
                demonstration_scenarios=dataset.demonstration_scenarios,
                extra_layers=dataset.extra_layers,
                extra_tables=dataset.extra_tables,
                metadata={
                    **dataset.metadata,
                    "processed_npz": str(npz_path),
                    "manifest_path": str(manifest_path),
                },
                diagnostics=dataset.diagnostics,
            )

        return dataset

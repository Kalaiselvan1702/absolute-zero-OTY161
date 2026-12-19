"""FIRELINE data ingestion, raster alignment, validation, and adapter registry."""
from fireline.data.acquisition import acquire_public_geotiffs
from fireline.data.adapters import (
    AdapterRegistry,
    DatasetAdapter,
    SyntheticDevAdapter,
    create_default_registry,
)
from fireline.data.era5 import (
    Era5FirstStepPolicy,
    Era5IngestionConfig,
    Era5PrecipitationDownscaling,
    Era5PrecipitationSemantics,
    get_era5_format_support,
    load_era5_land,
    uv_to_speed_and_wind_from_deg,
)
from fireline.data.firms import (
    FirmsIgnitionConversionPolicy,
    firms_to_candidate_ignitions,
    get_firms_api_key,
    load_firms_csv,
)
from fireline.data.loader import (
    DEFAULT_REGISTRY,
    load_dataset,
    load_dev_dataset,
    load_real_dataset,
)
from fireline.data.raster import (
    RasterAlignmentPolicy,
    RasterAlignmentReport,
    RasterMetadata,
    align_raster_to_grid,
    grid_bounds,
    inspect_raster,
)
from fireline.data.real_adapter import (
    RasterInputSpec,
    RealGeospatialAdapter,
    RealGeospatialConfig,
    default_copernicus_dem_provenance,
    default_worldcover_provenance,
    load_canonical_grid_spec,
    write_processed_dataset_bundle,
)
from fireline.data.terrain import derive_slope_and_aspect
from fireline.data.validators import validate_dataset
from fireline.data.worldcover import (
    WORLDCOVER_2021_CODES,
    WORLDCOVER_ALWAYS_NON_BURNABLE_CODES,
    WORLDCOVER_BURNABLE_CODES,
    WORLDCOVER_CORE_VEGETATION_CODES,
    WORLDCOVER_NON_BURNABLE_CODES,
    WORLDCOVER_POLICY_CONTROLLED_CODES,
    WorldCoverBurnabilityPolicy,
    derive_burnable_mask_from_worldcover,
    validate_worldcover_layer,
)

__all__ = [
    "AdapterRegistry",
    "DEFAULT_REGISTRY",
    "DatasetAdapter",
    "Era5FirstStepPolicy",
    "Era5IngestionConfig",
    "Era5PrecipitationDownscaling",
    "Era5PrecipitationSemantics",
    "FirmsIgnitionConversionPolicy",
    "RasterAlignmentPolicy",
    "RasterAlignmentReport",
    "RasterInputSpec",
    "RasterMetadata",
    "RealGeospatialAdapter",
    "RealGeospatialConfig",
    "SyntheticDevAdapter",
    "WORLDCOVER_2021_CODES",
    "WORLDCOVER_ALWAYS_NON_BURNABLE_CODES",
    "WORLDCOVER_BURNABLE_CODES",
    "WORLDCOVER_CORE_VEGETATION_CODES",
    "WORLDCOVER_NON_BURNABLE_CODES",
    "WORLDCOVER_POLICY_CONTROLLED_CODES",
    "WorldCoverBurnabilityPolicy",
    "acquire_public_geotiffs",
    "align_raster_to_grid",
    "create_default_registry",
    "default_copernicus_dem_provenance",
    "default_worldcover_provenance",
    "derive_burnable_mask_from_worldcover",
    "derive_slope_and_aspect",
    "firms_to_candidate_ignitions",
    "get_era5_format_support",
    "get_firms_api_key",
    "grid_bounds",
    "inspect_raster",
    "load_canonical_grid_spec",
    "load_dataset",
    "load_dev_dataset",
    "load_era5_land",
    "load_firms_csv",
    "load_real_dataset",
    "uv_to_speed_and_wind_from_deg",
    "validate_dataset",
    "validate_worldcover_layer",
    "write_processed_dataset_bundle",
]

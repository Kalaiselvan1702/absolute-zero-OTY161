"""Deterministic entry points for loading FIRELINE datasets."""
from __future__ import annotations

from pathlib import Path

from fireline.config import DEFAULT_DATA_DIR, DatasetLoadConfig
from fireline.contracts.dataset import FirelineDataset
from fireline.data.adapters import AdapterRegistry, create_default_registry
from fireline.data.real_adapter import RealGeospatialConfig

DEFAULT_REGISTRY: AdapterRegistry = create_default_registry()


def load_dataset(
    source_path: str | Path,
    *,
    adapter_name: str = "synthetic_dev",
    config: DatasetLoadConfig | RealGeospatialConfig | None = None,
    registry: AdapterRegistry | None = None,
) -> FirelineDataset:
    """Load and validate a FirelineDataset using the named registered adapter."""
    active_registry = registry if registry is not None else DEFAULT_REGISTRY
    return active_registry.load(adapter_name, Path(source_path), config=config)


def load_dev_dataset(
    data_dir: str | Path | None = None,
    *,
    config: DatasetLoadConfig | None = None,
) -> FirelineDataset:
    """Load the bundled synthetic 64x64 development dataset deterministically."""
    path = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    return load_dataset(path, adapter_name="synthetic_dev", config=config)


def load_real_dataset(
    source_path: str | Path,
    *,
    config: RealGeospatialConfig | None = None,
    registry: AdapterRegistry | None = None,
) -> FirelineDataset:
    """Load and validate a real geospatial dataset via RealGeospatialAdapter."""
    cfg = config if config is not None else RealGeospatialConfig(forbid_synthetic=True)
    return load_dataset(
        source_path,
        adapter_name="real_geospatial",
        config=cfg,
        registry=registry,
    )

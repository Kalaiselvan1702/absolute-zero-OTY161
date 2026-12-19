"""Tests for provenance tracking, extensible adapter registry, and raw-data preservation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AdapterRegistry,
    DEFAULT_DATA_DIR,
    DatasetLoadConfig,
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    create_default_registry,
    load_dataset,
    load_dev_dataset,
    validate_dataset,
)

# Phase 0 baseline SHA-256 prefixes recorded before any Phase 1 edits.
_EXPECTED_DATA_HASH_PREFIXES: dict[str, str] = {
    "fireline_dev_64x64.npz": "a837becbcb6d",
    "metadata.json": "db7fa3883d8e",
    "scenarios.json": "4b2b850eaa54",
    "weather_timeseries.csv": "e295131195ce",
    "firefighting_units.csv": "4c5deeb8c135",
}


class _MockAddonAdapter:
    """Minimal mock adapter proving future datasets can supply custom schemas."""

    name: str = "mock_custom_addon"

    def load(
        self,
        source_path: Path,
        config: DatasetLoadConfig | None = None,
    ) -> FirelineDataset:
        grid = GridSpec(rows=64, cols=64, cell_size_m=100.0, step_minutes=10, horizon_steps=72)
        elev_prov = LayerProvenance(
            kind=ProvenanceKind.MEASURED,
            source_name="mock_dem",
            units="m",
        )
        custom_prov = LayerProvenance(
            kind=ProvenanceKind.ESTIMATED,
            source_name="mock_addon_sensor",
            units="dimensionless",
        )
        ds = FirelineDataset(
            dataset_name="Mock Custom Dataset",
            dataset_status="TEST_CUSTOM_SCHEMA",
            grid=grid,
            layers={
                "elevation_m": Layer2D(
                    name="elevation_m",
                    data=np.full((64, 64), 2000.0, dtype=np.float32),
                    units="m",
                    provenance=elev_prov,
                )
            },
            extra_layers={
                "custom_visibility_index": Layer2D(
                    name="custom_visibility_index",
                    data=np.ones((64, 64), dtype=np.float32),
                    units="dimensionless",
                    provenance=custom_prov,
                )
            },
            extra_tables={
                "custom_events": pd.DataFrame({"event_id": ["E1"], "step": [12]})
            },
        )
        findings = validate_dataset(ds)
        return ds.with_diagnostics(findings)


def test_dev_dataset_provenance_all_synthetic() -> None:
    ds = load_dev_dataset()
    summary = ds.provenance_summary()
    assert summary["elevation_m"] == ProvenanceKind.SYNTHETIC.value
    assert summary["landcover_code"] == ProvenanceKind.SYNTHETIC.value
    assert summary["fuel_load_kg_m2"] == ProvenanceKind.SYNTHETIC.value
    assert summary["weather"] == ProvenanceKind.SYNTHETIC.value
    assert summary["units"] == ProvenanceKind.SYNTHETIC.value
    for value in summary.values():
        assert value == ProvenanceKind.SYNTHETIC.value


def test_adapter_registry_custom_registration_and_extras(tmp_path: Path) -> None:
    registry = create_default_registry()
    assert registry.list_adapters() == ["real_geospatial", "synthetic_dev"]

    mock = _MockAddonAdapter()
    registry.register(mock)
    assert registry.list_adapters() == ["mock_custom_addon", "real_geospatial", "synthetic_dev"]

    with pytest.raises(ValueError):
        registry.register(mock)

    with pytest.raises(KeyError):
        registry.get("nonexistent_adapter")

    ds = load_dataset(tmp_path, adapter_name="mock_custom_addon", registry=registry)
    assert ds.has_layer("elevation_m")
    assert ds.has_layer("custom_visibility_index")
    assert not ds.has_layer("fuel_load_kg_m2")  # optional layers genuinely optional
    assert "custom_events" in ds.extra_tables
    summary = ds.provenance_summary()
    assert summary["elevation_m"] == "MEASURED"
    assert summary["extra:custom_visibility_index"] == "ESTIMATED"


def test_raw_data_files_and_arrays_preserved() -> None:
    for filename, expected_prefix in _EXPECTED_DATA_HASH_PREFIXES.items():
        path = DEFAULT_DATA_DIR / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        assert digest == expected_prefix, (
            f"Raw dataset file {filename} changed! Expected {expected_prefix}, got {digest}"
        )

    ds = load_dev_dataset()
    assert ds.fuel_load_kg_m2 is not None
    with pytest.raises(ValueError):
        ds.fuel_load_kg_m2.data[0, 0] = 999.0  # read-only guard

"""Tests for deterministic development dataset loading, grid, and capabilities."""
from __future__ import annotations

import numpy as np
import pytest

from fireline import (
    CANONICAL_LAYER_NAMES,
    CapabilityRequirement,
    DatasetLoadConfig,
    DatasetValidationError,
    GridSpec,
    load_dev_dataset,
)


def test_load_dev_dataset_grid_and_dimensions() -> None:
    ds = load_dev_dataset()
    grid = ds.grid
    assert grid.shape == (64, 64)
    assert grid.rows == 64
    assert grid.cols == 64
    assert grid.cell_size_m == 100.0
    assert grid.cell_area_m2 == 10_000.0
    assert grid.cell_area_ha == 1.0
    assert grid.total_area_ha == 4096.0
    assert grid.step_minutes == 10
    assert grid.horizon_steps == 72
    assert grid.horizon_minutes == 720
    assert grid.crs == "EPSG:32643"
    assert grid.transform[0] > 0
    assert grid.transform[4] < 0
    assert grid.in_bounds(0, 0)
    assert grid.in_bounds(63, 63)
    assert not grid.in_bounds(-1, 0)
    assert not grid.in_bounds(64, 0)


def test_load_dev_dataset_all_layers_shapes_dtypes_units() -> None:
    ds = load_dev_dataset()
    expected_dtypes = {
        "elevation_m": np.float32,
        "slope_deg": np.float32,
        "aspect_deg": np.float32,
        "landcover_code": np.uint8,
        "fuel_load_kg_m2": np.float32,
        "fuel_moisture_pct": np.float32,
        "canopy_cover_fraction": np.float32,
        "burnable_mask": np.uint8,
        "latitude": np.float64,
        "longitude": np.float64,
    }
    for name in CANONICAL_LAYER_NAMES:
        layer = ds.get_layer(name)
        assert layer is not None, f"Missing layer {name}"
        assert layer.shape == (64, 64)
        assert layer.dtype == expected_dtypes[name]
        assert layer.units.strip() != ""
        assert layer.is_finite
        assert not layer.data.flags.writeable

    assert ds.landcover_code is not None and ds.landcover_code.is_categorical
    assert ds.burnable_mask is not None and ds.burnable_mask.is_categorical
    assert ds.elevation_m is not None and not ds.elevation_m.is_categorical
    assert len(ds.units) == 4
    assert len(ds.scenarios) == 4
    assert "S04_MULTI_IGNITION_CORRECTED_DEMO" in ds.demonstration_scenarios


def test_load_dev_dataset_deterministic() -> None:
    ds_a = load_dev_dataset()
    ds_b = load_dev_dataset()
    assert ds_a.grid == ds_b.grid
    assert ds_a.list_layers() == ds_b.list_layers()
    for name in ds_a.list_layers():
        la = ds_a.get_layer(name)
        lb = ds_b.get_layer(name)
        assert la is not None and lb is not None
        assert np.array_equal(la.data, lb.data)
    assert ds_a.weather is not None and ds_b.weather is not None
    assert ds_a.weather.records.equals(ds_b.weather.records)
    assert ds_a.units == ds_b.units
    assert ds_a.diagnostics == ds_b.diagnostics


def test_grid_spec_rejects_invalid_configurations() -> None:
    with pytest.raises(ValueError):
        GridSpec(rows=0, cols=64)
    with pytest.raises(ValueError):
        GridSpec(cell_size_m=-10.0)
    with pytest.raises(ValueError):
        GridSpec(transform=(100.0, 0.0, 0.0, 0.0, 100.0, 0.0))  # not north-up
    with pytest.raises(ValueError):
        GridSpec(transform=(100.0, 0.0, 0.0))  # type: ignore[arg-type]


def test_capability_requirements() -> None:
    ds = load_dev_dataset()
    req_ok = CapabilityRequirement(
        component_name="physics_kernel",
        required_layers=("elevation_m", "fuel_load_kg_m2", "fuel_moisture_pct", "burnable_mask"),
        optional_layers=("canopy_cover_fraction", "fog_density_proxy"),
        requires_weather=True,
        requires_units=True,
        requires_scenarios=True,
    )
    res_ok = ds.check_capabilities(req_ok)
    assert res_ok.satisfied
    assert res_ok.missing_layers == ()
    assert res_ok.available_optional_layers == ("canopy_cover_fraction",)

    req_missing = CapabilityRequirement(
        component_name="future_module",
        required_layers=("elevation_m", "missing_layer"),
    )
    res_missing = ds.check_capabilities(req_missing)
    assert not res_missing.satisfied
    assert res_missing.missing_layers == ("missing_layer",)

    req_real_only = CapabilityRequirement(
        component_name="validated_predictor",
        required_layers=("elevation_m",),
        requires_weather=True,
        forbid_synthetic=True,
    )
    res_real_only = ds.check_capabilities(req_real_only)
    assert not res_real_only.satisfied
    assert any("synthetic" in issue.lower() for issue in res_real_only.issues)


def test_forbid_synthetic_adapter_config_raises() -> None:
    cfg = DatasetLoadConfig(forbid_synthetic=True)
    with pytest.raises(DatasetValidationError) as exc_info:
        load_dev_dataset(config=cfg)
    assert any(f.code == "SYNTHETIC_DATA_FORBIDDEN" for f in exc_info.value.findings)

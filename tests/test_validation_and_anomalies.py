"""Tests for fatal validation errors and all four Phase 0 anomaly diagnostics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import (
    DatasetValidationError,
    FindingSeverity,
    FirelineDataset,
    GridSpec,
    IgnitionPolicy,
    IgnitionSpec,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    ScenarioSpec,
    UnitSpec,
    WeatherSeries,
    load_dev_dataset,
    validate_dataset,
)


def _by_code(dataset: FirelineDataset, code: str) -> list:
    return [f for f in dataset.diagnostics if f.code == code]


def test_phase0_four_anomalies_detected_verbatim() -> None:
    ds = load_dev_dataset()

    # 1. aspect_deg sign mismatch (~94.96 deg mean error)
    aspect_findings = _by_code(ds, "ASPECT_SIGN_MISMATCH")
    assert len(aspect_findings) == 1
    assert aspect_findings[0].severity == FindingSeverity.WARNING
    assert aspect_findings[0].details["mean_abs_diff_deg"] > 80.0

    # 2. Water corridor splits grid into 2 components; U04 sits on non-burnable Built-up
    water_findings = _by_code(ds, "WATER_CORRIDOR_PARTITION")
    assert len(water_findings) == 1
    wf = water_findings[0]
    assert wf.severity == FindingSeverity.WARNING
    assert wf.details["num_components"] == 2
    assert sorted(wf.details["component_sizes"].values()) == [1158, 2811]
    assert wf.details["unit_components"]["U01"] == wf.details["unit_components"]["U03"]
    assert wf.details["unit_components"]["U02"] == wf.details["unit_components"]["U04"]
    assert wf.details["unit_components"]["U01"] != wf.details["unit_components"]["U02"]

    u_nb_findings = _by_code(ds, "UNIT_ON_NON_BURNABLE_LANDCOVER")
    assert any(f.details["unit_id"] == "U04" for f in u_nb_findings)

    # 3. S04_MULTI_IGNITION primary ignition (20, 18) sits on water (code=80)
    ig_findings = _by_code(ds, "SCENARIO_IGNITION_NON_BURNABLE")
    assert len(ig_findings) == 1
    assert ig_findings[0].details["scenario_id"] == "S04_MULTI_IGNITION"
    assert ig_findings[0].details["row"] == 20
    assert ig_findings[0].details["col"] == 18
    assert ig_findings[0].details["landcover_code"] == 80

    # 4. Non-zero fuel (96) and canopy (87) noise on non-burnable cells
    fuel_noise = _by_code(ds, "NON_BURNABLE_FUEL_NOISE")
    assert len(fuel_noise) == 1
    assert fuel_noise[0].details["affected_cells"] == 96

    canopy_noise = _by_code(ds, "NON_BURNABLE_CANOPY_NOISE")
    assert len(canopy_noise) == 1
    assert canopy_noise[0].details["affected_cells"] == 87

    # Also verify missing weather_profile INFO note for S03 & S04
    defaulted = _by_code(ds, "SCENARIO_WEATHER_PROFILE_DEFAULTED")
    assert {f.details["scenario_id"] for f in defaulted} == {
        "S03_DRY_FUEL",
        "S04_MULTI_IGNITION",
    }


def test_effective_fuel_load_masks_without_mutating_raw() -> None:
    ds = load_dev_dataset()
    assert ds.burnable_mask is not None
    assert ds.fuel_load_kg_m2 is not None

    raw_before = ds.fuel_load_kg_m2.data.copy()
    nb = ds.burnable_mask.data == 0
    assert int(((raw_before > 0) & nb).sum()) == 96

    eff = ds.effective_fuel_load()
    assert eff.dtype == np.float32
    assert np.all(eff[nb] == 0.0)
    assert np.array_equal(eff[~nb], raw_before[~nb])
    # Raw layer remains completely untouched
    assert np.array_equal(ds.fuel_load_kg_m2.data, raw_before)


def test_ignition_policies_and_corrected_demo_scenario() -> None:
    ds = load_dev_dataset()
    s04_raw = ds.get_scenario("S04_MULTI_IGNITION", include_demo=False)
    bad_ig = s04_raw.ignitions[0]
    assert (bad_ig.row, bad_ig.col) == (20, 18)

    # Default STRICT_REJECT rejects water ignition
    ok, resolved, finding = ds.validate_ignition(bad_ig)
    assert not ok
    assert resolved is None
    assert finding is not None
    assert finding.code == "IGNITION_ON_NON_BURNABLE"
    assert finding.severity == FindingSeverity.ERROR

    # Out-of-bounds rejected even under SNAP_NEAREST_BURNABLE
    ok_oob, res_oob, find_oob = ds.validate_ignition(
        IgnitionSpec(row=70, col=5, step=0),
        policy=IgnitionPolicy.SNAP_NEAREST_BURNABLE,
    )
    assert not ok_oob
    assert res_oob is None
    assert find_oob is not None and find_oob.code == "IGNITION_OUT_OF_BOUNDS"

    # Opt-in SNAP_NEAREST_BURNABLE deterministically relocates to burnable cell
    ok_snap, res_snap, find_snap = ds.validate_ignition(
        bad_ig, policy=IgnitionPolicy.SNAP_NEAREST_BURNABLE
    )
    assert ok_snap and res_snap is not None
    assert ds.burnable_mask is not None
    assert ds.burnable_mask.data[res_snap.row, res_snap.col] == 1
    assert find_snap is not None and find_snap.code == "IGNITION_SNAPPED_TO_BURNABLE"

    # Corrected demo variant is separate and passes strict validation
    demo = ds.get_scenario("S04_MULTI_IGNITION_CORRECTED_DEMO")
    assert demo.is_demonstration_variant
    assert demo.derived_from_scenario_id == "S04_MULTI_IGNITION"
    for ig in demo.ignitions:
        ok_demo, _, _ = ds.validate_ignition(ig, policy=IgnitionPolicy.STRICT_REJECT)
        assert ok_demo


def test_validator_rejects_bad_shape_nonfinite_and_invalid_mask() -> None:
    ds = load_dev_dataset()
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test", units="m")

    # Wrong shape
    bad_layers = dict(ds.layers)
    bad_layers["elevation_m"] = Layer2D(
        name="elevation_m", data=np.zeros((63, 64), dtype=np.float32), units="m", provenance=prov
    )
    bad_ds = FirelineDataset(
        dataset_name="bad_shape", dataset_status="TEST", grid=ds.grid, layers=bad_layers
    )
    with pytest.raises(DatasetValidationError) as exc:
        validate_dataset(bad_ds)
    assert any(f.code == "LAYER_SHAPE_MISMATCH" for f in exc.value.findings)

    # Non-finite values
    nan_arr = ds.elevation_m.data.copy() if ds.elevation_m else np.zeros((64, 64), np.float32)
    nan_arr[5, 5] = np.nan
    bad_layers2 = dict(ds.layers)
    bad_layers2["elevation_m"] = Layer2D(
        name="elevation_m", data=nan_arr, units="m", provenance=prov
    )
    bad_ds2 = FirelineDataset(
        dataset_name="nan_elev", dataset_status="TEST", grid=ds.grid, layers=bad_layers2
    )
    with pytest.raises(DatasetValidationError) as exc2:
        validate_dataset(bad_ds2)
    assert any(f.code == "LAYER_NON_FINITE_VALUES" for f in exc2.value.findings)

    # Invalid burnable_mask value
    bad_mask = np.ones((64, 64), dtype=np.uint8)
    bad_mask[0, 0] = 2
    bad_layers3 = dict(ds.layers)
    bad_layers3["burnable_mask"] = Layer2D(
        name="burnable_mask", data=bad_mask, units="binary {0,1}", provenance=prov, is_categorical=True
    )
    bad_ds3 = FirelineDataset(
        dataset_name="bad_mask", dataset_status="TEST", grid=ds.grid, layers=bad_layers3
    )
    with pytest.raises(DatasetValidationError) as exc3:
        validate_dataset(bad_ds3)
    assert any(f.code == "LAYER_VALUE_OUT_OF_RANGE" for f in exc3.value.findings)


def test_validator_rejects_bad_weather_duplicate_units_and_oob_ignitions() -> None:
    ds = load_dev_dataset()
    assert ds.weather is not None

    # Non-monotonic weather steps
    bad_df = ds.weather.records.copy()
    bad_df.loc[5, "step"] = 4
    bad_weather = WeatherSeries(records=bad_df, step_minutes=10, provenance=ds.weather.provenance)
    with pytest.raises(DatasetValidationError) as exc_w:
        validate_dataset(
            FirelineDataset(
                dataset_name="bad_weather", dataset_status="TEST", grid=ds.grid, weather=bad_weather
            )
        )
    assert any(f.code == "WEATHER_CHRONOLOGY_INVALID" for f in exc_w.value.findings)

    # Duplicate unit IDs
    dup_units = (ds.units[0], ds.units[0])
    with pytest.raises(DatasetValidationError) as exc_u:
        validate_dataset(
            FirelineDataset(
                dataset_name="dup_units", dataset_status="TEST", grid=ds.grid, units=dup_units
            )
        )
    assert any(f.code == "DUPLICATE_UNIT_ID" for f in exc_u.value.findings)

    # Out-of-bounds unit
    oob_unit = UnitSpec(
        unit_id="U99",
        row=64,
        col=0,
        travel_speed_m_s=3.0,
        suppression_capacity_units=50.0,
        suppression_rate_units_per_min=1.0,
        cooldown_minutes=10.0,
    )
    with pytest.raises(DatasetValidationError) as exc_uoob:
        validate_dataset(
            FirelineDataset(
                dataset_name="oob_unit", dataset_status="TEST", grid=ds.grid, units=(oob_unit,)
            )
        )
    assert any(f.code == "UNIT_OUT_OF_BOUNDS" for f in exc_uoob.value.findings)

    # Out-of-bounds ignition
    bad_sc = {
        "BAD_IG": ScenarioSpec(
            scenario_id="BAD_IG",
            description="oob ignition",
            ignitions=(IgnitionSpec(row=-1, col=10, step=0, intensity=1.0),),
        )
    }
    with pytest.raises(DatasetValidationError) as exc_ig:
        validate_dataset(
            FirelineDataset(
                dataset_name="oob_ig", dataset_status="TEST", grid=ds.grid, scenarios=bad_sc
            )
        )
    assert any(f.code == "IGNITION_OUT_OF_BOUNDS" for f in exc_ig.value.findings)


def test_missing_required_file_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dev_dataset(data_dir=tmp_path)

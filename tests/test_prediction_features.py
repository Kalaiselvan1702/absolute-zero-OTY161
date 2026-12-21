"""Phase 5 tests for deterministic, provenance-aware environmental feature extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fireline import (
    DatasetValidationError,
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    WeatherSeries,
    build_scenario_c_planar_slope,
    extract_environmental_features,
    load_dev_dataset,
)


def test_dev_feature_extraction_provenance_aspect_fix_and_human_missing() -> None:
    ds = load_dev_dataset()
    bundle = extract_environmental_features(ds, step=0)

    cap = bundle.capability_report
    assert "elevation_m" in cap.available_features
    assert "fuel_load_kg_m2" in cap.available_features
    assert "wind_speed_m_s" in cap.available_features
    assert cap.human_influence_available is False
    assert cap.temporal_features_available is False  # synthetic CSV has no UTC timestamps
    for hfeat in ("distance_to_roads_m", "settlement_proximity_m", "infrastructure_proximity_m"):
        assert hfeat in cap.missing_features

    # Synthetic dev dataset triggers Phase 0 aspect N-S sign warning, while raw aspect_deg stays untouched
    assert any("N-S sign defect" in w for w in cap.warnings)
    assert "aspect_slope_drying_proxy" in bundle.features
    assert "solar_drying_exposure" not in bundle.features
    assert bundle.descriptors["aspect_slope_drying_proxy"].provenance.kind == ProvenanceKind.SYNTHETIC
    # Arrays must be strictly immutable
    assert bundle.features["elevation_m"].flags.writeable is False
    assert bundle.valid_masks["elevation_m"].flags.writeable is False

    # Determinism check
    bundle2 = extract_environmental_features(ds, step=0)
    for k in bundle.features:
        assert np.array_equal(bundle.features[k], bundle2.features[k], equal_nan=True)


def test_feature_nodata_propagation_step_window_and_utc_extraction() -> None:
    ds_base = build_scenario_c_planar_slope(slope_deg=15.0, downslope_aspect_deg=180.0)
    g = ds_base.grid
    elev = ds_base.elevation_m.data.copy()
    elev[5, 5] = np.nan
    valid = np.ones(g.shape, dtype=bool)
    valid[5, 5] = False

    elev_est = Layer2D(
        name="elevation_m",
        data=elev,
        units="m",
        provenance=LayerProvenance(kind=ProvenanceKind.ESTIMATED, source_name="test_planar_dem_fixture", units="m"),
        valid_mask=valid,
    )
    bm_der = Layer2D(
        name="burnable_mask",
        data=ds_base.burnable_mask.data,
        units="binary {0,1}",
        provenance=LayerProvenance(kind=ProvenanceKind.DERIVED, source_name="test_wc", units="binary {0,1}"),
        is_categorical=True,
    )
    # 360-wraparound wind test across 350 deg and 10 deg -> circular mean should be 0.0 deg!
    df_w = pd.DataFrame(
        {
            "step": [0, 1, 2],
            "elapsed_minutes": [0, 10, 20],
            "timestamp_utc": [
                "2023-03-10T08:00:00Z",
                "2023-03-10T08:10:00Z",
                "2023-03-10T08:20:00Z",
            ],
            "temperature_c": [20.0, 22.0, 24.0],
            "relative_humidity_pct": [50.0, 45.0, 40.0],
            "wind_speed_m_s": [6.0, 6.0, 6.0],
            "wind_direction_from_deg": [350.0, 10.0, 0.0],
            "precipitation_mm_per_10min": [0.0, 0.0, 0.0],
            "provenance": "ESTIMATED",
        }
    )
    w = WeatherSeries(
        records=df_w,
        step_minutes=10,
        provenance=LayerProvenance(kind=ProvenanceKind.ESTIMATED, source_name="era5_test", units="mixed"),
        wind_reference_height_m=10.0,
        wind_height_semantics="10m_test",
    )
    # Supply one optional human-influence raster via extra_layers (synthetic/estimated test fixture, NOT measured)
    road_dist = Layer2D(
        name="distance_to_roads_m",
        data=np.full(g.shape, 250.0, dtype=np.float32),
        units="m",
        provenance=LayerProvenance(kind=ProvenanceKind.ESTIMATED, source_name="test_road_distance_fixture", units="m"),
    )
    ds_realish = FirelineDataset(
        dataset_name="utc_window_test",
        dataset_status="TEST",
        grid=g,
        layers={"elevation_m": elev_est, "burnable_mask": bm_der},
        extra_layers={"distance_to_roads_m": road_dist},
        weather=w,
    )

    bundle = extract_environmental_features(ds_realish, step_window=(0, 1), forbid_synthetic=True)
    assert bundle.descriptors["aspect_slope_drying_proxy"].provenance.kind == ProvenanceKind.ESTIMATED
    assert bundle.capability_report.temporal_features_available is True
    assert bundle.capability_report.human_influence_available is True
    assert "distance_to_roads_m" in bundle.features
    assert float(bundle.features["wind_direction_from_deg"][0, 0]) == pytest.approx(0.0, abs=1e-4)
    assert float(bundle.features["temperature_c"][0, 0]) == pytest.approx(21.0, abs=1e-4)
    assert float(bundle.features["hour_of_day_utc"][0, 0]) == pytest.approx(8.0 + 10.0 / 60.0, abs=1e-4)
    # Nodata propagates cleanly in elevation & slope_deg without filling
    assert not bundle.valid_masks["elevation_m"][5, 5]
    assert np.isnan(bundle.features["elevation_m"][5, 5])
    assert not bundle.valid_masks["slope_deg"][5, 5]
    assert not bundle.valid_masks["slope_deg"][5, 6]

    # forbid_synthetic rejects synthetic dataset
    with pytest.raises(DatasetValidationError) as exc:
        extract_environmental_features(load_dev_dataset(), forbid_synthetic=True)
    assert any(f.code == "SYNTHETIC_DATA_FORBIDDEN" for f in exc.value.findings)

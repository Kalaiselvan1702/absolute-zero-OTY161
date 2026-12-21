"""Phase 5 tests for transparent heuristic ignition-risk baseline."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    HEURISTIC_OUTPUT_SEMANTICS,
    DatasetValidationError,
    FeatureNormalizationSpec,
    FirelineDataset,
    HeuristicRiskConfig,
    IgnitionRiskMode,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    RiskCategory,
    build_scenario_a_flat_zero_wind,
    build_scenario_b_cardinal_wind,
    build_scenario_c_planar_slope,
    build_scenario_d_fuel_moisture,
    compute_heuristic_ignition_risk,
    compute_ignition_risk,
    explain_top_risk_regions,
    load_dev_dataset,
)


def test_heuristic_score_range_non_burnable_nodata_and_no_prob_claim() -> None:
    ds = load_dev_dataset()
    risk = compute_ignition_risk(ds, mode="risk_baseline", step=0)

    assert risk.mode == IgnitionRiskMode.RISK_BASELINE
    assert risk.output_semantics == HEURISTIC_OUTPUT_SEMANTICS
    assert risk.is_calibrated_probability is False
    assert risk.predicted_probability is None
    assert risk.score_range == (0.0, 100.0)

    valid_b = risk.valid_mask & risk.burnable_mask
    assert float(risk.ignition_risk_score[valid_b].min()) >= 0.0
    assert float(risk.ignition_risk_score[valid_b].max()) <= 100.0

    # Non-burnable water/urban cells must be 0.0 and flagged NON_BURNABLE
    nb = risk.valid_mask & (~risk.burnable_mask)
    assert nb.any()
    assert np.all(risk.ignition_risk_score[nb] == 0.0)
    assert np.all(risk.risk_category[nb] == int(RiskCategory.NON_BURNABLE))

    # Anti-double-counting: fuel_load_kg_m2 present => landcover_flammability_prior must NOT be active
    # and aspect_slope_drying_proxy must NOT be active by default (slope_deg carries full terrain weight)
    assert "fuel_load_kg_m2" in risk.active_weights
    assert "landcover_flammability_prior" not in risk.active_weights
    assert "aspect_slope_drying_proxy" not in risk.active_weights
    assert "solar_drying_exposure" not in risk.active_weights
    assert risk.active_weights["slope_deg"] == pytest.approx(0.20, abs=1e-9)
    assert math.isclose(sum(risk.active_weights.values()), 1.0, abs_tol=1e-9)
    assert risk.data_adequacy["calibrated_probability_supported"] is False

    # Cell explanation & top risk regions work structurally without LLM
    top = explain_top_risk_regions(risk, top_n=3)
    assert len(top) == 3
    assert top[0]["score"] >= top[1]["score"] >= top[2]["score"]
    cell_exp = risk.explain_cell(top[0]["row"], top[0]["col"])
    assert cell_exp["output_semantics"] == HEURISTIC_OUTPUT_SEMANTICS
    assert cell_exp["is_calibrated_probability"] is False
    assert "top_contributions" in cell_exp


def test_heuristic_monotonic_responses_config_validation_and_nodata() -> None:
    dry_ds = build_scenario_d_fuel_moisture(fuel_load_kg_m2=2.0, fuel_moisture_pct=8.0)
    wet_ds = build_scenario_d_fuel_moisture(fuel_load_kg_m2=2.0, fuel_moisture_pct=32.0)
    low_fuel_ds = build_scenario_d_fuel_moisture(fuel_load_kg_m2=0.3, fuel_moisture_pct=15.0)
    high_fuel_ds = build_scenario_d_fuel_moisture(fuel_load_kg_m2=2.0, fuel_moisture_pct=15.0)
    calm_ds = build_scenario_a_flat_zero_wind()
    windy_ds = build_scenario_b_cardinal_wind(270.0, wind_speed_m_s=10.0)
    steep_ds = build_scenario_c_planar_slope(slope_deg=25.0, downslope_aspect_deg=180.0)

    r_dry = compute_heuristic_ignition_risk(dry_ds)
    r_wet = compute_heuristic_ignition_risk(wet_ds)
    r_lf = compute_heuristic_ignition_risk(low_fuel_ds)
    r_hf = compute_heuristic_ignition_risk(high_fuel_ds)
    r_calm = compute_heuristic_ignition_risk(calm_ds)
    r_wind = compute_heuristic_ignition_risk(windy_ds)
    r_steep = compute_heuristic_ignition_risk(steep_ds)

    assert float(r_dry.ignition_risk_score[12, 12]) > float(r_wet.ignition_risk_score[12, 12])
    assert float(r_hf.ignition_risk_score[12, 12]) > float(r_lf.ignition_risk_score[12, 12])
    assert float(r_wind.ignition_risk_score[12, 12]) > float(r_calm.ignition_risk_score[12, 12])
    assert float(r_steep.ignition_risk_score[12, 12]) > float(r_calm.ignition_risk_score[12, 12])

    # Config validations reject bad weights & unsorted thresholds
    with pytest.raises(ValueError):
        HeuristicRiskConfig(weights={"slope_deg": -0.5})
    with pytest.raises(ValueError):
        HeuristicRiskConfig(category_thresholds=(50.0, 40.0, 75.0))
    with pytest.raises(ValueError):
        FeatureNormalizationSpec("slope_deg", lower_bound=20.0, upper_bound=10.0)

    # Nodata propagation sets score=NaN and category=INVALID_OR_NODATA
    elev_nan = calm_ds.elevation_m.data.copy()
    elev_nan[3, 4] = np.nan
    vm = np.ones(calm_ds.grid.shape, dtype=bool)
    vm[3, 4] = False
    layers_no_slope = {k: v for k, v in calm_ds.layers.items() if k != "slope_deg"}
    ds_nd = FirelineDataset(
        dataset_name="nodata_risk",
        dataset_status="TEST",
        grid=calm_ds.grid,
        layers={
            **layers_no_slope,
            "elevation_m": Layer2D(
                name="elevation_m", data=elev_nan, units="m", provenance=calm_ds.elevation_m.provenance, valid_mask=vm
            ),
        },
        weather=calm_ds.weather,
    )
    res_nd = compute_heuristic_ignition_risk(ds_nd)
    assert not res_nd.valid_mask[3, 4]
    assert np.isnan(res_nd.ignition_risk_score[3, 4])
    assert int(res_nd.risk_category[3, 4]) == int(RiskCategory.INVALID_OR_NODATA)

    # Rejects when zero active weighted features are available
    ds_empty = FirelineDataset(
        dataset_name="empty",
        dataset_status="TEST",
        grid=calm_ds.grid,
        layers={"burnable_mask": calm_ds.burnable_mask},
    )
    with pytest.raises(DatasetValidationError) as exc:
        compute_heuristic_ignition_risk(ds_empty)
    assert any(f.code == "NO_USABLE_RISK_FEATURES" for f in exc.value.findings)

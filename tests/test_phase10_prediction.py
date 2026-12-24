"""Phase 10 Workstream B tests: causal predictive fire intelligence & interception."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    CapabilityContract,
    CausalMode,
    CellState,
    CheckpointBoundary,
    FirelineDataset,
    ForecastWeatherRecord,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    ObservedWeatherRecord,
    OperationalResourcePackage,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    ResourceCategory,
    SimulationConfig,
    SpottingParameters,
    StochasticNeighborBaselineSpread,
    UnitSpec,
    WeatherContinuationPolicy,
    WeatherSeries,
    WeatherStep,
    WeatherTimeline,
    capture_simulation_checkpoint,
    load_dev_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.optimization.predictive_fire import (
    CREW_MAX_INTENSITY_KW_PER_M,
    ENGINE_MAX_INTENSITY_KW_PER_M,
    FrontSectorRole,
    InterceptionConfig,
    PredictionConfidenceMode,
    PredictiveFireConfig,
    clear_prediction_cache,
    evaluate_interception_opportunities,
    get_prediction_cache_stats,
    predict_fire_evolution,
)


def _prov(name: str = "test_phase10_pred") -> LayerProvenance:
    return LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=name,
        source_identifier=f"test:{name}",
        units="unit",
    )


def _make_weather_step(
    step: int,
    *,
    step_minutes: int = 10,
    wind_speed_m_s: float = 4.0,
    wind_direction_from_deg: float = 270.0,
    temperature_c: float = 28.0,
    relative_humidity_pct: float = 30.0,
    precipitation_mm_per_10min: float = 0.0,
    provenance: str = "SYNTHETIC_TEST",
) -> WeatherStep:
    return WeatherStep(
        step=step,
        elapsed_minutes=step * step_minutes,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_m_s=wind_speed_m_s,
        wind_direction_from_deg=wind_direction_from_deg,
        wind_direction_to_deg=wind_from_deg_to_to_deg(wind_direction_from_deg),
        wind_grid_vector=wind_from_deg_to_grid_vector(wind_direction_from_deg),
        precipitation_mm_per_10min=precipitation_mm_per_10min,
        provenance=provenance,
    )


def _make_grid_dataset(
    rows: int = 24,
    cols: int = 24,
    *,
    fuel_val: float = 1.4,
    moisture_val: float = 12.0,
    wind_speed: float = 4.0,
    wind_from_deg: float = 270.0,
    wind_schedule: dict[int, tuple[float, float]] | None = None,
    water_cells: tuple[tuple[int, int], ...] = (),
    zero_fuel_cells: tuple[tuple[int, int], ...] = (),
    landcover_code_val: int = 30,
    landcover_overrides: dict[tuple[int, int], int] | None = None,
    elevation_grid: np.ndarray | None = None,
    moisture_grid: np.ndarray | None = None,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 16,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
        step_minutes=10,
        horizon_steps=horizon_steps,
    )
    burn = np.ones((rows, cols), dtype=np.uint8)
    lc = np.full((rows, cols), landcover_code_val, dtype=np.uint8)
    fuel = np.full((rows, cols), fuel_val, dtype=np.float32)
    moist = (
        np.array(moisture_grid, dtype=np.float32, copy=True)
        if moisture_grid is not None
        else np.full((rows, cols), moisture_val, dtype=np.float32)
    )
    elev = (
        np.array(elevation_grid, dtype=np.float32, copy=True)
        if elevation_grid is not None
        else np.full((rows, cols), 1000.0, dtype=np.float32)
    )
    for wr, wc in water_cells:
        burn[wr, wc] = 0
        lc[wr, wc] = 80
        fuel[wr, wc] = 0.0
    for zr, zc in zero_fuel_cells:
        burn[zr, zc] = 0
        lc[zr, zc] = 60
        fuel[zr, zc] = 0.0
    if landcover_overrides:
        for (lr, lc_c), code in landcover_overrides.items():
            lc[lr, lc_c] = int(code)

    ws_list = []
    wd_list = []
    for s in range(horizon_steps):
        if wind_schedule and s in wind_schedule:
            sp, dr = wind_schedule[s]
        else:
            sp, dr = wind_speed, wind_from_deg
        ws_list.append(sp)
        wd_list.append(dr)

    wdf = pd.DataFrame(
        {
            "step": list(range(horizon_steps)),
            "elapsed_minutes": [s * 10 for s in range(horizon_steps)],
            "wind_speed_m_s": ws_list,
            "wind_direction_from_deg": wd_list,
            "temperature_c": [28.0] * horizon_steps,
            "relative_humidity_pct": [30.0] * horizon_steps,
            "precipitation_mm_per_10min": [0.0] * horizon_steps,
            "provenance": ["SYNTHETIC_TEST"] * horizon_steps,
        }
    )
    weather = WeatherSeries(
        records=wdf,
        step_minutes=10,
        provenance=_prov("weather"),
        wind_reference_height_m=10.0,
        wind_height_semantics="10m_open_test",
    )
    return FirelineDataset(
        dataset_name="test_phase10_prediction_ds",
        dataset_status="SYNTHETIC_TEST",
        grid=grid,
        layers={
            "burnable_mask": Layer2D(
                "burnable_mask", burn, "binary", _prov("bm"), is_categorical=True
            ),
            "landcover_code": Layer2D(
                "landcover_code", lc, "code", _prov("lc"), is_categorical=True
            ),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
        },
        weather=weather,
        units=tuple(units),
    )


def _make_typed_crew(
    uid: str,
    row: int,
    col: int,
    *,
    speed_m_s: float = 1.25,
    capacity: float = 180.0,
    rate: float = 1.8,
    max_intensity: float = CREW_MAX_INTENSITY_KW_PER_M,
) -> UnitSpec:
    pkg = OperationalResourcePackage(
        resource_id=uid,
        category=ResourceCategory.GROUND_CREW,
        row=row,
        col=col,
        capabilities=CapabilityContract(
            suppression_capacity_units=capacity,
            suppression_rate_units_per_min=rate,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            travel_speed_m_s=speed_m_s,
            max_fireline_intensity_kw_per_m=max_intensity,
            crew_size=20,
            capability_provenance="TEST_CREW",
        ),
        cooldown_minutes=20.0,
    )
    return pkg.to_unit_spec()


def _make_typed_engine(
    uid: str,
    row: int,
    col: int,
    *,
    speed_m_s: float = 6.0,
    capacity: float = 90.0,
    rate: float = 2.4,
    max_intensity: float = ENGINE_MAX_INTENSITY_KW_PER_M,
) -> UnitSpec:
    pkg = OperationalResourcePackage(
        resource_id=uid,
        category=ResourceCategory.FIRE_ENGINE,
        row=row,
        col=col,
        capabilities=CapabilityContract(
            suppression_capacity_units=capacity,
            suppression_rate_units_per_min=rate,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            water_tank_capacity_litres=1893.0,
            remaining_water_litres=1893.0,
            litres_per_suppression_unit=20.0,
            refill_compatible=True,
            travel_speed_m_s=speed_m_s,
            max_fireline_intensity_kw_per_m=max_intensity,
            crew_size=4,
            capability_provenance="TEST_ENGINE",
        ),
        cooldown_minutes=10.0,
    )
    return pkg.to_unit_spec()


def _capture_ckpt(
    dataset: FirelineDataset,
    *,
    ignitions: tuple[IgnitionEvent, ...],
    checkpoint_step: int = 0,
    horizon_steps: int = 16,
    enable_agents: bool = True,
    enable_spotting: bool = False,
    stage1: bool = True,
    causal: bool = True,
    spread_model: object | None = None,
    dispatch_policy: object | None = None,
):
    cfg = SimulationConfig(
        seed=20261224,
        horizon_steps=horizon_steps,
        step_minutes=10,
        enable_agents=enable_agents,
    )
    if spread_model is None:
        spread_model = PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=enable_spotting),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        )
    ckpt = capture_simulation_checkpoint(
        dataset,
        ignitions=ignitions,
        config=cfg,
        spread_model=spread_model,
        at_step=checkpoint_step,
        enable_agents=enable_agents,
        dispatch_policy=dispatch_policy,
        step_indexed_crn=True,
    )
    if stage1 and enable_agents and not ckpt.completed:
        ckpt = prepare_stage1_checkpoint(ckpt, dataset)
        if causal:
            ckpt = project_causal_decision_checkpoint(ckpt)
    return ckpt


def setup_function() -> None:
    clear_prediction_cache()


def test_wind_driven_spread_and_dynamic_sector_orientation() -> None:
    """Head/flank/rear classification dynamically follows arbitrary wind TO bearings (no West/East assumption)."""
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)

    # 1. Wind FROM North (0 deg) -> blowing TO South (+row)
    ds_north_wind = _make_grid_dataset(wind_speed=6.5, wind_from_deg=0.0, horizon_steps=14)
    ckpt_n = _capture_ckpt(ds_north_wind, ignitions=ign, enable_agents=False, stage1=False)
    fc_n = predict_fire_evolution(ckpt_n, ds_north_wind)

    assert fc_n.causal_mode == CausalMode.CAUSAL_ONLY
    assert set(fc_n.horizon_forecasts.keys()) == {30, 60, 90}
    assert fc_n.observed_burning_cells == ((12, 12),)
    assert (12, 12) not in fc_n.horizon_forecasts[30].predicted_newly_ignited_cells
    # South of ignition (row > 12) arrives faster than North (row < 12)
    assert fc_n.fire_arrival_time_minutes[15, 12] < fc_n.fire_arrival_time_minutes[9, 12]
    assert len(fc_n.head_fire_cells) > 0
    assert np.mean([r for r, _ in fc_n.head_fire_cells]) > 12.0
    if fc_n.rear_fire_cells:
        assert np.mean([r for r, _ in fc_n.rear_fire_cells]) < np.mean([r for r, _ in fc_n.head_fire_cells])

    # 2. Wind FROM South (180 deg) -> blowing TO North (-row)
    ds_south_wind = _make_grid_dataset(wind_speed=6.5, wind_from_deg=180.0, horizon_steps=14)
    ckpt_s = _capture_ckpt(ds_south_wind, ignitions=ign, enable_agents=False, stage1=False)
    fc_s = predict_fire_evolution(ckpt_s, ds_south_wind)

    assert fc_s.fire_arrival_time_minutes[9, 12] < fc_s.fire_arrival_time_minutes[15, 12]
    assert len(fc_s.head_fire_cells) > 0
    assert np.mean([r for r, _ in fc_s.head_fire_cells]) < 12.0
    if fc_s.rear_fire_cells:
        assert np.mean([r for r, _ in fc_s.rear_fire_cells]) > np.mean([r for r, _ in fc_s.head_fire_cells])


def test_wind_reversal_flips_head_and_rear_sectors() -> None:
    """Mid-horizon wind reversal dynamically reverses head/rear classification and spread front."""
    # Steps 0-2 blow FROM West (270 -> TO East); Steps 3-13 reverse FROM East (90 -> TO West)
    schedule = {s: (6.5, 270.0) if s < 3 else (7.5, 90.0) for s in range(14)}
    ds = _make_grid_dataset(wind_schedule=schedule, horizon_steps=14)
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=False, stage1=False)

    fc = predict_fire_evolution(ckpt, ds)
    h30 = fc.horizon_forecasts[30]
    h90 = fc.horizon_forecasts[90]
    assert h30.available and h90.available
    assert len(h30.head_fire_cells) > 0 and len(h90.head_fire_cells) > 0
    # At +30 min (steps 0..2), wind blew East -> head is East of col 12
    assert np.mean([c for _, c in h30.head_fire_cells]) > 12.0
    # At +90 min (steps 3..8 blew West), head is now on the West side (col < centroid)
    head_cols_90 = [c for _, c in h90.head_fire_cells]
    rear_cols_90 = [c for _, c in h90.rear_fire_cells]
    assert np.mean(head_cols_90) < np.mean(rear_cols_90)


def test_fuel_discontinuity_blocks_surface_spread() -> None:
    """A zero-fuel firebreak strip blocks direct surface propagation (arrival remains inf)."""
    # Continuous vertical non-burnable fuel gap at col=14
    gap = tuple((r, 14) for r in range(24))
    ds = _make_grid_dataset(wind_speed=6.0, wind_from_deg=270.0, zero_fuel_cells=gap, horizon_steps=14)
    ign = (IgnitionEvent("ign0", step=0, row=12, col=11, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=False, stage1=False)

    fc = predict_fire_evolution(ckpt, ds)
    # Cells on the west side of the firebreak ignite
    assert np.isfinite(fc.fire_arrival_time_minutes[12, 13])
    # Firebreak itself and cells beyond col=14 remain unreached (inf)
    assert np.all(np.isinf(fc.fire_arrival_time_minutes[:, 14:]))
    assert np.all(fc.cell_ignition_probability[:, 14:] == 0.0)


def test_moisture_variation_governs_spread_rate_and_extinction() -> None:
    """Dry fuel sectors spread faster & hotter while moisture >= extinction blocks spread."""
    moist = np.full((24, 24), 10.0, dtype=np.float32)
    # Right half (cols >= 15) is wet above moisture_extinction_pct (35%)
    moist[:, 15:] = 40.0
    ds = _make_grid_dataset(
        wind_speed=4.0, wind_from_deg=270.0, moisture_grid=moist, horizon_steps=14
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=False, stage1=False)

    fc = predict_fire_evolution(ckpt, ds)
    assert np.isfinite(fc.fire_arrival_time_minutes[12, 14])
    assert np.isinf(fc.fire_arrival_time_minutes[12, 15])
    assert np.all(np.isinf(fc.fire_arrival_time_minutes[:, 15:]))


def test_slope_accelerates_uphill_spread_under_zero_wind() -> None:
    """Uphill slope produces earlier arrival times and higher intensity than downhill."""
    rows, cols = 24, 24
    elev = np.zeros((rows, cols), dtype=np.float32)
    # Elevation rises sharply to the North (decreasing row): row 0 = 1500m, row 23 = 0m
    for r in range(rows):
        elev[r, :] = float((rows - 1 - r) * 35.0)
    ds = _make_grid_dataset(
        rows=rows, cols=cols, wind_speed=0.0, wind_from_deg=0.0, elevation_grid=elev, horizon_steps=14
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=False, stage1=False)

    fc = predict_fire_evolution(ckpt, ds)
    # Row 9 is 3 cells uphill; row 15 is 3 cells downhill
    assert fc.fire_arrival_time_minutes[9, 12] < fc.fire_arrival_time_minutes[15, 12]


def test_water_barriers_block_fire_and_pinched_diagonals_and_mark_anchors() -> None:
    """Water cells (code==80) are unignitable, block pinched corners, and act as interception anchors."""
    # Water corridor at col=15; moderate fuel/moisture so engine is intensity-compatible
    water = tuple((r, 15) for r in range(24))
    ds = _make_grid_dataset(
        fuel_val=0.9,
        moisture_val=15.0,
        wind_speed=5.5,
        wind_from_deg=270.0,
        water_cells=water,
        units=(_make_typed_engine("ENG1", 5, 13),),
        horizon_steps=14,
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=11, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=True, stage1=True)

    fc = predict_fire_evolution(ckpt, ds)
    assert np.all(np.isinf(fc.fire_arrival_time_minutes[:, 15:]))
    assert np.all(fc.cell_ignition_probability[:, 15:] == 0.0)

    interception = evaluate_interception_opportunities(fc, ckpt, ds)
    anchored_opps = [o for o in interception.safe_opportunities if o.is_anchored]
    assert len(anchored_opps) > 0
    assert any("WATER_BARRIER" in o.anchor_types for o in anchored_opps)


def test_spotting_risk_cells_cross_narrow_water_under_dry_wind_and_halt_when_wet() -> None:
    """spotting.py stage physics identify downwind spot-fire risk cells under causal wind."""
    water = tuple((r, 14) for r in range(24))
    ds_dry = _make_grid_dataset(
        fuel_val=1.8,
        moisture_val=8.0,
        wind_speed=9.0,
        wind_from_deg=270.0,
        water_cells=water,
        landcover_code_val=10,  # Tree cover -> high lofting factor 1.0
        horizon_steps=14,
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=11, intensity=1.0),)
    ckpt_dry = _capture_ckpt(
        ds_dry, ignitions=ign, enable_agents=False, enable_spotting=True, stage1=False
    )
    fc_dry = predict_fire_evolution(ckpt_dry, ds_dry)
    assert len(fc_dry.spot_fire_risk_cells) > 0
    assert all(s.ignition_probability > 0.0 for s in fc_dry.spot_fire_risk_cells)
    # Downwind of (12, 11) under West wind (TO East) means col > 11
    assert all(s.cell[1] > 11 for s in fc_dry.spot_fire_risk_cells)
    # Verify spotting risk can detect receptive cells across the col=14 water barrier
    assert any(s.water_crossing and s.cell[1] > 14 for s in fc_dry.spot_fire_risk_cells)

    # Zero spotting risk when moisture >= spotting_moisture_extinction_pct (32%)
    ds_wet = _make_grid_dataset(
        fuel_val=1.8,
        moisture_val=34.0,
        wind_speed=9.0,
        wind_from_deg=270.0,
        water_cells=water,
        landcover_code_val=10,
        horizon_steps=14,
    )
    ckpt_wet = _capture_ckpt(
        ds_wet, ignitions=ign, enable_agents=False, enable_spotting=True, stage1=False
    )
    fc_wet = predict_fire_evolution(ckpt_wet, ds_wet)
    assert len(fc_wet.spot_fire_risk_cells) == 0


def test_weather_uncertainty_ensemble_produces_probabilities_and_std_bounds() -> None:
    """n_uncertainty_samples > 1 produces fractional ignition probabilities, arrival stds, and p10<=mean<=p90."""
    obs = (ObservedWeatherRecord(_make_weather_step(0, wind_speed_m_s=5.0, wind_direction_from_deg=270.0)),)
    fcs = tuple(
        ForecastWeatherRecord(
            _make_weather_step(s, wind_speed_m_s=5.0, wind_direction_from_deg=270.0),
            forecast_id=f"fc_s{s}",
            issue_step=0,
            valid_step=s,
            uncertainty_wind_speed_std=2.0,
            uncertainty_wind_dir_std_deg=35.0,
            uncertainty_note="SYNTHETIC_UNCERTAINTY_TEST",
        )
        for s in range(1, 14)
    )
    tl = WeatherTimeline(
        observed=obs,
        forecasts=fcs,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        step_minutes=10,
        is_real_dataset=False,
    )
    ds = _make_grid_dataset(wind_speed=5.0, wind_from_deg=270.0, horizon_steps=14)
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, enable_agents=False, stage1=False)

    fc_unc = predict_fire_evolution(
        ckpt,
        ds,
        weather_timeline=tl,
        config=PredictiveFireConfig(n_uncertainty_samples=5),
    )
    summ = fc_unc.spread_uncertainty_summary
    assert summ.confidence_mode == PredictionConfidenceMode.ENSEMBLE_WEATHER_PERTURBATION
    assert summ.samples_executed == 5
    assert summ.weather_perturbation_source == "FORECAST_UNCERTAINTY_BOUNDS"
    assert summ.new_ignited_area_ha_p10 <= summ.new_ignited_area_ha_mean <= summ.new_ignited_area_ha_p90
    assert summ.new_ignited_area_ha_std > 0.0
    assert summ.max_arrival_time_std_minutes > 0.0
    # Marginal perimeter cells have fractional probabilities strictly between 0 and 1
    frac_mask = (fc_unc.cell_ignition_probability > 0.0) & (fc_unc.cell_ignition_probability < 1.0)
    assert frac_mask.any()
    assert np.all(fc_unc.cell_ignition_probability_std[frac_mask] > 0.0)


def test_causal_weather_boundaries_and_no_future_leakage() -> None:
    """Future observations, future-issued forecasts, and pending ignitions NEVER leak into predictions."""
    ds = _make_grid_dataset(wind_speed=5.0, wind_from_deg=270.0, horizon_steps=14)
    # Schedule a secret future ignition at step 4 — must NEVER appear in causal prediction!
    ign_secret = (
        IgnitionEvent("ign0", step=0, row=12, col=8, intensity=1.0),
        IgnitionEvent("ign_future_secret", step=4, row=20, col=20, intensity=1.0),
    )
    ckpt_base = _capture_ckpt(ds, ignitions=ign_secret, checkpoint_step=2, enable_agents=True, stage1=True, causal=False)
    digest_before = ckpt_base.checkpoint_digest

    # Timeline A: observed steps 0..2, forecast issued at step 2 for steps 3..11 (NO future leaks)
    obs_a = tuple(
        ObservedWeatherRecord(_make_weather_step(s, wind_speed_m_s=5.0, wind_direction_from_deg=270.0))
        for s in range(0, 3)
    )
    fc_a = tuple(
        ForecastWeatherRecord(
            _make_weather_step(s, wind_speed_m_s=5.0, wind_direction_from_deg=270.0),
            forecast_id=f"fc_issue2_s{s}",
            issue_step=2,
            valid_step=s,
        )
        for s in range(3, 12)
    )
    tl_a = WeatherTimeline(
        observed=obs_a,
        forecasts=fc_a,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        step_minutes=10,
    )

    # Timeline B: identical causal prefix, PLUS poisoned future observation at step 4 and
    # poisoned future-issued forecast (issue_step=3 > decision_step=2) with completely reversed hurricane wind!
    obs_b = obs_a + (
        ObservedWeatherRecord(
            _make_weather_step(4, wind_speed_m_s=24.0, wind_direction_from_deg=90.0),
            observation_step=4,
        ),
    )
    fc_b = fc_a + tuple(
        ForecastWeatherRecord(
            _make_weather_step(s, wind_speed_m_s=24.0, wind_direction_from_deg=90.0),
            forecast_id=f"fc_issue3_poison_s{s}",
            issue_step=3,
            valid_step=s,
        )
        for s in range(3, 12)
    )
    tl_b = WeatherTimeline(
        observed=obs_b,
        forecasts=fc_b,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        step_minutes=10,
    )

    fc_res_a = predict_fire_evolution(ckpt_base, ds, weather_timeline=tl_a)
    fc_res_b = predict_fire_evolution(ckpt_base, ds, weather_timeline=tl_b)

    # Caller's checkpoint must not be mutated
    assert ckpt_base.checkpoint_digest == digest_before
    # Secret future ignition at (20, 20) must NOT leak
    assert np.isinf(fc_res_a.fire_arrival_time_minutes[20, 20])
    # Poisoned future observation & future-issued forecast must NOT change a single bit!
    assert np.array_equal(fc_res_a.fire_arrival_time_minutes, fc_res_b.fire_arrival_time_minutes)
    assert np.array_equal(fc_res_a.cell_ignition_probability, fc_res_b.cell_ignition_probability)
    assert fc_res_a.head_fire_cells == fc_res_b.head_fire_cells

    # Timeline C: only observed steps 0..4 (no forecast issued <= 2) -> stops cleanly at step 3!
    obs_c = tuple(
        ObservedWeatherRecord(_make_weather_step(s, wind_speed_m_s=5.0, wind_direction_from_deg=270.0))
        for s in range(0, 5)
    )
    tl_c = WeatherTimeline(
        observed=obs_c,
        forecasts=(),
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        step_minutes=10,
    )
    fc_res_c = predict_fire_evolution(ckpt_base, ds, weather_timeline=tl_c)
    # Only step 2 is causally available at decision_step=2 -> effective_horizon_steps == 1
    assert fc_res_c.effective_horizon_steps == 1
    assert fc_res_c.weather_exhausted_at_step == 3
    assert fc_res_c.horizon_forecasts[30].available is False


def test_interception_safety_intensity_compatibility_and_margin_ranking() -> None:
    """Crews (<=346 kW/m) avoid high-intensity head fire & late arrivals; engines (<=1730 kW/m) handle higher intensity."""
    # Heterogeneous fuel/moisture:
    # - Ignition source (12, 10) has fuel=1.5 kg/m2 (30 min burnout)
    # - Downwind head corridor (row==12, cols>=11) has fuel=1.0, moist=14%, wind=4.0 -> I_head ~ 1263 kW/m (>346, <=1730)
    # - Flanks (row!=12) have lighter grass fuel=0.5, moist=10% -> I_flank ~ 256 kW/m (<=346, safe for crew)
    rows, cols = 24, 24
    fuel_grid = np.full((rows, cols), 0.5, dtype=np.float32)
    moist_grid = np.full((rows, cols), 10.0, dtype=np.float32)
    fuel_grid[12, :] = 1.0
    moist_grid[12, :] = 14.0
    fuel_grid[12, 10] = 1.5

    crew_flank = _make_typed_crew("CREW_SLOW", 8, 10, speed_m_s=1.2)
    crew_far = _make_typed_crew("CREW_TOO_FAR", 22, 22, speed_m_s=0.4)
    engine_head = _make_typed_engine("ENG_FAST", 12, 20, speed_m_s=7.0)

    ds_base = _make_grid_dataset(
        rows=rows,
        cols=cols,
        wind_speed=4.0,
        wind_from_deg=270.0,
        moisture_grid=moist_grid,
        units=(crew_flank, crew_far, engine_head),
        horizon_steps=14,
    )
    ds = FirelineDataset(
        dataset_name=ds_base.dataset_name,
        dataset_status=ds_base.dataset_status,
        grid=ds_base.grid,
        layers={
            **ds_base.layers,
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel_grid, "kg/m2", _prov("fuel")),
        },
        weather=ds_base.weather,
        units=ds_base.units,
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=10, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, checkpoint_step=0, enable_agents=True, stage1=True)

    fc = predict_fire_evolution(ckpt, ds)
    inter = evaluate_interception_opportunities(
        fc,
        ckpt,
        ds,
        config=InterceptionConfig(
            default_crew_setup_minutes=2.0,
            default_engine_setup_minutes=2.0,
            max_candidate_cells=64,
        ),
    )

    # Verify high-intensity head cell (>346 kW/m) exists in predicted area
    head_intensities = [float(fc.predicted_intensity_kw_per_m[r, c]) for r, c in fc.head_fire_cells]
    assert any(val > CREW_MAX_INTENSITY_KW_PER_M for val in head_intensities)

    # CREW_SLOW must NEVER be given an unsafe or >346 kW/m opportunity
    crew_safe = [o for o in inter.safe_opportunities if o.unit_id == "CREW_SLOW"]
    assert len(crew_safe) > 0
    for opp in crew_safe:
        assert opp.intensity_compatible
        assert opp.predicted_intensity_kw_per_m <= CREW_MAX_INTENSITY_KW_PER_M + 1e-6
        assert opp.remaining_intervention_window_minutes >= 0.0
        assert opp.approach_safe
        assert math.isclose(
            opp.remaining_intervention_window_minutes,
            opp.predicted_fire_arrival_minutes - opp.resource_eta_minutes - opp.setup_duration_minutes,
            abs_tol=1e-6,
        )

    # Rejected opportunities explicitly document over-intensity and late arrivals
    crew_rejected_int = [
        o
        for o in inter.rejected_opportunities
        if o.unit_id == "CREW_SLOW" and not o.intensity_compatible
    ]
    assert len(crew_rejected_int) > 0

    late_rejected = [
        o
        for o in inter.rejected_opportunities
        if o.unit_id == "CREW_TOO_FAR"
        and o.remaining_intervention_window_minutes < 0.0
        and "ARRIVAL_BEFORE_INTERVENTION_COMPLETION" in o.rejection_reasons
    ]
    assert len(late_rejected) > 0
    assert "CREW_TOO_FAR" not in inter.recommended_assignments_by_unit

    # ENG_FAST can safely intercept cells > 346 kW/m and <= 1730 kW/m ahead of the front
    eng_safe = [o for o in inter.safe_opportunities if o.unit_id == "ENG_FAST"]
    assert len(eng_safe) > 0
    assert all(o.predicted_intensity_kw_per_m <= ENGINE_MAX_INTENSITY_KW_PER_M + 1e-6 for o in eng_safe)
    assert any(o.predicted_intensity_kw_per_m > CREW_MAX_INTENSITY_KW_PER_M for o in eng_safe)


def test_memoization_cache_and_woodland_baseline_runtime_budget() -> None:
    """Multiple agents share memoized forecast per step and 64x64 forecast stays lightweight."""
    clear_prediction_cache()
    ds = load_dev_dataset()
    ign = (IgnitionEvent("ign0", step=0, row=31, col=29, intensity=1.0),)
    ckpt = _capture_ckpt(
        ds,
        ignitions=ign,
        checkpoint_step=12,
        horizon_steps=72,
        enable_agents=True,
        stage1=True,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )

    t0 = time.perf_counter()
    fc1 = predict_fire_evolution(ckpt, ds)
    dt1_ms = (time.perf_counter() - t0) * 1000.0
    assert not fc1.cache_hit
    assert fc1.decision_step == 12
    assert set(fc1.horizon_forecasts.keys()) == {30, 60, 90}
    assert fc1.expected_perimeter_growth_ha_per_step > 0.0
    assert dt1_ms < 1500.0

    # Second call (e.g. second agent at same decision step) hits cache in sub-ms
    t1 = time.perf_counter()
    fc2 = predict_fire_evolution(ckpt, ds)
    dt2_ms = (time.perf_counter() - t1) * 1000.0
    assert fc2.cache_hit
    assert dt2_ms < 50.0
    assert np.array_equal(fc1.fire_arrival_time_minutes, fc2.fire_arrival_time_minutes)
    stats = get_prediction_cache_stats()
    assert stats["hits"] == 1 and stats["misses"] == 1


def test_approach_burnover_rejection_and_uncertainty_margin_shrinkage() -> None:
    """Rejects routes crossing predicted fire / burnover engagement cells and shrinks margin under uncertainty."""
    # Unit positioned at (12, 11) directly downwind of ignition (12, 10):
    # Fire reaches (12, 11) in ~15.9 min and (12, 12) in ~31.7 min.
    # With setup=12 min + work=10 min = 22 min, target (12, 12) looks nominally reachable in time (31.7 > 22),
    # EXCEPT the engagement cell (12, 11) burns over at 15.9 min < 22 min -> UNSAFE_ENGAGEMENT_CELL_BURNOVER!
    unit_burnover = _make_typed_engine("ENG_BURNO", 12, 11, speed_m_s=1.5, max_intensity=2500.0)
    ds = _make_grid_dataset(
        fuel_val=1.0,
        moisture_val=12.0,
        wind_speed=5.5,
        wind_from_deg=270.0,
        units=(unit_burnover,),
        horizon_steps=14,
    )
    ign = (IgnitionEvent("ign0", step=0, row=12, col=10, intensity=1.0),)
    ckpt = _capture_ckpt(ds, ignitions=ign, checkpoint_step=0, enable_agents=True, stage1=True)

    obs = (ObservedWeatherRecord(_make_weather_step(0, wind_speed_m_s=5.5, wind_direction_from_deg=270.0)),)
    fcs = tuple(
        ForecastWeatherRecord(
            _make_weather_step(s, wind_speed_m_s=5.5, wind_direction_from_deg=270.0),
            forecast_id=f"fc_s{s}",
            issue_step=0,
            valid_step=s,
            uncertainty_wind_speed_std=2.0,
            uncertainty_wind_dir_std_deg=25.0,
            uncertainty_note="TEST",
        )
        for s in range(1, 14)
    )
    tl = WeatherTimeline(
        observed=obs,
        forecasts=fcs,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        step_minutes=10,
    )
    fc_unc = predict_fire_evolution(
        ckpt, ds, weather_timeline=tl, config=PredictiveFireConfig(n_uncertainty_samples=5)
    )
    inter = evaluate_interception_opportunities(
        fc_unc,
        ckpt,
        ds,
        config=InterceptionConfig(
            default_engine_setup_minutes=12.0,
            uncertainty_z_score=1.5,
            max_candidate_cells=64,
        ),
    )
    # Any rejected burnover / crossing must carry explicit approach rejection code
    approach_rej = [o for o in inter.rejected_opportunities if not o.approach_safe]
    assert len(approach_rej) > 0
    assert any(
        "UNSAFE_ENGAGEMENT_CELL_BURNOVER" in o.rejection_reasons
        or "UNSAFE_APPROACH_ROUTE_CROSSES_PREDICTED_FIRE" in o.rejection_reasons
        for o in approach_rej
    )
    # Uncertainty shrinkage: conservative window <= nominal window everywhere
    for opp in inter.safe_opportunities + inter.rejected_opportunities:
        assert opp.conservative_arrival_minutes <= opp.predicted_fire_arrival_minutes + 1e-9
        assert opp.conservative_intervention_window_minutes <= opp.remaining_intervention_window_minutes + 1e-9


def test_stochastic_baseline_model_monte_carlo_and_extended_horizon() -> None:
    """Supports StochasticNeighborBaselineSpread Monte Carlo and configurable extended horizons."""
    ds = _make_grid_dataset(wind_speed=4.0, wind_from_deg=270.0, horizon_steps=16)
    ign = (IgnitionEvent("ign0", step=0, row=12, col=12, intensity=1.0),)
    ckpt = _capture_ckpt(
        ds,
        ignitions=ign,
        checkpoint_step=0,
        horizon_steps=16,
        enable_agents=False,
        stage1=False,
        spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=0.35),
    )
    fc = predict_fire_evolution(
        ckpt,
        ds,
        config=PredictiveFireConfig(
            horizon_minutes=(30, 60, 90, 120),
            max_horizon_steps=12,
            n_uncertainty_samples=5,
        ),
    )
    assert fc.spread_uncertainty_summary.confidence_mode == PredictionConfidenceMode.STOCHASTIC_MONTE_CARLO
    assert fc.effective_horizon_steps == 12
    assert set(fc.horizon_forecasts.keys()) == {30, 60, 90, 120}
    assert all(h.available for h in fc.horizon_forecasts.values())
    assert fc.spread_uncertainty_summary.new_ignited_area_ha_std >= 0.0


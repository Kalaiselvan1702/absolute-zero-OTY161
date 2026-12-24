"""Independent Phase 8 verification suite covering deterministic Cases A-Y.

Validates:
  - A-E: Completion <72, active >72 with valid future weather, active at 72
    without future weather (WEATHER_INPUT_EXHAUSTED), missing/sentinel wind
    stop, and missing/out-of-range required humidity stop.
  - F-I: Observed->Forecast handoff, causal issue_step > decision_step
    rejection, issue_step <= decision_step acceptance, and forecast coverage end.
  - J-L: Explicit synthetic continuation, deterministic seeded reproducibility,
    and strict real-dataset safeguard on `real_ooty_public_v1`.
  - M-R: Checkpoint restoration at horizon boundaries, continuous vs split run
    equivalence across extended horizons (deterministic + step_indexed_crn),
    spotting continuity, mobilisation/travel continuity, calibrated water refill
    continuity, and recovery/clearance continuity.
  - S-X: Residual fire remains incomplete/ACTIVE, verified EXTINGUISHED
    classification, RESOURCE_LIMITED termination + futile replan suppression +
    WEATHER_TIMELINE_UPDATED wakeup, UNREACHABLE termination,
    WEATHER_INPUT_EXHAUSTED vs HORIZON_REACHED distinction (incl. CONTAINTED
    precedence), and bounded `max_operational_horizon_steps` / 1440 cap.
  - Y: Independent session-state + shared dataset immutability + live HTTP API
    (`/extend`, `/weather` up to 262_144 bytes, PAUSED_WEATHER_UNAVAILABLE 409
    guard & unpause, RFC-8259 JSON, no path leaks) + BLACKOUT causal guarantee.
"""
from __future__ import annotations

import http.client
import json
import math
import threading
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    ApparatusSpec,
    CapabilityContract,
    CausalMode,
    CellState,
    CheckpointBoundary,
    CompletionReason,
    CrewSpec,
    DispatchConfig,
    EstimatedFuelWeatherProfile,
    FirelineDataset,
    FuelPolicy,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    LogisticsNetworkConfig,
    NearestFeasibleDispatchPolicy,
    OperationalResourcePackage,
    PersonnelSpec,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    ProvenanceKind,
    RecoveryKind,
    RecoveryPolicyConfig,
    ResourceCatalogue,
    ResourceCategory,
    ResourceDepot,
    ResourceLifecycleState,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StagingStatus,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    UnitStatus,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    load_dev_dataset,
    load_real_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.analyst.context_builder import FORBIDDEN_FIXTURE_KEYS, find_forbidden_keys_recursive
from fireline.api.blackout_service import resolve_blackout_data_dir
from fireline.api.catalogue import REAL_DATA_DIR, AuthoritativeCatalogue
from fireline.api.server import WEATHER_UPLOAD_MAX_BODY_BYTES, FirelineAppState, make_api_handler
from fireline.api.sessions import SessionStateError, SimulationSessionManager
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    ObservedWeatherRecord,
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherContinuationStatus,
    WeatherInputCategory,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    project_causal_weather_timeline,
    resolve_weather_for_step,
    validate_weather_variables,
    weather_timeline_from_dataset,
)
from fireline.optimization import (
    CoordinatorStepContext,
    ExtinctionCoordinatorConfig,
    IncidentTerminalStatus,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    classify_incident_terminal_status,
    coordinate_extinction_step,
    evaluate_replan_triggers,
    run_rolling_horizon,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest
from fireline.simulation.horizon import (
    OperationalHorizonConfig,
    extend_checkpoint_horizon,
    resume_weather_paused_checkpoint,
    run_operational_horizon,
)
from fireline.simulation.physics_params import FrontPersistencePolicy, PhysicsSpreadParameters
from fireline.simulation.spotting import SpottingParameters
from fireline.simulation.state import HARD_MAX_OPERATIONAL_HORIZON_STEPS


# ---------------------------------------------------------------------------
# Self-contained synthetic test helpers
# ---------------------------------------------------------------------------


def _prov(name: str = "phase8_val") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _wx_step(
    step: int,
    *,
    wind_speed_m_s: float = 5.5,
    wind_direction_from_deg: float = 240.0,
    temperature_c: float = 26.0,
    relative_humidity_pct: float = 35.0,
    precip: float = 0.0,
    provenance: str = "PHASE8_TEST_WX",
) -> WeatherStep:
    return WeatherStep(
        step=int(step),
        elapsed_minutes=int(step) * 10,
        temperature_c=float(temperature_c),
        relative_humidity_pct=float(relative_humidity_pct),
        wind_speed_m_s=float(wind_speed_m_s),
        wind_direction_from_deg=float(wind_direction_from_deg),
        wind_direction_to_deg=wind_from_deg_to_to_deg(float(wind_direction_from_deg) % 360.0),
        wind_grid_vector=wind_from_deg_to_grid_vector(float(wind_direction_from_deg) % 360.0),
        precipitation_mm_per_10min=float(precip),
        provenance=provenance,
    )


def _make_pkg(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.FIRE_ENGINE,
    speed: float = 4.5,
    cap: float = 120.0,
    rate: float = 3.0,
    eff: float = 1.0,
    cooldown: float = 10.0,
    water_cap: float | None = 1800.0,
    water_rem: float | None = 1800.0,
    lpu: float | None = 20.0,
    refill_ok: bool | None = True,
    max_intensity: float | None = None,
    include_apparatus: bool = True,
    allow_water: bool = False,
) -> OperationalResourcePackage:
    crew = CrewSpec(
        f"crew_{rid}",
        personnel=(PersonnelSpec(f"p_{rid}", headcount=4),),
        nominal_headcount=4,
    )
    app = (
        ApparatusSpec(
            f"app_{rid}",
            "TYPE_3_ENGINE",
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
            refill_compatible=refill_ok,
        )
        if include_apparatus
        else None
    )
    caps = CapabilityContract(
        suppression_capacity_units=cap,
        suppression_rate_units_per_min=rate,
        suppression_effectiveness=eff,
        water_tank_capacity_litres=water_cap if include_apparatus else None,
        remaining_water_litres=water_rem if include_apparatus else None,
        litres_per_suppression_unit=lpu if include_apparatus else None,
        refill_compatible=refill_ok if include_apparatus else False,
        travel_speed_m_s=speed,
        allow_water_traversal=allow_water,
        max_fireline_intensity_kw_per_m=max_intensity,
        crew_size=4,
        capability_provenance="PHASE8_SYNTHETIC_PROFILE",
    )
    return OperationalResourcePackage(
        resource_id=rid,
        category=category,
        row=row,
        col=col,
        crew=crew,
        apparatus=app,
        capabilities=caps,
        cooldown_minutes=cooldown,
    )


def _make_dataset(
    rows: int = 20,
    cols: int = 20,
    *,
    landcover: np.ndarray | None = None,
    fuel_kg_m2: float = 2.0,
    moisture_pct: float = 10.0,
    wind_speed_m_s: float = 6.0,
    wind_from_deg: float = 250.0,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    horizon_steps: int = 96,
    weather_steps_count: int | None = None,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows) * 100.0),
    )
    lc = (
        np.full((rows, cols), 10, dtype=np.int32)
        if landcover is None
        else np.asarray(landcover, dtype=np.int32)
    )
    bm = np.where((lc == WATER_LANDCOVER_CODE) | (lc == 50), 0, 1).astype(np.uint8)
    fl = np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    fm = np.full((rows, cols), float(moisture_pct), dtype=np.float32)
    el = np.full((rows, cols), 1100.0, dtype=np.float32)
    sl = np.zeros((rows, cols), dtype=np.float32)
    asp = np.zeros((rows, cols), dtype=np.float32)
    can = np.where(bm == 1, 0.65, 0.0).astype(np.float32)
    n_wx = horizon_steps if weather_steps_count is None else weather_steps_count
    wx_rows = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 26.0,
            "relative_humidity_pct": 35.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC_PHASE8_TEST",
        }
        for s in range(n_wx)
    ]
    return FirelineDataset(
        dataset_name="phase8_synth_ds",
        dataset_status="SYNTHETIC_VALIDATION_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", el, "m", _prov("elev")),
            "slope_deg": Layer2D("slope_deg", sl, "deg", _prov("slope")),
            "aspect_deg": Layer2D("aspect_deg", asp, "deg", _prov("aspect")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc"), is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov("bm"), is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "%", _prov("moist")),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", can, "fraction", _prov("can")),
        },
        weather=WeatherSeries(records=pd.DataFrame(wx_rows), step_minutes=10, provenance=_prov("wx")),
        units=units,
        logistics=logistics,
    )


def _extend_timeline_with_forecasts(
    base_tl: WeatherTimeline,
    *,
    from_step: int,
    to_step_exclusive: int,
    issue_step: int = 0,
    wind_speed_m_s: float = 6.2,
    wind_from_deg: float = 245.0,
    policy: WeatherContinuationPolicy = WeatherContinuationPolicy.CONTINUE_FORECAST,
) -> WeatherTimeline:
    fcs = tuple(
        ForecastWeatherRecord(
            weather_step=_wx_step(
                s,
                wind_speed_m_s=wind_speed_m_s,
                wind_direction_from_deg=wind_from_deg,
                provenance="FORECAST_PHASE8_EXT",
            ),
            forecast_id=f"fc_iss{issue_step}_s{s}",
            issue_step=issue_step,
            valid_step=s,
            lead_steps=s - issue_step,
            lead_minutes=(s - issue_step) * 10,
            source="PHASE8_FORECAST_FEED",
            uncertainty_wind_speed_std=0.8,
            uncertainty_wind_dir_std_deg=12.0,
            uncertainty_note="TEST_FORECAST_UNCERTAINTY",
        )
        for s in range(from_step, to_step_exclusive)
    )
    return replace(
        base_tl,
        forecasts=base_tl.forecasts + fcs,
        continuation_policy=policy,
    )


# ---------------------------------------------------------------------------
# Cases A - E: Completion <72, >72 valid weather, 72 exhaustion, missing vars
# ---------------------------------------------------------------------------


def test_cases_a_b_c_horizon_completion_extension_and_weather_exhaustion() -> None:
    # Case A: Extinction before Step 72 -> EXTINGUISHED_NO_ACTIVE_FIRE & verified
    ds_a = _make_dataset(
        14,
        14,
        wind_speed_m_s=2.0,
        fuel_kg_m2=1.4,
        units=(_make_pkg("U_FAST", 7, 6, speed=6.0, cap=120.0, rate=4.0),),
        horizon_steps=72,
    )
    out_a = run_operational_horizon(
        ds_a,
        ignitions=[IgnitionEvent("ig_a", 7, 7, 0, 1.0)],
        config=SimulationConfig(seed=7, horizon_steps=72, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        weather_timeline=weather_timeline_from_dataset(ds_a),
    )
    assert out_a.completed is True
    assert out_a.final_step < 72
    assert out_a.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
    assert out_a.terminal_status == IncidentTerminalStatus.EXTINGUISHED
    assert out_a.extinction_verified is True

    # Case B: Active >72 with valid future weather (observed 0..71 + forecast 72..95)
    dev_ds = load_dev_dataset()
    tl_obs = weather_timeline_from_dataset(
        dev_ds, policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
    )
    tl_96 = _extend_timeline_with_forecasts(tl_obs, from_step=72, to_step_exclusive=96, issue_step=0)
    out_b = run_operational_horizon(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=96,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=96,
            max_operational_horizon_steps=144,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        ),
        weather_timeline=tl_96,
        spread_model=PhysicsInformedSpreadModel(),
        enable_agents=True,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_b.final_step == 96
    assert out_b.completed is True
    assert out_b.completion_reason == CompletionReason.HORIZON_REACHED
    assert out_b.terminal_status == IncidentTerminalStatus.HORIZON_REACHED
    assert out_b.checkpoint.current_state.burning_count > 0

    # Case C: Active at step 72 without future weather -> clean WEATHER_INPUT_EXHAUSTED pause
    out_c = run_operational_horizon(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=96,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=96,
            max_operational_horizon_steps=144,
            continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
        ),
        weather_timeline=tl_obs,
        spread_model=PhysicsInformedSpreadModel(),
        enable_agents=True,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_c.final_step == 72
    assert out_c.completed is True
    assert out_c.resumable is True
    assert out_c.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert out_c.terminal_status == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
    assert out_c.extinction_verified is False
    assert out_c.missing_weather_report is not None
    assert out_c.missing_weather_report.step == 72
    assert out_c.pause_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED.value


def test_cases_d_and_e_missing_wind_and_required_humidity_stop() -> None:
    ds = _make_dataset(14, 14, horizon_steps=12)
    base_tl = weather_timeline_from_dataset(
        ds,
        policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
        require_wind=True,
        require_humidity=False,
    )

    # Case D: Missing/invalid wind (NaN, Inf, -999, negative) never replaced by 0 or prior wind
    for bad_spd in (float("nan"), float("inf"), -999.0, -2.5):
        obs_d = list(base_tl.observed)
        bad_ws = replace(obs_d[4].weather_step, wind_speed_m_s=bad_spd)
        obs_d[4] = replace(obs_d[4], weather_step=bad_ws, quality_flag="BAD_WIND")
        tl_d = replace(base_tl, observed=tuple(obs_d))

        assert "wind_speed_m_s" in validate_weather_variables(bad_ws, require_wind=True)
        out_d = run_operational_horizon(
            ds,
            ignitions=[IgnitionEvent("ig_d", 7, 7, 0)],
            config=SimulationConfig(seed=11, horizon_steps=12, enable_agents=True),
            weather_timeline=tl_d,
            spread_model=PhysicsInformedSpreadModel(),
        )
        assert out_d.final_step == 4
        assert out_d.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
        assert out_d.terminal_status == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
        assert out_d.missing_weather_report is not None
        assert "wind_speed_m_s" in out_d.missing_weather_report.missing_variables

    # Case E: Missing/out-of-range humidity stops ONLY when require_humidity=True
    for bad_rh in (-999.0, -5.0, 115.0, float("nan")):
        obs_e = list(base_tl.observed)
        bad_ws = replace(obs_e[3].weather_step, relative_humidity_pct=bad_rh)
        obs_e[3] = replace(obs_e[3], weather_step=bad_ws, quality_flag="BAD_RH")
        tl_e_req = replace(base_tl, observed=tuple(obs_e), require_humidity=True)

        assert "relative_humidity_pct" in validate_weather_variables(bad_ws, require_humidity=True)
        out_e = run_operational_horizon(
            ds,
            ignitions=[IgnitionEvent("ig_e", 7, 7, 0)],
            config=SimulationConfig(
                seed=12, horizon_steps=12, enable_agents=True, require_humidity_input=True
            ),
            horizon_config=OperationalHorizonConfig(
                initial_horizon_steps=12,
                continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
                require_humidity=True,
            ),
            weather_timeline=tl_e_req,
            spread_model=PhysicsInformedSpreadModel(),
        )
        assert out_e.final_step == 3
        assert out_e.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
        assert out_e.missing_weather_report is not None
        assert "relative_humidity_pct" in out_e.missing_weather_report.missing_variables

    # Tolerated if require_humidity=False (default optional) and wind is valid
    obs_opt = list(base_tl.observed)
    obs_opt[3] = replace(
        obs_opt[3], weather_step=replace(obs_opt[3].weather_step, relative_humidity_pct=-999.0)
    )
    out_opt = run_operational_horizon(
        ds,
        ignitions=[IgnitionEvent("ig_opt", 7, 7, 0)],
        config=SimulationConfig(seed=12, horizon_steps=6, enable_agents=True),
        weather_timeline=replace(base_tl, observed=tuple(obs_opt), require_humidity=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert out_opt.final_step == 6
    assert out_opt.completion_reason == CompletionReason.HORIZON_REACHED


# ---------------------------------------------------------------------------
# Cases F - I: Observed->Forecast handoff & causal issue_step enforcement
# ---------------------------------------------------------------------------


def test_cases_f_g_h_i_forecast_handoff_causality_and_coverage_end() -> None:
    ds = _make_dataset(18, 18, horizon_steps=60, weather_steps_count=24)
    obs_tl = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_FORECAST
    )
    # Forecasts issued at step 20 covering steps 24..40 (leaving 41..59 uncovered)
    tl_fc = _extend_timeline_with_forecasts(
        obs_tl,
        from_step=24,
        to_step_exclusive=41,
        issue_step=20,
        wind_speed_m_s=7.5,
        wind_from_deg=220.0,
    )
    # Add a future-issued forecast at issue_step=30 for step 32 (must be ignored at decision_step=24!)
    future_fc = ForecastWeatherRecord(
        weather_step=_wx_step(32, wind_speed_m_s=15.0, wind_direction_from_deg=90.0, provenance="FUTURE_ISSUE"),
        forecast_id="fc_future_iss30",
        issue_step=30,
        valid_step=32,
        source="FUTURE_FORECAST",
    )
    tl_mixed = replace(tl_fc, forecasts=tl_fc.forecasts + (future_fc,))

    # Case G: Future observation (> decision_step) and future-issued forecast (issue_step > decision_step) rejected
    res_obs_future = resolve_weather_for_step(tl_mixed, 23, decision_step=10, causal_only=True)
    assert not res_obs_future.is_available
    assert res_obs_future.missing_report is not None
    assert "OBSERVED_FUTURE_REJECTED_BY_CAUSALITY" in res_obs_future.missing_report.reason_code

    res_fc_future = resolve_weather_for_step(tl_mixed, 32, decision_step=24, causal_only=True)
    assert res_fc_future.is_available  # picks issue_step=20, NOT issue_step=30!
    assert res_fc_future.issue_step == 20
    assert res_fc_future.weather_step is not None
    assert res_fc_future.weather_step.wind_speed_m_s == pytest.approx(7.5)

    # Timeline with ONLY issue_step=30 forecast for step 35 is rejected at decision_step=24
    only_future_tl = WeatherTimeline(
        observed=obs_tl.observed,
        forecasts=(
            ForecastWeatherRecord(
                weather_step=_wx_step(35, wind_speed_m_s=14.0),
                forecast_id="fc_only_iss30",
                issue_step=30,
                valid_step=35,
            ),
        ),
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )
    rej = resolve_weather_for_step(only_future_tl, 35, decision_step=24, causal_only=True)
    assert not rej.is_available
    assert rej.missing_report is not None
    assert rej.missing_report.reason_code == "FORECAST_FUTURE_ISSUE_REJECTED_BY_CAUSALITY"

    # Case H: project_causal_weather_timeline keeps issue_step <= decision_step & drops > decision_step
    causal_tl_24 = project_causal_weather_timeline(tl_mixed, decision_step=24)
    assert all(r.valid_step <= 24 for r in causal_tl_24.observed)
    assert all(r.issue_step <= 24 for r in causal_tl_24.forecasts)
    acc_32 = resolve_weather_for_step(causal_tl_24, 32, decision_step=24, causal_only=True)
    assert acc_32.is_available
    assert acc_32.status == WeatherContinuationStatus.CONTINUE_FORECAST
    assert acc_32.issue_step == 20
    assert acc_32.uncertainty_wind_speed_std == pytest.approx(0.8)

    # Case F + Case I: Execution observes step 0..23 -> hands off to forecast at 24..40 -> pauses at 41!
    out_fi = run_operational_horizon(
        ds,
        ignitions=[IgnitionEvent("ig_fi", 9, 9, 0)],
        config=SimulationConfig(seed=13, horizon_steps=60, enable_agents=True),
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=60,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        ),
        weather_timeline=tl_fc,
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert out_fi.final_step == 41
    assert out_fi.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert out_fi.terminal_status == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
    cats_by_step = {int(r["step"]): r["category"] for r in out_fi.weather_resolution_summary}
    assert cats_by_step[23] == WeatherInputCategory.OBSERVED.value
    assert cats_by_step[24] == WeatherInputCategory.FORECAST.value
    assert cats_by_step[40] == WeatherInputCategory.FORECAST.value
    assert out_fi.missing_weather_report is not None
    assert out_fi.missing_weather_report.step == 41

    # Causal lookahead with FAIL_CLOSED on an observed-only timeline clamps lookahead cleanly
    ds_obs_rh = _make_dataset(
        16,
        16,
        wind_speed_m_s=7.0,
        units=(_make_pkg("U_FC_CLAMP", 1, 1, speed=2.0, rate=1.5),),
        horizon_steps=10,
    )
    tl_obs_only = weather_timeline_from_dataset(
        ds_obs_rh, policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
    )
    rh_clamp = run_operational_horizon(
        ds_obs_rh,
        ignitions=[IgnitionEvent("ig_clamp", 8, 8, 0)],
        config=SimulationConfig(seed=17, horizon_steps=8, enable_agents=True),
        weather_timeline=tl_obs_only,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=6,
            replan_interval_steps=2,
            error_policy=RollingHorizonErrorPolicy.FAIL_CLOSED,
        ),
    )
    assert rh_clamp.final_step == 8
    assert rh_clamp.rolling_horizon_result is not None
    assert rh_clamp.rolling_horizon_result.optimization_steps_executed >= 2
    assert not any(
        "UNKNOWN_COMPLETION_REASON" in w
        for sr in rh_clamp.rolling_horizon_result.step_records
        for w in sr.warnings
    )


# ---------------------------------------------------------------------------
# Cases J - L: Explicit Synthetic Continuation, Reproducibility & Real-Data Guard
# ---------------------------------------------------------------------------


def test_cases_j_k_l_synthetic_continuation_reproducibility_and_real_guard() -> None:
    dev_ds = load_dev_dataset()
    syn_cfg_1 = SyntheticWeatherConfig(
        seed=5150,
        start_step=72,
        initial_wind_speed_m_s=7.0,
        initial_wind_direction_from_deg=210.0,
        shift_schedule=((76, 11.0, 90.0),),
    )
    syn_cfg_2 = replace(syn_cfg_1, seed=9999)

    tl_syn_1 = weather_timeline_from_dataset(
        dev_ds,
        policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=syn_cfg_1,
    )
    tl_syn_2 = weather_timeline_from_dataset(
        dev_ds,
        policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=syn_cfg_2,
    )

    # Case J + Case K: Explicit synthetic past step 72, explicitly provenance-tagged & seeded reproducible
    r1a = run_operational_horizon(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=82,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=82,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            synthetic_config=syn_cfg_1,
        ),
        weather_timeline=tl_syn_1,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    r1b = run_operational_horizon(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=82,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=82,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            synthetic_config=syn_cfg_1,
        ),
        weather_timeline=tl_syn_1,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    r2 = run_operational_horizon(
        dev_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=82,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=82,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            synthetic_config=syn_cfg_2,
        ),
        weather_timeline=tl_syn_2,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert r1a.final_step == 82
    assert r1a.completion_reason == CompletionReason.HORIZON_REACHED
    syn_entries = [x for x in r1a.weather_resolution_summary if int(x["step"]) >= 72]
    assert len(syn_entries) == 10
    assert all(x["is_synthetic"] is True for x in syn_entries)
    assert all(x["category"] == WeatherInputCategory.SYNTHETIC_FUTURE.value for x in syn_entries)
    assert all("SYNTHETIC_UNVALIDATED_FUTURE_WEATHER" in x["uncertainty_note"] for x in syn_entries)
    assert np.array_equal(r1a.checkpoint.current_state.cell_state, r1b.checkpoint.current_state.cell_state)
    assert r1a.weather_resolution_summary == r1b.weather_resolution_summary
    # Different synthetic seed diverges on synthetic steps
    assert [x["provenance"] for x in r1a.weather_resolution_summary] == [
        x["provenance"] for x in r2.weather_resolution_summary
    ]
    w75_a = resolve_weather_for_step(tl_syn_1, 75)
    w75_b = resolve_weather_for_step(tl_syn_2, 75)
    assert w75_a.weather_step != w75_b.weather_step

    # Case L: Never auto-introduce synthetic weather on real_ooty_public_v1
    real_ds = load_real_dataset(REAL_DATA_DIR)
    tl_real_default = weather_timeline_from_dataset(
        real_ds,
        policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=SyntheticWeatherConfig(seed=42, start_step=0, allow_on_real_dataset=False),
    )
    assert tl_real_default.is_real_dataset is True
    res_real = resolve_weather_for_step(tl_real_default, 0)
    assert not res_real.is_available
    assert res_real.missing_report is not None
    assert res_real.missing_report.reason_code == "SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET"

    out_real = run_operational_horizon(
        real_ds,
        ignitions=[IgnitionEvent("ooty_ig", 42, 8, 0)],
        config=SimulationConfig(
            seed=42,
            horizon_steps=10,
            fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL,
            enable_agents=True,
        ),
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=10,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            synthetic_config=SyntheticWeatherConfig(seed=42, start_step=0, allow_on_real_dataset=False),
        ),
        weather_timeline=tl_real_default,
        spread_model=PhysicsInformedSpreadModel(
            input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
            estimated_profile=EstimatedFuelWeatherProfile(
                profile_name="test_ooty_est",
                landcover_fuel_load_kg_m2={10: 1.85, 20: 1.15, 30: 0.75, 40: 0.55},
                fuel_moisture_pct=11.0,
                wind_speed_m_s=6.5,
                wind_direction_from_deg=245.0,
            ),
        ),
    )
    assert out_real.final_step == 0
    assert out_real.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert out_real.missing_weather_report is not None
    assert out_real.missing_weather_report.reason_code == "SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET"


# ---------------------------------------------------------------------------
# Cases M - R: Checkpoint restore, Split Equivalence, Spotting & Logistics
# ---------------------------------------------------------------------------


def test_cases_m_n_o_checkpoint_restore_split_equivalence_and_spotting_continuity() -> None:
    # Case M + N + O: Extended horizon 0..84 continuous vs 0..72 pause/extend -> 72..84
    # with active fire, front persistence, spotting, and pending ignitions!
    ds = _make_dataset(
        20,
        20,
        wind_speed_m_s=5.5,
        fuel_kg_m2=1.9,
        moisture_pct=11.0,
        units=(_make_pkg("U1", 10, 4, speed=4.0, cap=90.0, rate=2.0),),
        horizon_steps=84,
        weather_steps_count=84,
    )
    tl_full = weather_timeline_from_dataset(ds, policy=WeatherContinuationPolicy.CONTINUE_OBSERVED)
    tl_part_72 = replace(tl_full, observed=tl_full.observed[:72], continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE)

    spot_params = SpottingParameters()
    phys_params = PhysicsSpreadParameters(
        front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
        enable_spotting=True,
        spotting_params=spot_params,
    )

    def _new_model() -> PhysicsInformedSpreadModel:
        return PhysicsInformedSpreadModel(params=phys_params)

    igns = [
        IgnitionEvent("ig0", 10, 8, 0),
        IgnitionEvent("ig68", 6, 14, 68),
        IgnitionEvent("ig74", 14, 14, 74),
    ]
    cfg84 = SimulationConfig(
        seed=31415,
        horizon_steps=84,
        enable_agents=True,
        early_stop=False,
        max_operational_horizon_steps=144,
    )

    # Continuous 0..84
    cont_out = run_operational_horizon(
        ds,
        ignitions=igns,
        config=cfg84,
        weather_timeline=tl_full,
        spread_model=_new_model(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )

    # Split: run 0..84 on 72-step weather -> pauses cleanly at 72 -> resume & finish 72..84
    paused_72 = run_operational_horizon(
        ds,
        ignitions=igns,
        config=cfg84,
        weather_timeline=tl_part_72,
        spread_model=_new_model(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )
    assert paused_72.final_step == 72
    assert paused_72.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED

    # Case M: Explicit checkpoint restoration & horizon extension invariants
    restored = resume_weather_paused_checkpoint(
        paused_72.checkpoint, ds, weather_timeline=tl_full, new_horizon_steps=108
    )
    assert restored.next_step_index == 72
    assert restored.original_horizon_steps == 108
    assert not restored.completed
    assert np.array_equal(restored.current_state.cell_state, paused_72.checkpoint.current_state.cell_state)
    assert np.allclose(restored.current_state.fuel_remaining, paused_72.checkpoint.current_state.fuel_remaining)
    assert compute_full_checkpoint_state_digest(restored) != ""

    resumed_out = run_operational_horizon(
        ds,
        checkpoint=paused_72.checkpoint,
        target_horizon_steps=84,
        weather_timeline=tl_full,
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )
    assert resumed_out.final_step == 84
    assert np.array_equal(
        cont_out.checkpoint.current_state.cell_state,
        resumed_out.checkpoint.current_state.cell_state,
    )
    assert np.allclose(
        cont_out.checkpoint.current_state.fuel_remaining,
        resumed_out.checkpoint.current_state.fuel_remaining,
    )
    assert np.allclose(
        cont_out.checkpoint.current_state.suppression_effort,
        resumed_out.checkpoint.current_state.suppression_effort,
    )
    assert cont_out.simulation_result is not None and resumed_out.simulation_result is not None
    assert cont_out.simulation_result.metrics == resumed_out.simulation_result.metrics
    assert cont_out.simulation_result.final_agent_states == resumed_out.simulation_result.final_agent_states
    assert [
        e.to_dict()
        for e in cont_out.checkpoint.simulation_events
        if e.event_type.value != "SIMULATION_TERMINATED"
    ] == [
        e.to_dict()
        for e in resumed_out.checkpoint.simulation_events
        if e.event_type.value != "SIMULATION_TERMINATED"
    ]

    # Case N (stochastic CRN): step_indexed_crn=True exact split equivalence across horizon extension 12 -> 24
    cp_crn_0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("crn0", 12, 12, 0)],
        config=SimulationConfig(seed=777, horizon_steps=24, enable_agents=True),
        spread_model=StochasticNeighborBaselineSpread(0.22),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        step_indexed_crn=True,
        retain_history=True,
    )
    crn_cont = run_operational_horizon(ds, checkpoint=cp_crn_0, target_horizon_steps=24, weather_timeline=tl_full, dispatch_policy=HoldIdleDispatchPolicy())
    cp_crn_12 = extend_checkpoint_horizon(
        run_operational_horizon(
            ds,
            checkpoint=replace(cp_crn_0, original_horizon_steps=12, config=replace(cp_crn_0.config, horizon_steps=12), current_state=replace(cp_crn_0.current_state, config=replace(cp_crn_0.config, horizon_steps=12)), checkpoint_digest=""),
            target_horizon_steps=12,
            weather_timeline=tl_full,
            dispatch_policy=HoldIdleDispatchPolicy(),
        ).checkpoint,
        new_horizon_steps=24,
    )
    crn_split = run_operational_horizon(ds, checkpoint=cp_crn_12, target_horizon_steps=24, weather_timeline=tl_full, dispatch_policy=HoldIdleDispatchPolicy())
    assert np.array_equal(crn_cont.checkpoint.current_state.cell_state, crn_split.checkpoint.current_state.cell_state)


def test_cases_p_q_r_mobilisation_refill_and_recovery_continuity_after_resume() -> None:
    lc = np.full((14, 14), 10, dtype=np.int32)
    lc[2, 10] = WATER_LANDCOVER_CODE
    dep_u = _make_pkg("U_DEP", 1, 1, speed=1.5, cap=90.0, rate=2.5)
    depot = ResourceDepot(
        depot_id="DEP1",
        name="Main Depot",
        row=1,
        col=1,
        inventory=ResourceCatalogue("dep_cat", (dep_u,)),
        operational_status=StagingStatus.OPERATIONAL,
        category_mobilisation_delays_min={"FIRE_ENGINE": 15.0},
    )
    w_src = WaterSource(
        source_id="WS1",
        name="Pond",
        source_type="HYDRANT",
        available_water_litres=2500.0,
        operational_status=StagingStatus.OPERATIONAL,
    )
    wap = WaterAccessPoint(
        access_id="WAP1",
        source_id="WS1",
        row=3,
        col=10,
        extraction_rate_litres_per_min=20.0,
    )
    u_ref = _make_pkg("U_REF", 4, 10, water_cap=1000.0, water_rem=100.0, lpu=20.0, refill_ok=True)
    u_rec = _make_pkg("U_REC", 9, 4)
    net = LogisticsNetworkConfig(
        depots=(depot,),
        water_sources=(w_src,),
        water_access_points=(wap,),
        recovery_policies={
            "U_REC": RecoveryPolicyConfig(
                recovery_kind=RecoveryKind.EQUIPMENT_MAINTENANCE,
                recovery_duration_minutes=35.0,
                require_maintenance_clearance=True,
                require_fatigue_clearance=False,
            )
        },
    )
    ds = _make_dataset(
        14,
        14,
        landcover=lc,
        wind_speed_m_s=4.0,
        units=(u_ref, u_rec),
        logistics=net,
        horizon_steps=14,
    )
    tl_full = weather_timeline_from_dataset(ds, policy=WeatherContinuationPolicy.CONTINUE_OBSERVED)
    tl_pause_at_2 = replace(
        tl_full,
        observed=tl_full.observed[:2],
        continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
    )

    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("log_ig", 7, 7, 0)],
        config=SimulationConfig(seed=42, horizon_steps=14, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    ctrl_mut = cp0.controller_snapshot.clone(retain_history=True, freeze_buffers=False)  # type: ignore[union-attr]
    lm = ctrl_mut.logistics_manager
    assert lm is not None
    assert lm.request_mobilisation("U_DEP", (7, 5), sim_state=cp0.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl_mut.states)[0]
    assert lm.request_water_refill("U_REF", sim_state=cp0.current_state, incident_states=ctrl_mut.states, step=0, elapsed_minutes=0.0)[0]
    assert lm.start_recovery("U_REC", incident_states=ctrl_mut.states, step=0, elapsed_minutes=0.0)[0]
    lm.set_recovery_clearances("U_REC", maintenance_cleared=True)
    cp_seeded = replace(cp0, controller_snapshot=ctrl_mut.clone(retain_history=True, freeze_buffers=True), checkpoint_digest="")

    full_out = run_operational_horizon(ds, checkpoint=cp_seeded, target_horizon_steps=14, weather_timeline=tl_full, dispatch_policy=HoldIdleDispatchPolicy())
    paused = run_operational_horizon(ds, checkpoint=cp_seeded, target_horizon_steps=14, weather_timeline=tl_pause_at_2, dispatch_policy=HoldIdleDispatchPolicy())
    assert paused.final_step == 2
    assert paused.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    p_lm = paused.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    assert p_lm is not None
    # P: Mobilising/Travelling preserved; Q: Refilling preserved; R: Recovering preserved
    assert p_lm.records["U_DEP"].lifecycle_state in (ResourceLifecycleState.MOBILISING, ResourceLifecycleState.TRAVELLING)
    assert p_lm.records["U_REF"].lifecycle_state == ResourceLifecycleState.REFILLING
    assert p_lm.records["U_REC"].lifecycle_state == ResourceLifecycleState.RECOVERING

    resumed = run_operational_horizon(ds, checkpoint=paused.checkpoint, target_horizon_steps=14, weather_timeline=tl_full, dispatch_policy=HoldIdleDispatchPolicy())
    assert resumed.final_step == 14
    f_lm = full_out.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    r_lm = resumed.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    assert f_lm is not None and r_lm is not None
    assert f_lm.digest() == r_lm.digest()
    assert f_lm.water_sources["WS1"].available_water_litres == pytest.approx(r_lm.water_sources["WS1"].available_water_litres)
    assert full_out.simulation_result is not None and resumed.simulation_result is not None
    assert full_out.simulation_result.final_agent_states == resumed.simulation_result.final_agent_states


# ---------------------------------------------------------------------------
# Cases S - X: Terminal Classification, Wakeup Suppression & Bounded Horizon
# ---------------------------------------------------------------------------


def test_cases_s_t_u_v_w_x_terminal_states_suppression_and_bounded_horizon() -> None:
    # Case S & T: Residual/contained fire stays CONTAINED (extinction_verified=False), NOT EXTINGUISHED
    lc_ring = np.full((9, 9), 10, dtype=np.int32)
    lc_ring[2:7, 2:7] = WATER_LANDCOVER_CODE
    lc_ring[4, 4] = 10  # 1 burnable cell completely enclosed by permanent water
    ds_s = _make_dataset(9, 9, landcover=lc_ring, units=(_make_pkg("U_S", 1, 1),), horizon_steps=10)
    cp_s = capture_simulation_checkpoint(
        ds_s,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("s_ig", 4, 4, 0)],
        config=SimulationConfig(seed=1, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    st_s, _, _ = classify_incident_terminal_status(cp_s, ds_s)
    assert st_s == IncidentTerminalStatus.CONTAINED
    out_s = run_operational_horizon(
        ds_s, checkpoint=cp_s, target_horizon_steps=2, weather_timeline=weather_timeline_from_dataset(ds_s), dispatch_policy=HoldIdleDispatchPolicy()
    )
    assert out_s.terminal_status == IncidentTerminalStatus.CONTAINED
    assert out_s.extinction_verified is False

    # Case W: WEATHER_INPUT_EXHAUSTED must NOT be masked by CONTAINED or HORIZON_REACHED!
    cp_s_wx = replace(
        cp_s,
        completed=True,
        completion_reason=CompletionReason.WEATHER_INPUT_EXHAUSTED,
        checkpoint_digest="",
    )
    st_w, _, _ = classify_incident_terminal_status(cp_s_wx, ds_s)
    assert st_w == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED

    # Case T: Pending future ignition prevents false EXTINGUISHED even if burning==0
    ds_t = _make_dataset(10, 10, units=(_make_pkg("U_T", 1, 1),), horizon_steps=10)
    cp_t_pend = capture_simulation_checkpoint(
        ds_t,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("t_fut", 5, 5, 4)],
        config=SimulationConfig(seed=2, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    st_t_pend, _, _ = classify_incident_terminal_status(cp_t_pend, ds_t)
    assert st_t_pend != IncidentTerminalStatus.EXTINGUISHED
    # Zero burning, zero fronts, zero pending ignitions -> verified EXTINGUISHED
    cp_t_done = replace(cp_t_pend, pending_ignitions_by_step=(), checkpoint_digest="")
    st_t_done, _, feas_t = classify_incident_terminal_status(cp_t_done, ds_t)
    assert st_t_done == IncidentTerminalStatus.EXTINGUISHED
    assert feas_t is True

    # Case V: UNREACHABLE behind water barrier
    lc_v = np.full((12, 12), 10, dtype=np.int32)
    lc_v[:, 5] = WATER_LANDCOVER_CODE
    ds_v = _make_dataset(12, 12, landcover=lc_v, units=(_make_pkg("U_V", 6, 2),), horizon_steps=10)
    cp_v = capture_simulation_checkpoint(
        ds_v,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("v_ig", 6, 9, 0)],
        config=SimulationConfig(seed=3, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    causal_v = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_v, ds_v))
    dec_v, _ = coordinate_extinction_step(causal_v, ds_v)
    assert dec_v.terminal_status == IncidentTerminalStatus.UNREACHABLE

    # Case U: RESOURCE_LIMITED termination + RESOURCE_LIMITED_HOLD_UNTIL_WAKEUP suppression + WEATHER_TIMELINE_UPDATED wakeup
    ds_u = _make_dataset(
        12,
        12,
        units=(_make_pkg("U_TINY", 6, 4, cap=1.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),),
        horizon_steps=10,
    )
    cp_u = capture_simulation_checkpoint(
        ds_u,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("u_ig", 6, 6, 0)],
        config=SimulationConfig(seed=4, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    tl_u1 = weather_timeline_from_dataset(ds_u)
    causal_u0 = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_u, ds_u))
    dec_u0, ctx_u0 = coordinate_extinction_step(causal_u0, ds_u, weather_timeline=tl_u1)
    assert dec_u0.terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED

    cp_u1 = advance_checkpoint_one_step(cp_u, ds_u, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl_u1)
    causal_u1 = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_u1, ds_u))
    trig_suppressed = evaluate_replan_triggers(
        causal_u1, ds_u, prev_context=ctx_u0, config=ExtinctionCoordinatorConfig(replan_interval_steps=1), weather_timeline=tl_u1
    )
    assert trig_suppressed.should_replan is False
    assert "RESOURCE_LIMITED_HOLD_UNTIL_WAKEUP" in trig_suppressed.trigger_codes

    # Updating weather timeline wakes up coordinator cleanly
    tl_u2 = _extend_timeline_with_forecasts(tl_u1, from_step=10, to_step_exclusive=14, issue_step=0)
    trig_woke = evaluate_replan_triggers(
        causal_u1, ds_u, prev_context=ctx_u0, config=ExtinctionCoordinatorConfig(replan_interval_steps=1), weather_timeline=tl_u2
    )
    assert trig_woke.should_replan is True
    assert "WEATHER_TIMELINE_UPDATED" in trig_woke.trigger_codes

    # Case X: Bounded max_operational_horizon_steps & HARD_MAX_OPERATIONAL_HORIZON_STEPS=1440
    assert HARD_MAX_OPERATIONAL_HORIZON_STEPS == 1440
    with pytest.raises((ValueError, TypeError)):
        OperationalHorizonConfig(initial_horizon_steps=10, max_operational_horizon_steps=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OperationalHorizonConfig(initial_horizon_steps=0, max_operational_horizon_steps=72)
    with pytest.raises(ValueError):
        OperationalHorizonConfig(initial_horizon_steps=72, max_operational_horizon_steps=HARD_MAX_OPERATIONAL_HORIZON_STEPS + 1)
    with pytest.raises(ValueError):
        extend_checkpoint_horizon(cp_u, new_horizon_steps=300, max_operational_horizon_steps=288)


# ---------------------------------------------------------------------------
# Case Y: Session State, Shared Dataset Immutability, HTTP API & BLACKOUT Causal Check
# ---------------------------------------------------------------------------


def test_case_y_session_http_api_weather_extend_and_blackout_causality() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    dev_before_len = len(cat.get_dataset("synthetic_dev_v0_1").weather.records)  # type: ignore[union-attr]

    mgr = SimulationSessionManager(cat)
    app = FirelineAppState(catalogue=cat, sessions=mgr)
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any], str]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        raw = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8")
        conn.close()
        return resp.status, json.loads(text), text

    try:
        # 1. Create WOODLAND_BASELINE session requesting H=84 > 72 observed steps with PAUSE policy
        st, created, raw_c = _req(
            "POST",
            "/api/simulations",
            {
                "scenario_id": "WOODLAND_BASELINE",
                "seed": 20261219,
                "horizon_steps": 84,
                "max_operational_horizon_steps": 288,
                "weather_continuation_policy": "PAUSE_WEATHER_UNAVAILABLE",
                "policy_mode": "adaptive_multi_agent",
            },
        )
        assert st == 201
        sid = created["session_id"]
        assert created["max_operational_horizon_steps"] == 288
        assert "NaN" not in raw_c and "Infinity" not in raw_c
        assert "E:\\" not in raw_c and "C:\\" not in raw_c

        # 2. Execute -> pauses cleanly at step 72 with PAUSED_WEATHER_UNAVAILABLE
        st_e, exec_out, raw_e = _req("POST", f"/api/simulations/{sid}/execute", {"include_comparison": False})
        assert st_e == 200
        assert exec_out["status"] == "PAUSED_WEATHER_UNAVAILABLE"
        assert exec_out["current_step"] == 72
        assert exec_out["terminal_status"] == "WEATHER_INPUT_EXHAUSTED"
        assert exec_out["weather_missing_report"]["step"] == 72
        assert "NaN" not in raw_e and "Infinity" not in raw_e

        # 3. Advancing while PAUSED_WEATHER_UNAVAILABLE returns 409
        st_409, err_409, _ = _req("POST", f"/api/simulations/{sid}/advance", {"steps": 1})
        assert st_409 == 409
        assert err_409["error_code"] == "INVALID_STATE_TRANSITION"

        # 4. Upload forecast records for steps 72..95 (> 16 KB check using WEATHER_UPLOAD_MAX_BODY_BYTES)
        assert WEATHER_UPLOAD_MAX_BODY_BYTES == 262_144
        fc_records = [
            {
                "category": "FORECAST",
                "step": s,
                "issue_step": 72,
                "wind_speed_m_s": 6.0,
                "wind_direction_from_deg": 240.0,
                "temperature_c": 26.0,
                "relative_humidity_pct": 35.0,
                "precipitation_mm_per_10min": 0.0,
                "source": "http_test_forecast",
                "uncertainty_note": "TEST_HTTP_FORECAST_72_95",
            }
            for s in range(72, 96)
        ]
        st_w, wx_out, _ = _req(
            "POST",
            f"/api/simulations/{sid}/weather",
            {"records": fc_records, "continuation_policy": "CONTINUE_FORECAST"},
        )
        assert st_w == 200
        assert wx_out["status"] == "READY"
        assert wx_out["weather_missing_report"] is None

        # 5. Extend operational horizon to 96 and execute to completion
        st_ext, ext_out, _ = _req("POST", f"/api/simulations/{sid}/extend", {"target_horizon_steps": 96})
        assert st_ext == 200
        assert ext_out["operational_horizon_steps"] == 96

        st_fin, fin_out, raw_fin = _req("POST", f"/api/simulations/{sid}/execute", {"include_comparison": False})
        assert st_fin == 200
        assert fin_out["current_step"] == 96
        assert fin_out["status"] == "COMPLETED"
        assert fin_out["completion_reason"] == "HORIZON_REACHED"
        assert "NaN" not in raw_fin and "Infinity" not in raw_fin
        assert "E:\\" not in raw_fin and "C:\\" not in raw_fin

        # Shared dataset weather was NEVER mutated by per-session upload
        assert len(cat.get_dataset("synthetic_dev_v0_1").weather.records) == dev_before_len  # type: ignore[union-attr]

        # 6. Real Ooty session rejects CONTINUE_SYNTHETIC without explicit allow_on_real_dataset
        st_ro, ro_c, _ = _req(
            "POST",
            "/api/simulations",
            {"scenario_id": "TERRAIN_BOUNDARIES", "horizon_steps": 20},
        )
        assert st_ro == 201
        st_bad_syn, _, _ = _req(
            "POST",
            f"/api/simulations/{ro_c['session_id']}/weather",
            {
                "continuation_policy": "CONTINUE_SYNTHETIC",
                "timeline": {"synthetic_config": {"seed": 1, "allow_on_real_dataset": False}},
            },
        )
        assert st_bad_syn == 400

        # 7. BLACKOUT causal guarantee check (when host dataset present)
        if resolve_blackout_data_dir() is not None:
            st_bo, bo, raw_bo = _req(
                "POST",
                "/api/blackout/replay",
                {"scenario_id": "CAL01", "checkpoint_step": 30},
            )
            assert st_bo == 200
            assert bo["max_packet_available_step"] <= 30
            assert bo["evaluation_truth_exposed"] is False
            assert bo["has_evaluation_labels"] is False
            assert not find_forbidden_keys_recursive(bo, FORBIDDEN_FIXTURE_KEYS)
            assert bo["advisory"]["advisory_only"] is True
            assert bo["advisory"]["mutates_simulation_state"] is False
            assert "NaN" not in raw_bo and "Infinity" not in raw_bo
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

"""Unit tests for `fireline.simulation.horizon` (operational horizon & continuation)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fireline import (
    ApparatusSpec,
    CapabilityContract,
    CellState,
    CheckpointBoundary,
    CompletionReason,
    CrewSpec,
    FirelineDataset,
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
    ProvenanceKind,
    RecoveryKind,
    RecoveryPolicyConfig,
    ResourceCatalogue,
    ResourceCategory,
    ResourceDepot,
    ResourceLifecycleState,
    SimulationConfig,
    StagingStatus,
    StochasticNeighborBaselineSpread,
    WaterAccessPoint,
    WaterSource,
    capture_simulation_checkpoint,
    load_dev_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    run_simulation,
)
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
    WeatherTimeline,
)
from fireline.data.weather_continuity import weather_timeline_from_dataset
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.rolling_horizon import RollingHorizonConfig
from fireline.simulation.horizon import (
    HorizonExtensionRecord,
    OperationalHorizonConfig,
    OperationalHorizonResult,
    extend_checkpoint_horizon,
    resume_weather_paused_checkpoint,
    run_operational_horizon,
)
from fireline.simulation.physics_params import (
    FrontPersistencePolicy,
    PhysicsSpreadParameters,
)
from fireline.simulation.state import HARD_MAX_OPERATIONAL_HORIZON_STEPS


def _make_weather_step(
    step: int,
    *,
    wind_speed_m_s: float = 5.5,
    wind_direction_from_deg: float = 240.0,
    temperature_c: float = 25.0,
    relative_humidity_pct: float = 40.0,
    provenance: str = "FORECAST_TEST",
) -> WeatherStep:
    return WeatherStep(
        step=step,
        elapsed_minutes=step * 10,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_m_s=wind_speed_m_s,
        wind_direction_from_deg=wind_direction_from_deg,
        wind_direction_to_deg=wind_from_deg_to_to_deg(wind_direction_from_deg),
        wind_grid_vector=wind_from_deg_to_grid_vector(wind_direction_from_deg),
        precipitation_mm_per_10min=0.0,
        provenance=provenance,
    )


def _extend_timeline_with_forecasts(
    dataset: FirelineDataset,
    *,
    from_step: int,
    to_step_exclusive: int,
    issue_step: int = 0,
    wind_speed_m_s: float = 6.0,
    wind_direction_from_deg: float = 250.0,
    policy: WeatherContinuationPolicy = WeatherContinuationPolicy.CONTINUE_FORECAST,
    require_humidity: bool = False,
) -> WeatherTimeline:
    base_tl = weather_timeline_from_dataset(
        dataset,
        policy=policy,
        require_wind=True,
        require_humidity=require_humidity,
    )
    fcs = tuple(
        ForecastWeatherRecord(
            weather_step=_make_weather_step(
                s,
                wind_speed_m_s=wind_speed_m_s,
                wind_direction_from_deg=wind_direction_from_deg,
                provenance="FORECAST_TEST",
            ),
            forecast_id="fc_test",
            issue_step=issue_step,
            valid_step=s,
            source="test_nwp",
        )
        for s in range(from_step, to_step_exclusive)
    )
    return base_tl.with_forecasts(fcs)


def _make_engine_pkg(
    rid: str,
    row: int,
    col: int,
    *,
    speed: float = 4.0,
    cap: float = 90.0,
    rate: float = 2.0,
    water_cap: float = 1800.0,
    water_rem: float = 1800.0,
    lpu: float = 20.0,
) -> OperationalResourcePackage:
    return OperationalResourcePackage(
        resource_id=rid,
        category=ResourceCategory.FIRE_ENGINE,
        row=row,
        col=col,
        crew=CrewSpec(
            f"crew_{rid}",
            personnel=(PersonnelSpec(f"p_{rid}", headcount=4),),
            nominal_headcount=4,
        ),
        apparatus=ApparatusSpec(
            f"app_{rid}",
            "TYPE_3_ENGINE",
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
            refill_compatible=True,
            suppression_equipment=("PUMP", "HOSE_LINE"),
        ),
        capabilities=CapabilityContract(
            suppression_capacity_units=cap,
            suppression_rate_units_per_min=rate,
            suppression_effectiveness=1.0,
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
            litres_per_suppression_unit=lpu,
            refill_compatible=True,
            travel_speed_m_s=speed,
            allow_water_traversal=False,
            max_traversable_slope_deg=45.0,
            crew_size=4,
            capability_provenance="TEST_PROFILE",
        ),
    )


def _make_logistics_dataset(
    *,
    rows: int = 16,
    cols: int = 16,
    horizon_steps: int = 20,
) -> FirelineDataset:
    grid = GridSpec(rows=rows, cols=cols, horizon_steps=horizon_steps)
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="horizon_test", units="u")
    lc = np.full((rows, cols), 10, dtype=np.int16)
    bm = np.ones((rows, cols), dtype=np.uint8)
    layers = {
        "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 100.0, dtype=np.float32), "m", prov),
        "slope_deg": Layer2D("slope_deg", np.zeros((rows, cols), dtype=np.float32), "deg", prov),
        "aspect_deg": Layer2D("aspect_deg", np.zeros((rows, cols), dtype=np.float32), "deg", prov),
        "landcover_code": Layer2D("landcover_code", lc, "code", prov, is_categorical=True),
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 1.6, dtype=np.float32), "kg/m2", prov),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 12.0, dtype=np.float32), "%", prov),
        "canopy_cover_fraction": Layer2D("canopy_cover_fraction", np.full((rows, cols), 0.5, dtype=np.float32), "0-1", prov),
        "burnable_mask": Layer2D("burnable_mask", bm, "bool", prov, is_categorical=True),
    }
    base_ds = load_dev_dataset()
    assert base_ds.weather is not None
    w_df = base_ds.weather.records.iloc[:horizon_steps].copy()
    from fireline import WeatherSeries

    weather = WeatherSeries(records=w_df, step_minutes=10, provenance=prov)

    inc_unit = _make_engine_pkg("U_INC", 2, 2, water_cap=1800.0, water_rem=100.0, cap=90.0, lpu=20.0)
    rec_unit = _make_engine_pkg("U_REC", 3, 4, water_cap=1800.0, water_rem=1800.0, cap=90.0, lpu=20.0)
    depot_unit = _make_engine_pkg("U_DEP", 14, 14, speed=1.0, water_cap=1800.0, water_rem=1800.0)
    logistics = LogisticsNetworkConfig(
        depots=(
            ResourceDepot(
                depot_id="D_SOUTH",
                name="South Depot",
                row=14,
                col=14,
                inventory=ResourceCatalogue(catalogue_id="depot_south", packages=(depot_unit,)),
                operational_status=StagingStatus.OPERATIONAL,
                category_mobilisation_delays_min={"FIRE_ENGINE": 10.0},
            ),
        ),
        water_sources=(
            WaterSource(
                source_id="WS_MAIN",
                name="Main Tank",
                source_type="HYDRANT",
                available_water_litres=10_000.0,
                operational_status=StagingStatus.OPERATIONAL,
            ),
        ),
        water_access_points=(
            WaterAccessPoint(
                access_id="AP_1",
                source_id="WS_MAIN",
                row=2,
                col=3,
                extraction_rate_litres_per_min=50.0,
            ),
        ),
        recovery_policies={
            "U_REC": RecoveryPolicyConfig(
                recovery_kind=RecoveryKind.EQUIPMENT_MAINTENANCE,
                recovery_duration_minutes=25.0,
                require_maintenance_clearance=True,
                require_fatigue_clearance=False,
            )
        },
    )
    return FirelineDataset(
        dataset_name="synthetic_horizon_logistics_test",
        dataset_status="SYNTHETIC_TEST",
        grid=grid,
        layers=layers,
        weather=weather,
        units=(inc_unit, rec_unit),
        logistics=logistics,
    )


# ---------------------------------------------------------------------------
# 1. OperationalHorizonConfig & Validation
# ---------------------------------------------------------------------------


def test_operational_horizon_config_bounds() -> None:
    cfg = OperationalHorizonConfig(initial_horizon_steps=72, max_operational_horizon_steps=288)
    assert cfg.to_dict()["max_operational_horizon_steps"] == 288

    with pytest.raises(ValueError):
        OperationalHorizonConfig(initial_horizon_steps=0)
    with pytest.raises(ValueError):
        OperationalHorizonConfig(initial_horizon_steps=100, max_operational_horizon_steps=80)
    with pytest.raises(ValueError):
        OperationalHorizonConfig(max_operational_horizon_steps=HARD_MAX_OPERATIONAL_HORIZON_STEPS + 1)
    with pytest.raises(TypeError):
        OperationalHorizonConfig(max_operational_horizon_steps=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. extend_checkpoint_horizon Guards & §7 Preservation
# ---------------------------------------------------------------------------


def test_extend_checkpoint_horizon_guards_and_extinguished_rejection() -> None:
    ds = load_dev_dataset()
    cp_h8 = capture_simulation_checkpoint(
        ds,
        at_step=8,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=8, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    assert cp_h8.completed
    assert cp_h8.completion_reason == CompletionReason.HORIZON_REACHED

    ext = extend_checkpoint_horizon(cp_h8, new_horizon_steps=16)
    assert not ext.completed
    assert ext.original_horizon_steps == 16
    assert ext.config.horizon_steps == 16
    assert ext.current_state.config is not None
    assert ext.current_state.config.horizon_steps == 16
    assert ext.next_step_index == 8
    assert ext.checkpoint_digest != ""

    with pytest.raises(ValueError, match="additional_steps|new_horizon_steps"):
        extend_checkpoint_horizon(cp_h8)
    with pytest.raises(ValueError, match="exceeds bounded"):
        extend_checkpoint_horizon(cp_h8, new_horizon_steps=500)
    with pytest.raises(ValueError, match="cannot be less"):
        extend_checkpoint_horizon(cp_h8, new_horizon_steps=6)

    # STAGE1_PRE_DISPATCH and CAUSAL_ONLY cannot be extended directly
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=12, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        retain_history=True,
    )
    s1 = prepare_stage1_checkpoint(cp0, ds)
    with pytest.raises(ValueError, match="POST_STEP"):
        extend_checkpoint_horizon(s1, new_horizon_steps=20)
    causal_cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=12, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=True,
        retain_history=True,
    )
    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        extend_checkpoint_horizon(causal_cp0, new_horizon_steps=20)

    # Extinguished checkpoint with no future ignitions refuses empty extension
    cp_ext = capture_simulation_checkpoint(
        ds,
        at_step=4,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[],
        config=SimulationConfig(horizon_steps=12, early_stop=True, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        retain_history=True,
    )
    assert cp_ext.completed
    assert cp_ext.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
    with pytest.raises(ValueError, match="EXTINGUISHED_NO_ACTIVE_FIRE"):
        extend_checkpoint_horizon(cp_ext, additional_steps=10)


# ---------------------------------------------------------------------------
# 3. Continuous vs Split-Run Equivalence Across Extended Horizon
# ---------------------------------------------------------------------------


def test_split_vs_continuous_equivalence_physics_and_crn() -> None:
    ds = load_dev_dataset()

    # Deterministic PhysicsInformedSpreadModel (with spotting + persisting fronts + agents)
    # 72 observed + 24 forecasts = 96 steps; include an ignition at step 66 so fire &
    # active agent dispatch/suppression + spotting run across the step-72 boundary.
    tl = _extend_timeline_with_forecasts(ds, from_step=72, to_step_exclusive=96)
    params = PhysicsSpreadParameters(
        enable_spotting=True,
        front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
    )
    igns = [
        IgnitionEvent("ig_0", row=32, col=32, step=0, intensity=1.0),
        IgnitionEvent("ig_68", row=28, col=28, step=68, intensity=1.0),
        IgnitionEvent("ig_74", row=35, col=35, step=74, intensity=1.0),
    ]

    cont = run_operational_horizon(
        ds,
        ignitions=igns,
        config=SimulationConfig(
            horizon_steps=96,
            max_operational_horizon_steps=144,
            enable_agents=True,
            early_stop=False,
            seed=20261219,
        ),
        weather_timeline=tl,
        spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=0.80, params=params),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )
    assert cont.final_step == 96
    assert cont.completion_reason == CompletionReason.HORIZON_REACHED

    # Split: run 0..72 with horizon=72, then extend_checkpoint_horizon -> 96 with step-74 ignition
    seg1 = run_operational_horizon(
        ds,
        ignitions=[igns[0], igns[1]],
        config=SimulationConfig(
            horizon_steps=72,
            max_operational_horizon_steps=144,
            enable_agents=True,
            early_stop=False,
            seed=20261219,
        ),
        weather_timeline=tl,
        spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=0.80, params=params),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )
    assert seg1.final_step == 72
    assert seg1.completion_reason == CompletionReason.HORIZON_REACHED

    ext_ckpt = extend_checkpoint_horizon(
        seg1.checkpoint,
        new_horizon_steps=96,
        additional_ignitions=[igns[2]],
    )
    seg2 = run_operational_horizon(
        ds,
        checkpoint=ext_ckpt,
        target_horizon_steps=96,
        weather_timeline=tl,
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )
    assert seg2.final_step == 96

    assert np.array_equal(
        cont.checkpoint.current_state.cell_state,
        seg2.checkpoint.current_state.cell_state,
    )
    assert np.allclose(
        cont.checkpoint.current_state.fuel_remaining,
        seg2.checkpoint.current_state.fuel_remaining,
    )
    assert np.allclose(
        cont.checkpoint.current_state.suppression_effort,
        seg2.checkpoint.current_state.suppression_effort,
    )
    assert cont.checkpoint.spread_model_snapshot.get_spotting_summary() == (
        seg2.checkpoint.spread_model_snapshot.get_spotting_summary()
    )
    assert cont.simulation_result is not None and seg2.simulation_result is not None
    assert cont.simulation_result.final_agent_states == seg2.simulation_result.final_agent_states

    # Stochastic CRN split equivalence across step 12 -> 24
    cont_crn = run_operational_horizon(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=24, enable_agents=True, seed=77),
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=True,
        weather_timeline=tl,
    )
    split_1 = run_operational_horizon(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=12, enable_agents=True, seed=77),
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=True,
        weather_timeline=tl,
    )
    split_2 = run_operational_horizon(
        ds,
        checkpoint=split_1.checkpoint,
        target_horizon_steps=24,
        weather_timeline=tl,
    )
    assert np.array_equal(
        cont_crn.checkpoint.current_state.cell_state,
        split_2.checkpoint.current_state.cell_state,
    )
    assert np.allclose(
        cont_crn.checkpoint.current_state.fuel_remaining,
        split_2.checkpoint.current_state.fuel_remaining,
    )


# ---------------------------------------------------------------------------
# 4. Weather Exhaustion Pause & Resume (Forecast & Synthetic)
# ---------------------------------------------------------------------------


def test_weather_pause_at_step_72_and_forecast_resume() -> None:
    ds = load_dev_dataset()
    tl_obs_only = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
    )
    paused = run_operational_horizon(
        ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=84,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=84,
            max_operational_horizon_steps=144,
            continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
        ),
        weather_timeline=tl_obs_only,
        spread_model=PhysicsInformedSpreadModel(),
        enable_agents=True,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert paused.final_step == 72
    assert paused.completed is True
    assert paused.resumable is True
    assert paused.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert paused.terminal_status == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
    assert paused.pause_reason == "WEATHER_INPUT_EXHAUSTED"
    assert paused.extinction_verified is False
    assert paused.missing_weather_report is not None
    assert paused.missing_weather_report.step == 72

    # Resuming without adding new weather still fails cleanly
    with pytest.raises(ValueError, match="Cannot resume"):
        resume_weather_paused_checkpoint(
            paused.checkpoint, ds, weather_timeline=tl_obs_only
        )

    # Supplying forecasts for steps 72..83 resumes and completes at step 84
    tl_with_fc = _extend_timeline_with_forecasts(ds, from_step=72, to_step_exclusive=84)
    resumed_cp = resume_weather_paused_checkpoint(
        paused.checkpoint, ds, weather_timeline=tl_with_fc
    )
    assert not resumed_cp.completed
    assert resumed_cp.weather_missing_report is None
    assert resumed_cp.next_step_index == 72

    resumed_out = run_operational_horizon(
        ds,
        checkpoint=paused.checkpoint,
        target_horizon_steps=84,
        weather_timeline=tl_with_fc,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert resumed_out.final_step == 84
    assert resumed_out.completion_reason == CompletionReason.HORIZON_REACHED
    assert resumed_out.resumable is False


def test_missing_wind_and_humidity_pause_and_synthetic_real_dataset_guard() -> None:
    ds = load_dev_dataset()
    # Corrupt step 5 relative humidity to -999; require_humidity=True stops cleanly at step 5
    base_tl = weather_timeline_from_dataset(
        ds,
        policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
        require_wind=True,
        require_humidity=True,
    )
    obs_list = list(base_tl.observed)
    bad_ws = replace(obs_list[5].weather_step, relative_humidity_pct=-999.0)
    obs_list[5] = replace(obs_list[5], weather_step=bad_ws, quality_flag="MISSING_FIELDS")
    tl_bad_rh = replace(base_tl, observed=tuple(obs_list))

    out_rh = run_operational_horizon(
        ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=12,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=12,
            continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
            require_humidity=True,
        ),
        weather_timeline=tl_bad_rh,
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert out_rh.final_step == 5
    assert out_rh.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert out_rh.missing_weather_report is not None
    assert "relative_humidity_pct" in out_rh.missing_weather_report.missing_variables

    # Synthetic continuation forbidden on real dataset when allow_on_real_dataset=False
    real_ds = replace(ds, dataset_name="real_ooty_public_v1", dataset_status="REAL_PARTIAL_PUBLIC_LAYERS")
    syn_cfg = SyntheticWeatherConfig(seed=42, start_step=72, allow_on_real_dataset=False)
    tl_real = weather_timeline_from_dataset(
        real_ds,
        policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=syn_cfg,
        is_real_dataset=True,
    )
    out_real = run_operational_horizon(
        real_ds,
        scenario="S01_SINGLE_IGNITION",
        target_horizon_steps=75,
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=75,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            synthetic_config=syn_cfg,
        ),
        weather_timeline=tl_real,
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert out_real.final_step == 72
    assert out_real.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert out_real.missing_weather_report is not None
    assert out_real.missing_weather_report.reason_code == "SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET"


# ---------------------------------------------------------------------------
# 5. Logistics, Refill, Recovery & CoordinatorContext Continuity Across Pause/Extend
# ---------------------------------------------------------------------------


def test_logistics_mobilisation_refill_recovery_continuity_across_weather_pause() -> None:
    ds = _make_logistics_dataset(horizon_steps=12)
    # Build timeline covering steps 0..1 initially (pauses at step 2 while U_DEP is mid-transit),
    # then full 12-step timeline to resume.
    tl_part = weather_timeline_from_dataset(
        replace(
            ds,
            weather=replace(ds.weather, records=ds.weather.records.iloc[:2].copy()),  # type: ignore[arg-type]
        ),
        policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
    )
    tl_full = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_OBSERVED
    )

    # Start run with ignition near (3, 2)
    ign = [IgnitionEvent("ig1", row=3, col=2, step=0, intensity=1.0)]
    cfg = SimulationConfig(horizon_steps=12, enable_agents=True, max_operational_horizon_steps=24)

    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    # Trigger mobilisation of depot unit, water refill for U_INC, and verify mid-transit pause
    ctrl = cp0.controller_snapshot
    assert ctrl is not None and ctrl.logistics_manager is not None
    ctrl_mut = ctrl.clone(retain_history=True, freeze_buffers=False)
    assert ctrl_mut.logistics_manager is not None
    ok_mob, _ = ctrl_mut.logistics_manager.request_mobilisation(
        "U_DEP", (4, 4), sim_state=cp0.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl_mut.states
    )
    ok_ref, _ = ctrl_mut.logistics_manager.request_water_refill(
        "U_INC", sim_state=cp0.current_state, incident_states=ctrl_mut.states, step=0, elapsed_minutes=0.0
    )
    ok_rec, _ = ctrl_mut.logistics_manager.start_recovery(
        "U_REC", incident_states=ctrl_mut.states, step=0, elapsed_minutes=0.0
    )
    ctrl_mut.logistics_manager.set_recovery_clearances("U_REC", maintenance_cleared=True)
    assert ok_mob and ok_ref and ok_rec
    cp_seeded = replace(
        cp0,
        controller_snapshot=ctrl_mut.clone(retain_history=True, freeze_buffers=True),
        checkpoint_digest="",
    )

    # Uninterrupted run 0..12
    full_out = run_operational_horizon(
        ds,
        checkpoint=cp_seeded,
        target_horizon_steps=12,
        weather_timeline=tl_full,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )

    # Paused at step 2 (weather exhausted mid-transit/mid-refill/mid-recovery), then resumed to step 12
    paused = run_operational_horizon(
        ds,
        checkpoint=cp_seeded,
        target_horizon_steps=12,
        weather_timeline=tl_part,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert paused.final_step == 2
    assert paused.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    paused_log = paused.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    assert paused_log is not None
    assert paused_log.records["U_DEP"].lifecycle_state == ResourceLifecycleState.TRAVELLING
    assert paused_log.records["U_INC"].lifecycle_state == ResourceLifecycleState.REFILLING
    assert paused_log.records["U_REC"].lifecycle_state == ResourceLifecycleState.RECOVERING

    resumed = run_operational_horizon(
        ds,
        checkpoint=paused.checkpoint,
        target_horizon_steps=12,
        weather_timeline=tl_full,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert resumed.final_step == 12
    assert np.array_equal(
        full_out.checkpoint.current_state.cell_state,
        resumed.checkpoint.current_state.cell_state,
    )
    full_log = full_out.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    res_log = resumed.checkpoint.controller_snapshot.logistics_manager  # type: ignore[union-attr]
    assert full_log is not None and res_log is not None
    assert full_log.digest() == res_log.digest()
    assert full_log.water_sources["WS_MAIN"].available_water_litres == pytest.approx(
        res_log.water_sources["WS_MAIN"].available_water_litres
    )
    assert full_out.simulation_result is not None and resumed.simulation_result is not None
    assert full_out.simulation_result.final_agent_states == resumed.simulation_result.final_agent_states


def test_rolling_horizon_adaptive_pause_and_resume_preserves_coordinator_context() -> None:
    ds = load_dev_dataset()
    tl_part = weather_timeline_from_dataset(
        replace(
            ds,
            weather=replace(ds.weather, records=ds.weather.records.iloc[:10].copy()),  # type: ignore[arg-type]
        ),
        policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
    )
    tl_cont = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_OBSERVED
    )
    rh_cfg = RollingHorizonConfig(
        lookahead_steps=4,
        replan_interval_steps=2,
        adaptive_multi_agent_mode=True,
    )

    paused = run_operational_horizon(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(horizon_steps=16, enable_agents=True),
        weather_timeline=tl_part,
        rolling_config=rh_cfg,
    )
    assert paused.final_step == 10
    assert paused.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    assert paused.coordinator_context is not None
    assert paused.coordinator_context.step == 9

    resumed = run_operational_horizon(
        ds,
        checkpoint=paused.checkpoint,
        target_horizon_steps=16,
        weather_timeline=tl_cont,
        rolling_config=rh_cfg,
        coordinator_context=paused.coordinator_context,
    )
    assert resumed.final_step == 16
    assert resumed.completion_reason == CompletionReason.HORIZON_REACHED
    assert resumed.coordinator_context is not None
    assert resumed.coordinator_context.step == 15

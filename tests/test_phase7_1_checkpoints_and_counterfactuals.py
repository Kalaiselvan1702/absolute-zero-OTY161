"""Phase 7.1 acceptance tests: safe checkpoints, continuation, isolation, causality & CRN."""
from __future__ import annotations

import copy
from types import MappingProxyType

import numpy as np
import pytest

from fireline import (
    ASSET_EXPOSURE_EVALUATED,
    ASSET_EXPOSURE_UNAVAILABLE,
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CausalMode,
    CellState,
    CheckpointBoundary,
    CloneableSpreadModel,
    DatasetLoadConfig,
    DispatchConfig,
    DispatchDecision,
    DispatchPlan,
    FirelineDataset,
    FrontPersistencePolicy,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    MultiAgentController,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    RolloutOutcome,
    SimulationCheckpoint,
    SimulationConfig,
    SimulationEventType,
    SimulationResult,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    SuppressionTarget,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    build_traversability_grid,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    find_shortest_path,
    load_dev_dataset,
    run_simulation,
    run_simulation_from_checkpoint,
)
import pandas as pd


def _prov(name: str = "test_synth") -> LayerProvenance:
    return LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=name,
        source_identifier=f"test:{name}",
        units="unit",
    )


def _make_grid_dataset(
    rows: int = 8,
    cols: int = 8,
    *,
    fuel_val: float = 1.0,
    moisture_val: float = 10.0,
    wind_speed: float = 4.0,
    wind_from_deg: float = 270.0,
    water_cells: tuple[tuple[int, int], ...] = (),
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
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
    lc = np.full((rows, cols), 30, dtype=np.uint8)
    fuel = np.full((rows, cols), fuel_val, dtype=np.float32)
    moist = np.full((rows, cols), moisture_val, dtype=np.float32)
    elev = np.full((rows, cols), 1000.0, dtype=np.float32)
    for wr, wc in water_cells:
        burn[wr, wc] = 0
        lc[wr, wc] = 80
        fuel[wr, wc] = 0.0

    wdf = pd.DataFrame(
        {
            "step": list(range(horizon_steps)),
            "elapsed_minutes": [s * 10 for s in range(horizon_steps)],
            "wind_speed_m_s": [wind_speed] * horizon_steps,
            "wind_direction_from_deg": [wind_from_deg] * horizon_steps,
            "temperature_c": [28.0] * horizon_steps,
            "relative_humidity_pct": [35.0] * horizon_steps,
            "precipitation_mm_per_10min": [0.0] * horizon_steps,
            "provenance": ["SYNTHETIC_TEST"] * horizon_steps,
        }
    )
    weather = WeatherSeries(
        records=wdf,
        step_minutes=10,
        provenance=_prov("test_weather"),
    )
    return FirelineDataset(
        dataset_name="test_phase7_1_grid",
        dataset_status="SYNTHETIC_TEST_ONLY",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc")),
            "burnable_mask": Layer2D("burnable_mask", burn, "mask", _prov("bm")),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
        },
        weather=weather,
        units=units,
    )


def _assert_results_identical(full: SimulationResult, resumed: SimulationResult) -> None:
    assert resumed.simulation_id == full.simulation_id
    assert resumed.dataset_name == full.dataset_name
    assert resumed.scenario_id == full.scenario_id
    assert resumed.seed == full.seed
    assert resumed.agents_enabled == full.agents_enabled
    assert resumed.metrics == full.metrics
    assert resumed.metrics.fuel_mass_within_tolerance is True
    assert resumed.ignition_records == full.ignition_records
    assert resumed.events == full.events
    assert resumed.agent_events == full.agent_events
    assert resumed.final_agent_states == full.final_agent_states
    assert resumed.spread_diagnostics == full.spread_diagnostics
    assert resumed.environmental_forcing_summary == full.environmental_forcing_summary

    assert np.array_equal(resumed.final_state.cell_state, full.final_state.cell_state)
    assert np.array_equal(resumed.final_state.fuel_remaining, full.final_state.fuel_remaining)
    assert np.array_equal(resumed.final_state.fuel_consumed, full.final_state.fuel_consumed)
    if full.final_state.suppression_effort is None:
        assert resumed.final_state.suppression_effort is None
    else:
        assert resumed.final_state.suppression_effort is not None
        assert np.array_equal(
            resumed.final_state.suppression_effort, full.final_state.suppression_effort
        )

    if full.arrival_time_minutes is None:
        assert resumed.arrival_time_minutes is None
    else:
        assert resumed.arrival_time_minutes is not None
        assert np.array_equal(resumed.arrival_time_minutes, full.arrival_time_minutes)

    assert len(resumed.snapshots) == len(full.snapshots)
    for s_full, s_res in zip(full.snapshots, resumed.snapshots):
        assert s_res.step == s_full.step
        assert s_res.elapsed_minutes == s_full.elapsed_minutes
        assert s_res.burning_count == s_full.burning_count
        assert s_res.burned_count == s_full.burned_count
        assert s_res.suppressed_count == s_full.suppressed_count
        assert s_res.unburned_count == s_full.unburned_count
        assert s_res.non_burnable_count == s_full.non_burnable_count
        assert np.array_equal(s_res.cell_state, s_full.cell_state)
        assert s_res.unit_snapshots == s_full.unit_snapshots


@pytest.mark.parametrize("split_step", [0, 3, 10, 20])
def test_post_step_split_run_equivalence_physics_no_agents(split_step: int) -> None:
    ds = load_dev_dataset()
    cfg = SimulationConfig(horizon_steps=20, seed=20261219, enable_agents=False)
    full = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=split_step,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert ckpt.boundary == CheckpointBoundary.POST_STEP
    assert ckpt.next_step_index == split_step
    assert ckpt.causal_mode == CausalMode.ORACLE_HINDSIGHT_BOUND
    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, resumed)


@pytest.mark.parametrize("split_step", [0, 2, 6, 12])
def test_post_step_split_run_equivalence_physics_with_agents_s04(split_step: int) -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=16,
        seed=20261219,
        allow_demonstration_scenarios=True,
        enable_agents=True,
    )
    agent_cfg = AgentSystemConfig(
        suppression=SuppressionConfig(base_effort_threshold_units=12.0),
        dispatch=DispatchConfig(allow_multi_unit_same_target=False),
    )
    full = run_simulation(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=split_step,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
    )
    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, resumed)


@pytest.mark.parametrize("split_step", [0, 4, 9, 16])
@pytest.mark.parametrize("use_crn", [False, True])
def test_post_step_split_run_equivalence_stochastic_no_agents(
    split_step: int, use_crn: bool
) -> None:
    ds = load_dev_dataset()
    cfg = SimulationConfig(horizon_steps=16, seed=12345, enable_agents=False)
    full = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=use_crn,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=split_step,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=use_crn,
    )
    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, resumed)


@pytest.mark.parametrize("split_step", [0, 3, 7, 14])
def test_post_step_split_run_equivalence_stochastic_with_agents(split_step: int) -> None:
    ds = load_dev_dataset()
    cfg = SimulationConfig(horizon_steps=14, seed=777, enable_agents=True)
    agent_cfg = AgentSystemConfig(
        suppression=SuppressionConfig(base_effort_threshold_units=12.0),
    )
    full = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=agent_cfg,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=split_step,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=agent_cfg,
    )
    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, resumed)


def test_post_step_split_run_preserves_detached_persisting_fronts_and_last_ros_grid() -> None:
    """Source burns out at step 1 leaving _edge_progress >= 0.50 and _last_ros_grid > 0."""
    ds = _make_grid_dataset(
        rows=5,
        cols=6,
        fuel_val=0.45,
        moisture_val=5.0,
        wind_speed=8.0,
        wind_from_deg=270.0,
        horizon_steps=6,
    )
    params = PhysicsSpreadParameters(
        base_ros_m_per_min=6.0,
        wind_coeff_downwind_s_per_m=0.10,
        front_persistence_policy=FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
        front_persistence_min_progress=0.50,
    )
    cfg = SimulationConfig(
        horizon_steps=6,
        fuel_consumption_rate_kg_m2_per_min=0.05,  # 0.45 kg/m^2 burns out at 9.0 min
        enable_agents=False,
        early_stop=True,
    )
    ign = (IgnitionEvent("I0", row=2, col=1, step=0),)
    full = run_simulation(
        ds,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(params),
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=1,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(params),
    )
    # Confirm detached persisting front exists at checkpoint step 1!
    snap_model = ckpt.spread_model_snapshot
    assert isinstance(snap_model, PhysicsInformedSpreadModel)
    assert ckpt.current_state.burning_count == 0
    assert float(snap_model._edge_progress.max()) >= 0.50
    assert snap_model._last_ros_grid is not None
    assert snap_model.has_active_fronts(ckpt.current_state) is True

    # Confirm mutating _last_ros_grid on a clone zeros has_active_fronts on clone only!
    clone_a = snap_model.clone_runtime(freeze_dynamic=False)
    clone_b = snap_model.clone_runtime(freeze_dynamic=False)
    assert clone_a._last_ros_grid is not None and clone_b._last_ros_grid is not None
    clone_a._last_ros_grid[...] = 0.0
    assert clone_a.has_active_fronts(ckpt.current_state) is False
    assert clone_b.has_active_fronts(ckpt.current_state) is True
    assert snap_model.has_active_fronts(ckpt.current_state) is True

    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, resumed)
    assert resumed.metrics.burned_cells >= 2


def test_runtime_attribute_completeness_and_static_array_immutability() -> None:
    ds = _make_grid_dataset(rows=6, cols=6, horizon_steps=5)
    elev_before_writeable = ds.elevation_m.data.flags.writeable  # type: ignore[union-attr]

    model = PhysicsInformedSpreadModel()
    cfg = SimulationConfig(horizon_steps=5, enable_agents=True)
    # Check before initialize_run
    assert set(model.__dict__.keys()) == (
        model._CONFIG_ATTRS | model._STATIC_CACHE_ATTRS | model._DYNAMIC_MUTABLE_ATTRS
    )
    assert isinstance(model, CloneableSpreadModel)
    assert isinstance(StochasticNeighborBaselineSpread(), CloneableSpreadModel)

    units = (UnitSpec("U1", row=0, col=0, travel_speed_m_s=3.0, suppression_capacity_units=50.0, suppression_rate_units_per_min=2.0, cooldown_minutes=10.0),)
    ds_u = _make_grid_dataset(rows=6, cols=6, units=units, horizon_steps=5)
    ckpt = capture_simulation_checkpoint(
        ds_u,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("I0", row=3, col=3, step=0),),
        config=cfg,
        spread_model=model,
    )
    # Exhaustive attribute inventory after stepping!
    assert set(model.__dict__.keys()) == (
        model._CONFIG_ATTRS | model._STATIC_CACHE_ATTRS | model._DYNAMIC_MUTABLE_ATTRS
    )
    assert set(ckpt.controller_snapshot.__dict__.keys()) == MultiAgentController._CONTROLLER_ATTRS

    # Calling initialize_run must never flip dataset layer flags.
    assert ds.elevation_m.data.flags.writeable == elev_before_writeable  # type: ignore[union-attr]

    # Every static cache array must be read-only both on parent and on snapshot.
    for attr in ("_elev", "_elev_valid", "_dir_slope_factor", "_link_valid_static", "_moisture_factor", "_class_mult"):
        arr_p = getattr(model, attr)
        arr_s = getattr(ckpt.spread_model_snapshot, attr)
        assert arr_p is not None and arr_p.flags.writeable is False
        assert arr_s is not None and arr_s.flags.writeable is False
        assert arr_p is arr_s  # Safe zero-copy sharing of verified read-only arrays.
        with pytest.raises(ValueError):
            arr_s[...] = 0

    # Dynamic buffers inside frozen checkpoint must be read-only and refuse advancement.
    snap_m = ckpt.spread_model_snapshot
    assert isinstance(snap_m, PhysicsInformedSpreadModel)
    for attr in ("_arrival_time", "_parent_row", "_parent_col", "_arrival_dir", "_edge_progress", "_prev_burning_mask", "_last_ros_grid"):
        d_arr = getattr(snap_m, attr)
        assert d_arr is not None
        assert d_arr.flags.writeable is False
        assert not np.shares_memory(d_arr, getattr(model, attr))
    assert ckpt.controller_snapshot.suppression_effort.flags.writeable is False
    assert ckpt.ever_ignited_mask.flags.writeable is False
    assert isinstance(ckpt.rng_state, MappingProxyType)
    assert isinstance(ckpt.scenario_overrides, MappingProxyType)

    with pytest.raises(RuntimeError, match="frozen"):
        snap_m.propose_spread(
            ckpt.current_state,
            # minimal env check triggers guard before using env
            None,  # type: ignore[arg-type]
            np.random.default_rng(0),
        )
    with pytest.raises(RuntimeError, match="frozen"):
        ckpt.controller_snapshot.prepare_pre_dispatch(
            ckpt.current_state, step=2, elapsed_start=20.0, dt_minutes=10.0
        )


def test_stage1_pre_dispatch_divergent_branches_and_parent_immutability() -> None:
    units = (
        UnitSpec("U1", row=2, col=1, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
        UnitSpec("U2", row=5, col=6, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=8, cols=8, fuel_val=2.0, units=units, horizon_steps=8)
    ign = (
        IgnitionEvent("FA", row=2, col=2, step=0),
        IgnitionEvent("FB", row=5, col=5, step=0),
    )
    cfg = SimulationConfig(horizon_steps=8, seed=2026, enable_agents=True)
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )

    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
    )
    # Fingerprint parent checkpoint completely before branching.
    digest_before = ckpt.checkpoint_digest
    cs_before = ckpt.current_state.cell_state.tobytes()
    fr_before = ckpt.current_state.fuel_remaining.tobytes()
    arr_before = ckpt.spread_model_snapshot._arrival_time.tobytes()  # type: ignore[union-attr]
    prog_before = ckpt.spread_model_snapshot._edge_progress.tobytes()  # type: ignore[union-attr]
    ctrl_eff_before = ckpt.controller_snapshot.suppression_effort.tobytes()
    ctrl_ev_len_before = len(ckpt.controller_snapshot.events)
    ctrl_cap_before = ckpt.controller_snapshot.total_capacity_consumed
    from fireline.simulation.checkpoint import thaw_nested

    rng_before = thaw_nested(ckpt.rng_state)

    trav = build_traversability_grid(
        ds, policy=agent_cfg.traversability, active_fire_mask=(ckpt.current_state.cell_state == int(CellState.BURNING))
    )
    route_u1 = find_shortest_path((2, 1), (2, 1), trav, ds.grid, travel_speed_m_s=5.0)
    route_u2 = find_shortest_path((5, 6), (5, 6), trav, ds.grid, travel_speed_m_s=5.0)
    assert route_u1 is not None and route_u2 is not None

    plan_a = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U1",
                target=SuppressionTarget("fire:2,2", 2, 2, 2, 1, 100.0, 0, 0.0),
                route=route_u1,
                objective_value=0.0,
                objective_name="forced_test",
                reason="FORCE_U1_FA",
            ),
        )
    )
    plan_b = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U2",
                target=SuppressionTarget("fire:5,5", 5, 5, 5, 6, 100.0, 0, 0.0),
                route=route_u2,
                objective_value=0.0,
                objective_name="forced_test",
                reason="FORCE_U2_FB",
            ),
        )
    )

    out_idle = run_simulation_from_checkpoint(
        ckpt, ds, rollout_steps=4, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    out_b1 = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=4,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
        forced_first_step_plan=plan_a,
    )
    out_b2 = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=4,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
        forced_first_step_plan=plan_a,
    )
    out_c = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=4,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
        forced_first_step_plan=plan_b,
    )

    # Branch outputs diverge cleanly while identical branch replays identically.
    assert out_idle.suppressed_cells == 0
    assert out_b1.final_state.cell_state[2, 2] == int(CellState.SUPPRESSED)
    assert out_b1.final_state.cell_state[5, 5] != int(CellState.SUPPRESSED)
    assert out_b1.final_agent_states["U2"].status == UnitStatus.AVAILABLE  # U2 stayed idle!
    assert out_c.final_state.cell_state[5, 5] == int(CellState.SUPPRESSED)
    assert out_c.final_state.cell_state[2, 2] != int(CellState.SUPPRESSED)
    assert out_c.final_agent_states["U1"].status == UnitStatus.AVAILABLE  # U1 stayed idle!
    assert np.array_equal(out_b1.final_state.cell_state, out_b2.final_state.cell_state)
    assert out_b1.rollout_fuel_consumed_mass_kg == out_b2.rollout_fuel_consumed_mass_kg

    # Parent checkpoint strictly byte-for-byte unchanged.
    assert ckpt.checkpoint_digest == digest_before
    assert ckpt.current_state.cell_state.tobytes() == cs_before
    assert ckpt.current_state.fuel_remaining.tobytes() == fr_before
    assert ckpt.spread_model_snapshot._arrival_time.tobytes() == arr_before  # type: ignore[union-attr]
    assert ckpt.spread_model_snapshot._edge_progress.tobytes() == prog_before  # type: ignore[union-attr]
    assert ckpt.controller_snapshot.suppression_effort.tobytes() == ctrl_eff_before
    assert len(ckpt.controller_snapshot.events) == ctrl_ev_len_before
    assert ckpt.controller_snapshot.total_capacity_consumed == ctrl_cap_before
    assert thaw_nested(ckpt.rng_state) == rng_before


def test_boundary_validation_and_forced_plan_guards() -> None:
    units = (
        UnitSpec("U1", row=2, col=1, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=6, cols=6, units=units, horizon_steps=6)
    ign = (IgnitionEvent("I0", row=2, col=2, step=0),)
    cfg = SimulationConfig(horizon_steps=6, enable_agents=True)

    with pytest.raises(ValueError, match="agents to be enabled"):
        capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
            ignitions=ign,
            config=SimulationConfig(horizon_steps=6, enable_agents=False),
        )

    post_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    with pytest.raises(ValueError, match="STAGE1_PRE_DISPATCH"):
        run_simulation_from_checkpoint(
            post_ckpt, ds, forced_first_step_plan=DispatchPlan()
        )

    stage1_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    with pytest.raises(ValueError, match="POST_STEP"):
        continue_simulation_from_checkpoint(stage1_ckpt, ds)

    trav = build_traversability_grid(ds)
    bad_route = find_shortest_path((2, 1), (2, 1), trav, ds.grid, travel_speed_m_s=5.0)
    assert bad_route is not None
    bad_plan = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U1",
                target=SuppressionTarget("fire:0,0", 0, 0, 2, 1, 100.0, 0, 0.0),  # Not BURNING!
                route=bad_route,
                objective_value=0.0,
                objective_name="bad",
                reason="NOT_BURNING",
            ),
        )
    )
    with pytest.raises(ValueError, match="not BURNING"):
        run_simulation_from_checkpoint(
            stage1_ckpt, ds, rollout_steps=1, forced_first_step_plan=bad_plan
        )


def test_mixed_mission_continuation_moving_suppressing_cooldown_available() -> None:
    """MOVING, SUPPRESSING, COOLDOWN, and AVAILABLE units coexist in one checkpoint."""
    units = (
        # U_MOV: starts far from fire (0,0) -> MOVING at step 1 toward (1,1) (0.1 m/s = 60 m < 141.4 m)
        UnitSpec("U_MOV", row=0, col=0, travel_speed_m_s=0.1, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
        # U_SUP: adjacent to (2,7) -> SUPPRESSING during step 0, not yet done (req=18 vs 10)
        UnitSpec("U_SUP", row=2, col=8, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=1.0, cooldown_minutes=10.0),
        # U_CD: adjacent to (7,2) -> suppresses (7,2) during step 0 and enters COOLDOWN(20)
        UnitSpec("U_CD", row=7, col=1, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=20.0),
        # U_AVL: far corner with no fire assigned at step 0 -> stays AVAILABLE
        UnitSpec("U_AVL", row=7, col=8, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=10, cols=10, fuel_val=3.0, wind_speed=0.0, units=units, horizon_steps=8)
    ign = (
        IgnitionEvent("F_MOV", row=2, col=2, step=0),
        IgnitionEvent("F_SUP", row=2, col=7, step=0),
        IgnitionEvent("F_CD", row=7, col=2, step=0),
    )
    cfg = SimulationConfig(horizon_steps=8, enable_agents=True)
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )

    class _Step0OnlyPolicy:
        policy_name = "step0_only_setup"

        def plan_dispatch(self, agents, sim_state, dataset, *, step, elapsed_minutes, traversability_policy, required_effort_fn=None):
            if step != 0:
                return DispatchPlan()
            trav = build_traversability_grid(
                dataset,
                policy=traversability_policy,
                active_fire_mask=(sim_state.cell_state == int(CellState.BURNING)),
            )
            decs = []
            for uid, fcell, ecell, spd in (
                ("U_MOV", (2, 2), (1, 1), 0.1),
                ("U_SUP", (2, 7), (2, 8), 5.0),
                ("U_CD", (7, 2), (7, 1), 5.0),
            ):
                rt = find_shortest_path(agents[uid].position, ecell, trav, dataset.grid, travel_speed_m_s=spd)
                assert rt is not None
                decs.append(
                    DispatchDecision(
                        unit_id=uid,
                        target=SuppressionTarget(f"fire:{fcell[0]},{fcell[1]}", fcell[0], fcell[1], ecell[0], ecell[1], 100.0, 0, 0.0),
                        route=rt,
                        objective_value=0.0,
                        objective_name="setup",
                        reason="SETUP",
                    )
                )
            return DispatchPlan(decisions=tuple(decs))

    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=1,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
        dispatch_policy=_Step0OnlyPolicy(),
    )
    st = ckpt.controller_snapshot.states
    assert st["U_MOV"].status == UnitStatus.MOVING
    assert st["U_SUP"].status == UnitStatus.SUPPRESSING
    assert st["U_CD"].status == UnitStatus.COOLDOWN
    assert st["U_CD"].remaining_cooldown_minutes == pytest.approx(20.0)
    assert st["U_AVL"].status == UnitStatus.AVAILABLE

    out_idle = run_simulation_from_checkpoint(
        ckpt, ds, rollout_steps=1, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    # After exactly 1 more step [10, 20):
    assert out_idle.final_agent_states["U_MOV"].accumulated_travel_distance_m > st["U_MOV"].accumulated_travel_distance_m
    assert out_idle.final_agent_states["U_SUP"].status == UnitStatus.COOLDOWN  # 10 + 10 >= 18!
    assert out_idle.final_agent_states["U_CD"].status == UnitStatus.COOLDOWN
    assert out_idle.final_agent_states["U_CD"].remaining_cooldown_minutes == pytest.approx(10.0)
    assert out_idle.final_agent_states["U_AVL"].status == UnitStatus.AVAILABLE

    # Intervene ONLY on U_AVL targeting F_MOV (2, 2); other 3 units continue identically.
    trav1 = build_traversability_grid(
        ds, policy=agent_cfg.traversability, active_fire_mask=(ckpt.current_state.cell_state == int(CellState.BURNING))
    )
    rt_avl = find_shortest_path((7, 8), (3, 2), trav1, ds.grid, travel_speed_m_s=5.0)
    assert rt_avl is not None
    plan_avl = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U_AVL",
                target=SuppressionTarget("fire:2,2", 2, 2, 3, 2, 100.0, 1, 10.0),
                route=rt_avl,
                objective_value=0.0,
                objective_name="intervene",
                reason="U_AVL_ONLY",
            ),
        )
    )
    out_int = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=1,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
        forced_first_step_plan=plan_avl,
    )
    # U_AVL travels 682m at 5 m/s (~2.27 min), suppresses (2,2) (~3.6 min), and enters COOLDOWN(10).
    assert out_int.final_state.cell_state[2, 2] == int(CellState.SUPPRESSED)
    assert out_int.final_agent_states["U_AVL"].status == UnitStatus.COOLDOWN
    assert out_int.final_agent_states["U_AVL"].targets_suppressed_count == 1
    assert out_int.final_agent_states["U_MOV"].status == UnitStatus.AVAILABLE  # target suppressed!
    assert out_int.final_agent_states["U_CD"].remaining_cooldown_minutes == pytest.approx(10.0)
    assert out_int.final_agent_states["U_SUP"].status == UnitStatus.COOLDOWN


def test_causal_information_boundary_s04_multi_ignition() -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=12,
        seed=20261219,
        allow_demonstration_scenarios=True,
        enable_agents=True,
    )

    # Default STAGE1_PRE_DISPATCH capture strips step-6 ignition (43,46) even at capture!
    ckpt_causal = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert ckpt_causal.causal_mode == CausalMode.CAUSAL_ONLY
    assert ckpt_causal.pending_ignitions_by_step == ()
    out_c1 = run_simulation_from_checkpoint(
        ckpt_causal, ds, rollout_steps=6, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    assert out_c1.causal_mode == CausalMode.CAUSAL_ONLY
    assert out_c1.final_state.cell_state[43, 46] == int(CellState.UNBURNED)

    # Even if checkpoint holds future ignitions (oracle capture), causal_only=True blocks leakage!
    ckpt_oracle = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=False,
    )
    assert ckpt_oracle.causal_mode == CausalMode.ORACLE_HINDSIGHT_BOUND
    out_blocked = run_simulation_from_checkpoint(
        ckpt_oracle,
        ds,
        rollout_steps=6,
        causal_only=True,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_blocked.causal_mode == CausalMode.CAUSAL_ONLY
    assert out_blocked.final_state.cell_state[43, 46] == int(CellState.UNBURNED)

    # Explicit non-causal opt-in exposes step-6 ignition and watermarks ORACLE_HINDSIGHT_BOUND.
    out_oracle = run_simulation_from_checkpoint(
        ckpt_oracle,
        ds,
        rollout_steps=6,
        causal_only=False,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_oracle.causal_mode == CausalMode.ORACLE_HINDSIGHT_BOUND
    assert out_oracle.final_state.cell_state[43, 46] != int(CellState.UNBURNED)

    # Step-6 STAGE1_PRE_DISPATCH legitimately includes step-6 ignition (already revealed at t_6!).
    ckpt_s6 = capture_simulation_checkpoint(
        ds,
        at_step=6,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=True,
    )
    assert ckpt_s6.current_state.cell_state[43, 46] == int(CellState.BURNING)
    assert ckpt_s6.pending_ignitions_by_step == ()
    out_s6 = run_simulation_from_checkpoint(
        ckpt_s6, ds, rollout_steps=1, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    assert out_s6.final_state.cell_state[43, 46] == int(CellState.BURNING)
    # Must NOT duplicate IGNITION_ACCEPTED for step-6 ignition.
    s6_ign_events = [
        ev for ev in ckpt_s6.simulation_events
        if ev.event_type == SimulationEventType.IGNITION_ACCEPTED and ev.row == 43 and ev.col == 46
    ]
    assert len(s6_ign_events) == 1


def test_step_indexed_crn_keeps_later_ignition_noise_aligned_after_divergence() -> None:
    """Branches diverge at step 0 (one skips rng.random during steps 1-3); step 4+ matches!"""
    # Place water wall at col 5 separating west fire I1 (2,2) from east fire I2 (2,10).
    water = tuple((r, 5) for r in range(6))
    units = (
        UnitSpec("U1", row=2, col=1, travel_speed_m_s=5.0, suppression_capacity_units=100.0, suppression_rate_units_per_min=10.0, cooldown_minutes=0.0),
    )
    ds = _make_grid_dataset(rows=6, cols=13, fuel_val=3.0, water_cells=water, units=units, horizon_steps=8)
    ign = (
        IgnitionEvent("I1", row=2, col=2, step=0),
        IgnitionEvent("I2", row=2, col=10, step=4),
    )
    cfg = SimulationConfig(horizon_steps=8, seed=9876, enable_agents=True)
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )

    ckpt_crn = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ign,
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.35),
        agent_config=agent_cfg,
        step_indexed_crn=True,
        causal_only=False,  # Explicit hindsight test isolating CRN across step-4 ignition.
    )
    trav = build_traversability_grid(ds)
    rt = find_shortest_path((2, 1), (2, 1), trav, ds.grid, travel_speed_m_s=5.0)
    assert rt is not None
    sup_i1 = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U1",
                target=SuppressionTarget("fire:2,2", 2, 2, 2, 1, 100.0, 0, 0.0),
                route=rt,
                objective_value=0.0,
                objective_name="crn_test",
                reason="SUPPRESS_I1",
            ),
        )
    )
    # Branch A suppresses I1 at step 0 (skips RNG draws on steps 1-3!); Branch B lets I1 burn.
    out_a = run_simulation_from_checkpoint(
        ckpt_crn, ds, rollout_steps=8, causal_only=False,
        override_dispatch_policy=HoldIdleDispatchPolicy(), forced_first_step_plan=sup_i1,
    )
    out_b = run_simulation_from_checkpoint(
        ckpt_crn, ds, rollout_steps=8, causal_only=False,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_a.crn_mode_label == "STEP_INDEXED_SEED_SEQUENCE_CRN"
    assert out_a.final_state.cell_state[2, 2] == int(CellState.SUPPRESSED)
    assert out_b.final_state.cell_state[2, 2] != int(CellState.SUPPRESSED)
    # East half (cols 6..12) MUST have 100% identical stochastic spread outcomes!
    assert np.array_equal(out_a.final_state.cell_state[:, 6:], out_b.final_state.cell_state[:, 6:])
    assert np.array_equal(out_a.final_state.fuel_consumed[:, 6:], out_b.final_state.fuel_consumed[:, 6:])


def test_mt19937_rng_round_trip_and_rollout_outcome_contract() -> None:
    ds = _make_grid_dataset(rows=6, cols=6, horizon_steps=6)
    bg = np.random.MT19937(2026)
    gen = np.random.Generator(bg)
    gen.random((6, 6))
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("I0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=6, seed=2026, enable_agents=False),
        spread_model=StochasticNeighborBaselineSpread(0.30),
    )
    # Confirm MT19937 ndarray state also freezes & thaws cleanly.
    from fireline.simulation.checkpoint import freeze_nested, thaw_nested

    frozen_mt = freeze_nested(bg.state)
    bg2 = np.random.MT19937()
    bg2.state = thaw_nested(frozen_mt)
    assert np.array_equal(bg2.state["state"]["key"], bg.state["state"]["key"])

    out_no_assets = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=3)
    assert isinstance(out_no_assets, RolloutOutcome)
    assert out_no_assets.asset_exposure_status == ASSET_EXPOSURE_UNAVAILABLE
    assert out_no_assets.exposed_assets_count == 0
    assert out_no_assets.unique_ignited_cells_count == int(out_no_assets.ever_ignited_mask.sum())
    assert out_no_assets.ignition_event_count == out_no_assets.unique_ignited_cells_count
    assert out_no_assets.cumulative_ever_ignited_area_ha == pytest.approx(
        out_no_assets.unique_ignited_cells_count * ds.grid.cell_area_ha
    )
    assert out_no_assets.fuel_mass_within_tolerance is True
    assert not hasattr(out_no_assets, "asset_damage")
    assert not hasattr(out_no_assets, "affected_ha")
    assert not any("damage" in k.lower() or "affectedha" in k.lower() for k in out_no_assets.__dataclass_fields__)

    # Explicit AssetDataset reports ASSET_EXPOSURE_EVALUATED cleanly (no damage claims).
    assets = AssetDataset(
        dataset_name="test_assets",
        records=(
            AssetRecord(
                asset_id="A1",
                asset_type="station",
                name="Test Station",
                priority_criticality=0.8,
                source_name="unit_test",
                provenance=_prov("asset_test"),
                row=2,
                col=2,
                buffer_m=100.0,
            ),
        ),
        provenance=_prov("asset_test"),
    )
    out_with_assets = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=3, assets=assets)
    assert out_with_assets.asset_exposure_status == ASSET_EXPOSURE_EVALUATED
    assert out_with_assets.exposed_asset_ids == ("A1",)
    assert out_with_assets.exposed_assets_count == 1
    assert out_with_assets.exposed_asset_criticality_sum == pytest.approx(0.8)


def test_c1_forced_dispatch_enforces_target_claims_capacity_and_route_constraints() -> None:
    """C1 regression: forced dispatch rejects multi-unit collisions, active claims, bad routes & low capacity."""
    from fireline import PlannedRoute

    units = (
        UnitSpec("U1", row=2, col=1, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
        UnitSpec("U2", row=2, col=3, travel_speed_m_s=5.0, suppression_capacity_units=10.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=7, cols=7, fuel_val=2.0, wind_speed=0.0, units=units, horizon_steps=6)
    cfg = SimulationConfig(horizon_steps=6, enable_agents=True)
    trav = build_traversability_grid(ds)
    r1 = find_shortest_path((2, 1), (2, 1), trav, ds.grid, travel_speed_m_s=5.0)
    r2 = find_shortest_path((2, 3), (2, 3), trav, ds.grid, travel_speed_m_s=5.0)
    assert r1 is not None and r2 is not None

    # 1. Reject forcing TWO units onto the same fire cell when allow_multi_unit_same_target=False.
    ckpt_same = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=cfg,
        agent_config=AgentSystemConfig(dispatch=DispatchConfig(allow_multi_unit_same_target=False)),
    )
    plan_2on1 = DispatchPlan(
        decisions=(
            DispatchDecision("U1", SuppressionTarget("fire:2,2", 2, 2, 2, 1, 100.0, 0, 0.0), r1, 0.0, "c1", "U1"),
            DispatchDecision("U2", SuppressionTarget("fire:2,2", 2, 2, 2, 3, 100.0, 0, 0.0), r2, 0.0, "c1", "U2"),
        )
    )
    with pytest.raises(ValueError, match="max_units_per_target=1"):
        run_simulation_from_checkpoint(ckpt_same, ds, rollout_steps=1, forced_first_step_plan=plan_2on1)

    # 2. Reject forcing a second unit onto a fire cell ALREADY claimed by an active MOVING unit.
    units_active = (
        UnitSpec("U1", row=0, col=0, travel_speed_m_s=0.1, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
        UnitSpec("U2", row=5, col=5, travel_speed_m_s=5.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds_act = _make_grid_dataset(rows=7, cols=7, fuel_val=3.0, wind_speed=0.0, units=units_active, horizon_steps=6)

    class _U1ClaimPolicy:
        policy_name = "u1_claim_only"

        def plan_dispatch(self, agents, sim_state, dataset, *, step, elapsed_minutes, traversability_policy, required_effort_fn=None):
            if step != 0:
                return DispatchPlan()
            t = build_traversability_grid(dataset, policy=traversability_policy, active_fire_mask=(sim_state.cell_state == 2))
            rt = find_shortest_path((0, 0), (2, 2), t, dataset.grid, travel_speed_m_s=0.1)
            assert rt is not None
            return DispatchPlan(decisions=(DispatchDecision("U1", SuppressionTarget("fire:3,3", 3, 3, 2, 2, 141.4, 0, 0.0), rt, 0.0, "c", "claim"),))

    ckpt_act = capture_simulation_checkpoint(
        ds_act,
        at_step=1,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F", row=3, col=3, step=0),),
        config=cfg,
        agent_config=AgentSystemConfig(dispatch=DispatchConfig(allow_multi_unit_same_target=False)),
        dispatch_policy=_U1ClaimPolicy(),
    )
    t_act = build_traversability_grid(ds_act, active_fire_mask=(ckpt_act.current_state.cell_state == 2))
    rt_u2 = find_shortest_path((5, 5), (4, 4), t_act, ds_act.grid, travel_speed_m_s=5.0)
    assert rt_u2 is not None
    with pytest.raises(ValueError, match="max_units_per_target=1"):
        run_simulation_from_checkpoint(
            ckpt_act,
            ds_act,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U2", SuppressionTarget("fire:3,3", 3, 3, 4, 4, 141.4, 1, 10.0), rt_u2, 0.0, "c", "steal"),)
            ),
        )

    # 3. Reject when require_full_suppression_capacity=True and capacity < required effort (U2 cap=10 < 18).
    ckpt_cap = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=cfg,
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(require_full_suppression_capacity=True),
            suppression=SuppressionConfig(base_effort_threshold_units=18.0),
        ),
    )
    with pytest.raises(ValueError, match="full suppression capacity"):
        run_simulation_from_checkpoint(
            ckpt_cap,
            ds,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U2", SuppressionTarget("fire:2,2", 2, 2, 2, 3, 100.0, 0, 0.0), r2, 0.0, "c", "lowcap"),)
            ),
        )

    # 4. Reject eager non-adjacent teleport route & water traversal inside forced plan.
    bad_teleport = PlannedRoute(
        waypoints=((2, 1), (1, 3)),
        leg_distances_m=(223.60679774997897,),
        leg_cost_multipliers=(1.0,),
        leg_travel_times_min=(1.0,),
        total_distance_m=223.60679774997897,
        total_weighted_cost_m=223.60679774997897,
        estimated_travel_minutes=1.0,
    )
    with pytest.raises(ValueError, match="teleportation"):
        run_simulation_from_checkpoint(
            ckpt_same,
            ds,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U1", SuppressionTarget("fire:2,2", 2, 2, 1, 3, 141.4, 0, 0.0), bad_teleport, 0.0, "c", "tp"),)
            ),
        )

    # 5. Reject forced route passing through a water (non-traversable) cell.
    ds_water = _make_grid_dataset(
        rows=7,
        cols=7,
        fuel_val=2.0,
        wind_speed=0.0,
        water_cells=((1, 2),),
        units=(units[0],),
        horizon_steps=6,
    )
    ckpt_water = capture_simulation_checkpoint(
        ds_water,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=cfg,
    )
    water_route = PlannedRoute(
        waypoints=((2, 1), (1, 2), (1, 3)),
        leg_distances_m=(141.4213562373095, 100.0),
        leg_cost_multipliers=(1.0, 1.0),
        leg_travel_times_min=(0.5, 0.5),
        total_distance_m=241.4213562373095,
        total_weighted_cost_m=241.4213562373095,
        estimated_travel_minutes=1.0,
    )
    with pytest.raises(ValueError, match="non-traversable"):
        run_simulation_from_checkpoint(
            ckpt_water,
            ds_water,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U1", SuppressionTarget("fire:2,2", 2, 2, 1, 3, 141.4, 0, 0.0), water_route, 0.0, "c", "water"),)
            ),
        )

    # 6. Reject forced route with tampered leg_cost_multipliers (<1.0) or leg_distances_m (<=0).
    boost_route = PlannedRoute(
        waypoints=((2, 1), (1, 1)),
        leg_distances_m=(100.0,),
        leg_cost_multipliers=(0.1,),
        leg_travel_times_min=(0.05,),
        total_distance_m=100.0,
        total_weighted_cost_m=10.0,
        estimated_travel_minutes=0.05,
    )
    with pytest.raises(ValueError, match="leg_cost_multipliers"):
        run_simulation_from_checkpoint(
            ckpt_same,
            ds,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U1", SuppressionTarget("fire:2,2", 2, 2, 1, 1, 141.4, 0, 0.0), boost_route, 0.0, "c", "boost"),)
            ),
        )
    zero_dist_route = PlannedRoute(
        waypoints=((2, 1), (1, 1)),
        leg_distances_m=(0.0,),
        leg_cost_multipliers=(1.0,),
        leg_travel_times_min=(0.0,),
        total_distance_m=0.0,
        total_weighted_cost_m=0.0,
        estimated_travel_minutes=0.0,
    )
    with pytest.raises(ValueError, match="leg_distances_m"):
        run_simulation_from_checkpoint(
            ckpt_same,
            ds,
            rollout_steps=1,
            forced_first_step_plan=DispatchPlan(
                decisions=(DispatchDecision("U1", SuppressionTarget("fire:2,2", 2, 2, 1, 1, 141.4, 0, 0.0), zero_dist_route, 0.0, "c", "zero"),)
            ),
        )


def test_c2_checkpoint_deep_immutability_and_runnable_clone_thawing() -> None:
    """C2 regression: all nested Python containers in SimulationCheckpoint are frozen, runnable clones thawed."""
    from fireline.agents.traversability import TraversabilityPolicy
    from fireline.contracts.scenarios import IgnitionSpec, ScenarioEvent, ScenarioSpec

    units = (
        UnitSpec("U1", row=0, col=0, travel_speed_m_s=4.0, suppression_capacity_units=80.0, suppression_rate_units_per_min=2.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=6, cols=6, fuel_val=2.0, units=units, horizon_steps=6)
    sc = ScenarioSpec(
        scenario_id="SC_C2",
        description="c2",
        ignitions=(IgnitionSpec(2, 2, 0),),
        overrides={"fuel_moisture_multiplier": 0.9},
        events=(ScenarioEvent(step=1, event_type="INFO", payload={"tag": "x"}),),
    )
    params = PhysicsSpreadParameters(landcover_class_multipliers={30: 1.1})
    acfg = AgentSystemConfig(
        traversability=TraversabilityPolicy(landcover_cost_multipliers={30: 1.1}),
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        scenario=sc,
        config=SimulationConfig(horizon_steps=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(params),
        agent_config=acfg,
    )

    sm = ckpt.spread_model_snapshot
    assert isinstance(sm, PhysicsInformedSpreadModel)
    assert isinstance(sm._wind_history, tuple)
    assert isinstance(sm._wind_history[0], MappingProxyType)
    assert isinstance(sm.params.landcover_class_multipliers, MappingProxyType)
    assert isinstance(sm._capability_report.measured_inputs, MappingProxyType)  # type: ignore[union-attr]
    with pytest.raises(AttributeError):
        sm._wind_history.append({})  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        sm.params.landcover_class_multipliers[30] = 999.0  # type: ignore[index]

    cs = ckpt.controller_snapshot
    assert isinstance(cs.states, MappingProxyType)
    assert isinstance(cs.events, tuple)
    assert isinstance(cs._suppressed_cells_seen, frozenset)
    assert isinstance(cs._units_in_cooldown_at_step_start, frozenset)
    assert isinstance(cs.config.traversability.landcover_cost_multipliers, MappingProxyType)
    with pytest.raises(AttributeError):
        cs.events.clear()  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        cs.states["HACK"] = cs.states["U1"]  # type: ignore[index]
    with pytest.raises(TypeError):
        cs.config.traversability.landcover_cost_multipliers[30] = 5.0  # type: ignore[index]

    assert isinstance(ckpt.simulation_events[0].metadata, MappingProxyType)
    assert isinstance(ckpt.agent_events[0].metadata, MappingProxyType)
    assert isinstance(ckpt.snapshots[0].unit_snapshots[0], MappingProxyType)
    assert ckpt.scenario_spec is not None
    assert isinstance(ckpt.scenario_spec.overrides, MappingProxyType)
    assert isinstance(ckpt.scenario_spec.events[0].payload, MappingProxyType)
    with pytest.raises(TypeError):
        ckpt.simulation_events[0].metadata["tamper"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        ckpt.snapshots[0].unit_snapshots[0]["status"] = "BROKEN"  # type: ignore[index]

    # Runnable clones cleanly thaw back into fresh mutable containers.
    runnable_m = sm.clone_runtime(retain_history=True, freeze_dynamic=False)
    assert isinstance(runnable_m._wind_history, list)
    assert isinstance(runnable_m.params.landcover_class_multipliers, dict)
    runnable_c = cs.clone(retain_history=True, freeze_buffers=False)
    assert isinstance(runnable_c.states, dict)
    assert isinstance(runnable_c.events, list)
    assert isinstance(runnable_c.events[0].metadata, dict)
    resumed = continue_simulation_from_checkpoint(ckpt, ds)
    assert isinstance(resumed.events[0].metadata, dict)
    assert isinstance(resumed.agent_events[0].metadata, dict)
    assert isinstance(resumed.snapshots[0].unit_snapshots[0], dict)

    # Also verify prepared_pre_dispatch.pre_dispatch_events are deeply frozen on STAGE1_PRE_DISPATCH
    # checkpoints and thawed on direct execute_post_prepare_pre_spread execution.
    ds_s1 = _make_grid_dataset(
        rows=7,
        cols=7,
        fuel_val=4.0,
        units=(UnitSpec("U1", row=0, col=0, travel_speed_m_s=0.1, suppression_capacity_units=80.0, suppression_rate_units_per_min=2.0, cooldown_minutes=10.0),),
        horizon_steps=6,
    )
    ckpt_s1 = capture_simulation_checkpoint(
        ds_s1,
        at_step=1,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F_S1", row=4, col=4, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(params),
        agent_config=acfg,
    )
    assert ckpt_s1.prepared_pre_dispatch is not None
    # Synthesize a pre-dispatch event with metadata onto prepared_pre_dispatch and rebuild checkpoint.
    from dataclasses import replace as _dc_rep
    from fireline.agents.events import AgentEvent, AgentEventType
    prep_with_ev = _dc_rep(
        ckpt_s1.prepared_pre_dispatch,
        pre_dispatch_events=(
            AgentEvent(
                event_type=AgentEventType.ASSIGNMENT_CANCELLED,
                step=1,
                elapsed_minutes=10.0,
                unit_id="U1",
                metadata={"nested": [1, 2]},
            ),
        ),
    )
    ckpt_s1_ev = _dc_rep(ckpt_s1, prepared_pre_dispatch=prep_with_ev)
    assert isinstance(ckpt_s1_ev.prepared_pre_dispatch.pre_dispatch_events[0].metadata, MappingProxyType)
    assert isinstance(ckpt_s1_ev.prepared_pre_dispatch.pre_dispatch_events[0].metadata["nested"], tuple)
    with pytest.raises(TypeError):
        ckpt_s1_ev.prepared_pre_dispatch.pre_dispatch_events[0].metadata["tamper"] = True  # type: ignore[index]
    runnable_s1_c = ckpt_s1_ev.controller_snapshot.clone(retain_history=True, freeze_buffers=False)
    out_pre = runnable_s1_c.execute_post_prepare_pre_spread(
        ckpt_s1_ev.current_state,
        ckpt_s1_ev.prepared_pre_dispatch,
        include_prepared_events=True,
    )
    assert isinstance(out_pre.new_agent_events[0].metadata, dict)
    assert isinstance(out_pre.new_agent_events[0].metadata["nested"], list)


def test_c3_simulation_id_distinguishes_step_indexed_crn_while_preserving_legacy_ids() -> None:
    """C3 regression: step_indexed_crn=True gets distinct simulation_id; False preserves baseline."""
    ds = load_dev_dataset()
    cfg = SimulationConfig(horizon_steps=8, seed=20261219, enable_agents=False)
    r_false = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=False,
    )
    r_true = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=True,
    )
    r_baseline_default = run_simulation(
        ds,
        scenario="S01_SINGLE_IGNITION",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
    )
    assert r_false.simulation_id == r_baseline_default.simulation_id
    assert r_true.simulation_id != r_false.simulation_id


def test_c4_retain_history_false_collects_strictly_rollout_only_records() -> None:
    """C4 regression: retain_history=False never leaks pre-checkpoint snapshots or events."""
    units = (
        UnitSpec("U1", row=0, col=0, travel_speed_m_s=0.3, suppression_capacity_units=80.0, suppression_rate_units_per_min=2.0, cooldown_minutes=10.0),
    )
    ds = _make_grid_dataset(rows=9, cols=9, fuel_val=3.0, wind_speed=4.0, units=units, horizon_steps=8)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=3, col=3, step=0),),
        config=SimulationConfig(horizon_steps=8, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        retain_history=True,
    )
    assert len(ckpt.snapshots) == 3  # steps 0, 1, 2
    assert len(ckpt.simulation_events) > 0
    assert len(ckpt.agent_events) > 0

    out_roll = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=2,
        retain_history=False,
        collect_snapshots=True,
        collect_events=True,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    # Snapshots & events contain strictly steps >= start_step + 1 (steps 3 and 4 only).
    assert out_roll.snapshots is not None
    assert [s.step for s in out_roll.snapshots] == [3, 4]
    assert out_roll.simulation_events is not None
    assert all(ev.step >= 3 for ev in out_roll.simulation_events)
    assert out_roll.agent_events is not None
    assert all(ev.step >= 2 for ev in out_roll.agent_events)

    # Zero-step rollout with retain_history=False must not emit pre-checkpoint snapshots or events.
    ckpt_post = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=3, col=3, step=0),),
        config=SimulationConfig(horizon_steps=8, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        retain_history=True,
    )
    out_zero = run_simulation_from_checkpoint(
        ckpt_post,
        ds,
        rollout_steps=0,
        retain_history=False,
        collect_snapshots=True,
        collect_events=True,
    )
    assert out_zero.snapshots == ()
    assert out_zero.simulation_events == ()
    assert out_zero.agent_events == ()

    # Disallow retain_history=True when checkpoint itself discarded history.
    ckpt_no_hist = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=3, col=3, step=0),),
        config=SimulationConfig(horizon_steps=8, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
        retain_history=False,
    )
    with pytest.raises(ValueError, match="retain_history=True"):
        run_simulation_from_checkpoint(ckpt_no_hist, ds, rollout_steps=2, retain_history=True)


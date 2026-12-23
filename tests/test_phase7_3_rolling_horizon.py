"""Phase 7.3 acceptance tests: checkpoint advancement, causal isolation, and rolling-horizon control."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fireline import (
    ASSET_EXPOSURE_EVALUATED,
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CausalMode,
    CellState,
    CheckpointBoundary,
    DatasetLoadConfig,
    DispatchConfig,
    DispatchDecision,
    DispatchPlan,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    NearestFeasibleDispatchPolicy,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationCheckpoint,
    SimulationConfig,
    SimulationResult,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    load_dev_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    run_simulation,
)
from fireline.optimization import (
    AssetCatalogueMismatchRankingError,
    BatchCompletenessMetadataError,
    CandidateGenerationResult,
    CandidateGenConfig,
    CandidateRankingResult,
    EvaluationBatchResult,
    EvaluationConfig,
    IncompleteBatchRankingError,
    MandatoryBaselineRankingError,
    RankingCompletenessStatus,
    RankingConfig,
    RollingHorizonComparisonResult,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    RollingHorizonStepMode,
    compare_baseline_vs_rolling_horizon,
    run_rolling_horizon,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest


def _prov(name: str = "test_phase7_3") -> LayerProvenance:
    return LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=name,
        source_identifier=f"test:{name}",
        units="unit",
    )


def _make_grid_dataset(
    rows: int = 10,
    cols: int = 10,
    *,
    fuel_val: float = 1.5,
    moisture_val: float = 10.0,
    wind_speed: float = 2.0,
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
    weather = WeatherSeries(records=wdf, step_minutes=10, provenance=_prov("weather"))
    return FirelineDataset(
        dataset_name="test_phase7_3_grid",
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
    for s_res, s_full in zip(resumed.snapshots, full.snapshots):
        assert s_res.step == s_full.step
        assert s_res.elapsed_minutes == s_full.elapsed_minutes
        assert np.array_equal(s_res.cell_state, s_full.cell_state)
        assert s_res.unit_snapshots == s_full.unit_snapshots


# ---------------------------------------------------------------------------
# T1 & T2: Exact 72-step split-run equivalence across physics, CRN & RNG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario_id,early_stop",
    [
        ("S01_SINGLE_IGNITION", True),
        ("S04_MULTI_IGNITION_CORRECTED_DEMO", True),
        ("S04_MULTI_IGNITION_CORRECTED_DEMO", False),
    ],
)
def test_t1_full_72_step_split_run_equivalence_physics(
    scenario_id: str,
    early_stop: bool,
) -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=72,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=early_stop,
    )
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
    )
    full = run_simulation(
        ds,
        scenario=scenario_id,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=acfg,
    )

    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario=scenario_id,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=acfg,
        causal_only=False,
        retain_history=True,
    )
    while not ckpt.completed and ckpt.next_step_index < ckpt.original_horizon_steps:
        stage1 = prepare_stage1_checkpoint(ckpt, ds)
        ckpt = advance_checkpoint_one_step(stage1, ds)

    stepped = continue_simulation_from_checkpoint(ckpt, ds)
    _assert_results_identical(full, stepped)


def test_t1_advance_checkpoint_one_step_without_agents() -> None:
    ds = _make_grid_dataset(rows=8, cols=8, horizon_steps=8)
    igns = (IgnitionEvent("F0", 2, 2, 0), IgnitionEvent("F1", 5, 5, 3))
    cfg = SimulationConfig(horizon_steps=8, seed=17, enable_agents=False, early_stop=True)
    full = run_simulation(
        ds, ignitions=igns, config=cfg, spread_model=PhysicsInformedSpreadModel()
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=False,
        retain_history=True,
    )
    while not ckpt.completed and ckpt.next_step_index < ckpt.original_horizon_steps:
        ckpt = advance_checkpoint_one_step(ckpt, ds)
    _assert_results_identical(full, continue_simulation_from_checkpoint(ckpt, ds))


@pytest.mark.parametrize("use_crn", [True, False])
def test_t2_split_run_equivalence_stochastic_crn_and_sequential_rng(use_crn: bool) -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=24,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=True,
    )
    acfg = AgentSystemConfig()
    full = run_simulation(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=acfg,
        step_indexed_crn=use_crn,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=acfg,
        step_indexed_crn=use_crn,
        causal_only=False,
        retain_history=True,
    )
    while not ckpt.completed and ckpt.next_step_index < ckpt.original_horizon_steps:
        ckpt = advance_checkpoint_one_step(ckpt, ds)
    _assert_results_identical(full, continue_simulation_from_checkpoint(ckpt, ds))


# ---------------------------------------------------------------------------
# T3: Boundary & double-preparation guards
# ---------------------------------------------------------------------------


def test_t3_boundary_and_double_preparation_guards() -> None:
    ds = _make_grid_dataset(
        rows=8,
        cols=8,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=6,
    )
    cfg = SimulationConfig(horizon_steps=6, enable_agents=True, early_stop=True)
    igns = (IgnitionEvent("F0", 4, 4, 0),)

    post0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=False,
        retain_history=True,
    )
    # project_causal_decision_checkpoint requires STAGE1_PRE_DISPATCH
    with pytest.raises(ValueError, match="STAGE1_PRE_DISPATCH"):
        project_causal_decision_checkpoint(post0)

    stage1_0 = prepare_stage1_checkpoint(post0, ds)
    # Double preparation on STAGE1_PRE_DISPATCH must fail
    with pytest.raises(ValueError, match="POST_STEP"):
        prepare_stage1_checkpoint(stage1_0, ds)

    # Completed checkpoint cannot be prepared, projected, or advanced
    ckpt = post0
    while not ckpt.completed and ckpt.next_step_index < ckpt.original_horizon_steps:
        ckpt = advance_checkpoint_one_step(ckpt, ds)
    assert ckpt.completed is True
    with pytest.raises(ValueError, match="completed"):
        prepare_stage1_checkpoint(ckpt, ds)
    with pytest.raises(ValueError, match="completed"):
        advance_checkpoint_one_step(ckpt, ds)

    # No-agent POST_STEP cannot enter STAGE1_PRE_DISPATCH or accept forced_dispatch_plan
    no_agent_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=replace(cfg, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=False,
        retain_history=True,
    )
    with pytest.raises(ValueError, match="agents"):
        prepare_stage1_checkpoint(no_agent_ckpt, ds)
    with pytest.raises(ValueError, match="agents"):
        advance_checkpoint_one_step(no_agent_ckpt, ds, forced_dispatch_plan=DispatchPlan())


# ---------------------------------------------------------------------------
# T4 & T5: Causal boundary isolation & checkpoint immutability
# ---------------------------------------------------------------------------


def test_t4_and_t5_causal_isolation_and_checkpoint_immutability() -> None:
    ds = _make_grid_dataset(
        rows=10,
        cols=10,
        units=(
            UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),
            UnitSpec("U2", 8, 8, 5.0, 100.0, 2.0, 5.0),
        ),
        horizon_steps=10,
    )
    igns_a = (IgnitionEvent("F_EARLY", 2, 2, 0), IgnitionEvent("F_LATE", 7, 7, 5))
    igns_b = (IgnitionEvent("F_EARLY", 2, 2, 0), IgnitionEvent("F_LATE_ALT", 7, 2, 5))
    igns_none = (IgnitionEvent("F_EARLY", 2, 2, 0),)

    cfg = SimulationConfig(horizon_steps=10, seed=42, enable_agents=True, early_stop=True)
    rh_cfg = RollingHorizonConfig(
        lookahead_steps=4,
        candidate_gen_config=CandidateGenConfig(max_candidates=8),
        retain_step_checkpoints=True,
    )

    res_a = run_rolling_horizon(
        ds,
        ignitions=igns_a,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=rh_cfg,
    )
    res_b = run_rolling_horizon(
        ds,
        ignitions=igns_b,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=rh_cfg,
    )
    res_none = run_rolling_horizon(
        ds,
        ignitions=igns_none,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=rh_cfg,
    )

    # Every decision view strictly CAUSAL_ONLY with stripped pending ignitions and scenario_spec=None
    for dckpt in res_a.retained_decision_checkpoints:
        assert dckpt.causal_mode == CausalMode.CAUSAL_ONLY
        assert dckpt.pending_ignitions_by_step == ()
        assert dckpt.scenario_spec is None
        assert dckpt.history_retained is False
        assert not dckpt.current_state.cell_state.flags.writeable

    # Decisions at steps 0..4 MUST be identical between A and B (different step-5 ignitions),
    # and step 0 must match res_none (no step-5 ignition at all) before res_none extinguishes.
    recs_a_pre5 = [r for r in res_a.step_records if r.step < 5]
    recs_b_pre5 = [r for r in res_b.step_records if r.step < 5]
    recs_n_pre5 = [r for r in res_none.step_records if r.step < 5]
    assert len(recs_a_pre5) == len(recs_b_pre5) == 5
    assert len(recs_n_pre5) == 1
    assert recs_a_pre5[0].decision_full_checkpoint_state_digest == recs_n_pre5[0].decision_full_checkpoint_state_digest
    assert recs_a_pre5[0].selected_candidate_id == recs_n_pre5[0].selected_candidate_id
    assert recs_a_pre5[0].assigned_targets == recs_n_pre5[0].assigned_targets
    for ra, rb in zip(recs_a_pre5, recs_b_pre5):
        assert ra.decision_full_checkpoint_state_digest == rb.decision_full_checkpoint_state_digest
        assert ra.selected_candidate_id == rb.selected_candidate_id
        assert ra.assigned_targets == rb.assigned_targets

    # Factual trajectory A/B STILL activates step-5 ignition and continues past step 5,
    # whereas igns_none extinguished early before/around step 5.
    assert any(r.step >= 5 for r in res_a.step_records)
    assert res_a.simulation_result.metrics.accepted_ignitions == 2
    assert res_b.simulation_result.metrics.accepted_ignitions == 2
    assert res_none.simulation_result.metrics.accepted_ignitions == 1

    # Immutability check on retained factual checkpoints (arrays write-protected).
    for fckpt in res_a.retained_factual_checkpoints:
        assert not fckpt.current_state.cell_state.flags.writeable
        assert not fckpt.ever_ignited_mask.flags.writeable


# ---------------------------------------------------------------------------
# T6: End-of-horizon lookahead clamping
# ---------------------------------------------------------------------------


def test_t6_end_of_horizon_lookahead_clamping() -> None:
    ds = _make_grid_dataset(
        rows=10,
        cols=10,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=10,
    )
    cfg = SimulationConfig(horizon_steps=10, seed=7, enable_agents=True, early_stop=True)
    rh_cfg = RollingHorizonConfig(
        lookahead_steps=6,
        candidate_gen_config=CandidateGenConfig(max_candidates=6),
    )
    # Scheduled ignition at step 9 keeps the factual run active through all 10 steps
    # while early_stop=True keeps counterfactual containment determinable.
    res = run_rolling_horizon(
        ds,
        ignitions=(IgnitionEvent("F0", 5, 5, 0), IgnitionEvent("F_END", 8, 8, 9)),
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=rh_cfg,
    )
    assert len(res.step_records) == 10
    assert [r.effective_lookahead_steps for r in res.step_records] == [
        6, 6, 6, 6, 6, 5, 4, 3, 2, 1
    ]
    assert [r.lookahead_truncated_at_horizon for r in res.step_records] == [
        False, False, False, False, False, True, True, True, True, True
    ]


# ---------------------------------------------------------------------------
# T7: Multi-step adaptation, re-dispatch, and replan stride
# ---------------------------------------------------------------------------


def test_t7_multistep_redispatch_and_replan_stride() -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=12,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=True,
    )
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
    )
    res_m1 = run_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=acfg,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            replan_interval_steps=1,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
        ),
    )
    # Expect multiple steps with active optimization and dispatch decisions after step 0
    assert res_m1.optimization_steps_executed >= 2
    assert any(
        r.step > 0 and r.selected_decisions_count > 0 for r in res_m1.step_records
    )

    # Stride M=2 executes STRIDE_FOLLOW_ON on odd steps
    res_m2 = run_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=acfg,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            replan_interval_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
        ),
    )
    odd_modes = [r.step_mode for r in res_m2.step_records if r.step % 2 == 1]
    assert odd_modes
    assert all(m == RollingHorizonStepMode.STRIDE_FOLLOW_ON for m in odd_modes)


# ---------------------------------------------------------------------------
# T8: Zero-active-fire gap & water-barrier trivial steps
# ---------------------------------------------------------------------------


def test_t8_zero_active_fire_gap_and_water_barrier_trivial() -> None:
    # Delayed ignition at step 3: steps 0..2 have burning_count == 0
    ds_delay = _make_grid_dataset(
        rows=8,
        cols=8,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=8,
    )
    res_delay = run_rolling_horizon(
        ds_delay,
        ignitions=(IgnitionEvent("F_LATE", 4, 4, 3),),
        config=SimulationConfig(horizon_steps=8, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
        ),
    )
    assert [r.step_mode for r in res_delay.step_records[:3]] == [
        RollingHorizonStepMode.NO_ACTIVE_FIRE_IDLE_STEP
    ] * 3
    assert res_delay.step_records[3].step_mode in (
        RollingHorizonStepMode.OPTIMIZED,
        RollingHorizonStepMode.TRIVIAL_SINGLE_CANDIDATE,
    )
    assert res_delay.simulation_result.metrics.accepted_ignitions == 1

    # Disconnected water wall: 1 trivial candidate -> TRIVIAL_SINGLE_CANDIDATE
    wall = tuple((4, c) for c in range(8))
    ds_wall = _make_grid_dataset(
        rows=8,
        cols=8,
        water_cells=wall,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=6,
    )
    res_wall = run_rolling_horizon(
        ds_wall,
        ignitions=(IgnitionEvent("F0", 6, 4, 0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
        ),
    )
    assert res_wall.step_records[0].step_mode == RollingHorizonStepMode.TRIVIAL_SINGLE_CANDIDATE
    assert res_wall.total_rollout_calls_executed == 0


# ---------------------------------------------------------------------------
# T9: Budget-truncation / incomplete-batch error recovery policies
# ---------------------------------------------------------------------------


def test_t9_incomplete_batch_error_and_fallback_policies() -> None:
    ds = _make_grid_dataset(
        rows=10,
        cols=10,
        units=(
            UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),
            UnitSpec("U2", 8, 8, 5.0, 100.0, 2.0, 5.0),
        ),
        horizon_steps=6,
    )
    igns = (IgnitionEvent("F0", 4, 4, 0), IgnitionEvent("F1", 5, 5, 0))
    cfg = SimulationConfig(horizon_steps=6, seed=11, enable_agents=True, early_stop=True)
    # Budget cap of 2 calls forces truncation when >2 candidates are generated
    cgen_cfg = CandidateGenConfig(max_candidates=6)
    eval_cfg = EvaluationConfig(rollout_horizon_steps=3, max_total_rollout_calls=2)

    with pytest.raises(IncompleteBatchRankingError):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=3,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg,
                error_policy=RollingHorizonErrorPolicy.FAIL_CLOSED,
            ),
        )

    res_exp = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=cgen_cfg,
            evaluation_config=eval_cfg,
            error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
        ),
    )
    assert res_exp.fallback_steps_count >= 1
    assert res_exp.step_records[0].step_mode == RollingHorizonStepMode.EXPLORATORY_RANKED
    assert res_exp.step_records[0].used_fallback is True
    assert res_exp.step_records[0].official_ranking_eligible is False

    res_base = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=cgen_cfg,
            evaluation_config=eval_cfg,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
        ),
    )
    assert res_base.fallback_steps_count >= 1
    assert res_base.step_records[0].step_mode == RollingHorizonStepMode.FALLBACK_BASELINE
    assert res_base.step_records[0].used_fallback is True
    assert any("ROLLING_HORIZON_FALLBACK_TO_NEAREST_FEASIBLE" in w for w in res_base.step_records[0].warnings)


# ---------------------------------------------------------------------------
# T10: Deterministic repeatability & identical-conditions baseline comparison
# ---------------------------------------------------------------------------


def test_t10_repeatability_and_identical_conditions_baseline_comparison() -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    assets = AssetDataset(
        dataset_name="test_phase7_3_assets",
        records=(
            AssetRecord(
                asset_id="SYN_HUB",
                asset_type="station",
                name="Synthetic Hub",
                priority_criticality=0.9,
                source_name="test_phase7_3",
                provenance=_prov("assets"),
                row=24,
                col=21,
                buffer_m=100.0,
            ),
        ),
        provenance=_prov("assets"),
    )
    cfg = SimulationConfig(
        horizon_steps=10,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=True,
    )
    rh_cfg = RollingHorizonConfig(
        lookahead_steps=4,
        candidate_gen_config=CandidateGenConfig(max_candidates=6),
    )

    r1 = run_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        assets=assets,
        rolling_config=rh_cfg,
    )
    r2 = run_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        assets=assets,
        rolling_config=rh_cfg,
    )
    _assert_results_identical(r1.simulation_result, r2.simulation_result)
    assert [
        (sr.step, sr.decision_full_checkpoint_state_digest, sr.selected_candidate_id, sr.assigned_targets)
        for sr in r1.step_records
    ] == [
        (sr.step, sr.decision_full_checkpoint_state_digest, sr.selected_candidate_id, sr.assigned_targets)
        for sr in r2.step_records
    ]

    cmp_res: RollingHorizonComparisonResult = compare_baseline_vs_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        assets=assets,
        rolling_config=rh_cfg,
    )
    assert cmp_res.hold_idle_summary.strategy_name == "hold_idle"
    assert cmp_res.nearest_feasible_summary.strategy_name == "nearest_feasible"
    assert cmp_res.rolling_horizon_summary.strategy_name == "rolling_horizon"
    assert cmp_res.rolling_horizon_summary.asset_exposure_status == ASSET_EXPOSURE_EVALUATED
    assert cmp_res.rolling_horizon_summary.burned_area_ha <= cmp_res.hold_idle_summary.burned_area_ha + 1e-9

    # Stochastic CRN comparison using disjoint counterfactual rollout_seeds
    cmp_stoch = compare_baseline_vs_rolling_horizon(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.20),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(
                rollout_horizon_steps=3,
                rollout_seeds=(101, 102),
            ),
        ),
    )
    assert cmp_stoch.step_indexed_crn is True
    assert cmp_stoch.rolling_horizon_result.warnings == ()
    assert any(
        sr.confirmatory_inference is not None for sr in cmp_stoch.rolling_horizon_result.step_records
    )


# ---------------------------------------------------------------------------
# Phase 7.3 audit hardening regressions (DEF-1 through DEF-5) & 72-step stoch
# ---------------------------------------------------------------------------


def test_def1_retain_step_optimization_artifacts_preserves_immutability() -> None:
    ds = _make_grid_dataset(
        rows=10,
        cols=10,
        units=(
            UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),
            UnitSpec("U2", 8, 8, 5.0, 100.0, 2.0, 5.0),
        ),
        horizon_steps=6,
    )
    igns = (IgnitionEvent("F_LATE", 5, 5, 1),)
    cfg = SimulationConfig(horizon_steps=6, seed=19, enable_agents=True, early_stop=True)
    base_kwargs = dict(
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )

    res_off = run_rolling_horizon(
        ds,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
            retain_step_optimization_artifacts=False,
        ),
        **base_kwargs,
    )
    assert res_off.retained_step_artifacts == ()

    res_on = run_rolling_horizon(
        ds,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=3,
            candidate_gen_config=CandidateGenConfig(max_candidates=6),
            retain_step_checkpoints=True,
            retain_step_optimization_artifacts=True,
        ),
        **base_kwargs,
    )
    _assert_results_identical(res_off.simulation_result, res_on.simulation_result)
    assert len(res_on.retained_step_artifacts) == len(res_on.step_records)

    # Step 0 has zero active fire -> None artifacts; at least one later step is evaluated & ranked.
    step0_art = res_on.retained_step_artifacts[0]
    assert isinstance(step0_art, MappingProxyType)
    assert step0_art["step"] == 0
    assert step0_art["candidate_generation"] is None
    assert step0_art["evaluation_batch"] is None
    assert step0_art["ranking_result"] is None

    ranked_arts = [a for a in res_on.retained_step_artifacts if a["ranking_result"] is not None]
    assert ranked_arts
    for art in ranked_arts:
        assert isinstance(art, Mapping)
        assert isinstance(art, MappingProxyType)
        with pytest.raises(TypeError):
            art["step"] = 999  # type: ignore[index]

        cgen = art["candidate_generation"]
        ebatch = art["evaluation_batch"]
        rrank = art["ranking_result"]
        assert isinstance(cgen, CandidateGenerationResult)
        assert isinstance(ebatch, EvaluationBatchResult)
        assert isinstance(rrank, CandidateRankingResult)
        with pytest.raises(FrozenInstanceError):
            cgen.effective_max_candidates = 1  # type: ignore[misc]
        with pytest.raises(TypeError):
            cgen.mandatory_anchor_ids["injected"] = "x"  # type: ignore[index]
        with pytest.raises(TypeError):
            ebatch.mandatory_anchor_status["injected"] = ebatch.records[0].status  # type: ignore[index]
        with pytest.raises(TypeError):
            rrank.mandatory_anchor_candidate_ids["injected"] = "x"  # type: ignore[index]
        with pytest.raises(TypeError):
            rrank.diagnostics["injected"] = "x"  # type: ignore[index]

    # Direct construction with nested mutable containers and Phase 7.1/7.2 frozen dataclasses
    # containing MappingProxyType freezes containers safely without pickling errors.
    sample = ranked_arts[0]
    mutable_nested = {"a": [1, {"b": np.array([1.0, 2.0])}]}
    rebuilt = replace(
        res_on,
        retained_step_artifacts=(
            {
                "step": 0,
                "candidate_generation": sample["candidate_generation"],
                "evaluation_batch": sample["evaluation_batch"],
                "ranking_result": sample["ranking_result"],
                "candidate_spec": sample["candidate_generation"].candidates[0],
                "evaluation_record": sample["evaluation_batch"].records[0],
                "ranked_record": sample["ranking_result"].ranked_candidates[0],
                "factual_checkpoint": res_on.retained_factual_checkpoints[0],
                "decision_checkpoint": res_on.retained_decision_checkpoints[0],
                "extra": mutable_nested,
            },
        ),
    )
    mutable_nested["a"].append("mutated")
    extra_frozen = rebuilt.retained_step_artifacts[0]["extra"]
    assert isinstance(extra_frozen, MappingProxyType)
    assert len(extra_frozen["a"]) == 2
    assert isinstance(extra_frozen["a"], tuple)
    assert not extra_frozen["a"][1]["b"].flags.writeable
    assert isinstance(rebuilt.retained_step_artifacts[0]["factual_checkpoint"], SimulationCheckpoint)
    assert isinstance(rebuilt.retained_step_artifacts[0]["decision_checkpoint"], SimulationCheckpoint)


def test_def2_crn_seed_overlap_warning_resolves_default_seeds() -> None:
    ds = _make_grid_dataset(
        rows=8,
        cols=8,
        units=(
            UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),
            UnitSpec("U2", 6, 6, 5.0, 100.0, 2.0, 5.0),
        ),
        horizon_steps=5,
    )
    igns = (IgnitionEvent("F0", 3, 3, 0),)
    cfg = SimulationConfig(horizon_steps=5, seed=77, enable_agents=True, early_stop=True)

    # 1. evaluation_config=None -> stochastic evaluator defaults to (factual_ckpt.seed,) -> MUST warn.
    res_none = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.2),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=None,
        ),
    )
    assert any("COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_none.warnings)

    # 2. Explicit EvaluationConfig with rollout_seeds=None -> defaults to (factual_ckpt.seed,) -> MUST warn.
    res_default = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.2),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=2, rollout_seeds=None),
        ),
    )
    assert any("COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_default.warnings)

    # 3. Explicit rollout_seeds overlapping factual seed -> MUST warn.
    res_overlap = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.2),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=2, rollout_seeds=(77, 102)),
        ),
    )
    assert any("COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_overlap.warnings)

    # 4. Disjoint rollout_seeds -> MUST NOT warn.
    res_disjoint = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.2),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=2, rollout_seeds=(101, 102)),
        ),
    )
    assert not any("COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_disjoint.warnings)

    # 5. Deterministic physics resolves to (None,) even if step_indexed_crn=True -> MUST NOT warn.
    res_det_none = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=2, rollout_seeds=None),
        ),
    )
    assert not any("COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_det_none.warnings)

    res_det_explicit = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        step_indexed_crn=True,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=2, rollout_seeds=(77,)),
        ),
    )
    assert not any(
        "COUNTERFACTUAL_SEEDS_OVERLAP_FACTUAL_SEED" in w for w in res_det_explicit.warnings
    )


def test_def3_rejects_causal_only_initial_checkpoint_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=12,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=True,
    )
    causal_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=True,
        retain_history=True,
    )
    assert causal_ckpt.causal_mode == CausalMode.CAUSAL_ONLY
    assert causal_ckpt.pending_ignitions_by_step == ()

    rh_cfg = RollingHorizonConfig(
        lookahead_steps=3,
        candidate_gen_config=CandidateGenConfig(max_candidates=4),
    )

    import fireline.optimization.rolling_horizon as rh_mod

    called = {"continue": 0, "prepare": 0}

    def _forbid_continue(*args, **kwargs):
        called["continue"] += 1
        raise AssertionError("continue_simulation_from_checkpoint should not be called")

    def _forbid_prepare(*args, **kwargs):
        called["prepare"] += 1
        raise AssertionError("prepare_stage1_checkpoint should not be called")

    monkeypatch.setattr(rh_mod, "continue_simulation_from_checkpoint", _forbid_continue)
    monkeypatch.setattr(rh_mod, "prepare_stage1_checkpoint", _forbid_prepare)

    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        run_rolling_horizon(ds, initial_checkpoint=causal_ckpt, rolling_config=rh_cfg)

    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        compare_baseline_vs_rolling_horizon(
            ds, initial_checkpoint=causal_ckpt, rolling_config=rh_cfg
        )

    assert called == {"continue": 0, "prepare": 0}

    # Verify shape mismatch in compare_baseline_vs_rolling_horizon also fails before execution.
    small_ds = _make_grid_dataset(rows=6, cols=6, horizon_steps=12)
    factual_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=False,
        retain_history=True,
    )
    with pytest.raises(ValueError, match="shape"):
        compare_baseline_vs_rolling_horizon(
            small_ds, initial_checkpoint=factual_ckpt, rolling_config=rh_cfg
        )
    assert called == {"continue": 0, "prepare": 0}

    # Verify invalid rolling_config type also fails before execution in comparison API.
    with pytest.raises(TypeError, match="RollingHorizonConfig"):
        compare_baseline_vs_rolling_horizon(
            ds, initial_checkpoint=factual_ckpt, rolling_config="invalid"  # type: ignore[arg-type]
        )
    assert called == {"continue": 0, "prepare": 0}

    # Restore real functions and confirm ORACLE_HINDSIGHT_BOUND preserves delayed ignitions
    # and never mutates the shared parent/sibling initial checkpoint.
    monkeypatch.undo()
    digest_before = compute_full_checkpoint_state_digest(factual_ckpt)
    rh_ok = run_rolling_horizon(ds, initial_checkpoint=factual_ckpt, rolling_config=rh_cfg)
    assert compute_full_checkpoint_state_digest(factual_ckpt) == digest_before
    assert rh_ok.simulation_result.metrics.accepted_ignitions == 2
    cmp_ok = compare_baseline_vs_rolling_horizon(
        ds, initial_checkpoint=factual_ckpt, rolling_config=rh_cfg
    )
    assert compute_full_checkpoint_state_digest(factual_ckpt) == digest_before
    assert cmp_ok.initial_full_checkpoint_state_digest == digest_before
    assert cmp_ok.rolling_horizon_result.simulation_result.metrics.accepted_ignitions == 2
    assert cmp_ok.hold_idle_result.metrics.accepted_ignitions == 2
    assert cmp_ok.nearest_feasible_result.metrics.accepted_ignitions == 2


def test_def4_exploratory_fallback_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    import fireline.optimization.rolling_horizon as rh_mod

    ds = _make_grid_dataset(
        rows=10,
        cols=10,
        units=(
            UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),
            UnitSpec("U2", 8, 8, 5.0, 100.0, 2.0, 5.0),
        ),
        horizon_steps=4,
    )
    igns = (IgnitionEvent("F0", 4, 4, 0), IgnitionEvent("F1", 5, 5, 0))
    cfg = SimulationConfig(horizon_steps=4, seed=11, enable_agents=True, early_stop=True)
    cgen_cfg = CandidateGenConfig(max_candidates=6)
    eval_cfg_complete = EvaluationConfig(rollout_horizon_steps=2)
    eval_cfg_budget = EvaluationConfig(rollout_horizon_steps=2, max_total_rollout_calls=2)

    # 1. Incomplete batch + retry raises second IncompleteBatchRankingError ->
    #    FALLBACK_BASELINE reporting the INNER exception message.
    rank_calls: list[bool] = []

    def _incomplete_twice(batch, config=None):
        rank_calls.append(bool(config.require_complete_batch))
        if config.require_complete_batch:
            raise IncompleteBatchRankingError("outer incomplete failure")
        raise IncompleteBatchRankingError("inner incomplete failure")

    monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _incomplete_twice)
    res_inner = run_rolling_horizon(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=2,
            candidate_gen_config=cgen_cfg,
            evaluation_config=eval_cfg_budget,
            error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
        ),
    )
    assert rank_calls[:2] == [True, False]
    assert res_inner.step_records[0].step_mode == RollingHorizonStepMode.FALLBACK_BASELINE
    assert res_inner.step_records[0].used_fallback is True
    assert res_inner.step_records[0].fallback_reason == (
        "IncompleteBatchRankingError: inner incomplete failure"
    )

    # 2. Incomplete batch + retry raises AssetCatalogueMismatchRankingError ->
    #    propagates inner AssetCatalogueMismatchRankingError (no silent baseline downgrade).
    def _incomplete_then_asset_mismatch(batch, config=None):
        if config.require_complete_batch:
            raise IncompleteBatchRankingError("outer incomplete")
        raise AssetCatalogueMismatchRankingError("inner asset mismatch")

    monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _incomplete_then_asset_mismatch)
    with pytest.raises(AssetCatalogueMismatchRankingError, match="inner asset mismatch"):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_budget,
                error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
            ),
        )

    # 3. Incomplete batch + retry raises MandatoryBaselineRankingError ->
    #    propagates inner MandatoryBaselineRankingError (no silent baseline downgrade).
    def _incomplete_then_missing_baseline(batch, config=None):
        if config.require_complete_batch:
            raise IncompleteBatchRankingError("outer incomplete")
        raise MandatoryBaselineRankingError("inner missing anchor")

    monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _incomplete_then_missing_baseline)
    with pytest.raises(MandatoryBaselineRankingError, match="inner missing anchor"):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_budget,
                error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
            ),
        )

    # 4. Direct AssetCatalogueMismatchRankingError / MandatoryBaselineRankingError under
    #    EXPLORATORY_FALLBACK MUST NOT retry and MUST propagate directly.
    for err_cls, msg in (
        (AssetCatalogueMismatchRankingError, "asset catalogue mismatch"),
        (MandatoryBaselineRankingError, "missing mandatory baseline"),
    ):
        calls = {"n": 0}

        def _raise_direct(batch, config=None, _cls=err_cls, _msg=msg, _calls=calls):
            _calls["n"] += 1
            raise _cls(_msg)

        monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _raise_direct)
        with pytest.raises(err_cls, match=msg):
            run_rolling_horizon(
                ds,
                ignitions=igns,
                config=cfg,
                spread_model=PhysicsInformedSpreadModel(),
                rolling_config=RollingHorizonConfig(
                    lookahead_steps=2,
                    candidate_gen_config=cgen_cfg,
                    evaluation_config=eval_cfg_complete,
                    error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
                ),
            )
        assert calls["n"] == 1

        # BASELINE_FALLBACK still falls back to nearest-feasible baseline on those ranking errors.
        res_bf = run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_complete,
                error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            ),
        )
        assert res_bf.step_records[0].step_mode == RollingHorizonStepMode.FALLBACK_BASELINE
        assert res_bf.step_records[0].fallback_reason == f"{err_cls.__name__}: {msg}"

    # 4b. Integrity errors (BatchCompletenessMetadataError) MUST propagate without retry or
    #     baseline fallback under BOTH EXPLORATORY_FALLBACK and BASELINE_FALLBACK, and when raised
    #     from an exploratory retry.
    def _incomplete_then_metadata_error(batch, config=None):
        if config.require_complete_batch:
            raise IncompleteBatchRankingError("outer incomplete")
        raise BatchCompletenessMetadataError("inner metadata corruption")

    monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _incomplete_then_metadata_error)
    with pytest.raises(BatchCompletenessMetadataError, match="inner metadata corruption"):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_budget,
                error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
            ),
        )

    def _raise_metadata_error(batch, config=None):
        raise BatchCompletenessMetadataError("direct metadata corruption")

    monkeypatch.setattr(rh_mod, "rank_evaluated_candidates", _raise_metadata_error)
    for pol in (
        RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
        RollingHorizonErrorPolicy.BASELINE_FALLBACK,
    ):
        with pytest.raises(BatchCompletenessMetadataError, match="direct metadata corruption"):
            run_rolling_horizon(
                ds,
                ignitions=igns,
                config=cfg,
                spread_model=PhysicsInformedSpreadModel(),
                rolling_config=RollingHorizonConfig(
                    lookahead_steps=2,
                    candidate_gen_config=cgen_cfg,
                    evaluation_config=eval_cfg_complete,
                    error_policy=pol,
                ),
            )

    # 5. Real (unmocked) asset catalogue mismatch via mismatched evaluation batch
    #    (both complete batch and incomplete batch).
    monkeypatch.undo()
    real_eval = rh_mod.evaluate_candidates

    def _eval_with_asset_mismatch(*args, **kwargs):
        batch = real_eval(*args, **kwargs)
        return replace(
            batch,
            generation_asset_catalogue_digest="asset_mismatch_test",
            generation_asset_provenance_kind="SYNTHETIC",
            asset_catalogue_matches_generation=False,
        )

    monkeypatch.setattr(rh_mod, "evaluate_candidates", _eval_with_asset_mismatch)
    with pytest.raises(AssetCatalogueMismatchRankingError):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_complete,
                error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
            ),
        )
    with pytest.raises(AssetCatalogueMismatchRankingError):
        run_rolling_horizon(
            ds,
            ignitions=igns,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            rolling_config=RollingHorizonConfig(
                lookahead_steps=2,
                candidate_gen_config=cgen_cfg,
                evaluation_config=eval_cfg_budget,
                error_policy=RollingHorizonErrorPolicy.EXPLORATORY_FALLBACK,
            ),
        )


def test_def5_conflicting_lookahead_configuration_rejected() -> None:
    with pytest.raises(ValueError, match="Conflicting lookahead configuration"):
        RollingHorizonConfig(
            lookahead_steps=4,
            evaluation_config=EvaluationConfig(rollout_horizon_steps=6),
        )

    # Default EvaluationConfig.rollout_horizon_steps is 12, conflicting with lookahead_steps=6.
    with pytest.raises(ValueError, match="12.*6"):
        RollingHorizonConfig(
            lookahead_steps=6,
            evaluation_config=EvaluationConfig(),
        )

    # Default lookahead_steps is 6, conflicting with explicit rollout_horizon_steps=4.
    with pytest.raises(ValueError, match="4.*6"):
        RollingHorizonConfig(
            evaluation_config=EvaluationConfig(rollout_horizon_steps=4),
        )

    # Matching values succeed and still clamp properly at the end of the horizon.
    ds = _make_grid_dataset(
        rows=8,
        cols=8,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=6,
    )
    res = run_rolling_horizon(
        ds,
        ignitions=(IgnitionEvent("F0", 4, 4, 0), IgnitionEvent("F_END", 6, 6, 5)),
        config=SimulationConfig(horizon_steps=6, seed=7, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=4),
        ),
    )
    assert [r.effective_lookahead_steps for r in res.step_records] == [4, 4, 4, 3, 2, 1]
    assert [r.lookahead_truncated_at_horizon for r in res.step_records] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert any("END_OF_HORIZON_LOOKAHEAD_CLAMPED" in w for w in res.step_records[-1].warnings)

    # Horizon shorter than matching lookahead clamps immediately at step 0.
    ds_short = _make_grid_dataset(
        rows=8,
        cols=8,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),),
        horizon_steps=3,
    )
    res_short = run_rolling_horizon(
        ds_short,
        ignitions=(IgnitionEvent("F0", 4, 4, 0), IgnitionEvent("F_END", 6, 6, 2)),
        config=SimulationConfig(horizon_steps=3, seed=7, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=6,
            candidate_gen_config=CandidateGenConfig(max_candidates=4),
            evaluation_config=EvaluationConfig(rollout_horizon_steps=6),
        ),
    )
    assert [r.effective_lookahead_steps for r in res_short.step_records] == [3, 2, 1]
    assert [r.lookahead_truncated_at_horizon for r in res_short.step_records] == [True, True, True]
    assert all(
        any("END_OF_HORIZON_LOOKAHEAD_CLAMPED" in w for w in r.warnings)
        for r in res_short.step_records
    )


@pytest.mark.parametrize("use_crn", [True, False])
def test_full_72_step_split_run_equivalence_stochastic(use_crn: bool) -> None:
    ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))
    cfg = SimulationConfig(
        horizon_steps=72,
        seed=20261219,
        enable_agents=True,
        allow_demonstration_scenarios=True,
        early_stop=True,
    )
    acfg = AgentSystemConfig()
    full = run_simulation(
        ds,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=acfg,
        step_indexed_crn=use_crn,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        agent_config=acfg,
        step_indexed_crn=use_crn,
        causal_only=False,
        retain_history=True,
    )
    while not ckpt.completed and ckpt.next_step_index < ckpt.original_horizon_steps:
        ckpt = advance_checkpoint_one_step(ckpt, ds)
    _assert_results_identical(full, continue_simulation_from_checkpoint(ckpt, ds))

"""Focused tests for FIRELINE Phase 7.2.1 contracts and objective-metric extraction."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from functools import cmp_to_key
from itertools import permutations
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CausalMode,
    CellState,
    CheckpointBoundary,
    CompletionReason,
    DatasetValidationError,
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
    PhysicsInformedSpreadModel,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    SuppressionConfig,
    SuppressionTarget,
    TraversabilityPolicy,
    UnitSpec,
    WeatherSeries,
    build_traversability_grid,
    capture_simulation_checkpoint,
    find_shortest_path,
    run_simulation_from_checkpoint,
)
from fireline.optimization import (
    DEFAULT_OBJECTIVE_FLOAT_TOL,
    LEXICOGRAPHIC_OBJECTIVE_TIERS,
    METRIC_UNITS,
    OBJECTIVE_SCHEMA_VERSION,
    TRAVEL_DISTANCE_EPS_M,
    AssetExposureEvaluationStatus,
    ComparisonContext,
    ContainmentStatus,
    LexicographicObjectiveKey,
    RolloutMetricRecord,
    build_comparison_context,
    build_lexicographic_objective_key,
    canonical_quantize_float,
    compare_objective_keys,
    compute_asset_catalogue_digest,
    compute_grid_identity,
    evaluate_exposed_asset_ids,
    extract_rollout_metrics,
    require_finite_non_negative_float,
    require_non_negative_int,
    validate_objective_keys_comparable,
)


def _prov(name: str, kind: ProvenanceKind = ProvenanceKind.SYNTHETIC) -> LayerProvenance:
    return LayerProvenance(
        kind=kind,
        source_name=name,
        source_identifier=f"test:{name}",
        units="unit",
    )


def _make_dataset(
    rows: int = 8,
    cols: int = 8,
    *,
    cell_size_m: float = 100.0,
    fuel_val: float = 2.0,
    wind_speed: float = 2.0,
    wind_from_deg: float = 270.0,
    landcover_code: int = 30,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
    burnable_overrides: dict[tuple[int, int], int] | None = None,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, float(rows * cell_size_m)),
        step_minutes=10,
        horizon_steps=horizon_steps,
    )
    burn = np.ones((rows, cols), dtype=np.uint8)
    lc = np.full((rows, cols), landcover_code, dtype=np.uint8)
    fuel = np.full((rows, cols), fuel_val, dtype=np.float32)
    moist = np.full((rows, cols), 10.0, dtype=np.float32)
    elev = np.full((rows, cols), 1000.0, dtype=np.float32)
    if burnable_overrides:
        for (r, c), val in burnable_overrides.items():
            burn[r, c] = val
            if val == 0:
                lc[r, c] = 80
                fuel[r, c] = 0.0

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
        dataset_name="test_phase7_2_1",
        dataset_status="SYNTHETIC_TEST_ONLY",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc")),
            "burnable_mask": Layer2D("burnable_mask", burn, "bool", _prov("burn")),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
        },
        weather=weather,
        units=units,
    )


def _make_assets(
    records: tuple[AssetRecord, ...],
    *,
    kind: ProvenanceKind = ProvenanceKind.MEASURED,
    name: str = "test_assets",
) -> AssetDataset:
    return AssetDataset(dataset_name=name, records=records, provenance=_prov(name, kind=kind))


_DEFAULT_TEST_GRID = GridSpec(
    rows=8,
    cols=8,
    cell_size_m=100.0,
    crs="EPSG:32643",
    transform=(100.0, 0.0, 0.0, 0.0, -100.0, 800.0),
    step_minutes=10,
    horizon_steps=12,
)
_DEFAULT_TEST_GRID_ID = compute_grid_identity(_DEFAULT_TEST_GRID)


def _make_record(**overrides) -> RolloutMetricRecord:
    base = dict(
        rollout_new_ignited_cells=2,
        rollout_new_ignited_area_ha=2.0,
        rollout_new_burned_cells=1,
        rollout_new_burned_area_ha=1.0,
        final_active_burning_cells=1,
        final_active_burning_area_ha=1.0,
        final_burned_cells=2,
        final_suppressed_cells=1,
        final_cumulative_affected_cells=4,
        final_cumulative_affected_area_ha=4.0,
        rollout_fuel_consumed_mass_kg=5000.0,
        rollout_capacity_consumed_units=12.0,
        rollout_travel_distance_m=200.0,
        asset_exposure_status=AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE,
        asset_tier_enabled=False,
        pre_checkpoint_exposed_asset_ids=None,
        end_exposed_asset_ids=None,
        newly_exposed_asset_ids=None,
        rollout_new_exposed_assets_count=None,
        rollout_new_exposed_criticality_sum=None,
        contains_synthetic_assets=False,
        verified_real_world_assets=False,
        containment_status=ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
        containment_time_minutes=None,
        containment_is_causal_only=True,
        start_step=1,
        end_step=5,
        start_elapsed_minutes=10,
        end_elapsed_minutes=50,
        rollout_steps_executed=4,
        evaluation_horizon_steps=4,
        early_stop_enabled=True,
        completion_reason=CompletionReason.HORIZON_REACHED,
        causal_mode=CausalMode.CAUSAL_ONLY,
        grid_cell_area_ha=1.0,
        grid_cell_area_m2=10_000.0,
        agents_enabled=True,
        cost_tier_enabled=True,
    )
    base.update(overrides)
    if "comparison_context" not in base:
        has_assets = (
            base["asset_exposure_status"]
            != AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE
        )
        base["comparison_context"] = ComparisonContext(
            checkpoint_digest="ckpt_test_00000001",
            grid_identity=_DEFAULT_TEST_GRID_ID,
            start_step=base["start_step"],
            evaluation_horizon_steps=base["evaluation_horizon_steps"],
            causal_mode=base["causal_mode"],
            asset_catalogue_digest=("assets_test_000001" if has_assets else None),
            asset_provenance_kind=(
                "SYNTHETIC"
                if base["asset_exposure_status"]
                == AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
                else ("MEASURED" if has_assets else "UNAVAILABLE")
            ),
            forbid_synthetic_assets=False,
            objective_schema_version=OBJECTIVE_SCHEMA_VERSION,
        )
    return RolloutMetricRecord(**base)


# ---------------------------------------------------------------------------
# A. Metric correctness
# ---------------------------------------------------------------------------


def test_metrics_scale_with_actual_grid_cell_area_and_separate_fire_states() -> None:
    """50m cells (0.25 ha) must never be hardcoded to 1 ha; BURNING/BURNED/SUPPRESSED kept distinct."""
    units = (
        UnitSpec(
            "U1",
            row=2,
            col=1,
            travel_speed_m_s=5.0,
            suppression_capacity_units=100.0,
            suppression_rate_units_per_min=5.0,
            cooldown_minutes=10.0,
        ),
    )
    ds = _make_dataset(rows=7, cols=7, cell_size_m=50.0, fuel_val=0.8, wind_speed=4.0, units=units)
    assert ds.grid.cell_area_ha == pytest.approx(0.25)
    assert ds.grid.cell_area_m2 == pytest.approx(2500.0)

    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(
            horizon_steps=8,
            enable_agents=True,
            fuel_consumption_rate_kg_m2_per_min=0.05,
        ),
        spread_model=PhysicsInformedSpreadModel(),
    )
    roll = run_simulation_from_checkpoint(
        ckpt, ds, rollout_steps=4, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    rec = extract_rollout_metrics(roll, ckpt, ds.grid, evaluation_horizon_steps=4)

    assert rec.grid_cell_area_ha == pytest.approx(0.25)
    assert rec.grid_cell_area_m2 == pytest.approx(2500.0)
    assert rec.rollout_new_ignited_area_ha == pytest.approx(rec.rollout_new_ignited_cells * 0.25)
    assert rec.rollout_new_burned_area_ha == pytest.approx(rec.rollout_new_burned_cells * 0.25)
    assert rec.final_active_burning_area_ha == pytest.approx(rec.final_active_burning_cells * 0.25)
    assert rec.final_cumulative_affected_cells == (
        rec.final_active_burning_cells + rec.final_burned_cells + rec.final_suppressed_cells
    )
    assert rec.final_cumulative_affected_area_ha == pytest.approx(
        rec.final_cumulative_affected_cells * 0.25
    )
    assert rec.rollout_fuel_consumed_mass_kg == pytest.approx(roll.rollout_fuel_consumed_mass_kg)
    assert rec.fuel_metric_informational_only is True
    assert rec.rollout_capacity_consumed_units == pytest.approx(0.0)
    assert rec.rollout_travel_distance_m == pytest.approx(0.0)
    assert rec.cost_tier_enabled is True


def test_newly_burned_vs_newly_ignited_and_capacity_delta_not_double_subtracted() -> None:
    """Capacity already expended before checkpoint must NOT be subtracted twice."""
    units = (
        UnitSpec(
            "U1",
            row=2,
            col=1,
            travel_speed_m_s=5.0,
            suppression_capacity_units=100.0,
            suppression_rate_units_per_min=1.0,
            cooldown_minutes=10.0,
        ),
    )
    ds = _make_dataset(rows=7, cols=7, fuel_val=1.0, wind_speed=0.0, units=units, horizon_steps=8)
    agent_cfg = AgentSystemConfig(
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )

    class _Step0OnlyPolicy:
        policy_name = "step0_only"

        def plan_dispatch(self, agents, sim_state, dataset, *, step, elapsed_minutes, traversability_policy, required_effort_fn=None):
            if step != 0:
                return DispatchPlan()
            trav = build_traversability_grid(
                dataset,
                policy=traversability_policy,
                active_fire_mask=(sim_state.cell_state == int(CellState.BURNING)),
            )
            rt = find_shortest_path((2, 1), (2, 1), trav, dataset.grid, travel_speed_m_s=5.0)
            assert rt is not None
            return DispatchPlan(
                decisions=(
                    DispatchDecision(
                        "U1",
                        SuppressionTarget("fire:2,2", 2, 2, 2, 1, 100.0, 0, 0.0),
                        rt,
                        0.0,
                        "setup",
                        "SUP_STEP0",
                    ),
                )
            )

    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=1,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=8, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
        dispatch_policy=_Step0OnlyPolicy(),
    )
    # Unit U1 already spent 10.0 capacity during step 0 [0, 10).
    assert ckpt.total_capacity_consumed_units == pytest.approx(10.0)
    roll = run_simulation_from_checkpoint(
        ckpt, ds, rollout_steps=2, override_dispatch_policy=HoldIdleDispatchPolicy()
    )
    # During step 1 [10, 20), remaining 8.0 effort finishes suppression -> rollout delta == 8.0.
    assert roll.rollout_capacity_consumed_units == pytest.approx(8.0)
    assert roll.suppression_capacity_consumed_units == pytest.approx(18.0)

    rec = extract_rollout_metrics(roll, ckpt, ds.grid, evaluation_horizon_steps=2)
    assert rec.rollout_capacity_consumed_units == pytest.approx(8.0)
    assert rec.final_suppressed_cells == 1
    assert rec.final_active_burning_cells == 0
    assert rec.final_burned_cells == 0
    assert rec.rollout_new_burned_cells == 0
    assert rec.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
    assert rec.containment_time_minutes == pytest.approx(10.0)  # step 1 [10, 20) -> 20 - 10 = 10


def test_travel_distance_is_geometric_not_weighted_and_handles_missing_agent_state() -> None:
    """Terrain cost multiplier (1.25) changes speed/weighted cost but NOT geometric metres."""
    units = (
        UnitSpec(
            "U1",
            row=2,
            col=0,
            travel_speed_m_s=5.0,
            suppression_capacity_units=100.0,
            suppression_rate_units_per_min=5.0,
            cooldown_minutes=10.0,
        ),
    )
    ds = _make_dataset(
        rows=7,
        cols=7,
        cell_size_m=100.0,
        fuel_val=2.0,
        wind_speed=0.0,
        landcover_code=10,  # Tree cover -> multiplier 1.25 when terrain costs enabled
        units=units,
    )
    agent_cfg = AgentSystemConfig(
        traversability=TraversabilityPolicy(enable_terrain_cost_multipliers=True),
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=3, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_cfg,
    )
    trav = build_traversability_grid(
        ds,
        policy=agent_cfg.traversability,
        active_fire_mask=(ckpt.current_state.cell_state == int(CellState.BURNING)),
    )
    rt = find_shortest_path((2, 0), (2, 2), trav, ds.grid, travel_speed_m_s=5.0)
    assert rt is not None
    assert rt.total_distance_m == pytest.approx(200.0)
    assert rt.total_weighted_cost_m > rt.total_distance_m  # strictly > 200 due to 1.25 + slope

    plan = DispatchPlan(
        decisions=(
            DispatchDecision(
                "U1",
                SuppressionTarget("fire:2,3", 2, 3, 2, 2, 100.0, 0, 0.0),
                rt,
                0.0,
                "geom",
                "MOVE_200M",
            ),
        )
    )
    roll = run_simulation_from_checkpoint(
        ckpt,
        ds,
        rollout_steps=1,
        forced_first_step_plan=plan,
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    rec = extract_rollout_metrics(roll, ckpt, ds.grid, evaluation_horizon_steps=1)
    assert rec.rollout_travel_distance_m == pytest.approx(200.0)

    # Missing agent state in final_agent_states disables cost tier honestly (None, not 0).
    roll_missing = replace(roll, final_agent_states={})
    rec_missing = extract_rollout_metrics(roll_missing, ckpt, ds.grid, evaluation_horizon_steps=1)
    assert rec_missing.rollout_travel_distance_m is None
    assert rec_missing.cost_tier_enabled is False
    assert any("TRAVEL_DISTANCE_UNAVAILABLE_MISSING_FINAL_AGENT_STATE" in w for w in rec_missing.warnings)

    # Agents disabled -> both capacity and travel distance are None, cost tier disabled.
    ckpt_no_ag = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=3, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    roll_no_ag = run_simulation_from_checkpoint(ckpt_no_ag, ds, rollout_steps=2)
    rec_no_ag = extract_rollout_metrics(roll_no_ag, ckpt_no_ag, ds.grid, evaluation_horizon_steps=2)
    assert rec_no_ag.agents_enabled is False
    assert rec_no_ag.rollout_capacity_consumed_units is None
    assert rec_no_ag.rollout_travel_distance_m is None
    assert rec_no_ag.cost_tier_enabled is False


def test_non_monotonic_burned_state_and_mismatched_area_rejected() -> None:
    ds = _make_dataset(rows=6, cols=6, fuel_val=2.0, wind_speed=0.0)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=1,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False, fuel_consumption_rate_kg_m2_per_min=0.25),
        spread_model=PhysicsInformedSpreadModel(),
    )
    assert ckpt.current_state.burned_count == 1
    roll = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=1)

    # Corrupt final cell_state so a BURNED cell reverts to UNBURNED.
    bad_cs = roll.final_state.cell_state.copy()
    bad_cs[2, 2] = int(CellState.UNBURNED)
    bad_final = replace(roll.final_state, cell_state=bad_cs)
    bad_roll = replace(roll, final_state=bad_final)
    with pytest.raises(ValueError, match="Non-monotonic BURNED"):
        extract_rollout_metrics(bad_roll, ckpt, ds.grid, evaluation_horizon_steps=1)

    # Passing wrong GridSpec cell_size_m catches area mismatch.
    wrong_grid = replace(ds.grid, cell_size_m=50.0, transform=(50.0, 0.0, 0.0, 0.0, -50.0, 300.0))
    with pytest.raises(ValueError, match="inconsistent with"):
        extract_rollout_metrics(roll, ckpt, wrong_grid, evaluation_horizon_steps=1)


# ---------------------------------------------------------------------------
# B. Asset exposure (set-difference semantics & provenance)
# ---------------------------------------------------------------------------


def test_multicell_asset_buffer_not_double_counted_when_second_buffer_cell_ignites() -> None:
    """Asset A_PRE already exposed at (2,2) must NOT be counted as new when (2,3) ignites."""
    ds = _make_dataset(rows=7, cols=9, fuel_val=2.0, wind_speed=8.0, wind_from_deg=270.0)
    # Asset A_PRE centered at (2,2) with buffer 100m covers (2,2) AND (2,3).
    # Asset A_NEW1 centered at (2,4) with buffer 0m covers (2,4) only (not hit at step 0).
    # Asset A_NEW2 centered at (2,5) with buffer 0m covers (2,5) only (criticality 0.85).
    # Asset A_SAFE centered at (6,8) with buffer 0m never exposed.
    measured_prov = _prov("verified_infra", kind=ProvenanceKind.MEASURED)
    assets = AssetDataset(
        dataset_name="verified_assets",
        records=(
            AssetRecord("A_PRE", "station", "Pre-exposed", 0.9, "verified_infra", measured_prov, row=2, col=2, buffer_m=100.0),
            AssetRecord("A_NEW1", "tower", "New 1", 0.2, "verified_infra", measured_prov, row=2, col=4, buffer_m=0.0),
            AssetRecord("A_NEW2", "hospital", "New 2", 0.85, "verified_infra", measured_prov, row=2, col=5, buffer_m=0.0),
            AssetRecord("A_SAFE", "depot", "Safe", 1.0, "verified_infra", measured_prov, row=6, col=8, buffer_m=0.0),
        ),
        provenance=measured_prov,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=10, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    pre_ids = evaluate_exposed_asset_ids(assets, ckpt.ever_ignited_mask, ds.grid)
    assert pre_ids == frozenset({"A_PRE"})

    roll = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=6, assets=assets)
    # Confirm fire actually spread into (2,3) (A_PRE's second buffer cell) AND beyond to (2,4)/(2,5).
    assert bool(roll.ever_ignited_mask[2, 3]) is True
    assert bool(ckpt.ever_ignited_mask[2, 3]) is False

    # Passing diff_mask naively WOULD falsely flag A_PRE!
    diff_mask = roll.ever_ignited_mask & (~ckpt.ever_ignited_mask)
    assert "A_PRE" in evaluate_exposed_asset_ids(assets, diff_mask, ds.grid)

    # Phase 7.2.1 set difference E_end \ E_checkpoint MUST exclude A_PRE!
    rec = extract_rollout_metrics(
        roll,
        ckpt,
        ds.grid,
        assets=assets,
        pre_checkpoint_exposed_assets=pre_ids,
        evaluation_horizon_steps=6,
    )
    assert rec.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED
    assert rec.asset_tier_enabled is True
    assert rec.contains_synthetic_assets is False
    assert rec.verified_real_world_assets is True
    assert rec.pre_checkpoint_exposed_asset_ids == ("A_PRE",)
    assert "A_PRE" in rec.end_exposed_asset_ids  # type: ignore[operator]
    assert "A_PRE" not in rec.newly_exposed_asset_ids  # type: ignore[operator]
    expected_new = tuple(sorted(set(roll.exposed_asset_ids) - {"A_PRE"}))
    assert rec.newly_exposed_asset_ids == expected_new
    assert rec.rollout_new_exposed_assets_count == len(expected_new)
    crit_lookup = {r.asset_id: r.priority_criticality for r in assets.records}
    assert rec.rollout_new_exposed_criticality_sum == pytest.approx(
        sum(crit_lookup[a] for a in expected_new)
    )
    assert any("exposure_threshold_minutes" in lim for lim in rec.limitations)


def test_asset_exposure_unavailable_synthetic_unknown_and_rejection_modes() -> None:
    ds = _make_dataset(rows=6, cols=6, fuel_val=2.0, wind_speed=4.0)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )

    # 1. No assets supplied -> unavailable, tier disabled, metrics None.
    roll_none = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=2)
    rec_none = extract_rollout_metrics(roll_none, ckpt, ds.grid, evaluation_horizon_steps=2)
    assert rec_none.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE
    assert rec_none.asset_tier_enabled is False
    assert rec_none.rollout_new_exposed_assets_count is None
    assert rec_none.rollout_new_exposed_criticality_sum is None
    assert rec_none.verified_real_world_assets is False

    # 2. Synthetic assets permitted (forbid_synthetic_assets=False).
    synth_prov = _prov("synth_assets", kind=ProvenanceKind.SYNTHETIC)
    synth_assets = _make_assets(
        (AssetRecord("AS1", "site", "Synth 1", 0.7, "synth_assets", synth_prov, row=2, col=3, buffer_m=0.0),),
        kind=ProvenanceKind.SYNTHETIC,
    )
    roll_synth = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=3, assets=synth_assets)
    rec_synth = extract_rollout_metrics(
        roll_synth, ckpt, ds.grid, assets=synth_assets, evaluation_horizon_steps=3
    )
    assert rec_synth.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
    assert rec_synth.contains_synthetic_assets is True
    assert rec_synth.verified_real_world_assets is False
    assert any("NOT_REAL_WORLD_PROTECTION" in w for w in rec_synth.warnings)

    # 3. Synthetic assets forbidden -> raise DatasetValidationError by default.
    with pytest.raises(DatasetValidationError, match="synthetic asset dataset"):
        extract_rollout_metrics(
            roll_synth,
            ckpt,
            ds.grid,
            assets=synth_assets,
            forbid_synthetic_assets=True,
            raise_on_rejected_assets=True,
        )

    # 4. Synthetic assets forbidden with raise_on_rejected_assets=False -> ASSET_EXPOSURE_REJECTED.
    rec_rej = extract_rollout_metrics(
        roll_synth,
        ckpt,
        ds.grid,
        assets=synth_assets,
        forbid_synthetic_assets=True,
        raise_on_rejected_assets=False,
        evaluation_horizon_steps=3,
    )
    assert rec_rej.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED
    assert rec_rej.asset_tier_enabled is False
    assert rec_rej.rollout_new_exposed_assets_count is None
    assert rec_rej.rollout_new_exposed_criticality_sum is None
    assert rec_rej.verified_real_world_assets is False

    # 5. UNKNOWN provenance is evaluated but NEVER marked verified real-world.
    unk_prov = _prov("unk_assets", kind=ProvenanceKind.UNKNOWN)
    unk_assets = _make_assets(
        (AssetRecord("AU1", "site", "Unk 1", 0.5, "unk_assets", unk_prov, row=2, col=3, buffer_m=0.0),),
        kind=ProvenanceKind.UNKNOWN,
    )
    roll_unk = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=3, assets=unk_assets)
    rec_unk = extract_rollout_metrics(
        roll_unk, ckpt, ds.grid, assets=unk_assets, evaluation_horizon_steps=3
    )
    assert rec_unk.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED
    assert rec_unk.verified_real_world_assets is False
    assert any("UNKNOWN_PROVENANCE" in w for w in rec_unk.warnings)

    # 6. Passing assets to extract_rollout_metrics when rollout omitted assets raises ValueError.
    with pytest.raises(ValueError, match="asset_exposure_status"):
        extract_rollout_metrics(roll_none, ckpt, ds.grid, assets=synth_assets)


# ---------------------------------------------------------------------------
# C. Containment semantics
# ---------------------------------------------------------------------------


def test_containment_states_relative_time_zero_step_early_stop_and_persisting_front() -> None:
    ds = _make_dataset(rows=7, cols=7, fuel_val=0.8, wind_speed=0.0, horizon_steps=8)

    # 1. Genuine extinction starting at step 1 (10 min), extinguishing at step 2 (20 min) -> T=10.
    ckpt_ext = capture_simulation_checkpoint(
        ds,
        at_step=1,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=3, col=3, step=0),),
        config=SimulationConfig(
            horizon_steps=8,
            enable_agents=False,
            early_stop=True,
            fuel_consumption_rate_kg_m2_per_min=0.05,
        ),
        spread_model=PhysicsInformedSpreadModel(),
        causal_only=True,
    )
    roll_ext = run_simulation_from_checkpoint(ckpt_ext, ds, rollout_steps=5, causal_only=True)
    rec_ext = extract_rollout_metrics(roll_ext, ckpt_ext, ds.grid, evaluation_horizon_steps=5)
    assert rec_ext.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
    assert rec_ext.containment_time_minutes == pytest.approx(
        float(roll_ext.end_elapsed_minutes - ckpt_ext.next_step_index * ds.grid.step_minutes)
    )
    assert rec_ext.containment_is_causal_only is True
    assert any("CAUSAL_CONTAINMENT" in w for w in rec_ext.warnings)

    # Oracle mode marks containment_is_causal_only=False.
    roll_orc = run_simulation_from_checkpoint(ckpt_ext, ds, rollout_steps=5, causal_only=False)
    rec_orc = extract_rollout_metrics(roll_orc, ckpt_ext, ds.grid, evaluation_horizon_steps=5)
    assert rec_orc.containment_is_causal_only is False

    # 2. Zero-step rollout -> NO_ROLLOUT_EXECUTED, NOT rankable.
    roll_zero = run_simulation_from_checkpoint(ckpt_ext, ds, rollout_steps=0)
    rec_zero = extract_rollout_metrics(roll_zero, ckpt_ext, ds.grid, evaluation_horizon_steps=0)
    assert rec_zero.containment_status == ContainmentStatus.NO_ROLLOUT_EXECUTED
    assert rec_zero.containment_time_minutes is None
    assert rec_zero.is_comparable_for_ranking is False
    with pytest.raises(ValueError, match="not comparable"):
        build_lexicographic_objective_key(rec_zero)

    # 3. early_stop=False with burning_cells==0 -> NOT_DETERMINABLE.
    ckpt_no_es = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=3, col=3, step=0),),
        config=SimulationConfig(
            horizon_steps=6,
            enable_agents=False,
            early_stop=False,
            fuel_consumption_rate_kg_m2_per_min=0.1,
        ),
        spread_model=PhysicsInformedSpreadModel(),
    )
    roll_no_es = run_simulation_from_checkpoint(ckpt_no_es, ds, rollout_steps=4)
    assert roll_no_es.burning_cells == 0
    assert roll_no_es.completion_reason == CompletionReason.HORIZON_REACHED
    rec_no_es = extract_rollout_metrics(roll_no_es, ckpt_no_es, ds.grid, evaluation_horizon_steps=4)
    assert rec_no_es.containment_status == ContainmentStatus.NOT_DETERMINABLE
    assert rec_no_es.containment_time_minutes is None
    assert rec_no_es.is_comparable_for_ranking is False

    # 4. Persisting detached front (burning_cells==0 with early_stop=True -> HORIZON_REACHED).
    ds_pf = _make_dataset(rows=6, cols=6, fuel_val=0.45, wind_speed=2.0, wind_from_deg=270.0)
    pf_model = PhysicsInformedSpreadModel(
        PhysicsSpreadParameters(front_persistence_policy=FrontPersistencePolicy.PERSIST_AFTER_LAUNCH)
    )
    ckpt_pf = capture_simulation_checkpoint(
        ds_pf,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(
            horizon_steps=6,
            enable_agents=False,
            early_stop=True,
            fuel_consumption_rate_kg_m2_per_min=0.05,
        ),
        spread_model=pf_model,
    )
    roll_pf = run_simulation_from_checkpoint(ckpt_pf, ds_pf, rollout_steps=1)
    if roll_pf.burning_cells == 0 and roll_pf.completion_reason == CompletionReason.HORIZON_REACHED:
        rec_pf = extract_rollout_metrics(roll_pf, ckpt_pf, ds_pf.grid, evaluation_horizon_steps=1)
        assert rec_pf.containment_status == ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON
        assert any("ZERO_BURNING_CELLS_NOT_EXTINGUISHED" in w for w in rec_pf.warnings)
    else:
        # Synthetic fallback check for the exact state combination when physics parameters evolve differently.
        synth_pf_roll = replace(
            roll_ext,
            burning_cells=0,
            completion_reason=CompletionReason.HORIZON_REACHED,
        )
        rec_pf = extract_rollout_metrics(synth_pf_roll, ckpt_ext, ds.grid, evaluation_horizon_steps=5)
        assert rec_pf.containment_status == ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON
        assert any("ZERO_BURNING_CELLS_NOT_EXTINGUISHED" in w for w in rec_pf.warnings)


# ---------------------------------------------------------------------------
# D. Immutability, validation, and weight-free lexicographic objective
# ---------------------------------------------------------------------------


def test_contracts_immutability_and_strict_numeric_validation() -> None:
    rec = _make_record()
    assert isinstance(METRIC_UNITS, MappingProxyType)
    assert isinstance(rec.metric_units, MappingProxyType)
    assert isinstance(rec.provenance_summary, MappingProxyType)
    with pytest.raises(FrozenInstanceError):
        rec.rollout_new_ignited_area_ha = 99.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        rec.metric_units["x"] = "m"  # type: ignore[index]
    with pytest.raises(TypeError):
        rec.provenance_summary["x"] = "y"  # type: ignore[index]

    for bad_num in (float("nan"), float("inf"), float("-inf"), -1e-6):
        with pytest.raises(ValueError):
            require_finite_non_negative_float(bad_num, "v")
    with pytest.raises(TypeError):
        require_finite_non_negative_float(True, "v")
    with pytest.raises(TypeError):
        require_non_negative_int(False, "i")
    with pytest.raises(TypeError):
        require_non_negative_int(1.5, "i")
    with pytest.raises(ValueError):
        require_non_negative_int(-1, "i")

    # Cross-field guards.
    with pytest.raises(ValueError, match="Zero-step rollout"):
        _make_record(
            rollout_steps_executed=0,
            containment_status=ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=0.0,
        )
    with pytest.raises(ValueError, match="early_stop_enabled=True"):
        _make_record(
            early_stop_enabled=False,
            containment_status=ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=10.0,
        )
    with pytest.raises(ValueError, match="asset_tier_enabled must be False"):
        _make_record(asset_tier_enabled=True)
    with pytest.raises(ValueError, match="ASSET_EXPOSURE_SYNTHETIC"):
        _make_record(
            asset_exposure_status=AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC,
            asset_tier_enabled=True,
            pre_checkpoint_exposed_asset_ids=(),
            end_exposed_asset_ids=("A1",),
            newly_exposed_asset_ids=("A1",),
            rollout_new_exposed_assets_count=1,
            rollout_new_exposed_criticality_sum=0.5,
            contains_synthetic_assets=False,
            verified_real_world_assets=True,
        )


def test_lexicographic_objective_tiers_zero_weights_and_incomparability_guards() -> None:
    assert len(LEXICOGRAPHIC_OBJECTIVE_TIERS) == 5
    for tier in LEXICOGRAPHIC_OBJECTIVE_TIERS:
        assert not hasattr(tier, "weight")
        assert tier.direction == "minimize"

    def _with_assets(crit: float, cnt: int, **kw) -> RolloutMetricRecord:
        ids = tuple(f"A{i}" for i in range(cnt))
        return _make_record(
            asset_exposure_status=AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED,
            asset_tier_enabled=True,
            pre_checkpoint_exposed_asset_ids=(),
            end_exposed_asset_ids=ids,
            newly_exposed_asset_ids=ids,
            rollout_new_exposed_assets_count=cnt,
            rollout_new_exposed_criticality_sum=crit,
            contains_synthetic_assets=False,
            verified_real_world_assets=True,
            **kw,
        )

    # Tier 1: Lower criticality wins even with larger fire spread.
    k_crit_low = build_lexicographic_objective_key(_with_assets(0.2, 1, rollout_new_ignited_cells=5, rollout_new_ignited_area_ha=5.0))
    k_crit_hi = build_lexicographic_objective_key(_with_assets(0.8, 1, rollout_new_ignited_cells=1, rollout_new_ignited_area_ha=1.0))
    assert compare_objective_keys(k_crit_low, k_crit_hi) == -1

    # Tier 1 tie-break: asset count.
    k_cnt1 = build_lexicographic_objective_key(_with_assets(0.8, 1))
    k_cnt2 = build_lexicographic_objective_key(_with_assets(0.8, 2))
    assert compare_objective_keys(k_cnt1, k_cnt2) == -1

    # Tier 2: Smaller newly ignited area wins over faster containment.
    k_spread_small = build_lexicographic_objective_key(
        _make_record(
            rollout_new_ignited_area_ha=1.0,
            containment_status=ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=None,
        )
    )
    k_spread_big = build_lexicographic_objective_key(
        _make_record(
            rollout_new_ignited_area_ha=2.0,
            containment_status=ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=10.0,
            completion_reason=CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE,
        )
    )
    assert compare_objective_keys(k_spread_small, k_spread_big) == -1

    # Tier 3: Contained beats uncontained, then faster containment time wins.
    k_cont_fast = build_lexicographic_objective_key(
        _make_record(
            containment_status=ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=10.0,
            completion_reason=CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE,
        )
    )
    k_cont_slow = build_lexicographic_objective_key(
        _make_record(
            containment_status=ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            containment_time_minutes=20.0,
            completion_reason=CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE,
        )
    )
    k_uncont = build_lexicographic_objective_key(_make_record())
    assert compare_objective_keys(k_cont_fast, k_uncont) == -1
    assert compare_objective_keys(k_cont_fast, k_cont_slow) == -1

    # Tier 4: Smaller residual active BURNING area wins.
    k_act_0 = build_lexicographic_objective_key(
        _make_record(
            final_active_burning_cells=0,
            final_active_burning_area_ha=0.0,
            final_burned_cells=3,
        )
    )
    k_act_1 = build_lexicographic_objective_key(
        _make_record(
            final_active_burning_cells=1,
            final_active_burning_area_ha=1.0,
            final_burned_cells=2,
        )
    )
    assert compare_objective_keys(k_act_0, k_act_1) == -1

    # Tier 5: Capacity then travel distance; fuel consumption does NOT affect ranking!
    k_cap_low = build_lexicographic_objective_key(
        _make_record(rollout_capacity_consumed_units=10.0, rollout_fuel_consumed_mass_kg=99999.0)
    )
    k_cap_hi = build_lexicographic_objective_key(
        _make_record(rollout_capacity_consumed_units=15.0, rollout_fuel_consumed_mass_kg=10.0)
    )
    assert compare_objective_keys(k_cap_low, k_cap_hi) == -1

    k_dist_low = build_lexicographic_objective_key(_make_record(rollout_travel_distance_m=100.0))
    k_dist_hi = build_lexicographic_objective_key(_make_record(rollout_travel_distance_m=200.0))
    assert compare_objective_keys(k_dist_low, k_dist_hi) == -1

    # Fuel-only difference is strictly a tie (informational metric).
    k_fuel_a = build_lexicographic_objective_key(_make_record(rollout_fuel_consumed_mass_kg=100.0))
    k_fuel_b = build_lexicographic_objective_key(_make_record(rollout_fuel_consumed_mass_kg=9000.0))
    assert compare_objective_keys(k_fuel_a, k_fuel_b) == 0
    assert k_fuel_a.as_comparison_tuple() == k_fuel_b.as_comparison_tuple()

    # Incomparability guards.
    k_no_asset = build_lexicographic_objective_key(_make_record())
    with pytest.raises(ValueError, match="asset_catalogue_digest mismatch"):
        validate_objective_keys_comparable(k_crit_low, k_no_asset)

    # Disabling asset tier explicitly allows consistent comparison across matching asset contexts.
    k_disabled_a = build_lexicographic_objective_key(
        _with_assets(0.8, 1), include_asset_tier=False
    )
    k_disabled_b = build_lexicographic_objective_key(
        _with_assets(0.2, 3), include_asset_tier=False
    )
    assert isinstance(k_disabled_a, LexicographicObjectiveKey)
    assert compare_objective_keys(k_disabled_a, k_disabled_b) == 0

    # Mixing enabled vs disabled asset tier on the SAME context raises ValueError.
    with pytest.raises(ValueError, match="asset_tier_enabled mismatch"):
        validate_objective_keys_comparable(k_crit_low, k_disabled_a)

    # Mixing with-assets context (even with Tier 1 disabled) and no-assets context is rejected.
    with pytest.raises(ValueError, match="asset_catalogue_digest mismatch"):
        validate_objective_keys_comparable(k_disabled_a, k_no_asset)

    with pytest.raises(ValueError, match="evaluation_horizon_steps mismatch"):
        compare_objective_keys(
            k_no_asset,
            build_lexicographic_objective_key(_make_record(evaluation_horizon_steps=6)),
        )
    with pytest.raises(ValueError, match="causal_mode mismatch"):
        compare_objective_keys(
            k_no_asset,
            build_lexicographic_objective_key(_make_record(causal_mode=CausalMode.ORACLE_HINDSIGHT_BOUND)),
        )
    with pytest.raises(ValueError, match="start_step mismatch"):
        compare_objective_keys(
            k_no_asset,
            build_lexicographic_objective_key(_make_record(start_step=2, end_step=6, start_elapsed_minutes=20, end_elapsed_minutes=60)),
        )
    with pytest.raises(ValueError, match="cost_tier_enabled mismatch"):
        compare_objective_keys(
            k_no_asset,
            build_lexicographic_objective_key(_make_record(cost_tier_enabled=False, rollout_capacity_consumed_units=None, rollout_travel_distance_m=None)),
        )
    with pytest.raises(ValueError, match="grid_cell_area_ha mismatch"):
        compare_objective_keys(
            k_no_asset,
            build_lexicographic_objective_key(_make_record(grid_cell_area_ha=0.25, grid_cell_area_m2=2500.0)),
        )
    # Cannot force asset tier on unavailable record.
    with pytest.raises(ValueError, match="Cannot enable asset tier"):
        build_lexicographic_objective_key(_make_record(), include_asset_tier=True)


# ---------------------------------------------------------------------------
# E. Phase 7.2.1.1 hardening regression tests
# ---------------------------------------------------------------------------


def test_transitive_quantized_objective_comparison() -> None:
    """A=0, B=0.75*tol, C=1.5*tol must satisfy strict transitivity across all permutations."""
    tol = DEFAULT_OBJECTIVE_FLOAT_TOL  # 1e-9
    k_a = build_lexicographic_objective_key(_make_record(rollout_capacity_consumed_units=0.0))
    k_b = build_lexicographic_objective_key(_make_record(rollout_capacity_consumed_units=0.75 * tol))
    k_c = build_lexicographic_objective_key(_make_record(rollout_capacity_consumed_units=1.5 * tol))

    # Stored values remain exact and unrounded.
    assert k_b.rollout_capacity_consumed_units == 0.75 * tol
    assert k_c.rollout_capacity_consumed_units == 1.5 * tol
    assert k_a.as_comparison_tuple() != k_b.as_comparison_tuple()

    # Quantized lattice: q(0)=0, q(0.75*tol)=1, q(1.5*tol)=2 -> A < B < C (strictly transitive).
    assert canonical_quantize_float(0.0, tol) == 0
    assert canonical_quantize_float(0.75 * tol, tol) == 1
    assert canonical_quantize_float(1.5 * tol, tol) == 2

    def _check_triple(x: LexicographicObjectiveKey, y: LexicographicObjectiveKey, z: LexicographicObjectiveKey, t: float) -> None:
        cxy = compare_objective_keys(x, y, float_tol=t)
        cyz = compare_objective_keys(y, z, float_tol=t)
        cxz = compare_objective_keys(x, z, float_tol=t)
        # Antisymmetry and reflexivity
        assert compare_objective_keys(x, x, float_tol=t) == 0
        assert compare_objective_keys(y, x, float_tol=t) == -cxy
        # Transitivity of == and <
        if cxy == 0 and cyz == 0:
            assert cxz == 0
        elif cxy <= 0 and cyz <= 0 and (cxy < 0 or cyz < 0):
            assert cxz == -1

    for t_val in (tol, 0.0):
        for perm in permutations((k_a, k_b, k_c)):
            _check_triple(perm[0], perm[1], perm[2], t_val)
            ordered = sorted(perm, key=cmp_to_key(lambda l, r: compare_objective_keys(l, r, float_tol=t_val)))
            assert [k.rollout_capacity_consumed_units for k in ordered] == [0.0, 0.75 * tol, 1.5 * tol]

    # Case where A and B quantize into the same bucket (0.0 and 0.4*tol) while C is in bucket 1 (0.8*tol).
    k_b2 = build_lexicographic_objective_key(_make_record(rollout_capacity_consumed_units=0.4 * tol))
    k_c2 = build_lexicographic_objective_key(_make_record(rollout_capacity_consumed_units=0.8 * tol))
    assert compare_objective_keys(k_a, k_b2, float_tol=tol) == 0
    assert compare_objective_keys(k_b2, k_c2, float_tol=tol) == -1
    assert compare_objective_keys(k_a, k_c2, float_tol=tol) == -1

    # Classic float64 summation dust ties identically under canonical quantization.
    k_sum = build_lexicographic_objective_key(_make_record(rollout_travel_distance_m=0.1 + 0.2))
    k_exact = build_lexicographic_objective_key(_make_record(rollout_travel_distance_m=0.3))
    assert k_sum.rollout_travel_distance_m != k_exact.rollout_travel_distance_m
    assert compare_objective_keys(k_sum, k_exact, float_tol=tol) == 0
    assert k_sum.as_comparison_tuple(float_tol=tol) == k_exact.as_comparison_tuple(float_tol=tol)


def test_comparison_context_rejects_mismatched_state_grid_assets_policy_horizon_schema() -> None:
    """Candidates from distinct checkpoints, grids, asset catalogues, policies, horizons, or schemas fail."""
    g_base = _DEFAULT_TEST_GRID
    g_shifted = replace(g_base, transform=(100.0, 0.0, 500.0, 0.0, -100.0, 800.0))  # same cell_area_ha!
    g_shape = replace(g_base, rows=6, cols=6, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 600.0))
    g_crs = replace(g_base, crs="EPSG:32644")
    assert g_base.cell_area_ha == g_shifted.cell_area_ha == g_shape.cell_area_ha == g_crs.cell_area_ha
    assert len({compute_grid_identity(g) for g in (g_base, g_shifted, g_shape, g_crs)}) == 4

    prov_m = _prov("infra", kind=ProvenanceKind.MEASURED)
    assets_a = _make_assets(
        (AssetRecord("A1", "station", "S1", 0.5, "infra", prov_m, row=1, col=1, buffer_m=0.0),),
        kind=ProvenanceKind.MEASURED,
    )
    assets_b = _make_assets(
        (AssetRecord("A1", "station", "S1", 0.9, "infra", prov_m, row=1, col=1, buffer_m=0.0),),
        kind=ProvenanceKind.MEASURED,
    )
    assert compute_asset_catalogue_digest(assets_a) != compute_asset_catalogue_digest(assets_b)

    base_ctx = ComparisonContext(
        checkpoint_digest="ckpt_aaa",
        grid_identity=compute_grid_identity(g_base),
        start_step=1,
        evaluation_horizon_steps=4,
        causal_mode=CausalMode.CAUSAL_ONLY,
        asset_catalogue_digest=compute_asset_catalogue_digest(assets_a),
        asset_provenance_kind="MEASURED",
        forbid_synthetic_assets=False,
        objective_schema_version=OBJECTIVE_SCHEMA_VERSION,
    )
    assert isinstance(base_ctx.context_id, str) and base_ctx.context_id.startswith("ctx_")
    with pytest.raises(FrozenInstanceError):
        base_ctx.checkpoint_digest = "tampered"  # type: ignore[misc]

    def _asset_key(ctx: ComparisonContext, **rec_kw) -> LexicographicObjectiveKey:
        return build_lexicographic_objective_key(
            _make_record(
                asset_exposure_status=AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED,
                asset_tier_enabled=True,
                pre_checkpoint_exposed_asset_ids=(),
                end_exposed_asset_ids=(),
                newly_exposed_asset_ids=(),
                rollout_new_exposed_assets_count=0,
                rollout_new_exposed_criticality_sum=0.0,
                contains_synthetic_assets=False,
                verified_real_world_assets=True,
                comparison_context=ctx,
                **rec_kw,
            )
        )

    k_base = _asset_key(base_ctx)

    # 1. Different checkpoint state digest.
    with pytest.raises(ValueError, match="checkpoint_digest mismatch"):
        compare_objective_keys(k_base, _asset_key(replace(base_ctx, checkpoint_digest="ckpt_bbb")))

    # 2. Different grid identities despite identical cell_area_ha.
    for g_other in (g_shifted, g_shape, g_crs):
        with pytest.raises(ValueError, match="grid_identity mismatch"):
            compare_objective_keys(
                k_base,
                _asset_key(replace(base_ctx, grid_identity=compute_grid_identity(g_other))),
            )

    # 3. Different asset catalogues.
    with pytest.raises(ValueError, match="asset_catalogue_digest mismatch"):
        compare_objective_keys(
            k_base,
            _asset_key(replace(base_ctx, asset_catalogue_digest=compute_asset_catalogue_digest(assets_b))),
        )

    # 4. Different synthetic-asset policies.
    with pytest.raises(ValueError, match="forbid_synthetic_assets policy mismatch"):
        compare_objective_keys(k_base, _asset_key(replace(base_ctx, forbid_synthetic_assets=True)))

    # 5. Different asset provenance kinds.
    with pytest.raises(ValueError, match="asset_provenance_kind mismatch"):
        compare_objective_keys(k_base, _asset_key(replace(base_ctx, asset_provenance_kind="SYNTHETIC")))

    # 6. Different evaluation horizons.
    with pytest.raises(ValueError, match="evaluation_horizon_steps mismatch"):
        compare_objective_keys(
            k_base,
            _asset_key(replace(base_ctx, evaluation_horizon_steps=6), evaluation_horizon_steps=6),
        )

    # 7. Different objective schema version.
    with pytest.raises(ValueError, match="objective_schema_version mismatch"):
        compare_objective_keys(
            k_base, _asset_key(replace(base_ctx, objective_schema_version="phase7_2_1_lex_v2"))
        )

    # 8. Real checkpoint pair: distinct checkpoint states reject cross-comparison.
    ds = _make_dataset(rows=7, cols=7, fuel_val=2.0, wind_speed=2.0)
    ck1 = capture_simulation_checkpoint(
        ds, at_step=0, boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=2, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    ck2 = capture_simulation_checkpoint(
        ds, at_step=0, boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=3, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    r1 = run_simulation_from_checkpoint(ck1, ds, rollout_steps=2)
    r2 = run_simulation_from_checkpoint(ck2, ds, rollout_steps=2)
    k1 = build_lexicographic_objective_key(extract_rollout_metrics(r1, ck1, ds.grid, evaluation_horizon_steps=2))
    k2 = build_lexicographic_objective_key(extract_rollout_metrics(r2, ck2, ds.grid, evaluation_horizon_steps=2))
    assert k1.comparison_context.checkpoint_digest != k2.comparison_context.checkpoint_digest
    with pytest.raises(ValueError, match="checkpoint_digest mismatch"):
        compare_objective_keys(k1, k2)

    # Supplying mismatched comparison_context to extract_rollout_metrics is rejected.
    with pytest.raises(ValueError, match="comparison_context does not match"):
        extract_rollout_metrics(
            r1, ck1, ds.grid, evaluation_horizon_steps=2,
            comparison_context=build_comparison_context(ck2, ds.grid, evaluation_horizon_steps=2),
        )


def test_travel_distance_identity_and_negative_regression_guards() -> None:
    """Reject negative regressions beyond eps, extra/mismatched unit IDs, and missing units when required."""
    units = (
        UnitSpec("U1", row=2, col=0, travel_speed_m_s=5.0, suppression_capacity_units=100.0, suppression_rate_units_per_min=5.0, cooldown_minutes=10.0),
    )
    ds = _make_dataset(rows=7, cols=7, fuel_val=2.0, wind_speed=0.0, units=units)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F0", row=2, col=3, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
    )
    trav = build_traversability_grid(ds, active_fire_mask=(ckpt.current_state.cell_state == int(CellState.BURNING)))
    rt = find_shortest_path((2, 0), (2, 2), trav, ds.grid, travel_speed_m_s=5.0)
    assert rt is not None
    roll = run_simulation_from_checkpoint(
        ckpt, ds, rollout_steps=1,
        forced_first_step_plan=DispatchPlan(
            decisions=(DispatchDecision("U1", SuppressionTarget("fire:2,3", 2, 3, 2, 2, 100.0, 0, 0.0), rt, 0.0, "t", "go"),)
        ),
        override_dispatch_policy=HoldIdleDispatchPolicy(),
    )
    # Give checkpoint a baseline travel distance of 100.0 m by cloning state cleanly.
    start_u = ckpt.controller_snapshot.states["U1"]
    end_u = roll.final_agent_states["U1"]
    ckpt_100 = replace(
        ckpt,
        controller_snapshot=ckpt.controller_snapshot.clone(retain_history=False, freeze_buffers=False),
    )
    ckpt_100.controller_snapshot.states["U1"] = replace(start_u, accumulated_travel_distance_m=100.0)

    # 1. Negative regression beyond TRAVEL_DISTANCE_EPS_M (100.0 -> 99.999) MUST raise ValueError.
    roll_reg = replace(roll, final_agent_states={"U1": replace(end_u, accumulated_travel_distance_m=100.0 - 1e-3)})
    with pytest.raises(ValueError, match="Non-monotonic accumulated_travel_distance_m regression"):
        extract_rollout_metrics(roll_reg, ckpt_100, ds.grid, evaluation_horizon_steps=1)

    # 2. Sub-eps negative floating noise (-0.5 * TRAVEL_DISTANCE_EPS_M) snaps cleanly to 0.0 with warning.
    roll_noise = replace(
        roll,
        final_agent_states={"U1": replace(end_u, accumulated_travel_distance_m=100.0 - 0.5 * TRAVEL_DISTANCE_EPS_M)},
    )
    rec_noise = extract_rollout_metrics(roll_noise, ckpt_100, ds.grid, evaluation_horizon_steps=1)
    assert rec_noise.rollout_travel_distance_m == 0.0
    assert any("TRAVEL_DISTANCE_SUB_EPS_NOISE_SNAPPED" in w for w in rec_noise.warnings)

    # 3. Unexpected extra unit ID in final_agent_states raises ValueError.
    roll_extra = replace(roll, final_agent_states={"U1": end_u, "U_GHOST": replace(end_u, unit_id="U_GHOST")})
    with pytest.raises(ValueError, match="unexpected unit ID"):
        extract_rollout_metrics(roll_extra, ckpt, ds.grid, evaluation_horizon_steps=1)

    # 4. Internal unit_id mismatch (key != state.unit_id) raises ValueError.
    roll_mismatch = replace(roll, final_agent_states={"U1": replace(end_u, unit_id="WRONG_ID")})
    with pytest.raises(ValueError, match="Final agent unit identity mismatch"):
        extract_rollout_metrics(roll_mismatch, ckpt, ds.grid, evaluation_horizon_steps=1)

    # 5. Missing unit state raises when require_cost_tier=True.
    roll_missing = replace(roll, final_agent_states={})
    with pytest.raises(ValueError, match="require_cost_tier=True failed"):
        extract_rollout_metrics(roll_missing, ckpt, ds.grid, evaluation_horizon_steps=1, require_cost_tier=True)

    # 6. Agents disabled raises when require_cost_tier=True.
    ckpt_no_ag = capture_simulation_checkpoint(
        ds, at_step=0, boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F0", row=2, col=3, step=0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    roll_no_ag = run_simulation_from_checkpoint(ckpt_no_ag, ds, rollout_steps=1)
    with pytest.raises(ValueError, match="require_cost_tier=True cannot be satisfied"):
        extract_rollout_metrics(roll_no_ag, ckpt_no_ag, ds.grid, evaluation_horizon_steps=1, require_cost_tier=True)


def test_non_rankable_containment_rejected_directly_and_in_comparison() -> None:
    """NO_ROLLOUT_EXECUTED and NOT_DETERMINABLE cannot enter objective ranking through any path."""
    rec_valid = _make_record()
    k_valid = build_lexicographic_objective_key(rec_valid)

    for bad_status in (
        ContainmentStatus.NO_ROLLOUT_EXECUTED,
        ContainmentStatus.NOT_DETERMINABLE,
    ):
        rec_bad = _make_record(
            rollout_steps_executed=0 if bad_status == ContainmentStatus.NO_ROLLOUT_EXECUTED else 4,
            containment_status=bad_status,
            containment_time_minutes=None,
        )
        assert rec_bad.is_comparable_for_ranking is False
        with pytest.raises(ValueError, match="not comparable"):
            build_lexicographic_objective_key(rec_bad)
        with pytest.raises(ValueError, match="Cannot construct rankable"):
            LexicographicObjectiveKey(
                asset_tier_enabled=False,
                cost_tier_enabled=True,
                newly_exposed_criticality_sum=None,
                newly_exposed_assets_count=None,
                rollout_new_ignited_area_ha=1.0,
                containment_status=bad_status,
                containment_rank=1,
                containment_time_minutes=None,
                final_active_burning_area_ha=0.0,
                rollout_capacity_consumed_units=0.0,
                rollout_travel_distance_m=0.0,
                evaluation_horizon_steps=4,
                start_step=1,
                causal_mode=CausalMode.CAUSAL_ONLY,
                grid_cell_area_ha=1.0,
                comparison_context=rec_valid.comparison_context,
            )
        with pytest.raises(TypeError, match="LexicographicObjectiveKey"):
            compare_objective_keys(k_valid, rec_bad)  # type: ignore[arg-type]

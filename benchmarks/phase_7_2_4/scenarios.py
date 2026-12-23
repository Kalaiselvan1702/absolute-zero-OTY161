"""Reusable synthetic benchmark scenario builders for FIRELINE Phase 7.2.4.

All scenarios reuse existing canonical dataset loaders (`load_dev_dataset`),
controlled synthetic scenario utilities, and established Phase 7.1 / 7.2 test
fixtures. No physics equations or calibration parameters are modified or invented.
All synthetic fixtures are explicitly provenance-tagged as SYNTHETIC and do not
represent calibrated Ooty/Nilgiris wildfire observations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from fireline import (
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CheckpointBoundary,
    DatasetLoadConfig,
    DispatchConfig,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationCheckpoint,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    capture_simulation_checkpoint,
    load_dev_dataset,
)
from fireline.optimization import CandidateGenConfig
from fireline.simulation.controlled_scenarios import (
    apply_controlled_layer_override,
    build_controlled_base_dataset,
)


def _synth_prov(name: str, units: str = "unit") -> LayerProvenance:
    return LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=name,
        source_identifier=f"benchmark_phase_7_2_4:{name}",
        units=units,
        limitations="Synthetic benchmark fixture — NOT measured environmental or asset data.",
    )


def _build_synthetic_grid_dataset(
    *,
    dataset_name: str,
    rows: int,
    cols: int,
    fuel_val: float = 2.0,
    moisture_val: float = 10.0,
    wind_speed: float = 1.0,
    wind_from_deg: float = 270.0,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
    water_cells: set[tuple[int, int]] | None = None,
) -> FirelineDataset:
    """Build a synthetic grid dataset reusing `build_controlled_base_dataset`."""
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
        step_minutes=10,
        horizon_steps=horizon_steps,
    )
    ds = build_controlled_base_dataset(
        grid=grid,
        dataset_name=dataset_name,
        elevation_m=1000.0,
        fuel_load_kg_m2=fuel_val,
        fuel_moisture_pct=moisture_val,
        wind_speed_m_s=wind_speed,
        wind_direction_from_deg=wind_from_deg,
    )
    lc_arr = np.full(grid.shape, 30, dtype=np.uint8)
    burn_arr = ds.layers["burnable_mask"].data.copy()
    fuel_arr = ds.layers["fuel_load_kg_m2"].data.copy()
    if water_cells:
        for r, c in water_cells:
            burn_arr[r, c] = 0
            lc_arr[r, c] = 80
            fuel_arr[r, c] = 0.0
    ds = apply_controlled_layer_override(
        ds,
        "burnable_mask",
        burn_arr,
        reason="Apply synthetic water-barrier burnable mask",
        is_categorical=True,
    )
    ds = apply_controlled_layer_override(
        ds,
        "fuel_load_kg_m2",
        fuel_arr,
        reason="Zero fuel on synthetic water-barrier cells",
    )
    new_layers = dict(ds.layers)
    new_layers["landcover_code"] = Layer2D(
        name="landcover_code",
        data=lc_arr,
        units="code",
        provenance=_synth_prov(f"{dataset_name}_landcover", units="code"),
        is_categorical=True,
    )
    return replace(ds, dataset_name=dataset_name, layers=new_layers, units=units)


@dataclass(frozen=True)
class BenchmarkScenarioSpec:
    """Immutable specification of one Phase 7.2.4 benchmark scenario."""

    scenario_key: str
    title: str
    description: str
    provenance_note: str
    grid_shape: tuple[int, int]
    spread_model_kind: str
    dataset: FirelineDataset
    checkpoint: SimulationCheckpoint
    candidate_gen_config: CandidateGenConfig
    rollout_horizon_steps: int
    assets: AssetDataset | None = None
    expected_properties: dict[str, Any] | None = None


def build_benchmark_scenarios() -> dict[str, BenchmarkScenarioSpec]:
    """Construct the canonical dictionary of Phase 7.2.4 synthetic benchmark scenarios."""
    scenarios: dict[str, BenchmarkScenarioSpec] = {}

    dev_ds = load_dev_dataset(config=DatasetLoadConfig(include_corrected_demo_scenarios=True))

    # 1. Standard 64x64 dev dataset: S01_SINGLE_IGNITION (step 0, small target set, deterministic)
    ck_s01 = capture_simulation_checkpoint(
        dev_ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(
            horizon_steps=20,
            seed=20261219,
            enable_agents=True,
            early_stop=True,
        ),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        ),
    )
    scenarios["dev64_s01_single_ignition"] = BenchmarkScenarioSpec(
        scenario_key="dev64_s01_single_ignition",
        title="Dev 64x64 S01 Single Ignition (Deterministic Physics)",
        description=(
            "Bundled synthetic 64x64 development dataset under S01_SINGLE_IGNITION at step 0 "
            "with PhysicsInformedSpreadModel and water-corridor partition (West U01/U03, East U02/U04)."
        ),
        provenance_note="SYNTHETIC development dataset (data/fireline_dev_64x64.npz); NOT real Ooty data.",
        grid_shape=dev_ds.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=dev_ds,
        checkpoint=ck_s01,
        candidate_gen_config=CandidateGenConfig(max_targets=8, max_candidates=12),
        rollout_horizon_steps=6,
        expected_properties={"burning_targets": 1, "water_partitioned": True},
    )

    # 2. Standard 64x64 dev dataset: S04_MULTI_IGNITION_CORRECTED_DEMO at step 6 (deterministic + synthetic assets)
    # Place synthetic assets just ahead of the step-6 fire front so neither is pre-exposed at the
    # checkpoint, while unmitigated spread exposes them during the 6-step rollout (exercising Tier 1).
    s04_assets = AssetDataset(
        dataset_name="bench_s04_synthetic_assets",
        records=(
            AssetRecord(
                asset_id="SYN_ASSET_WEST",
                asset_type="settlement",
                name="Synthetic West Settlement",
                priority_criticality=0.80,
                source_name="phase_7_2_4_benchmark",
                provenance=_synth_prov("bench_s04_assets"),
                row=24,
                col=21,
                buffer_m=100.0,
            ),
            AssetRecord(
                asset_id="SYN_ASSET_EAST",
                asset_type="station",
                name="Synthetic East Station",
                priority_criticality=0.60,
                source_name="phase_7_2_4_benchmark",
                provenance=_synth_prov("bench_s04_assets"),
                row=43,
                col=44,
                buffer_m=100.0,
            ),
        ),
        provenance=_synth_prov("bench_s04_assets"),
    )
    ck_s04_det = capture_simulation_checkpoint(
        dev_ds,
        at_step=6,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=SimulationConfig(
            horizon_steps=20,
            seed=20261219,
            enable_agents=True,
            allow_demonstration_scenarios=True,
            early_stop=True,
        ),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        ),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    scenarios["dev64_s04_multi_ignition_det"] = BenchmarkScenarioSpec(
        scenario_key="dev64_s04_multi_ignition_det",
        title="Dev 64x64 S04 Multi-Ignition Step 6 (Deterministic Physics + Synthetic Assets)",
        description=(
            "Bundled synthetic 64x64 dev dataset under S04_MULTI_IGNITION_CORRECTED_DEMO captured at "
            "step 6 (5+ burning targets across water corridor) with synthetic AssetDataset exercising Tier 1."
        ),
        provenance_note="SYNTHETIC development dataset + SYNTHETIC AssetDataset; NOT real Ooty data.",
        grid_shape=dev_ds.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=dev_ds,
        checkpoint=ck_s04_det,
        candidate_gen_config=CandidateGenConfig(max_targets=8, max_candidates=12),
        rollout_horizon_steps=6,
        assets=s04_assets,
        expected_properties={
            "multi_ignition": True,
            "asset_tier_enabled": True,
            "pre_checkpoint_exposed_assets": 0,
        },
    )

    # 3. Standard 64x64 dev dataset: S04_MULTI_IGNITION_CORRECTED_DEMO at step 6 (Stochastic + verified CRN)
    ck_s04_stoch = capture_simulation_checkpoint(
        dev_ds,
        at_step=6,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        scenario="S04_MULTI_IGNITION_CORRECTED_DEMO",
        config=SimulationConfig(
            horizon_steps=20,
            seed=20261219,
            enable_agents=True,
            allow_demonstration_scenarios=True,
            early_stop=True,
        ),
        spread_model=StochasticNeighborBaselineSpread(0.25),
        step_indexed_crn=True,
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        ),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    scenarios["dev64_s04_multi_ignition_stoch"] = BenchmarkScenarioSpec(
        scenario_key="dev64_s04_multi_ignition_stoch",
        title="Dev 64x64 S04 Multi-Ignition Step 6 (StochasticNeighborBaselineSpread + Step-Indexed CRN)",
        description=(
            "Bundled synthetic 64x64 dev dataset under S04_MULTI_IGNITION_CORRECTED_DEMO at step 6 "
            "using StochasticNeighborBaselineSpread(p=0.25) with verified step_indexed_crn=True."
        ),
        provenance_note="SYNTHETIC development dataset + baseline stochastic spread; NOT calibrated physics.",
        grid_shape=dev_ds.grid.shape,
        spread_model_kind="StochasticNeighborBaselineSpread",
        dataset=dev_ds,
        checkpoint=ck_s04_stoch,
        candidate_gen_config=CandidateGenConfig(max_targets=8, max_candidates=6),
        rollout_horizon_steps=6,
        expected_properties={"step_indexed_crn": True, "multi_ignition": True},
    )

    # 4. Existing 64x64 8-unit / 40-burning-target stress fixture (water walls + isolated island U8)
    rows_s, cols_s = 64, 64
    water_stress = (
        {(32, c) for c in range(cols_s)}
        | {(r, 32) for r in range(rows_s)}
        | {(10, c) for c in range(11)}
        | {(r, 10) for r in range(11)}
    )
    units_stress = (
        UnitSpec("U1", 16, 16, 5.0, 120.0, 2.5, 10.0),
        UnitSpec("U2", 24, 24, 5.5, 120.0, 2.5, 10.0),
        UnitSpec("U3", 16, 48, 5.0, 120.0, 2.5, 10.0),
        UnitSpec("U4", 24, 42, 6.0, 120.0, 2.5, 10.0),
        UnitSpec("U5", 48, 16, 4.5, 120.0, 2.5, 10.0),
        UnitSpec("U6", 42, 24, 5.2, 120.0, 2.5, 10.0),
        UnitSpec("U7", 48, 48, 5.8, 120.0, 2.5, 10.0),
        UnitSpec("U8", 4, 4, 5.0, 120.0, 2.5, 10.0),
    )
    igs_stress: list[IgnitionEvent] = []
    idx = 0
    for qr, qc in ((12, 12), (12, 36), (36, 12), (36, 36)):
        for dr, dc in (
            (2, 2),
            (2, 7),
            (2, 12),
            (2, 17),
            (7, 2),
            (7, 17),
            (12, 2),
            (12, 17),
            (17, 7),
            (17, 12),
        ):
            r_i, c_i = qr + dr, qc + dc
            igs_stress.append(IgnitionEvent(f"F{idx:02d}", r_i, c_i, 0))
            idx += 1
    ds_stress = _build_synthetic_grid_dataset(
        dataset_name="stress_64x64_8u_40t",
        rows=rows_s,
        cols=cols_s,
        fuel_val=2.0,
        wind_speed=1.0,
        units=units_stress,
        horizon_steps=8,
        water_cells=water_stress,
    )
    ck_stress = capture_simulation_checkpoint(
        ds_stress,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=tuple(igs_stress),
        config=SimulationConfig(horizon_steps=8, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=3),
        ),
    )
    scenarios["stress64_8u_40t_disconnected"] = BenchmarkScenarioSpec(
        scenario_key="stress64_8u_40t_disconnected",
        title="Stress 64x64 8 Units / 40 Burning Targets (4-Quadrant Water Walls + Isolated Island U8)",
        description=(
            "Established Phase 7.2.2 stress fixture: 64x64 grid partitioned by cross water walls "
            "into 4 disconnected quadrants plus isolated island unit U8 and 40 active burning targets."
        ),
        provenance_note="SYNTHETIC Phase 7.2.2 stress fixture; NOT real wildfire data.",
        grid_shape=ds_stress.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=ds_stress,
        checkpoint=ck_stress,
        candidate_gen_config=CandidateGenConfig(
            max_targets=8,
            max_candidates=16,
            beam_width=6,
            exact_enum_cap=256,
            max_engagement_cells_per_pair=2,
            max_coalitions_per_target=4,
            max_variants_per_tactical_assignment=2,
        ),
        rollout_horizon_steps=4,
        expected_properties={"burning_targets": 40, "isolated_unit": "U8"},
    )

    # 5. Multi-unit cooperative suppression fixture (2 units required before natural burnout)
    u_coop = (
        UnitSpec("U1", 5, 4, 10.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 5, 6, 10.0, 50.0, 1.0, 5.0),
    )
    ds_coop = _build_synthetic_grid_dataset(
        dataset_name="coop_2u_burnout_threshold",
        rows=10,
        cols=10,
        fuel_val=0.6,
        wind_speed=0.0,
        units=u_coop,
        horizon_steps=10,
    )
    ck_coop = capture_simulation_checkpoint(
        ds_coop,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F1", 5, 5, 0),),
        config=SimulationConfig(
            horizon_steps=10,
            enable_agents=True,
            fuel_consumption_rate_kg_m2_per_min=0.05,
            early_stop=True,
        ),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=AgentSystemConfig(
            dispatch=DispatchConfig(
                allow_multi_unit_same_target=True,
                max_units_per_target=2,
                require_full_suppression_capacity=False,
            ),
            suppression=SuppressionConfig(base_effort_threshold_units=18.0),
        ),
    )
    scenarios["coop_2u_burnout_threshold"] = BenchmarkScenarioSpec(
        scenario_key="coop_2u_burnout_threshold",
        title="Cooperative 2-Unit Suppression Before Burnout (10x10 Synthetic)",
        description=(
            "Established Phase 7.2.2 cooperative fixture: single unit supplies ~11.8 effort < 18.0 "
            "before 12-min burnout; 2-unit coalition reaches >= 18.0 and suppresses target."
        ),
        provenance_note="SYNTHETIC Phase 7.2.2 cooperative suppression fixture.",
        grid_shape=ds_coop.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=ds_coop,
        checkpoint=ck_coop,
        candidate_gen_config=CandidateGenConfig(max_candidates=24),
        rollout_horizon_steps=6,
        expected_properties={"requires_cooperative_suppression": True},
    )

    # 6. Disconnected water-barrier / no-feasible-target case
    wall = {(5, c) for c in range(10)}
    ds_wall = _build_synthetic_grid_dataset(
        dataset_name="water_barrier_no_feasible_target",
        rows=10,
        cols=10,
        fuel_val=2.0,
        wind_speed=0.0,
        units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0),),
        horizon_steps=10,
        water_cells=wall,
    )
    ck_wall = capture_simulation_checkpoint(
        ds_wall,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F1", 8, 5, 0),),
        config=SimulationConfig(horizon_steps=10, enable_agents=True, early_stop=True),
        spread_model=PhysicsInformedSpreadModel(),
    )
    scenarios["water_barrier_no_feasible_target"] = BenchmarkScenarioSpec(
        scenario_key="water_barrier_no_feasible_target",
        title="Water Barrier Disconnected / No Feasible Target (10x10 Synthetic)",
        description=(
            "Established Phase 7.2.2/7.2.3.1 disconnected fixture: full row-5 water wall isolates "
            "unit U1 from burning target (8, 5); yields TRIVIAL_EMPTY_ONLY and merged anchors."
        ),
        provenance_note="SYNTHETIC disconnected water-barrier fixture.",
        grid_shape=ds_wall.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=ds_wall,
        checkpoint=ck_wall,
        candidate_gen_config=CandidateGenConfig(max_candidates=8),
        rollout_horizon_steps=4,
        expected_properties={"reachable_pairs": 0, "anchors_merged": True},
    )

    # 7. Zero-fire / no-ignition case on 64x64 dev grid (early_stop=False so STAGE1 checkpoint exists)
    ck_nofire = capture_simulation_checkpoint(
        dev_ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(),
        config=SimulationConfig(horizon_steps=12, seed=20261219, enable_agents=True, early_stop=False),
        spread_model=PhysicsInformedSpreadModel(),
    )
    scenarios["zero_fire_no_ignitions"] = BenchmarkScenarioSpec(
        scenario_key="zero_fire_no_ignitions",
        title="Dev 64x64 Zero-Fire / No Ignitions (early_stop=False)",
        description=(
            "Bundled synthetic 64x64 dev dataset with ignitions=() and early_stop=False: "
            "yields 0 burning targets, TRIVIAL_EMPTY_ONLY candidate generation, NOT_DETERMINABLE "
            "containment in evaluation, and fail-closed IncompleteBatchRankingError in ranking."
        ),
        provenance_note="SYNTHETIC development dataset with zero ignitions.",
        grid_shape=dev_ds.grid.shape,
        spread_model_kind="PhysicsInformedSpreadModel",
        dataset=dev_ds,
        checkpoint=ck_nofire,
        candidate_gen_config=CandidateGenConfig(max_candidates=8),
        rollout_horizon_steps=4,
        expected_properties={"total_burning_targets": 0, "early_stop": False},
    )

    return scenarios

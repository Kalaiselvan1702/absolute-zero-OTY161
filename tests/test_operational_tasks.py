"""Focused unit tests for Phase 7 operational task generation and fire-front analysis."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    CheckpointBoundary,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    OperationalTaskCategory,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    SimulationEvent,
    SimulationEventType,
    SuppressionTarget,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    capture_simulation_checkpoint,
    estimate_incident_resource_demand,
)
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.optimization.extinction_contracts import (
    ExtendedTaskRole,
    OperationalTaskPlan,
)
from fireline.optimization.operational_tasks import (
    OperationalTaskConfig,
    build_operational_task_plan,
)
from fireline.optimization.resource_demand import OperationalTaskSpec
from fireline.optimization.strategic import (
    StrategicContainmentAssessment,
    StrategicPlanConfig,
    StrategicTargetCorridor,
    assess_strategic_containment,
)
from fireline.prediction.assets import AssetDataset, AssetRecord


def _make_dataset(
    rows: int = 20,
    cols: int = 20,
    *,
    landcover: np.ndarray | None = None,
    fuel_kg_m2: float = 2.5,
    moisture_pct: float = 10.0,
    wind_speed_m_s: float = 8.0,
    wind_from_deg: float = 270.0,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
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
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="op_task_test", units="class")
    lc = (
        np.full((rows, cols), 10, dtype=np.int32)
        if landcover is None
        else np.asarray(landcover, dtype=np.int32)
    )
    bm = np.where((lc == WATER_LANDCOVER_CODE) | (lc == 50) | (lc == 60) | (lc == 70), 0, 1).astype(
        np.uint8
    )
    fl = np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    fm = np.full((rows, cols), float(moisture_pct), dtype=np.float32)
    el = np.full((rows, cols), 1500.0, dtype=np.float32)
    canopy = np.where(lc == 10, 0.85, np.where(bm == 1, 0.25, 0.0)).astype(np.float32)

    recs = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 29.0,
            "relative_humidity_pct": 28.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "TEST",
        }
        for s in range(horizon_steps + 1)
    ]
    weather = WeatherSeries(records=pd.DataFrame(recs), step_minutes=10, provenance=prov)
    return FirelineDataset(
        dataset_name="synthetic_op_tasks_test",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", el, "m", prov),
            "landcover_code": Layer2D("landcover_code", lc, "code", prov, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", prov, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "%", prov),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", canopy, "fraction", prov),
        },
        weather=weather,
        units=units,
    )


def _capture_causal_stage1(
    ds: FirelineDataset,
    ignitions: list[IgnitionEvent],
    *,
    enable_spotting: bool = False,
):
    cfg = SimulationConfig(
        horizon_steps=ds.grid.horizon_steps,
        step_minutes=10,
        seed=17,
        enable_agents=True,
    )
    return capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ignitions,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=enable_spotting),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
        enable_agents=True,
        units=ds.units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        causal_only=True,
    )


def _ign(row: int, col: int, idx: int = 0) -> IgnitionEvent:
    return IgnitionEvent(event_id=f"ign_{idx}_{row}_{col}", row=row, col=col, step=0)


def _set_cell_states(ckpt, *, burning: list[tuple[int, int]] = (), burned: list[tuple[int, int]] = (), suppressed: list[tuple[int, int]] = ()):
    cs = ckpt.current_state.cell_state.copy()
    cs[cs == int(CellState.BURNING)] = int(CellState.UNBURNED)
    for r, c in burning:
        cs[r, c] = int(CellState.BURNING)
    for r, c in burned:
        cs[r, c] = int(CellState.BURNED)
    for r, c in suppressed:
        cs[r, c] = int(CellState.SUPPRESSED)
    cs.setflags(write=False)
    new_state = replace(ckpt.current_state, cell_state=cs)
    return replace(ckpt, current_state=new_state)


def test_zero_burning_cells_returns_empty_plan() -> None:
    unit = UnitSpec("u1", 2, 2, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(12, 12, units=(unit,))
    ckpt = _capture_causal_stage1(ds, [_ign(6, 6)])
    ckpt_clear = _set_cell_states(ckpt, burning=[], suppressed=[(6, 6)])

    demand = estimate_incident_resource_demand(ckpt_clear, ds)
    plan = build_operational_task_plan(ckpt_clear, ds, demand_assessment=demand)

    assert isinstance(plan, OperationalTaskPlan)
    assert plan.sectors == ()
    assert plan.tasks == ()
    assert plan.rejected_targets == ()
    assert plan.water_separated_front_count == 0
    assert plan.spotting_front_count == 0
    assert plan.chokepoint_cells == ()


def test_diagonal_water_corner_splits_surface_fronts_and_crew_access() -> None:
    lc = np.full((14, 14), 10, dtype=np.int32)
    # Create an anti-diagonal river completely splitting NW and SE banks,
    # while (5,5) and (6,6) touch diagonally across water corners (5,6) and (6,5).
    for k in range(14):
        lc[k, 13 - k] = WATER_LANDCOVER_CODE
    lc[5, 6] = WATER_LANDCOVER_CODE
    lc[6, 5] = WATER_LANDCOVER_CODE
    # Ensure NW bank (5,5) and SE bank (6,6) are on strictly separate sides of the river.
    lc[7, 6] = WATER_LANDCOVER_CODE
    lc[8, 5] = WATER_LANDCOVER_CODE
    # Diagonal river: (r, 11-r) for r in 0..11 plus corner-pinching neighbors.
    lc2 = np.full((14, 14), 10, dtype=np.int32)
    for r in range(14):
        c = 11 - r
        if 0 <= c < 14:
            lc2[r, c] = WATER_LANDCOVER_CODE
        if 0 <= c + 1 < 14:
            lc2[r, c + 1] = WATER_LANDCOVER_CODE
    # Make (5,5) burnable on NW bank and (6,6) burnable on SE bank with pinched corners (5,6) & (6,5) water.
    lc2[5, 5] = 10
    lc2[6, 6] = 10
    lc2[5, 6] = WATER_LANDCOVER_CODE
    lc2[6, 5] = WATER_LANDCOVER_CODE

    u_nw = UnitSpec("u_nw", 2, 2, 3.5, 90.0, 1.8, 10.0)
    u_se = UnitSpec("u_se", 11, 11, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(14, 14, landcover=lc2, units=(u_nw, u_se))
    ckpt = _capture_causal_stage1(ds, [_ign(5, 5, 0), _ign(6, 6, 1)])

    demand = estimate_incident_resource_demand(ckpt, ds)
    plan = build_operational_task_plan(ckpt, ds, demand_assessment=demand)

    by_cell = {t.fire_cell: t for t in plan.tasks}
    assert (5, 5) in by_cell and (6, 6) in by_cell
    t_nw = by_cell[(5, 5)]
    t_se = by_cell[(6, 6)]

    # Diagonal water corners (5,6) and (6,5) must prevent merging (5,5) and (6,6) into one front.
    assert t_nw.surface_spread_component_id != t_se.surface_spread_component_id
    assert plan.water_separated_front_count == 2
    # Crew access components must also be strictly disjoint across the river.
    assert t_nw.crew_access_component_ids
    assert t_se.crew_access_component_ids
    assert set(t_nw.crew_access_component_ids).isdisjoint(set(t_se.crew_access_component_ids))


def test_dynamic_sector_partitioning_adapts_to_front_geometry_and_wind_shift() -> None:
    # 1. Small front (< 4 cells) -> single dynamic sector, no hardcoded WEST/EAST.
    u1 = UnitSpec("u1", 2, 2, 3.5, 90.0, 1.8, 10.0)
    ds_small = _make_dataset(16, 16, wind_speed_m_s=9.0, wind_from_deg=270.0, units=(u1,))
    ckpt_small = _capture_causal_stage1(ds_small, [_ign(8, 8)])
    demand_small = estimate_incident_resource_demand(ckpt_small, ds_small)
    plan_small = build_operational_task_plan(ckpt_small, ds_small, demand_assessment=demand_small)
    assert len(plan_small.sectors) == 1
    assert "WEST" not in plan_small.sectors[0].sector_id.upper()
    assert "EAST" not in plan_small.sectors[0].sector_id.upper()

    # 2. Larger ring front (>= 12 cells) under West wind (270 deg -> blowing East (+col)).
    ring = [
        (6, 7), (6, 8), (6, 9),
        (7, 6), (7, 10),
        (8, 6), (8, 10),
        (9, 6), (9, 10),
        (10, 7), (10, 8), (10, 9),
    ]
    ds_west = _make_dataset(18, 18, wind_speed_m_s=10.0, wind_from_deg=270.0, units=(u1,))
    ckpt_west = _set_cell_states(
        _capture_causal_stage1(ds_west, [_ign(8, 8)]),
        burning=ring,
    )
    demand_west = estimate_incident_resource_demand(ckpt_west, ds_west)
    plan_west = build_operational_task_plan(ckpt_west, ds_west, demand_assessment=demand_west)

    assert len(plan_west.sectors) >= 4
    for sec in plan_west.sectors:
        assert "WEST" not in sec.sector_id.upper() and "EAST" not in sec.sector_id.upper()

    roles_west = {t.fire_cell: t.role for t in plan_west.tasks}
    assert roles_west[(8, 10)] == ExtendedTaskRole.HEAD_FIRE
    assert roles_west[(8, 6)] == ExtendedTaskRole.REAR_FIRE
    assert roles_west[(6, 8)] == ExtendedTaskRole.LEFT_FLANK
    assert roles_west[(10, 8)] == ExtendedTaskRole.RIGHT_FLANK

    # 3. Shift wind to South (180 deg -> blowing North (-row)); sectors & roles must re-orient.
    ds_south = _make_dataset(18, 18, wind_speed_m_s=10.0, wind_from_deg=180.0, units=(u1,))
    ckpt_south = _set_cell_states(
        _capture_causal_stage1(ds_south, [_ign(8, 8)]),
        burning=ring,
    )
    demand_south = estimate_incident_resource_demand(ckpt_south, ds_south)
    plan_south = build_operational_task_plan(ckpt_south, ds_south, demand_assessment=demand_south)

    roles_south = {t.fire_cell: t.role for t in plan_south.tasks}
    assert roles_south[(6, 8)] == ExtendedTaskRole.HEAD_FIRE
    assert roles_south[(10, 8)] == ExtendedTaskRole.REAR_FIRE
    assert roles_south[(8, 6)] == ExtendedTaskRole.LEFT_FLANK
    assert roles_south[(8, 10)] == ExtendedTaskRole.RIGHT_FLANK


def test_extended_roles_and_strategic_asset_reuse() -> None:
    lc = np.full((18, 18), 10, dtype=np.int32)
    # Narrow burnable chokepoint corridor at row 9, col 10 bordered by water at (8,10) & (10,10)
    lc[8, 10] = WATER_LANDCOVER_CODE
    lc[10, 10] = WATER_LANDCOVER_CODE

    u1 = UnitSpec("u1", 2, 2, 3.5, 120.0, 2.0, 10.0)
    ds = _make_dataset(18, 18, landcover=lc, wind_speed_m_s=8.0, wind_from_deg=270.0, units=(u1,))

    # Build a 3x3 filled burning block around (9,8) so center (9,8) is interior RESIDUAL_FIRE,
    # chokepoint (9,10) connects through, plus secondary separate front at (3,14) and spot at (14,14).
    burning = [
        (8, 7), (8, 8), (8, 9),
        (9, 7), (9, 8), (9, 9), (9, 10),
        (10, 7), (10, 8), (10, 9),
        (3, 14), (3, 15),
        (14, 14),
    ]
    ckpt0 = _capture_causal_stage1(ds, [_ign(9, 8)])
    spot_ev = SimulationEvent(
        step=0,
        elapsed_minutes=0.0,
        event_type=SimulationEventType.SPOT_IGNITION,
        row=14,
        col=14,
    )
    ckpt = _set_cell_states(ckpt0, burning=burning)
    ckpt = replace(ckpt, simulation_events=ckpt.simulation_events + (spot_ev,))

    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="asset_test", units="crit")
    assets = AssetDataset(
        dataset_name="test_assets",
        records=(
            AssetRecord(
                asset_id="substation_1",
                asset_type="INFRASTRUCTURE",
                name="Substation",
                priority_criticality=0.95,
                source_name="asset_test",
                provenance=prov,
                row=9,
                col=12,
                buffer_m=150.0,
            ),
        ),
        provenance=prov,
    )
    strat = assess_strategic_containment(
        ckpt, ds, assets=assets, config=StrategicPlanConfig(strategic_horizon_steps=6)
    )
    demand = estimate_incident_resource_demand(
        ckpt, ds, assets=assets, strategic_assessment=strat
    )
    plan = build_operational_task_plan(
        ckpt,
        ds,
        demand_assessment=demand,
        strategic_assessment=strat,
        assets=assets,
    )

    by_cell = {t.fire_cell: t for t in plan.tasks}
    assert by_cell[(9, 8)].role == ExtendedTaskRole.RESIDUAL_FIRE
    assert by_cell[(14, 14)].role == ExtendedTaskRole.ISOLATED_SPOT_FIRE
    # Secondary front (3,14) has no asset/spot/chokepoint and is disconnected from primary front.
    assert by_cell[(3, 14)].role in {ExtendedTaskRole.SEPARATE_FRONT, ExtendedTaskRole.HEAD_FIRE}
    assert by_cell[(3, 15)].role in {ExtendedTaskRole.SEPARATE_FRONT, ExtendedTaskRole.HEAD_FIRE}
    assert ExtendedTaskRole.SEPARATE_FRONT in {by_cell[(3, 14)].role, by_cell[(3, 15)].role}
    # Asset-threatened cell near (9,12) should get VULNERABLE_ASSET_PROTECTION if buffered onto it,
    # or at least chokepoint/corridor roles appear when strategic assessment flags them.
    if strat.chokepoint_cells:
        assert set(plan.chokepoint_cells) == set(
            c for c in strat.chokepoint_cells if c in by_cell
        )
    # Put an asset directly adjacent to (8,9) -> must trigger VULNERABLE_ASSET_PROTECTION.
    assets_direct = AssetDataset(
        dataset_name="test_assets_direct",
        records=(
            AssetRecord(
                asset_id="tower_1",
                asset_type="INFRASTRUCTURE",
                name="Tower",
                priority_criticality=0.95,
                source_name="asset_test",
                provenance=prov,
                row=8,
                col=9,
                buffer_m=50.0,
            ),
        ),
        provenance=prov,
    )
    demand2 = estimate_incident_resource_demand(
        ckpt, ds, assets=assets_direct, strategic_assessment=strat
    )
    plan2 = build_operational_task_plan(
        ckpt, ds, demand_assessment=demand2, strategic_assessment=strat, assets=assets_direct
    )
    by_cell2 = {t.fire_cell: t for t in plan2.tasks}
    assert by_cell2[(8, 9)].role == ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION


def test_spotting_reachability_distinguished_from_surface_and_crew_connectivity() -> None:
    lc = np.full((18, 18), 10, dtype=np.int32)
    # 1-cell wide river at col 9 separating west forest from east grassland.
    lc[:, 9] = WATER_LANDCOVER_CODE
    lc[:, 10:] = 30  # dry grassland downwind

    u_west = UnitSpec("u_west", 8, 2, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(
        18,
        18,
        landcover=lc,
        fuel_kg_m2=3.2,
        moisture_pct=8.0,
        wind_speed_m_s=14.0,
        wind_from_deg=270.0,
        units=(u_west,),
    )

    # Spotting enabled -> downwind risk across river must be > 0 while surface/crew stay separated.
    ckpt_spot = _capture_causal_stage1(ds, [_ign(8, 8)], enable_spotting=True)
    demand_spot = estimate_incident_resource_demand(ckpt_spot, ds)
    plan_spot = build_operational_task_plan(ckpt_spot, ds, demand_assessment=demand_spot)

    t_spot = plan_spot.tasks[0]
    assert t_spot.spotting_reachable_risk > 0.0
    assert plan_spot.sectors[0].spot_reachability_exposed is True
    assert t_spot.crew_access_component_ids  # west bank accessible

    # Spotting disabled -> spotting_reachable_risk == 0.0.
    ckpt_nospot = _capture_causal_stage1(ds, [_ign(8, 8)], enable_spotting=False)
    demand_nospot = estimate_incident_resource_demand(ckpt_nospot, ds)
    plan_nospot = build_operational_task_plan(ckpt_nospot, ds, demand_assessment=demand_nospot)
    assert plan_nospot.tasks[0].spotting_reachable_risk == 0.0
    assert plan_nospot.sectors[0].spot_reachability_exposed is False


def test_rejects_water_burned_suppressed_and_deduplicates_targets() -> None:
    lc = np.full((14, 14), 10, dtype=np.int32)
    lc[3, 3] = WATER_LANDCOVER_CODE
    lc[4, 4] = 50  # built-up non-burnable
    u1 = UnitSpec("u1", 1, 1, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(14, 14, landcover=lc, units=(u1,))

    ckpt0 = _capture_causal_stage1(ds, [_ign(7, 7)])
    ckpt = _set_cell_states(
        ckpt0,
        burning=[(7, 7), (7, 8)],
        burned=[(5, 5)],
        suppressed=[(6, 6)],
    )
    # Mark (7, 8) as already committed on u1.
    ctrl = ckpt.controller_snapshot
    assert ctrl is not None
    u1_committed = replace(
        ctrl.states["u1"],
        status=UnitStatus.DISPATCHED,
        assigned_target=SuppressionTarget(
            target_id="target_r7_c8",
            fire_row=7,
            fire_col=8,
            engagement_row=6,
            engagement_col=8,
            engagement_distance_m=100.0,
            assigned_step=0,
            assigned_at_minutes=0.0,
        ),
    )
    ctrl_committed = ctrl.clone(freeze_buffers=False)
    ctrl_committed.states["u1"] = u1_committed
    ckpt = replace(ckpt, controller_snapshot=ctrl_committed)

    base_demand = estimate_incident_resource_demand(ckpt, ds)
    valid_spec = [t for t in base_demand.tasks if t.fire_cell == (7, 7)][0]

    def _clone_spec(fc: tuple[int, int], prio: float = 5.0) -> OperationalTaskSpec:
        return replace(valid_spec, task_id=f"task_r{fc[0]}_c{fc[1]}", fire_cell=fc, priority_score=prio)

    corrupted_tasks = (
        _clone_spec((3, 3)),    # water
        _clone_spec((4, 4)),    # built-up non-burnable
        _clone_spec((5, 5)),    # already burned
        _clone_spec((6, 6)),    # already suppressed
        _clone_spec((2, 2)),    # unburned
        _clone_spec((7, 8)),    # already committed
        _clone_spec((7, 7), prio=2.0),  # duplicate lower prio
        _clone_spec((7, 7), prio=9.0),  # duplicate higher prio
    )
    demand_corrupted = replace(base_demand, tasks=corrupted_tasks)
    plan = build_operational_task_plan(ckpt, ds, demand_assessment=demand_corrupted)

    assert len(plan.tasks) == 1
    assert plan.tasks[0].fire_cell == (7, 7)
    assert plan.tasks[0].base_task.priority_score == 9.0

    rej_map = {}
    for fc, rsn in plan.rejected_targets:
        rej_map.setdefault(fc, []).append(rsn)
    assert "NON_FLAMMABLE_WATER_CELL" in rej_map[(3, 3)]
    assert "NON_BURNABLE_CELL" in rej_map[(4, 4)]
    assert "ALREADY_BURNED_CELL" in rej_map[(5, 5)]
    assert "ALREADY_SUPPRESSED_CELL" in rej_map[(6, 6)]
    assert "CELL_NOT_CURRENTLY_BURNING" in rej_map[(2, 2)]
    assert "ALREADY_COMMITTED_TARGET" in rej_map[(7, 8)]
    assert "DUPLICATE_FIRE_CELL_DEDUPLICATED" in rej_map[(7, 7)]


def test_unreachable_island_burning_cell_marked_infeasible() -> None:
    lc = np.full((12, 12), 10, dtype=np.int32)
    # Surround (6, 6) completely with a 3x3 ring of water.
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr != 0 or dc != 0:
                lc[6 + dr, 6 + dc] = WATER_LANDCOVER_CODE
    u1 = UnitSpec("u1", 1, 1, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(12, 12, landcover=lc, units=(u1,))
    ckpt = _capture_causal_stage1(ds, [_ign(6, 6)])
    demand = estimate_incident_resource_demand(ckpt, ds)

    plan = build_operational_task_plan(ckpt, ds, demand_assessment=demand)
    assert len(plan.tasks) == 1
    t = plan.tasks[0]
    assert t.fire_cell == (6, 6)
    assert t.crew_access_component_ids == ()
    assert t.feasible is False
    assert t.rejection_reason == "NO_TRAVERSABLE_ENGAGEMENT_CELL"
    assert len(plan.sectors) == 1
    assert plan.sectors[0].fire_cells == ((6, 6),)


def test_json_serialization_and_config_validation() -> None:
    u1 = UnitSpec("u1", 2, 2, 3.5, 90.0, 1.8, 10.0)
    ds = _make_dataset(14, 14, units=(u1,))
    ckpt = _capture_causal_stage1(ds, [_ign(7, 7, 0), _ign(7, 8, 1)])
    demand = estimate_incident_resource_demand(ckpt, ds)
    plan = build_operational_task_plan(ckpt, ds, demand_assessment=demand)

    payload = plan.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["task_count"] == len(plan.tasks)
    assert decoded["sector_count"] == len(plan.sectors)
    assert decoded["feasible_task_count"] == sum(1 for t in plan.tasks if t.feasible)

    with pytest.raises(ValueError):
        OperationalTaskConfig(min_sector_azimuth_span_deg=0.0)
    with pytest.raises(ValueError):
        OperationalTaskConfig(max_sectors_per_front=0)
    with pytest.raises(ValueError):
        OperationalTaskConfig(
            head_fire_alignment_cos_threshold=0.2,
            rear_fire_alignment_cos_threshold=0.3,
        )


def test_strategic_corridor_chokepoint_roles_and_stale_hysteresis_synthesis() -> None:
    u1 = UnitSpec("u1", 2, 2, 3.5, 120.0, 2.0, 10.0)
    ds = _make_dataset(16, 16, wind_speed_m_s=8.0, wind_from_deg=270.0, units=(u1,))
    ring = [
        (6, 7), (6, 8), (6, 9),
        (7, 6), (7, 10),
        (8, 6), (8, 10),
        (9, 6), (9, 10),
        (10, 7), (10, 8), (10, 9),
    ]
    ckpt = _set_cell_states(_capture_causal_stage1(ds, [_ign(8, 8)]), burning=ring)
    demand = estimate_incident_resource_demand(ckpt, ds)

    # Provide explicit strategic assessment flagging (6,9) as top corridor and (7,10) as chokepoint.
    strat = StrategicContainmentAssessment(
        step=0,
        strategic_horizon_steps=6,
        effective_horizon_steps=6,
        confidence_mode="DETERMINISTIC_PHYSICS_PROJECTION",
        samples_executed=1,
        projected_new_ignited_cells_mean=12.0,
        projected_new_ignited_cells_std=0.0,
        projected_front_vector_drow_dcol=(0.0, 1.0),
        vulnerability_source="UNAVAILABLE",
        projected_vulnerability_exposure=0.0,
        top_corridors=(
            StrategicTargetCorridor(
                cell=(6, 9),
                downstream_projected_spread_cells=4.5,
                downstream_vulnerability_score=0.0,
                burnable_neighbor_count=4,
                is_chokepoint=False,
                strategic_priority=4.5,
            ),
        ),
        chokepoint_cells=((7, 10),),
        priority_by_cell={(6, 9): 4.5, (7, 10): 5.0},
        downstream_spread_by_cell={(6, 9): 4.5, (7, 10): 5.0},
        wall_time_ms=1.0,
    )
    plan = build_operational_task_plan(
        ckpt, ds, demand_assessment=demand, strategic_assessment=strat
    )
    by_cell = {t.fire_cell: t for t in plan.tasks}
    assert by_cell[(7, 10)].role == ExtendedTaskRole.CHOKEPOINT_PROTECTION
    assert by_cell[(6, 9)].role == ExtendedTaskRole.STRATEGIC_CORRIDOR
    assert plan.chokepoint_cells == ((7, 10),)

    # Stale hysteresis demand_assessment (missing (10,9)) + demand_assessment=None check.
    stale_demand = replace(
        demand,
        decision_step=-1,
        tasks=tuple(t for t in demand.tasks if t.fire_cell != (10, 9)),
    )
    plan_stale = build_operational_task_plan(ckpt, ds, demand_assessment=stale_demand)
    stale_by_cell = {t.fire_cell: t for t in plan_stale.tasks}
    assert (10, 9) in stale_by_cell
    assert "SYNTHESIZED_FROM_STALE_DEMAND_HYSTERESIS" in stale_by_cell[(10, 9)].uncertainty_note

    plan_auto = build_operational_task_plan(ckpt, ds)
    assert len(plan_auto.tasks) == len(ring)

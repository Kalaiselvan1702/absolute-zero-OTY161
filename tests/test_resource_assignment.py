"""Unit tests for Phase 7 multi-agent resource assignment & cooperative suppression."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    ApparatusSpec,
    CapabilityContract,
    CellState,
    CheckpointBoundary,
    CrewSpec,
    DispatchConfig,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    LogisticsNetworkConfig,
    OperationalResourcePackage,
    OperationalTaskCategory,
    OperationalTaskSpec,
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
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    estimate_incident_resource_demand,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.agents.controller import MultiAgentController
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.optimization.extinction_contracts import (
    ExtendedTaskRole,
    FireSectorSummary,
    MultiAgentAssignmentPlan,
    OperationalTaskDescriptor,
    OperationalTaskPlan,
)
from fireline.optimization.resource_assignment import (
    ResourceAssignmentConfig,
    assign_resources_to_tasks,
)


def _prov(name: str = "test_assign") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _make_package(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.FIRE_ENGINE,
    speed: float = 4.0,
    cap: float = 90.0,
    rate: float = 2.0,
    eff: float = 1.0,
    cooldown: float = 10.0,
    water_cap: float | None = 1800.0,
    water_rem: float | None = 1800.0,
    lpu: float | None = 20.0,
    refill_ok: bool | None = True,
    max_intensity: float | None = 5000.0,
    effective_range_cells: int | None = 1,
    supported_tasks: tuple[str, ...] = (),
    headcount: int | None = 4,
    include_apparatus: bool = True,
    allow_water: bool = False,
    max_slope: float = 45.0,
    status: ResourceLifecycleState = ResourceLifecycleState.AVAILABLE,
) -> OperationalResourcePackage:
    crew = CrewSpec(
        f"crew_{rid}",
        personnel=(PersonnelSpec(f"p_{rid}", headcount=headcount),) if headcount is not None else (),
        nominal_headcount=headcount,
        supported_task_categories=supported_tasks,
    )
    app = (
        ApparatusSpec(
            f"app_{rid}",
            "TYPE_3_ENGINE" if category == ResourceCategory.FIRE_ENGINE else "TENDER",
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
            refill_compatible=refill_ok,
            suppression_equipment=("PUMP", "HOSE"),
        )
        if include_apparatus
        else None
    )
    caps = CapabilityContract(
        suppression_capacity_units=cap,
        suppression_rate_units_per_min=rate,
        suppression_effectiveness=eff,
        effective_range_cells=effective_range_cells,
        water_tank_capacity_litres=water_cap if include_apparatus else None,
        remaining_water_litres=water_rem if include_apparatus else None,
        litres_per_suppression_unit=lpu if include_apparatus else None,
        refill_compatible=refill_ok if include_apparatus else False,
        travel_speed_m_s=speed,
        allow_water_traversal=allow_water,
        max_traversable_slope_deg=max_slope,
        max_fireline_intensity_kw_per_m=max_intensity,
        crew_size=headcount,
        supported_task_categories=supported_tasks,
        capability_provenance="TEST_TYPED_RESOURCE",
    )
    return OperationalResourcePackage(
        resource_id=rid,
        category=category,
        row=row,
        col=col,
        crew=crew,
        apparatus=app,
        capabilities=caps,
        lifecycle_state=status,
        cooldown_minutes=cooldown,
    )


def _make_dataset(
    *,
    rows: int = 24,
    cols: int = 24,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    landcover: np.ndarray | None = None,
    fuel_kg_m2: float = 2.0,
    horizon_steps: int = 10,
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
    bm = np.where(lc == WATER_LANDCOVER_CODE, 0, 1).astype(np.uint8)
    el = np.full((rows, cols), 1000.0, dtype=np.float32)
    fl = np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    fm = np.full((rows, cols), 10.0, dtype=np.float32)
    layers = {
        "elevation_m": Layer2D("elevation_m", el, "m", _prov()),
        "landcover_code": Layer2D("landcover_code", lc, "code", _prov(), is_categorical=True),
        "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov(), is_categorical=True),
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", _prov()),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "%", _prov()),
    }
    recs = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "timestamp": f"2026-01-01T{s:02d}:00:00Z",
            "wind_speed_m_s": 4.0,
            "wind_direction_from_deg": 270.0,
            "temperature_c": 26.0,
            "relative_humidity_pct": 35.0,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC",
        }
        for s in range(horizon_steps + 1)
    ]
    weather = WeatherSeries(records=pd.DataFrame(recs), step_minutes=10, provenance=_prov("wx"))
    return FirelineDataset(
        dataset_name="assign_test",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers=layers,
        weather=weather,
        units=units,
        logistics=logistics,
    )


def _make_task_descriptor(
    fc: tuple[int, int],
    *,
    role: ExtendedTaskRole = ExtendedTaskRole.HEAD_FIRE,
    category: OperationalTaskCategory = OperationalTaskCategory.HEAD_FIRE_INTERCEPTION,
    intensity: float = 400.0,
    spread_prevented: float = 4.0,
    priority: float = 5.0,
    asset_crit: float = 0.0,
    req_effort: float = 18.0,
    burnout_elapsed_min: float | None = 40.0,
    unburned_nbrs: int = 4,
    feasible: bool = True,
) -> OperationalTaskDescriptor:
    base = OperationalTaskSpec(
        task_id=f"task_r{fc[0]}_c{fc[1]}",
        category=category,
        fire_cell=fc,
        front_id=0,
        traversability_component=1,
        operationally_necessary=True,
        required_effort_units=req_effort,
        fireline_intensity_kw_per_m=intensity,
        unburned_neighbor_count=unburned_nbrs,
        spread_risk_score=3.0,
        projected_downstream_spread_cells=spread_prevented,
        asset_criticality=asset_crit,
        fuel_remaining_kg_m2=2.0,
        burnout_elapsed_minutes=burnout_elapsed_min,
        time_to_burnout_minutes=burnout_elapsed_min,
        operational_deadline_minutes=burnout_elapsed_min,
        reachable_by_configured_unit_ids=(),
        min_configured_eta_minutes=None,
        expected_spread_prevented_cells=spread_prevented,
        intervention_success_probability=0.9,
        priority_score=priority,
        is_spot_ignition_front=(role == ExtendedTaskRole.ISOLATED_SPOT_FIRE),
    )
    return OperationalTaskDescriptor(
        base_task=base,
        incident_id="test_sim",
        checkpoint_step=0,
        role=role,
        sector_id="SEC_0",
        target_cells=(fc,),
        surface_spread_component_id=1,
        crew_access_component_ids=(1,),
        spotting_reachable_risk=0.0,
        required_capabilities=(),
        required_capacity_units=req_effort,
        estimated_duration_minutes=10.0,
        uncertainty_note="SYNTHETIC_TEST",
        feasible=feasible,
    )


def _make_task_plan(tasks: tuple[OperationalTaskDescriptor, ...], step: int = 0) -> OperationalTaskPlan:
    fire_cells = tuple(t.fire_cell for t in tasks) or ((0, 0),)
    sector = FireSectorSummary(
        sector_id="SEC_0",
        front_id=0,
        centroid_row_col=(float(fire_cells[0][0]), float(fire_cells[0][1])),
        azimuth_deg=90.0,
        fire_cells=fire_cells,
        unburned_adjacent_cells=4,
        traversability_components=(1,),
        has_spot_ignition=False,
        spot_reachability_exposed=False,
        dominant_intensity_kw_per_m=400.0,
        projected_downstream_spread_cells=4.0,
    )
    return OperationalTaskPlan(
        incident_id="test_sim",
        step=step,
        elapsed_minutes=float(step * 10),
        sectors=(sector,),
        tasks=tasks,
    )


def _causal_stage1_ckpt(
    ds: FirelineDataset,
    ignitions: list[IgnitionEvent],
    *,
    fuel_rate: float = 0.05,
    dispatch_cfg: DispatchConfig | None = None,
    seed: int = 101,
):
    cfg = SimulationConfig(
        horizon_steps=ds.grid.horizon_steps,
        seed=seed,
        fuel_consumption_rate_kg_m2_per_min=fuel_rate,
    )
    return capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        enable_agents=True,
        agent_config=AgentSystemConfig(dispatch=dispatch_cfg or DispatchConfig()),
        units=ds.units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        ignitions=ignitions,
        causal_only=True,
    )


def test_fleet_scaling_n_greater_than_8_and_zero_duplicates() -> None:
    """Fleet of N=12 (>8) resources scales cleanly with zero hard-coded caps or duplicates."""
    n = 12
    units = tuple(_make_package(f"E_{i:02d}", 2, 1 + i * 2) for i in range(n))
    ds = _make_dataset(rows=28, cols=28, units=units)
    igns = [IgnitionEvent(f"ig_{i}", 10, 1 + i * 2, 0) for i in range(n)]
    ckpt = _causal_stage1_ckpt(ds, igns)
    demand = estimate_incident_resource_demand(ckpt, ds)
    tasks = tuple(_make_task_descriptor((10, 1 + i * 2)) for i in range(n))
    tplan = _make_task_plan(tasks)

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert isinstance(plan, MultiAgentAssignmentPlan)
    assert len(plan.assignments) == n
    assert len({a.resource_id for a in plan.assignments}) == n
    assert len(plan.dispatch_plan.decisions) == n
    assert len({d.unit_id for d in plan.dispatch_plan.decisions}) == n
    assert len({d.target.engagement_cell for d in plan.dispatch_plan.decisions}) == n
    assert plan.unassigned_resources == ()

    # Must validate and execute cleanly inside MultiAgentController
    ctrl = ckpt.controller_snapshot.clone(retain_history=True)
    outcome = ctrl.execute_post_prepare_pre_spread(
        ckpt.current_state,
        ckpt.prepared_pre_dispatch,
        forced_dispatch_plan=plan.dispatch_plan,
    )
    assert outcome.suppression_effort_grid.sum() > 0.0


def test_engine_crew_single_counting_and_non_mutation() -> None:
    """Engine + crew OperationalResourcePackage counts once, never double-counted, and never mutates checkpoint."""
    pkg = _make_package("ENG_CREW_1", 4, 4, headcount=5, water_cap=2000.0, water_rem=2000.0, lpu=20.0)
    ds = _make_dataset(units=(pkg,))
    ckpt = _causal_stage1_ckpt(ds, [IgnitionEvent("ig", 8, 8, 0)])
    digest_before = ckpt.checkpoint_digest
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = _make_task_plan((_make_task_descriptor((8, 8), spread_prevented=5.0),))

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert ckpt.checkpoint_digest == digest_before
    assert len(plan.assignments) == 1
    assert plan.assignments[0].resource_id == "ENG_CREW_1"
    assert plan.assignments[0].expected_water_litres_used is not None
    assert plan.assignments[0].expected_water_litres_used > 0.0


def test_incompatible_apparatus_category_and_intensity_rejection() -> None:
    """Task category and max fireline intensity hard constraints block unsuitable resources."""
    weak_crew = _make_package(
        "HAND_CREW",
        5,
        5,
        category=ResourceCategory.GROUND_CREW,
        include_apparatus=False,
        max_intensity=350.0,
        supported_tasks=(OperationalTaskCategory.FLANK_SUPPRESSION.value,),
    )
    heavy_eng = _make_package(
        "HEAVY_ENG",
        5,
        7,
        category=ResourceCategory.FIRE_ENGINE,
        max_intensity=5000.0,
        supported_tasks=(OperationalTaskCategory.HEAD_FIRE_INTERCEPTION.value,),
    )
    ds = _make_dataset(units=(weak_crew, heavy_eng))
    ckpt = _causal_stage1_ckpt(ds, [IgnitionEvent("ig_head", 9, 6, 0)])
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = _make_task_plan(
        (
            _make_task_descriptor(
                (9, 6),
                role=ExtendedTaskRole.HEAD_FIRE,
                category=OperationalTaskCategory.HEAD_FIRE_INTERCEPTION,
                intensity=2200.0,
            ),
        )
    )

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assigned_ids = {a.resource_id for a in plan.assignments}
    assert assigned_ids == {"HEAVY_ENG"}
    unassigned = {u.resource_id: u for u in plan.unassigned_resources}
    assert "HAND_CREW" in unassigned
    assert unassigned["HAND_CREW"].reason_code in (
        "TASK_CATEGORY_UNSUPPORTED",
        "INTENSITY_EXCEEDS_CAPABILITY",
    )
    assert any(
        rid == "HAND_CREW" and rsn in ("TASK_CATEGORY_UNSUPPORTED", "INTENSITY_EXCEEDS_CAPABILITY")
        for rid, _, rsn in plan.rejected_task_pairs
    )


def test_phase6_logistics_ownership_water_empty_refill_recovery_cooldown_committed() -> None:
    """Enforces Phase 6 depot/transit non-contribution, water-empty, refill, recovery, cooldown & committed explanations."""
    eng_ready = _make_package("ENG_READY", 2, 2, water_rem=1800.0)
    eng_dry = _make_package("ENG_DRY", 2, 4, water_rem=0.0, lpu=20.0)
    eng_cool = _make_package("ENG_COOL", 2, 6)
    eng_commit = _make_package("ENG_COMMIT", 2, 8)
    eng_refill = _make_package("ENG_REFILL", 2, 10)
    eng_recov = _make_package("ENG_RECOV", 2, 12)

    staged_depot = _make_package("ENG_DEPOT", 0, 0)
    staged_mob = _make_package("ENG_MOB", 0, 0)
    staged_trans = _make_package("ENG_TRANSIT", 0, 0)

    depot = ResourceDepot(
        depot_id="DEPOT_N",
        name="North Staging",
        row=0,
        col=0,
        inventory=ResourceCatalogue("depot_inv", (staged_depot, staged_mob, staged_trans)),
        mobilisation_delay_minutes=10.0,
    )
    net = LogisticsNetworkConfig(
        depots=(depot,),
        recovery_policies={"FIRE_ENGINE": RecoveryPolicyConfig(RecoveryKind.VEHICLE_DOWNTIME, 20.0)},
    )
    ds = _make_dataset(
        units=(eng_ready, eng_dry, eng_cool, eng_commit, eng_refill, eng_recov),
        logistics=net,
    )
    ckpt = _causal_stage1_ckpt(ds, [IgnitionEvent("ig1", 8, 2, 0), IgnitionEvent("ig2", 8, 8, 0)])

    # Clone mutable controller & logistics to set exact Phase 6 states
    ctrl = ckpt.controller_snapshot.clone(retain_history=True)
    log_mgr = ctrl.logistics_manager
    assert log_mgr is not None

    # Set cooldown, committed, refilling, recovering on incident units
    ctrl.states["ENG_COOL"] = replace(
        ctrl.states["ENG_COOL"],
        status=UnitStatus.COOLDOWN,
        remaining_cooldown_minutes=5.0,
        lifecycle_state=ResourceLifecycleState.COOLDOWN,
    )
    from fireline.agents.contracts import SuppressionTarget
    from fireline.agents.pathfinding import find_shortest_path
    from fireline.agents.traversability import build_traversability_grid

    trav = build_traversability_grid(ds)
    rt_commit = find_shortest_path((2, 8), (7, 8), trav, ds.grid, travel_speed_m_s=4.0)
    assert rt_commit is not None
    ctrl.states["ENG_COMMIT"] = replace(
        ctrl.states["ENG_COMMIT"],
        status=UnitStatus.MOVING,
        lifecycle_state=ResourceLifecycleState.TRAVELLING,
        assigned_target=SuppressionTarget("fire:8,8", 8, 8, 7, 8, 100.0, 0, 0.0),
        planned_route=rt_commit,
    )
    log_mgr.sync_incident_states(ctrl.states)
    log_mgr.start_recovery("ENG_RECOV", incident_states=ctrl.states, step=0, elapsed_minutes=0.0)
    log_mgr.records["ENG_REFILL"] = replace(
        log_mgr.records["ENG_REFILL"],
        lifecycle_state=ResourceLifecycleState.REFILLING,
    )
    ctrl.states["ENG_REFILL"] = replace(
        ctrl.states["ENG_REFILL"],
        status=UnitStatus.COOLDOWN,
        lifecycle_state=ResourceLifecycleState.REFILLING,
    )

    # Set MOBILISING and TRAVELLING in transit from depot (never incident-eligible yet)
    ok_m, _ = log_mgr.request_mobilisation(
        "ENG_MOB", (6, 2), sim_state=ckpt.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl.states
    )
    assert ok_m
    ok_t, _ = log_mgr.request_mobilisation(
        "ENG_TRANSIT", (6, 4), sim_state=ckpt.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl.states
    )
    assert ok_t
    log_mgr.records["ENG_TRANSIT"] = replace(
        log_mgr.records["ENG_TRANSIT"],
        lifecycle_state=ResourceLifecycleState.TRAVELLING,
    )

    ckpt_mod = replace(ckpt, controller_snapshot=ctrl)
    demand = estimate_incident_resource_demand(ckpt_mod, ds)
    tplan = _make_task_plan(
        (
            _make_task_descriptor((8, 2), spread_prevented=4.0),
            _make_task_descriptor((8, 8), spread_prevented=4.0),
        )
    )

    plan = assign_resources_to_tasks(
        ckpt_mod, ds, task_plan=tplan, demand_assessment=demand, logistics_manager=log_mgr
    )
    assert [a.resource_id for a in plan.assignments] == ["ENG_READY"]
    unassigned = {u.resource_id: u.reason_code for u in plan.unassigned_resources}
    assert unassigned["ENG_DRY"] == "WATER_TANK_EMPTY_REQUIRES_REFILL"
    assert unassigned["ENG_COOL"] == "COOLDOWN"
    assert unassigned["ENG_COMMIT"] == "ALREADY_COMMITTED"
    assert unassigned["ENG_REFILL"] == "REFILLING"
    assert unassigned["ENG_RECOV"] == "RECOVERING"
    assert unassigned["ENG_DEPOT"] == "STAGED_AT_DEPOT_NOT_AT_INCIDENT"
    assert unassigned["ENG_MOB"] == "MOBILISING_NOT_YET_ARRIVED"
    assert unassigned["ENG_TRANSIT"] == "FUTURE_ARRIVING_IN_TRANSIT"


def test_cooperative_coalition_rescues_burnout_infeasible_solo_and_suppresses() -> None:
    """Two weak units rescue a cell that burns out before either could suppress solo, without double-crediting spread."""
    # fuel=0.5 kg/m2 at rate=0.05/min -> burnout at 10.0 min.
    # Each unit rate=1.2/min -> max 12.0 units before burnout (< 18.0 solo).
    # Together from adjacent cells (eta=0): 2.4/min -> 7.5 min < 10.0 min!
    u1 = _make_package("U1", 8, 7, rate=1.2, cap=30.0, lpu=None, water_cap=None, water_rem=None, include_apparatus=False)
    u2 = _make_package("U2", 8, 9, rate=1.2, cap=30.0, lpu=None, water_cap=None, water_rem=None, include_apparatus=False)
    ds = _make_dataset(rows=18, cols=18, units=(u1, u2), fuel_kg_m2=0.5, horizon_steps=4)

    # Solo mode rejects both (saves wasted capacity on doomed fire)
    ckpt_solo = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig", 8, 8, 0)],
        fuel_rate=0.05,
        dispatch_cfg=DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1),
    )
    tplan = _make_task_plan(
        (_make_task_descriptor((8, 8), spread_prevented=5.0, req_effort=18.0, burnout_elapsed_min=10.0),)
    )
    demand_solo = estimate_incident_resource_demand(ckpt_solo, ds)
    plan_solo = assign_resources_to_tasks(ckpt_solo, ds, task_plan=tplan, demand_assessment=demand_solo)
    assert len(plan_solo.assignments) == 0
    assert {u.reason_code for u in plan_solo.unassigned_resources} == {"BURNOUT_INFEASIBLE"}

    # Cooperative mode forms {U1, U2} coalition and suppresses before burnout!
    ckpt_coop = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig", 8, 8, 0)],
        fuel_rate=0.05,
        dispatch_cfg=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
    )
    demand_coop = estimate_incident_resource_demand(ckpt_coop, ds)
    plan_coop = assign_resources_to_tasks(ckpt_coop, ds, task_plan=tplan, demand_assessment=demand_coop)
    assert {a.resource_id for a in plan_coop.assignments} == {"U1", "U2"}
    assert plan_coop.cooperative_groups == {(8, 8): ("U1", "U2")}
    # Never double-credit the same prevented spread area (5.0 cells max)!
    assert plan_coop.total_marginal_benefit_cells <= 5.0 + 1e-9
    assert sum(a.expected_spread_prevented_cells for a in plan_coop.assignments) <= 5.0 + 1e-9

    # Verify live controller actually suppresses cell (8, 8) using this DispatchPlan
    ctrl = ckpt_coop.controller_snapshot.clone(retain_history=True)
    out = ctrl.execute_post_prepare_pre_spread(
        ckpt_coop.current_state,
        ckpt_coop.prepared_pre_dispatch,
        forced_dispatch_plan=plan_coop.dispatch_plan,
    )
    assert bool(out.suppressed_mask[8, 8]) is True


def test_diminishing_returns_blocks_redundant_second_unit_on_step1_cell() -> None:
    """When unit 1 already suppresses target in step 1, adding unit 2 yields zero marginal spread reduction."""
    u1 = _make_package("U_FAST", 8, 7, rate=3.0, cap=90.0)
    u2 = _make_package("U_EXTRA", 8, 9, rate=2.0, cap=90.0)
    ds = _make_dataset(rows=18, cols=18, units=(u1, u2), fuel_kg_m2=2.0)
    ckpt = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig", 8, 8, 0)],
        dispatch_cfg=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
    )
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = _make_task_plan((_make_task_descriptor((8, 8), spread_prevented=4.0, burnout_elapsed_min=40.0),))

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert [a.resource_id for a in plan.assignments] == ["U_FAST"]
    assert plan.assignments[0].cooperative_role == "SOLO"
    assert plan.total_marginal_benefit_cells <= 4.0 + 1e-9
    unassigned = {u.resource_id: u for u in plan.unassigned_resources}
    assert unassigned["U_EXTRA"].reason_code == "NO_POSITIVE_MARGINAL_BENEFIT"


def test_cooperative_acceleration_across_steps_never_double_credits() -> None:
    """Second unit joins when it pulls suppression from step 2 -> step 1, and sum of credits <= S_total."""
    # U1 rate=1.2/min at distance 0 -> ~15.0 min (2 steps -> capture_fraction=0.75).
    # Adding U2 rate=1.5/min at distance 0 -> 2.7/min -> ~6.7 min (1 step -> capture_fraction=1.0).
    u1 = _make_package("U1", 8, 7, rate=1.2, cap=90.0)
    u2 = _make_package("U2", 8, 9, rate=1.5, cap=90.0)
    ds = _make_dataset(rows=18, cols=18, units=(u1, u2), fuel_kg_m2=2.0)
    ckpt = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig", 8, 8, 0)],
        dispatch_cfg=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
    )
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = _make_task_plan((_make_task_descriptor((8, 8), spread_prevented=4.0, burnout_elapsed_min=40.0),))

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert {a.resource_id for a in plan.assignments} == {"U1", "U2"}
    assert (8, 8) in plan.cooperative_groups
    assert plan.total_marginal_benefit_cells <= 4.0 + 1e-9
    roles = {a.resource_id: a.cooperative_role for a in plan.assignments}
    assert "COOPERATIVE_LEAD" in roles.values()
    assert "COOPERATIVE_SUPPORT" in roles.values()


def test_hierarchical_priority_and_justified_reserve() -> None:
    """Asset/chokepoint tasks outrank equal-distance flank tasks, and reserve policy retains reserve unit."""
    u1 = _make_package("U1", 10, 10)
    ds = _make_dataset(rows=20, cols=20, units=(u1,))
    ckpt = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig_flank", 10, 8, 0), IgnitionEvent("ig_asset", 10, 12, 0)],
    )
    demand = estimate_incident_resource_demand(ckpt, ds)
    t_flank = _make_task_descriptor(
        (10, 8),
        role=ExtendedTaskRole.LEFT_FLANK,
        category=OperationalTaskCategory.FLANK_SUPPRESSION,
        spread_prevented=3.0,
        priority=2.0,
    )
    t_asset = _make_task_descriptor(
        (10, 12),
        role=ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION,
        category=OperationalTaskCategory.VULNERABLE_ASSET_PROTECTION,
        spread_prevented=3.0,
        priority=8.0,
        asset_crit=2.0,
    )
    tplan = _make_task_plan((t_flank, t_asset))

    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert len(plan.assignments) == 1
    assert plan.assignments[0].fire_cell == (10, 12)

    # With chokepoint_reserve_count=1 and only a non-critical flank task, U1 is held as JUSTIFIED_RESERVE
    tplan_flank_only = _make_task_plan((t_flank,))
    plan_res = assign_resources_to_tasks(
        ckpt,
        ds,
        task_plan=tplan_flank_only,
        demand_assessment=demand,
        config=ResourceAssignmentConfig(chokepoint_reserve_count=1),
    )
    assert len(plan_res.assignments) == 0
    assert plan_res.unassigned_resources[0].reason_code == "JUSTIFIED_RESERVE"


def test_bipartite_matching_prevents_stranding_across_water_barrier() -> None:
    """Global bipartite matching assigns U2 to the barrier-locked task so U1 covers the second task."""
    lc = np.full((20, 20), 10, dtype=np.int32)
    lc[:, 10] = WATER_LANDCOVER_CODE  # divides west (cols 0..9) and east (cols 11..19)
    # T_west=(10, 8), T_east=(10, 12).
    # U1 is at (10, 11) -> wait: U1 on east can reach T_east, let's put U2 on east only, U1 able to cross water!
    u1 = _make_package("U1_AMPHIB", 10, 8, allow_water=True)  # closer to T_west=(10,7), can also cross to T_east=(10,12)
    u2 = _make_package("U2_WEST", 10, 9, allow_water=False)   # ONLY reachable to T_west=(10,7)
    ds = _make_dataset(rows=20, cols=20, units=(u1, u2), landcover=lc)
    ckpt = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig_w", 10, 6, 0), IgnitionEvent("ig_e", 10, 13, 0)],
    )
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = _make_task_plan(
        (
            _make_task_descriptor((10, 6), spread_prevented=4.0),
            _make_task_descriptor((10, 13), spread_prevented=4.0),
        )
    )
    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    by_uid = {a.resource_id: a.fire_cell for a in plan.assignments}
    assert by_uid == {"U2_WEST": (10, 6), "U1_AMPHIB": (10, 13)}


def test_integration_with_operational_tasks_builder() -> None:
    """End-to-end compatibility with build_operational_task_plan -> assign_resources_to_tasks."""
    from fireline.optimization.operational_tasks import build_operational_task_plan

    units = tuple(_make_package(f"ENG_{i}", 3, 3 + i * 3) for i in range(3))
    ds = _make_dataset(rows=20, cols=20, units=units)
    ckpt = _causal_stage1_ckpt(
        ds,
        [IgnitionEvent("ig0", 9, 3, 0), IgnitionEvent("ig1", 9, 6, 0), IgnitionEvent("ig2", 9, 9, 0)],
    )
    demand = estimate_incident_resource_demand(ckpt, ds)
    tplan = build_operational_task_plan(ckpt, ds, demand_assessment=demand)
    plan = assign_resources_to_tasks(ckpt, ds, task_plan=tplan, demand_assessment=demand)
    assert len(plan.assignments) == 3
    assert len({a.resource_id for a in plan.assignments}) == 3
    assert len({a.fire_cell for a in plan.assignments}) == 3
    ctrl = ckpt.controller_snapshot.clone(retain_history=True)
    out = ctrl.execute_post_prepare_pre_spread(
        ckpt.current_state,
        ckpt.prepared_pre_dispatch,
        forced_dispatch_plan=plan.dispatch_plan,
    )
    assert out.suppression_effort_grid.sum() > 0.0

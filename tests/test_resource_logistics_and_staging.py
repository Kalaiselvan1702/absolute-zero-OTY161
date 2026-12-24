"""Phase 6 regression tests (Cases A-Y): Resource logistics, staging, mobilisation & water refill."""
from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from fireline import (
    ApparatusSpec,
    CapabilityContract,
    CellState,
    CheckpointBoundary,
    CrewSpec,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    LogisticsNetworkConfig,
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
    ResourceLocationKind,
    SimulationConfig,
    StagingStatus,
    UnitSpec,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    run_simulation,
)
from fireline.agents.controller import MultiAgentController
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, make_api_handler
from fireline.api.sessions import SimulationSessionManager
from fireline.optimization import (
    CandidateGenConfig,
    RollingHorizonConfig,
    estimate_incident_resource_demand,
    run_rolling_horizon,
    schedule_logistics_actions,
)


def _prov(name: str = "phase6") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _engine_pkg(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.FIRE_ENGINE,
    apparatus_type: str = "TYPE_3_ENGINE",
    speed: float = 4.0,
    cap: float = 90.0,
    rate: float = 1.8,
    eff: float = 1.0,
    water_cap: float | None = 1800.0,
    water_rem: float | None = 1800.0,
    lpu: float | None = 20.0,
    refill_ok: bool | None = True,
    max_slope: float = 45.0,
    allow_water: bool = False,
    headcount: int | None = 4,
    equipment: tuple[str, ...] = ("PUMP", "HOSE_LINE"),
    include_apparatus: bool = True,
) -> OperationalResourcePackage:
    crew = CrewSpec(
        f"crew_{rid}",
        personnel=(PersonnelSpec(f"p_{rid}", headcount=headcount),) if headcount is not None else (),
        nominal_headcount=headcount,
    )
    app = (
        ApparatusSpec(
            f"app_{rid}",
            apparatus_type,
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
            refill_compatible=refill_ok,
            suppression_equipment=equipment,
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
        max_traversable_slope_deg=max_slope,
        crew_size=headcount,
        capability_provenance="PHASE6_CONFIGURED_TEST_PROFILE",
    )
    return OperationalResourcePackage(
        resource_id=rid,
        category=category,
        row=row,
        col=col,
        crew=crew,
        apparatus=app,
        capabilities=caps,
    )


def _make_logistics_ds(
    *,
    rows: int = 16,
    cols: int = 16,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    landcover: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    horizon_steps: int = 16,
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
        landcover.astype(np.int32)
        if landcover is not None
        else np.full((rows, cols), 10, dtype=np.int32)
    )
    bm = (lc != WATER_LANDCOVER_CODE).astype(np.uint8)
    fuel = np.where(bm == 1, 2.0, 0.0).astype(np.float32)
    moist = np.full((rows, cols), 11.0, dtype=np.float32)
    elev = np.full((rows, cols), 100.0, dtype=np.float32)
    slope = (
        slope_deg.astype(np.float32)
        if slope_deg is not None
        else np.zeros((rows, cols), dtype=np.float32)
    )
    aspect = np.zeros((rows, cols), dtype=np.float32)
    canopy = np.where(bm == 1, 0.7, 0.0).astype(np.float32)
    wx = WeatherSeries(
        records=pd.DataFrame(
            [
                {
                    "step": s,
                    "elapsed_minutes": s * 10,
                    "temperature_c": 26.0,
                    "relative_humidity_pct": 35.0,
                    "wind_speed_m_s": 5.0,
                    "wind_direction_from_deg": 270.0,
                    "precipitation_mm_per_10min": 0.0,
                    "provenance": "PHASE6_WX",
                }
                for s in range(horizon_steps + 1)
            ]
        ),
        step_minutes=10,
        provenance=_prov("wx"),
    )
    return FirelineDataset(
        dataset_name="test_phase6_logistics_ds",
        dataset_status="SYNTHETIC_TEST_DATASET",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "slope_deg": Layer2D("slope_deg", slope, "deg", _prov("slope")),
            "aspect_deg": Layer2D("aspect_deg", aspect, "deg", _prov("aspect")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc"), is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", canopy, "fraction", _prov("can")),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov("bm"), is_categorical=True),
        },
        weather=wx,
        units=units,
        logistics=logistics,
    )


def test_cases_a_to_g_depot_mobilisation_arrival_and_exclusivity() -> None:
    # A, B, C, D, E, F, G
    r1 = _engine_pkg("DEP_R1", 1, 1, speed=2.0)  # 1200m/step = 12 cells/step
    r2 = _engine_pkg("DEP_R2", 1, 1, speed=2.0)
    depot = ResourceDepot(
        depot_id="DEP_NORTH",
        name="North Staging Depot",
        row=1,
        col=1,
        inventory=ResourceCatalogue("dep_north", (r1, r2)),
        mobilisation_delay_minutes=20.0,
        max_concurrent_mobilisations=1,
    )
    inc_u = _engine_pkg("INC_U1", 14, 14)
    net = LogisticsNetworkConfig(depots=(depot,))
    ds = _make_logistics_ds(units=(inc_u,), logistics=net, horizon_steps=12)

    cfg = SimulationConfig(horizon_steps=12, seed=42, enable_agents=True)
    ckpt0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        ignitions=[IgnitionEvent("ig1", 8, 8, 0, 1.0)],
        retain_history=True,
    )
    ctrl = ckpt0.controller_snapshot.clone(freeze_buffers=False)
    lm = ctrl.logistics_manager
    assert lm is not None

    # A: Staged resource available at depot & NOT in incident states
    assert lm.records["DEP_R1"].location_kind == ResourceLocationKind.STAGING_DEPOT
    assert lm.records["DEP_R1"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert "DEP_R1" not in ctrl.states

    # Request mobilisation for DEP_R1 -> goal (6, 1) (500 m South -> 4.17 min travel + 20 min delay = 24.17 min)
    ok1, status1 = lm.request_mobilisation(
        "DEP_R1", (6, 1), sim_state=ckpt0.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl.states
    )
    assert ok1 and status1 == "MOBILISING"
    assert lm.records["DEP_R1"].eta_minutes == pytest.approx(24.1667, rel=1e-3)

    # G: Duplicate mobilisation prevention
    ok_dup, rsn_dup = lm.request_mobilisation(
        "DEP_R1", (7, 1), sim_state=ckpt0.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl.states
    )
    assert not ok_dup and "DUPLICATE" in rsn_dup

    # F: Concurrent bay limit rejects DEP_R2 while DEP_R1 is still MOBILISING
    ok2, rsn2 = lm.request_mobilisation(
        "DEP_R2", (6, 2), sim_state=ckpt0.current_state, step=0, elapsed_minutes=0.0, incident_states=ctrl.states
    )
    assert not ok2 and rsn2 == "DEPOT_MOBILISATION_BAY_FULL"

    # B & D: Step 0..10 and 10..20 (still MOBILISING; not in incident states / not deployable)
    lm.step_advance(incident_states=ctrl.states, sim_state=ckpt0.current_state, step=0, elapsed_start=0.0, elapsed_end=10.0, dt_minutes=10.0)
    assert lm.records["DEP_R1"].lifecycle_state == ResourceLifecycleState.MOBILISING
    assert "DEP_R1" not in ctrl.states

    lm.step_advance(incident_states=ctrl.states, sim_state=ckpt0.current_state, step=1, elapsed_start=10.0, elapsed_end=20.0, dt_minutes=10.0)
    assert lm.records["DEP_R1"].lifecycle_state == ResourceLifecycleState.TRAVELLING
    assert "DEP_R1" not in ctrl.states

    # C: Step 20..30 completes 500 m travel -> arrives at (6, 1) and enters ctrl.states!
    lm.step_advance(incident_states=ctrl.states, sim_state=ckpt0.current_state, step=2, elapsed_start=20.0, elapsed_end=30.0, dt_minutes=10.0)
    assert lm.records["DEP_R1"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert lm.records["DEP_R1"].location_kind == ResourceLocationKind.AT_INCIDENT
    assert "DEP_R1" in ctrl.states
    assert ctrl.states["DEP_R1"].position == (6, 1)

    # E: Overlapping fleet + depot ID must raise
    with pytest.raises(ValueError, match="both incident units and depot"):
        _make_logistics_ds(units=(_engine_pkg("DEP_R1", 14, 14),), logistics=net)


def test_cases_h_to_l_routes_water_barriers_corners_and_mobility() -> None:
    # Vertical river wall + diagonal pinch + steep ridge
    lc = np.full((12, 12), 10, dtype=np.int32)
    lc[:, 6] = WATER_LANDCOVER_CODE  # Orthogonal river at col 6
    slope = np.zeros((12, 12), dtype=np.float32)
    slope[3, :] = 40.0  # Steep barrier row 3 (passable only by high-slope unit)

    r_std = _engine_pkg("R_STD", 1, 1, speed=3.5, max_slope=30.0, allow_water=False)
    r_spec = _engine_pkg("R_SPEC", 1, 2, speed=5.0, max_slope=55.0, allow_water=True)
    depot = ResourceDepot("DEP", "Depot", 1, 1, ResourceCatalogue("cat", (r_std, r_spec)), mobilisation_delay_minutes=0.0)
    ds = _make_logistics_ds(rows=12, cols=12, logistics=LogisticsNetworkConfig(depots=(depot,)), landcover=lc, slope_deg=slope, horizon_steps=8)
    ctrl = MultiAgentController((), ds)
    lm = ctrl.logistics_manager
    assert lm is not None
    sim0 = run_simulation(ds, ignitions=[IgnitionEvent("ig1", 6, 2, 0, 1.0)], config=SimulationConfig(horizon_steps=2, enable_agents=True)).initial_state

    # I: Ground engine blocked by orthogonal river at col 6; water-capable spec unit crosses cleanly
    ok_river, rsn_river = lm.request_mobilisation("R_STD", (1, 9), sim_state=sim0, step=0, elapsed_minutes=0.0)
    assert not ok_river and rsn_river == "UNREACHABLE_WATER_OR_TERRAIN_BLOCKED"

    # H & L: Spec crosses slope/water cleanly, whereas R_STD is blocked by steep ridge across row 3 for (5, 2)
    ok_steep_std, _ = lm.request_mobilisation("R_STD", (5, 2), sim_state=sim0, step=0, elapsed_minutes=0.0)
    ok_steep_spec, _ = lm.request_mobilisation("R_SPEC", (5, 2), sim_state=sim0, step=0, elapsed_minutes=0.0)
    assert not ok_steep_std
    assert ok_steep_spec
    ok_can_spec, _ = lm.cancel_mobilisation("R_SPEC", step=0, elapsed_minutes=0.0, reason="REROUTE")
    assert ok_can_spec
    ok_water_spec, _ = lm.request_mobilisation("R_SPEC", (1, 9), sim_state=sim0, step=1, elapsed_minutes=10.0)
    assert ok_water_spec

    # K: Inaccessible destination directly on non-traversable river cell
    ok_inacc, _ = lm.request_mobilisation("R_STD", (1, 6), sim_state=sim0, step=0, elapsed_minutes=0.0)
    assert not ok_inacc

    # J: Diagonal pinch (5,5)=water, (6,6)=water blocks (5,6)<->(6,5)
    lc_pinch = np.full((10, 10), 10, dtype=np.int32)
    lc_pinch[:, 5] = WATER_LANDCOVER_CODE
    lc_pinch[5, 5] = 10
    lc_pinch[5, 6] = WATER_LANDCOVER_CODE
    lc_pinch[4, 5] = WATER_LANDCOVER_CODE
    # Build pure 2-cell diagonal water pinch isolating SE pocket around (5,5)-(6,6)? Let's check:
    lc_pinch2 = np.full((10, 10), 10, dtype=np.int32)
    lc_pinch2[0:5, 5] = WATER_LANDCOVER_CODE
    lc_pinch2[5:10, 4] = WATER_LANDCOVER_CODE
    # Transition (4,4) -> (5,5) crosses pinched (4,5)=80 & (5,4)=80; completely isolates west (col<4..5) from east!
    ds_p = _make_logistics_ds(
        rows=10, cols=10,
        logistics=LogisticsNetworkConfig(depots=(ResourceDepot("D", "D", 4, 3, ResourceCatalogue("c", (_engine_pkg("U", 4, 3),))),)),
        landcover=lc_pinch2, horizon_steps=4,
    )
    ctrl_p = MultiAgentController((), ds_p)
    assert ctrl_p.logistics_manager is not None
    ok_pinch, rsn_pinch = ctrl_p.logistics_manager.request_mobilisation(
        "U", (5, 5), sim_state=run_simulation(ds_p, ignitions=[], config=SimulationConfig(horizon_steps=1, enable_agents=True)).initial_state, step=0, elapsed_minutes=0.0
    )
    assert not ok_pinch and rsn_pinch == "UNREACHABLE_WATER_OR_TERRAIN_BLOCKED"


def test_cases_m_to_r_water_access_refill_and_calibration() -> None:
    lc = np.full((12, 12), 10, dtype=np.int32)
    lc[2, 2:5] = WATER_LANDCOVER_CODE

    # N: WaterSource with NO WaterAccessPoint
    src_no_ap = WaterSource("SRC_LAKE_RAW", "Raw Lake", water_cells=((2, 2), (2, 3)), available_water_litres=5000.0)
    eng = _engine_pkg("ENG1", 5, 5, water_cap=1000.0, water_rem=0.0, lpu=20.0)
    crew_no_app = _engine_pkg("GC1", 5, 6, category=ResourceCategory.GROUND_CREW, include_apparatus=False, water_cap=None, water_rem=None, lpu=None, refill_ok=False)
    ds_n = _make_logistics_ds(rows=12, cols=12, units=(eng,), logistics=LogisticsNetworkConfig(water_sources=(src_no_ap,)), landcover=lc)
    c_n = MultiAgentController(ds_n.units, ds_n)
    assert c_n.logistics_manager is not None
    sim_s = run_simulation(ds_n, ignitions=[IgnitionEvent("i1", 10, 10, 0, 1.0)], config=SimulationConfig(horizon_steps=1, enable_agents=True)).initial_state
    ok_n, rsn_n = c_n.logistics_manager.request_water_refill("ENG1", sim_state=sim_s, incident_states=c_n.states, step=0, elapsed_minutes=0.0)
    assert not ok_n and rsn_n == "NO_CONFIGURED_WATER_ACCESS_POINTS"

    # M, O, P, Q: Bounded lake (600 L) + AccessPoint permitting TYPE_3_ENGINE only at (5, 5)
    src_fin = WaterSource("SRC_RESERVE", "Draft Basin", water_cells=((2, 4),), available_water_litres=600.0)
    ap = WaterAccessPoint("AP_1", "SRC_RESERVE", row=3, col=4, extraction_rate_litres_per_min=50.0, permitted_apparatus_types=("TYPE_3_ENGINE",))
    eng_wrong_type = _engine_pkg("TNK_WRONG", 5, 7, apparatus_type="NON_DRAFTING_VEHICLE", water_cap=1000.0, water_rem=200.0, lpu=20.0)
    ds_m = _make_logistics_ds(rows=12, cols=12, units=(eng, crew_no_app, eng_wrong_type), logistics=LogisticsNetworkConfig(water_sources=(src_fin,), water_access_points=(ap,)), landcover=lc, horizon_steps=10)
    c_m = MultiAgentController(ds_m.units, ds_m)
    lm_m = c_m.logistics_manager
    assert lm_m is not None

    # O: Incompatible apparatus/crew rejected cleanly
    ok_gc, rsn_gc = lm_m.request_water_refill("GC1", sim_state=sim_s, incident_states=c_m.states, step=0, elapsed_minutes=0.0)
    assert not ok_gc and "NO_APPARATUS" in rsn_gc
    ok_wt, rsn_wt = lm_m.request_water_refill("TNK_WRONG", sim_state=sim_s, incident_states=c_m.states, step=0, elapsed_minutes=0.0)
    assert not ok_wt and "APPARATUS_TYPE_INCOMPATIBLE" in rsn_wt

    # Q: Empty calibrated tank blocked from dispatching directly before refilling
    plan_dry = c_m.dispatch_policy.plan_dispatch(c_m.states, sim_s, ds_m, step=0, elapsed_minutes=0.0, traversability_policy=c_m.config.traversability)
    assert any(rej.unit_id == "ENG1" and "WATER_TANK_EMPTY" in rej.reason for rej in plan_dry.rejections)

    # M & P: Dispatch ENG1 to draft 600 L at 50 L/min (12 min fill after ~223 m / 0.9 min travel)
    ok_rf, st_rf = lm_m.request_water_refill("ENG1", sim_state=sim_s, incident_states=c_m.states, step=0, elapsed_minutes=0.0)
    assert ok_rf and st_rf == "TRAVELLING_TO_WATER"
    lm_m.step_advance(incident_states=c_m.states, sim_state=sim_s, step=0, elapsed_start=0.0, elapsed_end=10.0, dt_minutes=10.0)
    assert lm_m.records["ENG1"].lifecycle_state == ResourceLifecycleState.REFILLING
    lm_m.step_advance(incident_states=c_m.states, sim_state=sim_s, step=1, elapsed_start=10.0, elapsed_end=20.0, dt_minutes=10.0)
    assert lm_m.records["ENG1"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert c_m.states["ENG1"].remaining_water_litres == pytest.approx(600.0)
    assert lm_m.water_sources["SRC_RESERVE"].operational_status == StagingStatus.DEPLETED
    assert lm_m.water_sources["SRC_RESERVE"].available_water_litres == pytest.approx(0.0)

    # R: Missing water calibration preserves abstract suppression behaviour without fake tank empty
    u_uncal = _engine_pkg("ENG_UNCAL", 5, 5, water_cap=1000.0, water_rem=1000.0, lpu=None)
    ds_r = _make_logistics_ds(rows=12, cols=12, units=(u_uncal,), horizon_steps=4)
    res_r = run_simulation(ds_r, ignitions=[IgnitionEvent("ig1", 6, 5, 0, 1.0)], config=SimulationConfig(horizon_steps=3, enable_agents=True), spread_model=PhysicsInformedSpreadModel())
    assert res_r.final_agent_states["ENG_UNCAL"].capacity_consumed_units > 0.0
    assert res_r.final_agent_states["ENG_UNCAL"].remaining_water_litres == 1000.0


def test_cases_s_t_recovery_and_clearance_gates() -> None:
    eng = _engine_pkg("ENG_REC", 4, 4)
    pol = RecoveryPolicyConfig(
        recovery_kind=RecoveryKind.EQUIPMENT_MAINTENANCE,
        recovery_duration_minutes=15.0,
        require_maintenance_clearance=True,
        require_fatigue_clearance=False,
    )
    ds = _make_logistics_ds(units=(eng,), logistics=LogisticsNetworkConfig(recovery_policies={"ENG_REC": pol}), horizon_steps=6)
    ctrl = MultiAgentController(ds.units, ds)
    lm = ctrl.logistics_manager
    assert lm is not None
    sim_s = run_simulation(ds, ignitions=[IgnitionEvent("i1", 8, 8, 0, 1.0)], config=SimulationConfig(horizon_steps=1, enable_agents=True)).initial_state

    ok_rec, st_rec = lm.start_recovery("ENG_REC", incident_states=ctrl.states, step=0, elapsed_minutes=0.0)
    assert ok_rec and st_rec == "RECOVERING"

    # Step 0..10 (recovery_remaining=5.0), Step 10..20 (time elapses, but maintenance_cleared is False!)
    lm.step_advance(incident_states=ctrl.states, sim_state=sim_s, step=0, elapsed_start=0.0, elapsed_end=10.0, dt_minutes=10.0)
    assert lm.records["ENG_REC"].lifecycle_state == ResourceLifecycleState.RECOVERING
    lm.step_advance(incident_states=ctrl.states, sim_state=sim_s, step=1, elapsed_start=10.0, elapsed_end=20.0, dt_minutes=10.0)
    # T: Must remain blocked when maintenance clearance not granted
    assert lm.records["ENG_REC"].lifecycle_state == ResourceLifecycleState.RECOVERING
    assert lm.records["ENG_REC"].unavailability_reason == "MAINTENANCE_CLEARANCE_REQUIRED"

    # S: Grant clearance and advance next step -> transitions back to AVAILABLE
    lm.set_recovery_clearances("ENG_REC", maintenance_cleared=True)
    lm.step_advance(incident_states=ctrl.states, sim_state=sim_s, step=2, elapsed_start=20.0, elapsed_end=30.0, dt_minutes=10.0)
    assert lm.records["ENG_REC"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert ctrl.states["ENG_REC"].status.value == "AVAILABLE"


def test_cases_u_v_demand_arrivals_and_cancellation() -> None:
    inc_weak = _engine_pkg("INC_W", 2, 2, eff=0.6)
    dep_strong = _engine_pkg("DEP_S", 1, 1, speed=4.0, eff=1.5)
    depot = ResourceDepot("DEP", "North Staging", 1, 1, ResourceCatalogue("c", (dep_strong,)), mobilisation_delay_minutes=10.0)
    ds = _make_logistics_ds(units=(inc_weak,), logistics=LogisticsNetworkConfig(depots=(depot,)), horizon_steps=10)
    cfg = SimulationConfig(horizon_steps=10, seed=5, enable_agents=True)
    ckpt0 = prepare_stage1_checkpoint(
        capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            ignitions=[
                IgnitionEvent("ig1", 5, 5, 0, 1.0),
                IgnitionEvent("ig2", 5, 6, 0, 1.0),
                IgnitionEvent("ig3", 6, 5, 0, 1.0),
            ],
            retain_history=True,
        ),
        ds,
    )
    est0 = estimate_incident_resource_demand(project_causal_decision_checkpoint(ckpt0), ds)
    sched = schedule_logistics_actions(
        ckpt0.controller_snapshot.logistics_manager,
        est0,
        sim_state=ckpt0.current_state,
        dataset=ds,
        incident_states=dict(ckpt0.controller_snapshot.states),
        step=0,
        elapsed_minutes=0.0,
        execute_actions=False,
    )
    assert len(sched.mobilisations) >= 1

    # Advance 1 step via rolling horizon or checkpoint with forced logistics plan
    ckpt1 = ckpt0
    next_ck = advance_checkpoint_one_step(
        ckpt1, ds, forced_logistics_plan=sched
    )
    st1 = prepare_stage1_checkpoint(next_ck, ds)
    est1 = estimate_incident_resource_demand(project_causal_decision_checkpoint(st1), ds)
    # U: Incoming unit is in logistics_forecast, NOT yet in current deployable_inventory_count (still 1!)
    assert est1.inventory.configured_count == 1
    assert est1.logistics_forecast is not None
    assert (est1.logistics_forecast["mobilising_count"] + est1.logistics_forecast["travelling_incoming_count"]) == 1
    assert len(est1.logistics_forecast["incoming_arrivals_within_horizon"]) == 1

    # V: Cancel mobilisation when fire extinguished or no longer justified
    ctrl_c = next_ck.controller_snapshot.clone(freeze_buffers=False)
    ok_can, _ = ctrl_c.logistics_manager.cancel_mobilisation("DEP_S", step=1, elapsed_minutes=10.0, reason="FIRE_CONTAINED")
    assert ok_can
    assert ctrl_c.logistics_manager.records["DEP_S"].lifecycle_state in (
        ResourceLifecycleState.AVAILABLE,
        ResourceLifecycleState.RETURNING,
    )


def test_cases_w_x_y_checkpoint_isolation_and_large_inventory() -> None:
    # W: Split-run checkpoint equivalence with active depot mobilisation
    dep_r = _engine_pkg("DEP_X", 1, 1, speed=3.5)
    depot = ResourceDepot("D1", "Depot 1", 1, 1, ResourceCatalogue("c", (dep_r,)), mobilisation_delay_minutes=10.0)
    inc_u = _engine_pkg("INC_1", 14, 14)
    ds = _make_logistics_ds(units=(inc_u,), logistics=LogisticsNetworkConfig(depots=(depot,)), horizon_steps=10)
    cfg = SimulationConfig(horizon_steps=6, seed=17, enable_agents=True)
    ign = [
        IgnitionEvent("i1", 7, 7, 0, 1.0),
        IgnitionEvent("i2", 7, 8, 0, 1.0),
        IgnitionEvent("i3", 8, 7, 0, 1.0),
    ]

    ckpt_s1 = prepare_stage1_checkpoint(
        capture_simulation_checkpoint(ds, at_step=0, boundary=CheckpointBoundary.POST_STEP, config=cfg, spread_model=PhysicsInformedSpreadModel(), dispatch_policy=HoldIdleDispatchPolicy(), ignitions=ign, retain_history=True),
        ds,
    )
    est0 = estimate_incident_resource_demand(project_causal_decision_checkpoint(ckpt_s1), ds)
    plan0 = schedule_logistics_actions(
        ckpt_s1.controller_snapshot.logistics_manager, est0, sim_state=ckpt_s1.current_state, dataset=ds,
        incident_states=dict(ckpt_s1.controller_snapshot.states), step=0, elapsed_minutes=0.0, execute_actions=False,
    )
    assert len(plan0.mobilisations) >= 1
    ck1 = advance_checkpoint_one_step(ckpt_s1, ds, forced_logistics_plan=plan0)
    cont_a = continue_simulation_from_checkpoint(ck1, ds)
    ck3 = advance_checkpoint_one_step(advance_checkpoint_one_step(ck1, ds), ds)
    cont_b = continue_simulation_from_checkpoint(ck3, ds)
    assert cont_a.final_agent_states.keys() == cont_b.final_agent_states.keys()
    assert cont_a.final_agent_states["DEP_X"].position == cont_b.final_agent_states["DEP_X"].position
    assert cont_a.metrics.burned_cells == cont_b.metrics.burned_cells

    # X: Two concurrent API sessions share no mutable logistics/depot state + test /logistics HTTP endpoint
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    mgr = SimulationSessionManager(cat)
    s1 = mgr.create_session("WOODLAND_BASELINE", horizon_steps=4)
    s2 = mgr.create_session("TERRAIN_BOUNDARIES", horizon_steps=4)
    app = FirelineAppState(catalogue=cat, sessions=mgr)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
        conn.request("GET", f"/api/simulations/{s1['session_id']}/logistics", headers={"Host": f"127.0.0.1:{srv.server_port}"})
        p1 = json.loads(conn.getresponse().read().decode("utf-8"))
        conn.request("GET", f"/api/simulations/{s2['session_id']}/logistics", headers={"Host": f"127.0.0.1:{srv.server_port}"})
        p2 = json.loads(conn.getresponse().read().decode("utf-8"))
        # Real Ooty & baseline have no fabricated depots
        assert p1["configured"] is False and p1["depots"] == [] and len(p1["resources"]) == 4
        assert p2["configured"] is False and p2["depots"] == [] and len(p2["resources"]) == 4
    finally:
        srv.shutdown()
        srv.server_close()

    # Y: Large variable inventory (10 units split across incident + 2 depots) with rolling horizon
    inc_4 = tuple(_engine_pkg(f"I{i}", 14, 1 + i) for i in range(4))
    dep_a = ResourceDepot("DA", "Depot A", 1, 1, ResourceCatalogue("ca", tuple(_engine_pkg(f"DA_{i}", 1, 1) for i in range(3))), mobilisation_delay_minutes=10.0)
    dep_b = ResourceDepot("DB", "Depot B", 1, 14, ResourceCatalogue("cb", tuple(_engine_pkg(f"DB_{i}", 1, 14) for i in range(3))), mobilisation_delay_minutes=10.0)
    ds_big = _make_logistics_ds(
        rows=16, cols=16, units=inc_4, logistics=LogisticsNetworkConfig(depots=(dep_a, dep_b)), horizon_steps=8
    )
    rh = run_rolling_horizon(
        ds_big,
        ignitions=[IgnitionEvent("ig1", 8, 8, 0, 1.0)],
        config=SimulationConfig(horizon_steps=6, seed=20261219, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            candidate_gen_config=CandidateGenConfig(max_candidates=6, max_targets=6),
            schedule_logistics=True,
        ),
    )
    assert len(rh.step_records) == 6
    assert rh.latest_resource_demand is not None
    assert rh.latest_resource_demand.logistics_forecast is not None

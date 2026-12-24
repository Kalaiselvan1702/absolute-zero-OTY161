"""Phase 5 regression tests (Cases A-R): Typed firefighting resource contracts & heterogeneous fleets."""
from __future__ import annotations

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
    InvalidResourceLifecycleError,
    Layer2D,
    LayerProvenance,
    OperationalResourcePackage,
    PersonnelSpec,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    ResourceCatalogue,
    ResourceCategory,
    ResourceLifecycleState,
    SimulationConfig,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    WeatherStep,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    is_legal_resource_lifecycle_transition,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    run_simulation,
    validate_resource_lifecycle_transition,
)
from fireline.agents.controller import MultiAgentController
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, make_api_handler
from fireline.api.sessions import SimulationSessionManager
from fireline.optimization import (
    CandidateGenConfig,
    RollingHorizonConfig,
    estimate_incident_resource_demand,
    generate_candidate_plans,
    run_rolling_horizon,
)


def _prov(name: str = "test_phase5") -> LayerProvenance:
    return LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=name,
        units="unit",
    )


def _make_dataset(
    *,
    rows: int = 16,
    cols: int = 16,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    landcover: np.ndarray | None = None,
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
    lc = (
        landcover.astype(np.int32)
        if landcover is not None
        else np.full((rows, cols), 10, dtype=np.int32)
    )
    bm = (lc != 80).astype(np.uint8)
    fuel = np.where(bm == 1, 2.0, 0.0).astype(np.float32)
    moist = np.full((rows, cols), 11.0, dtype=np.float32)
    elev = np.full((rows, cols), 100.0, dtype=np.float32)
    slope = np.zeros((rows, cols), dtype=np.float32)
    aspect = np.zeros((rows, cols), dtype=np.float32)
    canopy = np.where(bm == 1, 0.7, 0.0).astype(np.float32)

    weather = WeatherSeries(
        records=pd.DataFrame(
            [
                {
                    "step": s,
                    "elapsed_minutes": s * 10,
                    "temperature_c": 28.0,
                    "relative_humidity_pct": 30.0,
                    "wind_speed_m_s": 7.0,
                    "wind_direction_from_deg": 270.0,
                    "precipitation_mm_per_10min": 0.0,
                    "provenance": "PHASE5_TEST",
                }
                for s in range(horizon_steps + 1)
            ]
        ),
        step_minutes=10,
        provenance=_prov("wx"),
    )
    return FirelineDataset(
        dataset_name="test_phase5_ds",
        dataset_status="SYNTHETIC_TEST_DATASET",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "slope_deg": Layer2D("slope_deg", slope, "deg", _prov("slope")),
            "aspect_deg": Layer2D("aspect_deg", aspect, "deg", _prov("aspect")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc"), is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", canopy, "fraction", _prov("canopy")),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov("bm"), is_categorical=True),
        },
        weather=weather,
        units=units,
    )


def _make_engine_package(
    rid: str,
    row: int,
    col: int,
    *,
    crew_id: str | None = None,
    apparatus_id: str | None = None,
    headcount: int | None = 4,
    water_cap: float | None = 1800.0,
    water_rem: float | None = 1800.0,
    litres_per_unit: float | None = None,
    max_intensity: float | None = None,
    supported_tasks: tuple[str, ...] = (),
    cap_prov: str = "CONFIGURED_SYNTHETIC_BENCHMARK_RATE",
) -> OperationalResourcePackage:
    cid = crew_id or f"crew_{rid}"
    aid = apparatus_id or f"eng_{rid}"
    crew = CrewSpec(
        crew_id=cid,
        personnel=(PersonnelSpec(personnel_id=f"pers_{rid}", headcount=headcount),)
        if headcount is not None
        else (),
        nominal_headcount=headcount,
        qualification_categories=("WILDLAND_ENGINE_CREW",),
        supported_task_categories=supported_tasks,
    )
    app = ApparatusSpec(
        apparatus_id=aid,
        apparatus_type="TYPE_3_ENGINE",
        transport_capacity_personnel=5,
        suppression_equipment=("HOSE_LINE", "FOAM_INJECTOR"),
        water_tank_capacity_litres=water_cap,
        remaining_water_litres=water_rem,
        refill_compatible=True if water_cap is not None else None,
    )
    caps = CapabilityContract(
        suppression_capacity_units=90.0,
        suppression_rate_units_per_min=1.8,
        suppression_effectiveness=1.0,
        effective_range_cells=1,
        water_tank_capacity_litres=water_cap,
        remaining_water_litres=water_rem,
        litres_per_suppression_unit=litres_per_unit,
        refill_compatible=True if water_cap is not None else None,
        travel_speed_m_s=4.5,
        max_traversable_slope_deg=35.0,
        max_fireline_intensity_kw_per_m=max_intensity,
        crew_size=headcount,
        supported_task_categories=supported_tasks,
        capability_provenance=cap_prov,
    )
    return OperationalResourcePackage(
        resource_id=rid,
        category=ResourceCategory.FIRE_ENGINE,
        row=row,
        col=col,
        capabilities=caps,
        crew=crew,
        apparatus=app,
    )


def test_case_a_legacy_abstract_unit_compatibility() -> None:
    u = UnitSpec("U01", 2, 2, 3.5, 90.0, 1.8, 10.0)
    pkg = u.as_resource_package()
    assert pkg.is_abstract_legacy is True
    assert pkg.category == ResourceCategory.ABSTRACT_LEGACY_UNIT
    assert pkg.total_personnel_headcount is None
    assert pkg.apparatus_count == 0
    assert pkg.water_tank_capacity_litres is None
    assert u.operating_profile_provenance == "SYNTHETIC_DEFAULT_DEMO_PROFILE"

    ds = _make_dataset(units=(u,))
    ctrl = MultiAgentController(ds.units, ds)
    snap = ctrl.states["U01"].to_snapshot_dict()
    assert snap["is_abstract_legacy"] is True
    assert snap["personnel_headcount"] is None
    assert snap["water_tank_capacity_litres"] is None


def test_cases_b_c_personnel_and_apparatus_no_double_counting() -> None:
    # Multi-personnel hand crew without apparatus
    p1 = PersonnelSpec("P_SUP", headcount=1, qualification_categories=("CREW_BOSS",))
    p2 = PersonnelSpec("P_FF", headcount=5, qualification_categories=("FFT2",))
    crew = CrewSpec(
        crew_id="CREW_01",
        personnel=(p1, p2),
        supported_task_categories=("ACTIVE_FRONT_SUPPRESSION", "FLANK_SUPPRESSION"),
    )
    assert crew.total_headcount == 6

    with pytest.raises(ValueError, match="nominal_headcount"):
        CrewSpec(crew_id="CREW_BAD", personnel=(p1, p2), nominal_headcount=4)

    # Fire engine with 4 crew members -> counted once (4 people, 1 apparatus, 1 operational package)
    eng = _make_engine_package("ENG_01", 3, 3, headcount=4, water_cap=2000.0, water_rem=2000.0)
    assert eng.total_personnel_headcount == 4
    assert eng.apparatus_count == 1

    cat = ResourceCatalogue(
        catalogue_id="mixed_hc",
        packages=(
            eng,
            OperationalResourcePackage(
                resource_id="HC_01",
                category=ResourceCategory.GROUND_CREW,
                row=4,
                col=4,
                crew=crew,
                apparatus=None,
                capabilities=CapabilityContract(
                    suppression_capacity_units=72.0,
                    suppression_rate_units_per_min=1.5,
                    suppression_effectiveness=1.0,
                    travel_speed_m_s=2.5,
                    crew_size=6,
                    capability_provenance="CONFIGURED_HAND_CREW_PROFILE",
                ),
            ),
        ),
    )
    summary = cat.summary_dict()
    assert summary["total_operational_packages"] == 2
    assert summary["configured_apparatus_count"] == 1
    assert summary["configured_crew_count"] == 2
    assert summary["exact_personnel_headcount"] == 10  # 4 + 6, zero double-count


def test_cases_d_e_heterogeneous_variable_fleet_above_four() -> None:
    packages = (
        _make_engine_package("E01", 2, 2, headcount=3, water_cap=1800.0, water_rem=1800.0),
        _make_engine_package("E02", 2, 5, headcount=3, water_cap=1800.0, water_rem=1800.0),
        OperationalResourcePackage(
            resource_id="GC01",
            category=ResourceCategory.GROUND_CREW,
            row=2,
            col=8,
            crew=CrewSpec("C_GC01", nominal_headcount=8),
            capabilities=CapabilityContract(
                suppression_capacity_units=80.0,
                suppression_rate_units_per_min=1.8,
                suppression_effectiveness=1.0,
                travel_speed_m_s=2.5,
                crew_size=8,
                capability_provenance="CONFIGURED_HAND_CREW_PROFILE",
            ),
        ),
        OperationalResourcePackage(
            resource_id="WT01",
            category=ResourceCategory.WATER_TENDER,
            row=2,
            col=11,
            crew=CrewSpec("C_WT01", nominal_headcount=2),
            apparatus=ApparatusSpec(
                "APP_WT01", "WATER_TENDER", water_tank_capacity_litres=8000.0, remaining_water_litres=8000.0
            ),
            capabilities=CapabilityContract(
                suppression_capacity_units=110.0,
                suppression_rate_units_per_min=2.0,
                suppression_effectiveness=1.0,
                water_tank_capacity_litres=8000.0,
                remaining_water_litres=8000.0,
                travel_speed_m_s=5.0,
                crew_size=2,
                capability_provenance="CONFIGURED_TENDER_PROFILE",
            ),
        ),
        OperationalResourcePackage(
            resource_id="SPEC01",
            category=ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
            row=13,
            col=2,
            crew=CrewSpec("C_SP01", nominal_headcount=4),
            capabilities=CapabilityContract(
                suppression_capacity_units=95.0,
                suppression_rate_units_per_min=2.2,
                suppression_effectiveness=1.2,
                travel_speed_m_s=3.2,
                max_traversable_slope_deg=55.0,
                crew_size=4,
                capability_provenance="CONFIGURED_SPECIALIST_PROFILE",
            ),
        ),
        UnitSpec("LEG01", 13, 13, 3.5, 90.0, 1.8, 10.0),
    )
    ds = _make_dataset(units=packages, horizon_steps=8)
    assert len(ds.units) == 6
    assert ds.resource_catalogue.total_packages == 6
    assert ds.resource_catalogue.counts_by_category["FIRE_ENGINE"] == 2
    assert ds.resource_catalogue.counts_by_category["ABSTRACT_LEGACY_UNIT"] == 1

    cfg = SimulationConfig(
        horizon_steps=6,
        seed=20261219,
        enable_agents=True,
    )
    ign = [IgnitionEvent("ig1", row=8, col=8, step=0, intensity=1.0)]
    rh = run_rolling_horizon(
        ds,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=4,
            candidate_gen_config=CandidateGenConfig(max_candidates=6, max_targets=6),
        ),
    )
    assert len(rh.simulation_result.final_agent_states) == 6
    cgen = generate_candidate_plans(
        project_causal_decision_checkpoint(
            prepare_stage1_checkpoint(
                capture_simulation_checkpoint(
                    ds,
                    at_step=1,
                    boundary=CheckpointBoundary.POST_STEP,
                    config=cfg,
                    spread_model=PhysicsInformedSpreadModel(),
                    ignitions=ign,
                ),
                ds,
            )
        ),
        ds,
        config=CandidateGenConfig(max_candidates=8, max_targets=6),
    )
    assert len(cgen.candidates) >= 2


def test_cases_f_g_h_validation_unknowns_and_water_separation() -> None:
    # F: Unique resource / crew / apparatus / personnel ID checks
    e1 = _make_engine_package("E01", 1, 1, crew_id="C1", apparatus_id="A1")
    e2_dup_crew = _make_engine_package("E02", 1, 2, crew_id="C1", apparatus_id="A2")
    with pytest.raises(ValueError, match="Duplicate crew_id"):
        ResourceCatalogue("dup_crew", (e1, e2_dup_crew))

    e2_dup_app = _make_engine_package("E02", 1, 2, crew_id="C2", apparatus_id="A1")
    with pytest.raises(ValueError, match="Duplicate apparatus_id"):
        ResourceCatalogue("dup_app", (e1, e2_dup_app))

    with pytest.raises(ValueError, match="Duplicate resource_id"):
        ResourceCatalogue("dup_rid", (e1, e1))

    # G: Unknown capabilities remain None cleanly
    blank = CapabilityContract()
    assert blank.crew_size is None
    assert blank.water_tank_capacity_litres is None
    assert blank.max_fireline_intensity_kw_per_m is None
    assert "water_tank_capacity_litres" in blank.unknown_capabilities
    assert "crew_size" in blank.unknown_capabilities

    # H: Water capacity validation + independence from lifecycle state
    with pytest.raises(ValueError):
        ApparatusSpec("A_BAD", "ENGINE", water_tank_capacity_litres=0.0)
    with pytest.raises(ValueError):
        ApparatusSpec("A_OVER", "ENGINE", water_tank_capacity_litres=1000.0, remaining_water_litres=1200.0)
    with pytest.raises(ValueError):
        ApparatusSpec("A_NOCAP", "ENGINE", water_tank_capacity_litres=None, remaining_water_litres=200.0)

    # Available unit with zero remaining water (or unavailable with water) must construct cleanly
    empty_avail = _make_engine_package("E_EMPTY", 1, 1, water_cap=1500.0, water_rem=0.0)
    assert empty_avail.lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert empty_avail.remaining_water_litres == 0.0

    unavail_with_water = OperationalResourcePackage(
        resource_id="E_DOWN",
        category=ResourceCategory.FIRE_ENGINE,
        row=1,
        col=2,
        lifecycle_state=ResourceLifecycleState.UNAVAILABLE,
        apparatus=ApparatusSpec("A_DOWN", "ENGINE", water_tank_capacity_litres=1500.0, remaining_water_litres=1200.0),
        capabilities=CapabilityContract(
            suppression_capacity_units=90.0,
            suppression_rate_units_per_min=1.8,
            water_tank_capacity_litres=1500.0,
            remaining_water_litres=1200.0,
            travel_speed_m_s=4.0,
        ),
    )
    assert unavail_with_water.lifecycle_state == ResourceLifecycleState.UNAVAILABLE
    assert unavail_with_water.remaining_water_litres == 1200.0


def test_case_i_calibrated_water_consumption_vs_uncalibrated_preservation() -> None:
    eng_cal = _make_engine_package(
        "E_CAL", 5, 5, water_cap=1000.0, water_rem=1000.0, litres_per_unit=20.0
    )
    eng_uncal = _make_engine_package(
        "E_UNCAL", 5, 6, water_cap=1000.0, water_rem=1000.0, litres_per_unit=None
    )
    ds = _make_dataset(units=(eng_cal, eng_uncal), horizon_steps=4)
    cfg = SimulationConfig(
        horizon_steps=3,
        seed=20261219,
        enable_agents=True,
    )
    res = run_simulation(
        ds,
        ignitions=[
            IgnitionEvent("i1", 6, 5, 0, 1.0),
            IgnitionEvent("i2", 6, 6, 0, 1.0),
        ],
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
    )
    st_cal = res.final_agent_states["E_CAL"]
    st_uncal = res.final_agent_states["E_UNCAL"]
    assert st_cal.capacity_consumed_units > 0.0
    assert st_cal.remaining_water_litres == pytest.approx(
        1000.0 - 20.0 * st_cal.capacity_consumed_units, rel=1e-4, abs=1e-2
    )
    # Without explicit litres_per_suppression_unit calibration, water must NOT be guessed
    assert st_uncal.capacity_consumed_units > 0.0
    assert st_uncal.remaining_water_litres == 1000.0


def test_case_j_valid_and_invalid_lifecycle_transitions() -> None:
    # Full valid cycle
    seq = [
        ResourceLifecycleState.AVAILABLE,
        ResourceLifecycleState.MOBILISING,
        ResourceLifecycleState.ASSIGNED,
        ResourceLifecycleState.TRAVELLING,
        ResourceLifecycleState.SUPPRESSING,
        ResourceLifecycleState.REFILLING,
        ResourceLifecycleState.AVAILABLE,
    ]
    for a, b in zip(seq, seq[1:]):
        assert is_legal_resource_lifecycle_transition(a, b)
        assert validate_resource_lifecycle_transition("R1", a, b) == b

    # Impossible transitions rejected
    illegal_pairs = [
        (ResourceLifecycleState.COOLDOWN, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.RECOVERING, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.REFILLING, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.UNAVAILABLE, ResourceLifecycleState.ASSIGNED),
        (ResourceLifecycleState.MOBILISING, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.AVAILABLE, ResourceLifecycleState.SUPPRESSING),
    ]
    for a, b in illegal_pairs:
        assert not is_legal_resource_lifecycle_transition(a, b)
        with pytest.raises(InvalidResourceLifecycleError):
            validate_resource_lifecycle_transition("R1", a, b)


def test_case_k_checkpoint_serialization_and_split_restoration() -> None:
    eng = _make_engine_package("E01", 4, 4, headcount=4, water_cap=1800.0, water_rem=1800.0, litres_per_unit=15.0)
    ds = _make_dataset(units=(eng,), horizon_steps=8)
    cfg = SimulationConfig(
        horizon_steps=6,
        seed=42,
        enable_agents=True,
    )
    ign = [IgnitionEvent("ig1", 5, 4, 0, 1.0)]
    full = run_simulation(ds, ignitions=ign, config=cfg, spread_model=PhysicsInformedSpreadModel())
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=ign,
        retain_history=True,
    )
    cont = continue_simulation_from_checkpoint(ckpt, ds)

    assert cont.final_agent_states["E01"].remaining_water_litres == pytest.approx(
        full.final_agent_states["E01"].remaining_water_litres
    )
    assert cont.final_agent_states["E01"].lifecycle_state == full.final_agent_states["E01"].lifecycle_state
    assert cont.snapshots[-1].unit_snapshots[0]["resource_category"] == "FIRE_ENGINE"
    assert cont.snapshots[-1].unit_snapshots[0]["personnel_headcount"] == 4


def test_cases_l_m_api_and_dynamic_partition_serialization() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    terrain_syn = cat.get_terrain_payload("synthetic_dev_v0_1")
    terrain_ooty = cat.get_terrain_payload("real_ooty_public_v1")
    assert "resource_catalogue_summary" in terrain_syn
    assert terrain_syn["units"][0]["is_abstract_legacy"] is True
    assert terrain_syn["units"][0]["personnel_headcount"] is None
    assert terrain_ooty["units"][0]["partition"] == "MAIN"
    assert "WEST" in terrain_syn["partition_stats"]

    # Test HTTP session unit snapshot & demand endpoint
    mgr = SimulationSessionManager(cat)
    sess = mgr.create_session("TERRAIN_BOUNDARIES", policy_mode="rolling_horizon", horizon_steps=4)
    sid = sess["session_id"]
    app = FirelineAppState(catalogue=cat, sessions=mgr)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", f"/api/simulations/{sid}/demand", headers={"Host": f"127.0.0.1:{port}"})
        r = conn.getresponse()
        assert r.status == 200
        d = json.loads(r.read().decode("utf-8"))
        assert d["capability_mapping_status"] == "ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING"
        assert d["headcount_demand_estimate"] is None
        assert d["configured_resource_summary"]["abstract_legacy_unit_count"] == 4
    finally:
        server.shutdown()
        server.server_close()


def test_cases_n_o_p_demand_abstract_vs_typed_and_shortfall() -> None:
    # N: Abstract legacy resources preserve abstract demand and emit missing real mapping
    leg_units = tuple(UnitSpec(f"U{i}", 2, 2 + i, 3.5, 90.0, 1.8, 10.0) for i in range(2))
    ds_leg = _make_dataset(units=leg_units, horizon_steps=6)
    cfg = SimulationConfig(horizon_steps=6, seed=7, enable_agents=True)
    ign = [IgnitionEvent("ig1", 8, 8, 0, 1.0)]
    ckpt_leg = prepare_stage1_checkpoint(
        capture_simulation_checkpoint(
            ds_leg,
            at_step=1,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            ignitions=ign,
        ),
        ds_leg,
    )
    est_leg = estimate_incident_resource_demand(project_causal_decision_checkpoint(ckpt_leg), ds_leg)
    assert est_leg.capability_mapping_status == "ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING"
    assert est_leg.headcount_demand_estimate is None
    assert est_leg.water_litres_demand_estimate is None
    assert est_leg.estimated_required_abstract_units >= 1

    # O & P: Configured typed engines with empty tank / restricted capacity produce shortfall cleanly
    eng_ok = _make_engine_package("E_OK", 2, 2, headcount=4, water_cap=2000.0, water_rem=2000.0, litres_per_unit=15.0)
    eng_dry = _make_engine_package("E_DRY", 2, 4, headcount=4, water_cap=2000.0, water_rem=0.0, litres_per_unit=15.0)
    ds_typed = _make_dataset(units=(eng_ok, eng_dry), horizon_steps=6)
    ckpt_typed = prepare_stage1_checkpoint(
        capture_simulation_checkpoint(
            ds_typed,
            at_step=1,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            ignitions=[IgnitionEvent("ig1", 8, 8, 0, 1.0), IgnitionEvent("ig2", 8, 9, 0, 1.0), IgnitionEvent("ig3", 9, 8, 0, 1.0)],
        ),
        ds_typed,
    )
    est_typed = estimate_incident_resource_demand(project_causal_decision_checkpoint(ckpt_typed), ds_typed)
    assert est_typed.capability_mapping_status == "CONFIGURED_TYPED_CAPABILITY_MAPPING"
    assert est_typed.headcount_demand_estimate is not None and est_typed.headcount_demand_estimate > 0
    assert est_typed.water_litres_demand_estimate is not None and est_typed.water_litres_demand_estimate > 0.0
    assert "FIRE_ENGINE" in est_typed.typed_demand_by_category
    assert est_typed.inventory.unavailable_reasons["E_DRY"] == "WATER_TANK_EMPTY"
    assert est_typed.shortfall.shortfall_abstract_units >= 1


def test_cases_q_r_deterministic_order_and_scenario_isolation() -> None:
    p1 = _make_engine_package("Z_ENG", 1, 1, litres_per_unit=20.0)
    p2 = _make_engine_package("A_ENG", 1, 2, litres_per_unit=20.0)
    c1 = ResourceCatalogue.from_mixed([p1, p2], catalogue_id="cat")
    c2 = ResourceCatalogue.from_mixed([p2, p1], catalogue_id="cat")
    assert [p.resource_id for p in c1.packages] == ["A_ENG", "Z_ENG"]
    assert c1.summary_dict() == c2.summary_dict()

    # Scenario isolation: two sessions/runs share no mutable tank or agent state
    ds_a = _make_dataset(units=(p1, p2), horizon_steps=4)
    ds_b = _make_dataset(units=(p1, p2), horizon_steps=4)
    cfg = SimulationConfig(horizon_steps=3, seed=99, enable_agents=True)
    r_burn = run_simulation(ds_a, ignitions=[IgnitionEvent("i1", 2, 1, 0, 1.0)], config=cfg, spread_model=PhysicsInformedSpreadModel())
    r_idle = run_simulation(
        ds_b,
        ignitions=[IgnitionEvent("i2", 14, 14, 0, 1.0)],
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert r_burn.final_agent_states["Z_ENG"].remaining_water_litres < 1800.0
    assert r_idle.final_agent_states["Z_ENG"].remaining_water_litres == 1800.0


def test_partial_mapping_intensity_limit_and_catalogue_summary() -> None:
    # Unverified productivity / missing headcount must keep headcount_demand_estimate=None
    gc_unknown = OperationalResourcePackage(
        resource_id="GC_UNK",
        category=ResourceCategory.GROUND_CREW,
        row=2,
        col=2,
        crew=CrewSpec("C_UNK", nominal_headcount=None),
        capabilities=CapabilityContract(
            suppression_capacity_units=80.0,
            suppression_rate_units_per_min=1.8,
            travel_speed_m_s=3.0,
            max_fireline_intensity_kw_per_m=10.0,  # strict intensity cap
            crew_size=None,
            capability_provenance="UNVERIFIED_ESTIMATE",
        ),
    )
    ds = _make_dataset(units=(gc_unknown,), horizon_steps=6)
    cfg = SimulationConfig(horizon_steps=6, seed=11, enable_agents=True)
    ckpt = prepare_stage1_checkpoint(
        capture_simulation_checkpoint(
            ds,
            at_step=1,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            ignitions=[IgnitionEvent("ig1", 8, 8, 0, 1.0)],
        ),
        ds,
    )
    est = estimate_incident_resource_demand(project_causal_decision_checkpoint(ckpt), ds)
    assert est.capability_mapping_status == "PARTIAL_TYPED_RESOURCES_MISSING_PRODUCTIVITY_MAPPING"
    assert est.headcount_demand_estimate is None
    assert est.water_litres_demand_estimate is None
    assert est.inventory.unavailable_reasons["GC_UNK"] == "NO_BURNOUT_FEASIBLE_OR_CAPACITY_MATCHED_TASK"
    assert any("MISSING_CREW_PRODUCTIVITY_MAPPING" in w for w in est.missing_input_warnings)
    assert any("MISSING_WATER_SUPPRESSION_CALIBRATION" in w for w in est.missing_input_warnings)

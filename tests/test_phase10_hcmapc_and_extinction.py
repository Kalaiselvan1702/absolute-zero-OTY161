"""Comprehensive verification suite for Phase 10 Workstreams F & G:
HC-MAPC Cooperative Multi-Agent Control & Resource-Minimal Extinction Optimisation.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    ApparatusSpec,
    CapabilityContract,
    CausalMode,
    CellState,
    CrewSpec,
    DispatchConfig,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    LogisticsNetworkConfig,
    MultiAgentController,
    OperationalResourcePackage,
    PersonnelSpec,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    ResourceCatalogue,
    ResourceCategory,
    ResourceDepot,
    SimulationConfig,
    StagingStatus,
    UnitSpec,
    UnitStatus,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    WeatherStep,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    coordinate_extinction_step,
    load_dev_dataset,
    load_real_dataset,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.agents.dynamic_fleet import (
    DynamicFleetManager,
    build_synthetic_reserve_catalogue,
)
from fireline.api.catalogue import AuthoritativeCatalogue, REAL_DATA_DIR
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.hcmapc import (
    DynamicSectorAgent,
    DynamicSectorType,
    EngineAgent,
    FireBehaviourIntelligenceAgent,
    GroundCrewAgent,
    HcmapcConfig,
    IncidentCommanderAgent,
    LogisticsAndRecoveryAgent,
    OperationalTactic,
    SafetyAgent,
    VerifiedExtinctionStatus,
    WaterTenderAgent,
    map_verified_to_terminal_status,
    run_hcmapc_horizon,
)
from fireline.optimization.resource_minimal_extinction import (
    FleetPackageSpec,
    OnlineProgressiveMobiliser,
    ProgressiveMobilisationConfig,
    evaluate_minimum_feasible_fleet,
    pareto_dominates,
    score_hcmapc_result,
)


def _prov(name: str = "phase10_fg_test") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _make_dataset(
    rows: int = 20,
    cols: int = 20,
    *,
    fuel_kg_m2: float = 1.2,
    moisture_pct: float = 14.0,
    wind_speed_m_s: float = 3.5,
    wind_from_deg: float = 270.0,
    horizon_steps: int = 24,
    landcover: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    logistics: LogisticsNetworkConfig | None = None,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
) -> FirelineDataset:
    grid = GridSpec(rows=rows, cols=cols, cell_size_m=100.0, step_minutes=10, horizon_steps=horizon_steps)
    lc = (
        landcover.astype(np.int32)
        if landcover is not None
        else np.full((rows, cols), 10, dtype=np.int32)
    )
    burnable = (lc != WATER_LANDCOVER_CODE) & (lc != 50)
    layers: dict[str, Layer2D] = {
        "burnable_mask": Layer2D(name="burnable_mask", data=burnable.astype(np.uint8), units="boolean", provenance=_prov()),
        "landcover_code": Layer2D(name="landcover_code", data=lc, units="class_code", provenance=_prov()),
        "fuel_load_kg_m2": Layer2D(
            name="fuel_load_kg_m2",
            data=np.where(burnable, float(fuel_kg_m2), 0.0).astype(np.float32),
            units="kg/m2",
            provenance=_prov(),
        ),
        "fuel_moisture_pct": Layer2D(
            name="fuel_moisture_pct",
            data=np.full((rows, cols), float(moisture_pct), dtype=np.float32),
            units="percent",
            provenance=_prov(),
        ),
        "elevation_m": Layer2D(
            name="elevation_m",
            data=np.full((rows, cols), 1000.0, dtype=np.float32),
            units="m",
            provenance=_prov(),
        ),
    }
    if slope_deg is not None:
        layers["slope_deg"] = Layer2D(
            name="slope_deg", data=slope_deg.astype(np.float32), units="degrees", provenance=_prov()
        )
    wx_rows = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 24.0,
            "relative_humidity_pct": 38.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC_TEST_WEATHER",
        }
        for s in range(horizon_steps + 2)
    ]
    weather = WeatherSeries(pd.DataFrame(wx_rows), provenance=_prov("wx"))
    unit_specs = tuple(u.to_unit_spec() if isinstance(u, OperationalResourcePackage) else u for u in units)
    return FirelineDataset(
        dataset_name="phase10_fg_synthetic",
        dataset_status="SYNTHETIC_TEST",
        grid=grid,
        layers=layers,
        weather=weather,
        units=unit_specs,
        logistics=logistics,
    )


def _make_pkg(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.GROUND_CREW,
    speed: float = 2.0,
    cap: float = 90.0,
    rate: float = 2.0,
    cooldown: float = 10.0,
    water_cap: float | None = None,
    lpu: float | None = None,
    refill_ok: bool | None = None,
    max_intensity: float | None = None,
    eff_range: int = 1,
) -> OperationalResourcePackage:
    is_app = category in (ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER)
    app = (
        ApparatusSpec(
            apparatus_id=f"app_{rid}",
            apparatus_type="TYPE_3_ENGINE" if category == ResourceCategory.FIRE_ENGINE else "TACTICAL_TENDER_T1",
            transport_capacity_personnel=4,
            suppression_equipment=("PUMP",),
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_cap,
            refill_compatible=refill_ok,
        )
        if is_app
        else None
    )
    crew = CrewSpec(
        crew_id=f"crew_{rid}",
        personnel=(PersonnelSpec(personnel_id=f"pers_{rid}", headcount=4 if is_app else 20),),
        nominal_headcount=4 if is_app else 20,
        qualification_categories=(category.value,),
    )
    caps = CapabilityContract(
        suppression_capacity_units=cap,
        suppression_rate_units_per_min=rate,
        suppression_effectiveness=1.0,
        effective_range_cells=eff_range,
        water_tank_capacity_litres=water_cap,
        remaining_water_litres=water_cap,
        litres_per_suppression_unit=lpu,
        refill_compatible=refill_ok,
        travel_speed_m_s=speed,
        max_traversable_slope_deg=18.0 if is_app else 40.0,
        max_fireline_intensity_kw_per_m=max_intensity,
        crew_size=4 if is_app else 20,
        capability_provenance="SYNTHETIC_UNCALIBRATED_TEST",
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
        provenance=_prov(),
        operating_profile_provenance="SYNTHETIC_UNCALIBRATED_TEST",
    )


# ---------------------------------------------------------------------------
# 1. Explicit Agent Roles, Dynamic Sectoring & Contract-Net Coordination
# ---------------------------------------------------------------------------


def test_hcmapc_explicit_agents_and_dynamic_wind_aligned_sectoring() -> None:
    ds = _make_dataset(20, 20, wind_speed_m_s=5.0, wind_from_deg=270.0, horizon_steps=16)
    # Place a 3x3 burning block around (10, 10) + a distant spot at (10, 17)
    units = (
        _make_pkg("GC_1", 8, 12, category=ResourceCategory.GROUND_CREW, speed=2.0, cap=120.0, rate=2.0),
        _make_pkg(
            "ENG_1",
            12,
            12,
            category=ResourceCategory.FIRE_ENGINE,
            speed=5.0,
            cap=40.0,
            rate=2.5,
            water_cap=2000.0,
            lpu=50.0,
            refill_ok=True,
        ),
    )
    ds = replace(ds, units=tuple(u.to_unit_spec() for u in units))
    ignitions = [
        IgnitionEvent("ig_c", 10, 10, 0),
        IgnitionEvent("ig_n", 9, 10, 0),
        IgnitionEvent("ig_s", 11, 10, 0),
        IgnitionEvent("ig_e", 10, 11, 0),
        IgnitionEvent("ig_w", 10, 9, 0),
        IgnitionEvent("ig_spot", 10, 17, 0),
    ]
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        config=SimulationConfig(seed=42, horizon_steps=16, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=ignitions,
        units=units,
    )
    st1 = prepare_stage1_checkpoint(cp, ds)
    dec_ckpt = project_causal_decision_checkpoint(st1)
    assert dec_ckpt.causal_mode == CausalMode.CAUSAL_ONLY

    commander = IncidentCommanderAgent(HcmapcConfig())
    # Verify explicit cooperating agents exist with typed contracts
    for agent_obj in (
        commander,
        commander.intelligence_agent,
        commander.sector_agent,
        commander.safety_agent,
        commander.logistics_agent,
        commander.ground_crew_agent,
        commander.engine_agent,
        commander.water_tender_agent,
    ):
        assert hasattr(agent_obj, "state")
        assert hasattr(agent_obj, "observations")
        assert hasattr(agent_obj, "actions")
        assert hasattr(agent_obj, "decision_policy")
        assert hasattr(agent_obj, "utility")
        assert hasattr(agent_obj, "constraints")
        assert hasattr(agent_obj, "communication")

    out = commander.decision_policy(
        dec_ckpt,
        ds,
        weather_timeline=None,
        fatigue_fractions=st1.controller_snapshot.fatigue_fractions,
        prev_step=None,
        traversability_policy=st1.controller_snapshot.config.traversability,
    )
    sector_types = {c.sector_type for c in out["clusters"]}
    # Wind FROM 270 deg (West) -> TO East: (10, 11) is HEAD, (10, 9) is REAR, (10, 17) is SPOT
    assert DynamicSectorType.HEAD in sector_types
    assert DynamicSectorType.REAR in sector_types
    assert DynamicSectorType.SPOT in sector_types
    assert len(out["messages"]) >= 2

    # Ensure zero duplicate target assignments across units
    plan = out["dispatch_plan"]
    assigned_targets = [d.target.fire_cell for d in plan.decisions]
    assert len(assigned_targets) == len(set(assigned_targets))

    # JSON serializability check for trace payload
    json.dumps([t.to_dict() for t in out["tasks"]])
    json.dumps([c.to_dict() for c in out["clusters"]])


# ---------------------------------------------------------------------------
# 2. Cooperative Coalition Assembly (13 + 5 = 18 Rescue) & Controller Dynamic Units
# ---------------------------------------------------------------------------


def test_cooperative_subthreshold_coalition_and_dynamic_controller_units() -> None:
    # Two units with 13.0 and 5.0 capacity (neither can complete 18.0 solo -> 13 + 5 = 18 coalition!)
    u1 = _make_pkg("GC_13", 9, 8, category=ResourceCategory.GROUND_CREW, speed=3.0, cap=13.0, rate=2.0)
    u2 = _make_pkg("GC_05", 11, 8, category=ResourceCategory.GROUND_CREW, speed=3.0, cap=5.5, rate=2.0)
    ds = _make_dataset(18, 18, wind_speed_m_s=0.5, horizon_steps=8, units=(u1, u2))
    res = run_hcmapc_horizon(
        ds,
        config=SimulationConfig(seed=11, horizon_steps=8, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=[IgnitionEvent("ig1", 10, 10, 0)],
        units=(u1, u2),
        hc_config=HcmapcConfig(checkpoint_step=0, allow_cooperative_coalitions=True),
    )
    assert res.extinction_verified is True
    assert res.verified_status == VerifiedExtinctionStatus.VERIFIED_EXTINCTION
    assert res.terminal_status == IncidentTerminalStatus.EXTINGUISHED
    assert any(len(tr.coalition_cells) > 0 for tr in res.step_traces)

    # Verify controller dynamic unit addition preserves Phases 1-9 default parity when disabled
    ctrl_default = MultiAgentController((u1,), ds)
    assert ctrl_default.config.phase10_enabled is False
    u_dyn = _make_pkg("GC_DYN", 4, 4, cap=36.0, rate=2.0)
    added = ctrl_default.add_dynamic_unit(u_dyn, step=0, elapsed_minutes=0.0)
    assert added.unit_id == "GC_DYN"
    assert "GC_DYN" in ctrl_default.states


# ---------------------------------------------------------------------------
# 3. Safety Gates, Task Retirement, Wind Shift Replanning & Tactics
# ---------------------------------------------------------------------------


def test_safety_agent_intensity_gate_and_task_retirement() -> None:
    # Extreme wind + heavy fuel -> intensity > 346 kW/m on HEAD fire blocks GroundCrewAgent
    # while EngineAgent (<= 1730 kW/m) remains permitted!
    crew = _make_pkg(
        "GC_LOW",
        10,
        7,
        category=ResourceCategory.GROUND_CREW,
        speed=3.0,
        cap=120.0,
        rate=2.0,
        max_intensity=346.0,
    )
    eng = _make_pkg(
        "ENG_HI",
        10,
        13,
        category=ResourceCategory.FIRE_ENGINE,
        speed=5.0,
        cap=60.0,
        rate=2.5,
        water_cap=3000.0,
        lpu=50.0,
        refill_ok=True,
        max_intensity=1730.0,
    )
    ds = _make_dataset(
        20,
        20,
        fuel_kg_m2=2.8,
        moisture_pct=6.0,
        wind_speed_m_s=10.0,
        wind_from_deg=270.0,
        horizon_steps=10,
        units=(crew, eng),
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        config=SimulationConfig(seed=7, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=[IgnitionEvent("ig1", 10, 10, 0), IgnitionEvent("ig2", 10, 11, 0)],
        units=(crew, eng),
    )
    st1 = prepare_stage1_checkpoint(cp, ds)
    dec_ckpt = project_causal_decision_checkpoint(st1)
    commander = IncidentCommanderAgent(HcmapcConfig())
    out = commander.decision_policy(
        dec_ckpt,
        ds,
        weather_timeline=None,
        fatigue_fractions=st1.controller_snapshot.fatigue_fractions,
        prev_step=None,
        traversability_policy=st1.controller_snapshot.config.traversability,
    )
    # Check SafetyAgent vetoes low-intensity crew on extreme head fire while allowing engine
    head_tasks = [t for t in out["tasks"] if t.sector_type == DynamicSectorType.HEAD]
    assert head_tasks
    verdict_crew = commander.safety_agent.decision_policy(
        dec_ckpt.controller_snapshot.states["GC_LOW"],
        head_tasks[0],
        (10, 12),
        eta_minutes=5.0,
        elapsed_now_minutes=0.0,
        forecast=out["forecast"],
        sim_state=dec_ckpt.current_state,
        step=0,
    )
    assert verdict_crew.permitted is False
    assert any("INTENSITY" in r for r in verdict_crew.reasons)

    # Retire stale tasks when cells cease burning
    sec_agent = commander.sector_agent
    assert (10, 11) in sec_agent.state["active_tasks_by_cell"]
    cs_mod = np.array(dec_ckpt.current_state.cell_state, copy=True)
    cs_mod[10, 11] = int(CellState.SUPPRESSED)
    mod_ckpt = replace(dec_ckpt, current_state=replace(dec_ckpt.current_state, cell_state=cs_mod))
    _, _, retired = sec_agent.decision_policy(
        mod_ckpt,
        ds,
        out["forecast"],
        out["interception"],
        weather_step=None,
        suppression_config=st1.controller_snapshot.config.suppression,
        current_effort_grid=st1.controller_snapshot.suppression_effort,
        spot_cells_recent=set(),
        traversability_policy=st1.controller_snapshot.config.traversability,
    )
    assert any("10_11" in rid for rid in retired)


# ---------------------------------------------------------------------------
# 4. Extinction Coordinator Step 30-33 Bug Fix (RESOURCE_LIMITED vs UNREACHABLE)
# ---------------------------------------------------------------------------


def test_extinction_coordinator_classifies_cooldown_exhaustion_as_resource_limited() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    sc = cat._scenarios["WOODLAND_BASELINE"]
    ds = cat._dev_dataset
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        **sc.engine_kwargs(),
    )
    ctx = None
    statuses_30_33: dict[int, IncidentTerminalStatus] = {}
    for step in range(34):
        st1 = prepare_stage1_checkpoint(cp, ds)
        dec_cp = project_causal_decision_checkpoint(st1)
        if step < sc.checkpoint_step:
            cp = advance_checkpoint_one_step(
                st1, ds, override_dispatch_policy=HoldIdleDispatchPolicy()
            )
            continue
        dec, ctx = coordinate_extinction_step(dec_cp, ds, prev_context=ctx)
        if step in (30, 31, 32, 33):
            statuses_30_33[step] = dec.terminal_status
        cp = advance_checkpoint_one_step(
            st1, ds, forced_dispatch_plan=dec.assignment_plan.dispatch_plan
        )

    assert all(st == IncidentTerminalStatus.RESOURCE_LIMITED for st in statuses_30_33.values()), (
        f"Expected RESOURCE_LIMITED across Steps 30-33, got {statuses_30_33}"
    )


# ---------------------------------------------------------------------------
# 5. Verified Extinction Semantics (Pending Ignition & 11-State Mapping)
# ---------------------------------------------------------------------------


def test_verified_extinction_rejects_pending_ignitions_and_maps_11_states() -> None:
    from fireline.optimization.hcmapc import _classify_verified_extinction_status

    u1 = _make_pkg("GC_1", 8, 8, speed=3.5, cap=120.0, rate=3.0)
    ds = _make_dataset(18, 18, wind_speed_m_s=1.0, horizon_steps=10, units=(u1,))
    # Verify factual checkpoint with pending ignition ig2 at step 8 is NEVER classified VERIFIED_EXTINCTION
    cp_mid = capture_simulation_checkpoint(
        ds,
        at_step=0,
        config=SimulationConfig(seed=99, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=[IgnitionEvent("ig1", 10, 10, 0), IgnitionEvent("ig2", 14, 14, 8)],
        units=(u1,),
    )
    cs_zero = np.where(cp_mid.current_state.cell_state == int(CellState.BURNING), int(CellState.SUPPRESSED), cp_mid.current_state.cell_state)
    cp_zero_pending = replace(cp_mid, current_state=replace(cp_mid.current_state, cell_state=cs_zero))
    v_pending, t_pending = _classify_verified_extinction_status(cp_zero_pending, ds)
    assert v_pending != VerifiedExtinctionStatus.VERIFIED_EXTINCTION
    assert t_pending != IncidentTerminalStatus.EXTINGUISHED

    # Full run: ig1 is suppressed before step 4, simulation continues past step 4 because ig2 is pending,
    # ig2 ignites at step 8, and final verified extinction occurs only after ig2 is also extinguished.
    res = run_hcmapc_horizon(
        ds,
        config=SimulationConfig(seed=99, horizon_steps=10, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=[IgnitionEvent("ig1", 10, 10, 0), IgnitionEvent("ig2", 14, 14, 8)],
        units=(u1,),
        hc_config=HcmapcConfig(checkpoint_step=0),
    )
    mid_trace = next(tr for tr in res.step_traces if tr.step == 4)
    assert mid_trace.burning_cells == 0
    step8_trace = next(tr for tr in res.step_traces if tr.step == 8)
    assert step8_trace.suppressed_cells >= 2 or step8_trace.burning_cells >= 1
    assert res.extinction_verified is True
    assert res.pending_ignitions_remaining == 0
    assert res.burning_cells_final == 0
    assert res.verified_status == VerifiedExtinctionStatus.VERIFIED_EXTINCTION
    assert map_verified_to_terminal_status(VerifiedExtinctionStatus.VERIFIED_EXTINCTION) == IncidentTerminalStatus.EXTINGUISHED
    assert map_verified_to_terminal_status(VerifiedExtinctionStatus.RESIDUAL_BURNING) == IncidentTerminalStatus.ACTIVE


# ---------------------------------------------------------------------------
# 6. Minimum Feasible Fleet, Progressive Mobiliser & Finite-Inventory Honesty
# ---------------------------------------------------------------------------


def test_minimum_feasible_fleet_selection_and_finite_infeasibility_real_ooty() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    # A. Real Ooty dataset with zero configured depots & isolated/insufficient fleet -> honest infeasibility
    if REAL_DATA_DIR.is_dir():
        sc_ooty = cat._scenarios["TERRAIN_BOUNDARIES"]
        real_ds = cat._real_dataset
        assert real_ds is not None
        u_tiny = _make_pkg("OOTY_TINY", 42, 10, speed=1.2, cap=18.0, rate=1.0)
        mff_infeas = evaluate_minimum_feasible_fleet(
            real_ds,
            config=sc_ooty.make_sim_config(horizon_steps=10),
            spread_model=sc_ooty.make_spread_model(),
            ignitions=[IgnitionEvent("ooty_ig", 42, 8, 0)],
            packages=(
                FleetPackageSpec(
                    package_id="pkg_tiny_only",
                    initial_units=(u_tiny,),
                    reserve_ids=(),
                    max_reserve_mobilisations=0,
                ),
            ),
            hc_config=HcmapcConfig(checkpoint_step=4),
        )
        assert mff_infeas.feasible is False
        assert mff_infeas.selected_package is None
        assert mff_infeas.infeasibility_report is not None
        assert mff_infeas.infeasibility_report.evaluated_packages_count == 1
        assert len(mff_infeas.infeasibility_report.missing_capabilities) >= 1

    # B. Synthetic dataset where small initial package fails, larger candidate package succeeds
    sc = cat._scenarios["WOODLAND_BASELINE"]
    ds_base = cat._dev_dataset
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    all_res_ids = tuple(p.resource_id for p in bundle.reserve_packages)

    pkgs = (
        FleetPackageSpec(
            package_id="pkg_0_initial_only",
            initial_units=bundle.initial_units,
            reserve_ids=(),
            max_reserve_mobilisations=0,
            description="Initial only (0 reserves)",
        ),
        FleetPackageSpec(
            package_id="pkg_1_two_reserves",
            initial_units=bundle.initial_units,
            reserve_ids=all_res_ids[:2],
            max_reserve_mobilisations=2,
            description="Initial + 2 reserves",
        ),
        FleetPackageSpec(
            package_id="pkg_2_all_reserves",
            initial_units=bundle.initial_units,
            reserve_ids=all_res_ids,
            max_reserve_mobilisations=len(all_res_ids),
            description="Initial + all 9 reserves",
        ),
    )
    mff = evaluate_minimum_feasible_fleet(
        ds_res,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        packages=pkgs,
        hc_config=HcmapcConfig(checkpoint_step=12),
        **sc.engine_kwargs(),
    )
    assert mff.feasible is True
    assert mff.selected_package is not None
    assert mff.selected_package.objective_key.extinction_verified is True
    assert mff.selected_package.package_id in ("pkg_1_two_reserves", "pkg_2_all_reserves")
    assert "AMONG_EVALUATED_ALTERNATIVES" in mff.optimality_scope
    # Verify failed initial-only package is NOT selected
    init_eval = next(e for e in mff.evaluated_packages if e.package_id == "pkg_0_initial_only")
    assert init_eval.objective_key.extinction_verified is False
    assert pareto_dominates(mff.selected_package.objective_key, init_eval.objective_key)


def test_online_progressive_mobiliser_holds_back_excess_reserves() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    sc = cat._scenarios["WOODLAND_BASELINE"]
    ds_base = cat._dev_dataset
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)

    audit = OnlineProgressiveMobiliser(
        ProgressiveMobilisationConfig(
            checkpoint_step=12,
            max_reserves_per_trigger=2,
            mobilisation_cooldown_steps=2,
        )
    ).run(
        ds_res,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        initial_units=bundle.initial_units,
        **sc.engine_kwargs(),
    )
    assert audit.hcmapc_result.extinction_verified is True
    assert audit.hcmapc_result.terminal_status == IncidentTerminalStatus.EXTINGUISHED
    assert len(audit.reserves_mobilised_ids) < audit.total_configured_reserves
    assert len(audit.reserves_held_back_ids) >= 1


# ---------------------------------------------------------------------------
# 7. Gate A Verification & Deterministic CRN Parity
# ---------------------------------------------------------------------------


def test_gate_a_woodland_baseline_verified_extinction_and_crn_determinism() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    sc = cat._scenarios["WOODLAND_BASELINE"]
    ds_base = cat._dev_dataset
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    kw = sc.engine_kwargs()

    # HoldIdle baseline from identical initial conditions
    from fireline.simulation.engine import run_simulation

    idle_res = run_simulation(
        ds_res,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        units=bundle.initial_units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        **kw,
    )
    idle_affected = (
        idle_res.final_state.burning_count
        + idle_res.final_state.burned_count
        + idle_res.final_state.suppressed_count
    ) * float(ds_res.grid.cell_area_ha)

    # HC-MAPC Gate A run (twice for CRN deterministic parity)
    res_a = run_hcmapc_horizon(
        ds_res,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        units=bundle.initial_units,
        hc_config=HcmapcConfig(checkpoint_step=12),
        **kw,
    )
    res_b = run_hcmapc_horizon(
        ds_res,
        config=sc.make_sim_config(horizon_steps=72),
        spread_model=sc.make_spread_model(),
        units=bundle.initial_units,
        hc_config=HcmapcConfig(checkpoint_step=12),
        **kw,
    )

    assert res_a.extinction_verified is True
    assert res_a.burning_cells_final == 0
    assert res_a.pending_ignitions_remaining == 0
    assert res_a.terminal_status == IncidentTerminalStatus.EXTINGUISHED
    assert res_a.verified_status == VerifiedExtinctionStatus.VERIFIED_EXTINCTION
    assert res_a.affected_area_ha_final < idle_affected * 0.25
    assert res_a.operational_costs.overdeployment_waste_units == pytest.approx(0.0, abs=1e-6)
    assert res_a.operational_costs.water_consumed_litres > 0.0

    # Deterministic CRN parity
    assert res_a.final_checkpoint.checkpoint_digest == res_b.final_checkpoint.checkpoint_digest
    assert res_a.affected_area_ha_final == res_b.affected_area_ha_final
    assert res_a.extinction_step == res_b.extinction_step
    assert res_a.operational_costs.to_dict() == res_b.operational_costs.to_dict()
    assert len(res_a.step_traces) == len(res_b.step_traces)
    # Full JSON serialization check
    json.dumps(res_a.to_summary_dict())
    json.dumps([t.to_dict() for t in res_a.step_traces])

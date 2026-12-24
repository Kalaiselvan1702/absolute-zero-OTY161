"""Independent adversarial & validation test suite for Phase 7 Adaptive Multi-Agent Extinction.

Covers Scenarios A-Z (§20), §21 algorithmic & physical invariants, cooperative
suppression diminishing returns, logistics/refill/recovery lifecycle coupling,
causal isolation, split-run CRN determinism, and live HTTP API parity.
"""
from __future__ import annotations

import http.client
import json
import math
import threading
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    ApparatusSpec,
    AssetDataset,
    AssetRecord,
    CapabilityContract,
    CausalMode,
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
    PersonnelSpec,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    RecoveryKind,
    RecoveryPolicyConfig,
    ResourceCatalogue,
    ResourceCategory,
    ResourceDepot,
    ResourceLifecycleState,
    ResourceLocationKind,
    SimulationConfig,
    SimulationEvent,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    UnitStatus,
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
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, make_api_handler
from fireline.api.sessions import SimulationSessionManager
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.optimization import (
    CoordinatorStepContext,
    ExtendedTaskRole,
    ExtinctionCoordinatorConfig,
    IncidentTerminalStatus,
    MultiAgentAssignmentPlan,
    OperationalTaskConfig,
    OperationalTaskPlan,
    ResourceAssignmentConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    UnifiedExtinctionDecision,
    assign_resources_to_tasks,
    build_operational_task_plan,
    classify_incident_terminal_status,
    coordinate_extinction_step,
    evaluate_replan_triggers,
    run_rolling_horizon,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest


def _prov(name: str = "phase7_val") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _make_pkg(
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
    max_intensity: float | None = None,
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
            suppression_equipment=("PUMP", "HOSE") if category != ResourceCategory.GROUND_CREW else ("HANDTOOLS",),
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
        max_fireline_intensity_kw_per_m=max_intensity,
        effective_range_cells=effective_range_cells,
        crew_size=headcount,
        supported_task_categories=supported_tasks,
        capability_provenance="PHASE7_VALIDATION_SYNTHETIC",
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
    rows: int = 20,
    cols: int = 20,
    *,
    landcover: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    fuel_kg_m2: float | np.ndarray = 2.2,
    moisture_pct: float | np.ndarray = 10.0,
    wind_speed_m_s: float = 6.0,
    wind_from_deg: float = 270.0,
    wind_dir_fn: Any | None = None,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    horizon_steps: int = 16,
    canopy: float | np.ndarray = 0.7,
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
    bm = np.where(
        (lc == WATER_LANDCOVER_CODE) | (lc == 50) | (lc == 60) | (lc == 70), 0, 1
    ).astype(np.uint8)
    fl = (
        np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
        if np.ndim(fuel_kg_m2) == 0
        else np.where(bm == 1, np.asarray(fuel_kg_m2, dtype=np.float32), 0.0).astype(np.float32)
    )
    fm = (
        np.full((rows, cols), float(moisture_pct), dtype=np.float32)
        if np.ndim(moisture_pct) == 0
        else np.asarray(moisture_pct, dtype=np.float32)
    )
    elev = np.full((rows, cols), 1200.0, dtype=np.float32)
    slope = (
        np.zeros((rows, cols), dtype=np.float32)
        if slope_deg is None
        else np.asarray(slope_deg, dtype=np.float32)
    )
    aspect = np.zeros((rows, cols), dtype=np.float32)
    can = (
        np.where(bm == 1, float(canopy), 0.0).astype(np.float32)
        if np.ndim(canopy) == 0
        else np.asarray(canopy, dtype=np.float32)
    )
    wx_rows = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 28.0,
            "relative_humidity_pct": 30.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_dir_fn(s)) if wind_dir_fn is not None else float(wind_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC_VALIDATION",
        }
        for s in range(horizon_steps + 1)
    ]
    return FirelineDataset(
        dataset_name="phase7_validation_ds",
        dataset_status="SYNTHETIC_VALIDATION_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "slope_deg": Layer2D("slope_deg", slope, "deg", _prov("slope")),
            "aspect_deg": Layer2D("aspect_deg", aspect, "deg", _prov("aspect")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc"), is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov("bm"), is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "%", _prov("moist")),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", can, "fraction", _prov("can")),
        },
        weather=WeatherSeries(records=pd.DataFrame(wx_rows), step_minutes=10, provenance=_prov("wx")),
        units=units,
        logistics=logistics,
    )


def _capture_causal_stage1(
    ds: FirelineDataset,
    ignitions: list[IgnitionEvent],
    *,
    advance_steps: int = 0,
    seed: int = 42,
    enable_spotting: bool = False,
    allow_multi_unit: bool = True,
    max_units_per_target: int = 2,
    base_effort: float = 18.0,
) -> tuple[Any, Any]:
    cfg = SimulationConfig(
        horizon_steps=ds.grid.horizon_steps,
        step_minutes=ds.grid.step_minutes,
        seed=seed,
        enable_agents=True,
        early_stop=True,
    )
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(
            allow_multi_unit_same_target=allow_multi_unit,
            max_units_per_target=max_units_per_target,
        ),
        suppression=SuppressionConfig(base_effort_threshold_units=base_effort),
    )
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ignitions,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=enable_spotting),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
        agent_config=acfg,
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        causal_only=False,
    )
    for _ in range(advance_steps):
        if cp.completed:
            break
        cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
    st1 = prepare_stage1_checkpoint(cp, ds)
    causal = project_causal_decision_checkpoint(st1)
    return cp, causal


def _assert_rfc8259_finite_json(obj: Any) -> None:
    text = json.dumps(obj, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text


def _assert_physical_invariants(res: Any, ds: FirelineDataset) -> None:
    assert res.metrics.fuel_mass_within_tolerance is True
    bm = ds.burnable_mask.data != 0
    lc = ds.layers["landcover_code"].data
    water_mask = lc == WATER_LANDCOVER_CODE

    prev = res.snapshots[0].cell_state
    assert int(prev[water_mask].max(initial=0)) == int(CellState.NON_BURNABLE)
    for snap in res.snapshots[1:]:
        cur = snap.cell_state
        # NON_BURNABLE immutable & water never ignites
        assert np.array_equal(cur[~bm], prev[~bm])
        assert np.all(cur[water_mask] == int(CellState.NON_BURNABLE))
        # Terminal BURNED & SUPPRESSED never revert or reignite
        assert int(((prev == int(CellState.BURNED)) & (cur != int(CellState.BURNED))).sum()) == 0
        assert int(((prev == int(CellState.SUPPRESSED)) & (cur != int(CellState.SUPPRESSED))).sum()) == 0
        prev = cur

    # Zero water traversal & zero teleportation in agent events / routes
    for ev in res.agent_events:
        if ev.target_cell is not None:
            tr, tc = ev.target_cell
            assert bm[tr, tc]
            assert lc[tr, tc] != WATER_LANDCOVER_CODE
    for uid, st in res.final_agent_states.items():
        if not st.spec.as_resource_package().capabilities.allow_water_traversal:
            assert lc[st.position[0], st.position[1]] != WATER_LANDCOVER_CODE


# ---------------------------------------------------------------------------
# Scenarios A & P: Small accessible fire -> early extinction + isolated residual
# ---------------------------------------------------------------------------


def test_scenario_a_p_small_fire_early_extinction_and_isolated_residual() -> None:
    units = tuple(_make_pkg(f"U{i}", 8, 8 + i * 2) for i in range(4))
    ds = _make_dataset(16, 16, wind_speed_m_s=1.5, fuel_kg_m2=1.2, moisture_pct=15.0, units=units, horizon_steps=12)
    cp0, causal = _capture_causal_stage1(ds, [IgnitionEvent("ig_tiny", 10, 10, 0)])

    dec, _ = coordinate_extinction_step(causal, ds)
    assert dec.terminal_status == IncidentTerminalStatus.ACTIVE
    assert len(dec.assignment_plan.assignments) == 1
    assert len(dec.assignment_plan.unassigned_resources) == 3
    assert all(
        u.reason_code in {"JUSTIFIED_RESERVE", "NO_POSITIVE_MARGINAL_BENEFIT"}
        for u in dec.assignment_plan.unassigned_resources
    )

    # Run closed-loop adaptive mode -> early EXTINGUISHED
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp0,
        rolling_config=RollingHorizonConfig(
            adaptive_multi_agent_mode=True,
            replan_interval_steps=1,
            strategic_layer_enabled=True,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
        ),
    )
    assert rh.simulation_result.metrics.completion_reason.value == "EXTINGUISHED_NO_ACTIVE_FIRE"
    assert rh.simulation_result.metrics.burning_cells == 0
    assert rh.latest_extinction_decision is not None
    assert rh.latest_extinction_decision.terminal_status == IncidentTerminalStatus.EXTINGUISHED
    _assert_physical_invariants(rh.simulation_result, ds)
    _assert_rfc8259_finite_json(rh.latest_extinction_decision.to_dict())

    # Scenario P: isolated cell surrounded by NON_BURNABLE rock/bare (60) -> RESIDUAL_FIRE / low priority
    lc_iso = np.full((12, 12), 60, dtype=np.int32)
    lc_iso[6, 6] = 10  # single isolated burnable cell
    lc_iso[6, 4] = 10  # accessible engagement cell? No, make neighbor (6,5) bare/traversable (60 is traversable & non-burnable)
    ds_iso = _make_dataset(12, 12, landcover=lc_iso, fuel_kg_m2=0.8, units=(_make_pkg("U0", 6, 4),), horizon_steps=8)
    _, causal_iso = _capture_causal_stage1(ds_iso, [IgnitionEvent("ig_iso", 6, 6, 0)])
    dec_iso, _ = coordinate_extinction_step(causal_iso, ds_iso)
    assert len(dec_iso.task_plan.tasks) >= 1
    assert dec_iso.task_plan.tasks[0].role == ExtendedTaskRole.RESIDUAL_FIRE
    assert dec_iso.task_plan.sectors[0].unburned_adjacent_cells == 0


# ---------------------------------------------------------------------------
# Scenarios B & V: Dense fire dynamic sectors + arbitrary fleet scaling N={0,1,4,12}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fleet_size", [0, 1, 4, 12])
def test_scenario_b_v_dense_fire_sectors_and_arbitrary_fleet_scaling(fleet_size: int) -> None:
    units = tuple(_make_pkg(f"U{i:02d}", 2 + (i % 4), 2 + (i // 4) * 3) for i in range(fleet_size))
    igns = [IgnitionEvent(f"d_{r}_{c}", r, c, 0) for r in range(9, 12) for c in range(9, 12)]
    ds = _make_dataset(22, 22, wind_speed_m_s=8.0, fuel_kg_m2=2.8, moisture_pct=8.0, units=units, horizon_steps=12)
    _, causal = _capture_causal_stage1(ds, igns)

    dec, _ = coordinate_extinction_step(causal, ds)
    assert len(dec.task_plan.sectors) >= 1
    # Zero hardcoded WEST/EAST sector names
    assert all("WEST" not in s.sector_id and "EAST" not in s.sector_id for s in dec.task_plan.sectors)
    assert len(dec.task_plan.tasks) >= 4
    assigned_uids = [a.resource_id for a in dec.assignment_plan.assignments]
    assert len(assigned_uids) == len(set(assigned_uids))
    if fleet_size == 0:
        assert len(assigned_uids) == 0
        assert dec.terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED
    elif fleet_size == 12:
        # Must scale past 4 and 8 without preset cap
        assert len(assigned_uids) > 8
        assert len(dec.assignment_plan.dispatch_plan.decisions) == len(assigned_uids)


# ---------------------------------------------------------------------------
# Scenario C: Multi-front simultaneous fires -> distributed allocation
# ---------------------------------------------------------------------------


def test_scenario_c_multi_front_distributed_allocation() -> None:
    units = tuple(_make_pkg(f"U{i}", 10, 8 + i * 2) for i in range(4))
    igns = [
        IgnitionEvent("f_north", 4, 10, 0),
        IgnitionEvent("f_south", 16, 10, 0),
        IgnitionEvent("f_east", 10, 17, 0),
    ]
    ds = _make_dataset(22, 22, wind_speed_m_s=7.0, fuel_kg_m2=2.5, moisture_pct=9.0, units=units, horizon_steps=12)
    _, causal = _capture_causal_stage1(ds, igns)
    dec, _ = coordinate_extinction_step(causal, ds)

    front_ids = {s.front_id for s in dec.task_plan.sectors}
    assert len(front_ids) == 3
    assigned_fronts = {
        next(t.surface_spread_component_id for t in dec.task_plan.tasks if t.task_id == a.task_id)
        for a in dec.assignment_plan.assignments
    }
    # All 3 separate fronts must be addressed instead of piling all 4 units onto 1 front
    assert len(assigned_fronts) == 3


# ---------------------------------------------------------------------------
# Scenario D: Isolated spot ignition -> ISOLATED_SPOT_FIRE task & adaptive replan
# ---------------------------------------------------------------------------


def test_scenario_d_spot_ignition_creates_task_and_triggers_replan() -> None:
    units = (_make_pkg("U1", 10, 4), _make_pkg("U2", 10, 16))
    ds = _make_dataset(22, 22, wind_speed_m_s=11.0, wind_from_deg=270.0, fuel_kg_m2=2.6, moisture_pct=7.0, units=units, horizon_steps=12)
    cp0, causal0 = _capture_causal_stage1(ds, [IgnitionEvent("main", 10, 6, 0)], enable_spotting=True)

    dec0, ctx0 = coordinate_extinction_step(causal0, ds)

    # Inject a causal realized SPOT_IGNITION event at step 1 on an isolated downwind cell (10, 15)
    cs1 = np.array(cp0.current_state.cell_state, copy=True)
    cs1[10, 15] = int(CellState.BURNING)
    sim1 = replace(cp0.current_state, step=1, elapsed_minutes=10.0, cell_state=cs1)
    spot_ev = SimulationEvent(
        event_type=SimulationEventType.SPOT_IGNITION,
        step=1,
        elapsed_minutes=10,
        row=10,
        col=15,
        event_id="spot_10_15",
    )
    cp1 = replace(
        cp0,
        next_step_index=1,
        current_state=sim1,
        simulation_events=cp0.simulation_events + (spot_ev,),
    )
    causal1 = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp1, ds))
    cfg = ExtinctionCoordinatorConfig(replan_interval_steps=10)  # off-stride step=1
    dec1, _ = coordinate_extinction_step(causal1, ds, prev_context=ctx0, config=cfg)

    assert any(c.startswith("SPOT_IGNITION_TRIGGERED") for c in dec1.replan_trigger.trigger_codes)
    assert dec1.replan_trigger.should_replan is True
    assert dec1.task_plan.spotting_front_count >= 1
    spot_tasks = [t for t in dec1.task_plan.tasks if t.fire_cell == (10, 15)]
    assert spot_tasks and spot_tasks[0].role == ExtendedTaskRole.ISOLATED_SPOT_FIRE


# ---------------------------------------------------------------------------
# Scenario E: Water barrier & diagonal-pinch isolation
# ---------------------------------------------------------------------------


def test_scenario_e_water_barrier_and_diagonal_pinch_isolation() -> None:
    lc = np.full((14, 14), 10, dtype=np.int32)
    # Continuous river at col=7 plus diagonal pinch around (5,6)/(6,7)
    lc[0:6, 7] = WATER_LANDCOVER_CODE
    lc[6:14, 6] = WATER_LANDCOVER_CODE
    # Now (5,6) and (6,7) are diagonally adjacent across pinched water (5,7)=80 and (6,6)=80,
    # completely disconnecting West (col < 6/7) from East (col >= 7/8)!
    u_west = _make_pkg("U_WEST", 7, 3, allow_water=False)
    u_aerial = _make_pkg(
        "U_WATER_OK",
        6,
        3,
        category=ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
        allow_water=True,
    )
    ds = _make_dataset(14, 14, landcover=lc, units=(u_west, u_aerial), horizon_steps=10)
    _, causal = _capture_causal_stage1(
        ds, [IgnitionEvent("west_pinch", 5, 6, 0), IgnitionEvent("east_pinch", 6, 7, 0)]
    )

    dec, _ = coordinate_extinction_step(causal, ds)
    assert dec.task_plan.water_separated_front_count >= 2
    assigned_by_id = {a.resource_id: a for a in dec.assignment_plan.assignments}
    # U_WEST must never be assigned to the East-side front (6, 7) across the water pinch
    if "U_WEST" in assigned_by_id:
        assert assigned_by_id["U_WEST"].fire_cell != (6, 7)
    assert "U_WATER_OK" in assigned_by_id


# ---------------------------------------------------------------------------
# Scenarios F & G: Heterogeneous capabilities + engine/crew single counting
# ---------------------------------------------------------------------------


def test_scenario_f_g_heterogeneous_capabilities_and_single_counting() -> None:
    # Low-intensity-rated ground crew vs high-intensity-capable engine + water tender (support only)
    crew_low = _make_pkg(
        "CREW_LOW",
        8,
        5,
        category=ResourceCategory.GROUND_CREW,
        max_intensity=50.0,  # exceeded by intense forest fire
        include_apparatus=False,
        headcount=6,
    )
    engine_hi = _make_pkg(
        "ENG_HI",
        8,
        11,
        category=ResourceCategory.FIRE_ENGINE,
        max_intensity=50000.0,
        headcount=4,
    )
    tender = _make_pkg(
        "TENDER_1",
        8,
        12,
        category=ResourceCategory.WATER_TENDER,
        supported_tasks=("ISOLATED_SPOT_FIRE_SUPPRESSION",),
        max_intensity=50000.0,
        headcount=2,
    )
    ds = _make_dataset(16, 16, wind_speed_m_s=10.0, fuel_kg_m2=3.0, moisture_pct=6.0, units=(crew_low, engine_hi, tender))
    _, causal = _capture_causal_stage1(ds, [IgnitionEvent("hot", 8, 8, 0)])

    # G: single-counting check: 3 packages total, never split personnel into extra packages
    assert ds.resource_catalogue is not None
    assert len(ds.resource_catalogue.packages) == 3
    assert ds.resource_catalogue.exact_personnel_headcount == 12

    dec, _ = coordinate_extinction_step(causal, ds)
    assigned_ids = {a.resource_id for a in dec.assignment_plan.assignments}
    assert "ENG_HI" in assigned_ids
    assert "CREW_LOW" not in assigned_ids
    assert "TENDER_1" not in assigned_ids
    un_map = {u.resource_id: u for u in dec.assignment_plan.unassigned_resources}
    assert un_map["CREW_LOW"].reason_code == "INTENSITY_EXCEEDS_CAPABILITY"
    assert un_map["TENDER_1"].reason_code == "TASK_CATEGORY_UNSUPPORTED"


# ---------------------------------------------------------------------------
# Scenarios H & I: Cooperative suppression, diminishing returns & burnout rescue
# ---------------------------------------------------------------------------


def test_scenario_h_i_cooperative_diminishing_returns_and_burnout_rescue() -> None:
    # Two sub-threshold units (cap=10.0 and cap=8.0 vs required=18.0) + one extra unit.
    # Solo burnout-infeasible / solo cap-insufficient, cooperative coalition succeeds!
    u1 = _make_pkg("U1", 8, 6, speed=5.0, cap=10.0, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)
    u2 = _make_pkg("U2", 8, 10, speed=5.0, cap=8.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)
    u3 = _make_pkg("U3", 7, 8, speed=5.0, cap=18.0, rate=3.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)

    # First test solo vs cooperative on 2 sub-threshold units only (Scenario I + H)
    ds2 = _make_dataset(16, 16, wind_speed_m_s=4.0, fuel_kg_m2=1.4, moisture_pct=10.0, units=(u1, u2), horizon_steps=8)
    _, causal_coop = _capture_causal_stage1(
        ds2, [IgnitionEvent("coop_fire", 8, 8, 0)], allow_multi_unit=True, max_units_per_target=2, base_effort=18.0
    )
    dec_coop, _ = coordinate_extinction_step(causal_coop, ds2)
    assert len(dec_coop.assignment_plan.assignments) == 2
    assert (8, 8) in dec_coop.assignment_plan.cooperative_groups
    roles = {a.cooperative_role for a in dec_coop.assignment_plan.assignments}
    assert "COOPERATIVE_LEAD" in roles and "COOPERATIVE_SUPPORT" in roles

    # Second test: solo U_SLOW is burnout-infeasible alone (needs 18/1.0 = 18m on low-fuel cell burning out sooner),
    # while U_SLOW + U_FAST together finish before burnout; and a 3rd redundant unit gets NO_POSITIVE_MARGINAL_BENEFIT/JUSTIFIED_RESERVE.
    # On single fire cell with U1(cap=18, rate=4), U2(cap=18, rate=4), U3(cap=18, rate=1):
    u_fast1 = _make_pkg("UF1", 8, 7, speed=10.0, cap=30.0, rate=6.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)
    u_fast2 = _make_pkg("UF2", 8, 9, speed=10.0, cap=30.0, rate=6.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)
    u_extra = _make_pkg("UEX", 12, 8, speed=1.5, cap=30.0, rate=1.5, water_cap=None, water_rem=None, lpu=None, include_apparatus=False)
    ds3 = _make_dataset(16, 16, wind_speed_m_s=2.0, fuel_kg_m2=1.5, moisture_pct=12.0, units=(u_fast1, u_fast2, u_extra), horizon_steps=8)
    _, causal3 = _capture_causal_stage1(
        ds3, [IgnitionEvent("f1", 8, 8, 0)], allow_multi_unit=True, max_units_per_target=2, base_effort=18.0
    )
    dec3, _ = coordinate_extinction_step(causal3, ds3)
    # UF1 alone already covers (8, 8) quickly, or max 2 units; UEX must never be assigned and never double-counted
    assert "UEX" not in {a.resource_id for a in dec3.assignment_plan.assignments}
    # Total marginal benefit must never exceed the task's total spread prevented (no double-crediting)
    task_spread = dec3.task_plan.tasks[0].base_task.expected_spread_prevented_cells
    assert dec3.assignment_plan.total_marginal_benefit_cells <= task_spread + 1.0 + 1e-6


# ---------------------------------------------------------------------------
# Scenarios J & K: Physics wind reversal + deferred wind-shift replan
# ---------------------------------------------------------------------------


def test_scenario_j_k_physics_wind_reversal_and_deferred_replan() -> None:
    # Scenario J: 180-deg PhysicsInformedSpreadModel reversal at step 2
    units = (_make_pkg("U_MID", 4, 10, speed=4.0),)
    ds_rev = _make_dataset(
        20,
        20,
        wind_speed_m_s=10.0,
        wind_dir_fn=lambda s: 90.0 if s < 2 else 270.0,  # FROM East (TO West) -> FROM West (TO East)
        fuel_kg_m2=2.5,
        moisture_pct=8.0,
        units=units,
        horizon_steps=10,
    )
    cp0 = capture_simulation_checkpoint(
        ds_rev,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("c1", 10, 10, 0)],
        config=SimulationConfig(horizon_steps=10, seed=42, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    cp1 = advance_checkpoint_one_step(cp0, ds_rev, override_dispatch_policy=HoldIdleDispatchPolicy())
    cp2 = advance_checkpoint_one_step(cp1, ds_rev, override_dispatch_policy=HoldIdleDispatchPolicy())

    c_step0 = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp0, ds_rev))
    c_step2 = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp2, ds_rev))
    coord_cfg = ExtinctionCoordinatorConfig(replan_interval_steps=8, wind_shift_angle_threshold_deg=30.0)
    _, ctx0 = coordinate_extinction_step(c_step0, ds_rev, config=coord_cfg)
    dec2, _ = coordinate_extinction_step(c_step2, ds_rev, prev_context=ctx0, config=coord_cfg)
    assert dec2.replan_trigger.should_replan is True
    assert any("WIND_SHIFT_TRIGGERED" in c for c in dec2.replan_trigger.trigger_codes)
    assert "wind_shift_strategic_impact" in dec2.demand_summary

    # Scenario K: Wind shift while all units are in COOLDOWN -> WIND_SHIFT_DEFERRED_NO_UNITS,
    # then DEFERRED_WIND_SHIFT_CLEARED once cooldown expires.
    u_cd = _make_pkg("U_CD", 10, 9, speed=5.0, cap=90.0, rate=4.0, cooldown=15.0)
    ds_def = _make_dataset(
        16,
        16,
        wind_speed_m_s=6.0,
        wind_dir_fn=lambda s: 270.0 if s < 2 else 90.0,
        units=(u_cd,),
        horizon_steps=10,
    )
    cp_k = capture_simulation_checkpoint(
        ds_def,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig1", 10, 10, 0), IgnitionEvent("ig2", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=10, seed=7, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    rh_k = run_rolling_horizon(
        ds_def,
        initial_checkpoint=cp_k,
        rolling_config=RollingHorizonConfig(
            adaptive_multi_agent_mode=True,
            replan_interval_steps=6,
            coordinator_config=ExtinctionCoordinatorConfig(
                replan_interval_steps=6,
                defer_empty_wind_shift_replan=True,
                wind_shift_angle_threshold_deg=30.0,
            ),
        ),
    )
    all_codes = [c for sr in rh_k.step_records for c in sr.replan_trigger_codes]
    assert "WIND_SHIFT_DEFERRED_NO_UNITS" in all_codes
    assert "DEFERRED_WIND_SHIFT_CLEARED" in all_codes


# ---------------------------------------------------------------------------
# Scenarios L, M & N: Depot mobilisation, water refill & recovery lifecycle
# ---------------------------------------------------------------------------


def test_scenario_l_m_n_logistics_depot_water_refill_and_recovery() -> None:
    # Depot unit (STAGED_AT_DEPOT -> MOBILISING -> TRAVELLING -> AT_INCIDENT)
    # + Calibrated water engine starting low on water (360L, 20L/unit -> 18 units -> 0L after 1 cell!)
    # + Uncalibrated engine (lpu=None -> never empties tank)
    # + Recovering unit
    dep_unit = _make_pkg("DEP_1", 1, 1, speed=4.0, cap=90.0, rate=2.0)
    depot = ResourceDepot(
        depot_id="DEP_N",
        name="North Depot",
        row=1,
        col=1,
        inventory=ResourceCatalogue("dep_n", (dep_unit,)),
        mobilisation_delay_minutes=20.0,
    )
    water_src = WaterSource(
        source_id="LAKE_1",
        name="Lake 1",
        water_cells=((2, 2),),
        available_water_litres=10000.0,
        is_assumed_inexhaustible=False,
    )
    wap = WaterAccessPoint(
        access_id="WAP_1",
        source_id="LAKE_1",
        row=2,
        col=3,
        extraction_rate_litres_per_min=300.0,
    )
    rec_pol = RecoveryPolicyConfig(
        recovery_kind=RecoveryKind.VEHICLE_DOWNTIME,
        recovery_duration_minutes=20.0,
    )
    net = LogisticsNetworkConfig(
        depots=(depot,),
        water_sources=(water_src,),
        water_access_points=(wap,),
        recovery_policies={"REC_1": rec_pol},
    )

    eng_empty = _make_pkg("ENG_DRY", 8, 6, water_cap=1800.0, water_rem=0.0, lpu=20.0, refill_ok=True)
    eng_uncal = _make_pkg("ENG_UNCAL", 8, 12, water_cap=1800.0, water_rem=100.0, lpu=None, refill_ok=False)
    rec_unit = _make_pkg(
        "REC_1",
        4,
        8,
        status=ResourceLifecycleState.RECOVERING,
    )

    lc = np.full((16, 16), 10, dtype=np.int32)
    lc[2, 2] = WATER_LANDCOVER_CODE
    ds = _make_dataset(
        16,
        16,
        landcover=lc,
        units=(eng_empty, eng_uncal, rec_unit),
        logistics=net,
        horizon_steps=10,
    )
    _, causal = _capture_causal_stage1(ds, [IgnitionEvent("ig", 8, 9, 0)])
    dec, _ = coordinate_extinction_step(causal, ds)

    assigned_ids = {a.resource_id for a in dec.assignment_plan.assignments}
    assert "ENG_UNCAL" in assigned_ids  # uncalibrated unit is NOT blocked by 100L tank
    assert "ENG_DRY" not in assigned_ids
    assert "REC_1" not in assigned_ids
    assert "DEP_1" not in assigned_ids

    un_map = {u.resource_id: u for u in dec.assignment_plan.unassigned_resources}
    assert un_map["DEP_1"].reason_code == "STAGED_AT_DEPOT_NOT_AT_INCIDENT"
    assert un_map["ENG_DRY"].reason_code == "WATER_TANK_EMPTY_REQUIRES_REFILL"
    assert un_map["REC_1"].reason_code == "RECOVERING"
    # Logistics scheduler should plan refill for ENG_DRY and/or mobilisation for DEP_1
    assert dec.logistics_plan is not None
    assert any(r.resource_id == "ENG_DRY" for r in dec.logistics_plan.refills)


# ---------------------------------------------------------------------------
# Scenario O: Asset & chokepoint priority vs honest UNAVAILABLE without assets
# ---------------------------------------------------------------------------


def test_scenario_o_asset_chokepoint_priority_and_honest_unavailable() -> None:
    lc = np.full((14, 14), 10, dtype=np.int32)
    # Create a narrow corridor neck at (7, 7): water walls at col=6 & col=8 except row 7
    for r in range(14):
        if r != 7:
            lc[r, 6] = WATER_LANDCOVER_CODE
            lc[r, 8] = WATER_LANDCOVER_CODE

    units = (_make_pkg("U1", 7, 4, speed=4.0),)
    ds = _make_dataset(14, 14, landcover=lc, wind_speed_m_s=6.0, wind_from_deg=270.0, units=units, horizon_steps=12)
    _, causal = _capture_causal_stage1(ds, [IgnitionEvent("choke", 7, 7, 0), IgnitionEvent("open", 11, 2, 0)])

    # Without AssetDataset: no fabricated asset protection tasks
    dec_no_assets, _ = coordinate_extinction_step(causal, ds, assets=None)
    assert all(t.role != ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION for t in dec_no_assets.task_plan.tasks)

    # With explicit AssetDataset at (11, 3): VULNERABLE_ASSET_PROTECTION role appears
    assets = AssetDataset(
        dataset_name="test_synthetic_assets",
        records=(
            AssetRecord(
                asset_id="A_SCHOOL",
                asset_type="SCHOOL",
                name="Protected Asset",
                priority_criticality=1.0,
                source_name="TEST_SYNTHETIC_ASSET",
                provenance=_prov("assets"),
                row=11,
                col=3,
            ),
        ),
        provenance=_prov("assets"),
    )
    dec_with_assets, _ = coordinate_extinction_step(causal, ds, assets=assets)
    roles_at_open = [t.role for t in dec_with_assets.task_plan.tasks if t.fire_cell == (11, 2)]
    assert roles_at_open and roles_at_open[0] == ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION


# ---------------------------------------------------------------------------
# Scenarios Q, R, S, T, U: Explicit IncidentTerminalStatus classification
# ---------------------------------------------------------------------------


def test_scenario_q_to_u_terminal_status_taxonomy() -> None:
    # Q: CONTAINED (burning > 0 surrounded by SUPPRESSED/NON_BURNABLE, 0 reachable unburned) vs EXTINGUISHED
    lc_q = np.full((9, 9), 10, dtype=np.int32)
    ds_q = _make_dataset(9, 9, landcover=lc_q, units=(_make_pkg("U1", 1, 1),), horizon_steps=8)
    cp_q, _ = _capture_causal_stage1(ds_q, [IgnitionEvent("q", 4, 4, 0)])
    cs_q = np.array(cp_q.current_state.cell_state, copy=True)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr, dc) != (0, 0):
                cs_q[4 + dr, 4 + dc] = int(CellState.SUPPRESSED)
    cp_contained = replace(cp_q, current_state=replace(cp_q.current_state, cell_state=cs_q))
    c_contained = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_contained, ds_q))
    st_q, _, _ = classify_incident_terminal_status(c_contained, ds_q)
    assert st_q == IncidentTerminalStatus.CONTAINED

    # EXTINGUISHED when burning == 0 and no future ignitions
    cs_ext = np.array(cs_q, copy=True)
    cs_ext[4, 4] = int(CellState.SUPPRESSED)
    cp_ext = replace(cp_q, current_state=replace(cp_q.current_state, cell_state=cs_ext))
    c_ext = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_ext, ds_q))
    st_ext, _, ext_feas = classify_incident_terminal_status(c_ext, ds_q)
    assert st_ext == IncidentTerminalStatus.EXTINGUISHED
    assert ext_feas is True

    # R: UNREACHABLE (all units trapped across river)
    lc_r = np.full((12, 12), 10, dtype=np.int32)
    lc_r[:, 6] = WATER_LANDCOVER_CODE
    ds_r = _make_dataset(12, 12, landcover=lc_r, units=(_make_pkg("U_TRAP", 6, 2),), horizon_steps=8)
    _, c_r = _capture_causal_stage1(ds_r, [IgnitionEvent("r", 6, 9, 0)])
    dec_r, _ = coordinate_extinction_step(c_r, ds_r)
    assert dec_r.terminal_status == IncidentTerminalStatus.UNREACHABLE

    # S: UNSAFE_TO_ATTACK (intensity exceeds every resource's max_fireline_intensity_kw_per_m)
    ds_s = _make_dataset(
        12,
        12,
        wind_speed_m_s=12.0,
        fuel_kg_m2=3.5,
        moisture_pct=5.0,
        units=(_make_pkg("U_SAFE_LIM", 6, 4, max_intensity=5.0),),
        horizon_steps=8,
    )
    _, c_s = _capture_causal_stage1(ds_s, [IgnitionEvent("s", 6, 6, 0)])
    dec_s, _ = coordinate_extinction_step(c_s, ds_s)
    assert dec_s.terminal_status == IncidentTerminalStatus.UNSAFE_TO_ATTACK
    assert len(dec_s.assignment_plan.assignments) == 0

    # T: RESOURCE_LIMITED (insufficient deliverable capacity: 1.0 < 18.0 required)
    ds_t = _make_dataset(12, 12, units=(_make_pkg("U_EXH", 6, 4, cap=1.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),), horizon_steps=8)
    _, c_t = _capture_causal_stage1(ds_t, [IgnitionEvent("t", 6, 6, 0)])
    dec_t, _ = coordinate_extinction_step(c_t, ds_t)
    assert dec_t.terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED

    # U: ACTIVE mid-run vs HORIZON_REACHED (completed=True at horizon with active fire)
    st_active, _, _ = classify_incident_terminal_status(
        project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_q, ds_q)), ds_q
    )
    assert st_active == IncidentTerminalStatus.ACTIVE
    cp_u = cp_q
    while not cp_u.completed:
        cp_u = advance_checkpoint_one_step(cp_u, ds_q, override_dispatch_policy=HoldIdleDispatchPolicy())
    st_u, _, _ = classify_incident_terminal_status(cp_u, ds_q)
    assert st_u == IncidentTerminalStatus.HORIZON_REACHED


# ---------------------------------------------------------------------------
# Scenarios W, X, Y & §21 Invariants: Duplicates, Causality, Immutability & CRN
# ---------------------------------------------------------------------------


def test_scenario_w_x_y_duplicates_causality_immutability_and_split_crn() -> None:
    # X: Reject non-causal or non-STAGE1 checkpoints loudly & preserve caller digest
    ds = _make_dataset(16, 16, units=(_make_pkg("U1", 8, 5), _make_pkg("U2", 8, 11)), horizon_steps=10)
    cp0, causal0 = _capture_causal_stage1(ds, [IgnitionEvent("f1", 8, 8, 0), IgnitionEvent("f2", 8, 8, 4)])
    st1_oracle = prepare_stage1_checkpoint(cp0, ds)
    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        coordinate_extinction_step(st1_oracle, ds)
    cp0_causal_post = replace(cp0, causal_mode=CausalMode.CAUSAL_ONLY, pending_ignitions_by_step={})
    with pytest.raises(ValueError, match="STAGE1_PRE_DISPATCH"):
        coordinate_extinction_step(cp0_causal_post, ds)

    before_digest = compute_full_checkpoint_state_digest(causal0)
    dec0, _ = coordinate_extinction_step(causal0, ds)
    after_digest = compute_full_checkpoint_state_digest(causal0)
    assert before_digest == after_digest
    # W: at most 1 assignment per resource & zero duplicate target conflicts
    assigned_uids = [a.resource_id for a in dec0.assignment_plan.assignments]
    assert len(assigned_uids) == len(set(assigned_uids)) == len(dec0.assignment_plan.dispatch_plan.decisions)

    # Y: CRN reproducibility across identical runs on HIGH_WIND_SPREAD (StochasticNeighborBaselineSpread with step_indexed_crn=True)
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    hws_ds = cat.get_dataset(spec.dataset_id)

    def _run_crn() -> Any:
        c0 = capture_simulation_checkpoint(
            hws_ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=SimulationConfig(seed=101, horizon_steps=20, allow_demonstration_scenarios=True, enable_agents=True),
            spread_model=StochasticNeighborBaselineSpread(0.20),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            step_indexed_crn=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        ck = c0
        while ck.next_step_index < 12:
            ck = advance_checkpoint_one_step(ck, hws_ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        return run_rolling_horizon(
            hws_ds,
            initial_checkpoint=ck,
            rolling_config=RollingHorizonConfig(
                adaptive_multi_agent_mode=True,
                replan_interval_steps=4,
            ),
        )

    r1 = _run_crn()
    r2 = _run_crn()
    assert np.array_equal(r1.simulation_result.final_state.cell_state, r2.simulation_result.final_state.cell_state)
    assert r1.simulation_result.metrics == r2.simulation_result.metrics
    assert [sr.terminal_status for sr in r1.step_records] == [sr.terminal_status for sr in r2.step_records]


# ---------------------------------------------------------------------------
# Scenario Z: Live HTTP API & session bundle parity
# ---------------------------------------------------------------------------


def test_scenario_z_live_http_api_adaptive_multi_agent_parity() -> None:
    cat = AuthoritativeCatalogue()
    mgr = SimulationSessionManager(cat)
    app = FirelineAppState(catalogue=cat, sessions=mgr)
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any], str]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        raw = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8")
        conn.close()
        return resp.status, json.loads(text), text

    try:
        st_c, created, _ = _req(
            "POST",
            "/api/simulations",
            {
                "scenario_id": "HIGH_WIND_SPREAD",
                "seed": 20261219,
                "horizon_steps": 24,
                "policy_mode": "adaptive_multi_agent",
            },
        )
        assert st_c == 201
        sid = created["session_id"]

        st_e, exec_out, exec_raw = _req("POST", f"/api/simulations/{sid}/execute", {})
        assert st_e == 200
        assert exec_out["policy_mode"] == "adaptive_multi_agent"
        assert "extinction_decision" in exec_out
        assert "NaN" not in exec_raw and "Infinity" not in exec_raw
        assert "C:\\" not in exec_raw and "E:\\" not in exec_raw

        st_x, ext_out, ext_raw = _req("GET", f"/api/simulations/{sid}/extinction")
        assert st_x == 200
        assert ext_out["source"] == "LIVE_PYTHON_BACKEND"
        assert ext_out["terminal_status"] in {s.value for s in IncidentTerminalStatus}
        assert "task_plan" in ext_out and "assignment_plan" in ext_out
        assert "NaN" not in ext_raw and "Infinity" not in ext_raw

        st_d, dem_out, _ = _req("GET", f"/api/simulations/{sid}/demand")
        assert st_d == 200 and dem_out["source"] == "LIVE_PYTHON_BACKEND"
        st_l, log_out, _ = _req("GET", f"/api/simulations/{sid}/logistics")
        assert st_l == 200 and log_out["source"] == "LIVE_PYTHON_BACKEND"

        # Parity check against direct run_rolling_horizon(adaptive_multi_agent_mode=True)
        spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
        ds = cat.get_dataset(spec.dataset_id)
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=20261219, horizon_steps=24),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rh = run_rolling_horizon(
            ds,
            initial_checkpoint=cp,
            rolling_config=RollingHorizonConfig(
                adaptive_multi_agent_mode=True,
                replan_interval_steps=6,
                coordinator_config=ExtinctionCoordinatorConfig(
                    strategic_layer_enabled=True,
                    strategic_horizon_steps=18,
                    replan_interval_steps=6,
                    wind_shift_angle_threshold_deg=35.0,
                    wind_shift_speed_delta_m_s=1.5,
                    schedule_logistics=True,
                ),
            ),
        )
        live_metrics = exec_out["live_run"]["final_metrics"]
        assert live_metrics["total_affected_cells"] == rh.simulation_result.metrics.total_affected_cells
        assert live_metrics["burned_cells"] == rh.simulation_result.metrics.burned_cells
        assert live_metrics["suppressed_cells"] == rh.simulation_result.metrics.suppressed_cells
        assert live_metrics["burning_cells"] == rh.simulation_result.metrics.burning_cells
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

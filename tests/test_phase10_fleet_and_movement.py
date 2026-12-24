"""Phase 10 tests (Workstreams C & E): Dynamic detection, finite reserves, traversability cache & movement."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    MovementConstraints,
    ProvenanceKind,
    ResourceCategory,
    ResourceLifecycleState,
    SimulationConfig,
    TraversabilityPolicy,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    build_traversability_grid,
    compute_single_source_routes,
    initialize_agent_states,
    run_simulation,
)
from fireline.agents.dynamic_fleet import (
    DetectionConfig,
    DynamicFleetManager,
    PHASE10_CALIBRATION_STATUS,
    PHASE10_SYNTHETIC_PROVENANCE_TAG,
    ReserveRequestStatus,
    UnitDeploymentTimeline,
    build_synthetic_reserve_catalogue,
)
from fireline.agents.movement import (
    MovementPhaseState,
    advance_travel_state,
    build_unit_travel_state,
    compute_maximum_step_distance_m,
    create_travel_state,
    reroute_travel_state,
    validate_route_against_traversability,
)
from fireline.agents.traversability import (
    BLOCK_ROAD_REQUIRED,
    BLOCK_SLOPE,
    BLOCK_WATER,
    MobilityMode,
    StaticDijkstraCache,
    clear_static_dijkstra_cache,
    compute_tobler_campbell_foot_slope_multiplier,
    compute_traversability_digest,
    get_static_dijkstra_cache_stats,
    plan_vehicle_dismount_handoff,
    query_cached_static_routes,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.logistics import LogisticsNetworkConfig, ResourceDepot, StagingStatus
from fireline.contracts.resources import ResourceCatalogue
from fireline.simulation.state import SimulationState


def _prov(name: str = "phase10_test") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _make_terrain_ds(
    *,
    rows: int = 16,
    cols: int = 16,
    landcover: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    road_mask: np.ndarray | None = None,
    road_layer_name: str = "road_mask",
    units: tuple[UnitSpec, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    dataset_status: str = "SYNTHETIC_TEST_DATASET",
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
        else np.full((rows, cols), 30, dtype=np.int32)
    )
    bm = ((lc != WATER_LANDCOVER_CODE) & (lc != 50)).astype(np.uint8)
    fuel = np.where(bm == 1, 1.5, 0.0).astype(np.float32)
    moist = np.full((rows, cols), 12.0, dtype=np.float32)
    elev = np.full((rows, cols), 100.0, dtype=np.float32)
    slope = (
        slope_deg.astype(np.float32)
        if slope_deg is not None
        else np.zeros((rows, cols), dtype=np.float32)
    )
    wx = WeatherSeries(
        records=pd.DataFrame(
            [
                {
                    "step": s,
                    "elapsed_minutes": s * 10,
                    "temperature_c": 24.0,
                    "relative_humidity_pct": 40.0,
                    "wind_speed_m_s": 4.0,
                    "wind_direction_from_deg": 270.0,
                    "precipitation_mm_per_10min": 0.0,
                    "provenance": "PHASE10_TEST_WX",
                }
                for s in range(horizon_steps + 1)
            ]
        ),
        step_minutes=10,
        provenance=_prov("wx"),
    )
    layers = {
        "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
        "slope_deg": Layer2D("slope_deg", slope, "deg", _prov("slope")),
        "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc"), is_categorical=True),
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
        "burnable_mask": Layer2D("burnable_mask", bm, "bool", _prov("bm"), is_categorical=True),
    }
    extra_layers = {}
    if road_mask is not None:
        extra_layers[road_layer_name] = Layer2D(
            road_layer_name,
            road_mask.astype(np.uint8),
            "bool",
            _prov("roads"),
            is_categorical=True,
        )
    return FirelineDataset(
        dataset_name="test_phase10_ds",
        dataset_status=dataset_status,
        grid=grid,
        layers=layers,
        extra_layers=extra_layers,
        weather=wx,
        units=units,
        logistics=logistics,
    )


def _sim_state_with_fires(ds: FirelineDataset, burning_cells: list[tuple[int, int]], *, step: int = 0) -> SimulationState:
    cs = np.where(
        ds.burnable_mask.data == 1, int(CellState.UNBURNED), int(CellState.NON_BURNABLE)
    ).astype(np.uint8)
    for r, c in burning_cells:
        cs[r, c] = int(CellState.BURNING)
    fuel = (
        ds.effective_fuel_load()
        if ds.fuel_load_kg_m2 is not None
        else np.where(ds.burnable_mask.data == 1, 1.0, 0.0).astype(np.float32)
    )
    return SimulationState(
        step=step,
        elapsed_minutes=step * ds.grid.step_minutes,
        cell_state=cs,
        fuel_remaining=fuel,
        fuel_consumed=np.zeros(ds.grid.shape, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 1. Traversability: Slope / Road / Foot Separation & Static Dijkstra Cache
# ---------------------------------------------------------------------------


def test_phase10_legacy_default_unchanged_and_foot_vs_vehicle_separation() -> None:
    lc = np.full((10, 10), 10, dtype=np.int32)  # dense forest (10)
    lc[2, :] = 50  # built-up road corridor along row 2
    slope = np.zeros((10, 10), dtype=np.float32)
    slope[5, :] = 25.0  # 25 deg ridge: passable on foot (<=40), blocked for Type 3 engine (>18)
    slope[7, :] = 42.0  # 42 deg cliff: blocked even for foot crew (>40)
    road = np.zeros((10, 10), dtype=np.uint8)
    road[2, :] = 1
    road[2:5, 4] = 1
    ds = _make_terrain_ds(rows=10, cols=10, landcover=lc, slope_deg=slope, road_mask=road)

    # Legacy default (enable_terrain_cost_multipliers=False, phase10_terrain_physics=False) -> uniform 1.0
    trav_legacy = build_traversability_grid(ds, policy=TraversabilityPolicy())
    assert float(trav_legacy.cell_cost_multiplier[0, 0]) == 1.0
    assert trav_legacy.is_traversable(5, 0)
    assert trav_legacy.is_traversable(7, 0)  # legacy default MovementConstraints max_slope=45

    # Phase 10 Foot crew: Tobler/Campbell slope curve + forest impedance + 40 deg limit
    pol_p10 = TraversabilityPolicy(
        enable_terrain_cost_multipliers=True,
        phase10_terrain_physics=True,
        road_layer_name="road_mask",
    )
    trav_foot = build_traversability_grid(
        ds,
        policy=pol_p10,
        agent_category=ResourceCategory.GROUND_CREW,
    )
    assert trav_foot.is_traversable(5, 0)  # 25 deg <= 40 deg foot limit
    assert not trav_foot.is_traversable(7, 0)  # 42 deg > 40 deg foot limit
    assert int(trav_foot.block_reason_code[7, 0]) == BLOCK_SLOPE
    assert float(trav_foot.cell_cost_multiplier[2, 0]) == pytest.approx(1.0)  # road
    assert float(trav_foot.cell_cost_multiplier[0, 0]) == pytest.approx(1.50)  # flat forest
    expected_25_mult = 1.50 * compute_tobler_campbell_foot_slope_multiplier(25.0)
    assert float(trav_foot.cell_cost_multiplier[5, 0]) == pytest.approx(expected_25_mult, rel=1e-6)

    # Phase 10 Road-Only Engine: strictly confined to road_mask & gentle <= 18 deg slope
    trav_eng = build_traversability_grid(
        ds,
        policy=pol_p10,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
    )
    assert trav_eng.is_traversable(2, 0)
    assert trav_eng.is_traversable(4, 4)
    assert not trav_eng.is_traversable(0, 0)
    assert int(trav_eng.block_reason_code[0, 0]) == BLOCK_ROAD_REQUIRED

    # If road crosses 25 deg slope, heavy road vehicle is blocked by gentle slope limit
    road_steep = road.copy()
    road_steep[5, 4] = 1
    ds_steep_road = _make_terrain_ds(rows=10, cols=10, landcover=lc, slope_deg=slope, road_mask=road_steep)
    trav_eng_steep = build_traversability_grid(
        ds_steep_road,
        policy=pol_p10,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
    )
    assert not trav_eng_steep.is_traversable(5, 4)
    assert int(trav_eng_steep.block_reason_code[5, 4]) == BLOCK_SLOPE

    # Missing road layer raises cleanly (never silently fabricates roads)
    pol_missing = TraversabilityPolicy(
        phase10_terrain_physics=True,
        road_layer_name="nonexistent_road_layer",
    )
    with pytest.raises(ValueError, match="no silent road fabrication"):
        build_traversability_grid(
            ds,
            policy=pol_missing,
            agent_category=ResourceCategory.FIRE_ENGINE,
            require_road_access=True,
        )


def test_dismount_to_foot_handoff_boundary() -> None:
    lc = np.full((12, 12), 10, dtype=np.int32)  # forest
    road = np.zeros((12, 12), dtype=np.uint8)
    road[2, 1:10] = 1  # East-West forest road
    ds = _make_terrain_ds(rows=12, cols=12, landcover=lc, road_mask=road)
    pol = TraversabilityPolicy(
        enable_terrain_cost_multipliers=True,
        phase10_terrain_physics=True,
        road_layer_name="road_mask",
    )
    handoff = plan_vehicle_dismount_handoff(
        start=(2, 1),
        goal=(5, 8),
        dataset=ds,
        vehicle_speed_m_s=5.56,
        foot_speed_m_s=1.20,
        policy=pol,
        road_layer_name="road_mask",
        dismount_overhead_min=2.0,
    )
    assert handoff is not None
    # Optimal dismount stays on road row 2 near col 8 rather than walking all 8 cols on foot
    assert road[handoff.dismount_cell] == 1
    assert handoff.dismount_cell[1] >= 7
    assert handoff.vehicle_route.waypoints[0] == (2, 1)
    assert handoff.vehicle_route.waypoints[-1] == handoff.dismount_cell
    assert handoff.foot_route.waypoints[0] == handoff.dismount_cell
    assert handoff.foot_route.waypoints[-1] == (5, 8)
    assert handoff.total_time_min == pytest.approx(
        handoff.vehicle_time_min + handoff.dismount_overhead_min + handoff.foot_time_min
    )


def test_static_dijkstra_cache_parity_category_isolation_and_hits() -> None:
    clear_static_dijkstra_cache()
    lc = np.full((14, 14), 10, dtype=np.int32)
    lc[:, 7] = WATER_LANDCOVER_CODE
    lc[0, 7] = 30  # northern bridge crossing
    road = np.zeros((14, 14), dtype=np.uint8)
    road[0, :] = 1
    road[:, 2] = 1
    ds = _make_terrain_ds(rows=14, cols=14, landcover=lc, road_mask=road)

    pol_foot = TraversabilityPolicy(
        enable_terrain_cost_multipliers=True,
        phase10_terrain_physics=True,
        road_layer_name="road_mask",
    )
    trav_foot = build_traversability_grid(
        ds, policy=pol_foot, agent_category=ResourceCategory.GROUND_CREW
    )
    trav_eng = build_traversability_grid(
        ds,
        policy=pol_foot,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
    )
    assert compute_traversability_digest(
        trav_foot, agent_category=ResourceCategory.GROUND_CREW, require_road_access=False
    ) != compute_traversability_digest(
        trav_eng, agent_category=ResourceCategory.FIRE_ENGINE, require_road_access=True
    )

    cache = StaticDijkstraCache(max_entries=32)
    goals = [(0, 10), (5, 10), (10, 2)]
    # First call -> cache miss; second call -> cache hit
    r_cached_1 = query_cached_static_routes(
        (5, 2),
        goals,
        trav_foot,
        ds.grid,
        travel_speed_m_s=1.20,
        agent_category=ResourceCategory.GROUND_CREW,
        cache=cache,
    )
    r_cached_2 = query_cached_static_routes(
        (5, 2),
        goals,
        trav_foot,
        ds.grid,
        travel_speed_m_s=2.40,
        agent_category=ResourceCategory.GROUND_CREW,
        cache=cache,
    )
    st = get_static_dijkstra_cache_stats(cache)
    assert st["misses"] == 1
    assert st["hits"] == 1

    # Bit-for-bit parity with pathfinding.compute_single_source_routes
    ref = compute_single_source_routes((5, 2), goals, trav_foot, ds.grid, travel_speed_m_s=1.20)
    for g in goals:
        assert r_cached_1[g].waypoints == ref[g].waypoints
        assert r_cached_1[g].total_weighted_cost_m == pytest.approx(ref[g].total_weighted_cost_m, rel=1e-12)
        assert r_cached_2[g].estimated_travel_minutes == pytest.approx(
            0.5 * r_cached_1[g].estimated_travel_minutes, rel=1e-12
        )

    # Engine road-only query does NOT collide with foot cache and blocks off-road (5, 10)
    r_eng = query_cached_static_routes(
        (5, 2),
        goals,
        trav_eng,
        ds.grid,
        travel_speed_m_s=5.56,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
        cache=cache,
    )
    assert (0, 10) in r_eng and (10, 2) in r_eng
    assert (5, 10) not in r_eng


# ---------------------------------------------------------------------------
# 2. Realistic Continuous Movement, Speed Ceiling, Water/Pinch & Rerouting
# ---------------------------------------------------------------------------


def test_movement_speed_ceiling_orthogonal_diagonal_and_terrain_multipliers() -> None:
    lc = np.full((8, 8), 30, dtype=np.int32)
    lc[2, 2] = 90  # wetland (foot mult=2.0 in Phase 10, 1.5 in legacy)
    ds = _make_terrain_ds(rows=8, cols=8, landcover=lc)

    # Orthogonal = 100 m, Diagonal = 141.421356 m, speed ceiling = effective_speed_mps * elapsed_seconds
    trav_flat = build_traversability_grid(ds, policy=TraversabilityPolicy(enable_terrain_cost_multipliers=False))
    tv_ortho = create_travel_state(
        "U1", (4, 1), (4, 4), base_speed_mps=0.5, traversability=trav_flat, grid=ds.grid
    )
    assert tv_ortho.planned_route is not None
    assert tv_ortho.planned_route.leg_distances_m[0] == pytest.approx(100.0, abs=1e-9)
    assert tv_ortho.distance_remaining_m == pytest.approx(300.0, abs=1e-9)
    assert compute_maximum_step_distance_m(tv_ortho.effective_speed_mps, 300.0) == pytest.approx(150.0)

    tv_ortho_1, moved_1 = advance_travel_state(
        tv_ortho, dt_seconds=300.0, current_step=0, elapsed_start_minutes=0.0, traversability=trav_flat
    )
    assert moved_1 == pytest.approx(150.0, abs=1e-6)
    assert moved_1 <= tv_ortho.effective_speed_mps * 300.0 + 1e-9
    assert tv_ortho_1.current_position == (4, 2)
    assert tv_ortho_1.leg_progress_m == pytest.approx(50.0, abs=1e-6)
    assert tv_ortho_1.distance_remaining_m == pytest.approx(150.0, abs=1e-6)
    assert tv_ortho_1.movement_state == MovementPhaseState.TRAVELLING

    # Diagonal distance check: 1 step SE = 100 * sqrt(2) = 141.4213562373095 m
    tv_diag = create_travel_state(
        "U_DIAG", (4, 4), (6, 6), base_speed_mps=1.0, traversability=trav_flat, grid=ds.grid
    )
    assert tv_diag.planned_route is not None
    assert tv_diag.planned_route.leg_distances_m[0] == pytest.approx(math.hypot(100.0, 100.0), abs=1e-9)

    # With terrain cost multipliers enabled, entering wetland slows effective_speed_mps
    trav_weighted = build_traversability_grid(
        ds,
        policy=TraversabilityPolicy(enable_terrain_cost_multipliers=True, phase10_terrain_physics=True),
        agent_category=ResourceCategory.GROUND_CREW,
    )
    tv_wet = create_travel_state(
        "U_WET", (2, 1), (2, 2), base_speed_mps=1.20, traversability=trav_weighted, grid=ds.grid
    )
    # leg_mult = 0.5 * (1.05 + 2.00) = 1.525 -> eff_speed = 1.20 / 1.525
    assert tv_wet.effective_speed_mps == pytest.approx(1.20 / 1.525, rel=1e-6)
    tv_wet_1, moved_wet = advance_travel_state(
        tv_wet, dt_seconds=60.0, current_step=0, elapsed_start_minutes=0.0, traversability=trav_weighted
    )
    assert moved_wet == pytest.approx(tv_wet.effective_speed_mps * 60.0, rel=1e-6)
    assert tv_wet_1.current_position == (2, 1)  # hasn't crossed 100 m cell yet


def test_water_barrier_diagonal_pinch_and_mid_route_rerouting_without_teleportation() -> None:
    lc = np.full((10, 10), 30, dtype=np.int32)
    lc[4, 5] = WATER_LANDCOVER_CODE
    lc[5, 4] = WATER_LANDCOVER_CODE  # diagonal pinch between (4,4) and (5,5)
    ds = _make_terrain_ds(rows=10, cols=10, landcover=lc)
    trav = build_traversability_grid(ds)

    # Water target rejected cleanly
    tv_water = create_travel_state(
        "U_W", (4, 4), (4, 5), base_speed_mps=1.0, traversability=trav, grid=ds.grid, dataset=ds
    )
    assert tv_water.movement_state == MovementPhaseState.BLOCKED

    # Diagonal pinch (4,4)->(5,5) never uses direct diagonal step
    tv_pinch = create_travel_state(
        "U_P", (4, 4), (5, 5), base_speed_mps=1.0, traversability=trav, grid=ds.grid, dataset=ds
    )
    assert tv_pinch.planned_route is not None
    validate_route_against_traversability(tv_pinch.planned_route, trav, dataset=ds)
    for i in range(tv_pinch.planned_route.num_legs):
        assert not (
            tv_pinch.planned_route.waypoints[i] == (4, 4)
            and tv_pinch.planned_route.waypoints[i + 1] == (5, 5)
        )

    # Mid-route rerouting: travel 150 m East along (2,1)->(2,5) [lands at (2,2) + 50 m leg progress],
    # then reroute to (6, 2) (orthogonal South) -> keeps accumulated_distance_m == 150 m, zero teleportation!
    tv = create_travel_state(
        "U_RR", (2, 1), (2, 5), base_speed_mps=0.5, traversability=trav, grid=ds.grid, dataset=ds
    )
    tv1, moved1 = advance_travel_state(
        tv, dt_seconds=300.0, current_step=0, elapsed_start_minutes=0.0, traversability=trav, dataset=ds
    )
    assert tv1.current_position == (2, 2)
    assert tv1.leg_progress_m == pytest.approx(50.0, abs=1e-6)
    assert tv1.accumulated_distance_m == pytest.approx(150.0, abs=1e-6)

    # Reroute onto same initial heading (2, 5) -> (2, 6): preserves 50 m sub-leg progress too!
    tv_same_dir = reroute_travel_state(
        tv1, (2, 6), traversability=trav, grid=ds.grid, current_step=1, elapsed_minutes=5.0, dataset=ds
    )
    assert tv_same_dir.current_position == (2, 2)
    assert tv_same_dir.leg_progress_m == pytest.approx(50.0, abs=1e-6)
    assert tv_same_dir.accumulated_distance_m == pytest.approx(150.0, abs=1e-6)
    assert tv_same_dir.distance_remaining_m == pytest.approx(350.0, abs=1e-6)

    # Reroute onto new heading (6, 2): starts cleanly at (2, 2), preserves accumulated 150 m, no teleportation
    tv_new_dir = reroute_travel_state(
        tv1, (6, 2), traversability=trav, grid=ds.grid, current_step=1, elapsed_minutes=5.0, dataset=ds
    )
    assert tv_new_dir.current_position == (2, 2)
    assert tv_new_dir.planned_route is not None
    assert tv_new_dir.planned_route.waypoints[0] == (2, 2)
    assert tv_new_dir.leg_progress_m == 0.0
    assert tv_new_dir.accumulated_distance_m == pytest.approx(150.0, abs=1e-6)
    assert tv_new_dir.reroute_count == 1

    # Advance to completion and verify actual_arrival_step
    tv_done, _ = advance_travel_state(
        tv_new_dir, dt_seconds=900.0, current_step=1, elapsed_start_minutes=5.0, traversability=trav, dataset=ds
    )
    assert tv_done.movement_state == MovementPhaseState.ARRIVED
    assert tv_done.current_position == (6, 2)
    assert tv_done.actual_arrival_step == 2
    assert tv_done.distance_remaining_m == 0.0

    # Also verify build_unit_travel_state bridge with AgentRuntimeState
    agent = initialize_agent_states([UnitSpec("B1", 2, 1, 1.0, 100.0, 2.0, 10.0)], ds.grid)["B1"]
    bridge_tv = build_unit_travel_state(agent, current_step=0)
    assert bridge_tv.movement_state == MovementPhaseState.IDLE
    assert bridge_tv.current_position == (2, 1)


# ---------------------------------------------------------------------------
# 3. Dynamic Detection Causality, 10-Bucket Ledger, Finite Reserves & Real Ooty
# ---------------------------------------------------------------------------


def test_detection_delay_causality_and_deployment_timeline_ordering() -> None:
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=16, cols=16),
        depot_positions=[(1, 1)],
        initial_ground_crews=1,
        initial_type3_engines=0,
        reserve_ground_crews=2,
        reserve_type3_engines=0,
        reserve_type6_engines=0,
        reserve_water_tenders=0,
        depot_mobilisation_delay_minutes=10.0,
    )
    ds = _make_terrain_ds(
        rows=16,
        cols=16,
        units=tuple(u.to_unit_spec() for u in bundle.initial_units),
        logistics=bundle.logistics,
    )
    ign1 = IgnitionEvent("ig1", 8, 8, step=0, intensity=1.0)
    ign2 = IgnitionEvent("ig2", 14, 14, step=1, intensity=1.0)
    mgr = DynamicFleetManager(
        ds,
        ignitions=[ign1, ign2],
        detection_config=DetectionConfig(detection_delay_steps=2, causal_only=True),
    )
    sim_s = _sim_state_with_fires(ds, [(8, 8), (8, 9), (14, 14)], step=1)

    # Steps 0 & 1: ig1 detection_step=2, ig2 detection_step=3 -> optimizer sees NOTHING
    assert not mgr.is_incident_detected(0)
    assert not mgr.is_incident_detected(1)
    assert not np.any(mgr.get_causal_visible_burning_mask(sim_s, 1))

    pre_req = mgr.request_reserve_mobilisation(
        "REQ_PRE", (8, 7), sim_state=sim_s, step=1, elapsed_minutes=10.0
    )
    assert pre_req.status == ReserveRequestStatus.REJECTED_PRE_DETECTION
    assert mgr.get_ledger().mobilising == 0
    with pytest.raises(ValueError, match="Causal violation"):
        mgr.record_incident_dispatch("SYN_INIT_GC_01", step=1)

    # Step 2: ig1 is detected, ig2 is STILL undetected (detection_step=3)!
    assert mgr.is_incident_detected(2)
    vis2 = mgr.get_causal_visible_burning_mask(sim_s, 2)
    assert bool(vis2[8, 8]) and bool(vis2[8, 9])
    assert not bool(vis2[14, 14])  # undetected component stays hidden!

    # Now mobilisation succeeds at step 2 with full timeline & delay tracking
    ok_req = mgr.request_reserve_mobilisation(
        "REQ_POST",
        (8, 7),
        sim_state=sim_s,
        step=2,
        elapsed_minutes=20.0,
        required_category=ResourceCategory.GROUND_CREW,
        count=1,
    )
    assert ok_req.status == ReserveRequestStatus.MOBILISED
    rid = ok_req.mobilised_resource_ids[0]

    # Advance through 10 min mobilisation delay (step 2 -> 3) then transit until arrival
    mgr.step_advance(sim_s, step=2, elapsed_start=20.0, elapsed_end=30.0, dt_minutes=10.0)
    assert mgr.get_ledger().travelling == 1 or mgr.get_timeline(rid).departure_step is not None
    cur_step = 3
    while mgr.get_timeline(rid).actual_arrival_step is None and cur_step < 25:
        mgr.step_advance(
            sim_s,
            step=cur_step,
            elapsed_start=cur_step * 10.0,
            elapsed_end=(cur_step + 1) * 10.0,
            dt_minutes=10.0,
        )
        cur_step += 1

    tl = mgr.record_suppression_started(rid, step=cur_step)
    tl.validate_ordering()
    assert tl.ignition_step == 0
    assert tl.detection_step == 2
    assert tl.dispatch_step == 2
    assert tl.mobilisation_start_step == 2
    assert tl.departure_step is not None and tl.departure_step >= 2
    assert tl.eta_step is not None and tl.eta_step >= tl.departure_step
    assert tl.actual_arrival_step is not None and tl.actual_arrival_step >= tl.departure_step
    assert tl.suppression_start_step == cur_step and tl.suppression_start_step >= tl.actual_arrival_step

    # Invalid timeline (suppression before arrival) raises
    bad_tl = UnitDeploymentTimeline(
        resource_id="X",
        ignition_step=0,
        detection_step=2,
        dispatch_step=2,
        actual_arrival_step=5,
        suppression_start_step=4,
    )
    with pytest.raises(ValueError, match="suppression_start_step"):
        bad_tl.validate_ordering()


def test_finite_inventory_no_4_unit_cap_duplicate_prevention_and_10_ledger_buckets() -> None:
    # Build >4 units: 5 initial active + 7 reserve units = 12 configured resources
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=20, cols=20),
        depot_positions=[(1, 1), (1, 18)],
        initial_ground_crews=3,
        initial_type3_engines=2,
        reserve_ground_crews=3,
        reserve_type3_engines=2,
        reserve_type6_engines=1,
        reserve_water_tenders=1,
        depot_mobilisation_delay_minutes=10.0,
    )
    assert bundle.provenance_tag == PHASE10_SYNTHETIC_PROVENANCE_TAG
    assert bundle.calibration_status == PHASE10_CALIBRATION_STATUS
    assert len(bundle.initial_units) == 5
    assert len(bundle.reserve_packages) == 7

    ds = _make_terrain_ds(
        rows=20,
        cols=20,
        units=tuple(u.to_unit_spec() for u in bundle.initial_units),
        logistics=bundle.logistics,
    )
    mgr = DynamicFleetManager(ds, ignitions=[IgnitionEvent("ig1", 10, 10, 0, 1.0)])
    ledger0 = mgr.get_ledger()
    assert ledger0.total_configured == 12
    assert ledger0.initial_active == 5
    assert ledger0.deployable_reserves == 7
    assert ledger0.unfulfilled_external_requests == 0
    ledger0.verify_conservation()

    sim_s = _sim_state_with_fires(ds, [(10, 10)], step=0)

    # Request 2 Type 3 engines -> both mobilise (0 remaining Type 3 reserves)
    out_e3 = mgr.request_reserve_mobilisation(
        "REQ_E3",
        (10, 9),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=2,
    )
    assert out_e3.status == ReserveRequestStatus.MOBILISED
    assert len(out_e3.mobilised_resource_ids) == 2

    # Duplicate request_id rejected cleanly
    dup = mgr.request_reserve_mobilisation(
        "REQ_E3",
        (10, 9),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=1,
    )
    assert dup.status == ReserveRequestStatus.REJECTED_DUPLICATE

    # Request 3 more FIRE_ENGINE (only 1 Type 6 left) -> partial mobilisation + honest shortfall=2 (no free spawning!)
    out_part = mgr.request_reserve_mobilisation(
        "REQ_E_OVER",
        (10, 11),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=3,
    )
    assert out_part.status == ReserveRequestStatus.PARTIALLY_MOBILISED
    assert len(out_part.mobilised_resource_ids) == 1
    assert out_part.shortfall_report is not None
    assert out_part.shortfall_report.shortfall == 2
    assert out_part.shortfall_report.missing_category == ResourceCategory.FIRE_ENGINE.value
    assert out_part.shortfall_report.estimated_lead_time_min is not None

    # Request another FIRE_ENGINE when ZERO remain -> UNFULFILLED_SHORTFALL, never spawns units
    out_empty = mgr.request_reserve_mobilisation(
        "REQ_E_NONE",
        (10, 12),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=1,
    )
    assert out_empty.status == ReserveRequestStatus.UNFULFILLED_SHORTFALL
    assert out_empty.mobilised_resource_ids == ()
    assert out_empty.shortfall_report is not None
    assert out_empty.shortfall_report.shortfall == 1

    # Exercise remaining ledger buckets (committed, fatigued_resting, refilling_maintenance, unavailable)
    assert mgr.logistics_manager is not None
    init_states = dict(mgr._incident_states)
    init_states["SYN_INIT_GC_01"] = init_states["SYN_INIT_GC_01"].__class__(
        **{
            **init_states["SYN_INIT_GC_01"].__dict__,
            "status": UnitStatus.SUPPRESSING,
            "lifecycle_state": ResourceLifecycleState.SUPPRESSING,
        }
    )
    init_states["SYN_INIT_GC_02"] = init_states["SYN_INIT_GC_02"].__class__(
        **{
            **init_states["SYN_INIT_GC_02"].__dict__,
            "status": UnitStatus.COOLDOWN,
            "lifecycle_state": ResourceLifecycleState.COOLDOWN,
        }
    )
    init_states["SYN_INIT_E3_01"] = init_states["SYN_INIT_E3_01"].__class__(
        **{
            **init_states["SYN_INIT_E3_01"].__dict__,
            "status": UnitStatus.COOLDOWN,
            "lifecycle_state": ResourceLifecycleState.REFILLING,
        }
    )
    init_states["SYN_INIT_E3_02"] = init_states["SYN_INIT_E3_02"].__class__(
        **{
            **init_states["SYN_INIT_E3_02"].__dict__,
            "status": UnitStatus.UNAVAILABLE,
            "lifecycle_state": ResourceLifecycleState.UNAVAILABLE,
        }
    )
    mgr.sync_incident_states(init_states)
    ledger1 = mgr.get_ledger()
    assert ledger1.total_configured == 12
    assert ledger1.initial_active == 1
    assert ledger1.deployable_reserves == 4
    assert ledger1.mobilising == 3
    assert ledger1.committed == 1
    assert ledger1.fatigued_resting == 1
    assert ledger1.refilling_maintenance == 1
    assert ledger1.unavailable == 1
    assert ledger1.unfulfilled_external_requests == 3
    ledger1.verify_conservation()


def test_real_ooty_zero_infrastructure_honesty_and_checkpoint_continuity() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    spec_tb = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ooty_ds = cat.get_dataset(spec_tb.dataset_id)
    assert ooty_ds.logistics is None

    # Real Ooty has zero configured reserve depots, roads, or water sources: must report honestly!
    mgr_ooty = DynamicFleetManager(
        ooty_ds,
        ignitions=[IgnitionEvent("ig_ooty", 42, 8, 0, 1.0)],
    )
    ledger_ooty = mgr_ooty.get_ledger()
    assert ledger_ooty.total_configured == len(ooty_ds.units)
    assert ledger_ooty.deployable_reserves == 0

    sim_ooty = _sim_state_with_fires(ooty_ds, [(42, 8)], step=0)
    out_ooty = mgr_ooty.request_reserve_mobilisation(
        "REQ_OOTY_1",
        (42, 9),
        sim_state=sim_ooty,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=2,
    )
    assert out_ooty.status == ReserveRequestStatus.UNFULFILLED_SHORTFALL
    assert out_ooty.mobilised_resource_ids == ()
    assert out_ooty.shortfall_report is not None
    assert out_ooty.shortfall_report.shortfall == 2
    assert out_ooty.shortfall_report.missing_category == ResourceCategory.FIRE_ENGINE.value
    assert out_ooty.shortfall_report.estimated_lead_time_min is None
    assert "REAL_OOTY" in out_ooty.shortfall_report.infeasible_reason
    assert mgr_ooty.get_ledger().unfulfilled_external_requests == 2

    # Checkpoint clone & split-run continuity equivalence
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=16, cols=16),
        depot_positions=[(1, 1)],
        initial_ground_crews=1,
        initial_type3_engines=0,
        reserve_ground_crews=2,
        reserve_type3_engines=1,
        reserve_type6_engines=0,
        reserve_water_tenders=0,
        depot_mobilisation_delay_minutes=10.0,
    )
    ds_syn = _make_terrain_ds(
        rows=16,
        cols=16,
        units=tuple(u.to_unit_spec() for u in bundle.initial_units),
        logistics=bundle.logistics,
    )
    mgr_a = DynamicFleetManager(ds_syn, ignitions=[IgnitionEvent("ig1", 8, 8, 0, 1.0)])
    sim_syn = _sim_state_with_fires(ds_syn, [(8, 8)], step=0)
    mgr_a.request_reserve_mobilisation("R1", (8, 7), sim_state=sim_syn, step=0, elapsed_minutes=0.0, count=1)

    frozen = mgr_a.clone(freeze_buffers=True)
    with pytest.raises(RuntimeError, match="Cannot mutate frozen"):
        frozen.step_advance(sim_syn, step=0, elapsed_start=0.0, elapsed_end=10.0, dt_minutes=10.0)

    mgr_b = frozen.clone(freeze_buffers=False)
    for s in range(5):
        mgr_a.step_advance(sim_syn, step=s, elapsed_start=s * 10.0, elapsed_end=(s + 1) * 10.0, dt_minutes=10.0)
        mgr_b.step_advance(sim_syn, step=s, elapsed_start=s * 10.0, elapsed_end=(s + 1) * 10.0, dt_minutes=10.0)

    assert mgr_a.digest() == mgr_b.digest()
    assert mgr_a.get_ledger().to_dict() == mgr_b.get_ledger().to_dict()
    assert mgr_a.to_snapshot_dict(current_step=5) == mgr_b.to_snapshot_dict(current_step=5)

    # Curated Phases 1-9 scenarios remain untouched
    spec_wb = cat.get_scenario_spec("WOODLAND_BASELINE")
    assert cat.get_dataset(spec_wb.dataset_id).logistics is None


def test_phase10_road_only_reserve_mobilisation_requires_road_access() -> None:
    road = np.zeros((16, 16), dtype=np.uint8)
    road[1, 1:12] = 1
    road[1:9, 11] = 1  # road connects depot (1, 1) to (8, 11), NOT (8, 4)
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=16, cols=16),
        depot_positions=[(1, 1)],
        initial_ground_crews=0,
        initial_type3_engines=0,
        reserve_ground_crews=1,
        reserve_type3_engines=1,
        reserve_type6_engines=0,
        reserve_water_tenders=0,
        depot_mobilisation_delay_minutes=5.0,
        road_layer_name="road_mask",
    )
    ds = _make_terrain_ds(
        rows=16,
        cols=16,
        road_mask=road,
        logistics=bundle.logistics,
    )
    pol_p10 = TraversabilityPolicy(
        enable_terrain_cost_multipliers=True,
        phase10_terrain_physics=True,
        road_layer_name="road_mask",
    )
    mgr = DynamicFleetManager(
        ds,
        ignitions=[IgnitionEvent("ig1", 8, 4, 0, 1.0)],
        traversability_policy=pol_p10,
    )
    sim_s = _sim_state_with_fires(ds, [(8, 4)], step=0)

    # Off-road target (8, 5) is unreachable for road-only Type 3 engine -> honest shortfall!
    out_offroad = mgr.request_reserve_mobilisation(
        "REQ_OFFROAD_E3",
        (8, 5),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=1,
    )
    assert out_offroad.status == ReserveRequestStatus.UNFULFILLED_SHORTFALL
    assert out_offroad.shortfall_report is not None
    assert "ROAD_ACCESS" in out_offroad.shortfall_report.infeasible_reason

    # Road-connected target (8, 11) succeeds for the same Type 3 engine!
    out_road = mgr.request_reserve_mobilisation(
        "REQ_ONROAD_E3",
        (8, 11),
        sim_state=sim_s,
        step=0,
        elapsed_minutes=0.0,
        required_category=ResourceCategory.FIRE_ENGINE,
        count=1,
    )
    assert out_road.status == ReserveRequestStatus.MOBILISED
    rid = out_road.mobilised_resource_ids[0]
    tv = mgr.get_travel_state(rid)
    assert tv is not None and tv.planned_route is not None
    assert all(road[wp] == 1 for wp in tv.planned_route.waypoints)

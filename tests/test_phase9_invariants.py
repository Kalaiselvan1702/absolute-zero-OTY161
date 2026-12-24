"""Phase 9 Workstream B — Adversarial Physics, Logistics & 8-State Terminal Invariants.

Verifies across FIRELINE's authoritative backend, HTTP API, and frontend TypeScript contracts:
1. Water-barrier topology (`spread_physics.py` and `spread_baseline.py`):
   - Permanent water (`landcover == 80`) is strictly non-flammable (`NON_BURNABLE`).
   - Orthogonal and diagonal corner-pinch spread cannot cross water (including real Ooty
     pinch pairs `(8,35)/(9,34)` and `(37,19)/(38,20)`), while wrap-around propagation
     through open fuel endpoints succeeds.
2. Physics-informed four-stage spotting (`simulation/spotting.py`):
   - Generation, Transport, Landing, and Receptive Ignition stages operate cleanly with
     explicit rejection codes and zero arbitrary teleportation across wide lakes under
     calm/low-intensity fire.
3. Suppression, resource logistics & recovery (`agents/controller.py`, `dispatch.py`,
   `pathfinding.py`, `contracts/resources.py`):
   - Finite water depletion & bounded refill, depot staging travel with bay limits and
     zero teleportation, fatigue/RESTING (`RECOVERING`) clearance gates, no suppression
     before arrival or during cooldown, and no water-cell / diagonal-pinch traversal.
4. All 8 terminal states & backend/API/frontend enum synchronization:
   - Authoritative backend enum is `IncidentTerminalStatus` in
     `src/fireline/optimization/extinction_contracts.py` (NOTE: `src/fireline/contracts/extinction.py`
     does not exist in this codebase; the 8 canonical states are `EXTINGUISHED`, `CONTAINED`,
     `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`,
     `WEATHER_INPUT_EXHAUSTED`, `ACTIVE`).
   - Triggers all 8 states distinctly and checks `api/sessions.py`, `frontend/src/types/fireline.ts`,
     and frontend components (`PlaybackBar.tsx`, `CommandOverviewView.tsx`, `format.ts`) so
     containment is never conflated with extinction.
"""
from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import re
import threading
from dataclasses import replace
from http.server import ThreadingHTTPServer
from typing import Any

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
    LogisticsNetworkConfig,
    MovementConstraints,
    NearestFeasibleDispatchPolicy,
    OperationalResourcePackage,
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
    RiskAwareDispatchPolicy,
    SimulationConfig,
    SimulationEventType,
    SpottingParameters,
    StagingStatus,
    StochasticNeighborBaselineSpread,
    UnitSpec,
    UnitStatus,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    advance_checkpoint_one_step,
    build_traversability_grid,
    capture_simulation_checkpoint,
    compute_single_source_routes,
    evaluate_explicit_spotting_candidate,
    evaluate_neighbor_links,
    find_shortest_path,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    resolve_source_vegetation_lofting,
    run_simulation,
    trace_flight_path_geometry,
    validate_resource_lifecycle_transition,
)
from fireline.agents.contracts import PlannedRoute, SuppressionTarget
from fireline.agents.controller import AgentSystemConfig, MultiAgentController
from fireline.agents.dispatch import DispatchConfig, DispatchDecision, DispatchPlan
from fireline.agents.events import AgentEventType
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, make_api_handler
from fireline.api.sessions import SimulationSessionManager
from fireline.contracts.layers import BUILTUP_LANDCOVER_CODE, WATER_LANDCOVER_CODE
from fireline.data.weather_continuity import weather_timeline_from_dataset
from fireline.data.worldcover import WorldCoverBurnabilityPolicy, derive_burnable_mask_from_worldcover
from fireline.optimization import (
    IncidentTerminalStatus,
    classify_incident_terminal_status,
    coordinate_extinction_step,
)
from fireline.simulation.horizon import run_operational_horizon
from fireline.simulation.events import CompletionReason
from fireline.simulation.spread_base import SpreadEnvironment
from fireline.simulation.spotting import (
    compute_fireline_intensity_proxy_kw_per_m,
    compute_max_spotting_distance_m,
    compute_receiving_ignition_probability,
    compute_transport_likelihood_and_viability,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _init_sim_state_with_ignitions(
    ds: FirelineDataset,
    ignitions: list[IgnitionEvent],
    *,
    horizon_steps: int = 8,
):
    return capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=SimulationConfig(horizon_steps=horizon_steps, step_minutes=10, seed=1, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=ignitions,
        enable_agents=False,
    ).current_state


def _prov(name: str = "phase9_inv", kind: ProvenanceKind = ProvenanceKind.SYNTHETIC) -> LayerProvenance:
    return LayerProvenance(kind=kind, source_name=name, units="u")


def _make_dataset(
    landcover: np.ndarray,
    *,
    horizon_steps: int = 12,
    wind_speed_m_s: float = 8.0,
    wind_from_deg: float = 270.0,
    fuel_kg_m2: float | np.ndarray = 2.0,
    moisture_pct: float | np.ndarray = 10.0,
    canopy_cover: float | np.ndarray | None = 0.8,
    temperature_c: float = 28.0,
    relative_humidity_pct: float = 30.0,
    precip_mm: float = 0.0,
    cell_size_m: float = 100.0,
    slope_deg: np.ndarray | None = None,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
) -> FirelineDataset:
    rows, cols = landcover.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, float(rows) * cell_size_m),
    )
    lc_layer = Layer2D(
        name="landcover_code",
        data=landcover.astype(np.int32),
        units="ESA_WorldCover_code",
        provenance=_prov("lc"),
        is_categorical=True,
    )
    burn_layer, _ = derive_burnable_mask_from_worldcover(lc_layer, policy=WorldCoverBurnabilityPolicy())
    bm = burn_layer.data
    elev = np.full((rows, cols), 1800.0, dtype=np.float32)
    slope = slope_deg.astype(np.float32) if slope_deg is not None else np.zeros((rows, cols), dtype=np.float32)
    aspect = np.zeros((rows, cols), dtype=np.float32)
    if np.ndim(fuel_kg_m2) == 0:
        fl = np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    else:
        fl = np.where(bm == 1, np.asarray(fuel_kg_m2, dtype=np.float32), 0.0).astype(np.float32)
    if np.ndim(moisture_pct) == 0:
        fm = np.full((rows, cols), float(moisture_pct), dtype=np.float32)
    else:
        fm = np.asarray(moisture_pct, dtype=np.float32)

    layers: dict[str, Layer2D] = {
        "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
        "slope_deg": Layer2D("slope_deg", slope, "deg", _prov("slope")),
        "aspect_deg": Layer2D("aspect_deg", aspect, "deg", _prov("aspect")),
        "landcover_code": lc_layer,
        "burnable_mask": burn_layer,
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", _prov("fuel")),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "percent", _prov("moist")),
    }
    if canopy_cover is not None:
        cov = (
            np.where(bm == 1, float(canopy_cover), 0.0).astype(np.float32)
            if np.ndim(canopy_cover) == 0
            else np.asarray(canopy_cover, dtype=np.float32)
        )
        layers["canopy_cover_fraction"] = Layer2D("canopy_cover_fraction", cov, "fraction", _prov("can"))

    df = pd.DataFrame(
        {
            "step": np.arange(horizon_steps + 1, dtype=np.int64),
            "elapsed_minutes": np.arange(horizon_steps + 1, dtype=np.int64) * 10,
            "temperature_c": float(temperature_c),
            "relative_humidity_pct": float(relative_humidity_pct),
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_from_deg),
            "precipitation_mm_per_10min": float(precip_mm),
            "provenance": "PHASE9_INVARIANT_TEST",
        }
    )
    wx = WeatherSeries(records=df, step_minutes=10, provenance=_prov("wx"))
    return FirelineDataset(
        dataset_name="phase9_invariant_ds",
        dataset_status="SYNTHETIC_TEST_FIXTURE",
        grid=grid,
        layers=layers,
        weather=wx,
        units=units,
        logistics=logistics,
    )


def _pkg(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.FIRE_ENGINE,
    apparatus_type: str = "TYPE_3_ENGINE",
    speed: float = 4.0,
    cap: float = 100.0,
    rate: float = 2.0,
    eff: float = 1.0,
    cooldown_min: float = 15.0,
    water_cap: float | None = 1000.0,
    water_rem: float | None = 1000.0,
    lpu: float | None = 20.0,
    refill_ok: bool | None = True,
    max_slope: float = 45.0,
    allow_water: bool = False,
    headcount: int | None = 4,
    max_intensity: float | None = None,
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
            suppression_equipment=("PUMP", "HOSE_LINE"),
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
        max_fireline_intensity_kw_per_m=max_intensity,
        capability_provenance="PHASE9_TEST_PROFILE",
    )
    return OperationalResourcePackage(
        resource_id=rid,
        category=category,
        row=row,
        col=col,
        crew=crew,
        apparatus=app,
        capabilities=caps,
        cooldown_minutes=cooldown_min,
    )


def _assert_water_never_burns(outcome, ds: FirelineDataset) -> None:
    lc = ds.layers["landcover_code"].data
    water = lc == WATER_LANDCOVER_CODE
    assert np.all(ds.burnable_mask.data[water] == 0)
    for snap in outcome.snapshots:
        assert np.all(snap.cell_state[water] == int(CellState.NON_BURNABLE))
    assert np.all(outcome.final_state.cell_state[water] == int(CellState.NON_BURNABLE))


# ===========================================================================
# 1. Water-Barrier Topology Invariants (spread_physics.py & spread_baseline.py)
# ===========================================================================


def test_invariant_1a_water_is_nonflammable_and_direct_ignition_rejected() -> None:
    lc = np.full((6, 6), 10, dtype=np.int32)
    lc[2, 2] = WATER_LANDCOVER_CODE
    lc[2, 3] = WATER_LANDCOVER_CODE
    ds = _make_dataset(lc, horizon_steps=4)

    ign_water = [IgnitionEvent("bad_water", 2, 2, 0), IgnitionEvent("ok_land", 0, 0, 0)]
    cfg = SimulationConfig(horizon_steps=4, step_minutes=10, seed=42, enable_agents=False)
    for sm in (
        PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        StochasticNeighborBaselineSpread(spread_probability_per_step=0.9),
    ):
        res = run_simulation(ds, ignitions=ign_water, config=cfg, spread_model=sm)
        _assert_water_never_burns(res, ds)
        rej = [ev for ev in res.events if ev.event_type == SimulationEventType.IGNITION_REJECTED]
        assert any(ev.row == 2 and ev.col == 2 for ev in rej)


def test_invariant_1b_orthogonal_and_diagonal_corner_pinch_blocking() -> None:
    # Orthogonal water barrier col == 3
    lc_orth = np.full((6, 7), 10, dtype=np.int32)
    lc_orth[:, 3] = WATER_LANDCOVER_CODE
    ds_orth = _make_dataset(lc_orth, horizon_steps=8, wind_from_deg=270.0, wind_speed_m_s=10.0)

    # Diagonal 2-cell corner pinch isolating NW (0..2, 0..2) from SE (3..5, 3..6)
    lc_pinch = np.full((6, 7), 10, dtype=np.int32)
    lc_pinch[0:3, 3] = WATER_LANDCOVER_CODE
    lc_pinch[3:6, 2] = WATER_LANDCOVER_CODE
    # Confirm explicit corner pinch flanking (2,2) <-> (3,3) is water at (2,3) and (3,2)
    assert lc_pinch[2, 3] == WATER_LANDCOVER_CODE and lc_pinch[3, 2] == WATER_LANDCOVER_CODE
    ds_pinch = _make_dataset(lc_pinch, horizon_steps=8, wind_from_deg=315.0, wind_speed_m_s=12.0)

    # Mixed 1-water + 1-builtup pinch: (2,3)=80, (3,2)=50
    lc_mixed = lc_pinch.copy()
    lc_mixed[3, 2] = BUILTUP_LANDCOVER_CODE
    ds_mixed = _make_dataset(lc_mixed, horizon_steps=8, wind_from_deg=315.0, wind_speed_m_s=12.0)

    cfg = SimulationConfig(horizon_steps=8, step_minutes=10, seed=7, enable_agents=False)
    for ds, east_slice in (
        (ds_orth, (slice(None), slice(4, None))),
        (ds_pinch, (slice(3, None), slice(3, None))),
        (ds_mixed, (slice(3, None), slice(3, None))),
    ):
        for chaining in (True, False):
            res_p = run_simulation(
                ds,
                ignitions=[IgnitionEvent("ig", 1, 1, 0)],
                config=cfg,
                spread_model=PhysicsInformedSpreadModel(
                    params=PhysicsSpreadParameters(allow_substep_chaining=chaining, base_ros_m_per_min=8.0),
                    input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
                ),
            )
            _assert_water_never_burns(res_p, ds)
            assert np.all(res_p.final_state.cell_state[east_slice] == int(CellState.UNBURNED))

        res_s = run_simulation(
            ds,
            ignitions=[IgnitionEvent("ig", 1, 1, 0)],
            config=cfg,
            spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=1.0),
        )
        _assert_water_never_burns(res_s, ds)
        assert np.all(res_s.final_state.cell_state[east_slice] == int(CellState.UNBURNED))

    # Single obstructed flank (2,3)=80 with clear (3,2)=40 must block 1-step direct diagonal (2,2)->(3,3)
    lc_single = np.full((6, 6), 10, dtype=np.int32)
    lc_single[2, 3] = WATER_LANDCOVER_CODE
    lc_single[3, 2] = 40
    ds_single = _make_dataset(lc_single, horizon_steps=2, wind_from_deg=315.0, wind_speed_m_s=12.0)

    links = evaluate_neighbor_links(
        ds_single,
        source_row=2,
        source_col=2,
        weather_step=ds_single.weather.get_step(0),
        params=PhysicsSpreadParameters(base_ros_m_per_min=10.0),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    se_link = [lk for lk in links if (lk.target_row, lk.target_col) == (3, 3)][0]
    assert se_link.blocked_reason == "DIAGONAL_CORNER_OBSTRUCTED"
    assert se_link.ros_m_per_min == 0.0

    # Baseline suppression_cutoff_minutes path must also respect diagonal corner clearance
    st_single = _init_sim_state_with_ignitions(ds_single, [IgnitionEvent("ig", 2, 2, 0)], horizon_steps=2)
    cutoff = np.full((6, 6), np.inf, dtype=np.float64)
    cutoff[2, 2] = 5.0
    env = SpreadEnvironment(
        dataset=ds_single,
        grid=ds_single.grid,
        step=0,
        elapsed_minutes=0,
        weather_step=ds_single.weather.get_step(0),
        suppression_cutoff_minutes=cutoff,
    )
    prop = StochasticNeighborBaselineSpread(1.0).propose_spread(st_single, env, np.random.default_rng(1))
    assert not bool(prop.proposed_ignitions[3, 3])
    assert bool(prop.proposed_ignitions[3, 2])


def test_invariant_1c_real_ooty_pinch_pairs_and_open_endpoint_wraparound() -> None:
    cat = AuthoritativeCatalogue()
    ds_ooty = cat.get_dataset("real_ooty_public_v1")
    lc = ds_ooty.layers["landcover_code"].data

    # Confirmed Ooty water pinch pairs: (8,35)/(9,34) and (37,19)/(38,20)
    assert int(lc[8, 35]) == WATER_LANDCOVER_CODE and int(lc[9, 34]) == WATER_LANDCOVER_CODE
    assert int(lc[37, 19]) == WATER_LANDCOVER_CODE and int(lc[38, 20]) == WATER_LANDCOVER_CODE

    spec_tb = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    sm_tb = spec_tb.make_spread_model()
    prof = sm_tb.estimated_profile

    for src, dst in (((8, 34), (9, 35)), ((9, 35), (8, 34)), ((37, 20), (38, 19)), ((38, 19), (37, 20))):
        links = evaluate_neighbor_links(
            ds_ooty,
            source_row=src[0],
            source_col=src[1],
            weather_step=ds_ooty.weather.get_step(0) if ds_ooty.weather is not None else None,
            estimated_profile=prof,
            input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
        )
        match = [lk for lk in links if (lk.target_row, lk.target_col) == dst][0]
        assert match.blocked_reason == "DIAGONAL_CORNER_OBSTRUCTED", f"Expected pinch block for {src}->{dst}"

    # Isolated 2x2+margin crop tests around both Ooty pinch geometries (both engines)
    for wr0, wc0, wr1, wc1, ign_c, tgt_c in (
        (8, 35, 9, 34, (1, 1), (2, 2)),
        (37, 19, 38, 20, (1, 2), (2, 1)),
    ):
        lc_crop = np.full((4, 4), 10, dtype=np.int32)
        # Reconstruct exact pinch geometry at center (1,2)/(2,1) or (1,1)/(2,2)
        if (wr0, wc0) == (8, 35):
            # (8,35)->(1,2), (9,34)->(2,1), plus wall extensions so wrap-around cannot occur
            lc_crop[0:2, 2] = WATER_LANDCOVER_CODE
            lc_crop[2:4, 1] = WATER_LANDCOVER_CODE
        else:
            # (37,19)->(1,1), (38,20)->(2,2)
            lc_crop[0:2, 1] = WATER_LANDCOVER_CODE
            lc_crop[2:4, 2] = WATER_LANDCOVER_CODE
        ds_crop = _make_dataset(lc_crop, horizon_steps=6, wind_speed_m_s=10.0)
        cfg = SimulationConfig(horizon_steps=6, step_minutes=10, seed=11, enable_agents=False)
        for sm in (
            PhysicsInformedSpreadModel(
                params=PhysicsSpreadParameters(base_ros_m_per_min=8.0),
                input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
            ),
            StochasticNeighborBaselineSpread(1.0),
        ):
            res = run_simulation(ds_crop, ignitions=[IgnitionEvent("c", ign_c[0], ign_c[1], 0)], config=cfg, spread_model=sm)
            _assert_water_never_burns(res, ds_crop)
            assert int(res.final_state.cell_state[tgt_c]) == int(CellState.UNBURNED)

    # Open fuel endpoint wrap-around MUST succeed on both engines
    lc_wrap = np.full((7, 7), 10, dtype=np.int32)
    lc_wrap[1:6, 3] = WATER_LANDCOVER_CODE  # row 0 and row 6 open!
    ds_wrap = _make_dataset(lc_wrap, horizon_steps=8, wind_from_deg=270.0, wind_speed_m_s=8.0)
    cfg_w = SimulationConfig(horizon_steps=8, step_minutes=10, seed=5, enable_agents=False)
    for sm in (
        PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=8.0),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
        StochasticNeighborBaselineSpread(1.0),
    ):
        res_w = run_simulation(ds_wrap, ignitions=[IgnitionEvent("w", 1, 2, 0)], config=cfg_w, spread_model=sm)
        _assert_water_never_burns(res_w, ds_wrap)
        east_burned_or_burning = np.isin(
            res_w.final_state.cell_state[:, 4:], [int(CellState.BURNING), int(CellState.BURNED)]
        )
        assert bool(np.any(east_burned_or_burning)), f"Open endpoint wrap-around failed for {sm.model_name}"


# ===========================================================================
# 2. Physics-Informed Four-Stage Spotting Invariants (simulation/spotting.py)
# ===========================================================================


def test_invariant_2a_spotting_four_stages_separated_and_honest() -> None:
    params = SpottingParameters()
    lc = np.full((10, 14), 10, dtype=np.int32)
    lc[:, 5:8] = WATER_LANDCOVER_CODE
    lc[4, 10] = BUILTUP_LANDCOVER_CODE
    lc[1, 1] = 20  # shrub
    lc[2, 1] = 30  # grass

    # Stage A: Generation / lofting & invalid vegetation rejection
    f_tree, meta_tree, rej_tree = resolve_source_vegetation_lofting(
        0, 0, landcover_arr=lc, canopy_arr=None, params=params
    )
    f_shrub, _, _ = resolve_source_vegetation_lofting(1, 1, landcover_arr=lc, canopy_arr=None, params=params)
    f_grass, _, _ = resolve_source_vegetation_lofting(2, 1, landcover_arr=lc, canopy_arr=None, params=params)
    assert rej_tree is None
    assert f_tree > f_shrub > f_grass > 0.0
    assert meta_tree["tree_height_m"] == "UNAVAILABLE"
    assert meta_tree["dbh_cm"] == "UNAVAILABLE"
    assert meta_tree["canopy_cover_fraction"] == "UNAVAILABLE"

    lc_bad = lc.copy()
    lc_bad[0, 0] = -999
    f_bad, _, rej_bad = resolve_source_vegetation_lofting(0, 0, landcover_arr=lc_bad, canopy_arr=None, params=params)
    assert f_bad == 0.0 and rej_bad == "INVALID_SOURCE_VEGETATION"
    assert compute_fireline_intensity_proxy_kw_per_m(0.0, 5.0, params) == 0.0

    # Stage B: Downwind Transport bounds & upwind rejection
    d_calm = compute_max_spotting_distance_m(300.0, 1.5, f_tree, params)
    d_windy = compute_max_spotting_distance_m(2000.0, 14.0, f_tree, params)
    assert d_windy > d_calm > 0.0

    ds_sp = _make_dataset(lc, horizon_steps=4, wind_speed_m_s=10.0, wind_from_deg=270.0)
    wx = ds_sp.weather.get_step(0)
    tl_up, viab_up = compute_transport_likelihood_and_viability(
        200.0, d_windy, 10.0, alignment_cos=-0.5, water_gap_m=0.0, elev_delta_m=0.0, weather_step=wx, params=params
    )
    assert tl_up == 0.0 and viab_up == 0.0
    tl_far, viab_far = compute_transport_likelihood_and_viability(
        d_windy + 50.0, d_windy, 10.0, alignment_cos=1.0, water_gap_m=0.0, elev_delta_m=0.0, weather_step=wx, params=params
    )
    assert tl_far == 0.0 and viab_far == 0.0

    # Stage C: Landing & water-crossing path geometry (world meters, not cell counts)
    st_sp = _init_sim_state_with_ignitions(ds_sp, [IgnitionEvent("s", 5, 3, 0)], horizon_steps=4)
    geom = trace_flight_path_geometry(5, 3, 5, 10, cell_size_m=100.0, landcover_arr=lc, cell_state=st_sp.cell_state)
    assert geom.water_crossing is True
    assert geom.crossed_water_cells == 3
    assert geom.euclidean_distance_m == pytest.approx(700.0)
    assert geom.water_crossing_distance_m > 250.0

    _, viab_dry = compute_transport_likelihood_and_viability(
        500.0, 1500.0, 10.0, alignment_cos=1.0, water_gap_m=0.0, elev_delta_m=0.0, weather_step=wx, params=params
    )
    _, viab_wet = compute_transport_likelihood_and_viability(
        500.0, 1500.0, 10.0, alignment_cos=1.0, water_gap_m=800.0, elev_delta_m=0.0, weather_step=wx, params=params
    )
    assert viab_dry > viab_wet > 0.0

    # Stage D: Receptive ignition rejections (water, built-up, wet moisture, heavy rain) vs dry success
    fuel_arr = ds_sp.effective_fuel_load()
    moist_dry = np.full(lc.shape, 8.0, dtype=np.float32)
    p_w, r_w = compute_receiving_ignition_probability(
        5, 6, cell_state=st_sp.cell_state, fuel_remaining=fuel_arr, moisture_arr=moist_dry,
        landcover_arr=lc, ember_viability=0.8, weather_step=wx, params=params,
    )
    assert p_w == 0.0 and r_w == "TARGET_IS_WATER"

    p_b, r_b = compute_receiving_ignition_probability(
        4, 10, cell_state=st_sp.cell_state, fuel_remaining=fuel_arr, moisture_arr=moist_dry,
        landcover_arr=lc, ember_viability=0.8, weather_step=wx, params=params,
    )
    assert p_b == 0.0 and r_b == "TARGET_NON_BURNABLE"

    moist_wet = np.full(lc.shape, params.spotting_moisture_extinction_pct + 2.0, dtype=np.float32)
    p_m, r_m = compute_receiving_ignition_probability(
        5, 9, cell_state=st_sp.cell_state, fuel_remaining=fuel_arr, moisture_arr=moist_wet,
        landcover_arr=lc, ember_viability=0.8, weather_step=wx, params=params,
    )
    assert p_m == 0.0 and r_m == "MOISTURE_AT_OR_ABOVE_SPOTTING_EXTINCTION"

    wx_rain = replace(wx, precipitation_mm_per_10min=params.precipitation_suppression_mm_per_step + 0.5)
    p_r, r_r = compute_receiving_ignition_probability(
        5, 9, cell_state=st_sp.cell_state, fuel_remaining=fuel_arr, moisture_arr=moist_dry,
        landcover_arr=lc, ember_viability=0.8, weather_step=wx_rain, params=params,
    )
    assert p_r == 0.0 and r_r == "PRECIPITATION_SUPPRESSION"

    p_ok, r_ok = compute_receiving_ignition_probability(
        5, 9, cell_state=st_sp.cell_state, fuel_remaining=fuel_arr, moisture_arr=moist_dry,
        landcover_arr=lc, ember_viability=0.8, weather_step=wx, params=params,
    )
    assert r_ok is None and 0.0 < p_ok <= params.max_ignition_probability


def test_invariant_2b_zero_teleportation_across_wide_lake_calm_low_intensity() -> None:
    # Wide 800 m lake (cols 4..11 = WATER) between forest (cols 0..3) and dry grass (cols 12..15)
    lc = np.full((12, 16), 30, dtype=np.int32)
    lc[:, 0:4] = 10
    lc[:, 4:12] = WATER_LANDCOVER_CODE
    ds_calm = _make_dataset(
        lc,
        horizon_steps=8,
        wind_speed_m_s=1.0,
        wind_from_deg=270.0,
        fuel_kg_m2=0.30,
        moisture_pct=20.0,
        relative_humidity_pct=55.0,
    )
    for seed in (11, 22, 42):
        res = run_simulation(
            ds_calm,
            ignitions=[IgnitionEvent("ign_west", 6, 2, 0)],
            config=SimulationConfig(horizon_steps=8, step_minutes=10, seed=seed, enable_agents=False),
            spread_model=PhysicsInformedSpreadModel(
                params=PhysicsSpreadParameters(enable_spotting=True),
                input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
            ),
        )
        _assert_water_never_burns(res, ds_calm)
        assert res.metrics.spot_fires_across_water == 0
        assert not any(ev.event_type == SimulationEventType.SPOT_IGNITION for ev in res.events)
        assert np.all(res.final_state.cell_state[:, 12:] == int(CellState.UNBURNED))

    # Explicit candidate check across wide lake in calm/low-intensity fire must reject
    st0 = _init_sim_state_with_ignitions(ds_calm, [IgnitionEvent("ign_west", 6, 3, 0)], horizon_steps=8)
    wx0 = ds_calm.weather.get_step(0)
    cand = evaluate_explicit_spotting_candidate(
        source_cell=(6, 3),
        target_cell=(6, 12),  # 900 m across 800 m lake
        grid=ds_calm.grid,
        cell_state=st0.cell_state,
        fuel_remaining=st0.fuel_remaining,
        moisture_arr=ds_calm.layers["fuel_moisture_pct"].data,
        elev_arr=ds_calm.layers["elevation_m"].data,
        elev_valid=np.ones(ds_calm.grid.shape, dtype=bool),
        landcover_arr=ds_calm.layers["landcover_code"].data,
        canopy_arr=ds_calm.layers["canopy_cover_fraction"].data,
        head_ros_m_per_min=1.5,
        wind_speed_m_s=wx0.wind_speed_m_s,
        wind_direction_from_deg=wx0.wind_direction_from_deg,
        weather_step=wx0,
        params=SpottingParameters(),
    )
    assert cand.ignition_outcome == "REJECTED"
    assert cand.rejection_reason == "EXCEEDED_MAX_SPOTTING_DISTANCE"


# ===========================================================================
# 3. Suppression, Resource Logistics & Recovery Invariants
# ===========================================================================


def test_invariant_3a_finite_water_depletion_refill_and_dispatch_guards() -> None:
    lc = np.full((10, 10), 10, dtype=np.int32)
    lc[1, 1:4] = WATER_LANDCOVER_CODE
    src = WaterSource("WS_FINITE", "Finite Basin", water_cells=((1, 1), (1, 2)), available_water_litres=50.0)
    ap = WaterAccessPoint(
        "AP_1",
        "WS_FINITE",
        row=2,
        col=2,
        extraction_rate_litres_per_min=25.0,
        permitted_apparatus_types=("TYPE_3_ENGINE",),
    )
    # Unit starts adjacent to burning cell (5,5) with only 10 L water (enough for 0.5 cap units at 20 L/unit)
    # Wait: give enough water for 10 units? Let's make 10 L drain to 0 in step 0 while partially suppressing.
    eng = _pkg(
        "ENG_FIN",
        5,
        4,
        water_cap=100.0,
        water_rem=10.0,
        lpu=20.0,
        cap=100.0,
        rate=2.0,
        speed=5.0,
    )
    ds = _make_dataset(
        lc,
        horizon_steps=8,
        units=(eng,),
        logistics=LogisticsNetworkConfig(water_sources=(src,), water_access_points=(ap,)),
    )
    cfg = SimulationConfig(horizon_steps=8, step_minutes=10, seed=1, enable_agents=True)
    # Suppress (5,5) while (8,8) also burns -> consumes cap & drains 10 L -> remaining_water_litres == 0.0
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        ignitions=[IgnitionEvent("ig1", 5, 5, 0), IgnitionEvent("ig2", 8, 8, 0)],
        retain_history=True,
    )
    cp1 = advance_checkpoint_one_step(cp0, ds)
    u1 = cp1.controller_snapshot.states["ENG_FIN"]
    assert u1.remaining_water_litres == pytest.approx(0.0, abs=1e-9)
    assert u1.remaining_water_litres >= 0.0

    # Ensure unit is AVAILABLE (dry tank) to verify dispatch policy guard blocks empty tank
    states_dry = dict(cp1.controller_snapshot.states)
    if states_dry["ENG_FIN"].status != UnitStatus.AVAILABLE:
        states_dry["ENG_FIN"] = replace(
            states_dry["ENG_FIN"],
            status=UnitStatus.AVAILABLE,
            lifecycle_state=ResourceLifecycleState.AVAILABLE,
            assigned_target=None,
            planned_route=None,
            remaining_cooldown_minutes=0.0,
        )

    # Both NearestFeasible and RiskAware dispatch policies must block dry calibrated engine
    for pol in (NearestFeasibleDispatchPolicy(), RiskAwareDispatchPolicy()):
        plan = pol.plan_dispatch(
            states_dry,
            cp1.current_state,
            ds,
            step=1,
            elapsed_minutes=10.0,
            traversability_policy=cp1.controller_snapshot.config.traversability,
        )
        assert len(plan.decisions) == 0
        assert any(r.unit_id == "ENG_FIN" and r.reason == "WATER_TANK_EMPTY_REQUIRES_REFILL" for r in plan.rejections)

    # Refill from finite 50 L source (bounded by 50 L < 100 L tank cap)
    ctrl_mut = cp1.controller_snapshot.clone(freeze_buffers=False)
    lm = ctrl_mut.logistics_manager
    assert lm is not None
    # Ensure unit is AVAILABLE before refill if still SUPPRESSING
    if ctrl_mut.states["ENG_FIN"].status != UnitStatus.AVAILABLE:
        ctrl_mut.states["ENG_FIN"] = replace(
            ctrl_mut.states["ENG_FIN"],
            status=UnitStatus.AVAILABLE,
            lifecycle_state=ResourceLifecycleState.AVAILABLE,
            assigned_target=None,
            planned_route=None,
        )
        lm.sync_incident_states(ctrl_mut.states)

    ok_rf, st_rf = lm.request_water_refill(
        "ENG_FIN", sim_state=cp1.current_state, incident_states=ctrl_mut.states, step=1, elapsed_minutes=10.0
    )
    assert ok_rf and st_rf == "TRAVELLING_TO_WATER"
    for s in range(1, 5):
        lm.step_advance(
            incident_states=ctrl_mut.states,
            sim_state=cp1.current_state,
            step=s,
            elapsed_start=float(s * 10),
            elapsed_end=float((s + 1) * 10),
            dt_minutes=10.0,
        )
    assert lm.records["ENG_FIN"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert ctrl_mut.states["ENG_FIN"].remaining_water_litres == pytest.approx(50.0)
    assert lm.water_sources["WS_FINITE"].available_water_litres == pytest.approx(0.0)
    assert lm.water_sources["WS_FINITE"].operational_status == StagingStatus.DEPLETED

    # Depleted source rejects subsequent refill cleanly without inventing water
    ctrl_mut.states["ENG_FIN"] = replace(ctrl_mut.states["ENG_FIN"], remaining_water_litres=0.0)
    lm.sync_incident_states(ctrl_mut.states)
    ok_empty, rsn_empty = lm.request_water_refill(
        "ENG_FIN", sim_state=cp1.current_state, incident_states=ctrl_mut.states, step=5, elapsed_minutes=50.0
    )
    assert not ok_empty and "DEPLETED" in rsn_empty


def test_invariant_3b_depot_staging_travel_bay_limits_and_no_teleportation() -> None:
    d1 = _pkg("DEP_1", 1, 1, speed=1.0)  # 600 m / 10-min step
    d2 = _pkg("DEP_2", 1, 1, speed=1.0)
    depot = ResourceDepot(
        depot_id="DEP_ALPHA",
        name="Alpha Staging",
        row=1,
        col=1,
        inventory=ResourceCatalogue("cat_alpha", (d1, d2)),
        mobilisation_delay_minutes=10.0,
        max_concurrent_mobilisations=1,
    )
    ds = _make_dataset(
        np.full((12, 12), 10, dtype=np.int32),
        horizon_steps=8,
        units=(_pkg("INC_0", 10, 10),),
        logistics=LogisticsNetworkConfig(depots=(depot,)),
    )
    ctrl = MultiAgentController(ds.units, ds)
    lm = ctrl.logistics_manager
    assert lm is not None
    sim0 = _init_sim_state_with_ignitions(ds, [IgnitionEvent("ig", 8, 8, 0)], horizon_steps=8)

    # Staged units live exclusively in STAGING_DEPOT and NOT in ctrl.states
    assert "DEP_1" not in ctrl.states and "DEP_2" not in ctrl.states
    assert lm.records["DEP_1"].location_kind == ResourceLocationKind.STAGING_DEPOT

    ok1, st1 = lm.request_mobilisation("DEP_1", (1, 10), sim_state=sim0, step=0, elapsed_minutes=0.0, incident_states=ctrl.states)
    assert ok1 and st1 == "MOBILISING"
    ok2, rsn2 = lm.request_mobilisation("DEP_2", (1, 9), sim_state=sim0, step=0, elapsed_minutes=0.0, incident_states=ctrl.states)
    assert not ok2 and rsn2 == "DEPOT_MOBILISATION_BAY_FULL"

    # Step 0 (0..10): mobilisation delay finishes -> TRAVELLING, STILL NOT in ctrl.states
    lm.step_advance(incident_states=ctrl.states, sim_state=sim0, step=0, elapsed_start=0.0, elapsed_end=10.0, dt_minutes=10.0)
    assert lm.records["DEP_1"].lifecycle_state == ResourceLifecycleState.TRAVELLING
    assert lm.records["DEP_1"].location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
    assert "DEP_1" not in ctrl.states

    # Cancelling mid-transit does NOT teleport back to depot; enters RETURNING
    ctrl_can = lm.clone(freeze_buffers=False)
    ok_can, _ = ctrl_can.cancel_mobilisation("DEP_1", step=1, elapsed_minutes=10.0, reason="REASSIGN")
    assert ok_can
    assert ctrl_can.records["DEP_1"].lifecycle_state in (ResourceLifecycleState.RETURNING, ResourceLifecycleState.AVAILABLE)

    # Continuing forward reaches destination (900 m = 15 min travel -> completes in step 2)
    lm.step_advance(incident_states=ctrl.states, sim_state=sim0, step=1, elapsed_start=10.0, elapsed_end=20.0, dt_minutes=10.0)
    assert "DEP_1" not in ctrl.states
    lm.step_advance(incident_states=ctrl.states, sim_state=sim0, step=2, elapsed_start=20.0, elapsed_end=30.0, dt_minutes=10.0)
    assert "DEP_1" in ctrl.states
    assert ctrl.states["DEP_1"].position == (1, 10)
    assert lm.records["DEP_1"].location_kind == ResourceLocationKind.AT_INCIDENT


def test_invariant_3c_fatigue_resting_recovery_and_lifecycle_transitions() -> None:
    # Illegal lifecycle transitions must raise InvalidResourceLifecycleError
    for prev_s, next_s in (
        (ResourceLifecycleState.COOLDOWN, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.RECOVERING, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.REFILLING, ResourceLifecycleState.SUPPRESSING),
        (ResourceLifecycleState.UNAVAILABLE, ResourceLifecycleState.ASSIGNED),
        (ResourceLifecycleState.AVAILABLE, ResourceLifecycleState.SUPPRESSING),
    ):
        with pytest.raises(InvalidResourceLifecycleError):
            validate_resource_lifecycle_transition("U_BAD", prev_s, next_s)

    crew = _pkg("CREW_FAT", 3, 3, category=ResourceCategory.GROUND_CREW, include_apparatus=False, water_cap=None, water_rem=None, lpu=None)
    pol = RecoveryPolicyConfig(
        recovery_kind=RecoveryKind.CREW_RECOVERY,
        recovery_duration_minutes=10.0,
        require_maintenance_clearance=False,
        require_fatigue_clearance=True,
    )
    ds = _make_dataset(
        np.full((8, 8), 10, dtype=np.int32),
        horizon_steps=6,
        units=(crew,),
        logistics=LogisticsNetworkConfig(recovery_policies={"CREW_FAT": pol}),
    )
    ctrl = MultiAgentController(ds.units, ds)
    lm = ctrl.logistics_manager
    assert lm is not None
    sim0 = _init_sim_state_with_ignitions(ds, [IgnitionEvent("ig", 6, 6, 0)], horizon_steps=6)

    ok, st = lm.start_recovery("CREW_FAT", incident_states=ctrl.states, step=0, elapsed_minutes=0.0)
    assert ok and st == "RECOVERING"
    assert ctrl.states["CREW_FAT"].lifecycle_state == ResourceLifecycleState.RECOVERING

    # step_post_spread ticks 10-min timer to 0, yet unit MUST remain RECOVERING without fatigue clearance!
    ctrl.step_post_spread(sim0, step=0, elapsed_end=10.0, dt_minutes=10.0)
    assert lm.records["CREW_FAT"].lifecycle_state == ResourceLifecycleState.RECOVERING
    assert lm.records["CREW_FAT"].unavailability_reason == "CREW_FATIGUE_CLEARANCE_REQUIRED"
    assert ctrl.states["CREW_FAT"].lifecycle_state == ResourceLifecycleState.RECOVERING
    assert ctrl.states["CREW_FAT"].status == UnitStatus.COOLDOWN  # mapped status stays non-AVAILABLE

    # Explicit fatigue clearance allows completion on next step
    lm.set_recovery_clearances("CREW_FAT", fatigue_cleared=True)
    ctrl.step_post_spread(sim0, step=1, elapsed_end=20.0, dt_minutes=10.0)
    assert lm.records["CREW_FAT"].lifecycle_state == ResourceLifecycleState.AVAILABLE
    assert ctrl.states["CREW_FAT"].status == UnitStatus.AVAILABLE


def test_invariant_3d_no_suppression_before_arrival_or_during_cooldown() -> None:
    # Unit at (2, 1), target burning at (2, 6), engagement at (2, 5) = 400 m away.
    # At speed = 0.5 m/s (300 m / 10-min step), arrival takes 13.33 min -> arrives in step 1, NOT step 0!
    u_slow = _pkg(
        "U_SLOW",
        2,
        1,
        speed=0.5,
        cap=200.0,
        rate=12.0,
        cooldown_min=15.0,
        water_cap=None,
        water_rem=None,
        lpu=None,
        include_apparatus=False,
    )
    ds = _make_dataset(
        np.full((6, 9), 10, dtype=np.int32),
        horizon_steps=6,
        units=(u_slow,),
        fuel_kg_m2=3.0,
    )
    cfg = SimulationConfig(horizon_steps=6, step_minutes=10, seed=3, enable_agents=True)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(base_ros_m_per_min=0.05),  # keep fire slow
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
        dispatch_policy=NearestFeasibleDispatchPolicy(DispatchConfig(engagement_range_cells=1)),
        ignitions=[IgnitionEvent("ig1", 2, 6, 0), IgnitionEvent("ig2", 5, 8, 0)],
        retain_history=True,
    )
    # Step 0 (0..10 min): still en route -> ZERO suppression effort & ZERO capacity consumed
    cp1 = advance_checkpoint_one_step(cp0, ds)
    ctrl1 = cp1.controller_snapshot
    u1 = ctrl1.states["U_SLOW"]
    assert u1.status == UnitStatus.MOVING
    assert float(ctrl1.suppression_effort[2, 6]) == 0.0
    assert u1.remaining_capacity_units == pytest.approx(200.0)
    step0_sup_evs = [
        ev for ev in ctrl1.events
        if ev.step == 0 and ev.event_type in (AgentEventType.SUPPRESSION_APPLIED, AgentEventType.CAPACITY_CONSUMED)
    ]
    assert len(step0_sup_evs) == 0

    # Step 1 (10..20 min): arrives at 13.33 min, suppresses (2,6) within step, enters COOLDOWN with full 15.0 min
    cp2 = advance_checkpoint_one_step(cp1, ds)
    ctrl2 = cp2.controller_snapshot
    u2 = ctrl2.states["U_SLOW"]
    assert u2.status == UnitStatus.COOLDOWN
    assert u2.remaining_cooldown_minutes == pytest.approx(15.0)
    assert any(ev.step == 1 and ev.event_type == AgentEventType.TARGET_SUPPRESSED for ev in ctrl2.events)

    # Step 2 (20..30 min): unit in COOLDOWN -> rejected by dispatch, zero suppression applied, cooldown -> 5.0 min
    plan_cd = NearestFeasibleDispatchPolicy().plan_dispatch(
        ctrl2.states, cp2.current_state, ds, step=2, elapsed_minutes=20.0, traversability_policy=ctrl2.config.traversability
    )
    assert len(plan_cd.decisions) == 0
    assert any(r.reason == "NO_AVAILABLE_ELIGIBLE_UNITS" for r in plan_cd.rejections)
    # Also confirm explicit UNIT_IN_COOLDOWN guard if remaining_cooldown_minutes > 0 even when status is AVAILABLE
    plan_cd_rem = NearestFeasibleDispatchPolicy().plan_dispatch(
        {"U_SLOW": replace(ctrl2.states["U_SLOW"], status=UnitStatus.AVAILABLE)},
        cp2.current_state,
        ds,
        step=2,
        elapsed_minutes=20.0,
        traversability_policy=ctrl2.config.traversability,
    )
    assert any(r.unit_id == "U_SLOW" and r.reason == "UNIT_IN_COOLDOWN" for r in plan_cd_rem.rejections)
    cp3 = advance_checkpoint_one_step(cp2, ds)
    u3 = cp3.controller_snapshot.states["U_SLOW"]
    assert u3.status == UnitStatus.COOLDOWN
    assert u3.remaining_cooldown_minutes == pytest.approx(5.0)
    assert not any(ev.step == 2 and ev.event_type == AgentEventType.SUPPRESSION_APPLIED for ev in cp3.controller_snapshot.events)


def test_invariant_3e_no_water_cell_or_diagonal_pinch_traversal() -> None:
    lc = np.full((8, 8), 10, dtype=np.int32)
    # Full orthogonal water wall col 4 EXCEPT a diagonal pinch (3,4)=80, (4,3)=80?
    # Pure diagonal pinch isolating (0..3, 0..3) from (4..7, 4..7):
    lc_pinch = np.full((8, 8), 10, dtype=np.int32)
    lc_pinch[0:4, 4] = WATER_LANDCOVER_CODE
    lc_pinch[4:8, 3] = WATER_LANDCOVER_CODE
    ds_p = _make_dataset(lc_pinch, horizon_steps=4, units=(_pkg("U", 2, 2, allow_water=False),))
    trav = build_traversability_grid(ds_p, unit_constraints=MovementConstraints(allow_water_traversal=False))

    # Diagonal pinch route must be blocked
    assert find_shortest_path((3, 3), (4, 4), trav, ds_p.grid, travel_speed_m_s=3.5) is None
    ss = compute_single_source_routes((2, 2), ((4, 4), (5, 5)), trav, ds_p.grid, travel_speed_m_s=3.5)
    assert (4, 4) not in ss and (5, 5) not in ss

    # With one bridge cell opened at (0,4), route must avoid every water cell
    lc_bridge = lc_pinch.copy()
    lc_bridge[0, 4] = 10
    ds_b = _make_dataset(lc_bridge, horizon_steps=4, units=(_pkg("U", 3, 3, allow_water=False),))
    trav_b = build_traversability_grid(ds_b, unit_constraints=MovementConstraints(allow_water_traversal=False))
    route_b = find_shortest_path((3, 3), (4, 4), trav_b, ds_b.grid, travel_speed_m_s=3.5)
    assert route_b is not None
    assert all(int(lc_bridge[r, c]) != WATER_LANDCOVER_CODE for r, c in route_b.waypoints)

    # Controller _validate_forced_dispatch_plan rejects forced route entering water or crossing diagonal pinch
    ds_p_u = _make_dataset(lc_pinch, horizon_steps=4, units=(_pkg("U", 3, 3, allow_water=False),))
    ctrl_p = MultiAgentController(ds_p_u.units, ds_p_u)
    sim_p = _init_sim_state_with_ignitions(
        ds_p_u, [IgnitionEvent("ig", 5, 5, 0), IgnitionEvent("ig2", 4, 5, 0)], horizon_steps=4
    )
    bad_route = PlannedRoute(
        waypoints=((3, 3), (4, 4)),
        leg_distances_m=(141.42,),
        leg_cost_multipliers=(1.0,),
        leg_travel_times_min=(0.67,),
        total_distance_m=141.42,
        total_weighted_cost_m=141.42,
        estimated_travel_minutes=0.67,
    )
    bad_plan = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U",
                target=SuppressionTarget("t1", 5, 5, 4, 4, 141.42, 0, 0.0),
                route=bad_route,
                objective_value=0.67,
                objective_name="min_eta",
                reason="FORCED_PINCH_TEST",
            ),
        )
    )
    with pytest.raises(ValueError, match="blocked diagonal corner"):
        ctrl_p._validate_forced_dispatch_plan(bad_plan, sim_p)

    # Also verify forced route stepping directly onto water cell (3,4)=80 raises ValueError
    water_route = PlannedRoute(
        waypoints=((3, 3), (3, 4)),
        leg_distances_m=(100.0,),
        leg_cost_multipliers=(1.0,),
        leg_travel_times_min=(0.48,),
        total_distance_m=100.0,
        total_weighted_cost_m=100.0,
        estimated_travel_minutes=0.48,
    )
    water_plan = DispatchPlan(
        decisions=(
            DispatchDecision(
                unit_id="U",
                target=SuppressionTarget("t2", 4, 5, 3, 4, 141.42, 0, 0.0),
                route=water_route,
                objective_value=0.48,
                objective_name="min_eta",
                reason="FORCED_WATER_TEST",
            ),
        )
    )
    with pytest.raises(ValueError, match="non-traversable"):
        ctrl_p._validate_forced_dispatch_plan(water_plan, sim_p)


# ===========================================================================
# 4. All 8 Terminal States & Backend/API/Frontend Enum Sync Invariants
# ===========================================================================


def test_invariant_4a_all_eight_terminal_states_and_containment_vs_extinction() -> None:
    expected_8 = {
        "EXTINGUISHED",
        "CONTAINED",
        "RESOURCE_LIMITED",
        "UNREACHABLE",
        "UNSAFE_TO_ATTACK",
        "HORIZON_REACHED",
        "WEATHER_INPUT_EXHAUSTED",
        "ACTIVE",
    }
    assert {s.value for s in IncidentTerminalStatus} == expected_8

    # 1. EXTINGUISHED (0 burning, 0 persisting fronts, 0 known future ignitions)
    #    & pending future ignition must prevent false EXTINGUISHED
    ds_base = _make_dataset(np.full((10, 10), 10, dtype=np.int32), horizon_steps=8, units=(_pkg("U1", 1, 1),))
    cp_fut = capture_simulation_checkpoint(
        ds_base,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("fut", 5, 5, 4)],
        config=SimulationConfig(horizon_steps=8, seed=1, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    st_fut, _, _ = classify_incident_terminal_status(cp_fut, ds_base)
    assert st_fut != IncidentTerminalStatus.EXTINGUISHED
    cp_ext = replace(cp_fut, pending_ignitions_by_step=(), checkpoint_digest="")
    st_ext, _, feas_ext = classify_incident_terminal_status(cp_ext, ds_base)
    assert st_ext == IncidentTerminalStatus.EXTINGUISHED and feas_ext is True

    # 2. CONTAINED (active fire enclosed by permanent water -> NOT EXTINGUISHED)
    lc_ring = np.full((9, 9), 10, dtype=np.int32)
    lc_ring[2:7, 2:7] = WATER_LANDCOVER_CODE
    lc_ring[4, 4] = 10
    ds_ring = _make_dataset(lc_ring, horizon_steps=8, units=(_pkg("U_RING", 0, 0),))
    cp_ring = capture_simulation_checkpoint(
        ds_ring,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_ring", 4, 4, 0)],
        config=SimulationConfig(horizon_steps=8, seed=2, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    out_ring = run_operational_horizon(
        ds_ring,
        checkpoint=cp_ring,
        target_horizon_steps=2,
        weather_timeline=weather_timeline_from_dataset(ds_ring),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    assert out_ring.terminal_status == IncidentTerminalStatus.CONTAINED
    assert out_ring.extinction_verified is False

    # 3. WEATHER_INPUT_EXHAUSTED (must NOT be masked by CONTAINED or completed horizon)
    cp_wx = replace(
        cp_ring,
        completed=True,
        completion_reason=CompletionReason.WEATHER_INPUT_EXHAUSTED,
        checkpoint_digest="",
    )
    st_wx, _, feas_wx = classify_incident_terminal_status(cp_wx, ds_ring)
    assert st_wx == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED and feas_wx is False

    # 4. HORIZON_REACHED (horizon hit with uncontained reachable fire)
    cp_hor = capture_simulation_checkpoint(
        ds_base,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_h", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=2, seed=3, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    cp_hor_end = advance_checkpoint_one_step(advance_checkpoint_one_step(cp_hor, ds_base), ds_base)
    st_hor, _, feas_hor = classify_incident_terminal_status(cp_hor_end, ds_base)
    assert st_hor == IncidentTerminalStatus.HORIZON_REACHED and feas_hor is False

    # 5. UNSAFE_TO_ATTACK (fireline intensity exceeds every resource max_fireline_intensity_kw_per_m)
    ds_unsafe = _make_dataset(
        np.full((10, 10), 10, dtype=np.int32),
        horizon_steps=8,
        wind_speed_m_s=15.0,
        fuel_kg_m2=3.5,
        moisture_pct=5.0,
        units=(_pkg("U_FRAGILE", 5, 4, max_intensity=1.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),),
    )
    cp_unsafe = capture_simulation_checkpoint(
        ds_unsafe,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_u", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=8, seed=4, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    causal_unsafe = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_unsafe, ds_unsafe))
    dec_unsafe, _ = coordinate_extinction_step(causal_unsafe, ds_unsafe)
    assert dec_unsafe.terminal_status == IncidentTerminalStatus.UNSAFE_TO_ATTACK

    # 6. UNREACHABLE (water wall isolates fire from available units)
    lc_unreach = np.full((10, 10), 10, dtype=np.int32)
    lc_unreach[:, 4] = WATER_LANDCOVER_CODE
    ds_unreach = _make_dataset(lc_unreach, horizon_steps=8, units=(_pkg("U_WEST", 5, 1),))
    cp_unreach = capture_simulation_checkpoint(
        ds_unreach,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_east", 5, 7, 0)],
        config=SimulationConfig(horizon_steps=8, seed=5, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    causal_unreach = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_unreach, ds_unreach))
    dec_unreach, _ = coordinate_extinction_step(causal_unreach, ds_unreach)
    assert dec_unreach.terminal_status == IncidentTerminalStatus.UNREACHABLE

    # 7. RESOURCE_LIMITED (tiny capacity cannot suppress burning cell)
    ds_reslim = _make_dataset(
        np.full((10, 10), 10, dtype=np.int32),
        horizon_steps=8,
        units=(_pkg("U_TINY", 5, 4, cap=0.5, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),),
    )
    cp_reslim = capture_simulation_checkpoint(
        ds_reslim,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_rl", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=8, seed=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    causal_reslim = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_reslim, ds_reslim))
    dec_reslim, _ = coordinate_extinction_step(causal_reslim, ds_reslim)
    assert dec_reslim.terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED

    # 8. ACTIVE (viable unit fighting reachable uncontained fire within horizon)
    ds_act = _make_dataset(
        np.full((10, 10), 10, dtype=np.int32),
        horizon_steps=8,
        units=(_pkg("U_STRONG", 5, 3, cap=500.0, rate=3.0),),
    )
    cp_act = capture_simulation_checkpoint(
        ds_act,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("ig_a", 5, 5, 0)],
        config=SimulationConfig(horizon_steps=8, seed=7, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        retain_history=True,
    )
    causal_act = project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp_act, ds_act))
    dec_act, _ = coordinate_extinction_step(causal_act, ds_act)
    assert dec_act.terminal_status == IncidentTerminalStatus.ACTIVE


def _parse_ts_union(ts_source: str, type_name: str) -> set[str]:
    m = re.search(rf"export\s+type\s+{re.escape(type_name)}\s*=\s*([^;]+);", ts_source, re.MULTILINE)
    assert m is not None, f"Could not find TypeScript union type {type_name}"
    return set(re.findall(r"'([A-Z0-9_]+)'", m.group(1)))


def test_invariant_4b_backend_api_and_frontend_enum_sync_and_no_conflation() -> None:
    ts_path = REPO_ROOT / "frontend" / "src" / "types" / "fireline.ts"
    ts_text = ts_path.read_text(encoding="utf-8")

    # Verify exact 1-to-1 sync of IncidentTerminalStatus, ResourceLifecycleState, ResourceCategory, UnitStatus, CellState
    assert _parse_ts_union(ts_text, "IncidentTerminalStatus") == {s.value for s in IncidentTerminalStatus}
    assert _parse_ts_union(ts_text, "ResourceLifecycleState") == {s.value for s in ResourceLifecycleState}
    assert _parse_ts_union(ts_text, "ResourceCategory") == {c.value for c in ResourceCategory}
    assert _parse_ts_union(ts_text, "UnitStatus") == {u.value for u in UnitStatus}

    m_cell = re.search(r"export\s+const\s+CellState\s*=\s*\{([^}]+)\}", ts_text, re.MULTILINE)
    assert m_cell is not None
    ts_cells = {k: int(v) for k, v in re.findall(r"([A-Z_]+)\s*:\s*(\d+)", m_cell.group(1))}
    assert ts_cells == {c.name: int(c.value) for c in CellState}

    # Check frontend components never conflate CONTAINED with EXTINGUISHED
    playback_ts = (REPO_ROOT / "frontend" / "src" / "components" / "layout" / "PlaybackBar.tsx").read_text(
        encoding="utf-8"
    )
    assert "terminalStatus !== 'EXTINGUISHED'" in playback_ts
    assert "terminalStatus !== 'CONTAINED'" not in playback_ts

    overview_ts = (REPO_ROOT / "frontend" / "src" / "views" / "CommandOverviewView.tsx").read_text(
        encoding="utf-8"
    )
    assert "EXTINGUISHED_NO_ACTIVE_FIRE" in overview_ts
    assert "WEATHER_INPUT_EXHAUSTED" in overview_ts
    assert "terminalStatus === 'CONTAINED'" not in overview_ts  # never maps CONTAINED to extinguished alert

    # Check live HTTP API /api/simulations/{id}/extinction returns valid IncidentTerminalStatus
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    mgr = SimulationSessionManager(cat)
    app = FirelineAppState(catalogue=cat, sessions=mgr)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=60)
        headers = {"Content-Type": "application/json", "Host": f"127.0.0.1:{srv.server_port}"}
        conn.request(
            "POST",
            "/api/simulations",
            body=json.dumps({
                "scenario_id": "WOODLAND_BASELINE",
                "horizon_steps": 80,
                "max_operational_horizon_steps": 288,
                "weather_continuation_policy": "PAUSE_WEATHER_UNAVAILABLE",
                "policy_mode": "adaptive_multi_agent",
            }),
            headers=headers,
        )
        created = json.loads(conn.getresponse().read().decode("utf-8"))
        sid = created["session_id"]

        conn.request("POST", f"/api/simulations/{sid}/execute", body=json.dumps({"include_comparison": False}), headers=headers)
        executed = json.loads(conn.getresponse().read().decode("utf-8"))
        assert executed["status"] == "PAUSED_WEATHER_UNAVAILABLE"
        assert executed["terminal_status"] == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value

        conn.request("GET", f"/api/simulations/{sid}/extinction", headers={"Host": f"127.0.0.1:{srv.server_port}"})
        ext_payload = json.loads(conn.getresponse().read().decode("utf-8"))
        assert ext_payload["terminal_status"] == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
        assert ext_payload["extinction_feasible"] is False
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

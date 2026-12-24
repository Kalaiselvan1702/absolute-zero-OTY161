"""Deterministic regression tests for Phase 4 environment-driven resource demand estimation.

Verifies Cases A-S, inventory vs demand vs shortfall separation, no preset 4-unit cap,
zero fabricated human headcount/apparatus claims, dynamic rolling-horizon updates,
and live backend `/api/simulations/{id}/demand` read-only endpoint behavior.
"""
from __future__ import annotations

from dataclasses import replace
import http.client
import json
import threading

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
    ResourceDemandConfig,
    SimulationConfig,
    SimulationEvent,
    SimulationEventType,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    capture_simulation_checkpoint,
    estimate_incident_resource_demand,
    should_recalculate_demand,
)
from fireline.optimization import (
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    run_rolling_horizon,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, make_api_handler
from fireline.api.sessions import SimulationSessionManager
from fireline.contracts.layers import WATER_LANDCOVER_CODE


def _make_unit(
    uid: str,
    row: int,
    col: int,
    *,
    speed: float = 3.5,
    cap: float = 90.0,
    rate: float = 1.8,
    cooldown: float = 10.0,
    status: UnitStatus = UnitStatus.AVAILABLE,
) -> UnitSpec:
    return UnitSpec(
        unit_id=uid,
        row=row,
        col=col,
        travel_speed_m_s=speed,
        suppression_capacity_units=cap,
        suppression_rate_units_per_min=rate,
        cooldown_minutes=cooldown,
        initial_status=status,
    )


def _make_demand_dataset(
    rows: int = 20,
    cols: int = 20,
    *,
    landcover: np.ndarray | None = None,
    elevation: np.ndarray | None = None,
    fuel_kg_m2: float | np.ndarray = 2.0,
    moisture_pct: float | np.ndarray = 12.0,
    wind_speed_m_s: float = 4.0,
    wind_from_deg: float = 270.0,
    attach_weather: bool = True,
    attach_canopy: bool = True,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
    step_overrides: dict[int, dict[str, float]] | None = None,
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
    prov_syn = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="demand_test", units="class")
    prov_est = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="demand_test", units="est")

    lc = (
        np.full((rows, cols), 10, dtype=np.int32)
        if landcover is None
        else np.asarray(landcover, dtype=np.int32)
    )
    bm = np.where(
        (lc == WATER_LANDCOVER_CODE) | (lc == 50) | (lc == 60) | (lc == 70),
        0,
        1,
    ).astype(np.uint8)
    el = (
        np.full((rows, cols), 1500.0, dtype=np.float32)
        if elevation is None
        else np.asarray(elevation, dtype=np.float32)
    )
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
    layers: dict[str, Layer2D] = {
        "elevation_m": Layer2D("elevation_m", el, "m", prov_est),
        "landcover_code": Layer2D("landcover_code", lc, "code", prov_syn, is_categorical=True),
        "burnable_mask": Layer2D("burnable_mask", bm, "bool", prov_syn, is_categorical=True),
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl, "kg/m^2", prov_est),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm, "%", prov_est),
    }
    if attach_canopy:
        layers["canopy_cover_fraction"] = Layer2D(
            "canopy_cover_fraction",
            np.where(bm == 1, 0.75, 0.0).astype(np.float32),
            "fraction",
            prov_est,
        )

    weather = None
    if attach_weather:
        recs = []
        for s in range(horizon_steps + 1):
            ov = (step_overrides or {}).get(s, {})
            recs.append(
                {
                    "step": s,
                    "elapsed_minutes": s * 10,
                    "temperature_c": 26.0,
                    "relative_humidity_pct": 35.0,
                    "wind_speed_m_s": float(ov.get("wind_speed_m_s", wind_speed_m_s)),
                    "wind_direction_from_deg": float(ov.get("wind_direction_from_deg", wind_from_deg)),
                    "precipitation_mm_per_10min": 0.0,
                    "provenance": "DEMAND_TEST",
                }
            )
        weather = WeatherSeries(records=pd.DataFrame(recs), step_minutes=10, provenance=prov_est)

    return FirelineDataset(
        dataset_name="synthetic_demand_test",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers=layers,
        weather=weather,
        units=units,
    )


def _capture_step0(
    ds: FirelineDataset,
    ignitions: list[IgnitionEvent],
    *,
    units: tuple[UnitSpec, ...] | None = None,
    enable_spotting: bool = False,
):
    cfg = SimulationConfig(horizon_steps=ds.grid.horizon_steps, step_minutes=10, seed=42, enable_agents=True)
    return capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ignitions,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=enable_spotting),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
        enable_agents=True,
        units=units if units is not None else ds.units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        causal_only=False,
    )


def test_cases_a_b_small_vs_large_continuous_dense_fire() -> None:
    """Cases A & B: Tiny accessible ignition demands ~1 unit (not preset 4); larger dense fire demands strictly more."""
    units_4 = tuple(_make_unit(f"U0{i+1}", 2, 2 + i * 2) for i in range(4))
    ds_small = _make_demand_dataset(20, 20, wind_speed_m_s=2.0, fuel_kg_m2=1.0, moisture_pct=16.0, units=units_4)
    ckpt_small = _capture_step0(ds_small, [IgnitionEvent("s1", 10, 10, 0)])
    d_small = estimate_incident_resource_demand(ckpt_small, ds_small)

    assert d_small.estimated_required_abstract_units == 1
    assert d_small.inventory.configured_count == 4
    assert "human firefighter" not in d_small.unit_semantics_disclaimer.lower() or "not human" in d_small.unit_semantics_disclaimer.lower()

    # Larger dense forest perimeter fire (8 distinct edge ignitions)
    ds_large = _make_demand_dataset(20, 20, wind_speed_m_s=9.0, fuel_kg_m2=3.2, moisture_pct=8.0, units=units_4)
    large_igns = [
        IgnitionEvent(f"l_{k}", r, c, 0)
        for k, (r, c) in enumerate(
            [(8, 8), (8, 9), (8, 10), (9, 8), (9, 10), (10, 8), (10, 9), (10, 10)]
        )
    ]
    ckpt_large = _capture_step0(ds_large, large_igns)
    d_large = estimate_incident_resource_demand(ckpt_large, ds_large)

    assert d_large.operational_task_count > d_small.operational_task_count
    assert d_large.required_suppression_capacity_units > d_small.required_suppression_capacity_units
    assert d_large.estimated_required_abstract_units > d_small.estimated_required_abstract_units
    assert d_large.estimated_required_abstract_units > 4  # Emerges past 4 dynamically!


def test_cases_c_d_wind_single_front_vs_multiple_separate_fronts() -> None:
    """Cases C & D: Separate burning fronts raise concurrency & front count vs single contiguous front."""
    units = tuple(_make_unit(f"U0{i+1}", 2, 2 + i * 2) for i in range(4))
    ds = _make_demand_dataset(24, 24, wind_speed_m_s=12.0, wind_from_deg=270.0, fuel_kg_m2=2.5, moisture_pct=8.0, units=units)

    # Single contiguous 4-cell front
    ign_one = [IgnitionEvent(f"o_{k}", 10 + k, 10, 0) for k in range(4)]
    d_one = estimate_incident_resource_demand(_capture_step0(ds, ign_one), ds)
    assert d_one.active_fire_front_count == 1
    assert any(t.category == OperationalTaskCategory.HEAD_FIRE_INTERCEPTION for t in d_one.tasks)

    # Four widely separated fronts (different locations on 24x24 grid)
    ign_multi = [
        IgnitionEvent("m0", 4, 16, 0),
        IgnitionEvent("m1", 10, 6, 0),
        IgnitionEvent("m2", 16, 16, 0),
        IgnitionEvent("m3", 20, 8, 0),
    ]
    d_multi = estimate_incident_resource_demand(_capture_step0(ds, ign_multi), ds)
    assert d_multi.active_fire_front_count == 4
    assert d_multi.active_perimeter_edges_count > d_one.active_perimeter_edges_count
    assert sum(t.projected_downstream_spread_cells for t in d_multi.tasks) > sum(
        t.projected_downstream_spread_cells for t in d_one.tasks
    )
    assert d_multi.estimated_required_abstract_units >= d_one.estimated_required_abstract_units


def test_cases_e_f_g_dry_vs_moist_steep_vs_gentle_high_vs_low_continuity() -> None:
    """Cases E, F, G: Demand responds cleanly to moisture, terrain slope, and fuel continuity."""
    units = tuple(_make_unit(f"U0{i+1}", 2, 2 + i * 2) for i in range(4))
    igns = [IgnitionEvent(f"e_{k}", 10 + k, 10, 0) for k in range(3)]

    # Case E: Dry (6%) vs moist (32%)
    ds_dry = _make_demand_dataset(20, 20, wind_speed_m_s=10.0, fuel_kg_m2=2.5, moisture_pct=6.0, units=units)
    ds_wet = _make_demand_dataset(20, 20, wind_speed_m_s=10.0, fuel_kg_m2=2.5, moisture_pct=32.0, units=units)
    d_dry = estimate_incident_resource_demand(_capture_step0(ds_dry, igns), ds_dry)
    d_wet = estimate_incident_resource_demand(_capture_step0(ds_wet, igns), ds_wet)
    assert d_dry.tasks[0].fireline_intensity_kw_per_m > d_wet.tasks[0].fireline_intensity_kw_per_m
    assert d_dry.estimated_required_abstract_units >= d_wet.estimated_required_abstract_units
    assert d_dry.tasks[0].projected_downstream_spread_cells > d_wet.tasks[0].projected_downstream_spread_cells

    # Case F: Steep uphill downwind slope vs flat terrain
    r_idx, c_idx = np.indices((20, 20))
    steep_elev = (1000.0 + 35.0 * c_idx).astype(np.float32)  # +35m / 100m = 0.35 tan (~19 deg) climbing East
    ds_flat = _make_demand_dataset(20, 20, wind_speed_m_s=8.0, wind_from_deg=270.0, fuel_kg_m2=2.4, moisture_pct=10.0, units=units)
    ds_steep = _make_demand_dataset(20, 20, elevation=steep_elev, wind_speed_m_s=8.0, wind_from_deg=270.0, fuel_kg_m2=2.4, moisture_pct=10.0, units=units)
    d_flat = estimate_incident_resource_demand(_capture_step0(ds_flat, igns), ds_flat)
    d_steep = estimate_incident_resource_demand(_capture_step0(ds_steep, igns), ds_steep)
    assert d_steep.tasks[0].fireline_intensity_kw_per_m > d_flat.tasks[0].fireline_intensity_kw_per_m
    assert d_steep.tasks[0].spread_risk_score > d_flat.tasks[0].spread_risk_score

    # Case G: High continuity vs fragmented non-burnable bare/rock pockets around ignition
    lc_frag = np.full((20, 20), 10, dtype=np.int32)
    lc_frag[9:14, 11] = 60  # Bare/sparse barrier immediately East of igns
    lc_frag[9, 9:12] = 60
    lc_frag[13, 9:12] = 60
    ds_cont = _make_demand_dataset(20, 20, wind_speed_m_s=8.0, fuel_kg_m2=2.4, moisture_pct=10.0, units=units)
    ds_frag = _make_demand_dataset(20, 20, landcover=lc_frag, wind_speed_m_s=8.0, fuel_kg_m2=2.4, moisture_pct=10.0, units=units)
    d_cont = estimate_incident_resource_demand(_capture_step0(ds_cont, igns), ds_cont)
    d_frag = estimate_incident_resource_demand(_capture_step0(ds_frag, igns), ds_frag)
    assert d_cont.active_perimeter_edges_count > d_frag.active_perimeter_edges_count
    assert sum(t.projected_downstream_spread_cells for t in d_cont.tasks) > sum(
        t.projected_downstream_spread_cells for t in d_frag.tasks
    )


def test_cases_h_i_water_partition_and_spot_ignition_new_task() -> None:
    """Cases H & I: Wide water divides accessible fire partitions; spot ignition triggers new task."""
    lc_river = np.full((20, 20), 10, dtype=np.int32)
    lc_river[:, 8:11] = WATER_LANDCOVER_CODE  # 300 m river
    units_west = tuple(_make_unit(f"W0{i+1}", 4 + i * 3, 2) for i in range(4))
    ds_w = _make_demand_dataset(20, 20, landcover=lc_river, wind_speed_m_s=12.0, fuel_kg_m2=2.4, moisture_pct=8.0, units=units_west)

    # Case H: Fire solely on East shore while all 4 units sit trapped on West shore
    ckpt_east_fire = _capture_step0(ds_w, [IgnitionEvent("e_fire1", 10, 14, 0), IgnitionEvent("e_fire2", 11, 14, 0)])
    d_w = estimate_incident_resource_demand(ckpt_east_fire, ds_w)
    assert d_w.inventory.configured_count == 4
    assert d_w.inventory.deployable_count == 0
    assert d_w.inventory.unavailable_count == 4
    assert d_w.shortfall.shortfall_abstract_units >= 1
    assert not d_w.extinction_feasible_under_current_inventory
    assert any("WATER_OR_TERRAIN" in rsn or "UNREACHABLE" in rsn for rsn in d_w.inventory.unavailable_reasons.values())

    # Case I: Spot ignition event appears across river -> creates ISOLATED_SPOT_FIRE_SUPPRESSION task
    ckpt_west_base = _capture_step0(ds_w, [IgnitionEvent("w_fire", 10, 5, 0)])
    d_before_spot = estimate_incident_resource_demand(ckpt_west_base, ds_w)

    # Add a disconnected spot burning cell on East bank + matching SPOT_IGNITION event in checkpoint
    next_cs = ckpt_west_base.current_state.cell_state.copy()
    next_cs[10, 14] = int(CellState.BURNING)
    new_state = replace(ckpt_west_base.current_state, cell_state=next_cs)
    spot_ev = SimulationEvent(
        event_type=SimulationEventType.SPOT_IGNITION,
        step=0,
        elapsed_minutes=0,
        row=10,
        col=14,
        event_id="spot_test_1",
        metadata={"source_cell": [10, 5], "water_crossing": True},
    )
    ckpt_after_spot = replace(
        ckpt_west_base,
        current_state=new_state,
        simulation_events=ckpt_west_base.simulation_events + (spot_ev,),
    )
    d_after_spot = estimate_incident_resource_demand(ckpt_after_spot, ds_w)
    assert d_after_spot.active_fire_front_count == 2
    assert any(t.category == OperationalTaskCategory.ISOLATED_SPOT_FIRE_SUPPRESSION for t in d_after_spot.tasks)
    assert "ACTIVE_SPOT_IGNITION_FRONT(S)" in d_after_spot.drivers_increasing_demand
    assert d_after_spot.estimated_required_abstract_units > d_before_spot.estimated_required_abstract_units


def test_cases_j_k_l_depleted_cooldown_and_partially_unreachable_fleet() -> None:
    """Cases J, K, L: Depleted, cooldown, and water-isolated units remain cleanly accounted outside deployable."""
    lc_river = np.full((20, 20), 10, dtype=np.int32)
    lc_river[:, 9:11] = WATER_LANDCOVER_CODE
    igns = [IgnitionEvent("f1", 10, 4, 0), IgnitionEvent("f2", 11, 4, 0)]

    # Case J: All resources depleted (0 remaining capacity -> UNAVAILABLE)
    units_dep = tuple(_make_unit(f"D0{i+1}", 3 + i * 2, 2, status=UnitStatus.UNAVAILABLE) for i in range(3))
    ds_j = _make_demand_dataset(20, 20, landcover=lc_river, units=units_dep)
    d_j = estimate_incident_resource_demand(_capture_step0(ds_j, igns), ds_j)
    assert d_j.inventory.configured_count == 3
    assert d_j.inventory.deployable_count == 0
    assert d_j.inventory.unavailable_count == 3
    assert d_j.shortfall.shortfall_abstract_units == d_j.estimated_required_abstract_units

    # Case K: Units on COOLDOWN (cloning controller cleanly rather than mutating frozen state)
    ds_k = _make_demand_dataset(
        20, 20, landcover=lc_river, units=tuple(_make_unit(f"C0{i+1}", 3 + i * 2, 2, cooldown=15.0) for i in range(2))
    )
    ckpt_k = _capture_step0(ds_k, igns)
    ctrl_cd = ckpt_k.controller_snapshot.clone(freeze_buffers=False)
    for uid, st in list(ctrl_cd.states.items()):
        ctrl_cd.states[uid] = replace(st, status=UnitStatus.COOLDOWN, remaining_cooldown_minutes=12.0)
    ckpt_cd = replace(ckpt_k, controller_snapshot=ctrl_cd)
    d_k = estimate_incident_resource_demand(ckpt_cd, ds_k)
    assert d_k.inventory.deployable_count == 0
    assert d_k.inventory.unavailable_count == 2
    assert all(v == "ON_COOLDOWN" for v in d_k.inventory.unavailable_reasons.values())

    # Case L: Mixed reachability (2 on West shore with fire, 2 trapped across river on East shore)
    units_mixed = (
        _make_unit("W1", 6, 3),
        _make_unit("W2", 14, 3),
        _make_unit("E1", 6, 15),
        _make_unit("E2", 14, 15),
    )
    ds_l = _make_demand_dataset(20, 20, landcover=lc_river, units=units_mixed)
    d_l = estimate_incident_resource_demand(_capture_step0(ds_l, igns), ds_l)
    assert d_l.inventory.configured_count == 4
    assert set(d_l.inventory.deployable_unit_ids) == {"W1", "W2"}
    assert set(d_l.inventory.unavailable_unit_ids) == {"E1", "E2"}
    assert "E1" in d_l.idle_deployable_unit_reasons


def test_cases_m_n_o_p_more_than_four_diminishing_returns_full_and_idle_deployment() -> None:
    """Cases M, N, O, P: >4 units work seamlessly; extra zero-benefit units stay idle cleanly."""
    # Case M: 8 configured units vs 8 spread-out targets -> >4 deployable & recommended!
    units_8 = tuple(_make_unit(f"U{i:02d}", 2 + (i % 4) * 4, 2 + (i // 4) * 14) for i in range(8))
    igns_8 = [IgnitionEvent(f"t{i}", 2 + (i % 4) * 4, 5 + (i // 4) * 8, 0) for i in range(8)]
    ds_m = _make_demand_dataset(20, 20, wind_speed_m_s=10.0, fuel_kg_m2=2.8, moisture_pct=8.0, units=units_8)
    d_m = estimate_incident_resource_demand(_capture_step0(ds_m, igns_8), ds_m)
    assert d_m.inventory.configured_count == 8
    assert d_m.inventory.deployable_count == 8
    assert len(d_m.optimal_recommended_deployment) == 8

    # Case N: 10 configured units vs tiny 1-cell accessible fire -> stops curve early, doesn't over-recommend 10!
    units_10 = tuple(_make_unit(f"U{i:02d}", 2 + i, 2) for i in range(10))
    ds_n = _make_demand_dataset(20, 20, wind_speed_m_s=2.0, fuel_kg_m2=1.2, moisture_pct=15.0, units=units_10)
    d_n = estimate_incident_resource_demand(_capture_step0(ds_n, [IgnitionEvent("tiny", 10, 10, 0)]), ds_n)
    assert d_n.inventory.configured_count == 10
    assert d_n.estimated_required_abstract_units == 1
    assert len(d_n.optimal_recommended_deployment) == 1
    assert len(d_n.idle_deployable_unit_reasons) >= 9

    # Case O: All safe available units deployed (4 units vs 6 urgent threats)
    units_4 = tuple(_make_unit(f"A{i}", 4 + i * 3, 4) for i in range(4))
    igns_6 = [IgnitionEvent(f"h{i}", 4 + i * 2, 10, 0) for i in range(6)]
    ds_o = _make_demand_dataset(20, 20, wind_speed_m_s=11.0, fuel_kg_m2=2.5, moisture_pct=8.0, units=units_4)
    d_o = estimate_incident_resource_demand(_capture_step0(ds_o, igns_6), ds_o)
    assert len(d_o.optimal_recommended_deployment) == 4
    assert d_o.idle_deployable_unit_reasons == {}

    # Case P: Self-extinguishing interior-like pocket (burning cell completely walled by non-burnable built-up 50)
    lc_box = np.full((12, 12), 50, dtype=np.int32)
    lc_box[2:5, 2:5] = 50
    lc_box[6, 6] = 10  # Isolated 1-cell burnable pocket surrounded by non-burnable!
    ds_p = _make_demand_dataset(
        12, 12, landcover=lc_box, wind_speed_m_s=3.0, units=(_make_unit("U1", 1, 1), _make_unit("U2", 1, 2))
    )
    d_p = estimate_incident_resource_demand(_capture_step0(ds_p, [IgnitionEvent("walled", 6, 6, 0)]), ds_p)
    assert d_p.necessary_task_count == 0
    assert d_p.estimated_required_abstract_units == 0
    assert len(d_p.optimal_recommended_deployment) == 0
    assert set(d_p.idle_deployable_unit_reasons.keys()) == {"U1", "U2"}


def test_cases_q_r_time_dependent_containment_reduction_and_wind_shift_increase() -> None:
    """Cases Q & R: Closed-loop RH demand decreases upon containment and recalculates/rises on wind shift."""
    # Case Q: Closed-loop TERRAIN_BOUNDARIES reduces demand to 0 after extinguishment
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds_tb = cat.get_dataset(spec.dataset_id)
    rh = run_rolling_horizon(
        ds_tb,
        config=spec.make_sim_config(seed=spec.default_seed, horizon_steps=spec.horizon_steps),
        spread_model=spec.make_spread_model(),
        **spec.engine_kwargs(),
        rolling_config=RollingHorizonConfig(
            lookahead_steps=8,
            replan_interval_steps=6,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode="risk_aware",
            replan_on_wind_shift=True,
            strategic_layer_enabled=True,
            separate_baseline_anchors=True,
            estimate_resource_demand=True,
        ),
    )
    assert len(rh.resource_demand_history) >= 2
    assert rh.latest_resource_demand is not None
    peak_units = max(h["estimated_required_abstract_units"] for h in rh.resource_demand_history)
    final_units = rh.resource_demand_history[-1]["estimated_required_abstract_units"]
    assert final_units < peak_units or rh.latest_resource_demand.necessary_task_count == 0

    # Case R: Wind shift trigger & demand jump under sudden speed/angle intensification
    units = tuple(_make_unit(f"U{i}", 2 + i * 3, 2) for i in range(4))
    ds_calm = _make_demand_dataset(
        20, 20, wind_speed_m_s=2.5, wind_from_deg=270.0, fuel_kg_m2=2.5, moisture_pct=8.0, units=units, horizon_steps=6
    )
    ds_shift = _make_demand_dataset(
        20,
        20,
        wind_speed_m_s=2.5,
        wind_from_deg=270.0,
        fuel_kg_m2=2.5,
        moisture_pct=8.0,
        units=units,
        horizon_steps=6,
        step_overrides={2: {"wind_speed_m_s": 14.0, "wind_direction_from_deg": 315.0}},
    )
    igns = [IgnitionEvent("r0", 8, 8, 0), IgnitionEvent("r1", 9, 8, 0), IgnitionEvent("r2", 10, 8, 0)]
    ckpt0 = _capture_step0(ds_calm, igns)
    prev = estimate_incident_resource_demand(ckpt0, ds_calm)

    cfg_r = SimulationConfig(horizon_steps=6, step_minutes=10, seed=42, enable_agents=True)
    ckpt_step2 = capture_simulation_checkpoint(
        ds_shift,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg_r,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        units=units,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    trig, rsn = should_recalculate_demand(prev, ckpt_step2, ds_shift, last_weather=(270.0, 2.5))
    assert trig is True
    assert rsn.startswith("WIND_SHIFT_TRIGGERED")
    d_shifted = estimate_incident_resource_demand(ckpt_step2, ds_shift, previous_assessment=prev, recalculation_reason=rsn)
    assert d_shifted.estimated_required_abstract_units >= prev.estimated_required_abstract_units
    assert d_shifted.required_suppression_capacity_units > prev.required_suppression_capacity_units
    assert d_shifted.tasks[0].fireline_intensity_kw_per_m > prev.tasks[0].fireline_intensity_kw_per_m


def test_case_s_missing_weather_and_unavailable_inputs_honest_uncertainty() -> None:
    """Case S: Missing weather & canopy runs safely without fabricated wind and elevates uncertainty."""
    units = (_make_unit("U1", 3, 3), _make_unit("U2", 3, 6))
    ds_no_wx = _make_demand_dataset(
        16, 16, attach_weather=False, attach_canopy=False, fuel_kg_m2=2.2, moisture_pct=12.0, units=units
    )
    cfg = SimulationConfig(horizon_steps=4, step_minutes=10, seed=42, enable_agents=True)
    # Capture step 0 using StochasticNeighborBaselineSpread (does not require WeatherSeries)
    from fireline import StochasticNeighborBaselineSpread

    ckpt = capture_simulation_checkpoint(
        ds_no_wx,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent("nw", 8, 8, 0), IgnitionEvent("nw2", 8, 9, 0)],
        config=cfg,
        spread_model=StochasticNeighborBaselineSpread(0.25),
        enable_agents=True,
        units=units,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )
    d = estimate_incident_resource_demand(ckpt, ds_no_wx)
    assert d.input_availability_matrix["weather_wind"] == "UNAVAILABLE"
    assert d.input_availability_matrix["canopy_cover_fraction"] == "UNAVAILABLE"
    assert d.input_availability_matrix["protected_assets"] == "UNAVAILABLE"
    assert d.confidence_status == "LOW_CONFIDENCE_MISSING_WEATHER"
    assert any("WEATHER_WIND_UNAVAILABLE" in w for w in d.missing_input_warnings)
    assert d.required_abstract_units_upper_bound >= d.estimated_required_abstract_units >= 1


def test_live_api_demand_endpoint_and_session_lifecycle() -> None:
    """Backend session & HTTP GET /api/simulations/{id}/demand work live without mocks."""
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    sessions = SimulationSessionManager(cat)
    app = FirelineAppState(catalogue=cat, sessions=sessions)

    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_api_handler(app))
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        body = json.dumps({"scenario_id": "TERRAIN_BOUNDARIES", "policy_mode": "rolling_horizon"})
        conn.request("POST", "/api/simulations", body=body, headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"})
        resp_create = json.loads(conn.getresponse().read().decode("utf-8"))
        sid = resp_create["session_id"]

        # Query demand on READY session (on-demand query)
        conn.request("GET", f"/api/simulations/{sid}/demand", headers={"Host": f"127.0.0.1:{port}"})
        r1 = conn.getresponse()
        assert r1.status == 200
        d1 = json.loads(r1.read().decode("utf-8"))
        assert d1["source"] == "LIVE_PYTHON_BACKEND"
        assert d1["decision_step"] == 0
        assert "inventory" in d1 and "shortfall" in d1

        # Advance 3 steps and verify demand updates cleanly
        conn.request(
            "POST",
            f"/api/simulations/{sid}/advance",
            body=json.dumps({"steps": 3}),
            headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
        )
        r_adv = conn.getresponse()
        assert r_adv.status == 200
        _ = r_adv.read()

        conn.request("GET", f"/api/simulations/{sid}/demand", headers={"Host": f"127.0.0.1:{port}"})
        r2 = conn.getresponse()
        assert r2.status == 200
        d2 = json.loads(r2.read().decode("utf-8"))
        assert d2["decision_step"] == 3
    finally:
        srv.shutdown()
        srv.server_close()

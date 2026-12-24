"""Paired multi-seed benchmark & profiling suite for FIRELINE Phase 7 Adaptive Multi-Agent Extinction.

Compares 5 strategies from identical initial POST_STEP checkpoints (digest-verified):
  A. A_NoIntervention            (HoldIdleDispatchPolicy)
  B. B_NearestFeasible_Static    (NearestFeasibleDispatchPolicy)
  C. C_RiskAware_Static          (RiskAwareDispatchPolicy)
  D. D_Strategic_Tactical_RH     (Phase 7.3 Strategic + Tactical Rolling Horizon)
  E. E_Adaptive_MultiAgent       (Phase 7 Adaptive Multi-Agent Extinction Optimiser)

Evaluates:
  - Curated scenarios: WOODLAND_BASELINE, HIGH_WIND_SPREAD, TERRAIN_BOUNDARIES, RESOURCE_CONTAINMENT (5 paired seeds each)
  - PhysicsInformedSpreadModel 180-deg wind reversal (5 paired seeds)
  - Multi-front concurrent ignitions (5 paired seeds)
  - Heterogeneous fleet (GROUND_CREW + FIRE_ENGINE + WATER_TENDER) (5 paired seeds)
  - Constrained cooperative sub-threshold fleet (5 paired seeds)
  - Synthetic logistics (depot mobilisation + finite water refill) (5 paired seeds)
  - 20-seed paired stochastic CRN sweeps (`step_indexed_crn=True`, isotropic baseline noted honestly)
  - cProfile + tracemalloc CPU & memory profiling (cold vs warm, N=12 scaling)

Outputs JSON, CSV, and Markdown under `benchmarks/adaptive_extinction_experiments/results/`.
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import io
import json
import platform
import pstats
import sys
import time
import tracemalloc
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fireline import (  # noqa: E402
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
    NearestFeasibleDispatchPolicy,
    OperationalResourcePackage,
    PersonnelSpec,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    ResourceCatalogue,
    ResourceCategory,
    ResourceDepot,
    RiskAwareDispatchPolicy,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    UnitStatus,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue  # noqa: E402
from fireline.contracts.layers import WATER_LANDCOVER_CODE  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    ExtinctionCoordinatorConfig,
    IncidentTerminalStatus,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    classify_incident_terminal_status,
    run_rolling_horizon,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest  # noqa: E402

STRATEGIES: tuple[str, ...] = (
    "A_NoIntervention",
    "B_NearestFeasible_Static",
    "C_RiskAware_Static",
    "D_Strategic_Tactical_RH",
    "E_Adaptive_MultiAgent",
)

SEEDS_5: tuple[int, ...] = (20261219, 101, 102, 103, 104)
SEEDS_20: tuple[int, ...] = tuple(range(1001, 1021))


def _prov(name: str = "phase7_bench") -> LayerProvenance:
    return LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name=name, units="u")


def _pkg(
    rid: str,
    row: int,
    col: int,
    *,
    category: ResourceCategory = ResourceCategory.FIRE_ENGINE,
    speed: float = 3.8,
    cap: float = 90.0,
    rate: float = 2.1,
    eff: float = 1.0,
    cooldown: float = 12.0,
    water_cap: float | None = 1800.0,
    water_rem: float | None = 1800.0,
    lpu: float | None = 20.0,
    refill_ok: bool | None = True,
    max_intensity: float | None = None,
    supported_tasks: tuple[str, ...] = (),
    headcount: int | None = 4,
    include_apparatus: bool = True,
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
        max_fireline_intensity_kw_per_m=max_intensity,
        crew_size=headcount,
        supported_task_categories=supported_tasks,
        capability_provenance="SYNTHETIC_BENCHMARK_PROFILE",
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
    )


def _synth_dataset(
    rows: int = 24,
    cols: int = 24,
    *,
    landcover: np.ndarray | None = None,
    fuel_kg_m2: float = 2.2,
    moisture_pct: float = 10.0,
    wind_speed_m_s: float = 7.0,
    wind_from_deg: float = 270.0,
    wind_dir_fn: Any | None = None,
    units: tuple[UnitSpec | OperationalResourcePackage, ...] = (),
    logistics: LogisticsNetworkConfig | None = None,
    horizon_steps: int = 24,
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
    bm = (lc != WATER_LANDCOVER_CODE).astype(np.uint8)
    fl = np.where(bm == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    fm = np.full((rows, cols), float(moisture_pct), dtype=np.float32)
    el = np.full((rows, cols), 1200.0, dtype=np.float32)
    can = np.where(bm == 1, 0.7, 0.0).astype(np.float32)
    wx_rows = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 28.0,
            "relative_humidity_pct": 30.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": (
                float(wind_dir_fn(s)) if wind_dir_fn is not None else float(wind_from_deg)
            ),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "SYNTHETIC_BENCHMARK",
        }
        for s in range(horizon_steps + 1)
    ]
    return FirelineDataset(
        dataset_name="phase7_bench_synth",
        dataset_status="SYNTHETIC_BENCHMARK_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", el, "m", _prov("elev")),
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


def _compute_metrics(
    strategy: str,
    scenario_id: str,
    seed: int,
    cp_digest: str,
    cs: np.ndarray,
    elapsed_min: float,
    agent_states: Any,
    grid: Any,
    init_aff: int,
    *,
    reason: str,
    terminal_status: str,
    replan_count: int = 0,
    ws_replans: int = 0,
    rollouts: int = 0,
    wall_ms: float = 0.0,
) -> dict[str, Any]:
    area_ha = float(grid.cell_area_ha)
    burning = int((cs == int(CellState.BURNING)).sum())
    burned = int((cs == int(CellState.BURNED)).sum())
    suppressed = int((cs == int(CellState.SUPPRESSED)).sum())
    affected = burning + burned + suppressed
    eff = 0.0
    wasted = 0.0
    travel = 0.0
    active_u = 0
    for uid in sorted(agent_states):
        st = agent_states[uid]
        d = float(st.accumulated_travel_distance_m)
        travel += d
        if d > 0.0 or st.remaining_capacity_units < st.total_capacity_units:
            active_u += 1
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            if int(cs[r, c]) == int(CellState.SUPPRESSED):
                eff += cap
            elif int(cs[r, c]) == int(CellState.BURNED):
                wasted += cap
    tot_cap = eff + wasted
    eff_pct = (100.0 * eff / tot_cap) if tot_cap > 0.0 else None
    ext = reason == "EXTINGUISHED_NO_ACTIVE_FIRE"
    return {
        "scenario_id": scenario_id,
        "seed": int(seed),
        "initial_cp_digest": cp_digest,
        "strategy": strategy,
        "completion_reason": reason,
        "terminal_status": terminal_status,
        "extinguished": ext,
        "extinction_time_min": round(float(elapsed_min), 1) if ext else None,
        "burning_cells": burning,
        "burned_cells": burned,
        "burned_area_ha": round(burned * area_ha, 2),
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "affected_area_ha": round(affected * area_ha, 2),
        "new_ignited_after_cp": max(0, affected - init_aff),
        "effective_capacity": round(eff, 2),
        "wasted_capacity": round(wasted, 2),
        "efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "travel_distance_m": round(travel, 1),
        "units_used": active_u,
        "units_total": len(agent_states),
        "protected_region_vuln_exposure": "UNAVAILABLE",
        "replan_count": int(replan_count),
        "wind_shift_replans": int(ws_replans),
        "rollout_calls": int(rollouts),
        "wall_time_ms": round(wall_ms, 1),
    }


def _run_static(
    cp_k: Any,
    ds: FirelineDataset,
    policy: Any,
    strategy: str,
    scenario_id: str,
    seed: int,
    cp_digest: str,
    init_aff: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cur = cp_k
    while not cur.completed:
        cur = advance_checkpoint_one_step(cur, ds, override_dispatch_policy=policy)
    wall = (time.perf_counter() - t0) * 1000.0
    assert cur.controller_snapshot is not None
    term_st, _, _ = classify_incident_terminal_status(cur, ds)
    return _compute_metrics(
        strategy,
        scenario_id,
        seed,
        cp_digest,
        cur.current_state.cell_state,
        float(cur.current_state.elapsed_minutes),
        cur.controller_snapshot.states,
        ds.grid,
        init_aff,
        reason=cur.completion_reason.value,
        terminal_status=term_st.value,
        wall_ms=wall,
    )


def _run_rh_strategic(
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    seed: int,
    cp_digest: str,
    init_aff: int,
    *,
    stride: int = 6,
    lookahead: int = 6,
    max_cands: int = 6,
    strat_h: int = 18,
) -> dict[str, Any]:
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp_k,
        rolling_config=RollingHorizonConfig(
            lookahead_steps=lookahead,
            replan_interval_steps=stride,
            candidate_gen_config=CandidateGenConfig(max_candidates=max_cands),
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            follow_on_stride_policy_mode="risk_aware",
            replan_on_wind_shift=True,
            strategic_layer_enabled=True,
            strategic_horizon_steps=strat_h,
            separate_baseline_anchors=True,
        ),
    )
    sim = rh.simulation_result
    term_st = (
        rh.step_records[-1].terminal_status.value
        if (rh.step_records and rh.step_records[-1].terminal_status is not None)
        else (
            IncidentTerminalStatus.EXTINGUISHED.value
            if sim.metrics.completion_reason.value == "EXTINGUISHED_NO_ACTIVE_FIRE"
            else IncidentTerminalStatus.HORIZON_REACHED.value
        )
    )
    return _compute_metrics(
        "D_Strategic_Tactical_RH",
        scenario_id,
        seed,
        cp_digest,
        sim.final_state.cell_state,
        float(sim.final_state.elapsed_minutes),
        sim.final_agent_states,
        ds.grid,
        init_aff,
        reason=sim.metrics.completion_reason.value,
        terminal_status=term_st,
        replan_count=rh.optimization_steps_executed,
        ws_replans=rh.wind_shift_replans_count,
        rollouts=rh.total_rollout_calls_executed,
        wall_ms=rh.total_wall_time_ms,
    )


def _run_adaptive(
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    seed: int,
    cp_digest: str,
    init_aff: int,
    *,
    stride: int = 6,
    strat_h: int = 18,
) -> dict[str, Any]:
    rh = run_rolling_horizon(
        ds,
        initial_checkpoint=cp_k,
        rolling_config=RollingHorizonConfig(
            adaptive_multi_agent_mode=True,
            replan_interval_steps=stride,
            strategic_layer_enabled=True,
            strategic_horizon_steps=strat_h,
            schedule_logistics=True,
            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
            coordinator_config=ExtinctionCoordinatorConfig(
                replan_interval_steps=stride,
                strategic_layer_enabled=True,
                strategic_horizon_steps=strat_h,
                wind_shift_angle_threshold_deg=35.0,
                wind_shift_speed_delta_m_s=1.5,
                schedule_logistics=True,
            ),
        ),
    )
    sim = rh.simulation_result
    if sim.metrics.completion_reason.value == "EXTINGUISHED_NO_ACTIVE_FIRE":
        term_st = IncidentTerminalStatus.EXTINGUISHED.value
    elif (
        rh.latest_extinction_decision is not None
        and rh.latest_extinction_decision.terminal_status == IncidentTerminalStatus.CONTAINED
    ):
        term_st = IncidentTerminalStatus.CONTAINED.value
    elif sim.metrics.completion_reason.value == "HORIZON_REACHED":
        term_st = IncidentTerminalStatus.HORIZON_REACHED.value
    else:
        term_st = (
            rh.latest_extinction_decision.terminal_status.value
            if rh.latest_extinction_decision is not None
            else IncidentTerminalStatus.ACTIVE.value
        )
    return _compute_metrics(
        "E_Adaptive_MultiAgent",
        scenario_id,
        seed,
        cp_digest,
        sim.final_state.cell_state,
        float(sim.final_state.elapsed_minutes),
        sim.final_agent_states,
        ds.grid,
        init_aff,
        reason=sim.metrics.completion_reason.value,
        terminal_status=term_st,
        replan_count=rh.optimization_steps_executed,
        ws_replans=rh.wind_shift_replans_count,
        rollouts=rh.total_rollout_calls_executed,
        wall_ms=rh.total_wall_time_ms,
    )


def _eval_5_arms(
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    seed: int,
    *,
    stride: int = 6,
    lookahead: int = 6,
    max_cands: int = 6,
    strat_h: int = 18,
) -> list[dict[str, Any]]:
    cp_digest = compute_full_checkpoint_state_digest(cp_k)
    cs = cp_k.current_state.cell_state
    init_aff = int(
        (
            (cs == int(CellState.BURNING))
            | (cs == int(CellState.BURNED))
            | (cs == int(CellState.SUPPRESSED))
        ).sum()
    )
    return [
        _run_static(cp_k, ds, HoldIdleDispatchPolicy(), "A_NoIntervention", scenario_id, seed, cp_digest, init_aff),
        _run_static(cp_k, ds, NearestFeasibleDispatchPolicy(), "B_NearestFeasible_Static", scenario_id, seed, cp_digest, init_aff),
        _run_static(cp_k, ds, RiskAwareDispatchPolicy(), "C_RiskAware_Static", scenario_id, seed, cp_digest, init_aff),
        _run_rh_strategic(cp_k, ds, scenario_id, seed, cp_digest, init_aff, stride=stride, lookahead=lookahead, max_cands=max_cands, strat_h=strat_h),
        _run_adaptive(cp_k, ds, scenario_id, seed, cp_digest, init_aff, stride=stride, strat_h=strat_h),
    ]


def _run_curated_block(cat: AuthoritativeCatalogue, scenario_id: str, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    rows: list[dict[str, Any]] = []
    # Keep horizon <= 72 for finite synthetic weather series!
    eff_horizon = min(int(spec.horizon_steps), 72 if spec.dataset_id == "synthetic_dev_v0_1" else int(spec.horizon_steps))
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=sd, horizon_steps=eff_horizon),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while not cp.completed and cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, scenario_id, sd))
    return rows


def _run_physics_wind_reversal_block(cat: AuthoritativeCatalogue, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    ds = cat.get_dataset("synthetic_dev_v0_1")
    df = ds.weather.records.copy()
    df["wind_speed_m_s"] = 9.0
    df["wind_direction_from_deg"] = np.where(df["step"] < 12, 90.0, 270.0)
    ds_w = replace(ds, weather=WeatherSeries(df, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))
    units = (
        UnitSpec("U_EAST", 30, 39, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
        UnitSpec("U_WEST", 30, 21, 3.8, 100.0, 2.5, 15.0, UnitStatus.AVAILABLE),
    )
    igns = [IgnitionEvent("c1", 30, 30, 0, 1.0, "SYNTH_WIND_SHIFT")]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds_w,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            units=units,
            config=SimulationConfig(seed=sd, horizon_steps=32, snapshot_interval=1, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 10:
            cp = advance_checkpoint_one_step(cp, ds_w, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds_w, "PHYSICS_180DEG_WIND_REVERSAL", sd, stride=10, strat_h=16))
    return rows


def _run_multi_front_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    units = tuple(_pkg(f"U{i}", 12, 6 + i * 3) for i in range(4))
    ds = _synth_dataset(26, 26, wind_speed_m_s=7.0, fuel_kg_m2=2.4, moisture_pct=9.0, units=units, horizon_steps=20)
    igns = [
        IgnitionEvent("f1", 5, 12, 0),
        IgnitionEvent("f2", 18, 12, 0),
        IgnitionEvent("f3", 12, 20, 0),
    ]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=20, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 4:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, "MULTI_FRONT_CONCURRENT", sd, stride=4, lookahead=5, max_cands=5, strat_h=12))
    return rows


def _run_heterogeneous_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    units = (
        _pkg("GC_LOW", 10, 6, category=ResourceCategory.GROUND_CREW, max_intensity=4000.0, include_apparatus=False, headcount=6, cap=90.0, rate=2.0),
        _pkg("ENG_1", 10, 15, category=ResourceCategory.FIRE_ENGINE, max_intensity=40000.0, headcount=4, cap=90.0, rate=2.2),
        _pkg("ENG_2", 14, 15, category=ResourceCategory.FIRE_ENGINE, max_intensity=40000.0, headcount=4, cap=90.0, rate=2.2),
        _pkg("TENDER_1", 8, 14, category=ResourceCategory.WATER_TENDER, supported_tasks=("ISOLATED_SPOT_FIRE_SUPPRESSION",), max_intensity=40000.0, headcount=2, cap=90.0, rate=2.0),
    )
    ds = _synth_dataset(22, 22, wind_speed_m_s=8.0, fuel_kg_m2=2.5, moisture_pct=8.0, units=units, horizon_steps=18)
    igns = [IgnitionEvent("h1", 11, 10, 0), IgnitionEvent("h2", 12, 10, 0)]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=18, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 3:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, "HETEROGENEOUS_CAPABILITIES", sd, stride=4, lookahead=4, max_cands=4, strat_h=10))
    return rows


def _run_cooperative_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    # Sub-threshold units (10.0 + 9.0 = 19.0 >= 18.0) -> solo cannot finish, cooperative succeeds!
    units = (
        _pkg("COOP_1", 10, 7, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_2", 10, 13, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_3", 6, 10, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_4", 14, 10, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
    )
    ds = _synth_dataset(20, 20, wind_speed_m_s=4.0, fuel_kg_m2=1.8, moisture_pct=11.0, units=units, horizon_steps=16)
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )
    igns = [IgnitionEvent("c1", 10, 10, 0)]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=16, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            agent_config=acfg,
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 2:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, "CONSTRAINED_COOPERATIVE_FLEET", sd, stride=3, lookahead=4, max_cands=4, strat_h=10))
    return rows


def _run_synthetic_logistics_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    dep_u = _pkg("DEP_ENG", 2, 2, speed=4.5, cap=90.0, rate=2.5)
    depot = ResourceDepot("DEP_N", "North Depot", 2, 2, ResourceCatalogue("dcat", (dep_u,)), mobilisation_delay_minutes=10.0)
    w_src = WaterSource("SRC_1", "Basin", water_cells=((2, 16),), available_water_litres=3600.0)
    wap = WaterAccessPoint("WAP_1", "SRC_1", row=3, col=16, extraction_rate_litres_per_min=200.0)
    net = LogisticsNetworkConfig(depots=(depot,), water_sources=(w_src,), water_access_points=(wap,))
    inc_u1 = _pkg("INC_DRY", 10, 14, water_cap=1000.0, water_rem=0.0, lpu=20.0, refill_ok=True)
    inc_u2 = _pkg("INC_READY", 10, 7, water_cap=1000.0, water_rem=1000.0, lpu=20.0, refill_ok=True)
    lc = np.full((20, 20), 10, dtype=np.int32)
    lc[2, 16] = WATER_LANDCOVER_CODE
    ds = _synth_dataset(20, 20, landcover=lc, wind_speed_m_s=5.0, fuel_kg_m2=2.0, units=(inc_u1, inc_u2), logistics=net, horizon_steps=20)
    igns = [IgnitionEvent("l1", 10, 10, 0), IgnitionEvent("l2", 11, 10, 0)]
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=20, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 2:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, "SYNTHETIC_LOGISTICS_DEPOT_REFILL", sd, stride=4, lookahead=4, max_cands=4, strat_h=10))
    return rows


def _run_stochastic_crn_20_seeds(cat: AuthoritativeCatalogue, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=SimulationConfig(
                seed=sd,
                horizon_steps=28,
                snapshot_interval=1,
                allow_demonstration_scenarios=True,
                enable_agents=True,
            ),
            spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=0.22),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            step_indexed_crn=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while cp.next_step_index < 8:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(_eval_5_arms(cp, ds, "HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS", sd, stride=6, lookahead=4, max_cands=4, strat_h=12))
    return rows


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scen_strat: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_scen_strat.setdefault((r["scenario_id"], r["strategy"]), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    scenarios = sorted({r["scenario_id"] for r in rows})
    for sc in scenarios:
        summary[sc] = {"strategies": {}, "paired_comparisons": {}}
        for st in STRATEGIES:
            sub = by_scen_strat.get((sc, st), [])
            if not sub:
                continue
            aff = np.array([float(x["affected_cells"]) for x in sub], dtype=float)
            brn = np.array([float(x["burned_cells"]) for x in sub], dtype=float)
            sup = np.array([float(x["suppressed_cells"]) for x in sub], dtype=float)
            rem = np.array([float(x["burning_cells"]) for x in sub], dtype=float)
            wst = np.array([float(x["wasted_capacity"]) for x in sub], dtype=float)
            trv = np.array([float(x["travel_distance_m"]) for x in sub], dtype=float)
            wms = np.array([float(x["wall_time_ms"]) for x in sub], dtype=float)
            summary[sc]["strategies"][st] = {
                "n": len(sub),
                "affected_mean": round(float(np.mean(aff)), 2),
                "affected_std": round(float(np.std(aff)), 2),
                "affected_median": round(float(np.median(aff)), 2),
                "affected_iqr": round(float(np.percentile(aff, 75) - np.percentile(aff, 25)), 2),
                "burned_mean": round(float(np.mean(brn)), 2),
                "burned_std": round(float(np.std(brn)), 2),
                "suppressed_mean": round(float(np.mean(sup)), 2),
                "residual_burning_mean": round(float(np.mean(rem)), 2),
                "wasted_cap_mean": round(float(np.mean(wst)), 2),
                "travel_m_mean": round(float(np.mean(trv)), 1),
                "wall_ms_median": round(float(np.median(wms)), 1),
                "extinguished_count": sum(1 for x in sub if x["extinguished"]),
            }

        # Paired win/tie/loss of E_Adaptive_MultiAgent vs D_Strategic_Tactical_RH and C_RiskAware_Static
        e_by_seed = {x["seed"]: x for x in by_scen_strat.get((sc, "E_Adaptive_MultiAgent"), [])}
        for cmp_st in ("D_Strategic_Tactical_RH", "C_RiskAware_Static"):
            c_by_seed = {x["seed"]: x for x in by_scen_strat.get((sc, cmp_st), [])}
            common = sorted(set(e_by_seed) & set(c_by_seed))
            if not common:
                continue
            wins_aff = sum(1 for s in common if e_by_seed[s]["affected_cells"] < c_by_seed[s]["affected_cells"])
            ties_aff = sum(1 for s in common if e_by_seed[s]["affected_cells"] == c_by_seed[s]["affected_cells"])
            loss_aff = len(common) - wins_aff - ties_aff
            deltas = [e_by_seed[s]["affected_cells"] - c_by_seed[s]["affected_cells"] for s in common]
            summary[sc]["paired_comparisons"][f"E_vs_{cmp_st}"] = {
                "n_paired": len(common),
                "wins_lower_affected": wins_aff,
                "ties_affected": ties_aff,
                "losses_higher_affected": loss_aff,
                "mean_delta_affected_cells": round(float(np.mean(deltas)), 2),
            }
    return summary


def _profile_workload(label: str, fn: Any) -> dict[str, Any]:
    tracemalloc.start()
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    fn()
    pr.disable()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cur_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ps = pstats.Stats(pr, stream=io.StringIO()).sort_stats("cumulative")
    top_funcs = []
    for func, stat in list(ps.stats.items())[:12]:
        filename, lineno, funcname = func
        cc, nc, tt, ct, _ = stat
        top_funcs.append(
            {
                "func": f"{Path(filename).name}:{lineno}:{funcname}",
                "ncalls": int(nc),
                "tottime_ms": round(tt * 1000.0, 2),
                "cumtime_ms": round(ct * 1000.0, 2),
            }
        )
    # Sort explicitly by cumtime_ms descending for clarity
    top_funcs.sort(key=lambda x: -x["cumtime_ms"])
    return {
        "label": label,
        "wall_time_ms": round(wall_ms, 1),
        "tracemalloc_current_kib": round(cur_b / 1024.0, 1),
        "tracemalloc_peak_kib": round(peak_b / 1024.0, 1),
        "top_cumulative": top_funcs[:8],
    }


def _run_profiling_suite(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds = cat.get_dataset(spec.dataset_id)

    def _make_cp() -> Any:
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=20261219, horizon_steps=36),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        return cp

    cp_ooty = _make_cp()
    profiles.append(
        _profile_workload(
            "TERRAIN_BOUNDARIES_H36_StrategicRH_cold",
            lambda: run_rolling_horizon(
                ds,
                initial_checkpoint=cp_ooty,
                rolling_config=RollingHorizonConfig(
                    lookahead_steps=6, replan_interval_steps=6, strategic_layer_enabled=True, separate_baseline_anchors=True,
                    candidate_gen_config=CandidateGenConfig(max_candidates=6),
                ),
            ),
        )
    )
    profiles.append(
        _profile_workload(
            "TERRAIN_BOUNDARIES_H36_AdaptiveMultiAgent_cold",
            lambda: run_rolling_horizon(
                ds,
                initial_checkpoint=cp_ooty,
                rolling_config=RollingHorizonConfig(
                    adaptive_multi_agent_mode=True, replan_interval_steps=6, strategic_layer_enabled=True,
                ),
            ),
        )
    )
    profiles.append(
        _profile_workload(
            "TERRAIN_BOUNDARIES_H36_AdaptiveMultiAgent_warm",
            lambda: run_rolling_horizon(
                ds,
                initial_checkpoint=cp_ooty,
                rolling_config=RollingHorizonConfig(
                    adaptive_multi_agent_mode=True, replan_interval_steps=6, strategic_layer_enabled=True,
                ),
            ),
        )
    )

    # N=12 fleet scaling profile
    units_12 = tuple(_pkg(f"U{i:02d}", 2 + (i % 4), 2 + (i // 4) * 3) for i in range(12))
    ds_12 = _synth_dataset(22, 22, wind_speed_m_s=8.0, fuel_kg_m2=2.4, moisture_pct=8.0, units=units_12, horizon_steps=16)
    cp_12 = capture_simulation_checkpoint(
        ds_12,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent(f"ig_{k}", 10 + (k % 2), 10 + (k // 2), 0) for k in range(4)],
        config=SimulationConfig(seed=42, horizon_steps=16, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
    )
    profiles.append(
        _profile_workload(
            "FLEET_SCALING_N12_H16_AdaptiveMultiAgent",
            lambda: run_rolling_horizon(
                ds_12,
                initial_checkpoint=cp_12,
                rolling_config=RollingHorizonConfig(
                    adaptive_multi_agent_mode=True, replan_interval_steps=4, strategic_layer_enabled=True,
                ),
            ),
        )
    )
    return profiles


def _render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# FIRELINE Phase 7 Adaptive Multi-Agent Extinction — Benchmark & Profiling Report",
        "",
        f"- Generated UTC: `{rep['generated_utc']}` | Python `{rep['python_version']}`",
        "- **Scientific Honesty Notice:** All metrics reflect uncalibrated software simulation models (`reduced_order_physics_mtt` or isotropic `stochastic_8_neighbor_baseline`) with synthetic or estimated fuel/weather inputs. Stochastic CRN blocks are explicitly separated from directional physics wind-shift tests.",
        "",
        "## Summary by Scenario & Strategy",
        "",
    ]
    for sc, blk in rep["summary"].items():
        lines.extend([
            f"### {sc}",
            "",
            "| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn Mean | Wasted Cap | Travel (m) | Wall ms (Med) | Ext |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for st in STRATEGIES:
            m = blk["strategies"].get(st)
            if not m:
                continue
            lines.append(
                f"| `{st}` | {m['n']} | {m['affected_mean']} (±{m['affected_std']}) | "
                f"{m['affected_median']} ({m['affected_iqr']}) | {m['burned_mean']} | "
                f"{m['suppressed_mean']} | {m['residual_burning_mean']} | {m['wasted_cap_mean']} | "
                f"{m['travel_m_mean']} | {m['wall_ms_median']} | {m['extinguished_count']}/{m['n']} |"
            )
        if blk["paired_comparisons"]:
            lines.append("")
            for k, pc in blk["paired_comparisons"].items():
                lines.append(
                    f"- Paired `{k}` (`n={pc['n_paired']}`): wins={pc['wins_lower_affected']}, "
                    f"ties={pc['ties_affected']}, losses={pc['losses_higher_affected']}, "
                    f"mean Δaffected={pc['mean_delta_affected_cells']}"
                )
        lines.append("")

    lines.extend([
        "## CPU (`cProfile`) & Memory (`tracemalloc`) Profiling",
        "",
        "| Workload | Wall ms | Current KiB | Peak KiB | Top Cumulative Function |",
        "|---|---:|---:|---:|---|",
    ])
    for p in rep["profiling"]:
        top_fn = p["top_cumulative"][0]["func"] if p["top_cumulative"] else "—"
        lines.append(
            f"| `{p['label']}` | {p['wall_time_ms']} | {p['tracemalloc_current_kib']} | "
            f"{p['tracemalloc_peak_kib']} | `{top_fn}` |"
        )
    lines.extend([
        "",
        "## Remaining Scientific Limitations",
        "1. Uncalibrated physical fire behavior, suppression effort thresholds, and logistics delays; results do not certify field operations.",
        "2. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` uses isotropic `StochasticNeighborBaselineSpread` (`step_indexed_crn=True`), which is NOT evidence of directional wind adaptation.",
        "3. `HIGH_WIND_SPREAD` finite `WeatherSeries` is capped at 72 steps (`12 h`).",
        "4. `protected_region_vuln_exposure` is reported as `UNAVAILABLE` unless an explicit asset catalogue is loaded.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-20seed", action="store_true", help="Run only 5-seed blocks + profiling")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()

    all_rows: list[dict[str, Any]] = []
    for sc in ("WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"):
        all_rows.extend(_run_curated_block(cat, sc, SEEDS_5))
    all_rows.extend(_run_physics_wind_reversal_block(cat, SEEDS_5))
    all_rows.extend(_run_multi_front_block(SEEDS_5))
    all_rows.extend(_run_heterogeneous_block(SEEDS_5))
    all_rows.extend(_run_cooperative_block(SEEDS_5))
    all_rows.extend(_run_synthetic_logistics_block(SEEDS_5))
    if not args.skip_20seed:
        all_rows.extend(_run_stochastic_crn_20_seeds(cat, SEEDS_20))

    summary = _summarize_rows(all_rows)
    profiling = _run_profiling_suite(cat)

    rep = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "rows_count": len(all_rows),
        "summary": summary,
        "profiling": profiling,
        "per_seed_rows": all_rows,
    }

    json_path = RESULTS_DIR / "phase7_benchmark_results.json"
    csv_path = RESULTS_DIR / "per_seed_results.csv"
    md_path = RESULTS_DIR / "phase7_benchmark_report.md"

    json_path.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    md_path.write_text(_render_markdown(rep), encoding="utf-8")

    print(f"Wrote {len(all_rows)} rows -> {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

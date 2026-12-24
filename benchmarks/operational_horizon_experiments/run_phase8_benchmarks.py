"""Paired multi-seed operational horizon benchmark & profiling suite for FIRELINE Phase 8.

Compares 5 strategies from identical initial POST_STEP checkpoints (digest-verified):
  1. A_NoIntervention        (HoldIdleDispatchPolicy)
  2. B_NearestFeasible_Static (NearestFeasibleDispatchPolicy)
  3. C_Fixed_RH              (Fixed-stride Tactical Rolling Horizon, wind_shift=False)
  4. D_WindTriggered_RH      (Phase 7.3 Strategic + Wind-Triggered Rolling Horizon)
  5. E_Adaptive_MultiAgent   (Phase 7/8 Adaptive Multi-Agent Extinction Optimiser)

Evaluates:
  - 9 Phase 7/8 scenario blocks (5 paired seeds each):
      WOODLAND_BASELINE, HIGH_WIND_SPREAD, TERRAIN_BOUNDARIES,
      RESOURCE_CONTAINMENT, PHYSICS_180DEG_WIND_REVERSAL,
      MULTI_FRONT_CONCURRENT, HETEROGENEOUS_CAPABILITIES,
      CONSTRAINED_COOPERATIVE_FLEET, SYNTHETIC_LOGISTICS_DEPOT_REFILL
  - 20-seed stochastic CRN sweep (`HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS`,
    `step_indexed_crn=True`; isotropic baseline, NOT wind-adaptation evidence)
  - Extended operational horizons (`H=72` vs `H=120` weather-exhaustion pause vs
    `H=120`/`H=144` explicit forecast & explicit synthetic future continuation)
  - Stdlib `cProfile` + `pstats` + `tracemalloc` CPU & memory profiling at `H=144`

Outputs JSON, CSV, and Markdown under
`benchmarks/operational_horizon_experiments/results/`.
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
    CompletionReason,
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
    SimulationConfig,
    StagingStatus,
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
from fireline.contracts.weather import (  # noqa: E402
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (  # noqa: E402
    ForecastWeatherRecord,
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherTimeline,
)
from fireline.data.weather_continuity import weather_timeline_from_dataset  # noqa: E402
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    ExtinctionCoordinatorConfig,
    IncidentTerminalStatus,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    classify_incident_terminal_status,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest  # noqa: E402
from fireline.simulation.horizon import (  # noqa: E402
    OperationalHorizonConfig,
    OperationalHorizonResult,
    run_operational_horizon,
)

STRATEGIES: tuple[str, ...] = (
    "A_NoIntervention",
    "B_NearestFeasible_Static",
    "C_Fixed_RH",
    "D_WindTriggered_RH",
    "E_Adaptive_MultiAgent",
)

SEEDS_5: tuple[int, ...] = (20261219, 101, 102, 103, 104)
SEEDS_20: tuple[int, ...] = tuple(range(1001, 1021))


def _prov(name: str = "phase8_bench") -> LayerProvenance:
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
        capability_provenance="SYNTHETIC_PHASE8_BENCHMARK",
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
            "provenance": "SYNTHETIC_PHASE8_BENCHMARK",
        }
        for s in range(horizon_steps)
    ]
    return FirelineDataset(
        dataset_name="phase8_bench_synth",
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


def _extend_forecast_timeline(
    base_ds: FirelineDataset,
    *,
    from_step: int,
    to_step_exclusive: int,
    issue_step: int = 0,
    policy: WeatherContinuationPolicy = WeatherContinuationPolicy.CONTINUE_FORECAST,
    include_causal_in_observed_window: bool = True,
) -> WeatherTimeline:
    base_tl = weather_timeline_from_dataset(base_ds, policy=policy)
    last_obs = base_tl.observed[-1].weather_step if base_tl.observed else None
    spd = float(last_obs.wind_speed_m_s) if last_obs is not None else 6.0
    wdir = float(last_obs.wind_direction_from_deg) if last_obs is not None else 245.0
    fc_list: list[ForecastWeatherRecord] = []
    if include_causal_in_observed_window:
        for obs in base_tl.observed:
            ws = obs.weather_step
            if int(ws.step) < to_step_exclusive:
                fc_list.append(
                    ForecastWeatherRecord(
                        weather_step=replace(ws, provenance="SYNTHETIC_BENCHMARK_CAUSAL_FORECAST"),
                        forecast_id=f"bench_causal_obs_{ws.step}",
                        issue_step=issue_step,
                        valid_step=int(ws.step),
                        source="synthetic_benchmark_causal_forecast",
                        uncertainty_note="SYNTHETIC_BENCHMARK_CAUSAL_LOOKAHEAD_FORECAST",
                    )
                )
    for s in range(from_step, to_step_exclusive):
        fc_list.append(
            ForecastWeatherRecord(
                weather_step=WeatherStep(
                    step=s,
                    elapsed_minutes=s * 10,
                    temperature_c=27.0,
                    relative_humidity_pct=34.0,
                    wind_speed_m_s=spd,
                    wind_direction_from_deg=wdir,
                    wind_direction_to_deg=wind_from_deg_to_to_deg(wdir % 360.0),
                    wind_grid_vector=wind_from_deg_to_grid_vector(wdir % 360.0),
                    precipitation_mm_per_10min=0.0,
                    provenance="SYNTHETIC_BENCHMARK_FORECAST_FEED",
                ),
                forecast_id=f"bench_fc_{s}",
                issue_step=issue_step,
                valid_step=s,
                source="synthetic_benchmark_forecast",
                uncertainty_note="SYNTHETIC_BENCHMARK_FORECAST_CONTINUATION",
            )
        )
    return base_tl.with_forecasts(tuple(fc_list))


def _compute_metrics(
    strategy: str,
    scenario_id: str,
    horizon_mode: str,
    requested_horizon: int,
    seed: int,
    cp_digest: str,
    initial_step: int,
    out: OperationalHorizonResult,
    grid: Any,
    init_aff: int,
    *,
    weather_source: str,
    wall_ms: float,
) -> dict[str, Any]:
    cp_fin = out.checkpoint
    cs = cp_fin.current_state.cell_state
    area_ha = float(grid.cell_area_ha)
    burning = int((cs == int(CellState.BURNING)).sum())
    burned = int((cs == int(CellState.BURNED)).sum())
    suppressed = int((cs == int(CellState.SUPPRESSED)).sum())
    affected = burning + burned + suppressed

    ctrl = cp_fin.controller_snapshot
    agent_states = ctrl.states if ctrl is not None else {}
    eff = 0.0
    wasted = 0.0
    travel = 0.0
    water_used = 0.0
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
            if getattr(rec, "water_consumed_litres", None) is not None:
                water_used += float(rec.water_consumed_litres)
            if int(cs[r, c]) == int(CellState.SUPPRESSED):
                eff += cap
            elif int(cs[r, c]) == int(CellState.BURNED):
                wasted += cap
    tot_cap = eff + wasted
    eff_pct = (100.0 * eff / tot_cap) if tot_cap > 0.0 else None

    rh = out.rolling_horizon_result
    replan_cnt = int(rh.optimization_steps_executed) if rh is not None else 0
    ws_replans = int(rh.wind_shift_replans_count) if rh is not None else 0
    rollouts = int(rh.total_rollout_calls_executed) if rh is not None else 0
    shortfall = (
        float(rh.latest_resource_demand.shortfall.shortfall_capacity_units)
        if (rh is not None and rh.latest_resource_demand is not None)
        else None
    )

    ext = out.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
    contained = out.terminal_status in (
        IncidentTerminalStatus.CONTAINED,
        IncidentTerminalStatus.EXTINGUISHED,
    )
    elapsed_min = float(cp_fin.current_state.elapsed_minutes)
    cov = out.weather_coverage_summary
    cov_steps = int(cov.available_steps_in_window) if cov is not None else int(out.final_step - initial_step)

    return {
        "scenario_id": scenario_id,
        "horizon_mode": horizon_mode,
        "requested_horizon_steps": int(requested_horizon),
        "seed": int(seed),
        "initial_cp_digest": cp_digest,
        "strategy": strategy,
        "initial_step": int(initial_step),
        "final_step": int(out.final_step),
        "weather_source": weather_source,
        "weather_coverage_steps": cov_steps,
        "completion_reason": out.completion_reason.value,
        "terminal_status": out.terminal_status.value,
        "extinction_verified": bool(out.extinction_verified),
        "extinguished": bool(ext),
        "contained_or_extinguished": bool(contained),
        "extinction_time_min": round(elapsed_min, 1) if ext else None,
        "containment_time_min": round(elapsed_min, 1) if contained else None,
        "burning_cells": burning,
        "burned_cells": burned,
        "burned_area_ha": round(burned * area_ha, 2),
        "suppressed_cells": suppressed,
        "affected_cells": affected,
        "affected_area_ha": round(affected * area_ha, 2),
        "new_ignited_after_cp": max(0, affected - init_aff),
        "effective_capacity": round(eff, 2),
        "wasted_capacity": round(wasted, 2),
        "capacity_shortfall_units": round(shortfall, 2) if shortfall is not None else None,
        "efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "travel_distance_m": round(travel, 1),
        "calibrated_water_consumed_litres": round(water_used, 1),
        "units_used": active_u,
        "units_total": len(agent_states),
        "protected_region_vuln_exposure": "UNAVAILABLE",
        "replan_count": replan_cnt,
        "wind_shift_replans": ws_replans,
        "rollout_calls": rollouts,
        "wall_time_ms": round(wall_ms, 1),
    }


def _run_arm(
    strategy: str,
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    horizon_mode: str,
    target_horizon: int,
    seed: int,
    cp_digest: str,
    init_aff: int,
    *,
    weather_timeline: WeatherTimeline | None,
    weather_source: str,
    horizon_config: OperationalHorizonConfig | None = None,
    stride: int = 6,
    lookahead: int = 6,
    max_cands: int = 6,
    strat_h: int = 18,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if strategy == "A_NoIntervention":
        out = run_operational_horizon(
            ds,
            checkpoint=cp_k,
            target_horizon_steps=target_horizon,
            horizon_config=horizon_config,
            weather_timeline=weather_timeline,
            dispatch_policy=HoldIdleDispatchPolicy(),
        )
    elif strategy == "B_NearestFeasible_Static":
        out = run_operational_horizon(
            ds,
            checkpoint=cp_k,
            target_horizon_steps=target_horizon,
            horizon_config=horizon_config,
            weather_timeline=weather_timeline,
            dispatch_policy=NearestFeasibleDispatchPolicy(),
        )
    elif strategy == "C_Fixed_RH":
        out = run_operational_horizon(
            ds,
            checkpoint=cp_k,
            target_horizon_steps=target_horizon,
            horizon_config=horizon_config,
            weather_timeline=weather_timeline,
            rolling_config=RollingHorizonConfig(
                lookahead_steps=lookahead,
                replan_interval_steps=stride,
                candidate_gen_config=CandidateGenConfig(max_candidates=max_cands),
                error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
                follow_on_stride_policy_mode="risk_aware",
                replan_on_wind_shift=False,
                strategic_layer_enabled=False,
            ),
        )
    elif strategy == "D_WindTriggered_RH":
        out = run_operational_horizon(
            ds,
            checkpoint=cp_k,
            target_horizon_steps=target_horizon,
            horizon_config=horizon_config,
            weather_timeline=weather_timeline,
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
    elif strategy == "E_Adaptive_MultiAgent":
        out = run_operational_horizon(
            ds,
            checkpoint=cp_k,
            target_horizon_steps=target_horizon,
            horizon_config=horizon_config,
            weather_timeline=weather_timeline,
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
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return _compute_metrics(
        strategy,
        scenario_id,
        horizon_mode,
        target_horizon,
        seed,
        cp_digest,
        int(cp_k.next_step_index),
        out,
        ds.grid,
        init_aff,
        weather_source=weather_source,
        wall_ms=wall_ms,
    )


def _eval_5_arms(
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    horizon_mode: str,
    target_horizon: int,
    seed: int,
    *,
    weather_timeline: WeatherTimeline | None,
    weather_source: str,
    horizon_config: OperationalHorizonConfig | None = None,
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
        _run_arm(
            st,
            cp_k,
            ds,
            scenario_id,
            horizon_mode,
            target_horizon,
            seed,
            cp_digest,
            init_aff,
            weather_timeline=weather_timeline,
            weather_source=weather_source,
            horizon_config=horizon_config,
            stride=stride,
            lookahead=lookahead,
            max_cands=max_cands,
            strat_h=strat_h,
        )
        for st in STRATEGIES
    ]


def _run_curated_block(
    cat: AuthoritativeCatalogue,
    scenario_id: str,
    seeds: tuple[int, ...],
    *,
    horizon_mode: str = "H72_BASELINE",
    target_horizon: int | None = None,
    weather_timeline: WeatherTimeline | None = None,
    horizon_config: OperationalHorizonConfig | None = None,
    weather_source: str = "OBSERVED_DEV_0_71",
    log_per_seed: bool = False,
) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    eff_h = int(spec.horizon_steps if target_horizon is None else target_horizon)
    rows: list[dict[str, Any]] = []
    for idx, sd in enumerate(seeds, start=1):
        t_sd = time.perf_counter()
        cfg = replace(
            spec.make_sim_config(seed=sd, horizon_steps=eff_h),
            max_operational_horizon_steps=max(288, eff_h),
        )
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while not cp.completed and cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(
                cp,
                ds,
                override_dispatch_policy=HoldIdleDispatchPolicy(),
                weather_timeline=weather_timeline,
            )
        rows.extend(
            _eval_5_arms(
                cp,
                ds,
                scenario_id,
                horizon_mode,
                eff_h,
                sd,
                weather_timeline=weather_timeline,
                weather_source=weather_source,
                horizon_config=horizon_config,
            )
        )
        if log_per_seed:
            print(
                f"  -> {horizon_mode} {scenario_id} seed {idx}/{len(seeds)} ({sd}) "
                f"done in {time.perf_counter() - t_sd:.1f}s",
                flush=True,
            )
    return rows


def _causal_observed_timeline(ds: FirelineDataset) -> WeatherTimeline:
    n_steps = int(ds.grid.horizon_steps)
    return _extend_forecast_timeline(
        ds,
        from_step=n_steps,
        to_step_exclusive=n_steps,
        issue_step=0,
        policy=WeatherContinuationPolicy.CONTINUE_OBSERVED,
        include_causal_in_observed_window=True,
    )


def _run_physics_wind_reversal_block(cat: AuthoritativeCatalogue, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    ds = cat.get_dataset("synthetic_dev_v0_1")
    df = ds.weather.records.copy()  # type: ignore[union-attr]
    df["wind_speed_m_s"] = 9.0
    df["wind_direction_from_deg"] = np.where(df["step"] < 12, 90.0, 270.0)
    ds_w = replace(ds, weather=WeatherSeries(df, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance))  # type: ignore[union-attr]
    tl = _causal_observed_timeline(ds_w)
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
            cp = advance_checkpoint_one_step(cp, ds_w, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp,
                ds_w,
                "PHYSICS_180DEG_WIND_REVERSAL",
                "H32_DIRECTIONAL_SHIFT",
                32,
                sd,
                weather_timeline=tl,
                weather_source="SYNTHETIC_SHIFT_90_TO_270",
                stride=10,
                strat_h=16,
            )
        )
    return rows


def _run_multi_front_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    units = tuple(_pkg(f"U{i}", 12, 6 + i * 3) for i in range(4))
    ds = _synth_dataset(26, 26, wind_speed_m_s=7.0, fuel_kg_m2=2.4, moisture_pct=9.0, units=units, horizon_steps=20)
    tl = _causal_observed_timeline(ds)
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
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp, ds, "MULTI_FRONT_CONCURRENT", "H20_SYNTH", 20, sd,
                weather_timeline=tl, weather_source="SYNTHETIC_OBSERVED", stride=4, lookahead=5, max_cands=5, strat_h=12,
            )
        )
    return rows


def _run_heterogeneous_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    units = (
        _pkg("GC_LOW", 10, 6, category=ResourceCategory.GROUND_CREW, max_intensity=4000.0, include_apparatus=False, headcount=6, cap=90.0, rate=2.0),
        _pkg("ENG_1", 10, 15, category=ResourceCategory.FIRE_ENGINE, max_intensity=40000.0, headcount=4, cap=90.0, rate=2.2),
        _pkg("ENG_2", 14, 15, category=ResourceCategory.FIRE_ENGINE, max_intensity=40000.0, headcount=4, cap=90.0, rate=2.2),
        _pkg("TENDER_1", 8, 14, category=ResourceCategory.WATER_TENDER, supported_tasks=("ISOLATED_SPOT_FIRE_SUPPRESSION",), max_intensity=40000.0, headcount=2, cap=90.0, rate=2.0),
    )
    ds = _synth_dataset(22, 22, wind_speed_m_s=8.0, fuel_kg_m2=2.5, moisture_pct=8.0, units=units, horizon_steps=18)
    tl = _causal_observed_timeline(ds)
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
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp, ds, "HETEROGENEOUS_CAPABILITIES", "H18_SYNTH", 18, sd,
                weather_timeline=tl, weather_source="SYNTHETIC_OBSERVED", stride=4, lookahead=4, max_cands=4, strat_h=10,
            )
        )
    return rows


def _run_cooperative_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    units = (
        _pkg("COOP_1", 10, 7, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_2", 10, 13, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_3", 6, 10, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
        _pkg("COOP_4", 14, 10, speed=4.5, cap=10.5, rate=2.0, water_cap=None, water_rem=None, lpu=None, include_apparatus=False),
    )
    ds = _synth_dataset(20, 20, wind_speed_m_s=4.0, fuel_kg_m2=1.8, moisture_pct=11.0, units=units, horizon_steps=16)
    tl = _causal_observed_timeline(ds)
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
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp, ds, "CONSTRAINED_COOPERATIVE_FLEET", "H16_SYNTH", 16, sd,
                weather_timeline=tl, weather_source="SYNTHETIC_OBSERVED", stride=3, lookahead=4, max_cands=4, strat_h=10,
            )
        )
    return rows


def _run_synthetic_logistics_block(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    dep_u = _pkg("DEP_ENG", 2, 2, speed=4.5, cap=90.0, rate=2.5)
    depot = ResourceDepot(
        depot_id="DEP_N",
        name="North Depot",
        row=2,
        col=2,
        inventory=ResourceCatalogue("dcat", (dep_u,)),
        operational_status=StagingStatus.OPERATIONAL,
        category_mobilisation_delays_min={"FIRE_ENGINE": 10.0},
    )
    w_src = WaterSource(
        source_id="SRC_1",
        name="Basin",
        source_type="HYDRANT",
        available_water_litres=3600.0,
        operational_status=StagingStatus.OPERATIONAL,
    )
    wap = WaterAccessPoint("WAP_1", "SRC_1", row=3, col=16, extraction_rate_litres_per_min=200.0)
    net = LogisticsNetworkConfig(depots=(depot,), water_sources=(w_src,), water_access_points=(wap,))
    inc_u1 = _pkg("INC_DRY", 10, 14, water_cap=1000.0, water_rem=0.0, lpu=20.0, refill_ok=True)
    inc_u2 = _pkg("INC_READY", 10, 7, water_cap=1000.0, water_rem=1000.0, lpu=20.0, refill_ok=True)
    lc = np.full((20, 20), 10, dtype=np.int32)
    lc[2, 16] = WATER_LANDCOVER_CODE
    ds = _synth_dataset(20, 20, landcover=lc, wind_speed_m_s=5.0, fuel_kg_m2=2.0, units=(inc_u1, inc_u2), logistics=net, horizon_steps=20)
    tl = _causal_observed_timeline(ds)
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
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp, ds, "SYNTHETIC_LOGISTICS_DEPOT_REFILL", "H20_SYNTH", 20, sd,
                weather_timeline=tl, weather_source="SYNTHETIC_OBSERVED", stride=4, lookahead=4, max_cands=4, strat_h=10,
            )
        )
    return rows


def _run_stochastic_crn_20_seeds(cat: AuthoritativeCatalogue, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    tl = _causal_observed_timeline(ds)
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
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
        rows.extend(
            _eval_5_arms(
                cp, ds, "HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS", "H28_ISOTROPIC_CRN", 28, sd,
                weather_timeline=tl, weather_source="OBSERVED_DEV_0_27", stride=6, lookahead=4, max_cands=4, strat_h=12,
            )
        )
    return rows


def _run_extended_horizon_suite(
    cat: AuthoritativeCatalogue,
    seeds: tuple[int, ...],
    *,
    stage_runner: Any | None = None,
) -> list[dict[str, Any]]:
    dev_ds = cat.get_dataset("synthetic_dev_v0_1")
    # Pause at step 72: causal forecasts cover 0..71 only, exhausting cleanly at step 72.
    tl_pause = _extend_forecast_timeline(
        dev_ds,
        from_step=72,
        to_step_exclusive=72,
        issue_step=0,
        policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
        include_causal_in_observed_window=True,
    )
    tl_fc_144 = _extend_forecast_timeline(dev_ds, from_step=72, to_step_exclusive=144, issue_step=0)
    syn_cfg = SyntheticWeatherConfig(
        seed=20261224,
        start_step=72,
        initial_wind_speed_m_s=7.0,
        initial_wind_direction_from_deg=245.0,
        shift_schedule=((96, 9.5, 310.0),),
    )
    tl_syn_144 = replace(
        _extend_forecast_timeline(
            dev_ds,
            from_step=72,
            to_step_exclusive=72,
            issue_step=0,
            policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            include_causal_in_observed_window=True,
        ),
        synthetic_config=syn_cfg,
    )

    rows: list[dict[str, Any]] = []
    ext_seeds: tuple[int, ...] = seeds[:2] if len(seeds) >= 2 else seeds
    for sc in ("WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "RESOURCE_CONTAINMENT"):
        def _pause_fn(sc_name: str = sc) -> list[dict[str, Any]]:
            return _run_curated_block(
                cat,
                sc_name,
                seeds,
                horizon_mode="H120_PAUSE_WEATHER_EXHAUSTED",
                target_horizon=120,
                weather_timeline=tl_pause,
                horizon_config=OperationalHorizonConfig(
                    initial_horizon_steps=120,
                    max_operational_horizon_steps=288,
                    continuation_policy=WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE,
                ),
                weather_source="OBSERVED_0_71_EXHAUSTED_AT_72",
                log_per_seed=True,
            )

        def _fc_fn(sc_name: str = sc) -> list[dict[str, Any]]:
            return _run_curated_block(
                cat,
                sc_name,
                ext_seeds,
                horizon_mode="H120_CONTINUE_FORECAST",
                target_horizon=120,
                weather_timeline=tl_fc_144,
                horizon_config=OperationalHorizonConfig(
                    initial_horizon_steps=120,
                    max_operational_horizon_steps=288,
                    continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
                ),
                weather_source="OBSERVED_0_71_PLUS_SYNTH_FORECAST_72_119",
                log_per_seed=True,
            )

        def _syn_fn(sc_name: str = sc) -> list[dict[str, Any]]:
            return _run_curated_block(
                cat,
                sc_name,
                ext_seeds,
                horizon_mode="H144_CONTINUE_SYNTHETIC",
                target_horizon=144,
                weather_timeline=tl_syn_144,
                horizon_config=OperationalHorizonConfig(
                    initial_horizon_steps=144,
                    max_operational_horizon_steps=288,
                    continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
                    synthetic_config=syn_cfg,
                ),
                weather_source="OBSERVED_0_71_PLUS_SEEDED_SYNTHETIC_72_143",
                log_per_seed=True,
            )

        for sub_key, fn in (
            (f"EXT_{sc}_H120_PAUSE", _pause_fn),
            (f"EXT_{sc}_H120_FORECAST", _fc_fn),
            (f"EXT_{sc}_H144_SYNTHETIC", _syn_fn),
        ):
            if stage_runner is not None:
                rows.extend(stage_runner(sub_key, fn))
            else:
                rows.extend(fn())
    return rows


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_key.setdefault((r["scenario_id"], r["horizon_mode"], r["strategy"]), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    keys = sorted({(r["scenario_id"], r["horizon_mode"]) for r in rows})
    for sc, hm in keys:
        blk_key = f"{sc}__{hm}"
        summary[blk_key] = {
            "scenario_id": sc,
            "horizon_mode": hm,
            "strategies": {},
            "paired_comparisons": {},
        }
        for st in STRATEGIES:
            sub = by_key.get((sc, hm, st), [])
            if not sub:
                continue
            aff = np.array([float(x["affected_cells"]) for x in sub], dtype=float)
            brn = np.array([float(x["burned_cells"]) for x in sub], dtype=float)
            sup = np.array([float(x["suppressed_cells"]) for x in sub], dtype=float)
            rem = np.array([float(x["burning_cells"]) for x in sub], dtype=float)
            trv = np.array([float(x["travel_distance_m"]) for x in sub], dtype=float)
            wat = np.array([float(x["calibrated_water_consumed_litres"]) for x in sub], dtype=float)
            wms = np.array([float(x["wall_time_ms"]) for x in sub], dtype=float)
            n = len(sub)
            ext_cnt = sum(1 for x in sub if x["extinguished"])
            cnt_cnt = sum(1 for x in sub if x["contained_or_extinguished"])
            wx_cnt = sum(1 for x in sub if x["completion_reason"] == "WEATHER_INPUT_EXHAUSTED")
            rl_cnt = sum(1 for x in sub if x["terminal_status"] == "RESOURCE_LIMITED")
            summary[blk_key]["strategies"][st] = {
                "n": n,
                "affected_mean": round(float(np.mean(aff)), 2),
                "affected_std": round(float(np.std(aff)), 2),
                "affected_median": round(float(np.median(aff)), 2),
                "affected_iqr": round(float(np.percentile(aff, 75) - np.percentile(aff, 25)), 2),
                "burned_mean": round(float(np.mean(brn)), 2),
                "suppressed_mean": round(float(np.mean(sup)), 2),
                "residual_burning_mean": round(float(np.mean(rem)), 2),
                "travel_m_mean": round(float(np.mean(trv)), 1),
                "water_litres_mean": round(float(np.mean(wat)), 1),
                "wall_ms_median": round(float(np.median(wms)), 1),
                "extinction_success_rate": round(ext_cnt / n, 3),
                "containment_rate": round(cnt_cnt / n, 3),
                "weather_exhaustion_rate": round(wx_cnt / n, 3),
                "resource_limited_rate": round(rl_cnt / n, 3),
            }

        e_by_seed = {x["seed"]: x for x in by_key.get((sc, hm, "E_Adaptive_MultiAgent"), [])}
        for cmp_st in ("D_WindTriggered_RH", "C_Fixed_RH", "B_NearestFeasible_Static", "A_NoIntervention"):
            c_by_seed = {x["seed"]: x for x in by_key.get((sc, hm, cmp_st), [])}
            common = sorted(set(e_by_seed) & set(c_by_seed))
            if not common:
                continue
            deltas = np.array(
                [float(e_by_seed[s]["affected_cells"] - c_by_seed[s]["affected_cells"]) for s in common],
                dtype=float,
            )
            wins = int(np.sum(deltas < 0.0))
            ties = int(np.sum(deltas == 0.0))
            losses = len(common) - wins - ties
            summary[blk_key]["paired_comparisons"][f"E_vs_{cmp_st}"] = {
                "n_paired": len(common),
                "wins_lower_affected": wins,
                "ties_affected": ties,
                "losses_higher_affected": losses,
                "delta_affected_mean": round(float(np.mean(deltas)), 2),
                "delta_affected_median": round(float(np.median(deltas)), 2),
                "delta_affected_std": round(float(np.std(deltas)), 2),
            }
    return summary


def _profile_workload(label: str, fn: Any) -> dict[str, Any]:
    print(f"[phase8_bench]   Profiling {label} (cProfile -> tracemalloc)", flush=True)
    # Pass 1: clean CPU profiling without tracemalloc allocator hook distortion
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    fn()
    pr.disable()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Pass 2: clean memory profiling without cProfile call-stack distortion
    tracemalloc.start(1)
    fn()
    cur_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ps = pstats.Stats(pr, stream=io.StringIO())
    top_funcs = []
    stage_totals_ms: dict[str, float] = {
        "weather_continuity": 0.0,
        "checkpoint_horizon": 0.0,
        "replanning_coordination": 0.0,
        "demand_estimation": 0.0,
        "logistics_scheduling": 0.0,
        "spotting": 0.0,
        "step_advancement": 0.0,
    }
    for func, stat in ps.stats.items():
        filename, lineno, funcname = func
        cc, nc, tt, ct, _ = stat
        fname = Path(filename).name
        if fname in ("weather_continuity.py",):
            stage_totals_ms["weather_continuity"] += tt * 1000.0
        elif fname in ("horizon.py", "checkpoint.py"):
            stage_totals_ms["checkpoint_horizon"] += tt * 1000.0
        elif fname in ("extinction_coordinator.py", "rolling_horizon.py", "operational_tasks.py", "resource_assignment.py"):
            stage_totals_ms["replanning_coordination"] += tt * 1000.0
        elif fname in ("resource_demand.py",):
            stage_totals_ms["demand_estimation"] += tt * 1000.0
        elif fname in ("logistics_scheduler.py", "logistics.py"):
            stage_totals_ms["logistics_scheduling"] += tt * 1000.0
        elif fname in ("spotting.py",):
            stage_totals_ms["spotting"] += tt * 1000.0
        elif fname in ("engine.py", "spread_physics.py"):
            stage_totals_ms["step_advancement"] += tt * 1000.0
        top_funcs.append(
            {
                "func": f"{fname}:{lineno}:{funcname}",
                "ncalls": int(nc),
                "tottime_ms": round(tt * 1000.0, 2),
                "cumtime_ms": round(ct * 1000.0, 2),
            }
        )
    top_funcs.sort(key=lambda x: -x["cumtime_ms"])
    return {
        "label": label,
        "wall_time_ms": round(wall_ms, 1),
        "tracemalloc_current_kib": round(cur_b / 1024.0, 1),
        "tracemalloc_peak_kib": round(peak_b / 1024.0, 1),
        "stage_tottime_ms": {k: round(v, 2) for k, v in stage_totals_ms.items()},
        "top_cumulative": top_funcs[:10],
    }


def _run_profiling_suite(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds = cat.get_dataset(spec.dataset_id)
    tl_144 = _extend_forecast_timeline(ds, from_step=72, to_step_exclusive=144, issue_step=0)
    cfg144 = replace(
        spec.make_sim_config(seed=20261219, horizon_steps=144),
        max_operational_horizon_steps=288,
    )
    cp12 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg144,
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    while cp12.next_step_index < spec.checkpoint_step:
        cp12 = advance_checkpoint_one_step(cp12, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl_144)

    profiles: list[dict[str, Any]] = []
    profiles.append(
        _profile_workload(
            "RESOURCE_CONTAINMENT_H144_WindTriggered_RH",
            lambda: run_operational_horizon(
                ds,
                checkpoint=cp12,
                target_horizon_steps=144,
                weather_timeline=tl_144,
                rolling_config=RollingHorizonConfig(
                    lookahead_steps=6,
                    replan_interval_steps=6,
                    strategic_layer_enabled=True,
                    separate_baseline_anchors=True,
                    candidate_gen_config=CandidateGenConfig(max_candidates=6),
                    error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
                ),
            ),
        )
    )
    profiles.append(
        _profile_workload(
            "RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_cold",
            lambda: run_operational_horizon(
                ds,
                checkpoint=cp12,
                target_horizon_steps=144,
                weather_timeline=tl_144,
                rolling_config=RollingHorizonConfig(
                    adaptive_multi_agent_mode=True,
                    replan_interval_steps=6,
                    strategic_layer_enabled=True,
                    schedule_logistics=True,
                ),
            ),
        )
    )
    profiles.append(
        _profile_workload(
            "RESOURCE_CONTAINMENT_H144_AdaptiveMultiAgent_warm",
            lambda: run_operational_horizon(
                ds,
                checkpoint=cp12,
                target_horizon_steps=144,
                weather_timeline=tl_144,
                rolling_config=RollingHorizonConfig(
                    adaptive_multi_agent_mode=True,
                    replan_interval_steps=6,
                    strategic_layer_enabled=True,
                    schedule_logistics=True,
                ),
            ),
        )
    )
    return profiles


def _render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# FIRELINE Phase 8 Operational Horizon, Weather Continuity & Verified Extinction — Benchmark Report",
        "",
        f"- Generated UTC: `{rep['generated_utc']}` | Python `{rep['python_version']}`",
        "- **Scientific Honesty Notice:** Extended-horizon (`H=120`, `H=144`) forecast and synthetic continuation runs test algorithmic horizon continuity, weather-exhaustion pause/resume, and terminal state classification using uncalibrated software simulation models and synthetic future weather inputs; they do NOT constitute validated real-world Ooty wildfire forecasts.",
        "",
        "## Summary by Scenario, Horizon Mode & Strategy",
        "",
    ]
    for blk_key, blk in rep["summary"].items():
        lines.extend([
            f"### {blk_key}",
            "",
            "| Strategy | n | Aff Mean (±Std) | Aff Med (IQR) | Burned Mean | Supp Mean | Rem Burn | Travel (m) | Water (L) | Ext Rate | Cont Rate | WxExh Rate | ResLim Rate | Wall ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for st in STRATEGIES:
            m = blk["strategies"].get(st)
            if not m:
                continue
            lines.append(
                f"| `{st}` | {m['n']} | {m['affected_mean']} (±{m['affected_std']}) | "
                f"{m['affected_median']} ({m['affected_iqr']}) | {m['burned_mean']} | "
                f"{m['suppressed_mean']} | {m['residual_burning_mean']} | {m['travel_m_mean']} | "
                f"{m['water_litres_mean']} | {m['extinction_success_rate']} | {m['containment_rate']} | "
                f"{m['weather_exhaustion_rate']} | {m['resource_limited_rate']} | {m['wall_ms_median']} |"
            )
        if blk["paired_comparisons"]:
            lines.append("")
            for k, pc in blk["paired_comparisons"].items():
                lines.append(
                    f"- Paired `{k}` (`n={pc['n_paired']}`): wins={pc['wins_lower_affected']}, "
                    f"ties={pc['ties_affected']}, losses={pc['losses_higher_affected']}, "
                    f"Δaffected mean={pc['delta_affected_mean']}, med={pc['delta_affected_median']}, std={pc['delta_affected_std']}"
                )
        lines.append("")

    lines.extend([
        "## Extended-Horizon (`H=144`) CPU (`cProfile`) & Memory (`tracemalloc`) Profiling",
        "",
        "| Workload | Wall ms | Current KiB | Peak KiB | Weather ms | Ckpt/Horiz ms | Coord/RH ms | Demand ms | Logistics ms | Spotting ms | Step/Physics ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in rep["profiling"]:
        st = p["stage_tottime_ms"]
        lines.append(
            f"| `{p['label']}` | {p['wall_time_ms']} | {p['tracemalloc_current_kib']} | "
            f"{p['tracemalloc_peak_kib']} | {st['weather_continuity']} | {st['checkpoint_horizon']} | "
            f"{st['replanning_coordination']} | {st['demand_estimation']} | {st['logistics_scheduling']} | "
            f"{st['spotting']} | {st['step_advancement']} |"
        )
    lines.extend([
        "",
        "## Remaining Scientific Limitations",
        "1. `HIGH_WIND_SPREAD_STOCHASTIC_CRN_20SEEDS` uses isotropic `StochasticNeighborBaselineSpread` (`step_indexed_crn=True`), which is NOT evidence of directional wind adaptation.",
        "2. `synthetic_dev_v0_1` observed weather terminates at step 71 (72 steps); `H=120`/`H=144` runs use explicit synthetic/forecast test feeds and never represent real Ooty weather.",
        "3. `TERRAIN_BOUNDARIES` uses real Copernicus DEM / ESA WorldCover masks with an explicit estimated fuel/weather profile (`allow_on_real_dataset=False` strictly blocks auto-synthetic continuation on `real_ooty_public_v1`).",
        "4. `protected_region_vuln_exposure` is reported as `UNAVAILABLE` without an explicit asset catalogue.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-20seed", action="store_true", help="Skip 20-seed stochastic CRN block")
    parser.add_argument("--skip-extended", action="store_true", help="Skip H=120/144 extended-horizon comparison block")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    dev_ds = cat.get_dataset("synthetic_dev_v0_1")
    # Provide causal forecasts over 0..71 alongside observed 0..71 so causal_only lookahead works cleanly across H=72.
    dev_tl = _extend_forecast_timeline(
        dev_ds,
        from_step=72,
        to_step_exclusive=72,
        issue_step=0,
        policy=WeatherContinuationPolicy.CONTINUE_OBSERVED,
        include_causal_in_observed_window=True,
    )

    cache_path = RESULTS_DIR / ".stage_cache.json"
    stage_cache: dict[str, list[dict[str, Any]]] = {}
    if cache_path.exists():
        try:
            stage_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            stage_cache = {}

    def _run_stage(key: str, fn: Any) -> list[dict[str, Any]]:
        if key in stage_cache:
            print(f"[phase8_bench] Reusing cached stage: {key} ({len(stage_cache[key])} rows)", flush=True)
            return list(stage_cache[key])
        print(f"[phase8_bench] Running stage: {key}", flush=True)
        res_rows = list(fn())
        stage_cache[key] = res_rows
        cache_path.write_text(json.dumps(stage_cache, allow_nan=False), encoding="utf-8")
        return res_rows

    all_rows: list[dict[str, Any]] = []
    # 1-4: Curated blocks at baseline H=72
    for sc in ("WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "RESOURCE_CONTAINMENT"):
        all_rows.extend(
            _run_stage(
                f"CURATED_H72_{sc}",
                lambda sc_n=sc: _run_curated_block(cat, sc_n, SEEDS_5, horizon_mode="H72_BASELINE", weather_timeline=dev_tl),
            )
        )
    all_rows.extend(
        _run_stage(
            "CURATED_H72_TERRAIN_BOUNDARIES",
            lambda: _run_curated_block(
                cat,
                "TERRAIN_BOUNDARIES",
                SEEDS_5,
                horizon_mode="H72_ESTIMATED_REAL_MASKS",
                weather_timeline=None,
                weather_source="EXPLICIT_ESTIMATED_REAL_PROFILE",
            ),
        )
    )
    # 5-9: Specialized physics, multi-front, heterogeneous, cooperative, logistics blocks
    for label, fn in (
        ("PHYSICS_180DEG_WIND_REVERSAL", lambda: _run_physics_wind_reversal_block(cat, SEEDS_5)),
        ("MULTI_FRONT_CONCURRENT", lambda: _run_multi_front_block(SEEDS_5)),
        ("HETEROGENEOUS_CAPABILITIES", lambda: _run_heterogeneous_block(SEEDS_5)),
        ("CONSTRAINED_COOPERATIVE_FLEET", lambda: _run_cooperative_block(SEEDS_5)),
        ("SYNTHETIC_LOGISTICS_DEPOT_REFILL", lambda: _run_synthetic_logistics_block(SEEDS_5)),
    ):
        all_rows.extend(_run_stage(label, fn))

    if not args.skip_20seed:
        all_rows.extend(
            _run_stage("STOCHASTIC_CRN_20SEEDS", lambda: _run_stochastic_crn_20_seeds(cat, SEEDS_20))
        )
    if not args.skip_extended:
        print("[phase8_bench] Running extended-horizon H120/H144 suite", flush=True)
        all_rows.extend(
            _run_extended_horizon_suite(cat, SEEDS_5, stage_runner=_run_stage)
        )

    print("[phase8_bench] Running H=144 cProfile/tracemalloc profiling", flush=True)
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

    json_path = RESULTS_DIR / "phase8_benchmark_results.json"
    csv_path = RESULTS_DIR / "per_seed_results.csv"
    md_path = RESULTS_DIR / "phase8_benchmark_report.md"

    json_path.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    md_path.write_text(_render_markdown(rep), encoding="utf-8")
    if cache_path.exists():
        cache_path.unlink()

    print(f"Wrote {len(all_rows)} rows -> {json_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 10 Part D Benchmark, Fleet Optimization, Profiling & Statistical Validation Suite.

Evaluates all 13 Phase 10 scenario blocks (§15.1) across all 6 policy comparison
arms (§15.2) from identical digest-verified POST_STEP initial checkpoints with
paired Common Random Numbers (CRN) and strict dev vs held-out seed separation:
  - A_NoIntervention        (HoldIdleDispatchPolicy)
  - B_NearestFeasible_Static (NearestFeasibleDispatchPolicy)
  - C_Fixed_RH              (Fixed-stride Tactical Rolling Horizon)
  - D_WindTriggered_RH      (Phase 7.3 Strategic + Wind-Triggered RH)
  - E_Phase7_Adaptive       (Phase 7/8 Adaptive Multi-Agent Extinction)
  - F_Phase10_HCMAPC        (Phase 10 HC-MAPC Cooperative Predictive Control)

Also runs:
  - Fleet-size & minimal package experiments (§15.3) via evaluate_minimum_feasible_fleet
    and OnlineProgressiveMobiliser with NO artificial 4- or 8-unit ceiling.
  - Stdlib cProfile + pstats + tracemalloc profiling and fleet-size scaling (U=2..16).
  - Paired statistical inference (paired diffs, bootstrap & Student-t 95% CIs,
    Wilcoxon signed-rank p-values, paired Cohen's d_z, rank-biserial r, W/T/L)
    across blocks, DEV vs HELD_OUT strata, and pooled stochastic CRN strata.

Outputs under `benchmarks/phase10_dynamic_multiagent_extinction/`:
  - config.json
  - per_seed_results.csv
  - fleet_size_experiments.csv
  - paired_statistical_summary.json
  - performance_profile.json
  - metadata.json
And updates:
  - docs/PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import io
import json
import math
import platform
import pstats
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE10_DIR = Path(__file__).resolve().parent
DOCS_REPORT_PATH = REPO_ROOT / "docs" / "PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.operational_horizon_experiments.run_phase8_benchmarks import (  # noqa: E402
    _causal_observed_timeline,
    _extend_forecast_timeline,
    _pkg,
    _synth_dataset,
)
from fireline import (  # noqa: E402
    ApparatusSpec,
    CapabilityContract,
    CellState,
    CheckpointBoundary,
    CompletionReason,
    CrewSpec,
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
    UnitSpec,
    UnitStatus,
    WaterAccessPoint,
    WaterSource,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
)
from fireline.agents.dynamic_fleet import (  # noqa: E402
    DetectionConfig,
    DynamicFleetManager,
    ReserveRequestStatus,
    build_synthetic_reserve_catalogue,
    _make_synthetic_preset_package,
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
from fireline.optimization import (  # noqa: E402
    CandidateGenConfig,
    ExtinctionCoordinatorConfig,
    IncidentTerminalStatus,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
)
from fireline.optimization._identity import compute_full_checkpoint_state_digest  # noqa: E402
from fireline.optimization.hcmapc import (  # noqa: E402
    HcmapcConfig,
    HcmapcResult,
    VerifiedExtinctionStatus,
    run_hcmapc_horizon,
)
from fireline.optimization.resource_minimal_extinction import (  # noqa: E402
    FleetPackageSpec,
    OnlineProgressiveMobiliser,
    ProgressiveMobilisationConfig,
    evaluate_minimum_feasible_fleet,
)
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
    "E_Phase7_Adaptive",
    "F_Phase10_HCMAPC",
)

STRATEGY_LABELS: dict[str, str] = {
    "A_NoIntervention": "HoldIdleDispatchPolicy (No Intervention)",
    "B_NearestFeasible_Static": "NearestFeasibleDispatchPolicy (Static Baseline)",
    "C_Fixed_RH": "Fixed-Stride Tactical Rolling Horizon",
    "D_WindTriggered_RH": "Phase 7.3 Strategic + Wind-Triggered RH",
    "E_Phase7_Adaptive": "Phase 7/8 Adaptive Multi-Agent Extinction",
    "F_Phase10_HCMAPC": "Phase 10 HC-MAPC Cooperative Predictive Control",
}

COMPARISON_PAIRS: tuple[tuple[str, str], ...] = (
    ("F_Phase10_HCMAPC", "A_NoIntervention"),
    ("F_Phase10_HCMAPC", "B_NearestFeasible_Static"),
    ("F_Phase10_HCMAPC", "C_Fixed_RH"),
    ("F_Phase10_HCMAPC", "D_WindTriggered_RH"),
    ("F_Phase10_HCMAPC", "E_Phase7_Adaptive"),
    ("E_Phase7_Adaptive", "A_NoIntervention"),
    ("E_Phase7_Adaptive", "B_NearestFeasible_Static"),
    ("E_Phase7_Adaptive", "D_WindTriggered_RH"),
    ("D_WindTriggered_RH", "A_NoIntervention"),
    ("D_WindTriggered_RH", "C_Fixed_RH"),
)

# Clean Dev vs Held-Out seed partitions (loaded from config.json when present)
DEV_SEEDS_HEAVY: tuple[int, ...] = (20261219,)
HELD_OUT_SEEDS_HEAVY: tuple[int, ...] = (2001,)
DEV_SEEDS_EXTENDED: tuple[int, ...] = (20261219,)
DEV_SEEDS_MEDIUM: tuple[int, ...] = (20261219,)
HELD_OUT_SEEDS_MEDIUM: tuple[int, ...] = (2001,)
DEV_SEEDS_STOCH: tuple[int, ...] = (1001, 1002, 1003, 1004)
HELD_OUT_SEEDS_STOCH: tuple[int, ...] = tuple(range(2001, 2007))

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 2000


def _clean_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _count_reignitions(snapshots: Any) -> int:
    """Verify monotonic CellState transitions across retained snapshots (BURNED/SUPPRESSED -> BURNING)."""
    if not snapshots or len(snapshots) < 2:
        return 0
    reignitions = 0
    prev_cs = snapshots[0].cell_state
    for snap in snapshots[1:]:
        cur_cs = snap.cell_state
        reignitions += int(
            (
                ((prev_cs == int(CellState.BURNED)) | (prev_cs == int(CellState.SUPPRESSED)))
                & (cur_cs == int(CellState.BURNING))
            ).sum()
        )
        prev_cs = cur_cs
    return reignitions


def _compute_metrics_common(
    *,
    strategy: str,
    scenario_id: str,
    horizon_mode: str,
    requested_horizon: int,
    seed: int,
    seed_split: str,
    synthetic_reserves_tag: str,
    cp_digest: str,
    initial_step: int,
    init_aff: int,
    ds: FirelineDataset,
    cp_fin: Any,
    final_step: int,
    completion_reason: str,
    terminal_status: str,
    verified_status: str,
    extinction_verified: bool,
    ext_elapsed_min: float | None,
    replan_count: int,
    ws_replans: int,
    rollouts: int,
    wall_ms: float,
    hc_res: HcmapcResult | None = None,
    oh_res: OperationalHorizonResult | None = None,
) -> dict[str, Any]:
    cs = cp_fin.current_state.cell_state
    area_ha = float(ds.grid.cell_area_ha)
    step_min = float(ds.grid.step_minutes)
    step_hours = step_min / 60.0

    burning = int((cs == int(CellState.BURNING)).sum())
    burned = int((cs == int(CellState.BURNED)).sum())
    suppressed = int((cs == int(CellState.SUPPRESSED)).sum())
    affected = burning + burned + suppressed
    uncontrolled_new = max(0, affected - init_aff)

    ctrl = cp_fin.controller_snapshot
    agent_states = ctrl.states if ctrl is not None else {}

    eff_cap = 0.0
    wasted_cap = 0.0
    travel_m = 0.0
    travel_time_min = 0.0
    water_consumed = 0.0
    has_water_tracking = False
    remaining_water = 0.0
    has_rem_water = False
    units_used = 0
    total_init_and_mob_cap = 0.0
    work_min_est = 0.0

    for uid in sorted(agent_states):
        st = agent_states[uid]
        total_init_and_mob_cap += float(st.total_capacity_units)
        d = float(st.accumulated_travel_distance_m)
        travel_m += d
        spd_m_min = max(1e-6, float(st.travel_speed_m_s) * 60.0)
        u_trv_min = d / spd_m_min
        travel_time_min += u_trv_min
        cap_used_u = max(0.0, float(st.total_capacity_units) - float(st.remaining_capacity_units))
        if d > 0.0 or cap_used_u > 1e-6:
            units_used += 1
        u_rate = max(1e-6, float(st.suppression_rate_units_per_min))
        work_min_est += cap_used_u / u_rate

        prof = getattr(st.spec, "resource_profile", None)
        lpu = (
            float(prof.capabilities.litres_per_suppression_unit)
            if (prof is not None and prof.capabilities.litres_per_suppression_unit is not None)
            else None
        )
        if st.water_tank_capacity_litres is not None:
            has_water_tracking = True
        if st.remaining_water_litres is not None:
            has_rem_water = True
            remaining_water += float(st.remaining_water_litres)
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            if lpu is not None and cap > 0.0:
                has_water_tracking = True
                water_consumed += cap * lpu
            if int(cs[r, c]) == int(CellState.SUPPRESSED):
                eff_cap += cap
            elif int(cs[r, c]) == int(CellState.BURNED):
                wasted_cap += cap

    water_replenished = 0.0
    mobilised_fleet = 0
    lm = getattr(ctrl, "logistics_manager", None) if ctrl is not None else None
    if lm is not None:
        for ws in lm.water_sources.values():
            water_replenished += float(ws.total_extracted_litres)
        for rid, rec in lm.records.items():
            if rec.runtime_water_litres is not None:
                has_rem_water = True
                if rid not in agent_states:
                    remaining_water += float(rec.runtime_water_litres)
        mobilised_fleet = len(
            {
                ev.resource_id
                for ev in lm.events
                if getattr(ev.event_type, "value", "") in ("MOBILISATION_STARTED", "MOBILISATION_REQUESTED")
            }
        )

    # Fatigue & recovery minutes
    fat_vals = [float(v) for v in getattr(ctrl, "fatigue_fractions", {}).values()] if ctrl is not None else []
    crew_fatigue_mean = round(float(np.mean(fat_vals)), 4) if fat_vals else 0.0
    crew_fatigue_max = round(float(np.max(fat_vals)), 4) if fat_vals else 0.0
    cum_rest_min = (
        sum(float(v) for v in getattr(ctrl, "cumulative_rest_minutes", {}).values())
        if ctrl is not None
        else 0.0
    )
    cooldown_logged_min = sum(
        float(ev.metadata.get("cooldown_minutes", 0.0))
        for ev in (cp_fin.agent_events or ())
        if getattr(ev.event_type, "value", "") == "COOLDOWN_STARTED"
    )
    recovery_time_min = cum_rest_min + cooldown_logged_min

    # Fleet counts & hours
    final_deployed_fleet = len(agent_states)
    initial_fleet = max(0, final_deployed_fleet - mobilised_fleet)
    if hc_res is not None:
        if hc_res.step_traces:
            initial_fleet = int(hc_res.step_traces[0].ledger.initial_active + hc_res.step_traces[0].ledger.committed + hc_res.step_traces[0].ledger.travelling + hc_res.step_traces[0].ledger.fatigued_resting + hc_res.step_traces[0].ledger.refilling_maintenance + hc_res.step_traces[0].ledger.unavailable)
            # Initial fleet at checkpoint is total_configured minus reserves in depot at step 0
            l0 = hc_res.step_traces[0].ledger
            initial_fleet = int(l0.total_configured - l0.deployable_reserves - l0.mobilising)
            peak_active_fleet = max(int(tr.active_fleet_count) for tr in hc_res.step_traces)
            unmet_demand = int(hc_res.final_ledger.unfulfilled_external_requests) + int(
                hc_res.step_traces[-1].unmet_demand_tasks if hc_res.step_traces else 0
            )
        else:
            peak_active_fleet = final_deployed_fleet
            unmet_demand = int(hc_res.final_ledger.unfulfilled_external_requests)
        costs = hc_res.operational_costs
        personnel_hours = float(costs.personnel_hours)
        apparatus_hours = float(costs.apparatus_hours)
        idle_steps = int(costs.idle_steps)
        total_est_cost = float(costs.total_estimated_cost)
    else:
        peak_active_fleet = final_deployed_fleet
        # Compute personnel_hours & apparatus_hours consistently for A..E
        personnel_hours = 0.0
        apparatus_hours = 0.0
        steps_run = max(0, int(final_step) - int(initial_step))
        active_unit_steps_total = 0.0
        for uid in sorted(agent_states):
            st = agent_states[uid]
            d = float(st.accumulated_travel_distance_m)
            u_trv_min = d / max(1e-6, float(st.travel_speed_m_s) * 60.0)
            cap_used_u = max(0.0, float(st.total_capacity_units) - float(st.remaining_capacity_units))
            u_wrk_min = cap_used_u / max(1e-6, float(st.suppression_rate_units_per_min))
            act_min = min(float(steps_run) * step_min, u_trv_min + u_wrk_min)
            act_hrs = act_min / 60.0
            active_unit_steps_total += act_min / step_min
            prof = getattr(st.spec, "resource_profile", None)
            hc = int(prof.capabilities.crew_size or 1) if prof is not None else 1
            personnel_hours += float(hc) * act_hrs
            if st.spec.resource_category in (
                ResourceCategory.FIRE_ENGINE,
                ResourceCategory.WATER_TENDER,
            ):
                apparatus_hours += act_hrs
        idle_steps = max(0, int(round(steps_run * len(agent_states) - active_unit_steps_total)))
        total_est_cost = (
            personnel_hours * 65.0
            + apparatus_hours * 220.0
            + float(mobilised_fleet) * 450.0
        )
        rh = oh_res.rolling_horizon_result if oh_res is not None else None
        unmet_demand = (
            int(math.ceil(float(rh.latest_resource_demand.shortfall.shortfall_capacity_units) / 18.0))
            if (rh is not None and rh.latest_resource_demand is not None)
            else (1 if terminal_status == "RESOURCE_LIMITED" else 0)
        )

    contained = terminal_status in (
        IncidentTerminalStatus.CONTAINED.value,
        IncidentTerminalStatus.EXTINGUISHED.value,
    )
    elapsed_fin = float(cp_fin.current_state.elapsed_minutes)
    time_to_containment_min: float | None = None
    if contained:
        if ext_elapsed_min is not None:
            time_to_containment_min = float(ext_elapsed_min)
        else:
            time_to_containment_min = elapsed_fin

    reignitions = _count_reignitions(getattr(cp_fin, "snapshots", ()))
    util_pct = (100.0 * units_used / final_deployed_fleet) if final_deployed_fleet > 0 else 0.0
    cap_util_pct = (
        (100.0 * (eff_cap + wasted_cap) / total_init_and_mob_cap)
        if total_init_and_mob_cap > 0.0
        else 0.0
    )
    supp_prod = (suppressed / personnel_hours) if personnel_hours > 1e-9 else None
    cost_per_ext = total_est_cost if extinction_verified else None

    return {
        "scenario_id": scenario_id,
        "horizon_mode": horizon_mode,
        "requested_horizon_steps": int(requested_horizon),
        "seed": int(seed),
        "seed_split": seed_split,
        "synthetic_reserves_tag": synthetic_reserves_tag,
        "initial_cp_digest": cp_digest,
        "strategy": strategy,
        "initial_step": int(initial_step),
        "final_step": int(final_step),
        "completion_reason": completion_reason,
        "terminal_status": terminal_status,
        "verified_status": verified_status,
        "verified_extinction_rate": 1.0 if extinction_verified else 0.0,
        "containment_rate": 1.0 if contained else 0.0,
        "time_to_containment_min": round(time_to_containment_min, 1) if time_to_containment_min is not None else None,
        "time_to_extinction_min": round(ext_elapsed_min, 1) if ext_elapsed_min is not None else None,
        "burned_area_ha": round(burned * area_ha, 2),
        "affected_area_ha": round(affected * area_ha, 2),
        "remaining_burning_ha": round(burning * area_ha, 2),
        "suppressed_area_ha": round(suppressed * area_ha, 2),
        "uncontrolled_spread_ha": round(uncontrolled_new * area_ha, 2),
        "reignition_count": int(reignitions),
        "initial_fleet": int(initial_fleet),
        "mobilised_fleet": int(mobilised_fleet),
        "peak_active_fleet": int(peak_active_fleet),
        "final_deployed_fleet": int(final_deployed_fleet),
        "personnel_hours": round(personnel_hours, 3),
        "apparatus_hours": round(apparatus_hours, 3),
        "water_consumed_litres": round(water_consumed, 1) if has_water_tracking else None,
        "water_replenished_litres": round(water_replenished, 1) if has_water_tracking else None,
        "remaining_water_litres": round(remaining_water, 1) if has_rem_water else None,
        "crew_fatigue_mean": crew_fatigue_mean,
        "crew_fatigue_max": crew_fatigue_max,
        "recovery_time_min": round(recovery_time_min, 1),
        "travel_distance_m": round(travel_m, 1),
        "travel_time_min": round(travel_time_min, 2),
        "idle_steps": int(idle_steps),
        "utilisation_pct": round(util_pct, 1),
        "capacity_utilisation_pct": round(cap_util_pct, 1),
        "suppression_productivity": round(supp_prod, 4) if supp_prod is not None else None,
        "effective_capacity_units": round(eff_cap, 2),
        "wasted_capacity_units": round(wasted_cap, 2),
        "total_estimated_cost": round(total_est_cost, 2),
        "cost_per_extinguished_incident": round(cost_per_ext, 2) if cost_per_ext is not None else None,
        "unmet_demand": int(unmet_demand),
        "replan_count": int(replan_count),
        "wind_shift_replans": int(ws_replans),
        "rollout_calls": int(rollouts),
        "wall_time_ms": round(wall_ms, 1),
        "protected_region_vuln_exposure": "UNAVAILABLE",
        "calibration_status": "UNCALIBRATED",
    }


def _run_arm_p10(
    strategy: str,
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    horizon_mode: str,
    target_horizon: int,
    seed: int,
    seed_split: str,
    synthetic_reserves_tag: str,
    cp_digest: str,
    init_aff: int,
    *,
    weather_timeline: WeatherTimeline | None,
    horizon_config: OperationalHorizonConfig | None = None,
    stride: int = 6,
    lookahead: int = 5,
    max_cands: int = 4,
    strat_h: int = 18,
    hc_overrides: dict[str, Any] | None = None,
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
    elif strategy == "E_Phase7_Adaptive":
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
    elif strategy == "F_Phase10_HCMAPC":
        hc_kwargs: dict[str, Any] = {
            "checkpoint_step": int(cp_k.next_step_index),
            "replan_interval_steps": min(6, stride),
        }
        if hc_overrides:
            hc_kwargs.update(hc_overrides)
        hc_res = run_hcmapc_horizon(
            ds,
            initial_checkpoint=cp_k,
            hc_config=HcmapcConfig(**hc_kwargs),
            weather_timeline=weather_timeline,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        replan_cnt = sum(1 for tr in hc_res.step_traces if tr.replan_triggered)
        ws_replans = sum(
            1 for tr in hc_res.step_traces if "WIND_SHIFT" in tr.trigger_reasons
        )
        return _compute_metrics_common(
            strategy=strategy,
            scenario_id=scenario_id,
            horizon_mode=horizon_mode,
            requested_horizon=target_horizon,
            seed=seed,
            seed_split=seed_split,
            synthetic_reserves_tag=synthetic_reserves_tag,
            cp_digest=cp_digest,
            initial_step=int(cp_k.next_step_index),
            init_aff=init_aff,
            ds=ds,
            cp_fin=hc_res.final_checkpoint,
            final_step=int(hc_res.final_checkpoint.next_step_index),
            completion_reason=hc_res.final_checkpoint.completion_reason.value,
            terminal_status=hc_res.terminal_status.value,
            verified_status=hc_res.verified_status.value,
            extinction_verified=bool(hc_res.extinction_verified),
            ext_elapsed_min=hc_res.extinction_elapsed_minutes,
            replan_count=replan_cnt,
            ws_replans=ws_replans,
            rollouts=0,
            wall_ms=wall_ms,
            hc_res=hc_res,
        )
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")

    wall_ms = (time.perf_counter() - t0) * 1000.0
    rh = out.rolling_horizon_result
    replan_cnt = int(rh.optimization_steps_executed) if rh is not None else 0
    ws_replans = int(rh.wind_shift_replans_count) if rh is not None else 0
    rollouts = int(rh.total_rollout_calls_executed) if rh is not None else 0
    ext = out.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
    ext_elapsed = float(out.checkpoint.current_state.elapsed_minutes) if ext else None
    v_stat = (
        VerifiedExtinctionStatus.VERIFIED_EXTINCTION.value
        if ext
        else out.terminal_status.value
    )
    return _compute_metrics_common(
        strategy=strategy,
        scenario_id=scenario_id,
        horizon_mode=horizon_mode,
        requested_horizon=target_horizon,
        seed=seed,
        seed_split=seed_split,
        synthetic_reserves_tag=synthetic_reserves_tag,
        cp_digest=cp_digest,
        initial_step=int(cp_k.next_step_index),
        init_aff=init_aff,
        ds=ds,
        cp_fin=out.checkpoint,
        final_step=int(out.final_step),
        completion_reason=out.completion_reason.value,
        terminal_status=out.terminal_status.value,
        verified_status=v_stat,
        extinction_verified=bool(ext),
        ext_elapsed_min=ext_elapsed,
        replan_count=replan_cnt,
        ws_replans=ws_replans,
        rollouts=rollouts,
        wall_ms=wall_ms,
        oh_res=out,
    )


def _eval_6_arms(
    cp_k: Any,
    ds: FirelineDataset,
    scenario_id: str,
    horizon_mode: str,
    target_horizon: int,
    seed: int,
    seed_split: str,
    synthetic_reserves_tag: str,
    *,
    weather_timeline: WeatherTimeline | None,
    horizon_config: OperationalHorizonConfig | None = None,
    stride: int = 6,
    lookahead: int = 5,
    max_cands: int = 4,
    strat_h: int = 18,
    hc_overrides: dict[str, Any] | None = None,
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
    rows: list[dict[str, Any]] = []
    for st in STRATEGIES:
        rows.append(
            _run_arm_p10(
                st,
                cp_k,
                ds,
                scenario_id,
                horizon_mode,
                target_horizon,
                seed,
                seed_split,
                synthetic_reserves_tag,
                cp_digest,
                init_aff,
                weather_timeline=weather_timeline,
                horizon_config=horizon_config,
                stride=stride,
                lookahead=lookahead,
                max_cands=max_cands,
                strat_h=strat_h,
                hc_overrides=hc_overrides,
            )
        )
    return rows


def _make_seed_pairs(tier: str) -> list[tuple[int, str]]:
    if tier == "heavy":
        return [(s, "DEV") for s in DEV_SEEDS_HEAVY] + [(s, "HELD_OUT") for s in HELD_OUT_SEEDS_HEAVY]
    if tier in ("extended", "single_dev"):
        return [(s, "DEV") for s in DEV_SEEDS_EXTENDED]
    if tier == "single_held_out":
        return [(s, "HELD_OUT") for s in HELD_OUT_SEEDS_HEAVY]
    if tier == "medium":
        return [(s, "DEV") for s in DEV_SEEDS_MEDIUM] + [(s, "HELD_OUT") for s in HELD_OUT_SEEDS_MEDIUM]
    if tier == "stochastic_crn":
        return [(s, "DEV") for s in DEV_SEEDS_STOCH] + [(s, "HELD_OUT") for s in HELD_OUT_SEEDS_STOCH]
    raise ValueError(f"Unknown seed tier: {tier!r}")


# ---------------------------------------------------------------------------
# 13 Required Scenario Builders (§15.1)
# ---------------------------------------------------------------------------


def _run_woodland_gate_a(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("WOODLAND_BASELINE")
    ds_base = cat.get_dataset(spec.dataset_id)
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    kw = spec.engine_kwargs()
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("heavy"):
        cp = capture_simulation_checkpoint(
            ds_res,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=sd, horizon_steps=72),
            spread_model=spec.make_spread_model(),
            units=bundle.initial_units,
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **kw,
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds_res, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(
            _eval_6_arms(
                cp,
                ds_res,
                "WOODLAND_BASELINE_H72_GATE_A",
                "H72_GATE_A_SYNTHETIC_RESERVES",
                72,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=None,
                stride=6,
                lookahead=3,
                max_cands=3,
            )
        )
    return rows


def _run_woodland_extended(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("WOODLAND_BASELINE")
    ds_base = cat.get_dataset(spec.dataset_id)
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    kw = spec.engine_kwargs()
    syn_cfg = SyntheticWeatherConfig(
        seed=20261224,
        start_step=72,
        initial_wind_speed_m_s=7.0,
        initial_wind_direction_from_deg=245.0,
        shift_schedule=((96, 9.5, 310.0),),
    )
    tl_ext = replace(
        _extend_forecast_timeline(
            ds_res,
            from_step=72,
            to_step_exclusive=72,
            issue_step=0,
            policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
            include_causal_in_observed_window=True,
        ),
        synthetic_config=syn_cfg,
    )
    hcfg = OperationalHorizonConfig(
        initial_horizon_steps=108,
        max_operational_horizon_steps=288,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=syn_cfg,
    )
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("extended"):
        cfg = replace(
            spec.make_sim_config(seed=sd, horizon_steps=108),
            max_operational_horizon_steps=288,
            weather_continuation_policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        )
        cp = capture_simulation_checkpoint(
            ds_res,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=cfg,
            spread_model=spec.make_spread_model(),
            units=bundle.initial_units,
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            weather_timeline=tl_ext,
            **kw,
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(
                cp, ds_res, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl_ext
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds_res,
                "WOODLAND_BASELINE_EXTENDED_H108",
                "H108_CONTINUE_SYNTHETIC",
                108,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl_ext,
                horizon_config=hcfg,
                stride=12,
                lookahead=3,
                max_cands=3,
            )
        )
    return rows


def _run_high_wind_spread(
    cat: AuthoritativeCatalogue,
    failed_runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    kw = spec.engine_kwargs()

    # Probe synthetic_bundle on HIGH_WIND_SPREAD honestly and record any occupancy conflict
    bundle = build_synthetic_reserve_catalogue(dataset=ds)
    ds_probe = replace(ds, logistics=bundle.logistics)
    try:
        run_hcmapc_horizon(
            ds_probe,
            config=spec.make_sim_config(seed=20261219, horizon_steps=72),
            spread_model=spec.make_spread_model(),
            units=bundle.initial_units,
            hc_config=HcmapcConfig(checkpoint_step=spec.checkpoint_step),
            **kw,
        )
    except Exception as exc:
        failed_runs.append(
            {
                "scenario_id": "HIGH_WIND_SPREAD_SYNTHETIC_BUNDLE_PROBE",
                "strategy": "F_Phase10_HCMAPC",
                "seed": 20261219,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "note": (
                    "Excluded from paired HIGH_WIND_SPREAD_H72 matrix; baseline HIGH_WIND_SPREAD_H72 "
                    "runs cleanly on configured dataset units (U01..U04)."
                ),
            }
        )

    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("single_dev"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=sd, horizon_steps=72),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **kw,
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "HIGH_WIND_SPREAD_H72",
                "H72_LEGACY_UNITS_STEP24_SHIFT",
                72,
                sd,
                split,
                "SYNTHETIC_LEGACY_FLEET / UNCALIBRATED",
                weather_timeline=None,
                stride=12,
                lookahead=3,
                max_cands=3,
            )
        )
    return rows


def _run_terrain_boundaries(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds = cat.get_dataset(spec.dataset_id)
    fc = [
        ForecastWeatherRecord(
            weather_step=WeatherStep(
                step=s,
                elapsed_minutes=s * 10,
                temperature_c=24.0,
                relative_humidity_pct=38.0,
                wind_speed_m_s=6.5,
                wind_direction_from_deg=245.0,
                wind_direction_to_deg=wind_from_deg_to_to_deg(245.0),
                wind_grid_vector=wind_from_deg_to_grid_vector(245.0),
                precipitation_mm_per_10min=0.0,
                provenance="EXPLICIT_ESTIMATED_REAL_PROFILE",
            ),
            forecast_id=f"ooty_est_{s}",
            issue_step=0,
            valid_step=s,
            source="estimated_real_profile",
            uncertainty_note="EXPLICIT_ESTIMATED_REAL_PROFILE",
        )
        for s in range(72)
    ]
    tl_ooty = WeatherTimeline(
        observed=(),
        forecasts=tuple(fc),
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("single_held_out"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=sd, horizon_steps=72),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl_ooty
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "TERRAIN_BOUNDARIES_H72",
                "H72_REAL_OOTY_CAUSAL_ESTIMATED_PROFILE",
                72,
                sd,
                split,
                "REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS / UNCALIBRATED_FUEL",
                weather_timeline=tl_ooty,
                stride=12,
                lookahead=3,
                max_cands=3,
                hc_overrides={"replan_interval_steps": 12},
            )
        )
    return rows


def _run_resource_containment(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds_base = cat.get_dataset(spec.dataset_id)
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    kw = spec.engine_kwargs()
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("single_held_out"):
        cp = capture_simulation_checkpoint(
            ds_res,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=sd, horizon_steps=72),
            spread_model=spec.make_spread_model(),
            units=bundle.initial_units,
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
            **kw,
        )
        while cp.next_step_index < spec.checkpoint_step:
            cp = advance_checkpoint_one_step(cp, ds_res, override_dispatch_policy=HoldIdleDispatchPolicy())
        rows.extend(
            _eval_6_arms(
                cp,
                ds_res,
                "RESOURCE_CONTAINMENT_H72",
                "H72_STAGGERED_WATER_PARTITION_SYNTH_RESERVES",
                72,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=None,
                stride=12,
                lookahead=3,
                max_cands=3,
            )
        )
    return rows


def _run_wind_reversal_180deg(cat: AuthoritativeCatalogue) -> list[dict[str, Any]]:
    ds = cat.get_dataset("synthetic_dev_v0_1")
    df = ds.weather.records.copy()  # type: ignore[union-attr]
    df["wind_speed_m_s"] = 9.0
    df["wind_direction_from_deg"] = np.where(df["step"] < 12, 90.0, 270.0)
    ds_w = replace(
        ds,
        weather=WeatherSeries(df, step_minutes=ds.weather.step_minutes, provenance=ds.weather.provenance),  # type: ignore[union-attr]
    )
    tl = _causal_observed_timeline(ds_w)
    units = (
        _make_synthetic_preset_package("GC_EAST", "GROUND_CREW", 30, 38, provenance=LayerProvenance(ProvenanceKind.SYNTHETIC, "p10", "u")),
        _make_synthetic_preset_package("E3_WEST", "TYPE_3_ENGINE", 30, 22, provenance=LayerProvenance(ProvenanceKind.SYNTHETIC, "p10", "u")),
        _make_synthetic_preset_package("E6_NORTH", "TYPE_6_ENGINE", 22, 30, provenance=LayerProvenance(ProvenanceKind.SYNTHETIC, "p10", "u")),
    )
    igns = [IgnitionEvent("wr1", 30, 30, 0, 1.0, "SYNTH_WIND_REVERSAL")]
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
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
            cp = advance_checkpoint_one_step(
                cp, ds_w, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds_w,
                "WIND_REVERSAL_180DEG",
                "H32_DIRECTIONAL_OFFSTRIDE_90_TO_270",
                32,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=10,
                lookahead=5,
                max_cands=4,
                strat_h=16,
            )
        )
    return rows


def _run_stochastic_high_wind_crn() -> list[dict[str, Any]]:
    units = tuple(
        _pkg(f"U{i}", 12, 8 + i * 2, speed=4.5, cap=90.0, rate=2.5)
        for i in range(4)
    )
    ds = _synth_dataset(
        24,
        24,
        wind_speed_m_s=7.5,
        fuel_kg_m2=2.0,
        moisture_pct=10.0,
        units=units,
        horizon_steps=24,
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("st1", 12, 12, 0)]
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("stochastic_crn"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=24, enable_agents=True),
            spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=0.14),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            step_indexed_crn=True,
            retain_history=True,
        )
        while cp.next_step_index < 3:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "STOCHASTIC_HIGH_WIND_CRN",
                "H24_ISOTROPIC_CRN_NOT_DIRECTIONAL_EVIDENCE",
                24,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
            )
        )
    return rows


def _run_multi_front_fire() -> list[dict[str, Any]]:
    units = tuple(_pkg(f"MF_U{i}", 12, 6 + i * 3, speed=4.2, cap=90.0, rate=2.4) for i in range(4))
    ds = _synth_dataset(
        26, 26, wind_speed_m_s=6.5, fuel_kg_m2=2.2, moisture_pct=10.0, units=units, horizon_steps=20
    )
    tl = _causal_observed_timeline(ds)
    igns = [
        IgnitionEvent("mf1", 5, 12, 0),
        IgnitionEvent("mf2", 18, 12, 0),
        IgnitionEvent("mf3", 12, 20, 0),
    ]
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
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
        while cp.next_step_index < 3:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "MULTI_FRONT_FIRE",
                "H20_THREE_CONCURRENT_FRONTS",
                20,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
            )
        )
    return rows


def _run_heterogeneous_fleet() -> list[dict[str, Any]]:
    prov = LayerProvenance(ProvenanceKind.SYNTHETIC, "p10_het", "u")
    units = (
        _make_synthetic_preset_package("HET_GC_1", "GROUND_CREW", 10, 6, provenance=prov),
        _make_synthetic_preset_package("HET_GC_2", "GROUND_CREW", 14, 6, provenance=prov),
        _make_synthetic_preset_package("HET_E3_1", "TYPE_3_ENGINE", 10, 16, provenance=prov),
        _make_synthetic_preset_package("HET_E6_1", "TYPE_6_ENGINE", 14, 16, provenance=prov),
        _make_synthetic_preset_package("HET_WT_1", "WATER_TENDER", 6, 12, provenance=prov),
    )
    ds = _synth_dataset(
        24, 24, wind_speed_m_s=6.0, fuel_kg_m2=2.0, moisture_pct=11.0, units=units, horizon_steps=22
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("hf1", 11, 11, 0), IgnitionEvent("hf2", 12, 11, 0)]
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=22, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 3:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "HETEROGENEOUS_FLEET",
                "H22_GC_TYPE3_TYPE6_TENDER",
                22,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
            )
        )
    return rows


def _run_depot_and_replenishment() -> list[dict[str, Any]]:
    prov = LayerProvenance(ProvenanceKind.SYNTHETIC, "p10_depot", "u")
    dep_eng = _make_synthetic_preset_package("DEP_E3_1", "TYPE_3_ENGINE", 2, 2, provenance=prov)
    dep_tender = _make_synthetic_preset_package("DEP_WT_1", "WATER_TENDER", 2, 2, provenance=prov)
    depot = ResourceDepot(
        depot_id="DEP_NORTH",
        name="North Synthetic Staging Depot (UNCALIBRATED)",
        row=2,
        col=2,
        inventory=ResourceCatalogue("p10_dep_cat", (dep_eng, dep_tender)),
        operational_status=StagingStatus.OPERATIONAL,
        mobilisation_delay_minutes=10.0,
        category_mobilisation_delays_min={"FIRE_ENGINE": 10.0, "WATER_TENDER": 10.0},
        provenance_note="SYNTHETIC_UNCALIBRATED_PHASE10",
    )
    w_src = WaterSource(
        source_id="SRC_BASIN",
        name="Synthetic Drafting Basin (UNCALIBRATED)",
        source_type="HYDRANT",
        available_water_litres=12000.0,
        operational_status=StagingStatus.OPERATIONAL,
        provenance_note="SYNTHETIC_UNCALIBRATED_PHASE10",
    )
    wap = WaterAccessPoint("WAP_1", "SRC_BASIN", row=3, col=16, extraction_rate_litres_per_min=500.0)
    net = LogisticsNetworkConfig(depots=(depot,), water_sources=(w_src,), water_access_points=(wap,))
    inc_low = _pkg("INC_E3_LOW", 10, 14, water_cap=1000.0, water_rem=400.0, lpu=20.0, refill_ok=True, cap=50.0, rate=2.2)
    inc_dry = _pkg("INC_E3_DRY", 10, 7, water_cap=1000.0, water_rem=0.0, lpu=20.0, refill_ok=True, cap=50.0, rate=2.2)
    lc = np.full((20, 20), 10, dtype=np.int32)
    lc[2, 16] = WATER_LANDCOVER_CODE
    ds = _synth_dataset(
        20,
        20,
        landcover=lc,
        wind_speed_m_s=5.0,
        fuel_kg_m2=2.0,
        units=(inc_low, inc_dry),
        logistics=net,
        horizon_steps=22,
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("dp1", 10, 10, 0), IgnitionEvent("dp2", 11, 10, 0)]
    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=22, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 2:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "DEPOT_AND_REPLENISHMENT",
                "H22_TANK_DEPLETION_REFILL_TENDER",
                22,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
            )
        )
    return rows


def _run_delayed_detection_causal() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=24, cols=24, cell_size_m=100.0, step_minutes=10, horizon_steps=24),
        depot_positions=[(3, 3), (20, 20)],
        water_access_positions=[(3, 4)],
        initial_ground_crews=1,
        initial_type3_engines=1,
        reserve_ground_crews=1,
        reserve_type3_engines=1,
        reserve_type6_engines=1,
        reserve_water_tenders=0,
    )
    ds = _synth_dataset(
        24,
        24,
        wind_speed_m_s=5.5,
        fuel_kg_m2=1.9,
        moisture_pct=11.0,
        units=bundle.initial_units,
        logistics=bundle.logistics,
        horizon_steps=24,
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("dd1", 12, 12, 0)]

    # Verify explicit DynamicFleetManager causal isolation at step 5 vs step 6
    cp5 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=SimulationConfig(seed=20261219, horizon_steps=24, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
    )
    while cp5.next_step_index < 5:
        cp5 = advance_checkpoint_one_step(cp5, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
    fm = DynamicFleetManager(
        ds,
        ignitions=igns,
        detection_config=DetectionConfig(detection_delay_steps=6, causal_only=True),
    )
    pre_detected = fm.is_incident_detected(5)
    pre_visible_cells = int(fm.get_causal_visible_burning_mask(cp5.current_state, 5).sum())
    pre_mob = fm.request_reserve_mobilisation(
        "probe_pre", (12, 12), sim_state=cp5.current_state, step=5, elapsed_minutes=50.0
    )
    cp6_probe = advance_checkpoint_one_step(cp5, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl)
    post_detected = fm.is_incident_detected(6)
    post_visible_cells = int(fm.get_causal_visible_burning_mask(cp6_probe.current_state, 6).sum())
    causal_audit = {
        "detection_delay_steps": 6,
        "ignition_step": 0,
        "detection_step": 6,
        "step5_is_detected": pre_detected,
        "step5_causal_visible_burning": pre_visible_cells,
        "step5_reserve_request_status": pre_mob.status.value,
        "step6_is_detected": post_detected,
        "step6_causal_visible_burning": post_visible_cells,
        "causal_isolation_verified": (
            (not pre_detected)
            and pre_visible_cells == 0
            and pre_mob.status == ReserveRequestStatus.REJECTED_PRE_DETECTION
            and post_detected
            and post_visible_cells > 0
        ),
    }

    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=24, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 6:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "DELAYED_DETECTION_CAUSAL",
                "H24_DETECTION_DELAY_6_STEPS",
                24,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
                hc_overrides={"detection_delay_steps": 6},
            )
        )
    return rows, causal_audit


def _run_dynamic_reserve_mobilisation() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bundle = build_synthetic_reserve_catalogue(
        grid=GridSpec(rows=24, cols=24, cell_size_m=100.0, step_minutes=10, horizon_steps=26),
        depot_positions=[(2, 2), (21, 21)],
        water_access_positions=[(3, 3)],
        initial_ground_crews=1,
        initial_type3_engines=1,
        reserve_ground_crews=2,
        reserve_type3_engines=2,
        reserve_type6_engines=2,
        reserve_water_tenders=1,
        depot_mobilisation_delay_minutes=10.0,
    )
    ds = _synth_dataset(
        24,
        24,
        wind_speed_m_s=6.0,
        fuel_kg_m2=2.0,
        moisture_pct=10.0,
        units=bundle.initial_units,
        logistics=bundle.logistics,
        horizon_steps=26,
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("drm1", 12, 12, 0), IgnitionEvent("drm2", 13, 12, 0)]

    # Run OnlineProgressiveMobiliser audit on seed 20261219
    audit = OnlineProgressiveMobiliser(
        ProgressiveMobilisationConfig(
            checkpoint_step=4,
            max_reserves_per_trigger=2,
            mobilisation_cooldown_steps=1,
        )
    ).run(
        ds,
        config=SimulationConfig(seed=20261219, horizon_steps=26, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=igns,
        initial_units=bundle.initial_units,
        weather_timeline=tl,
    )
    audit_dict = {
        "initial_units_count": audit.initial_units_count,
        "total_configured_reserves": audit.total_configured_reserves,
        "reserves_mobilised_ids": list(audit.reserves_mobilised_ids),
        "reserves_held_back_ids": list(audit.reserves_held_back_ids),
        "extinction_verified": audit.hcmapc_result.extinction_verified,
        "affected_area_ha": round(audit.hcmapc_result.affected_area_ha_final, 2),
        "total_estimated_cost": round(audit.hcmapc_result.operational_costs.total_estimated_cost, 2),
    }

    rows: list[dict[str, Any]] = []
    for sd, split in _make_seed_pairs("medium"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=26, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 4:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        rows.extend(
            _eval_6_arms(
                cp,
                ds,
                "DYNAMIC_RESERVE_MOBILISATION",
                "H26_ONLINE_PROGRESSIVE_MOBILISER",
                26,
                sd,
                split,
                "SYNTHETIC / UNCALIBRATED",
                weather_timeline=tl,
                stride=4,
                lookahead=4,
                max_cands=4,
                strat_h=10,
                hc_overrides={
                    "enable_progressive_reserve_mobilisation": True,
                    "max_reserve_mobilisations_per_step": 2,
                    "reserve_mobilisation_cooldown_steps": 1,
                },
            )
        )
    return rows, audit_dict


def _run_water_barrier_corridors() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prov = LayerProvenance(ProvenanceKind.SYNTHETIC, "p10_wb", "u")
    lc = np.full((24, 24), 10, dtype=np.int32)
    lc[:, 11] = WATER_LANDCOVER_CODE  # Unbroken North-South water corridor splitting West (0..10) & East (12..23)
    units = (
        _make_synthetic_preset_package("WB_WEST_GC_1", "GROUND_CREW", 12, 4, provenance=prov),
        _make_synthetic_preset_package("WB_WEST_E3_1", "TYPE_3_ENGINE", 8, 5, provenance=prov),
        _make_synthetic_preset_package("WB_EAST_GC_1", "GROUND_CREW", 12, 19, provenance=prov),
        _make_synthetic_preset_package("WB_EAST_E3_1", "TYPE_3_ENGINE", 16, 19, provenance=prov),
    )
    ds = _synth_dataset(
        24,
        24,
        landcover=lc,
        wind_speed_m_s=5.0,
        fuel_kg_m2=1.9,
        moisture_pct=11.0,
        units=units,
        horizon_steps=22,
    )
    tl = _causal_observed_timeline(ds)
    igns = [IgnitionEvent("wb_east", 12, 16, 0)]  # Ignition strictly on EAST corridor

    rows: list[dict[str, Any]] = []
    crossing_audit: dict[str, Any] = {}
    for sd, split in _make_seed_pairs("medium"):
        cp = capture_simulation_checkpoint(
            ds,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            ignitions=igns,
            config=SimulationConfig(seed=sd, horizon_steps=22, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            enable_agents=True,
            retain_history=True,
        )
        while cp.next_step_index < 2:
            cp = advance_checkpoint_one_step(
                cp, ds, override_dispatch_policy=HoldIdleDispatchPolicy(), weather_timeline=tl
            )
        block_rows = _eval_6_arms(
            cp,
            ds,
            "WATER_BARRIER_CORRIDORS",
            "H22_WEST_EAST_CROSSING_EXCLUSION",
            22,
            sd,
            split,
            "SYNTHETIC / UNCALIBRATED",
            weather_timeline=tl,
            stride=4,
            lookahead=4,
            max_cands=4,
            strat_h=10,
        )
        rows.extend(block_rows)
        if not crossing_audit:
            # Verify West units never cross water barrier (col 11) in F_Phase10_HCMAPC
            res_chk = run_hcmapc_horizon(
                ds,
                initial_checkpoint=cp,
                hc_config=HcmapcConfig(checkpoint_step=2),
                weather_timeline=tl,
            )
            st_fin = res_chk.final_checkpoint.controller_snapshot.states  # type: ignore[union-attr]
            west_travel = sum(
                float(st_fin[uid].accumulated_travel_distance_m)
                for uid in ("WB_WEST_GC_1", "WB_WEST_E3_1")
            )
            west_cols_ok = all(st_fin[uid].position[1] < 11 for uid in ("WB_WEST_GC_1", "WB_WEST_E3_1"))
            west_fire_cells = int((res_chk.final_checkpoint.current_state.cell_state[:, :11] != int(CellState.UNBURNED)).sum())
            crossing_audit = {
                "water_barrier_col": 11,
                "west_units_travel_m": round(west_travel, 1),
                "west_units_stayed_west": bool(west_cols_ok),
                "west_corridor_fire_spread_cells": west_fire_cells,
                "east_fire_extinguished": bool(res_chk.extinction_verified),
                "crossing_exclusion_verified": bool(west_travel == 0.0 and west_cols_ok and west_fire_cells == 0),
            }
    return rows, crossing_audit


# ---------------------------------------------------------------------------
# Fleet-Size & Minimal Package Experiments (§15.3)
# ---------------------------------------------------------------------------


def _run_fleet_size_experiments(
    cat: AuthoritativeCatalogue,
    failed_runs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    prov = LayerProvenance(ProvenanceKind.SYNTHETIC, "p10_fleet_exp", "u")

    def _add_mff_rows(exp_group: str, tag: str, mff: Any) -> None:
        sel_id = mff.selected_package.package_id if mff.selected_package is not None else None
        for ev in mff.evaluated_packages:
            ok = ev.objective_key
            oc = ev.operational_costs
            records.append(
                {
                    "experiment_group": exp_group,
                    "synthetic_reserves_tag": tag,
                    "package_id": ev.package_id,
                    "description": ev.description,
                    "initial_units_count": ev.initial_units_count,
                    "reserve_pool_count": ev.reserve_pool_count,
                    "total_configured_units": ev.initial_units_count + ev.reserve_pool_count,
                    "reserves_mobilised_count": ev.reserves_mobilised_count,
                    "feasible_selected": ev.package_id == sel_id,
                    "pareto_optimal_among_evaluated": ev.pareto_optimal_among_evaluated,
                    "extinction_verified": ok.extinction_verified,
                    "terminal_status": ok.terminal_status.value,
                    "verified_status": ok.verified_status.value,
                    "burning_cells_final": ok.burning_cells_final,
                    "affected_area_ha": round(ok.affected_area_ha, 2),
                    "extinction_time_minutes": ok.extinction_time_minutes,
                    "total_estimated_cost": round(ok.total_estimated_cost, 2),
                    "personnel_hours": round(oc.personnel_hours, 3),
                    "apparatus_hours": round(oc.apparatus_hours, 3),
                    "water_consumed_litres": round(oc.water_consumed_litres, 1),
                    "water_replenished_litres": round(oc.water_replenished_litres, 1),
                    "mobilisation_cost": round(oc.mobilisation_cost, 2),
                    "travel_distance_m": round(oc.travel_distance_m, 1),
                    "overdeployment_waste_units": round(oc.overdeployment_waste_units, 3),
                    "optimality_scope": mff.optimality_scope,
                    "calibration_status": mff.calibration_status,
                }
            )

    def _safe_eval(exp_group: str, tag: str, ds_in: FirelineDataset, pkgs: tuple[FleetPackageSpec, ...], **kwargs: Any) -> None:
        try:
            mff = evaluate_minimum_feasible_fleet(ds_in, packages=pkgs, **kwargs)
            _add_mff_rows(exp_group, tag, mff)
        except Exception as exc:
            if failed_runs is not None:
                failed_runs.append(
                    {
                        "scenario_id": f"FLEET_EXP_{exp_group}",
                        "strategy": "F_Phase10_HCMAPC",
                        "seed": 20261219,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "note": f"Excluded package group {exp_group} due to runtime exception.",
                    }
                )

    # 1. WOODLAND_BASELINE Gate A progressive packages (1..12 units + 16-unit expanded pool, NO 4/8 cap!)
    sc_wb = cat.get_scenario_spec("WOODLAND_BASELINE")
    ds_wb = cat.get_dataset(sc_wb.dataset_id)
    bundle_12 = build_synthetic_reserve_catalogue(dataset=ds_wb)
    ds_wb12 = replace(ds_wb, logistics=bundle_12.logistics)
    res_ids_9 = tuple(p.resource_id for p in bundle_12.reserve_packages)
    wb_pkgs_12 = (
        FleetPackageSpec("wb_pkg_01_1_unit", bundle_12.initial_units[:1], (), 0, "1 initial GC, 0 reserves (total=1)"),
        FleetPackageSpec("wb_pkg_02_3_init_only", bundle_12.initial_units, (), 0, "2 GC + 1 E3, 0 reserves (total=3)"),
        FleetPackageSpec("wb_pkg_03_init3_plus_2res", bundle_12.initial_units, res_ids_9[:2], 2, "3 init + 2 reserves (total=5)"),
        FleetPackageSpec("wb_pkg_04_init3_plus_4res", bundle_12.initial_units, res_ids_9[:4], 4, "3 init + 4 reserves (total=7)"),
        FleetPackageSpec("wb_pkg_05_init3_plus_6res", bundle_12.initial_units, res_ids_9[:6], 6, "3 init + 6 reserves (total=9)"),
        FleetPackageSpec("wb_pkg_06_init3_plus_9res", bundle_12.initial_units, res_ids_9, 9, "3 init + 9 reserves (total=12, no 4/8 cap)"),
    )
    _safe_eval(
        "WOODLAND_GATE_A_1_TO_12_UNITS",
        "SYNTHETIC / UNCALIBRATED",
        ds_wb12,
        wb_pkgs_12,
        config=sc_wb.make_sim_config(horizon_steps=72),
        spread_model=sc_wb.make_spread_model(),
        hc_config=HcmapcConfig(checkpoint_step=12),
        **sc_wb.engine_kwargs(),
    )

    # 16-unit pool across 4 distinct East depots (no 4- or 8-unit ceiling)
    bundle_16 = build_synthetic_reserve_catalogue(
        dataset=ds_wb,
        depot_positions=[(8, 55), (55, 55), (16, 48), (48, 48)],
        initial_ground_crews=2,
        initial_type3_engines=2,
        reserve_ground_crews=4,
        reserve_type3_engines=3,
        reserve_type6_engines=3,
        reserve_water_tenders=2,
    )
    ds_wb16 = replace(ds_wb, logistics=bundle_16.logistics)
    res_ids_12 = tuple(p.resource_id for p in bundle_16.reserve_packages)
    _safe_eval(
        "WOODLAND_16_UNIT_NO_CAP_POOL",
        "SYNTHETIC / UNCALIBRATED",
        ds_wb16,
        (
            FleetPackageSpec("wb_pkg_07_init4_plus_12res", bundle_16.initial_units, res_ids_12, 12, "4 init + 12 reserves across 4 depots (total=16)"),
        ),
        config=sc_wb.make_sim_config(horizon_steps=72),
        spread_model=sc_wb.make_spread_model(),
        hc_config=HcmapcConfig(checkpoint_step=12),
        **sc_wb.engine_kwargs(),
    )

    # 2. Heterogeneous mix: Ground Crews, Type 3/6 Engines, Water Tenders, Specialist Team
    def _spec_team(rid: str, r: int, c: int) -> OperationalResourcePackage:
        crew = CrewSpec(
            f"crew_{rid}",
            personnel=(PersonnelSpec(f"pers_{rid}", headcount=10),),
            nominal_headcount=10,
            qualification_categories=("SPECIALIST_HOTSHOT_RAPID",),
            supported_task_categories=("HEAD_FIRE", "SPOT_INTERVENTION", "FLANK_CONTAINMENT"),
        )
        caps = CapabilityContract(
            suppression_capacity_units=120.0,
            suppression_rate_units_per_min=1.35,
            suppression_effectiveness=1.1,
            effective_range_cells=1,
            travel_speed_m_s=2.4,
            allow_water_traversal=False,
            max_traversable_slope_deg=40.0,
            max_fireline_intensity_kw_per_m=600.0,
            crew_size=10,
            supported_task_categories=("HEAD_FIRE", "SPOT_INTERVENTION", "FLANK_CONTAINMENT"),
            capability_provenance="SYNTHETIC_UNCALIBRATED_SPECIALIST_TEAM",
        )
        return OperationalResourcePackage(
            resource_id=rid,
            category=ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
            row=r,
            col=c,
            crew=crew,
            apparatus=None,
            capabilities=caps,
            cooldown_minutes=15.0,
            provenance=prov,
            operating_profile_provenance="SYNTHETIC_UNCALIBRATED_PHASE10_PRESET",
        )

    gc_pool = tuple(_make_synthetic_preset_package(f"MF_GC_{i}", "GROUND_CREW", 8 + i * 2, 5, provenance=prov) for i in range(4))
    e3_pool = tuple(_make_synthetic_preset_package(f"MF_E3_{i}", "TYPE_3_ENGINE", 10 + i * 3, 20, provenance=prov) for i in range(3))
    e6_pool = tuple(_make_synthetic_preset_package(f"MF_E6_{i}", "TYPE_6_ENGINE", 7 + i * 3, 21, provenance=prov) for i in range(2))
    wt_pool = tuple(_make_synthetic_preset_package(f"MF_WT_{i}", "WATER_TENDER", 22, 10 + i * 4, provenance=prov) for i in range(2))
    sp_pool = tuple(_spec_team(f"MF_SP_{i}", 18, 8 + i * 4) for i in range(2))

    ds_het = _synth_dataset(
        26, 26, wind_speed_m_s=6.5, fuel_kg_m2=2.1, moisture_pct=10.0, horizon_steps=22
    )
    tl_het = _causal_observed_timeline(ds_het)
    igns_het = [IgnitionEvent("hm1", 12, 12, 0), IgnitionEvent("hm2", 14, 13, 0)]
    het_pkgs = (
        FleetPackageSpec("het_01_crews_only_4", gc_pool[:4], (), 0, "4 Ground Crews only"),
        FleetPackageSpec("het_02_engines_only_3", e3_pool[:2] + e6_pool[:1], (), 0, "2 Type 3 + 1 Type 6 Engines"),
        FleetPackageSpec("het_03_mixed_5", gc_pool[:2] + e3_pool[:1] + e6_pool[:1] + wt_pool[:1], (), 0, "2 GC + 1 E3 + 1 E6 + 1 WT"),
        FleetPackageSpec("het_04_specialist_6", gc_pool[:2] + sp_pool[:1] + e3_pool[:1] + e6_pool[:1] + wt_pool[:1], (), 0, "2 GC + 1 Specialist + 1 E3 + 1 E6 + 1 WT"),
        FleetPackageSpec("het_05_large_11", gc_pool[:3] + sp_pool[:2] + e3_pool[:2] + e6_pool[:2] + wt_pool[:2], (), 0, "3 GC + 2 Specialist + 2 E3 + 2 E6 + 2 WT (total=11)"),
    )
    _safe_eval(
        "HETEROGENEOUS_CREWS_ENGINES_TENDERS_SPECIALISTS",
        "SYNTHETIC / UNCALIBRATED",
        ds_het,
        het_pkgs,
        config=SimulationConfig(seed=20261219, horizon_steps=22, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
        ignitions=igns_het,
        hc_config=HcmapcConfig(checkpoint_step=3),
        weather_timeline=tl_het,
    )

    # 3. Mobilisation timing & initial staging sensitivity (WOODLAND_BASELINE, H=72, cp=12)
    for delay_min in (5.0, 15.0, 30.0):
        b_del = build_synthetic_reserve_catalogue(
            dataset=ds_wb,
            depot_mobilisation_delay_minutes=delay_min,
            initial_ground_crews=2,
            initial_type3_engines=1,
            reserve_ground_crews=2,
            reserve_type3_engines=2,
            reserve_type6_engines=2,
            reserve_water_tenders=1,
        )
        ds_del = replace(ds_wb, logistics=b_del.logistics)
        r_ids = tuple(p.resource_id for p in b_del.reserve_packages)
        _safe_eval(
            "MOBILISATION_TIMING_DELAY_SWEEP",
            "SYNTHETIC / UNCALIBRATED",
            ds_del,
            (
                FleetPackageSpec(
                    f"timing_delay_{int(delay_min)}m_cap4",
                    b_del.initial_units,
                    r_ids[:4],
                    4,
                    f"Mobilisation delay={delay_min:.0f}m, 3 init + 4 reserves",
                ),
            ),
            config=sc_wb.make_sim_config(horizon_steps=72),
            spread_model=sc_wb.make_spread_model(),
            hc_config=HcmapcConfig(checkpoint_step=12),
            **sc_wb.engine_kwargs(),
        )

    # Initial staging sweep: proximate East vs default distant East vs water-split West/East
    u_prox = (
        _make_synthetic_preset_package("STG_PROX_GC1", "GROUND_CREW", 27, 30, provenance=prov),
        _make_synthetic_preset_package("STG_PROX_E31", "TYPE_3_ENGINE", 27, 32, provenance=prov),
        _make_synthetic_preset_package("STG_PROX_E61", "TYPE_6_ENGINE", 34, 32, provenance=prov),
    )
    u_split = (
        _make_synthetic_preset_package("STG_WEST_GC1", "GROUND_CREW", 30, 6, provenance=prov),
        _make_synthetic_preset_package("STG_WEST_E31", "TYPE_3_ENGINE", 20, 6, provenance=prov),
        _make_synthetic_preset_package("STG_EAST_E31", "TYPE_3_ENGINE", 10, 50, provenance=prov),
    )
    _safe_eval(
        "INITIAL_STAGING_GEOMETRY_SWEEP",
        "SYNTHETIC / UNCALIBRATED",
        ds_wb,
        (
            FleetPackageSpec("staging_proximate_east_3", u_prox, (), 0, "Proximate East staging (3 units, 0 reserves)"),
            FleetPackageSpec("staging_water_split_west_east_3", u_split, (), 0, "Water-split staging (2 West isolated + 1 East, 0 reserves)"),
        ),
        config=sc_wb.make_sim_config(horizon_steps=72),
        spread_model=sc_wb.make_spread_model(),
        hc_config=HcmapcConfig(checkpoint_step=12),
        **sc_wb.engine_kwargs(),
    )

    # 4. Real Ooty finite inventory infeasibility check (zero fabricated depots!)
    sc_ooty = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds_ooty = cat.get_dataset(sc_ooty.dataset_id)
    u_tiny = _make_synthetic_preset_package("OOTY_TINY_GC", "GROUND_CREW", 42, 11, provenance=prov)
    _safe_eval(
        "REAL_OOTY_FINITE_INFEASIBILITY",
        "REAL_OOTY_MASK_ZERO_FABRICATED_DEPOTS",
        ds_ooty,
        (
            FleetPackageSpec("ooty_1_tiny_crew_zero_depots", (u_tiny,), (), 0, "Real Ooty 1 crew, zero fabricated depots"),
        ),
        config=sc_ooty.make_sim_config(horizon_steps=16),
        spread_model=sc_ooty.make_spread_model(),
        ignitions=[IgnitionEvent("ooty_ig", 42, 8, 0)],
        hc_config=HcmapcConfig(checkpoint_step=4),
    )

    return records


# ---------------------------------------------------------------------------
# Computational Profiling & Fleet-Size Scaling (§15.5)
# ---------------------------------------------------------------------------


def _profile_workload(label: str, fn: Any) -> dict[str, Any]:
    # Warm-up run excluded from CPU/memory measurements
    _ = fn()

    # Pass 1: clean CPU profiling without tracemalloc distortion
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    fn()
    pr.disable()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Pass 2: clean memory profiling without cProfile distortion
    tracemalloc.start(1)
    fn()
    cur_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ps = pstats.Stats(pr, stream=io.StringIO())
    stage_tottime_ms: dict[str, float] = {
        "prediction": 0.0,
        "coordination": 0.0,
        "replanning": 0.0,
        "pathfinding": 0.0,
        "simulation_engine": 0.0,
    }
    stage_cumtime_ms: dict[str, float] = dict(stage_tottime_ms)
    top_funcs: list[dict[str, Any]] = []

    for func, stat in ps.stats.items():
        filename, lineno, funcname = func
        _, nc, tt, ct, _ = stat
        fname = Path(filename).name
        tt_ms = tt * 1000.0
        ct_ms = ct * 1000.0
        if fname in ("predictive_fire.py", "spotting.py"):
            stage_tottime_ms["prediction"] += tt_ms
        elif fname in (
            "hcmapc.py",
            "extinction_coordinator.py",
            "operational_tasks.py",
            "resource_assignment.py",
            "logistics_scheduler.py",
            "dynamic_fleet.py",
        ):
            stage_tottime_ms["coordination"] += tt_ms
        elif fname in ("rolling_horizon.py", "candidate_gen.py", "evaluator.py", "strategic.py"):
            stage_tottime_ms["replanning"] += tt_ms
        elif fname in ("pathfinding.py", "traversability.py", "movement.py", "targets.py"):
            stage_tottime_ms["pathfinding"] += tt_ms
        elif fname in ("engine.py", "spread_physics.py", "spread_baseline.py", "fuel.py", "controller.py", "suppression.py"):
            stage_tottime_ms["simulation_engine"] += tt_ms

        # Capture top-level entry cumtime per category
        if fname == "predictive_fire.py" and funcname == "predict_fire_evolution":
            stage_cumtime_ms["prediction"] += ct_ms
        elif fname == "hcmapc.py" and funcname == "decision_policy":
            stage_cumtime_ms["coordination"] += ct_ms
        elif fname in ("rolling_horizon.py", "strategic.py") and funcname in ("run_rolling_horizon", "assess_strategic_containment"):
            stage_cumtime_ms["replanning"] += ct_ms
        elif fname in ("pathfinding.py", "traversability.py") and funcname in ("compute_single_source_routes", "get_cached_static_dijkstra_map"):
            stage_cumtime_ms["pathfinding"] += ct_ms
        elif fname == "engine.py" and funcname == "_execute_single_interval":
            stage_cumtime_ms["simulation_engine"] += ct_ms

        top_funcs.append(
            {
                "func": f"{fname}:{lineno}:{funcname}",
                "ncalls": int(nc),
                "tottime_ms": round(tt_ms, 2),
                "cumtime_ms": round(ct_ms, 2),
            }
        )
    top_funcs.sort(key=lambda x: -x["cumtime_ms"])
    return {
        "label": label,
        "wall_time_ms": round(wall_ms, 1),
        "tracemalloc_current_kib": round(cur_b / 1024.0, 1),
        "tracemalloc_peak_kib": round(peak_b / 1024.0, 1),
        "stage_tottime_ms": {k: round(v, 2) for k, v in stage_tottime_ms.items()},
        "stage_entry_cumtime_ms": {k: round(v, 2) for k, v in stage_cumtime_ms.items()},
        "top_cumulative": top_funcs[:12],
    }


def _run_profiling_and_scaling(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    sc_wb = cat.get_scenario_spec("WOODLAND_BASELINE")
    ds_base = cat.get_dataset(sc_wb.dataset_id)
    bundle = build_synthetic_reserve_catalogue(dataset=ds_base)
    ds_res = replace(ds_base, logistics=bundle.logistics)
    kw = sc_wb.engine_kwargs()

    cp12 = capture_simulation_checkpoint(
        ds_res,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=sc_wb.make_sim_config(seed=20261219, horizon_steps=72),
        spread_model=sc_wb.make_spread_model(),
        units=bundle.initial_units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **kw,
    )
    while cp12.next_step_index < 12:
        cp12 = advance_checkpoint_one_step(cp12, ds_res, override_dispatch_policy=HoldIdleDispatchPolicy())

    workloads = [
        _profile_workload(
            "WOODLAND_BASELINE_H72_F_HCMAPC",
            lambda: run_hcmapc_horizon(
                ds_res,
                initial_checkpoint=cp12,
                hc_config=HcmapcConfig(checkpoint_step=12),
            ),
        ),
        _profile_workload(
            "WOODLAND_BASELINE_H72_D_WindTriggered_RH",
            lambda: run_operational_horizon(
                ds_res,
                checkpoint=cp12,
                target_horizon_steps=72,
                rolling_config=RollingHorizonConfig(
                    lookahead_steps=6,
                    replan_interval_steps=6,
                    strategic_layer_enabled=True,
                    separate_baseline_anchors=True,
                    candidate_gen_config=CandidateGenConfig(max_candidates=6),
                    error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
                ),
            ),
        ),
    ]

    # Third workload: MULTI_FRONT_H20_F_HCMAPC
    mf_units = tuple(_pkg(f"MF_P{i}", 12, 6 + i * 3, speed=4.2, cap=90.0, rate=2.4) for i in range(4))
    ds_mf = _synth_dataset(
        26, 26, wind_speed_m_s=6.5, fuel_kg_m2=2.2, moisture_pct=10.0, units=mf_units, horizon_steps=20
    )
    tl_mf = _causal_observed_timeline(ds_mf)
    igns_mf = [IgnitionEvent("mfp1", 5, 12, 0), IgnitionEvent("mfp2", 18, 12, 0), IgnitionEvent("mfp3", 12, 20, 0)]
    workloads.append(
        _profile_workload(
            "MULTI_FRONT_H20_F_HCMAPC",
            lambda: run_hcmapc_horizon(
                ds_mf,
                config=SimulationConfig(seed=20261219, horizon_steps=20, enable_agents=True),
                spread_model=PhysicsInformedSpreadModel(),
                ignitions=igns_mf,
                hc_config=HcmapcConfig(checkpoint_step=3),
                weather_timeline=tl_mf,
            ),
        )
    )

    # Fleet-size scaling sweep: U = 2, 4, 8, 12, 16 on 32x32 H=20
    prov = LayerProvenance(ProvenanceKind.SYNTHETIC, "p10_scale", "u")
    ds_sc = _synth_dataset(32, 32, wind_speed_m_s=5.5, fuel_kg_m2=1.9, moisture_pct=11.0, horizon_steps=20)
    tl_sc = _causal_observed_timeline(ds_sc)
    igns_sc = [IgnitionEvent("sc1", 16, 16, 0), IgnitionEvent("sc2", 16, 17, 0)]
    scaling_rows: list[dict[str, Any]] = []
    for u_cnt in (2, 4, 8, 12, 16):
        u_list = tuple(
            _make_synthetic_preset_package(
                f"SC_U_{i:02d}",
                ("GROUND_CREW", "TYPE_3_ENGINE", "TYPE_6_ENGINE")[i % 3],
                4 + (i // 4) * 6,
                4 + (i % 4) * 6,
                provenance=prov,
            )
            for i in range(u_cnt)
        )
        # Warm-up
        _ = run_hcmapc_horizon(
            ds_sc,
            config=SimulationConfig(seed=20261219, horizon_steps=20, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            ignitions=igns_sc,
            units=u_list,
            hc_config=HcmapcConfig(checkpoint_step=2),
            weather_timeline=tl_sc,
        )
        times_ms: list[float] = []
        for _rep in range(2):
            t0 = time.perf_counter()
            res_u = run_hcmapc_horizon(
                ds_sc,
                config=SimulationConfig(seed=20261219, horizon_steps=20, enable_agents=True),
                spread_model=PhysicsInformedSpreadModel(),
                ignitions=igns_sc,
                units=u_list,
                hc_config=HcmapcConfig(checkpoint_step=2),
                weather_timeline=tl_sc,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        tracemalloc.start(1)
        _ = run_hcmapc_horizon(
            ds_sc,
            config=SimulationConfig(seed=20261219, horizon_steps=20, enable_agents=True),
            spread_model=PhysicsInformedSpreadModel(),
            ignitions=igns_sc,
            units=u_list,
            hc_config=HcmapcConfig(checkpoint_step=2),
            weather_timeline=tl_sc,
        )
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        scaling_rows.append(
            {
                "fleet_size_units": u_cnt,
                "wall_time_ms_median": round(float(np.median(times_ms)), 1),
                "wall_time_ms_min": round(float(np.min(times_ms)), 1),
                "wall_time_ms_max": round(float(np.max(times_ms)), 1),
                "tracemalloc_peak_kib": round(peak_b / 1024.0, 1),
                "steps_executed": len(res_u.step_traces),
                "extinction_verified": bool(res_u.extinction_verified),
            }
        )

    return {
        "workloads": workloads,
        "fleet_size_scaling": scaling_rows,
    }


# ---------------------------------------------------------------------------
# Paired Statistical Summaries (§17)
# ---------------------------------------------------------------------------


def _bootstrap_ci(
    vals: np.ndarray, *, seed: int = BOOTSTRAP_SEED, n_boot: int = BOOTSTRAP_RESAMPLES
) -> list[float] | None:
    n = len(vals)
    if n < 1:
        return None
    if n == 1 or float(np.std(vals, ddof=0)) == 0.0:
        m = round(float(np.mean(vals)), 4)
        return [m, m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _t_ci(vals: np.ndarray) -> list[float] | None:
    n = len(vals)
    if n < 2:
        return None
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    if sd == 0.0:
        m = round(mean, 4)
        return [m, m]
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return [round(mean - t_crit * se, 4), round(mean + t_crit * se, 4)]


def _dist_stats(vals: list[float], *, seed_offset: int = 0) -> dict[str, Any]:
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "iqr": None,
            "ci95_boot": None,
            "ci95_t": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    return {
        "n": int(n),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(sd, 4),
        "iqr": round(iqr, 4),
        "ci95_boot": _bootstrap_ci(arr, seed=BOOTSTRAP_SEED + seed_offset),
        "ci95_t": _t_ci(arr),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _paired_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    lower_is_better: bool = True,
    seed_offset: int = 0,
) -> dict[str, Any]:
    n = len(vals_a)
    deltas = vals_a - vals_b
    if lower_is_better:
        wins = int(np.sum(deltas < -1e-12))
        ties = int(np.sum(np.abs(deltas) <= 1e-12))
        losses = int(np.sum(deltas > 1e-12))
    else:
        wins = int(np.sum(deltas > 1e-12))
        ties = int(np.sum(np.abs(deltas) <= 1e-12))
        losses = int(np.sum(deltas < -1e-12))

    mean_d = float(np.mean(deltas))
    med_d = float(np.median(deltas))
    std_d = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
    iqr_d = float(np.percentile(deltas, 75) - np.percentile(deltas, 25))

    if n > 1 and std_d > 1e-12:
        cohens_dz: float | None = round(mean_d / std_d, 4)
        cohens_dz_note = "COMPUTED"
    elif abs(mean_d) <= 1e-12:
        cohens_dz = 0.0
        cohens_dz_note = "ZERO_DELTA_IDENTICAL"
    else:
        cohens_dz = None
        cohens_dz_note = "ZERO_DELTA_VARIANCE_DETERMINISTIC"

    decided = wins + losses
    rank_biserial = round((wins - losses) / decided, 4) if decided > 0 else 0.0

    nonzero = deltas[np.abs(deltas) > 1e-12]
    if len(nonzero) == 0:
        w_stat: float | None = 0.0
        w_p: float | None = 1.0
        w_note = "ALL_ZERO_DIFFERENCES"
    else:
        res = scipy_stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
        w_stat = round(float(res.statistic), 4)
        w_p = round(float(res.pvalue), 6)
        w_note = "UNDERPOWERED_N_LT_6" if n < 6 else "EXACT_OR_ASYMPTOTIC_VALID"

    return {
        "n_paired": int(n),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "delta_mean": round(mean_d, 4),
        "delta_median": round(med_d, 4),
        "delta_std": round(std_d, 4),
        "delta_iqr": round(iqr_d, 4),
        "ci95_boot": _bootstrap_ci(deltas, seed=BOOTSTRAP_SEED + seed_offset),
        "ci95_t": _t_ci(deltas),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "wilcoxon_note": w_note,
        "cohens_dz": cohens_dz,
        "cohens_dz_note": cohens_dz_note,
        "rank_biserial_r": rank_biserial,
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_strat.setdefault(r["strategy"], []).append(r)

    strat_summary: dict[str, Any] = {}
    for idx, st in enumerate(STRATEGIES):
        sub = by_strat.get(st, [])
        if not sub:
            continue
        n = len(sub)
        ext_times = [float(x["time_to_extinction_min"]) for x in sub if x.get("time_to_extinction_min") is not None]
        cont_times = [float(x["time_to_containment_min"]) for x in sub if x.get("time_to_containment_min") is not None]
        wat_cons = [float(x["water_consumed_litres"]) for x in sub if x.get("water_consumed_litres") is not None]
        wat_rep = [float(x["water_replenished_litres"]) for x in sub if x.get("water_replenished_litres") is not None]
        cost_ext = [float(x["cost_per_extinguished_incident"]) for x in sub if x.get("cost_per_extinguished_incident") is not None]
        strat_summary[st] = {
            "label": STRATEGY_LABELS.get(st, st),
            "n": n,
            "affected_area_ha": _dist_stats([float(x["affected_area_ha"]) for x in sub], seed_offset=idx * 20 + 1),
            "burned_area_ha": _dist_stats([float(x["burned_area_ha"]) for x in sub], seed_offset=idx * 20 + 2),
            "remaining_burning_ha": _dist_stats([float(x["remaining_burning_ha"]) for x in sub], seed_offset=idx * 20 + 3),
            "uncontrolled_spread_ha": _dist_stats([float(x["uncontrolled_spread_ha"]) for x in sub], seed_offset=idx * 20 + 4),
            "verified_extinction_rate": round(sum(float(x["verified_extinction_rate"]) for x in sub) / n, 4),
            "containment_rate": round(sum(float(x["containment_rate"]) for x in sub) / n, 4),
            "time_to_extinction_min": _dist_stats(ext_times, seed_offset=idx * 20 + 5),
            "time_to_containment_min": _dist_stats(cont_times, seed_offset=idx * 20 + 6),
            "total_estimated_cost": _dist_stats([float(x["total_estimated_cost"]) for x in sub], seed_offset=idx * 20 + 7),
            "cost_per_extinguished_incident": _dist_stats(cost_ext, seed_offset=idx * 20 + 8),
            "personnel_hours": _dist_stats([float(x["personnel_hours"]) for x in sub], seed_offset=idx * 20 + 9),
            "apparatus_hours": _dist_stats([float(x["apparatus_hours"]) for x in sub], seed_offset=idx * 20 + 10),
            "water_consumed_litres": _dist_stats(wat_cons, seed_offset=idx * 20 + 11),
            "water_replenished_litres": _dist_stats(wat_rep, seed_offset=idx * 20 + 12),
            "travel_distance_m": _dist_stats([float(x["travel_distance_m"]) for x in sub], seed_offset=idx * 20 + 13),
            "wasted_capacity_units": _dist_stats([float(x["wasted_capacity_units"]) for x in sub], seed_offset=idx * 20 + 14),
            "wall_time_ms": _dist_stats([float(x["wall_time_ms"]) for x in sub], seed_offset=idx * 20 + 15),
            "terminal_status_distribution": dict(sorted(Counter(x["terminal_status"] for x in sub).items())),
        }

    paired_out: dict[str, Any] = {}
    for p_idx, (st_a, st_b) in enumerate(COMPARISON_PAIRS):
        map_a = {(r["scenario_id"], r["horizon_mode"], r["seed"]): r for r in by_strat.get(st_a, [])}
        map_b = {(r["scenario_id"], r["horizon_mode"], r["seed"]): r for r in by_strat.get(st_b, [])}
        common = sorted(set(map_a) & set(map_b))
        if not common:
            continue
        pk = f"{st_a}__vs__{st_b}"
        paired_out[pk] = {}
        for m_idx, (metric, lower_better) in enumerate(
            (
                ("affected_area_ha", True),
                ("burned_area_ha", True),
                ("remaining_burning_ha", True),
                ("uncontrolled_spread_ha", True),
                ("verified_extinction_rate", False),
                ("total_estimated_cost", True),
                ("travel_distance_m", True),
                ("wall_time_ms", True),
            )
        ):
            va = np.array([float(map_a[k][metric]) for k in common], dtype=float)
            vb = np.array([float(map_b[k][metric]) for k in common], dtype=float)
            paired_out[pk][metric] = _paired_stats(
                va, vb, lower_is_better=lower_better, seed_offset=p_idx * 20 + m_idx
            )
    return {"strategies": strat_summary, "paired_comparisons": paired_out}


# ---------------------------------------------------------------------------
# Report Generator -> docs/PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md
# ---------------------------------------------------------------------------


def _render_report(
    summary_doc: dict[str, Any],
    fleet_rows: list[dict[str, Any]],
    perf_doc: dict[str, Any],
    meta_doc: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# FIRELINE Phase 10 Dynamic Multi-Agent Extinction — Benchmark & Statistical Validation Report",
        "",
        f"- **Generated UTC:** `{meta_doc['generated_utc']}` | **Python:** `{meta_doc['python_version']}`",
        f"- **Total Evaluated Runs:** **{meta_doc['total_rows']}** across **{len(summary_doc['blocks'])}** scenarios × **6** policy arms | **Total Wall Runtime:** **{meta_doc['total_wall_s']:.2f} s**",
        f"- **Calibration & Provenance Status:** `{meta_doc['calibration_status']}` (`protected_region_vuln_exposure: UNAVAILABLE`). All scenarios using synthetic staging depots, water sources, or literature-grounded apparatus presets are explicitly tagged **`SYNTHETIC / UNCALIBRATED`**. Real Ooty (`real_ooty_public_v1`) uses measured Copernicus DEM / ESA WorldCover 2021 masks with explicit uncalibrated dry-season fuel/weather and **zero fabricated depots**.",
        "",
        "> **Scientific Honesty & Inference Discipline:**",
        "> 1. Paired stochastic comparisons (`STOCHASTIC_HIGH_WIND_CRN`, `n=15`: `5 DEV + 10 HELD_OUT`) use `StochasticNeighborBaselineSpread` with `step_indexed_crn=True`. Because this spread model is isotropic, **it cannot prove directional wind adaptation**; directional wind adaptation is evaluated separately on `WIND_REVERSAL_180DEG` and `HIGH_WIND_SPREAD_H72` using `PhysicsInformedSpreadModel`.",
        "> 2. Deterministic physics blocks (`PhysicsInformedSpreadModel`) exhibit zero seed-to-seed variance across identical checkpoints (`std=0.0`); Cohen's `d_z` is honestly reported as `ZERO_DELTA_VARIANCE_DETERMINISTIC` and Wilcoxon tests at `n < 6` are flagged `UNDERPOWERED_N_LT_6`.",
        "> 3. Fleet-size optimization (`evaluate_minimum_feasible_fleet`) reports the **minimum-cost feasible configuration among evaluated discrete alternatives** (`MINIMUM_COST_FEASIBLE_AMONG_EVALUATED_ALTERNATIVES_NOT_GLOBAL_OPTIMALITY_PROOF`), never claiming global optimality.",
        "",
        "---",
        "",
        "## 1. Gate A & Multi-Scenario Comparison Table (6 Policy Arms)",
        "",
        "| Scenario (`tag`, `n`) | Arm | Ext Rate | Cont Rate | Aff Area (ha) | Burned (ha) | Rem Burn (ha) | Ext Time (m) | Total Cost | Water Cons/Repl (L) | Wall ms (Med) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for blk_id, blk in summary_doc["blocks"].items():
        tag = blk["synthetic_reserves_tag"]
        n_arm = blk["n_per_arm"]
        for st in STRATEGIES:
            sm = blk["strategies"].get(st)
            if not sm:
                continue
            ext_t = sm["time_to_extinction_min"]["mean"]
            ext_s = f"{ext_t:.1f}" if ext_t is not None else "—"
            wc = sm["water_consumed_litres"]["mean"]
            wr = sm["water_replenished_litres"]["mean"]
            wat_s = f"{wc:.0f}/{wr:.0f}" if (wc is not None and wr is not None) else "UNTRACKED"
            lines.append(
                f"| `{blk_id}` (`{tag}`, n={n_arm}) | `{st}` | {sm['verified_extinction_rate']:.2f} | "
                f"{sm['containment_rate']:.2f} | {sm['affected_area_ha']['mean']:.2f} | "
                f"{sm['burned_area_ha']['mean']:.2f} | {sm['remaining_burning_ha']['mean']:.2f} | "
                f"{ext_s} | {sm['total_estimated_cost']['mean']:.1f} | {wat_s} | {sm['wall_time_ms']['median']:.1f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Paired Statistical Summaries (`F_Phase10_HCMAPC` vs Baselines, Dev vs Held-Out & Stochastic CRN)",
            "",
            "| Stratum / Block | Pair (`F vs Baseline`) | Metric | n | W/T/L | ΔMean (95% Boot CI) | 95% t-CI | ΔMed (IQR) | Wilcoxon p (Note) | Cohen's d_z | Rank-Biserial r |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|---:|",
        ]
    )
    for stratum_name in (
        "STOCHASTIC_HIGH_WIND_CRN_ALL",
        "STOCHASTIC_HIGH_WIND_CRN_DEV",
        "STOCHASTIC_HIGH_WIND_CRN_HELD_OUT",
        "POOLED_DEV_ALL_SCENARIOS",
        "POOLED_HELD_OUT_ALL_SCENARIOS",
        "POOLED_ALL_SCENARIOS",
    ):
        blk = summary_doc["strata"].get(stratum_name, {})
        pcs = blk.get("paired_comparisons", {})
        for pk in (
            "F_Phase10_HCMAPC__vs__A_NoIntervention",
            "F_Phase10_HCMAPC__vs__B_NearestFeasible_Static",
            "F_Phase10_HCMAPC__vs__C_Fixed_RH",
            "F_Phase10_HCMAPC__vs__D_WindTriggered_RH",
            "F_Phase10_HCMAPC__vs__E_Phase7_Adaptive",
        ):
            for metric in ("affected_area_ha", "verified_extinction_rate", "total_estimated_cost"):
                st = pcs.get(pk, {}).get(metric)
                if not st:
                    continue
                bci = st["ci95_boot"]
                tci = st["ci95_t"]
                bci_s = f"[{bci[0]:.2f}, {bci[1]:.2f}]" if bci else "NA"
                tci_s = f"[{tci[0]:.2f}, {tci[1]:.2f}]" if tci else "NA"
                dz_s = f"{st['cohens_dz']:.3f}" if st["cohens_dz"] is not None else st["cohens_dz_note"]
                lines.append(
                    f"| `{stratum_name}` | `{pk}` | `{metric}` | {st['n_paired']} | "
                    f"{st['wins']}/{st['ties']}/{st['losses']} | {st['delta_mean']:+.2f} {bci_s} | {tci_s} | "
                    f"{st['delta_median']:+.2f} ({st['delta_iqr']:.2f}) | {st['wilcoxon_p']:.6f} ({st['wilcoxon_note']}) | "
                    f"{dz_s} | {st['rank_biserial_r']:+.3f} |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Fleet-Size & Minimal Package Experiments (§15.3, No 4/8-Unit Ceiling)",
            "",
            "| Group | Package ID | Init/Res/Total | Mob | Selected | Pareto | Ext Verified | Status | Aff (ha) | Ext Time (m) | Total Cost | Personnel/Apparatus (h) | Water Cons (L) |",
            "|---|---|---:|---:|:---:|:---:|:---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for fr in fleet_rows:
        et = f"{fr['extinction_time_minutes']:.1f}" if fr["extinction_time_minutes"] is not None else "—"
        wc_f = f"{fr['water_consumed_litres']:.0f}" if fr["water_consumed_litres"] is not None else "—"
        lines.append(
            f"| `{fr['experiment_group']}` | `{fr['package_id']}` | "
            f"{fr['initial_units_count']}/{fr['reserve_pool_count']}/{fr['total_configured_units']} | "
            f"{fr['reserves_mobilised_count']} | {'YES' if fr['feasible_selected'] else 'no'} | "
            f"{'YES' if fr['pareto_optimal_among_evaluated'] else 'no'} | "
            f"{'YES' if fr['extinction_verified'] else 'NO'} | `{fr['terminal_status']}` | "
            f"{fr['affected_area_ha']:.1f} | {et} | {fr['total_estimated_cost']:.1f} | "
            f"{fr['personnel_hours']:.2f}/{fr['apparatus_hours']:.2f} | {wc_f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Causal Audits, Water-Barrier Isolation & Progressive Mobilisation Verification",
            "",
            f"- **Delayed Detection (`detection_delay_steps=6`):** `{json.dumps(meta_doc['causal_detection_audit'])}`",
            f"- **Water-Barrier Crossing Exclusion (`col=11`):** `{json.dumps(meta_doc['water_barrier_audit'])}`",
            f"- **OnlineProgressiveMobiliser Audit:** `{json.dumps(meta_doc['progressive_mobilisation_audit'])}`",
            "",
            "---",
            "",
            "## 5. Computational Performance (`cProfile`, `tracemalloc`, Fleet Scaling U=2..16)",
            "",
            "| Workload | Wall Time (ms) | `tracemalloc` Current / Peak (KiB) | `prediction` ms | `coordination` ms | `replanning` ms | `pathfinding` ms | `sim_engine` ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for w in perf_doc["workloads"]:
        st = w["stage_tottime_ms"]
        lines.append(
            f"| `{w['label']}` | {w['wall_time_ms']:.1f} | {w['tracemalloc_current_kib']:.1f} / {w['tracemalloc_peak_kib']:.1f} | "
            f"{st['prediction']:.1f} | {st['coordination']:.1f} | {st['replanning']:.1f} | {st['pathfinding']:.1f} | {st['simulation_engine']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### Fleet-Size Scaling (`32×32`, `H=20`, `F_Phase10_HCMAPC`, U=2..16)",
            "",
            "| Fleet Size (Units) | Wall Median (ms) | Min / Max (ms) | `tracemalloc` Peak (KiB) | Steps Executed | Extinction Verified |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for sc in perf_doc["fleet_size_scaling"]:
        lines.append(
            f"| {sc['fleet_size_units']} | {sc['wall_time_ms_median']:.1f} | "
            f"{sc['wall_time_ms_min']:.1f} / {sc['wall_time_ms_max']:.1f} | {sc['tracemalloc_peak_kib']:.1f} | "
            f"{sc['steps_executed']} | {'YES' if sc['extinction_verified'] else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Honest Failures, Excluded Runs & Scientific Limitations",
            "",
        ]
    )
    if meta_doc["failed_excluded_runs"]:
        for fr in meta_doc["failed_excluded_runs"]:
            lines.append(
                f"- **Failed/Excluded Probe (`{fr['scenario_id']}`, `{fr['strategy']}`, seed={fr['seed']}):** "
                f"`{fr['error_type']}: {fr['error_message']}` — {fr['note']}"
            )
    lines.extend(
        [
            "- **`TERRAIN_BOUNDARIES_H72` (`real_ooty_public_v1`):** `F_Phase10_HCMAPC` terminates at `HORIZON_REACHED` (`403.0 ha` affected) whereas `D_WindTriggered_RH` and `E_Phase7_Adaptive` extinguish (`291.0` / `263.0 ha`). Under `phase10_terrain_physics=True`, ground/engine slope & intensity safety constraints + fatigue tracking restrict direct attack on steep Ooty DEM cells when zero synthetic depots or aerial assets are fabricated (`REAL_OOTY_PUBLIC` strict non-fabrication policy).",
            "- **`HIGH_WIND_SPREAD_H72` (legacy `U01..U04`):** Because 54.3% of legacy capacity (`U01`, `U03`) is water-isolated West and `HIGH_WIND_SPREAD + synthetic_bundle` hits an engagement-cell occupancy conflict (`SYN_RES_GC_01` vs `SYN_RES_GC_03` at `(21, 31)`), legacy units cannot contain the wind-driven fire within `H=72` (`HORIZON_REACHED`).",
            "- **Uncalibrated Parameters:** Spread rates, fuel/moisture curves, `litres_per_suppression_unit = 50.0`, personnel/apparatus hourly rates, and depot mobilisation delays are **SYNTHETIC / UNCALIBRATED** and must not be represented as operational field predictions for Ooty/Nilgiris.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-only", action="store_true", help="Recompute stats and markdown report from existing CSVs.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    PHASE10_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_csv = PHASE10_DIR / "per_seed_results.csv"
    fleet_csv = PHASE10_DIR / "fleet_size_experiments.csv"
    stats_json = PHASE10_DIR / "paired_statistical_summary.json"
    perf_json = PHASE10_DIR / "performance_profile.json"
    meta_json = PHASE10_DIR / "metadata.json"

    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()

    failed_excluded_runs: list[dict[str, Any]] = []
    causal_audit: dict[str, Any] = {}
    prog_audit: dict[str, Any] = {}
    wb_audit: dict[str, Any] = {}

    if args.recompute_only and per_seed_csv.exists() and fleet_csv.exists() and perf_json.exists() and meta_json.exists():
        df_p = pd.read_csv(per_seed_csv)
        all_rows = df_p.where(pd.notna(df_p), None).to_dict(orient="records")
        df_f = pd.read_csv(fleet_csv)
        fleet_rows = df_f.where(pd.notna(df_f), None).to_dict(orient="records")
        perf_doc = json.loads(perf_json.read_text(encoding="utf-8"))
        prev_meta = json.loads(meta_json.read_text(encoding="utf-8"))
        failed_excluded_runs = prev_meta.get("failed_excluded_runs", [])
        causal_audit = prev_meta.get("causal_detection_audit", {})
        prog_audit = prev_meta.get("progressive_mobilisation_audit", {})
        wb_audit = prev_meta.get("water_barrier_audit", {})
        sim_wall_s = float(prev_meta.get("simulation_wall_s", 0.0))
    else:
        all_rows: list[dict[str, Any]] = []
        stage_timings_s: dict[str, float] = {}

        def _run_stage(name: str, fn: Any) -> Any:
            print(f"[phase10_bench] Running {name}...", flush=True)
            t0 = time.perf_counter()
            res = fn()
            dt = time.perf_counter() - t0
            stage_timings_s[name] = round(dt, 2)
            print(f"[phase10_bench]   Done {name} in {dt:.1f}s", flush=True)
            return res

        all_rows.extend(_run_stage("WOODLAND_BASELINE_H72_GATE_A", lambda: _run_woodland_gate_a(cat)))
        all_rows.extend(_run_stage("WOODLAND_BASELINE_EXTENDED_H108", lambda: _run_woodland_extended(cat)))
        all_rows.extend(_run_stage("HIGH_WIND_SPREAD_H72", lambda: _run_high_wind_spread(cat, failed_excluded_runs)))
        all_rows.extend(_run_stage("TERRAIN_BOUNDARIES_H72", lambda: _run_terrain_boundaries(cat)))
        all_rows.extend(_run_stage("RESOURCE_CONTAINMENT_H72", lambda: _run_resource_containment(cat)))
        all_rows.extend(_run_stage("WIND_REVERSAL_180DEG", lambda: _run_wind_reversal_180deg(cat)))
        all_rows.extend(_run_stage("STOCHASTIC_HIGH_WIND_CRN", _run_stochastic_high_wind_crn))
        all_rows.extend(_run_stage("MULTI_FRONT_FIRE", _run_multi_front_fire))
        all_rows.extend(_run_stage("HETEROGENEOUS_FLEET", _run_heterogeneous_fleet))
        all_rows.extend(_run_stage("DEPOT_AND_REPLENISHMENT", _run_depot_and_replenishment))

        dd_rows, causal_audit = _run_stage("DELAYED_DETECTION_CAUSAL", _run_delayed_detection_causal)
        all_rows.extend(dd_rows)

        drm_rows, prog_audit = _run_stage("DYNAMIC_RESERVE_MOBILISATION", _run_dynamic_reserve_mobilisation)
        all_rows.extend(drm_rows)

        wb_rows, wb_audit = _run_stage("WATER_BARRIER_CORRIDORS", _run_water_barrier_corridors)
        all_rows.extend(wb_rows)

        fleet_rows = _run_stage("FLEET_SIZE_EXPERIMENTS", lambda: _run_fleet_size_experiments(cat, failed_excluded_runs))
        perf_doc = _run_stage("PROFILING_AND_SCALING", lambda: _run_profiling_and_scaling(cat))

        sim_wall_s = round(time.perf_counter() - t_start, 2)

        with per_seed_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

        with fleet_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fleet_rows[0].keys()))
            w.writeheader()
            w.writerows(fleet_rows)

        perf_json.write_text(json.dumps(perf_doc, indent=2, allow_nan=False), encoding="utf-8")

    # Statistical aggregation across blocks + Dev/Held-Out/Stochastic strata
    block_ids = sorted({r["scenario_id"] for r in all_rows})
    blocks_summary: dict[str, Any] = {}
    for bid in block_ids:
        b_rows = [r for r in all_rows if r["scenario_id"] == bid]
        n_per_arm = len({(r["seed"], r["seed_split"]) for r in b_rows})
        blocks_summary[bid] = {
            "scenario_id": bid,
            "horizon_mode": b_rows[0]["horizon_mode"],
            "synthetic_reserves_tag": b_rows[0]["synthetic_reserves_tag"],
            "n_per_arm": n_per_arm,
            **_summarize_rows(b_rows),
        }

    stoch_rows = [r for r in all_rows if r["scenario_id"] == "STOCHASTIC_HIGH_WIND_CRN"]
    strata_defs = {
        "STOCHASTIC_HIGH_WIND_CRN_ALL": stoch_rows,
        "STOCHASTIC_HIGH_WIND_CRN_DEV": [r for r in stoch_rows if r["seed_split"] == "DEV"],
        "STOCHASTIC_HIGH_WIND_CRN_HELD_OUT": [r for r in stoch_rows if r["seed_split"] == "HELD_OUT"],
        "POOLED_DEV_ALL_SCENARIOS": [r for r in all_rows if r["seed_split"] == "DEV"],
        "POOLED_HELD_OUT_ALL_SCENARIOS": [r for r in all_rows if r["seed_split"] == "HELD_OUT"],
        "POOLED_ALL_SCENARIOS": all_rows,
    }
    strata_summary = {name: _summarize_rows(s_rows) for name, s_rows in strata_defs.items() if s_rows}

    summary_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "strategy_labels": STRATEGY_LABELS,
        "blocks": blocks_summary,
        "strata": strata_summary,
    }
    stats_json.write_text(json.dumps(summary_doc, indent=2, allow_nan=False), encoding="utf-8")

    total_wall_s = round(time.perf_counter() - t_start, 2)
    meta_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "calibration_status": "UNCALIBRATED",
        "total_rows": len(all_rows),
        "total_scenarios": len(block_ids),
        "fleet_experiment_rows": len(fleet_rows),
        "simulation_wall_s": sim_wall_s,
        "total_wall_s": total_wall_s,
        "seed_partitions": {
            "dev_heavy": list(DEV_SEEDS_HEAVY),
            "held_out_heavy": list(HELD_OUT_SEEDS_HEAVY),
            "dev_medium": list(DEV_SEEDS_MEDIUM),
            "held_out_medium": list(HELD_OUT_SEEDS_MEDIUM),
            "dev_stochastic_crn": list(DEV_SEEDS_STOCH),
            "held_out_stochastic_crn": list(HELD_OUT_SEEDS_STOCH),
        },
        "causal_detection_audit": causal_audit,
        "progressive_mobilisation_audit": prog_audit,
        "water_barrier_audit": wb_audit,
        "failed_excluded_runs": failed_excluded_runs,
        "artifacts": {
            "config_json": "benchmarks/phase10_dynamic_multiagent_extinction/config.json",
            "runner": "benchmarks/phase10_dynamic_multiagent_extinction/run_phase10_benchmarks.py",
            "per_seed_results_csv": "benchmarks/phase10_dynamic_multiagent_extinction/per_seed_results.csv",
            "fleet_size_experiments_csv": "benchmarks/phase10_dynamic_multiagent_extinction/fleet_size_experiments.csv",
            "paired_statistical_summary_json": "benchmarks/phase10_dynamic_multiagent_extinction/paired_statistical_summary.json",
            "performance_profile_json": "benchmarks/phase10_dynamic_multiagent_extinction/performance_profile.json",
            "metadata_json": "benchmarks/phase10_dynamic_multiagent_extinction/metadata.json",
            "docs_report_md": "docs/PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md",
        },
    }
    if not args.recompute_only:
        meta_doc["stage_timings_s"] = stage_timings_s
    meta_json.write_text(json.dumps(meta_doc, indent=2, allow_nan=False), encoding="utf-8")

    DOCS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_REPORT_PATH.write_text(
        _render_report(summary_doc, fleet_rows, perf_doc, meta_doc),
        encoding="utf-8",
    )
    print(
        f"[phase10_bench] Completed {len(all_rows)} per-seed rows, {len(fleet_rows)} fleet rows "
        f"in {total_wall_s:.2f}s -> {PHASE10_DIR}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

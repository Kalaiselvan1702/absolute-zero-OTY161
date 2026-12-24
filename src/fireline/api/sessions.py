"""Backend-owned stateful simulation session manager reusing the Python FIRELINE engine.

Every simulation session owns immutable step-0 and rolling `SimulationCheckpoint`
objects and advances strictly through:
    capture_simulation_checkpoint -> prepare_stage1_checkpoint
    -> project_causal_decision_checkpoint -> Phase 7.2 ranking
    -> advance_checkpoint_one_step

Zero simulation physics is duplicated or computed in the frontend.
"""
from __future__ import annotations

import copy
import logging
import math
import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import numpy as np

from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    MovementConstraints,
    NearestFeasibleDispatchPolicy,
    RiskAwareDispatchPolicy,
    SimulationCheckpoint,
    advance_checkpoint_one_step,
    build_traversability_grid,
    capture_simulation_checkpoint,
    compute_fuel_mass_kg,
    evaluate_fuel_mass_conservation,
    find_shortest_path,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
    run_simulation,
)
from fireline.agents.controller import AgentSystemConfig
from fireline.agents.dispatch import DispatchConfig
from fireline.agents.dynamic_fleet import (
    DetectionConfig,
    DynamicFleetManager,
    ReserveShortfallReport,
    build_synthetic_reserve_catalogue,
)
from fireline.agents.movement import (
    compute_distance_remaining_m,
    compute_effective_speed_mps,
)
from fireline.agents.traversability import TraversabilityPolicy
from fireline.api.catalogue import AuthoritativeCatalogue, CuratedScenarioSpec, rle_encode_u8
from fireline.contracts.logistics import ResourceLocationKind
from fireline.contracts.resources import ResourceCategory, ResourceLifecycleState
from fireline.contracts.units import UnitStatus
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    ObservedWeatherRecord,
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    resolve_weather_for_step,
    summarize_weather_coverage,
    weather_timeline_from_dataset,
)
from fireline.simulation.checkpoint import ASSET_EXPOSURE_UNAVAILABLE
from fireline.simulation.engine import _resolve_interval_weather
from fireline.simulation.events import CompletionReason
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.state import HARD_MAX_OPERATIONAL_HORIZON_STEPS, CellState
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.hcmapc import (
    AgentTaskAllocationRecord,
    DynamicSectorCluster,
    HcmapcConfig,
    HcmapcOperationalCosts,
    HcmapcTask,
    IncidentCommanderAgent,
    VerifiedExtinctionStatus,
    _classify_verified_extinction_status,
    _resolve_hcmapc_traversability_policy,
    run_hcmapc_horizon,
)
from fireline.optimization.predictive_fire import (
    InterceptionEvaluationResult,
    PredictiveFireConfig,
    PredictiveFireForecast,
    evaluate_interception_opportunities,
    predict_fire_evolution,
)
from fireline.optimization import (
    CandidateGenConfig,
    CoordinatorStepContext,
    EvaluationConfig,
    ExtinctionCoordinatorConfig,
    ResourceDemandAssessment,
    ResourceDemandConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    RollingHorizonStepMode,
    StrategicPlanConfig,
    UnifiedExtinctionDecision,
    assess_strategic_containment,
    classify_incident_terminal_status,
    coordinate_extinction_step,
    estimate_incident_resource_demand,
    evaluate_candidates,
    evaluate_wind_shift_strategic_impact,
    generate_candidate_plans,
    rank_evaluated_candidates,
    run_rolling_horizon,
    select_containment_candidate,
    should_recalculate_demand,
)

MAX_SESSIONS = 64
MAX_COMPARISON_CACHE = 32
_DEFAULT_RH_REPLAN_INTERVAL = 6
_DEFAULT_RH_LOOKAHEAD_STEPS = 8
_DEFAULT_RH_MAX_CANDIDATES = 8
_DEFAULT_RH_MAX_TARGETS = 8
_DEFAULT_STRATEGIC_HORIZON_STEPS = 18
_WIND_SHIFT_ANGLE_DEG = 35.0
_WIND_SHIFT_SPEED_M_S = 1.5
logger = logging.getLogger("fireline.api.sessions")


class SessionStateError(RuntimeError):
    """Raised when a simulation lifecycle operation is invalid for the current session state."""


def _round_num(val: Any, digits: int = 3) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def _disclosure_metadata(asset_exposure_status: str = ASSET_EXPOSURE_UNAVAILABLE) -> dict[str, str]:
    """Build explicit scientific calibration and protected-region exposure disclosure fields."""
    protected_vuln = (
        "UNAVAILABLE"
        if asset_exposure_status == ASSET_EXPOSURE_UNAVAILABLE
        else str(asset_exposure_status)
    )
    return {
        "calibration_status": "UNCALIBRATED",
        "asset_exposure_status": str(asset_exposure_status),
        "protected_region_vuln_exposure": protected_vuln,
    }


def _serialize_unit_snapshot(u: dict[str, Any]) -> dict[str, Any]:
    target = u.get("assigned_target")
    rem_water = u.get("remaining_water_litres")
    cap_water = u.get("water_tank_capacity_litres")
    return {
        "unit_id": u["unit_id"],
        "row": int(u["row"]),
        "col": int(u["col"]),
        "status": u["status"],
        "lifecycle_state": u.get("lifecycle_state", u["status"]),
        "resource_category": u.get("resource_category", "ABSTRACT_LEGACY_UNIT"),
        "is_abstract_legacy": bool(u.get("is_abstract_legacy", True)),
        "personnel_headcount": u.get("personnel_headcount"),
        "apparatus_id": u.get("apparatus_id"),
        "apparatus_type": u.get("apparatus_type"),
        "water_tank_capacity_litres": round(float(cap_water), 1) if cap_water is not None else None,
        "remaining_water_litres": round(float(rem_water), 1) if rem_water is not None else None,
        "remaining_capacity_units": round(float(u["remaining_capacity_units"]), 2),
        "total_capacity_units": round(float(u["total_capacity_units"]), 2),
        "remaining_cooldown_minutes": round(float(u["remaining_cooldown_minutes"]), 2),
        "fire_cell": list(target["fire_cell"]) if target and target.get("fire_cell") else None,
        "engagement_cell": (
            list(target["engagement_cell"]) if target and target.get("engagement_cell") else None
        ),
        "accumulated_travel_distance_m": round(float(u["accumulated_travel_distance_m"]), 1),
        "accumulated_suppression_effort_units": round(
            float(u["accumulated_suppression_effort_units"]), 2
        ),
        "targets_suppressed_count": int(u["targets_suppressed_count"]),
    }


def _serialize_frame(snap: Any, cell_area_ha: float) -> dict[str, Any]:
    return {
        "step": int(snap.step),
        "elapsed_minutes": int(snap.elapsed_minutes),
        "cell_state_rle": rle_encode_u8(snap.cell_state),
        "burning_cells": int(snap.burning_count),
        "burned_cells": int(snap.burned_count),
        "suppressed_cells": int(snap.suppressed_count),
        "unburned_cells": int(snap.unburned_count),
        "non_burnable_cells": int(snap.non_burnable_count),
        "affected_area_ha": round(
            float(snap.burning_count + snap.burned_count + snap.suppressed_count) * cell_area_ha, 2
        ),
        "burned_area_ha": round(float(snap.simulated_burned_area_ha), 2),
        "suppressed_area_ha": round(float(snap.simulated_suppressed_area_ha), 2),
        "fuel_consumed_kg": round(float(snap.fuel_consumed_mass_kg), 1),
        "fuel_remaining_kg": round(float(snap.fuel_remaining_mass_kg), 1),
        "units": [_serialize_unit_snapshot(u) for u in (snap.unit_snapshots or ())],
    }


def _verify_cell_invariants(cell_state: np.ndarray, dataset: Any, context: str) -> None:
    bm = dataset.burnable_mask.data != 0
    lc = dataset.layers["landcover_code"].data
    nb_bad = int(np.isin(cell_state[~bm], [2, 3, 4]).sum())
    water_bad = int(np.isin(cell_state[lc == 80], [2, 3, 4]).sum())
    if nb_bad != 0 or water_bad != 0:
        raise RuntimeError(
            f"Burnability invariant violated in {context}: non_burnable={nb_bad}, water={water_bad}"
        )


def _compute_route_waypoints(
    dataset: Any,
    trav: Any,
    start: tuple[int, int],
    goal: tuple[int, int],
    speed_m_s: float,
) -> list[list[int]]:
    if start == goal:
        return [[start[0], start[1]]]
    try:
        route = find_shortest_path(start, goal, trav, dataset.grid, travel_speed_m_s=speed_m_s)
        if route is None or not route.waypoints:
            return []
        return [[int(r), int(c)] for r, c in route.waypoints]
    except Exception:
        return []


def _extract_routes(
    dataset: Any,
    agent_events: tuple[Any, ...] | list[Any],
    unit_speeds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    routes_by_unit: dict[str, dict[str, Any]] = {}
    trav = build_traversability_grid(dataset, unit_constraints=MovementConstraints())
    for ev in agent_events:
        if ev.event_type.value == "ROUTE_CALCULATED":
            pos = tuple(int(x) for x in ev.position)
            eng = tuple(int(x) for x in ev.engagement_cell) if ev.engagement_cell else None
            fc = tuple(int(x) for x in ev.target_cell) if ev.target_cell else None
            if eng is None:
                continue
            wps = _compute_route_waypoints(dataset, trav, pos, eng, unit_speeds.get(ev.unit_id, 3.5))
            routes_by_unit[f"{ev.unit_id}@{int(ev.step)}"] = {
                "unit_id": ev.unit_id,
                "start_step": int(ev.step),
                "from_cell": [pos[0], pos[1]],
                "engagement_cell": [eng[0], eng[1]],
                "fire_cell": [fc[0], fc[1]] if fc else None,
                "total_distance_m": round(float(ev.metadata.get("total_distance_m", 0.0)), 1),
                "estimated_travel_minutes": round(
                    float(ev.metadata.get("estimated_travel_minutes", 0.0)), 1
                ),
                "waypoints": wps,
            }
    return routes_by_unit


def _serialize_key_events(agent_events: tuple[Any, ...] | list[Any]) -> list[dict[str, Any]]:
    keep = {
        "ASSIGNMENT_CREATED",
        "AGENT_ARRIVED",
        "SUPPRESSION_STARTED",
        "TARGET_SUPPRESSED",
        "COOLDOWN_STARTED",
    }
    out: list[dict[str, Any]] = []
    for ev in agent_events:
        if ev.event_type.value in keep:
            out.append({
                "step": int(ev.step),
                "elapsed_minutes": round(float(ev.elapsed_minutes), 1),
                "type": ev.event_type.value,
                "unit_id": ev.unit_id,
                "position": [int(x) for x in ev.position] if ev.position else None,
                "target_cell": [int(x) for x in ev.target_cell] if ev.target_cell else None,
                "engagement_cell": [int(x) for x in ev.engagement_cell] if ev.engagement_cell else None,
                "reason": ev.reason or "",
            })
            if len(out) >= 120:
                break
    return out


def _measure_containment_diagnostics(
    final_cell_state: np.ndarray,
    final_agent_states: Any,
    agent_events: tuple[Any, ...] | list[Any],
    *,
    replan_count: int = 0,
    wind_shift_replans_count: int = 0,
    optimization_steps_executed: int = 0,
    fallback_steps_count: int = 0,
    total_rollout_calls_executed: int = 0,
) -> dict[str, Any]:
    """Compute exact capacity effectiveness vs waste on burned cells from engine outputs."""
    eff_cap = 0.0
    wasted_cap = 0.0
    burning_cap = 0.0
    total_travel_m = 0.0
    states_iter = (
        final_agent_states.values() if isinstance(final_agent_states, Mapping) else final_agent_states
    )
    for st in states_iter:
        if isinstance(st, Mapping):
            total_travel_m += float(st.get("accumulated_travel_distance_m", 0.0))
            continue
        total_travel_m += float(st.accumulated_travel_distance_m)
        for rec in st.resource_consumption_history:
            r, c = int(rec.target_row), int(rec.target_col)
            cap = float(rec.capacity_consumed_units)
            cs = int(final_cell_state[r, c])
            if cs == 4:
                eff_cap += cap
            elif cs == 3:
                wasted_cap += cap
            elif cs == 2:
                burning_cap += cap
    total_cap = eff_cap + wasted_cap + burning_cap
    eff_pct = (100.0 * eff_cap / total_cap) if total_cap > 0.0 else None
    dispatch_events = sum(1 for ev in agent_events if ev.event_type.value == "ASSIGNMENT_CREATED")
    cooldown_events = sum(1 for ev in agent_events if ev.event_type.value == "COOLDOWN_STARTED")
    return {
        "effective_capacity_units": round(eff_cap, 2),
        "wasted_capacity_on_burned_units": round(wasted_cap, 2),
        "capacity_on_burning_units": round(burning_cap, 2),
        "total_capacity_tracked_units": round(total_cap, 2),
        "capacity_efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
        "total_travel_distance_m": round(total_travel_m, 1),
        "dispatch_events": int(dispatch_events),
        "cooldown_events": int(cooldown_events),
        "replan_count": int(replan_count),
        "wind_shift_replans_count": int(wind_shift_replans_count),
        "optimization_steps_executed": int(optimization_steps_executed),
        "fallback_steps_count": int(fallback_steps_count),
        "total_rollout_calls_executed": int(total_rollout_calls_executed),
    }


def _validate_int_param(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (got {val!r})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val} (got {val})")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val} (got {val})")
    return val


def _serialize_rh_decision_trace(
    rh_res: Any,
    dataset: Any,
    rh_frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map Phase 7.3 RollingHorizonStepRecord entries into the same decision_trace schema as live sessions."""
    trace: list[dict[str, Any]] = []
    frame_by_step = {int(f["step"]): f for f in rh_frames}
    weather_steps = (
        set(int(x) for x in dataset.weather.records["step"].values)
        if dataset.weather is not None
        else set()
    )
    prev_weather: tuple[float, float] | None = None
    for sr in rh_res.step_records:
        if sr.step_mode == RollingHorizonStepMode.STRIDE_FOLLOW_ON:
            continue
        step_k = int(sr.step)
        curr_weather: tuple[float, float] | None = None
        angle_delta: float | None = None
        speed_delta: float | None = None
        if step_k in weather_steps:
            ws = dataset.weather.get_step(step_k)
            curr_weather = (float(ws.wind_direction_from_deg), float(ws.wind_speed_m_s))
            if prev_weather is not None:
                angle_delta = abs(((curr_weather[0] - prev_weather[0] + 540.0) % 360.0) - 180.0)
                speed_delta = abs(curr_weather[1] - prev_weather[1])
            prev_weather = curr_weather
        ws_triggered = any("WIND_SHIFT_REPLAN_TRIGGERED" in w for w in (sr.warnings or ()))
        after_frame = frame_by_step.get(step_k + 1)
        committed = [
            {
                "unit_id": uid,
                "target_cell": [int(tg[0]), int(tg[1])] if i < len(sr.assigned_targets) else None,
                "engagement_cell": None,
                "reason": sr.selection_basis or "",
            }
            for i, uid in enumerate(sr.assigned_unit_ids)
            for tg in ((sr.assigned_targets[i] if i < len(sr.assigned_targets) else None),)
        ]
        trace.append({
            "step": step_k,
            "burning_cells_before": int(sr.burning_cells_at_step_start),
            "weather_from_deg": round(curr_weather[0], 2) if curr_weather else None,
            "weather_speed_m_s": round(curr_weather[1], 2) if curr_weather else None,
            "wind_shift_triggered": ws_triggered,
            "wind_shift_angle_delta_deg": round(angle_delta, 1) if angle_delta is not None else None,
            "wind_shift_speed_delta_m_s": round(speed_delta, 2) if speed_delta is not None else None,
            "selected_candidate_id": sr.selected_candidate_id,
            "selection_basis": sr.selection_basis,
            "marginal_spread_saved_ha": sr.marginal_spread_saved_ha,
            "rollout_calls_executed": int(sr.rollout_calls_executed),
            "strategic_assessment": dict(sr.strategic_assessment_summary)
            if sr.strategic_assessment_summary is not None
            else None,
            "wind_shift_strategic_impact": dict(sr.wind_shift_strategic_impact)
            if sr.wind_shift_strategic_impact is not None
            else None,
            "committed_dispatches": committed,
            "burning_cells_after": int(after_frame["burning_cells"]) if after_frame else None,
            "burned_cells_after": int(after_frame["burned_cells"]) if after_frame else None,
            "suppressed_cells_after": int(after_frame["suppressed_cells"]) if after_frame else None,
        })
    return trace


def _fuel_conservation_from_checkpoint(
    cp: SimulationCheckpoint,
    dataset: Any,
) -> tuple[bool, float]:
    cum_cons_kg = compute_fuel_mass_kg(cp.current_state.fuel_consumed, dataset.grid)
    rem_kg = compute_fuel_mass_kg(cp.current_state.fuel_remaining, dataset.grid)
    within_tol, cons_err_kg, _, _ = evaluate_fuel_mass_conservation(
        cp.initial_fuel_mass_kg, cum_cons_kg + rem_kg
    )
    return bool(within_tol), float(cons_err_kg)


def _serialize_final_metrics_from_frames(
    frames: list[dict[str, Any]],
    *,
    fuel_within_tol: bool,
    fuel_err_kg: float,
) -> dict[str, Any]:
    last = frames[-1]
    units = last.get("units", [])
    cap_consumed = sum(float(u["total_capacity_units"]) - float(u["remaining_capacity_units"]) for u in units)
    targets_sup = sum(int(u["targets_suppressed_count"]) for u in units)
    return {
        "burning_cells": int(last["burning_cells"]),
        "burned_cells": int(last["burned_cells"]),
        "suppressed_cells": int(last["suppressed_cells"]),
        "total_affected_cells": int(
            last["burning_cells"] + last["burned_cells"] + last["suppressed_cells"]
        ),
        "burned_area_ha": float(last["burned_area_ha"]),
        "suppressed_area_ha": float(last["suppressed_area_ha"]),
        "suppression_capacity_consumed_units": round(cap_consumed, 2),
        "targets_suppressed_count": int(targets_sup),
        "fuel_consumed_mass_kg_informational": float(last["fuel_consumed_kg"]),
        "fuel_mass_within_tolerance": bool(fuel_within_tol),
        "fuel_mass_conservation_error_kg": round(float(fuel_err_kg), 6),
    }


def _unit_speeds_for(spec: CuratedScenarioSpec, dataset: Any) -> dict[str, float]:
    units = spec.engine_kwargs().get("units") or dataset.units
    return {u.unit_id: float(u.travel_speed_m_s) for u in units}


def _run_phase72_at_stage1(
    stage1_cp: SimulationCheckpoint,
    dataset: Any,
    unit_speeds: dict[str, float],
    *,
    rollout_horizon_steps: int = 12,
    max_candidates: int = 6,
    max_targets: int = 6,
    short_circuit_trivial_single_candidate: bool = False,
    strategic_assessment: Any | None = None,
    separate_baseline_anchors: bool = False,
    weather_timeline: WeatherTimeline | None = None,
) -> tuple[dict[str, Any], Any | None]:
    """Run Phase 7.2 candidate generation -> evaluation -> ranking on a CAUSAL_ONLY projection."""
    causal_cp = project_causal_decision_checkpoint(stage1_cp)
    remaining = max(1, stage1_cp.original_horizon_steps - stage1_cp.next_step_index)
    eff_horizon = min(rollout_horizon_steps, remaining)
    if weather_timeline is not None:
        cov = summarize_weather_coverage(
            weather_timeline,
            current_step=int(stage1_cp.next_step_index),
            requested_horizon_steps=int(stage1_cp.next_step_index) + eff_horizon,
            decision_step=int(stage1_cp.next_step_index),
            causal_only=True,
        )
        if 0 < cov.contiguous_horizon_steps < eff_horizon:
            eff_horizon = max(1, int(cov.contiguous_horizon_steps))
    strat_prios = (
        strategic_assessment.priority_by_cell if strategic_assessment is not None else None
    )
    cgen = generate_candidate_plans(
        causal_cp,
        dataset,
        config=CandidateGenConfig(max_candidates=max_candidates, max_targets=max_targets),
        strategic_priorities=strat_prios,
    )
    if short_circuit_trivial_single_candidate and len(cgen.candidates) == 1:
        only = cgen.candidates[0]
        return (
            {
                "checkpoint_step": int(stage1_cp.next_step_index),
                "checkpoint_elapsed_minutes": int(stage1_cp.next_step_index * stage1_cp.config.step_minutes),
                "rollout_horizon_steps": int(eff_horizon),
                "search_mode": cgen.search_mode.value if hasattr(cgen.search_mode, "value") else str(cgen.search_mode),
                "official_winner_candidate_id": only.candidate_id,
                "official_ranking_eligible": False,
                "batch_completeness": "TRIVIAL_SINGLE_CANDIDATE",
                "inference_applicability": "NOT_APPLICABLE",
                "confirmatory_inference": "NOT_APPLICABLE",
                "confirmatory_suppression_reasons": [],
                "operational_certification": False,
                "effective_asset_tier_enabled": False,
                "effective_cost_tier_enabled": False,
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "spread_model_crn_mode": "NOT_EVALUATED",
                "follow_on_policy_name": "none",
                "total_rollout_calls_executed": 0,
                "limitations": [
                    "Single feasible candidate short-circuited without counterfactual rollout.",
                ],
                "warnings": [],
                "ranked_candidates": [],
            },
            only.dispatch_plan,
        )
    ev = evaluate_candidates(
        causal_cp,
        dataset,
        cgen,
        config=EvaluationConfig(rollout_horizon_steps=eff_horizon),
        weather_timeline=weather_timeline,
    )
    rk = rank_evaluated_candidates(ev)
    cand_by_id = {c.candidate_id: c for c in cgen.candidates}
    trav = build_traversability_grid(dataset, unit_constraints=MovementConstraints())
    unit_pos = (
        {uid: (int(st.row), int(st.col)) for uid, st in stage1_cp.controller_snapshot.states.items()}
        if stage1_cp.controller_snapshot is not None
        else {u.unit_id: (int(u.row), int(u.col)) for u in dataset.units}
    )

    ranked_out: list[dict[str, Any]] = []
    for rc in rk.ranked_candidates:
        c = cand_by_id[rc.candidate_id]
        ss = rc.statistical_summary
        bc = rc.baseline_comparison
        assignments_out: list[dict[str, Any]] = []
        for dec in c.dispatch_plan.decisions:
            start = unit_pos.get(dec.unit_id, (0, 0))
            tgt = getattr(dec, "target", None)
            eng = (int(tgt.engagement_row), int(tgt.engagement_col)) if tgt is not None else None
            fc = (int(tgt.fire_row), int(tgt.fire_col)) if tgt is not None else None
            rt = getattr(dec, "route", None)
            if rt is not None and getattr(rt, "waypoints", None):
                wps = [[int(r), int(c_)] for r, c_ in rt.waypoints]
            elif eng is not None:
                wps = _compute_route_waypoints(dataset, trav, start, eng, unit_speeds.get(dec.unit_id, 3.5))
            else:
                wps = []
            assignments_out.append({
                "unit_id": dec.unit_id,
                "from_cell": [start[0], start[1]],
                "fire_cell": [fc[0], fc[1]] if fc else None,
                "engagement_cell": [eng[0], eng[1]] if eng else None,
                "reason": getattr(dec, "reason", ""),
                "waypoints": wps,
            })
        roles = list(rc.mandatory_anchor_roles)
        if "no_new_dispatch" in roles:
            lbl = "Hold Idle (Anchor)"
        elif "nearest_feasible" in roles:
            lbl = "Nearest Feasible (Anchor)"
        else:
            lbl = f"{rc.category.value.replace('_', ' ').title()} #{rc.objective_rank}"
        ranked_out.append({
            "candidate_id": rc.candidate_id,
            "label": lbl,
            "category": rc.category.value,
            "secondary_categories": [sc.value for sc in rc.secondary_categories],
            "is_mandatory_anchor": bool(rc.is_mandatory_anchor),
            "mandatory_anchor_roles": roles,
            "objective_rank": int(rc.objective_rank),
            "dense_objective_rank": int(rc.dense_objective_rank),
            "is_official_winner": rc.candidate_id == rk.official_winner_candidate_id,
            "tied_with_candidate_ids": list(rc.tied_with_candidate_ids),
            "deciding_tier_name": bc.empirical_deciding_tier_name if bc else None,
            "deciding_metric_name": bc.empirical_deciding_metric_name if bc else None,
            "empirical_relation": bc.empirical_relation.value if bc else None,
            "metrics": {
                "new_exposed_criticality_sum": _round_num(
                    ss.new_exposed_criticality_sum.mean if ss.new_exposed_criticality_sum else None, 3
                ),
                "new_exposed_assets_count": _round_num(
                    ss.new_exposed_assets_count.mean if ss.new_exposed_assets_count else None, 3
                ),
                "new_ignited_area_ha": _round_num(ss.new_ignited_area_ha.mean, 2),
                "non_containment_rate": _round_num(ss.containment.non_containment_rate, 3),
                "containment_rate": _round_num(ss.containment.containment_rate, 3),
                "containment_time_minutes": _round_num(
                    ss.containment.unconditional_containment_time_mean_minutes, 1
                ),
                "final_active_burning_area_ha": _round_num(ss.final_active_burning_area_ha.mean, 2),
                "capacity_consumed_units": _round_num(
                    ss.capacity_consumed_units.mean if ss.capacity_consumed_units else None, 2
                ),
                "travel_distance_m": _round_num(
                    ss.travel_distance_m.mean if ss.travel_distance_m else None, 1
                ),
                "fuel_consumed_mass_kg_informational": _round_num(
                    ss.informational_fuel_consumed_mass_kg.mean
                    if ss.informational_fuel_consumed_mass_kg
                    else None,
                    1,
                ),
            },
            "assignments": assignments_out,
        })

    winner_plan = None
    selection_basis: str | None = None
    marg_saved_ha: float | None = None
    selected_cid = rk.official_winner_candidate_id
    if separate_baseline_anchors:
        selected_cid, selection_basis, marg_saved_ha = select_containment_candidate(
            rk,
            cand_by_id,
            causal_cp,
            strategic_assessment=strategic_assessment,
            separate_baseline_anchors=True,
        )
        if selected_cid in cand_by_id:
            winner_plan = cand_by_id[selected_cid].dispatch_plan
    elif rk.official_winner_candidate_id and rk.official_winner_candidate_id in cand_by_id:
        winner_plan = cand_by_id[rk.official_winner_candidate_id].dispatch_plan

    opt_payload = {
        "checkpoint_step": int(stage1_cp.next_step_index),
        "checkpoint_elapsed_minutes": int(stage1_cp.next_step_index * stage1_cp.config.step_minutes),
        "rollout_horizon_steps": int(eff_horizon),
        "search_mode": cgen.search_mode.value if hasattr(cgen.search_mode, "value") else str(cgen.search_mode),
        "official_winner_candidate_id": rk.official_winner_candidate_id,
        "selected_operational_candidate_id": selected_cid,
        "selection_basis": selection_basis,
        "marginal_spread_saved_ha": marg_saved_ha,
        "official_ranking_eligible": bool(rk.official_ranking_eligible),
        "batch_completeness": rk.batch_completeness.value,
        "inference_applicability": rk.inference_applicability.value,
        "confirmatory_inference": rk.confirmatory_inference.value,
        "confirmatory_suppression_reasons": [r.value for r in rk.confirmatory_suppression_reasons],
        "operational_certification": bool(rk.operational_certification),
        "effective_asset_tier_enabled": bool(rk.effective_asset_tier_enabled),
        "effective_cost_tier_enabled": bool(rk.effective_cost_tier_enabled),
        **_disclosure_metadata(
            "ASSET_EXPOSURE_EVALUATED" if rk.effective_asset_tier_enabled else ASSET_EXPOSURE_UNAVAILABLE
        ),
        "spread_model_crn_mode": rk.spread_model_crn_mode,
        "follow_on_policy_name": rk.follow_on_policy_name,
        "total_rollout_calls_executed": int(ev.total_rollout_calls_executed),
        "limitations": list(rk.limitations[:4]) if rk.limitations else [
            "Bounded first-step candidate evaluation over a lookahead window — NOT globally optimal.",
            "Synthetic/estimated parameters; operational_certification = False.",
            "Asset exposure tier is disabled honestly because protected asset catalogue is UNAVAILABLE.",
        ],
        "warnings": list(rk.warnings[:4]) if rk.warnings else [],
        "ranked_candidates": ranked_out,
    }
    return opt_payload, winner_plan


@dataclass
class HcmapcSessionRuntime:
    """Stateful per-session HC-MAPC runtime preserving commander, fleet, and timelines across steps."""

    hc_config: HcmapcConfig
    traversability_policy: TraversabilityPolicy
    commander: IncidentCommanderAgent
    fleet_manager: DynamicFleetManager
    personnel_hours: float = 0.0
    apparatus_hours: float = 0.0
    idle_steps: int = 0
    mobilisation_events_seen: set[str] = field(default_factory=set)
    mobilisation_requests_history: list[dict[str, Any]] = field(default_factory=list)
    refill_requests_history: list[dict[str, Any]] = field(default_factory=list)
    eta_by_unit: dict[str, int | None] = field(default_factory=dict)
    dispatch_step_by_unit: dict[str, int | None] = field(default_factory=dict)
    actual_arrival_by_unit: dict[str, int | None] = field(default_factory=dict)
    prev_step: int | None = None
    latest_forecast: PredictiveFireForecast | None = None
    latest_interception: InterceptionEvaluationResult | None = None
    latest_clusters: tuple[DynamicSectorCluster, ...] = ()
    latest_tasks: tuple[HcmapcTask, ...] = ()
    latest_allocations: tuple[AgentTaskAllocationRecord, ...] = ()
    latest_verified_status: VerifiedExtinctionStatus = VerifiedExtinctionStatus.ACTIVE
    latest_terminal_status: IncidentTerminalStatus = IncidentTerminalStatus.ACTIVE
    latest_unclaimed_tasks_count: int = 0
    latest_coalition_cells: tuple[tuple[int, int], ...] = ()
    step_traces: list[dict[str, Any]] = field(default_factory=list)
    synthetic_refusal_report: ReserveShortfallReport | None = None
    minimum_feasible_fleet_summary: dict[str, Any] | None = None


def _extract_fleet_ignitions_for_spec(
    spec: CuratedScenarioSpec,
    dataset: Any,
) -> list[IgnitionEvent]:
    if spec.engine_scenario_id is not None and spec.engine_scenario_id in getattr(dataset, "scenarios", {}):
        scen = dataset.scenarios[spec.engine_scenario_id]
        return [
            IgnitionEvent(
                event_id=f"{spec.engine_scenario_id}_{idx}",
                row=int(ig.row),
                col=int(ig.col),
                step=int(ig.step),
                intensity=float(ig.intensity),
            )
            for idx, ig in enumerate(scen.ignitions)
        ]
    return list(spec.engine_kwargs().get("ignitions", ()))


def _init_hcmapc_runtime(
    *,
    cp0: SimulationCheckpoint,
    spec: CuratedScenarioSpec,
    eff_dataset: Any,
    hc_config: HcmapcConfig,
    traversability_policy: TraversabilityPolicy,
    is_real_ooty: bool,
    use_synthetic_reserves_requested: bool,
) -> HcmapcSessionRuntime:
    fleet_ignitions = _extract_fleet_ignitions_for_spec(spec, eff_dataset)
    ctrl0 = cp0.controller_snapshot
    commander = IncidentCommanderAgent(hc_config)
    fleet_mgr = DynamicFleetManager(
        eff_dataset,
        ignitions=fleet_ignitions,
        detection_config=DetectionConfig(
            detection_delay_steps=hc_config.detection_delay_steps,
            causal_only=True,
        ),
        traversability_policy=traversability_policy,
        incident_states=dict(ctrl0.states) if ctrl0 is not None else {},
        logistics_manager=(
            ctrl0.logistics_manager.clone(retain_history=True)
            if (ctrl0 is not None and ctrl0.logistics_manager is not None)
            else None
        ),
    )
    refusal_rep: ReserveShortfallReport | None = None
    if is_real_ooty and use_synthetic_reserves_requested:
        tgt_cell = (
            (int(fleet_ignitions[0].row), int(fleet_ignitions[0].col))
            if fleet_ignitions
            else (0, 0)
        )
        if fleet_mgr.is_incident_detected(0):
            outcome = fleet_mgr.request_reserve_mobilisation(
                "real_ooty_synthetic_reserve_refusal",
                tgt_cell,
                sim_state=cp0.current_state,
                step=0,
                elapsed_minutes=0.0,
                count=1,
            )
            refusal_rep = outcome.shortfall_report
        else:
            refusal_rep = ReserveShortfallReport(
                request_id="real_ooty_synthetic_reserve_refusal",
                requested_step=0,
                target_cell=tgt_cell,
                requested_count=1,
                fulfilled_count=0,
                shortfall=1,
                missing_category="ANY_RESERVE_RESOURCE",
                estimated_lead_time_min=None,
                infeasible_reason="NO_CONFIGURED_RESERVE_INFRASTRUCTURE_REAL_OOTY",
                dataset_status=str(eff_dataset.dataset_status),
            )
    return HcmapcSessionRuntime(
        hc_config=hc_config,
        traversability_policy=traversability_policy,
        commander=commander,
        fleet_manager=fleet_mgr,
        synthetic_refusal_report=refusal_rep,
    )


def _compute_hcmapc_costs(
    rt: HcmapcSessionRuntime,
    cp: SimulationCheckpoint,
) -> HcmapcOperationalCosts:
    ctrl = cp.controller_snapshot
    water_consumed = 0.0
    travel_m = 0.0
    wasted_cap = 0.0
    total_cap = 0.0
    final_cs = cp.current_state.cell_state
    if ctrl is not None:
        total_cap = float(ctrl.total_capacity_consumed)
        for u in ctrl.states.values():
            travel_m += float(u.accumulated_travel_distance_m)
            prof = getattr(u.spec, "resource_profile", None)
            lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
            for rec in u.resource_consumption_history:
                if lpu is not None:
                    water_consumed += float(rec.capacity_consumed_units) * float(lpu)
                if int(final_cs[int(rec.target_row), int(rec.target_col)]) == int(CellState.BURNED):
                    wasted_cap += float(rec.capacity_consumed_units)
    water_replenished = 0.0
    if ctrl is not None and ctrl.logistics_manager is not None:
        water_replenished = sum(
            float(ws.total_extracted_litres)
            for ws in ctrl.logistics_manager.water_sources.values()
        )
    mob_cost = float(len(rt.mobilisation_events_seen)) * float(
        rt.hc_config.mobilisation_base_cost_per_unit
    )
    tot_cost = (
        rt.personnel_hours * float(rt.hc_config.personnel_cost_per_hour)
        + rt.apparatus_hours * float(rt.hc_config.apparatus_cost_per_hour)
        + mob_cost
    )
    return HcmapcOperationalCosts(
        personnel_hours=rt.personnel_hours,
        apparatus_hours=rt.apparatus_hours,
        water_consumed_litres=water_consumed,
        water_replenished_litres=water_replenished,
        mobilisation_cost=mob_cost,
        travel_distance_m=travel_m,
        idle_steps=rt.idle_steps,
        total_capacity_consumed_units=total_cap,
        overdeployment_waste_units=wasted_cap,
        total_estimated_cost=tot_cost,
    )


def _serialize_hcmapc_active_units(
    rt: HcmapcSessionRuntime,
    cp: SimulationCheckpoint,
) -> list[dict[str, Any]]:
    ctrl = cp.controller_snapshot
    if ctrl is None:
        return []
    alloc_by_uid = {a.unit_id: a for a in rt.latest_allocations}
    log_mgr = getattr(ctrl, "logistics_manager", None)
    log_records = log_mgr.records if log_mgr is not None else {}
    fatigue_map = getattr(ctrl, "fatigue_fractions", {}) or {}
    out: list[dict[str, Any]] = []

    seen_ids: set[str] = set()
    for uid in sorted(ctrl.states):
        seen_ids.add(uid)
        u = ctrl.states[uid]
        rec = log_records.get(uid)
        alloc = alloc_by_uid.get(uid)
        tl = rt.fleet_manager.get_timeline(uid)
        route = u.planned_route or (rec.planned_route if rec is not None else None)
        leg_idx = int(u.route_leg_index) if u.planned_route is not None else (
            int(rec.route_leg_index) if rec is not None else 0
        )
        leg_prog = float(u.leg_progress_m) if u.planned_route is not None else (
            float(rec.leg_progress_m) if rec is not None else 0.0
        )
        base_spd = float(u.travel_speed_m_s)
        dist_rem = compute_distance_remaining_m(route, leg_idx, leg_prog)
        eff_spd = (
            compute_effective_speed_mps(base_spd, route, leg_idx)
            if route is not None and route.num_legs > 0 and leg_idx < route.num_legs
            else base_spd
        )
        eta_step = rt.eta_by_unit.get(uid)
        if eta_step is None and rec is not None:
            eta_step = rec.arrival_step
        if eta_step is None and tl is not None:
            eta_step = tl.eta_step
        arr_step = rt.actual_arrival_by_unit.get(uid)
        if arr_step is None and tl is not None:
            arr_step = tl.actual_arrival_step
        dest = (
            list(u.assigned_target.engagement_cell)
            if u.assigned_target is not None
            else (list(rec.destination_cell) if rec is not None and rec.destination_cell is not None else None)
        )
        app_type = (
            u.spec.resource_profile.apparatus.apparatus_type
            if getattr(u.spec, "resource_profile", None) is not None
            and u.spec.resource_profile.apparatus is not None
            else None
        )
        tactic_val = (
            alloc.tactic.value
            if alloc is not None
            else (
                "REFILL"
                if u.lifecycle_state == ResourceLifecycleState.REFILLING
                else (
                    "REST"
                    if u.status == UnitStatus.COOLDOWN or u.lifecycle_state == ResourceLifecycleState.RECOVERING
                    else ("STANDBY" if u.status == UnitStatus.AVAILABLE else u.status.value)
                )
            )
        )
        out.append({
            "unit_id": uid,
            "category": u.spec.resource_category.value,
            "apparatus_type": app_type,
            "status": u.status.value,
            "lifecycle_state": (
                u.lifecycle_state.value if u.lifecycle_state is not None else u.status.value
            ),
            "location_kind": (
                rec.location_kind.value if rec is not None else ResourceLocationKind.AT_INCIDENT.value
            ),
            "is_reserve_mobilised": uid in rt.mobilisation_events_seen or (
                rec is not None and rec.depot_id is not None
            ),
            "depot_id": rec.depot_id if rec is not None else None,
            "coordinates": [int(u.row), int(u.col)],
            "row": int(u.row),
            "col": int(u.col),
            "planned_route": [[int(r), int(c)] for r, c in route.waypoints] if route is not None else [],
            "destination": dest,
            "target_fire_cell": (
                list(u.assigned_target.fire_cell) if u.assigned_target is not None else None
            ),
            "distance_remaining_m": _round_num(dist_rem, 2),
            "effective_speed_mps": _round_num(eff_spd, 3),
            "dispatch_step": rt.dispatch_step_by_unit.get(uid),
            "eta_step": int(eta_step) if eta_step is not None else None,
            "actual_arrival_step": int(arr_step) if arr_step is not None else None,
            "current_tactic": tactic_val,
            "task_id": alloc.task_id if alloc is not None else (
                u.assigned_target.target_id if u.assigned_target is not None else None
            ),
            "is_coalition_member": bool(alloc.is_coalition_member) if alloc is not None else False,
            "fatigue_fraction": _round_num(float(fatigue_map.get(uid, 0.0)), 4),
            "water_remaining_litres": _round_num(u.remaining_water_litres, 1),
            "water_capacity_litres": _round_num(u.water_tank_capacity_litres, 1),
            "refill_state": {
                "is_refilling": bool(
                    u.lifecycle_state == ResourceLifecycleState.REFILLING
                    or (rec is not None and rec.lifecycle_state == ResourceLifecycleState.REFILLING)
                ),
                "refill_remaining_minutes": _round_num(
                    rec.refill_remaining_minutes if rec is not None else 0.0, 2
                ),
                "water_access_id": rec.water_access_id if rec is not None else None,
                "water_source_id": rec.water_source_id if rec is not None else None,
            },
            "remaining_capacity_units": _round_num(u.remaining_capacity_units, 2),
            "total_capacity_units": _round_num(u.total_capacity_units, 2),
            "remaining_cooldown_minutes": _round_num(u.remaining_cooldown_minutes, 2),
        })

    # Include mobilising / in-transit dynamic reserve units not yet on incident roster
    for rid in sorted(log_records):
        if rid in seen_ids:
            continue
        rec = log_records[rid]
        if (
            rec.location_kind == ResourceLocationKind.STAGING_DEPOT
            and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
        ):
            continue
        pkg = rec.package
        base_spd = float(pkg.capabilities.travel_speed_m_s or 1.0)
        route = rec.planned_route
        dist_rem = compute_distance_remaining_m(route, rec.route_leg_index, rec.leg_progress_m)
        eff_spd = (
            compute_effective_speed_mps(base_spd, route, rec.route_leg_index)
            if route is not None and route.num_legs > 0 and rec.route_leg_index < route.num_legs
            else base_spd
        )
        eta_step = rt.eta_by_unit.get(rid) or rec.arrival_step
        out.append({
            "unit_id": rid,
            "category": pkg.category.value,
            "apparatus_type": pkg.apparatus.apparatus_type if pkg.apparatus is not None else None,
            "status": "DISPATCHED" if rec.lifecycle_state == ResourceLifecycleState.MOBILISING else "MOVING",
            "lifecycle_state": rec.lifecycle_state.value,
            "location_kind": rec.location_kind.value,
            "is_reserve_mobilised": True,
            "depot_id": rec.depot_id,
            "coordinates": [int(rec.current_position[0]), int(rec.current_position[1])],
            "row": int(rec.current_position[0]),
            "col": int(rec.current_position[1]),
            "planned_route": [[int(r), int(c)] for r, c in route.waypoints] if route is not None else [],
            "destination": (
                [int(rec.destination_cell[0]), int(rec.destination_cell[1])]
                if rec.destination_cell is not None
                else None
            ),
            "target_fire_cell": None,
            "distance_remaining_m": _round_num(dist_rem, 2),
            "effective_speed_mps": _round_num(eff_spd, 3),
            "dispatch_step": rt.dispatch_step_by_unit.get(rid),
            "eta_step": int(eta_step) if eta_step is not None else None,
            "actual_arrival_step": rt.actual_arrival_by_unit.get(rid),
            "current_tactic": (
                "MOBILISING"
                if rec.lifecycle_state == ResourceLifecycleState.MOBILISING
                else "REPOSITION"
            ),
            "task_id": None,
            "is_coalition_member": False,
            "fatigue_fraction": _round_num(float(fatigue_map.get(rid, 0.0)), 4),
            "water_remaining_litres": _round_num(
                rec.runtime_water_litres
                if rec.runtime_water_litres is not None
                else pkg.remaining_water_litres,
                1,
            ),
            "water_capacity_litres": _round_num(pkg.water_tank_capacity_litres, 1),
            "refill_state": {
                "is_refilling": bool(rec.lifecycle_state == ResourceLifecycleState.REFILLING),
                "refill_remaining_minutes": _round_num(rec.refill_remaining_minutes, 2),
                "water_access_id": rec.water_access_id,
                "water_source_id": rec.water_source_id,
            },
            "remaining_capacity_units": _round_num(
                rec.runtime_capacity_units
                if rec.runtime_capacity_units is not None
                else pkg.capabilities.suppression_capacity_units,
                2,
            ),
            "total_capacity_units": _round_num(pkg.capabilities.suppression_capacity_units, 2),
            "remaining_cooldown_minutes": 0.0,
        })
    return out


def _serialize_hcmapc_predicted_fronts(
    rt: HcmapcSessionRuntime,
    cp: SimulationCheckpoint,
    eff_dataset: Any,
    *,
    weather_timeline: WeatherTimeline | None,
) -> dict[str, Any]:
    step_idx = int(cp.next_step_index)
    is_detected = (
        rt.fleet_manager.is_incident_detected(step_idx)
        if rt.fleet_manager.ignition_records
        else True
    )
    cs = cp.current_state.cell_state
    if not is_detected:
        vis_burn = rt.fleet_manager.get_causal_visible_burning_mask(cp.current_state, step_idx)
        obs_burning = [
            [int(r), int(c)]
            for r, c in zip(*np.nonzero(vis_burn))
        ]
        return {
            "available": False,
            "reason": "PRE_DETECTION_CAUSAL_HOLD",
            "causal_mode": "CAUSAL_ONLY",
            "decision_step": step_idx,
            "observed_cells": {
                "burning": obs_burning,
                "burned": [],
                "suppressed": [],
                "burning_count": len(obs_burning),
                "burned_count": 0,
                "suppressed_count": 0,
                "affected_area_ha": round(float(len(obs_burning)) * float(eff_dataset.grid.cell_area_ha), 3),
            },
            "horizons": {},
            "expected_perimeter_growth_ha_per_step": 0.0,
            "spread_uncertainty": None,
            "spot_fire_risk_cells": [],
            "sectors": [],
            "interception_opportunities": {
                "safe_opportunities": [],
                "rejected_count": 0,
                "recommended_assignments_by_unit": {},
                "unassigned_unit_reasons": {},
            },
        }

    obs_burning = [[int(r), int(c)] for r, c in zip(*np.nonzero(cs == int(CellState.BURNING)))]
    obs_burned = [[int(r), int(c)] for r, c in zip(*np.nonzero(cs == int(CellState.BURNED)))]
    obs_suppressed = [[int(r), int(c)] for r, c in zip(*np.nonzero(cs == int(CellState.SUPPRESSED)))]
    observed_block = {
        "burning": obs_burning,
        "burned": obs_burned,
        "suppressed": obs_suppressed,
        "burning_count": len(obs_burning),
        "burned_count": len(obs_burned),
        "suppressed_count": len(obs_suppressed),
        "affected_area_ha": round(
            float(len(obs_burning) + len(obs_burned) + len(obs_suppressed))
            * float(eff_dataset.grid.cell_area_ha),
            3,
        ),
    }

    forecast = rt.latest_forecast
    interception = rt.latest_interception
    if forecast is None and not cp.completed and cp.current_state.burning_count > 0:
        try:
            st1 = prepare_stage1_checkpoint(cp, eff_dataset)
            causal_cp = project_causal_decision_checkpoint(st1)
            forecast = predict_fire_evolution(
                causal_cp,
                eff_dataset,
                weather_timeline=weather_timeline,
                config=PredictiveFireConfig(
                    horizon_minutes=rt.hc_config.predictive_horizon_minutes,
                    use_cache=rt.hc_config.use_prediction_cache,
                ),
            )
            interception = evaluate_interception_opportunities(forecast, causal_cp, eff_dataset)
        except Exception:
            logger.debug("Lazy CAUSAL_ONLY forecast failed at step %s", step_idx, exc_info=True)

    if forecast is None:
        return {
            "available": False,
            "reason": "NO_ACTIVE_FIRE_OR_COMPLETED",
            "causal_mode": "CAUSAL_ONLY",
            "decision_step": step_idx,
            "observed_cells": observed_block,
            "horizons": {},
            "expected_perimeter_growth_ha_per_step": 0.0,
            "spread_uncertainty": None,
            "spot_fire_risk_cells": [],
            "sectors": [c.to_dict() for c in rt.latest_clusters],
            "interception_opportunities": {
                "safe_opportunities": [],
                "rejected_count": 0,
                "recommended_assignments_by_unit": {},
                "unassigned_unit_reasons": {},
            },
        }

    horizons_out: dict[str, Any] = {}
    for h_min, snap in sorted(forecast.horizon_forecasts.items()):
        snap_d = snap.to_dict()
        snap_d["predicted_burning_cells"] = [
            [int(r), int(c)] for r, c in snap.predicted_burning_cells
        ]
        horizons_out[str(h_min)] = snap_d

    inter_dict = (
        interception.to_dict()
        if interception is not None
        else {
            "safe_opportunities": [],
            "rejected_opportunity_count": 0,
            "recommended_assignments_by_unit": {},
            "unassigned_unit_reasons": {},
        }
    )
    return {
        "available": True,
        "causal_mode": forecast.causal_mode.value,
        "decision_step": int(forecast.decision_step),
        "observed_cells": observed_block,
        "horizons": horizons_out,
        "expected_perimeter_growth_ha_per_step": _round_num(
            forecast.expected_perimeter_growth_ha_per_step, 4
        ),
        "spread_uncertainty": forecast.spread_uncertainty_summary.to_dict(),
        "spot_fire_risk_cells": [s.to_dict() for s in forecast.spot_fire_risk_cells],
        "sectors": [c.to_dict() for c in rt.latest_clusters],
        "interception_opportunities": {
            "safe_opportunities": inter_dict.get("safe_opportunities", []),
            "rejected_count": int(inter_dict.get("rejected_opportunity_count", 0)),
            "recommended_assignments_by_unit": inter_dict.get(
                "recommended_assignments_by_unit", {}
            ),
            "unassigned_unit_reasons": inter_dict.get("unassigned_unit_reasons", {}),
        },
    }


@dataclass
class SimulationSession:
    session_id: str
    spec: CuratedScenarioSpec
    dataset_id: str
    dataset_identity: dict[str, Any]
    seed: int
    horizon_steps: int
    policy_mode: str
    initial_checkpoint: SimulationCheckpoint
    current_checkpoint: SimulationCheckpoint
    created_utc: str
    updated_utc: str
    status: str = "READY"
    steps_completed: int = 0
    error_message: str | None = None
    optimization_payload: dict[str, Any] | None = None
    winner_plan: Any | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)
    comparison_cache: dict[str, Any] | None = None
    last_decision_weather: tuple[float, float] | None = None
    replan_count: int = 0
    wind_shift_replans_count: int = 0
    optimization_steps_executed: int = 0
    fallback_steps_count: int = 0
    total_rollout_calls_executed: int = 0
    decision_trace: list[dict[str, Any]] = field(default_factory=list)
    last_strategic_assessment: Any | None = None
    latest_resource_demand: ResourceDemandAssessment | None = None
    resource_demand_history: list[dict[str, Any]] = field(default_factory=list)
    coordinator_context: CoordinatorStepContext | None = None
    latest_extinction_decision: UnifiedExtinctionDecision | None = None
    max_operational_horizon_steps: int = 288
    weather_continuation_policy: WeatherContinuationPolicy | None = None
    initial_weather_timeline: WeatherTimeline | None = None
    weather_timeline: WeatherTimeline | None = None
    weather_missing_report: dict[str, Any] | None = None
    pause_reason: str | None = None
    terminal_status: str | None = None
    terminal_reason_detail: str | None = None
    session_dataset: Any | None = None
    use_synthetic_reserves_requested: bool = True
    use_synthetic_reserves_active: bool = False
    synthetic_reserves_status: str = "NOT_APPLICABLE"
    synthetic_reserves_refused_reason: str | None = None
    detection_delay_steps: int = 0
    hcmapc_runtime: HcmapcSessionRuntime | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


def _build_weather_step_from_dict(
    item: Mapping[str, Any],
    *,
    step_minutes: int,
    default_provenance: str,
) -> WeatherStep:
    if not isinstance(item, Mapping):
        raise ValueError("Weather record entry must be a JSON object.")
    raw_step = item.get("step", item.get("valid_step"))
    step = _validate_int_param(raw_step, "step", min_val=0)
    if "wind_speed_m_s" not in item or "wind_direction_from_deg" not in item:
        raise ValueError(
            f"Weather record at step {step} requires 'wind_speed_m_s' and 'wind_direction_from_deg'."
        )
    ws_val = item["wind_speed_m_s"]
    wd_val = item["wind_direction_from_deg"]
    if ws_val is None or wd_val is None or isinstance(ws_val, bool) or isinstance(wd_val, bool):
        raise ValueError(f"Weather record at step {step} has missing/invalid wind values.")
    ws_f = float(ws_val)
    wd_f = float(wd_val)
    if (
        not math.isfinite(ws_f)
        or not math.isfinite(wd_f)
        or ws_f < 0.0
        or ws_f <= -900.0
        or wd_f <= -900.0
    ):
        raise ValueError(f"Weather record at step {step} contains invalid/sentinel wind values.")
    norm_wdir = wd_f % 360.0
    temp_raw = item.get("temperature_c", float("nan"))
    rh_raw = item.get("relative_humidity_pct", float("nan"))
    precip_raw = item.get("precipitation_mm_per_10min", 0.0)
    try:
        temp_f = float(temp_raw) if temp_raw is not None and not isinstance(temp_raw, bool) else float("nan")
        rh_f = float(rh_raw) if rh_raw is not None and not isinstance(rh_raw, bool) else float("nan")
        precip_f = float(precip_raw) if precip_raw is not None and not isinstance(precip_raw, bool) else 0.0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Weather record at step {step} contains non-numeric weather fields.") from exc
    return WeatherStep(
        step=step,
        elapsed_minutes=step * int(step_minutes),
        temperature_c=temp_f,
        relative_humidity_pct=rh_f,
        wind_speed_m_s=ws_f,
        wind_direction_from_deg=norm_wdir,
        wind_direction_to_deg=wind_from_deg_to_to_deg(norm_wdir),
        wind_grid_vector=wind_from_deg_to_grid_vector(norm_wdir),
        precipitation_mm_per_10min=precip_f,
        provenance=str(item.get("provenance", default_provenance)),
    )


def _compute_session_weather_coverage(sess: SimulationSession, dataset: Any) -> dict[str, Any] | None:
    tl = sess.weather_timeline
    cur_step = int(sess.current_checkpoint.next_step_index)
    req_h = int(sess.horizon_steps)
    if tl is not None:
        return summarize_weather_coverage(
            tl,
            current_step=cur_step,
            requested_horizon_steps=req_h,
            decision_step=cur_step,
            causal_only=True,
        ).to_dict()
    if dataset.weather is not None:
        lifted = weather_timeline_from_dataset(
            dataset,
            policy=(
                sess.weather_continuation_policy
                or WeatherContinuationPolicy.CONTINUE_OBSERVED
            ),
        )
        return summarize_weather_coverage(
            lifted,
            current_step=cur_step,
            requested_horizon_steps=req_h,
            decision_step=cur_step,
            causal_only=True,
        ).to_dict()
    return None


class SimulationSessionManager:
    """Thread-safe manager for backend-owned live simulation sessions."""

    def __init__(self, catalogue: AuthoritativeCatalogue, *, max_sessions: int = MAX_SESSIONS) -> None:
        self.catalogue = catalogue
        self.max_sessions = max_sessions
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, SimulationSession] = OrderedDict()
        # Bounded LRU cache for deterministic baseline comparisons keyed by (scenario_id, seed, horizon_steps)
        self._comparison_memo: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()

    def _get_session(self, session_id: str) -> SimulationSession:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown simulation session_id {session_id!r}")
            self._sessions.move_to_end(session_id)
            return sess

    def create_session(
        self,
        scenario_id: str,
        *,
        seed: int | None = None,
        horizon_steps: int | None = None,
        policy_mode: str = "dispatch_from_checkpoint",
        max_operational_horizon_steps: int | None = None,
        weather_continuation_policy: str | None = None,
        weather_timeline: WeatherTimeline | None = None,
        use_synthetic_reserves: bool = True,
        detection_delay_steps: int = 0,
    ) -> dict[str, Any]:
        spec = self.catalogue.get_scenario_spec(scenario_id)
        dataset = self.catalogue.get_dataset(spec.dataset_id)
        identity = self.catalogue.get_identity(spec.dataset_id)
        eff_seed = spec.default_seed if seed is None else _validate_int_param(seed, "seed")
        if not isinstance(use_synthetic_reserves, bool):
            raise ValueError(
                f"use_synthetic_reserves must be a boolean (got {use_synthetic_reserves!r})"
            )
        eff_det_delay = _validate_int_param(
            detection_delay_steps, "detection_delay_steps", min_val=0
        )
        eff_max_op = (
            288
            if max_operational_horizon_steps is None
            else _validate_int_param(
                max_operational_horizon_steps,
                "max_operational_horizon_steps",
                min_val=1,
                max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
            )
        )
        max_initial_horizon = (
            144 if max_operational_horizon_steps is None else eff_max_op
        )
        eff_horizon = (
            spec.horizon_steps
            if horizon_steps is None
            else _validate_int_param(
                horizon_steps, "horizon_steps", min_val=1, max_val=max_initial_horizon
            )
        )
        if eff_horizon > eff_max_op:
            raise ValueError(
                f"horizon_steps ({eff_horizon}) exceeds max_operational_horizon_steps ({eff_max_op})."
            )
        eff_weather_pol: WeatherContinuationPolicy | None = None
        if weather_continuation_policy is not None:
            eff_weather_pol = WeatherContinuationPolicy(str(weather_continuation_policy))
            if spec.uses_estimated_real_profile and eff_weather_pol == WeatherContinuationPolicy.CONTINUE_SYNTHETIC:
                raise ValueError(
                    "CONTINUE_SYNTHETIC cannot be automatically enabled on real Ooty scenarios without an explicit synthetic configuration."
                )
        eff_tl: WeatherTimeline | None = weather_timeline
        if eff_tl is None and eff_weather_pol is not None and dataset.weather is not None:
            eff_tl = weather_timeline_from_dataset(
                dataset,
                policy=eff_weather_pol,
                require_wind=True,
                is_real_dataset=bool(spec.uses_estimated_real_profile),
            )
        elif eff_tl is not None:
            eff_weather_pol = eff_tl.continuation_policy
        allowed_modes = (
            "dispatch_from_checkpoint",
            "no_new_dispatch",
            "nearest_feasible",
            "risk_aware_dispatch",
            "rolling_horizon_fixed",
            "rolling_horizon",
            "adaptive_multi_agent",
            "hcmapc",
            "cooperative_predictive",
        )
        if policy_mode not in allowed_modes:
            raise ValueError(
                f"Unsupported policy_mode {policy_mode!r}; allowed={list(allowed_modes)}"
            )
        canonical_mode = "hcmapc" if policy_mode == "cooperative_predictive" else policy_mode
        base_sim_cfg = replace(
            spec.make_sim_config(seed=eff_seed, horizon_steps=eff_horizon),
            max_operational_horizon_steps=eff_max_op,
            weather_continuation_policy=eff_weather_pol,
        )
        is_real_ooty = (
            spec.dataset_id == "real_ooty_public_v1"
            or bool(spec.uses_estimated_real_profile)
            or "REAL" in str(dataset.dataset_status).upper()
        )
        eff_dataset = dataset
        session_dataset: Any | None = None
        eff_use_synth = False
        synth_status = "NOT_APPLICABLE"
        synth_refused_reason: str | None = None
        hc_runtime: HcmapcSessionRuntime | None = None

        if canonical_mode == "hcmapc":
            init_policy: Any = HoldIdleDispatchPolicy()
            hc_cfg = HcmapcConfig(
                checkpoint_step=spec.checkpoint_step,
                detection_delay_steps=eff_det_delay,
            )
            capture_kwargs = dict(spec.engine_kwargs())
            if is_real_ooty:
                eff_use_synth = False
                synth_status = "UNAVAILABLE"
                if use_synthetic_reserves:
                    synth_refused_reason = "SYNTHETIC_RESERVES_REFUSED_ON_REAL_OOTY_PUBLIC_V1"
            elif use_synthetic_reserves:
                syn_bundle = build_synthetic_reserve_catalogue(dataset=dataset)
                eff_dataset = replace(dataset, logistics=syn_bundle.logistics)
                session_dataset = eff_dataset
                capture_kwargs["units"] = syn_bundle.initial_units
                eff_use_synth = True
                synth_status = "SYNTHETIC_UNCALIBRATED_ACTIVE"
            else:
                eff_use_synth = False
                synth_status = "DISABLED"

            eff_trav = _resolve_hcmapc_traversability_policy(
                eff_dataset, TraversabilityPolicy(), hc_cfg
            )
            eff_agent_cfg = AgentSystemConfig(
                traversability=eff_trav,
                dispatch=DispatchConfig(
                    allow_multi_unit_same_target=bool(hc_cfg.allow_cooperative_coalitions),
                    max_units_per_target=max(
                        1,
                        int(hc_cfg.max_units_per_coalition)
                        if hc_cfg.allow_cooperative_coalitions
                        else 1,
                    ),
                ),
                phase10_enabled=True,
                enable_fatigue_tracking=True,
            )
            cp0 = capture_simulation_checkpoint(
                eff_dataset,
                at_step=0,
                boundary=CheckpointBoundary.POST_STEP,
                config=base_sim_cfg,
                spread_model=spec.make_spread_model(),
                dispatch_policy=init_policy,
                enable_agents=True,
                retain_history=True,
                weather_timeline=eff_tl,
                agent_config=eff_agent_cfg,
                **capture_kwargs,
            )
            hc_runtime = _init_hcmapc_runtime(
                cp0=cp0,
                spec=spec,
                eff_dataset=eff_dataset,
                hc_config=hc_cfg,
                traversability_policy=eff_trav,
                is_real_ooty=is_real_ooty,
                use_synthetic_reserves_requested=use_synthetic_reserves,
            )
        else:
            if canonical_mode == "nearest_feasible":
                init_policy = NearestFeasibleDispatchPolicy()
            elif canonical_mode == "risk_aware_dispatch":
                init_policy = RiskAwareDispatchPolicy()
            else:
                init_policy = HoldIdleDispatchPolicy()
            cp0 = capture_simulation_checkpoint(
                dataset,
                at_step=0,
                boundary=CheckpointBoundary.POST_STEP,
                config=base_sim_cfg,
                spread_model=spec.make_spread_model(),
                dispatch_policy=init_policy,
                enable_agents=True,
                retain_history=True,
                weather_timeline=eff_tl,
                **spec.engine_kwargs(),
            )
        _verify_cell_invariants(cp0.current_state.cell_state, eff_dataset, f"{spec.scenario_id}@0")
        now_utc = datetime.now(timezone.utc).isoformat()
        sess = SimulationSession(
            session_id=f"sim_sess_{uuid.uuid4().hex[:12]}",
            spec=spec,
            dataset_id=spec.dataset_id,
            dataset_identity=identity,
            seed=eff_seed,
            horizon_steps=eff_horizon,
            policy_mode=canonical_mode,
            initial_checkpoint=cp0,
            current_checkpoint=cp0,
            created_utc=now_utc,
            updated_utc=now_utc,
            status="READY",
            steps_completed=0,
            frames=[_serialize_frame(s, eff_dataset.grid.cell_area_ha) for s in cp0.snapshots],
            max_operational_horizon_steps=eff_max_op,
            weather_continuation_policy=eff_weather_pol,
            initial_weather_timeline=eff_tl,
            weather_timeline=eff_tl,
            session_dataset=session_dataset,
            use_synthetic_reserves_requested=use_synthetic_reserves,
            use_synthetic_reserves_active=eff_use_synth,
            synthetic_reserves_status=synth_status,
            synthetic_reserves_refused_reason=synth_refused_reason,
            detection_delay_steps=eff_det_delay,
            hcmapc_runtime=hc_runtime,
        )
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                evict_key = next(
                    (k for k, v in self._sessions.items() if v.status != "RUNNING"),
                    None,
                )
                if evict_key is None:
                    raise SessionStateError(
                        f"Maximum session capacity ({self.max_sessions}) reached; "
                        "all existing sessions are currently RUNNING."
                    )
                self._sessions.pop(evict_key, None)
            self._sessions[sess.session_id] = sess
        return self._serialize_session(sess, eff_dataset)

    def _advance_hcmapc_one_locked(
        self,
        sess: SimulationSession,
        eff_dataset: Any,
        cp: SimulationCheckpoint,
        step_idx: int,
        ws_resolved: Any | None,
    ) -> None:
        rt = sess.hcmapc_runtime
        assert rt is not None
        step_hours = float(cp.config.step_minutes) / 60.0
        is_detected = (
            rt.fleet_manager.is_incident_detected(step_idx)
            if rt.fleet_manager.ignition_records
            else True
        )
        prev_agent_ev_count = len(cp.agent_events)
        trace_entry: dict[str, Any] | None = None

        if step_idx < rt.hc_config.checkpoint_step or not is_detected:
            stage1 = prepare_stage1_checkpoint(cp, eff_dataset)
            nxt = advance_checkpoint_one_step(
                stage1,
                eff_dataset,
                override_dispatch_policy=HoldIdleDispatchPolicy(),
                weather_timeline=sess.weather_timeline,
            )
            _verify_cell_invariants(
                nxt.current_state.cell_state,
                eff_dataset,
                f"{sess.spec.scenario_id}@{nxt.next_step_index}",
            )
            nxt_ctrl = nxt.controller_snapshot
            if nxt_ctrl is not None:
                rt.fleet_manager.sync_incident_states(nxt_ctrl.states)
                if nxt_ctrl.logistics_manager is not None:
                    rt.fleet_manager.logistics_manager = nxt_ctrl.logistics_manager.clone(
                        retain_history=True, freeze_buffers=False
                    )
            rt.prev_step = step_idx
        else:
            stage1 = prepare_stage1_checkpoint(cp, eff_dataset)
            decision_ckpt = project_causal_decision_checkpoint(stage1)
            ctrl_stage1 = stage1.controller_snapshot
            assert ctrl_stage1 is not None
            rt.fleet_manager.sync_incident_states(ctrl_stage1.states)
            if ctrl_stage1.logistics_manager is not None:
                rt.fleet_manager.logistics_manager = ctrl_stage1.logistics_manager.clone(
                    retain_history=True, freeze_buffers=False
                )

            dec_out = rt.commander.decision_policy(
                decision_ckpt,
                eff_dataset,
                weather_timeline=sess.weather_timeline,
                fatigue_fractions=ctrl_stage1.fatigue_fractions,
                prev_step=rt.prev_step,
                traversability_policy=rt.traversability_policy,
            )
            dispatch_plan = dec_out["dispatch_plan"]
            logistics_plan = dec_out["logistics_plan"]
            forecast = dec_out["forecast"]
            interception = dec_out["interception"]
            tasks = dec_out["tasks"]

            if dec_out["should_replan"]:
                sess.replan_count += 1
                sess.optimization_steps_executed += 1
                if "WIND_SHIFT" in dec_out["trigger_reasons"]:
                    sess.wind_shift_replans_count += 1

            for d in dispatch_plan.decisions:
                rt.dispatch_step_by_unit.setdefault(d.unit_id, step_idx)
                eta_steps = int(
                    math.ceil(
                        max(0.0, d.route.estimated_travel_minutes)
                        / float(cp.config.step_minutes)
                    )
                )
                rt.eta_by_unit.setdefault(d.unit_id, step_idx + eta_steps)

            if logistics_plan is not None:
                for mob in logistics_plan.mobilisations:
                    rt.mobilisation_events_seen.add(mob.resource_id)
                    rt.dispatch_step_by_unit.setdefault(mob.resource_id, step_idx)
                    eta_steps = int(
                        math.ceil(
                            max(0.0, mob.total_eta_minutes) / float(cp.config.step_minutes)
                        )
                    )
                    rt.eta_by_unit.setdefault(mob.resource_id, step_idx + eta_steps)
                    mob_dict = mob.to_dict()
                    mob_dict["step"] = int(step_idx)
                    mob_dict["status"] = "MOBILISED"
                    rt.mobilisation_requests_history.append(mob_dict)
                for rf in logistics_plan.refills:
                    rf_dict = rf.to_dict()
                    rf_dict["step"] = int(step_idx)
                    rt.refill_requests_history.append(rf_dict)

            if (
                rt.fleet_manager.logistics_manager is None
                and int(dec_out["unclaimed_tasks_count"]) > 0
                and tasks
            ):
                rt.fleet_manager.request_reserve_mobilisation(
                    f"hcmapc_shortfall_step_{step_idx}",
                    tasks[0].fire_cell,
                    sim_state=decision_ckpt.current_state,
                    step=step_idx,
                    elapsed_minutes=float(step_idx * cp.config.step_minutes),
                    count=int(dec_out["unclaimed_tasks_count"]),
                )

            nxt = advance_checkpoint_one_step(
                stage1,
                eff_dataset,
                forced_dispatch_plan=dispatch_plan,
                forced_logistics_plan=logistics_plan,
                weather_timeline=sess.weather_timeline,
            )
            _verify_cell_invariants(
                nxt.current_state.cell_state,
                eff_dataset,
                f"{sess.spec.scenario_id}@{nxt.next_step_index}",
            )

            next_ctrl = nxt.controller_snapshot
            assert next_ctrl is not None
            for uid, u_post in next_ctrl.states.items():
                prof = getattr(u_post.spec, "resource_profile", None)
                hc = int(prof.capabilities.crew_size or 1) if prof is not None else 1
                is_active = u_post.status in (
                    UnitStatus.DISPATCHED,
                    UnitStatus.MOVING,
                    UnitStatus.SUPPRESSING,
                ) or u_post.lifecycle_state in (
                    ResourceLifecycleState.REFILLING,
                    ResourceLifecycleState.MOBILISING,
                )
                if is_active:
                    rt.personnel_hours += float(hc) * step_hours
                    if u_post.spec.resource_category in (
                        ResourceCategory.FIRE_ENGINE,
                        ResourceCategory.WATER_TENDER,
                    ):
                        rt.apparatus_hours += step_hours
                elif (
                    u_post.status == UnitStatus.AVAILABLE
                    and nxt.current_state.burning_count > 0
                ):
                    rt.idle_steps += 1
                if (
                    uid not in rt.actual_arrival_by_unit
                    and u_post.status == UnitStatus.SUPPRESSING
                ):
                    rt.actual_arrival_by_unit[uid] = step_idx + 1

            if next_ctrl.logistics_manager is not None:
                for rid, rec in next_ctrl.logistics_manager.records.items():
                    if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                        if rec.package.category in (
                            ResourceCategory.FIRE_ENGINE,
                            ResourceCategory.WATER_TENDER,
                        ):
                            rt.apparatus_hours += step_hours
                        rt.personnel_hours += (
                            float(rec.package.capabilities.crew_size or 1) * step_hours
                        )
                    if (
                        rid not in rt.actual_arrival_by_unit
                        and rec.location_kind == ResourceLocationKind.AT_INCIDENT
                        and rec.arrival_step is not None
                    ):
                        rt.actual_arrival_by_unit[rid] = int(rec.arrival_step)

            rt.fleet_manager.sync_incident_states(next_ctrl.states)
            if next_ctrl.logistics_manager is not None:
                rt.fleet_manager.logistics_manager = next_ctrl.logistics_manager.clone(
                    retain_history=True, freeze_buffers=False
                )

            rt.latest_forecast = forecast
            rt.latest_interception = interception
            rt.latest_clusters = dec_out["clusters"]
            rt.latest_tasks = tasks
            rt.latest_allocations = dec_out["agent_records"]
            rt.latest_verified_status = dec_out["verified_status"]
            rt.latest_terminal_status = dec_out["terminal_status"]
            rt.latest_unclaimed_tasks_count = int(dec_out["unclaimed_tasks_count"])
            rt.latest_coalition_cells = dec_out["coalition_cells"]
            rt.prev_step = step_idx

            curr_weather = (
                (float(ws_resolved.wind_direction_from_deg), float(ws_resolved.wind_speed_m_s))
                if ws_resolved is not None
                else None
            )
            new_evs = nxt.agent_events[prev_agent_ev_count:]
            trace_entry = {
                "step": int(step_idx),
                "burning_cells_before": int(stage1.current_state.burning_count),
                "weather_from_deg": round(curr_weather[0], 2) if curr_weather else None,
                "weather_speed_m_s": round(curr_weather[1], 2) if curr_weather else None,
                "wind_shift_triggered": "WIND_SHIFT" in dec_out["trigger_reasons"],
                "selected_candidate_id": (
                    f"hcmapc_step_{step_idx}" if dec_out["should_replan"] else None
                ),
                "selection_basis": "HC_MAPC_COOPERATIVE_PREDICTIVE",
                "verified_extinction_status": dec_out["verified_status"].value,
                "terminal_status": dec_out["terminal_status"].value,
                "replan_triggers": list(dec_out["trigger_reasons"]),
                "rollout_calls_executed": 0,
                "committed_dispatches": [
                    {
                        "unit_id": ev.unit_id,
                        "target_cell": [int(ev.target_cell[0]), int(ev.target_cell[1])]
                        if ev.target_cell
                        else None,
                        "engagement_cell": [
                            int(ev.engagement_cell[0]),
                            int(ev.engagement_cell[1]),
                        ]
                        if ev.engagement_cell
                        else None,
                        "reason": ev.reason or "",
                    }
                    for ev in new_evs
                    if ev.event_type.value == "ASSIGNMENT_CREATED"
                ],
                "burning_cells_after": int(nxt.current_state.burning_count),
                "burned_cells_after": int(nxt.current_state.burned_count),
                "suppressed_cells_after": int(nxt.current_state.suppressed_count),
            }
            sess.decision_trace.append(trace_entry)
            rt.step_traces.append({
                "step": int(step_idx),
                "elapsed_minutes": float(step_idx * cp.config.step_minutes),
                "replan_triggered": bool(dec_out["should_replan"]),
                "trigger_reasons": list(dec_out["trigger_reasons"]),
                "verified_status": dec_out["verified_status"].value,
                "terminal_status": dec_out["terminal_status"].value,
                "burning_cells": int(nxt.current_state.burning_count),
                "unclaimed_tasks_count": int(dec_out["unclaimed_tasks_count"]),
                "coalition_cells": [
                    [int(r), int(c)] for r, c in dec_out["coalition_cells"]
                ],
            })

        sess.current_checkpoint = nxt
        sess.steps_completed = int(nxt.steps_executed)
        if len(nxt.snapshots) >= len(sess.frames):
            for s in nxt.snapshots[len(sess.frames) :]:
                sess.frames.append(_serialize_frame(s, eff_dataset.grid.cell_area_ha))
        else:
            sess.frames = [
                _serialize_frame(s, eff_dataset.grid.cell_area_ha) for s in nxt.snapshots
            ]
        sess.updated_utc = datetime.now(timezone.utc).isoformat()
        if nxt.completed:
            if nxt.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                sess.status = "PAUSED_WEATHER_UNAVAILABLE"
                if nxt.weather_missing_report is not None:
                    sess.weather_missing_report = nxt.weather_missing_report.to_dict()
                    sess.pause_reason = nxt.weather_missing_report.reason_code
                    sess.terminal_reason_detail = nxt.weather_missing_report.detail
                else:
                    sess.pause_reason = "WEATHER_INPUT_EXHAUSTED"
                sess.terminal_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
                rt.latest_verified_status = VerifiedExtinctionStatus.WEATHER_INPUT_EXHAUSTED
                rt.latest_terminal_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED
            else:
                sess.status = "COMPLETED"
                sess.weather_missing_report = None
                sess.pause_reason = None
                v_stat, can_stat = _classify_verified_extinction_status(
                    nxt,
                    eff_dataset,
                    tasks=rt.latest_tasks,
                    logistics_manager=(
                        nxt.controller_snapshot.logistics_manager
                        if nxt.controller_snapshot is not None
                        else None
                    ),
                )
                rt.latest_verified_status = v_stat
                rt.latest_terminal_status = can_stat
                sess.terminal_status = can_stat.value
                _, term_d, _ = classify_incident_terminal_status(
                    nxt,
                    eff_dataset,
                    demand_assessment=sess.latest_resource_demand,
                    logistics_manager=(
                        nxt.controller_snapshot.logistics_manager
                        if nxt.controller_snapshot is not None
                        else None
                    ),
                )
                sess.terminal_reason_detail = term_d
                costs_dict = _compute_hcmapc_costs(rt, nxt).to_dict()
                ledger_dict = rt.fleet_manager.get_ledger().to_dict()
                shortfall_dicts = [s.to_dict() for s in rt.fleet_manager.shortfalls]
                if (
                    rt.synthetic_refusal_report is not None
                    and not any(
                        s.get("request_id") == rt.synthetic_refusal_report.request_id
                        for s in shortfall_dicts
                    )
                ):
                    shortfall_dicts.insert(0, rt.synthetic_refusal_report.to_dict())
                ext_verified = (
                    nxt.current_state.burning_count == 0
                    and not any(
                        int(s) >= int(nxt.next_step_index)
                        for s in nxt.pending_ignitions_dict()
                    )
                    and can_stat == IncidentTerminalStatus.EXTINGUISHED
                )
                rt.minimum_feasible_fleet_summary = {
                    "feasible": bool(ext_verified),
                    "selected_package_id": (
                        "session_configured_package" if ext_verified else None
                    ),
                    "evaluated_packages": [
                        {
                            "package_id": "session_configured_package",
                            "initial_units_count": len(
                                sess.initial_checkpoint.controller_snapshot.states
                                if sess.initial_checkpoint.controller_snapshot is not None
                                else ()
                            ),
                            "reserves_mobilised_count": len(rt.mobilisation_events_seen),
                            "extinction_verified": bool(ext_verified),
                            "verified_status": v_stat.value,
                            "terminal_status": can_stat.value,
                            "total_estimated_cost": costs_dict["total_estimated_cost"],
                            "total_configured": ledger_dict["total_configured"],
                        }
                    ],
                    "shortfalls": shortfall_dicts,
                    "synthetic_uncalibrated": not sess.spec.uses_estimated_real_profile,
                    "not_global_optimum_proof": True,
                    "optimality_scope": (
                        "MINIMUM_COST_FEASIBLE_AMONG_EVALUATED_ALTERNATIVES_NOT_GLOBAL_OPTIMALITY_PROOF"
                    ),
                    "calibration_status": "UNCALIBRATED",
                }

    def _advance_one_locked(self, sess: SimulationSession, dataset: Any) -> None:
        eff_dataset = sess.session_dataset if sess.session_dataset is not None else dataset
        cp = sess.current_checkpoint
        if cp.completed:
            sess.status = (
                "PAUSED_WEATHER_UNAVAILABLE"
                if cp.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
                else "COMPLETED"
            )
            return
        step_idx = cp.next_step_index
        # Check weather BEFORE Stage-1 pre-dispatch so weather exhaustion pauses strictly unmutated at step_idx.
        ws_resolved, _, pre_missing_rep = _resolve_interval_weather(
            eff_dataset,
            step_idx,
            cfg=cp.config,
            model=cp.spread_model_snapshot,
            weather_timeline_override=sess.weather_timeline,
        )
        if pre_missing_rep is not None:
            nxt = advance_checkpoint_one_step(
                cp, eff_dataset, weather_timeline=sess.weather_timeline
            )
            sess.current_checkpoint = nxt
            sess.steps_completed = int(nxt.steps_executed)
            sess.weather_missing_report = pre_missing_rep.to_dict()
            sess.pause_reason = pre_missing_rep.reason_code
            sess.terminal_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
            sess.terminal_reason_detail = pre_missing_rep.detail
            sess.status = "PAUSED_WEATHER_UNAVAILABLE"
            sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return

        if sess.policy_mode == "hcmapc":
            self._advance_hcmapc_one_locked(sess, eff_dataset, cp, step_idx, ws_resolved)
            return

        unit_speeds = _unit_speeds_for(sess.spec, dataset)
        override_policy: Any | None = None
        forced_plan: Any | None = None
        forced_log_plan: Any | None = None
        working_cp = cp
        trace_entry: dict[str, Any] | None = None
        prev_agent_ev_count = len(cp.agent_events)

        if sess.policy_mode == "no_new_dispatch":
            override_policy = HoldIdleDispatchPolicy()
        elif sess.policy_mode == "nearest_feasible":
            override_policy = NearestFeasibleDispatchPolicy()
        elif sess.policy_mode == "risk_aware_dispatch":
            override_policy = RiskAwareDispatchPolicy()
        elif sess.policy_mode == "adaptive_multi_agent":
            if step_idx < sess.spec.checkpoint_step:
                override_policy = HoldIdleDispatchPolicy()
            else:
                stage1 = prepare_stage1_checkpoint(cp, dataset)
                working_cp = stage1
                decision_ckpt = project_causal_decision_checkpoint(stage1)
                coord_cfg = ExtinctionCoordinatorConfig(
                    strategic_layer_enabled=True,
                    strategic_horizon_steps=_DEFAULT_STRATEGIC_HORIZON_STEPS,
                    replan_interval_steps=_DEFAULT_RH_REPLAN_INTERVAL,
                    wind_shift_angle_threshold_deg=_WIND_SHIFT_ANGLE_DEG,
                    wind_shift_speed_delta_m_s=_WIND_SHIFT_SPEED_M_S,
                    schedule_logistics=True,
                )
                ext_dec, next_ctx = coordinate_extinction_step(
                    decision_ckpt,
                    dataset,
                    prev_context=sess.coordinator_context,
                    config=coord_cfg,
                    weather_timeline=sess.weather_timeline,
                )
                sess.coordinator_context = next_ctx
                sess.latest_extinction_decision = ext_dec
                sess.latest_resource_demand = next_ctx.last_demand
                sess.last_strategic_assessment = next_ctx.last_strategic
                forced_plan = ext_dec.assignment_plan.dispatch_plan
                forced_log_plan = ext_dec.logistics_plan
                if ext_dec.replan_trigger.should_replan:
                    sess.replan_count += 1
                    sess.optimization_steps_executed += 1
                    if any(
                        c.startswith("WIND_SHIFT_TRIGGERED") or c == "DEFERRED_WIND_SHIFT_CLEARED"
                        for c in ext_dec.replan_trigger.trigger_codes
                    ):
                        sess.wind_shift_replans_count += 1
                    sess.resource_demand_history.append(dict(ext_dec.demand_summary))
                curr_weather = (
                    (float(ws_resolved.wind_direction_from_deg), float(ws_resolved.wind_speed_m_s))
                    if ws_resolved is not None
                    else None
                )
                trace_entry = {
                    "step": int(step_idx),
                    "burning_cells_before": int(stage1.current_state.burning_count),
                    "weather_from_deg": round(curr_weather[0], 2) if curr_weather else None,
                    "weather_speed_m_s": round(curr_weather[1], 2) if curr_weather else None,
                    "wind_shift_triggered": any(
                        "WIND_SHIFT_TRIGGERED" in c for c in ext_dec.replan_trigger.trigger_codes
                    ),
                    "selected_candidate_id": f"adaptive_step_{step_idx}" if ext_dec.replan_trigger.should_replan else None,
                    "selection_basis": "ADAPTIVE_MULTI_AGENT_EXTINCTION" if ext_dec.replan_trigger.should_replan else "ADAPTIVE_HOLD_STEADY",
                    "terminal_status": ext_dec.terminal_status.value,
                    "extinction_feasible": bool(ext_dec.extinction_feasible),
                    "replan_triggers": list(ext_dec.replan_trigger.trigger_codes),
                    "rollout_calls_executed": 0,
                    "strategic_assessment": ext_dec.demand_summary.get("strategic_summary"),
                    "wind_shift_strategic_impact": ext_dec.demand_summary.get("wind_shift_strategic_impact"),
                }
        elif sess.policy_mode in ("rolling_horizon", "rolling_horizon_fixed"):
            # Genuine Phase 7.3 closed-loop rolling-horizon decision step.
            use_wind_shift = sess.policy_mode == "rolling_horizon"
            if step_idx < sess.spec.checkpoint_step:
                override_policy = HoldIdleDispatchPolicy()
            else:
                steps_since_cp = step_idx - sess.spec.checkpoint_step
                is_replan = (steps_since_cp % _DEFAULT_RH_REPLAN_INTERVAL) == 0
                curr_weather: tuple[float, float] | None = None
                wind_shift_triggered = False
                angle_delta: float | None = None
                speed_delta: float | None = None
                if ws_resolved is not None:
                    curr_weather = (float(ws_resolved.wind_direction_from_deg), float(ws_resolved.wind_speed_m_s))
                    if use_wind_shift and sess.last_decision_weather is not None:
                        prev_deg, prev_spd = sess.last_decision_weather
                        angle_delta = abs(((curr_weather[0] - prev_deg + 540.0) % 360.0) - 180.0)
                        speed_delta = abs(curr_weather[1] - prev_spd)
                        if angle_delta >= _WIND_SHIFT_ANGLE_DEG or speed_delta >= _WIND_SHIFT_SPEED_M_S:
                            is_replan = True
                            wind_shift_triggered = True
                            sess.wind_shift_replans_count += 1
                if is_replan:
                    stage1 = prepare_stage1_checkpoint(cp, dataset)
                    working_cp = stage1
                    if curr_weather is not None:
                        sess.last_decision_weather = curr_weather
                    selected_cid: str | None = None
                    step_rollouts = 0
                    step_strat_summary: dict[str, Any] | None = None
                    step_ws_impact: dict[str, Any] | None = None
                    step_sel_basis: str | None = None
                    step_marg_saved: float | None = None
                    if stage1.current_state.burning_count > 0:
                        sess.replan_count += 1
                        step_strat = None
                        try:
                            if use_wind_shift:
                                causal_s1 = project_causal_decision_checkpoint(stage1)
                                step_strat = assess_strategic_containment(
                                    causal_s1,
                                    dataset,
                                    config=StrategicPlanConfig(
                                        strategic_horizon_steps=_DEFAULT_STRATEGIC_HORIZON_STEPS
                                    ),
                                    weather_timeline=sess.weather_timeline,
                                )
                                step_strat_summary = step_strat.to_trace_summary()
                                if wind_shift_triggered and sess.last_strategic_assessment is not None:
                                    active_tgts = tuple(
                                        u.assigned_target.fire_cell
                                        for u in (
                                            stage1.controller_snapshot.states.values()
                                            if stage1.controller_snapshot
                                            else ()
                                        )
                                        if u.assigned_target is not None
                                    )
                                    step_ws_impact = evaluate_wind_shift_strategic_impact(
                                        sess.last_strategic_assessment,
                                        step_strat,
                                        active_assigned_targets=active_tgts,
                                    ).to_dict()
                                sess.last_strategic_assessment = step_strat
                            try:
                                sess.latest_resource_demand = estimate_incident_resource_demand(
                                    project_causal_decision_checkpoint(stage1),
                                    dataset,
                                    strategic_assessment=step_strat,
                                    previous_assessment=sess.latest_resource_demand,
                                    recalculation_reason=(
                                        "WIND_SHIFT_TRIGGERED"
                                        if wind_shift_triggered
                                        else "SESSION_REPLAN_BOUNDARY"
                                    ),
                                    weather_timeline=sess.weather_timeline,
                                )
                                sess.resource_demand_history.append(
                                    sess.latest_resource_demand.to_summary_dict()
                                )
                            except Exception:
                                logger.debug("Resource demand estimation skipped at step %s", step_idx, exc_info=True)
                            opt_payload, winner_plan = _run_phase72_at_stage1(
                                stage1,
                                dataset,
                                unit_speeds,
                                rollout_horizon_steps=_DEFAULT_RH_LOOKAHEAD_STEPS,
                                max_candidates=_DEFAULT_RH_MAX_CANDIDATES,
                                max_targets=_DEFAULT_RH_MAX_TARGETS,
                                short_circuit_trivial_single_candidate=True,
                                strategic_assessment=step_strat,
                                separate_baseline_anchors=use_wind_shift,
                                weather_timeline=sess.weather_timeline,
                            )
                            sess.optimization_payload = opt_payload
                            sess.winner_plan = winner_plan
                            forced_plan = winner_plan
                            selected_cid = opt_payload.get("selected_operational_candidate_id") or opt_payload.get("official_winner_candidate_id")
                            step_sel_basis = opt_payload.get("selection_basis")
                            step_marg_saved = opt_payload.get("marginal_spread_saved_ha")
                            step_rollouts = int(opt_payload.get("total_rollout_calls_executed", 0))
                            sess.total_rollout_calls_executed += step_rollouts
                            sess.optimization_steps_executed += 1
                        except Exception:
                            logger.exception(
                                "Phase 7.3 rolling-horizon optimization failed at step %s for %s",
                                step_idx,
                                sess.spec.scenario_id,
                            )
                            sess.fallback_steps_count += 1
                            forced_plan = None
                    trace_entry = {
                        "step": int(step_idx),
                        "burning_cells_before": int(stage1.current_state.burning_count),
                        "weather_from_deg": round(curr_weather[0], 2) if curr_weather else None,
                        "weather_speed_m_s": round(curr_weather[1], 2) if curr_weather else None,
                        "wind_shift_triggered": wind_shift_triggered,
                        "wind_shift_angle_delta_deg": round(angle_delta, 1) if angle_delta is not None else None,
                        "wind_shift_speed_delta_m_s": round(speed_delta, 2) if speed_delta is not None else None,
                        "selected_candidate_id": selected_cid,
                        "selection_basis": step_sel_basis,
                        "marginal_spread_saved_ha": step_marg_saved,
                        "rollout_calls_executed": step_rollouts,
                        "strategic_assessment": step_strat_summary,
                        "wind_shift_strategic_impact": step_ws_impact,
                    }
                override_policy = RiskAwareDispatchPolicy()
        else:
            # dispatch_from_checkpoint: hold idle before checkpoint, optimize at checkpoint, follow-on thereafter.
            if step_idx < sess.spec.checkpoint_step:
                override_policy = HoldIdleDispatchPolicy()
            elif step_idx == sess.spec.checkpoint_step:
                stage1 = prepare_stage1_checkpoint(cp, dataset)
                working_cp = stage1
                if stage1.current_state.burning_count > 0:
                    sess.replan_count += 1
                    try:
                        opt_payload, winner_plan = _run_phase72_at_stage1(
                            stage1,
                            dataset,
                            unit_speeds,
                            weather_timeline=sess.weather_timeline,
                        )
                        sess.optimization_payload = opt_payload
                        sess.winner_plan = winner_plan
                        forced_plan = winner_plan
                        sess.total_rollout_calls_executed += int(
                            opt_payload.get("total_rollout_calls_executed", 0)
                        )
                        sess.optimization_steps_executed += 1
                    except Exception:
                        logger.exception("Phase 7.2 optimization failed at live step %s for %s", step_idx, sess.spec.scenario_id)
                        sess.fallback_steps_count += 1
                        forced_plan = None
                override_policy = NearestFeasibleDispatchPolicy()
            else:
                override_policy = NearestFeasibleDispatchPolicy()

        nxt = advance_checkpoint_one_step(
            working_cp,
            dataset,
            forced_dispatch_plan=forced_plan,
            forced_logistics_plan=forced_log_plan,
            override_dispatch_policy=override_policy,
            weather_timeline=sess.weather_timeline,
        )
        _verify_cell_invariants(nxt.current_state.cell_state, dataset, f"{sess.spec.scenario_id}@{nxt.next_step_index}")
        if trace_entry is not None:
            new_evs = nxt.agent_events[prev_agent_ev_count:]
            trace_entry["committed_dispatches"] = [
                {
                    "unit_id": ev.unit_id,
                    "target_cell": [int(ev.target_cell[0]), int(ev.target_cell[1])]
                    if ev.target_cell
                    else None,
                    "engagement_cell": [int(ev.engagement_cell[0]), int(ev.engagement_cell[1])]
                    if ev.engagement_cell
                    else None,
                    "reason": ev.reason or "",
                }
                for ev in new_evs
                if ev.event_type.value == "ASSIGNMENT_CREATED"
            ]
            trace_entry["burning_cells_after"] = int(nxt.current_state.burning_count)
            trace_entry["burned_cells_after"] = int(nxt.current_state.burned_count)
            trace_entry["suppressed_cells_after"] = int(nxt.current_state.suppressed_count)
            sess.decision_trace.append(trace_entry)
        sess.current_checkpoint = nxt
        sess.steps_completed = int(nxt.steps_executed)
        if len(nxt.snapshots) >= len(sess.frames):
            for s in nxt.snapshots[len(sess.frames) :]:
                sess.frames.append(_serialize_frame(s, dataset.grid.cell_area_ha))
        else:
            sess.frames = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in nxt.snapshots]
        sess.updated_utc = datetime.now(timezone.utc).isoformat()
        if nxt.completed:
            if nxt.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                sess.status = "PAUSED_WEATHER_UNAVAILABLE"
                if nxt.weather_missing_report is not None:
                    sess.weather_missing_report = nxt.weather_missing_report.to_dict()
                    sess.pause_reason = nxt.weather_missing_report.reason_code
                    sess.terminal_reason_detail = nxt.weather_missing_report.detail
                else:
                    sess.pause_reason = "WEATHER_INPUT_EXHAUSTED"
                sess.terminal_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
            else:
                sess.status = "COMPLETED"
                sess.weather_missing_report = None
                sess.pause_reason = None
                term_s, term_d, _ = classify_incident_terminal_status(
                    nxt,
                    dataset,
                    demand_assessment=sess.latest_resource_demand,
                    logistics_manager=(
                        getattr(nxt.controller_snapshot, "logistics_manager", None)
                        if nxt.controller_snapshot is not None
                        else None
                    ),
                )
                sess.terminal_status = term_s.value
                sess.terminal_reason_detail = term_d

    def advance_session(self, session_id: str, *, steps: int = 1) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > HARD_MAX_OPERATIONAL_HORIZON_STEPS:
                raise ValueError(
                    f"steps must be an integer in 1..{HARD_MAX_OPERATIONAL_HORIZON_STEPS} (got {steps!r})"
                )
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before advancing."
                )
            if sess.status == "PAUSED_WEATHER_UNAVAILABLE":
                raise SessionStateError(
                    f"Session {session_id!r} is paused due to exhausted/missing weather inputs; update session weather before advancing."
                )
            if sess.status == "COMPLETED" or sess.current_checkpoint.completed:
                if sess.current_checkpoint.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                    sess.status = "PAUSED_WEATHER_UNAVAILABLE"
                    raise SessionStateError(
                        f"Session {session_id!r} is paused due to exhausted/missing weather inputs."
                    )
                sess.status = "COMPLETED"
                return self._serialize_session(sess, dataset)
            sess.status = "RUNNING"
            try:
                for _ in range(steps):
                    if sess.current_checkpoint.completed:
                        break
                    self._advance_one_locked(sess, dataset)
                if not sess.current_checkpoint.completed and sess.status != "PAUSED_WEATHER_UNAVAILABLE":
                    sess.status = "READY"
            except Exception as exc:
                sess.status = "FAILED"
                sess.error_message = str(exc)
                raise
            return self._serialize_session(sess, dataset)

    def pause_session(self, session_id: str) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before pausing."
                )
            if not sess.current_checkpoint.completed:
                sess.status = "PAUSED"
                sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def resume_session(self, session_id: str) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before resuming."
                )
            if not sess.current_checkpoint.completed:
                sess.status = "READY"
                sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def reset_session(self, session_id: str) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            sess.current_checkpoint = sess.initial_checkpoint
            sess.steps_completed = 0
            sess.status = "READY"
            sess.error_message = None
            sess.optimization_payload = None
            sess.winner_plan = None
            sess.comparison_cache = None
            sess.last_decision_weather = None
            sess.replan_count = 0
            sess.wind_shift_replans_count = 0
            sess.optimization_steps_executed = 0
            sess.fallback_steps_count = 0
            sess.total_rollout_calls_executed = 0
            sess.decision_trace = []
            sess.last_strategic_assessment = None
            sess.latest_resource_demand = None
            sess.resource_demand_history = []
            sess.coordinator_context = None
            sess.latest_extinction_decision = None
            sess.weather_timeline = sess.initial_weather_timeline
            sess.weather_missing_report = None
            sess.pause_reason = None
            sess.terminal_status = None
            sess.terminal_reason_detail = None
            if sess.policy_mode == "hcmapc" and sess.hcmapc_runtime is not None:
                is_real_ooty = (
                    sess.spec.dataset_id == "real_ooty_public_v1"
                    or bool(sess.spec.uses_estimated_real_profile)
                    or "REAL" in str(dataset.dataset_status).upper()
                )
                sess.hcmapc_runtime = _init_hcmapc_runtime(
                    cp0=sess.initial_checkpoint,
                    spec=sess.spec,
                    eff_dataset=dataset,
                    hc_config=sess.hcmapc_runtime.hc_config,
                    traversability_policy=sess.hcmapc_runtime.traversability_policy,
                    is_real_ooty=is_real_ooty,
                    use_synthetic_reserves_requested=sess.use_synthetic_reserves_requested,
                )
            sess.frames = [
                _serialize_frame(s, dataset.grid.cell_area_ha)
                for s in sess.initial_checkpoint.snapshots
            ]
            sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def update_session_weather(
        self,
        session_id: str,
        *,
        timeline_payload: Mapping[str, Any] | None = None,
        records: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] | None = None,
        continuation_policy: str | None = None,
        require_humidity: bool | None = None,
        require_temperature: bool | None = None,
    ) -> dict[str, Any]:
        """Attach or extend per-session weather observations, forecasts, or seeded synthetic continuation without mutating shared datasets."""
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.status == "RUNNING":
                raise SessionStateError(
                    f"Cannot update weather while session {session_id!r} is RUNNING."
                )
            base_tl = sess.weather_timeline
            if base_tl is None and dataset.weather is not None:
                base_tl = weather_timeline_from_dataset(
                    dataset,
                    policy=(
                        sess.weather_continuation_policy
                        or WeatherContinuationPolicy.CONTINUE_OBSERVED
                    ),
                    is_real_dataset=bool(sess.spec.uses_estimated_real_profile),
                )
            cur_step_min = int(sess.current_checkpoint.config.step_minutes)
            obs_list: list[ObservedWeatherRecord] = list(base_tl.observed) if base_tl is not None else []
            fc_list: list[ForecastWeatherRecord] = list(base_tl.forecasts) if base_tl is not None else []
            synth_cfg: SyntheticWeatherConfig | None = (
                base_tl.synthetic_config if base_tl is not None else None
            )
            eff_pol = (
                WeatherContinuationPolicy(str(continuation_policy))
                if continuation_policy is not None
                else (
                    base_tl.continuation_policy
                    if base_tl is not None
                    else (
                        sess.weather_continuation_policy
                        or WeatherContinuationPolicy.CONTINUE_OBSERVED
                    )
                )
            )
            req_hum = bool(
                require_humidity
                if require_humidity is not None
                else (base_tl.require_humidity if base_tl is not None else False)
            )
            req_temp = bool(
                require_temperature
                if require_temperature is not None
                else (base_tl.require_temperature if base_tl is not None else False)
            )

            if timeline_payload is not None:
                if not isinstance(timeline_payload, Mapping):
                    raise ValueError("'timeline' must be a JSON object.")
                raw_obs = timeline_payload.get("observed", ())
                raw_fc = timeline_payload.get("forecasts", ())
                if raw_obs is not None and (
                    not isinstance(raw_obs, Sequence)
                    or isinstance(raw_obs, (str, bytes, bytearray))
                ):
                    raise ValueError("'timeline.observed' must be a JSON array.")
                if raw_fc is not None and (
                    not isinstance(raw_fc, Sequence)
                    or isinstance(raw_fc, (str, bytes, bytearray))
                ):
                    raise ValueError("'timeline.forecasts' must be a JSON array.")
                if raw_obs:
                    for item in raw_obs:
                        ws = _build_weather_step_from_dict(
                            item, step_minutes=cur_step_min, default_provenance="SESSION_OBSERVED_WEATHER"
                        )
                        obs_list.append(
                            ObservedWeatherRecord(
                                weather_step=ws,
                                observation_step=ws.step,
                                valid_interval_start_min=ws.elapsed_minutes,
                                valid_interval_end_min=ws.elapsed_minutes + cur_step_min,
                                source=str(item.get("source", "session_observed_api")),
                            )
                        )
                if raw_fc:
                    for item in raw_fc:
                        ws = _build_weather_step_from_dict(
                            item, step_minutes=cur_step_min, default_provenance="SESSION_FORECAST_WEATHER"
                        )
                        issue_step = _validate_int_param(
                            item.get("issue_step", 0), "issue_step", min_val=0
                        )
                        fc_list.append(
                            ForecastWeatherRecord(
                                weather_step=ws,
                                forecast_id=str(item.get("forecast_id", f"fc_step_{ws.step}")),
                                issue_step=issue_step,
                                valid_step=ws.step,
                                source=str(item.get("source", "session_forecast_api")),
                                uncertainty_note=str(
                                    item.get("uncertainty_note", "SESSION_FORECAST_SUPPLY")
                                ),
                            )
                        )
                raw_synth = timeline_payload.get("synthetic_config")
                if raw_synth is not None and not isinstance(raw_synth, Mapping):
                    raise ValueError("'timeline.synthetic_config' must be a JSON object.")
                if isinstance(raw_synth, Mapping):
                    synth_cfg = SyntheticWeatherConfig(
                        seed=_validate_int_param(raw_synth.get("seed", sess.seed), "synthetic_config.seed"),
                        step_minutes=cur_step_min,
                        start_step=_validate_int_param(
                            raw_synth.get("start_step", int(sess.current_checkpoint.next_step_index)),
                            "synthetic_config.start_step",
                            min_val=0,
                        ),
                        initial_wind_speed_m_s=float(raw_synth.get("initial_wind_speed_m_s", 5.0)),
                        initial_wind_direction_from_deg=float(
                            raw_synth.get("initial_wind_direction_from_deg", 240.0)
                        ),
                        uncertainty_note=str(
                            raw_synth.get(
                                "uncertainty_note", "SYNTHETIC_UNVALIDATED_FUTURE_WEATHER"
                            )
                        ),
                        allow_on_real_dataset=bool(raw_synth.get("allow_on_real_dataset", False)),
                    )
            if records is not None:
                if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
                    raise ValueError("'records' must be a JSON array.")
                for item in records:
                    if not isinstance(item, Mapping):
                        raise ValueError("Weather record entry must be a JSON object.")
                    cat = str(item.get("category", "FORECAST")).upper()
                    ws = _build_weather_step_from_dict(
                        item, step_minutes=cur_step_min, default_provenance=f"SESSION_{cat}_WEATHER"
                    )
                    if cat == "OBSERVED":
                        obs_list.append(
                            ObservedWeatherRecord(
                                weather_step=ws,
                                observation_step=ws.step,
                                valid_interval_start_min=ws.elapsed_minutes,
                                valid_interval_end_min=ws.elapsed_minutes + cur_step_min,
                                source=str(item.get("source", "session_observed_api")),
                            )
                        )
                    else:
                        issue_step = _validate_int_param(
                            item.get("issue_step", int(sess.current_checkpoint.next_step_index)),
                            "issue_step",
                            min_val=0,
                        )
                        fc_list.append(
                            ForecastWeatherRecord(
                                weather_step=ws,
                                forecast_id=str(item.get("forecast_id", f"fc_step_{ws.step}")),
                                issue_step=issue_step,
                                valid_step=ws.step,
                                source=str(item.get("source", "session_forecast_api")),
                                uncertainty_note=str(
                                    item.get("uncertainty_note", "SESSION_FORECAST_SUPPLY")
                                ),
                            )
                        )

            if not obs_list and not fc_list and synth_cfg is None and eff_pol != WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE:
                raise ValueError(
                    "Provide observed/forecast weather records or a valid synthetic_config to update session weather."
                )
            if (
                eff_pol == WeatherContinuationPolicy.CONTINUE_SYNTHETIC
                and sess.spec.uses_estimated_real_profile
                and (synth_cfg is None or not synth_cfg.allow_on_real_dataset)
            ):
                raise ValueError(
                    "CONTINUE_SYNTHETIC requires explicit opt-in (allow_on_real_dataset=True) on real Ooty scenarios."
                )

            new_tl = WeatherTimeline(
                observed=tuple(obs_list),
                forecasts=tuple(fc_list),
                synthetic_config=synth_cfg,
                continuation_policy=eff_pol,
                step_minutes=cur_step_min,
                require_wind=True,
                require_humidity=req_hum,
                require_temperature=req_temp,
                is_real_dataset=bool(sess.spec.uses_estimated_real_profile),
                source_name=f"session:{sess.session_id}",
            )
            sess.weather_timeline = new_tl
            sess.weather_continuation_policy = eff_pol
            sess.comparison_cache = None

            cp = sess.current_checkpoint
            if cp.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                res_k = resolve_weather_for_step(new_tl, int(cp.next_step_index))
                if res_k.is_available and cp.next_step_index < sess.horizon_steps:
                    resumed_cfg = replace(
                        cp.config,
                        horizon_steps=int(sess.horizon_steps),
                        max_operational_horizon_steps=int(sess.max_operational_horizon_steps),
                        weather_continuation_policy=eff_pol,
                    )
                    sess.current_checkpoint = replace(
                        cp,
                        config=resumed_cfg,
                        original_horizon_steps=int(sess.horizon_steps),
                        completed=False,
                        completion_reason=CompletionReason.HORIZON_REACHED,
                        weather_missing_report=None,
                        checkpoint_digest="",
                    )
                    sess.status = "READY"
                    sess.weather_missing_report = None
                    sess.pause_reason = None
                    sess.terminal_status = IncidentTerminalStatus.ACTIVE.value
                    sess.terminal_reason_detail = None
                elif res_k.missing_report is not None:
                    sess.weather_missing_report = res_k.missing_report.to_dict()
            sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def extend_session_horizon(
        self,
        session_id: str,
        *,
        target_horizon_steps: int | None = None,
        additional_steps: int | None = None,
    ) -> dict[str, Any]:
        """Extend the operational horizon cleanly for an unextinguished session within configured bounds."""
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.status == "RUNNING":
                raise SessionStateError(
                    f"Cannot extend horizon while session {session_id!r} is RUNNING."
                )
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before extending."
                )
            if (target_horizon_steps is None) == (additional_steps is None):
                raise ValueError(
                    "Provide exactly one of target_horizon_steps or additional_steps."
                )
            new_horizon = (
                _validate_int_param(
                    target_horizon_steps,
                    "target_horizon_steps",
                    min_val=sess.horizon_steps + 1,
                    max_val=sess.max_operational_horizon_steps,
                )
                if target_horizon_steps is not None
                else int(sess.horizon_steps)
                + _validate_int_param(additional_steps, "additional_steps", min_val=1)
            )
            if new_horizon > sess.max_operational_horizon_steps:
                raise ValueError(
                    f"Requested horizon {new_horizon} exceeds session max_operational_horizon_steps ({sess.max_operational_horizon_steps})."
                )
            cp = sess.current_checkpoint
            if cp.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE:
                raise SessionStateError(
                    f"Session {session_id!r} already terminated with EXTINGUISHED_NO_ACTIVE_FIRE; cannot extend horizon."
                )
            new_cfg = replace(
                cp.config,
                horizon_steps=int(new_horizon),
                max_operational_horizon_steps=int(sess.max_operational_horizon_steps),
                weather_continuation_policy=sess.weather_continuation_policy,
            )
            ws_res, _, missing_rep = _resolve_interval_weather(
                dataset,
                int(cp.next_step_index),
                cfg=new_cfg,
                model=cp.spread_model_snapshot,
                weather_timeline_override=sess.weather_timeline,
            )
            sess.horizon_steps = int(new_horizon)
            sess.comparison_cache = None
            if missing_rep is not None:
                sess.current_checkpoint = replace(
                    cp,
                    config=new_cfg,
                    original_horizon_steps=int(new_horizon),
                    completed=True,
                    completion_reason=CompletionReason.WEATHER_INPUT_EXHAUSTED,
                    weather_missing_report=missing_rep,
                    checkpoint_digest="",
                )
                sess.status = "PAUSED_WEATHER_UNAVAILABLE"
                sess.weather_missing_report = missing_rep.to_dict()
                sess.pause_reason = missing_rep.reason_code
                sess.terminal_status = IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
                sess.terminal_reason_detail = missing_rep.detail
            else:
                sess.current_checkpoint = replace(
                    cp,
                    config=new_cfg,
                    original_horizon_steps=int(new_horizon),
                    completed=False,
                    completion_reason=CompletionReason.HORIZON_REACHED,
                    weather_missing_report=None,
                    checkpoint_digest="",
                )
                if sess.status in ("COMPLETED", "PAUSED_WEATHER_UNAVAILABLE"):
                    sess.status = "READY"
                sess.weather_missing_report = None
                sess.pause_reason = None
                sess.terminal_status = IncidentTerminalStatus.ACTIVE.value
                sess.terminal_reason_detail = None
            sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def get_session(self, session_id: str, *, include_comparison: bool = False) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            return self._serialize_session(sess, dataset, include_comparison=include_comparison)

    def get_session_state(self, session_id: str, *, step: int | None = None) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if not sess.frames:
                raise RuntimeError("Session has no frames")
            if step is None:
                frame = sess.frames[-1]
            else:
                step_idx = _validate_int_param(
                    step, "step", min_val=0, max_val=len(sess.frames) - 1
                )
                frame = sess.frames[step_idx]
            return {
                "source": "LIVE_PYTHON_BACKEND",
                "session_id": sess.session_id,
                "engine_simulation_id": sess.current_checkpoint.simulation_id,
                "scenario_id": sess.spec.scenario_id,
                "dataset_id": sess.dataset_id,
                "dataset_identity": sess.dataset_identity,
                "status": sess.status,
                "current_step": int(sess.current_checkpoint.current_state.step),
                "steps_completed": int(sess.steps_completed),
                "total_steps": int(sess.horizon_steps),
                "completed": bool(sess.current_checkpoint.completed),
                "frame": frame,
                "routes": _extract_routes(
                    dataset,
                    sess.current_checkpoint.agent_events,
                    _unit_speeds_for(sess.spec, dataset),
                ),
            }

    def _compute_comparison_bundle(
        self,
        spec: CuratedScenarioSpec,
        seed: int,
        horizon_steps: int,
        *,
        precomputed_rolling_horizon_run: dict[str, Any] | None = None,
        precomputed_hcmapc_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        memo_key = (spec.scenario_id, seed, horizon_steps)
        with self._lock:
            if memo_key in self._comparison_memo:
                self._comparison_memo.move_to_end(memo_key)
                return self._comparison_memo[memo_key]

        dataset = self.catalogue.get_dataset(spec.dataset_id)
        identity = self.catalogue.get_identity(spec.dataset_id)
        unit_speeds = _unit_speeds_for(spec, dataset)
        kwargs = spec.engine_kwargs()

        res_hold = run_simulation(
            dataset,
            config=spec.make_sim_config(seed=seed, horizon_steps=horizon_steps),
            spread_model=spec.make_spread_model(),
            dispatch_policy=HoldIdleDispatchPolicy(),
            **kwargs,
        )
        res_nearest = run_simulation(
            dataset,
            config=spec.make_sim_config(seed=seed, horizon_steps=horizon_steps),
            spread_model=spec.make_spread_model(),
            dispatch_policy=NearestFeasibleDispatchPolicy(),
            **kwargs,
        )

        # Build checkpoint-optimized dispatch run and genuine Phase 7.3 rolling-horizon run from HoldIdle[0..cp-1]
        opt_payload: dict[str, Any] | None = None
        cp_step = min(spec.checkpoint_step, max(0, horizon_steps - 1))
        opt_frames: list[dict[str, Any]] | None = None
        opt_routes: dict[str, Any] = {}
        opt_events: list[dict[str, Any]] = []
        opt_sim_id = res_hold.simulation_id
        opt_reason = res_hold.metrics.completion_reason.value
        opt_diag: dict[str, Any] | None = None
        opt_fuel_tol = bool(res_hold.metrics.fuel_mass_within_tolerance)
        opt_fuel_err = float(res_hold.metrics.fuel_mass_conservation_error_kg)
        rh_frames: list[dict[str, Any]] | None = None
        rh_routes: dict[str, Any] = {}
        rh_events: list[dict[str, Any]] = []
        rh_trace: list[dict[str, Any]] = []
        rh_sim_id = res_hold.simulation_id
        rh_reason = res_hold.metrics.completion_reason.value
        rh_diag: dict[str, Any] | None = None
        rh_fuel_tol = bool(res_hold.metrics.fuel_mass_within_tolerance)
        rh_fuel_err = float(res_hold.metrics.fuel_mass_conservation_error_kg)
        rhf_frames: list[dict[str, Any]] | None = None
        rhf_routes: dict[str, Any] = {}
        rhf_events: list[dict[str, Any]] = []
        rhf_sim_id = res_hold.simulation_id
        rhf_reason = res_hold.metrics.completion_reason.value
        rhf_diag: dict[str, Any] | None = None
        rhf_fuel_tol = bool(res_hold.metrics.fuel_mass_within_tolerance)
        rhf_fuel_err = float(res_hold.metrics.fuel_mass_conservation_error_kg)
        ra_frames: list[dict[str, Any]] | None = None
        ra_routes: dict[str, Any] = {}
        ra_events: list[dict[str, Any]] = []
        ra_sim_id = res_hold.simulation_id
        ra_reason = res_hold.metrics.completion_reason.value
        ra_diag: dict[str, Any] | None = None
        ra_fuel_tol = bool(res_hold.metrics.fuel_mass_within_tolerance)
        ra_fuel_err = float(res_hold.metrics.fuel_mass_conservation_error_kg)
        if cp_step > 0:
            cp_base = capture_simulation_checkpoint(
                dataset,
                at_step=0,
                boundary=CheckpointBoundary.POST_STEP,
                config=spec.make_sim_config(seed=seed, horizon_steps=horizon_steps),
                spread_model=spec.make_spread_model(),
                dispatch_policy=HoldIdleDispatchPolicy(),
                enable_agents=True,
                retain_history=True,
                **kwargs,
            )
            while not cp_base.completed and cp_base.next_step_index < cp_step:
                cp_base = advance_checkpoint_one_step(
                    cp_base, dataset, override_dispatch_policy=HoldIdleDispatchPolicy()
                )

            # 1. Static Phase 7.2 winner at cp_step -> NearestFeasible
            cp = cp_base
            winner_plan = None
            if not cp.completed and cp.next_step_index == cp_step:
                stage1 = prepare_stage1_checkpoint(cp, dataset)
                if stage1.current_state.burning_count > 0:
                    try:
                        opt_payload, winner_plan = _run_phase72_at_stage1(stage1, dataset, unit_speeds)
                    except Exception:
                        logger.exception("Phase 7.2 optimization failed in comparison bundle at step %s for %s", cp_step, spec.scenario_id)
                        opt_payload = None
                        winner_plan = None
                cp = advance_checkpoint_one_step(
                    stage1,
                    dataset,
                    forced_dispatch_plan=winner_plan,
                    override_dispatch_policy=NearestFeasibleDispatchPolicy(),
                )
            while not cp.completed:
                cp = advance_checkpoint_one_step(
                    cp, dataset, override_dispatch_policy=NearestFeasibleDispatchPolicy()
                )
            opt_frames = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in cp.snapshots]
            opt_routes = _extract_routes(dataset, cp.agent_events, unit_speeds)
            opt_events = _serialize_key_events(cp.agent_events)
            opt_sim_id = cp.simulation_id
            opt_reason = cp.completion_reason.value
            opt_fuel_tol, opt_fuel_err = _fuel_conservation_from_checkpoint(cp, dataset)
            opt_diag = _measure_containment_diagnostics(
                cp.current_state.cell_state,
                cp.controller_snapshot.states if cp.controller_snapshot else {},
                cp.agent_events,
                replan_count=1 if opt_payload is not None else 0,
                optimization_steps_executed=1 if opt_payload is not None else 0,
            )

            # 2. RiskAwareDispatchPolicy starting at cp_step
            cp_ra = cp_base
            while not cp_ra.completed:
                cp_ra = advance_checkpoint_one_step(
                    cp_ra, dataset, override_dispatch_policy=RiskAwareDispatchPolicy()
                )
            ra_frames = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in cp_ra.snapshots]
            ra_routes = _extract_routes(dataset, cp_ra.agent_events, unit_speeds)
            ra_events = _serialize_key_events(cp_ra.agent_events)
            ra_sim_id = cp_ra.simulation_id
            ra_reason = cp_ra.completion_reason.value
            ra_fuel_tol, ra_fuel_err = _fuel_conservation_from_checkpoint(cp_ra, dataset)
            ra_diag = _measure_containment_diagnostics(
                cp_ra.current_state.cell_state,
                cp_ra.controller_snapshot.states if cp_ra.controller_snapshot else {},
                cp_ra.agent_events,
            )

            # 3. Genuine Phase 7.3 closed-loop rolling-horizon starting at cp_base
            # Reuse the live session's just-completed rolling_horizon run when provided
            # and fallback-free (deep-copied to eliminate mutable aliasing) without skipping
            # rolling_horizon_fixed.
            pre_fallbacks = int(
                ((precomputed_rolling_horizon_run or {}).get("containment_diagnostics") or {}).get(
                    "fallback_steps_count", 0
                )
            )
            if (
                precomputed_rolling_horizon_run is not None
                and pre_fallbacks == 0
                and horizon_steps > spec.checkpoint_step
                and not cp_base.completed
            ):
                rh_frames = copy.deepcopy(precomputed_rolling_horizon_run.get("frames"))
                rh_routes = copy.deepcopy(precomputed_rolling_horizon_run.get("routes", {}))
                rh_events = copy.deepcopy(precomputed_rolling_horizon_run.get("agent_events", []))
                rh_trace = copy.deepcopy(precomputed_rolling_horizon_run.get("decision_trace", []))
                rh_sim_id = precomputed_rolling_horizon_run.get("simulation_id", res_hold.simulation_id)
                rh_reason = precomputed_rolling_horizon_run.get("completion_reason", res_hold.metrics.completion_reason.value)
                rh_diag = copy.deepcopy(precomputed_rolling_horizon_run.get("containment_diagnostics"))
                pre_fm = precomputed_rolling_horizon_run.get("final_metrics") or {}
                if "fuel_mass_within_tolerance" in pre_fm:
                    rh_fuel_tol = bool(pre_fm["fuel_mass_within_tolerance"])
                if "fuel_mass_conservation_error_kg" in pre_fm:
                    rh_fuel_err = float(pre_fm["fuel_mass_conservation_error_kg"])
            elif not cp_base.completed:
                try:
                    rh_res = run_rolling_horizon(
                        dataset,
                        initial_checkpoint=cp_base,
                        rolling_config=RollingHorizonConfig(
                            lookahead_steps=_DEFAULT_RH_LOOKAHEAD_STEPS,
                            replan_interval_steps=_DEFAULT_RH_REPLAN_INTERVAL,
                            candidate_gen_config=CandidateGenConfig(
                                max_candidates=_DEFAULT_RH_MAX_CANDIDATES,
                                max_targets=_DEFAULT_RH_MAX_TARGETS,
                            ),
                            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
                            follow_on_stride_policy_mode="risk_aware",
                            replan_on_wind_shift=True,
                            wind_shift_angle_threshold_deg=_WIND_SHIFT_ANGLE_DEG,
                            wind_shift_speed_delta_m_s=_WIND_SHIFT_SPEED_M_S,
                            strategic_layer_enabled=True,
                            strategic_horizon_steps=_DEFAULT_STRATEGIC_HORIZON_STEPS,
                            separate_baseline_anchors=True,
                        ),
                    )
                    rh_sim = rh_res.simulation_result
                    rh_frames = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in rh_sim.snapshots]
                    rh_routes = _extract_routes(dataset, rh_sim.agent_events, unit_speeds)
                    rh_events = _serialize_key_events(rh_sim.agent_events)
                    rh_trace = _serialize_rh_decision_trace(rh_res, dataset, rh_frames)
                    rh_sim_id = rh_sim.simulation_id
                    rh_reason = rh_sim.metrics.completion_reason.value
                    rh_fuel_tol = bool(rh_sim.metrics.fuel_mass_within_tolerance)
                    rh_fuel_err = float(rh_sim.metrics.fuel_mass_conservation_error_kg)
                    rh_diag = _measure_containment_diagnostics(
                        rh_sim.final_state.cell_state,
                        rh_sim.final_agent_states,
                        rh_sim.agent_events,
                        replan_count=int(rh_res.optimization_steps_executed),
                        wind_shift_replans_count=int(rh_res.wind_shift_replans_count),
                        optimization_steps_executed=max(
                            0, int(rh_res.optimization_steps_executed) - int(rh_res.fallback_steps_count)
                        ),
                        fallback_steps_count=int(rh_res.fallback_steps_count),
                        total_rollout_calls_executed=int(rh_res.total_rollout_calls_executed),
                    )
                except Exception:
                    logger.exception(
                        "Phase 7.3 rolling-horizon comparison failed at step %s for %s",
                        cp_step,
                        spec.scenario_id,
                    )

            # 4. Always compute fixed-stride rolling_horizon_fixed so bundle always contains all 6 runs.
            if not cp_base.completed:
                try:
                    rhf_res = run_rolling_horizon(
                        dataset,
                        initial_checkpoint=cp_base,
                        rolling_config=RollingHorizonConfig(
                            lookahead_steps=_DEFAULT_RH_LOOKAHEAD_STEPS,
                            replan_interval_steps=_DEFAULT_RH_REPLAN_INTERVAL,
                            candidate_gen_config=CandidateGenConfig(
                                max_candidates=_DEFAULT_RH_MAX_CANDIDATES,
                                max_targets=_DEFAULT_RH_MAX_TARGETS,
                            ),
                            error_policy=RollingHorizonErrorPolicy.BASELINE_FALLBACK,
                            follow_on_stride_policy_mode="risk_aware",
                            replan_on_wind_shift=False,
                        ),
                    )
                    rhf_sim = rhf_res.simulation_result
                    rhf_frames = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in rhf_sim.snapshots]
                    rhf_routes = _extract_routes(dataset, rhf_sim.agent_events, unit_speeds)
                    rhf_events = _serialize_key_events(rhf_sim.agent_events)
                    rhf_sim_id = rhf_sim.simulation_id
                    rhf_reason = rhf_sim.metrics.completion_reason.value
                    rhf_fuel_tol = bool(rhf_sim.metrics.fuel_mass_within_tolerance)
                    rhf_fuel_err = float(rhf_sim.metrics.fuel_mass_conservation_error_kg)
                    rhf_diag = _measure_containment_diagnostics(
                        rhf_sim.final_state.cell_state,
                        rhf_sim.final_agent_states,
                        rhf_sim.agent_events,
                        replan_count=int(rhf_res.optimization_steps_executed),
                        wind_shift_replans_count=int(rhf_res.wind_shift_replans_count),
                        optimization_steps_executed=max(
                            0, int(rhf_res.optimization_steps_executed) - int(rhf_res.fallback_steps_count)
                        ),
                        fallback_steps_count=int(rhf_res.fallback_steps_count),
                        total_rollout_calls_executed=int(rhf_res.total_rollout_calls_executed),
                    )
                except Exception:
                    logger.exception(
                        "Phase 7.3 fixed-stride rolling-horizon comparison failed at step %s for %s",
                        cp_step,
                        spec.scenario_id,
                    )

        def _pack_res(run_id: str, lbl: str, p_name: str, desc: str, res_obj: Any) -> dict[str, Any]:
            frs = [_serialize_frame(s, dataset.grid.cell_area_ha) for s in res_obj.snapshots]
            return {
                "run_id": run_id,
                "label": lbl,
                "policy_name": p_name,
                "description": desc,
                "dataset_identity": identity,
                "simulation_id": res_obj.simulation_id,
                "spread_model_name": res_obj.spread_model_name,
                "agents_enabled": bool(res_obj.agents_enabled),
                "source": "LIVE_PYTHON_BACKEND",
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "completion_reason": res_obj.metrics.completion_reason.value,
                "steps_executed": int(res_obj.metrics.steps_executed),
                "final_metrics": {
                    "burning_cells": int(res_obj.metrics.burning_cells),
                    "burned_cells": int(res_obj.metrics.burned_cells),
                    "suppressed_cells": int(res_obj.metrics.suppressed_cells),
                    "total_affected_cells": int(res_obj.metrics.total_affected_cells),
                    "burned_area_ha": round(float(res_obj.metrics.simulated_burned_area_ha), 2),
                    "suppressed_area_ha": round(float(res_obj.metrics.simulated_suppressed_area_ha), 2),
                    "suppression_capacity_consumed_units": round(
                        float(res_obj.metrics.suppression_capacity_consumed_units), 2
                    ),
                    "targets_suppressed_count": int(res_obj.metrics.targets_suppressed_count),
                    "fuel_consumed_mass_kg_informational": round(
                        float(res_obj.metrics.fuel_consumed_mass_kg), 1
                    ),
                    "fuel_mass_within_tolerance": bool(res_obj.metrics.fuel_mass_within_tolerance),
                    "fuel_mass_conservation_error_kg": round(
                        float(res_obj.metrics.fuel_mass_conservation_error_kg), 6
                    ),
                },
                "routes": _extract_routes(dataset, res_obj.agent_events, unit_speeds),
                "agent_events": _serialize_key_events(res_obj.agent_events),
                "containment_diagnostics": _measure_containment_diagnostics(
                    res_obj.final_state.cell_state,
                    res_obj.final_agent_states,
                    res_obj.agent_events,
                ),
                "frames": frs,
            }

        runs: list[dict[str, Any]] = []
        if rh_frames is not None:
            runs.append({
                "run_id": "rolling_horizon",
                "label": f"Wind-Triggered Adaptive Dispatch (Phase 7.3, Step {cp_step})",
                "policy_name": f"HoldIdle[0..{cp_step - 1}] -> Phase7.3(stride={_DEFAULT_RH_REPLAN_INTERVAL}, wind_shift, RiskAware)",
                "description": (
                    f"Executes closed-loop Phase 7.3 rolling-horizon replanning from step {cp_step} "
                    "on CAUSAL_ONLY checkpoints with automatic wind-shift replanning and RiskAware stride follow-on."
                ),
                "dataset_identity": identity,
                "simulation_id": rh_sim_id,
                "spread_model_name": res_hold.spread_model_name,
                "agents_enabled": True,
                "source": "LIVE_PYTHON_BACKEND",
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "completion_reason": rh_reason,
                "steps_executed": int(rh_frames[-1]["step"]),
                "dispatch_checkpoint_step": int(cp_step),
                "final_metrics": _serialize_final_metrics_from_frames(
                    rh_frames,
                    fuel_within_tol=rh_fuel_tol,
                    fuel_err_kg=rh_fuel_err,
                ),
                "containment_diagnostics": rh_diag,
                "decision_trace": rh_trace,
                "routes": rh_routes,
                "agent_events": rh_events,
                "frames": rh_frames,
            })
        if rhf_frames is not None:
            runs.append({
                "run_id": "rolling_horizon_fixed",
                "label": f"Rolling-Horizon Adaptive Dispatch (Fixed Stride, Step {cp_step})",
                "policy_name": f"HoldIdle[0..{cp_step - 1}] -> Phase7.3(stride={_DEFAULT_RH_REPLAN_INTERVAL}, fixed, RiskAware)",
                "description": (
                    f"Executes closed-loop Phase 7.3 rolling-horizon replanning from step {cp_step} "
                    "on a fixed stride schedule (no wind-shift trigger) with RiskAware stride follow-on."
                ),
                "dataset_identity": identity,
                "simulation_id": rhf_sim_id,
                "spread_model_name": res_hold.spread_model_name,
                "agents_enabled": True,
                "source": "LIVE_PYTHON_BACKEND",
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "completion_reason": rhf_reason,
                "steps_executed": int(rhf_frames[-1]["step"]),
                "dispatch_checkpoint_step": int(cp_step),
                "final_metrics": _serialize_final_metrics_from_frames(
                    rhf_frames,
                    fuel_within_tol=rhf_fuel_tol,
                    fuel_err_kg=rhf_fuel_err,
                ),
                "containment_diagnostics": rhf_diag,
                "routes": rhf_routes,
                "agent_events": rhf_events,
                "frames": rhf_frames,
            })
        if opt_frames is not None:
            runs.append({
                "run_id": "dispatch_from_checkpoint",
                "label": f"Static Checkpoint Dispatch (Phase 7.2, Step {cp_step})",
                "policy_name": f"HoldIdle[0..{cp_step - 1}] -> Phase7.2Winner[{cp_step}] -> NearestFeasible",
                "description": (
                    f"Holds idle until checkpoint step {cp_step}, selects the Phase 7.2 ranked winner "
                    "on a CAUSAL_ONLY projection, and continues with NearestFeasible follow-on policy."
                ),
                "dataset_identity": identity,
                "simulation_id": opt_sim_id,
                "spread_model_name": res_hold.spread_model_name,
                "agents_enabled": True,
                "source": "LIVE_PYTHON_BACKEND",
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "completion_reason": opt_reason,
                "steps_executed": int(opt_frames[-1]["step"]),
                "dispatch_checkpoint_step": int(cp_step),
                "final_metrics": _serialize_final_metrics_from_frames(
                    opt_frames,
                    fuel_within_tol=opt_fuel_tol,
                    fuel_err_kg=opt_fuel_err,
                ),
                "containment_diagnostics": opt_diag,
                "routes": opt_routes,
                "agent_events": opt_events,
                "frames": opt_frames,
            })
        if ra_frames is not None:
            runs.append({
                "run_id": "risk_aware_dispatch",
                "label": f"Risk-Aware Front Dispatch (Step {cp_step})",
                "policy_name": f"HoldIdle[0..{cp_step - 1}] -> RiskAwareDispatchPolicy",
                "description": (
                    f"Holds idle until checkpoint step {cp_step}, then dispatches using burnout-feasibility "
                    "filtering, downwind wind-alignment scoring, slope/fuel risk, and anti-clustering."
                ),
                "dataset_identity": identity,
                "simulation_id": ra_sim_id,
                "spread_model_name": res_hold.spread_model_name,
                "agents_enabled": True,
                "source": "LIVE_PYTHON_BACKEND",
                **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                "completion_reason": ra_reason,
                "steps_executed": int(ra_frames[-1]["step"]),
                "dispatch_checkpoint_step": int(cp_step),
                "final_metrics": _serialize_final_metrics_from_frames(
                    ra_frames,
                    fuel_within_tol=ra_fuel_tol,
                    fuel_err_kg=ra_fuel_err,
                ),
                "containment_diagnostics": ra_diag,
                "routes": ra_routes,
                "agent_events": ra_events,
                "frames": ra_frames,
            })
        runs.append(
            _pack_res(
                "no_new_dispatch",
                "No New Dispatch (Baseline Hold)",
                "HoldIdleDispatchPolicy",
                "All units remain held idle at base to establish unmitigated fire spread.",
                res_hold,
            )
        )
        runs.append(
            _pack_res(
                "nearest_feasible",
                "Immediate Nearest Feasible",
                "NearestFeasibleDispatchPolicy",
                "Dispatches nearest reachable unit from step 0 using min-ETA routing.",
                res_nearest,
            )
        )

        hcmapc_arm: dict[str, Any] | None = (
            copy.deepcopy(precomputed_hcmapc_summary)
            if precomputed_hcmapc_summary is not None
            else None
        )
        if hcmapc_arm is None:
            try:
                is_real_ooty_cmp = (
                    spec.dataset_id == "real_ooty_public_v1"
                    or bool(spec.uses_estimated_real_profile)
                    or "REAL" in str(dataset.dataset_status).upper()
                )
                hc_kwargs_cmp = {k: v for k, v in kwargs.items() if k != "units"}
                if is_real_ooty_cmp:
                    hc_ds_cmp = dataset
                    hc_units_cmp = kwargs.get("units")
                    hc_synth_status = "UNAVAILABLE"
                else:
                    syn_bundle_cmp = build_synthetic_reserve_catalogue(dataset=dataset)
                    hc_ds_cmp = replace(dataset, logistics=syn_bundle_cmp.logistics)
                    hc_units_cmp = syn_bundle_cmp.initial_units
                    hc_synth_status = "SYNTHETIC_UNCALIBRATED_ACTIVE"
                hc_res_cmp = run_hcmapc_horizon(
                    hc_ds_cmp,
                    config=spec.make_sim_config(seed=seed, horizon_steps=horizon_steps),
                    spread_model=spec.make_spread_model(),
                    units=hc_units_cmp,
                    hc_config=HcmapcConfig(checkpoint_step=cp_step),
                    **hc_kwargs_cmp,
                )
                hc_frames_cmp = [
                    _serialize_frame(s, hc_ds_cmp.grid.cell_area_ha)
                    for s in hc_res_cmp.simulation_result.snapshots
                ]
                hc_fuel_tol, hc_fuel_err = _fuel_conservation_from_checkpoint(
                    hc_res_cmp.final_checkpoint, hc_ds_cmp
                )
                hc_ctrl_cmp = hc_res_cmp.final_checkpoint.controller_snapshot
                hc_speeds_cmp = {
                    uid: float(st.travel_speed_m_s)
                    for uid, st in (hc_ctrl_cmp.states.items() if hc_ctrl_cmp else ())
                }
                hcmapc_arm = {
                    "run_id": "hcmapc",
                    "label": f"HC-MAPC Cooperative Predictive Control (Step {cp_step})",
                    "policy_name": f"HoldIdle[0..{max(0, cp_step - 1)}] -> HC-MAPC(Contract-Net, Predictive, Reserves)",
                    "description": (
                        "Hierarchical Cooperative Multi-Agent Predictive Control with CAUSAL_ONLY "
                        "+30/+60/+90m forecasting, dynamic sectors, coalitions, and finite reserve mobilisation."
                    ),
                    "dataset_identity": identity,
                    "simulation_id": hc_res_cmp.simulation_id,
                    "spread_model_name": hc_res_cmp.simulation_result.spread_model_name,
                    "agents_enabled": True,
                    "source": "LIVE_PYTHON_BACKEND",
                    **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
                    "synthetic_reserves_status": hc_synth_status,
                    "completion_reason": hc_res_cmp.final_checkpoint.completion_reason.value,
                    "steps_executed": int(hc_res_cmp.final_checkpoint.steps_executed),
                    "dispatch_checkpoint_step": int(cp_step),
                    "verified_extinction_status": hc_res_cmp.verified_status.value,
                    "terminal_status": hc_res_cmp.terminal_status.value,
                    "extinction_verified": bool(hc_res_cmp.extinction_verified),
                    "extinction_step": hc_res_cmp.extinction_step,
                    "extinction_elapsed_minutes": _round_num(
                        hc_res_cmp.extinction_elapsed_minutes, 2
                    ),
                    "final_metrics": _serialize_final_metrics_from_frames(
                        hc_frames_cmp,
                        fuel_within_tol=hc_fuel_tol,
                        fuel_err_kg=hc_fuel_err,
                    ),
                    "operational_costs": hc_res_cmp.operational_costs.to_dict(),
                    "final_ledger": hc_res_cmp.final_ledger.to_dict(),
                    "containment_diagnostics": _measure_containment_diagnostics(
                        hc_res_cmp.final_checkpoint.current_state.cell_state,
                        hc_ctrl_cmp.states if hc_ctrl_cmp else {},
                        hc_res_cmp.final_checkpoint.agent_events,
                        replan_count=sum(
                            1 for t in hc_res_cmp.step_traces if t.replan_triggered
                        ),
                        optimization_steps_executed=len(hc_res_cmp.step_traces),
                    ),
                    "routes": _extract_routes(
                        hc_ds_cmp,
                        hc_res_cmp.final_checkpoint.agent_events,
                        hc_speeds_cmp,
                    ),
                    "agent_events": _serialize_key_events(
                        hc_res_cmp.final_checkpoint.agent_events
                    ),
                    "frames": hc_frames_cmp,
                }
            except Exception:
                logger.exception(
                    "HC-MAPC comparison arm failed at step %s for %s",
                    cp_step,
                    spec.scenario_id,
                )
                hcmapc_arm = None

        bundle = {
            "scenario_id": spec.scenario_id,
            "dataset_id": spec.dataset_id,
            "dataset_identity": identity,
            "display_name": spec.display_name,
            "short_name": spec.short_name,
            "description": spec.description,
            "demonstration_objective": spec.demonstration_objective,
            "provenance_banner": spec.provenance_banner,
            "environmental_config": spec.environmental_config,
            "terrain_fuel_provenance": spec.terrain_fuel_provenance,
            "weather_wind_config": spec.weather_wind_config,
            "resource_config": spec.resource_config,
            "seed": seed,
            "is_demo_variant": spec.is_demo_variant,
            "raw_anomaly": spec.raw_anomaly,
            "fuel_moisture_multiplier": spec.fuel_moisture_multiplier,
            "ignitions": list(spec.ignitions_meta),
            "wind_shift_step": spec.wind_shift_step,
            "source": "LIVE_PYTHON_BACKEND",
            **_disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE),
            "runs": runs,
            "hcmapc": hcmapc_arm,
            "optimization": opt_payload,
        }
        with self._lock:
            self._comparison_memo[memo_key] = bundle
            self._comparison_memo.move_to_end(memo_key)
            while len(self._comparison_memo) > MAX_COMPARISON_CACHE:
                self._comparison_memo.popitem(last=False)
        return bundle

    def _build_hcmapc_comparison_arm_from_session(
        self,
        sess: SimulationSession,
        eff_dataset: Any,
    ) -> dict[str, Any] | None:
        rt = sess.hcmapc_runtime
        if rt is None:
            return None
        cp = sess.current_checkpoint
        live = self._serialize_session(sess, eff_dataset)["live_run"]
        ext_verified = (
            cp.current_state.burning_count == 0
            and not any(
                int(s) >= int(cp.next_step_index)
                for s in cp.pending_ignitions_dict()
            )
            and rt.latest_terminal_status == IncidentTerminalStatus.EXTINGUISHED
        )
        ext_step = int(cp.next_step_index) if ext_verified else None
        ext_elapsed = (
            float(ext_step * cp.config.step_minutes) if ext_step is not None else None
        )
        return {
            **live,
            "run_id": "hcmapc",
            "label": f"HC-MAPC Cooperative Predictive Control (Step {rt.hc_config.checkpoint_step})",
            "policy_name": f"HoldIdle[0..{max(0, rt.hc_config.checkpoint_step - 1)}] -> HC-MAPC(Contract-Net, Predictive, Reserves)",
            "synthetic_reserves_status": sess.synthetic_reserves_status,
            "dispatch_checkpoint_step": int(rt.hc_config.checkpoint_step),
            "verified_extinction_status": rt.latest_verified_status.value,
            "terminal_status": rt.latest_terminal_status.value,
            "extinction_verified": bool(ext_verified),
            "extinction_step": ext_step,
            "extinction_elapsed_minutes": _round_num(ext_elapsed, 2),
            "operational_costs": _compute_hcmapc_costs(rt, cp).to_dict(),
            "final_ledger": rt.fleet_manager.get_ledger().to_dict(),
        }

    def execute_session(self, session_id: str, *, include_comparison: bool = True) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before executing."
                )
            if sess.status == "PAUSED_WEATHER_UNAVAILABLE":
                raise SessionStateError(
                    f"Session {session_id!r} is paused due to exhausted/missing weather inputs; supply weather inputs before executing."
                )
            if sess.current_checkpoint.completed and sess.status == "COMPLETED":
                if include_comparison and sess.comparison_cache is None:
                    precomputed_rh = (
                        self._serialize_session(sess, dataset)["live_run"]
                        if sess.policy_mode == "rolling_horizon"
                        else None
                    )
                    precomputed_hc = (
                        self._build_hcmapc_comparison_arm_from_session(sess, dataset)
                        if (
                            sess.policy_mode == "hcmapc"
                            and sess.use_synthetic_reserves_requested
                            and sess.detection_delay_steps == 0
                        )
                        else None
                    )
                    sess.comparison_cache = self._compute_comparison_bundle(
                        sess.spec,
                        sess.seed,
                        sess.horizon_steps,
                        precomputed_rolling_horizon_run=precomputed_rh,
                        precomputed_hcmapc_summary=precomputed_hc,
                    )
                    if sess.optimization_payload is None and sess.comparison_cache.get("optimization"):
                        sess.optimization_payload = sess.comparison_cache["optimization"]
                return self._serialize_session(sess, dataset, include_comparison=include_comparison)
            sess.status = "RUNNING"
            try:
                while not sess.current_checkpoint.completed:
                    self._advance_one_locked(sess, dataset)
                if sess.current_checkpoint.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                    sess.status = "PAUSED_WEATHER_UNAVAILABLE"
                else:
                    sess.status = "COMPLETED"
                sess.updated_utc = datetime.now(timezone.utc).isoformat()
                if include_comparison and sess.status == "COMPLETED":
                    precomputed_rh: dict[str, Any] | None = None
                    if sess.policy_mode == "rolling_horizon":
                        precomputed_rh = self._serialize_session(sess, dataset)["live_run"]
                    precomputed_hc = (
                        self._build_hcmapc_comparison_arm_from_session(sess, dataset)
                        if (
                            sess.policy_mode == "hcmapc"
                            and sess.use_synthetic_reserves_requested
                            and sess.detection_delay_steps == 0
                        )
                        else None
                    )
                    sess.comparison_cache = self._compute_comparison_bundle(
                        sess.spec,
                        sess.seed,
                        sess.horizon_steps,
                        precomputed_rolling_horizon_run=precomputed_rh,
                        precomputed_hcmapc_summary=precomputed_hc,
                    )
                    if sess.optimization_payload is None and sess.comparison_cache.get("optimization"):
                        sess.optimization_payload = sess.comparison_cache["optimization"]
            except Exception as exc:
                sess.status = "FAILED"
                sess.error_message = str(exc)
                raise
            return self._serialize_session(sess, dataset, include_comparison=include_comparison)

    def get_comparison(self, session_id: str) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            if sess.comparison_cache is None:
                precomputed_hc = (
                    self._build_hcmapc_comparison_arm_from_session(sess, dataset)
                    if (
                        sess.current_checkpoint.completed
                        and sess.status == "COMPLETED"
                        and sess.policy_mode == "hcmapc"
                        and sess.use_synthetic_reserves_requested
                        and sess.detection_delay_steps == 0
                    )
                    else None
                )
                sess.comparison_cache = self._compute_comparison_bundle(
                    sess.spec,
                    sess.seed,
                    sess.horizon_steps,
                    precomputed_hcmapc_summary=precomputed_hc,
                )
            return sess.comparison_cache

    def get_session_demand(self, session_id: str) -> dict[str, Any]:
        """Return live environment-driven resource-demand estimate at the session's current state."""
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            cp = sess.current_checkpoint
            if (
                sess.latest_resource_demand is None
                or sess.latest_resource_demand.decision_step != int(cp.next_step_index)
            ):
                assess = estimate_incident_resource_demand(
                    cp,
                    dataset,
                    strategic_assessment=(
                        sess.last_strategic_assessment
                        if (
                            sess.last_strategic_assessment is not None
                            and int(getattr(sess.last_strategic_assessment, "step", -1)) == int(cp.next_step_index)
                        )
                        else None
                    ),
                    previous_assessment=sess.latest_resource_demand,
                    recalculation_reason="API_ON_DEMAND_QUERY",
                )
                sess.latest_resource_demand = assess
            payload = sess.latest_resource_demand.to_dict()
            payload["source"] = "LIVE_PYTHON_BACKEND"
            payload["session_id"] = sess.session_id
            payload["scenario_id"] = sess.spec.scenario_id
            payload["history"] = list(sess.resource_demand_history[-20:])
            return payload

    def get_session_extinction(self, session_id: str) -> dict[str, Any]:
        """Return live unified Phase 7 adaptive extinction decision (non-mutating on-demand if unset)."""
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            cp = sess.current_checkpoint
            dec = sess.latest_extinction_decision
            if dec is None:
                if cp.completed:
                    term_status, term_detail, ext_feasible = classify_incident_terminal_status(
                        cp, dataset
                    )
                    return {
                        "source": "LIVE_PYTHON_BACKEND",
                        "session_id": sess.session_id,
                        "scenario_id": sess.spec.scenario_id,
                        "step": int(cp.current_state.step),
                        "elapsed_minutes": float(cp.current_state.elapsed_minutes),
                        "replan_trigger": {
                            "step": int(cp.current_state.step),
                            "trigger_codes": ["SIMULATION_COMPLETED"],
                            "should_replan": False,
                            "summary": f"Simulation completed ({cp.completion_reason.value}).",
                        },
                        "terminal_status": term_status.value,
                        "terminal_reason_detail": term_detail,
                        "extinction_feasible": bool(ext_feasible),
                        "task_plan": None,
                        "assignment_plan": None,
                        "logistics_plan": None,
                        "demand_summary": (
                            sess.latest_resource_demand.to_summary_dict()
                            if sess.latest_resource_demand is not None
                            else None
                        ),
                        "total_step_wall_time_ms": 0.0,
                    }
                st1 = prepare_stage1_checkpoint(cp, dataset)
                causal_cp = project_causal_decision_checkpoint(st1)
                dec, _ = coordinate_extinction_step(
                    causal_cp,
                    dataset,
                    prev_context=sess.coordinator_context,
                )
            out = dec.to_dict()
            if cp.completed:
                term_status, term_detail, ext_feasible = classify_incident_terminal_status(
                    cp, dataset
                )
                out["terminal_status"] = term_status.value
                out["terminal_reason_detail"] = term_detail
                out["extinction_feasible"] = bool(ext_feasible)
            out["source"] = "LIVE_PYTHON_BACKEND"
            out["session_id"] = sess.session_id
            out["scenario_id"] = sess.spec.scenario_id
            return out

    def get_session_logistics(self, session_id: str) -> dict[str, Any]:
        """Return live backend-owned resource logistics, depots, water access, and recovery state."""
        sess = self._get_session(session_id)
        dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            cp = sess.current_checkpoint
            ctrl = cp.controller_snapshot
            log_mgr = getattr(ctrl, "logistics_manager", None) if ctrl is not None else None
            demand_forecast = (
                dict(sess.latest_resource_demand.logistics_forecast)
                if (
                    sess.latest_resource_demand is not None
                    and sess.latest_resource_demand.logistics_forecast is not None
                )
                else None
            )
            if log_mgr is not None:
                snap = log_mgr.to_snapshot_dict()
                return {
                    "source": "LIVE_PYTHON_BACKEND",
                    "configured": True,
                    "session_id": sess.session_id,
                    "scenario_id": sess.spec.scenario_id,
                    "step": int(cp.next_step_index),
                    "elapsed_minutes": int(cp.current_state.elapsed_minutes),
                    **snap,
                    "availability_forecast": demand_forecast,
                }

            # Fallback when scenario has no configured depots/water access points:
            # report actual incident resources cleanly without inventing depots or water sources.
            resources: list[dict[str, Any]] = []
            if ctrl is not None:
                for uid in sorted(ctrl.states):
                    st = ctrl.states[uid]
                    pkg = st.spec.as_resource_package()
                    unavail_rsn = (
                        "CAPACITY_EXHAUSTED"
                        if (st.status.value == "UNAVAILABLE" and st.remaining_capacity_units <= 1e-9)
                        else ("UNIT_UNAVAILABLE" if st.status.value == "UNAVAILABLE" else None)
                    )
                    resources.append({
                        "resource_id": st.unit_id,
                        "resource_category": pkg.category.value,
                        "is_abstract_legacy": pkg.is_abstract_legacy,
                        "crew": pkg.crew.to_dict() if pkg.crew is not None else None,
                        "apparatus": pkg.apparatus.to_dict() if pkg.apparatus is not None else None,
                        "lifecycle_state": (
                            st.lifecycle_state.value if st.lifecycle_state is not None else st.status.value
                        ),
                        "location_kind": "AT_INCIDENT",
                        "depot_id": None,
                        "current_location": [int(st.row), int(st.col)],
                        "destination": (
                            list(st.assigned_target.engagement_cell)
                            if st.assigned_target is not None
                            else None
                        ),
                        "route": (
                            {
                                "waypoints": [list(wp) for wp in st.planned_route.waypoints],
                                "total_distance_m": round(st.planned_route.total_distance_m, 1),
                                "estimated_travel_minutes": round(
                                    st.planned_route.estimated_travel_minutes, 2
                                ),
                            }
                            if st.planned_route is not None
                            else None
                        ),
                        "mobilisation_started_step": None,
                        "mobilisation_delay_remaining_min": 0.0,
                        "eta_minutes": (
                            round(float(st.planned_route.estimated_travel_minutes), 2)
                            if st.planned_route is not None
                            else None
                        ),
                        "arrival_step": None,
                        "remaining_suppression_capacity_units": round(
                            float(st.remaining_capacity_units), 3
                        ),
                        "remaining_water_litres": (
                            round(float(st.remaining_water_litres), 1)
                            if st.remaining_water_litres is not None
                            else None
                        ),
                        "water_calibration_present": (
                            pkg.capabilities.litres_per_suppression_unit is not None
                        ),
                        "replenishment_status": (
                            "UNCALIBRATED"
                            if pkg.capabilities.litres_per_suppression_unit is None
                            else "CALIBRATED_OK"
                        ),
                        "water_access_id": None,
                        "refill_remaining_minutes": 0.0,
                        "recovery_status": {
                            "active": False,
                            "recovery_kind": None,
                            "recovery_remaining_minutes": 0.0,
                            "maintenance_cleared": True,
                            "fatigue_cleared": True,
                        },
                        "unavailability_reason": unavail_rsn,
                    })

            return {
                "source": "LIVE_PYTHON_BACKEND",
                "configured": False,
                "session_id": sess.session_id,
                "scenario_id": sess.spec.scenario_id,
                "step": int(cp.next_step_index),
                "elapsed_minutes": int(cp.current_state.elapsed_minutes),
                "depots": [],
                "water_sources": [],
                "water_access_points": [],
                "resources": resources,
                "availability_forecast": demand_forecast,
                "recent_events": [],
            }

    def get_session_hcmapc(self, session_id: str) -> dict[str, Any]:
        """Return full Phase 10 HC-MAPC operational state strictly from live backend checkpoints."""
        sess = self._get_session(session_id)
        eff_dataset = (
            sess.session_dataset
            if sess.session_dataset is not None
            else self.catalogue.get_dataset(sess.dataset_id)
        )
        with sess._lock:
            cp = sess.current_checkpoint
            ctrl = cp.controller_snapshot
            rt = sess.hcmapc_runtime
            if rt is None:
                # Non-hcmapc session queried on /hcmapc: construct read-only diagnostic view cleanly
                is_real_ooty = (
                    sess.spec.dataset_id == "real_ooty_public_v1"
                    or bool(sess.spec.uses_estimated_real_profile)
                    or "REAL" in str(eff_dataset.dataset_status).upper()
                )
                hc_cfg = HcmapcConfig(
                    checkpoint_step=sess.spec.checkpoint_step,
                    detection_delay_steps=sess.detection_delay_steps,
                )
                eff_trav = _resolve_hcmapc_traversability_policy(
                    eff_dataset, TraversabilityPolicy(), hc_cfg
                )
                rt_view = _init_hcmapc_runtime(
                    cp0=cp,
                    spec=sess.spec,
                    eff_dataset=eff_dataset,
                    hc_config=hc_cfg,
                    traversability_policy=eff_trav,
                    is_real_ooty=is_real_ooty,
                    use_synthetic_reserves_requested=False,
                )
            else:
                rt_view = rt
                if ctrl is not None:
                    rt_view.fleet_manager.sync_incident_states(ctrl.states)
                    if ctrl.logistics_manager is not None:
                        rt_view.fleet_manager.logistics_manager = ctrl.logistics_manager.clone(
                            retain_history=True, freeze_buffers=False
                        )

            ledger = rt_view.fleet_manager.get_ledger()
            ledger_dict = ledger.to_dict()

            v_stat, t_stat = _classify_verified_extinction_status(
                cp,
                eff_dataset,
                tasks=rt_view.latest_tasks,
                logistics_manager=(ctrl.logistics_manager if ctrl is not None else None),
            )
            pending_rem = sum(
                len(evs)
                for s_idx, evs in cp.pending_ignitions_dict().items()
                if int(s_idx) >= int(cp.next_step_index)
            )
            ext_verified = (
                cp.current_state.burning_count == 0
                and pending_rem == 0
                and t_stat == IncidentTerminalStatus.EXTINGUISHED
            )

            # Live resource demand (non-mutating CAUSAL_ONLY if active)
            if (
                sess.latest_resource_demand is None
                or sess.latest_resource_demand.decision_step != int(cp.next_step_index)
            ):
                try:
                    assess_cp = (
                        project_causal_decision_checkpoint(prepare_stage1_checkpoint(cp, eff_dataset))
                        if not cp.completed
                        else cp
                    )
                    sess.latest_resource_demand = estimate_incident_resource_demand(
                        assess_cp,
                        eff_dataset,
                        previous_assessment=sess.latest_resource_demand,
                        recalculation_reason="HCMAPC_ENDPOINT_QUERY",
                        weather_timeline=sess.weather_timeline,
                    )
                except Exception:
                    logger.debug("Resource demand estimation skipped in /hcmapc", exc_info=True)
            demand_dict = (
                sess.latest_resource_demand.to_dict()
                if sess.latest_resource_demand is not None
                else None
            )

            shortfall_reports = [s.to_dict() for s in rt_view.fleet_manager.shortfalls]
            if (
                rt_view.synthetic_refusal_report is not None
                and not any(
                    s.get("request_id") == rt_view.synthetic_refusal_report.request_id
                    for s in shortfall_reports
                )
            ):
                shortfall_reports.insert(0, rt_view.synthetic_refusal_report.to_dict())

            unfulfilled_cnt = max(
                int(ledger_dict["unfulfilled_external_requests"]),
                len(shortfall_reports) if sess.synthetic_reserves_refused_reason else 0,
            )
            ledger_dict["unfulfilled_external_requests"] = unfulfilled_cnt

            resource_shortfall = {
                "has_shortfall": bool(
                    unfulfilled_cnt > 0
                    or len(shortfall_reports) > 0
                    or rt_view.latest_unclaimed_tasks_count > 0
                ),
                "unfulfilled_external_requests": int(unfulfilled_cnt),
                "unclaimed_tasks_count": int(rt_view.latest_unclaimed_tasks_count),
                "synthetic_reserves_status": sess.synthetic_reserves_status,
                "refusal_reason": sess.synthetic_reserves_refused_reason,
                "shortfall_reports": shortfall_reports,
            }

            predicted_fronts = _serialize_hcmapc_predicted_fronts(
                rt_view,
                cp,
                eff_dataset,
                weather_timeline=sess.weather_timeline,
            )
            active_units = _serialize_hcmapc_active_units(rt_view, cp)
            costs_dict = _compute_hcmapc_costs(rt_view, cp).to_dict()
            disc_meta = _disclosure_metadata(ASSET_EXPOSURE_UNAVAILABLE)

            return {
                "source": "LIVE_PYTHON_BACKEND",
                "session_id": sess.session_id,
                "scenario_id": sess.spec.scenario_id,
                "dataset_id": sess.dataset_id,
                "policy_mode": sess.policy_mode,
                "hcmapc_active": sess.policy_mode == "hcmapc",
                "status": sess.status,
                "current_step": int(cp.current_state.step),
                "elapsed_minutes": int(cp.current_state.elapsed_minutes),
                "completed": bool(cp.completed),
                "completion_reason": cp.completion_reason.value,
                "detection_delay_steps": int(sess.detection_delay_steps),
                "incident_detected": (
                    rt_view.fleet_manager.is_incident_detected(int(cp.next_step_index))
                    if rt_view.fleet_manager.ignition_records
                    else True
                ),
                "earliest_detection_step": rt_view.fleet_manager.earliest_detection_step(),
                "use_synthetic_reserves_requested": bool(sess.use_synthetic_reserves_requested),
                "use_synthetic_reserves_active": bool(sess.use_synthetic_reserves_active),
                "synthetic_reserves_status": sess.synthetic_reserves_status,
                "synthetic_reserves_refused_reason": sess.synthetic_reserves_refused_reason,
                "verified_extinction_status": v_stat.value,
                "terminal_status": t_stat.value,
                "extinction_verified": bool(ext_verified),
                "pending_ignitions_remaining": int(pending_rem),
                "fleet_inventory_ledger": ledger_dict,
                "active_units": active_units,
                "mobilisation_requests": list(rt_view.mobilisation_requests_history),
                "refill_requests": list(rt_view.refill_requests_history),
                "resource_demand": demand_dict,
                "resource_shortfall": resource_shortfall,
                "predicted_fire_fronts": predicted_fronts,
                "active_tasks": [t.to_dict() for t in rt_view.latest_tasks],
                "coalition_cells": [[int(r), int(c)] for r, c in rt_view.latest_coalition_cells],
                "operational_costs": costs_dict,
                "minimum_feasible_fleet": rt_view.minimum_feasible_fleet_summary,
                "disclosure_metadata": {
                    **disc_meta,
                    "not_global_optimum_proof": True,
                    "limitations": [
                        "UNCALIBRATED_REDUCED_ORDER_PHYSICS_AND_RESOURCES: parameters are NOT field-calibrated to Ooty/Nilgiris wildfires.",
                        "CAUSAL_ONLY_DECISION_MAKING: each step plans strictly from CausalMode.CAUSAL_ONLY checkpoints.",
                    ],
                },
            }

    def get_scenario_bundle(self, scenario_id: str, *, seed: int | None = None, horizon_steps: int | None = None) -> dict[str, Any]:
        spec = self.catalogue.get_scenario_spec(scenario_id)
        eff_seed = spec.default_seed if seed is None else _validate_int_param(seed, "seed")
        eff_horizon = (
            spec.horizon_steps
            if horizon_steps is None
            else _validate_int_param(horizon_steps, "horizon_steps", min_val=1, max_val=144)
        )
        return self._compute_comparison_bundle(spec, eff_seed, eff_horizon)

    def _serialize_session(
        self,
        sess: SimulationSession,
        dataset: Any,
        *,
        include_comparison: bool = False,
    ) -> dict[str, Any]:
        ctrl_states = (
            sess.current_checkpoint.controller_snapshot.states
            if sess.current_checkpoint.controller_snapshot is not None
            else {}
        )
        unit_speeds = _unit_speeds_for(sess.spec, dataset)
        for uid, st in ctrl_states.items():
            unit_speeds.setdefault(uid, float(st.travel_speed_m_s))
        routes = _extract_routes(dataset, sess.current_checkpoint.agent_events, unit_speeds)
        agent_events = _serialize_key_events(sess.current_checkpoint.agent_events)
        fuel_within_tol, fuel_err_kg = _fuel_conservation_from_checkpoint(
            sess.current_checkpoint, dataset
        )
        has_cp_dispatch = (
            sess.policy_mode in ("dispatch_from_checkpoint", "rolling_horizon", "rolling_horizon_fixed", "hcmapc")
            and sess.spec.checkpoint_step > 0
            and sess.steps_completed > sess.spec.checkpoint_step
        )
        exp_status = (
            "ASSET_EXPOSURE_EVALUATED"
            if (sess.optimization_payload and bool(sess.optimization_payload.get("effective_asset_tier_enabled")))
            else ASSET_EXPOSURE_UNAVAILABLE
        )
        disc_meta = _disclosure_metadata(exp_status)
        live_run = {
            "run_id": sess.policy_mode,
            "label": (
                f"Live Session ({sess.policy_mode})"
                if sess.policy_mode != "dispatch_from_checkpoint"
                else f"Checkpoint-Optimised Dispatch (Step {sess.spec.checkpoint_step})"
            ),
            "policy_name": sess.policy_mode,
            "description": sess.spec.demonstration_objective,
            "dataset_identity": sess.dataset_identity,
            "simulation_id": sess.current_checkpoint.simulation_id,
            "spread_model_name": sess.current_checkpoint.spread_model_snapshot.model_name,
            "agents_enabled": True,
            "source": "LIVE_PYTHON_BACKEND",
            **disc_meta,
            "completion_reason": sess.current_checkpoint.completion_reason.value,
            "steps_executed": int(sess.steps_completed),
            "dispatch_checkpoint_step": int(sess.spec.checkpoint_step) if has_cp_dispatch else None,
            "final_metrics": _serialize_final_metrics_from_frames(
                sess.frames,
                fuel_within_tol=fuel_within_tol,
                fuel_err_kg=fuel_err_kg,
            ),
            "containment_diagnostics": _measure_containment_diagnostics(
                sess.current_checkpoint.current_state.cell_state,
                sess.current_checkpoint.controller_snapshot.states
                if sess.current_checkpoint.controller_snapshot
                else {},
                sess.current_checkpoint.agent_events,
                replan_count=sess.replan_count,
                wind_shift_replans_count=sess.wind_shift_replans_count,
                optimization_steps_executed=sess.optimization_steps_executed,
                fallback_steps_count=sess.fallback_steps_count,
                total_rollout_calls_executed=sess.total_rollout_calls_executed,
            ),
            "decision_trace": list(sess.decision_trace),
            "routes": routes,
            "agent_events": agent_events,
            "frames": sess.frames,
        }
        if live_run["dispatch_checkpoint_step"] is None:
            del live_run["dispatch_checkpoint_step"]
        out: dict[str, Any] = {
            "source": "LIVE_PYTHON_BACKEND",
            **disc_meta,
            "session_id": sess.session_id,
            "engine_simulation_id": sess.current_checkpoint.simulation_id,
            "scenario_id": sess.spec.scenario_id,
            "dataset_id": sess.dataset_id,
            "dataset_identity": sess.dataset_identity,
            "seed": int(sess.seed),
            "policy_mode": sess.policy_mode,
            "status": sess.status,
            "current_step": int(sess.current_checkpoint.current_state.step),
            "steps_completed": int(sess.steps_completed),
            "total_steps": int(sess.horizon_steps),
            "operational_horizon_steps": int(sess.horizon_steps),
            "max_operational_horizon_steps": int(sess.max_operational_horizon_steps),
            "weather_continuation_policy": (
                sess.weather_continuation_policy.value
                if sess.weather_continuation_policy is not None
                else None
            ),
            "weather_missing_report": sess.weather_missing_report,
            "weather_coverage": _compute_session_weather_coverage(sess, dataset),
            "pause_reason": sess.pause_reason,
            "terminal_status": sess.terminal_status,
            "terminal_reason_detail": sess.terminal_reason_detail,
            "verified_extinction_status": (
                sess.hcmapc_runtime.latest_verified_status.value
                if sess.hcmapc_runtime is not None
                else None
            ),
            "detection_delay_steps": int(sess.detection_delay_steps),
            "use_synthetic_reserves": bool(sess.use_synthetic_reserves_active),
            "synthetic_reserves_status": sess.synthetic_reserves_status,
            "hcmapc_summary": (
                {
                    "verified_extinction_status": sess.hcmapc_runtime.latest_verified_status.value,
                    "terminal_status": sess.hcmapc_runtime.latest_terminal_status.value,
                    "synthetic_reserves_status": sess.synthetic_reserves_status,
                    "fleet_inventory_ledger": sess.hcmapc_runtime.fleet_manager.get_ledger().to_dict(),
                    "operational_costs": _compute_hcmapc_costs(
                        sess.hcmapc_runtime, sess.current_checkpoint
                    ).to_dict(),
                }
                if sess.hcmapc_runtime is not None
                else None
            ),
            "completed": bool(sess.current_checkpoint.completed),
            "completion_reason": sess.current_checkpoint.completion_reason.value,
            "error_message": sess.error_message,
            "created_utc": sess.created_utc,
            "updated_utc": sess.updated_utc,
            "current_frame": sess.frames[-1] if sess.frames else None,
            "live_run": live_run,
            "optimization": sess.optimization_payload,
            "resource_demand": (
                sess.latest_resource_demand.to_summary_dict()
                if sess.latest_resource_demand is not None
                else None
            ),
            "logistics_configured": (
                getattr(sess.current_checkpoint.controller_snapshot, "logistics_manager", None) is not None
                if sess.current_checkpoint.controller_snapshot is not None
                else False
            ),
            "extinction_decision": (
                sess.latest_extinction_decision.to_dict()
                if sess.latest_extinction_decision is not None
                else None
            ),
        }
        if include_comparison and sess.comparison_cache is not None:
            out["scenario_bundle"] = sess.comparison_cache
        return out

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
from collections.abc import Mapping
from dataclasses import dataclass, field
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
from fireline.api.catalogue import AuthoritativeCatalogue, CuratedScenarioSpec, rle_encode_u8
from fireline.optimization import (
    CandidateGenConfig,
    EvaluationConfig,
    RollingHorizonConfig,
    RollingHorizonErrorPolicy,
    RollingHorizonStepMode,
    StrategicPlanConfig,
    assess_strategic_containment,
    evaluate_candidates,
    evaluate_wind_shift_strategic_impact,
    generate_candidate_plans,
    rank_evaluated_candidates,
    run_rolling_horizon,
    select_containment_candidate,
)

MAX_SESSIONS = 64
MAX_COMPARISON_CACHE = 32
_DEFAULT_RH_REPLAN_INTERVAL = 6
_DEFAULT_RH_LOOKAHEAD_STEPS = 6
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


def _serialize_unit_snapshot(u: dict[str, Any]) -> dict[str, Any]:
    target = u.get("assigned_target")
    return {
        "unit_id": u["unit_id"],
        "row": int(u["row"]),
        "col": int(u["col"]),
        "status": u["status"],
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
    short_circuit_trivial_single_candidate: bool = False,
    strategic_assessment: Any | None = None,
    separate_baseline_anchors: bool = False,
) -> tuple[dict[str, Any], Any | None]:
    """Run Phase 7.2 candidate generation -> evaluation -> ranking on a CAUSAL_ONLY projection."""
    causal_cp = project_causal_decision_checkpoint(stage1_cp)
    remaining = max(1, stage1_cp.original_horizon_steps - stage1_cp.next_step_index)
    eff_horizon = min(rollout_horizon_steps, remaining)
    strat_prios = (
        strategic_assessment.priority_by_cell if strategic_assessment is not None else None
    )
    cgen = generate_candidate_plans(
        causal_cp,
        dataset,
        config=CandidateGenConfig(max_candidates=max_candidates),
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
        causal_cp, dataset, cgen, config=EvaluationConfig(rollout_horizon_steps=eff_horizon)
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
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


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
    ) -> dict[str, Any]:
        spec = self.catalogue.get_scenario_spec(scenario_id)
        dataset = self.catalogue.get_dataset(spec.dataset_id)
        identity = self.catalogue.get_identity(spec.dataset_id)
        eff_seed = spec.default_seed if seed is None else _validate_int_param(seed, "seed")
        eff_horizon = (
            spec.horizon_steps
            if horizon_steps is None
            else _validate_int_param(horizon_steps, "horizon_steps", min_val=1, max_val=144)
        )
        allowed_modes = (
            "dispatch_from_checkpoint",
            "no_new_dispatch",
            "nearest_feasible",
            "risk_aware_dispatch",
            "rolling_horizon_fixed",
            "rolling_horizon",
        )
        if policy_mode not in allowed_modes:
            raise ValueError(
                f"Unsupported policy_mode {policy_mode!r}; allowed={list(allowed_modes)}"
            )
        if policy_mode == "nearest_feasible":
            init_policy: Any = NearestFeasibleDispatchPolicy()
        elif policy_mode == "risk_aware_dispatch":
            init_policy = RiskAwareDispatchPolicy()
        else:
            init_policy = HoldIdleDispatchPolicy()
        cp0 = capture_simulation_checkpoint(
            dataset,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            config=spec.make_sim_config(seed=eff_seed, horizon_steps=eff_horizon),
            spread_model=spec.make_spread_model(),
            dispatch_policy=init_policy,
            enable_agents=True,
            retain_history=True,
            **spec.engine_kwargs(),
        )
        _verify_cell_invariants(cp0.current_state.cell_state, dataset, f"{spec.scenario_id}@0")
        now_utc = datetime.now(timezone.utc).isoformat()
        sess = SimulationSession(
            session_id=f"sim_sess_{uuid.uuid4().hex[:12]}",
            spec=spec,
            dataset_id=spec.dataset_id,
            dataset_identity=identity,
            seed=eff_seed,
            horizon_steps=eff_horizon,
            policy_mode=policy_mode,
            initial_checkpoint=cp0,
            current_checkpoint=cp0,
            created_utc=now_utc,
            updated_utc=now_utc,
            status="READY",
            steps_completed=0,
            frames=[_serialize_frame(s, dataset.grid.cell_area_ha) for s in cp0.snapshots],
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
        return self._serialize_session(sess, dataset)

    def _advance_one_locked(self, sess: SimulationSession, dataset: Any) -> None:
        cp = sess.current_checkpoint
        if cp.completed:
            sess.status = "COMPLETED"
            return
        step_idx = cp.next_step_index
        unit_speeds = _unit_speeds_for(sess.spec, dataset)
        override_policy: Any | None = None
        forced_plan: Any | None = None
        working_cp = cp
        trace_entry: dict[str, Any] | None = None
        prev_agent_ev_count = len(cp.agent_events)

        if sess.policy_mode == "no_new_dispatch":
            override_policy = HoldIdleDispatchPolicy()
        elif sess.policy_mode == "nearest_feasible":
            override_policy = NearestFeasibleDispatchPolicy()
        elif sess.policy_mode == "risk_aware_dispatch":
            override_policy = RiskAwareDispatchPolicy()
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
                if dataset.weather is not None and step_idx in dataset.weather.records["step"].values:
                    ws = dataset.weather.get_step(step_idx)
                    curr_weather = (float(ws.wind_direction_from_deg), float(ws.wind_speed_m_s))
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
                            opt_payload, winner_plan = _run_phase72_at_stage1(
                                stage1,
                                dataset,
                                unit_speeds,
                                rollout_horizon_steps=_DEFAULT_RH_LOOKAHEAD_STEPS,
                                max_candidates=6,
                                short_circuit_trivial_single_candidate=True,
                                strategic_assessment=step_strat,
                                separate_baseline_anchors=use_wind_shift,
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
                            stage1, dataset, unit_speeds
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
            override_dispatch_policy=override_policy,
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
            sess.status = "COMPLETED"

    def advance_session(self, session_id: str, *, steps: int = 1) -> dict[str, Any]:
        sess = self._get_session(session_id)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 144:
            raise ValueError(f"steps must be an integer in 1..144 (got {steps!r})")
        dataset = self.catalogue.get_dataset(sess.dataset_id)
        with sess._lock:
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before advancing."
                )
            if sess.status == "COMPLETED" or sess.current_checkpoint.completed:
                sess.status = "COMPLETED"
                return self._serialize_session(sess, dataset)
            sess.status = "RUNNING"
            try:
                for _ in range(steps):
                    if sess.current_checkpoint.completed:
                        break
                    self._advance_one_locked(sess, dataset)
                if not sess.current_checkpoint.completed:
                    sess.status = "READY"
            except Exception as exc:
                sess.status = "FAILED"
                sess.error_message = str(exc)
                raise
            return self._serialize_session(sess, dataset)

    def pause_session(self, session_id: str) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = self.catalogue.get_dataset(sess.dataset_id)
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
        dataset = self.catalogue.get_dataset(sess.dataset_id)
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
        dataset = self.catalogue.get_dataset(sess.dataset_id)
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
            sess.frames = [
                _serialize_frame(s, dataset.grid.cell_area_ha)
                for s in sess.initial_checkpoint.snapshots
            ]
            sess.updated_utc = datetime.now(timezone.utc).isoformat()
            return self._serialize_session(sess, dataset)

    def get_session(self, session_id: str, *, include_comparison: bool = False) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = self.catalogue.get_dataset(sess.dataset_id)
        with sess._lock:
            return self._serialize_session(sess, dataset, include_comparison=include_comparison)

    def get_session_state(self, session_id: str, *, step: int | None = None) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = self.catalogue.get_dataset(sess.dataset_id)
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
                            candidate_gen_config=CandidateGenConfig(max_candidates=6),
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
                            candidate_gen_config=CandidateGenConfig(max_candidates=6),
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
            "runs": runs,
            "optimization": opt_payload,
        }
        with self._lock:
            self._comparison_memo[memo_key] = bundle
            self._comparison_memo.move_to_end(memo_key)
            while len(self._comparison_memo) > MAX_COMPARISON_CACHE:
                self._comparison_memo.popitem(last=False)
        return bundle

    def execute_session(self, session_id: str, *, include_comparison: bool = True) -> dict[str, Any]:
        sess = self._get_session(session_id)
        dataset = self.catalogue.get_dataset(sess.dataset_id)
        with sess._lock:
            if sess.status == "FAILED":
                raise SessionStateError(
                    f"Session {session_id!r} is in FAILED state; call reset before executing."
                )
            if sess.current_checkpoint.completed and sess.status == "COMPLETED":
                if include_comparison and sess.comparison_cache is None:
                    precomputed_rh = (
                        self._serialize_session(sess, dataset)["live_run"]
                        if sess.policy_mode == "rolling_horizon"
                        else None
                    )
                    sess.comparison_cache = self._compute_comparison_bundle(
                        sess.spec,
                        sess.seed,
                        sess.horizon_steps,
                        precomputed_rolling_horizon_run=precomputed_rh,
                    )
                    if sess.optimization_payload is None and sess.comparison_cache.get("optimization"):
                        sess.optimization_payload = sess.comparison_cache["optimization"]
                return self._serialize_session(sess, dataset, include_comparison=include_comparison)
            sess.status = "RUNNING"
            try:
                while not sess.current_checkpoint.completed:
                    self._advance_one_locked(sess, dataset)
                sess.status = "COMPLETED"
                sess.updated_utc = datetime.now(timezone.utc).isoformat()
                if include_comparison:
                    precomputed_rh: dict[str, Any] | None = None
                    if sess.policy_mode == "rolling_horizon":
                        precomputed_rh = self._serialize_session(sess, dataset)["live_run"]
                    sess.comparison_cache = self._compute_comparison_bundle(
                        sess.spec,
                        sess.seed,
                        sess.horizon_steps,
                        precomputed_rolling_horizon_run=precomputed_rh,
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
        with sess._lock:
            if sess.comparison_cache is None:
                sess.comparison_cache = self._compute_comparison_bundle(
                    sess.spec, sess.seed, sess.horizon_steps
                )
            return sess.comparison_cache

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
        unit_speeds = _unit_speeds_for(sess.spec, dataset)
        routes = _extract_routes(dataset, sess.current_checkpoint.agent_events, unit_speeds)
        agent_events = _serialize_key_events(sess.current_checkpoint.agent_events)
        fuel_within_tol, fuel_err_kg = _fuel_conservation_from_checkpoint(
            sess.current_checkpoint, dataset
        )
        has_cp_dispatch = (
            sess.policy_mode in ("dispatch_from_checkpoint", "rolling_horizon", "rolling_horizon_fixed")
            and sess.spec.checkpoint_step > 0
            and sess.steps_completed > sess.spec.checkpoint_step
        )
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
            "completed": bool(sess.current_checkpoint.completed),
            "completion_reason": sess.current_checkpoint.completion_reason.value,
            "error_message": sess.error_message,
            "created_utc": sess.created_utc,
            "updated_utc": sess.updated_utc,
            "current_frame": sess.frames[-1] if sess.frames else None,
            "live_run": live_run,
            "optimization": sess.optimization_payload,
        }
        if include_comparison and sess.comparison_cache is not None:
            out["scenario_bundle"] = sess.comparison_cache
        return out

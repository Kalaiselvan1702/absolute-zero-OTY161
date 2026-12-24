"""Deterministic, bounded feasible first-step dispatch candidate generation (Phase 7.2.2).

Generates validated `DispatchPlan` candidates at a single frozen `STAGE1_PRE_DISPATCH`
checkpoint WITHOUT executing simulation rollouts or ranking by predicted outcomes.
Reuses Phase 6 target discovery, traversability, Dijkstra routing, suppression interval
resolution, baseline `NearestFeasibleDispatchPolicy`, and authoritative controller validation.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from fireline.agents.contracts import AgentRuntimeState, PlannedRoute, SuppressionTarget
from fireline.agents.controller import MultiAgentController
from fireline.agents.dispatch import (
    DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
    DispatchDecision,
    DispatchPlan,
    HoldIdleDispatchPolicy,
    NearestFeasibleDispatchPolicy,
    compute_target_spread_risk,
    is_solo_action_burnout_feasible,
)
from fireline.contracts.weather import wind_from_deg_to_enu_vector
from fireline.agents.pathfinding import compute_single_source_routes, find_shortest_path
from fireline.agents.suppression import resolve_cell_suppression_interval
from fireline.agents.targets import find_burning_targets, find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityGrid,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.units import UnitStatus
from fireline.optimization._identity import compute_full_checkpoint_state_digest
from fireline.optimization.contracts import (
    ASSET_THREATENED_TARGET_PRUNED_WARNING,
    GENERATION_STATUS_BOUNDED,
    GENERATION_STATUS_EXACT_ON_SELECTED,
    GENERATION_STATUS_TRIVIAL,
    CandidateCategory,
    CandidateGenConfig,
    CandidateGenerationResult,
    CandidatePlanSpec,
    CandidateSearchMode,
    CandidateSignature,
    RejectedCandidateRecord,
    TacticalSignature,
    compute_asset_catalogue_digest,
    compute_grid_identity,
    resolve_asset_catalogue_provenance_label,
)
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import CheckpointBoundary, SimulationCheckpoint
from fireline.simulation.state import CellState

_EPS = 1e-9
_HEURISTIC_LABEL = "UNCALIBRATED_PARTIAL_ASSIGNMENT_HEURISTIC_NOT_ADMISSIBLE_BOUND"


@dataclass(frozen=True)
class _UnitAction:
    unit_id: str
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    engagement_distance_m: float
    route: PlannedRoute
    decision: DispatchDecision


@dataclass(frozen=True)
class _RawCandidate:
    plan: DispatchPlan
    category: CandidateCategory
    method: str
    is_anchor: bool
    heuristic_score: float | None = None


def _canonical_sort_decisions(decisions: tuple[DispatchDecision, ...]) -> tuple[DispatchDecision, ...]:
    return tuple(
        sorted(
            decisions,
            key=lambda d: (
                d.unit_id,
                d.target.fire_cell[0],
                d.target.fire_cell[1],
                d.target.engagement_cell[0],
                d.target.engagement_cell[1],
            ),
        )
    )


def _canonical_signature(plan: DispatchPlan) -> CandidateSignature:
    return tuple(
        (
            d.unit_id,
            d.target.fire_cell,
            d.target.engagement_cell,
            d.route.waypoints,
        )
        for d in _canonical_sort_decisions(plan.decisions)
    )


def _tactical_signature(plan: DispatchPlan) -> TacticalSignature:
    return tuple(sorted((d.unit_id, d.target.fire_cell) for d in plan.decisions))


def _tactical_key_from_actions(acts: tuple[_UnitAction, ...]) -> TacticalSignature:
    return tuple(sorted((a.unit_id, a.fire_cell) for a in acts))


def _max_coalition_size(
    acts: tuple[_UnitAction, ...],
    base_target_claims: Mapping[tuple[int, int], int],
) -> int:
    if not acts:
        return 0
    counts: dict[tuple[int, int], int] = dict(base_target_claims)
    max_cnt = 0
    for a in acts:
        nv = counts.get(a.fire_cell, 0) + 1
        counts[a.fire_cell] = nv
        if nv > max_cnt:
            max_cnt = nv
    return max_cnt


def _spec_max_coalition_size(
    spec: CandidatePlanSpec,
    base_target_claims: Mapping[tuple[int, int], int],
) -> int:
    if not spec.assignments:
        return 0
    counts: dict[tuple[int, int], int] = dict(base_target_claims)
    max_cnt = 0
    for _, fc, _ in spec.assignments:
        nv = counts.get(fc, 0) + 1
        counts[fc] = nv
        if nv > max_cnt:
            max_cnt = nv
    return max_cnt


def _candidate_id_from_signature(sig: CandidateSignature) -> str:
    payload = repr(sig).encode("utf-8")
    return f"cand_{hashlib.sha256(payload).hexdigest()[:16]}"


def _count_unburned_moore_neighbors(cell_state: np.ndarray, row: int, col: int) -> int:
    rows, cols = cell_state.shape
    unburned_code = int(CellState.UNBURNED)
    nb_code = int(CellState.NON_BURNABLE)
    count = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if abs(dr) == 1 and abs(dc) == 1:
                if (
                    int(cell_state[row, nc]) == nb_code
                    or int(cell_state[nr, col]) == nb_code
                ):
                    continue
            if int(cell_state[nr, nc]) == unburned_code:
                count += 1
    return count


def _target_asset_threat_details(
    asset_crit_map: np.ndarray | None,
    asset_cells_index: Mapping[tuple[int, int], tuple[str, ...]],
    asset_crit_by_id: Mapping[str, float],
    row: int,
    col: int,
) -> tuple[float, tuple[str, ...], dict[str, float]]:
    if asset_crit_map is None:
        return 0.0, (), {}
    rows, cols = asset_crit_map.shape
    r0 = max(0, row - 1)
    r1 = min(rows, row + 2)
    c0 = max(0, col - 1)
    c1 = min(cols, col + 2)
    threat_val = float(asset_crit_map[r0:r1, c0:c1].max())
    hit_ids: set[str] = set()
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            cell_ids = asset_cells_index.get((rr, cc))
            if cell_ids:
                hit_ids.update(cell_ids)
    sorted_ids = tuple(sorted(hit_ids))
    crits = {aid: float(asset_crit_by_id[aid]) for aid in sorted_ids if aid in asset_crit_by_id}
    return threat_val, sorted_ids, crits


def _build_route_summaries(plan: DispatchPlan) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for d in _canonical_sort_decisions(plan.decisions):
        summaries[d.unit_id] = {
            "total_distance_m": round(float(d.route.total_distance_m), 6),
            "total_weighted_cost_m": round(float(d.route.total_weighted_cost_m), 6),
            "estimated_travel_minutes": round(float(d.route.estimated_travel_minutes), 6),
            "waypoint_count": len(d.route.waypoints),
        }
    return summaries


def _score_partial_plan_heuristic(
    chosen_actions: tuple[_UnitAction, ...],
    *,
    agents: Mapping[str, AgentRuntimeState],
    existing_target_claims: Mapping[tuple[int, int], int],
    req_effort_map: Mapping[tuple[int, int], float],
    burnout_map: Mapping[tuple[int, int], float],
    unburned_nbrs_map: Mapping[tuple[int, int], int],
    asset_threat_map: Mapping[tuple[int, int], float],
    suppression_effort_grid: np.ndarray,
    step: int,
    elapsed_start: float,
    dt_minutes: float,
    cfg: CandidateGenConfig,
    strategic_priorities: Mapping[tuple[int, int], float] | None = None,
) -> float:
    """Cheap analytical partial-assignment heuristic (NOT an admissible bound or objective).

    Groups units assigned to the same burning target together and reuses
    `resolve_cell_suppression_interval` to check whether a coalition can reach
    required suppression effort before natural burnout.
    """
    if not chosen_actions:
        return 0.0

    by_target: dict[tuple[int, int], list[_UnitAction]] = {}
    for act in chosen_actions:
        by_target.setdefault(act.fire_cell, []).append(act)

    score = 0.0
    for fc in sorted(by_target):
        acts = sorted(by_target[fc], key=lambda a: (a.route.estimated_travel_minutes, a.unit_id))
        fr, fcol = fc
        req_e = float(req_effort_map.get(fc, 0.0))
        cur_e = float(suppression_effort_grid[fr, fcol])
        burnout_t = burnout_map.get(fc)
        min_eta = min(a.route.estimated_travel_minutes for a in acts)
        if burnout_t is not None and math.isfinite(burnout_t):
            # Look ahead up to natural burnout for accurate cooperative coalition feasibility.
            eval_end = max(elapsed_start + dt_minutes, float(burnout_t) + _EPS)
        else:
            eval_end = elapsed_start + max(dt_minutes, min_eta + dt_minutes)

        unit_windows: list[tuple[AgentRuntimeState, float]] = []
        for a in acts:
            u = agents[a.unit_id]
            u_with_target = _UnitAction_as_agent(u, a)
            t_arr = elapsed_start + float(a.route.estimated_travel_minutes)
            unit_windows.append((u_with_target, t_arr))

        outcomes, _, suppressed, _ = resolve_cell_suppression_interval(
            unit_windows,
            current_cell_effort_units=cur_e,
            required_effort_units=req_e,
            step=step,
            interval_end_minutes=eval_end,
            burnout_elapsed_minutes=burnout_t,
        )

        target_value = (
            cfg.heuristic_frontier_neighbor_bonus * float(unburned_nbrs_map.get(fc, 0))
            + cfg.heuristic_asset_threat_bonus * float(asset_threat_map.get(fc, 0.0))
            + (float(strategic_priorities.get(fc, 0.0)) if strategic_priorities is not None else 0.0)
        )
        # Only award target containment value when the assigned unit(s) can actually
        # suppress the cell before natural burnout; penalize wasted capacity otherwise.
        if suppressed:
            score += 2.0 + target_value * 1.5
            if len(acts) + int(existing_target_claims.get(fc, 0)) >= 2:
                score += cfg.heuristic_cooperative_completion_bonus
        else:
            for a in acts:
                wasted = outcomes[a.unit_id].capacity_consumed_units if a.unit_id in outcomes else 0.0
                score -= max(0.5, cfg.heuristic_capacity_penalty * float(wasted))

        for a in acts:
            cap_used = outcomes[a.unit_id].capacity_consumed_units if a.unit_id in outcomes else 0.0
            score -= cfg.heuristic_travel_eta_penalty * float(a.route.estimated_travel_minutes)
            score -= cfg.heuristic_capacity_penalty * float(cap_used)

    return float(score)


def _UnitAction_as_agent(agent: AgentRuntimeState, act: _UnitAction) -> AgentRuntimeState:
    from dataclasses import replace as _dc_replace

    return _dc_replace(agent, assigned_target=act.decision.target)


def _make_decision_from_action(
    act_unit_id: str,
    fc: tuple[int, int],
    ecell: tuple[int, int],
    eng_dist_m: float,
    route: PlannedRoute,
    step: int,
    elapsed_start: float,
    reason: str,
) -> _UnitAction:
    tgt = SuppressionTarget(
        target_id=f"fire:{fc[0]},{fc[1]}",
        fire_row=fc[0],
        fire_col=fc[1],
        engagement_row=ecell[0],
        engagement_col=ecell[1],
        engagement_distance_m=eng_dist_m,
        assigned_step=step,
        assigned_at_minutes=float(elapsed_start),
    )
    dec = DispatchDecision(
        unit_id=act_unit_id,
        target=tgt,
        route=route,
        objective_value=float(route.estimated_travel_minutes),
        objective_name="candidate_gen_eta_min",
        reason=reason,
    )
    return _UnitAction(
        unit_id=act_unit_id,
        fire_cell=fc,
        engagement_cell=ecell,
        engagement_distance_m=eng_dist_m,
        route=route,
        decision=dec,
    )


def _can_add_action(
    act: _UnitAction,
    target_claims: Mapping[tuple[int, int], int],
    reserved_eng: Mapping[tuple[int, int], str],
    *,
    max_per_target: int,
    allow_same_cell_occupancy: bool,
) -> bool:
    if int(target_claims.get(act.fire_cell, 0)) + 1 > max_per_target:
        return False
    if not allow_same_cell_occupancy:
        holder = reserved_eng.get(act.engagement_cell)
        if holder is not None and holder != act.unit_id:
            return False
    return True


def _apply_action(
    act: _UnitAction,
    target_claims: dict[tuple[int, int], int],
    reserved_eng: dict[tuple[int, int], str],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], str]]:
    nc = dict(target_claims)
    nc[act.fire_cell] = nc.get(act.fire_cell, 0) + 1
    nr = dict(reserved_eng)
    nr[act.engagement_cell] = act.unit_id
    return nc, nr


def _plan_from_actions(actions: tuple[_UnitAction, ...]) -> DispatchPlan:
    return DispatchPlan(decisions=_canonical_sort_decisions(tuple(a.decision for a in actions)))


def generate_candidate_plans(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    config: CandidateGenConfig | None = None,
    strategic_priorities: Mapping[tuple[int, int], float] | None = None,
) -> CandidateGenerationResult:
    """Generate a deterministic, bounded set of validated first-step `DispatchPlan` candidates.

    Strictly operates at a single frozen `STAGE1_PRE_DISPATCH` checkpoint without
    mutating the checkpoint or running full counterfactual rollouts. Every emitted
    candidate is validated by `MultiAgentController._validate_forced_dispatch_plan`
    on an isolated controller clone.
    """
    t0 = time.perf_counter()
    cfg = config or CandidateGenConfig()
    if not isinstance(cfg, CandidateGenConfig):
        raise TypeError(f"config must be CandidateGenConfig, got {type(cfg).__name__}.")
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    if checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
        raise ValueError(
            "generate_candidate_plans requires a STAGE1_PRE_DISPATCH checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.completed:
        raise ValueError("Cannot generate candidate plans for a completed checkpoint.")
    if checkpoint.controller_snapshot is None or checkpoint.prepared_pre_dispatch is None:
        raise ValueError(
            "STAGE1_PRE_DISPATCH checkpoint missing controller_snapshot or prepared_pre_dispatch."
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint grid shape {checkpoint.current_state.shape} != "
            f"dataset grid shape {dataset.grid.shape}."
        )

    warnings: list[str] = []
    limitations: list[str] = [
        "Candidate generation produces feasible first-step plans only; NO rollout evaluation or optimality claim is made.",
        f"Partial-assignment scoring uses {_HEURISTIC_LABEL}.",
        "Anchor A (DispatchPlan()) means no new dispatch at this step only; follow-on dispatch depends on the rollout policy.",
        "Policy asymmetry (N5): NearestFeasibleDispatchPolicy ignores allow_same_cell_occupancy; shared-cell cooperative plans come from candidate generation.",
        "Conservative transit blocking (N6): route search treats active reserved engagement cells as intermediate obstacles matching NearestFeasibleDispatchPolicy.",
    ]

    # Isolate controller clone so authoritative validation can never touch checkpoint state.
    validator_ctrl: MultiAgentController = checkpoint.controller_snapshot.clone(
        retain_history=False, freeze_buffers=False
    )
    agents = validator_ctrl.states
    dcfg = validator_ctrl.config.dispatch
    allow_same_occ = bool(validator_ctrl.config.allow_same_cell_occupancy)
    max_per_target = dcfg.max_units_per_target if dcfg.allow_multi_unit_same_target else 1
    sim_state = checkpoint.current_state
    prep = checkpoint.prepared_pre_dispatch
    step = int(prep.step)
    elapsed_start = float(prep.elapsed_start)
    dt_minutes = float(prep.dt_minutes)
    req_effort_map = prep.req_effort_dict()
    burnout_map = prep.burnout_dict()
    grid_id = compute_grid_identity(dataset.grid)
    full_ckpt_digest = compute_full_checkpoint_state_digest(checkpoint)

    # Optional AssetDataset rasterization (strictly validates synthetic policy).
    asset_crit_map: np.ndarray | None = None
    asset_cells_index: dict[tuple[int, int], tuple[str, ...]] = {}
    asset_crit_by_id: dict[str, float] = {}
    asset_digest = compute_asset_catalogue_digest(assets)
    asset_prov_kind = resolve_asset_catalogue_provenance_label(assets)
    if assets is not None:
        rast = rasterize_assets_to_grid(
            assets, dataset.grid, forbid_synthetic=cfg.forbid_synthetic_assets
        )
        asset_crit_map = rast.buffered_criticality_map
        asset_crit_by_id = {
            rec.asset_id: float(rec.priority_criticality) for rec in assets.records
        }
        tmp_cell_ids: dict[tuple[int, int], set[str]] = {}
        for aid, cells in sorted(rast.per_asset_buffers.items()):
            for cell in cells:
                tmp_cell_ids.setdefault(cell, set()).add(aid)
        asset_cells_index = {cell: tuple(sorted(aids)) for cell, aids in tmp_cell_ids.items()}
        if asset_prov_kind == "SYNTHETIC":
            warnings.append(
                "SYNTHETIC_ASSETS_USED_FOR_TARGET_PRIORITY: asset dataset is SYNTHETIC; "
                "do not treat target priorities as real-world protection."
            )
        elif asset_prov_kind == "UNKNOWN":
            warnings.append(
                "UNKNOWN_ASSET_PROVENANCE_FOR_TARGET_PRIORITY: asset dataset has UNKNOWN provenance."
            )

    # Compute active target claims, reserved cells, and unit eligibility matching Phase 6 dispatch.
    base_target_claims: dict[tuple[int, int], int] = {}
    base_reserved_eng: dict[tuple[int, int], str] = {}
    reserved_cells: set[tuple[int, int]] = set()
    for uid in sorted(agents):
        u = agents[uid]
        reserved_cells.add(u.position)
        base_reserved_eng[u.position] = uid
        if u.assigned_target is not None:
            fc_act = u.assigned_target.fire_cell
            base_target_claims[fc_act] = base_target_claims.get(fc_act, 0) + 1
            reserved_cells.add(u.assigned_target.engagement_cell)
            base_reserved_eng[u.assigned_target.engagement_cell] = uid

    min_cap = max(1e-12, float(dcfg.min_dispatch_capacity_units))
    eligible_units: list[AgentRuntimeState] = []
    ineligible_reasons: dict[str, str] = {}
    for uid in sorted(agents):
        u = agents[uid]
        prof = getattr(u.spec, "resource_profile", None)
        lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
        if u.status != UnitStatus.AVAILABLE:
            ineligible_reasons[uid] = f"STATUS_{u.status.value}"
        elif u.remaining_cooldown_minutes > _EPS:
            ineligible_reasons[uid] = "UNIT_IN_COOLDOWN"
        elif u.remaining_capacity_units < min_cap:
            ineligible_reasons[uid] = "INSUFFICIENT_REMAINING_CAPACITY"
        elif (
            u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= _EPS
            and lpu is not None
        ):
            ineligible_reasons[uid] = "WATER_TANK_EMPTY_REQUIRES_REFILL"
        else:
            eligible_units.append(u)
    eligible_unit_ids = tuple(u.unit_id for u in eligible_units)

    # Mandatory Anchor A: no-new-dispatch first-step plan.
    anchor_hold = HoldIdleDispatchPolicy().plan_dispatch(
        agents,
        sim_state,
        dataset,
        step=step,
        elapsed_minutes=elapsed_start,
        traversability_policy=validator_ctrl.config.traversability,
        required_effort_fn=req_effort_map,
    )
    try:
        validator_ctrl._validate_forced_dispatch_plan(
            anchor_hold, sim_state, required_effort_fn=req_effort_map
        )
    except Exception as exc:
        raise ValueError(
            f"Mandatory Anchor A (no-new-dispatch DispatchPlan()) failed validation: {exc}"
        ) from exc

    # Mandatory Anchor B: exact NearestFeasibleDispatchPolicy output.
    anchor_nearest = NearestFeasibleDispatchPolicy(dcfg).plan_dispatch(
        agents,
        sim_state,
        dataset,
        step=step,
        elapsed_minutes=elapsed_start,
        traversability_policy=validator_ctrl.config.traversability,
        required_effort_fn=req_effort_map,
    )
    try:
        validator_ctrl._validate_forced_dispatch_plan(
            anchor_nearest, sim_state, required_effort_fn=req_effort_map
        )
    except Exception as exc:
        raise ValueError(
            f"Mandatory Anchor B (NearestFeasibleDispatchPolicy) failed validation: {exc}"
        ) from exc

    sig_hold = _canonical_signature(anchor_hold)
    sig_nearest = _canonical_signature(anchor_nearest)
    unique_anchor_count = 1 if sig_hold == sig_nearest else 2
    effective_max_candidates = cfg.max_candidates
    if unique_anchor_count > cfg.max_candidates:
        if cfg.allow_effective_cap_expansion_for_anchors:
            effective_max_candidates = unique_anchor_count
            warnings.append(
                f"EFFECTIVE_MAX_CANDIDATES_EXPANDED_FOR_MANDATORY_ANCHORS: raised from "
                f"{cfg.max_candidates} to {effective_max_candidates}."
            )
        else:
            raise ValueError(
                f"max_candidates={cfg.max_candidates} cannot accommodate "
                f"{unique_anchor_count} unique mandatory baseline anchors."
            )

    # Target discovery & mandatory baseline-target preservation.
    all_burning = find_burning_targets(sim_state.cell_state)
    eligible_targets = [
        fc for fc in all_burning if base_target_claims.get(fc, 0) < max_per_target
    ]
    # Physics-informed downwind spread-risk map shared with RiskAwareDispatchPolicy.
    wind_vec: tuple[float, float] | None = None
    wind_speed_ms = 0.0
    if dataset.weather is not None and step in dataset.weather.records["step"].values:
        ws = dataset.weather.get_step(step)
        wind_speed_ms = float(ws.wind_speed_m_s)
        wind_vec = wind_from_deg_to_enu_vector(float(ws.wind_direction_from_deg))

    unburned_nbrs_map = {
        fc: _count_unburned_moore_neighbors(sim_state.cell_state, fc[0], fc[1])
        for fc in eligible_targets
    }
    spread_risk_map = {
        fc: compute_target_spread_risk(fc, sim_state, dataset, wind_vec, wind_speed_ms)
        for fc in eligible_targets
    }
    asset_threat_details = {
        fc: _target_asset_threat_details(
            asset_crit_map, asset_cells_index, asset_crit_by_id, fc[0], fc[1]
        )
        for fc in eligible_targets
    }
    asset_threat_map = {fc: asset_threat_details[fc][0] for fc in eligible_targets}
    fuel_rem_map = {
        fc: float(sim_state.fuel_remaining[fc[0], fc[1]]) for fc in eligible_targets
    }

    mandatory_targets = {d.target.fire_cell for d in anchor_nearest.decisions}
    ranked_eligible = sorted(
        eligible_targets,
        key=lambda fc: (
            -asset_threat_map[fc],
            -round(float(strategic_priorities.get(fc, 0.0)), 6)
            if strategic_priorities is not None
            else 0.0,
            -round(spread_risk_map[fc], 6),
            -unburned_nbrs_map[fc],
            -fuel_rem_map[fc],
            fc[0],
            fc[1],
        ),
    )

    selected_set = set(mandatory_targets)
    if len(mandatory_targets) > cfg.max_targets:
        warnings.append(
            f"EFFECTIVE_TARGET_COUNT_EXCEEDS_MAX_TARGETS_TO_PRESERVE_ANCHOR: "
            f"kept {len(mandatory_targets)} mandatory baseline target(s) > max_targets={cfg.max_targets}."
        )
    else:
        for fc in ranked_eligible:
            if len(selected_set) >= cfg.max_targets:
                break
            selected_set.add(fc)

    selected_targets = tuple(sorted(selected_set))
    target_pruning_applied = len(selected_targets) < len(eligible_targets)

    # N4: explicit diagnostics when pruning removes targets carrying positive asset threat.
    pruned_asset_threatened: list[dict[str, Any]] = []
    if target_pruning_applied and asset_crit_map is not None:
        anchor_budget_conflict = len(mandatory_targets) >= cfg.max_targets
        removal_reason = (
            "MANDATORY_ANCHOR_TARGETS_EXHAUSTED_TARGET_BUDGET"
            if anchor_budget_conflict
            else "TARGET_BUDGET_LIMIT_MAX_TARGETS"
        )
        for fc in ranked_eligible:
            if fc in selected_set:
                continue
            threat_val, hit_ids, hit_crits = asset_threat_details[fc]
            if threat_val > 0.0:
                warnings.append(
                    f"{ASSET_THREATENED_TARGET_PRUNED_WARNING}: target={fc} pruned; "
                    f"heuristic_asset_threat_criticality={threat_val:.4f} "
                    "(heuristic 3x3 Moore max buffered criticality, NOT an exposure probability); "
                    f"asset_ids={list(hit_ids)}; asset_criticalities={hit_crits}; "
                    f"reason={removal_reason}; "
                    f"mandatory_anchor_budget_conflict={anchor_budget_conflict}."
                )
                pruned_asset_threatened.append(
                    {
                        "target": [fc[0], fc[1]],
                        "heuristic_asset_threat_criticality": round(threat_val, 6),
                        "asset_ids": list(hit_ids),
                        "asset_criticalities": dict(hit_crits),
                        "reason": removal_reason,
                        "mandatory_anchor_budget_conflict": anchor_budget_conflict,
                    }
                )

    # Cached traversability & routing matching controller validation semantics (B1).
    # Indirect engagement routes NEVER allow transiting active fire cells.
    # Direct target cell fc may be entered ONLY as the terminal goal of a route to fc itself.
    active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
    allow_direct = dcfg.engagement_range_cells == 0 or dcfg.allow_direct_target_cell_fallback
    trav_cache: dict[tuple[Any, frozenset[tuple[int, int]]], TraversabilityGrid] = {}
    trav_direct_cache: dict[
        tuple[Any, frozenset[tuple[int, int]], tuple[int, int]], TraversabilityGrid
    ] = {}
    route_cache: dict[
        tuple[tuple[int, int], float, Any, tuple[tuple[int, int], ...]],
        dict[tuple[int, int], PlannedRoute],
    ] = {}
    direct_route_cache: dict[
        tuple[tuple[int, int], float, Any, tuple[int, int]],
        PlannedRoute | None,
    ] = {}

    unit_actions: dict[str, list[_UnitAction]] = {u.unit_id: [] for u in eligible_units}
    unit_target_actions: dict[tuple[str, tuple[int, int]], list[_UnitAction]] = {}
    reachable_pairs = 0
    burnout_filtered_actions = 0
    enforce_solo_burnout = not (dcfg.allow_multi_unit_same_target and max_per_target >= 2)
    considered_actions = len(eligible_units)  # IDLE action per eligible unit

    rows_g, cols_g = dataset.grid.shape
    eng_r = dcfg.engagement_range_cells
    for u in eligible_units:
        other_occupied = (
            set() if allow_same_occ else (reserved_cells - {u.position})
        )
        occ_frozen = frozenset(other_occupied)
        base_trav, comp_labels = get_static_traversability_components(
            dataset,
            unit_constraints=u.movement_constraints,
            policy=validator_ctrl.config.traversability,
        )
        u_comp = int(comp_labels[u.position]) if bool(base_trav[u.position]) else 0
        trav_key = (u.movement_constraints, occ_frozen)
        trav_indirect = trav_cache.get(trav_key)

        target_eng_map: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
        indirect_goals_set: set[tuple[int, int]] = set()
        direct_routes_for_unit: dict[tuple[int, int], PlannedRoute] = {}

        for fc in selected_targets:
            if dcfg.require_full_suppression_capacity:
                req_e = float(req_effort_map.get(fc, 0.0))
                if u.remaining_capacity_units * u.suppression_effectiveness < req_e - _EPS:
                    continue
            if u_comp > 0:
                r0 = max(0, fc[0] - eng_r)
                r1 = min(rows_g, fc[0] + eng_r + 1)
                c0 = max(0, fc[1] - eng_r)
                c1 = min(cols_g, fc[1] + eng_r + 1)
                if not bool((comp_labels[r0:r1, c0:c1] == u_comp).any()):
                    continue
            if trav_indirect is None:
                trav_indirect = build_traversability_grid(
                    dataset,
                    unit_constraints=u.movement_constraints,
                    policy=validator_ctrl.config.traversability,
                    active_fire_mask=active_fire_mask,
                    occupied_cells=other_occupied,
                    allowed_goal_cells=(),
                )
                trav_cache[trav_key] = trav_indirect
            eng_list: tuple[tuple[tuple[int, int], float], ...] = ()
            if dcfg.engagement_range_cells > 0:
                eng_list = find_engagement_cells(
                    fc,
                    trav_indirect,
                    dataset.grid,
                    engagement_range_cells=dcfg.engagement_range_cells,
                    allow_direct_target_cell_fallback=False,
                    occupied_cells=other_occupied,
                    unit_position=u.position,
                )
            if eng_list:
                filt_eng = (
                    tuple((ecell, d_m) for ecell, d_m in eng_list if int(comp_labels[ecell]) == u_comp)
                    if u_comp > 0
                    else eng_list
                )
                if filt_eng:
                    target_eng_map[fc] = filt_eng
                    for ecell, _ in filt_eng:
                        indirect_goals_set.add(ecell)
                    continue
            elif allow_direct:
                if u.movement_constraints.allow_active_fire_traversal:
                    trav_direct = trav_indirect
                    direct_trav_key: Any = trav_key
                else:
                    direct_trav_key = (u.movement_constraints, occ_frozen, fc)
                    trav_direct = trav_direct_cache.get(direct_trav_key)
                    if trav_direct is None:
                        trav_direct = build_traversability_grid(
                            dataset,
                            unit_constraints=u.movement_constraints,
                            policy=validator_ctrl.config.traversability,
                            active_fire_mask=active_fire_mask,
                            occupied_cells=other_occupied,
                            allowed_goal_cells=(fc,),
                        )
                        trav_direct_cache[direct_trav_key] = trav_direct

                direct_eng = find_engagement_cells(
                    fc,
                    trav_direct,
                    dataset.grid,
                    engagement_range_cells=0,
                    allow_direct_target_cell_fallback=True,
                    occupied_cells=other_occupied,
                    unit_position=u.position,
                )
                if not direct_eng:
                    continue
                if u.movement_constraints.allow_active_fire_traversal:
                    target_eng_map[fc] = direct_eng
                    indirect_goals_set.add(fc)
                else:
                    drt_key = (u.position, float(u.travel_speed_m_s), direct_trav_key, fc)
                    if drt_key in direct_route_cache:
                        rt_direct = direct_route_cache[drt_key]
                    else:
                        rt_direct = find_shortest_path(
                            u.position,
                            fc,
                            trav_direct,
                            dataset.grid,
                            travel_speed_m_s=u.travel_speed_m_s,
                            allow_start_blocked=True,
                        )
                        direct_route_cache[drt_key] = rt_direct
                    if rt_direct is not None:
                        target_eng_map[fc] = direct_eng
                        direct_routes_for_unit[fc] = rt_direct

        if not indirect_goals_set and not direct_routes_for_unit:
            continue

        routes_map: dict[tuple[int, int], PlannedRoute] = {}
        if indirect_goals_set:
            all_goals_sorted = tuple(sorted(indirect_goals_set))
            rt_key = (u.position, float(u.travel_speed_m_s), trav_key, all_goals_sorted)
            cached_map = route_cache.get(rt_key)
            if cached_map is None:
                cached_map = compute_single_source_routes(
                    u.position,
                    all_goals_sorted,
                    trav_indirect,
                    dataset.grid,
                    travel_speed_m_s=u.travel_speed_m_s,
                    allow_start_blocked=True,
                )
                route_cache[rt_key] = cached_map
            routes_map = cached_map

        for fc in selected_targets:
            eng_list = target_eng_map.get(fc)
            if not eng_list:
                continue
            feasible_engs: list[tuple[float, float, int, int, PlannedRoute, float]] = []
            for ecell, eng_dist_m in eng_list:
                rt = (
                    direct_routes_for_unit.get(fc)
                    if (ecell == fc and fc in direct_routes_for_unit)
                    else routes_map.get(ecell)
                )
                if rt is None:
                    continue
                feasible_engs.append(
                    (
                        round(float(rt.estimated_travel_minutes), 9),
                        round(float(rt.total_distance_m), 9),
                        ecell[0],
                        ecell[1],
                        rt,
                        eng_dist_m,
                    )
                )
            if not feasible_engs:
                continue
            reachable_pairs += 1
            feasible_engs.sort(key=lambda item: item[:4])
            kept = feasible_engs[: cfg.max_engagement_cells_per_pair]
            req_e_fc = float(req_effort_map.get(fc, 0.0))
            cur_e_fc = float(validator_ctrl.suppression_effort[fc[0], fc[1]])
            rem_e_fc = max(0.0, req_e_fc - cur_e_fc)
            bt_fc = burnout_map.get(fc)
            pair_acts: list[_UnitAction] = []
            for eta_r, _, er, ec, rt, eng_dist_m in kept:
                if enforce_solo_burnout and not is_solo_action_burnout_feasible(
                    elapsed_minutes=elapsed_start,
                    eta_minutes=float(rt.estimated_travel_minutes),
                    remaining_effort_units=rem_e_fc,
                    remaining_capacity_units=float(u.remaining_capacity_units),
                    suppression_rate_units_per_min=float(u.suppression_rate_units_per_min),
                    suppression_effectiveness=float(u.suppression_effectiveness),
                    burnout_elapsed_minutes=bt_fc,
                    safety_margin_min=DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
                ):
                    burnout_filtered_actions += 1
                    continue
                act = _make_decision_from_action(
                    u.unit_id,
                    fc,
                    (er, ec),
                    eng_dist_m,
                    rt,
                    step,
                    elapsed_start,
                    reason="CANDIDATE_GEN_FEASIBLE",
                )
                pair_acts.append(act)
                unit_actions[u.unit_id].append(act)
            if pair_acts:
                unit_target_actions[(u.unit_id, fc)] = pair_acts
                considered_actions += len(pair_acts)

    # Sort each unit's action list deterministically (ETA, distance, fire cell, engagement cell).
    for uid in eligible_unit_ids:
        unit_actions[uid].sort(
            key=lambda a: (
                round(float(a.route.estimated_travel_minutes), 9),
                round(float(a.route.total_distance_m), 9),
                a.fire_cell[0],
                a.fire_cell[1],
                a.engagement_cell[0],
                a.engagement_cell[1],
            )
        )

    cartesian_size = (
        math.prod(1 + len(unit_actions[uid]) for uid in eligible_unit_ids)
        if eligible_unit_ids
        else 1
    )

    def _score_actions(acts: tuple[_UnitAction, ...]) -> float:
        return _score_partial_plan_heuristic(
            acts,
            agents=agents,
            existing_target_claims=base_target_claims,
            req_effort_map=req_effort_map,
            burnout_map=burnout_map,
            unburned_nbrs_map=unburned_nbrs_map,
            asset_threat_map=asset_threat_map,
            suppression_effort_grid=validator_ctrl.suppression_effort,
            step=step,
            elapsed_start=elapsed_start,
            dt_minutes=dt_minutes,
            cfg=cfg,
            strategic_priorities=strategic_priorities,
        )

    # Assemble raw candidates starting with mandatory anchors.
    raw_candidates: list[_RawCandidate] = [
        _RawCandidate(
            plan=anchor_hold,
            category=CandidateCategory.ANCHOR_NO_NEW_DISPATCH,
            method="anchor_hold_first_step",
            is_anchor=True,
            heuristic_score=0.0,
        ),
        _RawCandidate(
            plan=anchor_nearest,
            category=CandidateCategory.ANCHOR_NEAREST_FEASIBLE,
            method="anchor_nearest_feasible_dispatch",
            is_anchor=True,
            heuristic_score=_score_actions(
                tuple(
                    _make_decision_from_action(
                        d.unit_id,
                        d.target.fire_cell,
                        d.target.engagement_cell,
                        d.target.engagement_distance_m,
                        d.route,
                        step,
                        elapsed_start,
                        d.reason,
                    )
                    for d in anchor_nearest.decisions
                )
            ),
        ),
    ]

    def _is_cooperative(acts: tuple[_UnitAction, ...]) -> bool:
        counts: dict[tuple[int, int], int] = dict(base_target_claims)
        for a in acts:
            counts[a.fire_cell] = counts.get(a.fire_cell, 0) + 1
            if counts[a.fire_cell] >= 2:
                return True
        return False

    def _is_reserve_variant(acts: tuple[_UnitAction, ...]) -> bool:
        return 0 < len(acts) < len(eligible_unit_ids)

    def _uses_alt_engagement(acts: tuple[_UnitAction, ...]) -> bool:
        for a in acts:
            pair = unit_target_actions.get((a.unit_id, a.fire_cell), [])
            if len(pair) >= 2 and a.engagement_cell != pair[0].engagement_cell:
                return True
        return False

    # Structured diversity generators (exact, heuristic, cooperative, reserve, alt-eng).
    anchor_nearest_actions: list[_UnitAction] = [
        _make_decision_from_action(
            d.unit_id,
            d.target.fire_cell,
            d.target.engagement_cell,
            d.target.engagement_distance_m,
            d.route,
            step,
            elapsed_start,
            d.reason,
        )
        for d in _canonical_sort_decisions(anchor_nearest.decisions)
    ]
    feasible_anchor_actions: list[_UnitAction] = []
    if enforce_solo_burnout:
        for act in anchor_nearest_actions:
            u_act = agents[act.unit_id]
            req_e_a = float(req_effort_map.get(act.fire_cell, 0.0))
            cur_e_a = float(validator_ctrl.suppression_effort[act.fire_cell[0], act.fire_cell[1]])
            if is_solo_action_burnout_feasible(
                elapsed_minutes=elapsed_start,
                eta_minutes=float(act.route.estimated_travel_minutes),
                remaining_effort_units=max(0.0, req_e_a - cur_e_a),
                remaining_capacity_units=float(u_act.remaining_capacity_units),
                suppression_rate_units_per_min=float(u_act.suppression_rate_units_per_min),
                suppression_effectiveness=float(u_act.suppression_effectiveness),
                burnout_elapsed_minutes=burnout_map.get(act.fire_cell),
                safety_margin_min=DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
            ):
                feasible_anchor_actions.append(act)
    else:
        feasible_anchor_actions = list(anchor_nearest_actions)

    if not eligible_units or not selected_targets or reachable_pairs == 0 or not any(unit_actions.values()):
        coalition_gen_sigs: set[CandidateSignature] = set()
        minimal_suppressing_sigs: set[CandidateSignature] = set()
        search_mode = CandidateSearchMode.TRIVIAL_EMPTY_ONLY
        search_label = GENERATION_STATUS_TRIVIAL
        truncated_flag = False
        if burnout_filtered_actions > 0:
            warnings.append(
                f"BURNOUT_FEASIBILITY_FILTERED_ACTIONS: excluded {burnout_filtered_actions} "
                "solo action(s) that could not finish suppression before natural burnout."
            )
    else:
        # 1. Greedy variants under alternative deterministic target priority orders.
        if cfg.enable_greedy_priority_variants:
            priority_orders: list[tuple[str, list[tuple[int, int]]]] = [
                (
                    "greedy_asset_frontier",
                    sorted(
                        selected_targets,
                        key=lambda fc: (
                            -asset_threat_map[fc],
                            -round(float(strategic_priorities.get(fc, 0.0)), 6)
                            if strategic_priorities is not None
                            else 0.0,
                            -round(spread_risk_map[fc], 6),
                            -unburned_nbrs_map[fc],
                            fc[0],
                            fc[1],
                        ),
                    ),
                ),
                (
                    "greedy_high_fuel",
                    sorted(
                        selected_targets,
                        key=lambda fc: (-fuel_rem_map[fc], fc[0], fc[1]),
                    ),
                ),
                (
                    "greedy_earliest_burnout",
                    sorted(
                        selected_targets,
                        key=lambda fc: (
                            float(burnout_map.get(fc, math.inf)),
                            fc[0],
                            fc[1],
                        ),
                    ),
                ),
                (
                    "greedy_lowest_effort",
                    sorted(
                        selected_targets,
                        key=lambda fc: (
                            float(req_effort_map.get(fc, 0.0)),
                            fc[0],
                            fc[1],
                        ),
                    ),
                ),
            ]
            if strategic_priorities is not None:
                priority_orders.append(
                    (
                        "greedy_corridor_sealing",
                        sorted(
                            selected_targets,
                            key=lambda fc: (
                                -round(float(strategic_priorities.get(fc, 0.0)), 6),
                                -round(spread_risk_map[fc], 6),
                                fc[0],
                                fc[1],
                            ),
                        ),
                    )
                )
            for method_name, t_order in priority_orders:
                g_claims = dict(base_target_claims)
                g_res = dict(base_reserved_eng)
                g_used: set[str] = set()
                g_acts: list[_UnitAction] = []
                for fc in t_order:
                    if g_claims.get(fc, 0) >= max_per_target:
                        continue
                    # Pick fastest reachable unused unit for target fc.
                    best_a: _UnitAction | None = None
                    for uid in eligible_unit_ids:
                        if uid in g_used:
                            continue
                        for a in unit_target_actions.get((uid, fc), ()):
                            if _can_add_action(
                                a,
                                g_claims,
                                g_res,
                                max_per_target=max_per_target,
                                allow_same_cell_occupancy=allow_same_occ,
                            ):
                                if best_a is None or (
                                    round(a.route.estimated_travel_minutes, 9),
                                    a.unit_id,
                                ) < (
                                    round(best_a.route.estimated_travel_minutes, 9),
                                    best_a.unit_id,
                                ):
                                    best_a = a
                                break
                    if best_a is not None:
                        g_used.add(best_a.unit_id)
                        g_claims, g_res = _apply_action(best_a, g_claims, g_res)
                        g_acts.append(best_a)
                if g_acts:
                    tup = tuple(sorted(g_acts, key=lambda a: a.unit_id))
                    raw_candidates.append(
                        _RawCandidate(
                            plan=_plan_from_actions(tup),
                            category=CandidateCategory.GREEDY_PRIORITY_VARIANT,
                            method=method_name,
                            is_anchor=False,
                            heuristic_score=_score_actions(tup),
                        )
                    )

        # 2. Variable-size bounded cooperative coalitions (2 <= size <= max_units_per_target).
        coalition_gen_sigs: set[CandidateSignature] = set()
        minimal_suppressing_sigs: set[CandidateSignature] = set()
        if (
            cfg.enable_cooperative_assignments
            and dcfg.allow_multi_unit_same_target
            and max_per_target >= 2
        ):
            def _eval_coalition_suppressed(
                fc_target: tuple[int, int], acts: tuple[_UnitAction, ...]
            ) -> bool:
                fr_t, fcol_t = fc_target
                req_e = float(req_effort_map.get(fc_target, 0.0))
                cur_e = float(validator_ctrl.suppression_effort[fr_t, fcol_t])
                bt = burnout_map.get(fc_target)
                min_eta_t = min(a.route.estimated_travel_minutes for a in acts)
                if bt is not None and math.isfinite(bt):
                    eval_end_t = max(
                        elapsed_start + dt_minutes,
                        min(float(bt) + _EPS, elapsed_start + 6.0 * dt_minutes),
                    )
                else:
                    eval_end_t = elapsed_start + max(dt_minutes, min_eta_t + dt_minutes)
                unit_windows = [
                    (
                        _UnitAction_as_agent(agents[a.unit_id], a),
                        elapsed_start + float(a.route.estimated_travel_minutes),
                    )
                    for a in sorted(acts, key=lambda x: (x.route.estimated_travel_minutes, x.unit_id))
                ]
                _, _, supp_flag, _ = resolve_cell_suppression_interval(
                    unit_windows,
                    current_cell_effort_units=cur_e,
                    required_effort_units=req_e,
                    step=step,
                    interval_end_minutes=eval_end_t,
                    burnout_elapsed_minutes=bt,
                )
                return bool(supp_flag)

            def _build_conflict_free_coalition(
                fc_target: tuple[int, int],
                ordered_units: list[_UnitAction],
                k_new_limit: int,
            ) -> tuple[_UnitAction, ...]:
                c_claims = dict(base_target_claims)
                c_res = dict(base_reserved_eng)
                c_acts: list[_UnitAction] = []
                for cand_a in ordered_units:
                    if len(c_acts) >= k_new_limit:
                        break
                    for alt_a in unit_target_actions.get((cand_a.unit_id, fc_target), ()):
                        if _can_add_action(
                            alt_a,
                            c_claims,
                            c_res,
                            max_per_target=max_per_target,
                            allow_same_cell_occupancy=allow_same_occ,
                        ):
                            c_acts.append(alt_a)
                            c_claims, c_res = _apply_action(alt_a, c_claims, c_res)
                            break
                return tuple(sorted(c_acts, key=lambda a: a.unit_id))

            def _complete_greedy_around(
                seed_acts: tuple[_UnitAction, ...],
            ) -> tuple[_UnitAction, ...] | None:
                c_used = {a.unit_id for a in seed_acts}
                if len(c_used) >= len(eligible_units):
                    return None
                comp_acts = list(seed_acts)
                comp_claims = dict(base_target_claims)
                comp_res = dict(base_reserved_eng)
                for a in seed_acts:
                    comp_claims, comp_res = _apply_action(a, comp_claims, comp_res)
                for uid in eligible_unit_ids:
                    if uid in c_used:
                        continue
                    for a in unit_actions[uid]:
                        if _can_add_action(
                            a,
                            comp_claims,
                            comp_res,
                            max_per_target=max_per_target,
                            allow_same_cell_occupancy=allow_same_occ,
                        ):
                            comp_acts.append(a)
                            comp_claims, comp_res = _apply_action(a, comp_claims, comp_res)
                            break
                if len(comp_acts) <= len(seed_acts):
                    return None
                return tuple(sorted(comp_acts, key=lambda a: a.unit_id))

            for fc in ranked_eligible:
                if fc not in selected_set:
                    continue
                existing_claims = base_target_claims.get(fc, 0)
                slots_left = max_per_target - existing_claims
                if slots_left < 1 or (existing_claims == 0 and slots_left < 2):
                    continue
                unit_best: list[_UnitAction] = []
                for uid in eligible_unit_ids:
                    pair = unit_target_actions.get((uid, fc), ())
                    if pair:
                        unit_best.append(pair[0])
                if len(unit_best) + existing_claims < 2:
                    continue

                eta_order = sorted(
                    unit_best,
                    key=lambda a: (
                        round(a.route.estimated_travel_minutes, 9),
                        -round(
                            agents[a.unit_id].suppression_rate_units_per_min
                            * agents[a.unit_id].suppression_effectiveness,
                            9,
                        ),
                        a.unit_id,
                    ),
                )
                power_order = sorted(
                    unit_best,
                    key=lambda a: (
                        -round(
                            agents[a.unit_id].suppression_rate_units_per_min
                            * agents[a.unit_id].suppression_effectiveness,
                            9,
                        ),
                        round(a.route.estimated_travel_minutes, 9),
                        a.unit_id,
                    ),
                )

                max_total_size = min(max_per_target, existing_claims + len(unit_best))
                min_total_size = max(2, existing_claims + 1)

                # Collect candidate coalitions per ordering across 2 <= total_size <= max_total_size.
                per_target_pool: dict[
                    TacticalSignature,
                    tuple[tuple[_UnitAction, ...], int, bool, float, str],
                ] = {}
                min_suppressing_entries: list[tuple[int, float, TacticalSignature]] = []
                size2_entries: list[tuple[float, TacticalSignature]] = []
                largest_entries: list[tuple[int, float, TacticalSignature]] = []

                for ord_name, ordered in (("eta", eta_order), ("power", power_order)):
                    for total_size in range(min_total_size, max_total_size + 1):
                        k_new = total_size - existing_claims
                        if k_new < 1 or k_new > slots_left:
                            continue
                        tup = _build_conflict_free_coalition(fc, ordered, k_new)
                        achieved_total = len(tup) + existing_claims
                        if achieved_total < 2 or achieved_total > max_per_target:
                            continue
                        tac = _tactical_key_from_actions(tup)
                        if tac in per_target_pool:
                            continue
                        suppressed_flag = _eval_coalition_suppressed(fc, tup)
                        sc = _score_actions(tup)
                        method_lbl = f"cooperative_coalition_{ord_name}_k{achieved_total}_{fc[0]}_{fc[1]}"
                        per_target_pool[tac] = (tup, achieved_total, suppressed_flag, sc, method_lbl)
                        if suppressed_flag:
                            min_suppressing_entries.append((achieved_total, -sc, tac))
                        if achieved_total == 2:
                            size2_entries.append((-sc, tac))
                        largest_entries.append((-achieved_total, -sc, tac))

                if not per_target_pool:
                    continue

                # Prioritize: (1) smallest suppressing coalition, (2) one size-2,
                # (3) largest feasible coalition, (4) fill remaining up to max_coalitions_per_target.
                chosen_tacs: list[TacticalSignature] = []
                min_supp_k_for_target: int | None = None
                if min_suppressing_entries:
                    min_suppressing_entries.sort()
                    min_supp_k_for_target = min_suppressing_entries[0][0]
                    chosen_tacs.append(min_suppressing_entries[0][2])
                if size2_entries:
                    size2_entries.sort()
                    s2_tac = size2_entries[0][1]
                    if s2_tac not in chosen_tacs and len(chosen_tacs) < cfg.max_coalitions_per_target:
                        chosen_tacs.append(s2_tac)
                if largest_entries:
                    largest_entries.sort()
                    lg_tac = largest_entries[0][2]
                    if lg_tac not in chosen_tacs and len(chosen_tacs) < cfg.max_coalitions_per_target:
                        chosen_tacs.append(lg_tac)
                for tac in sorted(
                    per_target_pool,
                    key=lambda t: (
                        0 if per_target_pool[t][2] else 1,
                        -per_target_pool[t][3],
                        t,
                    ),
                ):
                    if len(chosen_tacs) >= cfg.max_coalitions_per_target:
                        break
                    if tac not in chosen_tacs:
                        chosen_tacs.append(tac)

                for tac in chosen_tacs:
                    tup, achieved_total, supp_ok, sc, method_lbl = per_target_pool[tac]
                    is_min_supp = (
                        supp_ok
                        and min_supp_k_for_target is not None
                        and achieved_total == min_supp_k_for_target
                    )
                    plan_c = _plan_from_actions(tup)
                    sig_c = _canonical_signature(plan_c)
                    coalition_gen_sigs.add(sig_c)
                    if is_min_supp:
                        minimal_suppressing_sigs.add(sig_c)
                    raw_candidates.append(
                        _RawCandidate(
                            plan=plan_c,
                            category=CandidateCategory.COOPERATIVE_COALITION,
                            method=method_lbl,
                            is_anchor=False,
                            heuristic_score=sc,
                        )
                    )
                    comp_tup = _complete_greedy_around(tup)
                    if comp_tup is not None:
                        plan_comp = _plan_from_actions(comp_tup)
                        sig_comp = _canonical_signature(plan_comp)
                        coalition_gen_sigs.add(sig_comp)
                        if is_min_supp:
                            minimal_suppressing_sigs.add(sig_comp)
                        raw_candidates.append(
                            _RawCandidate(
                                plan=plan_comp,
                                category=CandidateCategory.COOPERATIVE_COALITION,
                                method=f"{method_lbl}_completed",
                                is_anchor=False,
                                heuristic_score=_score_actions(comp_tup),
                            )
                        )

        # 3. Hold-idle / reserve variants from burnout-feasible subset of NearestFeasible anchor.
        if cfg.enable_hold_idle_variants and len(feasible_anchor_actions) >= 1:
            if len(feasible_anchor_actions) < len(anchor_nearest_actions):
                full_feas_tup = tuple(sorted(feasible_anchor_actions, key=lambda a: a.unit_id))
                raw_candidates.append(
                    _RawCandidate(
                        plan=_plan_from_actions(full_feas_tup),
                        category=CandidateCategory.RESERVE_HOLD_IDLE_VARIANT,
                        method="reserve_burnout_filtered_anchor",
                        is_anchor=False,
                        heuristic_score=_score_actions(full_feas_tup),
                    )
                )
            for idx in range(len(feasible_anchor_actions)):
                reduced = tuple(a for j, a in enumerate(feasible_anchor_actions) if j != idx)
                if not reduced:
                    continue
                raw_candidates.append(
                    _RawCandidate(
                        plan=_plan_from_actions(reduced),
                        category=CandidateCategory.RESERVE_HOLD_IDLE_VARIANT,
                        method=f"reserve_hold_idle_{feasible_anchor_actions[idx].unit_id}",
                        is_anchor=False,
                        heuristic_score=_score_actions(reduced),
                    )
                )

        # 4. Alternative engagement-cell variants from burnout-feasible subset of NearestFeasible anchor.
        if cfg.enable_alternative_engagement_variants and feasible_anchor_actions:
            for idx, base_a in enumerate(feasible_anchor_actions):
                alts = unit_target_actions.get((base_a.unit_id, base_a.fire_cell), ())
                for alt_a in alts:
                    if alt_a.engagement_cell == base_a.engagement_cell:
                        continue
                    others = [a for j, a in enumerate(feasible_anchor_actions) if j != idx]
                    tmp_claims = dict(base_target_claims)
                    tmp_res = dict(base_reserved_eng)
                    for o in others:
                        tmp_claims, tmp_res = _apply_action(o, tmp_claims, tmp_res)
                    if _can_add_action(
                        alt_a,
                        tmp_claims,
                        tmp_res,
                        max_per_target=max_per_target,
                        allow_same_cell_occupancy=allow_same_occ,
                    ):
                        swapped = tuple(sorted([*others, alt_a], key=lambda a: a.unit_id))
                        raw_candidates.append(
                            _RawCandidate(
                                plan=_plan_from_actions(swapped),
                                category=CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL,
                                method=f"alt_engagement_{base_a.unit_id}_{alt_a.engagement_cell[0]}_{alt_a.engagement_cell[1]}",
                                is_anchor=False,
                                heuristic_score=_score_actions(swapped),
                            )
                        )
                        break

        # 5. Adaptive core search: exact enumeration vs bounded heuristic beam search.
        if cartesian_size <= cfg.exact_enum_cap:
            search_mode = CandidateSearchMode.EXACT_ENUMERATION
            search_label = GENERATION_STATUS_EXACT_ON_SELECTED
            if target_pruning_applied:
                warnings.append(
                    "EXACT_ENUMERATION_ON_PRUNED_TARGETS_NOT_GLOBAL: exact enumeration ran "
                    f"over {len(selected_targets)} of {len(eligible_targets)} eligible targets."
                )
            truncated_flag = False
            per_unit_choices: list[list[_UnitAction | None]] = [
                [None, *unit_actions[uid]] for uid in eligible_unit_ids
            ]
            for combo in product(*per_unit_choices):
                chosen_acts: list[_UnitAction] = []
                c_claims = dict(base_target_claims)
                c_res = dict(base_reserved_eng)
                feasible = True
                for act in combo:
                    if act is None:
                        continue
                    if not _can_add_action(
                        act,
                        c_claims,
                        c_res,
                        max_per_target=max_per_target,
                        allow_same_cell_occupancy=allow_same_occ,
                    ):
                        feasible = False
                        break
                    chosen_acts.append(act)
                    c_claims, c_res = _apply_action(act, c_claims, c_res)
                if not feasible:
                    continue
                tup = tuple(chosen_acts)
                if _is_cooperative(tup):
                    cat = CandidateCategory.COOPERATIVE_COALITION
                elif _uses_alt_engagement(tup):
                    cat = CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL
                elif _is_reserve_variant(tup):
                    cat = CandidateCategory.RESERVE_HOLD_IDLE_VARIANT
                else:
                    cat = CandidateCategory.EXACT_ENUMERATED
                raw_candidates.append(
                    _RawCandidate(
                        plan=_plan_from_actions(tup),
                        category=cat,
                        method="exact_enumeration",
                        is_anchor=False,
                        heuristic_score=_score_actions(tup),
                    )
                )
        else:
            search_mode = CandidateSearchMode.BOUNDED_HEURISTIC_BEAM
            search_label = GENERATION_STATUS_BOUNDED
            truncated_flag = True
            # Beam state: (chosen_actions_tuple, claims, reserved_eng, heuristic_score)
            beam: list[tuple[tuple[_UnitAction, ...], dict[tuple[int, int], int], dict[tuple[int, int], str], float]] = [
                ((), dict(base_target_claims), dict(base_reserved_eng), 0.0)
            ]
            for uid in eligible_unit_ids:
                u_acts = unit_actions[uid][: cfg.max_expansions_per_beam_state]
                next_beam_map: dict[
                    tuple[tuple[str, tuple[int, int], tuple[int, int]], ...],
                    tuple[tuple[_UnitAction, ...], dict[tuple[int, int], int], dict[tuple[int, int], str], float],
                ] = {}
                for acts_so_far, claims_so_far, res_so_far, _ in beam:
                    # Always expand IDLE for unit uid.
                    idle_key = tuple((a.unit_id, a.fire_cell, a.engagement_cell) for a in acts_so_far)
                    if idle_key not in next_beam_map:
                        next_beam_map[idle_key] = (
                            acts_so_far,
                            claims_so_far,
                            res_so_far,
                            _score_actions(acts_so_far),
                        )
                    for act in u_acts:
                        if not _can_add_action(
                            act,
                            claims_so_far,
                            res_so_far,
                            max_per_target=max_per_target,
                            allow_same_cell_occupancy=allow_same_occ,
                        ):
                            continue
                        n_acts = (*acts_so_far, act)
                        n_claims, n_res = _apply_action(act, claims_so_far, res_so_far)
                        key = tuple((a.unit_id, a.fire_cell, a.engagement_cell) for a in n_acts)
                        if key not in next_beam_map:
                            next_beam_map[key] = (n_acts, n_claims, n_res, _score_actions(n_acts))

                ranked_states = sorted(
                    next_beam_map.values(),
                    key=lambda item: (
                        -item[3],
                        tuple((a.unit_id, a.fire_cell, a.engagement_cell) for a in item[0]),
                    ),
                )
                # N3: keep at most 1 best engagement-cell variant per tactical signature in beam.
                dedup_tac_states: list[
                    tuple[
                        tuple[_UnitAction, ...],
                        dict[tuple[int, int], int],
                        dict[tuple[int, int], str],
                        float,
                    ]
                ] = []
                seen_beam_tacs: set[TacticalSignature] = set()
                for st in ranked_states:
                    btac = _tactical_key_from_actions(st[0])
                    if btac not in seen_beam_tacs:
                        seen_beam_tacs.add(btac)
                        dedup_tac_states.append(st)

                selected_beam = dedup_tac_states[: cfg.beam_width]
                # Preserve cooperative partial states across distinct sizes when allowed (M1).
                if (
                    dcfg.allow_multi_unit_same_target
                    and cfg.enable_cooperative_assignments
                    and len(selected_beam) >= 1
                ):
                    reserved_beam_states: list[
                        tuple[
                            tuple[_UnitAction, ...],
                            dict[tuple[int, int], int],
                            dict[tuple[int, int], str],
                            float,
                        ]
                    ] = []
                    if not any(_max_coalition_size(st[0], base_target_claims) == 2 for st in selected_beam):
                        coop2 = next(
                            (st for st in dedup_tac_states if _max_coalition_size(st[0], base_target_claims) == 2),
                            None,
                        )
                        if coop2 is not None:
                            reserved_beam_states.append(coop2)
                    if max_per_target >= 3 and not any(
                        _max_coalition_size(st[0], base_target_claims) >= 3 for st in selected_beam
                    ):
                        coop3p = next(
                            (st for st in dedup_tac_states if _max_coalition_size(st[0], base_target_claims) >= 3),
                            None,
                        )
                        if coop3p is not None:
                            reserved_beam_states.append(coop3p)
                    for r_st in reserved_beam_states:
                        if r_st in selected_beam:
                            continue
                        if len(selected_beam) < cfg.beam_width:
                            selected_beam.append(r_st)
                        elif len(selected_beam) >= 2:
                            # Replace lowest-scoring non-reserved tail state.
                            for idx_rep in range(len(selected_beam) - 1, 0, -1):
                                if selected_beam[idx_rep] not in reserved_beam_states:
                                    selected_beam[idx_rep] = r_st
                                    break
                        else:
                            selected_beam[-1] = r_st
                beam = selected_beam

            for acts_tup, _, _, bscore in beam:
                cat = (
                    CandidateCategory.COOPERATIVE_COALITION
                    if _is_cooperative(acts_tup)
                    else CandidateCategory.HEURISTIC_BEAM
                )
                bplan = _plan_from_actions(acts_tup)
                if cat == CandidateCategory.COOPERATIVE_COALITION:
                    coalition_gen_sigs.add(_canonical_signature(bplan))
                raw_candidates.append(
                    _RawCandidate(
                        plan=bplan,
                        category=cat,
                        method="bounded_heuristic_beam",
                        is_anchor=False,
                        heuristic_score=bscore,
                    )
                )

    # Deduplicate by canonical signature & validate EVERY unique candidate authoritatively.
    dedup_map: dict[
        CandidateSignature,
        tuple[DispatchPlan, CandidateCategory, set[CandidateCategory], str, bool, float | None],
    ] = {}
    dedup_count = 0
    for rc in raw_candidates:
        sig = _canonical_signature(rc.plan)
        if sig in dedup_map:
            dedup_count += 1
            plan_e, cat_e, sec_e, meth_e, anc_e, score_e = dedup_map[sig]
            sec_e.add(rc.category)
            # Always keep anchor primacy if a duplicate happens to be a mandatory anchor.
            if rc.is_anchor and not anc_e:
                dedup_map[sig] = (plan_e, rc.category, sec_e | {cat_e}, rc.method, True, score_e)
            elif score_e is None and rc.heuristic_score is not None:
                dedup_map[sig] = (plan_e, cat_e, sec_e, meth_e, anc_e, rc.heuristic_score)
            else:
                dedup_map[sig] = (plan_e, cat_e, sec_e, meth_e, anc_e, score_e)
        else:
            sorted_plan = DispatchPlan(decisions=_canonical_sort_decisions(rc.plan.decisions))
            dedup_map[sig] = (sorted_plan, rc.category, set(), rc.method, rc.is_anchor, rc.heuristic_score)

    rejected_records: list[RejectedCandidateRecord] = []
    valid_anchors: list[CandidatePlanSpec] = []
    valid_non_anchors: list[CandidatePlanSpec] = []

    prov_ctx = {
        "checkpoint_digest": checkpoint.checkpoint_digest,
        "grid_identity": grid_id,
        "asset_provenance_kind": asset_prov_kind,
        "search_heuristic_label": _HEURISTIC_LABEL,
    }

    for sig in sorted(dedup_map):
        plan_e, cat_e, sec_e, meth_e, anc_e, score_e = dedup_map[sig]
        try:
            validator_ctrl._validate_forced_dispatch_plan(
                plan_e, sim_state, required_effort_fn=req_effort_map
            )
        except Exception as exc:
            if anc_e:
                raise ValueError(
                    f"Mandatory anchor candidate ({meth_e}) failed authoritative validation: {exc}"
                ) from exc
            rejected_records.append(
                RejectedCandidateRecord(
                    canonical_signature=sig,
                    generation_method=meth_e,
                    reason=str(exc),
                )
            )
            continue

        cid = _candidate_id_from_signature(sig)
        spec = CandidatePlanSpec(
            candidate_id=cid,
            canonical_signature=sig,
            dispatch_plan=plan_e,
            generation_method=meth_e,
            category=cat_e,
            secondary_categories=tuple(sorted(sec_e, key=lambda c: c.value)),
            is_mandatory_anchor=anc_e,
            validation_status="VALIDATED_BY_CONTROLLER",
            assignments=tuple(
                (d.unit_id, d.target.fire_cell, d.target.engagement_cell)
                for d in plan_e.decisions
            ),
            tactical_signature=_tactical_signature(plan_e),
            route_summaries=_build_route_summaries(plan_e),
            heuristic_score=score_e,
            warnings=(
                ("SYNTHETIC_ASSET_PRIORITY_USED",) if asset_prov_kind == "SYNTHETIC" else ()
            ),
            provenance_context=prov_ctx,
        )
        if anc_e:
            valid_anchors.append(spec)
        else:
            valid_non_anchors.append(spec)

    # Order anchors deterministically (hold first, then nearest) and enforce tactical diversity (N3).
    valid_anchors.sort(key=lambda c: (0 if c.category == CandidateCategory.ANCHOR_NO_NEW_DISPATCH else 1, c.canonical_signature))
    remaining_slots = max(0, effective_max_candidates - len(valid_anchors))

    def _non_anchor_sort_key(c: CandidatePlanSpec) -> tuple[float, CandidateSignature]:
        return (-(c.heuristic_score if c.heuristic_score is not None else -math.inf), c.canonical_signature)

    valid_non_anchors.sort(key=_non_anchor_sort_key)

    selected_non_anchors: list[CandidatePlanSpec] = []
    chosen_sigs: set[CandidateSignature] = set()
    tactical_counts: dict[TacticalSignature, int] = {}
    for anc in valid_anchors:
        tactical_counts[anc.tactical_signature] = tactical_counts.get(anc.tactical_signature, 0) + 1

    def _try_add(c: CandidatePlanSpec, *, max_per_tac: int) -> bool:
        if len(selected_non_anchors) >= remaining_slots:
            return False
        if c.canonical_signature in chosen_sigs:
            return False
        if tactical_counts.get(c.tactical_signature, 0) >= max_per_tac:
            return False
        selected_non_anchors.append(c)
        chosen_sigs.add(c.canonical_signature)
        tactical_counts[c.tactical_signature] = tactical_counts.get(c.tactical_signature, 0) + 1
        return True

    # Pass 1a: reserve 1 slot per distinct cooperative coalition max-size (unseen tactical family first).
    distinct_coal_sizes = sorted(
        {
            ks
            for c in valid_non_anchors
            if (
                c.category == CandidateCategory.COOPERATIVE_COALITION
                or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
            )
            and (ks := _spec_max_coalition_size(c, base_target_claims)) >= 2
        }
    )
    for k_sz in distinct_coal_sizes:
        if len(selected_non_anchors) >= remaining_slots:
            break
        # Prefer minimal-suppressing coalitions (where k_sz genuinely unlocks suppression),
        # unseen tactical families first.
        match = next(
            (
                c
                for c in valid_non_anchors
                if c.canonical_signature not in chosen_sigs
                and c.canonical_signature in minimal_suppressing_sigs
                and tactical_counts.get(c.tactical_signature, 0) == 0
                and (
                    c.category == CandidateCategory.COOPERATIVE_COALITION
                    or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
                )
                and _spec_max_coalition_size(c, base_target_claims) == k_sz
            ),
            None,
        )
        if match is None:
            match = next(
                (
                    c
                    for c in valid_non_anchors
                    if c.canonical_signature not in chosen_sigs
                    and tactical_counts.get(c.tactical_signature, 0) == 0
                    and (
                        c.category == CandidateCategory.COOPERATIVE_COALITION
                        or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
                    )
                    and _spec_max_coalition_size(c, base_target_claims) == k_sz
                ),
                None,
            )
        if match is None:
            match = next(
                (
                    c
                    for c in valid_non_anchors
                    if c.canonical_signature not in chosen_sigs
                    and tactical_counts.get(c.tactical_signature, 0)
                    < cfg.max_variants_per_tactical_assignment
                    and (
                        c.category == CandidateCategory.COOPERATIVE_COALITION
                        or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
                    )
                    and _spec_max_coalition_size(c, base_target_claims) == k_sz
                ),
                None,
            )
        if match is not None:
            _try_add(match, max_per_tac=cfg.max_variants_per_tactical_assignment)

    # Pass 1b: reserve 1 slot for reserve/idle, greedy priority, and alternative engagement diversity.
    for div_cat in (
        CandidateCategory.RESERVE_HOLD_IDLE_VARIANT,
        CandidateCategory.GREEDY_PRIORITY_VARIANT,
    ):
        if len(selected_non_anchors) >= remaining_slots:
            break
        match = next(
            (
                c
                for c in valid_non_anchors
                if c.canonical_signature not in chosen_sigs
                and tactical_counts.get(c.tactical_signature, 0) == 0
                and (c.category == div_cat or div_cat in c.secondary_categories)
            ),
            None,
        )
        if match is not None:
            _try_add(match, max_per_tac=1)

    if len(selected_non_anchors) < remaining_slots:
        alt_match = next(
            (
                c
                for c in valid_non_anchors
                if c.canonical_signature not in chosen_sigs
                and tactical_counts.get(c.tactical_signature, 0)
                < cfg.max_variants_per_tactical_assignment
                and (
                    c.category == CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL
                    or CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL in c.secondary_categories
                )
            ),
            None,
        )
        if alt_match is not None:
            _try_add(alt_match, max_per_tac=cfg.max_variants_per_tactical_assignment)

    # Pass 2: maximize distinct tactical families before accepting engagement-cell twins.
    for c in valid_non_anchors:
        if len(selected_non_anchors) >= remaining_slots:
            break
        _try_add(c, max_per_tac=1)

    # Pass 3: fill remaining slots with secondary engagement variants up to per-tactical cap.
    for c in valid_non_anchors:
        if len(selected_non_anchors) >= remaining_slots:
            break
        _try_add(c, max_per_tac=cfg.max_variants_per_tactical_assignment)

    if len(selected_non_anchors) < len(valid_non_anchors):
        truncated_flag = True

    final_candidates = tuple([*valid_anchors, *selected_non_anchors])
    coalition_retained = sum(
        1
        for c in final_candidates
        if (
            c.category == CandidateCategory.COOPERATIVE_COALITION
            or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
        )
    )
    distinct_tac_sigs = len({c.tactical_signature for c in final_candidates})
    distinct_full_sigs = len({c.canonical_signature for c in final_candidates})
    mandatory_anchor_ids = {
        "no_new_dispatch": _candidate_id_from_signature(sig_hold),
        "nearest_feasible": _candidate_id_from_signature(sig_nearest),
    }
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return CandidateGenerationResult(
        candidates=final_candidates,
        mandatory_anchor_ids=mandatory_anchor_ids,
        eligible_unit_ids=eligible_unit_ids,
        ineligible_unit_reasons=ineligible_reasons,
        total_burning_targets=len(all_burning),
        selected_targets=selected_targets,
        effective_target_count=len(selected_targets),
        target_pruning_applied=target_pruning_applied,
        reachable_unit_target_pairs=reachable_pairs,
        cartesian_action_space_size=cartesian_size,
        considered_actions_count=considered_actions,
        rejected_plans_count=len(rejected_records),
        rejected_plans=tuple(rejected_records),
        deduplicated_plans_count=dedup_count,
        search_mode=search_mode,
        search_result_label=search_label,
        truncated=truncated_flag,
        effective_max_candidates=effective_max_candidates,
        checkpoint_digest=checkpoint.checkpoint_digest,
        full_checkpoint_state_digest=full_ckpt_digest,
        grid_identity=grid_id,
        asset_catalogue_digest=asset_digest,
        asset_provenance_kind=asset_prov_kind,
        generation_runtime_ms=runtime_ms,
        diagnostics={
            "full_checkpoint_state_digest": full_ckpt_digest,
            "max_targets_configured": cfg.max_targets,
            "max_candidates_configured": cfg.max_candidates,
            "beam_width": cfg.beam_width,
            "exact_enum_cap": cfg.exact_enum_cap,
            "max_engagement_cells_per_pair": cfg.max_engagement_cells_per_pair,
            "max_coalitions_per_target": cfg.max_coalitions_per_target,
            "max_variants_per_tactical_assignment": cfg.max_variants_per_tactical_assignment,
            "allow_multi_unit_same_target": dcfg.allow_multi_unit_same_target,
            "max_units_per_target": max_per_target,
            "traversability_cache_entries": len(trav_cache) + len(trav_direct_cache),
            "route_cache_entries": len(route_cache) + len(direct_route_cache),
            "direct_route_cache_entries": len(direct_route_cache),
            "unique_valid_plans_before_cap": len(valid_anchors) + len(valid_non_anchors),
            "mandatory_anchor_count": len(valid_anchors),
            "coalition_candidates_generated": len(coalition_gen_sigs),
            "coalition_candidates_retained": coalition_retained,
            "distinct_tactical_signatures": distinct_tac_sigs,
            "distinct_full_plan_signatures": distinct_full_sigs,
            "pruned_asset_threatened_targets": pruned_asset_threatened,
            "step": step,
            "elapsed_minutes": elapsed_start,
        },
        warnings=tuple(warnings),
        limitations=tuple(limitations),
    )

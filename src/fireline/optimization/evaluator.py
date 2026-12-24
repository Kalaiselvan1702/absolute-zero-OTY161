"""Isolated counterfactual rollout evaluation engine & full decision-boundary identity (Phase 7.2.3.1).

Evaluates complete candidate first-step `DispatchPlan`s fairly from the exact same
frozen `STAGE1_PRE_DISPATCH` checkpoint under an identical follow-on
`NearestFeasibleDispatchPolicy` continuation, preserving individual replications
and strict causal isolation.

Does NOT rank candidates, compute aggregate means, or select a winner (Phase 7.2.3.2).
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from fireline.agents.dispatch import DispatchConfig, NearestFeasibleDispatchPolicy
from fireline.contracts.dataset import FirelineDataset
from fireline.optimization._identity import (
    _feed_canonical,
    compute_dataset_identity,
    compute_full_checkpoint_state_digest,
)
from fireline.optimization.candidate_gen import _canonical_signature, _candidate_id_from_signature
from fireline.optimization.contracts import (
    OBJECTIVE_SCHEMA_VERSION,
    CandidateEvaluationRecord,
    CandidateEvaluationStatus,
    CandidateGenerationResult,
    CandidatePlanSpec,
    ContainmentStatus,
    DecisionContextIdentity,
    EvaluationBatchResult,
    EvaluationConfig,
    MandatoryBaselineEvaluationError,
    ReplicationEvaluationRecord,
    compute_asset_catalogue_digest,
    compute_grid_identity,
    resolve_asset_catalogue_provenance_label,
)
from fireline.optimization.objectives import (
    build_comparison_context,
    evaluate_exposed_asset_ids,
    extract_rollout_metrics,
)
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import CheckpointBoundary, SimulationCheckpoint
from fireline.simulation.engine import run_simulation_from_checkpoint
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.spread_physics import PhysicsInformedSpreadModel


def _compute_dispatch_config_digest(dcfg: DispatchConfig) -> str:
    h = hashlib.sha256()
    _feed_canonical(h, dcfg)
    return f"dcfg_{h.hexdigest()[:16]}"


def _inspect_spread_model_crn_support(model: Any) -> tuple[bool, str]:
    """Allow-list exact spread-model concrete types with verified CRN semantics (D2).

    Subclasses are intentionally rejected so custom overrides of `propose_spread()`
    cannot silently bypass verified cellwise step-indexed CRN guarantees.
    """
    if type(model) is PhysicsInformedSpreadModel:
        return False, "DETERMINISTIC_PHYSICS_NO_RNG"
    if type(model) is StochasticNeighborBaselineSpread:
        return True, "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
    raise TypeError(
        f"Unsupported SpreadModel {getattr(model, 'model_name', type(model).__name__)!r} "
        f"({type(model).__name__}) for Phase 7.2.3.1 counterfactual evaluation: "
        "exact concrete type is not allow-listed for deterministic or cellwise CRN pairing. "
        "Supported exact classes: PhysicsInformedSpreadModel, StochasticNeighborBaselineSpread."
    )


def build_decision_context_identity(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    config: EvaluationConfig | None = None,
    follow_on_dispatch_config: DispatchConfig | None = None,
    resolved_rollout_seeds: tuple[int | None, ...] | None = None,
    effective_step_indexed_crn: bool | None = None,
    objective_schema_version: str = OBJECTIVE_SCHEMA_VERSION,
) -> DecisionContextIdentity:
    """Construct the full collision-resistant decision-context identity."""
    cfg = config or EvaluationConfig()
    is_stochastic, _ = _inspect_spread_model_crn_support(checkpoint.spread_model_snapshot)
    use_crn = (
        bool(is_stochastic and cfg.require_step_indexed_crn)
        if effective_step_indexed_crn is None
        else bool(effective_step_indexed_crn)
    )
    if resolved_rollout_seeds is None:
        if is_stochastic:
            seeds: tuple[int | None, ...] = (
                tuple(cfg.rollout_seeds) if cfg.rollout_seeds is not None else (int(checkpoint.seed),)
            )
        else:
            seeds = (None,)
    else:
        seeds = tuple(resolved_rollout_seeds)

    if follow_on_dispatch_config is None:
        if cfg.follow_on_dispatch_config is not None:
            eff_dcfg = cfg.follow_on_dispatch_config
        elif checkpoint.controller_snapshot is not None:
            eff_dcfg = checkpoint.controller_snapshot.config.dispatch
        else:
            eff_dcfg = DispatchConfig()
    else:
        eff_dcfg = follow_on_dispatch_config

    return DecisionContextIdentity(
        legacy_checkpoint_digest=checkpoint.checkpoint_digest,
        full_checkpoint_state_digest=compute_full_checkpoint_state_digest(checkpoint),
        dataset_identity=compute_dataset_identity(dataset),
        grid_identity=compute_grid_identity(dataset.grid),
        asset_catalogue_digest=compute_asset_catalogue_digest(assets),
        asset_provenance_kind=resolve_asset_catalogue_provenance_label(assets),
        forbid_synthetic_assets=cfg.forbid_synthetic_assets,
        start_step=checkpoint.next_step_index,
        rollout_horizon_steps=cfg.rollout_horizon_steps,
        causal_mode=cfg.causal_mode,
        step_indexed_crn=use_crn,
        spread_model_name=str(checkpoint.spread_model_snapshot.model_name),
        follow_on_policy_name=NearestFeasibleDispatchPolicy.policy_name,
        follow_on_dispatch_digest=_compute_dispatch_config_digest(eff_dcfg),
        rollout_seeds=seeds,
        objective_schema_version=objective_schema_version,
    )


def evaluate_candidates(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    candidate_result: CandidateGenerationResult,
    *,
    assets: AssetDataset | None = None,
    config: EvaluationConfig | None = None,
    weather_timeline: Any | None = None,
) -> EvaluationBatchResult:
    """Evaluate complete candidate first-step plans fairly via isolated counterfactual rollouts.

    Every candidate starts from the exact same frozen `STAGE1_PRE_DISPATCH` checkpoint
    and runs under the identical `NearestFeasibleDispatchPolicy` follow-on continuation.
    Individual replication outcomes and metric records are preserved without collapsing
    stochastic runs or ranking candidates (ranking is Phase 7.2.3.2).
    """
    batch_t0 = time.perf_counter()
    cfg = config or EvaluationConfig()
    if not isinstance(cfg, EvaluationConfig):
        raise TypeError(f"config must be EvaluationConfig, got {type(cfg).__name__}.")
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    if not isinstance(candidate_result, CandidateGenerationResult):
        raise TypeError(
            "candidate_result must be CandidateGenerationResult, "
            f"got {type(candidate_result).__name__}."
        )
    if checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
        raise ValueError(
            "evaluate_candidates requires a STAGE1_PRE_DISPATCH checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.completed:
        raise ValueError("Cannot evaluate candidates from a completed checkpoint.")
    if checkpoint.controller_snapshot is None or checkpoint.prepared_pre_dispatch is None:
        raise ValueError(
            "STAGE1_PRE_DISPATCH checkpoint missing controller_snapshot or prepared_pre_dispatch."
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint grid shape {checkpoint.current_state.shape} != "
            f"dataset grid shape {dataset.grid.shape}."
        )

    grid_id = compute_grid_identity(dataset.grid)
    actual_full_digest = compute_full_checkpoint_state_digest(checkpoint)
    # D4: fail closed if full_checkpoint_state_digest is missing or mismatched.
    if (
        not isinstance(candidate_result.full_checkpoint_state_digest, str)
        or not candidate_result.full_checkpoint_state_digest.strip()
    ):
        raise ValueError(
            "candidate_result is missing required full_checkpoint_state_digest; "
            "cannot verify full decision-boundary identity (legacy-only fallback disabled)."
        )
    if candidate_result.full_checkpoint_state_digest != actual_full_digest:
        raise ValueError(
            "candidate_result.full_checkpoint_state_digest "
            f"({candidate_result.full_checkpoint_state_digest!r}) != checkpoint full state digest "
            f"({actual_full_digest!r})."
        )
    if candidate_result.checkpoint_digest != checkpoint.checkpoint_digest:
        raise ValueError(
            "candidate_result.checkpoint_digest "
            f"({candidate_result.checkpoint_digest!r}) != checkpoint.checkpoint_digest "
            f"({checkpoint.checkpoint_digest!r})."
        )
    if candidate_result.grid_identity != grid_id:
        raise ValueError(
            f"candidate_result.grid_identity ({candidate_result.grid_identity!r}) != "
            f"dataset grid identity ({grid_id!r})."
        )

    remaining_steps = int(checkpoint.original_horizon_steps - checkpoint.next_step_index)
    if remaining_steps <= 0:
        raise ValueError(
            "Checkpoint has 0 remaining steps before original_horizon_steps; "
            "zero-step evaluation is rejected."
        )
    if remaining_steps < cfg.rollout_horizon_steps:
        raise ValueError(
            f"Requested rollout_horizon_steps ({cfg.rollout_horizon_steps}) exceeds "
            f"checkpoint remaining steps ({remaining_steps}). Shortening the requested "
            "horizon silently is forbidden."
        )

    # Verify spread-model CRN compatibility explicitly.
    is_stochastic, crn_mode_label = _inspect_spread_model_crn_support(
        checkpoint.spread_model_snapshot
    )
    batch_warnings: list[str] = []
    batch_limitations: list[str] = [
        "Evaluates first-step dispatch strategy under an identical nearest-feasible closed-loop continuation (NOT globally optimal multi-step control).",
        "An empty first-step DispatchPlan() anchor means no new dispatch at step k only; follow-on steps use NearestFeasibleDispatchPolicy.",
        "Individual replication outcomes are retained uncollapsed; candidate ranking and winner selection are deferred to Phase 7.2.3.2.",
    ]

    if is_stochastic:
        if not cfg.require_step_indexed_crn:
            raise ValueError(
                "Paired counterfactual stochastic evaluation requires require_step_indexed_crn=True "
                "for StochasticNeighborBaselineSpread."
            )
        use_crn = True
        if cfg.rollout_seeds is not None:
            resolved_seeds: tuple[int | None, ...] = tuple(int(s) for s in cfg.rollout_seeds)
        else:
            resolved_seeds = (int(checkpoint.seed),)
        batch_limitations.append(
            "Step-indexed CRN aligns cellwise random fields per (rollout_seed, step_idx) for "
            "StochasticNeighborBaselineSpread; it does NOT guarantee zero variance or identical trajectories."
        )
    else:
        use_crn = False
        resolved_seeds = (None,)
        if cfg.rollout_seeds is not None and len(cfg.rollout_seeds) > 1:
            batch_warnings.append(
                "MULTIPLE_SEEDS_IGNORED_FOR_DETERMINISTIC_PHYSICS: "
                "PhysicsInformedSpreadModel uses zero RNG; executed 1 deterministic rollout per candidate."
            )
        elif cfg.rollout_seeds is not None:
            batch_warnings.append(
                "ROLLOUT_SEED_UNUSED_FOR_DETERMINISTIC_PHYSICS: "
                "PhysicsInformedSpreadModel uses zero RNG; executed with rollout_seed=None."
            )

    # Validate assets once upfront and precompute pre-checkpoint exposure if usable.
    assets_for_rollout: AssetDataset | None = assets
    pre_exposed_ids: frozenset[str] | None = None
    asset_prov_kind = resolve_asset_catalogue_provenance_label(assets)
    if assets is not None:
        is_synth = assets.provenance.is_synthetic or any(
            r.provenance.is_synthetic for r in assets.records
        )
        if cfg.forbid_synthetic_assets and is_synth:
            if cfg.raise_on_rejected_assets:
                rasterize_assets_to_grid(assets, dataset.grid, forbid_synthetic=True)
            assets_for_rollout = None
            batch_warnings.append(
                "ASSET_EXPOSURE_REJECTED_SYNTHETIC_FORBIDDEN: synthetic AssetDataset rejected "
                "while forbid_synthetic_assets=True; asset tier disabled across batch."
            )
        else:
            if asset_prov_kind == "SYNTHETIC":
                batch_warnings.append(
                    "SYNTHETIC_ASSETS_USED_IN_EVALUATION: asset exposure is SYNTHETIC and does "
                    "not represent verified real-world protection."
                )
            elif asset_prov_kind == "UNKNOWN":
                batch_warnings.append(
                    "UNKNOWN_ASSET_PROVENANCE_IN_EVALUATION: asset dataset carries UNKNOWN provenance."
                )
            pre_exposed_ids = evaluate_exposed_asset_ids(
                assets,
                checkpoint.ever_ignited_mask,
                dataset.grid,
                forbid_synthetic_assets=cfg.forbid_synthetic_assets,
            )

    # Symmetric tri-state asset catalogue consistency with candidate_result (Rev 2 §6).
    cur_asset_digest = compute_asset_catalogue_digest(assets)
    gen_asset_digest = candidate_result.asset_catalogue_digest
    gen_asset_prov_kind = candidate_result.asset_provenance_kind
    asset_matches_generation: bool = (
        cur_asset_digest == gen_asset_digest
        and asset_prov_kind == gen_asset_prov_kind
    )
    if not asset_matches_generation:
        mismatch_msg = (
            "ASSET_CATALOGUE_DIFFERS_FROM_CANDIDATE_GENERATION: candidates were generated "
            f"under asset digest {gen_asset_digest!r} (provenance {gen_asset_prov_kind!r}) "
            f"but evaluated under {cur_asset_digest!r} (provenance {asset_prov_kind!r})."
        )
        if cfg.require_matching_generation_assets:
            raise ValueError(mismatch_msg)
        batch_warnings.append(mismatch_msg)

    # Shared follow-on policy across EVERY candidate (never customized per candidate).
    follow_on_dcfg = (
        cfg.follow_on_dispatch_config
        if cfg.follow_on_dispatch_config is not None
        else checkpoint.controller_snapshot.config.dispatch
    )
    follow_on_policy = NearestFeasibleDispatchPolicy(follow_on_dcfg)

    decision_ctx = build_decision_context_identity(
        checkpoint,
        dataset,
        assets=assets,
        config=cfg,
        follow_on_dispatch_config=follow_on_dcfg,
        resolved_rollout_seeds=resolved_seeds,
        effective_step_indexed_crn=use_crn,
    )
    base_comp_ctx = build_comparison_context(
        checkpoint,
        dataset.grid,
        assets=assets,
        evaluation_horizon_steps=cfg.rollout_horizon_steps,
        causal_mode=cfg.causal_mode,
        forbid_synthetic_assets=cfg.forbid_synthetic_assets,
    )

    # Verify mandatory anchors exist and map candidate_id -> anchor roles (deduplicated).
    cand_by_id: dict[str, CandidatePlanSpec] = {c.candidate_id: c for c in candidate_result.candidates}
    roles_by_cid: dict[str, list[str]] = {}
    anchor_id_map: dict[str, str] = {}
    for required_role in ("no_new_dispatch", "nearest_feasible"):
        if required_role not in candidate_result.mandatory_anchor_ids:
            raise ValueError(
                f"candidate_result missing required mandatory anchor role {required_role!r}."
            )
        aid = candidate_result.mandatory_anchor_ids[required_role]
        if aid not in cand_by_id:
            raise ValueError(
                f"Mandatory anchor {required_role!r} ({aid!r}) absent from candidate_result.candidates."
            )
        anchor_id_map[required_role] = aid
        roles_by_cid.setdefault(aid, []).append(required_role)

    # Deterministic ordering: mandatory anchors first (no_new_dispatch, nearest_feasible), then rest.
    ordered_cands: list[CandidatePlanSpec] = []
    seen_order: set[str] = set()
    for role in ("no_new_dispatch", "nearest_feasible"):
        aid = anchor_id_map[role]
        if aid not in seen_order:
            ordered_cands.append(cand_by_id[aid])
            seen_order.add(aid)
    for c in candidate_result.candidates:
        if c.candidate_id not in seen_order:
            ordered_cands.append(c)
            seen_order.add(c.candidate_id)

    req_effort_map = checkpoint.prepared_pre_dispatch.req_effort_dict()
    records: list[CandidateEvaluationRecord] = []
    anchor_status: dict[str, CandidateEvaluationStatus] = {}
    rollout_calls_executed = 0
    attempted_rollout_calls_executed = 0
    failed_rollout_calls_count = 0
    discarded_extraction_failed_replications = 0
    discarded_partial_replications = 0
    discarded_partial_runtime_ms = 0.0
    failed_replication_runtime_ms = 0.0
    budget_truncated = False
    rep_runtimes_ms: list[float] = []  # committed timings from completed candidates only (D6)
    cand_runtimes_ms: list[float] = []  # completed candidate durations only (D6)
    eval_rep_runtimes_ms: list[float] = []
    inc_rep_runtimes_ms: list[float] = []
    eval_cand_runtimes_ms: list[float] = []
    inc_cand_runtimes_ms: list[float] = []

    def _assemble_batch(*, truncated_flag: bool, extra_warnings: list[str] | None = None) -> EvaluationBatchResult:
        eval_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.EVALUATED)
        inc_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.INCOMPLETE)
        skip_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.NOT_EVALUATED_BUDGET)
        fail_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.EVALUATION_ERROR)
        rej_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.REJECTED_INFEASIBLE)
        anchors_ok = all(
            anchor_status.get(role) == CandidateEvaluationStatus.EVALUATED
            for role in ("no_new_dispatch", "nearest_feasible")
        )
        all_accounted = len(records) == len(ordered_cands)
        batch_complete = (
            (not truncated_flag)
            and anchors_ok
            and all_accounted
            and skip_cnt == 0
            and fail_cnt == 0
            and rej_cnt == 0
            and inc_cnt == 0
        )
        warns = list(batch_warnings)
        if extra_warnings:
            warns.extend(extra_warnings)
        if truncated_flag:
            warns.append(
                f"EVALUATION_BATCH_BUDGET_TRUNCATED: skipped {skip_cnt} candidate(s); "
                "do NOT claim full candidate-set coverage."
            )
        if not anchors_ok:
            warns.append(
                "MANDATORY_BASELINE_NOT_FULLY_EVALUATED: comparison batch is incomplete; "
                "do NOT claim improvement over a missing or failed baseline."
            )

        total_ms = (time.perf_counter() - batch_t0) * 1000.0
        sorted_reps = sorted(rep_runtimes_ms)
        avg_rep_ms = (math.fsum(rep_runtimes_ms) / len(rep_runtimes_ms)) if rep_runtimes_ms else 0.0
        med_rep_ms = (
            sorted_reps[len(sorted_reps) // 2]
            if len(sorted_reps) % 2 == 1
            else (
                0.5 * (sorted_reps[len(sorted_reps) // 2 - 1] + sorted_reps[len(sorted_reps) // 2])
                if sorted_reps
                else 0.0
            )
        )
        max_rep_ms = max(rep_runtimes_ms) if rep_runtimes_ms else 0.0

        return EvaluationBatchResult(
            decision_context=decision_ctx,
            records=tuple(records),
            mandatory_anchor_status=anchor_status,
            mandatory_anchor_candidate_ids=anchor_id_map,
            follow_on_policy_name=follow_on_policy.policy_name,
            spread_model_name=str(checkpoint.spread_model_snapshot.model_name),
            spread_model_crn_mode=crn_mode_label,
            requested_horizon_steps=cfg.rollout_horizon_steps,
            total_candidates_input=len(ordered_cands),
            evaluated_candidates_count=eval_cnt,
            incomplete_candidates_count=inc_cnt,
            skipped_budget_candidates_count=skip_cnt,
            failed_candidates_count=fail_cnt,
            rejected_candidates_count=rej_cnt,
            total_rollout_calls_executed=rollout_calls_executed,
            max_total_rollout_calls=cfg.max_total_rollout_calls,
            total_wall_time_ms=total_ms,
            max_wall_time_seconds=cfg.max_wall_time_seconds,
            budget_truncated=truncated_flag,
            batch_complete=batch_complete,
            generation_asset_catalogue_digest=gen_asset_digest,
            generation_asset_provenance_kind=gen_asset_prov_kind,
            asset_catalogue_matches_generation=asset_matches_generation,
            warnings=tuple(warns),
            limitations=tuple(batch_limitations),
            diagnostics={
                "replication_count_per_candidate": len(resolved_seeds),
                "committed_replication_timings_count": len(rep_runtimes_ms),
                "evaluated_replication_timings_count": len(eval_rep_runtimes_ms),
                "incomplete_replication_timings_count": len(inc_rep_runtimes_ms),
                "discarded_partial_replications_count": discarded_partial_replications,
                "discarded_extraction_failed_replications_count": discarded_extraction_failed_replications,
                "discarded_partial_runtime_ms": round(discarded_partial_runtime_ms, 4),
                "failed_rollout_calls_count": failed_rollout_calls_count,
                "failed_replication_runtime_ms": round(failed_replication_runtime_ms, 4),
                "attempted_rollout_calls_executed": attempted_rollout_calls_executed,
                "avg_replication_runtime_ms": round(avg_rep_ms, 4),
                "median_replication_runtime_ms": round(med_rep_ms, 4),
                "max_replication_runtime_ms": round(max_rep_ms, 4),
                "avg_candidate_runtime_ms": round(
                    (math.fsum(cand_runtimes_ms) / len(cand_runtimes_ms)) if cand_runtimes_ms else 0.0,
                    4,
                ),
                "avg_evaluated_candidate_runtime_ms": round(
                    (math.fsum(eval_cand_runtimes_ms) / len(eval_cand_runtimes_ms))
                    if eval_cand_runtimes_ms
                    else 0.0,
                    4,
                ),
                "avg_incomplete_candidate_runtime_ms": round(
                    (math.fsum(inc_cand_runtimes_ms) / len(inc_cand_runtimes_ms))
                    if inc_cand_runtimes_ms
                    else 0.0,
                    4,
                ),
                "evaluated_total_runtime_ms": round(math.fsum(eval_cand_runtimes_ms), 4),
                "incomplete_total_runtime_ms": round(math.fsum(inc_cand_runtimes_ms), 4),
                "runtime_aggregate_semantics": (
                    "avg/median/max_replication_runtime_ms and avg_candidate_runtime_ms cover "
                    "candidates that completed their full replication set (also broken out into "
                    "EVALUATED vs INCOMPLETE aggregates); discarded partial replications, "
                    "post-rollout extraction failures, and failed rollout attempts are reported separately."
                ),
                "legacy_checkpoint_digest": checkpoint.checkpoint_digest,
                "full_checkpoint_state_digest": decision_ctx.full_checkpoint_state_digest,
                "dataset_identity": decision_ctx.dataset_identity,
                "decision_context_id": decision_ctx.decision_context_id,
                "comparison_context_id": base_comp_ctx.context_id,
                "duplicate_anchors_deduplicated": (
                    anchor_id_map["no_new_dispatch"] == anchor_id_map["nearest_feasible"]
                ),
                "early_stop_enabled": bool(checkpoint.config.early_stop),
                "asset_provenance_kind": asset_prov_kind,
                "generation_asset_catalogue_digest": gen_asset_digest,
                "generation_asset_provenance_kind": gen_asset_prov_kind,
                "asset_catalogue_matches_generation": asset_matches_generation,
            },
        )

    for cand in ordered_cands:
        roles = tuple(sorted(roles_by_cid.get(cand.candidate_id, ())))
        is_anchor = bool(roles)
        cand_t0 = time.perf_counter()
        elapsed_batch_s = cand_t0 - batch_t0
        needed_calls = len(resolved_seeds)

        # Check engineering budgets strictly BETWEEN complete candidate evaluations.
        if (
            rollout_calls_executed + needed_calls > cfg.max_total_rollout_calls
            or elapsed_batch_s >= cfg.max_wall_time_seconds
        ):
            budget_truncated = True
            reason = (
                f"ROLLOUT_CALL_BUDGET_EXCEEDED ({rollout_calls_executed}+{needed_calls} > {cfg.max_total_rollout_calls})"
                if rollout_calls_executed + needed_calls > cfg.max_total_rollout_calls
                else f"WALL_CLOCK_BUDGET_EXCEEDED ({elapsed_batch_s:.3f}s >= {cfg.max_wall_time_seconds:.3f}s)"
            )
            rec_skip = CandidateEvaluationRecord(
                candidate_id=cand.candidate_id,
                canonical_signature=cand.canonical_signature,
                tactical_signature=cand.tactical_signature,
                category=cand.category,
                secondary_categories=cand.secondary_categories,
                is_mandatory_anchor=is_anchor,
                mandatory_anchor_roles=roles,
                status=CandidateEvaluationStatus.NOT_EVALUATED_BUDGET,
                requested_horizon_steps=cfg.rollout_horizon_steps,
                executed_steps_per_replication=(),
                rollout_replication_seeds=resolved_seeds,
                replications=(),
                elapsed_wall_time_ms=0.0,
                error_type="BudgetExceeded",
                error_message=reason,
                warnings=(reason,),
            )
            records.append(rec_skip)
            for r in roles:
                anchor_status[r] = CandidateEvaluationStatus.NOT_EVALUATED_BUDGET
            if is_anchor and cfg.stop_on_mandatory_baseline_failure:
                partial = _assemble_batch(truncated_flag=True)
                raise MandatoryBaselineEvaluationError(
                    f"Mandatory baseline anchor(s) {roles} ({cand.candidate_id}) skipped due to budget: {reason}",
                    anchor_role=roles[0],
                    candidate_id=cand.candidate_id,
                    partial_batch=partial,
                )
            continue

        # 1. Verify canonical signature & candidate ID integrity.
        try:
            actual_sig = _canonical_signature(cand.dispatch_plan)
            if actual_sig != cand.canonical_signature:
                raise ValueError(
                    f"Candidate {cand.candidate_id!r} canonical_signature does not match dispatch_plan."
                )
            expected_cid = _candidate_id_from_signature(actual_sig)
            if expected_cid != cand.candidate_id:
                raise ValueError(
                    f"Candidate ID mismatch: declared={cand.candidate_id!r}, derived={expected_cid!r}."
                )
            # 2. Authoritative dispatch validation on isolated controller clone.
            validator_ctrl = checkpoint.controller_snapshot.clone(
                retain_history=False, freeze_buffers=False
            )
            validator_ctrl._validate_forced_dispatch_plan(
                cand.dispatch_plan,
                checkpoint.current_state,
                required_effort_fn=req_effort_map,
            )
        except Exception as exc:
            rec_rej = CandidateEvaluationRecord(
                candidate_id=cand.candidate_id,
                canonical_signature=cand.canonical_signature,
                tactical_signature=cand.tactical_signature,
                category=cand.category,
                secondary_categories=cand.secondary_categories,
                is_mandatory_anchor=is_anchor,
                mandatory_anchor_roles=roles,
                status=CandidateEvaluationStatus.REJECTED_INFEASIBLE,
                requested_horizon_steps=cfg.rollout_horizon_steps,
                executed_steps_per_replication=(),
                rollout_replication_seeds=resolved_seeds,
                replications=(),
                elapsed_wall_time_ms=(time.perf_counter() - cand_t0) * 1000.0,
                error_type=type(exc).__name__,
                error_message=str(exc),
                warnings=(f"CANDIDATE_REJECTED_INFEASIBLE: {exc}",),
            )
            records.append(rec_rej)
            for r in roles:
                anchor_status[r] = CandidateEvaluationStatus.REJECTED_INFEASIBLE
            if is_anchor and cfg.stop_on_mandatory_baseline_failure:
                partial = _assemble_batch(truncated_flag=budget_truncated)
                raise MandatoryBaselineEvaluationError(
                    f"Mandatory baseline anchor(s) {roles} ({cand.candidate_id}) failed validation: {exc}",
                    anchor_role=roles[0],
                    candidate_id=cand.candidate_id,
                    partial_batch=partial,
                ) from exc
            continue

        # 3. Execute all isolated rollout replications from the exact same frozen checkpoint.
        rep_records: list[ReplicationEvaluationRecord] = []
        cand_rep_runtimes_ms: list[float] = []
        cand_warnings: list[str] = []
        cand_limitations: list[str] = []
        failed_exc: Exception | None = None
        any_non_rankable = False

        for rep_idx, rep_seed in enumerate(resolved_seeds):
            rep_t0 = time.perf_counter()
            rollout_returned = False
            try:
                attempted_rollout_calls_executed += 1
                outcome = run_simulation_from_checkpoint(
                    checkpoint,
                    dataset,
                    rollout_steps=cfg.rollout_horizon_steps,
                    causal_only=True,
                    retain_history=cfg.retain_history,
                    collect_snapshots=cfg.collect_snapshots,
                    collect_events=cfg.collect_events,
                    override_dispatch_policy=follow_on_policy,
                    forced_first_step_plan=cand.dispatch_plan,
                    assets=assets_for_rollout,
                    step_indexed_crn=use_crn,
                    rollout_seed=(rep_seed if is_stochastic else None),
                    weather_timeline=weather_timeline,
                )
                rollout_returned = True
                rollout_calls_executed += 1
                metrics = extract_rollout_metrics(
                    outcome,
                    checkpoint,
                    dataset.grid,
                    assets=assets,
                    pre_checkpoint_exposed_assets=pre_exposed_ids,
                    evaluation_horizon_steps=cfg.rollout_horizon_steps,
                    forbid_synthetic_assets=cfg.forbid_synthetic_assets,
                    raise_on_rejected_assets=cfg.raise_on_rejected_assets,
                    require_cost_tier=True,
                    comparison_context=base_comp_ctx,
                )
                rep_warns = list(metrics.warnings)
                rep_non_rankable = metrics.containment_status in (
                    ContainmentStatus.NO_ROLLOUT_EXECUTED,
                    ContainmentStatus.NOT_DETERMINABLE,
                )
                if rep_non_rankable:
                    rep_warns.append(
                        f"NON_RANKABLE_CONTAINMENT_STATUS:{metrics.containment_status.value}"
                    )
                rep_ms = (time.perf_counter() - rep_t0) * 1000.0
                rep_record = ReplicationEvaluationRecord(
                    replication_index=rep_idx,
                    rollout_seed=rep_seed,
                    effective_crn_seed=(rep_seed if is_stochastic else None),
                    outcome=outcome,
                    metrics=metrics,
                    comparison_context=metrics.comparison_context,
                    wall_time_ms=rep_ms,
                    warnings=tuple(rep_warns),
                    limitations=metrics.limitations,
                )
                rep_records.append(rep_record)
                if rep_non_rankable:
                    any_non_rankable = True
                cand_warnings.extend(rep_warns)
                cand_limitations.extend(metrics.limitations)
                cand_rep_runtimes_ms.append(rep_ms)
            except Exception as exc:
                fail_ms = (time.perf_counter() - rep_t0) * 1000.0
                failed_replication_runtime_ms += fail_ms
                if rollout_returned:
                    discarded_extraction_failed_replications += 1
                else:
                    failed_rollout_calls_count += 1
                failed_exc = exc
                break

        cand_ms = (time.perf_counter() - cand_t0) * 1000.0

        if failed_exc is not None:
            # D6: do NOT commit partial replication timings into successful aggregates.
            discarded_partial_replications += len(cand_rep_runtimes_ms)
            discarded_partial_runtime_ms += math.fsum(cand_rep_runtimes_ms)
            rec_err = CandidateEvaluationRecord(
                candidate_id=cand.candidate_id,
                canonical_signature=cand.canonical_signature,
                tactical_signature=cand.tactical_signature,
                category=cand.category,
                secondary_categories=cand.secondary_categories,
                is_mandatory_anchor=is_anchor,
                mandatory_anchor_roles=roles,
                status=CandidateEvaluationStatus.EVALUATION_ERROR,
                requested_horizon_steps=cfg.rollout_horizon_steps,
                executed_steps_per_replication=(),
                rollout_replication_seeds=resolved_seeds,
                replications=(),
                elapsed_wall_time_ms=cand_ms,
                error_type=type(failed_exc).__name__,
                error_message=str(failed_exc),
                warnings=(f"CANDIDATE_EVALUATION_ERROR: {failed_exc}",),
            )
            records.append(rec_err)
            for r in roles:
                anchor_status[r] = CandidateEvaluationStatus.EVALUATION_ERROR
            if is_anchor and cfg.stop_on_mandatory_baseline_failure:
                partial = _assemble_batch(truncated_flag=budget_truncated)
                raise MandatoryBaselineEvaluationError(
                    f"Mandatory baseline anchor(s) {roles} ({cand.candidate_id}) failed evaluation: {failed_exc}",
                    anchor_role=roles[0],
                    candidate_id=cand.candidate_id,
                    partial_batch=partial,
                ) from failed_exc
            continue

        status_c = (
            CandidateEvaluationStatus.INCOMPLETE
            if any_non_rankable
            else CandidateEvaluationStatus.EVALUATED
        )
        rec_ok = CandidateEvaluationRecord(
            candidate_id=cand.candidate_id,
            canonical_signature=cand.canonical_signature,
            tactical_signature=cand.tactical_signature,
            category=cand.category,
            secondary_categories=cand.secondary_categories,
            is_mandatory_anchor=is_anchor,
            mandatory_anchor_roles=roles,
            status=status_c,
            requested_horizon_steps=cfg.rollout_horizon_steps,
            executed_steps_per_replication=tuple(r.outcome.steps_executed for r in rep_records),
            rollout_replication_seeds=resolved_seeds,
            replications=tuple(rep_records),
            elapsed_wall_time_ms=cand_ms,
            warnings=tuple(dict.fromkeys(cand_warnings)),
            limitations=tuple(dict.fromkeys(cand_limitations)),
        )
        records.append(rec_ok)
        for r in roles:
            anchor_status[r] = status_c
        # D6 / LOW-1: commit replication and candidate timings separated by EVALUATED vs INCOMPLETE
        # only after CandidateEvaluationRecord has been constructed and appended.
        rep_runtimes_ms.extend(cand_rep_runtimes_ms)
        cand_runtimes_ms.append(cand_ms)
        if status_c == CandidateEvaluationStatus.EVALUATED:
            eval_rep_runtimes_ms.extend(cand_rep_runtimes_ms)
            eval_cand_runtimes_ms.append(cand_ms)
        else:
            inc_rep_runtimes_ms.extend(cand_rep_runtimes_ms)
            inc_cand_runtimes_ms.append(cand_ms)

    return _assemble_batch(truncated_flag=budget_truncated)

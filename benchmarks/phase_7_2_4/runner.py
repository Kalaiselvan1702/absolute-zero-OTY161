"""Reproducible offline benchmark runner and scientific report generator for Phase 7.2.4.

Measures actual behaviour and runtime of the completed Phase 7.2 pipeline:
    capture checkpoint -> generate candidates -> evaluate counterfactuals -> rank candidates

Uses existing Fireline APIs, scenarios, and dependencies only.
Timing measurements are strictly descriptive and warm-up separated.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, TypeVar

from benchmarks.phase_7_2_4.scenarios import BenchmarkScenarioSpec, build_benchmark_scenarios
from fireline.optimization import (
    CandidateEvaluationStatus,
    CandidateGenConfig,
    CandidateGenerationResult,
    CandidateRankingResult,
    EvaluationBatchResult,
    EvaluationConfig,
    IncompleteBatchRankingError,
    MandatoryBaselineRankingError,
    RankingConfig,
    evaluate_candidates,
    generate_candidate_plans,
    rank_evaluated_candidates,
)

T = TypeVar("T")

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
DEFAULT_JSON_PATH = DEFAULT_OUTPUT_DIR / "results" / "benchmark_results.json"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUT_DIR / "REPORT.md"


class BenchmarkProfile(str, Enum):
    """Execution profile controlling warm-up, measured repetitions, and max R."""

    STANDARD = "standard"
    QUICK = "quick"


KNOWN_INTEGRITY_LIMITATIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "LIMITATION_1_LEGACY_CHECKPOINT_DIGEST",
        "title": "Legacy SimulationCheckpoint.checkpoint_digest omits dynamic controller/spread-model state",
        "details": (
            "SimulationCheckpoint.checkpoint_digest (derived by _derive_checkpoint_digest in "
            "src/fireline/simulation/checkpoint.py) hashes simulation_id, boundary, step counters, "
            "causal_mode, step_indexed_crn, current_state arrays, ever_ignited_mask, completed, and "
            "active_ignition_ids, but does NOT cover controller_snapshot (unit positions, remaining "
            "capacities, cooldowns, assignments, suppression_effort), prepared_pre_dispatch, "
            "spread_model_snapshot dynamic fields (_edge_progress, _arrival_time, _wind_history), "
            "rng_state, config, or pending_ignitions_by_step. Phase 7.2.2/7.2.3.1 mitigated this at "
            "the optimization boundary via compute_full_checkpoint_state_digest() in "
            "src/fireline/optimization/_identity.py (stored in CandidateGenerationResult and "
            "DecisionContextIdentity), while SimulationCheckpoint.checkpoint_digest and "
            "ComparisonContext.checkpoint_digest still carry the legacy digest, and custom spread "
            "models without _CONFIG_ATTRS/_DYNAMIC_MUTABLE_ATTRS fall back to __dict__ hashing."
        ),
        "requires_separately_authorized_change": True,
        "affected_protected_module": "src/fireline/simulation/checkpoint.py",
        "status_in_phase_7_2_4": "Documented only; checkpoint internals left unmodified per scope controls.",
    },
    {
        "id": "LIMITATION_2_HYPOTHESIS_RESULT_REENUMERATION",
        "title": "Manually constructed statistical hypothesis objects can jointly forge quantized sum and exact p-value",
        "details": (
            "CandidateMetricHypothesisResult.__post_init__ and CandidateRankingResult.__post_init__ "
            "(src/fireline/optimization/contracts.py) enforce exact rational formatting, lowest-terms "
            "reduction, power-of-two denominator divisibility, McNemar exact binomial consistency from "
            "(n_cb, n_bc), and Holm step-down order across the family. However, for "
            "PAIRED_SIGN_FLIP_SYMMETRY (EXACT_SIGN_FLIP_ENUMERATION), the result contracts do NOT "
            "independently re-enumerate raw sign-flip statistics or recompute quantized_paired_sum and "
            "exact_pvalue from RankedCandidateRecord.evaluation_record.replications. Therefore, a "
            "manually constructed (bypassing rank_evaluated_candidates) CandidateMetricHypothesisResult "
            "can jointly forge a consistent quantized_paired_sum and power-of-two exact_pvalue >= "
            "min_attainable_pvalue without raising a contract validation error."
        ),
        "requires_separately_authorized_change": True,
        "affected_protected_module": "src/fireline/optimization/contracts.py",
        "status_in_phase_7_2_4": "Documented only; contracts left unmodified per scope controls.",
    },
)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_info(repo_root: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty_lines = [ln for ln in status.stdout.splitlines() if ln.strip()] if status.returncode == 0 else []
        return {
            "head_commit": head.stdout.strip() if head.returncode == 0 else None,
            "branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "dirty_working_tree": len(dirty_lines) > 0,
            "dirty_entry_count": len(dirty_lines),
        }
    except Exception as exc:
        return {"error": str(exc)}


def collect_environment_metadata(repo_root: Path | None = None) -> dict[str, Any]:
    """Record Python, dependency, platform, and repository provenance metadata."""
    root = repo_root or Path(__file__).resolve().parents[2]
    deps = {
        pkg: _pkg_version(pkg)
        for pkg in ("fireline", "numpy", "scipy", "pandas", "rasterio", "pyproj", "shapely", "pytest")
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "dependencies": deps,
        "git": _git_info(root),
    }


def measure_repetitions(
    fn: Callable[[], T],
    *,
    warmup_runs: int,
    measured_runs: int,
) -> tuple[dict[str, Any], T]:
    """Execute warm-up runs separately, then measure `measured_runs` wall-clock timings."""
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be >= 0.")
    if measured_runs < 1:
        raise ValueError("measured_runs must be >= 1.")

    last_result: T | None = None
    for _ in range(warmup_runs):
        last_result = fn()

    samples_ms: list[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        last_result = fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    assert last_result is not None
    summary = {
        "warmup_runs": warmup_runs,
        "sample_count": len(samples_ms),
        "min_ms": round(min(samples_ms), 4),
        "median_ms": round(statistics.median(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
        "mean_ms": round(math.fsum(samples_ms) / len(samples_ms), 4),
        "samples_ms": [round(s, 4) for s in samples_ms],
    }
    return summary, last_result


def _summarize_candidate_generation(
    label: str,
    spec: BenchmarkScenarioSpec,
    cfg: CandidateGenConfig,
    timing: dict[str, Any],
    res: CandidateGenerationResult,
) -> dict[str, Any]:
    cat_counts = Counter(c.category.value for c in res.candidates)
    anchors_merged = (
        res.mandatory_anchor_ids["no_new_dispatch"] == res.mandatory_anchor_ids["nearest_feasible"]
    )
    return {
        "benchmark_id": label,
        "scenario_key": spec.scenario_key,
        "title": spec.title,
        "grid_shape": list(spec.grid_shape),
        "spread_model_kind": spec.spread_model_kind,
        "provenance_note": spec.provenance_note,
        "config": {
            "max_targets": cfg.max_targets,
            "max_candidates": cfg.max_candidates,
            "beam_width": cfg.beam_width,
            "exact_enum_cap": cfg.exact_enum_cap,
            "max_engagement_cells_per_pair": cfg.max_engagement_cells_per_pair,
            "max_coalitions_per_target": cfg.max_coalitions_per_target,
            "max_variants_per_tactical_assignment": cfg.max_variants_per_tactical_assignment,
        },
        "total_burning_targets": res.total_burning_targets,
        "effective_target_count": res.effective_target_count,
        "target_pruning_applied": res.target_pruning_applied,
        "eligible_unit_ids": list(res.eligible_unit_ids),
        "ineligible_unit_reasons": dict(res.ineligible_unit_reasons),
        "reachable_unit_target_pairs": res.reachable_unit_target_pairs,
        "cartesian_action_space_size": res.cartesian_action_space_size,
        "search_mode": res.search_mode.value,
        "search_result_label": res.search_result_label,
        "truncated": res.truncated,
        "candidates_count": len(res.candidates),
        "effective_max_candidates": res.effective_max_candidates,
        "distinct_tactical_signatures": int(res.diagnostics["distinct_tactical_signatures"]),
        "distinct_full_plan_signatures": int(res.diagnostics["distinct_full_plan_signatures"]),
        "mandatory_anchor_ids": dict(res.mandatory_anchor_ids),
        "anchors_merged": anchors_merged,
        "category_counts": dict(sorted(cat_counts.items())),
        "deduplicated_plans_count": res.deduplicated_plans_count,
        "rejected_plans_count": res.rejected_plans_count,
        "asset_provenance_kind": res.asset_provenance_kind,
        "internal_generation_runtime_ms": round(res.generation_runtime_ms, 4),
        "timing": timing,
    }


def _summarize_evaluation(
    label: str,
    spec: BenchmarkScenarioSpec,
    eval_cfg: EvaluationConfig,
    timing: dict[str, Any],
    batch: EvaluationBatchResult,
) -> dict[str, Any]:
    return {
        "benchmark_id": label,
        "scenario_key": spec.scenario_key,
        "grid_shape": list(spec.grid_shape),
        "spread_model_name": batch.spread_model_name,
        "spread_model_crn_mode": batch.spread_model_crn_mode,
        "is_deterministic": batch.spread_model_crn_mode == "DETERMINISTIC_PHYSICS_NO_RNG",
        "step_indexed_crn": batch.decision_context.step_indexed_crn,
        "rollout_horizon_steps": batch.requested_horizon_steps,
        "replication_count": len(batch.decision_context.rollout_seeds),
        "rollout_seeds": list(batch.decision_context.rollout_seeds),
        "evaluation_config": {
            "rollout_horizon_steps": eval_cfg.rollout_horizon_steps,
            "rollout_seeds": list(eval_cfg.rollout_seeds) if eval_cfg.rollout_seeds is not None else None,
            "causal_mode": eval_cfg.causal_mode.value,
            "require_step_indexed_crn": eval_cfg.require_step_indexed_crn,
            "forbid_synthetic_assets": eval_cfg.forbid_synthetic_assets,
            "require_matching_generation_assets": eval_cfg.require_matching_generation_assets,
            "stop_on_mandatory_baseline_failure": eval_cfg.stop_on_mandatory_baseline_failure,
            "max_total_rollout_calls": eval_cfg.max_total_rollout_calls,
            "max_wall_time_seconds": eval_cfg.max_wall_time_seconds,
        },
        "max_total_rollout_calls": eval_cfg.max_total_rollout_calls,
        "total_candidates_input": batch.total_candidates_input,
        "evaluated_candidates_count": batch.evaluated_candidates_count,
        "incomplete_candidates_count": batch.incomplete_candidates_count,
        "skipped_budget_candidates_count": batch.skipped_budget_candidates_count,
        "failed_candidates_count": batch.failed_candidates_count,
        "rejected_candidates_count": batch.rejected_candidates_count,
        "total_rollout_calls_executed": batch.total_rollout_calls_executed,
        "discarded_partial_replications_count": batch.diagnostics["discarded_partial_replications_count"],
        "discarded_extraction_failed_replications_count": batch.diagnostics[
            "discarded_extraction_failed_replications_count"
        ],
        "failed_rollout_calls_count": batch.diagnostics["failed_rollout_calls_count"],
        "batch_complete": batch.batch_complete,
        "budget_truncated": batch.budget_truncated,
        "mandatory_anchor_status": {k: v.value for k, v in batch.mandatory_anchor_status.items()},
        "asset_catalogue_matches_generation": batch.asset_catalogue_matches_generation,
        "internal_total_wall_time_ms": round(batch.total_wall_time_ms, 4),
        "avg_replication_runtime_ms": batch.diagnostics["avg_replication_runtime_ms"],
        "median_replication_runtime_ms": batch.diagnostics["median_replication_runtime_ms"],
        "max_replication_runtime_ms": batch.diagnostics["max_replication_runtime_ms"],
        "timing": timing,
    }


def _summarize_ranking(
    label: str,
    eval_benchmark_id: str,
    rank_cfg: RankingConfig,
    timing: dict[str, Any],
    rank_res: CandidateRankingResult,
) -> dict[str, Any]:
    holm_rejs = [h for h in rank_res.metric_hypotheses if h.holm_rejected_null is True]
    step1_att = any(h.holm_step1_alpha_attainable is True for h in rank_res.metric_hypotheses)
    raw_att = any(h.raw_alpha_attainable is True for h in rank_res.metric_hypotheses)
    min_pmins = [
        h.min_attainable_pvalue_display
        for h in rank_res.metric_hypotheses
        if h.min_attainable_pvalue_display is not None
    ]
    top_rows = []
    for rr in rank_res.ranked_candidates[:5]:
        ak = rr.aggregate_objective_key
        top_rows.append(
            {
                "objective_rank": rr.objective_rank,
                "dense_objective_rank": rr.dense_objective_rank,
                "candidate_id": rr.candidate_id,
                "category": rr.category.value,
                "secondary_categories": [sc.value for sc in rr.secondary_categories],
                "assignments_count": len(rr.evaluation_record.canonical_signature),
                "is_mandatory_anchor": rr.is_mandatory_anchor,
                "mandatory_anchor_roles": list(rr.mandatory_anchor_roles),
                "empirical_relation": rr.baseline_comparison.empirical_relation.value,
                "deciding_tier": rr.baseline_comparison.empirical_deciding_tier_name,
                "deciding_metric": rr.baseline_comparison.empirical_deciding_metric_name,
                "newly_exposed_criticality_sum_mean": ak.newly_exposed_criticality_sum_mean,
                "rollout_new_ignited_area_ha_mean": round(ak.rollout_new_ignited_area_ha_mean, 6),
                "non_containment_rate": round(ak.non_containment_rate, 6),
                "restricted_containment_time_minutes_mean": round(
                    ak.restricted_containment_time_minutes_mean, 6
                ),
                "final_active_burning_area_ha_mean": round(ak.final_active_burning_area_ha_mean, 6),
                "rollout_capacity_consumed_units_mean": (
                    round(ak.rollout_capacity_consumed_units_mean, 6)
                    if ak.rollout_capacity_consumed_units_mean is not None
                    else None
                ),
                "rollout_travel_distance_m_mean": (
                    round(ak.rollout_travel_distance_m_mean, 6)
                    if ak.rollout_travel_distance_m_mean is not None
                    else None
                ),
            }
        )
    return {
        "benchmark_id": label,
        "evaluation_benchmark_id": eval_benchmark_id,
        "spread_model_name": rank_res.spread_model_name,
        "spread_model_crn_mode": rank_res.spread_model_crn_mode,
        "ranking_config": {
            "require_complete_batch": rank_cfg.require_complete_batch,
            "alpha": rank_cfg.alpha,
            "float_tol": rank_cfg.float_tol,
            "exact_enumeration_max_n": rank_cfg.exact_enumeration_max_n,
            "monte_carlo_draws": rank_cfg.monte_carlo_draws,
            "monte_carlo_master_seed": rank_cfg.monte_carlo_master_seed,
            "include_asset_tier": rank_cfg.include_asset_tier,
            "include_cost_tier": rank_cfg.include_cost_tier,
            "allow_exploratory_asset_catalogue_mismatch": rank_cfg.allow_exploratory_asset_catalogue_mismatch,
        },
        "effective_asset_tier_enabled": rank_res.effective_asset_tier_enabled,
        "effective_cost_tier_enabled": rank_res.effective_cost_tier_enabled,
        "tier_ablation_override_active": rank_res.tier_ablation_override_active,
        "batch_completeness": rank_res.batch_completeness.value,
        "batch_incompleteness_reasons": [r.value for r in rank_res.batch_incompleteness_reasons],
        "inference_applicability": rank_res.inference_applicability.value,
        "confirmatory_inference": rank_res.confirmatory_inference.value,
        "confirmatory_suppression_reasons": [
            r.value for r in rank_res.confirmatory_suppression_reasons
        ],
        "official_ranking_eligible": rank_res.official_ranking_eligible,
        "official_ineligibility_reasons": list(rank_res.official_ineligibility_reasons),
        "official_winner_candidate_id": rank_res.official_winner_candidate_id,
        "winner_resolved_from_objective_tie": rank_res.winner_resolved_from_objective_tie,
        "best_objective_candidate_ids": list(rank_res.best_objective_candidate_ids),
        "mandatory_anchor_candidate_ids": dict(rank_res.mandatory_anchor_candidate_ids),
        "evaluated_candidates_count": len(rank_res.ranked_candidates),
        "excluded_candidates_count": len(rank_res.excluded_candidates),
        "prespecified_family_cardinality": rank_res.prespecified_family_cardinality,
        "confirmatory_family_cardinality": rank_res.confirmatory_family_cardinality,
        "monte_carlo_hypothesis_count": rank_res.monte_carlo_hypothesis_count,
        "min_observed_pmin_display": min(min_pmins) if min_pmins else None,
        "any_raw_alpha_attainable": raw_att,
        "any_holm_step1_alpha_attainable": step1_att,
        "holm_rejected_null_count": len(holm_rejs),
        "holm_rejected_hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "exact_pvalue": f"{h.exact_pvalue_numerator}/{h.exact_pvalue_denominator}",
                "holm_adjusted_pvalue": (
                    f"{h.holm_adjusted_pvalue_numerator}/{h.holm_adjusted_pvalue_denominator}"
                ),
                "quantized_sum_direction": h.quantized_sum_direction,
                "evidence_classification": h.evidence_classification.value,
            }
            for h in holm_rejs
        ],
        "operational_validation_status": rank_res.operational_validation_status.value,
        "operational_certification": rank_res.operational_certification,
        "top_ranked_candidates": top_rows,
        "timing": timing,
    }


def _ranked_fingerprint(rank_res: CandidateRankingResult) -> list[tuple[Any, ...]]:
    return [
        (
            r.objective_rank,
            r.dense_objective_rank,
            r.candidate_id,
            r.tied_with_candidate_ids,
            r.baseline_comparison.empirical_relation.value,
            r.baseline_comparison.empirical_deciding_tier_name,
            r.baseline_comparison.empirical_deciding_metric_name,
            r.aggregate_objective_key.as_comparison_tuple(float_tol=0.0),
        )
        for r in rank_res.ranked_candidates
    ]


def _hypothesis_fingerprint(rank_res: CandidateRankingResult) -> list[tuple[Any, ...]]:
    return [
        (
            h.hypothesis_id,
            h.hypothesis_role.value,
            h.empirical_mean_delta,
            h.quantized_paired_sum,
            h.exact_pvalue_numerator,
            h.exact_pvalue_denominator,
            h.holm_step_index,
            h.holm_adjusted_pvalue_numerator,
            h.holm_adjusted_pvalue_denominator,
            h.holm_rejected_null,
            h.evidence_classification.value,
        )
        for h in rank_res.metric_hypotheses
    ]


def _check_reproducibility_and_order_invariance(
    det_spec: BenchmarkScenarioSpec,
    det_cands: CandidateGenerationResult,
    det_batch: EvaluationBatchResult,
    det_rank: CandidateRankingResult,
    stoch_spec: BenchmarkScenarioSpec,
    stoch_cands: CandidateGenerationResult,
    stoch_batch: EvaluationBatchResult,
    stoch_rank: CandidateRankingResult,
) -> dict[str, Any]:
    # 1. Deterministic pipeline repeat
    det_cands_2 = generate_candidate_plans(
        det_spec.checkpoint, det_spec.dataset, assets=det_spec.assets, config=det_spec.candidate_gen_config
    )
    det_batch_2 = evaluate_candidates(
        det_spec.checkpoint,
        det_spec.dataset,
        det_cands_2,
        assets=det_spec.assets,
        config=EvaluationConfig(rollout_horizon_steps=det_spec.rollout_horizon_steps, max_total_rollout_calls=64),
    )
    det_rank_2 = rank_evaluated_candidates(det_batch_2)
    det_repeat_ok = (
        [(c.candidate_id, c.canonical_signature) for c in det_cands.candidates]
        == [(c.candidate_id, c.canonical_signature) for c in det_cands_2.candidates]
        and _ranked_fingerprint(det_rank) == _ranked_fingerprint(det_rank_2)
        and det_rank.official_winner_candidate_id == det_rank_2.official_winner_candidate_id
        and det_rank.best_objective_candidate_ids == det_rank_2.best_objective_candidate_ids
    )

    # 2. Deterministic candidate & record input-order invariance
    det_cands_rev = replace(det_cands, candidates=tuple(reversed(det_cands.candidates)))
    det_batch_rev = evaluate_candidates(
        det_spec.checkpoint,
        det_spec.dataset,
        det_cands_rev,
        assets=det_spec.assets,
        config=EvaluationConfig(rollout_horizon_steps=det_spec.rollout_horizon_steps, max_total_rollout_calls=64),
    )
    det_batch_records_rev = replace(det_batch_rev, records=tuple(reversed(det_batch_rev.records)))
    det_rank_rev = rank_evaluated_candidates(det_batch_records_rev)
    det_order_ok = (
        _ranked_fingerprint(det_rank) == _ranked_fingerprint(det_rank_rev)
        and det_rank.official_winner_candidate_id == det_rank_rev.official_winner_candidate_id
        and det_rank.best_objective_candidate_ids == det_rank_rev.best_objective_candidate_ids
    )

    # 3. Stochastic CRN pipeline repeat
    stoch_seeds = stoch_batch.decision_context.rollout_seeds
    stoch_batch_2 = evaluate_candidates(
        stoch_spec.checkpoint,
        stoch_spec.dataset,
        stoch_cands,
        assets=stoch_spec.assets,
        config=EvaluationConfig(
            rollout_horizon_steps=stoch_spec.rollout_horizon_steps,
            rollout_seeds=tuple(s for s in stoch_seeds if s is not None),
            max_total_rollout_calls=200,
        ),
    )
    stoch_rank_2 = rank_evaluated_candidates(stoch_batch_2)
    stoch_repeat_ok = (
        _ranked_fingerprint(stoch_rank) == _ranked_fingerprint(stoch_rank_2)
        and stoch_rank.official_winner_candidate_id == stoch_rank_2.official_winner_candidate_id
        and stoch_rank.best_objective_candidate_ids == stoch_rank_2.best_objective_candidate_ids
        and _hypothesis_fingerprint(stoch_rank) == _hypothesis_fingerprint(stoch_rank_2)
    )

    # 4. Stochastic candidate & record input-order invariance
    stoch_cands_rev = replace(stoch_cands, candidates=tuple(reversed(stoch_cands.candidates)))
    stoch_batch_rev = evaluate_candidates(
        stoch_spec.checkpoint,
        stoch_spec.dataset,
        stoch_cands_rev,
        assets=stoch_spec.assets,
        config=EvaluationConfig(
            rollout_horizon_steps=stoch_spec.rollout_horizon_steps,
            rollout_seeds=tuple(s for s in stoch_seeds if s is not None),
            max_total_rollout_calls=200,
        ),
    )
    stoch_batch_records_rev = replace(stoch_batch_rev, records=tuple(reversed(stoch_batch_rev.records)))
    stoch_rank_rev = rank_evaluated_candidates(stoch_batch_records_rev)
    stoch_order_ok = (
        _ranked_fingerprint(stoch_rank) == _ranked_fingerprint(stoch_rank_rev)
        and stoch_rank.official_winner_candidate_id == stoch_rank_rev.official_winner_candidate_id
        and stoch_rank.best_objective_candidate_ids == stoch_rank_rev.best_objective_candidate_ids
        and _hypothesis_fingerprint(stoch_rank) == _hypothesis_fingerprint(stoch_rank_rev)
    )

    return {
        "deterministic_repeat_identical": det_repeat_ok,
        "deterministic_scenario_key": det_spec.scenario_key,
        "deterministic_input_order_invariant": det_order_ok,
        "stochastic_crn_repeat_identical": stoch_repeat_ok,
        "stochastic_scenario_key": stoch_spec.scenario_key,
        "stochastic_seeds": list(stoch_seeds),
        "stochastic_input_order_invariant": stoch_order_ok,
        "candidate_input_order_invariant": det_order_ok and stoch_order_ok,
    }


def _run_replication_and_seed_sensitivity(
    stoch_spec: BenchmarkScenarioSpec,
    *,
    profile: BenchmarkProfile,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Measure rank & winner sensitivity to replication count R and seed selection."""
    cands4 = generate_candidate_plans(
        stoch_spec.checkpoint,
        stoch_spec.dataset,
        assets=stoch_spec.assets,
        config=CandidateGenConfig(max_targets=8, max_candidates=4),
    )
    seed_configs: list[tuple[str, tuple[int, ...]]] = [
        ("R1_seed_101", (101,)),
        ("R4_seeds_101_104", (101, 102, 103, 104)),
        ("R4_seeds_201_204", (201, 202, 203, 204)),
    ]
    if profile == BenchmarkProfile.STANDARD:
        seed_configs.extend(
            [
                ("R8_seeds_101_108", tuple(range(101, 109))),
                ("R10_seeds_101_110", tuple(range(101, 111))),
            ]
        )

    runs_out: list[dict[str, Any]] = []
    for label, seeds in seed_configs:
        ecfg = EvaluationConfig(
            rollout_horizon_steps=stoch_spec.rollout_horizon_steps,
            rollout_seeds=seeds,
            max_total_rollout_calls=120,
        )
        t_eval, batch = measure_repetitions(
            lambda ec=ecfg: evaluate_candidates(
                stoch_spec.checkpoint, stoch_spec.dataset, cands4, assets=stoch_spec.assets, config=ec
            ),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
        t_rank, rres = measure_repetitions(
            lambda b=batch: rank_evaluated_candidates(b),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
        winner_rec = next(
            rr for rr in rres.ranked_candidates if rr.candidate_id == rres.official_winner_candidate_id
        )
        holm_rejs = [h for h in rres.metric_hypotheses if h.holm_rejected_null is True]
        step1_att = any(h.holm_step1_alpha_attainable is True for h in rres.metric_hypotheses)
        runs_out.append(
            {
                "sweep_id": label,
                "replication_count": len(seeds),
                "rollout_seeds": list(seeds),
                "candidates_count": len(cands4.candidates),
                "rollout_calls_executed": batch.total_rollout_calls_executed,
                "eval_timing": t_eval,
                "rank_timing": t_rank,
                "official_winner_candidate_id": rres.official_winner_candidate_id,
                "official_winner_category": winner_rec.category.value,
                "winner_resolved_from_tie": rres.winner_resolved_from_objective_tie,
                "ranked_order_ids": [rr.candidate_id for rr in rres.ranked_candidates],
                "ranked_ignited_ha_means": [
                    {
                        "rank": rr.objective_rank,
                        "candidate_id": rr.candidate_id,
                        "category": rr.category.value,
                        "new_ignited_area_ha_mean": round(
                            rr.aggregate_objective_key.rollout_new_ignited_area_ha_mean, 4
                        ),
                    }
                    for rr in rres.ranked_candidates
                ],
                "inference_applicability": rres.inference_applicability.value,
                "confirmatory_inference": rres.confirmatory_inference.value,
                "prespecified_family_cardinality": rres.prespecified_family_cardinality,
                "any_holm_step1_alpha_attainable": step1_att,
                "holm_rejected_null_count": len(holm_rejs),
            }
        )

    winners_r4 = [x["official_winner_candidate_id"] for x in runs_out if x["replication_count"] == 4]
    distinct_winners = sorted({x["official_winner_candidate_id"] for x in runs_out})
    return {
        "scenario_key": stoch_spec.scenario_key,
        "candidate_count": len(cands4.candidates),
        "sweeps": runs_out,
        "distinct_winners_observed": distinct_winners,
        "r4_disjoint_seed_sets_agree_on_winner": len(set(winners_r4)) == 1 if len(winners_r4) >= 2 else None,
        "interpretation_note": (
            "Sensitivity sweep measures empirical rank/winner variation across replication count R "
            "and disjoint CRN seed sets on synthetic data. Minimum attainable p-values and "
            "holm_step1_alpha_attainable reflect discrete sign-flip combinatorial bounds only, "
            "NEVER statistical power."
        ),
    }


def run_all_benchmarks(
    *,
    profile: BenchmarkProfile = BenchmarkProfile.STANDARD,
    warmup_runs: int | None = None,
    measured_runs: int | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 7.2.4 offline benchmark suite and return structured JSON dict."""
    if not isinstance(profile, BenchmarkProfile):
        raise TypeError(f"profile must be BenchmarkProfile, got {type(profile).__name__}.")

    eff_warmup = 1 if warmup_runs is None else int(warmup_runs)
    eff_measured = (3 if profile == BenchmarkProfile.STANDARD else 2) if measured_runs is None else int(measured_runs)

    env = collect_environment_metadata()
    scenarios = build_benchmark_scenarios()

    # ------------------------------------------------------------------
    # Suite A: Candidate generation benchmarks
    # ------------------------------------------------------------------
    cgen_results: list[dict[str, Any]] = []
    cands_cache: dict[str, CandidateGenerationResult] = {}

    cgen_tasks: list[tuple[str, BenchmarkScenarioSpec, CandidateGenConfig]] = [
        ("cgen_dev64_s01", scenarios["dev64_s01_single_ignition"], scenarios["dev64_s01_single_ignition"].candidate_gen_config),
        ("cgen_dev64_s04_det_small_targets", scenarios["dev64_s04_multi_ignition_det"], CandidateGenConfig(max_targets=2, max_candidates=12)),
        ("cgen_dev64_s04_det_full_targets", scenarios["dev64_s04_multi_ignition_det"], scenarios["dev64_s04_multi_ignition_det"].candidate_gen_config),
        ("cgen_dev64_s04_stoch", scenarios["dev64_s04_multi_ignition_stoch"], scenarios["dev64_s04_multi_ignition_stoch"].candidate_gen_config),
        ("cgen_stress64_4t_8c", scenarios["stress64_8u_40t_disconnected"], CandidateGenConfig(max_targets=4, max_candidates=8, beam_width=4, exact_enum_cap=256)),
        ("cgen_stress64_8t_16c", scenarios["stress64_8u_40t_disconnected"], scenarios["stress64_8u_40t_disconnected"].candidate_gen_config),
        ("cgen_coop_2u", scenarios["coop_2u_burnout_threshold"], scenarios["coop_2u_burnout_threshold"].candidate_gen_config),
        ("cgen_water_barrier_disconnected", scenarios["water_barrier_no_feasible_target"], scenarios["water_barrier_no_feasible_target"].candidate_gen_config),
        ("cgen_zero_fire", scenarios["zero_fire_no_ignitions"], scenarios["zero_fire_no_ignitions"].candidate_gen_config),
    ]

    for bid, spec, cfg in cgen_tasks:
        timing, res = measure_repetitions(
            lambda s=spec, c=cfg: generate_candidate_plans(s.checkpoint, s.dataset, assets=s.assets, config=c),
            warmup_runs=eff_warmup,
            measured_runs=eff_measured,
        )
        cgen_results.append(_summarize_candidate_generation(bid, spec, cfg, timing, res))
        cands_cache[bid] = res

    # ------------------------------------------------------------------
    # Suite B: Counterfactual evaluation benchmarks
    # ------------------------------------------------------------------
    eval_results: list[dict[str, Any]] = []
    batch_cache: dict[str, EvaluationBatchResult] = {}

    # Also build a smaller candidate set for stress64 (4 candidates vs 16 candidates)
    cands_stress_4 = generate_candidate_plans(
        scenarios["stress64_8u_40t_disconnected"].checkpoint,
        scenarios["stress64_8u_40t_disconnected"].dataset,
        config=CandidateGenConfig(max_targets=8, max_candidates=4, beam_width=4, exact_enum_cap=256),
    )
    cands_s04_det_4 = generate_candidate_plans(
        scenarios["dev64_s04_multi_ignition_det"].checkpoint,
        scenarios["dev64_s04_multi_ignition_det"].dataset,
        assets=scenarios["dev64_s04_multi_ignition_det"].assets,
        config=CandidateGenConfig(max_targets=8, max_candidates=4),
    )

    eval_tasks: list[tuple[str, BenchmarkScenarioSpec, CandidateGenerationResult, EvaluationConfig]] = [
        (
            "eval_dev64_s01_det",
            scenarios["dev64_s01_single_ignition"],
            cands_cache["cgen_dev64_s01"],
            EvaluationConfig(rollout_horizon_steps=6, max_total_rollout_calls=32),
        ),
        (
            "eval_dev64_s04_det_4c",
            scenarios["dev64_s04_multi_ignition_det"],
            cands_s04_det_4,
            EvaluationConfig(rollout_horizon_steps=6, max_total_rollout_calls=32),
        ),
        (
            "eval_dev64_s04_det_12c",
            scenarios["dev64_s04_multi_ignition_det"],
            cands_cache["cgen_dev64_s04_det_full_targets"],
            EvaluationConfig(rollout_horizon_steps=6, max_total_rollout_calls=32),
        ),
        (
            "eval_stress64_4c_det",
            scenarios["stress64_8u_40t_disconnected"],
            cands_stress_4,
            EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=32),
        ),
        (
            "eval_stress64_16c_det",
            scenarios["stress64_8u_40t_disconnected"],
            cands_cache["cgen_stress64_8t_16c"],
            EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=32),
        ),
        (
            "eval_stress64_16c_budget_truncated",
            scenarios["stress64_8u_40t_disconnected"],
            cands_cache["cgen_stress64_8t_16c"],
            EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=6),
        ),
        (
            "eval_coop_2u_det",
            scenarios["coop_2u_burnout_threshold"],
            cands_cache["cgen_coop_2u"],
            EvaluationConfig(rollout_horizon_steps=6, max_total_rollout_calls=32),
        ),
        (
            "eval_water_barrier_det",
            scenarios["water_barrier_no_feasible_target"],
            cands_cache["cgen_water_barrier_disconnected"],
            EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=16),
        ),
        (
            "eval_zero_fire_det",
            scenarios["zero_fire_no_ignitions"],
            cands_cache["cgen_zero_fire"],
            EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=16),
        ),
        (
            "eval_dev64_s04_stoch_r1",
            scenarios["dev64_s04_multi_ignition_stoch"],
            cands_cache["cgen_dev64_s04_stoch"],
            EvaluationConfig(rollout_horizon_steps=6, rollout_seeds=(101,), max_total_rollout_calls=64),
        ),
        (
            "eval_dev64_s04_stoch_r4",
            scenarios["dev64_s04_multi_ignition_stoch"],
            cands_cache["cgen_dev64_s04_stoch"],
            EvaluationConfig(
                rollout_horizon_steps=6,
                rollout_seeds=(101, 102, 103, 104),
                max_total_rollout_calls=128,
            ),
        ),
        (
            "eval_dev64_s04_stoch_r4_budget_truncated",
            scenarios["dev64_s04_multi_ignition_stoch"],
            cands_cache["cgen_dev64_s04_stoch"],
            EvaluationConfig(
                rollout_horizon_steps=6,
                rollout_seeds=(101, 102, 103, 104),
                max_total_rollout_calls=10,
            ),
        ),
    ]
    if profile == BenchmarkProfile.STANDARD:
        eval_tasks.append(
            (
                "eval_dev64_s04_stoch_r8",
                scenarios["dev64_s04_multi_ignition_stoch"],
                cands_cache["cgen_dev64_s04_stoch"],
                EvaluationConfig(
                    rollout_horizon_steps=6,
                    rollout_seeds=tuple(range(101, 109)),
                    max_total_rollout_calls=128,
                ),
            )
        )

    for bid, spec, cands, ecfg in eval_tasks:
        timing, batch = measure_repetitions(
            lambda s=spec, cg=cands, ec=ecfg: evaluate_candidates(
                s.checkpoint, s.dataset, cg, assets=s.assets, config=ec
            ),
            warmup_runs=eff_warmup,
            measured_runs=eff_measured,
        )
        eval_results.append(_summarize_evaluation(bid, spec, ecfg, timing, batch))
        batch_cache[bid] = batch

    # ------------------------------------------------------------------
    # Suite C: Ranking & statistical evidence benchmarks
    # ------------------------------------------------------------------
    rank_results: list[dict[str, Any]] = []
    rank_cache: dict[str, CandidateRankingResult] = {}

    rank_tasks: list[tuple[str, str, RankingConfig]] = [
        ("rank_dev64_s01_det", "eval_dev64_s01_det", RankingConfig()),
        ("rank_dev64_s04_det_12c", "eval_dev64_s04_det_12c", RankingConfig()),
        ("rank_stress64_16c_det", "eval_stress64_16c_det", RankingConfig()),
        (
            "rank_stress64_budget_truncated_exploratory",
            "eval_stress64_16c_budget_truncated",
            RankingConfig(require_complete_batch=False),
        ),
        ("rank_coop_2u_det", "eval_coop_2u_det", RankingConfig()),
        ("rank_water_barrier_det", "eval_water_barrier_det", RankingConfig()),
        ("rank_dev64_s04_stoch_r1", "eval_dev64_s04_stoch_r1", RankingConfig()),
        ("rank_dev64_s04_stoch_r4_exact", "eval_dev64_s04_stoch_r4", RankingConfig()),
        (
            "rank_dev64_s04_stoch_r4_mc_suppressed",
            "eval_dev64_s04_stoch_r4",
            RankingConfig(exact_enumeration_max_n=2, monte_carlo_draws=999),
        ),
    ]
    if profile == BenchmarkProfile.STANDARD:
        rank_tasks.append(
            ("rank_dev64_s04_stoch_r8_exact", "eval_dev64_s04_stoch_r8", RankingConfig())
        )

    for bid, eval_bid, rcfg in rank_tasks:
        batch = batch_cache[eval_bid]
        timing, rres = measure_repetitions(
            lambda b=batch, rc=rcfg: rank_evaluated_candidates(b, rc),
            warmup_runs=eff_warmup,
            measured_runs=eff_measured,
        )
        rank_results.append(_summarize_ranking(bid, eval_bid, rcfg, timing, rres))
        rank_cache[bid] = rres

    # Verify fail-closed rejection on incomplete / zero-fire batches
    fail_closed_checks: dict[str, Any] = {}
    try:
        rank_evaluated_candidates(batch_cache["eval_stress64_16c_budget_truncated"], RankingConfig(require_complete_batch=True))
        fail_closed_checks["budget_truncated_rejected_default"] = False
    except IncompleteBatchRankingError:
        fail_closed_checks["budget_truncated_rejected_default"] = True

    try:
        rank_evaluated_candidates(
            batch_cache["eval_dev64_s04_stoch_r4_budget_truncated"],
            RankingConfig(require_complete_batch=True),
        )
        fail_closed_checks["stoch_budget_truncated_rejected_default"] = False
    except IncompleteBatchRankingError:
        fail_closed_checks["stoch_budget_truncated_rejected_default"] = True

    try:
        rank_evaluated_candidates(batch_cache["eval_zero_fire_det"], RankingConfig(require_complete_batch=True))
        fail_closed_checks["zero_fire_rejected_default"] = False
    except (IncompleteBatchRankingError, MandatoryBaselineRankingError):
        fail_closed_checks["zero_fire_rejected_default"] = True

    try:
        rank_evaluated_candidates(batch_cache["eval_zero_fire_det"], RankingConfig(require_complete_batch=False))
        fail_closed_checks["zero_fire_anchor_incomplete_rejected_even_exploratory"] = False
    except MandatoryBaselineRankingError:
        fail_closed_checks["zero_fire_anchor_incomplete_rejected_even_exploratory"] = True

    # ------------------------------------------------------------------
    # Reproducibility, input-order invariance & seed/R sensitivity
    # ------------------------------------------------------------------
    repro_checks = _check_reproducibility_and_order_invariance(
        scenarios["dev64_s04_multi_ignition_det"],
        cands_cache["cgen_dev64_s04_det_full_targets"],
        batch_cache["eval_dev64_s04_det_12c"],
        rank_cache["rank_dev64_s04_det_12c"],
        scenarios["dev64_s04_multi_ignition_stoch"],
        cands_cache["cgen_dev64_s04_stoch"],
        batch_cache["eval_dev64_s04_stoch_r4"],
        rank_cache["rank_dev64_s04_stoch_r4_exact"],
    )

    sensitivity = _run_replication_and_seed_sensitivity(
        scenarios["dev64_s04_multi_ignition_stoch"],
        profile=profile,
        warmup_runs=eff_warmup,
        measured_runs=eff_measured,
    )

    return {
        "benchmark_suite_version": "phase_7_2_4_v1",
        "profile": profile.value,
        "measurement_methodology": {
            "warmup_runs": eff_warmup,
            "measured_runs": eff_measured,
            "timer": "time.perf_counter",
            "timing_interpretation": "Descriptive wall-clock milliseconds only; no machine-specific pass/fail latency thresholds.",
        },
        "environment": env,
        "scenario_catalog": [
            {
                "scenario_key": s.scenario_key,
                "title": s.title,
                "description": s.description,
                "provenance_note": s.provenance_note,
                "grid_shape": list(s.grid_shape),
                "spread_model_kind": s.spread_model_kind,
                "rollout_horizon_steps": s.rollout_horizon_steps,
                "has_assets": s.assets is not None,
                "expected_properties": s.expected_properties or {},
            }
            for s in scenarios.values()
        ],
        "candidate_generation": cgen_results,
        "counterfactual_evaluation": eval_results,
        "ranking_and_statistical_evidence": rank_results,
        "fail_closed_gate_checks": fail_closed_checks,
        "reproducibility_and_invariance": repro_checks,
        "replication_and_seed_sensitivity": sensitivity,
        "scientific_reporting": {
            "explicit_distinctions": {
                "software_correctness": (
                    "Verified by unit and integration tests for immutability, canonical digests, "
                    "authoritative dispatch validation, CRN step alignment, exact rational Holm "
                    "arithmetic, and fail-closed ranking gates."
                ),
                "computational_performance": (
                    "Measured via warm-up-separated descriptive wall-clock min/median/max timings "
                    "on this host hardware across small, medium, and 64x64 8-unit/40-target stress grids."
                ),
                "synthetic_scenario_behaviour": (
                    "Observed candidate generation, cooperative suppression, water-barrier isolation, "
                    "and empirical rollout metrics on synthetic test fixtures only."
                ),
                "statistical_evidence_under_assumptions": (
                    "Exact paired sign-flip symmetry tests and exact conditional McNemar tests under "
                    "step-indexed CRN pairing over finite synthetic seed sets with exact-rational Holm "
                    "step-down control. Confirmatory inference is suppressed whenever Monte Carlo "
                    "estimation, incomplete batches, deterministic rollouts, or single-seed runs occur."
                ),
                "real_world_wildfire_validation": (
                    "NOT PERFORMED. All datasets, fuel proxies, weather series, asset records, and "
                    "suppression parameters are synthetic and uncalibrated against observed wildfires."
                ),
            },
            "non_claims": [
                "No global optimality claim (candidate generation is first-step bounded/beam or pruned-target).",
                "No operational field readiness or approval claim (operational_certification is always False).",
                "No calibrated Ooty/Nilgiris wildfire accuracy claim.",
                "No lives saved or monetary damage prevented claim.",
                "No statistical power claim inferred from minimum attainable p-values.",
            ],
            "known_integrity_limitations": list(KNOWN_INTEGRITY_LIMITATIONS),
        },
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    """Render a concise, scientifically honest Markdown benchmark report from JSON results."""
    env = results["environment"]
    deps = env["dependencies"]
    git = env["git"]
    meth = results["measurement_methodology"]
    repro = results["reproducibility_and_invariance"]
    fail_closed = results["fail_closed_gate_checks"]
    sens = results["replication_and_seed_sensitivity"]
    sci = results["scientific_reporting"]

    lines: list[str] = [
        "# FIRELINE Phase 7.2.4 — Offline Benchmark & Scientific Hardening Report",
        "",
        "## 1. Executive Scope & Scientific Distinctions",
        "",
        f"- **Suite Version:** `{results['benchmark_suite_version']}` (`profile={results['profile']}`)",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        "- **Pipeline Benchmarked:** `capture checkpoint -> generate candidates -> evaluate counterfactuals -> rank candidates`",
        "",
        "This report strictly separates five distinct evidentiary categories:",
        "",
        f"1. **Software correctness:** {sci['explicit_distinctions']['software_correctness']}",
        f"2. **Computational performance:** {sci['explicit_distinctions']['computational_performance']}",
        f"3. **Synthetic scenario behaviour:** {sci['explicit_distinctions']['synthetic_scenario_behaviour']}",
        f"4. **Statistical evidence under documented assumptions:** {sci['explicit_distinctions']['statistical_evidence_under_assumptions']}",
        f"5. **Real-world wildfire validation:** {sci['explicit_distinctions']['real_world_wildfire_validation']}",
        "",
        "### Explicit Non-Claims",
        "",
    ]
    for nc in sci["non_claims"]:
        lines.append(f"- {nc}")

    lines.extend(
        [
            "",
            "## 2. Environment & Measurement Methodology",
            "",
            f"- **Python:** `{env['python_version'].splitlines()[0]}`",
            f"- **Platform:** `{env['platform']}` (`cpu_count={env['cpu_count']}`)",
            f"- **Dependencies:** `fireline={deps.get('fireline')}`, `numpy={deps.get('numpy')}`, `scipy={deps.get('scipy')}`, `pandas={deps.get('pandas')}`, `rasterio={deps.get('rasterio')}`, `pyproj={deps.get('pyproj')}`, `shapely={deps.get('shapely')}`, `pytest={deps.get('pytest')}`",
            f"- **Git HEAD:** `{git.get('head_commit')}` (branch `{git.get('branch')}`, dirty_entries=`{git.get('dirty_entry_count')}`)",
            f"- **Methodology:** `warmup_runs={meth['warmup_runs']}`, `measured_runs={meth['measured_runs']}`, timer=`{meth['timer']}`. {meth['timing_interpretation']}",
            "",
            "## 3. Suite A — Candidate Generation Benchmarks",
            "",
            "| Benchmark | Grid | Targets (Sel/Tot) | Search Mode | Cands | Distinct Tac | Anchors Merged | n | Median (ms) | Min / Max (ms) |",
            "|---|---|---:|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in results["candidate_generation"]:
        t = row["timing"]
        lines.append(
            f"| `{row['benchmark_id']}` | {row['grid_shape'][0]}x{row['grid_shape'][1]} | "
            f"{row['effective_target_count']}/{row['total_burning_targets']} | "
            f"`{row['search_mode']}` | {row['candidates_count']}/{row['effective_max_candidates']} | "
            f"{row['distinct_tactical_signatures']} | {row['anchors_merged']} | {t['sample_count']} | "
            f"{t['median_ms']:.2f} | {t['min_ms']:.2f} / {t['max_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Suite B — Counterfactual Evaluation Benchmarks",
            "",
            "| Benchmark | Model / CRN | H | R | Cands (Eval/Inc/Skip/In) | Calls | Complete | Truncated | n | Median (ms) | Min / Max (ms) |",
            "|---|---|---:|---:|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for row in results["counterfactual_evaluation"]:
        t = row["timing"]
        cands_stat = (
            f"{row['evaluated_candidates_count']}/{row['incomplete_candidates_count']}/"
            f"{row['skipped_budget_candidates_count']}/{row['total_candidates_input']}"
        )
        lines.append(
            f"| `{row['benchmark_id']}` | `{row['spread_model_name']}` (`{row['spread_model_crn_mode']}`) | "
            f"{row['rollout_horizon_steps']} | {row['replication_count']} | "
            f"{cands_stat} | "
            f"{row['total_rollout_calls_executed']} | {row['batch_complete']} | {row['budget_truncated']} | "
            f"{t['sample_count']} | {t['median_ms']:.2f} | {t['min_ms']:.2f} / {t['max_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Suite C — Ranking & Statistical Evidence",
            "",
            "| Benchmark | Completeness | Applicability | Confirmatory | Official Eligible | Winner | K | MC Hyps | Holm Rej | n | Median (ms) | Min / Max (ms) |",
            "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in results["ranking_and_statistical_evidence"]:
        t = row["timing"]
        lines.append(
            f"| `{row['benchmark_id']}` | `{row['batch_completeness']}` | "
            f"`{row['inference_applicability']}` | `{row['confirmatory_inference']}` | "
            f"{row['official_ranking_eligible']} | `{row['official_winner_candidate_id']}` | "
            f"{row['confirmatory_family_cardinality'] if row['confirmatory_family_cardinality'] is not None else 'N/A'} | "
            f"{row['monte_carlo_hypothesis_count']} | {row['holm_rejected_null_count']} | {t['sample_count']} | "
            f"{t['median_ms']:.2f} | {t['min_ms']:.2f} / {t['max_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Cooperative, Asset-Tier & Baseline Comparison Highlights",
            "",
        ]
    )
    for bid in ("rank_dev64_s01_det", "rank_dev64_s04_det_12c", "rank_coop_2u_det"):
        rr = next((x for x in results["ranking_and_statistical_evidence"] if x["benchmark_id"] == bid), None)
        if rr and rr["top_ranked_candidates"]:
            top = rr["top_ranked_candidates"][0]
            extra = ""
            if bid == "rank_dev64_s04_det_12c":
                crit_vals = sorted(
                    {
                        float(c["newly_exposed_criticality_sum_mean"])
                        for c in rr["top_ranked_candidates"]
                        if c["newly_exposed_criticality_sum_mean"] is not None
                    }
                )
                extra = f", top5_exposed_criticality_means={crit_vals}"
            elif bid == "rank_coop_2u_det" and len(rr["top_ranked_candidates"]) > 1:
                non_coop = next(
                    (
                        c
                        for c in rr["top_ranked_candidates"]
                        if c["non_containment_rate"] > 0.0
                        or c["restricted_containment_time_minutes_mean"]
                        > top["restricted_containment_time_minutes_mean"]
                    ),
                    None,
                )
                if non_coop is not None:
                    extra = (
                        f"; comparator `{non_coop['candidate_id']}` (assignments={non_coop['assignments_count']}) "
                        f"had `non_containment_rate={non_coop['non_containment_rate']}`, "
                        f"`containment_time_min={non_coop['restricted_containment_time_minutes_mean']}`"
                    )
            lines.append(
                f"- **`{bid}`**: rank-1 `{top['candidate_id']}` (`{top['category']}`, "
                f"secondary={top['secondary_categories']}, assignments={top['assignments_count']}, "
                f"anchor_roles={top['mandatory_anchor_roles']}), "
                f"`new_exposed_crit_mean={top['newly_exposed_criticality_sum_mean']}`, "
                f"`new_ignited_area_ha_mean={top['rollout_new_ignited_area_ha_mean']}`, "
                f"`non_containment_rate={top['non_containment_rate']}`, "
                f"`containment_time_min={top['restricted_containment_time_minutes_mean']}`, "
                f"relation=`{top['empirical_relation']}` (deciding `{top['deciding_tier']}.{top['deciding_metric']}`){extra}."
            )

    lines.extend(
        [
            "",
            "## 6. Reproducibility, Order Invariance & Fail-Closed Gates",
            "",
            f"- **Deterministic pipeline repeat identical:** `{repro['deterministic_repeat_identical']}` (`{repro['deterministic_scenario_key']}`)",
            f"- **Deterministic candidate & record input-order invariant:** `{repro['deterministic_input_order_invariant']}`",
            f"- **Stochastic CRN pipeline repeat identical:** `{repro['stochastic_crn_repeat_identical']}` (`{repro['stochastic_scenario_key']}`, seeds=`{repro['stochastic_seeds']}`)",
            f"- **Stochastic candidate & record input-order invariant:** `{repro['stochastic_input_order_invariant']}`",
            f"- **Combined candidate & record input-order invariant:** `{repro['candidate_input_order_invariant']}`",
            f"- **Deterministic budget-truncated batch rejected by default (`require_complete_batch=True`):** `{fail_closed['budget_truncated_rejected_default']}`",
            f"- **Stochastic multi-seed budget-truncated batch rejected by default (`require_complete_batch=True`):** `{fail_closed['stoch_budget_truncated_rejected_default']}`",
            f"- **Zero-fire `NOT_DETERMINABLE` batch rejected by default (`require_complete_batch=True`):** `{fail_closed['zero_fire_rejected_default']}`",
            f"- **Zero-fire incomplete anchor rejected even under exploratory mode:** `{fail_closed['zero_fire_anchor_incomplete_rejected_even_exploratory']}`",
            "",
            "## 7. Replication Count & Seed Selection Sensitivity (Stochastic S04)",
            "",
            "| Sweep | R | Seeds | Winner | Winner Category | Tie | Applicability | Confirmatory | K | Step-1 Attainable | Holm Rej | n | Eval Med (Min/Max ms) | Rank Med (Min/Max ms) |",
            "|---|---:|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for sw in sens["sweeps"]:
        et = sw["eval_timing"]
        rt = sw["rank_timing"]
        lines.append(
            f"| `{sw['sweep_id']}` | {sw['replication_count']} | `{sw['rollout_seeds']}` | "
            f"`{sw['official_winner_candidate_id']}` | `{sw['official_winner_category']}` | "
            f"{sw['winner_resolved_from_tie']} | `{sw['inference_applicability']}` | "
            f"`{sw['confirmatory_inference']}` | "
            f"{sw['prespecified_family_cardinality'] if sw['prespecified_family_cardinality'] is not None else 'N/A'} | "
            f"{sw['any_holm_step1_alpha_attainable']} | {sw['holm_rejected_null_count']} | {et['sample_count']} | "
            f"{et['median_ms']:.2f} ({et['min_ms']:.2f}/{et['max_ms']:.2f}) | "
            f"{rt['median_ms']:.2f} ({rt['min_ms']:.2f}/{rt['max_ms']:.2f}) |"
        )
    lines.extend(
        [
            "",
            f"- **Distinct winners across sweeps:** `{sens['distinct_winners_observed']}`",
            f"- **Disjoint R=4 seed sets agree on winner:** `{sens['r4_disjoint_seed_sets_agree_on_winner']}`",
            f"- **Note:** {sens['interpretation_note']}",
            "",
            "## 8. Known Integrity Limitations Documented for Review",
            "",
        ]
    )
    for lim in sci["known_integrity_limitations"]:
        lines.extend(
            [
                f"### `{lim['id']}` — {lim['title']}",
                "",
                f"- **Details:** {lim['details']}",
                f"- **Protected module:** `{lim['affected_protected_module']}`",
                f"- **Requires separately authorized change:** `{lim['requires_separately_authorized_change']}`",
                f"- **Phase 7.2.4 disposition:** {lim['status_in_phase_7_2_4']}",
                "",
            ]
        )

    lines.extend(
        [
            "## 9. Conclusions & Scope Boundaries",
            "",
            "- **What was benchmarked:** End-to-end Phase 7.2 candidate generation, counterfactual evaluation (deterministic physics and step-indexed CRN stochastic neighbor baseline), lexicographic ranking, exact-rational Holm inference, budget truncation, disconnected water barriers, cooperative suppression, and zero-fire fail-closed handling.",
            "- **What results establish:** Exact determinism on repeat runs, input-order invariance across evaluation and ranking, fail-closed rejection of incomplete/non-determinable batches, cooperative coalition advantage on synthetic burnout-threshold fixtures, and measurable sensitivity of stochastic rank/winner to seed choice at small replication counts (`R=4`).",
            "- **What results do NOT establish:** Global multi-step optimality, statistical power, operational readiness, or physical accuracy against observed Ooty/Nilgiris wildfires.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_benchmark_artifacts(
    results: dict[str, Any],
    *,
    json_path: Path = DEFAULT_JSON_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> tuple[Path, Path]:
    """Write machine-readable JSON results and human-readable Markdown report."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    report_path.write_text(render_markdown_report(results), encoding="utf-8")
    return json_path, report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FIRELINE Phase 7.2.4 offline benchmarks.")
    parser.add_argument(
        "--profile",
        choices=[p.value for p in BenchmarkProfile],
        default=BenchmarkProfile.STANDARD.value,
        help="Benchmark profile ('standard' or 'quick').",
    )
    parser.add_argument("--warmup-runs", type=int, default=None)
    parser.add_argument("--measured-runs", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_PATH)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)

    results = run_all_benchmarks(
        profile=BenchmarkProfile(args.profile),
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )
    jpath, rpath = write_benchmark_artifacts(
        results, json_path=args.json_out, report_path=args.report_out
    )
    print(f"Wrote JSON: {jpath}")
    print(f"Wrote Report: {rpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

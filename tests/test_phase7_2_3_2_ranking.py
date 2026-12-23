"""Comprehensive tests for FIRELINE Phase 7.2.3.2 ranking & exact-only comparison (Rev 2.3).

Covers T1–T17 including:
- T16: Lossless exact rational arithmetic, large-denominator McNemar underflow,
       canonical alpha conversion, exact Holm boundary decisions, no float ordering.
- T17-a: Batch completeness metadata integrity (V1–V5), RECORD_COUNT_MISMATCH,
         empty reasons rejection, anchor mismatch/absence, fail-closed gates.
- T17-b: Universal classification compatibility on both continuous and McNemar metrics.
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta as scipy_beta

from fireline import (
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CausalMode,
    CheckpointBoundary,
    CompletionReason,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    UnitSpec,
    WeatherSeries,
    capture_simulation_checkpoint,
)
from fireline.optimization import (
    EXACT_ELIGIBLE_P_VALUE_METHODS,
    OFFICIAL_RANKING_SCOPE,
    REQUIRED_SCOPE_LIMITATIONS,
    AggregateLexicographicObjectiveKey,
    AssetCatalogueMismatchRankingError,
    AssetExposureEvaluationStatus,
    BatchCompletenessMetadataError,
    BatchIncompletenessReason,
    CandidateCategory,
    CandidateEvaluationRecord,
    CandidateEvaluationStatus,
    CandidateGenConfig,
    CandidateMetricHypothesisResult,
    CandidateRankingResult,
    ComparisonContext,
    ConfirmatoryInferenceStatus,
    ConfirmatorySuppressionReason,
    ContainmentStatus,
    DecisionContextIdentity,
    DeferredWinnerPolicyError,
    EmpiricalBaselineRelation,
    EvaluationBatchResult,
    EvaluationConfig,
    HypothesisRole,
    HypothesisTestProcedure,
    IncompleteBatchRankingError,
    InferenceApplicability,
    MandatoryBaselineRankingError,
    MetricEvidenceClassification,
    OperationalValidationStatus,
    PValueMethod,
    RankingCompletenessStatus,
    RankingConfig,
    ReplicationEvaluationRecord,
    RolloutMetricRecord,
    WinnerSelectionPolicy,
    build_lexicographic_objective_key,
    canonical_alpha_fraction,
    compute_asset_catalogue_digest,
    evaluate_candidates,
    generate_candidate_plans,
    rank_evaluated_candidates,
)
from fireline.optimization.contracts import (
    HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
    MCNEMAR_NULL_HYPOTHESIS_TEXT,
    SYMMETRY_NULL_HYPOTHESIS_TEXT,
    WARNING_BATCH_TRUNCATION_DEPENDENT,
    WARNING_EXPLORATORY_ASSET_MISMATCH,
    WARNING_EXPLORATORY_ASSET_UNVERIFIED,
    WARNING_EXPLORATORY_INCOMPLETE_BATCH,
    WARNING_EXPLORATORY_PVALUES_UNADJUSTED,
    WARNING_EXPLORATORY_TIER_ABLATION,
    WARNING_INCREASED_BUDGET_RERUN,
    WARNING_MC_EXPLORATORY_ONLY,
    WARNING_REPLICATIONS_EXCEED_EXACT_LIMIT,
)
from fireline.optimization.ranking import (
    _exact_mcnemar_pvalue,
    _exact_sign_flip_pvalue,
    _holm_step_down,
)

# ---------------------------------------------------------------------------
# Synthetic batch builders (zero rollout overhead, strict contract compliance)
# ---------------------------------------------------------------------------

_BASE_ASSET_DIGEST = "assets_0123456789abcdef"


def _make_metrics(
    *,
    ignited_ha: float = 10.0,
    burned_ha: float = 2.0,
    active_ha: float = 1.0,
    contained: bool = True,
    containment_time_min: float | None = 30.0,
    asset_enabled: bool = True,
    crit_sum: float = 0.0,
    asset_cnt: int = 0,
    cost_enabled: bool = True,
    capacity: float = 5.0,
    travel_m: float = 100.0,
    fuel_kg: float | None = 50.0,
    horizon_steps: int = 12,
    step_minutes: int = 10,
    start_step: int = 0,
    containment_status: ContainmentStatus | None = None,
) -> RolloutMetricRecord:
    has_asset = asset_enabled
    c_digest = _BASE_ASSET_DIGEST if has_asset else None
    c_prov = "SYNTHETIC" if has_asset else "UNAVAILABLE"
    ctx = ComparisonContext(
        checkpoint_digest="ckpt_test",
        grid_identity="grid_test",
        start_step=start_step,
        evaluation_horizon_steps=horizon_steps,
        causal_mode=CausalMode.CAUSAL_ONLY,
        asset_catalogue_digest=c_digest,
        asset_provenance_kind=c_prov,
        forbid_synthetic_assets=False,
    )
    if containment_status is not None:
        c_stat = containment_status
        c_time = containment_time_min if c_stat == ContainmentStatus.CONTAINED_WITHIN_HORIZON else None
    elif contained:
        c_stat = ContainmentStatus.CONTAINED_WITHIN_HORIZON
        c_time = 30.0 if containment_time_min is None else containment_time_min
    else:
        c_stat = ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON
        c_time = None
    exec_steps = 0 if c_stat == ContainmentStatus.NO_ROLLOUT_EXECUTED else horizon_steps
    new_ids = tuple(f"A{i}" for i in range(asset_cnt)) if has_asset else None
    return RolloutMetricRecord(
        rollout_new_ignited_cells=10,
        rollout_new_ignited_area_ha=ignited_ha,
        rollout_new_burned_cells=2,
        rollout_new_burned_area_ha=burned_ha,
        final_active_burning_cells=1,
        final_active_burning_area_ha=active_ha,
        final_burned_cells=2,
        final_suppressed_cells=1,
        final_cumulative_affected_cells=4,
        final_cumulative_affected_area_ha=4.0,
        rollout_fuel_consumed_mass_kg=fuel_kg,
        rollout_capacity_consumed_units=capacity if cost_enabled else None,
        rollout_travel_distance_m=travel_m if cost_enabled else None,
        asset_exposure_status=(
            AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
            if has_asset
            else AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE
        ),
        asset_tier_enabled=has_asset,
        pre_checkpoint_exposed_asset_ids=() if has_asset else None,
        end_exposed_asset_ids=new_ids,
        newly_exposed_asset_ids=new_ids,
        rollout_new_exposed_assets_count=asset_cnt if has_asset else None,
        rollout_new_exposed_criticality_sum=crit_sum if has_asset else None,
        contains_synthetic_assets=has_asset,
        verified_real_world_assets=False,
        containment_status=c_stat,
        containment_time_minutes=c_time,
        containment_is_causal_only=True,
        start_step=start_step,
        end_step=start_step + exec_steps,
        start_elapsed_minutes=start_step * step_minutes,
        end_elapsed_minutes=(start_step + exec_steps) * step_minutes,
        rollout_steps_executed=exec_steps,
        evaluation_horizon_steps=horizon_steps,
        early_stop_enabled=True,
        completion_reason=(
            CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
            if c_stat == ContainmentStatus.CONTAINED_WITHIN_HORIZON
            else CompletionReason.HORIZON_REACHED
        ),
        causal_mode=CausalMode.CAUSAL_ONLY,
        grid_cell_area_ha=1.0,
        grid_cell_area_m2=10_000.0,
        agents_enabled=cost_enabled,
        cost_tier_enabled=cost_enabled,
        comparison_context=ctx,
    )


def _make_cand_rec(
    cid: str,
    metrics_list: list[RolloutMetricRecord],
    *,
    seeds: tuple[int | None, ...],
    anchor_roles: tuple[str, ...] = (),
    status: CandidateEvaluationStatus = CandidateEvaluationStatus.EVALUATED,
    sig_col: int = 0,
    horizon_steps: int = 12,
    tactical_sig: tuple[tuple[str, tuple[int, int]], ...] | None = None,
) -> CandidateEvaluationRecord:
    sig = ((cid, (0, sig_col), (0, sig_col), ((0, sig_col),)),)
    cat = (
        CandidateCategory.ANCHOR_NO_NEW_DISPATCH
        if "no_new_dispatch" in anchor_roles
        else (
            CandidateCategory.ANCHOR_NEAREST_FEASIBLE
            if "nearest_feasible" in anchor_roles
            else CandidateCategory.EXACT_ENUMERATED
        )
    )
    if status in (
        CandidateEvaluationStatus.REJECTED_INFEASIBLE,
        CandidateEvaluationStatus.EVALUATION_ERROR,
        CandidateEvaluationStatus.NOT_EVALUATED_BUDGET,
    ):
        reps: tuple[ReplicationEvaluationRecord, ...] = ()
        ex_steps: tuple[int, ...] = ()
    else:
        reps = tuple(
            ReplicationEvaluationRecord(
                replication_index=i,
                rollout_seed=seeds[i],
                effective_crn_seed=seeds[i],
                outcome=None,  # type: ignore[arg-type]
                metrics=m,
                comparison_context=m.comparison_context,
                wall_time_ms=1.0,
            )
            for i, m in enumerate(metrics_list)
        )
        ex_steps = tuple(m.rollout_steps_executed for m in metrics_list)
    return CandidateEvaluationRecord(
        candidate_id=cid,
        canonical_signature=sig,
        tactical_signature=tactical_sig if tactical_sig is not None else ((cid, (0, sig_col)),),
        category=cat,
        secondary_categories=(),
        is_mandatory_anchor=bool(anchor_roles),
        mandatory_anchor_roles=anchor_roles,
        status=status,
        requested_horizon_steps=horizon_steps,
        executed_steps_per_replication=ex_steps,
        rollout_replication_seeds=seeds,
        replications=reps,
        elapsed_wall_time_ms=float(len(reps)),
        error_type="InjectedError" if status == CandidateEvaluationStatus.EVALUATION_ERROR else None,
        error_message="injected" if status == CandidateEvaluationStatus.EVALUATION_ERROR else None,
    )


def _make_batch(
    records: list[CandidateEvaluationRecord],
    *,
    seeds: tuple[int | None, ...],
    crn_mode: str = "VERIFIED_CELLWISE_STEP_INDEXED_CRN",
    asset_enabled: bool = True,
    anchor_ids: dict[str, str] | None = None,
    asset_match: bool | None = True,
    gen_asset_digest: str | None = "__DEFAULT__",
    gen_asset_prov: str | None = "__DEFAULT__",
    budget_truncated: bool = False,
    total_input: int | None = None,
    warnings: tuple[str, ...] = (),
    limitations: tuple[str, ...] = ("src_lim_1",),
    horizon_steps: int = 12,
    batch_complete_override: bool | None = None,
    counter_overrides: dict[str, int] | None = None,
    anchor_status_override: dict[str, CandidateEvaluationStatus] | None = None,
) -> EvaluationBatchResult:
    c_dig = _BASE_ASSET_DIGEST if asset_enabled else None
    c_prov = "SYNTHETIC" if asset_enabled else "UNAVAILABLE"
    dctx = DecisionContextIdentity(
        legacy_checkpoint_digest="ckpt_test",
        full_checkpoint_state_digest="ckptfull_test",
        dataset_identity="ds_test",
        grid_identity="grid_test",
        asset_catalogue_digest=c_dig,
        asset_provenance_kind=c_prov,
        forbid_synthetic_assets=False,
        start_step=0,
        rollout_horizon_steps=horizon_steps,
        causal_mode=CausalMode.CAUSAL_ONLY,
        step_indexed_crn=(crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN"),
        spread_model_name="test_model",
        follow_on_policy_name="nearest_feasible",
        follow_on_dispatch_digest="dcfg_test",
        rollout_seeds=seeds,
    )
    if anchor_ids is None:
        anchor_ids = {"no_new_dispatch": "no_new_dispatch", "nearest_feasible": "nearest_feasible"}
    rec_by_cid = {r.candidate_id: r for r in records}
    if anchor_status_override is not None:
        a_status = anchor_status_override
    else:
        a_status = {
            role: (
                rec_by_cid[aid].status
                if aid in rec_by_cid
                else CandidateEvaluationStatus.NOT_EVALUATED_BUDGET
            )
            for role, aid in anchor_ids.items()
        }
    eval_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.EVALUATED)
    inc_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.INCOMPLETE)
    skip_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.NOT_EVALUATED_BUDGET)
    fail_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.EVALUATION_ERROR)
    rej_cnt = sum(1 for r in records if r.status == CandidateEvaluationStatus.REJECTED_INFEASIBLE)
    tot_in = len(records) if total_input is None else total_input
    anchors_ok = all(
        a_status.get(role) == CandidateEvaluationStatus.EVALUATED
        for role in ("no_new_dispatch", "nearest_feasible")
    )
    bc = (
        (not budget_truncated)
        and anchors_ok
        and len(records) == tot_in
        and inc_cnt == 0
        and skip_cnt == 0
        and fail_cnt == 0
        and rej_cnt == 0
    )
    if batch_complete_override is not None:
        bc = batch_complete_override
    counts = {
        "evaluated_candidates_count": eval_cnt,
        "incomplete_candidates_count": inc_cnt,
        "skipped_budget_candidates_count": skip_cnt,
        "failed_candidates_count": fail_cnt,
        "rejected_candidates_count": rej_cnt,
    }
    if counter_overrides:
        counts.update(counter_overrides)
    if asset_match is None:
        g_dig = None if gen_asset_digest == "__DEFAULT__" else gen_asset_digest
        g_prov = None if gen_asset_prov == "__DEFAULT__" else gen_asset_prov
    elif asset_match is True:
        g_dig = c_dig if gen_asset_digest == "__DEFAULT__" else gen_asset_digest
        g_prov = c_prov if gen_asset_prov == "__DEFAULT__" else gen_asset_prov
    else:
        g_dig = "assets_other0000000000" if gen_asset_digest == "__DEFAULT__" else gen_asset_digest
        g_prov = "SYNTHETIC" if gen_asset_prov == "__DEFAULT__" else gen_asset_prov
    return EvaluationBatchResult(
        decision_context=dctx,
        records=tuple(records),
        mandatory_anchor_status=a_status,
        mandatory_anchor_candidate_ids=anchor_ids,
        follow_on_policy_name="nearest_feasible",
        spread_model_name="test_model",
        spread_model_crn_mode=crn_mode,
        requested_horizon_steps=horizon_steps,
        total_candidates_input=tot_in,
        total_rollout_calls_executed=eval_cnt * len(seeds),
        max_total_rollout_calls=10_000,
        total_wall_time_ms=10.0,
        max_wall_time_seconds=60.0,
        budget_truncated=budget_truncated,
        batch_complete=bc,
        generation_asset_catalogue_digest=g_dig,
        generation_asset_provenance_kind=g_prov,
        asset_catalogue_matches_generation=asset_match,
        warnings=warnings,
        limitations=limitations,
        **counts,
    )


def _standard_three_candidates(
    seeds: tuple[int | None, ...],
    *,
    asset_enabled: bool = True,
    cost_enabled: bool = True,
) -> list[CandidateEvaluationRecord]:
    r = len(seeds)
    base_ms = [_make_metrics(asset_enabled=asset_enabled, cost_enabled=cost_enabled) for _ in range(r)]
    no_ms = [_make_metrics(ignited_ha=15.0, asset_enabled=asset_enabled, cost_enabled=cost_enabled) for _ in range(r)]
    ch_ms = [_make_metrics(ignited_ha=8.0, asset_enabled=asset_enabled, cost_enabled=cost_enabled) for _ in range(r)]
    return [
        _make_cand_rec("no_new_dispatch", no_ms, seeds=seeds, anchor_roles=("no_new_dispatch",), sig_col=0),
        _make_cand_rec("nearest_feasible", base_ms, seeds=seeds, anchor_roles=("nearest_feasible",), sig_col=1),
        _make_cand_rec("chal_1", ch_ms, seeds=seeds, sig_col=2),
    ]


# ---------------------------------------------------------------------------
# T1 — Pre-specified candidate-by-metric Holm family & anti-post-selection
# ---------------------------------------------------------------------------


def test_t1_prespecified_family_cardinality_anti_post_selection_and_mixed_direction() -> None:
    seeds = tuple(range(8))
    # Cardinalities: 8m, 6m, 4m with m=2 challengers.
    for asset_en, cost_en, exp_m in ((True, True, 8), (True, False, 6), (False, True, 6), (False, False, 4)):
        recs = _standard_three_candidates(seeds, asset_enabled=asset_en, cost_enabled=cost_en)
        batch = _make_batch(recs, seeds=seeds, asset_enabled=asset_en)
        res = rank_evaluated_candidates(batch)
        assert res.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED
        assert res.prespecified_family_cardinality == 2 * exp_m
        assert res.confirmatory_family_cardinality == 2 * exp_m
        assert len(res.metric_hypotheses) == 2 * exp_m

    # Anti-post-selection trap: K=16, 8 same-sign nonzero k_j => exact p = 1/128 (2/256).
    # Holm step-1 adjusted = 16 * 1/128 = 1/8 = 0.125 > 1/20 (no rejection).
    base_ms = [_make_metrics(ignited_ha=10.0) for _ in range(8)]
    no_ms = [_make_metrics(ignited_ha=10.0) for _ in range(8)]
    ch_ms = [_make_metrics(ignited_ha=9.0 - 0.1 * i) for i in range(8)]
    batch = _make_batch(
        [
            _make_cand_rec("no_new_dispatch", no_ms, seeds=seeds, anchor_roles=("no_new_dispatch",), sig_col=0),
            _make_cand_rec("nearest_feasible", base_ms, seeds=seeds, anchor_roles=("nearest_feasible",), sig_col=1),
            _make_cand_rec("chal_1", ch_ms, seeds=seeds, sig_col=2),
        ],
        seeds=seeds,
    )
    res = rank_evaluated_candidates(batch)
    h_ign = next(h for h in res.metric_hypotheses if h.candidate_id == "chal_1" and h.metric_name == "new_ignited_area_ha")
    assert h_ign.exact_pvalue == Fraction(1, 128)
    assert h_ign.holm_adjusted_pvalue == Fraction(1, 8)
    assert h_ign.holm_rejected_null is False
    assert h_ign.evidence_classification == MetricEvidenceClassification.NO_HOLM_REJECTION_OF_SYMMETRY_NULL
    # Tied hypotheses stay in family with trivial canonical (1, 1).
    h_tied = next(h for h in res.metric_hypotheses if h.candidate_id == "no_new_dispatch" and h.metric_name == "new_ignited_area_ha")
    assert h_tied.p_value_method == PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL
    assert (h_tied.exact_pvalue_numerator, h_tied.exact_pvalue_denominator) == (1, 1)

    # Mixed direction on one challenger: R=12, K=8 (shared anchors => 1 challenger).
    seeds12 = tuple(range(12))
    base12 = [_make_metrics(ignited_ha=10.0, travel_m=100.0) for _ in range(12)]
    ch12 = [_make_metrics(ignited_ha=9.0 - 0.01 * i, travel_m=110.0 + i) for i in range(12)]
    batch_mix = _make_batch(
        [
            _make_cand_rec("shared_anchor", base12, seeds=seeds12, anchor_roles=("no_new_dispatch", "nearest_feasible"), sig_col=0),
            _make_cand_rec("chal_mix", ch12, seeds=seeds12, sig_col=1),
        ],
        seeds=seeds12,
        anchor_ids={"no_new_dispatch": "shared_anchor", "nearest_feasible": "shared_anchor"},
    )
    res_mix = rank_evaluated_candidates(batch_mix)
    assert res_mix.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED
    assert res_mix.prespecified_family_cardinality == 8
    hm_ign = next(h for h in res_mix.metric_hypotheses if h.metric_name == "new_ignited_area_ha")
    hm_trv = next(h for h in res_mix.metric_hypotheses if h.metric_name == "travel_distance_m")
    assert hm_ign.exact_pvalue == Fraction(1, 2048)
    assert hm_ign.holm_adjusted_pvalue == Fraction(8, 2048)
    assert hm_ign.holm_rejected_null is True
    assert hm_ign.evidence_classification == MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE
    assert hm_trv.holm_rejected_null is True
    assert hm_trv.evidence_classification == MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE
    ch_rank = next(rr for rr in res_mix.ranked_candidates if rr.candidate_id == "chal_mix")
    assert ch_rank.baseline_comparison.holm_rejected_metrics_quantized_sum_negative == ("new_ignited_area_ha",)
    assert ch_rank.baseline_comparison.holm_rejected_metrics_quantized_sum_positive == ("travel_distance_m",)


# ---------------------------------------------------------------------------
# T2 — Deferred conservative winner policy
# ---------------------------------------------------------------------------


def test_t2_conservative_winner_policy_fails_closed() -> None:
    with pytest.raises(DeferredWinnerPolicyError, match="equivalence/non-inferiority margins"):
        RankingConfig(winner_selection_policy=WinnerSelectionPolicy.CONSERVATIVE_REQUIRE_SIGNIFICANCE)


# ---------------------------------------------------------------------------
# T3 — Asset identity tri-state fail-closed & exploratory watermarks
# ---------------------------------------------------------------------------


def test_t3_asset_identity_tristate_and_confirmatory_suppression() -> None:
    seeds = (1, 2, 3)
    recs = _standard_three_candidates(seeds)
    # Manual batch defaults to None (unverified).
    b_none = _make_batch(recs, seeds=seeds, asset_match=None)
    assert b_none.asset_catalogue_matches_generation is None
    with pytest.raises(AssetCatalogueMismatchRankingError):
        rank_evaluated_candidates(b_none)

    # Forged True with mismatched generation metadata raises in __post_init__.
    with pytest.raises(ValueError, match="contradicts"):
        _make_batch(recs, seeds=seeds, asset_match=True, gen_asset_digest="assets_wrong00000000")
    with pytest.raises(TypeError, match="bool or None"):
        _make_batch(recs, seeds=seeds, asset_match=1)  # type: ignore[arg-type]

    b_false = _make_batch(recs, seeds=seeds, asset_match=False)
    with pytest.raises(AssetCatalogueMismatchRankingError):
        rank_evaluated_candidates(b_false)

    cfg_exp = RankingConfig(allow_exploratory_asset_catalogue_mismatch=True)
    r_none = rank_evaluated_candidates(b_none, cfg_exp)
    r_false = rank_evaluated_candidates(b_false, cfg_exp)
    for res, exp_warn in (
        (r_none, WARNING_EXPLORATORY_ASSET_UNVERIFIED),
        (r_false, WARNING_EXPLORATORY_ASSET_MISMATCH),
    ):
        assert res.official_ranking_eligible is False
        assert res.official_winner_candidate_id is None
        assert res.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED
        assert ConfirmatorySuppressionReason.ASSET_IDENTITY_NOT_VERIFIED_MATCH in res.confirmatory_suppression_reasons
        assert res.confirmatory_family_cardinality is None
        assert res.prespecified_family_cardinality == 16  # D3: suppression does not erase prespecified K!
        assert exp_warn in res.warnings
        assert all(h.holm_adjusted_pvalue_numerator is None for h in res.metric_hypotheses)


# ---------------------------------------------------------------------------
# T4 — Objective-tier override eligibility & non-zero missingness
# ---------------------------------------------------------------------------


def test_t4_objective_tier_overrides_and_non_zero_missingness() -> None:
    seeds = (1, 2, 3)
    recs_av = _standard_three_candidates(seeds, asset_enabled=True, cost_enabled=True)
    batch_av = _make_batch(recs_av, seeds=seeds, asset_enabled=True)

    # Disabling an available tier forces exploratory & suppresses Holm (keeps raw summaries intact).
    r_ab_asset = rank_evaluated_candidates(batch_av, RankingConfig(include_asset_tier=False))
    assert r_ab_asset.tier_ablation_override_active is True
    assert r_ab_asset.official_ranking_eligible is False
    assert r_ab_asset.official_winner_candidate_id is None
    assert "AVAILABLE_ASSET_TIER_DISABLED_BY_OVERRIDE" in r_ab_asset.official_ineligibility_reasons
    assert WARNING_EXPLORATORY_TIER_ABLATION in r_ab_asset.warnings
    assert ConfirmatorySuppressionReason.AVAILABLE_OBJECTIVE_TIER_DISABLED_BY_OVERRIDE in r_ab_asset.confirmatory_suppression_reasons
    assert r_ab_asset.prespecified_family_cardinality == 12
    assert r_ab_asset.confirmatory_family_cardinality is None
    assert r_ab_asset.ranked_candidates[0].statistical_summary.new_exposed_criticality_sum is not None

    r_ab_cost = rank_evaluated_candidates(batch_av, RankingConfig(include_cost_tier=False))
    assert r_ab_cost.official_ranking_eligible is False
    assert "AVAILABLE_COST_TIER_DISABLED_BY_OVERRIDE" in r_ab_cost.official_ineligibility_reasons

    # Requesting an unavailable tier fails closed.
    recs_no = _standard_three_candidates(seeds, asset_enabled=False, cost_enabled=False)
    batch_no = _make_batch(recs_no, seeds=seeds, asset_enabled=False)
    with pytest.raises(ValueError, match="include_asset_tier=True"):
        rank_evaluated_candidates(batch_no, RankingConfig(include_asset_tier=True))
    with pytest.raises(ValueError, match="include_cost_tier=True"):
        rank_evaluated_candidates(batch_no, RankingConfig(include_cost_tier=True))

    # Native unavailable tiers stay official and confirmatory (|M_obj| = 4).
    r_no = rank_evaluated_candidates(batch_no)
    assert r_no.official_ranking_eligible is True
    assert r_no.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED
    assert r_no.prespecified_family_cardinality == 8
    assert r_no.ranked_candidates[0].statistical_summary.new_exposed_criticality_sum is None
    assert r_no.ranked_candidates[0].statistical_summary.capacity_consumed_units is None


# ---------------------------------------------------------------------------
# T5 — Sign-flip symmetry, resolution, IEEE-754 dust, & Clopper-Pearson
# ---------------------------------------------------------------------------


def test_t5_sign_flip_resolution_dust_mean_vs_median_and_clopper_pearson() -> None:
    # R=12 with 9 tied seeds -> n_eff=3, min_attainable_pvalue = 1/4, 8 sign vectors.
    seeds12 = tuple(range(12))
    base12 = [_make_metrics(ignited_ha=10.0) for _ in range(12)]
    ch12 = [_make_metrics(ignited_ha=9.0 if i < 3 else 10.0) for i in range(12)]
    res = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", base12, seeds=seeds12, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", ch12, seeds=seeds12, sig_col=1),
            ],
            seeds=seeds12,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    h = next(x for x in res.metric_hypotheses if x.metric_name == "new_ignited_area_ha")
    assert h.effective_nonzero_pair_count == 3
    assert h.min_attainable_pvalue == Fraction(1, 4)
    assert h.exact_enumeration_sign_vectors == 8
    assert h.exact_pvalue == Fraction(1, 4)

    # IEEE-754 dust deadzoned to n_eff=0.
    seeds3 = (1, 2, 3)
    b_dust = [_make_metrics(ignited_ha=0.3) for _ in range(3)]
    c_dust = [_make_metrics(ignited_ha=0.1 + 0.2) for _ in range(3)]
    r_dust = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", b_dust, seeds=seeds3, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c_dust, seeds=seeds3, sig_col=1),
            ],
            seeds=seeds3,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    hd = next(x for x in r_dust.metric_hypotheses if x.metric_name == "new_ignited_area_ha")
    assert hd.effective_nonzero_pair_count == 0
    assert hd.exact_pvalue == Fraction(1, 1)
    assert hd.p_value_method == PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL
    ign_s = next(rr for rr in r_dust.ranked_candidates if rr.candidate_id == "s").statistical_summary.new_ignited_area_ha
    assert ign_s.min_value == ign_s.mean == ign_s.max_value == 0.3
    assert ign_s.std_sample == 0.0

    # Mean-vs-median divergence: 7 wins of -1 ha, 1 tail loss of +50 ha.
    seeds8 = tuple(range(8))
    b_mm = [_make_metrics(ignited_ha=10.0) for _ in range(8)]
    c_mm = [_make_metrics(ignited_ha=9.0 if i < 7 else 60.0) for i in range(8)]
    r_mm = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", b_mm, seeds=seeds8, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c_mm, seeds=seeds8, sig_col=1),
            ],
            seeds=seeds8,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    hm = next(x for x in r_mm.metric_hypotheses if x.metric_name == "new_ignited_area_ha")
    assert hm.exact_pvalue == Fraction(1, 1)  # +43 dominated by huge single weight 50
    assert hm.empirical_mean_delta == pytest.approx(5.375)
    c_rec = next(rr for rr in r_mm.ranked_candidates if rr.candidate_id == "c")
    assert c_rec.baseline_comparison.paired_metrics["new_ignited_area_ha"].exact_sign_pvalue == pytest.approx(18 / 256)
    assert c_rec.objective_rank == 2  # worse on empirical mean

    # R=1 all-None dispersion/CIs/p-values.
    r1 = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", [_make_metrics()], seeds=(1,), anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", [_make_metrics(ignited_ha=8.0)], seeds=(1,), sig_col=1),
            ],
            seeds=(1,),
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    s1 = r1.ranked_candidates[0].statistical_summary.new_ignited_area_ha
    assert s1.std_sample is None and s1.ci95_low is None and s1.ci95_high is None
    assert r1.ranked_candidates[0].statistical_summary.containment.containment_rate_ci_low is None

    # Clopper-Pearson boundary and interior checks.
    seeds6 = tuple(range(6))
    for k_cont in (0, 3, 6):
        ms = [_make_metrics(contained=(i < k_cont)) for i in range(6)]
        rcp = rank_evaluated_candidates(
            _make_batch(
                [
                    _make_cand_rec("s", ms, seeds=seeds6, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                ],
                seeds=seeds6,
                anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
            )
        )
        cs = rcp.ranked_candidates[0].statistical_summary.containment
        exp_lo = 0.0 if k_cont == 0 else float(scipy_beta.ppf(0.025, k_cont, 7 - k_cont))
        exp_hi = 1.0 if k_cont == 6 else float(scipy_beta.ppf(0.975, k_cont + 1, 6 - k_cont))
        assert cs.containment_rate_ci_low == pytest.approx(exp_lo, abs=1e-12)
        assert cs.containment_rate_ci_high == pytest.approx(exp_hi, abs=1e-12)


# ---------------------------------------------------------------------------
# T6 — All-seed right-censored restricted time vs conditional time
# ---------------------------------------------------------------------------


def test_t6_disjoint_contained_seeds_restricted_vs_conditional_time() -> None:
    seeds = tuple(range(6))
    base_ms = [_make_metrics(contained=(i < 3), containment_time_min=20.0) for i in range(6)]
    chal_ms = [_make_metrics(contained=(i >= 3), containment_time_min=40.0) for i in range(6)]
    res = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", base_ms, seeds=seeds, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", chal_ms, seeds=seeds, sig_col=1),
            ],
            seeds=seeds,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    c_rr = next(rr for rr in res.ranked_candidates if rr.candidate_id == "c")
    cc = c_rr.baseline_comparison.containment_comparison
    assert cc.concordant_both_contained == 0
    assert cc.jointly_contained_time_delta is None
    assert cc.restricted_containment_time_delta.sample_size == 6
    assert c_rr.statistical_summary.containment.unconditional_containment_time_mean_minutes is None
    assert c_rr.statistical_summary.containment.conditional_containment_time_summary is not None
    assert c_rr.statistical_summary.containment.conditional_containment_time_summary.mean == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# T7 — Pure objective ties, R=1 bit-for-bit equivalence, fuel exclusion
# ---------------------------------------------------------------------------


def test_t7_pure_ties_r1_equivalence_and_fuel_exclusion() -> None:
    with pytest.raises(ValueError, match="strictly > 0"):
        RankingConfig(float_tol=0.0)
    with pytest.raises(ValueError, match=">= 0.0|strictly > 0"):
        RankingConfig(float_tol=-1e-9)

    m_same = _make_metrics(ignited_ha=10.0, fuel_kg=10.0)
    m_fuel = _make_metrics(ignited_ha=10.0, fuel_kg=9999.0)
    # 1-unit vs 3-unit tactical signatures with identical 5-tier tuples tie at rank 1.
    r_tie = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("no_new_dispatch", [_make_metrics(ignited_ha=20.0)], seeds=(1,), anchor_roles=("no_new_dispatch",), sig_col=0),
                _make_cand_rec("nearest_feasible", [m_same], seeds=(1,), anchor_roles=("nearest_feasible",), sig_col=1, tactical_sig=(("U1", (0, 1)),)),
                _make_cand_rec("three_unit", [m_fuel], seeds=(1,), sig_col=2, tactical_sig=(("U1", (0, 1)), ("U2", (0, 2)), ("U3", (0, 3)))),
            ],
            seeds=(1,),
        )
    )
    assert set(r_tie.best_objective_candidate_ids) == {"nearest_feasible", "three_unit"}
    assert r_tie.official_winner_candidate_id == "nearest_feasible"
    assert r_tie.winner_resolved_from_objective_tie is True
    for rr in r_tie.ranked_candidates:
        if rr.candidate_id in ("nearest_feasible", "three_unit"):
            assert rr.objective_rank == 1

    # R=1 exact tuple equivalence with Phase 7.2.1 LexicographicObjectiveKey.
    for m_case in (
        _make_metrics(contained=True, containment_time_min=40.0, asset_enabled=True, cost_enabled=True),
        _make_metrics(contained=False, containment_time_min=None, asset_enabled=False, cost_enabled=False),
    ):
        lex_key = build_lexicographic_objective_key(m_case)
        rr = rank_evaluated_candidates(
            _make_batch(
                [_make_cand_rec("s", [m_case], seeds=(1,), anchor_roles=("no_new_dispatch", "nearest_feasible"))],
                seeds=(1,),
                asset_enabled=m_case.asset_tier_enabled,
                anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
            )
        )
        agg_key = rr.ranked_candidates[0].aggregate_objective_key
        for q in (None, 0.0, 1e-9, 1e-3):
            assert agg_key.as_comparison_tuple(float_tol=q) == lex_key.as_comparison_tuple(float_tol=q)


# ---------------------------------------------------------------------------
# T8 — Incomplete statuses, anchors, seed alignment, & 64×64 end-to-end
# ---------------------------------------------------------------------------


def test_t8_incomplete_statuses_anchors_seeds_and_64x64_pipeline() -> None:
    seeds = (1, 2, 3)
    for bad_status, exp_reason in (
        (CandidateEvaluationStatus.NOT_EVALUATED_BUDGET, BatchIncompletenessReason.CANDIDATE_NOT_EVALUATED_BUDGET),
        (CandidateEvaluationStatus.INCOMPLETE, BatchIncompletenessReason.CANDIDATE_INCOMPLETE),
        (CandidateEvaluationStatus.EVALUATION_ERROR, BatchIncompletenessReason.CANDIDATE_EVALUATION_ERROR),
        (CandidateEvaluationStatus.REJECTED_INFEASIBLE, BatchIncompletenessReason.CANDIDATE_REJECTED_INFEASIBLE),
    ):
        recs = _standard_three_candidates(seeds)
        recs.append(
            _make_cand_rec(
                "bad_c",
                [_make_metrics(containment_status=ContainmentStatus.NOT_DETERMINABLE) for _ in range(3)],
                seeds=seeds,
                status=bad_status,
                sig_col=3,
            )
        )
        batch = _make_batch(recs, seeds=seeds, budget_truncated=(bad_status == CandidateEvaluationStatus.NOT_EVALUATED_BUDGET))
        with pytest.raises(IncompleteBatchRankingError):
            rank_evaluated_candidates(batch)
        res = rank_evaluated_candidates(batch, RankingConfig(require_complete_batch=False))
        assert res.batch_completeness == RankingCompletenessStatus.INCOMPLETE
        assert exp_reason in res.batch_incompleteness_reasons
        assert res.official_ranking_eligible is False
        assert res.official_winner_candidate_id is None
        assert res.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED
        assert ConfirmatorySuppressionReason.BATCH_INCOMPLETE in res.confirmatory_suppression_reasons
        assert len(res.ranked_candidates) == 3  # exploratory rank present on survivors
        assert len(res.excluded_candidates) == 1

    # Non-EVALUATED mandatory anchor raises MandatoryBaselineRankingError.
    recs_bad_anc = _standard_three_candidates(seeds)
    recs_bad_anc[1] = _make_cand_rec("nearest_feasible", [], seeds=seeds, anchor_roles=("nearest_feasible",), status=CandidateEvaluationStatus.EVALUATION_ERROR, sig_col=1)
    with pytest.raises(MandatoryBaselineRankingError):
        rank_evaluated_candidates(_make_batch(recs_bad_anc, seeds=seeds), RankingConfig(require_complete_batch=False))

    # Misaligned CRN seeds raise ValueError.
    recs_mis = _standard_three_candidates(seeds)
    recs_mis[2] = _make_cand_rec("chal_1", [_make_metrics() for _ in range(3)], seeds=(1, 2, 99), sig_col=2)
    with pytest.raises(ValueError, match="rollout_replication_seeds"):
        rank_evaluated_candidates(_make_batch(recs_mis, seeds=seeds))

    # Full 64×64 offline pipeline determinism & permutation invariance.
    rows = cols = 64
    grid = GridSpec(
        rows=rows, cols=cols, cell_size_m=100.0, crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, 6400.0), step_minutes=10, horizon_steps=10,
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="t8_64", units="u")
    wdf = pd.DataFrame({
        "step": list(range(10)), "elapsed_minutes": [s * 10 for s in range(10)],
        "wind_speed_m_s": [1.0] * 10, "wind_direction_from_deg": [270.0] * 10,
        "temperature_c": [28.0] * 10, "relative_humidity_pct": [35.0] * 10,
        "precipitation_mm_per_10min": [0.0] * 10, "provenance": ["SYN"] * 10,
    })
    ds = FirelineDataset(
        dataset_name="t8_64", dataset_status="SYNTHETIC_TEST_ONLY", grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1000.0, np.float32), "m", prov),
            "landcover_code": Layer2D("landcover_code", np.full((rows, cols), 30, np.uint8), "code", prov),
            "burnable_mask": Layer2D("burnable_mask", np.ones((rows, cols), np.uint8), "bool", prov),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 1.5, np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, np.float32), "%", prov),
        },
        weather=WeatherSeries(wdf, 10, prov),
        units=(UnitSpec("U1", 28, 28, 5.0, 100.0, 2.0, 5.0), UnitSpec("U2", 34, 34, 5.0, 100.0, 2.0, 5.0)),
    )
    ck = capture_simulation_checkpoint(
        ds, at_step=0, boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=(IgnitionEvent("F1", 30, 31, 0), IgnitionEvent("F2", 33, 32, 0)),
        config=SimulationConfig(horizon_steps=10, seed=7, enable_agents=True, early_stop=True),
        spread_model=StochasticNeighborBaselineSpread(0.25), step_indexed_crn=True,
        agent_config=AgentSystemConfig(),
    )
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=4))
    batch64 = evaluate_candidates(ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=3, rollout_seeds=(11, 22, 33), max_total_rollout_calls=20))
    res_a = rank_evaluated_candidates(batch64)
    batch64_rev = replace(batch64, records=tuple(reversed(batch64.records)))
    res_b = rank_evaluated_candidates(batch64_rev)
    assert res_a.official_winner_candidate_id == res_b.official_winner_candidate_id
    assert [r.candidate_id for r in res_a.ranked_candidates] == [r.candidate_id for r in res_b.ranked_candidates]
    assert [h.hypothesis_id for h in res_a.metric_hypotheses] == [h.hypothesis_id for h in res_b.metric_hypotheses]
    assert isinstance(res_a.diagnostics, MappingProxyType)


# ---------------------------------------------------------------------------
# T9 — Incomplete-batch integrity & zero Holm calls on survivors
# ---------------------------------------------------------------------------


def test_t9_incomplete_batch_integrity_and_survivor_pvalues() -> None:
    seeds = tuple(range(6))
    recs_full = _standard_three_candidates(seeds)
    # Add a 4th strong-effect challenger that gets dropped by budget truncation.
    ch_strong = _make_cand_rec("chal_strong", [_make_metrics(ignited_ha=1.0) for _ in range(6)], seeds=seeds, sig_col=3)
    recs_full.append(ch_strong)
    res_full = rank_evaluated_candidates(_make_batch(recs_full, seeds=seeds))

    recs_trunc = list(recs_full[:3]) + [
        _make_cand_rec("chal_strong", [], seeds=seeds, status=CandidateEvaluationStatus.NOT_EVALUATED_BUDGET, sig_col=3)
    ]
    b_trunc = _make_batch(recs_trunc, seeds=seeds, budget_truncated=True)

    with patch("fireline.optimization.ranking._holm_step_down") as mock_holm:
        res_trunc = rank_evaluated_candidates(b_trunc, RankingConfig(require_complete_batch=False))
        assert mock_holm.call_count == 0

    assert res_trunc.batch_completeness == RankingCompletenessStatus.INCOMPLETE
    assert BatchIncompletenessReason.BUDGET_TRUNCATED in res_trunc.batch_incompleteness_reasons
    assert BatchIncompletenessReason.CANDIDATE_NOT_EVALUATED_BUDGET in res_trunc.batch_incompleteness_reasons
    assert res_trunc.prespecified_family_cardinality is None
    assert res_trunc.confirmatory_family_cardinality is None
    assert WARNING_BATCH_TRUNCATION_DEPENDENT in res_trunc.warnings
    assert WARNING_INCREASED_BUDGET_RERUN in res_trunc.warnings
    assert WARNING_EXPLORATORY_INCOMPLETE_BATCH in res_trunc.warnings
    assert WARNING_EXPLORATORY_PVALUES_UNADJUSTED in res_trunc.warnings
    assert all(
        rr.baseline_comparison.holm_rejected_metrics_quantized_sum_negative is None
        and rr.baseline_comparison.holm_rejected_metrics_quantized_sum_positive is None
        for rr in res_trunc.ranked_candidates
    )
    assert all(h.candidate_id != "chal_strong" for h in res_trunc.metric_hypotheses)
    # Exact integer numerator/denominator on survivors match the complete batch.
    full_map = {h.hypothesis_id: h for h in res_full.metric_hypotheses}
    for h in res_trunc.metric_hypotheses:
        hf = full_map[h.hypothesis_id]
        assert h.exact_pvalue_numerator == hf.exact_pvalue_numerator
        assert h.exact_pvalue_denominator == hf.exact_pvalue_denominator
        assert h.holm_adjusted_pvalue_numerator is None
        assert h.evidence_classification == MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED


# ---------------------------------------------------------------------------
# T10 — Evidence classification semantics & quantized vs raw disagreement
# ---------------------------------------------------------------------------


def test_t10_classification_semantics_and_quantized_raw_disagreement() -> None:
    # Wrong inferential classification on wrong metric type raises.
    base_kw = dict(
        hypothesis_id="c::m", candidate_id="c", baseline_candidate_id="b",
        tier_index=2, tier_name="fire_spread", sub_tier_index=0, metric_name="new_ignited_area_ha",
        units="ha", test_procedure=HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
        null_hypothesis=SYMMETRY_NULL_HYPOTHESIS_TEXT, validity_assumptions=HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
        hypothesis_role=HypothesisRole.CONFIRMATORY_FAMILY_MEMBER, sample_size=6,
        effective_nonzero_pair_count=6, tied_or_concordant_pair_count=0,
        empirical_mean_delta=-1.0, quantization_quantum=1e-9, quantized_paired_sum=-6,
        quantized_sum_direction=-1, mcnemar_candidate_only_noncontainment_count=None,
        mcnemar_baseline_only_noncontainment_count=None, p_value_method=PValueMethod.EXACT_SIGN_FLIP_ENUMERATION,
        min_attainable_pvalue_numerator=1, min_attainable_pvalue_denominator=32, min_attainable_pvalue_display=1/32,
        raw_alpha_attainable=True, exact_pvalue_numerator=1, exact_pvalue_denominator=32, exact_pvalue_display=1/32,
        exact_enumeration_sign_vectors=64, monte_carlo_pvalue_estimate=None, monte_carlo_draws=None,
        monte_carlo_exceedance_count=None, monte_carlo_resolution=None,
        monte_carlo_exceedance_probability_ci95=None, monte_carlo_seed_material_digest=None,
        monte_carlo_generator=None, alpha=0.05, alpha_numerator=1, alpha_denominator=20,
        holm_step_index=1, holm_adjusted_pvalue_numerator=1, holm_adjusted_pvalue_denominator=32,
        holm_adjusted_pvalue_display=1/32, holm_rejected_null=True,
        holm_family_min_attainable_pvalue_numerator=1, holm_family_min_attainable_pvalue_denominator=32,
        holm_family_min_attainable_pvalue_display=1/32, holm_step1_alpha_attainable=True,
        evidence_classification=MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE,
    )
    ok_sf = CandidateMetricHypothesisResult(**base_kw)
    assert ok_sf.exact_pvalue == Fraction(1, 32)
    for bad_mcn in (
        MetricEvidenceClassification.NO_HOLM_REJECTION_OF_MCNEMAR_NULL,
        MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS,
        MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS,
    ):
        with pytest.raises(ValueError):
            replace(ok_sf, evidence_classification=bad_mcn)
    # Rejection with quantized_paired_sum == 0 rejected.
    with pytest.raises(ValueError):
        replace(ok_sf, quantized_paired_sum=0, quantized_sum_direction=0)

    mcn_kw = dict(
        **{
            **base_kw,
            "tier_index": 3, "tier_name": "containment", "metric_name": "non_containment_rate",
            "units": "proportion", "test_procedure": HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL,
            "null_hypothesis": MCNEMAR_NULL_HYPOTHESIS_TEXT, "quantization_quantum": None,
            "mcnemar_candidate_only_noncontainment_count": 0, "mcnemar_baseline_only_noncontainment_count": 6,
            "p_value_method": PValueMethod.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL, "exact_enumeration_sign_vectors": None,
            "evidence_classification": MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS,
        }
    )
    ok_mcn = CandidateMetricHypothesisResult(**mcn_kw)
    for bad_sf in (
        MetricEvidenceClassification.NO_HOLM_REJECTION_OF_SYMMETRY_NULL,
        MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE,
        MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE,
    ):
        with pytest.raises(ValueError):
            replace(ok_mcn, evidence_classification=bad_sf)

    # Quantized sum direction (-10) vs raw empirical mean delta (+0.4833) & rank WORSE disagreement!
    seeds30 = tuple(range(30))
    b_dis = [
        _make_metrics(ignited_ha=0.51 if i < 20 else 0.0, asset_enabled=False, cost_enabled=False)
        for i in range(30)
    ]
    c_dis = [
        _make_metrics(ignited_ha=1.49 if 10 <= i < 20 else 0.49, asset_enabled=False, cost_enabled=False)
        for i in range(30)
    ]
    res_dis = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", b_dis, seeds=seeds30, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c_dis, seeds=seeds30, sig_col=1),
            ],
            seeds=seeds30,
            asset_enabled=False,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        ),
        RankingConfig(float_tol=1.0, exact_enumeration_max_n=20),
    )
    h_dis = next(h for h in res_dis.metric_hypotheses if h.metric_name == "new_ignited_area_ha")
    assert h_dis.effective_nonzero_pair_count == 10
    assert h_dis.quantized_paired_sum == -10
    assert h_dis.empirical_mean_delta > 0.0
    assert h_dis.exact_pvalue == Fraction(1, 512)
    assert h_dis.holm_rejected_null is True
    assert h_dis.evidence_classification == MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE
    c_rr = next(rr for rr in res_dis.ranked_candidates if rr.candidate_id == "c")
    assert c_rr.baseline_comparison.empirical_relation == EmpiricalBaselineRelation.STOCHASTIC_EMPIRICAL_MEAN_WORSE

    # McNemar fewer candidate non-containment seeds: n_cb=0, n_bc=9 => exact_pvalue = 1/256.
    seeds9 = tuple(range(9))
    b_mcn = [_make_metrics(contained=False, asset_enabled=False, cost_enabled=False) for _ in range(9)]
    c_mcn = [_make_metrics(contained=True, containment_time_min=20.0, asset_enabled=False, cost_enabled=False) for _ in range(9)]
    r_mcn = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", b_mcn, seeds=seeds9, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c_mcn, seeds=seeds9, sig_col=1),
            ],
            seeds=seeds9,
            asset_enabled=False,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    hm = next(h for h in r_mcn.metric_hypotheses if h.metric_name == "non_containment_rate")
    assert hm.exact_pvalue == Fraction(1, 256)
    assert hm.quantized_paired_sum == -9
    assert hm.evidence_classification == MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS


# ---------------------------------------------------------------------------
# T11 — Exact enumeration & exploratory Monte Carlo procedures
# ---------------------------------------------------------------------------


def test_t11_exact_enumeration_and_exploratory_mc_procedures() -> None:
    # Brute-force cross-check for small weights.
    import itertools

    for weights in ([5], [2, 3], [1, 2, 4], [1, 1, 2, 3, 5]):
        t_obs = abs(sum(weights))
        n = len(weights)
        bf = sum(1 for s in itertools.product((-1, 1), repeat=n) if abs(sum(a * b for a, b in zip(s, weights))) >= t_obs)
        assert Fraction(*_exact_sign_flip_pvalue(weights, t_obs)) == Fraction(bf, 1 << n)

    # Boundary: n_eff == max_n -> EXACT; n_eff == max_n + 1 -> MC (exploratory only!).
    seeds4 = tuple(range(4))
    b4 = [_make_metrics(ignited_ha=10.0, asset_enabled=False, cost_enabled=False) for _ in range(4)]
    c_exact = [_make_metrics(ignited_ha=8.0 if i < 2 else 10.0, asset_enabled=False, cost_enabled=False) for i in range(4)]
    c_mc = [_make_metrics(ignited_ha=1.0 if i < 3 else 10.0, asset_enabled=False, cost_enabled=False) for i in range(4)]
    cfg_mc = RankingConfig(exact_enumeration_max_n=2, monte_carlo_draws=999, monte_carlo_master_seed=42)

    r_ex = rank_evaluated_candidates(
        _make_batch([_make_cand_rec("s", b4, seeds=seeds4, anchor_roles=("no_new_dispatch", "nearest_feasible")), _make_cand_rec("c", c_exact, seeds=seeds4, sig_col=1)], seeds=seeds4, asset_enabled=False, anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"}),
        cfg_mc,
    )
    assert next(h for h in r_ex.metric_hypotheses if h.metric_name == "new_ignited_area_ha").p_value_method == PValueMethod.EXACT_SIGN_FLIP_ENUMERATION

    r_mc = rank_evaluated_candidates(
        _make_batch([_make_cand_rec("s", b4, seeds=seeds4, anchor_roles=("no_new_dispatch", "nearest_feasible")), _make_cand_rec("c", c_mc, seeds=seeds4, sig_col=1)], seeds=seeds4, asset_enabled=False, anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"}),
        cfg_mc,
    )
    assert r_mc.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED
    assert ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS in r_mc.confirmatory_suppression_reasons
    assert WARNING_MC_EXPLORATORY_ONLY in r_mc.warnings
    assert WARNING_REPLICATIONS_EXCEED_EXACT_LIMIT in r_mc.warnings
    h_mc = next(h for h in r_mc.metric_hypotheses if h.metric_name == "new_ignited_area_ha")
    assert h_mc.p_value_method == PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE
    assert h_mc.exact_pvalue is None
    assert h_mc.monte_carlo_pvalue_estimate is not None and h_mc.monte_carlo_pvalue_estimate >= 1.0 / 1000.0
    assert h_mc.monte_carlo_resolution == 1.0 / 1000.0
    assert h_mc.min_attainable_pvalue == Fraction(1, 4)
    assert h_mc.monte_carlo_exceedance_probability_ci95 is not None
    # Reproducibility & order independence of seed digest.
    r_mc2 = rank_evaluated_candidates(
        _make_batch([_make_cand_rec("c", c_mc, seeds=seeds4, sig_col=1), _make_cand_rec("s", b4, seeds=seeds4, anchor_roles=("no_new_dispatch", "nearest_feasible"))], seeds=seeds4, asset_enabled=False, anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"}),
        cfg_mc,
    )
    h_mc2 = next(h for h in r_mc2.metric_hypotheses if h.metric_name == "new_ignited_area_ha")
    assert h_mc.monte_carlo_seed_material_digest == h_mc2.monte_carlo_seed_material_digest
    assert h_mc.monte_carlo_pvalue_estimate == h_mc2.monte_carlo_pvalue_estimate

    # Config bounds & removed allow_monte_carlo_confirmatory.
    for bad_n in (0, 21, True):
        with pytest.raises((ValueError, TypeError)):
            RankingConfig(exact_enumeration_max_n=bad_n)  # type: ignore[arg-type]
    for bad_b in (998, 1_000_000, False):
        with pytest.raises((ValueError, TypeError)):
            RankingConfig(monte_carlo_draws=bad_b)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RankingConfig(monte_carlo_master_seed=-1)
    with pytest.raises(TypeError):
        RankingConfig(allow_monte_carlo_confirmatory=True)  # type: ignore[call-arg]

    # int64 magnitude guard.
    with pytest.raises(ValueError, match="INT64_SAFE_RANGE"):
        _exact_sign_flip_pvalue([1 << 62], 1 << 62)


def test_diagnostic_mc_null_calibration() -> None:
    """Diagnostic sanity check only — NOT proof of statistical validity or super-uniformity."""
    rng = np.random.default_rng(2026)
    rejects = 0
    trials = 500
    b_draws = 199
    for _ in range(trials):
        signs = rng.choice([-1, 1], size=8)
        weights = [1, 2, 3, 4, 5, 6, 7, 8]
        t_obs = abs(int(np.sum(signs * weights)))
        eps = rng.choice([-1, 1], size=(b_draws, 8))
        exceed = int(np.count_nonzero(np.abs(eps @ np.array(weights)) >= t_obs))
        if (1 + exceed) / (b_draws + 1) <= 0.05:
            rejects += 1
    rate = rejects / trials
    assert rate <= 0.05 + 3.0 * math.sqrt(0.05 * 0.95 / trials)


# ---------------------------------------------------------------------------
# T12 — Operational scope, mandatory limitations, & forbidden-claim scan
# ---------------------------------------------------------------------------


def test_t12_operational_scope_and_forbidden_claims() -> None:
    seeds = (1, 2, 3)
    res = rank_evaluated_candidates(_make_batch(_standard_three_candidates(seeds), seeds=seeds, warnings=("src_w",), limitations=("src_l",)))
    assert res.official_ranking_scope == OFFICIAL_RANKING_SCOPE
    assert res.operational_validation_status == OperationalValidationStatus.NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES
    assert res.operational_certification is False
    assert res.limitations[:7] == REQUIRED_SCOPE_LIMITATIONS
    assert res.source_batch_warnings == ("src_w",)
    assert res.source_batch_limitations == ("src_l",)

    with pytest.raises(ValueError, match="operational_certification"):
        replace(res, operational_certification=True)
    with pytest.raises(ValueError, match="REQUIRED_SCOPE_LIMITATIONS"):
        replace(res, limitations=tuple(reversed(REQUIRED_SCOPE_LIMITATIONS)))
    for bad_warn in (
        "Plan is operationally approved",
        "This is a globally optimal response",
        "HOLM significant improvement detected",
    ):
        with pytest.raises(ValueError, match="Forbidden claim"):
            replace(res, warnings=(bad_warn,))


# ---------------------------------------------------------------------------
# T13 — Full status-dimension combination matrix & D3 cardinality assertions
# ---------------------------------------------------------------------------


def test_t13_status_dimension_matrix_and_prespecified_cardinality() -> None:
    seeds1 = (None,)
    seeds4 = (1, 2, 3, 4)

    def _run_case(
        *,
        det: bool,
        multi: bool,
        incomplete: bool,
        mc: bool,
        asset_match: bool | None = True,
        shared_anchor: bool = False,
    ) -> CandidateRankingResult:
        seeds = seeds1 if (det or not multi) else seeds4
        crn = "DETERMINISTIC_PHYSICS_NO_RNG" if det else "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
        if shared_anchor:
            recs = [_make_cand_rec("s", [_make_metrics(asset_enabled=False, cost_enabled=False) for _ in seeds], seeds=seeds, anchor_roles=("no_new_dispatch", "nearest_feasible"))]
            aids = {"no_new_dispatch": "s", "nearest_feasible": "s"}
        else:
            b_ms = [_make_metrics(ignited_ha=10.0, asset_enabled=False, cost_enabled=False) for _ in seeds]
            c_ms = [_make_metrics(ignited_ha=8.0 if (mc or i < 2) else 10.0, asset_enabled=False, cost_enabled=False) for i in range(len(seeds))]
            recs = [
                _make_cand_rec("s", b_ms, seeds=seeds, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c_ms, seeds=seeds, sig_col=1),
            ]
            aids = {"no_new_dispatch": "s", "nearest_feasible": "s"}
        if incomplete:
            recs.append(_make_cand_rec("drop", [], seeds=seeds, status=CandidateEvaluationStatus.NOT_EVALUATED_BUDGET, sig_col=2))
        batch = _make_batch(recs, seeds=seeds, crn_mode=crn, asset_enabled=False, anchor_ids=aids, asset_match=asset_match, budget_truncated=incomplete)
        cfg = RankingConfig(
            require_complete_batch=False,
            allow_exploratory_asset_catalogue_mismatch=True,
            exact_enumeration_max_n=(2 if mc else 16),
        )
        return rank_evaluated_candidates(batch, cfg)

    cases = [
        ("a", dict(det=True, multi=False, incomplete=False, mc=False), RankingCompletenessStatus.COMPLETE, InferenceApplicability.NOT_APPLICABLE_DETERMINISTIC, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE,), True, HypothesisRole.NOT_TESTED, False, False),
        ("b", dict(det=True, multi=False, incomplete=True, mc=False), RankingCompletenessStatus.INCOMPLETE, InferenceApplicability.NOT_APPLICABLE_DETERMINISTIC, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE, ConfirmatorySuppressionReason.BATCH_INCOMPLETE), False, HypothesisRole.NOT_TESTED, False, False),
        ("c", dict(det=False, multi=False, incomplete=False, mc=False), RankingCompletenessStatus.COMPLETE, InferenceApplicability.NOT_APPLICABLE_SINGLE_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE,), True, HypothesisRole.NOT_TESTED, False, False),
        ("d", dict(det=False, multi=False, incomplete=True, mc=False), RankingCompletenessStatus.INCOMPLETE, InferenceApplicability.NOT_APPLICABLE_SINGLE_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE, ConfirmatorySuppressionReason.BATCH_INCOMPLETE), False, HypothesisRole.NOT_TESTED, False, False),
        ("e", dict(det=False, multi=True, incomplete=False, mc=False), RankingCompletenessStatus.COMPLETE, InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED, ConfirmatoryInferenceStatus.ENABLED, (), True, HypothesisRole.CONFIRMATORY_FAMILY_MEMBER, True, True),
        ("f", dict(det=False, multi=True, incomplete=True, mc=False), RankingCompletenessStatus.INCOMPLETE, InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.BATCH_INCOMPLETE,), False, HypothesisRole.EXPLORATORY_UNADJUSTED, False, False),
        ("g", dict(det=False, multi=True, incomplete=False, mc=True), RankingCompletenessStatus.COMPLETE, InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS,), True, HypothesisRole.EXPLORATORY_UNADJUSTED, True, False),
        ("h", dict(det=False, multi=True, incomplete=True, mc=True), RankingCompletenessStatus.INCOMPLETE, InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.BATCH_INCOMPLETE, ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS), False, HypothesisRole.EXPLORATORY_UNADJUSTED, False, False),
        ("i", dict(det=False, multi=True, incomplete=False, mc=True, asset_match=None), RankingCompletenessStatus.COMPLETE, InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.ASSET_IDENTITY_NOT_VERIFIED_MATCH, ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS), False, HypothesisRole.EXPLORATORY_UNADJUSTED, True, False),
        ("j", dict(det=False, multi=True, incomplete=False, mc=False, shared_anchor=True), RankingCompletenessStatus.COMPLETE, InferenceApplicability.NOT_APPLICABLE_NO_CHALLENGER, ConfirmatoryInferenceStatus.SUPPRESSED, (ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE,), True, None, False, False),
    ]
    for label, kw, exp_comp, exp_app, exp_conf, exp_supp, exp_off, exp_role, has_pre, has_conf in cases:
        res = _run_case(**kw)
        assert res.batch_completeness == exp_comp, label
        assert res.inference_applicability == exp_app, label
        assert res.confirmatory_inference == exp_conf, label
        assert res.confirmatory_suppression_reasons == exp_supp, label
        assert res.official_ranking_eligible is exp_off, label
        assert (res.prespecified_family_cardinality is not None) is has_pre, label
        assert (res.confirmatory_family_cardinality is not None) is has_conf, label
        if exp_role is None:
            assert res.metric_hypotheses == (), label
        else:
            assert all(h.hypothesis_role == exp_role for h in res.metric_hypotheses), label
        # Verify invariant 12 catches forged cardinalities (D3).
        if label == "g":
            with pytest.raises(ValueError):
                replace(res, confirmatory_family_cardinality=res.prespecified_family_cardinality)
        if label == "i":
            with pytest.raises(ValueError):
                replace(res, prespecified_family_cardinality=None)
        if label == "f":
            with pytest.raises(ValueError):
                replace(res, prespecified_family_cardinality=4)


# ---------------------------------------------------------------------------
# T14 — Stale-terminology, removed-field & public export guard
# ---------------------------------------------------------------------------


def test_t14_stale_terminology_and_exports_guard() -> None:
    import fireline.optimization as opt

    pkg_dir = pathlib.Path(opt.__file__).resolve().parent
    forbidden_tokens = (
        "HOLM_SIGNIFICANT_IMPROVEMENT",
        "HOLM_SIGNIFICANT_DEGRADATION",
        "NOT_SIGNIFICANT_AT_HOLM_ALPHA",
        "EMPIRICAL_MEAN_LOWER",
        "EMPIRICAL_MEAN_HIGHER",
        "CONFIRMATORY_HOLM_VALID_MONTE_CARLO",
        "allow_monte_carlo_confirmatory",
        "holm_decision_stable_under_mc_uncertainty",
        "raw_two_sided_pvalue",
        "exact_two_sided_pvalue",
        "min_attainable_two_sided_pvalue",
        "Fraction(alpha)",
        "float(Fraction",
    )
    for fname in ("contracts.py", "ranking.py", "__init__.py"):
        text = (pkg_dir / fname).read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden stale token {tok!r} found in {fname}"
    for req in (
        "rank_evaluated_candidates",
        "OFFICIAL_RANKING_SCOPE",
        "REQUIRED_SCOPE_LIMITATIONS",
        "EXACT_ELIGIBLE_P_VALUE_METHODS",
        "BatchCompletenessMetadataError",
        "canonical_alpha_fraction",
    ):
        assert req in opt.__all__


# ---------------------------------------------------------------------------
# T15 — Monte Carlo never enters Holm; exact rational Holm
# ---------------------------------------------------------------------------


def test_t15_mc_never_enters_holm_and_exact_rational_holm() -> None:
    seeds4 = (1, 2, 3, 4)
    b4 = [_make_metrics(ignited_ha=10.0, asset_enabled=False, cost_enabled=False) for _ in range(4)]
    c4 = [_make_metrics(ignited_ha=1.0 if i < 3 else 10.0, asset_enabled=False, cost_enabled=False) for i in range(4)]
    batch_mc = _make_batch(
        [_make_cand_rec("s", b4, seeds=seeds4, anchor_roles=("no_new_dispatch", "nearest_feasible")), _make_cand_rec("c", c4, seeds=seeds4, sig_col=1)],
        seeds=seeds4, asset_enabled=False, anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
    )
    with patch("fireline.optimization.ranking._holm_step_down") as mock_holm:
        res_mc = rank_evaluated_candidates(batch_mc, RankingConfig(exact_enumeration_max_n=2, monte_carlo_draws=999))
        assert mock_holm.call_count == 0
    assert res_mc.monte_carlo_hypothesis_count == 1
    assert all(h.holm_adjusted_pvalue_numerator is None for h in res_mc.metric_hypotheses)

    # _holm_step_down rejects non-Fraction inputs.
    with pytest.raises(TypeError, match="ONLY exact Fraction"):
        _holm_step_down([("h1", 0.05, ("a",))])  # type: ignore[list-item]

    # Exact rational equality-at-alpha boundary: K=8, p=1/128, alpha=0.0625=1/16 => 8p=1/16 <= 1/16.
    entries = [(f"h{i}", Fraction(1, 128) if i == 0 else Fraction(1, 1), (i,)) for i in range(8)]
    h_out = _holm_step_down(entries)
    assert h_out["h0"] == (1, Fraction(1, 16))
    assert h_out["h0"][1] <= canonical_alpha_fraction(0.0625)


# ---------------------------------------------------------------------------
# T16 — Exact rational arithmetic (mandatory Rev 2.3 pre-implementation suite)
# ---------------------------------------------------------------------------


def test_t16_exact_rational_arithmetic_lossless() -> None:
    # Canonical alpha conversion through Decimal(str(alpha)).
    assert canonical_alpha_fraction(0.05) == Fraction(1, 20)
    assert canonical_alpha_fraction(0.1) == Fraction(1, 10)
    assert canonical_alpha_fraction(0.0625) == Fraction(1, 16)
    assert canonical_alpha_fraction(1e-5) == Fraction(1, 100_000)
    # Show it differs strictly from binary float expansion Fraction(0.05).
    assert canonical_alpha_fraction(0.05) != Fraction(0.05)
    with pytest.raises(TypeError):
        canonical_alpha_fraction(1)  # type: ignore[arg-type]

    # Large-denominator exact McNemar p-value whose display float underflows to 0.0.
    n_large = 1200
    num, den = _exact_mcnemar_pvalue(0, n_large)
    assert num == 1
    assert den == (1 << (n_large - 1))
    assert (num / den) == 0.0  # float underflows, but stored integer pair is exact!
    assert Fraction(num, den) > Fraction(0, 1)
    assert math.gcd(num, den) == 1

    # Unreduced or non-canonical pairs rejected by CandidateMetricHypothesisResult.
    base_kw = dict(
        hypothesis_id="c::m", candidate_id="c", baseline_candidate_id="b",
        tier_index=2, tier_name="fire_spread", sub_tier_index=0, metric_name="new_ignited_area_ha",
        units="ha", test_procedure=HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
        null_hypothesis=SYMMETRY_NULL_HYPOTHESIS_TEXT, validity_assumptions=HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
        hypothesis_role=HypothesisRole.EXPLORATORY_UNADJUSTED, sample_size=4,
        effective_nonzero_pair_count=0, tied_or_concordant_pair_count=4,
        empirical_mean_delta=0.0, quantization_quantum=1e-9, quantized_paired_sum=0,
        quantized_sum_direction=0, mcnemar_candidate_only_noncontainment_count=None,
        mcnemar_baseline_only_noncontainment_count=None,
        p_value_method=PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL,
        min_attainable_pvalue_numerator=1, min_attainable_pvalue_denominator=1, min_attainable_pvalue_display=1.0,
        raw_alpha_attainable=False, exact_pvalue_numerator=1, exact_pvalue_denominator=1, exact_pvalue_display=1.0,
        exact_enumeration_sign_vectors=None, monte_carlo_pvalue_estimate=None, monte_carlo_draws=None,
        monte_carlo_exceedance_count=None, monte_carlo_resolution=None,
        monte_carlo_exceedance_probability_ci95=None, monte_carlo_seed_material_digest=None,
        monte_carlo_generator=None, alpha=0.05, alpha_numerator=1, alpha_denominator=20,
        holm_step_index=None, holm_adjusted_pvalue_numerator=None, holm_adjusted_pvalue_denominator=None,
        holm_adjusted_pvalue_display=None, holm_rejected_null=None,
        holm_family_min_attainable_pvalue_numerator=None, holm_family_min_attainable_pvalue_denominator=None,
        holm_family_min_attainable_pvalue_display=None, holm_step1_alpha_attainable=None,
        evidence_classification=MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED,
    )
    with pytest.raises(ValueError, match="lowest terms"):
        CandidateMetricHypothesisResult(**{**base_kw, "exact_pvalue_numerator": 2, "exact_pvalue_denominator": 2})
    # Exact Holm equality / just-below / just-above boundary decisions (no float error).
    alpha_q = canonical_alpha_fraction(0.05)  # 1/20
    for adj, exp_rej in (
        (Fraction(1, 20) - Fraction(1, 10**30), True),
        (Fraction(1, 20), True),
        (Fraction(1, 20) + Fraction(1, 10**30), False),
    ):
        assert (adj <= alpha_q) is exp_rej


# ---------------------------------------------------------------------------
# T17-a — Batch completeness integrity (V1–V5 & RECORD_COUNT_MISMATCH)
# ---------------------------------------------------------------------------


def test_t17a_batch_completeness_metadata_integrity() -> None:
    seeds = (1, 2, 3)
    recs = _standard_three_candidates(seeds)

    # V1 — excess records raise BatchCompletenessMetadataError.
    with pytest.raises(BatchCompletenessMetadataError, match="exceeds total_candidates_input"):
        rank_evaluated_candidates(_make_batch(recs, seeds=seeds, total_input=2))

    # V2 — forged counters raise BatchCompletenessMetadataError.
    with pytest.raises(BatchCompletenessMetadataError, match="counters disagree"):
        rank_evaluated_candidates(
            _make_batch(recs, seeds=seeds, counter_overrides={"evaluated_candidates_count": 2})
        )

    # V3 — missing records classify as INCOMPLETE with RECORD_COUNT_MISMATCH.
    b_short = _make_batch(recs, seeds=seeds, total_input=5)
    assert b_short.batch_complete is False
    with pytest.raises(IncompleteBatchRankingError):
        rank_evaluated_candidates(b_short)
    r_short = rank_evaluated_candidates(b_short, RankingConfig(require_complete_batch=False))
    assert r_short.batch_completeness == RankingCompletenessStatus.INCOMPLETE
    assert BatchIncompletenessReason.RECORD_COUNT_MISMATCH in r_short.batch_incompleteness_reasons
    assert r_short.official_ranking_eligible is False
    assert r_short.official_winner_candidate_id is None
    assert r_short.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED
    assert r_short.prespecified_family_cardinality is None
    assert r_short.confirmatory_family_cardinality is None

    # V4 — inconsistent anchor status mapping raises BatchCompletenessMetadataError.
    with pytest.raises(BatchCompletenessMetadataError, match="mandatory_anchor_status"):
        rank_evaluated_candidates(
            _make_batch(
                recs,
                seeds=seeds,
                anchor_status_override={
                    "no_new_dispatch": CandidateEvaluationStatus.EVALUATED,
                    "nearest_feasible": CandidateEvaluationStatus.EVALUATION_ERROR,
                },
            )
        )

    # Absent mandatory anchor raises MandatoryBaselineRankingError.
    with pytest.raises(MandatoryBaselineRankingError, match="absent"):
        rank_evaluated_candidates(_make_batch(recs[:2], seeds=seeds, anchor_ids={"no_new_dispatch": "no_new_dispatch", "nearest_feasible": "missing_anchor"}))

    # V5 — inconsistent batch_complete in both directions raises BatchCompletenessMetadataError.
    with pytest.raises(BatchCompletenessMetadataError, match="batch_complete"):
        rank_evaluated_candidates(_make_batch(recs, seeds=seeds, batch_complete_override=False))
    with pytest.raises(BatchCompletenessMetadataError, match="batch_complete"):
        rank_evaluated_candidates(_make_batch(recs, seeds=seeds, total_input=5, batch_complete_override=True))

    # Contract forbids INCOMPLETE with empty reasons or COMPLETE with non-empty reasons.
    ok_res = rank_evaluated_candidates(_make_batch(recs, seeds=seeds))
    with pytest.raises(ValueError, match="at least one BatchIncompletenessReason"):
        replace(ok_res, batch_completeness=RankingCompletenessStatus.INCOMPLETE, batch_incompleteness_reasons=())
    with pytest.raises(ValueError, match="cannot carry batch_incompleteness_reasons"):
        replace(ok_res, batch_incompleteness_reasons=(BatchIncompletenessReason.RECORD_COUNT_MISMATCH,))


# ---------------------------------------------------------------------------
# T17-b — Universal classification compatibility (D2)
# ---------------------------------------------------------------------------


def test_t17b_universal_classification_compatibility() -> None:
    def _build_universal(metric_name: str, is_mcn: bool, role: HypothesisRole, cls: MetricEvidenceClassification) -> CandidateMetricHypothesisResult:
        is_nt = role == HypothesisRole.NOT_TESTED
        return CandidateMetricHypothesisResult(
            hypothesis_id=f"c::{metric_name}", candidate_id="c", baseline_candidate_id="b",
            tier_index=3 if is_mcn else 2, tier_name="containment" if is_mcn else "fire_spread",
            sub_tier_index=0, metric_name=metric_name,
            units="proportion" if is_mcn else "ha",
            test_procedure=(
                HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL
                if is_mcn else HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY
            ),
            null_hypothesis=MCNEMAR_NULL_HYPOTHESIS_TEXT if is_mcn else SYMMETRY_NULL_HYPOTHESIS_TEXT,
            validity_assumptions=HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
            hypothesis_role=role, sample_size=4,
            effective_nonzero_pair_count=0, tied_or_concordant_pair_count=4,
            empirical_mean_delta=0.0, quantization_quantum=None if is_mcn else 1e-9,
            quantized_paired_sum=0, quantized_sum_direction=0,
            mcnemar_candidate_only_noncontainment_count=0 if is_mcn else None,
            mcnemar_baseline_only_noncontainment_count=0 if is_mcn else None,
            p_value_method=PValueMethod.NOT_COMPUTED if is_nt else PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL,
            min_attainable_pvalue_numerator=None if is_nt else 1,
            min_attainable_pvalue_denominator=None if is_nt else 1,
            min_attainable_pvalue_display=None if is_nt else 1.0,
            raw_alpha_attainable=None if is_nt else False,
            exact_pvalue_numerator=None if is_nt else 1,
            exact_pvalue_denominator=None if is_nt else 1,
            exact_pvalue_display=None if is_nt else 1.0,
            exact_enumeration_sign_vectors=None, monte_carlo_pvalue_estimate=None, monte_carlo_draws=None,
            monte_carlo_exceedance_count=None, monte_carlo_resolution=None,
            monte_carlo_exceedance_probability_ci95=None, monte_carlo_seed_material_digest=None,
            monte_carlo_generator=None, alpha=0.05, alpha_numerator=1, alpha_denominator=20,
            holm_step_index=None, holm_adjusted_pvalue_numerator=None, holm_adjusted_pvalue_denominator=None,
            holm_adjusted_pvalue_display=None, holm_rejected_null=None,
            holm_family_min_attainable_pvalue_numerator=None, holm_family_min_attainable_pvalue_denominator=None,
            holm_family_min_attainable_pvalue_display=None, holm_step1_alpha_attainable=None,
            evidence_classification=cls,
        )

    for metric_name, is_mcn in (("new_ignited_area_ha", False), ("non_containment_rate", True)):
        # Both universal states construct cleanly on both metric types with matching roles.
        _build_universal(metric_name, is_mcn, HypothesisRole.NOT_TESTED, MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED)
        _build_universal(metric_name, is_mcn, HypothesisRole.EXPLORATORY_UNADJUSTED, MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED)
        # Swapped roles rejected!
        with pytest.raises(ValueError, match="requires role NOT_TESTED"):
            _build_universal(metric_name, is_mcn, HypothesisRole.EXPLORATORY_UNADJUSTED, MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED)
        with pytest.raises(ValueError, match="requires role EXPLORATORY_UNADJUSTED"):
            _build_universal(metric_name, is_mcn, HypothesisRole.NOT_TESTED, MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED)


# ---------------------------------------------------------------------------
# T18 — Post-audit hardening: comparison-context integrity & result invariants
# ---------------------------------------------------------------------------


def test_t18_comparison_context_integrity_and_crn_enforcement() -> None:
    """Tampered comparison context or CRN declarations must fail closed or suppress confirmatory."""
    seeds = (1, 2, 3)

    def _tampered_batch(ctx_override: dict) -> EvaluationBatchResult:
        recs = _standard_three_candidates(seeds)
        chal = recs[2]
        bad_rep = chal.replications[1]
        tampered_ctx = replace(bad_rep.comparison_context, **ctx_override)
        tampered_metrics = replace(bad_rep.metrics, comparison_context=tampered_ctx)
        tampered_rep = replace(bad_rep, metrics=tampered_metrics, comparison_context=tampered_ctx)
        new_reps = (chal.replications[0], tampered_rep, chal.replications[2])
        recs[2] = replace(chal, replications=new_reps)
        return _make_batch(recs, seeds=seeds)

    # 1. All 9 ComparisonContext fields covered on evaluated replications:
    # checkpoint_digest, grid_identity, start_step, evaluation_horizon_steps, causal_mode,
    # asset_catalogue_digest, asset_provenance_kind, forbid_synthetic_assets, objective_schema_version.
    with pytest.raises(ValueError, match="checkpoint_digest"):
        rank_evaluated_candidates(_tampered_batch({"checkpoint_digest": "ckpt_tampered"}))
    with pytest.raises(ValueError, match="grid_identity"):
        rank_evaluated_candidates(_tampered_batch({"grid_identity": "grid_tampered"}))
    with pytest.raises(ValueError, match="forbid_synthetic_assets"):
        rank_evaluated_candidates(_tampered_batch({"forbid_synthetic_assets": True}))
    with pytest.raises(ValueError, match="objective_schema_version"):
        rank_evaluated_candidates(_tampered_batch({"objective_schema_version": "tampered_v99"}))
    with pytest.raises(ValueError, match="asset_catalogue_digest"):
        rank_evaluated_candidates(_tampered_batch({"asset_catalogue_digest": "assets_ffffffffffffffff"}))
    with pytest.raises(ValueError, match="asset_provenance_kind"):
        rank_evaluated_candidates(_tampered_batch({"asset_provenance_kind": "MEASURED"}))

    # start_step and causal_mode mismatch against decision_context (keeping RolloutMetricRecord internally consistent).
    recs_start = _standard_three_candidates(seeds)
    m_start_bad = _make_metrics(start_step=1)
    chal_s = recs_start[2]
    recs_start[2] = replace(
        chal_s,
        replications=(
            chal_s.replications[0],
            replace(chal_s.replications[1], metrics=m_start_bad, comparison_context=m_start_bad.comparison_context),
            chal_s.replications[2],
        ),
    )
    with pytest.raises(ValueError, match="start_step"):
        rank_evaluated_candidates(_make_batch(recs_start, seeds=seeds))

    recs_causal = _standard_three_candidates(seeds)
    m_causal_bad_ctx = replace(
        recs_causal[2].replications[1].comparison_context, causal_mode=CausalMode.ORACLE_HINDSIGHT_BOUND
    )
    m_causal_bad = replace(
        recs_causal[2].replications[1].metrics,
        causal_mode=CausalMode.ORACLE_HINDSIGHT_BOUND,
        comparison_context=m_causal_bad_ctx,
    )
    recs_causal[2] = replace(
        recs_causal[2],
        replications=(
            recs_causal[2].replications[0],
            replace(recs_causal[2].replications[1], metrics=m_causal_bad, comparison_context=m_causal_bad_ctx),
            recs_causal[2].replications[2],
        ),
    )
    with pytest.raises(ValueError, match="causal_mode"):
        rank_evaluated_candidates(_make_batch(recs_causal, seeds=seeds))

    # ReplicationEvaluationRecord.comparison_context vs metrics.comparison_context disagreement.
    recs_split = _standard_three_candidates(seeds)
    split_rep = replace(
        recs_split[2].replications[0],
        comparison_context=replace(recs_split[2].replications[0].comparison_context, grid_identity="grid_split"),
    )
    recs_split[2] = replace(
        recs_split[2],
        replications=(split_rep, recs_split[2].replications[1], recs_split[2].replications[2]),
    )
    with pytest.raises(ValueError, match="disagrees with metrics.comparison_context"):
        rank_evaluated_candidates(_make_batch(recs_split, seeds=seeds))

    # Top-level batch vs decision_context mismatches.
    b_base = _make_batch(_standard_three_candidates(seeds), seeds=seeds)
    with pytest.raises(ValueError, match="requested_horizon_steps"):
        rank_evaluated_candidates(replace(b_base, requested_horizon_steps=6))
    with pytest.raises(ValueError, match="spread_model_name"):
        rank_evaluated_candidates(replace(b_base, spread_model_name="other_model"))
    with pytest.raises(ValueError, match="follow_on_policy_name"):
        rank_evaluated_candidates(replace(b_base, follow_on_policy_name="other_policy"))

    # Verified stochastic CRN mode requires step_indexed_crn=True and matching effective_crn_seed.
    b_false_crn = replace(b_base, decision_context=replace(b_base.decision_context, step_indexed_crn=False))
    with pytest.raises(ValueError, match="step_indexed_crn=True"):
        rank_evaluated_candidates(b_false_crn)

    recs_bad_crn_seed = _standard_three_candidates(seeds)
    recs_bad_crn_seed[2] = replace(
        recs_bad_crn_seed[2],
        replications=(
            replace(recs_bad_crn_seed[2].replications[0], effective_crn_seed=None),
            recs_bad_crn_seed[2].replications[1],
            recs_bad_crn_seed[2].replications[2],
        ),
    )
    with pytest.raises(ValueError, match="effective_crn_seed"):
        rank_evaluated_candidates(_make_batch(recs_bad_crn_seed, seeds=seeds))

    # Unverified CRN mode suppresses confirmatory inference via SPREAD_MODEL_CRN_NOT_VERIFIED.
    b_unverified_crn = _make_batch(_standard_three_candidates(seeds), seeds=seeds, crn_mode="UNVERIFIED_CUSTOM_CRN")
    res_unv = rank_evaluated_candidates(b_unverified_crn)
    assert res_unv.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED
    assert ConfirmatorySuppressionReason.SPREAD_MODEL_CRN_NOT_VERIFIED in res_unv.confirmatory_suppression_reasons

    # Synthetic assets with forbid_synthetic_assets=True cannot claim asset_tier_enabled=True.
    recs_forbid = _standard_three_candidates(seeds)
    for idx in range(len(recs_forbid)):
        new_reps = []
        for rep in recs_forbid[idx].replications:
            f_ctx = replace(rep.comparison_context, forbid_synthetic_assets=True)
            f_m = replace(rep.metrics, comparison_context=f_ctx)
            new_reps.append(replace(rep, metrics=f_m, comparison_context=f_ctx))
        recs_forbid[idx] = replace(recs_forbid[idx], replications=tuple(new_reps))
    b_forbid = _make_batch(recs_forbid, seeds=seeds)
    b_forbid = replace(b_forbid, decision_context=replace(b_forbid.decision_context, forbid_synthetic_assets=True))
    with pytest.raises(ValueError, match="forbid_synthetic_assets=True"):
        rank_evaluated_candidates(b_forbid)

    # Multi-seed VERIFIED_CELLWISE_STEP_INDEXED_CRN rejects None or duplicate seeds.
    b_none_seeds = _make_batch(_standard_three_candidates((None, None, None)), seeds=(None, None, None))
    with pytest.raises(ValueError, match="non-negative integer rollout_seeds"):
        rank_evaluated_candidates(b_none_seeds)
    b_dup_seeds = _make_batch(_standard_three_candidates((7, 7, 8)), seeds=(7, 7, 8))
    with pytest.raises(ValueError, match="distinct rollout_seeds"):
        rank_evaluated_candidates(b_dup_seeds)

    # Non-SYNTHETIC provenance cannot carry synthetic asset flags/status.
    recs_meas_synth = _standard_three_candidates(seeds)
    for idx in range(len(recs_meas_synth)):
        new_reps = []
        for rep in recs_meas_synth[idx].replications:
            m_ctx = replace(rep.comparison_context, asset_provenance_kind="MEASURED")
            m_bad = replace(rep.metrics, comparison_context=m_ctx)
            new_reps.append(replace(rep, metrics=m_bad, comparison_context=m_ctx))
        recs_meas_synth[idx] = replace(recs_meas_synth[idx], replications=tuple(new_reps))
    b_meas_synth = _make_batch(recs_meas_synth, seeds=seeds)
    b_meas_synth = replace(
        b_meas_synth,
        decision_context=replace(b_meas_synth.decision_context, asset_provenance_kind="MEASURED"),
        generation_asset_provenance_kind="MEASURED",
    )
    with pytest.raises(ValueError, match="synthetic asset flags/status"):
        rank_evaluated_candidates(b_meas_synth)

    # Tampered containment_is_causal_only or executed_steps_per_replication rejected.
    recs_causal_flag = _standard_three_candidates(seeds)
    bad_rep_cf = recs_causal_flag[2].replications[0]
    recs_causal_flag[2] = replace(
        recs_causal_flag[2],
        replications=(
            replace(bad_rep_cf, metrics=replace(bad_rep_cf.metrics, containment_is_causal_only=False)),
            recs_causal_flag[2].replications[1],
            recs_causal_flag[2].replications[2],
        ),
    )
    with pytest.raises(ValueError, match="containment_is_causal_only"):
        rank_evaluated_candidates(_make_batch(recs_causal_flag, seeds=seeds))


def test_t18_candidate_ranking_result_post_init_invariants() -> None:
    """Direct construction and replace() cannot forge contradictory CandidateRankingResult."""
    from dataclasses import fields
    from fireline.optimization import ExcludedCandidateRecord

    seeds = (1, 2, 3)
    res_ok = rank_evaluated_candidates(_make_batch(_standard_three_candidates(seeds), seeds=seeds))

    # Legitimate exploratory & deterministic results can also be reconstructed directly.
    res_det = rank_evaluated_candidates(
        _make_batch(
            _standard_three_candidates((None,)),
            seeds=(None,),
            crn_mode="DETERMINISTIC_PHYSICS_NO_RNG",
        )
    )
    det_kwargs = {f.name: getattr(res_det, f.name) for f in fields(CandidateRankingResult)}
    assert CandidateRankingResult(**det_kwargs).official_ranking_eligible is True

    recs_inc = _standard_three_candidates(seeds) + [
        _make_cand_rec("drop", [], seeds=seeds, status=CandidateEvaluationStatus.NOT_EVALUATED_BUDGET, sig_col=3)
    ]
    res_inc = rank_evaluated_candidates(
        _make_batch(recs_inc, seeds=seeds, budget_truncated=True),
        RankingConfig(require_complete_batch=False),
    )
    inc_kwargs = {f.name: getattr(res_inc, f.name) for f in fields(CandidateRankingResult)}
    assert CandidateRankingResult(**inc_kwargs).official_ranking_eligible is False

    # 1. Official eligibility vs completeness, asset verification, excluded, anchors, tier overrides.
    with pytest.raises(ValueError):
        replace(res_inc, official_ranking_eligible=True)
    with pytest.raises(ValueError):
        replace(res_ok, official_ranking_eligible=False, official_winner_candidate_id=None)
    with pytest.raises(ValueError):
        replace(res_ok, official_winner_candidate_id=None)
    with pytest.raises(ValueError):
        replace(res_ok, official_winner_candidate_id="no_new_dispatch")  # rank 3, not in best_ids
    with pytest.raises(ValueError):
        replace(res_ok, winner_resolved_from_objective_tie=True)
    with pytest.raises(ValueError):
        replace(res_inc, winner_resolved_from_objective_tie=True)
    with pytest.raises(ValueError):
        replace(res_ok, excluded_candidates=res_inc.excluded_candidates)
    with pytest.raises(ValueError):
        replace(res_inc, excluded_candidates=())
    with pytest.raises(ValueError):
        replace(res_inc, ranking_config=RankingConfig(require_complete_batch=True))

    # Mandatory anchor missing or moved to excluded_candidates.
    with pytest.raises(ValueError, match="Mandatory anchor"):
        replace(
            res_ok,
            mandatory_anchor_candidate_ids={
                "no_new_dispatch": "no_new_dispatch",
                "nearest_feasible": "missing_anchor",
            },
        )
    anc_rec = next(rr.evaluation_record for rr in res_ok.ranked_candidates if rr.candidate_id == "nearest_feasible")
    with pytest.raises(ValueError):
        replace(
            res_inc,
            excluded_candidates=(
                ExcludedCandidateRecord(
                    candidate_id="nearest_feasible",
                    canonical_signature=anc_rec.canonical_signature,
                    status=CandidateEvaluationStatus.EVALUATION_ERROR,
                    is_mandatory_anchor=True,
                    mandatory_anchor_roles=("nearest_feasible",),
                    error_type="X",
                    error_message="Y",
                    evaluation_record=replace(anc_rec, status=CandidateEvaluationStatus.EVALUATION_ERROR, replications=()),
                ),
            ),
        )

    # Asset mismatch / unverified cannot forge official eligibility or confirmatory inference.
    res_unv = rank_evaluated_candidates(
        _make_batch(_standard_three_candidates(seeds), seeds=seeds, asset_match=None),
        RankingConfig(allow_exploratory_asset_catalogue_mismatch=True),
    )
    with pytest.raises(ValueError):
        replace(res_unv, official_ranking_eligible=True, official_ineligibility_reasons=(), official_winner_candidate_id="chal_1")
    with pytest.raises(ValueError):
        replace(res_unv, confirmatory_inference=ConfirmatoryInferenceStatus.ENABLED, confirmatory_suppression_reasons=())

    # Tier override ablation cannot forge official eligibility or confirmatory inference.
    res_abl = rank_evaluated_candidates(
        _make_batch(_standard_three_candidates(seeds), seeds=seeds),
        RankingConfig(include_asset_tier=False),
    )
    with pytest.raises(ValueError):
        replace(res_abl, official_ranking_eligible=True, official_ineligibility_reasons=(), official_winner_candidate_id="chal_1")
    with pytest.raises(ValueError):
        replace(res_abl, tier_ablation_override_active=False)

    # Confirmatory status & CRN / evidence invariants.
    with pytest.raises(ValueError, match="step_indexed_crn=True"):
        replace(res_ok, decision_context=replace(res_ok.decision_context, step_indexed_crn=False))
    with pytest.raises(ValueError):
        replace(res_ok, spread_model_crn_mode="UNVERIFIED")
    with pytest.raises(ValueError):
        replace(res_ok, inference_applicability=InferenceApplicability.NOT_APPLICABLE_DETERMINISTIC)
    with pytest.raises(ValueError):
        replace(
            res_ok,
            confirmatory_inference=ConfirmatoryInferenceStatus.SUPPRESSED,
            confirmatory_suppression_reasons=(ConfirmatorySuppressionReason.BATCH_INCOMPLETE,),
        )
    # Applicable suppressed batch cannot pass NOT_TESTED hypotheses.
    not_tested_hyps = tuple(
        replace(
            h,
            hypothesis_role=HypothesisRole.NOT_TESTED,
            p_value_method=PValueMethod.NOT_COMPUTED,
            min_attainable_pvalue_numerator=None,
            min_attainable_pvalue_denominator=None,
            min_attainable_pvalue_display=None,
            raw_alpha_attainable=None,
            exact_pvalue_numerator=None,
            exact_pvalue_denominator=None,
            exact_pvalue_display=None,
            exact_enumeration_sign_vectors=None,
            evidence_classification=MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED,
        )
        for h in res_inc.metric_hypotheses
    )
    with pytest.raises(ValueError, match="EXPLORATORY_UNADJUSTED"):
        replace(res_inc, metric_hypotheses=not_tested_hyps)

    # Swapped Holm step indices on ENABLED result rejected.
    if len(res_ok.metric_hypotheses) >= 2:
        bad_steps = list(res_ok.metric_hypotheses)
        bad_steps[0] = replace(bad_steps[0], holm_step_index=bad_steps[1].holm_step_index)
        with pytest.raises(ValueError, match="unique Holm step indices"):
            replace(res_ok, metric_hypotheses=tuple(bad_steps))

    # Forged rank / best_objective_candidate_ids / official_winner_candidate_id rejected.
    r0, r1, r2 = res_ok.ranked_candidates
    with pytest.raises(ValueError, match="canonical lexicographic objective key"):
        replace(
            res_ok,
            ranked_candidates=(
                replace(r2, objective_rank=1, dense_objective_rank=1, tied_with_candidate_ids=()),
                replace(r1, objective_rank=2, dense_objective_rank=2, tied_with_candidate_ids=()),
                replace(r0, objective_rank=3, dense_objective_rank=3, tied_with_candidate_ids=()),
            ),
            best_objective_candidate_ids=(r2.candidate_id,),
            official_winner_candidate_id=r2.candidate_id,
        )
    with pytest.raises(ValueError, match="objective_rank"):
        replace(
            res_ok,
            ranked_candidates=(
                replace(r0, objective_rank=2),
                r1,
                replace(r2, objective_rank=1),
            ),
            best_objective_candidate_ids=(r2.candidate_id,),
            official_winner_candidate_id=r2.candidate_id,
        )

    # Forged winner violating canonical tie-resolution rule rejected.
    tie_recs = [
        _make_cand_rec("no_new_dispatch", [_make_metrics(ignited_ha=20.0)], seeds=(1,), anchor_roles=("no_new_dispatch",), sig_col=0),
        _make_cand_rec("nearest_feasible", [_make_metrics(ignited_ha=10.0)], seeds=(1,), anchor_roles=("nearest_feasible",), sig_col=1),
        _make_cand_rec("chal_tie", [_make_metrics(ignited_ha=10.0)], seeds=(1,), sig_col=2),
    ]
    res_tie = rank_evaluated_candidates(_make_batch(tie_recs, seeds=(1,)))
    assert res_tie.official_winner_candidate_id == "nearest_feasible"
    with pytest.raises(ValueError, match="canonical winner"):
        replace(res_tie, official_winner_candidate_id="chal_tie")

    # Forged Holm rejection (consistent step permutation + matching metric_evidence) rejected.
    seeds8 = tuple(range(8))
    b8 = [_make_metrics(ignited_ha=10.0, asset_enabled=False, cost_enabled=False) for _ in range(8)]
    c8 = [_make_metrics(ignited_ha=9.0 if i < 6 else 10.0, asset_enabled=False, cost_enabled=False) for i in range(8)]
    res_holm_check = rank_evaluated_candidates(
        _make_batch(
            [
                _make_cand_rec("s", b8, seeds=seeds8, anchor_roles=("no_new_dispatch", "nearest_feasible")),
                _make_cand_rec("c", c8, seeds=seeds8, sig_col=1),
            ],
            seeds=seeds8,
            asset_enabled=False,
            anchor_ids={"no_new_dispatch": "s", "nearest_feasible": "s"},
        )
    )
    hyps_h = list(res_holm_check.metric_hypotheses)
    idx_ign = next(i for i, h in enumerate(hyps_h) if h.metric_name == "new_ignited_area_ha")
    idx_other = next(i for i, h in enumerate(hyps_h) if i != idx_ign and h.holm_step_index == len(hyps_h))
    h_ign = hyps_h[idx_ign]
    h_oth = hyps_h[idx_other]
    assert h_ign.exact_pvalue == Fraction(1, 32)
    assert h_ign.holm_rejected_null is False
    # Forge step=K on h_ign so 1 * (1/32) = 1/32 <= 1/20, claiming rejection!
    hyps_h[idx_ign] = replace(
        h_ign,
        holm_step_index=h_oth.holm_step_index,
        holm_adjusted_pvalue_numerator=1,
        holm_adjusted_pvalue_denominator=32,
        holm_adjusted_pvalue_display=1 / 32,
        holm_rejected_null=True,
        evidence_classification=MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE,
    )
    hyps_h[idx_other] = replace(
        h_oth,
        holm_step_index=h_ign.holm_step_index,
        holm_adjusted_pvalue_numerator=1,
        holm_adjusted_pvalue_denominator=1,
        holm_adjusted_pvalue_display=1.0,
    )
    new_ranked_h = []
    for rr in res_holm_check.ranked_candidates:
        if rr.candidate_id == "c":
            new_ev = {h.metric_name: h for h in hyps_h}
            new_ranked_h.append(
                replace(
                    rr,
                    baseline_comparison=replace(
                        rr.baseline_comparison,
                        metric_evidence=new_ev,
                        holm_rejected_metrics_quantized_sum_negative=("new_ignited_area_ha",),
                    ),
                )
            )
        else:
            new_ranked_h.append(rr)
    with pytest.raises(ValueError, match="Holm order|Holm step-down"):
        replace(res_holm_check, metric_hypotheses=tuple(hyps_h), ranked_candidates=tuple(new_ranked_h))

    # Tampered replication ComparisonContext or forged numerical mean on RankedCandidateRecord rejected.
    bad_rr = res_ok.ranked_candidates[0]
    bad_rep0 = bad_rr.evaluation_record.replications[0]
    tampered_ctx = replace(bad_rep0.comparison_context, grid_identity="grid_forged")
    tampered_rep0 = replace(
        bad_rep0,
        comparison_context=tampered_ctx,
        metrics=replace(bad_rep0.metrics, comparison_context=tampered_ctx),
    )
    tampered_ev = replace(
        bad_rr.evaluation_record,
        replications=(tampered_rep0,) + bad_rr.evaluation_record.replications[1:],
    )
    with pytest.raises(ValueError, match="comparison_context disagrees with result decision_context"):
        replace(
            res_ok,
            ranked_candidates=(replace(bad_rr, evaluation_record=tampered_ev),) + res_ok.ranked_candidates[1:],
        )
    with pytest.raises(ValueError, match="contradicts replication metrics"):
        replace(
            res_ok,
            ranked_candidates=(
                replace(
                    bad_rr,
                    aggregate_objective_key=replace(
                        bad_rr.aggregate_objective_key, rollout_new_ignited_area_ha_mean=0.01
                    ),
                ),
            )
            + res_ok.ranked_candidates[1:],
        )

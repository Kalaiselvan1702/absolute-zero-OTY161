"""Deterministic candidate ranking & exact-only confirmatory comparison (Phase 7.2.3.2).

Implements Architecture Revision 2.3 (Final Implementation Specification):
- Recomputes batch completeness from records (V1–V5 metadata validation).
- Separates batch completeness, inference applicability, and confirmatory eligibility.
- Quantized integer exact paired sign-flip symmetry test and exact McNemar conditional
  binomial test stored losslessly as lowest-terms integer numerator/denominator pairs.
- Exploratory-only +1 Monte Carlo sign-flip diagnostics (PCG64, deterministic SHA-256
  seeding); if even one family member requires Monte Carlo, confirmatory Holm is
  suppressed for the ENTIRE family (no partial Holm adjustment).
- Exact `fractions.Fraction` Holm (1979) step-down adjustment over the complete
  pre-specified `C_chal × M_obj` family, using canonical `Fraction(Decimal(str(alpha)))`.
- Pure tie-preserving empirical-mean lexicographic ranking strictly orthogonal to
  metric-specific hypothesis evidence.
- Mandatory leading operational-scope limitations and forbidden-claim enforcement.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.stats import beta as scipy_beta
from scipy.stats import t as scipy_t

from fireline.simulation.checkpoint import CausalMode
from fireline.optimization.contracts import (
    EXACT_ELIGIBLE_P_VALUE_METHODS,
    HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
    LEXICOGRAPHIC_OBJECTIVE_TIERS,
    MCNEMAR_NULL_HYPOTHESIS_TEXT,
    METRIC_UNITS,
    OFFICIAL_RANKING_SCOPE,
    REQUIRED_SCOPE_LIMITATIONS,
    SYMMETRY_NULL_HYPOTHESIS_TEXT,
    WARNING_BATCH_TRUNCATION_DEPENDENT,
    WARNING_CONFIRMATORY_SUPPRESSED_PREFIX,
    WARNING_EXPLORATORY_ASSET_MISMATCH,
    WARNING_EXPLORATORY_ASSET_UNVERIFIED,
    WARNING_EXPLORATORY_INCOMPLETE_BATCH,
    WARNING_EXPLORATORY_PVALUES_UNADJUSTED,
    WARNING_EXPLORATORY_TIER_ABLATION,
    WARNING_INCREASED_BUDGET_RERUN,
    WARNING_MC_EXPLORATORY_ONLY,
    WARNING_REPLICATIONS_EXCEED_EXACT_LIMIT,
    AggregateLexicographicObjectiveKey,
    AssetCatalogueMismatchRankingError,
    AssetExposureEvaluationStatus,
    BatchCompletenessMetadataError,
    BatchIncompletenessReason,
    CandidateEvaluationRecord,
    CandidateEvaluationStatus,
    CandidateMetricHypothesisResult,
    CandidateRankingResult,
    CandidateStatisticalSummary,
    ConfirmatoryInferenceStatus,
    ConfirmatorySuppressionReason,
    ContainmentStatisticalSummary,
    ContainmentStatus,
    EmpiricalBaselineRelation,
    EvaluationBatchResult,
    ExcludedCandidateRecord,
    HypothesisRole,
    HypothesisTestProcedure,
    IncompleteBatchRankingError,
    InferenceApplicability,
    MandatoryBaselineRankingError,
    MetricDistributionSummary,
    MetricEvidenceClassification,
    OperationalValidationStatus,
    PairedBaselineComparison,
    PairedContainmentComparison,
    PairedMetricComparison,
    PValueMethod,
    RankedCandidateRecord,
    RankingCompletenessStatus,
    RankingConfig,
    canonical_quantize_float,
)

_REQUIRED_ANCHOR_ROLES: tuple[str, str] = ("no_new_dispatch", "nearest_feasible")
_INT64_SAFE_MAGNITUDE_LIMIT: int = 1 << 62
_MC_CHUNK_ROWS: int = 4096
_VERIFIED_CRN_MODE: str = "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
_DETERMINISTIC_MODE: str = "DETERMINISTIC_PHYSICS_NO_RNG"


@dataclass(frozen=True)
class _ObjectiveMetricSpec:
    tier_index: int
    tier_name: str
    sub_tier_index: int
    metric_name: str
    units: str
    test_procedure: HypothesisTestProcedure


def _build_prespecified_metric_set(
    *,
    effective_asset_tier_enabled: bool,
    effective_cost_tier_enabled: bool,
) -> tuple[_ObjectiveMetricSpec, ...]:
    """Construct M_obj solely from verified effective tier flags in exact 5-tier schema order."""
    specs: list[_ObjectiveMetricSpec] = []
    if effective_asset_tier_enabled:
        specs.append(
            _ObjectiveMetricSpec(
                1,
                "asset_exposure",
                0,
                "new_exposed_criticality_sum",
                METRIC_UNITS["rollout_new_exposed_criticality_sum"],
                HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
            )
        )
        specs.append(
            _ObjectiveMetricSpec(
                1,
                "asset_exposure",
                1,
                "new_exposed_assets_count",
                METRIC_UNITS["rollout_new_exposed_assets_count"],
                HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
            )
        )
    specs.append(
        _ObjectiveMetricSpec(
            2,
            "fire_spread",
            0,
            "new_ignited_area_ha",
            METRIC_UNITS["rollout_new_ignited_area_ha"],
            HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
        )
    )
    specs.append(
        _ObjectiveMetricSpec(
            3,
            "containment",
            0,
            "non_containment_rate",
            "proportion",
            HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL,
        )
    )
    specs.append(
        _ObjectiveMetricSpec(
            3,
            "containment",
            1,
            "restricted_containment_time_minutes",
            METRIC_UNITS["containment_time_minutes"],
            HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
        )
    )
    specs.append(
        _ObjectiveMetricSpec(
            4,
            "residual_active_fire",
            0,
            "final_active_burning_area_ha",
            METRIC_UNITS["final_active_burning_area_ha"],
            HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
        )
    )
    if effective_cost_tier_enabled:
        specs.append(
            _ObjectiveMetricSpec(
                5,
                "operational_costs",
                0,
                "capacity_consumed_units",
                METRIC_UNITS["rollout_capacity_consumed_units"],
                HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
            )
        )
        specs.append(
            _ObjectiveMetricSpec(
                5,
                "operational_costs",
                1,
                "travel_distance_m",
                METRIC_UNITS["rollout_travel_distance_m"],
                HypothesisTestProcedure.PAIRED_SIGN_FLIP_SYMMETRY,
            )
        )
    return tuple(specs)


def _validate_batch_completeness_metadata(
    batch: EvaluationBatchResult,
) -> tuple[RankingCompletenessStatus, tuple[BatchIncompletenessReason, ...]]:
    """Recompute batch completeness and enforce V1–V5 metadata validation (Rev 2.3 §1.7)."""
    recs = batch.records
    seen_cids: set[str] = set()
    rec_by_cid: dict[str, CandidateEvaluationRecord] = {}
    for rec in recs:
        if rec.candidate_id in seen_cids:
            raise BatchCompletenessMetadataError(
                f"Duplicate candidate_id {rec.candidate_id!r} in EvaluationBatchResult.records."
            )
        seen_cids.add(rec.candidate_id)
        rec_by_cid[rec.candidate_id] = rec

    # V1 — excess records.
    if len(recs) > batch.total_candidates_input:
        raise BatchCompletenessMetadataError(
            f"Record count ({len(recs)}) exceeds total_candidates_input "
            f"({batch.total_candidates_input})."
        )

    # V2 — recompute all five status counters from records.
    eval_cnt = sum(1 for r in recs if r.status == CandidateEvaluationStatus.EVALUATED)
    inc_cnt = sum(1 for r in recs if r.status == CandidateEvaluationStatus.INCOMPLETE)
    skip_cnt = sum(1 for r in recs if r.status == CandidateEvaluationStatus.NOT_EVALUATED_BUDGET)
    fail_cnt = sum(1 for r in recs if r.status == CandidateEvaluationStatus.EVALUATION_ERROR)
    rej_cnt = sum(1 for r in recs if r.status == CandidateEvaluationStatus.REJECTED_INFEASIBLE)
    if (
        eval_cnt != batch.evaluated_candidates_count
        or inc_cnt != batch.incomplete_candidates_count
        or skip_cnt != batch.skipped_budget_candidates_count
        or fail_cnt != batch.failed_candidates_count
        or rej_cnt != batch.rejected_candidates_count
    ):
        raise BatchCompletenessMetadataError(
            "Reported status counters disagree with counts recomputed from records: "
            f"reported=({batch.evaluated_candidates_count}, {batch.incomplete_candidates_count}, "
            f"{batch.skipped_budget_candidates_count}, {batch.failed_candidates_count}, "
            f"{batch.rejected_candidates_count}), recomputed=({eval_cnt}, {inc_cnt}, "
            f"{skip_cnt}, {fail_cnt}, {rej_cnt})."
        )

    # V4 — anchor mapping agreement when record exists.
    for role, reported_status in batch.mandatory_anchor_status.items():
        aid = batch.mandatory_anchor_candidate_ids.get(role)
        if aid is not None and aid in rec_by_cid:
            actual_status = rec_by_cid[aid].status
            if actual_status != reported_status:
                raise BatchCompletenessMetadataError(
                    f"mandatory_anchor_status[{role!r}]={reported_status.value} disagrees with "
                    f"record {aid!r} status {actual_status.value}."
                )

    anchors_ok = True
    for role in _REQUIRED_ANCHOR_ROLES:
        aid = batch.mandatory_anchor_candidate_ids.get(role)
        if aid is None or aid not in rec_by_cid:
            anchors_ok = False
        elif rec_by_cid[aid].status != CandidateEvaluationStatus.EVALUATED:
            anchors_ok = False
        elif batch.mandatory_anchor_status.get(role) != CandidateEvaluationStatus.EVALUATED:
            anchors_ok = False

    # V3 & reason derivation in canonical enum declaration order.
    reasons: list[BatchIncompletenessReason] = []
    if batch.budget_truncated:
        reasons.append(BatchIncompletenessReason.BUDGET_TRUNCATED)
    if skip_cnt > 0:
        reasons.append(BatchIncompletenessReason.CANDIDATE_NOT_EVALUATED_BUDGET)
    if inc_cnt > 0:
        reasons.append(BatchIncompletenessReason.CANDIDATE_INCOMPLETE)
    if fail_cnt > 0:
        reasons.append(BatchIncompletenessReason.CANDIDATE_EVALUATION_ERROR)
    if rej_cnt > 0:
        reasons.append(BatchIncompletenessReason.CANDIDATE_REJECTED_INFEASIBLE)
    if len(recs) < batch.total_candidates_input:
        reasons.append(BatchIncompletenessReason.RECORD_COUNT_MISMATCH)

    reasons_t = tuple(reasons)

    # V5 — batch_complete flag checked in both directions.
    expected_batch_complete = (len(reasons_t) == 0) and anchors_ok
    if batch.batch_complete != expected_batch_complete:
        raise BatchCompletenessMetadataError(
            f"Reported batch_complete={batch.batch_complete} contradicts recomputed "
            f"expected_batch_complete={expected_batch_complete} (reasons={reasons_t}, "
            f"anchors_ok={anchors_ok})."
        )

    completeness = (
        RankingCompletenessStatus.COMPLETE
        if len(reasons_t) == 0
        else RankingCompletenessStatus.INCOMPLETE
    )
    return completeness, reasons_t


def _clopper_pearson_ci(k: int, n: int, alpha: float) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson interval using scipy.stats.beta.ppf."""
    if n < 1 or not (0 <= k <= n):
        raise ValueError(f"Invalid Clopper-Pearson arguments: k={k}, n={n}.")
    lo = 0.0 if k == 0 else float(scipy_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    lo = max(0.0, min(1.0, lo))
    hi = max(0.0, min(1.0, hi))
    if lo > hi:
        lo = hi
    return (lo, hi)


def _sample_std(values: list[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) * (v - mean) for v in values) / (n - 1)
    return math.sqrt(max(0.0, var))


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _student_t_ci95(mean: float, std_sample: float | None, n: int, is_deterministic: bool) -> tuple[float | None, float | None]:
    if is_deterministic or n < 2 or std_sample is None:
        return (None, None)
    if std_sample == 0.0:
        return (mean, mean)
    t_crit = float(scipy_t.ppf(0.975, df=n - 1))
    half = t_crit * std_sample / math.sqrt(n)
    return (mean - half, mean + half)


def _summarize_metric(
    metric_name: str,
    units: str,
    values: list[float],
    *,
    is_deterministic: bool,
) -> MetricDistributionSummary:
    n = len(values)
    mean = math.fsum(values) / n
    std = _sample_std(values)
    lo, hi = _student_t_ci95(mean, std, n, is_deterministic)
    return MetricDistributionSummary(
        metric_name=metric_name,
        units=units,
        sample_size=n,
        mean=mean,
        std_sample=std,
        min_value=min(values),
        median=_median(values),
        max_value=max(values),
        ci95_low=lo,
        ci95_high=hi,
    )


def _exact_sign_test_pvalue(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test p-value (exploratory directional diagnostic)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * s) / (1 << n))


def _exact_sign_flip_pvalue(weights: list[int], t_obs: int) -> tuple[int, int]:
    """Exact two-sided paired sign-flip symmetry p-value via integer doubling (no floats).

    Exploits symmetry of ±w_0:
        #{eps in {-1,+1}^n : |sum eps_i w_i| >= T}
        = 2 * #{eps' in {-1,+1}^{n-1} : |w_0 + sum eps'_i w_i| >= T}.
    Returns reduced (numerator, denominator) as Python ints.
    """
    n = len(weights)
    if n == 0:
        return (1, 1)
    if sum(weights) >= _INT64_SAFE_MAGNITUDE_LIMIT:
        raise ValueError("QUANTIZED_MAGNITUDE_EXCEEDS_INT64_SAFE_RANGE")
    if t_obs == 0:
        return (1, 1)
    sums = np.array([weights[0]], dtype=np.int64)
    for w in weights[1:]:
        wv = np.int64(w)
        sums = np.concatenate((sums + wv, sums - wv))
    count_half = int(np.count_nonzero(np.abs(sums) >= np.int64(t_obs)))
    frac = Fraction(count_half, 1 << (n - 1))
    return (frac.numerator, frac.denominator)


def _exact_mcnemar_pvalue(n_cb: int, n_bc: int) -> tuple[int, int]:
    """Exact two-sided conditional binomial McNemar p-value via big integers (no floats).

    Returns reduced (numerator, denominator) as Python ints.
    """
    n_eff = n_cb + n_bc
    if n_eff == 0:
        return (1, 1)
    k_min = min(n_cb, n_bc)
    s_comb = sum(math.comb(n_eff, i) for i in range(k_min + 1))
    total = 1 << n_eff
    frac = Fraction(min(total, 2 * s_comb), total)
    return (frac.numerator, frac.denominator)


def _monte_carlo_sign_flip(
    weights: list[int],
    t_obs: int,
    *,
    decision_context_id: str,
    hypothesis_id: str,
    master_seed: int,
    draws: int,
) -> tuple[float, int, float, tuple[float, float], str]:
    """Exploratory-only +1 Monte Carlo sign-flip estimate (reproducible, NOT validity proof)."""
    if sum(weights) >= _INT64_SAFE_MAGNITUDE_LIMIT:
        raise ValueError("QUANTIZED_MAGNITUDE_EXCEEDS_INT64_SAFE_RANGE")
    seed_material = (
        f"FIRELINE_SIGNFLIP_MC_V1|{decision_context_id}|{hypothesis_id}|{master_seed}|{draws}"
    )
    digest = hashlib.sha256(seed_material.encode("utf-8")).hexdigest()
    rng = np.random.Generator(np.random.PCG64(int(digest, 16)))
    w_arr = np.asarray(weights, dtype=np.int64)
    n_eff = len(weights)
    exceed = 0
    remaining = draws
    while remaining > 0:
        chunk = _MC_CHUNK_ROWS if remaining > _MC_CHUNK_ROWS else remaining
        eps = rng.integers(0, 2, size=(chunk, n_eff), dtype=np.int8) * 2 - 1
        t_star = np.abs(eps.astype(np.int64) @ w_arr)
        exceed += int(np.count_nonzero(t_star >= np.int64(t_obs)))
        remaining -= chunk
    p_mc = (1 + exceed) / (draws + 1)
    res_mc = 1.0 / (draws + 1)
    ci = _clopper_pearson_ci(exceed, draws, 0.05)
    return (p_mc, exceed, res_mc, ci, digest)


def _holm_step_down(
    entries: list[tuple[str, Fraction, tuple[Any, ...]]],
) -> dict[str, tuple[int, Fraction]]:
    """Exact rational Holm (1979) step-down adjustment over the complete fixed family.

    Accepts ONLY `fractions.Fraction` p-values (raises TypeError on floats or anything else).
    """
    for hid, p, _ in entries:
        if not isinstance(p, Fraction):
            raise TypeError(
                f"Holm step-down accepts ONLY exact Fraction inputs (got {type(p).__name__} for {hid!r})."
            )
    k_fam = len(entries)
    sorted_entries = sorted(entries, key=lambda item: (item[1], item[2]))
    out: dict[str, tuple[int, Fraction]] = {}
    running_max = Fraction(0, 1)
    one = Fraction(1, 1)
    for idx, (hid, p, _) in enumerate(sorted_entries, start=1):
        scaled = (k_fam - idx + 1) * p
        if scaled > running_max:
            running_max = scaled
        adj = running_max if running_max < one else one
        out[hid] = (idx, adj)
    return out


def _extract_metric_series(
    rec: CandidateEvaluationRecord,
    metric_name: str,
    horizon_minutes: float,
) -> list[float]:
    if metric_name == "new_exposed_criticality_sum":
        return [float(r.metrics.rollout_new_exposed_criticality_sum) for r in rec.replications]  # type: ignore[arg-type]
    if metric_name == "new_exposed_assets_count":
        return [float(r.metrics.rollout_new_exposed_assets_count) for r in rec.replications]  # type: ignore[arg-type]
    if metric_name == "new_ignited_area_ha":
        return [float(r.metrics.rollout_new_ignited_area_ha) for r in rec.replications]
    if metric_name == "non_containment_rate":
        return [
            0.0
            if r.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
            else 1.0
            for r in rec.replications
        ]
    if metric_name == "restricted_containment_time_minutes":
        return [
            float(r.metrics.containment_time_minutes)  # type: ignore[arg-type]
            if r.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
            else horizon_minutes
            for r in rec.replications
        ]
    if metric_name == "final_active_burning_area_ha":
        return [float(r.metrics.final_active_burning_area_ha) for r in rec.replications]
    if metric_name == "capacity_consumed_units":
        return [float(r.metrics.rollout_capacity_consumed_units) for r in rec.replications]  # type: ignore[arg-type]
    if metric_name == "travel_distance_m":
        return [float(r.metrics.rollout_travel_distance_m) for r in rec.replications]  # type: ignore[arg-type]
    if metric_name == "new_burned_area_ha":
        return [float(r.metrics.rollout_new_burned_area_ha) for r in rec.replications]
    if metric_name == "final_cumulative_affected_area_ha":
        return [float(r.metrics.final_cumulative_affected_area_ha) for r in rec.replications]
    raise ValueError(f"Unknown metric_name {metric_name!r}.")


def _build_paired_metric_comparison(
    metric_name: str,
    units: str,
    cand_vals: list[float],
    base_vals: list[float],
    *,
    quantum: float,
    is_deterministic: bool,
) -> PairedMetricComparison:
    n = len(cand_vals)
    deltas = [c - b for c, b in zip(cand_vals, base_vals)]
    wins = 0
    ties = 0
    losses = 0
    for c, b in zip(cand_vals, base_vals):
        qc = canonical_quantize_float(c, quantum)
        qb = canonical_quantize_float(b, quantum)
        if qc < qb:
            wins += 1
        elif qc > qb:
            losses += 1
        else:
            ties += 1
    mean_d = math.fsum(deltas) / n
    std_d = _sample_std(deltas)
    lo, hi = _student_t_ci95(mean_d, std_d, n, is_deterministic)
    sign_p = None if (is_deterministic or n < 2) else _exact_sign_test_pvalue(wins, losses)
    return PairedMetricComparison(
        metric_name=metric_name,
        units=units,
        sample_size=n,
        effective_nonzero_pair_count=wins + losses,
        tied_pair_count=ties,
        mean_delta=mean_d,
        std_delta_sample=std_d,
        min_delta=min(deltas),
        median_delta=_median(deltas),
        max_delta=max(deltas),
        delta_ci95_low=lo,
        delta_ci95_high=hi,
        wins_candidate_better=wins,
        ties=ties,
        losses_candidate_worse=losses,
        exact_sign_pvalue=sign_p,
    )


def _find_deciding_tier_and_metric(
    cand_key: AggregateLexicographicObjectiveKey,
    base_key: AggregateLexicographicObjectiveKey,
    *,
    float_tol: float,
) -> tuple[int, str | None, str | None]:
    """Compare two AggregateLexicographicObjectiveKey tuples for descriptive attribution only."""
    ct = cand_key.as_comparison_tuple(float_tol=float_tol)
    bt = base_key.as_comparison_tuple(float_tol=float_tol)
    if ct == bt:
        return (0, None, None)

    tier_defs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("asset_exposure", ("new_exposed_criticality_sum", "new_exposed_assets_count")),
        ("fire_spread", ("new_ignited_area_ha",)),
        ("containment", ("non_containment_rate", "restricted_containment_time_minutes")),
        ("residual_active_fire", ("final_active_burning_area_ha",)),
        ("operational_costs", ("capacity_consumed_units", "travel_distance_m")),
    )
    for t_idx, (t_name, m_names) in enumerate(tier_defs):
        cv, bv = ct[t_idx], bt[t_idx]
        if cv != bv:
            if isinstance(cv, tuple):
                for s_idx, m_name in enumerate(m_names):
                    if cv[s_idx] != bv[s_idx]:
                        return (-1 if cv[s_idx] < bv[s_idx] else 1, t_name, m_name)
            else:
                return (-1 if cv < bv else 1, t_name, m_names[0])
    return (0, None, None)


def _quantized_sum_sign(qsum: int) -> int:
    return -1 if qsum < 0 else (1 if qsum > 0 else 0)


def _build_hypothesis_record(
    *,
    spec: _ObjectiveMetricSpec,
    cand: CandidateEvaluationRecord,
    base: CandidateEvaluationRecord,
    cand_vals: list[float],
    base_vals: list[float],
    horizon_minutes: float,
    cfg: RankingConfig,
    role: HypothesisRole,
    method: PValueMethod,
    qsum: int,
    n_eff: int,
    n_cb: int | None,
    n_bc: int | None,
    p_min_pair: tuple[int, int] | None,
    exact_pair: tuple[int, int] | None,
    mc_payload: tuple[float, int, float, tuple[float, float], str] | None,
    holm_step_index: int | None,
    holm_adj_pair: tuple[int, int] | None,
    holm_fam_min_pair: tuple[int, int] | None,
) -> CandidateMetricHypothesisResult:
    r = len(cand_vals)
    alpha_q = cfg.alpha_fraction
    is_mcnemar = spec.test_procedure == HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL
    qdir = _quantized_sum_sign(qsum)
    emp_delta = (math.fsum(cand_vals) - math.fsum(base_vals)) / r

    if p_min_pair is not None:
        pmin_n, pmin_d = p_min_pair
        pmin_disp: float | None = pmin_n / pmin_d
        raw_att: bool | None = Fraction(pmin_n, pmin_d) <= alpha_q
    else:
        pmin_n = pmin_d = None
        pmin_disp = None
        raw_att = None

    if exact_pair is not None:
        ex_n, ex_d = exact_pair
        ex_disp: float | None = ex_n / ex_d
    else:
        ex_n = ex_d = None
        ex_disp = None

    ex_sv = (1 << n_eff) if method == PValueMethod.EXACT_SIGN_FLIP_ENUMERATION else None

    if mc_payload is not None:
        mc_p, mc_x, mc_res, mc_ci, mc_dig = mc_payload
        mc_draws: int | None = cfg.monte_carlo_draws
        mc_gen: str | None = "numpy.random.PCG64"
    else:
        mc_p = mc_res = None
        mc_x = mc_draws = None
        mc_ci = mc_dig = mc_gen = None

    if holm_adj_pair is not None and holm_fam_min_pair is not None:
        h_n, h_d = holm_adj_pair
        h_disp: float | None = h_n / h_d
        h_rej: bool | None = Fraction(h_n, h_d) <= alpha_q
        hm_n, hm_d = holm_fam_min_pair
        hm_disp: float | None = hm_n / hm_d
        s1_att: bool | None = Fraction(hm_n, hm_d) <= alpha_q
    else:
        h_n = h_d = hm_n = hm_d = None
        h_disp = hm_disp = None
        h_rej = s1_att = None

    if role == HypothesisRole.NOT_TESTED:
        cls = MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED
    elif role == HypothesisRole.EXPLORATORY_UNADJUSTED:
        cls = MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED
    else:
        assert h_rej is not None
        if is_mcnemar:
            cls = (
                MetricEvidenceClassification.NO_HOLM_REJECTION_OF_MCNEMAR_NULL
                if not h_rej
                else (
                    MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS
                    if qdir < 0
                    else MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS
                )
            )
        else:
            cls = (
                MetricEvidenceClassification.NO_HOLM_REJECTION_OF_SYMMETRY_NULL
                if not h_rej
                else (
                    MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE
                    if qdir < 0
                    else MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE
                )
            )

    return CandidateMetricHypothesisResult(
        hypothesis_id=f"{cand.candidate_id}::{spec.metric_name}",
        candidate_id=cand.candidate_id,
        baseline_candidate_id=base.candidate_id,
        tier_index=spec.tier_index,
        tier_name=spec.tier_name,
        sub_tier_index=spec.sub_tier_index,
        metric_name=spec.metric_name,
        units=spec.units,
        test_procedure=spec.test_procedure,
        null_hypothesis=(
            MCNEMAR_NULL_HYPOTHESIS_TEXT if is_mcnemar else SYMMETRY_NULL_HYPOTHESIS_TEXT
        ),
        validity_assumptions=HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT,
        hypothesis_role=role,
        sample_size=r,
        effective_nonzero_pair_count=n_eff,
        tied_or_concordant_pair_count=r - n_eff,
        empirical_mean_delta=emp_delta,
        quantization_quantum=None if is_mcnemar else cfg.float_tol,
        quantized_paired_sum=qsum,
        quantized_sum_direction=qdir,
        mcnemar_candidate_only_noncontainment_count=n_cb if is_mcnemar else None,
        mcnemar_baseline_only_noncontainment_count=n_bc if is_mcnemar else None,
        p_value_method=method,
        min_attainable_pvalue_numerator=pmin_n,
        min_attainable_pvalue_denominator=pmin_d,
        min_attainable_pvalue_display=pmin_disp,
        raw_alpha_attainable=raw_att,
        exact_pvalue_numerator=ex_n,
        exact_pvalue_denominator=ex_d,
        exact_pvalue_display=ex_disp,
        exact_enumeration_sign_vectors=ex_sv,
        monte_carlo_pvalue_estimate=mc_p,
        monte_carlo_draws=mc_draws,
        monte_carlo_exceedance_count=mc_x,
        monte_carlo_resolution=mc_res,
        monte_carlo_exceedance_probability_ci95=mc_ci,
        monte_carlo_seed_material_digest=mc_dig,
        monte_carlo_generator=mc_gen,
        alpha=cfg.alpha,
        alpha_numerator=alpha_q.numerator,
        alpha_denominator=alpha_q.denominator,
        holm_step_index=holm_step_index,
        holm_adjusted_pvalue_numerator=h_n,
        holm_adjusted_pvalue_denominator=h_d,
        holm_adjusted_pvalue_display=h_disp,
        holm_rejected_null=h_rej,
        holm_family_min_attainable_pvalue_numerator=hm_n,
        holm_family_min_attainable_pvalue_denominator=hm_d,
        holm_family_min_attainable_pvalue_display=hm_disp,
        holm_step1_alpha_attainable=s1_att,
        evidence_classification=cls,
    )


def rank_evaluated_candidates(
    batch: EvaluationBatchResult,
    config: RankingConfig | None = None,
) -> CandidateRankingResult:
    """Rank EVALUATED candidates on empirical sample means with orthogonal exact-only Holm evidence."""
    if not isinstance(batch, EvaluationBatchResult):
        raise TypeError(
            f"batch must be EvaluationBatchResult, got {type(batch).__name__}."
        )
    # 1. Config & deferred policy validation (checked in RankingConfig.__post_init__).
    cfg = RankingConfig() if config is None else config
    if not isinstance(cfg, RankingConfig):
        raise TypeError(f"config must be RankingConfig or None, got {type(cfg).__name__}.")

    # 2. Metadata validation V1–V5 (Rev 2.3 §1.7).
    batch_completeness, incompleteness_reasons = _validate_batch_completeness_metadata(batch)

    rec_by_cid = {r.candidate_id: r for r in batch.records}

    # 3. Verify both mandatory baseline anchors exist and are EVALUATED.
    for role in _REQUIRED_ANCHOR_ROLES:
        aid = batch.mandatory_anchor_candidate_ids.get(role)
        if aid is None or aid not in rec_by_cid:
            raise MandatoryBaselineRankingError(
                f"Mandatory baseline anchor {role!r} ({aid!r}) is absent from batch.records."
            )
        arec = rec_by_cid[aid]
        if arec.status != CandidateEvaluationStatus.EVALUATED:
            raise MandatoryBaselineRankingError(
                f"Mandatory baseline anchor {role!r} ({aid!r}) has status "
                f"{arec.status.value} (must be EVALUATED)."
            )

    # 4. Incomplete batch fail-closed gate.
    if batch_completeness == RankingCompletenessStatus.INCOMPLETE and cfg.require_complete_batch:
        raise IncompleteBatchRankingError(
            "Batch is incomplete; cannot produce official ranking with require_complete_batch=True "
            f"(reasons={[r.value for r in incompleteness_reasons]})."
        )

    # 5. Asset identity tri-state gate (Rev 2 §6).
    asset_match = batch.asset_catalogue_matches_generation
    if asset_match is not True and not cfg.allow_exploratory_asset_catalogue_mismatch:
        raise AssetCatalogueMismatchRankingError(
            f"asset_catalogue_matches_generation={asset_match!r} is not verified True; "
            "set allow_exploratory_asset_catalogue_mismatch=True for exploratory ranking only."
        )

    evaluated_records = [
        r for r in batch.records if r.status == CandidateEvaluationStatus.EVALUATED
    ]
    excluded_records = [
        r for r in batch.records if r.status != CandidateEvaluationStatus.EVALUATED
    ]
    dctx = batch.decision_context
    expected_seeds = tuple(dctx.rollout_seeds)
    r_count = len(expected_seeds)
    if r_count < 1:
        raise ValueError("decision_context.rollout_seeds must contain at least 1 entry.")
    if batch.requested_horizon_steps != dctx.rollout_horizon_steps:
        raise ValueError(
            f"batch.requested_horizon_steps ({batch.requested_horizon_steps}) != "
            f"decision_context.rollout_horizon_steps ({dctx.rollout_horizon_steps})."
        )
    if batch.spread_model_name != dctx.spread_model_name:
        raise ValueError(
            f"batch.spread_model_name ({batch.spread_model_name!r}) != "
            f"decision_context.spread_model_name ({dctx.spread_model_name!r})."
        )
    if batch.follow_on_policy_name != dctx.follow_on_policy_name:
        raise ValueError(
            f"batch.follow_on_policy_name ({batch.follow_on_policy_name!r}) != "
            f"decision_context.follow_on_policy_name ({dctx.follow_on_policy_name!r})."
        )
    if batch.spread_model_crn_mode == _VERIFIED_CRN_MODE and dctx.step_indexed_crn is not True:
        raise ValueError(
            f"batch.spread_model_crn_mode={_VERIFIED_CRN_MODE!r} requires "
            f"decision_context.step_indexed_crn=True (got {dctx.step_indexed_crn!r})."
        )
    if batch.spread_model_crn_mode == _DETERMINISTIC_MODE and dctx.step_indexed_crn is not False:
        raise ValueError(
            f"batch.spread_model_crn_mode={_DETERMINISTIC_MODE!r} requires "
            f"decision_context.step_indexed_crn=False (got {dctx.step_indexed_crn!r})."
        )
    if batch.spread_model_crn_mode == _VERIFIED_CRN_MODE and r_count >= 2:
        if any(
            isinstance(s, (bool, np.bool_)) or not isinstance(s, int) or s < 0
            for s in expected_seeds
        ):
            raise ValueError(
                "VERIFIED_CELLWISE_STEP_INDEXED_CRN multi-seed batch requires non-negative "
                f"integer rollout_seeds (got {expected_seeds!r})."
            )
        if len(set(expected_seeds)) != r_count:
            raise ValueError(
                "VERIFIED_CELLWISE_STEP_INDEXED_CRN multi-seed batch requires distinct "
                f"rollout_seeds (got {expected_seeds!r})."
            )

    # 6. Seed alignment, CRN consistency, comparison-context integrity, horizon_minutes, and tier availability uniformity.
    asset_avail_set: set[bool] = set()
    cost_avail_set: set[bool] = set()
    step_minutes_set: set[float] = set()
    grid_area_set: set[float] = set()
    is_deterministic = batch.spread_model_crn_mode == _DETERMINISTIC_MODE

    for rec in evaluated_records:
        if rec.requested_horizon_steps != batch.requested_horizon_steps:
            raise ValueError(
                f"Candidate {rec.candidate_id!r} requested_horizon_steps "
                f"({rec.requested_horizon_steps}) != batch.requested_horizon_steps "
                f"({batch.requested_horizon_steps})."
            )
        if len(rec.replications) != r_count:
            raise ValueError(
                f"Candidate {rec.candidate_id!r} has {len(rec.replications)} replications, "
                f"expected R={r_count}."
            )
        if tuple(rec.rollout_replication_seeds) != expected_seeds:
            raise ValueError(
                f"Candidate {rec.candidate_id!r} rollout_replication_seeds "
                f"{rec.rollout_replication_seeds} != decision_context.rollout_seeds {expected_seeds}."
            )
        if tuple(rec.executed_steps_per_replication) != tuple(
            rep.metrics.rollout_steps_executed for rep in rec.replications
        ):
            raise ValueError(
                f"Candidate {rec.candidate_id!r} executed_steps_per_replication "
                f"{rec.executed_steps_per_replication} disagrees with replication metrics."
            )
        for rep_idx, rep in enumerate(rec.replications):
            if rep.replication_index != rep_idx:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} has "
                    f"replication_index={rep.replication_index}."
                )
            exp_seed = expected_seeds[rep_idx]
            if rep.rollout_seed != exp_seed:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} seed "
                    f"{rep.rollout_seed!r} != expected CRN seed {exp_seed!r}."
                )
            if (
                batch.spread_model_crn_mode == _VERIFIED_CRN_MODE
                and rep.effective_crn_seed != exp_seed
            ):
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} effective_crn_seed "
                    f"{rep.effective_crn_seed!r} != expected CRN seed {exp_seed!r}."
                )
            m = rep.metrics
            if rep.outcome is not None:
                if rep.outcome.spread_model_name != dctx.spread_model_name:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                        f"outcome.spread_model_name ({rep.outcome.spread_model_name!r}) != "
                        f"decision_context.spread_model_name ({dctx.spread_model_name!r})."
                    )
                if rep.outcome.causal_mode != dctx.causal_mode:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                        f"outcome.causal_mode ({rep.outcome.causal_mode.value}) != "
                        f"decision_context.causal_mode ({dctx.causal_mode.value})."
                    )
                if rep.outcome.start_step != dctx.start_step:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                        f"outcome.start_step ({rep.outcome.start_step}) != "
                        f"decision_context.start_step ({dctx.start_step})."
                    )
                if rep.outcome.steps_executed != m.rollout_steps_executed:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                        f"outcome.steps_executed ({rep.outcome.steps_executed}) != "
                        f"metrics.rollout_steps_executed ({m.rollout_steps_executed})."
                    )
                if rep.outcome.step_indexed_crn != dctx.step_indexed_crn:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                        f"outcome.step_indexed_crn ({rep.outcome.step_indexed_crn!r}) != "
                        f"decision_context.step_indexed_crn ({dctx.step_indexed_crn!r})."
                    )
            rep_ctx = rep.comparison_context
            m_ctx = m.comparison_context
            if rep_ctx != m_ctx:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                    "comparison_context disagrees with metrics.comparison_context "
                    f"({rep_ctx.context_id} vs {m_ctx.context_id})."
                )
            mismatches: list[str] = []
            if rep_ctx.checkpoint_digest != dctx.legacy_checkpoint_digest:
                mismatches.append(
                    f"checkpoint_digest ({rep_ctx.checkpoint_digest!r} != {dctx.legacy_checkpoint_digest!r})"
                )
            if rep_ctx.grid_identity != dctx.grid_identity:
                mismatches.append(
                    f"grid_identity ({rep_ctx.grid_identity!r} != {dctx.grid_identity!r})"
                )
            if rep_ctx.start_step != dctx.start_step:
                mismatches.append(f"start_step ({rep_ctx.start_step} != {dctx.start_step})")
            if rep_ctx.evaluation_horizon_steps != dctx.rollout_horizon_steps:
                mismatches.append(
                    f"evaluation_horizon_steps ({rep_ctx.evaluation_horizon_steps} != {dctx.rollout_horizon_steps})"
                )
            if rep_ctx.causal_mode != dctx.causal_mode:
                mismatches.append(
                    f"causal_mode ({rep_ctx.causal_mode.value} != {dctx.causal_mode.value})"
                )
            if rep_ctx.asset_catalogue_digest != dctx.asset_catalogue_digest:
                mismatches.append(
                    f"asset_catalogue_digest ({rep_ctx.asset_catalogue_digest!r} != {dctx.asset_catalogue_digest!r})"
                )
            if rep_ctx.asset_provenance_kind != dctx.asset_provenance_kind:
                mismatches.append(
                    f"asset_provenance_kind ({rep_ctx.asset_provenance_kind!r} != {dctx.asset_provenance_kind!r})"
                )
            if rep_ctx.forbid_synthetic_assets != dctx.forbid_synthetic_assets:
                mismatches.append(
                    f"forbid_synthetic_assets ({rep_ctx.forbid_synthetic_assets!r} != {dctx.forbid_synthetic_assets!r})"
                )
            if rep_ctx.objective_schema_version != dctx.objective_schema_version:
                mismatches.append(
                    f"objective_schema_version ({rep_ctx.objective_schema_version!r} != {dctx.objective_schema_version!r})"
                )
            if mismatches:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} comparison_context "
                    f"disagrees with batch.decision_context: {'; '.join(mismatches)}."
                )
            if m.containment_is_causal_only != (dctx.causal_mode == CausalMode.CAUSAL_ONLY):
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} "
                    f"containment_is_causal_only={m.containment_is_causal_only!r} contradicts "
                    f"decision_context.causal_mode={dctx.causal_mode.value}."
                )
            if dctx.forbid_synthetic_assets and m.contains_synthetic_assets and m.asset_tier_enabled:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} has "
                    "asset_tier_enabled=True with synthetic assets while forbid_synthetic_assets=True."
                )
            if dctx.asset_provenance_kind == "SYNTHETIC":
                if m.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} reports "
                        "ASSET_EXPOSURE_EVALUATED while decision_context.asset_provenance_kind='SYNTHETIC'."
                    )
                if (
                    dctx.forbid_synthetic_assets
                    and m.asset_exposure_status != AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED
                ):
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} must report "
                        "ASSET_EXPOSURE_REJECTED for synthetic assets when forbid_synthetic_assets=True."
                    )
                if (not dctx.forbid_synthetic_assets) and (
                    m.asset_exposure_status != AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
                ):
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} must report "
                        "ASSET_EXPOSURE_SYNTHETIC when asset_provenance_kind='SYNTHETIC' and "
                        "forbid_synthetic_assets=False."
                    )
                if not m.contains_synthetic_assets or m.verified_real_world_assets:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} contradicts "
                        "decision_context.asset_provenance_kind='SYNTHETIC'."
                    )
            else:
                if m.contains_synthetic_assets or m.asset_exposure_status in (
                    AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC,
                    AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED,
                ):
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} reports synthetic "
                        "asset flags/status while "
                        f"decision_context.asset_provenance_kind={dctx.asset_provenance_kind!r}."
                    )
                if dctx.asset_provenance_kind == "UNAVAILABLE":
                    if (
                        m.asset_exposure_status
                        != AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE
                        or m.asset_tier_enabled
                        or m.verified_real_world_assets
                    ):
                        raise ValueError(
                            f"Candidate {rec.candidate_id!r} replication {rep_idx} contradicts "
                            "decision_context.asset_provenance_kind='UNAVAILABLE'."
                        )
                elif dctx.asset_provenance_kind == "UNKNOWN" and m.verified_real_world_assets:
                    raise ValueError(
                        f"Candidate {rec.candidate_id!r} replication {rep_idx} reports "
                        "verified_real_world_assets=True while decision_context.asset_provenance_kind='UNKNOWN'."
                    )
            if m.containment_status not in (
                ContainmentStatus.CONTAINED_WITHIN_HORIZON,
                ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
            ):
                raise ValueError(
                    f"EVALUATED candidate {rec.candidate_id!r} replication {rep_idx} has "
                    f"non-rankable containment_status={m.containment_status.value}."
                )
            if m.evaluation_horizon_steps != batch.requested_horizon_steps:
                raise ValueError(
                    f"Candidate {rec.candidate_id!r} replication {rep_idx} horizon "
                    f"{m.evaluation_horizon_steps} != batch requested_horizon_steps "
                    f"{batch.requested_horizon_steps}."
                )
            if m.rollout_steps_executed <= 0:
                raise ValueError(
                    f"EVALUATED candidate {rec.candidate_id!r} replication {rep_idx} has "
                    "rollout_steps_executed <= 0."
                )
            asset_avail_set.add(bool(m.asset_tier_enabled))
            cost_avail_set.add(bool(m.cost_tier_enabled))
            step_minutes_set.add(
                float(m.end_elapsed_minutes - m.start_elapsed_minutes) / m.rollout_steps_executed
            )
            grid_area_set.add(float(m.grid_cell_area_ha))

    if len(asset_avail_set) != 1 or len(cost_avail_set) != 1:
        raise ValueError(
            "Inconsistent tier availability flags across EVALUATED replications: "
            f"asset={asset_avail_set}, cost={cost_avail_set}."
        )
    if len(step_minutes_set) != 1:
        raise ValueError(f"Inconsistent step_minutes across replications: {step_minutes_set}.")
    if len(grid_area_set) != 1:
        raise ValueError(f"Inconsistent grid_cell_area_ha across replications: {grid_area_set}.")

    context_asset_avail = next(iter(asset_avail_set))
    context_cost_avail = next(iter(cost_avail_set))
    step_minutes = next(iter(step_minutes_set))
    horizon_minutes = float(batch.requested_horizon_steps) * step_minutes
    grid_area_ha = next(iter(grid_area_set))

    # 7. Objective-tier override validation (Rev 2 §7).
    if cfg.include_asset_tier is True and not context_asset_avail:
        raise ValueError(
            "RankingConfig.include_asset_tier=True requested, but asset tier is unavailable "
            "or rejected in this evaluation batch."
        )
    if cfg.include_cost_tier is True and not context_cost_avail:
        raise ValueError(
            "RankingConfig.include_cost_tier=True requested, but cost tier is unavailable "
            "in this evaluation batch."
        )
    eff_asset_enabled = context_asset_avail if cfg.include_asset_tier is None else cfg.include_asset_tier
    eff_cost_enabled = context_cost_avail if cfg.include_cost_tier is None else cfg.include_cost_tier
    tier_ablation_active = (context_asset_avail and not eff_asset_enabled) or (
        context_cost_avail and not eff_cost_enabled
    )

    # Canonical baseline and challenger ordering (permutation-invariant!).
    base_cid = batch.mandatory_anchor_candidate_ids["nearest_feasible"]
    no_disp_cid = batch.mandatory_anchor_candidate_ids["no_new_dispatch"]
    base_rec = rec_by_cid[base_cid]
    challengers = sorted(
        (r for r in evaluated_records if r.candidate_id != base_cid),
        key=lambda r: (r.canonical_signature, r.candidate_id),
    )
    m_obj = _build_prespecified_metric_set(
        effective_asset_tier_enabled=eff_asset_enabled,
        effective_cost_tier_enabled=eff_cost_enabled,
    )

    # Per-candidate statistical summaries and AggregateLexicographicObjectiveKey.
    stat_by_cid: dict[str, CandidateStatisticalSummary] = {}
    key_by_cid: dict[str, AggregateLexicographicObjectiveKey] = {}
    series_cache: dict[tuple[str, str], list[float]] = {}

    for rec in evaluated_records:
        cid = rec.candidate_id
        crit_s = (
            _summarize_metric(
                "new_exposed_criticality_sum",
                METRIC_UNITS["rollout_new_exposed_criticality_sum"],
                _extract_metric_series(rec, "new_exposed_criticality_sum", horizon_minutes),
                is_deterministic=is_deterministic,
            )
            if context_asset_avail
            else None
        )
        cnt_s = (
            _summarize_metric(
                "new_exposed_assets_count",
                METRIC_UNITS["rollout_new_exposed_assets_count"],
                _extract_metric_series(rec, "new_exposed_assets_count", horizon_minutes),
                is_deterministic=is_deterministic,
            )
            if context_asset_avail
            else None
        )
        ign_vals = _extract_metric_series(rec, "new_ignited_area_ha", horizon_minutes)
        ign_s = _summarize_metric(
            "new_ignited_area_ha",
            METRIC_UNITS["rollout_new_ignited_area_ha"],
            ign_vals,
            is_deterministic=is_deterministic,
        )
        act_vals = _extract_metric_series(rec, "final_active_burning_area_ha", horizon_minutes)
        act_s = _summarize_metric(
            "final_active_burning_area_ha",
            METRIC_UNITS["final_active_burning_area_ha"],
            act_vals,
            is_deterministic=is_deterministic,
        )
        burn_s = _summarize_metric(
            "new_burned_area_ha",
            METRIC_UNITS["rollout_new_burned_area_ha"],
            _extract_metric_series(rec, "new_burned_area_ha", horizon_minutes),
            is_deterministic=is_deterministic,
        )
        cum_s = _summarize_metric(
            "final_cumulative_affected_area_ha",
            METRIC_UNITS["final_cumulative_affected_area_ha"],
            _extract_metric_series(rec, "final_cumulative_affected_area_ha", horizon_minutes),
            is_deterministic=is_deterministic,
        )
        cap_s = (
            _summarize_metric(
                "capacity_consumed_units",
                METRIC_UNITS["rollout_capacity_consumed_units"],
                _extract_metric_series(rec, "capacity_consumed_units", horizon_minutes),
                is_deterministic=is_deterministic,
            )
            if context_cost_avail
            else None
        )
        dist_s = (
            _summarize_metric(
                "travel_distance_m",
                METRIC_UNITS["rollout_travel_distance_m"],
                _extract_metric_series(rec, "travel_distance_m", horizon_minutes),
                is_deterministic=is_deterministic,
            )
            if context_cost_avail
            else None
        )
        fuel_vals = [r.metrics.rollout_fuel_consumed_mass_kg for r in rec.replications]
        fuel_s = (
            _summarize_metric(
                "informational_fuel_consumed_mass_kg",
                METRIC_UNITS["rollout_fuel_consumed_mass_kg"],
                [float(v) for v in fuel_vals],
                is_deterministic=is_deterministic,
            )
            if all(v is not None for v in fuel_vals)
            else None
        )

        # Containment summary (exact Clopper-Pearson + restricted vs conditional time).
        non_cont_vals = _extract_metric_series(rec, "non_containment_rate", horizon_minutes)
        rest_time_vals = _extract_metric_series(
            rec, "restricted_containment_time_minutes", horizon_minutes
        )
        contained_times = [
            float(r.metrics.containment_time_minutes)  # type: ignore[arg-type]
            for r in rec.replications
            if r.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
        ]
        k_cont = len(contained_times)
        nk_cont = r_count - k_cont
        if is_deterministic or r_count < 2:
            cp_lo = cp_hi = None
        else:
            cp_lo, cp_hi = _clopper_pearson_ci(k_cont, r_count, cfg.alpha)
        rest_time_s = _summarize_metric(
            "restricted_containment_time_minutes",
            METRIC_UNITS["containment_time_minutes"],
            rest_time_vals,
            is_deterministic=is_deterministic,
        )
        uncond_time = rest_time_s.mean if nk_cont == 0 else None
        cond_time_s = (
            _summarize_metric(
                "conditional_containment_time_minutes",
                METRIC_UNITS["containment_time_minutes"],
                contained_times,
                is_deterministic=is_deterministic,
            )
            if k_cont > 0
            else None
        )
        cont_s = ContainmentStatisticalSummary(
            sample_size=r_count,
            contained_count=k_cont,
            non_contained_count=nk_cont,
            containment_rate=k_cont / r_count,
            non_containment_rate=nk_cont / r_count,
            containment_rate_ci_low=cp_lo,
            containment_rate_ci_high=cp_hi,
            ci_alpha=cfg.alpha,
            horizon_minutes=horizon_minutes,
            restricted_containment_time_summary=rest_time_s,
            unconditional_containment_time_mean_minutes=uncond_time,
            conditional_containment_time_summary=cond_time_s,
        )

        stat_by_cid[cid] = CandidateStatisticalSummary(
            candidate_id=cid,
            sample_size=r_count,
            context_asset_tier_available=context_asset_avail,
            context_cost_tier_available=context_cost_avail,
            new_exposed_criticality_sum=crit_s,
            new_exposed_assets_count=cnt_s,
            new_ignited_area_ha=ign_s,
            containment=cont_s,
            final_active_burning_area_ha=act_s,
            capacity_consumed_units=cap_s,
            travel_distance_m=dist_s,
            new_burned_area_ha=burn_s,
            final_cumulative_affected_area_ha=cum_s,
            informational_fuel_consumed_mass_kg=fuel_s,
            fuel_metric_informational_only=True,
        )
        key_by_cid[cid] = AggregateLexicographicObjectiveKey(
            asset_tier_enabled=eff_asset_enabled,
            cost_tier_enabled=eff_cost_enabled,
            newly_exposed_criticality_sum_mean=crit_s.mean if eff_asset_enabled and crit_s else None,
            newly_exposed_assets_count_mean=cnt_s.mean if eff_asset_enabled and cnt_s else None,
            rollout_new_ignited_area_ha_mean=ign_s.mean,
            non_containment_rate=cont_s.non_containment_rate,
            restricted_containment_time_minutes_mean=rest_time_s.mean,
            final_active_burning_area_ha_mean=act_s.mean,
            rollout_capacity_consumed_units_mean=cap_s.mean if eff_cost_enabled and cap_s else None,
            rollout_travel_distance_m_mean=dist_s.mean if eff_cost_enabled and dist_s else None,
            sample_size=r_count,
            evaluation_horizon_steps=batch.requested_horizon_steps,
            horizon_minutes=horizon_minutes,
            start_step=batch.decision_context.start_step,
            causal_mode=batch.decision_context.causal_mode,
            grid_cell_area_ha=grid_area_ha,
            decision_context_id=batch.decision_context.decision_context_id,
            tiers=LEXICOGRAPHIC_OBJECTIVE_TIERS,
        )
        # Cache metric series for M_obj.
        for spec in m_obj:
            series_cache[(cid, spec.metric_name)] = _extract_metric_series(
                rec, spec.metric_name, horizon_minutes
            )

    # Dimension 2: inference applicability (independent of completeness).
    if is_deterministic:
        applicability = InferenceApplicability.NOT_APPLICABLE_DETERMINISTIC
    elif r_count < 2:
        applicability = InferenceApplicability.NOT_APPLICABLE_SINGLE_SEED
    elif not challengers:
        applicability = InferenceApplicability.NOT_APPLICABLE_NO_CHALLENGER
    else:
        applicability = InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED

    applicable = applicability == InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED

    # Compute raw per-(challenger, metric) statistics & p-values (if applicable).
    raw_hyps: list[dict[str, Any]] = []
    any_mc = False
    dctx_id = batch.decision_context.decision_context_id
    for cand in challengers:
        for spec in m_obj:
            c_vals = series_cache[(cand.candidate_id, spec.metric_name)]
            b_vals = series_cache[(base_cid, spec.metric_name)]
            is_mcnemar = (
                spec.test_procedure == HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL
            )
            if is_mcnemar:
                n_cb = sum(1 for cv, bv in zip(c_vals, b_vals) if cv == 1.0 and bv == 0.0)
                n_bc = sum(1 for cv, bv in zip(c_vals, b_vals) if cv == 0.0 and bv == 1.0)
                n_eff = n_cb + n_bc
                qsum = n_cb - n_bc
                if not applicable:
                    method = PValueMethod.NOT_COMPUTED
                    p_min_pair = exact_pair = None
                    mc_payload = None
                elif n_eff == 0:
                    method = PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL
                    p_min_pair = (1, 1)
                    exact_pair = (1, 1)
                    mc_payload = None
                else:
                    method = PValueMethod.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL
                    pmin_f = Fraction(1, 1 << (n_eff - 1))
                    p_min_pair = (pmin_f.numerator, pmin_f.denominator)
                    exact_pair = _exact_mcnemar_pvalue(n_cb, n_bc)
                    mc_payload = None
            else:
                n_cb = n_bc = None
                k_diffs = [
                    canonical_quantize_float(cv, cfg.float_tol)
                    - canonical_quantize_float(bv, cfg.float_tol)
                    for cv, bv in zip(c_vals, b_vals)
                ]
                weights = [abs(k) for k in k_diffs if k != 0]
                if sum(weights) >= _INT64_SAFE_MAGNITUDE_LIMIT:
                    raise ValueError("QUANTIZED_MAGNITUDE_EXCEEDS_INT64_SAFE_RANGE")
                n_eff = len(weights)
                qsum = sum(k_diffs)
                t_obs = abs(qsum)
                if not applicable:
                    method = PValueMethod.NOT_COMPUTED
                    p_min_pair = exact_pair = None
                    mc_payload = None
                elif n_eff == 0:
                    method = PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL
                    p_min_pair = (1, 1)
                    exact_pair = (1, 1)
                    mc_payload = None
                elif n_eff <= cfg.exact_enumeration_max_n:
                    method = PValueMethod.EXACT_SIGN_FLIP_ENUMERATION
                    pmin_f = Fraction(1, 1 << (n_eff - 1))
                    p_min_pair = (pmin_f.numerator, pmin_f.denominator)
                    exact_pair = _exact_sign_flip_pvalue(weights, t_obs)
                    mc_payload = None
                else:
                    any_mc = True
                    method = PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE
                    pmin_f = Fraction(1, 1 << (n_eff - 1))
                    p_min_pair = (pmin_f.numerator, pmin_f.denominator)
                    exact_pair = None
                    mc_payload = _monte_carlo_sign_flip(
                        weights,
                        t_obs,
                        decision_context_id=dctx_id,
                        hypothesis_id=f"{cand.candidate_id}::{spec.metric_name}",
                        master_seed=cfg.monte_carlo_master_seed,
                        draws=cfg.monte_carlo_draws,
                    )

            raw_hyps.append(
                {
                    "spec": spec,
                    "cand": cand,
                    "c_vals": c_vals,
                    "b_vals": b_vals,
                    "n_eff": n_eff,
                    "qsum": qsum,
                    "n_cb": n_cb,
                    "n_bc": n_bc,
                    "method": method,
                    "p_min_pair": p_min_pair,
                    "exact_pair": exact_pair,
                    "mc_payload": mc_payload,
                }
            )

    # Dimension 3: confirmatory eligibility (declaration order canonical).
    suppression_reasons: list[ConfirmatorySuppressionReason] = []
    if not applicable:
        suppression_reasons.append(ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE)
    if batch_completeness == RankingCompletenessStatus.INCOMPLETE:
        suppression_reasons.append(ConfirmatorySuppressionReason.BATCH_INCOMPLETE)
    if asset_match is not True:
        suppression_reasons.append(ConfirmatorySuppressionReason.ASSET_IDENTITY_NOT_VERIFIED_MATCH)
    if tier_ablation_active:
        suppression_reasons.append(
            ConfirmatorySuppressionReason.AVAILABLE_OBJECTIVE_TIER_DISABLED_BY_OVERRIDE
        )
    if applicable and (
        batch.spread_model_crn_mode != _VERIFIED_CRN_MODE
        or batch.decision_context.step_indexed_crn is not True
    ):
        suppression_reasons.append(ConfirmatorySuppressionReason.SPREAD_MODEL_CRN_NOT_VERIFIED)
    if any_mc:
        suppression_reasons.append(
            ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS
        )

    supp_reasons_t = tuple(suppression_reasons)
    confirmatory_status = (
        ConfirmatoryInferenceStatus.ENABLED
        if not supp_reasons_t
        else ConfirmatoryInferenceStatus.SUPPRESSED
    )

    # Family cardinalities (D3): suppression never erases prespecified_family_cardinality!
    prespec_k: int | None = (
        len(challengers) * len(m_obj)
        if (batch_completeness == RankingCompletenessStatus.COMPLETE and applicable)
        else None
    )
    conf_k: int | None = (
        prespec_k if confirmatory_status == ConfirmatoryInferenceStatus.ENABLED else None
    )

    # Run exact-rational Holm step-down ONLY when ENABLED (never called otherwise!).
    holm_out: dict[str, tuple[int, Fraction]] = {}
    if confirmatory_status == ConfirmatoryInferenceStatus.ENABLED:
        holm_entries: list[tuple[str, Fraction, tuple[Any, ...]]] = []
        for item in raw_hyps:
            ex_n, ex_d = item["exact_pair"]
            cand = item["cand"]
            spec = item["spec"]
            hid = f"{cand.candidate_id}::{spec.metric_name}"
            tie_key = (
                cand.canonical_signature,
                cand.candidate_id,
                spec.tier_index,
                spec.sub_tier_index,
            )
            holm_entries.append((hid, Fraction(ex_n, ex_d), tie_key))
        holm_out = _holm_step_down(holm_entries)

    # Materialize immutable hypothesis records.
    hyp_role = (
        HypothesisRole.NOT_TESTED
        if not applicable
        else (
            HypothesisRole.CONFIRMATORY_FAMILY_MEMBER
            if confirmatory_status == ConfirmatoryInferenceStatus.ENABLED
            else HypothesisRole.EXPLORATORY_UNADJUSTED
        )
    )
    hyp_records: list[CandidateMetricHypothesisResult] = []
    hyp_by_cid: dict[str, dict[str, CandidateMetricHypothesisResult]] = {
        c.candidate_id: {} for c in evaluated_records
    }
    mc_count = 0
    for item in raw_hyps:
        spec = item["spec"]
        cand = item["cand"]
        hid = f"{cand.candidate_id}::{spec.metric_name}"
        if item["method"] == PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE:
            mc_count += 1
        if confirmatory_status == ConfirmatoryInferenceStatus.ENABLED:
            step_i, adj_f = holm_out[hid]
            holm_adj_pair: tuple[int, int] | None = (adj_f.numerator, adj_f.denominator)
            pmin_n, pmin_d = item["p_min_pair"]
            hm_f = min(Fraction(1, 1), prespec_k * Fraction(pmin_n, pmin_d))  # type: ignore[operator]
            holm_fam_min_pair: tuple[int, int] | None = (hm_f.numerator, hm_f.denominator)
        else:
            step_i = None
            holm_adj_pair = None
            holm_fam_min_pair = None
        hr = _build_hypothesis_record(
            spec=spec,
            cand=cand,
            base=base_rec,
            cand_vals=item["c_vals"],
            base_vals=item["b_vals"],
            horizon_minutes=horizon_minutes,
            cfg=cfg,
            role=hyp_role,
            method=item["method"],
            qsum=item["qsum"],
            n_eff=item["n_eff"],
            n_cb=item["n_cb"],
            n_bc=item["n_bc"],
            p_min_pair=item["p_min_pair"],
            exact_pair=item["exact_pair"],
            mc_payload=item["mc_payload"],
            holm_step_index=step_i,
            holm_adj_pair=holm_adj_pair,
            holm_fam_min_pair=holm_fam_min_pair,
        )
        hyp_records.append(hr)
        hyp_by_cid[cand.candidate_id][spec.metric_name] = hr

    # Build paired baseline comparisons for every EVALUATED candidate.
    comp_by_cid: dict[str, PairedBaselineComparison] = {}
    for rec in evaluated_records:
        cid = rec.candidate_id
        paired_m: dict[str, PairedMetricComparison] = {}
        for spec in m_obj:
            if spec.metric_name == "non_containment_rate":
                continue
            paired_m[spec.metric_name] = _build_paired_metric_comparison(
                spec.metric_name,
                spec.units,
                series_cache[(cid, spec.metric_name)],
                series_cache[(base_cid, spec.metric_name)],
                quantum=cfg.float_tol,
                is_deterministic=is_deterministic,
            )
        # Containment 2x2 table + restricted vs jointly-contained time delta.
        c_nc = series_cache[(cid, "non_containment_rate")]
        b_nc = series_cache[(base_cid, "non_containment_rate")]
        n11 = sum(1 for cv, bv in zip(c_nc, b_nc) if cv == 0.0 and bv == 0.0)
        n10 = sum(1 for cv, bv in zip(c_nc, b_nc) if cv == 0.0 and bv == 1.0)  # n_bc
        n01 = sum(1 for cv, bv in zip(c_nc, b_nc) if cv == 1.0 and bv == 0.0)  # n_cb
        n00 = sum(1 for cv, bv in zip(c_nc, b_nc) if cv == 1.0 and bv == 1.0)
        disc = n10 + n01
        if is_deterministic or r_count < 2:
            mcn_n = mcn_d = None
            mcn_disp: float | None = None
        else:
            mcn_n, mcn_d = _exact_mcnemar_pvalue(n01, n10)
            mcn_disp = mcn_n / mcn_d
        rest_delta = paired_m["restricted_containment_time_minutes"]
        jc_c: list[float] = []
        jc_b: list[float] = []
        for rc, rb in zip(rec.replications, base_rec.replications):
            if (
                rc.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
                and rb.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
            ):
                jc_c.append(float(rc.metrics.containment_time_minutes))  # type: ignore[arg-type]
                jc_b.append(float(rb.metrics.containment_time_minutes))  # type: ignore[arg-type]
        jc_delta = (
            _build_paired_metric_comparison(
                "jointly_contained_time_minutes",
                METRIC_UNITS["containment_time_minutes"],
                jc_c,
                jc_b,
                quantum=cfg.float_tol,
                is_deterministic=is_deterministic,
            )
            if jc_c
            else None
        )
        cont_comp = PairedContainmentComparison(
            sample_size=r_count,
            concordant_both_contained=n11,
            candidate_only_contained=n10,
            baseline_only_contained=n01,
            concordant_both_not_contained=n00,
            discordant_count=disc,
            non_containment_rate_delta=(math.fsum(c_nc) - math.fsum(b_nc)) / r_count,
            exact_mcnemar_pvalue_numerator=mcn_n,
            exact_mcnemar_pvalue_denominator=mcn_d,
            exact_mcnemar_pvalue_display=mcn_disp,
            restricted_containment_time_delta=rest_delta,
            jointly_contained_time_delta=jc_delta,
        )

        # Descriptive empirical relation & tie-break attribution.
        if cid == base_cid:
            emp_rel = EmpiricalBaselineRelation.IDENTICAL_TO_BASELINE
            dec_tier = dec_metric = None
        else:
            cmp_dir, dec_tier, dec_metric = _find_deciding_tier_and_metric(
                key_by_cid[cid], key_by_cid[base_cid], float_tol=cfg.float_tol
            )
            if is_deterministic:
                emp_rel = (
                    EmpiricalBaselineRelation.DETERMINISTIC_STRICTLY_BETTER
                    if cmp_dir < 0
                    else (
                        EmpiricalBaselineRelation.DETERMINISTIC_STRICTLY_WORSE
                        if cmp_dir > 0
                        else EmpiricalBaselineRelation.DETERMINISTIC_TIED
                    )
                )
            else:
                emp_rel = (
                    EmpiricalBaselineRelation.STOCHASTIC_EMPIRICAL_MEAN_BETTER
                    if cmp_dir < 0
                    else (
                        EmpiricalBaselineRelation.STOCHASTIC_EMPIRICAL_MEAN_WORSE
                        if cmp_dir > 0
                        else EmpiricalBaselineRelation.STOCHASTIC_EMPIRICAL_MEAN_TIED
                    )
                )

        m_ev = hyp_by_cid[cid]
        if confirmatory_status == ConfirmatoryInferenceStatus.ENABLED and cid != base_cid:
            rej_neg: tuple[str, ...] | None = tuple(
                s.metric_name
                for s in m_obj
                if m_ev[s.metric_name].holm_rejected_null is True
                and m_ev[s.metric_name].quantized_sum_direction < 0
            )
            rej_pos: tuple[str, ...] | None = tuple(
                s.metric_name
                for s in m_obj
                if m_ev[s.metric_name].holm_rejected_null is True
                and m_ev[s.metric_name].quantized_sum_direction > 0
            )
        else:
            rej_neg = rej_pos = None

        comp_by_cid[cid] = PairedBaselineComparison(
            candidate_id=cid,
            baseline_candidate_id=base_cid,
            empirical_relation=emp_rel,
            empirical_deciding_tier_name=dec_tier,
            empirical_deciding_metric_name=dec_metric,
            paired_metrics=paired_m,
            containment_comparison=cont_comp,
            metric_evidence=m_ev,
            holm_rejected_metrics_quantized_sum_negative=rej_neg,
            holm_rejected_metrics_quantized_sum_positive=rej_pos,
        )

    # Pure tie-preserving empirical-mean lexicographic ranking (no len(tactical_signature)!).
    sort_items = sorted(
        evaluated_records,
        key=lambda r: (
            key_by_cid[r.candidate_id].as_comparison_tuple(float_tol=cfg.float_tol),
            r.canonical_signature,
            r.candidate_id,
        ),
    )
    tuple_groups: dict[tuple[Any, ...], list[str]] = {}
    for rec in sort_items:
        tk = key_by_cid[rec.candidate_id].as_comparison_tuple(float_tol=cfg.float_tol)
        tuple_groups.setdefault(tk, []).append(rec.candidate_id)

    ranked_records: list[RankedCandidateRecord] = []
    prev_tk: tuple[Any, ...] | None = None
    cur_comp_rank = 0
    cur_dense_rank = 0
    for pos, rec in enumerate(sort_items, start=1):
        tk = key_by_cid[rec.candidate_id].as_comparison_tuple(float_tol=cfg.float_tol)
        if tk != prev_tk:
            cur_comp_rank = pos
            cur_dense_rank += 1
            prev_tk = tk
        tied_ids = tuple(cid for cid in tuple_groups[tk] if cid != rec.candidate_id)
        ranked_records.append(
            RankedCandidateRecord(
                candidate_id=rec.candidate_id,
                canonical_signature=rec.canonical_signature,
                tactical_signature=rec.tactical_signature,
                category=rec.category,
                secondary_categories=rec.secondary_categories,
                is_mandatory_anchor=rec.is_mandatory_anchor,
                mandatory_anchor_roles=rec.mandatory_anchor_roles,
                objective_rank=cur_comp_rank,
                dense_objective_rank=cur_dense_rank,
                tied_with_candidate_ids=tied_ids,
                aggregate_objective_key=key_by_cid[rec.candidate_id],
                statistical_summary=stat_by_cid[rec.candidate_id],
                baseline_comparison=comp_by_cid[rec.candidate_id],
                evaluation_record=rec,
            )
        )

    excluded_out = tuple(
        ExcludedCandidateRecord(
            candidate_id=r.candidate_id,
            canonical_signature=r.canonical_signature,
            status=r.status,
            is_mandatory_anchor=r.is_mandatory_anchor,
            mandatory_anchor_roles=r.mandatory_anchor_roles,
            error_type=r.error_type,
            error_message=r.error_message,
            evaluation_record=r,
        )
        for r in sorted(excluded_records, key=lambda x: (x.canonical_signature, x.candidate_id))
    )

    best_recs = [rr for rr in ranked_records if rr.objective_rank == 1]
    best_ids = tuple(rr.candidate_id for rr in best_recs)

    # Official-ranking eligibility (independent of confirmatory inference!).
    ineligibility: list[str] = []
    if batch_completeness == RankingCompletenessStatus.INCOMPLETE:
        ineligibility.append("BATCH_INCOMPLETE")
    if asset_match is False:
        ineligibility.append("ASSET_CATALOGUE_MISMATCH")
    elif asset_match is None:
        ineligibility.append("ASSET_IDENTITY_UNVERIFIED")
    if context_asset_avail and not eff_asset_enabled:
        ineligibility.append("AVAILABLE_ASSET_TIER_DISABLED_BY_OVERRIDE")
    if context_cost_avail and not eff_cost_enabled:
        ineligibility.append("AVAILABLE_COST_TIER_DISABLED_BY_OVERRIDE")
    inelig_t = tuple(ineligibility)
    official_eligible = len(inelig_t) == 0

    # Winner selection (sole active policy: EMPIRICAL_MEAN_LEXICOGRAPHIC).
    if official_eligible:
        best_id_set = set(best_ids)
        if base_cid in best_id_set:
            winner_cid: str | None = base_cid
        elif no_disp_cid in best_id_set:
            winner_cid = no_disp_cid
        else:
            winner_cid = min(
                best_recs, key=lambda rr: (rr.canonical_signature, rr.candidate_id)
            ).candidate_id
        winner_from_tie = len(best_ids) > 1
    else:
        winner_cid = None
        winner_from_tie = False

    # Warnings in exact canonical order (Rev 2.3 §5.1).
    warns: list[str] = []
    for sr in supp_reasons_t:
        warns.append(f"{WARNING_CONFIRMATORY_SUPPRESSED_PREFIX}{sr.value}")
    if any(h.hypothesis_role == HypothesisRole.EXPLORATORY_UNADJUSTED for h in hyp_records):
        warns.append(WARNING_EXPLORATORY_PVALUES_UNADJUSTED)
    if mc_count > 0:
        warns.append(WARNING_MC_EXPLORATORY_ONLY)
    if applicable and r_count > cfg.exact_enumeration_max_n:
        warns.append(WARNING_REPLICATIONS_EXCEED_EXACT_LIMIT)
    if batch_completeness == RankingCompletenessStatus.INCOMPLETE:
        warns.append(WARNING_BATCH_TRUNCATION_DEPENDENT)
        warns.append(WARNING_INCREASED_BUDGET_RERUN)
        warns.append(WARNING_EXPLORATORY_INCOMPLETE_BATCH)
    if asset_match is False:
        warns.append(WARNING_EXPLORATORY_ASSET_MISMATCH)
    elif asset_match is None:
        warns.append(WARNING_EXPLORATORY_ASSET_UNVERIFIED)
    if tier_ablation_active:
        warns.append(WARNING_EXPLORATORY_TIER_ABLATION)

    # Limitations: exact REQUIRED_SCOPE_LIMITATIONS prefix + appended items (Rev 2.3 §5.2).
    lims: list[str] = list(REQUIRED_SCOPE_LIMITATIONS)
    lims.append(
        "SYMMETRY_NULL_REJECTION_IS_NOT_A_MEAN_DIFFERENCE_CLAIM: Rejection of the symmetry null "
        "does not establish a population mean difference; skewed zero-mean differences can also reject."
    )
    lims.append(
        "NO_LEXICOGRAPHIC_STATISTICAL_SUPERIORITY_WITHOUT_PRESPECIFIED_MARGINS: Formal lexicographic "
        "statistical superiority requires pre-specified equivalence or non-inferiority margins across "
        "higher-priority tiers, which are intentionally not fabricated."
    )
    lims.append(
        "CONFIRMATORY_READING_REQUIRES_PREDECLARED_CONFIGURATION: R, seeds, budgets, alpha, float_tol, "
        "and exact_enumeration_max_n must be fixed before inspecting outcomes; reruns with increased "
        "budgets after inspection are not the original confirmatory experiment."
    )
    lims.append(
        "MONTE_CARLO_REPRODUCIBILITY_IS_NOT_STATISTICAL_VALIDITY: Deterministic PCG64 seeding ensures "
        "reproducibility only; Monte Carlo estimates and exceedance intervals do not establish "
        "inferential validity or family-wise error control."
    )
    if not is_deterministic:
        lims.append(
            "EMPIRICAL_MEAN_WINNER_NOT_HIERARCHICAL_TEST: Any selected winner uses empirical sample-mean "
            "lexicographic ranking accompanied by metric-level Holm evidence, not hierarchical hypothesis testing."
        )

    return CandidateRankingResult(
        decision_context=batch.decision_context,
        ranking_config=cfg,
        spread_model_name=batch.spread_model_name,
        spread_model_crn_mode=batch.spread_model_crn_mode,
        follow_on_policy_name=batch.follow_on_policy_name,
        effective_asset_tier_enabled=eff_asset_enabled,
        effective_cost_tier_enabled=eff_cost_enabled,
        context_asset_tier_available=context_asset_avail,
        context_cost_tier_available=context_cost_avail,
        tier_ablation_override_active=tier_ablation_active,
        asset_catalogue_matches_generation=asset_match,
        generation_asset_catalogue_digest=batch.generation_asset_catalogue_digest,
        generation_asset_provenance_kind=batch.generation_asset_provenance_kind,
        official_ranking_scope=OFFICIAL_RANKING_SCOPE,
        operational_validation_status=OperationalValidationStatus.NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES,
        operational_certification=False,
        batch_completeness=batch_completeness,
        batch_incompleteness_reasons=incompleteness_reasons,
        inference_applicability=applicability,
        confirmatory_inference=confirmatory_status,
        confirmatory_suppression_reasons=supp_reasons_t,
        prespecified_family_cardinality=prespec_k,
        confirmatory_family_cardinality=conf_k,
        monte_carlo_hypothesis_count=mc_count,
        metric_hypotheses=tuple(hyp_records),
        ranked_candidates=tuple(ranked_records),
        excluded_candidates=excluded_out,
        best_objective_candidate_ids=best_ids,
        official_ranking_eligible=official_eligible,
        official_ineligibility_reasons=inelig_t,
        official_winner_candidate_id=winner_cid,
        winner_resolved_from_objective_tie=winner_from_tie,
        mandatory_anchor_candidate_ids=dict(batch.mandatory_anchor_candidate_ids),
        warnings=tuple(warns),
        limitations=tuple(lims),
        source_batch_warnings=tuple(batch.warnings),
        source_batch_limitations=tuple(batch.limitations),
        diagnostics={
            "decision_context_id": dctx_id,
            "horizon_minutes": horizon_minutes,
            "step_minutes": step_minutes,
            "replication_count": r_count,
            "evaluated_candidates_count": len(evaluated_records),
            "challenger_count": len(challengers),
            "objective_metric_count": len(m_obj),
            "alpha_fraction": f"{cfg.alpha_fraction.numerator}/{cfg.alpha_fraction.denominator}",
            "exact_enumeration_max_n": cfg.exact_enumeration_max_n,
        },
    )

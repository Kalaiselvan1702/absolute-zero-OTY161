"""Leakage-aware binary classifier evaluation, curves, and baseline comparison."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute exact trapezoidal / rank-based ROC-AUC; None if only one class exists."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    s_ord = s[order]
    # Collect TPR, FPR at every unique threshold block (handles tied scores cleanly).
    tps = np.cumsum(y_ord)
    fps = np.cumsum(1 - y_ord)
    distinct = np.r_[np.nonzero(np.diff(s_ord))[0], len(y_ord) - 1]
    tpr = np.r_[0.0, tps[distinct] / float(n_pos)]
    fpr = np.r_[0.0, fps[distinct] / float(n_neg)]
    return float(np.trapezoid(tpr, fpr))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute step-integral Average Precision (PR-AUC); None if no positive examples."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    s_ord = s[order]
    tps = np.cumsum(y_ord)
    fps = np.cumsum(1 - y_ord)
    distinct = np.r_[np.nonzero(np.diff(s_ord))[0], len(y_ord) - 1]
    rec = np.r_[0.0, tps[distinct] / float(n_pos)]
    prec_vals = tps[distinct] / np.maximum(1.0, (tps[distinct] + fps[distinct]))
    # Standard right-step Average Precision sum((R_i - R_{i-1}) * P_i)
    return float(np.sum(np.diff(rec) * prec_vals))


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute reliability diagram bins and Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred: list[float | None] = []
    frac_pos: list[float | None] = []
    counts: list[int] = []
    ece = 0.0
    n_total = len(y)

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(mask.sum())
        counts.append(cnt)
        if cnt > 0:
            mp = float(p[mask].mean())
            fp = float(y[mask].mean())
            mean_pred.append(round(mp, 4))
            frac_pos.append(round(fp, 4))
            ece += (cnt / max(1, n_total)) * abs(fp - mp)
        else:
            mean_pred.append(None)
            frac_pos.append(None)

    return {
        "n_bins": n_bins,
        "bin_edges": [round(float(e), 4) for e in edges],
        "mean_predicted_probability": mean_pred,
        "fraction_of_positives": frac_pos,
        "bin_counts": counts,
        "expected_calibration_error": round(float(ece), 6),
    }


@dataclass(frozen=True)
class ModelEvaluationReport:
    """Comprehensive out-of-sample evaluation metrics (never relying on accuracy alone)."""

    n_samples: int
    n_positives: int
    n_negatives: int
    prevalence: float
    decision_threshold: float
    is_calibrated_probability: bool
    precision: float
    recall: float
    f1_score: float
    pr_auc: float | None
    roc_auc: float | None
    brier_score: float | None
    confusion_matrix: dict[str, int]
    class_metrics: dict[str, dict[str, float | int]]
    calibration_curve: dict[str, Any] | None = None
    confidence_intervals_95: dict[str, tuple[float, float]] | None = None
    confidence_interval_note: str = ""
    baseline_comparison: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_positives": self.n_positives,
            "n_negatives": self.n_negatives,
            "prevalence": round(self.prevalence, 6),
            "decision_threshold": self.decision_threshold,
            "is_calibrated_probability": self.is_calibrated_probability,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
            "roc_auc": round(self.roc_auc, 4) if self.roc_auc is not None else None,
            "brier_score": round(self.brier_score, 6) if self.brier_score is not None else None,
            "confusion_matrix": dict(self.confusion_matrix),
            "class_metrics": dict(self.class_metrics),
            "calibration_curve": self.calibration_curve,
            "confidence_intervals_95": (
                {k: [round(v[0], 4), round(v[1], 4)] for k, v in self.confidence_intervals_95.items()}
                if self.confidence_intervals_95 is not None
                else None
            ),
            "confidence_interval_note": self.confidence_interval_note,
            "baseline_comparison": dict(self.baseline_comparison),
        }


def _binary_classification_metrics(
    y: np.ndarray,
    preds: np.ndarray,
) -> tuple[float, float, float, dict[str, int], dict[str, dict[str, float | int]]]:
    tp = int(((y == 1) & (preds == 1)).sum())
    fp = int(((y == 0) & (preds == 1)).sum())
    fn = int(((y == 1) & (preds == 0)).sum())
    tn = int(((y == 0) & (preds == 0)).sum())

    prec_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (
        2.0 * prec_pos * rec_pos / (prec_pos + rec_pos)
        if (prec_pos + rec_pos) > 0
        else 0.0
    )

    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (
        2.0 * prec_neg * rec_neg / (prec_neg + rec_neg)
        if (prec_neg + rec_neg) > 0
        else 0.0
    )

    cm = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    class_m = {
        "negative_0": {
            "precision": round(prec_neg, 4),
            "recall": round(rec_neg, 4),
            "f1": round(f1_neg, 4),
            "support": int((y == 0).sum()),
        },
        "positive_1": {
            "precision": round(prec_pos, 4),
            "recall": round(rec_pos, 4),
            "f1": round(f1_pos, 4),
            "support": int((y == 1).sum()),
        },
    }
    return prec_pos, rec_pos, f1_pos, cm, class_m


def evaluate_binary_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    is_calibrated_probability: bool,
    decision_threshold: float = 0.5,
    heuristic_baseline_scores: np.ndarray | None = None,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> ModelEvaluationReport:
    """Evaluate binary ignition predictions with ranking, calibration, and baseline metrics."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError(f"y_true shape {y.shape} != scores shape {s.shape}")
    if len(y) == 0:
        raise ValueError("Cannot evaluate empty prediction vector.")

    n = int(len(y))
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    prev = float(n_pos / n)

    preds = (s >= float(decision_threshold)).astype(np.int64)
    prec, rec, f1, cm, class_m = _binary_classification_metrics(y, preds)
    pr_auc = compute_pr_auc(y, s)
    roc_auc = compute_roc_auc(y, s)

    if is_calibrated_probability:
        p_clip = np.clip(s, 0.0, 1.0)
        brier: float | None = float(np.mean((p_clip - y.astype(np.float64)) ** 2))
        cal_curve: dict[str, Any] | None = compute_calibration_curve(y, p_clip)
    else:
        brier = None
        cal_curve = None

    # Bootstrap 95% confidence intervals only when test split is adequately powered.
    ci_95: dict[str, tuple[float, float]] | None = None
    ci_note = ""
    if n >= 20 and min(n_pos, n_neg) >= 5 and n_bootstrap >= 50:
        rng = np.random.default_rng(seed)
        pos_idx = np.nonzero(y == 1)[0]
        neg_idx = np.nonzero(y == 0)[0]
        pr_samples: list[float] = []
        roc_samples: list[float] = []
        f1_samples: list[float] = []
        for _ in range(n_bootstrap):
            b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            b_idx = np.concatenate([b_pos, b_neg])
            by, bs = y[b_idx], s[b_idx]
            bp = compute_pr_auc(by, bs)
            br = compute_roc_auc(by, bs)
            _, _, bf1, _, _ = _binary_classification_metrics(by, (bs >= decision_threshold).astype(np.int64))
            if bp is not None:
                pr_samples.append(bp)
            if br is not None:
                roc_samples.append(br)
            f1_samples.append(bf1)
        ci_95 = {}
        if pr_samples:
            ci_95["pr_auc"] = (
                float(np.percentile(pr_samples, 2.5)),
                float(np.percentile(pr_samples, 97.5)),
            )
        if roc_samples:
            ci_95["roc_auc"] = (
                float(np.percentile(roc_samples, 2.5)),
                float(np.percentile(roc_samples, 97.5)),
            )
        ci_95["f1_score"] = (
            float(np.percentile(f1_samples, 2.5)),
            float(np.percentile(f1_samples, 97.5)),
        )
        ci_note = f"Stratified bootstrap 95% CIs ({n_bootstrap} resamples, seed={seed})."
    else:
        ci_note = (
            f"Bootstrap CIs omitted: held-out split too small (n={n}, pos={n_pos}, neg={n_neg}; "
            "requires n>=20 and min(pos,neg)>=5)."
        )

    baseline_comp: dict[str, Any] = {
        "no_skill_prevalence_pr_auc": round(prev, 4),
        "random_roc_auc": 0.5,
    }
    if heuristic_baseline_scores is not None:
        hs = np.asarray(heuristic_baseline_scores, dtype=np.float64).reshape(-1)
        h_pr = compute_pr_auc(y, hs)
        h_roc = compute_roc_auc(y, hs)
        baseline_comp["heuristic_baseline_pr_auc"] = round(h_pr, 4) if h_pr is not None else None
        baseline_comp["heuristic_baseline_roc_auc"] = round(h_roc, 4) if h_roc is not None else None
        if pr_auc is not None and h_pr is not None:
            baseline_comp["pr_auc_delta_vs_heuristic"] = round(pr_auc - h_pr, 4)
        if roc_auc is not None and h_roc is not None:
            baseline_comp["roc_auc_delta_vs_heuristic"] = round(roc_auc - h_roc, 4)

    return ModelEvaluationReport(
        n_samples=n,
        n_positives=n_pos,
        n_negatives=n_neg,
        prevalence=prev,
        decision_threshold=float(decision_threshold),
        is_calibrated_probability=is_calibrated_probability,
        precision=prec,
        recall=rec,
        f1_score=f1,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        brier_score=brier,
        confusion_matrix=cm,
        class_metrics=class_m,
        calibration_curve=cal_curve,
        confidence_intervals_95=ci_95,
        confidence_interval_note=ci_note,
        baseline_comparison=baseline_comp,
    )

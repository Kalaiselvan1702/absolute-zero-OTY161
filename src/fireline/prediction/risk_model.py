"""Offline tabular ignition classifiers, model artifact persistence & inference."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.prediction.calibration import ProbabilityCalibrator
from fireline.prediction.contracts import (
    CALIBRATED_ML_OUTPUT_SEMANTICS,
    UNCALIBRATED_ML_OUTPUT_SEMANTICS,
    CalibrationMethod,
    ClassifierKind,
    ExtractedFeatureBundle,
    IgnitionRiskMode,
    IgnitionRiskResult,
    RiskCategory,
)
from fireline.prediction.features import extract_environmental_features

_PROB_EPS = 1e-7


@dataclass
class _TreeNode:
    """Compact binary regression/probability CART node with path attribution."""

    node_value: float
    feature_idx: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_idx < 0 or self.left is None or self.right is None

    def to_dict(self) -> dict[str, Any]:
        if self.is_leaf:
            return {"v": self.node_value}
        return {
            "v": self.node_value,
            "f": self.feature_idx,
            "t": self.threshold,
            "l": self.left.to_dict(),  # type: ignore[union-attr]
            "r": self.right.to_dict(),  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "_TreeNode":
        if "f" not in payload:
            return cls(node_value=float(payload["v"]))
        return cls(
            node_value=float(payload["v"]),
            feature_idx=int(payload["f"]),
            threshold=float(payload["t"]),
            left=cls.from_dict(payload["l"]),
            right=cls.from_dict(payload["r"]),
        )


def _fit_cart_tree(
    X: np.ndarray,
    targets: np.ndarray,
    sample_weight: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int,
    max_features: int | None,
    rng: np.random.Generator,
    feature_importances: np.ndarray,
) -> _TreeNode:
    n_features = X.shape[1]

    def _build(indices: np.ndarray, depth: int) -> _TreeNode:
        w = sample_weight[indices]
        y = targets[indices]
        w_sum = float(w.sum())
        mean_val = float(np.sum(w * y) / w_sum) if w_sum > 0 else 0.0

        if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
            return _TreeNode(node_value=mean_val)
        if float(np.max(y) - np.min(y)) <= 1e-12:
            return _TreeNode(node_value=mean_val)

        if max_features is not None and max_features < n_features:
            cand_feats = rng.choice(n_features, size=max_features, replace=False)
        else:
            cand_feats = np.arange(n_features)

        parent_sse = float(np.sum(w * ((y - mean_val) ** 2)))
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        best_left: np.ndarray | None = None
        best_right: np.ndarray | None = None

        for fidx in cand_feats:
            col = X[indices, int(fidx)]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 16:
                qs = np.linspace(0.05, 0.95, 15)
                thresholds = np.unique(np.quantile(col, qs))
            else:
                thresholds = 0.5 * (uniq[:-1] + uniq[1:])

            for thr in thresholds:
                left_mask = col <= thr
                n_left = int(left_mask.sum())
                n_right = len(indices) - n_left
                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue
                w_l = w[left_mask]
                w_r = w[~left_mask]
                wl_sum = float(w_l.sum())
                wr_sum = float(w_r.sum())
                if wl_sum <= 0.0 or wr_sum <= 0.0:
                    continue
                yl = y[left_mask]
                yr = y[~left_mask]
                ml = float(np.sum(w_l * yl) / wl_sum)
                mr = float(np.sum(w_r * yr) / wr_sum)
                child_sse = float(np.sum(w_l * ((yl - ml) ** 2)) + np.sum(w_r * ((yr - mr) ** 2)))
                gain = parent_sse - child_sse
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = int(fidx)
                    best_thresh = float(thr)
                    best_left = indices[left_mask]
                    best_right = indices[~left_mask]

        if best_feat < 0 or best_left is None or best_right is None:
            return _TreeNode(node_value=mean_val)

        feature_importances[best_feat] += best_gain
        return _TreeNode(
            node_value=mean_val,
            feature_idx=best_feat,
            threshold=best_thresh,
            left=_build(best_left, depth + 1),
            right=_build(best_right, depth + 1),
        )

    return _build(np.arange(len(targets), dtype=np.int64), 0)


def _predict_tree_and_contrib(
    node: _TreeNode,
    X: np.ndarray,
    *,
    newton_leaves: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict leaf values and exact root-to-leaf signed feature attributions."""
    del newton_leaves
    n, d = X.shape
    preds = np.zeros(n, dtype=np.float64)
    contrib = np.zeros((n, d), dtype=np.float64)

    def _walk(cur: _TreeNode, mask: np.ndarray) -> None:
        if not mask.any():
            return
        if cur.is_leaf:
            preds[mask] = cur.node_value
            return
        go_left = mask & (X[:, cur.feature_idx] <= cur.threshold)
        go_right = mask & (~go_left)
        if go_left.any() and cur.left is not None:
            contrib[go_left, cur.feature_idx] += cur.left.node_value - cur.node_value
            _walk(cur.left, go_left)
        if go_right.any() and cur.right is not None:
            contrib[go_right, cur.feature_idx] += cur.right.node_value - cur.node_value
            _walk(cur.right, go_right)

    _walk(node, np.ones(n, dtype=bool))
    return preds, contrib


def _validate_feature_matrix(X: np.ndarray, *, expected_cols: int | None = None, name: str = "X") -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {Xf.shape}")
    if expected_cols is not None and Xf.shape[1] != expected_cols:
        raise ValueError(
            f"{name} feature count ({Xf.shape[1]}) does not match fitted model ({expected_cols})"
        )
    if not np.isfinite(Xf).all():
        raise ValueError(f"{name} contains non-finite values.")
    return Xf


class LogisticRegressionClassifier:
    """Native NumPy/SciPy L2-regularized balanced logistic regression (not scikit-learn)."""

    kind: ClassifierKind = ClassifierKind.LOGISTIC_REGRESSION

    def __init__(self, l2_reg: float = 1.0, balance_classes: bool = True) -> None:
        if not np.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError(f"l2_reg must be finite and >= 0, got {l2_reg}")
        self.l2_reg = float(l2_reg)
        self.balance_classes = bool(balance_classes)
        self.mean_: np.ndarray = np.array([], dtype=np.float64)
        self.std_: np.ndarray = np.array([], dtype=np.float64)
        self.coef_: np.ndarray = np.array([], dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "LogisticRegressionClassifier":
        del seed
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64).reshape(-1)
        self.mean_ = Xf.mean(axis=0)
        self.std_ = np.maximum(Xf.std(axis=0), 1e-8)
        Z = (Xf - self.mean_) / self.std_

        n = len(yf)
        if self.balance_classes:
            n_pos = max(1.0, float((yf == 1).sum()))
            n_neg = max(1.0, float((yf == 0).sum()))
            sw = np.where(yf == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
        else:
            sw = np.ones(n, dtype=np.float64)

        d = Z.shape[1]

        def _obj(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = w_vec[:-1], float(w_vec[-1])
            logits = np.clip(Z @ w + b, -40.0, 40.0)
            p = special.expit(logits)
            loss = -float(
                np.sum(
                    sw
                    * (
                        yf * np.log(np.clip(p, _PROB_EPS, 1.0))
                        + (1.0 - yf) * np.log(np.clip(1.0 - p, _PROB_EPS, 1.0))
                    )
                )
            ) / n
            reg = 0.5 * (self.l2_reg / max(1, n)) * float(np.sum(w * w))
            diff = sw * (p - yf) / n
            grad_w = Z.T @ diff + (self.l2_reg / max(1, n)) * w
            grad_b = float(np.sum(diff))
            return loss + reg, np.append(grad_w, grad_b)

        res = optimize.minimize(_obj, x0=np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.coef_ = res.x[:-1].astype(np.float64)
        self.intercept_ = float(res.x[-1])
        return self

    def predict_raw_score(self, X: np.ndarray) -> np.ndarray:
        if self.coef_.size == 0:
            raise RuntimeError("LogisticRegressionClassifier is not fitted.")
        Xf = _validate_feature_matrix(X, expected_cols=int(self.coef_.size))
        Z = (Xf - self.mean_) / self.std_
        return (Z @ self.coef_) + self.intercept_

    def explain_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        contrib = Z * self.coef_[None, :]
        abs_w = np.abs(self.coef_)
        imp = abs_w / max(1e-12, float(abs_w.sum()))
        return contrib, imp

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "l2_reg": self.l2_reg,
            "balance_classes": self.balance_classes,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LogisticRegressionClassifier":
        obj = cls(l2_reg=float(payload["l2_reg"]), balance_classes=bool(payload["balance_classes"]))
        obj.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        obj.std_ = np.asarray(payload["std"], dtype=np.float64)
        obj.coef_ = np.asarray(payload["coef"], dtype=np.float64)
        obj.intercept_ = float(payload["intercept"])
        return obj


class RandomForestClassifier:
    """Native NumPy/SciPy bagged CART ensemble with sqrt(d) feature subsampling (not scikit-learn)."""

    kind: ClassifierKind = ClassifierKind.RANDOM_FOREST

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 4,
        min_samples_leaf: int = 4,
        balance_classes: bool = True,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
        if int(max_depth) < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if int(min_samples_leaf) < 1:
            raise ValueError(f"min_samples_leaf must be >= 1, got {min_samples_leaf}")
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.balance_classes = bool(balance_classes)
        self.trees_: list[_TreeNode] = []
        self.feature_importances_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "RandomForestClassifier":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = Xf.shape
        rng = np.random.default_rng(seed)

        if self.balance_classes:
            n_pos = max(1.0, float((yf == 1).sum()))
            n_neg = max(1.0, float((yf == 0).sum()))
            base_w = np.where(yf == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
        else:
            base_w = np.ones(n, dtype=np.float64)

        max_feats = max(1, int(round(np.sqrt(d))))
        imps = np.zeros(d, dtype=np.float64)
        trees: list[_TreeNode] = []
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)
            tree = _fit_cart_tree(
                Xf[boot],
                yf[boot],
                base_w[boot],
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feats,
                rng=rng,
                feature_importances=imps,
            )
            trees.append(tree)

        self.trees_ = trees
        tot = float(imps.sum())
        self.feature_importances_ = (imps / tot) if tot > 0 else np.full(d, 1.0 / d)
        return self

    def predict_raw_score(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("RandomForestClassifier is not fitted.")
        Xf = _validate_feature_matrix(
            X, expected_cols=int(self.feature_importances_.size) if self.feature_importances_.size else None
        )
        mean_p = np.zeros(Xf.shape[0], dtype=np.float64)
        for tr in self.trees_:
            p, _ = _predict_tree_and_contrib(tr, Xf)
            mean_p += p
        mean_p = np.clip(mean_p / max(1, len(self.trees_)), _PROB_EPS, 1.0 - _PROB_EPS)
        return special.logit(mean_p)

    def explain_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xf = np.asarray(X, dtype=np.float64)
        contrib = np.zeros(Xf.shape, dtype=np.float64)
        for tr in self.trees_:
            _, c = _predict_tree_and_contrib(tr, Xf)
            contrib += c
        contrib /= max(1, len(self.trees_))
        return contrib, self.feature_importances_.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "balance_classes": self.balance_classes,
            "feature_importances": self.feature_importances_.tolist(),
            "trees": [t.to_dict() for t in self.trees_],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RandomForestClassifier":
        obj = cls(
            n_estimators=int(payload["n_estimators"]),
            max_depth=int(payload["max_depth"]),
            min_samples_leaf=int(payload["min_samples_leaf"]),
            balance_classes=bool(payload["balance_classes"]),
        )
        obj.feature_importances_ = np.asarray(payload["feature_importances"], dtype=np.float64)
        obj.trees_ = [_TreeNode.from_dict(t) for t in payload["trees"]]
        return obj


class GradientBoostingClassifier:
    """Native NumPy/SciPy stagewise binomial log-loss gradient boosted trees (not scikit-learn)."""

    kind: ClassifierKind = ClassifierKind.GRADIENT_BOOSTING

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.15,
        max_depth: int = 2,
        min_samples_leaf: int = 4,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
        if not np.isfinite(learning_rate) or not (0.0 < float(learning_rate) <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}")
        if int(max_depth) < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if int(min_samples_leaf) < 1:
            raise ValueError(f"min_samples_leaf must be >= 1, got {min_samples_leaf}")
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.init_logit_: float = 0.0
        self.trees_: list[_TreeNode] = []
        self.feature_importances_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "GradientBoostingClassifier":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = Xf.shape
        rng = np.random.default_rng(seed)

        p0 = float(np.clip(yf.mean(), 1e-4, 1.0 - 1e-4))
        self.init_logit_ = float(special.logit(p0))
        F = np.full(n, self.init_logit_, dtype=np.float64)

        imps = np.zeros(d, dtype=np.float64)
        trees: list[_TreeNode] = []
        unit_w = np.ones(n, dtype=np.float64)
        for _ in range(self.n_estimators):
            p = special.expit(np.clip(F, -30.0, 30.0))
            residuals = yf - p
            tree = _fit_cart_tree(
                Xf,
                residuals,
                unit_w,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=None,
                rng=rng,
                feature_importances=imps,
            )
            step_pred, _ = _predict_tree_and_contrib(tree, Xf)
            # Newton-style damped logit scaling on binary variance ~ p*(1-p)
            denom = float(np.mean(p * (1.0 - p))) + 1e-4
            # Rescale node values cleanly in-place so tree predictions carry full step contribution.
            scale = self.learning_rate / max(0.15, denom)

            def _scale_node(nd: _TreeNode) -> None:
                nd.node_value *= scale
                if nd.left is not None:
                    _scale_node(nd.left)
                if nd.right is not None:
                    _scale_node(nd.right)

            _scale_node(tree)
            F += step_pred * scale
            trees.append(tree)

        self.trees_ = trees
        tot = float(imps.sum())
        self.feature_importances_ = (imps / tot) if tot > 0 else np.full(d, 1.0 / d)
        return self

    def predict_raw_score(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("GradientBoostingClassifier is not fitted.")
        Xf = _validate_feature_matrix(
            X, expected_cols=int(self.feature_importances_.size) if self.feature_importances_.size else None
        )
        F = np.full(Xf.shape[0], self.init_logit_, dtype=np.float64)
        for tr in self.trees_:
            p, _ = _predict_tree_and_contrib(tr, Xf)
            F += p
        return F

    def explain_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xf = np.asarray(X, dtype=np.float64)
        contrib = np.zeros(Xf.shape, dtype=np.float64)
        for tr in self.trees_:
            _, c = _predict_tree_and_contrib(tr, Xf)
            contrib += c
        return contrib, self.feature_importances_.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "init_logit": self.init_logit_,
            "feature_importances": self.feature_importances_.tolist(),
            "trees": [t.to_dict() for t in self.trees_],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GradientBoostingClassifier":
        obj = cls(
            n_estimators=int(payload["n_estimators"]),
            learning_rate=float(payload["learning_rate"]),
            max_depth=int(payload["max_depth"]),
            min_samples_leaf=int(payload["min_samples_leaf"]),
        )
        obj.init_logit_ = float(payload["init_logit"])
        obj.feature_importances_ = np.asarray(payload["feature_importances"], dtype=np.float64)
        obj.trees_ = [_TreeNode.from_dict(t) for t in payload["trees"]]
        return obj


def _classifier_from_dict(payload: dict[str, Any]) -> Any:
    kind = ClassifierKind(str(payload["kind"]))
    if kind == ClassifierKind.LOGISTIC_REGRESSION:
        return LogisticRegressionClassifier.from_dict(payload)
    if kind == ClassifierKind.RANDOM_FOREST:
        return RandomForestClassifier.from_dict(payload)
    if kind == ClassifierKind.GRADIENT_BOOSTING:
        return GradientBoostingClassifier.from_dict(payload)
    raise ValueError(f"Unsupported classifier kind: {kind!r}")


@dataclass(frozen=True)
class TrainedIgnitionModelArtifact:
    """Self-contained, versioned, provenance-audited trained ignition classifier."""

    model_version: str
    classifier_kind: ClassifierKind
    feature_names: tuple[str, ...]
    feature_units: dict[str, str]
    feature_importances: dict[str, float]
    training_dataset_provenance: dict[str, Any]
    positive_definition: str
    negative_definition: str
    contains_pseudo_absence_negatives: bool
    training_period_utc: tuple[str, str]
    validation_period_utc: tuple[str, str]
    split_strategy: str
    calibration_method: CalibrationMethod
    calibration_metrics: dict[str, Any] | None
    decision_threshold: float
    category_thresholds: tuple[float, float, float]
    evaluation_report: dict[str, Any]
    calibrator_payload: dict[str, Any]
    classifier_payload: dict[str, Any]
    limitations: tuple[str, ...] = ()
    is_synthetic_verification_only: bool = False
    implementation_backend: str = "fireline_native_numpy_scipy"

    @property
    def is_calibrated(self) -> bool:
        return (
            self.calibration_method != CalibrationMethod.NONE
            and bool(self.calibrator_payload.get("is_fitted", False))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "classifier_kind": self.classifier_kind.value,
            "feature_names": list(self.feature_names),
            "feature_units": dict(self.feature_units),
            "feature_importances": dict(self.feature_importances),
            "training_dataset_provenance": dict(self.training_dataset_provenance),
            "positive_definition": self.positive_definition,
            "negative_definition": self.negative_definition,
            "contains_pseudo_absence_negatives": self.contains_pseudo_absence_negatives,
            "training_period_utc": list(self.training_period_utc),
            "validation_period_utc": list(self.validation_period_utc),
            "split_strategy": self.split_strategy,
            "calibration_method": self.calibration_method.value,
            "calibration_metrics": self.calibration_metrics,
            "decision_threshold": self.decision_threshold,
            "category_thresholds": list(self.category_thresholds),
            "evaluation_report": dict(self.evaluation_report),
            "calibrator_payload": dict(self.calibrator_payload),
            "classifier_payload": dict(self.classifier_payload),
            "limitations": list(self.limitations),
            "is_synthetic_verification_only": bool(self.is_synthetic_verification_only),
            "implementation_backend": self.implementation_backend,
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "TrainedIgnitionModelArtifact":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            model_version=str(payload["model_version"]),
            classifier_kind=ClassifierKind(str(payload["classifier_kind"])),
            feature_names=tuple(payload["feature_names"]),
            feature_units=dict(payload["feature_units"]),
            feature_importances={k: float(v) for k, v in payload["feature_importances"].items()},
            training_dataset_provenance=dict(payload["training_dataset_provenance"]),
            positive_definition=str(payload["positive_definition"]),
            negative_definition=str(payload["negative_definition"]),
            contains_pseudo_absence_negatives=bool(payload["contains_pseudo_absence_negatives"]),
            training_period_utc=(
                str(payload["training_period_utc"][0]),
                str(payload["training_period_utc"][1]),
            ),
            validation_period_utc=(
                str(payload["validation_period_utc"][0]),
                str(payload["validation_period_utc"][1]),
            ),
            split_strategy=str(payload["split_strategy"]),
            calibration_method=CalibrationMethod(str(payload["calibration_method"])),
            calibration_metrics=payload.get("calibration_metrics"),
            decision_threshold=float(payload["decision_threshold"]),
            category_thresholds=tuple(float(v) for v in payload["category_thresholds"]),  # type: ignore[arg-type]
            evaluation_report=dict(payload["evaluation_report"]),
            calibrator_payload=dict(payload["calibrator_payload"]),
            classifier_payload=dict(payload["classifier_payload"]),
            limitations=tuple(payload.get("limitations", [])),
            is_synthetic_verification_only=bool(payload.get("is_synthetic_verification_only", False)),
            implementation_backend=str(
                payload.get("implementation_backend", "fireline_native_numpy_scipy")
            ),
        )


def predict_ignition_risk_with_model(
    dataset_or_features: FirelineDataset | ExtractedFeatureBundle,
    artifact: TrainedIgnitionModelArtifact,
    *,
    step: int = 0,
    step_window: tuple[int, int] | None = None,
    observation_timestamp_utc: str | None = None,
    moisture_multiplier: float = 1.0,
    forbid_synthetic: bool = False,
) -> IgnitionRiskResult:
    """Run inference using a persisted, schema-verified TrainedIgnitionModelArtifact."""
    t0 = time.perf_counter()
    if forbid_synthetic and (
        artifact.is_synthetic_verification_only
        or str(artifact.training_dataset_provenance.get("kind", "")).upper() == "SYNTHETIC"
    ):
        raise DatasetValidationError(
            f"Refused synthetic-trained model artifact {artifact.model_version!r} under forbid_synthetic=True.",
            findings=(
                ValidationFinding(
                    code="SYNTHETIC_MODEL_ARTIFACT_FORBIDDEN",
                    severity=FindingSeverity.ERROR,
                    component="prediction.risk_model",
                    message=(
                        "Model artifact was trained on SYNTHETIC labels (algorithm verification only) "
                        "and cannot be used when forbid_synthetic=True."
                    ),
                ),
            ),
        )

    if isinstance(dataset_or_features, ExtractedFeatureBundle):
        bundle = dataset_or_features
    else:
        bundle = extract_environmental_features(
            dataset_or_features,
            step=step,
            step_window=step_window,
            observation_timestamp_utc=observation_timestamp_utc,
            moisture_multiplier=moisture_multiplier,
            forbid_synthetic=forbid_synthetic,
        )

    # Strict schema & unit check before any inference.
    missing_f = [f for f in artifact.feature_names if f not in bundle.features]
    unit_mismatches = [
        f"{f} (expected {artifact.feature_units[f]!r}, got {bundle.descriptors[f].units!r})"
        for f in artifact.feature_names
        if f in bundle.features
        and artifact.feature_units.get(f) is not None
        and bundle.descriptors[f].units != artifact.feature_units[f]
    ]
    if missing_f or unit_mismatches:
        raise DatasetValidationError(
            f"Model schema mismatch for {artifact.model_version!r}: missing={missing_f}, unit_mismatches={unit_mismatches}.",
            findings=(
                ValidationFinding(
                    code="MODEL_FEATURE_SCHEMA_MISMATCH",
                    severity=FindingSeverity.ERROR,
                    component="prediction.risk_model",
                    message=(
                        f"Feature schema mismatch: missing={missing_f}, "
                        f"unit_mismatches={unit_mismatches}."
                    ),
                    details={"missing": missing_f, "unit_mismatches": unit_mismatches},
                ),
            ),
        )

    grid = bundle.grid
    shape = grid.shape
    if bundle.burnable_mask is None or "burnable_mask" not in bundle.valid_masks:
        raise DatasetValidationError("Trained ignition inference requires burnable_mask.")

    burnable_bool = bundle.burnable_mask
    X_all, feat_valid = bundle.to_feature_matrix(artifact.feature_names)
    feat_valid_2d = feat_valid.reshape(shape) & bundle.valid_masks["burnable_mask"]
    burnable_valid = feat_valid_2d & burnable_bool

    classifier = _classifier_from_dict(artifact.classifier_payload)
    calibrator = ProbabilityCalibrator.from_dict(artifact.calibrator_payload)

    score = np.full(shape, np.nan, dtype=np.float32)
    score[feat_valid_2d & (~burnable_bool)] = np.float32(0.0)
    contrib_maps = {fname: np.full(shape, np.nan, dtype=np.float32) for fname in artifact.feature_names}
    for cmap in contrib_maps.values():
        cmap[feat_valid_2d & (~burnable_bool)] = np.float32(0.0)

    pred_prob_map: np.ndarray | None = None
    if artifact.is_calibrated:
        pred_prob_map = np.full(shape, np.nan, dtype=np.float32)
        pred_prob_map[feat_valid_2d & (~burnable_bool)] = np.float32(0.0)

    flat_bv = burnable_valid.reshape(-1)
    if flat_bv.any():
        X_bv = X_all[flat_bv]
        raw_bv = classifier.predict_raw_score(X_bv)
        contrib_bv, _ = classifier.explain_features(X_bv)
        for j, fname in enumerate(artifact.feature_names):
            arr_j = contrib_maps[fname].reshape(-1)
            arr_j[flat_bv] = contrib_bv[:, j].astype(np.float32)

        if artifact.is_calibrated and pred_prob_map is not None:
            prob_bv = calibrator.predict_proba(raw_bv)
            pred_prob_map.reshape(-1)[flat_bv] = prob_bv.astype(np.float32)
            score.reshape(-1)[flat_bv] = (100.0 * prob_bv).astype(np.float32)
        else:
            uncal_bv = special.expit(np.clip(raw_bv, -30.0, 30.0))
            score.reshape(-1)[flat_bv] = (100.0 * uncal_bv).astype(np.float32)

    t1, t2, t3 = artifact.category_thresholds
    category = np.full(shape, int(RiskCategory.INVALID_OR_NODATA), dtype=np.int8)
    category[feat_valid_2d & (~burnable_bool)] = int(RiskCategory.NON_BURNABLE)
    category[burnable_valid & (score < t1)] = int(RiskCategory.LOW)
    category[burnable_valid & (score >= t1) & (score < t2)] = int(RiskCategory.MODERATE)
    category[burnable_valid & (score >= t2) & (score < t3)] = int(RiskCategory.HIGH)
    category[burnable_valid & (score >= t3)] = int(RiskCategory.VERY_HIGH)

    warnings = list(bundle.capability_report.warnings)
    if artifact.contains_pseudo_absence_negatives:
        warnings.append(
            "PSEUDO_ABSENCE_SAMPLING_CAUTION: Model negatives came from background/pseudo-absence "
            "sampling rather than confirmed field absence-of-fire checks."
        )
    if not artifact.is_calibrated:
        warnings.append(
            "UNCALIBRATED_ML_SCORE: Calibration was disabled ('none'); scores are ranking indices only."
        )
    if artifact.is_synthetic_verification_only:
        warnings.append(
            "SYNTHETIC_MODEL_VERIFICATION_ONLY: Artifact was trained on synthetic unit-test labels "
            "for algorithm verification only; outputs do NOT represent real-world ignition probabilities."
        )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    prov_sum = {f: bundle.descriptors[f].provenance.kind.value for f in artifact.feature_names}

    return IgnitionRiskResult(
        mode=IgnitionRiskMode.TRAINED_MODEL,
        ignition_risk_score=score,
        valid_mask=feat_valid_2d,
        burnable_mask=burnable_bool,
        risk_category=category,
        predicted_probability=pred_prob_map,
        is_calibrated_probability=artifact.is_calibrated,
        output_semantics=(
            CALIBRATED_ML_OUTPUT_SEMANTICS
            if artifact.is_calibrated
            else UNCALIBRATED_ML_OUTPUT_SEMANTICS
        ),
        score_range=(0.0, 100.0),
        grid=grid,
        step_index=bundle.step_index,
        elapsed_minutes=bundle.elapsed_minutes,
        timestamp_utc=bundle.timestamp_utc,
        feature_contributions=contrib_maps,
        active_weights=artifact.feature_importances,
        category_thresholds={"moderate": t1, "high": t2, "very_high": t3},
        capability_report=bundle.capability_report,
        provenance_summary=prov_sum,
        configuration={
            "classifier_kind": artifact.classifier_kind.value,
            "calibration_method": artifact.calibration_method.value,
            "decision_threshold": artifact.decision_threshold,
            "is_synthetic_verification_only": bool(artifact.is_synthetic_verification_only),
            "implementation_backend": artifact.implementation_backend,
        },
        model_metadata={
            "model_version": artifact.model_version,
            "positive_definition": artifact.positive_definition,
            "negative_definition": artifact.negative_definition,
            "contains_pseudo_absence_negatives": artifact.contains_pseudo_absence_negatives,
            "training_period_utc": list(artifact.training_period_utc),
            "validation_period_utc": list(artifact.validation_period_utc),
            "split_strategy": artifact.split_strategy,
            "calibration_method": artifact.calibration_method.value,
            "decision_threshold": artifact.decision_threshold,
            "is_synthetic_verification_only": bool(artifact.is_synthetic_verification_only),
            "implementation_backend": artifact.implementation_backend,
        },
        warnings=tuple(warnings),
        limitations=artifact.limitations,
        runtime_ms=runtime_ms,
    )

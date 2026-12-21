"""Label validation, leakage-safe splitting, grouped CV, and offline training."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.prediction.calibration import ProbabilityCalibrator
from fireline.prediction.contracts import (
    CalibrationMethod,
    ClassifierKind,
    DuplicateEventPolicy,
    SplitStrategy,
)
from fireline.prediction.evaluation import (
    ModelEvaluationReport,
    evaluate_binary_predictions,
)
from fireline.prediction.risk_model import (
    GradientBoostingClassifier,
    LogisticRegressionClassifier,
    RandomForestClassifier,
    TrainedIgnitionModelArtifact,
)

REQUIRED_LABEL_COLUMNS: tuple[str, ...] = (
    "event_id",
    "row",
    "col",
    "timestamp_utc",
    "label",
    "spatial_accuracy_m",
)


@dataclass(frozen=True)
class IgnitionLabelDataset:
    """Validated labelled historical ignition/background dataset contract."""

    records: pd.DataFrame
    feature_names: tuple[str, ...]
    feature_units: dict[str, str]
    grid: GridSpec
    provenance: LayerProvenance
    positive_definition: str
    negative_definition: str
    contains_pseudo_absence_negatives: bool = True
    source_is_raw_thermal_hotspot: bool = False
    source_is_synthetic_scenario: bool = False
    min_spatial_block_cells: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.records, pd.DataFrame):
            raise TypeError("IgnitionLabelDataset.records must be a pandas.DataFrame")
        object.__setattr__(self, "records", self.records.copy(deep=True))
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "feature_units", dict(self.feature_units))


@dataclass(frozen=True)
class TrainingConfig:
    """Explicit training, leakage-prevention, and calibration configuration."""

    model_version: str = "fireline_ignition_ml_v1"
    classifier_kind: ClassifierKind = ClassifierKind.LOGISTIC_REGRESSION
    split_strategy: SplitStrategy = SplitStrategy.EVENT_GROUPED
    calibration_method: CalibrationMethod = CalibrationMethod.PLATT
    duplicate_policy: DuplicateEventPolicy = DuplicateEventPolicy.REJECT
    forbid_synthetic_labels: bool = True
    reject_unverified_hotspots: bool = True
    max_allowed_spatial_accuracy_m: float = 500.0
    min_total_samples: int = 30
    min_positives: int = 8
    min_negatives: int = 8
    fit_fraction: float = 0.60
    calibration_fraction: float = 0.20
    decision_threshold: float = 0.50
    category_thresholds: tuple[float, float, float] = (25.0, 50.0, 75.0)
    spatial_block_size_cells: int = 8
    cv_folds: int = 3
    seed: int = 20261219
    classifier_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.2 <= self.fit_fraction <= 0.85):
            raise ValueError(f"fit_fraction must be in [0.2, 0.85], got {self.fit_fraction}")
        if not (0.0 <= self.calibration_fraction <= 0.4):
            raise ValueError(
                f"calibration_fraction must be in [0.0, 0.4], got {self.calibration_fraction}"
            )
        if self.fit_fraction + self.calibration_fraction >= 0.95:
            raise ValueError("fit_fraction + calibration_fraction must leave >=5% for held-out testing.")


@dataclass(frozen=True)
class DatasetSplits:
    """Strictly group-disjoint train/calibration/test index partitions."""

    strategy: SplitStrategy
    fit_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray
    group_labels: np.ndarray
    fit_period_utc: tuple[str, str]
    val_period_utc: tuple[str, str]


def validate_ignition_labels(
    label_dataset: IgnitionLabelDataset,
    config: TrainingConfig,
) -> tuple[pd.DataFrame, list[ValidationFinding]]:
    """Verify scientific & structural suitability of historical ignition labels."""
    findings: list[ValidationFinding] = []

    if label_dataset.provenance.is_synthetic or label_dataset.source_is_synthetic_scenario:
        if config.forbid_synthetic_labels:
            raise DatasetValidationError(
                "Training refused synthetic ignition labels: Phase 5 never trains ML on fabricated scenarios.",
                findings=(
                    ValidationFinding(
                        code="SYNTHETIC_LABELS_FORBIDDEN",
                        severity=FindingSeverity.ERROR,
                        component="prediction.training",
                        message="Refused training on synthetic scenario or SYNTHETIC provenance labels.",
                    ),
                ),
            )
        findings.append(
            ValidationFinding(
                code="SYNTHETIC_ALGORITHM_VERIFICATION_LABELS",
                severity=FindingSeverity.WARNING,
                component="prediction.training",
                message=(
                    "forbid_synthetic_labels=False override active: resulting model artifact "
                    "is tagged is_synthetic_verification_only=True and is NOT operational."
                ),
            )
        )

    if label_dataset.source_is_raw_thermal_hotspot and config.reject_unverified_hotspots:
        raise DatasetValidationError(
            "Training refused raw satellite thermal-anomaly detections without verified ignition conversion.",
            findings=(
                ValidationFinding(
                    code="UNVERIFIED_HOTSPOT_LABELS_REJECTED",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message=(
                        "Raw FIRMS/thermal-anomaly detections are NOT confirmed ignition labels. "
                        "Supply verified ignition records or explicit event conversion."
                    ),
                ),
            ),
        )

    if not label_dataset.positive_definition.strip() or not label_dataset.negative_definition.strip():
        raise DatasetValidationError(
            "Both positive_definition and negative_definition must be explicitly documented."
        )

    df = label_dataset.records.copy(deep=True)
    if df.empty:
        raise DatasetValidationError(
            "IgnitionLabelDataset contains zero records; supervised training disabled.",
            findings=(
                ValidationFinding(
                    code="EMPTY_LABEL_DATASET",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message="Empty label table.",
                ),
            ),
        )

    missing_cols = [c for c in (*REQUIRED_LABEL_COLUMNS, *label_dataset.feature_names) if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Label dataset missing required columns/features: {missing_cols}.",
            findings=(
                ValidationFinding(
                    code="MISSING_LABEL_COLUMNS",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message=f"Missing columns: {missing_cols}.",
                ),
            ),
        )

    # Validate timestamps
    ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    if ts.isna().any():
        raise DatasetValidationError("Label dataset contains invalid/unparseable timestamp_utc values.")
    df["_ts_utc"] = ts

    # Validate labels in {0, 1}
    y_num = pd.to_numeric(df["label"], errors="coerce")
    if y_num.isna().any() or not set(y_num.astype(int).unique()).issubset({0, 1}):
        raise DatasetValidationError(
            "Label column must contain strictly binary integer values {0, 1}.",
            findings=(
                ValidationFinding(
                    code="INVALID_LABEL_VALUES",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message="Non-binary or missing label values detected.",
                ),
            ),
        )
    df["label"] = y_num.astype(int)

    # Validate coordinates within canonical grid
    rows = pd.to_numeric(df["row"], errors="coerce")
    cols = pd.to_numeric(df["col"], errors="coerce")
    if rows.isna().any() or cols.isna().any():
        raise DatasetValidationError("Label dataset contains non-numeric row/col indices.")
    r_int = rows.astype(int)
    c_int = cols.astype(int)
    if (
        (r_int < 0).any()
        or (r_int >= label_dataset.grid.rows).any()
        or (c_int < 0).any()
        or (c_int >= label_dataset.grid.cols).any()
    ):
        raise DatasetValidationError("Label coordinates fall outside canonical GridSpec bounds.")
    df["row"] = r_int
    df["col"] = c_int

    # Validate spatial accuracy
    acc = pd.to_numeric(df["spatial_accuracy_m"], errors="coerce")
    if acc.isna().any() or (acc < 0).any():
        raise DatasetValidationError("spatial_accuracy_m must be finite and >= 0.")
    if (acc > config.max_allowed_spatial_accuracy_m).any():
        raise DatasetValidationError(
            f"Label records exceed max_allowed_spatial_accuracy_m={config.max_allowed_spatial_accuracy_m} m.",
            findings=(
                ValidationFinding(
                    code="LABEL_SPATIAL_ACCURACY_INSUFFICIENT",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message="One or more records have spatial accuracy coarser than threshold.",
                ),
            ),
        )

    # Validate feature finiteness
    for fname in label_dataset.feature_names:
        vals = pd.to_numeric(df[fname], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise DatasetValidationError(
                f"Feature column {fname!r} in label dataset contains missing or non-finite values."
            )
        df[fname] = vals

    # Duplicate checks on exact (row, col, timestamp_utc) or identical event+cell
    dup_mask = df.duplicated(subset=["row", "col", "timestamp_utc"], keep="first")
    if dup_mask.any():
        if config.duplicate_policy == DuplicateEventPolicy.REJECT:
            raise DatasetValidationError(
                f"Found {int(dup_mask.sum())} duplicate (row, col, timestamp_utc) record(s).",
                findings=(
                    ValidationFinding(
                        code="DUPLICATE_IGNITION_LABELS",
                        severity=FindingSeverity.ERROR,
                        component="prediction.training",
                        message="Duplicate observation coordinates/timestamps rejected.",
                    ),
                ),
            )
        df = df.loc[~dup_mask].reset_index(drop=True)
        findings.append(
            ValidationFinding(
                code="DUPLICATE_LABELS_DEDUPLICATED",
                severity=FindingSeverity.WARNING,
                component="prediction.training",
                message=f"Deduplicated {int(dup_mask.sum())} duplicate record(s) (keep-first).",
            )
        )

    # Class count & minimum size checks
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise DatasetValidationError(
            f"Label dataset must contain both classes; got positives={n_pos}, negatives={n_neg}.",
            findings=(
                ValidationFinding(
                    code="SINGLE_CLASS_LABELS",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message="Cannot train binary classifier with only one class present.",
                ),
            ),
        )
    if (
        len(df) < config.min_total_samples
        or n_pos < config.min_positives
        or n_neg < config.min_negatives
    ):
        raise DatasetValidationError(
            f"Label dataset too small for trustworthy training & independent validation: "
            f"n={len(df)} (min {config.min_total_samples}), pos={n_pos} (min {config.min_positives}), "
            f"neg={n_neg} (min {config.min_negatives}). Retain heuristic baseline.",
            findings=(
                ValidationFinding(
                    code="INSUFFICIENT_LABEL_SAMPLE_SIZE",
                    severity=FindingSeverity.ERROR,
                    component="prediction.training",
                    message="Dataset below minimum sample/class threshold for ML training.",
                ),
            ),
        )

    if label_dataset.contains_pseudo_absence_negatives:
        findings.append(
            ValidationFinding(
                code="PSEUDO_ABSENCE_NEGATIVES_DISCLOSED",
                severity=FindingSeverity.INFO,
                component="prediction.training",
                message=(
                    f"Negative records reflect background/pseudo-absence sampling "
                    f"({label_dataset.negative_definition}), NOT verified absence of ignition."
                ),
            )
        )

    return df.sort_values("_ts_utc").reset_index(drop=True), findings


def _compute_group_labels(df: pd.DataFrame, config: TrainingConfig) -> np.ndarray:
    bs = max(1, int(config.spatial_block_size_cells))
    if config.split_strategy == SplitStrategy.EVENT_GROUPED:
        return df["event_id"].astype(str).to_numpy()
    if config.split_strategy == SplitStrategy.SPATIAL_BLOCK:
        blk_r = (df["row"].to_numpy() // bs).astype(str)
        blk_c = (df["col"].to_numpy() // bs).astype(str)
        return np.array([f"blk_{r}_{c}" for r, c in zip(blk_r, blk_c)], dtype=object)
    if config.split_strategy == SplitStrategy.SPATIOTEMPORAL_GROUPED:
        days = df["_ts_utc"].dt.strftime("%Y-%m-%d").to_numpy()
        blk_r = (df["row"].to_numpy() // bs).astype(str)
        blk_c = (df["col"].to_numpy() // bs).astype(str)
        return np.array(
            [f"{ev}|{d}|blk_{r}_{c}" for ev, d, r, c in zip(df["event_id"], days, blk_r, blk_c)],
            dtype=object,
        )
    if config.split_strategy == SplitStrategy.TEMPORAL_HOLDOUT:
        return df["_ts_utc"].dt.strftime("%Y-%m-%dT%H").to_numpy()
    raise ValueError(f"Unsupported split strategy: {config.split_strategy!r}")


def create_leakage_safe_splits(
    df: pd.DataFrame,
    config: TrainingConfig,
) -> DatasetSplits:
    """Create 2-way or 3-way group-disjoint splits preventing spatial/temporal/event leakage."""
    y = df["label"].to_numpy(dtype=np.int64)
    n = len(df)
    groups = _compute_group_labels(df, config)
    use_cal = config.calibration_method != CalibrationMethod.NONE and config.calibration_fraction > 0.0

    if config.split_strategy == SplitStrategy.TEMPORAL_HOLDOUT:
        # Strict chronological cutoffs on distinct timestamps (no future timestamp in earlier splits).
        ts_vals = df["_ts_utc"].to_numpy()
        order = np.argsort(ts_vals, kind="mergesort")
        if use_cal:
            i_fit = int(round(n * config.fit_fraction))
            i_cal = int(round(n * (config.fit_fraction + config.calibration_fraction)))
            # Advance cutoffs to avoid splitting identical temporal groups across boundaries.
            while i_fit < n - 2 and groups[order[i_fit]] == groups[order[i_fit - 1]]:
                i_fit += 1
            i_cal = max(i_cal, i_fit + 1)
            while i_cal < n - 1 and groups[order[i_cal]] == groups[order[i_cal - 1]]:
                i_cal += 1
            fit_idx = order[:i_fit]
            cal_idx = order[i_fit:i_cal]
            test_idx = order[i_cal:]
        else:
            i_fit = int(round(n * (config.fit_fraction + config.calibration_fraction)))
            while i_fit < n - 1 and groups[order[i_fit]] == groups[order[i_fit - 1]]:
                i_fit += 1
            fit_idx = order[:i_fit]
            cal_idx = np.array([], dtype=np.int64)
            test_idx = order[i_fit:]
    else:
        # Deterministic stratified group assignment so every split gets groups with both classes.
        uniq_groups = []
        seen: set[str] = set()
        for g in groups:
            gs = str(g)
            if gs not in seen:
                seen.add(gs)
                uniq_groups.append(gs)
        if len(uniq_groups) < (3 if use_cal else 2):
            raise DatasetValidationError(
                f"SplitStrategy={config.split_strategy.value} requires at least "
                f"{3 if use_cal else 2} distinct groups; found {len(uniq_groups)}."
            )

        rng = np.random.default_rng(config.seed)
        pos_groups = [g for g in uniq_groups if (y[groups == g] == 1).any()]
        neg_only_groups = [g for g in uniq_groups if not (y[groups == g] == 1).any()]
        rng.shuffle(pos_groups)
        rng.shuffle(neg_only_groups)

        def _assign_group_list(glist: list[str]) -> tuple[list[str], list[str], list[str]]:
            m = len(glist)
            if m == 0:
                return [], [], []
            if use_cal and m >= 3:
                k_fit = max(1, int(round(m * config.fit_fraction)))
                k_cal = max(1, int(round(m * config.calibration_fraction)))
                if k_fit + k_cal >= m:
                    k_fit = max(1, m - 2)
                    k_cal = 1
                return glist[:k_fit], glist[k_fit : k_fit + k_cal], glist[k_fit + k_cal :]
            k_fit = max(1, int(round(m * (config.fit_fraction + (0.0 if use_cal else config.calibration_fraction)))))
            if k_fit >= m:
                k_fit = max(1, m - 1)
            return glist[:k_fit], [], glist[k_fit:]

        pf, pc, pt = _assign_group_list(pos_groups)
        nf, nc, nt = _assign_group_list(neg_only_groups)
        fit_g, cal_g, test_g = set(pf + nf), set(pc + nc), set(pt + nt)
        fit_idx = np.nonzero(np.isin(groups, list(fit_g)))[0]
        cal_idx = np.nonzero(np.isin(groups, list(cal_g)))[0] if cal_g else np.array([], dtype=np.int64)
        test_idx = np.nonzero(np.isin(groups, list(test_g)))[0]

    # Verify zero group leakage across partitions.
    g_fit = set(str(x) for x in groups[fit_idx])
    g_cal = set(str(x) for x in groups[cal_idx])
    g_test = set(str(x) for x in groups[test_idx])
    if (g_fit & g_test) or (g_fit & g_cal) or (g_cal & g_test):
        raise AssertionError("Internal error: group leakage detected between train/cal/test splits.")

    splits_to_check: list[tuple[str, np.ndarray]] = [("fit", fit_idx), ("test", test_idx)]
    if use_cal:
        splits_to_check.append(("calibration", cal_idx))
    for split_name, idx_arr in splits_to_check:
        if len(idx_arr) == 0 or len(np.unique(y[idx_arr])) < 2:
            raise DatasetValidationError(
                f"Split {split_name!r} under strategy {config.split_strategy.value!r} lacks both classes "
                f"(size={len(idx_arr)}, classes={np.unique(y[idx_arr]).tolist()})."
            )

    val_indices = np.concatenate([cal_idx, test_idx]) if len(cal_idx) else test_idx
    fit_ts = df.iloc[fit_idx]["_ts_utc"]
    val_ts = df.iloc[val_indices]["_ts_utc"]
    return DatasetSplits(
        strategy=config.split_strategy,
        fit_idx=fit_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
        group_labels=groups,
        fit_period_utc=(fit_ts.min().isoformat(), fit_ts.max().isoformat()),
        val_period_utc=(val_ts.min().isoformat(), val_ts.max().isoformat()),
    )


def _instantiate_classifier(config: TrainingConfig) -> Any:
    kw = dict(config.classifier_kwargs)
    if config.classifier_kind == ClassifierKind.LOGISTIC_REGRESSION:
        return LogisticRegressionClassifier(**kw)
    if config.classifier_kind == ClassifierKind.RANDOM_FOREST:
        return RandomForestClassifier(**kw)
    if config.classifier_kind == ClassifierKind.GRADIENT_BOOSTING:
        return GradientBoostingClassifier(**kw)
    raise ValueError(f"Unsupported classifier_kind: {config.classifier_kind!r}")


def grouped_cross_validate(
    label_dataset: IgnitionLabelDataset,
    config: TrainingConfig,
) -> list[dict[str, Any]]:
    """Run leakage-safe K-fold grouped cross-validation across disjoint event/spatial groups."""
    df, _ = validate_ignition_labels(label_dataset, config)
    X = df[list(label_dataset.feature_names)].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=np.int64)
    groups = _compute_group_labels(df, config)

    uniq_g = list(dict.fromkeys(str(g) for g in groups))
    k = max(2, min(int(config.cv_folds), len(uniq_g)))
    fold_reports: list[dict[str, Any]] = []

    for fold in range(k):
        test_g = {g for idx, g in enumerate(uniq_g) if idx % k == fold}
        test_mask = np.isin(groups, list(test_g))
        train_mask = ~test_mask
        if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
            continue
        clf = _instantiate_classifier(config)
        clf.fit(X[train_mask], y[train_mask], seed=config.seed + fold)
        raw_test = clf.predict_raw_score(X[test_mask])
        from scipy import special

        score_test = special.expit(np.clip(raw_test, -30.0, 30.0))
        rep = evaluate_binary_predictions(
            y[test_mask],
            score_test,
            is_calibrated_probability=False,
            decision_threshold=config.decision_threshold,
            n_bootstrap=0,
        )
        fold_reports.append(
            {
                "fold": fold,
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                "n_test_groups": int(len(test_g)),
                "test_groups": sorted(test_g),
                "pr_auc": rep.pr_auc,
                "roc_auc": rep.roc_auc,
                "f1_score": rep.f1_score,
            }
        )
    return fold_reports


def train_ignition_risk_model(
    label_dataset: IgnitionLabelDataset,
    *,
    config: TrainingConfig | None = None,
    heuristic_baseline_scores: np.ndarray | None = None,
) -> TrainedIgnitionModelArtifact:
    """Train, isolate-calibrate, and evaluate an offline ignition classifier."""
    cfg = config or TrainingConfig()
    df, findings = validate_ignition_labels(label_dataset, cfg)
    splits = create_leakage_safe_splits(df, cfg)

    X = df[list(label_dataset.feature_names)].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=np.int64)

    clf = _instantiate_classifier(cfg)
    clf.fit(X[splits.fit_idx], y[splits.fit_idx], seed=cfg.seed)
    _, feat_imp_vec = clf.explain_features(X[:1])
    feat_importances = {
        fname: round(float(feat_imp_vec[i]), 6)
        for i, fname in enumerate(label_dataset.feature_names)
    }

    calibrator = ProbabilityCalibrator(method=cfg.calibration_method)
    cal_metrics: dict[str, Any] | None = None
    is_cal = cfg.calibration_method != CalibrationMethod.NONE
    if is_cal:
        raw_cal = clf.predict_raw_score(X[splits.cal_idx])
        calibrator.fit(raw_cal, y[splits.cal_idx])
        cal_probs = calibrator.predict_proba(raw_cal)
        cal_eval = evaluate_binary_predictions(
            y[splits.cal_idx],
            cal_probs,
            is_calibrated_probability=True,
            decision_threshold=cfg.decision_threshold,
            n_bootstrap=0,
        )
        cal_metrics = {
            "calibration_n_samples": int(len(splits.cal_idx)),
            "calibration_brier_score": round(float(cal_eval.brier_score or 0.0), 6),
            "calibration_ece": (
                cal_eval.calibration_curve["expected_calibration_error"]
                if cal_eval.calibration_curve
                else None
            ),
        }

    # Evaluate strictly on untouched held-out test split.
    raw_test = clf.predict_raw_score(X[splits.test_idx])
    if is_cal:
        eval_scores = calibrator.predict_proba(raw_test)
    else:
        from scipy import special

        eval_scores = special.expit(np.clip(raw_test, -30.0, 30.0))

    h_test = (
        np.asarray(heuristic_baseline_scores, dtype=np.float64)[splits.test_idx]
        if heuristic_baseline_scores is not None
        else None
    )
    eval_report: ModelEvaluationReport = evaluate_binary_predictions(
        y[splits.test_idx],
        eval_scores,
        is_calibrated_probability=is_cal,
        decision_threshold=cfg.decision_threshold,
        heuristic_baseline_scores=h_test,
        seed=cfg.seed,
    )

    limitations = [
        f"Evaluated under {cfg.split_strategy.value} split (remaining residual correlation outside explicit group blocks remains possible).",
        "Feature attributions reflect statistical association in training data, NOT causal ignition mechanisms.",
    ]
    if label_dataset.contains_pseudo_absence_negatives:
        limitations.append(
            "Negative samples derive from background/pseudo-absence sampling; predicted probabilities remain conditional on base sampling design."
        )
    if any(f.code == "DUPLICATE_LABELS_DEDUPLICATED" for f in findings):
        limitations.append("Duplicate observation rows were deduplicated during preprocessing.")

    is_syn_only = bool(
        label_dataset.provenance.is_synthetic or label_dataset.source_is_synthetic_scenario
    )
    if is_syn_only:
        limitations.append(
            "SYNTHETIC_ALGORITHM_VERIFICATION_ONLY: Trained on synthetic fixture labels solely "
            "for unit-test verification of native NumPy/SciPy algorithms; metrics do NOT indicate "
            "real-world wildfire ignition prediction performance."
        )

    return TrainedIgnitionModelArtifact(
        model_version=cfg.model_version,
        classifier_kind=cfg.classifier_kind,
        feature_names=label_dataset.feature_names,
        feature_units=label_dataset.feature_units,
        feature_importances=feat_importances,
        training_dataset_provenance=label_dataset.provenance.to_dict(),
        positive_definition=label_dataset.positive_definition,
        negative_definition=label_dataset.negative_definition,
        contains_pseudo_absence_negatives=label_dataset.contains_pseudo_absence_negatives,
        training_period_utc=splits.fit_period_utc,
        validation_period_utc=splits.val_period_utc,
        split_strategy=cfg.split_strategy.value,
        calibration_method=cfg.calibration_method,
        calibration_metrics=cal_metrics,
        decision_threshold=cfg.decision_threshold,
        category_thresholds=cfg.category_thresholds,
        evaluation_report=eval_report.to_dict(),
        calibrator_payload=calibrator.to_dict(),
        classifier_payload=clf.to_dict(),
        limitations=tuple(limitations),
        is_synthetic_verification_only=is_syn_only,
        implementation_backend="fireline_native_numpy_scipy",
    )

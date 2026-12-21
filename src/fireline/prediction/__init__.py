"""FIRELINE Phase 5 Predictive Intelligence: Ignition Risk & Vulnerable-Region Mapping."""
from __future__ import annotations

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.prediction.assets import (
    AssetDataset,
    AssetRecord,
    RasterizedAssets,
    load_assets_from_dataframe,
    load_assets_from_geojson,
    rasterize_assets_to_grid,
)
from fireline.prediction.calibration import ProbabilityCalibrator
from fireline.prediction.contracts import (
    ASSET_EVALUATED_STATUS,
    ASSET_UNAVAILABLE_STATUS,
    ASSET_VULNERABILITY_SEMANTICS,
    CALIBRATED_ML_OUTPUT_SEMANTICS,
    FIRE_EXPOSURE_STATE_LABELS,
    GRID_VULNERABILITY_PROXY_SEMANTICS,
    HEURISTIC_OUTPUT_SEMANTICS,
    RISK_CATEGORY_LABELS,
    SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY,
    TIME_TO_IMPACT_LABELS,
    UNCALIBRATED_ML_OUTPUT_SEMANTICS,
    VULNERABILITY_CATEGORY_LABELS,
    CalibrationMethod,
    ClassifierKind,
    DuplicateEventPolicy,
    ExtractedFeatureBundle,
    FeatureCapabilityReport,
    FeatureDescriptor,
    FeatureDomain,
    FireExposureState,
    IgnitionRiskMode,
    IgnitionRiskResult,
    RiskCategory,
    SplitStrategy,
    TimeToImpactCategory,
    VulnerabilityCategory,
    VulnerabilityResult,
)
from fireline.prediction.evaluation import (
    ModelEvaluationReport,
    compute_calibration_curve,
    compute_pr_auc,
    compute_roc_auc,
    evaluate_binary_predictions,
)
from fireline.prediction.explanations import (
    explain_exposed_assets,
    explain_ignition_risk_cell,
    explain_top_risk_regions,
    explain_vulnerability_cell,
)
from fireline.prediction.features import (
    HUMAN_INFLUENCE_LAYER_SPECS,
    LANDCOVER_FLAMMABILITY_PRIOR,
    extract_environmental_features,
)
from fireline.prediction.risk_baseline import (
    DEFAULT_HEURISTIC_WEIGHTS,
    DEFAULT_NORMALIZATION_SPECS,
    FeatureNormalizationSpec,
    HeuristicRiskConfig,
    compute_heuristic_ignition_risk,
)
from fireline.prediction.risk_model import (
    GradientBoostingClassifier,
    LogisticRegressionClassifier,
    RandomForestClassifier,
    TrainedIgnitionModelArtifact,
    predict_ignition_risk_with_model,
)
from fireline.prediction.training import (
    REQUIRED_LABEL_COLUMNS,
    DatasetSplits,
    IgnitionLabelDataset,
    TrainingConfig,
    create_leakage_safe_splits,
    grouped_cross_validate,
    train_ignition_risk_model,
    validate_ignition_labels,
)
from fireline.prediction.vulnerability import VulnerabilityConfig, compute_vulnerability


def compute_ignition_risk(
    dataset: FirelineDataset | ExtractedFeatureBundle,
    *,
    mode: IgnitionRiskMode | str = IgnitionRiskMode.RISK_BASELINE,
    config: HeuristicRiskConfig | None = None,
    trained_model: TrainedIgnitionModelArtifact | None = None,
    step: int = 0,
    step_window: tuple[int, int] | None = None,
    observation_timestamp_utc: str | None = None,
    moisture_multiplier: float = 1.0,
    forbid_synthetic: bool | None = None,
) -> IgnitionRiskResult:
    """Estimate spatial ignition risk via heuristic baseline or a verified trained model."""
    resolved_mode = mode if isinstance(mode, IgnitionRiskMode) else IgnitionRiskMode(str(mode))

    if resolved_mode == IgnitionRiskMode.RISK_BASELINE:
        cfg = config or HeuristicRiskConfig()
        if forbid_synthetic is not None and forbid_synthetic != cfg.forbid_synthetic:
            cfg = HeuristicRiskConfig(
                weights=cfg.weights,
                normalization_specs=cfg.normalization_specs,
                use_landcover_fallback_when_fuel_missing=cfg.use_landcover_fallback_when_fuel_missing,
                landcover_fallback_weight=cfg.landcover_fallback_weight,
                category_thresholds=cfg.category_thresholds,
                forbid_synthetic=bool(forbid_synthetic),
                require_burnable_mask=cfg.require_burnable_mask,
            )
        return compute_heuristic_ignition_risk(
            dataset,
            config=cfg,
            step=step,
            step_window=step_window,
            observation_timestamp_utc=observation_timestamp_utc,
            moisture_multiplier=moisture_multiplier,
        )

    if resolved_mode == IgnitionRiskMode.TRAINED_MODEL:
        if trained_model is None:
            raise DatasetValidationError(
                "IgnitionRiskMode.TRAINED_MODEL is disabled: no verified TrainedIgnitionModelArtifact "
                "or historical ignition-label dataset was supplied. Use mode='risk_baseline'.",
                findings=(
                    ValidationFinding(
                        code="TRAINED_MODEL_UNAVAILABLE_NO_VERIFIED_LABELS",
                        severity=FindingSeverity.ERROR,
                        component="prediction",
                        message=(
                            "mode='trained_model' requires a TrainedIgnitionModelArtifact trained on "
                            "validated historical ignition labels."
                        ),
                    ),
                ),
            )
        return predict_ignition_risk_with_model(
            dataset,
            trained_model,
            step=step,
            step_window=step_window,
            observation_timestamp_utc=observation_timestamp_utc,
            moisture_multiplier=moisture_multiplier,
            forbid_synthetic=bool(forbid_synthetic) if forbid_synthetic is not None else False,
        )

    raise ValueError(f"Unsupported ignition risk mode: {mode!r}")


__all__ = [
    "ASSET_EVALUATED_STATUS",
    "ASSET_UNAVAILABLE_STATUS",
    "ASSET_VULNERABILITY_SEMANTICS",
    "AssetDataset",
    "AssetRecord",
    "CALIBRATED_ML_OUTPUT_SEMANTICS",
    "CalibrationMethod",
    "ClassifierKind",
    "DEFAULT_HEURISTIC_WEIGHTS",
    "DEFAULT_NORMALIZATION_SPECS",
    "DatasetSplits",
    "DuplicateEventPolicy",
    "ExtractedFeatureBundle",
    "FIRE_EXPOSURE_STATE_LABELS",
    "FeatureCapabilityReport",
    "FeatureDescriptor",
    "FeatureDomain",
    "FeatureNormalizationSpec",
    "FireExposureState",
    "GRID_VULNERABILITY_PROXY_SEMANTICS",
    "GradientBoostingClassifier",
    "HEURISTIC_OUTPUT_SEMANTICS",
    "HUMAN_INFLUENCE_LAYER_SPECS",
    "HeuristicRiskConfig",
    "IgnitionLabelDataset",
    "IgnitionRiskMode",
    "IgnitionRiskResult",
    "LANDCOVER_FLAMMABILITY_PRIOR",
    "LogisticRegressionClassifier",
    "ModelEvaluationReport",
    "ProbabilityCalibrator",
    "REQUIRED_LABEL_COLUMNS",
    "RISK_CATEGORY_LABELS",
    "RandomForestClassifier",
    "RasterizedAssets",
    "RiskCategory",
    "SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY",
    "SplitStrategy",
    "TIME_TO_IMPACT_LABELS",
    "TimeToImpactCategory",
    "TrainedIgnitionModelArtifact",
    "TrainingConfig",
    "UNCALIBRATED_ML_OUTPUT_SEMANTICS",
    "VULNERABILITY_CATEGORY_LABELS",
    "VulnerabilityCategory",
    "VulnerabilityConfig",
    "VulnerabilityResult",
    "compute_calibration_curve",
    "compute_heuristic_ignition_risk",
    "compute_ignition_risk",
    "compute_pr_auc",
    "compute_roc_auc",
    "compute_vulnerability",
    "create_leakage_safe_splits",
    "evaluate_binary_predictions",
    "explain_exposed_assets",
    "explain_ignition_risk_cell",
    "explain_top_risk_regions",
    "explain_vulnerability_cell",
    "extract_environmental_features",
    "grouped_cross_validate",
    "load_assets_from_dataframe",
    "load_assets_from_geojson",
    "predict_ignition_risk_with_model",
    "rasterize_assets_to_grid",
    "train_ignition_risk_model",
    "validate_ignition_labels",
]

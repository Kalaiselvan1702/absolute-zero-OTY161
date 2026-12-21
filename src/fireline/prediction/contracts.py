"""Typed, immutable data contracts for FIRELINE Phase 5 predictive intelligence.

Maintains strict separation between:
    A. Ignition-risk estimation (`IgnitionRiskResult`)
       - Heuristic baseline returns an uncalibrated risk index (0-100), NEVER
         a calibrated probability.
       - Calibrated probability output (`predicted_probability`) is populated
         ONLY by a trained, independently validated and calibrated classifier.
    B. Vulnerable-region mapping (`VulnerabilityResult`)
       - Separates fire exposure (arrival timing / active fire state),
         environmental/asset sensitivity, and overall vulnerability.
       - Keeps optional protected-asset datasets independent of the core
         simulation kernel.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance

HEURISTIC_OUTPUT_SEMANTICS: str = "HEURISTIC_IGNITION_RISK_INDEX_NOT_CALIBRATED_PROBABILITY"
UNCALIBRATED_ML_OUTPUT_SEMANTICS: str = "UNCALIBRATED_MODEL_SCORE_NOT_CALIBRATED_PROBABILITY"
CALIBRATED_ML_OUTPUT_SEMANTICS: str = (
    "EMPIRICALLY_CALIBRATED_MODEL_PROBABILITY_SUBJECT_TO_SAMPLING_DESIGN"
)

ASSET_UNAVAILABLE_STATUS: str = "ASSET_EXPOSURE_DATA_UNAVAILABLE"
ASSET_EVALUATED_STATUS: str = "ASSET_EXPOSURE_EVALUATED"

SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY: str = (
    "SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY"
)
GRID_VULNERABILITY_PROXY_SEMANTICS: str = SCENARIO_CONDITIONAL_ENVIRONMENTAL_VULNERABILITY_PROXY
ASSET_VULNERABILITY_SEMANTICS: str = "ASSET_AND_ENVIRONMENTAL_FIRE_VULNERABILITY_INDEX"


class IgnitionRiskMode(str, Enum):
    """Supported execution modes for ignition-risk estimation."""

    RISK_BASELINE = "risk_baseline"
    TRAINED_MODEL = "trained_model"


class RiskCategory(IntEnum):
    """Categorical ignition-risk bands mapped from configured score thresholds."""

    INVALID_OR_NODATA = -1
    NON_BURNABLE = 0
    LOW = 1
    MODERATE = 2
    HIGH = 3
    VERY_HIGH = 4


RISK_CATEGORY_LABELS: dict[int, str] = {
    int(RiskCategory.INVALID_OR_NODATA): "INVALID_OR_NODATA",
    int(RiskCategory.NON_BURNABLE): "NON_BURNABLE",
    int(RiskCategory.LOW): "LOW",
    int(RiskCategory.MODERATE): "MODERATE",
    int(RiskCategory.HIGH): "HIGH",
    int(RiskCategory.VERY_HIGH): "VERY_HIGH",
}


class FeatureDomain(str, Enum):
    """Scientific domain grouping for extracted environmental features."""

    TERRAIN = "terrain"
    VEGETATION_FUEL = "vegetation_fuel"
    WEATHER = "weather"
    TEMPORAL = "temporal"
    HUMAN_INFLUENCE = "human_influence"


class ClassifierKind(str, Enum):
    """Supported offline tabular classifier families for supervised ignition models."""

    LOGISTIC_REGRESSION = "logistic_regression"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"


class SplitStrategy(str, Enum):
    """Leakage-resistant dataset partitioning strategies."""

    EVENT_GROUPED = "event_grouped"
    TEMPORAL_HOLDOUT = "temporal_holdout"
    SPATIAL_BLOCK = "spatial_block"
    SPATIOTEMPORAL_GROUPED = "spatiotemporal_grouped"


class CalibrationMethod(str, Enum):
    """Supported post-hoc binary probability calibration methods."""

    NONE = "none"
    PLATT = "platt"
    ISOTONIC = "isotonic"


class DuplicateEventPolicy(str, Enum):
    """Handling policy for duplicate labelled ignition/observation records."""

    REJECT = "reject"
    DEDUPLICATE_KEEP_FIRST = "deduplicate_keep_first"


class FireExposureState(IntEnum):
    """Per-cell fire-exposure state relative to explicit assessment reference time."""

    UNKNOWN = -1
    NON_BURNABLE = 0
    UNREACHED_WITHIN_HORIZON = 1
    FUTURE_ARRIVAL_BEYOND_WARNING = 2
    FUTURE_ARRIVAL_WITHIN_WARNING = 3
    IMMINENT_FUTURE_ARRIVAL = 4
    ALREADY_BURNING = 5
    ALREADY_AFFECTED = 6


FIRE_EXPOSURE_STATE_LABELS: dict[int, str] = {
    int(FireExposureState.UNKNOWN): "UNKNOWN",
    int(FireExposureState.NON_BURNABLE): "NON_BURNABLE",
    int(FireExposureState.UNREACHED_WITHIN_HORIZON): "UNREACHED_WITHIN_HORIZON",
    int(FireExposureState.FUTURE_ARRIVAL_BEYOND_WARNING): "FUTURE_ARRIVAL_BEYOND_WARNING",
    int(FireExposureState.FUTURE_ARRIVAL_WITHIN_WARNING): "FUTURE_ARRIVAL_WITHIN_WARNING",
    int(FireExposureState.IMMINENT_FUTURE_ARRIVAL): "IMMINENT_FUTURE_ARRIVAL",
    int(FireExposureState.ALREADY_BURNING): "ALREADY_BURNING",
    int(FireExposureState.ALREADY_AFFECTED): "ALREADY_AFFECTED",
}


class TimeToImpactCategory(IntEnum):
    """Binned remaining time-to-impact categories measured from assessment reference time."""

    UNKNOWN = -1
    NON_BURNABLE = 0
    ALREADY_AFFECTED_HISTORICAL = 1
    ALREADY_BURNING_0_MIN = 2
    IMMINENT_0_TO_30_MIN = 3
    NEAR_TERM_30_TO_60_MIN = 4
    WARNING_WINDOW = 5
    LATER_WITHIN_HORIZON = 6
    NO_ARRIVAL_WITHIN_HORIZON = 7


TIME_TO_IMPACT_LABELS: dict[int, str] = {
    int(TimeToImpactCategory.UNKNOWN): "UNKNOWN",
    int(TimeToImpactCategory.NON_BURNABLE): "NON_BURNABLE",
    int(TimeToImpactCategory.ALREADY_AFFECTED_HISTORICAL): "ALREADY_AFFECTED_HISTORICAL",
    int(TimeToImpactCategory.ALREADY_BURNING_0_MIN): "ALREADY_BURNING_0_MIN",
    int(TimeToImpactCategory.IMMINENT_0_TO_30_MIN): "IMMINENT_0_TO_30_MIN",
    int(TimeToImpactCategory.NEAR_TERM_30_TO_60_MIN): "NEAR_TERM_30_TO_60_MIN",
    int(TimeToImpactCategory.WARNING_WINDOW): "WARNING_WINDOW",
    int(TimeToImpactCategory.LATER_WITHIN_HORIZON): "LATER_WITHIN_HORIZON",
    int(TimeToImpactCategory.NO_ARRIVAL_WITHIN_HORIZON): "NO_ARRIVAL_WITHIN_HORIZON",
}


class VulnerabilityCategory(IntEnum):
    """Categorical vulnerability index bands mapped from overall vulnerability score."""

    INVALID_OR_UNKNOWN = -1
    NON_BURNABLE = 0
    MINIMAL = 1
    LOW = 2
    MODERATE = 3
    HIGH = 4
    CRITICAL = 5


VULNERABILITY_CATEGORY_LABELS: dict[int, str] = {
    int(VulnerabilityCategory.INVALID_OR_UNKNOWN): "INVALID_OR_UNKNOWN",
    int(VulnerabilityCategory.NON_BURNABLE): "NON_BURNABLE",
    int(VulnerabilityCategory.MINIMAL): "MINIMAL",
    int(VulnerabilityCategory.LOW): "LOW",
    int(VulnerabilityCategory.MODERATE): "MODERATE",
    int(VulnerabilityCategory.HIGH): "HIGH",
    int(VulnerabilityCategory.CRITICAL): "CRITICAL",
}


def _freeze_array(arr: np.ndarray, *, dtype: Any | None = None) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True) if dtype is not None else np.array(arr, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class FeatureDescriptor:
    """Metadata and transformation contract for one extracted predictive feature."""

    name: str
    domain: FeatureDomain
    units: str
    source_name: str
    provenance: LayerProvenance
    spatial_resolution: str
    temporal_resolution: str
    missing_data_policy: str
    transformation: str
    is_dynamic: bool = False
    is_fallback_or_derived: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain.value,
            "units": self.units,
            "source_name": self.source_name,
            "provenance_kind": self.provenance.kind.value,
            "spatial_resolution": self.spatial_resolution,
            "temporal_resolution": self.temporal_resolution,
            "missing_data_policy": self.missing_data_policy,
            "transformation": self.transformation,
            "is_dynamic": self.is_dynamic,
            "is_fallback_or_derived": self.is_fallback_or_derived,
        }


@dataclass(frozen=True)
class FeatureCapabilityReport:
    """Honest capability audit detailing available and genuinely missing features."""

    dataset_name: str
    dataset_status: str
    crs: str
    grid_shape: tuple[int, int]
    step_index: int | None
    step_window: tuple[int, int] | None
    elapsed_minutes: int | None
    timestamp_utc: str | None
    available_features: tuple[str, ...]
    missing_features: dict[str, str]
    human_influence_available: bool
    temporal_features_available: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_status": self.dataset_status,
            "crs": self.crs,
            "grid_shape": list(self.grid_shape),
            "step_index": self.step_index,
            "step_window": list(self.step_window) if self.step_window is not None else None,
            "elapsed_minutes": self.elapsed_minutes,
            "timestamp_utc": self.timestamp_utc,
            "available_features": list(self.available_features),
            "missing_features": dict(self.missing_features),
            "human_influence_available": self.human_influence_available,
            "temporal_features_available": self.temporal_features_available,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ExtractedFeatureBundle:
    """Immutable container of spatially aligned, provenance-tagged predictive features."""

    dataset_name: str
    dataset_status: str
    grid: GridSpec
    features: dict[str, np.ndarray]
    valid_masks: dict[str, np.ndarray]
    descriptors: dict[str, FeatureDescriptor]
    capability_report: FeatureCapabilityReport
    burnable_mask: np.ndarray | None = None
    step_index: int | None = None
    elapsed_minutes: int | None = None
    timestamp_utc: str | None = None

    def __post_init__(self) -> None:
        shape = self.grid.shape
        frozen_feats: dict[str, np.ndarray] = {}
        frozen_masks: dict[str, np.ndarray] = {}
        for k, arr in self.features.items():
            if arr.shape != shape:
                raise ValueError(
                    f"Extracted feature {k!r} shape {arr.shape} does not match grid {shape}."
                )
            frozen_feats[k] = _freeze_array(arr, dtype=np.float32)
            if k not in self.valid_masks:
                m = np.isfinite(arr)
            else:
                m = self.valid_masks[k]
                if m.shape != shape:
                    raise ValueError(
                        f"Feature valid_mask {k!r} shape {m.shape} does not match grid {shape}."
                    )
            frozen_masks[k] = _freeze_array(m, dtype=bool)

        object.__setattr__(self, "features", frozen_feats)
        object.__setattr__(self, "valid_masks", frozen_masks)
        object.__setattr__(self, "descriptors", dict(self.descriptors))
        if self.burnable_mask is not None:
            if self.burnable_mask.shape != shape:
                raise ValueError(
                    f"burnable_mask shape {self.burnable_mask.shape} != grid {shape}"
                )
            object.__setattr__(self, "burnable_mask", _freeze_array(self.burnable_mask, dtype=bool))

    def to_feature_matrix(
        self,
        feature_names: tuple[str, ...] | list[str],
        row_indices: np.ndarray | None = None,
        col_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract 2D design matrix (N, D) and combined boolean validity mask (N,)."""
        missing = [f for f in feature_names if f not in self.features]
        if missing:
            raise KeyError(
                f"Requested feature(s) {missing} are not present in ExtractedFeatureBundle."
            )
        if row_indices is not None and col_indices is not None:
            rr = np.asarray(row_indices, dtype=np.int64)
            cc = np.asarray(col_indices, dtype=np.int64)
            cols = [self.features[f][rr, cc].astype(np.float64) for f in feature_names]
            masks = [self.valid_masks[f][rr, cc] for f in feature_names]
        else:
            cols = [self.features[f].reshape(-1).astype(np.float64) for f in feature_names]
            masks = [self.valid_masks[f].reshape(-1) for f in feature_names]
        X = np.column_stack(cols)
        valid = np.logical_and.reduce(masks)
        return X, valid


@dataclass(frozen=True)
class IgnitionRiskResult:
    """Immutable prediction output from heuristic baseline or trained ignition-risk model."""

    mode: IgnitionRiskMode
    ignition_risk_score: np.ndarray
    valid_mask: np.ndarray
    burnable_mask: np.ndarray
    risk_category: np.ndarray
    predicted_probability: np.ndarray | None
    is_calibrated_probability: bool
    output_semantics: str
    score_range: tuple[float, float]
    grid: GridSpec
    step_index: int | None
    elapsed_minutes: int | None
    timestamp_utc: str | None
    feature_contributions: dict[str, np.ndarray]
    active_weights: dict[str, float]
    category_thresholds: dict[str, float]
    capability_report: FeatureCapabilityReport
    provenance_summary: dict[str, str]
    configuration: dict[str, Any]
    model_metadata: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    data_adequacy: dict[str, Any] = field(default_factory=dict)
    runtime_ms: float = 0.0

    def __post_init__(self) -> None:
        shape = self.grid.shape
        for name, arr in (
            ("ignition_risk_score", self.ignition_risk_score),
            ("valid_mask", self.valid_mask),
            ("burnable_mask", self.burnable_mask),
            ("risk_category", self.risk_category),
        ):
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} does not match grid shape {shape}.")

        object.__setattr__(
            self, "ignition_risk_score", _freeze_array(self.ignition_risk_score, dtype=np.float32)
        )
        object.__setattr__(self, "valid_mask", _freeze_array(self.valid_mask, dtype=bool))
        object.__setattr__(self, "burnable_mask", _freeze_array(self.burnable_mask, dtype=bool))
        object.__setattr__(self, "risk_category", _freeze_array(self.risk_category, dtype=np.int8))

        if self.predicted_probability is not None:
            if not self.is_calibrated_probability:
                raise ValueError(
                    "predicted_probability may only be populated when is_calibrated_probability=True."
                )
            if self.predicted_probability.shape != shape:
                raise ValueError(
                    f"predicted_probability shape {self.predicted_probability.shape} != grid {shape}"
                )
            object.__setattr__(
                self,
                "predicted_probability",
                _freeze_array(self.predicted_probability, dtype=np.float32),
            )

        frozen_contrib: dict[str, np.ndarray] = {}
        for k, c_arr in self.feature_contributions.items():
            if c_arr.shape != shape:
                raise ValueError(f"feature_contributions[{k!r}] shape {c_arr.shape} != {shape}")
            frozen_contrib[k] = _freeze_array(c_arr, dtype=np.float32)
        object.__setattr__(self, "feature_contributions", frozen_contrib)
        object.__setattr__(self, "active_weights", dict(self.active_weights))
        object.__setattr__(self, "category_thresholds", dict(self.category_thresholds))
        object.__setattr__(self, "provenance_summary", dict(self.provenance_summary))
        object.__setattr__(self, "configuration", dict(self.configuration))
        if self.model_metadata is not None:
            object.__setattr__(self, "model_metadata", dict(self.model_metadata))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(self, "data_adequacy", dict(self.data_adequacy))

    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for cat in RiskCategory:
            counts[RISK_CATEGORY_LABELS[int(cat)]] = int((self.risk_category == int(cat)).sum())
        return counts

    def score_distribution(self) -> dict[str, Any]:
        burnable_valid = self.valid_mask & self.burnable_mask & np.isfinite(self.ignition_risk_score)
        non_burnable_valid = self.valid_mask & (~self.burnable_mask)
        invalid_count = int((~self.valid_mask).sum())
        vals = self.ignition_risk_score[burnable_valid].astype(np.float64)
        if vals.size == 0:
            stats = {
                "min": None,
                "p25": None,
                "median": None,
                "mean": None,
                "p75": None,
                "p95": None,
                "max": None,
            }
        else:
            stats = {
                "min": round(float(np.min(vals)), 4),
                "p25": round(float(np.percentile(vals, 25)), 4),
                "median": round(float(np.median(vals)), 4),
                "mean": round(float(np.mean(vals)), 4),
                "p75": round(float(np.percentile(vals, 75)), 4),
                "p95": round(float(np.percentile(vals, 95)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        return {
            **stats,
            "valid_burnable_cells": int(burnable_valid.sum()),
            "non_burnable_cells": int(non_burnable_valid.sum()),
            "invalid_cells": invalid_count,
        }

    def explain_cell(self, row: int, col: int, *, top_k: int = 5) -> dict[str, Any]:
        from fireline.prediction.explanations import explain_ignition_risk_cell

        return explain_ignition_risk_cell(self, row, col, top_k=top_k)

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "dataset_name": self.capability_report.dataset_name,
            "dataset_status": self.capability_report.dataset_status,
            "crs": self.grid.crs,
            "grid_shape": list(self.grid.shape),
            "step_index": self.step_index,
            "elapsed_minutes": self.elapsed_minutes,
            "timestamp_utc": self.timestamp_utc,
            "output_semantics": self.output_semantics,
            "is_calibrated_probability": self.is_calibrated_probability,
            "score_range": list(self.score_range),
            "category_thresholds": dict(self.category_thresholds),
            "category_counts": self.category_counts(),
            "score_distribution": self.score_distribution(),
            "active_weights": {k: round(float(v), 6) for k, v in self.active_weights.items()},
            "available_features": list(self.capability_report.available_features),
            "missing_features": dict(self.capability_report.missing_features),
            "data_adequacy": dict(self.data_adequacy),
            "provenance_summary": dict(self.provenance_summary),
            "model_metadata": dict(self.model_metadata) if self.model_metadata else None,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "runtime_ms": round(self.runtime_ms, 3),
        }

    def to_json_summary(self) -> str:
        return json.dumps(self.summary(), indent=2)


@dataclass(frozen=True)
class VulnerabilityResult:
    """Immutable exposure & vulnerability assessment separated from ignition risk."""

    dataset_name: str
    simulation_id: str
    scenario_id: str | None
    spread_model_name: str
    grid: GridSpec
    fire_exposure_state: np.ndarray
    time_to_impact_minutes: np.ndarray
    time_to_impact_category: np.ndarray
    exposure_score: np.ndarray
    sensitivity_score: np.ndarray
    vulnerability_score: np.ndarray
    vulnerability_category: np.ndarray
    valid_mask: np.ndarray
    component_contributions: dict[str, np.ndarray]
    asset_capability_status: str
    asset_exposure_table: pd.DataFrame | None
    output_semantics: str
    missing_capabilities: tuple[str, ...]
    provenance_summary: dict[str, str]
    configuration: dict[str, Any]
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    runtime_ms: float = 0.0
    as_of_elapsed_minutes: float = 0.0
    reference_snapshot_step: int = 0
    assessment_mode: str = "forecast_from_start"
    environmental_sensitivity_score: np.ndarray | None = None
    asset_criticality_score: np.ndarray | None = None

    def __post_init__(self) -> None:
        shape = self.grid.shape
        for name, arr in (
            ("fire_exposure_state", self.fire_exposure_state),
            ("time_to_impact_minutes", self.time_to_impact_minutes),
            ("time_to_impact_category", self.time_to_impact_category),
            ("exposure_score", self.exposure_score),
            ("sensitivity_score", self.sensitivity_score),
            ("vulnerability_score", self.vulnerability_score),
            ("vulnerability_category", self.vulnerability_category),
            ("valid_mask", self.valid_mask),
        ):
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} does not match grid shape {shape}.")

        object.__setattr__(
            self, "fire_exposure_state", _freeze_array(self.fire_exposure_state, dtype=np.int8)
        )
        object.__setattr__(
            self, "time_to_impact_minutes", _freeze_array(self.time_to_impact_minutes, dtype=np.float32)
        )
        object.__setattr__(
            self, "time_to_impact_category", _freeze_array(self.time_to_impact_category, dtype=np.int8)
        )
        object.__setattr__(self, "exposure_score", _freeze_array(self.exposure_score, dtype=np.float32))
        object.__setattr__(
            self, "sensitivity_score", _freeze_array(self.sensitivity_score, dtype=np.float32)
        )
        object.__setattr__(
            self, "vulnerability_score", _freeze_array(self.vulnerability_score, dtype=np.float32)
        )
        object.__setattr__(
            self,
            "vulnerability_category",
            _freeze_array(self.vulnerability_category, dtype=np.int8),
        )
        object.__setattr__(self, "valid_mask", _freeze_array(self.valid_mask, dtype=bool))

        frozen_comp: dict[str, np.ndarray] = {}
        for k, c_arr in self.component_contributions.items():
            if c_arr.shape != shape:
                raise ValueError(f"component_contributions[{k!r}] shape {c_arr.shape} != {shape}")
            frozen_comp[k] = _freeze_array(c_arr, dtype=np.float32)
        object.__setattr__(self, "component_contributions", frozen_comp)

        if self.asset_exposure_table is not None:
            object.__setattr__(
                self, "asset_exposure_table", self.asset_exposure_table.copy(deep=True)
            )
        object.__setattr__(self, "missing_capabilities", tuple(self.missing_capabilities))
        object.__setattr__(self, "provenance_summary", dict(self.provenance_summary))
        object.__setattr__(self, "configuration", dict(self.configuration))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))

        if self.environmental_sensitivity_score is None:
            env_s = self.sensitivity_score
        else:
            env_s = self.environmental_sensitivity_score
            if env_s.shape != shape:
                raise ValueError(
                    f"environmental_sensitivity_score shape {env_s.shape} != grid {shape}"
                )
        object.__setattr__(
            self,
            "environmental_sensitivity_score",
            _freeze_array(env_s, dtype=np.float32),
        )

        if self.asset_criticality_score is None:
            asset_c = np.zeros(shape, dtype=np.float32)
        else:
            asset_c = self.asset_criticality_score
            if asset_c.shape != shape:
                raise ValueError(
                    f"asset_criticality_score shape {asset_c.shape} != grid {shape}"
                )
        object.__setattr__(
            self,
            "asset_criticality_score",
            _freeze_array(asset_c, dtype=np.float32),
        )

    def exposure_state_counts(self) -> dict[str, int]:
        return {
            FIRE_EXPOSURE_STATE_LABELS[int(st)]: int((self.fire_exposure_state == int(st)).sum())
            for st in FireExposureState
        }

    def time_to_impact_counts(self) -> dict[str, int]:
        return {
            TIME_TO_IMPACT_LABELS[int(cat)]: int((self.time_to_impact_category == int(cat)).sum())
            for cat in TimeToImpactCategory
        }

    def vulnerability_category_counts(self) -> dict[str, int]:
        return {
            VULNERABILITY_CATEGORY_LABELS[int(cat)]: int((self.vulnerability_category == int(cat)).sum())
            for cat in VulnerabilityCategory
        }

    def explain_cell(self, row: int, col: int) -> dict[str, Any]:
        from fireline.prediction.explanations import explain_vulnerability_cell

        return explain_vulnerability_cell(self, row, col)

    def summary(self) -> dict[str, Any]:
        exposed_assets = 0
        threshold_breached = 0
        if self.asset_exposure_table is not None and not self.asset_exposure_table.empty:
            exposed_assets = int(self.asset_exposure_table["is_exposed"].sum())
            threshold_breached = int(self.asset_exposure_table["threshold_breached"].sum())

        valid_v = self.vulnerability_score[self.valid_mask & np.isfinite(self.vulnerability_score)]
        return {
            "dataset_name": self.dataset_name,
            "simulation_id": self.simulation_id,
            "scenario_id": self.scenario_id,
            "spread_model_name": self.spread_model_name,
            "crs": self.grid.crs,
            "grid_shape": list(self.grid.shape),
            "output_semantics": self.output_semantics,
            "as_of_elapsed_minutes": round(float(self.as_of_elapsed_minutes), 4),
            "reference_snapshot_step": int(self.reference_snapshot_step),
            "assessment_mode": self.assessment_mode,
            "historical_affected_cells": int(
                (self.fire_exposure_state == int(FireExposureState.ALREADY_AFFECTED)).sum()
            ),
            "asset_capability_status": self.asset_capability_status,
            "total_assets_evaluated": (
                int(len(self.asset_exposure_table))
                if self.asset_exposure_table is not None
                else 0
            ),
            "exposed_assets_count": exposed_assets,
            "threshold_breached_assets_count": threshold_breached,
            "exposure_state_counts": self.exposure_state_counts(),
            "time_to_impact_counts": self.time_to_impact_counts(),
            "vulnerability_category_counts": self.vulnerability_category_counts(),
            "max_vulnerability_score": round(float(valid_v.max()), 4) if valid_v.size else None,
            "mean_vulnerability_score": round(float(valid_v.mean()), 4) if valid_v.size else None,
            "missing_capabilities": list(self.missing_capabilities),
            "provenance_summary": dict(self.provenance_summary),
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "runtime_ms": round(self.runtime_ms, 3),
        }

    def to_json_summary(self) -> str:
        return json.dumps(self.summary(), indent=2)

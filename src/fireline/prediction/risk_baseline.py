"""Transparent, configurable heuristic ignition-risk baseline (no ML labels required).

Outputs a dimensionless 0-100 risk index:
    HEURISTIC_IGNITION_RISK_INDEX_NOT_CALIBRATED_PROBABILITY

A score of 80 is NOT an 80% probability of wildfire ignition. Calibrated
probabilities require an independently validated and calibrated supervised model.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.prediction.contracts import (
    HEURISTIC_OUTPUT_SEMANTICS,
    ExtractedFeatureBundle,
    IgnitionRiskMode,
    IgnitionRiskResult,
    RiskCategory,
)
from fireline.prediction.features import extract_environmental_features


@dataclass(frozen=True)
class FeatureNormalizationSpec:
    """Bounded min-max linear normalization into dimensionless [0, 1] risk score."""

    feature_name: str
    lower_bound: float
    upper_bound: float
    invert: bool = False
    rationale: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.lower_bound) or not math.isfinite(self.upper_bound):
            raise ValueError(f"Normalization bounds for {self.feature_name!r} must be finite")
        if self.upper_bound <= self.lower_bound:
            raise ValueError(
                f"upper_bound ({self.upper_bound}) must be > lower_bound ({self.lower_bound}) "
                f"for {self.feature_name!r}"
            )

    def normalize(self, values: np.ndarray) -> np.ndarray:
        scaled = (values.astype(np.float64) - self.lower_bound) / (
            self.upper_bound - self.lower_bound
        )
        clipped = np.clip(scaled, 0.0, 1.0)
        return (1.0 - clipped) if self.invert else clipped

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "invert": self.invert,
            "rationale": self.rationale,
        }


DEFAULT_NORMALIZATION_SPECS: dict[str, FeatureNormalizationSpec] = {
    "fuel_moisture_pct": FeatureNormalizationSpec(
        feature_name="fuel_moisture_pct",
        lower_bound=5.0,
        upper_bound=40.0,
        invert=True,
        rationale="Lower moisture towards dry threshold (5%) increases fine-fuel ignitability; >=40% saturates near zero.",
    ),
    "fuel_load_kg_m2": FeatureNormalizationSpec(
        feature_name="fuel_load_kg_m2",
        lower_bound=0.0,
        upper_bound=2.5,
        invert=False,
        rationale="Higher available combustible biomass increases ignition reception potential up to 2.5 kg/m^2.",
    ),
    "landcover_flammability_prior": FeatureNormalizationSpec(
        feature_name="landcover_flammability_prior",
        lower_bound=0.0,
        upper_bound=1.0,
        invert=False,
        rationale="Fallback land-cover susceptibility prior used ONLY when fuel_load_kg_m2 is absent (avoids double-counting).",
    ),
    "slope_deg": FeatureNormalizationSpec(
        feature_name="slope_deg",
        lower_bound=0.0,
        upper_bound=35.0,
        invert=False,
        rationale="Steeper terrain preheats upslope fuel beds and favors rapid ignition establishment.",
    ),
    "aspect_slope_drying_proxy": FeatureNormalizationSpec(
        feature_name="aspect_slope_drying_proxy",
        lower_bound=0.0,
        upper_bound=1.0,
        invert=False,
        rationale=(
            "Uncalibrated topographic SSW aspect-slope orientation proxy (NOT solar position or physical drying); "
            "excluded from DEFAULT_HEURISTIC_WEIGHTS (weight=0.0) to avoid double-counting slope_deg."
        ),
    ),
    "wind_speed_m_s": FeatureNormalizationSpec(
        feature_name="wind_speed_m_s",
        lower_bound=0.0,
        upper_bound=12.0,
        invert=False,
        rationale="Higher surface/10m wind increases oxygen supply and sustains early ember/flame establishment.",
    ),
    "temperature_c": FeatureNormalizationSpec(
        feature_name="temperature_c",
        lower_bound=10.0,
        upper_bound=40.0,
        invert=False,
        rationale="Warmer ambient air reduces fuel preheating energy required to reach ignition temperature.",
    ),
    "relative_humidity_pct": FeatureNormalizationSpec(
        feature_name="relative_humidity_pct",
        lower_bound=15.0,
        upper_bound=90.0,
        invert=True,
        rationale="Drier atmospheric boundary layer accelerates dead fine-fuel desiccation.",
    ),
    "precipitation_mm_per_10min": FeatureNormalizationSpec(
        feature_name="precipitation_mm_per_10min",
        lower_bound=0.0,
        upper_bound=2.5,
        invert=True,
        rationale="Active 10-minute rainfall directly damps surface ignition potential.",
    ),
    "distance_to_roads_m": FeatureNormalizationSpec(
        feature_name="distance_to_roads_m",
        lower_bound=0.0,
        upper_bound=2000.0,
        invert=True,
        rationale="Optional human-access proximity risk (only used if genuine road-distance raster is supplied).",
    ),
    "settlement_proximity_m": FeatureNormalizationSpec(
        feature_name="settlement_proximity_m",
        lower_bound=0.0,
        upper_bound=2000.0,
        invert=True,
        rationale="Optional wildland-urban interface proximity (only used if genuine settlement raster is supplied).",
    ),
}

# Uncalibrated expert domain heuristic weights (NOT statistically learned from data).
# Terrain weight (0.20) is assigned solely to slope_deg; aspect_slope_drying_proxy is
# excluded by default (0.0) to prevent double-counting slope magnitude.
DEFAULT_HEURISTIC_WEIGHTS: dict[str, float] = {
    "fuel_moisture_pct": 0.30,
    "fuel_load_kg_m2": 0.20,
    "slope_deg": 0.20,
    "wind_speed_m_s": 0.15,
    "temperature_c": 0.05,
    "relative_humidity_pct": 0.05,
    "precipitation_mm_per_10min": 0.05,
}


@dataclass(frozen=True)
class HeuristicRiskConfig:
    """Explicit configuration for heuristic ignition-risk scoring and fixed 25-point score bands."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HEURISTIC_WEIGHTS))
    normalization_specs: dict[str, FeatureNormalizationSpec] = field(
        default_factory=lambda: dict(DEFAULT_NORMALIZATION_SPECS)
    )
    use_landcover_fallback_when_fuel_missing: bool = True
    landcover_fallback_weight: float = 0.20
    # Fixed equal-width 25-point score bands over [0, 100] index (NOT empirical quartiles or probabilities)
    category_thresholds: tuple[float, float, float] = (25.0, 50.0, 75.0)
    forbid_synthetic: bool = False
    require_burnable_mask: bool = True

    def __post_init__(self) -> None:
        clean_w: dict[str, float] = {}
        for k, v in self.weights.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"Heuristic weight for {k!r} must be finite and >= 0, got {v}")
            clean_w[str(k)] = fv
        if not any(v > 0.0 for v in clean_w.values()) and self.landcover_fallback_weight <= 0.0:
            raise ValueError("At least one positive weight must be configured.")
        if (
            not math.isfinite(self.landcover_fallback_weight)
            or self.landcover_fallback_weight < 0.0
        ):
            raise ValueError(
                f"landcover_fallback_weight must be >= 0, got {self.landcover_fallback_weight}"
            )
        if len(self.category_thresholds) != 3:
            raise ValueError("category_thresholds must be a 3-tuple (moderate, high, very_high)")
        t1, t2, t3 = (float(x) for x in self.category_thresholds)
        if not (0.0 < t1 < t2 < t3 < 100.0):
            raise ValueError(
                f"category_thresholds must satisfy 0 < t1 < t2 < t3 < 100, got {(t1, t2, t3)}"
            )
        object.__setattr__(self, "weights", clean_w)
        object.__setattr__(self, "normalization_specs", dict(self.normalization_specs))
        object.__setattr__(self, "category_thresholds", (t1, t2, t3))

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "normalization_specs": {k: v.to_dict() for k, v in self.normalization_specs.items()},
            "use_landcover_fallback_when_fuel_missing": self.use_landcover_fallback_when_fuel_missing,
            "landcover_fallback_weight": self.landcover_fallback_weight,
            "category_thresholds": {
                "moderate": self.category_thresholds[0],
                "high": self.category_thresholds[1],
                "very_high": self.category_thresholds[2],
            },
            "forbid_synthetic": self.forbid_synthetic,
        }


def compute_heuristic_ignition_risk(
    dataset_or_features: FirelineDataset | ExtractedFeatureBundle,
    *,
    config: HeuristicRiskConfig | None = None,
    step: int = 0,
    step_window: tuple[int, int] | None = None,
    observation_timestamp_utc: str | None = None,
    moisture_multiplier: float = 1.0,
) -> IgnitionRiskResult:
    """Compute a transparent, configurable 0-100 heuristic ignition-risk index map."""
    t0 = time.perf_counter()
    cfg = config or HeuristicRiskConfig()

    if isinstance(dataset_or_features, ExtractedFeatureBundle):
        bundle = dataset_or_features
        if cfg.forbid_synthetic:
            for fname, desc in bundle.descriptors.items():
                if desc.provenance.is_synthetic:
                    raise DatasetValidationError(
                        f"Heuristic risk refused synthetic feature {fname!r} under forbid_synthetic=True.",
                        findings=(
                            ValidationFinding(
                                code="SYNTHETIC_DATA_FORBIDDEN",
                                severity=FindingSeverity.ERROR,
                                component="prediction.risk_baseline",
                                message=f"Feature {fname!r} has SYNTHETIC provenance.",
                            ),
                        ),
                    )
    else:
        bundle = extract_environmental_features(
            dataset_or_features,
            step=step,
            step_window=step_window,
            observation_timestamp_utc=observation_timestamp_utc,
            moisture_multiplier=moisture_multiplier,
            forbid_synthetic=cfg.forbid_synthetic,
        )

    grid = bundle.grid
    shape = grid.shape
    warnings = list(bundle.capability_report.warnings)

    # Determine burnable mask & structural validity.
    if bundle.burnable_mask is not None and "burnable_mask" in bundle.valid_masks:
        burnable_bool = bundle.burnable_mask
        bm_valid = bundle.valid_masks["burnable_mask"]
    elif cfg.require_burnable_mask:
        raise DatasetValidationError(
            "Heuristic ignition risk requires 'burnable_mask' to separate non-burnable cells.",
            findings=(
                ValidationFinding(
                    code="MISSING_BURNABLE_MASK",
                    severity=FindingSeverity.ERROR,
                    component="prediction.risk_baseline",
                    message="burnable_mask absent; cannot distinguish water/urban cells from fuel.",
                ),
            ),
        )
    else:
        burnable_bool = np.ones(shape, dtype=bool)
        bm_valid = np.ones(shape, dtype=bool)

    # Resolve raw requested weights without double-counting fuel_load & landcover prior.
    raw_weights: dict[str, float] = {}
    missing_weighted: list[str] = []
    for fname, w in cfg.weights.items():
        if w <= 0.0:
            continue
        if fname not in cfg.normalization_specs:
            raise ValueError(
                f"Configured positive weight for {fname!r} has no FeatureNormalizationSpec."
            )
        if fname in bundle.features:
            raw_weights[fname] = w
        else:
            missing_weighted.append(fname)

    # Documented fallback only when fuel_load_kg_m2 is missing.
    landcover_fallback_used = False
    if (
        "fuel_load_kg_m2" not in bundle.features
        and cfg.use_landcover_fallback_when_fuel_missing
        and cfg.landcover_fallback_weight > 0.0
        and "landcover_flammability_prior" in bundle.features
        and "landcover_flammability_prior" not in raw_weights
    ):
        raw_weights["landcover_flammability_prior"] = cfg.landcover_fallback_weight
        landcover_fallback_used = True
        warnings.append(
            "FUEL_LOAD_FALLBACK_ACTIVE: fuel_load_kg_m2 unavailable; using uncalibrated "
            "landcover_flammability_prior fallback (not measured fuel biomass)."
        )

    if not raw_weights:
        raise DatasetValidationError(
            "No usable positive-weight features available for heuristic ignition risk.",
            findings=(
                ValidationFinding(
                    code="NO_USABLE_RISK_FEATURES",
                    severity=FindingSeverity.ERROR,
                    component="prediction.risk_baseline",
                    message=f"All weighted features missing: {missing_weighted}.",
                ),
            ),
        )

    configured_primary_weight = sum(w for w in cfg.weights.values() if w > 0.0)
    available_primary_weight = sum(
        w for k, w in cfg.weights.items() if w > 0.0 and k in bundle.features
    )
    coverage_fraction = (
        available_primary_weight / configured_primary_weight
        if configured_primary_weight > 0.0
        else 0.0
    )

    if missing_weighted:
        warnings.append(
            f"PARTIAL_FEATURE_SET_RENORMALIZED: missing weighted features {missing_weighted}; "
            "weights renormalized over available inputs."
        )
        warnings.append(
            f"DATA_ADEQUACY_WARNING: Only {coverage_fraction * 100.0:.1f}% of configured primary "
            f"heuristic weight is supported by available inputs (missing={missing_weighted}). "
            "Output is an incomplete relative index and CANNOT be interpreted as ignition probability."
        )

    data_adequacy: dict[str, Any] = {
        "status": (
            "COMPLETE_PRIMARY_HEURISTIC_INPUTS"
            if not missing_weighted
            else "LIMITED_PARTIAL_INPUTS_INDEX_ONLY"
        ),
        "primary_weight_coverage_fraction": round(float(coverage_fraction), 6),
        "available_active_features": sorted(raw_weights.keys()),
        "missing_primary_weighted_features": list(missing_weighted),
        "landcover_fallback_used": landcover_fallback_used,
        "human_influence_available": bundle.capability_report.human_influence_available,
        "temporal_features_available": bundle.capability_report.temporal_features_available,
        "calibrated_probability_supported": False,
    }

    w_sum = sum(raw_weights.values())
    active_weights = {k: v / w_sum for k, v in raw_weights.items()}

    # Combined valid mask across burnable_mask and every active feature.
    combined_valid = bm_valid.copy()
    for fname in active_weights:
        combined_valid &= bundle.valid_masks[fname]

    # Compute normalized feature scores & weighted contributions.
    raw_sum = np.zeros(shape, dtype=np.float64)
    feature_contributions: dict[str, np.ndarray] = {}
    provenance_summary: dict[str, str] = {}
    for fname, w_norm in active_weights.items():
        spec = cfg.normalization_specs[fname]
        norm_score = spec.normalize(bundle.features[fname])
        contrib = np.full(shape, np.nan, dtype=np.float32)
        burnable_valid = combined_valid & burnable_bool
        contrib[burnable_valid] = (100.0 * w_norm * norm_score[burnable_valid]).astype(np.float32)
        contrib[combined_valid & (~burnable_bool)] = np.float32(0.0)
        feature_contributions[fname] = contrib
        raw_sum[burnable_valid] += 100.0 * w_norm * norm_score[burnable_valid]
        provenance_summary[fname] = bundle.descriptors[fname].provenance.kind.value

    score = np.full(shape, np.nan, dtype=np.float32)
    burnable_valid = combined_valid & burnable_bool
    score[combined_valid & (~burnable_bool)] = np.float32(0.0)
    score[burnable_valid] = np.clip(raw_sum[burnable_valid], 0.0, 100.0).astype(np.float32)

    t1, t2, t3 = cfg.category_thresholds
    category = np.full(shape, int(RiskCategory.INVALID_OR_NODATA), dtype=np.int8)
    category[combined_valid & (~burnable_bool)] = int(RiskCategory.NON_BURNABLE)
    category[burnable_valid & (score < t1)] = int(RiskCategory.LOW)
    category[burnable_valid & (score >= t1) & (score < t2)] = int(RiskCategory.MODERATE)
    category[burnable_valid & (score >= t2) & (score < t3)] = int(RiskCategory.HIGH)
    category[burnable_valid & (score >= t3)] = int(RiskCategory.VERY_HIGH)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    limitations = (
        "Heuristic 0-100 index computed without historical ignition-label training; NOT a calibrated ignition probability.",
        "Weights are uncalibrated expert domain heuristics (not statistically learned); thresholds (25/50/75) are fixed 25-point score bands, NOT empirical quartiles.",
        "When weather or fuel inputs are missing, weights renormalize over available features, altering score baselines.",
    )

    return IgnitionRiskResult(
        mode=IgnitionRiskMode.RISK_BASELINE,
        ignition_risk_score=score,
        valid_mask=combined_valid,
        burnable_mask=burnable_bool,
        risk_category=category,
        predicted_probability=None,
        is_calibrated_probability=False,
        output_semantics=HEURISTIC_OUTPUT_SEMANTICS,
        score_range=(0.0, 100.0),
        grid=grid,
        step_index=bundle.step_index,
        elapsed_minutes=bundle.elapsed_minutes,
        timestamp_utc=bundle.timestamp_utc,
        feature_contributions=feature_contributions,
        active_weights=active_weights,
        category_thresholds={"moderate": t1, "high": t2, "very_high": t3},
        capability_report=bundle.capability_report,
        provenance_summary=provenance_summary,
        configuration=cfg.to_dict(),
        model_metadata=None,
        warnings=tuple(warnings),
        limitations=limitations,
        data_adequacy=data_adequacy,
        runtime_ms=runtime_ms,
    )

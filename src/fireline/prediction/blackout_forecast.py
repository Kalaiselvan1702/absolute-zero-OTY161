"""FIRELINE THE BLACKOUT: Causal 30/60-minute new-spread forecasting (Integration 03).

Forecasts the two directly labelled future-spread events from CAL01:
    - `new_affected_3`: unaffected at checkpoint `t`, newly affected within 3 steps (30 min).
    - `new_affected_6`: unaffected at checkpoint `t`, newly affected within 6 steps (60 min).

Scientific and causal boundaries:
    - Future active-burning at +3/+6 has NO direct truth label in this release;
      its estimate is strictly omitted/null with reason
      `NOT_DIRECTLY_LABELLED / NOT_VALIDATED`.
    - Optional `p_cumulative_affected_30m/60m` are derived from disjoint-event
      semantics (`p_affected_now + p_new_affected_{30m,60m}`, clipped to `[0, 1]`)
      and explicitly tagged `DERIVED_FROM_DISJOINT_SEMANTICS`.
    - Enforces `0 <= p_new_affected_30m <= p_new_affected_60m <= 1` and zeros
      out non-burnable (`rock`) cells without ever using truth `affected_now`
      as an inference-time oracle mask.
    - `historical_transitions.csv` is evaluated ONLY in a separate
      grouped-by-`scenario_id` experiment (`evaluate_historical_transitions_grouped_cv`);
      it is NEVER treated as a 30/60-minute label.
    - Blind inference (`predict_blackout_forecast_bundle`) accepts ONLY
      `BlackoutFeatureTable` and frozen fitted models — never `BlackoutTruthBundle`.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import special

from fireline.contracts.validation import DatasetValidationError
from fireline.data.blackout_features import (
    KEY_COLUMNS,
    BlackoutFeatureTable,
)
from fireline.data.blackout_replay import (
    CAL01_SCENARIO_ID,
    BlackoutTruthBundle,
    sha256_frame,
)
from fireline.prediction.blackout_state import (
    BLACKOUT_PRIOR_MODEL_VERSION,
    BLACKOUT_STATE_MODEL_VERSION,
    FORBIDDEN_MODEL_FEATURE_COLUMNS,
    FoldPreprocessor,
    MultinomialLogRegConfig,
    MultinomialLogRegEstimator,
    PriorBaselineEstimator,
    _assert_clean_feature_columns,
    _binary_metrics,
    _package_versions,
    _require_binary_int_array,
    assign_spatial_blocks,
    build_group_kfold_splits,
    encode_current_state_targets,
    select_stationary_state_feature_columns,
)
from fireline.prediction.risk_model import (
    GradientBoostingClassifier,
    LogisticRegressionClassifier,
)

BLACKOUT_FORECAST_SCHEMA_VERSION = "blackout_forecast_v1"
FUTURE_ACTIVE_BURNING_STATUS = "NOT_DIRECTLY_LABELLED / NOT_VALIDATED"
CUMULATIVE_AFFECTED_DERIVATION = "DERIVED_FROM_DISJOINT_SEMANTICS"

FORECAST_TARGETS: tuple[str, ...] = ("new_affected_3", "new_affected_6")
FORECAST_PROB_COLUMNS: tuple[str, ...] = ("p_new_affected_30m", "p_new_affected_60m")

FORECAST_REQUIRED_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "checkpoint_step",
    "cell_id",
    "row",
    "col",
    "burnable",
    "p_unaffected_now",
    "p_affected_not_burning_now",
    "p_burning_now",
    "p_affected_now",
    "p_new_affected_30m",
    "p_new_affected_60m",
    "p_cumulative_affected_30m",
    "p_cumulative_affected_60m",
    "cumulative_affected_derivation",
    "p_burning_plus_30m",
    "p_burning_plus_60m",
    "future_active_burning_status",
    "predictive_entropy_now",
    "uncertainty_type",
    "thermal_source_count",
    "thermal_observation_age_steps",
    "thermal_conflict_score",
    "weather_station_count",
    "weather_observation_age_steps",
    "model_version",
    "calibration_version",
    "feature_schema_version",
    "replay_provenance_id",
    "readiness_status",
)

_PROB_EPS = 1e-12
_COHERENCE_TOL = 1e-12


class BlackoutForecastError(DatasetValidationError):
    """Raised when BLACKOUT forecast inputs, targets, coherence, or contracts fail."""


def _enforce_horizon_coherence(
    p30: np.ndarray,
    p60: np.ndarray,
    burnable: np.ndarray,
    *,
    enforce_burnable_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Project `(p30, p60)` onto `0 <= p30 <= p60 <= 1` and record adjustment stats."""
    a = np.clip(np.asarray(p30, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(p60, dtype=np.float64), 0.0, 1.0)
    if a.shape != b.shape:
        raise BlackoutForecastError(f"p30 shape {a.shape} != p60 shape {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise BlackoutForecastError("Forecast probabilities contain non-finite values")
    violated = a > b + _COHERENCE_TOL
    max_adj = float(np.max(a - b)) if np.any(a > b) else 0.0
    a_proj = np.minimum(a, b)
    b_proj = b.copy()
    if enforce_burnable_mask:
        nb = burnable == 0
        a_proj[nb] = 0.0
        b_proj[nb] = 0.0
    stats = {
        "method": "conservative_min_projection_p30_le_p60",
        "rows_adjusted": int(violated.sum()),
        "adjustment_fraction": float(violated.mean()) if len(a) else 0.0,
        "max_adjustment": max_adj,
    }
    return a_proj, b_proj, stats


def validate_forecast_frame(
    df: pd.DataFrame,
    *,
    enforce_burnable_mask: bool = True,
) -> None:
    """Validate all forecast contract columns, bounds, coherence, and mask rules."""
    missing = sorted(set(FORECAST_REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise BlackoutForecastError(f"Forecast frame missing required columns: {missing}")
    if df.empty:
        raise BlackoutForecastError("Forecast frame is empty")
    if df.duplicated(["scenario_id", "checkpoint_step", "cell_id"]).any():
        raise BlackoutForecastError("Forecast frame contains duplicate (scenario_id, checkpoint_step, cell_id) keys")

    prob_cols = (
        "p_unaffected_now",
        "p_affected_not_burning_now",
        "p_burning_now",
        "p_affected_now",
        "p_new_affected_30m",
        "p_new_affected_60m",
        "p_cumulative_affected_30m",
        "p_cumulative_affected_60m",
    )
    arrays: dict[str, np.ndarray] = {}
    for col in prob_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise BlackoutForecastError(f"Forecast column {col!r} contains non-finite values")
        if ((arr < 0.0) | (arr > 1.0)).any():
            raise BlackoutForecastError(f"Forecast column {col!r} contains values outside [0, 1]")
        arrays[col] = arr

    simplex_err = np.abs(
        arrays["p_unaffected_now"] + arrays["p_affected_not_burning_now"] + arrays["p_burning_now"] - 1.0
    )
    if (simplex_err > 1e-9).any():
        raise BlackoutForecastError(f"Current-state probabilities do not sum to 1 (max err={simplex_err.max():.3e})")
    if (arrays["p_burning_now"] > arrays["p_affected_now"] + _COHERENCE_TOL).any():
        raise BlackoutForecastError("Current-state hierarchy violated: p_burning_now > p_affected_now")
    if (arrays["p_new_affected_30m"] > arrays["p_new_affected_60m"] + _COHERENCE_TOL).any():
        raise BlackoutForecastError("Horizon coherence violated: p_new_affected_30m > p_new_affected_60m")
    if (arrays["p_cumulative_affected_30m"] > arrays["p_cumulative_affected_60m"] + _COHERENCE_TOL).any():
        raise BlackoutForecastError("Cumulative coherence violated: p_cum_30m > p_cum_60m")

    # Future active-burning must remain explicitly null/unvalidated.
    if df["p_burning_plus_30m"].notna().any() or df["p_burning_plus_60m"].notna().any():
        raise BlackoutForecastError("Unlabelled future active-burning probabilities must remain null")

    burnable = _require_binary_int_array(df["burnable"], "forecast.burnable")
    if enforce_burnable_mask:
        nb = burnable == 0
        if nb.any():
            for col in (
                "p_burning_now",
                "p_affected_now",
                "p_new_affected_30m",
                "p_new_affected_60m",
            ):
                if (arrays[col][nb] > _COHERENCE_TOL).any():
                    raise BlackoutForecastError(f"Non-burnable cells have positive {col}")


def _align_forecast_targets(
    truth_bundle: BlackoutTruthBundle,
    features_df: pd.DataFrame,
    *,
    expected_scenario_id: str | None = CAL01_SCENARIO_ID,
) -> pd.DataFrame:
    """Validate truth invariants and align `new_affected_3` / `new_affected_6` to `features_df`."""
    # Reuses all Integration 02 target/burnable/key checks first.
    state_targets, _ = encode_current_state_targets(
        truth_bundle, features_df, expected_scenario_id=expected_scenario_id
    )
    truth = truth_bundle.truth
    for col in FORECAST_TARGETS:
        if col not in truth.columns:
            raise BlackoutForecastError(f"Truth bundle missing required forecast target column: {col}")
    t_sub = pd.DataFrame({
        "scenario_id": truth["scenario_id"].astype(str).str.strip().to_numpy(),
        "cutoff_step": pd.to_numeric(truth["cutoff_step"], errors="raise").astype(np.int64).to_numpy(),
        "cell_id": truth["cell_id"].astype(str).str.strip().to_numpy(),
        "new_affected_3": _require_binary_int_array(truth["new_affected_3"], "truth.new_affected_3"),
        "new_affected_6": _require_binary_int_array(truth["new_affected_6"], "truth.new_affected_6"),
    })
    keys_df = pd.DataFrame({
        "scenario_id": features_df["scenario_id"].astype(str).str.strip().to_numpy(),
        "cutoff_step": pd.to_numeric(features_df["cutoff_step"], errors="raise").astype(np.int64).to_numpy(),
        "cell_id": features_df["cell_id"].astype(str).str.strip().to_numpy(),
        "_orig": np.arange(len(features_df), dtype=np.int64),
    })
    merged = keys_df.merge(t_sub, on=list(KEY_COLUMNS), how="inner", validate="one_to_one")
    if len(merged) != len(features_df):
        raise BlackoutForecastError("Forecast target alignment mismatch with features_df")
    merged = merged.sort_values("_orig", kind="mergesort").reset_index(drop=True)
    out = state_targets.copy()
    out["new_affected_3"] = merged["new_affected_3"].to_numpy(dtype=np.int64)
    out["new_affected_6"] = merged["new_affected_6"].to_numpy(dtype=np.int64)
    return out


@dataclass(frozen=True)
class BinaryHorizonConfig:
    """Configuration for one horizon model family (prior / logreg / gbt)."""

    model_kind: str = "logreg"
    l2_reg: float = 100.0
    gbt_n_estimators: int = 25
    gbt_learning_rate: float = 0.12
    gbt_max_depth: int = 2
    gbt_min_samples_leaf: int = 8
    clip_z: float = 10.0
    seed: int = 20261222

    def __post_init__(self) -> None:
        if self.model_kind not in ("prior", "logreg", "gbt"):
            raise BlackoutForecastError(f"Unsupported model_kind: {self.model_kind!r}")
        if not math.isfinite(self.l2_reg) or self.l2_reg < 0:
            raise BlackoutForecastError(f"l2_reg must be finite and >= 0; got {self.l2_reg}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_kind": self.model_kind,
            "l2_reg": self.l2_reg,
            "gbt_n_estimators": self.gbt_n_estimators,
            "gbt_learning_rate": self.gbt_learning_rate,
            "gbt_max_depth": self.gbt_max_depth,
            "gbt_min_samples_leaf": self.gbt_min_samples_leaf,
            "clip_z": self.clip_z,
            "seed": self.seed,
        }


class BinaryHorizonEstimator:
    """Single-horizon binary probability estimator using native NumPy/SciPy only."""

    def __init__(self, feature_columns: Sequence[str], config: BinaryHorizonConfig) -> None:
        self.feature_columns = tuple(str(c) for c in feature_columns)
        self.config = config
        self.preprocessor_ = FoldPreprocessor(
            input_columns=self.feature_columns,
            add_missing_indicators=True,
            clip_z=config.clip_z,
        )
        self.prior_: float = 0.0
        self.constant_class_: int | None = None
        self.model_: Any = None
        self.is_fitted_: bool = False

    def fit(self, features_df: pd.DataFrame, y: np.ndarray) -> "BinaryHorizonEstimator":
        _assert_clean_feature_columns(self.feature_columns, list(features_df.columns))
        yi = np.asarray(y, dtype=np.int64).reshape(-1)
        if len(yi) != len(features_df) or len(yi) == 0:
            raise BlackoutForecastError("Training features and binary labels must be non-empty and aligned")
        if not np.isin(yi, [0, 1]).all():
            raise BlackoutForecastError("Binary forecast labels must be strictly in {0, 1}")

        self.prior_ = float(yi.mean())
        if self.config.model_kind == "prior" or len(np.unique(yi)) == 1:
            if self.config.model_kind != "prior":
                self.constant_class_ = int(yi[0])
            self.is_fitted_ = True
            return self

        X_raw = features_df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        Z = self.preprocessor_.fit_transform(X_raw)
        if self.config.model_kind == "logreg":
            self.model_ = LogisticRegressionClassifier(
                l2_reg=self.config.l2_reg,
                balance_classes=False,
            ).fit(Z, yi, seed=self.config.seed)
        else:
            self.model_ = GradientBoostingClassifier(
                n_estimators=self.config.gbt_n_estimators,
                learning_rate=self.config.gbt_learning_rate,
                max_depth=self.config.gbt_max_depth,
                min_samples_leaf=self.config.gbt_min_samples_leaf,
            ).fit(Z, yi, seed=self.config.seed)
        self.is_fitted_ = True
        return self

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise BlackoutForecastError("BinaryHorizonEstimator is not fitted")
        n = len(features_df)
        if self.config.model_kind == "prior":
            return np.full(n, self.prior_, dtype=np.float64)
        if self.constant_class_ is not None:
            return np.full(n, float(self.constant_class_), dtype=np.float64)
        _assert_clean_feature_columns(self.feature_columns, list(features_df.columns))
        X_raw = features_df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        Z = self.preprocessor_.transform(X_raw)
        logits = np.clip(self.model_.predict_raw_score(Z), -40.0, 40.0)
        return np.clip(special.expit(logits), _PROB_EPS, 1.0 - _PROB_EPS)


@dataclass
class FrozenBlackoutForecastPipeline:
    """Frozen CAL01-fitted current-state + 30m/60m forecast bundle for blind inference."""

    state_model: MultinomialLogRegEstimator | PriorBaselineEstimator
    model_30m: BinaryHorizonEstimator
    model_60m: BinaryHorizonEstimator
    feature_columns: tuple[str, ...]
    feature_schema_version: str
    model_version: str
    calibration_version: str
    readiness_status: str
    enforce_burnable_mask: bool = True
    pipeline_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.pipeline_sha256:
            payload = (
                f"{BLACKOUT_FORECAST_SCHEMA_VERSION}|{self.model_version}|"
                f"{self.calibration_version}|{self.feature_schema_version}|"
                f"{self.readiness_status}|{','.join(self.feature_columns)}"
            )
            self.pipeline_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate_forecast_metrics(
    forecast_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute honest proper scoring and ranking metrics for 30m and 60m new spread."""
    keys_f = pd.DataFrame({
        "scenario_id": forecast_df["scenario_id"].astype(str).to_numpy(),
        "cutoff_step": forecast_df["checkpoint_step"].to_numpy(dtype=np.int64),
        "cell_id": forecast_df["cell_id"].astype(str).to_numpy(),
        "p_new_affected_30m": forecast_df["p_new_affected_30m"].to_numpy(dtype=np.float64),
        "p_new_affected_60m": forecast_df["p_new_affected_60m"].to_numpy(dtype=np.float64),
        "thermal_source_count": forecast_df["thermal_source_count"].to_numpy(dtype=np.int64),
        "burnable": forecast_df["burnable"].to_numpy(dtype=np.int64),
    })
    merged = keys_f.merge(
        targets_df[list(KEY_COLUMNS) + list(FORECAST_TARGETS)],
        on=list(KEY_COLUMNS),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(forecast_df) or len(merged) != len(targets_df):
        raise BlackoutForecastError("Forecast and target frames do not share identical keys")
    return {
        "n": int(len(merged)),
        "new_affected_3": _binary_metrics(
            merged["new_affected_3"].to_numpy(dtype=np.int64),
            merged["p_new_affected_30m"].to_numpy(dtype=np.float64),
            n_bins=n_bins,
        ),
        "new_affected_6": _binary_metrics(
            merged["new_affected_6"].to_numpy(dtype=np.int64),
            merged["p_new_affected_60m"].to_numpy(dtype=np.float64),
            n_bins=n_bins,
        ),
    }


def _build_forecast_frame(
    features_df: pd.DataFrame,
    state_probs: np.ndarray,
    p30_raw: np.ndarray,
    p60_raw: np.ndarray,
    *,
    model_version: str,
    calibration_version: str,
    feature_schema_version: str,
    replay_provenance_id: str,
    readiness_status: str,
    enforce_burnable_mask: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    burnable = _require_binary_int_array(features_df["burnable"], "features_df.burnable")
    sp = np.clip(np.asarray(state_probs, dtype=np.float64), 0.0, 1.0)
    sp = sp / np.maximum(sp.sum(axis=1, keepdims=True), _PROB_EPS)
    if enforce_burnable_mask:
        nb = burnable == 0
        sp[nb, 0] = 1.0
        sp[nb, 1] = 0.0
        sp[nb, 2] = 0.0

    p_unaff = sp[:, 0]
    p_anb = sp[:, 1]
    p_burn = sp[:, 2]
    p_aff = np.clip(p_anb + p_burn, 0.0, 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.maximum(0.0, np.where(sp > 0.0, -sp * np.log(np.maximum(sp, _PROB_EPS)), 0.0).sum(axis=1))

    p30, p60, coh_stats = _enforce_horizon_coherence(
        p30_raw, p60_raw, burnable, enforce_burnable_mask=enforce_burnable_mask
    )
    p_cum_30 = np.clip(p_aff + p30, 0.0, 1.0)
    p_cum_60 = np.clip(np.maximum(p_cum_30, p_aff + p60), 0.0, 1.0)

    df = pd.DataFrame({
        "scenario_id": features_df["scenario_id"].astype(str).to_numpy(),
        "checkpoint_step": features_df["cutoff_step"].to_numpy(dtype=np.int64),
        "cell_id": features_df["cell_id"].astype(str).to_numpy(),
        "row": features_df["array_row"].to_numpy(dtype=np.int64),
        "col": features_df["array_col"].to_numpy(dtype=np.int64),
        "burnable": burnable,
        "p_unaffected_now": p_unaff,
        "p_affected_not_burning_now": p_anb,
        "p_burning_now": p_burn,
        "p_affected_now": p_aff,
        "p_new_affected_30m": p30,
        "p_new_affected_60m": p60,
        "p_cumulative_affected_30m": p_cum_30,
        "p_cumulative_affected_60m": p_cum_60,
        "cumulative_affected_derivation": CUMULATIVE_AFFECTED_DERIVATION,
        "p_burning_plus_30m": np.nan,
        "p_burning_plus_60m": np.nan,
        "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
        "predictive_entropy_now": ent,
        "uncertainty_type": "PREDICTIVE_SHANNON_ENTROPY_NATS_NOT_EPISTEMIC",
        "thermal_source_count": features_df["thermal_source_count"].to_numpy(dtype=np.int64),
        "thermal_observation_age_steps": features_df["thermal_observation_age_steps"].to_numpy(dtype=np.float64),
        "thermal_conflict_score": features_df["thermal_conflict_score"].to_numpy(dtype=np.float64),
        "weather_station_count": features_df["weather_station_count"].to_numpy(dtype=np.int64),
        "weather_observation_age_steps": features_df["weather_observation_age_steps"].to_numpy(dtype=np.float64),
        "model_version": model_version,
        "calibration_version": calibration_version,
        "feature_schema_version": feature_schema_version,
        "replay_provenance_id": replay_provenance_id,
        "readiness_status": readiness_status,
    })
    validate_forecast_frame(df, enforce_burnable_mask=enforce_burnable_mask)
    return df, coh_stats


def assess_forecast_readiness(
    cv_metrics: dict[str, Any],
    prior_cv_metrics: dict[str, Any],
    chrono_metrics: dict[str, Any],
    prior_chrono_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Honestly classify forecast model readiness vs prior on spatial CV & chrono holdout."""
    cv_b3 = cv_metrics["new_affected_3"]["brier_score"] < prior_cv_metrics["new_affected_3"]["brier_score"]
    cv_b6 = cv_metrics["new_affected_6"]["brier_score"] < prior_cv_metrics["new_affected_6"]["brier_score"]
    cv_l3 = cv_metrics["new_affected_3"]["log_loss"] < prior_cv_metrics["new_affected_3"]["log_loss"]
    cv_l6 = cv_metrics["new_affected_6"]["log_loss"] < prior_cv_metrics["new_affected_6"]["log_loss"]
    ch_l3 = chrono_metrics["new_affected_3"]["log_loss"] < prior_chrono_metrics["new_affected_3"]["log_loss"]
    ch_l6 = chrono_metrics["new_affected_6"]["log_loss"] < prior_chrono_metrics["new_affected_6"]["log_loss"]
    ch_pr3 = (
        chrono_metrics["new_affected_3"]["pr_auc_average_precision"] is not None
        and prior_chrono_metrics["new_affected_3"]["pr_auc_average_precision"] is not None
        and chrono_metrics["new_affected_3"]["pr_auc_average_precision"]
        > prior_chrono_metrics["new_affected_3"]["pr_auc_average_precision"]
    )
    ch_pr6 = (
        chrono_metrics["new_affected_6"]["pr_auc_average_precision"] is not None
        and prior_chrono_metrics["new_affected_6"]["pr_auc_average_precision"] is not None
        and chrono_metrics["new_affected_6"]["pr_auc_average_precision"]
        > prior_chrono_metrics["new_affected_6"]["pr_auc_average_precision"]
    )

    if cv_b3 and cv_b6 and cv_l3 and cv_l6 and ch_l3 and ch_l6 and ch_pr3 and ch_pr6:
        status = "VALIDATED_FOR_FORECAST"
        reason = "Model beats prior on both horizons across spatial CV and chronological holdout."
    elif cv_b3 and cv_b6 and cv_l3 and cv_l6 and (ch_pr3 or ch_pr6):
        status = "LOW_CONFIDENCE"
        reason = (
            "Model beats prior on spatial CV proper scoring rules, but chronological holdout "
            "log-loss or PR-AUC does not consistently improve on both horizons."
        )
    else:
        status = "PRIOR_ONLY"
        reason = "Model failed to beat prior reliably; conservative prior baseline recommended."

    return {
        "readiness_status": status,
        "reason": reason,
        "checks": {
            "cv_beats_brier_30m": bool(cv_b3),
            "cv_beats_brier_60m": bool(cv_b6),
            "cv_beats_logloss_30m": bool(cv_l3),
            "cv_beats_logloss_60m": bool(cv_l6),
            "chrono_beats_logloss_30m": bool(ch_l3),
            "chrono_beats_logloss_60m": bool(ch_l6),
            "chrono_beats_prauc_30m": bool(ch_pr3),
            "chrono_beats_prauc_60m": bool(ch_pr6),
        },
    }


def run_cal01_forecast_benchmark(
    feature_table: BlackoutFeatureTable,
    truth_bundle: BlackoutTruthBundle,
    *,
    feature_columns: Sequence[str] | None = None,
    candidate_configs: Sequence[BinaryHorizonConfig] | None = None,
    n_splits: int = 5,
    spatial_block_size_cells: int = 8,
    seed: int = 20261222,
    state_l2_reg: float = 100.0,
    enforce_burnable_mask: bool = True,
) -> dict[str, Any]:
    """Compare prior, regularized logistic regression, and GBT on CAL01 30/60m targets."""
    df = feature_table.features
    targets_df = _align_forecast_targets(truth_bundle, df)
    cols = (
        select_stationary_state_feature_columns(feature_table)
        if feature_columns is None
        else _assert_clean_feature_columns(feature_columns, list(df.columns))
    )
    configs = list(candidate_configs) if candidate_configs is not None else [
        BinaryHorizonConfig(model_kind="prior", seed=seed),
        BinaryHorizonConfig(model_kind="logreg", l2_reg=100.0, seed=seed),
        BinaryHorizonConfig(model_kind="gbt", n_estimators=25, learning_rate=0.12, max_depth=2, seed=seed),
    ]

    blocks = assign_spatial_blocks(df, block_size_cells=spatial_block_size_cells)
    splits = build_group_kfold_splits(blocks, n_splits=n_splits, seed=seed)
    burnable = df["burnable"].to_numpy(dtype=np.int64) == 1
    y_state = targets_df["state_code"].to_numpy(dtype=np.int64)
    y3 = targets_df["new_affected_3"].to_numpy(dtype=np.int64)
    y6 = targets_df["new_affected_6"].to_numpy(dtype=np.int64)
    trn_ch = df["cutoff_step"].isin({18, 30, 42}).to_numpy() & burnable
    tst_ch = df["cutoff_step"].isin({54, 66}).to_numpy()
    prov_id = str(feature_table.provenance.get("replay_provenance_id", feature_table.table_sha256))

    # Shared OOF current-state beliefs (stationary features, l2=100).
    state_cfg = MultinomialLogRegConfig(l2_reg=state_l2_reg, max_iter=1000)
    oof_state = np.zeros((len(df), 3), dtype=np.float64)
    for tr, va in splits:
        sm = MultinomialLogRegEstimator(cols, feature_schema_version=feature_table.schema_version, config=state_cfg)
        sm.fit(df.iloc[tr[burnable[tr]]], y_state[tr[burnable[tr]]])
        oof_state[va] = sm.predict_state_proba(df.iloc[va])
    ch_state_m = MultinomialLogRegEstimator(cols, feature_schema_version=feature_table.schema_version, config=state_cfg)
    ch_state_m.fit(df.loc[trn_ch], y_state[trn_ch])
    ch_state_p = ch_state_m.predict_state_proba(df.loc[tst_ch])

    results_by_kind: dict[str, Any] = {}
    oof_frames: dict[str, pd.DataFrame] = {}

    for cfg in configs:
        oof_p3 = np.zeros(len(df), dtype=np.float64)
        oof_p6 = np.zeros(len(df), dtype=np.float64)
        for tr, va in splits:
            tr_b = tr[burnable[tr]]
            m3 = BinaryHorizonEstimator(cols, cfg).fit(df.iloc[tr_b], y3[tr_b])
            m6 = BinaryHorizonEstimator(cols, cfg).fit(df.iloc[tr_b], y6[tr_b])
            oof_p3[va] = m3.predict_proba(df.iloc[va])
            oof_p6[va] = m6.predict_proba(df.iloc[va])

        oof_df, coh_cv = _build_forecast_frame(
            df, oof_state, oof_p3, oof_p6,
            model_version=f"blackout_forecast_{cfg.model_kind}_v1",
            calibration_version="none_raw_proper_score",
            feature_schema_version=feature_table.schema_version,
            replay_provenance_id=prov_id,
            readiness_status="BENCHMARK_EVALUATION",
            enforce_burnable_mask=enforce_burnable_mask,
        )
        cv_m = evaluate_forecast_metrics(oof_df, targets_df)
        burn_m = evaluate_forecast_metrics(
            oof_df.loc[burnable].reset_index(drop=True),
            targets_df.loc[burnable].reset_index(drop=True),
        )
        per_ckpt = []
        for cutoff in sorted(df["cutoff_step"].unique().tolist()):
            cm = (df["cutoff_step"] == cutoff).to_numpy()
            per_ckpt.append({
                "cutoff_step": int(cutoff),
                **evaluate_forecast_metrics(
                    oof_df.loc[cm].reset_index(drop=True),
                    targets_df.loc[cm].reset_index(drop=True),
                ),
            })

        # Chronological stress test (18,30,42 -> 54,66).
        cm3 = BinaryHorizonEstimator(cols, cfg).fit(df.loc[trn_ch], y3[trn_ch])
        cm6 = BinaryHorizonEstimator(cols, cfg).fit(df.loc[trn_ch], y6[trn_ch])
        ch_df, coh_ch = _build_forecast_frame(
            df.loc[tst_ch].reset_index(drop=True),
            ch_state_p,
            cm3.predict_proba(df.loc[tst_ch]),
            cm6.predict_proba(df.loc[tst_ch]),
            model_version=f"blackout_forecast_{cfg.model_kind}_v1",
            calibration_version="none_raw_proper_score",
            feature_schema_version=feature_table.schema_version,
            replay_provenance_id=prov_id,
            readiness_status="CHRONOLOGICAL_STRESS_TEST",
            enforce_burnable_mask=enforce_burnable_mask,
        )
        ch_m = evaluate_forecast_metrics(ch_df, targets_df.loc[tst_ch].reset_index(drop=True))

        results_by_kind[cfg.model_kind] = {
            "config": cfg.to_dict(),
            "cv_all_cells": cv_m,
            "cv_burnable_only": burn_m,
            "per_checkpoint": per_ckpt,
            "chrono_18_30_42_to_54_66": ch_m,
            "coherence_adjustments_cv": coh_cv,
            "coherence_adjustments_chrono": coh_ch,
            "oof_sha256": sha256_frame(oof_df, ("scenario_id", "checkpoint_step", "cell_id")),
        }
        oof_frames[cfg.model_kind] = oof_df

    # Compute readiness for every non-prior model against prior.
    if "prior" in results_by_kind:
        for k, entry in results_by_kind.items():
            if k == "prior":
                entry["readiness"] = {
                    "readiness_status": "PRIOR_ONLY",
                    "reason": "Conservative training-fold prevalence baseline.",
                }
            else:
                entry["readiness"] = assess_forecast_readiness(
                    entry["cv_all_cells"],
                    results_by_kind["prior"]["cv_all_cells"],
                    entry["chrono_18_30_42_to_54_66"],
                    results_by_kind["prior"]["chrono_18_30_42_to_54_66"],
                )

    return {
        "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
        "feature_columns": list(cols),
        "feature_columns_sha256": hashlib.sha256(",".join(cols).encode("utf-8")).hexdigest(),
        "models": results_by_kind,
        "oof_frames": oof_frames,
        "package_versions": _package_versions(),
        "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
        "cumulative_affected_derivation": CUMULATIVE_AFFECTED_DERIVATION,
    }


def fit_frozen_forecast_pipeline(
    feature_table: BlackoutFeatureTable,
    truth_bundle: BlackoutTruthBundle,
    *,
    feature_columns: Sequence[str] | None = None,
    horizon_config: BinaryHorizonConfig | None = None,
    state_l2_reg: float = 100.0,
    readiness_status: str = "LOW_CONFIDENCE",
    enforce_burnable_mask: bool = True,
) -> FrozenBlackoutForecastPipeline:
    """Fit and freeze CAL01-only current-state + 30m/60m models for blind inference."""
    df = feature_table.features
    targets_df = _align_forecast_targets(truth_bundle, df)
    cols = (
        select_stationary_state_feature_columns(feature_table)
        if feature_columns is None
        else _assert_clean_feature_columns(feature_columns, list(df.columns))
    )
    hcfg = horizon_config or BinaryHorizonConfig(model_kind="logreg", l2_reg=100.0)
    burnable = df["burnable"].to_numpy(dtype=np.int64) == 1
    df_fit = df.loc[burnable].reset_index(drop=True)
    t_fit = targets_df.loc[burnable].reset_index(drop=True)

    state_model = MultinomialLogRegEstimator(
        cols,
        feature_schema_version=feature_table.schema_version,
        config=MultinomialLogRegConfig(l2_reg=state_l2_reg, max_iter=1000),
    ).fit(df_fit, t_fit["state_code"].to_numpy(dtype=np.int64))
    m30 = BinaryHorizonEstimator(cols, hcfg).fit(df_fit, t_fit["new_affected_3"].to_numpy(dtype=np.int64))
    m60 = BinaryHorizonEstimator(cols, hcfg).fit(df_fit, t_fit["new_affected_6"].to_numpy(dtype=np.int64))

    return FrozenBlackoutForecastPipeline(
        state_model=state_model,
        model_30m=m30,
        model_60m=m60,
        feature_columns=cols,
        feature_schema_version=feature_table.schema_version,
        model_version=f"blackout_forecast_{hcfg.model_kind}_v1",
        calibration_version="none_raw_proper_score",
        readiness_status=readiness_status,
        enforce_burnable_mask=enforce_burnable_mask,
    )


def predict_blackout_forecast_bundle(
    pipeline: FrozenBlackoutForecastPipeline,
    feature_table: BlackoutFeatureTable,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run blind-safe current-state + 30m/60m inference without any truth bundle."""
    if not isinstance(feature_table, BlackoutFeatureTable):
        raise TypeError(f"Expected BlackoutFeatureTable; got {type(feature_table).__name__}")
    df = feature_table.features
    leaked = sorted(FORBIDDEN_MODEL_FEATURE_COLUMNS & set(df.columns))
    # METADATA_ONLY_COLUMNS are allowed inside feature_table.features, only target cols are forbidden.
    target_leaked = sorted(
        {"burning_now", "affected_now", "new_affected_3", "new_affected_6", "state_code", "state_label"}
        & set(df.columns)
    )
    if target_leaked:
        raise BlackoutForecastError(f"Forbidden truth columns detected during inference: {target_leaked}")
    del leaked

    sp = pipeline.state_model.predict_state_proba(df)
    p30 = pipeline.model_30m.predict_proba(df)
    p60 = pipeline.model_60m.predict_proba(df)
    prov_id = str(feature_table.provenance.get("replay_provenance_id", feature_table.table_sha256))
    out_df, coh_stats = _build_forecast_frame(
        df, sp, p30, p60,
        model_version=pipeline.model_version,
        calibration_version=pipeline.calibration_version,
        feature_schema_version=pipeline.feature_schema_version,
        replay_provenance_id=prov_id,
        readiness_status=pipeline.readiness_status,
        enforce_burnable_mask=pipeline.enforce_burnable_mask,
    )
    meta = {
        "schema_version": BLACKOUT_FORECAST_SCHEMA_VERSION,
        "pipeline_sha256": pipeline.pipeline_sha256,
        "model_version": pipeline.model_version,
        "calibration_version": pipeline.calibration_version,
        "readiness_status": pipeline.readiness_status,
        "replay_provenance_id": prov_id,
        "feature_table_sha256": feature_table.table_sha256,
        "forecast_sha256": sha256_frame(out_df, ("scenario_id", "checkpoint_step", "cell_id")),
        "rows": int(len(out_df)),
        "coherence_adjustments": coh_stats,
        "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
        "cumulative_affected_derivation": CUMULATIVE_AFFECTED_DERIVATION,
    }
    return out_df, meta


def evaluate_historical_transitions_grouped_cv(
    ht_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    l2_reg: float = 1.0,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Separate grouped-by-`scenario_id` CV on `historical_transitions.csv` (1-step only).

    This dataset represents 1-step transition ignition (`ignited_next_step`), NOT
    directly observed 30/60-minute checkpoint labels. Never split rows randomly.
    """
    req = {"scenario_id", "fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "ignited_next_step"}
    missing = sorted(req - set(ht_df.columns))
    if missing:
        raise BlackoutForecastError(f"historical_transitions missing required columns: {missing}")
    feat_cols = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
    X = ht_df[feat_cols].to_numpy(dtype=np.float64)
    y = _require_binary_int_array(ht_df["ignited_next_step"], "historical_transitions.ignited_next_step")
    groups = ht_df["scenario_id"].astype(str).to_numpy()
    splits = build_group_kfold_splits(groups, n_splits=n_splits, seed=seed)

    oof_lr = np.zeros(len(ht_df), dtype=np.float64)
    oof_pr = np.zeros(len(ht_df), dtype=np.float64)
    for tr, va in splits:
        assert len(set(groups[tr]) & set(groups[va])) == 0
        oof_pr[va] = float(y[tr].mean())
        pre = FoldPreprocessor(input_columns=feat_cols, add_missing_indicators=True)
        Z_tr = pre.fit_transform(X[tr])
        Z_va = pre.transform(X[va])
        clf = LogisticRegressionClassifier(l2_reg=l2_reg, balance_classes=False).fit(Z_tr, y[tr], seed=seed)
        oof_lr[va] = np.clip(special.expit(np.clip(clf.predict_raw_score(Z_va), -40.0, 40.0)), _PROB_EPS, 1.0 - _PROB_EPS)

    return {
        "dataset": "historical_transitions.csv",
        "target": "ignited_next_step (1-step auxiliary transition ONLY — NOT 30/60m checkpoint label)",
        "rows": int(len(ht_df)),
        "unique_scenarios": int(len(np.unique(groups))),
        "grouping": f"GroupKFold({n_splits}) strictly by scenario_id (0 overlap)",
        "prior_baseline": _binary_metrics(y, oof_pr),
        "logistic_regression": _binary_metrics(y, oof_lr),
    }


__all__ = [
    "BLACKOUT_FORECAST_SCHEMA_VERSION",
    "CUMULATIVE_AFFECTED_DERIVATION",
    "FORECAST_PROB_COLUMNS",
    "FORECAST_REQUIRED_COLUMNS",
    "FORECAST_TARGETS",
    "FUTURE_ACTIVE_BURNING_STATUS",
    "BinaryHorizonConfig",
    "BinaryHorizonEstimator",
    "BlackoutForecastError",
    "FrozenBlackoutForecastPipeline",
    "assess_forecast_readiness",
    "evaluate_forecast_metrics",
    "evaluate_historical_transitions_grouped_cv",
    "fit_frozen_forecast_pipeline",
    "predict_blackout_forecast_bundle",
    "run_cal01_forecast_benchmark",
    "validate_forecast_frame",
]

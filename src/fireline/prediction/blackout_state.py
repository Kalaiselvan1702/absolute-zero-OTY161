"""FIRELINE THE BLACKOUT: Current hidden-state reconstruction & spatial CV.

Estimates the *current* cell-level wildfire state from a strictly causal
`BlackoutFeatureTable` (observations + static terrain/source metadata only):

    - State 0: `UNAFFECTED`           (`affected_now == 0`)
    - State 1: `AFFECTED_NOT_BURNING` (`affected_now == 1` and `burning_now == 0`)
    - State 2: `BURNING`              (`burning_now == 1` and `affected_now == 1`)

Probability hierarchy enforced by construction from the single 3-class model:
    - `p_burning_now  = P(BURNING)`
    - `p_affected_now = P(AFFECTED_NOT_BURNING) + P(BURNING)`
    - `p_unaffected + p_affected_not_burning + p_burning_now == 1.0`
    - `p_burning_now <= p_affected_now`

Strict isolation guarantees:
    - Inference (`predict_current_state_beliefs`) accepts ONLY a fitted model
      and a `BlackoutFeatureTable`; it NEVER accepts `BlackoutTruthBundle`.
    - Future targets (`new_affected_3`, `new_affected_6`) are NEVER used as
      features and NEVER predicted by this module.
    - Calibration truth enters ONLY through `encode_current_state_targets`,
      `run_cal01_current_state_cv`, and `run_cal01_chronological_stress_test`
      via `BlackoutTruthBundle(evaluation_only=True)`.
    - Uses native NumPy/SciPy (matching `fireline.prediction.risk_model`);
      adds no external ML framework dependency.
"""
from __future__ import annotations

import hashlib
import math
import platform
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special

from fireline.contracts.validation import DatasetValidationError
from fireline.data.blackout_features import (
    BLACKOUT_FEATURE_SCHEMA_VERSION,
    FORBIDDEN_TARGET_COLUMNS,
    KEY_COLUMNS,
    METADATA_ONLY_COLUMNS,
    BlackoutFeatureTable,
)
from fireline.data.blackout_replay import (
    CAL01_SCENARIO_ID,
    BlackoutTruthBundle,
    sha256_frame,
)
from fireline.prediction.evaluation import (
    compute_calibration_curve,
    compute_pr_auc,
    compute_roc_auc,
)

BLACKOUT_STATE_MODEL_VERSION = "blackout_current_state_logreg_v1"
BLACKOUT_PRIOR_MODEL_VERSION = "blackout_current_state_prior_v1"

STATE_UNAFFECTED = 0
STATE_AFFECTED_NOT_BURNING = 1
STATE_BURNING = 2
STATE_NAMES: tuple[str, ...] = ("UNAFFECTED", "AFFECTED_NOT_BURNING", "BURNING")
N_STATES = 3

_PROB_EPS = 1e-15
_PROB_SUM_TOL = 1e-9
_COHERENCE_TOL = 1e-12
_ENTROPY_MAX = math.log(N_STATES)

FORBIDDEN_MODEL_FEATURE_COLUMNS: frozenset[str] = frozenset({
    *FORBIDDEN_TARGET_COLUMNS,
    *METADATA_ONLY_COLUMNS,
})

BELIEF_REQUIRED_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "cutoff_step",
    "cell_id",
    "p_unaffected",
    "p_affected_not_burning",
    "p_burning_now",
    "p_affected_now",
    "predictive_entropy",
    "burnable",
    "thermal_source_count",
    "thermal_observation_age_steps",
    "thermal_conflict_score",
    "weather_station_count",
    "weather_observation_age_steps",
    "model_version",
    "feature_schema_version",
    "replay_provenance_id",
)

SCOPE_LIMITATION_NOTE = (
    "Current-state reconstruction only (UNAFFECTED / AFFECTED_NOT_BURNING / BURNING). "
    "Does NOT predict future new_affected_3/new_affected_6 spread, does NOT use "
    "historical_transitions.csv, and is NOT integrated into Phase 7.3 dispatch. "
    "Within-CAL01 spatial grouped validation is NOT blind-scenario generalization "
    "or external validation."
)


class BlackoutStateError(DatasetValidationError):
    """Raised when BLACKOUT state target, feature, belief, or CV contracts fail."""


class CurrentStateEstimator(Protocol):
    """Protocol for 3-class current hidden-state estimators."""

    model_version: str
    feature_columns: tuple[str, ...]
    feature_schema_version: str

    def predict_state_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return `(n_rows, 3)` probabilities for (UNAFFECTED, AFFECTED_NOT_BURNING, BURNING)."""


# ---------------------------------------------------------------------------
# Feature selection and target encoding (strict isolation)
# ---------------------------------------------------------------------------


RAW_CIRCULAR_ANGLE_COLUMNS: frozenset[str] = frozenset({
    "terrain_aspect_deg",
    "weather_wind_from_deg",
})


def select_default_state_feature_columns(feature_table: BlackoutFeatureTable) -> tuple[str, ...]:
    """Select observation/terrain features safe for linear current-state modeling.

    Excludes key/coordinate metadata, terrain-derived `burnable` mask, any
    truth/target columns, raw discontinuous circular angles in `[0, 360)`
    (their continuous sin/cos and u/v vector encodings are kept), and absolute
    `*_latest_event_step` timestamps (which drift chronologically; stationary
    `*_age_steps` and `*_latency_*` are kept).
    """
    if not isinstance(feature_table, BlackoutFeatureTable):
        raise TypeError(
            f"Expected BlackoutFeatureTable; got {type(feature_table).__name__}"
        )
    cols = []
    for c in feature_table.feature_columns:
        if c in FORBIDDEN_MODEL_FEATURE_COLUMNS or c in RAW_CIRCULAR_ANGLE_COLUMNS:
            continue
        if c.endswith("_latest_event_step"):
            continue
        cols.append(c)
    if not cols:
        raise BlackoutStateError("No valid modeling feature columns found in BlackoutFeatureTable")
    return tuple(cols)


def select_stationary_state_feature_columns(feature_table: BlackoutFeatureTable) -> tuple[str, ...]:
    """Select current-state features excluding non-stationary `weather_*` clock proxies.

    In wind-shift scenarios, scenario-wide weather variables vary sharply across
    checkpoints and act as hidden timestamp shortcuts in spatial CV that fail
    catastrophically on chronological holdouts. Keeping thermal, observation-only
    spatial context, and static terrain avoids that shortcut without blindly
    clipping raw weather packets.
    """
    base = select_default_state_feature_columns(feature_table)
    cols = tuple(c for c in base if not c.startswith("weather_"))
    if not cols:
        raise BlackoutStateError("No stationary non-weather feature columns found in BlackoutFeatureTable")
    return cols


class TemperatureScalingCalibrator:
    """Fold-safe single-parameter multiclass temperature scaling (T > 0).

    Minimizes mean multiclass log-loss on inner-fold OOF probabilities (never
    on outer held-out rows). Preserves class ranking, simplex sum, and the
    `P(burning_now) <= P(affected_now)` hierarchy.
    """

    def __init__(self, *, min_temp: float = 0.25, max_temp: float = 20.0) -> None:
        if not (math.isfinite(min_temp) and math.isfinite(max_temp) and 0.0 < min_temp <= max_temp):
            raise BlackoutStateError(f"Invalid temperature bounds: [{min_temp}, {max_temp}]")
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.temperature_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TemperatureScalingCalibrator":
        p = np.asarray(probs, dtype=np.float64)
        yi = np.asarray(y, dtype=np.int64).reshape(-1)
        if p.ndim != 2 or p.shape[1] != N_STATES or len(p) != len(yi) or len(yi) == 0:
            raise BlackoutStateError("probs (n, 3) and labels (n,) must be non-empty and aligned")
        if not np.isfinite(p).all() or not np.isin(yi, [0, 1, 2]).all():
            raise BlackoutStateError("probs must be finite and labels strictly in {0, 1, 2}")
        log_p = np.log(np.clip(p, _PROB_EPS, 1.0))

        def _nll(log_t: float) -> float:
            t = math.exp(log_t)
            scaled = log_p / t
            lse = special.logsumexp(scaled, axis=1)
            return float(-np.mean(scaled[np.arange(len(yi)), yi] - lse))

        res = optimize.minimize_scalar(
            _nll,
            bounds=(math.log(self.min_temp), math.log(self.max_temp)),
            method="bounded",
        )
        self.temperature_ = float(math.exp(float(res.x)))
        self.is_fitted_ = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise BlackoutStateError("TemperatureScalingCalibrator is not fitted")
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != N_STATES:
            raise BlackoutStateError(f"Expected probability matrix (n, {N_STATES}); got {p.shape}")
        if not np.isfinite(p).all():
            raise BlackoutStateError("probs must be finite")
        log_p = np.log(np.clip(p, _PROB_EPS, 1.0))
        scaled = special.softmax(log_p / self.temperature_, axis=1)
        scaled = np.clip(scaled, 0.0, 1.0)
        return scaled / np.maximum(scaled.sum(axis=1, keepdims=True), _PROB_EPS)


def assess_current_state_readiness(
    cv_result: dict[str, Any],
    chrono_result: dict[str, Any],
    *,
    min_burn_pr_auc_delta: float = 0.02,
) -> dict[str, Any]:
    """Classify current-state model readiness honestly against the prior baseline.

    Returns one of:
        - `VALIDATED_FOR_CURRENT_STATE`: beats prior on both spatial CV and
          chronological holdout multiclass log-loss, multiclass Brier, and both
          `burning_now` / `affected_now` PR-AUC margins.
        - `LOW_CONFIDENCE`: beats prior overall on both spatial CV and
          chronological holdout proper scoring rules and `affected_now` PR-AUC,
          but `burning_now` discrimination under shift is weak.
        - `PRIOR_ONLY`: fails to beat prior on spatial CV or chronological
          holdout multiclass log-loss; do not promote learned probabilities.
    """
    cv_pr = cv_result["aggregate_all_cells"]["prior_baseline"]
    cv_m = cv_result["aggregate_all_cells"]["multinomial_logreg"]
    ch_pr = chrono_result["prior_baseline"]
    ch_m = chrono_result["multinomial_logreg"]

    cv_beats_ll = cv_m["multiclass_log_loss"] < cv_pr["multiclass_log_loss"]
    cv_beats_br = cv_m["multiclass_brier_score"] < cv_pr["multiclass_brier_score"]
    ch_beats_ll = ch_m["multiclass_log_loss"] < ch_pr["multiclass_log_loss"]
    ch_beats_br = ch_m["multiclass_brier_score"] < ch_pr["multiclass_brier_score"]

    ch_b_pr_m = ch_m["burning_now"]["pr_auc_average_precision"]
    ch_b_pr_p = ch_pr["burning_now"]["pr_auc_average_precision"]
    ch_a_pr_m = ch_m["affected_now"]["pr_auc_average_precision"]
    ch_a_pr_p = ch_pr["affected_now"]["pr_auc_average_precision"]

    burn_shift_ok = (
        ch_b_pr_m is not None
        and ch_b_pr_p is not None
        and (ch_b_pr_m - ch_b_pr_p) >= min_burn_pr_auc_delta
    )
    aff_shift_ok = (
        ch_a_pr_m is not None
        and ch_a_pr_p is not None
        and ch_a_pr_m > ch_a_pr_p
    )
    converged = bool(cv_result["reproducibility"]["all_folds_converged"]) and bool(
        chrono_result.get("logreg_converged", False)
    )

    if not (converged and cv_beats_ll and cv_beats_br and ch_beats_ll and ch_beats_br and aff_shift_ok):
        status = "PRIOR_ONLY"
        reason = "Learned model failed to beat prior baseline reliably on both spatial CV and chronological holdout."
    elif not burn_shift_ok:
        status = "LOW_CONFIDENCE"
        reason = (
            "Model beats prior baseline on spatial CV and chronological multiclass log-loss, Brier, "
            "and affected_now PR-AUC, but burning_now PR-AUC under chronological shift remains weak."
        )
    else:
        status = "VALIDATED_FOR_CURRENT_STATE"
        reason = (
            "Model beats prior baseline on spatial CV and chronological holdout proper scoring rules "
            "and both burning_now and affected_now PR-AUC margins."
        )

    return {
        "readiness_status": status,
        "reason": reason,
        "converged": converged,
        "checks": {
            "cv_beats_multiclass_log_loss": bool(cv_beats_ll),
            "cv_beats_multiclass_brier": bool(cv_beats_br),
            "chrono_beats_multiclass_log_loss": bool(ch_beats_ll),
            "chrono_beats_multiclass_brier": bool(ch_beats_br),
            "chrono_affected_pr_auc_improves": bool(aff_shift_ok),
            "chrono_burning_pr_auc_margin_met": bool(burn_shift_ok),
        },
        "deltas": {
            "cv_multiclass_log_loss": float(cv_m["multiclass_log_loss"] - cv_pr["multiclass_log_loss"]),
            "chrono_multiclass_log_loss": float(ch_m["multiclass_log_loss"] - ch_pr["multiclass_log_loss"]),
            "chrono_burning_pr_auc": (
                None if (ch_b_pr_m is None or ch_b_pr_p is None) else float(ch_b_pr_m - ch_b_pr_p)
            ),
            "chrono_affected_pr_auc": (
                None if (ch_a_pr_m is None or ch_a_pr_p is None) else float(ch_a_pr_m - ch_a_pr_p)
            ),
        },
    }


def _assert_clean_feature_columns(feature_columns: Sequence[str], available_cols: Sequence[str]) -> tuple[str, ...]:
    cols = tuple(str(c) for c in feature_columns)
    if not cols:
        raise BlackoutStateError("feature_columns must be non-empty")
    if len(set(cols)) != len(cols):
        raise BlackoutStateError("feature_columns must not contain duplicates")
    leaked = sorted(set(cols) & FORBIDDEN_MODEL_FEATURE_COLUMNS)
    if leaked:
        raise BlackoutStateError(f"Forbidden target/metadata columns passed as model features: {leaked}")
    missing = sorted(set(cols) - set(available_cols))
    if missing:
        raise BlackoutStateError(f"Feature table missing requested model columns: {missing}")
    return cols


def _require_binary_int_array(values: pd.Series, label: str) -> np.ndarray:
    """Validate strictly binary {0, 1} non-null values without silent truncation."""
    num = pd.to_numeric(values, errors="coerce")
    arr = num.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise BlackoutStateError(f"{label} contains null, non-numeric, or non-finite values")
    uniq = set(arr.tolist())
    if not uniq.issubset({0.0, 1.0}):
        raise BlackoutStateError(f"{label} must be strictly binary {{0, 1}}; found {sorted(uniq)[:10]}")
    return arr.astype(np.int64)


def _require_integer_cutoff_series(values: pd.Series, label: str) -> pd.Series:
    num = pd.to_numeric(values, errors="coerce")
    arr = num.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all() or not np.all(np.floor(arr) == arr) or (arr < 0).any():
        raise BlackoutStateError(f"{label} must contain non-null non-negative integer cutoff steps")
    return pd.Series(arr.astype(np.int64), index=values.index)


def encode_current_state_targets(
    truth_bundle: BlackoutTruthBundle,
    features_df: pd.DataFrame,
    *,
    expected_scenario_id: str | None = CAL01_SCENARIO_ID,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate CAL01 truth invariants and derive 3 mutually exclusive current states.

    Validates:
        - `truth_bundle` is `BlackoutTruthBundle(evaluation_only=True)`.
        - Exact one-to-one key match on `(scenario_id, cutoff_step, cell_id)`.
        - Binary `{0, 1}` labels for `burning_now`, `affected_now`, `burnable`
          (and `new_affected_3`, `new_affected_6` when present).
        - `burning_now == 1 => affected_now == 1`.
        - `new_affected_3 == 1 => new_affected_6 == 1` (if present).
        - `new_affected_6 == 1 => affected_now == 0` (if present).
        - `burnable == 0 =>` zero positives across all label columns.
        - Terrain-derived `features_df["burnable"]` EXACTLY matches `truth["burnable"]`.

    Returns a DataFrame aligned identically to `features_df` row order containing
    evaluation-only labels (`state_code`, `state_label`, `burning_now`,
    `affected_now`, `burnable`) and a summary dict.
    """
    if not isinstance(truth_bundle, BlackoutTruthBundle) or not truth_bundle.evaluation_only:
        raise BlackoutStateError("A valid evaluation-only BlackoutTruthBundle is required")

    truth = truth_bundle.truth
    if expected_scenario_id is not None:
        scenarios = set(truth["scenario_id"].astype(str).unique())
        if scenarios != {expected_scenario_id}:
            raise BlackoutStateError(
                f"Expected truth for scenario {expected_scenario_id!r} only; found {sorted(scenarios)}"
            )

    req_truth = {"scenario_id", "cutoff_step", "cell_id", "burning_now", "affected_now", "burnable"}
    missing_t = sorted(req_truth - set(truth.columns))
    if missing_t:
        raise BlackoutStateError(f"Truth bundle missing required columns: {missing_t}")
    if "burnable" not in features_df.columns:
        raise BlackoutStateError("features_df missing terrain-derived 'burnable' column")

    # Binary label validation.
    check_cols = ["burning_now", "affected_now", "burnable"]
    for opt_col in ("new_affected_3", "new_affected_6"):
        if opt_col in truth.columns:
            check_cols.append(opt_col)
    for col in check_cols:
        num = pd.to_numeric(truth[col], errors="coerce")
        if num.isna().any() or not set(num.unique().tolist()).issubset({0, 1, 0.0, 1.0}):
            raise BlackoutStateError(f"Truth column {col!r} must be strictly binary 0/1 with no nulls")
        truth[col] = num.astype(np.int64)

    # Exact target invariants (never silently repair).
    if ((truth["burning_now"] == 1) & (truth["affected_now"] == 0)).any():
        bad_n = int(((truth["burning_now"] == 1) & (truth["affected_now"] == 0)).sum())
        raise BlackoutStateError(
            f"Target invariant violated: {bad_n} row(s) have burning_now=1 and affected_now=0"
        )
    if "new_affected_3" in truth.columns and "new_affected_6" in truth.columns:
        if ((truth["new_affected_3"] == 1) & (truth["new_affected_6"] == 0)).any():
            raise BlackoutStateError("Target invariant violated: new_affected_3 is not a subset of new_affected_6")
    if "new_affected_6" in truth.columns:
        if ((truth["new_affected_6"] == 1) & (truth["affected_now"] == 1)).any():
            raise BlackoutStateError(
                "Target invariant violated: new_affected_6 overlaps already affected_now cells"
            )
    if "new_affected_3" in truth.columns:
        if ((truth["new_affected_3"] == 1) & (truth["affected_now"] == 1)).any():
            raise BlackoutStateError(
                "Target invariant violated: new_affected_3 overlaps already affected_now cells"
            )
    nb_mask = truth["burnable"] == 0
    for col in check_cols:
        if col == "burnable":
            continue
        if int(truth.loc[nb_mask, col].sum()) != 0:
            raise BlackoutStateError(
                f"Target invariant violated: non-burnable cells have positive {col} labels"
            )

    # Exact one-to-one key alignment with features_df row order.
    keys = list(KEY_COLUMNS)
    left_keys = pd.DataFrame({
        "scenario_id": features_df["scenario_id"].astype(str).str.strip().to_numpy(),
        "cutoff_step": _require_integer_cutoff_series(features_df["cutoff_step"], "features_df.cutoff_step").to_numpy(),
        "cell_id": features_df["cell_id"].astype(str).str.strip().to_numpy(),
        "_terrain_burnable": _require_binary_int_array(features_df["burnable"], "features_df.burnable"),
        "_orig_order": np.arange(len(features_df), dtype=np.int64),
    })
    right_truth = pd.DataFrame({
        "scenario_id": truth["scenario_id"].astype(str).str.strip().to_numpy(),
        "cutoff_step": _require_integer_cutoff_series(truth["cutoff_step"], "truth.cutoff_step").to_numpy(),
        "cell_id": truth["cell_id"].astype(str).str.strip().to_numpy(),
        "burning_now": truth["burning_now"].to_numpy(dtype=np.int64),
        "affected_now": truth["affected_now"].to_numpy(dtype=np.int64),
        "burnable": truth["burnable"].to_numpy(dtype=np.int64),
    })
    if left_keys.duplicated(keys).any():
        raise BlackoutStateError("features_df contains duplicate (scenario_id, cutoff_step, cell_id) keys")
    if right_truth.duplicated(keys).any():
        raise BlackoutStateError("truth contains duplicate (scenario_id, cutoff_step, cell_id) keys")

    merged = left_keys.merge(
        right_truth,
        on=keys,
        how="outer",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        counts = {str(k): int(v) for k, v in merged["_merge"].value_counts().items()}
        raise BlackoutStateError(
            f"Feature table and truth keys do not match one-to-one; merge counts={counts}"
        )
    merged = merged.drop(columns=["_merge"]).sort_values("_orig_order", kind="mergesort").reset_index(drop=True)

    terrain_b = merged["_terrain_burnable"].astype(np.int64)
    truth_b = merged["burnable"].astype(np.int64)
    mismatch = terrain_b != truth_b
    if mismatch.any():
        examples = merged.loc[mismatch, keys + ["_terrain_burnable", "burnable"]].head(5).to_dict("records")
        raise BlackoutStateError(
            f"Terrain-derived burnable mask disagrees with evaluation truth on {int(mismatch.sum())} row(s); "
            f"examples={examples}"
        )

    burn = merged["burning_now"].to_numpy(dtype=np.int64)
    aff = merged["affected_now"].to_numpy(dtype=np.int64)
    state_code = np.where(
        burn == 1,
        STATE_BURNING,
        np.where(aff == 1, STATE_AFFECTED_NOT_BURNING, STATE_UNAFFECTED),
    ).astype(np.int64)
    state_label = np.array([STATE_NAMES[c] for c in state_code], dtype=object)

    aligned = pd.DataFrame({
        "scenario_id": merged["scenario_id"].to_numpy(),
        "cutoff_step": merged["cutoff_step"].to_numpy(dtype=np.int64),
        "cell_id": merged["cell_id"].to_numpy(),
        "burning_now": burn,
        "affected_now": aff,
        "burnable": truth_b.to_numpy(dtype=np.int64),
        "state_code": state_code,
        "state_label": state_label,
    })
    counts = {name: int((state_code == idx).sum()) for idx, name in enumerate(STATE_NAMES)}
    summary = {
        "rows": int(len(aligned)),
        "burnable_rows": int((aligned["burnable"] == 1).sum()),
        "non_burnable_rows": int((aligned["burnable"] == 0).sum()),
        "state_counts": counts,
        "state_prevalence": {name: float(c / max(1, len(aligned))) for name, c in counts.items()},
        "terrain_burnable_matches_truth": True,
        "truth_file_sha256": truth_bundle.truth_file_sha256,
    }
    return aligned, summary


# ---------------------------------------------------------------------------
# Fold-fitted preprocessor (median imputation + missing indicators + z-scale)
# ---------------------------------------------------------------------------


@dataclass
class FoldPreprocessor:
    """Preprocessor fitted strictly on training-fold observations only."""

    input_columns: tuple[str, ...]
    add_missing_indicators: bool = True
    clip_z: float = 10.0
    fill_values_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    indicator_indices_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    mean_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    std_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    is_fitted_: bool = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        if Xf.ndim != 2 or Xf.shape[1] != len(self.input_columns):
            raise BlackoutStateError(
                f"Expected 2D array with {len(self.input_columns)} columns; got shape {Xf.shape}"
            )
        if Xf.shape[0] == 0:
            raise BlackoutStateError("Cannot fit FoldPreprocessor on empty training fold")

        finite = np.isfinite(Xf)
        d = Xf.shape[1]
        fills = np.zeros(d, dtype=np.float64)
        for j in range(d):
            col_f = Xf[finite[:, j], j]
            fills[j] = float(np.median(col_f)) if len(col_f) > 0 else 0.0

        self.fill_values_ = fills
        if self.add_missing_indicators:
            self.indicator_indices_ = np.nonzero((~finite).any(axis=0))[0].astype(np.int64)
        else:
            self.indicator_indices_ = np.array([], dtype=np.int64)

        X_aug = self._impute_and_augment(Xf, finite)
        self.mean_ = X_aug.mean(axis=0)
        raw_std = X_aug.std(axis=0)
        self.std_ = np.where(raw_std < 1e-8, 1.0, raw_std)
        self.is_fitted_ = True
        return np.clip((X_aug - self.mean_) / self.std_, -self.clip_z, self.clip_z)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise BlackoutStateError("FoldPreprocessor is not fitted")
        Xf = np.asarray(X, dtype=np.float64)
        if Xf.ndim != 2 or Xf.shape[1] != len(self.input_columns):
            raise BlackoutStateError(
                f"Expected 2D array with {len(self.input_columns)} columns; got shape {Xf.shape}"
            )
        finite = np.isfinite(Xf)
        X_aug = self._impute_and_augment(Xf, finite)
        return np.clip((X_aug - self.mean_) / self.std_, -self.clip_z, self.clip_z)

    def _impute_and_augment(self, Xf: np.ndarray, finite: np.ndarray) -> np.ndarray:
        X_imp = np.where(finite, Xf, self.fill_values_[None, :])
        if self.indicator_indices_.size == 0:
            return X_imp
        ind = (~finite[:, self.indicator_indices_]).astype(np.float64)
        return np.hstack([X_imp, ind])


# ---------------------------------------------------------------------------
# Estimators: training-fold class-prior baseline & L2 multinomial logistic reg
# ---------------------------------------------------------------------------


@dataclass
class PriorBaselineEstimator:
    """Training-fold empirical class-prior baseline (equivalent to DummyClassifier)."""

    feature_columns: tuple[str, ...] = ()
    feature_schema_version: str = BLACKOUT_FEATURE_SCHEMA_VERSION
    model_version: str = BLACKOUT_PRIOR_MODEL_VERSION
    priors_: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    is_fitted_: bool = False

    def fit(self, y: np.ndarray) -> "PriorBaselineEstimator":
        yi = np.asarray(y, dtype=np.int64).reshape(-1)
        if len(yi) == 0:
            raise BlackoutStateError("Cannot fit PriorBaselineEstimator on empty labels")
        if not np.isin(yi, [0, 1, 2]).all():
            raise BlackoutStateError("State labels must be in {0, 1, 2}")
        counts = np.bincount(yi, minlength=N_STATES).astype(np.float64)
        self.priors_ = counts / float(counts.sum())
        self.is_fitted_ = True
        return self

    def predict_state_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise BlackoutStateError("PriorBaselineEstimator is not fitted")
        n = len(features_df)
        return np.tile(self.priors_[None, :], (n, 1))


@dataclass(frozen=True)
class MultinomialLogRegConfig:
    """Transparent hyperparameters for native NumPy/SciPy multinomial logistic regression."""

    l2_reg: float = 1.0
    max_iter: int = 1000
    add_missing_indicators: bool = True
    clip_z: float = 10.0
    model_version: str = BLACKOUT_STATE_MODEL_VERSION

    def __post_init__(self) -> None:
        if not math.isfinite(self.l2_reg) or self.l2_reg < 0.0:
            raise BlackoutStateError(f"l2_reg must be finite and >= 0; got {self.l2_reg}")
        if self.max_iter < 10:
            raise BlackoutStateError(f"max_iter must be >= 10; got {self.max_iter}")
        if not math.isfinite(self.clip_z) or self.clip_z <= 0.0:
            raise BlackoutStateError(f"clip_z must be finite and > 0; got {self.clip_z}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "l2_reg": self.l2_reg,
            "max_iter": self.max_iter,
            "add_missing_indicators": self.add_missing_indicators,
            "clip_z": self.clip_z,
            "model_version": self.model_version,
        }


class MultinomialLogRegEstimator:
    """Native NumPy/SciPy L2-regularized 3-class softmax logistic regression.

    Fits median imputation, missingness indicators, and z-standardization
    strictly on training-fold rows inside `fit()`. Optimizes mean cross-entropy
    plus `0.5 * (l2_reg / n) * ||W||_F^2` via `scipy.optimize.minimize('L-BFGS-B')`.
    Intercepts are unregularized.
    """

    def __init__(
        self,
        feature_columns: Sequence[str],
        *,
        feature_schema_version: str = BLACKOUT_FEATURE_SCHEMA_VERSION,
        config: MultinomialLogRegConfig | None = None,
    ) -> None:
        self.feature_columns = tuple(str(c) for c in feature_columns)
        self.feature_schema_version = str(feature_schema_version)
        self.config = config or MultinomialLogRegConfig()
        self.model_version = self.config.model_version
        self.preprocessor_ = FoldPreprocessor(
            input_columns=self.feature_columns,
            add_missing_indicators=self.config.add_missing_indicators,
            clip_z=self.config.clip_z,
        )
        self.observed_classes_: np.ndarray = np.array([], dtype=np.int64)
        self.weights_: np.ndarray = np.array([], dtype=np.float64)
        self.intercept_: np.ndarray = np.array([], dtype=np.float64)
        self.converged_: bool = False
        self.n_iter_: int = 0
        self.is_fitted_: bool = False

    @staticmethod
    def _softmax_nll_and_grad(
        theta: np.ndarray,
        Z: np.ndarray,
        Y: np.ndarray,
        reg_coeff: float,
    ) -> tuple[float, np.ndarray]:
        n, d = Z.shape
        k = Y.shape[1]
        W = theta[: d * k].reshape(d, k)
        b = theta[d * k :]
        logits = Z @ W + b[None, :]
        lse = special.logsumexp(logits, axis=1, keepdims=True)
        log_p = logits - lse
        nll = -float(np.sum(Y * log_p)) / float(n)
        reg = 0.5 * reg_coeff * float(np.sum(W * W))
        probs = np.exp(log_p)
        diff = (probs - Y) / float(n)
        grad_W = Z.T @ diff + reg_coeff * W
        grad_b = diff.sum(axis=0)
        return nll + reg, np.concatenate([grad_W.ravel(), grad_b])

    def fit(self, features_df: pd.DataFrame, y: np.ndarray) -> "MultinomialLogRegEstimator":
        _assert_clean_feature_columns(self.feature_columns, list(features_df.columns))
        yi = np.asarray(y, dtype=np.int64).reshape(-1)
        if len(yi) != len(features_df) or len(yi) == 0:
            raise BlackoutStateError("Training features and labels must be non-empty and aligned")
        if not np.isin(yi, [0, 1, 2]).all():
            raise BlackoutStateError("State labels must be strictly in {0, 1, 2}")

        X_raw = features_df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        Z = self.preprocessor_.fit_transform(X_raw)
        n, d = Z.shape

        obs = np.unique(yi)
        self.observed_classes_ = obs.astype(np.int64)
        k = len(obs)
        if k == 1:
            self.weights_ = np.zeros((d, 1), dtype=np.float64)
            self.intercept_ = np.zeros(1, dtype=np.float64)
            self.converged_ = True
            self.n_iter_ = 0
            self.is_fitted_ = True
            return self

        cls_map = {int(c): i for i, c in enumerate(obs)}
        y_local = np.array([cls_map[int(v)] for v in yi], dtype=np.int64)
        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y_local] = 1.0
        reg_coeff = self.config.l2_reg / float(n)

        def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            return self._softmax_nll_and_grad(theta, Z, Y, reg_coeff)

        theta0 = np.zeros(d * k + k, dtype=np.float64)
        # Initialize intercepts to empirical log-priors for faster deterministic convergence.
        priors = np.maximum(Y.mean(axis=0), 1e-6)
        theta0[d * k :] = np.log(priors) - float(np.mean(np.log(priors)))

        res = optimize.minimize(
            _obj,
            x0=theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.config.max_iter, "ftol": 1e-10},
        )
        self.weights_ = res.x[: d * k].reshape(d, k).astype(np.float64)
        self.intercept_ = res.x[d * k :].astype(np.float64)
        self.converged_ = bool(res.success)
        self.n_iter_ = int(getattr(res, "nit", 0))
        self.is_fitted_ = True
        return self

    def predict_state_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise BlackoutStateError("MultinomialLogRegEstimator is not fitted")
        _assert_clean_feature_columns(self.feature_columns, list(features_df.columns))
        X_raw = features_df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        Z = self.preprocessor_.transform(X_raw)
        out = np.zeros((len(features_df), N_STATES), dtype=np.float64)
        if len(self.observed_classes_) == 1:
            out[:, int(self.observed_classes_[0])] = 1.0
            return out
        logits = Z @ self.weights_ + self.intercept_[None, :]
        p_local = special.softmax(logits, axis=1)
        for i, c in enumerate(self.observed_classes_):
            out[:, int(c)] = p_local[:, i]
        # Exact renormalization against floating-point rounding drift.
        row_sums = out.sum(axis=1, keepdims=True)
        out = out / np.maximum(row_sums, _PROB_EPS)
        return out


# ---------------------------------------------------------------------------
# Belief output builder & hard post-condition validator
# ---------------------------------------------------------------------------


def compute_predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon predictive entropy (in nats) across the 3 state classes.

    Note: this is *predictive entropy* under the fitted model's categorical
    output distribution — NOT epistemic uncertainty or a calibrated CI.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != N_STATES:
        raise BlackoutStateError(f"Expected probability matrix (n, {N_STATES}); got shape {p.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, -p * np.log(np.maximum(p, _PROB_EPS)), 0.0)
    ent = terms.sum(axis=1)
    return np.maximum(0.0, ent)


def validate_belief_frame(
    belief_df: pd.DataFrame,
    *,
    enforce_burnable_mask: bool = True,
) -> None:
    """Validate all probability bounds, simplex sum, hierarchy, and mask invariants."""
    missing = sorted(set(BELIEF_REQUIRED_COLUMNS) - set(belief_df.columns))
    if missing:
        raise BlackoutStateError(f"Belief frame missing required columns: {missing}")
    if belief_df.empty:
        raise BlackoutStateError("Belief frame is empty")
    if belief_df.duplicated(list(KEY_COLUMNS)).any():
        raise BlackoutStateError("Belief frame contains duplicate (scenario_id, cutoff_step, cell_id) keys")

    p_unaff = belief_df["p_unaffected"].to_numpy(dtype=np.float64)
    p_anb = belief_df["p_affected_not_burning"].to_numpy(dtype=np.float64)
    p_burn = belief_df["p_burning_now"].to_numpy(dtype=np.float64)
    p_aff = belief_df["p_affected_now"].to_numpy(dtype=np.float64)
    ent = belief_df["predictive_entropy"].to_numpy(dtype=np.float64)

    for name, arr in (
        ("p_unaffected", p_unaff),
        ("p_affected_not_burning", p_anb),
        ("p_burning_now", p_burn),
        ("p_affected_now", p_aff),
        ("predictive_entropy", ent),
    ):
        if not np.isfinite(arr).all():
            raise BlackoutStateError(f"Belief column {name!r} contains non-finite values")

    for name, arr in (
        ("p_unaffected", p_unaff),
        ("p_affected_not_burning", p_anb),
        ("p_burning_now", p_burn),
        ("p_affected_now", p_aff),
    ):
        if ((arr < 0.0) | (arr > 1.0)).any():
            raise BlackoutStateError(f"Belief column {name!r} contains values outside [0, 1]")

    simplex_err = np.abs((p_unaff + p_anb + p_burn) - 1.0)
    if (simplex_err > _PROB_SUM_TOL).any():
        raise BlackoutStateError(
            f"State probabilities do not sum to 1 (max error={float(simplex_err.max()):.3e})"
        )
    aff_err = np.abs(p_aff - (p_anb + p_burn))
    if (aff_err > _PROB_SUM_TOL).any():
        raise BlackoutStateError(
            f"p_affected_now does not equal p_affected_not_burning + p_burning_now "
            f"(max error={float(aff_err.max()):.3e})"
        )
    if (p_burn > p_aff + _COHERENCE_TOL).any():
        raise BlackoutStateError("Hierarchy constraint violated: p_burning_now > p_affected_now")

    if ((ent < -1e-12) | (ent > _ENTROPY_MAX + _PROB_SUM_TOL)).any():
        raise BlackoutStateError("predictive_entropy outside valid [0, log(3)] range")

    burnable_arr = _require_binary_int_array(belief_df["burnable"], "belief_df.burnable")
    if enforce_burnable_mask:
        nb = burnable_arr == 0
        if nb.any():
            if (p_burn[nb] > _COHERENCE_TOL).any() or (p_aff[nb] > _COHERENCE_TOL).any():
                raise BlackoutStateError(
                    "Non-burnable cells must have p_burning_now == 0 and p_affected_now == 0"
                )


def _assemble_belief_frame(
    features_df: pd.DataFrame,
    state_probs: np.ndarray,
    *,
    model_version: str,
    feature_schema_version: str,
    replay_provenance_id: str,
    enforce_burnable_mask: bool = True,
) -> pd.DataFrame:
    probs = np.asarray(state_probs, dtype=np.float64).copy()
    if probs.shape != (len(features_df), N_STATES):
        raise BlackoutStateError(
            f"Expected state_probs shape {(len(features_df), N_STATES)}; got {probs.shape}"
        )
    if not np.isfinite(probs).all():
        raise BlackoutStateError("Model returned non-finite state probabilities")
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), _PROB_EPS)

    burnable = _require_binary_int_array(features_df["burnable"], "features_df.burnable")
    if enforce_burnable_mask:
        nb = burnable == 0
        probs[nb, STATE_UNAFFECTED] = 1.0
        probs[nb, STATE_AFFECTED_NOT_BURNING] = 0.0
        probs[nb, STATE_BURNING] = 0.0

    p_unaff = probs[:, STATE_UNAFFECTED]
    p_anb = probs[:, STATE_AFFECTED_NOT_BURNING]
    p_burn = probs[:, STATE_BURNING]
    p_aff = np.clip(p_anb + p_burn, 0.0, 1.0)
    entropy = compute_predictive_entropy(probs)

    belief_df = pd.DataFrame({
        "scenario_id": features_df["scenario_id"].astype(str).to_numpy(),
        "cutoff_step": features_df["cutoff_step"].to_numpy(dtype=np.int64),
        "cell_id": features_df["cell_id"].astype(str).to_numpy(),
        "p_unaffected": p_unaff,
        "p_affected_not_burning": p_anb,
        "p_burning_now": p_burn,
        "p_affected_now": p_aff,
        "predictive_entropy": entropy,
        "burnable": burnable,
        "thermal_source_count": features_df["thermal_source_count"].to_numpy(dtype=np.int64),
        "thermal_observation_age_steps": features_df["thermal_observation_age_steps"].to_numpy(dtype=np.float64),
        "thermal_conflict_score": features_df["thermal_conflict_score"].to_numpy(dtype=np.float64),
        "weather_station_count": features_df["weather_station_count"].to_numpy(dtype=np.int64),
        "weather_observation_age_steps": features_df["weather_observation_age_steps"].to_numpy(dtype=np.float64),
        "model_version": model_version,
        "feature_schema_version": feature_schema_version,
        "replay_provenance_id": replay_provenance_id,
    })
    validate_belief_frame(belief_df, enforce_burnable_mask=enforce_burnable_mask)
    return belief_df


def predict_current_state_beliefs(
    model: CurrentStateEstimator,
    feature_table: BlackoutFeatureTable,
    *,
    enforce_burnable_mask: bool = True,
) -> pd.DataFrame:
    """Blind-safe inference from a fitted model and observation-only feature table.

    Never accepts `BlackoutTruthBundle`. Enforces terrain-derived burnability
    mask and probability hierarchy invariants.
    """
    if not isinstance(feature_table, BlackoutFeatureTable):
        raise TypeError(
            "predict_current_state_beliefs accepts BlackoutFeatureTable only; "
            f"got {type(feature_table).__name__}"
        )
    df = feature_table.features
    leaked = sorted(FORBIDDEN_TARGET_COLUMNS & set(df.columns))
    if leaked:
        raise BlackoutStateError(f"Forbidden truth columns detected during inference: {leaked}")
    probs = model.predict_state_proba(df)
    prov_id = str(feature_table.provenance.get("replay_provenance_id", feature_table.table_sha256))
    return _assemble_belief_frame(
        df,
        probs,
        model_version=model.model_version,
        feature_schema_version=feature_table.schema_version,
        replay_provenance_id=prov_id,
        enforce_burnable_mask=enforce_burnable_mask,
    )


# ---------------------------------------------------------------------------
# Spatial block assignment and leakage-safe grouped K-fold splitting
# ---------------------------------------------------------------------------


def assign_spatial_blocks(
    features_df: pd.DataFrame,
    *,
    block_size_cells: int = 8,
) -> np.ndarray:
    """Derive deterministic spatial tile block IDs from validated grid indices."""
    if isinstance(block_size_cells, bool) or block_size_cells < 1:
        raise BlackoutStateError(f"block_size_cells must be integer >= 1; got {block_size_cells!r}")
    for col in ("grid_col", "grid_row_south_to_north"):
        if col not in features_df.columns:
            raise BlackoutStateError(f"features_df missing required grid index column: {col}")
    gcol = pd.to_numeric(features_df["grid_col"], errors="raise").to_numpy(dtype=np.int64)
    grow = pd.to_numeric(features_df["grid_row_south_to_north"], errors="raise").to_numpy(dtype=np.int64)
    bx = gcol // block_size_cells
    by = grow // block_size_cells
    return np.array([f"B{int(y):02d}_{int(x):02d}" for x, y in zip(bx, by)], dtype=object)


def build_group_kfold_splits(
    groups: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 20261222,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic size-balanced GroupKFold splits with zero group overlap."""
    g_arr = np.asarray(list(groups), dtype=object)
    if len(g_arr) == 0:
        raise BlackoutStateError("groups must be non-empty")
    uniq, counts = np.unique(g_arr, return_counts=True)
    if n_splits < 2 or n_splits > len(uniq):
        raise BlackoutStateError(
            f"n_splits must be in [2, n_unique_groups={len(uniq)}]; got {n_splits}"
        )

    rng = np.random.default_rng(seed)
    # Shuffle ties reproducibly, then place largest groups into lightest fold.
    perm = rng.permutation(len(uniq))
    shuffled_uniq = uniq[perm]
    shuffled_counts = counts[perm]
    order = np.argsort(-shuffled_counts, kind="mergesort")

    fold_loads = np.zeros(n_splits, dtype=np.int64)
    group_to_fold: dict[str, int] = {}
    for idx in order:
        f = int(np.argmin(fold_loads))
        group_to_fold[str(shuffled_uniq[idx])] = f
        fold_loads[f] += int(shuffled_counts[idx])

    row_folds = np.array([group_to_fold[str(g)] for g in g_arr], dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val_idx = np.nonzero(row_folds == f)[0]
        trn_idx = np.nonzero(row_folds != f)[0]
        if len(set(g_arr[trn_idx]) & set(g_arr[val_idx])) != 0:
            raise BlackoutStateError("Internal error: group leaked across train/validation fold")
        splits.append((trn_idx, val_idx))
    return splits


# ---------------------------------------------------------------------------
# Comprehensive evaluation metrics (multiclass + binary + calibration + strata)
# ---------------------------------------------------------------------------


def _binary_metrics(y: np.ndarray, p: np.ndarray, *, n_bins: int = 10) -> dict[str, Any]:
    yi = np.asarray(y, dtype=np.int64).reshape(-1)
    pi = np.asarray(p, dtype=np.float64).reshape(-1)
    n = int(len(yi))
    pos = int((yi == 1).sum())
    neg = n - pos
    prev = float(pos / max(1, n))
    p_clip = np.clip(pi, _PROB_EPS, 1.0 - _PROB_EPS)
    single_class = bool(pos == 0 or neg == 0)
    brier = float(np.mean((pi - yi) ** 2))
    logloss = float(-np.mean(yi * np.log(p_clip) + (1 - yi) * np.log(1.0 - p_clip)))
    # Report ranking metrics honestly as undefined (None) on single-class slices (both all-0 and all-1).
    pr_auc = None if single_class else compute_pr_auc(yi, pi)
    roc_auc = None if single_class else compute_roc_auc(yi, pi)
    cal = compute_calibration_curve(yi, pi, n_bins=n_bins)
    return {
        "n": n,
        "positives": pos,
        "negatives": neg,
        "prevalence": prev,
        "brier_score": brier,
        "log_loss": logloss,
        "pr_auc_average_precision": pr_auc,
        "roc_auc": roc_auc,
        "ece": float(cal["expected_calibration_error"]),
        "ece_10_bins": float(cal["expected_calibration_error"]) if n_bins == 10 else None,
        "reliability_bins": cal,
        "single_class_undefined": single_class,
    }


def evaluate_current_state_metrics(
    belief_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute multiclass and binary current-state scoring metrics honestly.

    Single-class slices report `pr_auc_average_precision=None` / `roc_auc=None`
    rather than misleading zeros.
    """
    keys = list(KEY_COLUMNS)
    merged = belief_df.merge(
        targets_df[keys + ["state_code", "burning_now", "affected_now", "burnable"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("", "_truth"),
    )
    if len(merged) != len(belief_df) or len(merged) != len(targets_df):
        raise BlackoutStateError("Belief and target frames do not share identical keys")

    n = int(len(merged))
    y_state = merged["state_code"].to_numpy(dtype=np.int64)
    y_burn = merged["burning_now"].to_numpy(dtype=np.int64)
    y_aff = merged["affected_now"].to_numpy(dtype=np.int64)

    P = np.column_stack([
        merged["p_unaffected"].to_numpy(dtype=np.float64),
        merged["p_affected_not_burning"].to_numpy(dtype=np.float64),
        merged["p_burning_now"].to_numpy(dtype=np.float64),
    ])
    Y_oh = np.zeros((n, N_STATES), dtype=np.float64)
    Y_oh[np.arange(n), y_state] = 1.0
    P_clip = np.clip(P, _PROB_EPS, 1.0)
    P_clip = P_clip / P_clip.sum(axis=1, keepdims=True)
    mc_log_loss = float(-np.mean(np.sum(Y_oh * np.log(P_clip), axis=1)))
    mc_brier = float(np.mean(np.sum((P - Y_oh) ** 2, axis=1)))

    counts = {name: int((y_state == idx).sum()) for idx, name in enumerate(STATE_NAMES)}
    return {
        "n": n,
        "state_support": counts,
        "state_prevalence": {name: float(c / max(1, n)) for name, c in counts.items()},
        "multiclass_log_loss": mc_log_loss,
        "multiclass_brier_score": mc_brier,
        "mean_predictive_entropy": float(merged["predictive_entropy"].mean()),
        "burning_now": _binary_metrics(y_burn, merged["p_burning_now"].to_numpy(dtype=np.float64), n_bins=n_bins),
        "affected_now": _binary_metrics(y_aff, merged["p_affected_now"].to_numpy(dtype=np.float64), n_bins=n_bins),
    }


def _coverage_strata_metrics(
    belief_df: pd.DataFrame,
    targets_df: pd.DataFrame,
) -> dict[str, Any]:
    sc = belief_df["thermal_source_count"].to_numpy(dtype=np.int64)
    strata = {
        "thermal_sources_0": sc == 0,
        "thermal_sources_1": sc == 1,
        "thermal_sources_2plus": sc >= 2,
    }
    out: dict[str, Any] = {}
    for label, mask in strata.items():
        if int(mask.sum()) == 0:
            out[label] = {"n": 0, "empty": True}
            continue
        out[label] = evaluate_current_state_metrics(
            belief_df.loc[mask].reset_index(drop=True),
            targets_df.loc[mask].reset_index(drop=True),
        )
    return out


def _package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


# ---------------------------------------------------------------------------
# End-to-end CAL01 spatially-grouped CV & chronological stress test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlackoutStateCVConfig:
    """Configuration for spatially-grouped CAL01 current-state validation."""

    n_splits: int = 5
    spatial_block_size_cells: int = 8
    seed: int = 20261222
    logreg_config: MultinomialLogRegConfig = field(default_factory=MultinomialLogRegConfig)
    enforce_burnable_mask: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_splits": self.n_splits,
            "spatial_block_size_cells": self.spatial_block_size_cells,
            "seed": self.seed,
            "logreg_config": self.logreg_config.to_dict(),
            "enforce_burnable_mask": self.enforce_burnable_mask,
        }


def run_cal01_current_state_cv(
    feature_table: BlackoutFeatureTable,
    truth_bundle: BlackoutTruthBundle,
    *,
    feature_columns: Sequence[str] | None = None,
    config: BlackoutStateCVConfig | None = None,
) -> dict[str, Any]:
    """Run spatially-grouped CV comparing prior baseline vs multinomial log-reg.

    All preprocessing (imputation, missingness indicators, scaling) and model
    fitting occur strictly inside each training fold on burnable cells only.
    Non-burnable cells receive `[1, 0, 0]` only after validating the terrain
    burnable mask matches evaluation truth exactly.
    """
    cfg = config or BlackoutStateCVConfig()
    df = feature_table.features
    targets_df, target_summary = encode_current_state_targets(truth_bundle, df)

    selected_cols = (
        select_default_state_feature_columns(feature_table)
        if feature_columns is None
        else _assert_clean_feature_columns(feature_columns, list(df.columns))
    )
    blocks = assign_spatial_blocks(df, block_size_cells=cfg.spatial_block_size_cells)
    splits = build_group_kfold_splits(blocks, n_splits=cfg.n_splits, seed=cfg.seed)

    y_all = targets_df["state_code"].to_numpy(dtype=np.int64)
    burnable_all = df["burnable"].to_numpy(dtype=np.int64) == 1
    prov_id = str(feature_table.provenance.get("replay_provenance_id", feature_table.table_sha256))

    oof_logreg_p = np.full((len(df), N_STATES), np.nan, dtype=np.float64)
    oof_prior_p = np.full((len(df), N_STATES), np.nan, dtype=np.float64)
    fold_assignments: dict[str, int] = {}
    fold_reports: list[dict[str, Any]] = []

    for fold_idx, (trn_idx, val_idx) in enumerate(splits):
        val_blocks = sorted(set(blocks[val_idx].tolist()))
        for b in val_blocks:
            fold_assignments[str(b)] = fold_idx

        # Fit strictly on burnable cells in the training fold.
        trn_fit_idx = trn_idx[burnable_all[trn_idx]]
        if len(trn_fit_idx) == 0:
            raise BlackoutStateError(f"Training fold {fold_idx} has zero burnable cells")
        df_trn = df.iloc[trn_fit_idx]
        y_trn = y_all[trn_fit_idx]
        df_val = df.iloc[val_idx]

        prior_model = PriorBaselineEstimator(
            feature_columns=selected_cols,
            feature_schema_version=feature_table.schema_version,
        ).fit(y_trn)
        logreg_model = MultinomialLogRegEstimator(
            feature_columns=selected_cols,
            feature_schema_version=feature_table.schema_version,
            config=cfg.logreg_config,
        ).fit(df_trn, y_trn)

        p_prior = prior_model.predict_state_proba(df_val)
        p_logreg = logreg_model.predict_state_proba(df_val)
        oof_prior_p[val_idx] = p_prior
        oof_logreg_p[val_idx] = p_logreg

        b_prior_f = _assemble_belief_frame(
            df_val, p_prior,
            model_version=prior_model.model_version,
            feature_schema_version=feature_table.schema_version,
            replay_provenance_id=prov_id,
            enforce_burnable_mask=cfg.enforce_burnable_mask,
        )
        b_logreg_f = _assemble_belief_frame(
            df_val, p_logreg,
            model_version=logreg_model.model_version,
            feature_schema_version=feature_table.schema_version,
            replay_provenance_id=prov_id,
            enforce_burnable_mask=cfg.enforce_burnable_mask,
        )
        t_val = targets_df.iloc[val_idx].reset_index(drop=True)
        fold_reports.append({
            "fold": fold_idx,
            "n_train_rows": int(len(trn_idx)),
            "n_train_burnable": int(len(trn_fit_idx)),
            "n_val_rows": int(len(val_idx)),
            "n_val_blocks": len(val_blocks),
            "val_blocks": val_blocks,
            "logreg_converged": logreg_model.converged_,
            "logreg_n_iter": logreg_model.n_iter_,
            "prior_baseline": evaluate_current_state_metrics(b_prior_f, t_val),
            "multinomial_logreg": evaluate_current_state_metrics(b_logreg_f, t_val),
        })

    oof_prior_df = _assemble_belief_frame(
        df, oof_prior_p,
        model_version=BLACKOUT_PRIOR_MODEL_VERSION,
        feature_schema_version=feature_table.schema_version,
        replay_provenance_id=prov_id,
        enforce_burnable_mask=cfg.enforce_burnable_mask,
    )
    oof_logreg_df = _assemble_belief_frame(
        df, oof_logreg_p,
        model_version=cfg.logreg_config.model_version,
        feature_schema_version=feature_table.schema_version,
        replay_provenance_id=prov_id,
        enforce_burnable_mask=cfg.enforce_burnable_mask,
    )

    per_checkpoint: list[dict[str, Any]] = []
    for cutoff in sorted(df["cutoff_step"].unique().tolist()):
        mask = (df["cutoff_step"] == cutoff).to_numpy()
        t_sub = targets_df.loc[mask].reset_index(drop=True)
        per_checkpoint.append({
            "cutoff_step": int(cutoff),
            "prior_baseline": evaluate_current_state_metrics(
                oof_prior_df.loc[mask].reset_index(drop=True), t_sub
            ),
            "multinomial_logreg": evaluate_current_state_metrics(
                oof_logreg_df.loc[mask].reset_index(drop=True), t_sub
            ),
            "coverage_strata_logreg": _coverage_strata_metrics(
                oof_logreg_df.loc[mask].reset_index(drop=True), t_sub
            ),
        })

    burn_t = targets_df.loc[burnable_all].reset_index(drop=True)
    snap_hashes: list[dict[str, Any]] = []
    if "snapshots" in feature_table.provenance:
        for s in feature_table.provenance["snapshots"]:
            snap_hashes.append({
                "scenario_id": s.get("scenario_id"),
                "cutoff_step": s.get("cutoff_step"),
                "thermal_asof_sha256": s.get("thermal_asof_sha256"),
                "weather_asof_sha256": s.get("weather_asof_sha256"),
                "terrain_sha256": s.get("terrain_sha256"),
                "table_sha256": s.get("table_sha256"),
                "replay_provenance_id": s.get("replay_provenance_id"),
            })
    elif "thermal_asof_sha256" in feature_table.provenance:
        snap_hashes.append({
            "scenario_id": feature_table.provenance.get("scenario_id"),
            "cutoff_step": feature_table.provenance.get("cutoff_step"),
            "thermal_asof_sha256": feature_table.provenance.get("thermal_asof_sha256"),
            "weather_asof_sha256": feature_table.provenance.get("weather_asof_sha256"),
            "terrain_sha256": feature_table.provenance.get("terrain_sha256"),
            "table_sha256": feature_table.provenance.get("table_sha256"),
            "replay_provenance_id": feature_table.provenance.get("replay_provenance_id"),
        })
    reproducibility = {
        "feature_schema_version": feature_table.schema_version,
        "feature_table_sha256": feature_table.table_sha256,
        "feature_config": feature_table.provenance.get("config"),
        "snapshot_input_hashes": snap_hashes,
        "replay_provenance_id": prov_id,
        "truth_file_sha256": truth_bundle.truth_file_sha256,
        "oof_logreg_sha256": sha256_frame(oof_logreg_df, KEY_COLUMNS),
        "oof_prior_sha256": sha256_frame(oof_prior_df, KEY_COLUMNS),
        "feature_columns": list(selected_cols),
        "feature_columns_sha256": hashlib.sha256(",".join(selected_cols).encode("utf-8")).hexdigest(),
        "cv_config": cfg.to_dict(),
        "all_folds_converged": bool(all(r["logreg_converged"] for r in fold_reports)),
        "grouping_strategy": (
            f"GroupKFold over {cfg.spatial_block_size_cells}x{cfg.spatial_block_size_cells}-cell "
            "spatial tiles; all 5 checkpoints per cell/block stay in one fold"
        ),
        "fold_assignments": dict(sorted(fold_assignments.items())),
        "package_versions": _package_versions(),
    }

    return {
        "scope_note": SCOPE_LIMITATION_NOTE,
        "target_summary": target_summary,
        "aggregate_all_cells": {
            "prior_baseline": evaluate_current_state_metrics(oof_prior_df, targets_df),
            "multinomial_logreg": evaluate_current_state_metrics(oof_logreg_df, targets_df),
        },
        "aggregate_burnable_only": {
            "prior_baseline": evaluate_current_state_metrics(
                oof_prior_df.loc[burnable_all].reset_index(drop=True), burn_t
            ),
            "multinomial_logreg": evaluate_current_state_metrics(
                oof_logreg_df.loc[burnable_all].reset_index(drop=True), burn_t
            ),
        },
        "coverage_strata_all_cells": {
            "prior_baseline": _coverage_strata_metrics(oof_prior_df, targets_df),
            "multinomial_logreg": _coverage_strata_metrics(oof_logreg_df, targets_df),
        },
        "per_checkpoint": per_checkpoint,
        "per_fold": fold_reports,
        "reproducibility": reproducibility,
        "oof_beliefs_logreg": oof_logreg_df,
        "oof_beliefs_prior": oof_prior_df,
    }


def run_cal01_chronological_stress_test(
    feature_table: BlackoutFeatureTable,
    truth_bundle: BlackoutTruthBundle,
    *,
    train_cutoffs: Sequence[int] = (18, 30, 42),
    test_cutoffs: Sequence[int] = (54, 66),
    feature_columns: Sequence[str] | None = None,
    config: MultinomialLogRegConfig | None = None,
    enforce_burnable_mask: bool = True,
) -> dict[str, Any]:
    """Chronological stress test: train on earlier checkpoints, evaluate on later ones.

    Explicitly separates temporal shift evaluation from spatial CV; still
    within the single CAL01 scenario and NOT external validation.
    """
    train_set = {int(c) for c in train_cutoffs}
    test_set = {int(c) for c in test_cutoffs}
    if not train_set or not test_set or (train_set & test_set):
        raise BlackoutStateError("train_cutoffs and test_cutoffs must be non-empty and disjoint")
    if max(train_set) >= min(test_set):
        raise BlackoutStateError("All train_cutoffs must strictly precede test_cutoffs")

    df = feature_table.features
    targets_df, _ = encode_current_state_targets(truth_bundle, df)
    selected_cols = (
        select_default_state_feature_columns(feature_table)
        if feature_columns is None
        else _assert_clean_feature_columns(feature_columns, list(df.columns))
    )
    cfg = config or MultinomialLogRegConfig()
    burnable = df["burnable"].to_numpy(dtype=np.int64) == 1
    trn_mask = df["cutoff_step"].isin(train_set).to_numpy() & burnable
    tst_mask = df["cutoff_step"].isin(test_set).to_numpy()
    if not trn_mask.any() or not tst_mask.any():
        raise BlackoutStateError("Chronological split produced empty train or test set")

    df_trn = df.loc[trn_mask]
    y_trn = targets_df.loc[trn_mask, "state_code"].to_numpy(dtype=np.int64)
    df_tst = df.loc[tst_mask].reset_index(drop=True)
    t_tst = targets_df.loc[tst_mask].reset_index(drop=True)
    prov_id = str(feature_table.provenance.get("replay_provenance_id", feature_table.table_sha256))

    prior_model = PriorBaselineEstimator(
        feature_columns=selected_cols,
        feature_schema_version=feature_table.schema_version,
    ).fit(y_trn)
    logreg_model = MultinomialLogRegEstimator(
        feature_columns=selected_cols,
        feature_schema_version=feature_table.schema_version,
        config=cfg,
    ).fit(df_trn, y_trn)

    b_prior = _assemble_belief_frame(
        df_tst, prior_model.predict_state_proba(df_tst),
        model_version=prior_model.model_version,
        feature_schema_version=feature_table.schema_version,
        replay_provenance_id=prov_id,
        enforce_burnable_mask=enforce_burnable_mask,
    )
    b_logreg = _assemble_belief_frame(
        df_tst, logreg_model.predict_state_proba(df_tst),
        model_version=logreg_model.model_version,
        feature_schema_version=feature_table.schema_version,
        replay_provenance_id=prov_id,
        enforce_burnable_mask=enforce_burnable_mask,
    )
    return {
        "train_cutoffs": sorted(train_set),
        "test_cutoffs": sorted(test_set),
        "n_train_burnable": int(trn_mask.sum()),
        "n_test_rows": int(tst_mask.sum()),
        "limitation": (
            "Chronological stress test within single CAL01 scenario. Affected/burning "
            "prevalence grows sharply over time, so uncalibrated prior shift is expected. "
            "Not blind-scenario generalization."
        ),
        "prior_baseline": evaluate_current_state_metrics(b_prior, t_tst),
        "multinomial_logreg": evaluate_current_state_metrics(b_logreg, t_tst),
        "logreg_converged": logreg_model.converged_,
        "logreg_n_iter": logreg_model.n_iter_,
    }


__all__ = [
    "BELIEF_REQUIRED_COLUMNS",
    "BLACKOUT_PRIOR_MODEL_VERSION",
    "BLACKOUT_STATE_MODEL_VERSION",
    "FORBIDDEN_MODEL_FEATURE_COLUMNS",
    "N_STATES",
    "SCOPE_LIMITATION_NOTE",
    "STATE_AFFECTED_NOT_BURNING",
    "STATE_BURNING",
    "STATE_NAMES",
    "STATE_UNAFFECTED",
    "BlackoutStateCVConfig",
    "BlackoutStateError",
    "CurrentStateEstimator",
    "FoldPreprocessor",
    "MultinomialLogRegConfig",
    "MultinomialLogRegEstimator",
    "PriorBaselineEstimator",
    "TemperatureScalingCalibrator",
    "assess_current_state_readiness",
    "assign_spatial_blocks",
    "build_group_kfold_splits",
    "compute_predictive_entropy",
    "encode_current_state_targets",
    "evaluate_current_state_metrics",
    "predict_current_state_beliefs",
    "run_cal01_chronological_stress_test",
    "run_cal01_current_state_cv",
    "select_default_state_feature_columns",
    "select_stationary_state_feature_columns",
    "validate_belief_frame",
]

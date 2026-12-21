"""Isolated binary probability calibration (Platt scaling & isotonic PAVA)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, special

from fireline.prediction.contracts import CalibrationMethod

_PROB_EPS = 1e-7


def _fit_pava_isotonic(scores: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit non-decreasing step function via exact Pool Adjacent Violators Algorithm."""
    order = np.argsort(scores, kind="mergesort")
    x_sorted = scores[order]
    y_sorted = targets[order]

    # Collapse identical x values into single weighted blocks before PAVA.
    uniq_x, inverse, counts = np.unique(x_sorted, return_inverse=True, return_counts=True)
    y_sums = np.bincount(inverse, weights=y_sorted, minlength=len(uniq_x))
    blocks: list[list[float]] = [
        [float(uniq_x[i]), float(uniq_x[i]), float(y_sums[i]), float(counts[i])]
        for i in range(len(uniq_x))
    ]

    pooled: list[list[float]] = []
    for blk in blocks:
        pooled.append(blk)
        while len(pooled) >= 2:
            b_prev = pooled[-2]
            b_curr = pooled[-1]
            mean_prev = b_prev[2] / b_prev[3]
            mean_curr = b_curr[2] / b_curr[3]
            if mean_prev > mean_curr:
                b_prev[1] = b_curr[1]
                b_prev[2] += b_curr[2]
                b_prev[3] += b_curr[3]
                pooled.pop()
            else:
                break

    xs: list[float] = []
    ys: list[float] = []
    for x_lo, x_hi, wsum, wcnt in pooled:
        val = float(np.clip(wsum / wcnt, _PROB_EPS, 1.0 - _PROB_EPS))
        xs.append(x_lo)
        ys.append(val)
        if x_hi > x_lo:
            xs.append(x_hi)
            ys.append(val)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


@dataclass
class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator fitted on an isolated calibration split."""

    method: CalibrationMethod = CalibrationMethod.NONE
    platt_a: float = 1.0
    platt_b: float = 0.0
    iso_x: tuple[float, ...] = field(default_factory=tuple)
    iso_y: tuple[float, ...] = field(default_factory=tuple)
    is_fitted: bool = False
    calibration_n_samples: int = 0
    calibration_prevalence: float = 0.0

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        y = np.asarray(y_true, dtype=np.float64).reshape(-1)
        if scores.shape != y.shape:
            raise ValueError(f"scores shape {scores.shape} != y_true shape {y.shape}")
        if not np.isfinite(scores).all():
            raise ValueError("Calibration raw_scores contains non-finite values.")
        if self.method == CalibrationMethod.NONE:
            self.is_fitted = False
            self.calibration_n_samples = int(len(y))
            self.calibration_prevalence = float(y.mean()) if len(y) else 0.0
            return self

        n_pos = float((y == 1).sum())
        n_neg = float((y == 0).sum())
        if len(y) < 10 or n_pos < 2 or n_neg < 2:
            raise ValueError(
                f"Isolated calibration split requires >=10 samples with >=2 positives and "
                f">=2 negatives; got n={len(y)}, n_pos={int(n_pos)}, n_neg={int(n_neg)}."
            )

        self.calibration_n_samples = int(len(y))
        self.calibration_prevalence = float(n_pos / len(y))

        if self.method == CalibrationMethod.PLATT:
            # Platt (1999) regularized target probabilities to prevent infinite weights on separation.
            t_pos = (n_pos + 1.0) / (n_pos + 2.0)
            t_neg = 1.0 / (n_neg + 2.0)
            t = np.where(y == 1, t_pos, t_neg)

            def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
                a, b = float(params[0]), float(params[1])
                z = np.clip(a * scores + b, -40.0, 40.0)
                p = special.expit(z)
                nll = -float(np.sum(t * np.log(np.clip(p, _PROB_EPS, 1.0)) + (1.0 - t) * np.log(np.clip(1.0 - p, _PROB_EPS, 1.0))))
                reg = 1e-6 * (a * a + b * b)
                diff = p - t
                ga = float(np.sum(diff * scores)) + 2e-6 * a
                gb = float(np.sum(diff)) + 2e-6 * b
                return nll + reg, np.array([ga, gb], dtype=np.float64)

            res = optimize.minimize(
                _loss_and_grad,
                x0=np.array([1.0, 0.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
            )
            self.platt_a = float(res.x[0])
            self.platt_b = float(res.x[1])
            self.is_fitted = True
        elif self.method == CalibrationMethod.ISOTONIC:
            xs, ys = _fit_pava_isotonic(scores, y)
            self.iso_x = tuple(float(v) for v in xs)
            self.iso_y = tuple(float(v) for v in ys)
            self.is_fitted = True
        else:
            raise ValueError(f"Unsupported calibration method: {self.method!r}")
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_scores, dtype=np.float64)
        if not self.is_fitted or self.method == CalibrationMethod.NONE:
            raise RuntimeError(
                "ProbabilityCalibrator is not fitted (calibration_method='none'). "
                "Never present uncalibrated raw scores as calibrated probabilities."
            )
        if self.method == CalibrationMethod.PLATT:
            z = np.clip(self.platt_a * scores + self.platt_b, -40.0, 40.0)
            return np.clip(special.expit(z), _PROB_EPS, 1.0 - _PROB_EPS)
        if self.method == CalibrationMethod.ISOTONIC:
            xs = np.asarray(self.iso_x, dtype=np.float64)
            ys = np.asarray(self.iso_y, dtype=np.float64)
            probs = np.interp(scores.reshape(-1), xs, ys).reshape(scores.shape)
            return np.clip(probs, _PROB_EPS, 1.0 - _PROB_EPS)
        raise ValueError(f"Unsupported calibration method: {self.method!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "is_fitted": self.is_fitted,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "iso_x": list(self.iso_x),
            "iso_y": list(self.iso_y),
            "calibration_n_samples": self.calibration_n_samples,
            "calibration_prevalence": self.calibration_prevalence,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProbabilityCalibrator":
        return cls(
            method=CalibrationMethod(str(payload["method"])),
            platt_a=float(payload.get("platt_a", 1.0)),
            platt_b=float(payload.get("platt_b", 0.0)),
            iso_x=tuple(float(v) for v in payload.get("iso_x", [])),
            iso_y=tuple(float(v) for v in payload.get("iso_y", [])),
            is_fitted=bool(payload.get("is_fitted", False)),
            calibration_n_samples=int(payload.get("calibration_n_samples", 0)),
            calibration_prevalence=float(payload.get("calibration_prevalence", 0.0)),
        )

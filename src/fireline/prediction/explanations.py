"""Structured, deterministic explanations for ignition risk & vulnerability predictions."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from fireline.prediction.contracts import (
    FIRE_EXPOSURE_STATE_LABELS,
    RISK_CATEGORY_LABELS,
    TIME_TO_IMPACT_LABELS,
    VULNERABILITY_CATEGORY_LABELS,
    IgnitionRiskResult,
    VulnerabilityResult,
)


def explain_ignition_risk_cell(
    result: IgnitionRiskResult,
    row: int,
    col: int,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Explain the ignition-risk score and top contributing factors for cell (row, col)."""
    if not result.grid.in_bounds(row, col):
        raise IndexError(f"Coordinate ({row}, {col}) out of grid bounds {result.grid.shape}.")

    is_valid = bool(result.valid_mask[row, col])
    is_burnable = bool(result.burnable_mask[row, col])
    cat_code = int(result.risk_category[row, col])
    cat_label = RISK_CATEGORY_LABELS.get(cat_code, str(cat_code))
    raw_score = float(result.ignition_risk_score[row, col])

    contribs: list[dict[str, Any]] = []
    for fname, arr in result.feature_contributions.items():
        val = float(arr[row, col])
        if math.isfinite(val):
            contribs.append(
                {
                    "feature": fname,
                    "contribution": round(val, 4),
                    "weight": round(float(result.active_weights.get(fname, 0.0)), 6),
                    "provenance": result.provenance_summary.get(fname, "UNKNOWN"),
                }
            )
    contribs.sort(key=lambda d: (-abs(d["contribution"]), d["feature"]))

    if not is_valid:
        rationale = "Cell is invalid or contains nodata in one or more active features."
    elif not is_burnable:
        rationale = "Cell is non-burnable (water/urban/policy-excluded); assigned 0.0 index."
    else:
        top_str = ", ".join(f"{c['feature']} ({c['contribution']:+.2f})" for c in contribs[:3])
        rationale = (
            f"Classified as {cat_label} (index={raw_score:.2f}; {result.output_semantics}). "
            f"Top drivers: {top_str}."
        )

    out: dict[str, Any] = {
        "row": int(row),
        "col": int(col),
        "valid": is_valid,
        "burnable": is_burnable,
        "score": round(raw_score, 4) if math.isfinite(raw_score) else None,
        "category": cat_label,
        "output_semantics": result.output_semantics,
        "is_calibrated_probability": result.is_calibrated_probability,
        "top_contributions": contribs[: max(1, int(top_k))],
        "missing_features": dict(result.capability_report.missing_features),
        "warnings": list(result.warnings),
        "explanation": rationale,
    }
    if result.predicted_probability is not None:
        p = float(result.predicted_probability[row, col])
        out["predicted_probability"] = round(p, 6) if math.isfinite(p) else None
    return out


def explain_top_risk_regions(
    result: IgnitionRiskResult,
    *,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return structured explanations for the highest-scoring valid burnable cells."""
    mask = result.valid_mask & result.burnable_mask & np.isfinite(result.ignition_risk_score)
    if not mask.any():
        return []
    rr, cc = np.nonzero(mask)
    scores = result.ignition_risk_score[rr, cc]
    order = np.lexsort((cc, rr, -scores))
    return [
        explain_ignition_risk_cell(result, int(rr[idx]), int(cc[idx]))
        for idx in order[: max(1, int(top_n))]
    ]


def explain_vulnerability_cell(
    result: VulnerabilityResult,
    row: int,
    col: int,
) -> dict[str, Any]:
    """Explain exposure state, arrival timing, sensitivity, and vulnerability at (row, col)."""
    if not result.grid.in_bounds(row, col):
        raise IndexError(f"Coordinate ({row}, {col}) out of grid bounds {result.grid.shape}.")

    exp_code = int(result.fire_exposure_state[row, col])
    tti_code = int(result.time_to_impact_category[row, col])
    vul_code = int(result.vulnerability_category[row, col])
    tti_val = float(result.time_to_impact_minutes[row, col])
    exp_s = float(result.exposure_score[row, col])
    sens_s = float(result.sensitivity_score[row, col])
    vul_s = float(result.vulnerability_score[row, col])

    comp = {
        k: (round(float(v[row, col]), 4) if math.isfinite(float(v[row, col])) else None)
        for k, v in result.component_contributions.items()
    }
    env_s = (
        float(result.environmental_sensitivity_score[row, col])
        if result.environmental_sensitivity_score is not None
        else sens_s
    )
    asset_c = (
        float(result.asset_criticality_score[row, col])
        if result.asset_criticality_score is not None
        else 0.0
    )
    return {
        "row": int(row),
        "col": int(col),
        "valid": bool(result.valid_mask[row, col]),
        "as_of_elapsed_minutes": round(float(result.as_of_elapsed_minutes), 4),
        "assessment_mode": result.assessment_mode,
        "output_semantics": result.output_semantics,
        "fire_exposure_state": FIRE_EXPOSURE_STATE_LABELS.get(exp_code, str(exp_code)),
        "time_to_impact_minutes": round(tti_val, 3) if math.isfinite(tti_val) else None,
        "time_to_impact_category": TIME_TO_IMPACT_LABELS.get(tti_code, str(tti_code)),
        "exposure_score": round(exp_s, 4) if math.isfinite(exp_s) else None,
        "sensitivity_score": round(sens_s, 4) if math.isfinite(sens_s) else None,
        "environmental_sensitivity_score": round(env_s, 4) if math.isfinite(env_s) else None,
        "asset_criticality_score": round(asset_c, 4) if math.isfinite(asset_c) else None,
        "vulnerability_score": round(vul_s, 4) if math.isfinite(vul_s) else None,
        "vulnerability_category": VULNERABILITY_CATEGORY_LABELS.get(vul_code, str(vul_code)),
        "component_contributions": comp,
        "asset_capability_status": result.asset_capability_status,
        "missing_capabilities": list(result.missing_capabilities),
        "warnings": list(result.warnings),
    }


def explain_exposed_assets(result: VulnerabilityResult) -> list[dict[str, Any]]:
    """Return prioritized explanations for exposed supplied protected assets."""
    if result.asset_exposure_table is None or result.asset_exposure_table.empty:
        return []
    df = result.asset_exposure_table.sort_values(
        by=["vulnerability_score", "priority_criticality", "asset_id"],
        ascending=[False, False, True],
    )
    return df.to_dict(orient="records")

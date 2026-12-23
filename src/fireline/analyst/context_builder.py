"""Deterministic, truth-free context builder for FIRELINE-OPS-ANALYST.

Reads ONLY compact, verified, truth-isolated scenario-checkpoint JSON fixtures
(`frontend/public/fixtures/blackout/{SCENARIO}_T{STEP}.json`) and optional
aggregate published evaluation metadata from `delivery_manifest.json`
(strictly tagged `EVALUATION_METADATA_NOT_INCIDENT_EVIDENCE`).

Never reads:
    - `calibration_truth.csv` or `truth_eval_only/`
    - raw packet CSVs or all 4,096 cell rows
    - full OOF prediction CSVs or blind prediction CSVs
    - hidden simulator state or future packets
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fireline.contracts.validation import DatasetValidationError

ALLOWED_SCENARIOS: tuple[str, ...] = ("CAL01", "BLIND01", "BLIND02")
ALLOWED_CHECKPOINTS: tuple[int, ...] = (18, 30, 42, 54, 66)
EXPECTED_GRID_SIDE = 64
EXPECTED_CELLS = EXPECTED_GRID_SIDE * EXPECTED_GRID_SIDE

FORBIDDEN_FIXTURE_KEYS: frozenset[str] = frozenset({
    "burning_now",
    "affected_now",
    "new_affected_3",
    "new_affected_6",
    "state_code",
    "state_label",
    "calibration_truth",
})


def find_forbidden_keys_recursive(
    obj: Any,
    forbidden: frozenset[str] = FORBIDDEN_FIXTURE_KEYS,
) -> list[str]:
    """Recursively scan nested dicts/lists/tuples for forbidden truth keys."""
    found: set[str] = set()
    seen: set[int] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            oid = id(node)
            if oid in seen:
                return
            seen.add(oid)
            for k, v in node.items():
                ks = str(k)
                if ks in forbidden:
                    found.add(ks)
                _walk(v)
        elif isinstance(node, (list, tuple)):
            oid = id(node)
            if oid in seen:
                return
            seen.add(oid)
            for item in node:
                _walk(item)

    _walk(obj)
    return sorted(found)


class AnalystContextError(DatasetValidationError):
    """Raised when an analyst request or backing evidence fixture fails validation."""


@dataclass(frozen=True)
class AnalystContextBundle:
    """Compact, allowlisted JSON evidence packet ready for an analyst request."""

    scenario_id: str
    checkpoint_step: int
    selected_cell: tuple[int, int] | None
    context: dict[str, Any]
    context_json: str
    context_sha256: str
    allowed_evidence_refs: tuple[str, ...]
    provenance_summary: dict[str, Any]


def _validate_question(question: str, max_chars: int) -> str:
    if not isinstance(question, str):
        raise AnalystContextError("question must be a string")
    cleaned = question.strip()
    if not cleaned:
        raise AnalystContextError("question must be non-empty")
    if len(cleaned) > max_chars:
        raise AnalystContextError(f"question exceeds max length of {max_chars} characters (got {len(cleaned)})")
    return cleaned


def _validate_selected_cell(selected_cell: Any) -> tuple[int, int] | None:
    if selected_cell is None:
        return None
    if not isinstance(selected_cell, (list, tuple)) or len(selected_cell) != 2:
        raise AnalystContextError("selected_cell must be a [row, col] pair")
    r, c = selected_cell
    if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int) or not isinstance(c, int):
        raise AnalystContextError("selected_cell row and col must be integers")
    if not (0 <= r < EXPECTED_GRID_SIDE and 0 <= c < EXPECTED_GRID_SIDE):
        raise AnalystContextError(f"selected_cell [{r}, {c}] out of bounds for 64x64 grid")
    return (r, c)


def _array_stats(values: list[Any], burnable: np.ndarray) -> dict[str, float | None]:
    arr = np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    b = arr[burnable == 1]
    fin = b[np.isfinite(b)]
    if len(fin) == 0:
        return {"min": None, "median": None, "p90": None, "max": None, "mean": None}
    return {
        "min": round(float(np.min(fin)), 4),
        "median": round(float(np.median(fin)), 4),
        "p90": round(float(np.quantile(fin, 0.90)), 4),
        "max": round(float(np.max(fin)), 4),
        "mean": round(float(np.mean(fin)), 4),
    }


def _opt_round(val: Any, digits: int = 4) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def _load_aggregate_eval_metadata(manifest_path: Path | None) -> dict[str, Any] | None:
    if manifest_path is None or not manifest_path.is_file():
        return None
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(m, dict):
            return None
        p1 = m.get("phase1_current_state", {})
        p2 = m.get("phase2_forecast", {})
        stat = p1.get("stationary_no_weather_l2_100", {})
        deflt = p1.get("default_177_with_weather_l2_1", {})
        bmodels = p2.get("benchmark_models", {})

        def _pick_p2(kind: str) -> dict[str, Any] | None:
            e = bmodels.get(kind)
            if not isinstance(e, dict):
                return None
            cv = e.get("cv_all_cells", {})
            ch = e.get("chrono", {})
            return {
                "readiness": e.get("readiness", {}).get("readiness_status"),
                "cv_30m_log_loss": round(float(cv["new_affected_3"]["log_loss"]), 4),
                "cv_30m_pr_auc": round(float(cv["new_affected_3"]["pr_auc_average_precision"]), 4),
                "cv_60m_log_loss": round(float(cv["new_affected_6"]["log_loss"]), 4),
                "cv_60m_pr_auc": round(float(cv["new_affected_6"]["pr_auc_average_precision"]), 4),
                "chrono_30m_log_loss": round(float(ch["new_affected_3"]["log_loss"]), 4),
                "chrono_30m_pr_auc": round(float(ch["new_affected_3"]["pr_auc_average_precision"]), 4),
                "chrono_60m_log_loss": round(float(ch["new_affected_6"]["log_loss"]), 4),
                "chrono_60m_pr_auc": round(float(ch["new_affected_6"]["pr_auc_average_precision"]), 4),
            }

        hist_cv = p2.get("historical_transitions_grouped_cv", {})
        if not isinstance(hist_cv, dict):
            hist_cv = {}
        hist_prior = hist_cv.get("prior_baseline", {}) if isinstance(hist_cv.get("prior_baseline"), dict) else {}
        hist_lr = (
            hist_cv.get("logistic_regression", {})
            if isinstance(hist_cv.get("logistic_regression"), dict)
            else {}
        )

        return {
            "epistemic_label": "EVALUATION_METADATA_NOT_INCIDENT_EVIDENCE",
            "scope": "CAL01 single-scenario development validation only — NOT blind scenario metrics",
            "current_state_comparison": {
                "prior_cv_mc_log_loss": round(float(stat["cv_prior"]["multiclass_log_loss"]), 4),
                "prior_chrono_mc_log_loss": round(float(stat["chrono_prior"]["multiclass_log_loss"]), 4),
                "default_with_weather_readiness": deflt.get("readiness", {}).get("readiness_status"),
                "default_with_weather_chrono_mc_log_loss": round(float(deflt["chrono_logreg"]["multiclass_log_loss"]), 4),
                "stationary_no_weather_readiness": stat.get("readiness", {}).get("readiness_status"),
                "stationary_no_weather_cv_mc_log_loss": round(float(stat["cv_all_cells"]["multiclass_log_loss"]), 4),
                "stationary_no_weather_chrono_mc_log_loss": round(float(stat["chrono_logreg"]["multiclass_log_loss"]), 4),
                "stationary_no_weather_chrono_affected_pr_auc": round(float(stat["chrono_logreg"]["affected_now"]["pr_auc_average_precision"]), 4),
                "stationary_no_weather_chrono_burning_pr_auc": round(float(stat["chrono_logreg"]["burning_now"]["pr_auc_average_precision"]), 4),
            },
            "forecast_model_selection": {
                "selected_model_kind": p2.get("chosen_model_kind"),
                "selected_readiness": p2.get("chosen_readiness"),
                "reason": "Learned models (logreg, gbt) improved spatial CV but failed chronological holdout (18,30,42 -> 54,66) vs prior baseline.",
                "models": {k: _pick_p2(k) for k in ("prior", "logreg", "gbt") if _pick_p2(k) is not None},
            },
            "historical_transitions_auxiliary_note": {
                "note": "Separate 1-step ignition dataset (120 grouped scenarios); NOT used as 30/60m checkpoint labels.",
                "grouped_cv_prior_log_loss": _opt_round(hist_prior.get("log_loss"), 4),
                "grouped_cv_logreg_log_loss": _opt_round(hist_lr.get("log_loss"), 4),
                "grouped_cv_logreg_pr_auc": _opt_round(hist_lr.get("pr_auc_average_precision"), 4),
            },
        }
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def build_analyst_context(
    *,
    scenario_id: str,
    checkpoint_step: int,
    question: str,
    fixtures_dir: Path | None = None,
    snapshot_payload: dict[str, Any] | None = None,
    selected_cell: tuple[int, int] | list[int] | None = None,
    delivery_manifest_path: Path | None = None,
    max_question_chars: int = 500,
    max_context_bytes: int = 16_384,
) -> tuple[AnalystContextBundle, str]:
    """Validate inputs and construct a compact, truth-free context bundle."""
    sid = str(scenario_id or "").strip().upper()
    if sid not in ALLOWED_SCENARIOS:
        raise AnalystContextError(
            f"Unsupported scenario_id {scenario_id!r}; allowed={list(ALLOWED_SCENARIOS)}"
        )
    if isinstance(checkpoint_step, bool) or not isinstance(checkpoint_step, int):
        raise AnalystContextError(f"checkpoint_step must be an integer; got {checkpoint_step!r}")
    if checkpoint_step not in ALLOWED_CHECKPOINTS:
        raise AnalystContextError(
            f"Unsupported checkpoint_step {checkpoint_step}; allowed={list(ALLOWED_CHECKPOINTS)}"
        )
    cleaned_question = _validate_question(question, max_question_chars)
    cell_rc = _validate_selected_cell(selected_cell)

    if snapshot_payload is not None:
        if not isinstance(snapshot_payload, dict):
            raise AnalystContextError("snapshot_payload must be a dict")
        data = copy.deepcopy(snapshot_payload)
    else:
        if fixtures_dir is None:
            raise AnalystContextError("Either snapshot_payload or fixtures_dir must be provided")
        fixture_path = fixtures_dir / f"{sid}_T{checkpoint_step:02d}.json"
        if not fixture_path.is_file():
            raise AnalystContextError(f"BLACKOUT fixture not found: {fixture_path.name}")
        try:
            data = json.loads(fixture_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AnalystContextError(f"Failed to parse fixture {fixture_path.name}: {exc}") from exc

    # Fail-closed truth & identity checks (recursive across nested dicts/lists).
    leaked = find_forbidden_keys_recursive(data)
    if leaked:
        raise AnalystContextError(f"Refusing context build: forbidden truth keys in fixture: {leaked}")
    if data.get("evaluation_truth_exposed") is not False or data.get("has_evaluation_labels") is not False:
        raise AnalystContextError("Fixture must explicitly certify evaluation_truth_exposed=false")
    if data.get("scenario_id") != sid or int(data.get("checkpoint_step", -1)) != checkpoint_step:
        raise AnalystContextError("Fixture scenario_id/checkpoint_step does not match request")
    if int(data.get("grid_rows", 0)) != EXPECTED_GRID_SIDE or int(data.get("grid_cols", 0)) != EXPECTED_GRID_SIDE:
        raise AnalystContextError("Fixture grid dimensions must be 64x64")

    burnable = np.asarray(data["burnable"], dtype=np.int64)
    src_cnt = np.asarray(data["thermal_source_count"], dtype=np.int64)
    if len(burnable) != EXPECTED_CELLS or len(src_cnt) != EXPECTED_CELLS:
        raise AnalystContextError("Fixture grid arrays must contain exactly 4,096 cells")

    conflict_raw = np.array([np.nan if v is None else float(v) for v in data["thermal_conflict_score"]], dtype=np.float64)
    multi_src_mask = src_cnt >= 2
    high_conflict_cells = int(np.sum(multi_src_mask & np.isfinite(conflict_raw) & (conflict_raw >= 0.25)))

    replay_id = str(data["replay_provenance_id"])
    mask_sha = str(data["burnable_mask_sha256"])
    pipeline_sha = str(data["pipeline_sha256"])
    model_ver = str(data["model_version"])
    schema_ver = str(data["schema_version"])

    allowed_refs = [
        f"fixture:{sid}_T{checkpoint_step:02d}",
        f"replay:{replay_id[:16]}",
        f"mask:{mask_sha[:16]}",
        f"pipeline:{pipeline_sha[:16]}",
        f"model:{model_ver}",
    ]
    eval_meta = _load_aggregate_eval_metadata(delivery_manifest_path)
    if eval_meta is not None:
        allowed_refs.append("eval:cal01_delivery_manifest")

    selected_cell_info: dict[str, Any] | None = None
    if cell_rc is not None:
        r, c = cell_rc
        idx = r * EXPECTED_GRID_SIDE + c
        age_val = data["thermal_observation_age_steps"][idx]
        conf_val = data["thermal_conflict_score"][idx]
        selected_cell_info = {
            "row": r,
            "col": c,
            "burnable": bool(burnable[idx] == 1),
            "land_note": "rock_non_burnable" if burnable[idx] == 0 else "burnable_terrain_mask",
            "thermal_source_count": int(src_cnt[idx]),
            "is_unobserved": bool(src_cnt[idx] == 0),
            "thermal_observation_age_steps": None if age_val is None else float(age_val),
            "thermal_conflict_score": None if conf_val is None else float(conf_val),
            "p_unaffected_now": float(data["p_unaffected_now"][idx]),
            "p_affected_not_burning_now": float(data["p_affected_not_burning_now"][idx]),
            "p_burning_now": float(data["p_burning_now"][idx]),
            "p_affected_now": float(data["p_affected_now"][idx]),
            "p_new_affected_30m": float(data["p_new_affected_30m"][idx]),
            "p_new_affected_60m": float(data["p_new_affected_60m"][idx]),
            "predictive_entropy_now_nats": float(data["predictive_entropy_now"][idx]),
            "uncertainty_type": "PREDICTIVE_SHANNON_ENTROPY_NOT_EPISTEMIC",
        }
        allowed_refs.append(f"cell:{r},{c}")

    adv = data["advisory"]
    advisory_summary = {
        "advisory_only": True,
        "mutates_simulation_state": False,
        "mutates_phase7_3_dispatch": False,
        "baseline": adv["comparison"]["baseline"],
        "belief_aware": adv["comparison"]["belief_aware"],
        "delta_expected_risk_covered": round(float(adv["comparison"]["delta_expected_risk_covered"]), 4),
        "delta_p_burning_covered": round(float(adv["comparison"]["delta_p_burning_covered"]), 4),
        "delta_p_new_30m_covered": round(float(adv["comparison"]["delta_p_new_30m_covered"]), 4),
        "delta_travel_distance_m": round(float(adv["comparison"]["delta_travel_distance_m"]), 1),
        "experimental_particle_check": {
            "label": adv["experimental_particle_summary"]["label"],
            "n_particles": adv["experimental_particle_summary"]["n_particles"],
            "delta_mean_hits": round(float(adv["experimental_particle_summary"]["delta_mean_hits"]), 4),
            "delta_p10_p90": [round(float(x), 3) for x in adv["experimental_particle_summary"]["delta_p10_p90"]],
        },
    }

    context: dict[str, Any] = {
        "allowed_evidence_refs": allowed_refs,
        "epistemic_labels": [
            "SYNTHETIC",
            "ESTIMATED",
            "DERIVED",
            str(data["current_state_readiness"]),
            str(data["readiness_status"]),
            "NOT_VALIDATED",
        ],
        "incident": {
            "scenario_id": sid,
            "checkpoint_step": checkpoint_step,
            "checkpoint_minute": checkpoint_step * 10,
            "is_blind_scenario": bool(data["is_blind_scenario"]),
            "evaluation_truth_exposed": False,
            "has_evaluation_labels": False,
            "grid": "64x64 cells, 100m spacing, 10-minute step",
            "burnable_cells": int(burnable.sum()),
            "non_burnable_rock_cells": int((burnable == 0).sum()),
            "benchmark_origin": "SYNTHETIC — not calibrated to real-world Ooty wildfires",
        },
        "causal_observations": {
            "max_packet_available_step": int(data["max_packet_available_step"]),
            "eligible_thermal_packets": int(data["eligible_thermal_packets"]),
            "eligible_weather_packets": int(data["eligible_weather_packets"]),
            "late_thermal_excluded_not_yet_arrived": int(data["late_thermal_excluded"]),
            "late_weather_excluded_not_yet_arrived": int(data["late_weather_excluded"]),
            "cells_unobserved_0_thermal_sources": int((src_cnt == 0).sum()),
            "cells_1_thermal_source": int((src_cnt == 1).sum()),
            "cells_multi_source_2plus": int((src_cnt >= 2).sum()),
            "multi_source_cells_conflict_ge_0_25": high_conflict_cells,
            "unobserved_policy": "Unobserved cells are UNKNOWN coverage, NOT unaffected or zero risk.",
        },
        "model_readiness_and_estimates": {
            "schema_version": schema_ver,
            "model_version": model_ver,
            "current_state_readiness": str(data["current_state_readiness"]),
            "forecast_readiness": str(data["readiness_status"]),
            "future_active_burning_plus_30m_60m": str(data["future_active_burning_status"]),
            "burnable_cell_distributions": {
                "p_burning_now": _array_stats(data["p_burning_now"], burnable),
                "p_affected_now": _array_stats(data["p_affected_now"], burnable),
                "p_new_affected_30m": _array_stats(data["p_new_affected_30m"], burnable),
                "p_new_affected_60m": _array_stats(data["p_new_affected_60m"], burnable),
                "predictive_entropy_now_nats": _array_stats(data["predictive_entropy_now"], burnable),
            },
        },
        "selected_cell": selected_cell_info,
        "phase3_non_mutating_advisory": advisory_summary,
        "aggregate_evaluation_metadata": eval_meta,
    }

    context_json = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(context_json.encode("utf-8")) > max_context_bytes:
        raise AnalystContextError(
            f"Serialized context exceeds max_context_bytes ({max_context_bytes})"
        )
    ctx_sha = hashlib.sha256(context_json.encode("utf-8")).hexdigest()
    prov_summary = {
        "scenario_id": sid,
        "checkpoint_step": checkpoint_step,
        "checkpoint_minute": checkpoint_step * 10,
        "is_blind_scenario": bool(data["is_blind_scenario"]),
        "current_state_readiness": str(data["current_state_readiness"]),
        "forecast_readiness": str(data["readiness_status"]),
        "model_version": model_ver,
        "schema_version": schema_ver,
        "replay_provenance_id": replay_id,
        "burnable_mask_sha256": mask_sha,
        "pipeline_sha256": pipeline_sha,
        "context_sha256": ctx_sha,
        "evaluation_truth_exposed": False,
    }
    return (
        AnalystContextBundle(
            scenario_id=sid,
            checkpoint_step=checkpoint_step,
            selected_cell=cell_rc,
            context=context,
            context_json=context_json,
            context_sha256=ctx_sha,
            allowed_evidence_refs=tuple(allowed_refs),
            provenance_summary=prov_summary,
        ),
        cleaned_question,
    )

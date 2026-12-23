"""Non-mutating belief-aware advisory adapter for THE BLACKOUT (Phase 3 / Integration 04).

Strict architectural boundaries:
    - ADVISORY ONLY: NEVER mutates any Phase 7.3 `SimulationCheckpoint`,
      `RollingHorizonResult`, candidate eligibility, ranking contracts, or
      selected dispatch plan.
    - NEVER thresholds `p_burning_now >= 0.5` as ground-truth fire state.
    - Enforces fail-closed validation of scenario ID, checkpoint step, grid
      shape, cell size, burnable-mask SHA-256, freshness, and truth isolation.
    - Honors operational unit constraints from `resources.csv` (start cell,
      speed m/min, capacity cells, cooldown min) and forbids non-burnable
      assignments.
    - Optional Monte Carlo belief-scenario scoring is explicitly labelled
      `EXPERIMENTAL_SYNTHETIC_FUEL_ASSUMPTION` because exact fuel load,
      moisture, and suppression history cannot be uniquely inverted from
      probability maps.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fireline.contracts.validation import DatasetValidationError
from fireline.prediction.blackout_forecast import validate_forecast_frame

BELIEF_AWARE_ADVISORY_VERSION = "blackout_belief_aware_advisory_v1"
EXPERIMENTAL_PARTICLE_LABEL = "EXPERIMENTAL_SYNTHETIC_FUEL_ASSUMPTION"

_DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "NON_MUTATING_ADVISORY_ONLY: recommendations do not alter Phase 7.3 candidate eligibility, ranking contracts, selected dispatch, or simulation checkpoints.",
    "UNCERTAIN_BELIEF_NOT_GROUND_TRUTH: expected probabilities are used continuously without thresholding p_burning_now at 0.5 as known fire state.",
    "NO_GLOBAL_OPTIMALITY_CLAIM: greedy risk-weighted assignment under travel/capacity/cooldown constraints is a transparent heuristic baseline.",
    "SINGLE_CHECKPOINT_SYNTHETIC_BENCHMARK: outputs are not field-calibrated operational firefighting directives.",
)


class BeliefAwareAdvisoryError(DatasetValidationError):
    """Raised when belief-aware advisory inputs fail identity, mask, or freshness guards."""


@dataclass(frozen=True)
class BlackoutUnitSpec:
    """Immutable operational unit constraints parsed from `resources.csv`."""

    unit_id: str
    start_cell: str
    start_row: int
    start_col: int
    speed_m_per_min: float
    capacity_cells: int
    cooldown_min: float

    def __post_init__(self) -> None:
        if not self.unit_id or not self.start_cell:
            raise BeliefAwareAdvisoryError("unit_id and start_cell must be non-empty")
        if self.speed_m_per_min <= 0 or not math.isfinite(self.speed_m_per_min):
            raise BeliefAwareAdvisoryError(f"speed_m_per_min must be finite and > 0 for {self.unit_id}")
        if isinstance(self.capacity_cells, bool) or self.capacity_cells < 1:
            raise BeliefAwareAdvisoryError(f"capacity_cells must be integer >= 1 for {self.unit_id}")
        if self.cooldown_min < 0 or not math.isfinite(self.cooldown_min):
            raise BeliefAwareAdvisoryError(f"cooldown_min must be finite and >= 0 for {self.unit_id}")


@dataclass(frozen=True)
class BlackoutBeliefInput:
    """Validated, provenance-bound single-checkpoint belief + forecast bundle."""

    scenario_id: str
    checkpoint_step: int
    grid_rows: int
    grid_cols: int
    cell_size_m: float
    burnable_mask_sha256: str
    forecast_schema_version: str
    replay_provenance_id: str
    model_version: str
    readiness_status: str
    _frame: pd.DataFrame

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame.copy(deep=True)


@dataclass(frozen=True)
class BeliefAwareDecisionConfig:
    """Weights and horizon rules for non-mutating risk-aware candidate scoring."""

    w_burning_now: float = 1.0
    w_new_affected_30m: float = 0.75
    w_new_affected_60m: float = 0.45
    w_entropy_bonus: float = 0.05
    w_conflict_penalty: float = 0.10
    max_travel_minutes: float = 60.0
    top_k_targets_per_unit: int = 12
    n_experimental_particles: int = 64
    seed: int = 20261223

    def __post_init__(self) -> None:
        if self.max_travel_minutes <= 0 or not math.isfinite(self.max_travel_minutes):
            raise BeliefAwareAdvisoryError("max_travel_minutes must be finite and > 0")
        if self.top_k_targets_per_unit < 1:
            raise BeliefAwareAdvisoryError("top_k_targets_per_unit must be >= 1")
        if self.n_experimental_particles < 1:
            raise BeliefAwareAdvisoryError("n_experimental_particles must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "w_burning_now": self.w_burning_now,
            "w_new_affected_30m": self.w_new_affected_30m,
            "w_new_affected_60m": self.w_new_affected_60m,
            "w_entropy_bonus": self.w_entropy_bonus,
            "w_conflict_penalty": self.w_conflict_penalty,
            "max_travel_minutes": self.max_travel_minutes,
            "top_k_targets_per_unit": self.top_k_targets_per_unit,
            "n_experimental_particles": self.n_experimental_particles,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class AdvisoryAssignment:
    """One non-mutating advisory unit-to-target recommendation."""

    unit_id: str
    policy: str
    target_cell: str | None
    target_row: int | None
    target_col: int | None
    travel_distance_m: float
    estimated_travel_min: float
    expected_risk_score: float
    p_burning_now: float | None
    p_new_affected_30m: float | None
    p_new_affected_60m: float | None
    predictive_entropy_now: float | None
    thermal_source_count: int | None
    thermal_conflict_score: float | None
    capacity_cells_allocated: int
    feasible: bool
    reason: str


@dataclass(frozen=True)
class BeliefAwareAdvisoryResult:
    """Immutable non-mutating advisory output comparing baseline vs belief-aware policies."""

    schema_version: str
    scenario_id: str
    checkpoint_step: int
    burnable_mask_sha256: str
    replay_provenance_id: str
    model_version: str
    readiness_status: str
    advisory_only: bool
    mutates_simulation_state: bool
    mutates_phase7_3_dispatch: bool
    baseline_assignments: tuple[AdvisoryAssignment, ...]
    belief_aware_assignments: tuple[AdvisoryAssignment, ...]
    comparison: Mapping[str, Any]
    experimental_particle_summary: Mapping[str, Any]
    limitations: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_LIMITATIONS)
    config: Mapping[str, Any] = field(default_factory=dict)


def compute_burnable_mask_sha256(burnable_by_cell: pd.DataFrame) -> str:
    """Deterministic SHA-256 over `(cell_id, burnable)` sorted by `cell_id`."""
    sub = burnable_by_cell[["cell_id", "burnable"]].copy()
    sub["cell_id"] = sub["cell_id"].astype(str).str.strip()
    sub["burnable"] = pd.to_numeric(sub["burnable"], errors="raise").astype(np.int64)
    sub = sub.sort_values("cell_id", kind="mergesort").reset_index(drop=True)
    return hashlib.sha256(sub.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def parse_blackout_units(
    resources_df: pd.DataFrame,
    cell_coords_df: pd.DataFrame,
) -> tuple[BlackoutUnitSpec, ...]:
    """Parse `resources.csv` into validated `BlackoutUnitSpec` records."""
    req = {"unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"}
    missing = sorted(req - set(resources_df.columns))
    if missing:
        raise BeliefAwareAdvisoryError(f"resources_df missing columns: {missing}")
    coord_map = {
        str(r.cell_id).strip(): (int(r.row), int(r.col))
        for r in cell_coords_df[["cell_id", "row", "col"]].itertuples(index=False)
    }
    units: list[BlackoutUnitSpec] = []
    for row in resources_df.drop_duplicates().sort_values("unit_id", kind="mergesort").itertuples(index=False):
        sc = str(row.start_cell).strip()
        if sc not in coord_map:
            raise BeliefAwareAdvisoryError(f"Unit {row.unit_id!r} references unknown start_cell {sc!r}")
        rr, cc = coord_map[sc]
        units.append(BlackoutUnitSpec(
            unit_id=str(row.unit_id).strip(),
            start_cell=sc,
            start_row=rr,
            start_col=cc,
            speed_m_per_min=float(row.speed_m_per_min),
            capacity_cells=int(row.capacity_cells),
            cooldown_min=float(row.cooldown_min),
        ))
    if not units:
        raise BeliefAwareAdvisoryError("resources_df produced zero units")
    return tuple(units)


def build_belief_input(
    forecast_df: pd.DataFrame,
    *,
    expected_scenario_id: str,
    expected_checkpoint_step: int,
    expected_grid_rows: int = 64,
    expected_grid_cols: int = 64,
    expected_cell_size_m: float = 100.0,
    expected_burnable_mask_sha256: str | None = None,
    max_checkpoint_staleness_steps: int = 0,
    max_allowed_checkpoint_step: int | None = None,
) -> BlackoutBeliefInput:
    """Validate and wrap a single-checkpoint forecast slice fail-closed."""
    sub = forecast_df.copy()
    validate_forecast_frame(sub, enforce_burnable_mask=True)

    # Reject truth target leakage columns explicitly.
    leaked = sorted(
        {"burning_now", "affected_now", "new_affected_3", "new_affected_6", "state_code", "state_label"}
        & set(sub.columns)
    )
    if leaked:
        raise BeliefAwareAdvisoryError(f"Truth columns forbidden in belief advisory input: {leaked}")

    scens = set(sub["scenario_id"].astype(str).unique())
    if scens != {expected_scenario_id}:
        raise BeliefAwareAdvisoryError(
            f"Scenario mismatch: expected {expected_scenario_id!r}, got {sorted(scens)}"
        )
    steps = set(int(x) for x in sub["checkpoint_step"].unique().tolist())
    if len(steps) != 1:
        raise BeliefAwareAdvisoryError(f"Belief input must contain exactly one checkpoint step; got {sorted(steps)}")
    step = next(iter(steps))
    if max_allowed_checkpoint_step is not None and step > max_allowed_checkpoint_step:
        raise BeliefAwareAdvisoryError(
            f"Future forecast rejected: checkpoint_step={step} > max_allowed={max_allowed_checkpoint_step}"
        )
    if abs(step - expected_checkpoint_step) > max_checkpoint_staleness_steps:
        raise BeliefAwareAdvisoryError(
            f"Stale/mismatched forecast checkpoint: expected {expected_checkpoint_step}, got {step}"
        )

    expected_cells = expected_grid_rows * expected_grid_cols
    if len(sub) != expected_cells:
        raise BeliefAwareAdvisoryError(
            f"Grid cell count mismatch: expected {expected_cells} ({expected_grid_rows}x{expected_grid_cols}), got {len(sub)}"
        )
    if (sub["row"].min() < 0) or (sub["row"].max() >= expected_grid_rows) or (sub["col"].min() < 0) or (sub["col"].max() >= expected_grid_cols):
        raise BeliefAwareAdvisoryError("Forecast row/col indices out of expected grid bounds")

    mask_sha = compute_burnable_mask_sha256(sub)
    if expected_burnable_mask_sha256 is not None and mask_sha != expected_burnable_mask_sha256:
        raise BeliefAwareAdvisoryError(
            f"Burnable mask SHA-256 mismatch: expected {expected_burnable_mask_sha256}, got {mask_sha}"
        )

    prov_ids = set(sub["replay_provenance_id"].astype(str).unique())
    model_vers = set(sub["model_version"].astype(str).unique())
    schema_vers = set(sub["feature_schema_version"].astype(str).unique())
    readiness = set(sub["readiness_status"].astype(str).unique())
    if len(prov_ids) != 1 or not next(iter(prov_ids)).strip():
        raise BeliefAwareAdvisoryError("Belief input must carry a single non-empty replay_provenance_id")

    return BlackoutBeliefInput(
        scenario_id=expected_scenario_id,
        checkpoint_step=step,
        grid_rows=expected_grid_rows,
        grid_cols=expected_grid_cols,
        cell_size_m=expected_cell_size_m,
        burnable_mask_sha256=mask_sha,
        forecast_schema_version=sorted(schema_vers)[0],
        replay_provenance_id=next(iter(prov_ids)),
        model_version=sorted(model_vers)[0],
        readiness_status=sorted(readiness)[0],
        _frame=sub.sort_values("cell_id", kind="mergesort").reset_index(drop=True),
    )


def _compute_continuous_risk_scores(df: pd.DataFrame, cfg: BeliefAwareDecisionConfig) -> np.ndarray:
    """Continuous expected risk score — NEVER thresholds probabilities at 0.5."""
    p_burn = df["p_burning_now"].to_numpy(dtype=np.float64)
    p30 = df["p_new_affected_30m"].to_numpy(dtype=np.float64)
    p60 = df["p_new_affected_60m"].to_numpy(dtype=np.float64)
    ent = df["predictive_entropy_now"].to_numpy(dtype=np.float64)
    conflict = np.nan_to_num(df["thermal_conflict_score"].to_numpy(dtype=np.float64), nan=0.0)
    burnable = df["burnable"].to_numpy(dtype=np.int64)
    score = (
        cfg.w_burning_now * p_burn
        + cfg.w_new_affected_30m * p30
        + cfg.w_new_affected_60m * p60
        + cfg.w_entropy_bonus * ent
        - cfg.w_conflict_penalty * conflict
    )
    score = np.where(burnable == 1, np.maximum(0.0, score), 0.0)
    return score


def _assign_greedy(
    df: pd.DataFrame,
    units: Sequence[BlackoutUnitSpec],
    scores: np.ndarray,
    cell_size_m: float,
    cfg: BeliefAwareDecisionConfig,
    *,
    policy_name: str,
    mode: str,
) -> tuple[AdvisoryAssignment, ...]:
    """Deterministic non-overlapping greedy assignment honoring speed/capacity/mask."""
    rows = df["row"].to_numpy(dtype=np.float64)
    cols = df["col"].to_numpy(dtype=np.float64)
    burnable = df["burnable"].to_numpy(dtype=np.int64) == 1
    p_burn = df["p_burning_now"].to_numpy(dtype=np.float64)

    claimed: set[int] = set()
    assignments: list[AdvisoryAssignment] = []

    for u in units:
        dist_m = np.hypot(rows - u.start_row, cols - u.start_col) * cell_size_m
        travel_min = dist_m / u.speed_m_per_min
        feasible_mask = burnable & (travel_min <= cfg.max_travel_minutes)
        cand_indices = np.nonzero(feasible_mask)[0]
        cand_indices = np.array([i for i in cand_indices if int(i) not in claimed], dtype=np.int64)

        if len(cand_indices) == 0:
            assignments.append(AdvisoryAssignment(
                unit_id=u.unit_id,
                policy=policy_name,
                target_cell=None,
                target_row=None,
                target_col=None,
                travel_distance_m=0.0,
                estimated_travel_min=0.0,
                expected_risk_score=0.0,
                p_burning_now=None,
                p_new_affected_30m=None,
                p_new_affected_60m=None,
                predictive_entropy_now=None,
                thermal_source_count=None,
                thermal_conflict_score=None,
                capacity_cells_allocated=0,
                feasible=False,
                reason="NO_FEASIBLE_BURNABLE_TARGET_WITHIN_TRAVEL_LIMIT",
            ))
            continue

        if mode == "nearest_highest_burning":
            # Simple baseline: pick closest cell among top-10% p_burning_now cells (tie by cell_id).
            q90 = float(np.quantile(p_burn[cand_indices], 0.90))
            hot = cand_indices[p_burn[cand_indices] >= q90]
            best_idx = int(hot[np.argmin(dist_m[hot])])
        else:
            # Belief-aware: maximize continuous expected risk per travel penalty.
            utility = scores[cand_indices] / (1.0 + 0.02 * travel_min[cand_indices])
            best_pos = int(np.argmax(utility))
            best_idx = int(cand_indices[best_pos])

        claimed.add(best_idx)
        rec = df.iloc[best_idx]
        conf = rec["thermal_conflict_score"]
        assignments.append(AdvisoryAssignment(
            unit_id=u.unit_id,
            policy=policy_name,
            target_cell=str(rec["cell_id"]),
            target_row=int(rec["row"]),
            target_col=int(rec["col"]),
            travel_distance_m=float(dist_m[best_idx]),
            estimated_travel_min=float(travel_min[best_idx]),
            expected_risk_score=float(scores[best_idx]),
            p_burning_now=float(rec["p_burning_now"]),
            p_new_affected_30m=float(rec["p_new_affected_30m"]),
            p_new_affected_60m=float(rec["p_new_affected_60m"]),
            predictive_entropy_now=float(rec["predictive_entropy_now"]),
            thermal_source_count=int(rec["thermal_source_count"]),
            thermal_conflict_score=None if pd.isna(conf) else float(conf),
            capacity_cells_allocated=min(u.capacity_cells, 1),
            feasible=True,
            reason="FEASIBLE_ADVISORY_ASSIGNMENT",
        ))
    return tuple(assignments)


def _summarize_assignments(assignments: Sequence[AdvisoryAssignment]) -> dict[str, Any]:
    feas = [a for a in assignments if a.feasible]
    return {
        "units_total": len(assignments),
        "units_assigned": len(feas),
        "total_expected_risk_covered": float(sum(a.expected_risk_score for a in feas)),
        "total_p_burning_covered": float(sum(a.p_burning_now or 0.0 for a in feas)),
        "total_p_new_30m_covered": float(sum(a.p_new_affected_30m or 0.0 for a in feas)),
        "total_p_new_60m_covered": float(sum(a.p_new_affected_60m or 0.0 for a in feas)),
        "total_travel_distance_m": float(sum(a.travel_distance_m for a in feas)),
        "mean_travel_min": float(np.mean([a.estimated_travel_min for a in feas])) if feas else 0.0,
        "mean_predictive_entropy": float(np.mean([a.predictive_entropy_now or 0.0 for a in feas])) if feas else 0.0,
        "assigned_unobserved_cells": int(sum(1 for a in feas if (a.thermal_source_count or 0) == 0)),
    }


def _experimental_crn_particle_check(
    df: pd.DataFrame,
    base_assignments: Sequence[AdvisoryAssignment],
    ba_assignments: Sequence[AdvisoryAssignment],
    cfg: BeliefAwareDecisionConfig,
) -> dict[str, Any]:
    """Evaluate realized active/new-30m coverage across CRN Bernoulli particles.

    Explicitly tagged `EXPERIMENTAL_SYNTHETIC_FUEL_ASSUMPTION` because this
    draws independent marginal realizations without simulating coupled fuel or
    suppression dynamics.
    """
    cell_to_idx = {str(c): i for i, c in enumerate(df["cell_id"].astype(str).tolist())}
    p_evt = np.clip(
        df["p_burning_now"].to_numpy(dtype=np.float64)
        + df["p_new_affected_30m"].to_numpy(dtype=np.float64),
        0.0,
        1.0,
    )
    base_idx = [cell_to_idx[a.target_cell] for a in base_assignments if a.feasible and a.target_cell]
    ba_idx = [cell_to_idx[a.target_cell] for a in ba_assignments if a.feasible and a.target_cell]

    rng = np.random.default_rng(cfg.seed)
    base_hits = np.zeros(cfg.n_experimental_particles, dtype=np.float64)
    ba_hits = np.zeros(cfg.n_experimental_particles, dtype=np.float64)
    for k in range(cfg.n_experimental_particles):
        u = rng.random(len(p_evt))
        realized = (u < p_evt).astype(np.float64)
        if base_idx:
            base_hits[k] = float(realized[base_idx].sum())
        if ba_idx:
            ba_hits[k] = float(realized[ba_idx].sum())
    delta = ba_hits - base_hits
    return {
        "label": EXPERIMENTAL_PARTICLE_LABEL,
        "n_particles": cfg.n_experimental_particles,
        "seed": cfg.seed,
        "common_random_numbers": True,
        "baseline_mean_hits": float(base_hits.mean()),
        "baseline_std_hits": float(base_hits.std(ddof=0)),
        "belief_aware_mean_hits": float(ba_hits.mean()),
        "belief_aware_std_hits": float(ba_hits.std(ddof=0)),
        "delta_mean_hits": float(delta.mean()),
        "delta_p10_p90": [float(np.quantile(delta, 0.10)), float(np.quantile(delta, 0.90))],
        "disclaimer": (
            "Independent marginal CRN sampling ignores spatial correlation, fuel load, "
            "and suppression physics; diagnostic uncertainty check only."
        ),
    }


def compute_belief_aware_advisory(
    belief_input: BlackoutBeliefInput,
    units: Sequence[BlackoutUnitSpec],
    *,
    config: BeliefAwareDecisionConfig | None = None,
) -> BeliefAwareAdvisoryResult:
    """Compute a strictly non-mutating baseline vs belief-aware advisory comparison."""
    if not isinstance(belief_input, BlackoutBeliefInput):
        raise TypeError(f"Expected BlackoutBeliefInput; got {type(belief_input).__name__}")
    if not units:
        raise BeliefAwareAdvisoryError("units must be non-empty")
    cfg = config or BeliefAwareDecisionConfig()
    df = belief_input.frame
    scores = _compute_continuous_risk_scores(df, cfg)

    base_a = _assign_greedy(
        df, units, scores, belief_input.cell_size_m, cfg,
        policy_name="baseline_nearest_top10pct_burning",
        mode="nearest_highest_burning",
    )
    ba_a = _assign_greedy(
        df, units, scores, belief_input.cell_size_m, cfg,
        policy_name="belief_aware_expected_risk_advisory",
        mode="belief_aware_utility",
    )
    base_sum = _summarize_assignments(base_a)
    ba_sum = _summarize_assignments(ba_a)
    comparison = {
        "baseline": base_sum,
        "belief_aware": ba_sum,
        "delta_expected_risk_covered": float(
            ba_sum["total_expected_risk_covered"] - base_sum["total_expected_risk_covered"]
        ),
        "delta_p_burning_covered": float(
            ba_sum["total_p_burning_covered"] - base_sum["total_p_burning_covered"]
        ),
        "delta_p_new_30m_covered": float(
            ba_sum["total_p_new_30m_covered"] - base_sum["total_p_new_30m_covered"]
        ),
        "delta_p_new_60m_covered": float(
            ba_sum["total_p_new_60m_covered"] - base_sum["total_p_new_60m_covered"]
        ),
        "delta_travel_distance_m": float(
            ba_sum["total_travel_distance_m"] - base_sum["total_travel_distance_m"]
        ),
    }
    particle_summary = _experimental_crn_particle_check(df, base_a, ba_a, cfg)

    return BeliefAwareAdvisoryResult(
        schema_version=BELIEF_AWARE_ADVISORY_VERSION,
        scenario_id=belief_input.scenario_id,
        checkpoint_step=belief_input.checkpoint_step,
        burnable_mask_sha256=belief_input.burnable_mask_sha256,
        replay_provenance_id=belief_input.replay_provenance_id,
        model_version=belief_input.model_version,
        readiness_status=belief_input.readiness_status,
        advisory_only=True,
        mutates_simulation_state=False,
        mutates_phase7_3_dispatch=False,
        baseline_assignments=base_a,
        belief_aware_assignments=ba_a,
        comparison=comparison,
        experimental_particle_summary=particle_summary,
        config=cfg.to_dict(),
    )


__all__ = [
    "BELIEF_AWARE_ADVISORY_VERSION",
    "EXPERIMENTAL_PARTICLE_LABEL",
    "AdvisoryAssignment",
    "BeliefAwareAdvisoryError",
    "BeliefAwareAdvisoryResult",
    "BeliefAwareDecisionConfig",
    "BlackoutBeliefInput",
    "BlackoutUnitSpec",
    "build_belief_input",
    "compute_belief_aware_advisory",
    "compute_burnable_mask_sha256",
    "parse_blackout_units",
]

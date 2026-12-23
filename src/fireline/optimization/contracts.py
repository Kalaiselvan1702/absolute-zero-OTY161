"""Immutable contracts and lexicographic objective schema for Phase 7.2.1 / 7.2.1.1."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np

from fireline.agents.dispatch import DispatchConfig, DispatchPlan
from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import ProvenanceKind
from fireline.prediction.assets import AssetDataset
from fireline.simulation.checkpoint import CausalMode, RolloutOutcome, freeze_nested
from fireline.simulation.events import CompletionReason

OBJECTIVE_SCHEMA_VERSION: str = "phase7_2_1_lex_v1"
DEFAULT_OBJECTIVE_FLOAT_TOL: float = 1e-9
TRAVEL_DISTANCE_EPS_M: float = 1e-9

METRIC_UNITS: Mapping[str, str] = freeze_nested(
    {
        "rollout_new_ignited_area_ha": "ha",
        "rollout_new_burned_area_ha": "ha",
        "final_active_burning_area_ha": "ha",
        "final_cumulative_affected_area_ha": "ha",
        "rollout_fuel_consumed_mass_kg": "kg",
        "rollout_capacity_consumed_units": "capacity_units (abstract/synthetic)",
        "rollout_travel_distance_m": "m",
        "rollout_new_exposed_assets_count": "assets",
        "rollout_new_exposed_criticality_sum": "priority_criticality_sum",
        "containment_time_minutes": "min",
    }
)


class ContainmentStatus(str, Enum):
    """Explicit containment outcome relative to the checkpoint boundary."""

    CONTAINED_WITHIN_HORIZON = "CONTAINED_WITHIN_HORIZON"
    NOT_CONTAINED_WITHIN_HORIZON = "NOT_CONTAINED_WITHIN_HORIZON"
    NO_ROLLOUT_EXECUTED = "NO_ROLLOUT_EXECUTED"
    NOT_DETERMINABLE = "NOT_DETERMINABLE"


class AssetExposureEvaluationStatus(str, Enum):
    """Honest asset-exposure evaluation and provenance status."""

    ASSET_EXPOSURE_EVALUATED = "ASSET_EXPOSURE_EVALUATED"
    ASSET_EXPOSURE_DATA_UNAVAILABLE = "ASSET_EXPOSURE_DATA_UNAVAILABLE"
    ASSET_EXPOSURE_SYNTHETIC = "ASSET_EXPOSURE_SYNTHETIC"
    ASSET_EXPOSURE_REJECTED = "ASSET_EXPOSURE_REJECTED"


def require_finite_non_negative_float(
    value: Any,
    name: str,
    *,
    allow_none: bool = False,
) -> float | None:
    """Validate finite non-negative numeric value, rejecting booleans and NaN/Inf."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a finite non-negative float, got None.")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be numeric, not bool ({value!r}).")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}.")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if fv < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {fv!r}.")
    return fv


def require_non_negative_int(
    value: Any,
    name: str,
    *,
    allow_none: bool = False,
) -> int | None:
    """Validate non-negative integer value, rejecting booleans and floats."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a non-negative int, got None.")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool ({value!r}).")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}.")
    return iv


def canonical_quantize_float(value: float, quantum: float) -> int | float:
    """Map a finite non-negative float deterministically onto a transitive comparison domain.

    Semantics:
        - When `quantum == 0.0`: returns exact IEEE-754 binary64 `float(value)`.
        - When `quantum > 0.0`: returns the integer bucket `round(float(value) / quantum)`
          (Python half-to-even rounding onto the uniform lattice `quantum * Z`).

    Because ordering compares canonical quantized values rather than pairwise
    `abs(a - b) <= tol`, reflexivity, antisymmetry, and transitivity hold for all triples
    `(A, B, C)`. Stored metric records are never rounded or mutated.
    """
    fv = require_finite_non_negative_float(value, "value")
    q = require_finite_non_negative_float(quantum, "quantum")
    assert fv is not None and q is not None
    if q == 0.0:
        return fv
    return round(fv / q)


def compute_grid_identity(grid: GridSpec) -> str:
    """Compute a compact spatial identity digest distinguishing grids with equal cell areas."""
    h = hashlib.sha256()
    t_repr = ",".join(repr(float(v)) for v in grid.transform)
    payload = (
        f"{grid.rows}|{grid.cols}|{repr(float(grid.cell_size_m))}|"
        f"{grid.crs}|{t_repr}|{grid.step_minutes}"
    )
    h.update(payload.encode("utf-8"))
    return f"grid_{h.hexdigest()[:16]}"


def compute_asset_catalogue_digest(assets: AssetDataset | None) -> str | None:
    """Compute a collision-free canonical SHA-256 identity digest over an AssetDataset catalogue."""
    from fireline.optimization._identity import compute_canonical_asset_catalogue_digest

    return compute_canonical_asset_catalogue_digest(assets)


def resolve_asset_catalogue_provenance_label(assets: AssetDataset | None) -> str:
    """Summarize effective asset-catalogue provenance conservatively."""
    if assets is None:
        return "UNAVAILABLE"
    if assets.provenance.is_synthetic or any(r.provenance.is_synthetic for r in assets.records):
        return ProvenanceKind.SYNTHETIC.value
    if assets.provenance.kind == ProvenanceKind.UNKNOWN or any(
        r.provenance.kind == ProvenanceKind.UNKNOWN for r in assets.records
    ):
        return ProvenanceKind.UNKNOWN.value
    return assets.provenance.kind.value


@dataclass(frozen=True)
class ComparisonContext:
    """Immutable decision-context identity shared by mutually comparable candidates.

    Prevents accidentally comparing rollouts drawn from different checkpoint states,
    different grids sharing the same cell area, different asset catalogues or synthetic
    policies, different horizons, different causal modes, or different objective schemas.
    """

    checkpoint_digest: str
    grid_identity: str
    start_step: int
    evaluation_horizon_steps: int
    causal_mode: CausalMode
    asset_catalogue_digest: str | None
    asset_provenance_kind: str
    forbid_synthetic_assets: bool
    objective_schema_version: str = OBJECTIVE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_digest, str) or not self.checkpoint_digest.strip():
            raise ValueError("ComparisonContext.checkpoint_digest must be a non-empty string.")
        if not isinstance(self.grid_identity, str) or not self.grid_identity.strip():
            raise ValueError("ComparisonContext.grid_identity must be a non-empty string.")
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError(
                f"ComparisonContext.causal_mode must be CausalMode, got {type(self.causal_mode).__name__}."
            )
        if not isinstance(self.forbid_synthetic_assets, bool):
            raise TypeError(
                f"ComparisonContext.forbid_synthetic_assets must be bool, "
                f"got {type(self.forbid_synthetic_assets).__name__}."
            )
        if (
            not isinstance(self.objective_schema_version, str)
            or not self.objective_schema_version.strip()
        ):
            raise ValueError(
                "ComparisonContext.objective_schema_version must be a non-empty string."
            )
        if not isinstance(self.asset_provenance_kind, str) or not self.asset_provenance_kind.strip():
            raise ValueError(
                "ComparisonContext.asset_provenance_kind must be a non-empty string."
            )
        if self.asset_catalogue_digest is None:
            if self.asset_provenance_kind != "UNAVAILABLE":
                raise ValueError(
                    "ComparisonContext requires asset_provenance_kind='UNAVAILABLE' when "
                    "asset_catalogue_digest is None."
                )
        else:
            if (
                not isinstance(self.asset_catalogue_digest, str)
                or not self.asset_catalogue_digest.strip()
            ):
                raise ValueError("asset_catalogue_digest must be a non-empty string or None.")
            if self.asset_provenance_kind == "UNAVAILABLE":
                raise ValueError(
                    "asset_provenance_kind cannot be 'UNAVAILABLE' when "
                    "asset_catalogue_digest is populated."
                )
        object.__setattr__(
            self, "start_step", require_non_negative_int(self.start_step, "start_step")
        )
        object.__setattr__(
            self,
            "evaluation_horizon_steps",
            require_non_negative_int(self.evaluation_horizon_steps, "evaluation_horizon_steps"),
        )

    @property
    def context_id(self) -> str:
        """Compact collision-resistant digest identifying this exact comparison context."""
        payload = (
            f"{self.objective_schema_version}|{self.checkpoint_digest}|{self.grid_identity}|"
            f"{self.start_step}|{self.evaluation_horizon_steps}|{self.causal_mode.value}|"
            f"{self.asset_catalogue_digest or 'NONE'}|{self.asset_provenance_kind}|"
            f"{int(self.forbid_synthetic_assets)}"
        )
        return f"ctx_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


@dataclass(frozen=True)
class ObjectiveTierSpec:
    """Declarative specification of one parameterless lexicographic objective tier."""

    tier_index: int
    name: str
    metric_names: tuple[str, ...]
    direction: str = "minimize"
    conditional_on: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        idx = require_non_negative_int(self.tier_index, "ObjectiveTierSpec.tier_index")
        assert idx is not None
        if idx < 1:
            raise ValueError(f"ObjectiveTierSpec.tier_index must be >= 1, got {idx}.")
        if not self.name or not self.name.strip():
            raise ValueError("ObjectiveTierSpec.name must be non-empty.")
        if self.direction != "minimize":
            raise ValueError(
                f"ObjectiveTierSpec.direction must be 'minimize', got {self.direction!r}."
            )
        if not self.metric_names:
            raise ValueError("ObjectiveTierSpec.metric_names must be non-empty.")
        object.__setattr__(self, "tier_index", idx)
        object.__setattr__(self, "metric_names", tuple(self.metric_names))


LEXICOGRAPHIC_OBJECTIVE_TIERS: tuple[ObjectiveTierSpec, ...] = (
    ObjectiveTierSpec(
        tier_index=1,
        name="asset_exposure",
        metric_names=("rollout_new_exposed_criticality_sum", "rollout_new_exposed_assets_count"),
        conditional_on="asset_tier_enabled",
        notes=(
            "Evaluates incremental newly exposed assets E_new = E_end \\ E_checkpoint. "
            "Disabled consistently across comparisons when asset data are absent or rejected. "
            "Never converts criticality into hectares or capacity units."
        ),
    ),
    ObjectiveTierSpec(
        tier_index=2,
        name="fire_spread",
        metric_names=("rollout_new_ignited_area_ha",),
        notes="Primary rollout spread delta measured in hectares via actual GridSpec.cell_area_ha.",
    ),
    ObjectiveTierSpec(
        tier_index=3,
        name="containment",
        metric_names=("containment_rank", "containment_time_minutes"),
        notes=(
            "Prefers CONTAINED_WITHIN_HORIZON (rank=0) over NOT_CONTAINED_WITHIN_HORIZON (rank=1), "
            "then smaller discrete containment_time_minutes = t_extinguished - t_checkpoint. "
            "Under CAUSAL_ONLY mode, extinction excludes unrevealed future external ignitions."
        ),
    ),
    ObjectiveTierSpec(
        tier_index=4,
        name="residual_active_fire",
        metric_names=("final_active_burning_area_ha",),
        notes=(
            "End-of-rollout active BURNING area strictly excluding terminal BURNED and "
            "SUPPRESSED cells."
        ),
    ),
    ObjectiveTierSpec(
        tier_index=5,
        name="operational_costs",
        metric_names=("rollout_capacity_consumed_units", "rollout_travel_distance_m"),
        conditional_on="cost_tier_enabled",
        notes=(
            "Operational resource tie-breakers (abstract synthetic capacity units, then "
            "geometric travel distance in metres). Disabled consistently when agent metrics "
            "are unavailable. Fuel consumption remains informational only in Phase 7.2.1."
        ),
    ),
)


@dataclass(frozen=True)
class RolloutMetricRecord:
    """Immutable, provenance-aware metric record extracted from one rollout outcome.

    Scientific notes:
        - `rollout_fuel_consumed_mass_kg` is retained strictly as an informational metric
          because the simulation fuel-consumption rate is uncalibrated.
        - `rollout_new_ignited_area_ha` and `rollout_new_burned_area_ha` overlap for
          cells that both ignite and burn out during the rollout; do not add them.
        - Unavailable asset or agent metrics are represented honestly as `None` (never 0).
        - Under `CAUSAL_ONLY` mode, `CONTAINED_WITHIN_HORIZON` means all currently active
          fire and persisting fronts known to the simulation extinguished within horizon;
          it does not guarantee absence of unrevealed future external ignitions.
    """

    rollout_new_ignited_cells: int
    rollout_new_ignited_area_ha: float
    rollout_new_burned_cells: int
    rollout_new_burned_area_ha: float
    final_active_burning_cells: int
    final_active_burning_area_ha: float
    final_burned_cells: int
    final_suppressed_cells: int
    final_cumulative_affected_cells: int
    final_cumulative_affected_area_ha: float
    rollout_fuel_consumed_mass_kg: float | None
    rollout_capacity_consumed_units: float | None
    rollout_travel_distance_m: float | None
    asset_exposure_status: AssetExposureEvaluationStatus
    asset_tier_enabled: bool
    pre_checkpoint_exposed_asset_ids: tuple[str, ...] | None
    end_exposed_asset_ids: tuple[str, ...] | None
    newly_exposed_asset_ids: tuple[str, ...] | None
    rollout_new_exposed_assets_count: int | None
    rollout_new_exposed_criticality_sum: float | None
    contains_synthetic_assets: bool
    verified_real_world_assets: bool
    containment_status: ContainmentStatus
    containment_time_minutes: float | None
    containment_is_causal_only: bool
    start_step: int
    end_step: int
    start_elapsed_minutes: int
    end_elapsed_minutes: int
    rollout_steps_executed: int
    evaluation_horizon_steps: int
    early_stop_enabled: bool
    completion_reason: CompletionReason
    causal_mode: CausalMode
    grid_cell_area_ha: float
    grid_cell_area_m2: float
    agents_enabled: bool
    cost_tier_enabled: bool
    comparison_context: ComparisonContext
    fuel_metric_informational_only: bool = True
    metric_units: Mapping[str, str] = field(default_factory=lambda: METRIC_UNITS)
    provenance_summary: Mapping[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.comparison_context, ComparisonContext):
            raise TypeError(
                "comparison_context must be ComparisonContext, "
                f"got {type(self.comparison_context).__name__}."
            )
        if not isinstance(self.asset_exposure_status, AssetExposureEvaluationStatus):
            raise TypeError(
                "asset_exposure_status must be AssetExposureEvaluationStatus, "
                f"got {type(self.asset_exposure_status).__name__}."
            )
        if not isinstance(self.containment_status, ContainmentStatus):
            raise TypeError(
                f"containment_status must be ContainmentStatus, got {type(self.containment_status).__name__}."
            )
        if not isinstance(self.completion_reason, CompletionReason):
            raise TypeError(
                f"completion_reason must be CompletionReason, got {type(self.completion_reason).__name__}."
            )
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError(
                f"causal_mode must be CausalMode, got {type(self.causal_mode).__name__}."
            )
        for bname in (
            "asset_tier_enabled",
            "contains_synthetic_assets",
            "verified_real_world_assets",
            "containment_is_causal_only",
            "early_stop_enabled",
            "agents_enabled",
            "cost_tier_enabled",
            "fuel_metric_informational_only",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"{bname} must be bool, got {type(getattr(self, bname)).__name__}.")

        for iname in (
            "rollout_new_ignited_cells",
            "rollout_new_burned_cells",
            "final_active_burning_cells",
            "final_burned_cells",
            "final_suppressed_cells",
            "final_cumulative_affected_cells",
            "start_step",
            "end_step",
            "start_elapsed_minutes",
            "end_elapsed_minutes",
            "rollout_steps_executed",
            "evaluation_horizon_steps",
        ):
            val = require_non_negative_int(getattr(self, iname), iname)
            object.__setattr__(self, iname, val)

        for fname in (
            "rollout_new_ignited_area_ha",
            "rollout_new_burned_area_ha",
            "final_active_burning_area_ha",
            "final_cumulative_affected_area_ha",
            "grid_cell_area_ha",
            "grid_cell_area_m2",
        ):
            val = require_finite_non_negative_float(getattr(self, fname), fname)
            object.__setattr__(self, fname, val)

        if self.grid_cell_area_ha <= 0.0 or self.grid_cell_area_m2 <= 0.0:
            raise ValueError("grid_cell_area_ha and grid_cell_area_m2 must be strictly > 0.")

        for opt_fname in (
            "rollout_fuel_consumed_mass_kg",
            "rollout_capacity_consumed_units",
            "rollout_travel_distance_m",
            "rollout_new_exposed_criticality_sum",
            "containment_time_minutes",
        ):
            val = require_finite_non_negative_float(
                getattr(self, opt_fname), opt_fname, allow_none=True
            )
            object.__setattr__(self, opt_fname, val)

        opt_exp_cnt = require_non_negative_int(
            self.rollout_new_exposed_assets_count,
            "rollout_new_exposed_assets_count",
            allow_none=True,
        )
        object.__setattr__(self, "rollout_new_exposed_assets_count", opt_exp_cnt)

        if self.end_step < self.start_step:
            raise ValueError(f"end_step ({self.end_step}) < start_step ({self.start_step}).")
        if self.end_elapsed_minutes < self.start_elapsed_minutes:
            raise ValueError(
                f"end_elapsed_minutes ({self.end_elapsed_minutes}) < "
                f"start_elapsed_minutes ({self.start_elapsed_minutes})."
            )
        if self.evaluation_horizon_steps < self.rollout_steps_executed:
            raise ValueError(
                f"evaluation_horizon_steps ({self.evaluation_horizon_steps}) < "
                f"rollout_steps_executed ({self.rollout_steps_executed})."
            )

        # Comparison-context consistency invariants.
        ctx = self.comparison_context
        if (
            ctx.start_step != self.start_step
            or ctx.evaluation_horizon_steps != self.evaluation_horizon_steps
            or ctx.causal_mode != self.causal_mode
        ):
            raise ValueError(
                "comparison_context does not match record (start_step, "
                "evaluation_horizon_steps, causal_mode)."
            )
        if self.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE:
            if ctx.asset_catalogue_digest is not None:
                raise ValueError(
                    "comparison_context.asset_catalogue_digest must be None when "
                    "asset_exposure_status is ASSET_EXPOSURE_DATA_UNAVAILABLE."
                )
        else:
            if ctx.asset_catalogue_digest is None:
                raise ValueError(
                    "comparison_context.asset_catalogue_digest must be populated when "
                    f"asset_exposure_status is {self.asset_exposure_status.value}."
                )

        expected_affected = (
            self.final_active_burning_cells + self.final_burned_cells + self.final_suppressed_cells
        )
        if self.final_cumulative_affected_cells != expected_affected:
            raise ValueError(
                f"final_cumulative_affected_cells ({self.final_cumulative_affected_cells}) != "
                f"burning+burned+suppressed ({expected_affected})."
            )

        # Containment cross-field invariants.
        if self.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON:
            if self.rollout_steps_executed <= 0:
                raise ValueError(
                    "Zero-step rollout cannot be classified as CONTAINED_WITHIN_HORIZON."
                )
            if not self.early_stop_enabled:
                raise ValueError(
                    "CONTAINED_WITHIN_HORIZON requires early_stop_enabled=True."
                )
            if self.containment_time_minutes is None:
                raise ValueError(
                    "CONTAINED_WITHIN_HORIZON requires non-None containment_time_minutes."
                )
        else:
            if self.containment_time_minutes is not None:
                raise ValueError(
                    f"containment_time_minutes must be None when status is "
                    f"{self.containment_status.value}, got {self.containment_time_minutes}."
                )
        if self.containment_status == ContainmentStatus.NO_ROLLOUT_EXECUTED:
            if self.rollout_steps_executed != 0:
                raise ValueError(
                    "NO_ROLLOUT_EXECUTED requires rollout_steps_executed == 0."
                )

        # Asset-exposure cross-field invariants.
        if self.asset_exposure_status in (
            AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE,
            AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED,
        ):
            if self.asset_tier_enabled:
                raise ValueError(
                    f"asset_tier_enabled must be False when status is {self.asset_exposure_status.value}."
                )
            if (
                self.rollout_new_exposed_assets_count is not None
                or self.rollout_new_exposed_criticality_sum is not None
                or self.newly_exposed_asset_ids is not None
            ):
                raise ValueError(
                    f"Asset exposure counts/criticality must be None when status is "
                    f"{self.asset_exposure_status.value}."
                )
            if self.verified_real_world_assets:
                raise ValueError(
                    f"verified_real_world_assets must be False when status is "
                    f"{self.asset_exposure_status.value}."
                )
        else:
            if (
                self.pre_checkpoint_exposed_asset_ids is None
                or self.end_exposed_asset_ids is None
                or self.newly_exposed_asset_ids is None
                or self.rollout_new_exposed_assets_count is None
                or self.rollout_new_exposed_criticality_sum is None
            ):
                raise ValueError(
                    f"Asset exposure fields must all be populated when status is "
                    f"{self.asset_exposure_status.value}."
                )
            pre_t = tuple(sorted(self.pre_checkpoint_exposed_asset_ids))
            end_t = tuple(sorted(self.end_exposed_asset_ids))
            new_t = tuple(sorted(self.newly_exposed_asset_ids))
            object.__setattr__(self, "pre_checkpoint_exposed_asset_ids", pre_t)
            object.__setattr__(self, "end_exposed_asset_ids", end_t)
            object.__setattr__(self, "newly_exposed_asset_ids", new_t)
            if len(new_t) != self.rollout_new_exposed_assets_count:
                raise ValueError(
                    f"rollout_new_exposed_assets_count ({self.rollout_new_exposed_assets_count}) != "
                    f"len(newly_exposed_asset_ids) ({len(new_t)})."
                )
            if self.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC:
                if not self.contains_synthetic_assets or self.verified_real_world_assets:
                    raise ValueError(
                        "ASSET_EXPOSURE_SYNTHETIC requires contains_synthetic_assets=True and "
                        "verified_real_world_assets=False."
                    )

        if self.cost_tier_enabled:
            if (
                self.rollout_capacity_consumed_units is None
                or self.rollout_travel_distance_m is None
            ):
                raise ValueError(
                    "cost_tier_enabled=True requires non-None capacity and travel-distance metrics."
                )

        if self.pre_checkpoint_exposed_asset_ids is not None:
            object.__setattr__(
                self,
                "pre_checkpoint_exposed_asset_ids",
                tuple(sorted(self.pre_checkpoint_exposed_asset_ids)),
            )
        if self.end_exposed_asset_ids is not None:
            object.__setattr__(
                self, "end_exposed_asset_ids", tuple(sorted(self.end_exposed_asset_ids))
            )
        if self.newly_exposed_asset_ids is not None:
            object.__setattr__(
                self, "newly_exposed_asset_ids", tuple(sorted(self.newly_exposed_asset_ids))
            )

        object.__setattr__(self, "metric_units", freeze_nested(dict(self.metric_units)))
        object.__setattr__(
            self, "provenance_summary", freeze_nested(dict(self.provenance_summary))
        )
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))

    @property
    def is_comparable_for_ranking(self) -> bool:
        """True iff containment status supports strict lexicographic comparison."""
        return self.containment_status in (
            ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
        )


@dataclass(frozen=True)
class LexicographicObjectiveKey:
    """Transparent, weight-free 5-tier lexicographic minimization key.

    No weights or unit conversions exist between asset criticality, hectares,
    containment time, capacity units, and travel distance. Fuel consumption is
    intentionally excluded (informational only in Phase 7.2.1).

    Stored numeric fields retain exact unrounded float64 values. Transitive
    tolerance-based ordering is applied strictly at comparison time via
    `as_comparison_tuple(float_tol=...)` using `canonical_quantize_float`.
    """

    asset_tier_enabled: bool
    cost_tier_enabled: bool
    newly_exposed_criticality_sum: float | None
    newly_exposed_assets_count: int | None
    rollout_new_ignited_area_ha: float
    containment_status: ContainmentStatus
    containment_rank: int
    containment_time_minutes: float | None
    final_active_burning_area_ha: float
    rollout_capacity_consumed_units: float | None
    rollout_travel_distance_m: float | None
    evaluation_horizon_steps: int
    start_step: int
    causal_mode: CausalMode
    grid_cell_area_ha: float
    comparison_context: ComparisonContext
    tiers: tuple[ObjectiveTierSpec, ...] = LEXICOGRAPHIC_OBJECTIVE_TIERS

    def __post_init__(self) -> None:
        if not isinstance(self.comparison_context, ComparisonContext):
            raise TypeError(
                "comparison_context must be ComparisonContext, "
                f"got {type(self.comparison_context).__name__}."
            )
        if not isinstance(self.asset_tier_enabled, bool) or not isinstance(
            self.cost_tier_enabled, bool
        ):
            raise TypeError("asset_tier_enabled and cost_tier_enabled must be bool.")
        if not isinstance(self.containment_status, ContainmentStatus):
            raise TypeError("containment_status must be ContainmentStatus.")
        if self.containment_status not in (
            ContainmentStatus.CONTAINED_WITHIN_HORIZON,
            ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
        ):
            raise ValueError(
                f"Cannot construct rankable LexicographicObjectiveKey for status "
                f"{self.containment_status.value}."
            )
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError("causal_mode must be CausalMode.")

        object.__setattr__(
            self,
            "rollout_new_ignited_area_ha",
            require_finite_non_negative_float(
                self.rollout_new_ignited_area_ha, "rollout_new_ignited_area_ha"
            ),
        )
        object.__setattr__(
            self,
            "final_active_burning_area_ha",
            require_finite_non_negative_float(
                self.final_active_burning_area_ha, "final_active_burning_area_ha"
            ),
        )
        object.__setattr__(
            self,
            "grid_cell_area_ha",
            require_finite_non_negative_float(self.grid_cell_area_ha, "grid_cell_area_ha"),
        )
        if self.grid_cell_area_ha <= 0.0:
            raise ValueError("grid_cell_area_ha must be > 0.")

        object.__setattr__(
            self,
            "evaluation_horizon_steps",
            require_non_negative_int(self.evaluation_horizon_steps, "evaluation_horizon_steps"),
        )
        object.__setattr__(
            self, "start_step", require_non_negative_int(self.start_step, "start_step")
        )

        ctx = self.comparison_context
        if (
            ctx.start_step != self.start_step
            or ctx.evaluation_horizon_steps != self.evaluation_horizon_steps
            or ctx.causal_mode != self.causal_mode
        ):
            raise ValueError(
                "comparison_context does not match objective key (start_step, "
                "evaluation_horizon_steps, causal_mode)."
            )

        expected_rank = (
            0 if self.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON else 1
        )
        cr = require_non_negative_int(self.containment_rank, "containment_rank")
        if cr != expected_rank:
            raise ValueError(
                f"containment_rank ({cr}) inconsistent with status {self.containment_status.value} "
                f"(expected {expected_rank})."
            )
        object.__setattr__(self, "containment_rank", cr)

        ct = require_finite_non_negative_float(
            self.containment_time_minutes, "containment_time_minutes", allow_none=True
        )
        if cr == 0 and ct is None:
            raise ValueError("CONTAINED_WITHIN_HORIZON key requires finite containment_time_minutes.")
        if cr == 1 and ct is not None:
            raise ValueError("NOT_CONTAINED_WITHIN_HORIZON key requires containment_time_minutes=None.")
        object.__setattr__(self, "containment_time_minutes", ct)

        if self.asset_tier_enabled:
            crit = require_finite_non_negative_float(
                self.newly_exposed_criticality_sum, "newly_exposed_criticality_sum"
            )
            acnt = require_non_negative_int(
                self.newly_exposed_assets_count, "newly_exposed_assets_count"
            )
            object.__setattr__(self, "newly_exposed_criticality_sum", crit)
            object.__setattr__(self, "newly_exposed_assets_count", acnt)
        else:
            if (
                self.newly_exposed_criticality_sum is not None
                or self.newly_exposed_assets_count is not None
            ):
                raise ValueError(
                    "Disabled asset tier requires None for asset criticality and count."
                )

        if self.cost_tier_enabled:
            cap = require_finite_non_negative_float(
                self.rollout_capacity_consumed_units, "rollout_capacity_consumed_units"
            )
            dist = require_finite_non_negative_float(
                self.rollout_travel_distance_m, "rollout_travel_distance_m"
            )
            object.__setattr__(self, "rollout_capacity_consumed_units", cap)
            object.__setattr__(self, "rollout_travel_distance_m", dist)
        else:
            if (
                self.rollout_capacity_consumed_units is not None
                or self.rollout_travel_distance_m is not None
            ):
                raise ValueError(
                    "Disabled cost tier requires None for capacity and travel distance."
                )

        object.__setattr__(self, "tiers", tuple(self.tiers))

    def as_comparison_tuple(self, *, float_tol: float | None = None) -> tuple[Any, ...]:
        """Return a deterministic, strictly transitive minimization tuple (no weights).

        Args:
            float_tol: When `None` or `0.0`, uses exact unrounded IEEE-754 binary64
                values. When `> 0.0`, maps continuous fields canonically via
                `canonical_quantize_float(x, float_tol)` (`round(x / float_tol)`).
                Stored fields on this object are never modified.
        """
        q = 0.0 if float_tol is None else require_finite_non_negative_float(float_tol, "float_tol")
        assert q is not None

        def _qf(v: float) -> int | float:
            return canonical_quantize_float(v, q)

        tier1: tuple[int | float, int] = (
            (
                _qf(float(self.newly_exposed_criticality_sum)),  # type: ignore[arg-type]
                int(self.newly_exposed_assets_count),  # type: ignore[arg-type]
            )
            if self.asset_tier_enabled
            else (0, 0)
        )
        tier3: tuple[int, int | float] = (
            (0, _qf(float(self.containment_time_minutes)))  # type: ignore[arg-type]
            if self.containment_rank == 0
            else (1, 0 if q > 0.0 else math.inf)
        )
        tier5: tuple[int | float, int | float] = (
            (
                _qf(float(self.rollout_capacity_consumed_units)),  # type: ignore[arg-type]
                _qf(float(self.rollout_travel_distance_m)),  # type: ignore[arg-type]
            )
            if self.cost_tier_enabled
            else (0, 0)
        )
        return (
            tier1,
            _qf(float(self.rollout_new_ignited_area_ha)),
            tier3,
            _qf(float(self.final_active_burning_area_ha)),
            tier5,
        )


# ---------------------------------------------------------------------------
# Phase 7.2.2 — Candidate-generation immutable contracts (no rollout outcomes)
# ---------------------------------------------------------------------------

GENERATION_STATUS_BOUNDED: str = "BEST_CANDIDATES_FROM_BOUNDED_GENERATION"
GENERATION_STATUS_EXACT_ON_SELECTED: str = "EXACT_ENUMERATION_ON_SELECTED_TARGETS"
GENERATION_STATUS_TRIVIAL: str = "TRIVIAL_ANCHORS_ONLY"
ASSET_THREATENED_TARGET_PRUNED_WARNING: str = "ASSET_THREATENED_TARGET_PRUNED_BY_BUDGET"


class CandidateSearchMode(str, Enum):
    """Search strategy executed by bounded deterministic candidate generation."""

    EXACT_ENUMERATION = "EXACT_ENUMERATION"
    BOUNDED_HEURISTIC_BEAM = "BOUNDED_HEURISTIC_BEAM"
    TRIVIAL_EMPTY_ONLY = "TRIVIAL_EMPTY_ONLY"


class CandidateCategory(str, Enum):
    """Origin/strategy category of a generated feasible first-step DispatchPlan."""

    ANCHOR_NO_NEW_DISPATCH = "ANCHOR_NO_NEW_DISPATCH"
    ANCHOR_NEAREST_FEASIBLE = "ANCHOR_NEAREST_FEASIBLE"
    EXACT_ENUMERATED = "EXACT_ENUMERATED"
    HEURISTIC_BEAM = "HEURISTIC_BEAM"
    GREEDY_PRIORITY_VARIANT = "GREEDY_PRIORITY_VARIANT"
    RESERVE_HOLD_IDLE_VARIANT = "RESERVE_HOLD_IDLE_VARIANT"
    COOPERATIVE_COALITION = "COOPERATIVE_COALITION"
    ALTERNATIVE_ENGAGEMENT_CELL = "ALTERNATIVE_ENGAGEMENT_CELL"


@dataclass(frozen=True)
class CandidateGenConfig:
    """Bounded resource-limit and heuristic configuration for Phase 7.2.2 generation.

    Note: All limits and heuristic coefficients govern deterministic candidate
    generation ONLY; they are resource bounds and uncalibrated search heuristics,
    NOT scientific constants or rollout objective weights.
    """

    max_targets: int = 6
    max_candidates: int = 16
    beam_width: int = 6
    max_engagement_cells_per_pair: int = 2
    exact_enum_cap: int = 256
    enable_cooperative_assignments: bool = True
    enable_hold_idle_variants: bool = True
    enable_alternative_engagement_variants: bool = True
    enable_greedy_priority_variants: bool = True
    allow_effective_cap_expansion_for_anchors: bool = False
    forbid_synthetic_assets: bool = False
    heuristic_travel_eta_penalty: float = 0.05
    heuristic_capacity_penalty: float = 0.005
    heuristic_asset_threat_bonus: float = 2.0
    heuristic_frontier_neighbor_bonus: float = 1.0
    heuristic_cooperative_completion_bonus: float = 4.0
    max_expansions_per_beam_state: int = 8
    max_coalitions_per_target: int = 4
    max_variants_per_tactical_assignment: int = 2

    def __post_init__(self) -> None:
        for iname in (
            "max_targets",
            "max_candidates",
            "beam_width",
            "max_engagement_cells_per_pair",
            "exact_enum_cap",
            "max_expansions_per_beam_state",
            "max_coalitions_per_target",
            "max_variants_per_tactical_assignment",
        ):
            val = require_non_negative_int(getattr(self, iname), iname)
            assert val is not None
            if val < 1:
                raise ValueError(f"CandidateGenConfig.{iname} must be >= 1, got {val}.")
            object.__setattr__(self, iname, val)

        for bname in (
            "enable_cooperative_assignments",
            "enable_hold_idle_variants",
            "enable_alternative_engagement_variants",
            "enable_greedy_priority_variants",
            "allow_effective_cap_expansion_for_anchors",
            "forbid_synthetic_assets",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(
                    f"CandidateGenConfig.{bname} must be bool, got {type(getattr(self, bname)).__name__}."
                )

        for fname in (
            "heuristic_travel_eta_penalty",
            "heuristic_capacity_penalty",
            "heuristic_asset_threat_bonus",
            "heuristic_frontier_neighbor_bonus",
            "heuristic_cooperative_completion_bonus",
        ):
            val = require_finite_non_negative_float(getattr(self, fname), fname)
            object.__setattr__(self, fname, val)


CandidateSignature = tuple[
    tuple[str, tuple[int, int], tuple[int, int], tuple[tuple[int, int], ...]], ...
]
TacticalSignature = tuple[tuple[str, tuple[int, int]], ...]


@dataclass(frozen=True)
class CandidatePlanSpec:
    """Immutable validated first-step dispatch candidate (NOT evaluated or optimal)."""

    candidate_id: str
    canonical_signature: CandidateSignature
    dispatch_plan: DispatchPlan
    generation_method: str
    category: CandidateCategory
    secondary_categories: tuple[CandidateCategory, ...]
    is_mandatory_anchor: bool
    validation_status: str
    assignments: tuple[tuple[str, tuple[int, int], tuple[int, int]], ...]
    route_summaries: Mapping[str, Mapping[str, Any]]
    heuristic_score: float | None
    tactical_signature: TacticalSignature = ()
    warnings: tuple[str, ...] = ()
    provenance_context: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("CandidatePlanSpec.candidate_id must be non-empty.")
        if not isinstance(self.dispatch_plan, DispatchPlan):
            raise TypeError(
                f"dispatch_plan must be DispatchPlan, got {type(self.dispatch_plan).__name__}."
            )
        if not isinstance(self.category, CandidateCategory):
            raise TypeError(
                f"category must be CandidateCategory, got {type(self.category).__name__}."
            )
        if not isinstance(self.is_mandatory_anchor, bool):
            raise TypeError("is_mandatory_anchor must be bool.")
        if not isinstance(self.generation_method, str) or not self.generation_method.strip():
            raise ValueError("generation_method must be non-empty.")
        if self.validation_status != "VALIDATED_BY_CONTROLLER":
            raise ValueError(
                f"CandidatePlanSpec.validation_status must be 'VALIDATED_BY_CONTROLLER', "
                f"got {self.validation_status!r}."
            )
        if self.heuristic_score is not None:
            if isinstance(self.heuristic_score, (bool, np.bool_)):
                raise TypeError("heuristic_score must be numeric or None, not bool.")
            fv = float(self.heuristic_score)
            if not math.isfinite(fv):
                raise ValueError(f"heuristic_score must be finite, got {self.heuristic_score!r}.")
            object.__setattr__(self, "heuristic_score", fv)

        sec = tuple(sorted(set(self.secondary_categories), key=lambda c: c.value))
        object.__setattr__(self, "secondary_categories", sec)
        assigns = tuple(self.assignments)
        object.__setattr__(self, "assignments", assigns)
        if not self.tactical_signature and assigns:
            tac = tuple(sorted((u, fc) for u, fc, _ in assigns))
        else:
            tac = tuple(sorted((u, fc) for u, fc in self.tactical_signature))
        object.__setattr__(self, "tactical_signature", tac)
        object.__setattr__(self, "route_summaries", freeze_nested(dict(self.route_summaries)))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(
            self, "provenance_context", freeze_nested(dict(self.provenance_context))
        )


@dataclass(frozen=True)
class RejectedCandidateRecord:
    """Diagnostic record for a generated plan rejected by authoritative validation."""

    canonical_signature: CandidateSignature
    generation_method: str
    reason: str


@dataclass(frozen=True)
class CandidateGenerationResult:
    """Immutable bounded set of feasible first-step dispatch plans + diagnostics.

    Distinguishes feasible candidate generation from simulation-based evaluation:
    NO candidate in this result is claimed to be optimal.
    """

    candidates: tuple[CandidatePlanSpec, ...]
    mandatory_anchor_ids: Mapping[str, str]
    eligible_unit_ids: tuple[str, ...]
    ineligible_unit_reasons: Mapping[str, str]
    total_burning_targets: int
    selected_targets: tuple[tuple[int, int], ...]
    effective_target_count: int
    target_pruning_applied: bool
    reachable_unit_target_pairs: int
    cartesian_action_space_size: int
    considered_actions_count: int
    rejected_plans_count: int
    rejected_plans: tuple[RejectedCandidateRecord, ...]
    deduplicated_plans_count: int
    search_mode: CandidateSearchMode
    search_result_label: str
    truncated: bool
    effective_max_candidates: int
    checkpoint_digest: str
    grid_identity: str
    asset_catalogue_digest: str | None
    asset_provenance_kind: str
    generation_runtime_ms: float
    full_checkpoint_state_digest: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.search_mode, CandidateSearchMode):
            raise TypeError(
                f"search_mode must be CandidateSearchMode, got {type(self.search_mode).__name__}."
            )
        if not isinstance(self.target_pruning_applied, bool) or not isinstance(
            self.truncated, bool
        ):
            raise TypeError("target_pruning_applied and truncated must be bool.")

        for iname in (
            "total_burning_targets",
            "effective_target_count",
            "reachable_unit_target_pairs",
            "cartesian_action_space_size",
            "considered_actions_count",
            "rejected_plans_count",
            "deduplicated_plans_count",
            "effective_max_candidates",
        ):
            object.__setattr__(self, iname, require_non_negative_int(getattr(self, iname), iname))

        object.__setattr__(
            self,
            "generation_runtime_ms",
            require_finite_non_negative_float(self.generation_runtime_ms, "generation_runtime_ms"),
        )

        cands = tuple(self.candidates)
        if len(cands) > self.effective_max_candidates:
            raise ValueError(
                f"Generated candidate count ({len(cands)}) exceeds "
                f"effective_max_candidates ({self.effective_max_candidates})."
            )
        seen_ids: set[str] = set()
        seen_sigs: set[CandidateSignature] = set()
        for c in cands:
            if c.candidate_id in seen_ids:
                raise ValueError(f"Duplicate candidate_id emitted: {c.candidate_id!r}.")
            if c.canonical_signature in seen_sigs:
                raise ValueError("Duplicate canonical_signature emitted in candidates.")
            seen_ids.add(c.candidate_id)
            seen_sigs.add(c.canonical_signature)

        if self.effective_target_count != len(self.selected_targets):
            raise ValueError(
                f"effective_target_count ({self.effective_target_count}) != "
                f"len(selected_targets) ({len(self.selected_targets)})."
            )

        object.__setattr__(self, "candidates", cands)
        object.__setattr__(
            self, "mandatory_anchor_ids", freeze_nested(dict(self.mandatory_anchor_ids))
        )
        object.__setattr__(self, "eligible_unit_ids", tuple(self.eligible_unit_ids))
        object.__setattr__(
            self, "ineligible_unit_reasons", freeze_nested(dict(self.ineligible_unit_reasons))
        )
        object.__setattr__(self, "selected_targets", tuple(self.selected_targets))
        object.__setattr__(self, "rejected_plans", tuple(self.rejected_plans))
        object.__setattr__(self, "diagnostics", freeze_nested(dict(self.diagnostics)))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))


# ---------------------------------------------------------------------------
# Phase 7.2.3.1 — Counterfactual evaluation immutable contracts (no ranking)
# ---------------------------------------------------------------------------


class CandidateEvaluationStatus(str, Enum):
    """Explicit evaluation lifecycle status for one candidate dispatch plan."""

    EVALUATED = "EVALUATED"
    REJECTED_INFEASIBLE = "REJECTED_INFEASIBLE"
    EVALUATION_ERROR = "EVALUATION_ERROR"
    NOT_EVALUATED_BUDGET = "NOT_EVALUATED_BUDGET"
    INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True)
class EvaluationConfig:
    """Validated engineering configuration for Phase 7.2.3.1 counterfactual evaluation.

    Note: All horizon, replication, and budget parameters are engineering controls,
    NOT scientific constants.
    """

    rollout_horizon_steps: int = 12
    follow_on_dispatch_config: DispatchConfig | None = None
    causal_mode: CausalMode = CausalMode.CAUSAL_ONLY
    require_step_indexed_crn: bool = True
    rollout_seeds: tuple[int, ...] | None = None
    max_total_rollout_calls: int = 48
    max_wall_time_seconds: float = 30.0
    collect_snapshots: bool = False
    collect_events: bool = False
    retain_history: bool = False
    forbid_synthetic_assets: bool = False
    raise_on_rejected_assets: bool = True
    stop_on_mandatory_baseline_failure: bool = True
    require_matching_generation_assets: bool = False

    def __post_init__(self) -> None:
        h = require_non_negative_int(self.rollout_horizon_steps, "rollout_horizon_steps")
        assert h is not None
        if h < 1:
            raise ValueError(f"EvaluationConfig.rollout_horizon_steps must be >= 1, got {h}.")
        object.__setattr__(self, "rollout_horizon_steps", h)

        max_calls = require_non_negative_int(
            self.max_total_rollout_calls, "max_total_rollout_calls"
        )
        assert max_calls is not None
        if max_calls < 1:
            raise ValueError(
                f"EvaluationConfig.max_total_rollout_calls must be >= 1, got {max_calls}."
            )
        object.__setattr__(self, "max_total_rollout_calls", max_calls)

        wt = require_finite_non_negative_float(
            self.max_wall_time_seconds, "max_wall_time_seconds"
        )
        assert wt is not None
        if wt <= 0.0:
            raise ValueError(
                f"EvaluationConfig.max_wall_time_seconds must be strictly > 0, got {wt}."
            )
        object.__setattr__(self, "max_wall_time_seconds", wt)

        if self.follow_on_dispatch_config is not None and not isinstance(
            self.follow_on_dispatch_config, DispatchConfig
        ):
            raise TypeError(
                "follow_on_dispatch_config must be DispatchConfig or None, "
                f"got {type(self.follow_on_dispatch_config).__name__}."
            )
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError(
                f"causal_mode must be CausalMode, got {type(self.causal_mode).__name__}."
            )
        if self.causal_mode != CausalMode.CAUSAL_ONLY:
            raise ValueError(
                "Phase 7.2.3.1 counterfactual evaluation requires causal_mode=CAUSAL_ONLY "
                f"(got {self.causal_mode.value})."
            )

        for bname in (
            "require_step_indexed_crn",
            "collect_snapshots",
            "collect_events",
            "retain_history",
            "forbid_synthetic_assets",
            "raise_on_rejected_assets",
            "stop_on_mandatory_baseline_failure",
            "require_matching_generation_assets",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(
                    f"EvaluationConfig.{bname} must be bool, "
                    f"got {type(getattr(self, bname)).__name__}."
                )

        if self.retain_history and not (self.collect_snapshots or self.collect_events):
            raise ValueError(
                "EvaluationConfig.retain_history=True requires collect_snapshots=True "
                "or collect_events=True."
            )

        if self.rollout_seeds is not None:
            if isinstance(self.rollout_seeds, (str, bytes)):
                raise TypeError("rollout_seeds must be a tuple of non-negative ints, not str/bytes.")
            seed_tuple = tuple(self.rollout_seeds)
            if not seed_tuple:
                raise ValueError("EvaluationConfig.rollout_seeds cannot be empty when supplied.")
            normalized_seeds: list[int] = []
            seen: set[int] = set()
            for s in seed_tuple:
                sv = require_non_negative_int(s, "rollout_seeds[]")
                assert sv is not None
                if sv in seen:
                    raise ValueError(
                        f"Duplicate seed {sv} in EvaluationConfig.rollout_seeds."
                    )
                seen.add(sv)
                normalized_seeds.append(sv)
            object.__setattr__(self, "rollout_seeds", tuple(normalized_seeds))


@dataclass(frozen=True)
class DecisionContextIdentity:
    """Collision-resistant full decision-boundary identity for counterfactual comparisons.

    Unlike legacy `SimulationCheckpoint.checkpoint_digest` alone, this record binds
    comparisons to `full_checkpoint_state_digest` (covering controller unit states,
    assignments, capacities, cooldowns, suppression effort, prepared pre-dispatch maps,
    spread-model dynamic attributes including `_edge_progress` and `_arrival_time`,
    RNG state, config, and pending ignitions) plus dataset, grid, asset, follow-on
    policy, horizon, CRN mode, seeds, and objective schema version.
    """

    legacy_checkpoint_digest: str
    full_checkpoint_state_digest: str
    dataset_identity: str
    grid_identity: str
    asset_catalogue_digest: str | None
    asset_provenance_kind: str
    forbid_synthetic_assets: bool
    start_step: int
    rollout_horizon_steps: int
    causal_mode: CausalMode
    step_indexed_crn: bool
    spread_model_name: str
    follow_on_policy_name: str
    follow_on_dispatch_digest: str
    rollout_seeds: tuple[int | None, ...]
    objective_schema_version: str = OBJECTIVE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for sname in (
            "legacy_checkpoint_digest",
            "full_checkpoint_state_digest",
            "dataset_identity",
            "grid_identity",
            "asset_provenance_kind",
            "spread_model_name",
            "follow_on_policy_name",
            "follow_on_dispatch_digest",
            "objective_schema_version",
        ):
            val = getattr(self, sname)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"DecisionContextIdentity.{sname} must be a non-empty string.")
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError("DecisionContextIdentity.causal_mode must be CausalMode.")
        if not isinstance(self.forbid_synthetic_assets, bool) or not isinstance(
            self.step_indexed_crn, bool
        ):
            raise TypeError("forbid_synthetic_assets and step_indexed_crn must be bool.")
        object.__setattr__(
            self, "start_step", require_non_negative_int(self.start_step, "start_step")
        )
        h = require_non_negative_int(self.rollout_horizon_steps, "rollout_horizon_steps")
        assert h is not None
        if h < 1:
            raise ValueError("DecisionContextIdentity.rollout_horizon_steps must be >= 1.")
        object.__setattr__(self, "rollout_horizon_steps", h)
        object.__setattr__(self, "rollout_seeds", tuple(self.rollout_seeds))

    @property
    def decision_context_id(self) -> str:
        """Deterministic SHA-256 identity digest covering the entire comparison boundary."""
        payload = "|".join(
            [
                self.objective_schema_version,
                self.legacy_checkpoint_digest,
                self.full_checkpoint_state_digest,
                self.dataset_identity,
                self.grid_identity,
                self.asset_catalogue_digest or "NONE",
                self.asset_provenance_kind,
                str(int(self.forbid_synthetic_assets)),
                str(self.start_step),
                str(self.rollout_horizon_steps),
                self.causal_mode.value,
                str(int(self.step_indexed_crn)),
                self.spread_model_name,
                self.follow_on_policy_name,
                self.follow_on_dispatch_digest,
                ",".join("NONE" if s is None else str(s) for s in self.rollout_seeds),
            ]
        )
        return f"dctx_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


@dataclass(frozen=True)
class ReplicationEvaluationRecord:
    """Immutable result for a single isolated rollout replication."""

    replication_index: int
    rollout_seed: int | None
    effective_crn_seed: int | None
    outcome: RolloutOutcome
    metrics: RolloutMetricRecord
    comparison_context: ComparisonContext
    wall_time_ms: float
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "replication_index",
            require_non_negative_int(self.replication_index, "replication_index"),
        )
        if self.rollout_seed is not None:
            object.__setattr__(
                self, "rollout_seed", require_non_negative_int(self.rollout_seed, "rollout_seed")
            )
        if self.effective_crn_seed is not None:
            object.__setattr__(
                self,
                "effective_crn_seed",
                require_non_negative_int(self.effective_crn_seed, "effective_crn_seed"),
            )
        object.__setattr__(
            self,
            "wall_time_ms",
            require_finite_non_negative_float(self.wall_time_ms, "wall_time_ms"),
        )
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))


@dataclass(frozen=True)
class CandidateEvaluationRecord:
    """Immutable evaluation record for one candidate plan (replications kept uncollapsed)."""

    candidate_id: str
    canonical_signature: CandidateSignature
    tactical_signature: TacticalSignature
    category: CandidateCategory
    secondary_categories: tuple[CandidateCategory, ...]
    is_mandatory_anchor: bool
    mandatory_anchor_roles: tuple[str, ...]
    status: CandidateEvaluationStatus
    requested_horizon_steps: int
    executed_steps_per_replication: tuple[int, ...]
    rollout_replication_seeds: tuple[int | None, ...]
    replications: tuple[ReplicationEvaluationRecord, ...]
    elapsed_wall_time_ms: float
    error_type: str | None = None
    error_message: str | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("CandidateEvaluationRecord.candidate_id must be non-empty.")
        if not isinstance(self.category, CandidateCategory):
            raise TypeError("CandidateEvaluationRecord.category must be CandidateCategory.")
        if not isinstance(self.status, CandidateEvaluationStatus):
            raise TypeError(
                "CandidateEvaluationRecord.status must be CandidateEvaluationStatus."
            )
        if not isinstance(self.is_mandatory_anchor, bool):
            raise TypeError("is_mandatory_anchor must be bool.")
        h = require_non_negative_int(self.requested_horizon_steps, "requested_horizon_steps")
        assert h is not None
        if h < 1:
            raise ValueError("requested_horizon_steps must be >= 1.")
        object.__setattr__(self, "requested_horizon_steps", h)
        object.__setattr__(
            self,
            "elapsed_wall_time_ms",
            require_finite_non_negative_float(self.elapsed_wall_time_ms, "elapsed_wall_time_ms"),
        )
        reps = tuple(self.replications)
        if self.status in (
            CandidateEvaluationStatus.REJECTED_INFEASIBLE,
            CandidateEvaluationStatus.EVALUATION_ERROR,
            CandidateEvaluationStatus.NOT_EVALUATED_BUDGET,
        ) and reps:
            raise ValueError(
                f"Status {self.status.value} must not carry fabricated replication metrics."
            )
        object.__setattr__(self, "secondary_categories", tuple(self.secondary_categories))
        object.__setattr__(self, "mandatory_anchor_roles", tuple(sorted(set(self.mandatory_anchor_roles))))
        object.__setattr__(
            self, "executed_steps_per_replication", tuple(int(s) for s in self.executed_steps_per_replication)
        )
        object.__setattr__(
            self, "rollout_replication_seeds", tuple(self.rollout_replication_seeds)
        )
        object.__setattr__(self, "replications", reps)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))


@dataclass(frozen=True)
class EvaluationBatchResult:
    """Immutable auditable batch of counterfactual evaluations (no ranking/winner yet)."""

    decision_context: DecisionContextIdentity
    records: tuple[CandidateEvaluationRecord, ...]
    mandatory_anchor_status: Mapping[str, CandidateEvaluationStatus]
    mandatory_anchor_candidate_ids: Mapping[str, str]
    follow_on_policy_name: str
    spread_model_name: str
    spread_model_crn_mode: str
    requested_horizon_steps: int
    total_candidates_input: int
    evaluated_candidates_count: int
    incomplete_candidates_count: int
    skipped_budget_candidates_count: int
    failed_candidates_count: int
    rejected_candidates_count: int
    total_rollout_calls_executed: int
    max_total_rollout_calls: int
    total_wall_time_ms: float
    max_wall_time_seconds: float
    budget_truncated: bool
    batch_complete: bool
    generation_asset_catalogue_digest: str | None = None
    generation_asset_provenance_kind: str | None = None
    asset_catalogue_matches_generation: bool | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.decision_context, DecisionContextIdentity):
            raise TypeError("decision_context must be DecisionContextIdentity.")
        recs = tuple(self.records)
        object.__setattr__(self, "records", recs)
        object.__setattr__(
            self, "mandatory_anchor_status", freeze_nested(dict(self.mandatory_anchor_status))
        )
        object.__setattr__(
            self,
            "mandatory_anchor_candidate_ids",
            freeze_nested(dict(self.mandatory_anchor_candidate_ids)),
        )
        for iname in (
            "requested_horizon_steps",
            "total_candidates_input",
            "evaluated_candidates_count",
            "incomplete_candidates_count",
            "skipped_budget_candidates_count",
            "failed_candidates_count",
            "rejected_candidates_count",
            "total_rollout_calls_executed",
            "max_total_rollout_calls",
        ):
            object.__setattr__(self, iname, require_non_negative_int(getattr(self, iname), iname))
        object.__setattr__(
            self,
            "total_wall_time_ms",
            require_finite_non_negative_float(self.total_wall_time_ms, "total_wall_time_ms"),
        )
        object.__setattr__(
            self,
            "max_wall_time_seconds",
            require_finite_non_negative_float(self.max_wall_time_seconds, "max_wall_time_seconds"),
        )
        if not isinstance(self.budget_truncated, bool) or not isinstance(self.batch_complete, bool):
            raise TypeError("budget_truncated and batch_complete must be bool.")
        if self.budget_truncated and self.batch_complete:
            raise ValueError("budget_truncated=True cannot report batch_complete=True.")
        # Tri-state asset-identity verification invariants (Rev 2 §6).
        matches = self.asset_catalogue_matches_generation
        gen_dig = self.generation_asset_catalogue_digest
        gen_prov = self.generation_asset_provenance_kind
        if matches is not None and not isinstance(matches, bool):
            raise TypeError(
                "asset_catalogue_matches_generation must be bool or None, "
                f"got {type(matches).__name__} ({matches!r})."
            )
        warns_t = tuple(self.warnings)
        if matches is None:
            if gen_dig is not None or gen_prov is not None:
                raise ValueError(
                    "When asset_catalogue_matches_generation is None (unverified), "
                    "generation_asset_catalogue_digest and generation_asset_provenance_kind "
                    "must both be None."
                )
        else:
            if not isinstance(gen_prov, str) or not gen_prov.strip():
                raise ValueError(
                    "generation_asset_provenance_kind must be a non-empty string when "
                    "asset_catalogue_matches_generation is bool."
                )
            if gen_dig is None:
                if gen_prov != "UNAVAILABLE":
                    raise ValueError(
                        "generation_asset_provenance_kind must be 'UNAVAILABLE' when "
                        "generation_asset_catalogue_digest is None."
                    )
            else:
                if not isinstance(gen_dig, str) or not gen_dig.strip():
                    raise ValueError(
                        "generation_asset_catalogue_digest must be a non-empty string or None."
                    )
                if gen_prov == "UNAVAILABLE":
                    raise ValueError(
                        "generation_asset_provenance_kind cannot be 'UNAVAILABLE' when "
                        "generation_asset_catalogue_digest is populated."
                    )
            actual_match = (
                gen_dig == self.decision_context.asset_catalogue_digest
                and gen_prov == self.decision_context.asset_provenance_kind
            )
            if matches is True:
                if not actual_match:
                    raise ValueError(
                        "asset_catalogue_matches_generation=True contradicts "
                        "decision_context vs generation asset identity."
                    )
                if any("ASSET_CATALOGUE_DIFFERS_FROM_CANDIDATE_GENERATION" in w for w in warns_t):
                    raise ValueError(
                        "asset_catalogue_matches_generation=True cannot carry "
                        "ASSET_CATALOGUE_DIFFERS_FROM_CANDIDATE_GENERATION warning."
                    )
            else:
                if actual_match:
                    raise ValueError(
                        "asset_catalogue_matches_generation=False contradicts "
                        "matching decision_context and generation asset identity."
                    )
        object.__setattr__(self, "warnings", warns_t)
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(self, "diagnostics", freeze_nested(dict(self.diagnostics)))


class MandatoryBaselineEvaluationError(RuntimeError):
    """Raised when a mandatory baseline anchor cannot be validated or evaluated."""

    def __init__(
        self,
        message: str,
        *,
        anchor_role: str,
        candidate_id: str,
        partial_batch: EvaluationBatchResult,
    ) -> None:
        super().__init__(message)
        self.anchor_role = anchor_role
        self.candidate_id = candidate_id
        self.partial_batch = partial_batch


# ---------------------------------------------------------------------------
# Phase 7.2.3.2 — Ranking & statistical comparison contracts (Revision 2.3)
# ---------------------------------------------------------------------------

OFFICIAL_RANKING_SCOPE: str = (
    "COMPLETE_COMPARABLE_SOFTWARE_SIMULATION_CANDIDATE_SET_"
    "UNDER_SPECIFIED_MODEL_DATA_CONFIGURATION_AND_ASSUMPTIONS"
)

REQUIRED_SCOPE_LIMITATIONS: tuple[str, ...] = (
    "RANKING_SCOPE_SOFTWARE_SIMULATION_ONLY: Official ranking applies only to a "
    "complete, comparable software-simulation candidate set under the specified model, "
    "data, configuration and assumptions.",
    "NO_OPERATIONAL_CERTIFICATION_OR_FIELD_APPROVAL: No result constitutes operational "
    "certification or field approval.",
    "NOT_VALIDATED_AGAINST_OBSERVED_OOTY_WILDFIRE_OUTCOMES: Results have not been "
    "validated against observed Ooty wildfire outcomes.",
    "NO_PROOF_OF_GLOBAL_OPTIMALITY: The candidate set is a generated subset; ranking "
    "does not prove global optimality.",
    "NO_VERIFIED_REAL_WORLD_ASSET_PROTECTION: Asset metrics are modelled exposure, not "
    "verified real-world protection.",
    "SIMULATION_SEEDS_REPRESENT_MODEL_RANDOMNESS_ONLY: Seed variability represents model "
    "randomness, not real-world uncertainty.",
    "PROVENANCE_IDENTITY_DOES_NOT_ESTABLISH_MODEL_VALIDITY: Provenance digests assert "
    "input identity, not model validity.",
)

SYMMETRY_NULL_HYPOTHESIS_TEXT: str = (
    "Quantized paired differences k_j are independent across seeds and symmetrically "
    "distributed about zero."
)
MCNEMAR_NULL_HYPOTHESIS_TEXT: str = (
    "Seeds are independent and candidate-only and baseline-only non-containment are "
    "equally likely (marginal homogeneity)."
)
HYPOTHESIS_VALIDITY_ASSUMPTIONS_TEXT: str = (
    "Requires independent seeds across replications. Step-indexed CRN couples exogenous "
    "random fields within a seed and does NOT establish symmetry or exchangeability of "
    "paired differences. Rejection is evidence against the stated null only, not a "
    "population mean-difference claim or a real-world outcome claim."
)

# Ranking warning strings (Rev 2.3 §5.1).
WARNING_CONFIRMATORY_SUPPRESSED_PREFIX: str = "CONFIRMATORY_INFERENCE_SUPPRESSED:"
WARNING_EXPLORATORY_PVALUES_UNADJUSTED: str = (
    "EXPLORATORY_PVALUES_UNADJUSTED_NO_FAMILY_WISE_ERROR_CONTROL"
)
WARNING_MC_EXPLORATORY_ONLY: str = (
    "MONTE_CARLO_PVALUES_EXPLORATORY_ONLY_EXCLUDED_FROM_HOLM"
)
WARNING_REPLICATIONS_EXCEED_EXACT_LIMIT: str = (
    "ROLLOUT_REPLICATIONS_EXCEED_EXACT_ENUMERATION_LIMIT"
)
WARNING_BATCH_TRUNCATION_DEPENDENT: str = (
    "BATCH_TRUNCATION_MAY_BE_RUNTIME_OUTCOME_OR_ORDER_DEPENDENT"
)
WARNING_INCREASED_BUDGET_RERUN: str = (
    "INCREASED_BUDGET_RERUN_IS_NOT_THE_PREDECLARED_CONFIRMATORY_EXPERIMENT"
)
WARNING_EXPLORATORY_INCOMPLETE_BATCH: str = (
    "EXPLORATORY_RANKING_INCOMPLETE_BATCH_NO_OFFICIAL_WINNER"
)
WARNING_EXPLORATORY_ASSET_MISMATCH: str = (
    "EXPLORATORY_RANKING_ASSET_CATALOGUE_MISMATCH_NO_OFFICIAL_WINNER"
)
WARNING_EXPLORATORY_ASSET_UNVERIFIED: str = (
    "EXPLORATORY_RANKING_ASSET_IDENTITY_UNVERIFIED_NO_OFFICIAL_WINNER"
)
WARNING_EXPLORATORY_TIER_ABLATION: str = (
    "EXPLORATORY_OBJECTIVE_TIER_ABLATION_OVERRIDE_NO_OFFICIAL_WINNER"
)

FORBIDDEN_CLAIM_PHRASES: tuple[str, ...] = (
    "certified",
    "certification",
    "field approved",
    "field approval",
    "operationally approved",
    "proven optimal",
    "globally optimal",
    "validated against",
    "verified asset protection",
    "verified protection",
    "guaranteed protection",
    "real-world accuracy",
    "statistically superior",
    "significant improvement",
    "significant degradation",
    "significantly better",
    "significantly worse",
    "mean is statistically",
    "holm significant",
)


class RankingCompletenessStatus(str, Enum):
    """Recomputed completeness of an evaluated candidate batch."""

    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"


class BatchIncompletenessReason(str, Enum):
    """Explicit reasons why a batch is incomplete (declaration order canonical)."""

    BUDGET_TRUNCATED = "BUDGET_TRUNCATED"
    CANDIDATE_NOT_EVALUATED_BUDGET = "CANDIDATE_NOT_EVALUATED_BUDGET"
    CANDIDATE_INCOMPLETE = "CANDIDATE_INCOMPLETE"
    CANDIDATE_EVALUATION_ERROR = "CANDIDATE_EVALUATION_ERROR"
    CANDIDATE_REJECTED_INFEASIBLE = "CANDIDATE_REJECTED_INFEASIBLE"
    RECORD_COUNT_MISMATCH = "RECORD_COUNT_MISMATCH"


class InferenceApplicability(str, Enum):
    """Whether paired stochastic multi-seed inference applies to this batch."""

    APPLICABLE_STOCHASTIC_MULTI_SEED = "APPLICABLE_STOCHASTIC_MULTI_SEED"
    NOT_APPLICABLE_DETERMINISTIC = "NOT_APPLICABLE_DETERMINISTIC"
    NOT_APPLICABLE_SINGLE_SEED = "NOT_APPLICABLE_SINGLE_SEED"
    NOT_APPLICABLE_NO_CHALLENGER = "NOT_APPLICABLE_NO_CHALLENGER"


class ConfirmatoryInferenceStatus(str, Enum):
    """Whether confirmatory exact-only Holm inference is enabled for the batch."""

    ENABLED = "ENABLED"
    SUPPRESSED = "SUPPRESSED"


class ConfirmatorySuppressionReason(str, Enum):
    """Reasons suppressing confirmatory Holm inference (declaration order canonical)."""

    INFERENCE_NOT_APPLICABLE = "INFERENCE_NOT_APPLICABLE"
    BATCH_INCOMPLETE = "BATCH_INCOMPLETE"
    ASSET_IDENTITY_NOT_VERIFIED_MATCH = "ASSET_IDENTITY_NOT_VERIFIED_MATCH"
    AVAILABLE_OBJECTIVE_TIER_DISABLED_BY_OVERRIDE = (
        "AVAILABLE_OBJECTIVE_TIER_DISABLED_BY_OVERRIDE"
    )
    SPREAD_MODEL_CRN_NOT_VERIFIED = "SPREAD_MODEL_CRN_NOT_VERIFIED"
    MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS = "MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS"


class HypothesisTestProcedure(str, Enum):
    """Paired statistical test procedure for one objective metric."""

    PAIRED_SIGN_FLIP_SYMMETRY = "PAIRED_SIGN_FLIP_SYMMETRY"
    EXACT_MCNEMAR_CONDITIONAL_BINOMIAL = "EXACT_MCNEMAR_CONDITIONAL_BINOMIAL"


class HypothesisRole(str, Enum):
    """Inferential role of a candidate-by-metric hypothesis record."""

    CONFIRMATORY_FAMILY_MEMBER = "CONFIRMATORY_FAMILY_MEMBER"
    EXPLORATORY_UNADJUSTED = "EXPLORATORY_UNADJUSTED"
    NOT_TESTED = "NOT_TESTED"


class PValueMethod(str, Enum):
    """Method used to compute a hypothesis p-value (exact vs exploratory MC)."""

    EXACT_SIGN_FLIP_ENUMERATION = "EXACT_SIGN_FLIP_ENUMERATION"
    EXACT_MCNEMAR_CONDITIONAL_BINOMIAL = "EXACT_MCNEMAR_CONDITIONAL_BINOMIAL"
    ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL = "ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL"
    MONTE_CARLO_SIGN_FLIP_PLUS_ONE = "MONTE_CARLO_SIGN_FLIP_PLUS_ONE"
    NOT_COMPUTED = "NOT_COMPUTED"


EXACT_ELIGIBLE_P_VALUE_METHODS: frozenset[PValueMethod] = frozenset(
    {
        PValueMethod.EXACT_SIGN_FLIP_ENUMERATION,
        PValueMethod.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL,
        PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL,
    }
)


class MetricEvidenceClassification(str, Enum):
    """Per-hypothesis classification strictly matching the tested null and quantized sum."""

    INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED = (
        "INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED"
    )
    CONFIRMATORY_INFERENCE_SUPPRESSED = "CONFIRMATORY_INFERENCE_SUPPRESSED"
    NO_HOLM_REJECTION_OF_SYMMETRY_NULL = "NO_HOLM_REJECTION_OF_SYMMETRY_NULL"
    HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE = (
        "HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE"
    )
    HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE = (
        "HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE"
    )
    NO_HOLM_REJECTION_OF_MCNEMAR_NULL = "NO_HOLM_REJECTION_OF_MCNEMAR_NULL"
    HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS = (
        "HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS"
    )
    HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS = (
        "HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS"
    )


UNIVERSAL_EVIDENCE_CLASSIFICATIONS: frozenset[MetricEvidenceClassification] = frozenset(
    {
        MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED,
        MetricEvidenceClassification.CONFIRMATORY_INFERENCE_SUPPRESSED,
    }
)
SYMMETRY_NULL_CLASSIFICATIONS: frozenset[MetricEvidenceClassification] = frozenset(
    {
        MetricEvidenceClassification.NO_HOLM_REJECTION_OF_SYMMETRY_NULL,
        MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE,
        MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE,
    }
)
MCNEMAR_NULL_CLASSIFICATIONS: frozenset[MetricEvidenceClassification] = frozenset(
    {
        MetricEvidenceClassification.NO_HOLM_REJECTION_OF_MCNEMAR_NULL,
        MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS,
        MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS,
    }
)


class EmpiricalBaselineRelation(str, Enum):
    """Descriptive candidate relation to nearest_feasible on empirical lexicographic tuple."""

    IDENTICAL_TO_BASELINE = "IDENTICAL_TO_BASELINE"
    DETERMINISTIC_STRICTLY_BETTER = "DETERMINISTIC_STRICTLY_BETTER"
    DETERMINISTIC_TIED = "DETERMINISTIC_TIED"
    DETERMINISTIC_STRICTLY_WORSE = "DETERMINISTIC_STRICTLY_WORSE"
    STOCHASTIC_EMPIRICAL_MEAN_BETTER = "STOCHASTIC_EMPIRICAL_MEAN_BETTER"
    STOCHASTIC_EMPIRICAL_MEAN_TIED = "STOCHASTIC_EMPIRICAL_MEAN_TIED"
    STOCHASTIC_EMPIRICAL_MEAN_WORSE = "STOCHASTIC_EMPIRICAL_MEAN_WORSE"


class WinnerSelectionPolicy(str, Enum):
    """Official winner-selection policy (only EMPIRICAL_MEAN_LEXICOGRAPHIC is active)."""

    EMPIRICAL_MEAN_LEXICOGRAPHIC = "EMPIRICAL_MEAN_LEXICOGRAPHIC"
    CONSERVATIVE_REQUIRE_SIGNIFICANCE = "CONSERVATIVE_REQUIRE_SIGNIFICANCE"


class OperationalValidationStatus(str, Enum):
    """Explicit real-world operational validation status (never validated in simulation)."""

    NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES = (
        "NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES"
    )


class MandatoryBaselineRankingError(RuntimeError):
    """Raised when a mandatory baseline anchor is absent or not EVALUATED."""


class IncompleteBatchRankingError(ValueError):
    """Raised when ranking an incomplete batch with require_complete_batch=True."""


class AssetCatalogueMismatchRankingError(ValueError):
    """Raised when asset catalogue match is False or None without exploratory opt-in."""


class DeferredWinnerPolicyError(ValueError):
    """Raised when selecting deferred WinnerSelectionPolicy.CONSERVATIVE_REQUIRE_SIGNIFICANCE."""


class BatchCompletenessMetadataError(ValueError):
    """Raised when EvaluationBatchResult completeness metadata contradicts its records."""


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, got {type(value).__name__} ({value!r}).")
    return value


def _require_strict_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact int (not bool), got {type(value).__name__}.")
    return value


def _require_strict_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, float):
        raise TypeError(f"{name} must be an exact float (not bool/int), got {type(value).__name__}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return value


def canonical_alpha_fraction(alpha: float) -> Fraction:
    """Convert public float `alpha` canonically via `Fraction(Decimal(str(alpha)))`.

    Never uses direct binary-float Fraction conversion. For example, `0.05` -> `1/20`.
    """
    a = _require_strict_float(alpha, "alpha")
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {a!r}.")
    return Fraction(Decimal(str(a)))


def _validate_reduced_rational_pair(
    num: Any,
    den: Any,
    name: str,
    *,
    allow_none: bool,
    min_num: int = 0,
    max_ratio_one: bool = True,
) -> tuple[int, int] | tuple[None, None]:
    if num is None and den is None:
        if allow_none:
            return (None, None)
        raise ValueError(f"{name} numerator/denominator must not be None.")
    if num is None or den is None:
        raise ValueError(
            f"{name} numerator and denominator must both be set or both be None "
            f"(got num={num!r}, den={den!r})."
        )
    n = _require_strict_int(num, f"{name}_numerator")
    d = _require_strict_int(den, f"{name}_denominator")
    if d < 1:
        raise ValueError(f"{name}_denominator must be >= 1, got {d}.")
    if n < min_num:
        raise ValueError(f"{name}_numerator must be >= {min_num}, got {n}.")
    if max_ratio_one and n > d:
        raise ValueError(f"{name} must be <= 1 (got {n}/{d}).")
    if math.gcd(n, d) != 1:
        raise ValueError(f"{name} must be stored in lowest terms (got {n}/{d}).")
    return (n, d)


def _check_forbidden_claims(text: str, field_name: str) -> None:
    norm = text.lower().replace("_", " ")
    for phrase in FORBIDDEN_CLAIM_PHRASES:
        if phrase in norm:
            raise ValueError(
                f"Forbidden claim phrase {phrase!r} detected in {field_name}: {text!r}."
            )


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class RankingConfig:
    """Validated configuration for Phase 7.2.3.2 candidate ranking & statistical comparison.

    Confirmatory exact inference is supported only when `effective_nonzero_pair_count <=
    exact_enumeration_max_n` for every sign-flip hypothesis in the pre-specified family.
    Choosing `R <= exact_enumeration_max_n` guarantees exact enumeration; larger `R` may
    suppress confirmatory Holm inference and produce exploratory-only diagnostics.
    """

    winner_selection_policy: WinnerSelectionPolicy = (
        WinnerSelectionPolicy.EMPIRICAL_MEAN_LEXICOGRAPHIC
    )
    alpha: float = 0.05
    float_tol: float = DEFAULT_OBJECTIVE_FLOAT_TOL
    include_asset_tier: bool | None = None
    include_cost_tier: bool | None = None
    require_complete_batch: bool = True
    allow_exploratory_asset_catalogue_mismatch: bool = False
    exact_enumeration_max_n: int = 16
    monte_carlo_draws: int = 49_999
    monte_carlo_master_seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.winner_selection_policy, WinnerSelectionPolicy):
            raise TypeError(
                "winner_selection_policy must be WinnerSelectionPolicy, "
                f"got {type(self.winner_selection_policy).__name__}."
            )
        if self.winner_selection_policy == WinnerSelectionPolicy.CONSERVATIVE_REQUIRE_SIGNIFICANCE:
            raise DeferredWinnerPolicyError(
                "WinnerSelectionPolicy.CONSERVATIVE_REQUIRE_SIGNIFICANCE is deferred in "
                "Phase 7.2.3.2: statistically valid lexicographic winner gating requires "
                "pre-specified hierarchical testing with domain-justified "
                "equivalence/non-inferiority margins on higher-priority tiers."
            )
        a = _require_strict_float(self.alpha, "alpha")
        if not (0.0 < a < 1.0):
            raise ValueError(f"RankingConfig.alpha must satisfy 0 < alpha < 1, got {a!r}.")
        ft = require_finite_non_negative_float(self.float_tol, "float_tol")
        assert ft is not None
        if ft <= 0.0:
            raise ValueError(f"RankingConfig.float_tol must be strictly > 0, got {ft!r}.")
        object.__setattr__(self, "float_tol", ft)
        for opt_b in ("include_asset_tier", "include_cost_tier"):
            val = getattr(self, opt_b)
            if val is not None and not isinstance(val, bool):
                raise TypeError(
                    f"RankingConfig.{opt_b} must be bool or None, got {type(val).__name__}."
                )
        _require_strict_bool(self.require_complete_batch, "require_complete_batch")
        _require_strict_bool(
            self.allow_exploratory_asset_catalogue_mismatch,
            "allow_exploratory_asset_catalogue_mismatch",
        )
        n_max = _require_strict_int(self.exact_enumeration_max_n, "exact_enumeration_max_n")
        if not (1 <= n_max <= 20):
            raise ValueError(
                f"RankingConfig.exact_enumeration_max_n must be in [1, 20], got {n_max}."
            )
        draws = _require_strict_int(self.monte_carlo_draws, "monte_carlo_draws")
        if not (999 <= draws <= 999_999):
            raise ValueError(
                f"RankingConfig.monte_carlo_draws must be in [999, 999_999], got {draws}."
            )
        mseed = _require_strict_int(self.monte_carlo_master_seed, "monte_carlo_master_seed")
        if mseed < 0:
            raise ValueError(
                f"RankingConfig.monte_carlo_master_seed must be >= 0, got {mseed}."
            )

    @property
    def alpha_fraction(self) -> Fraction:
        """Exact canonical rational level `Fraction(Decimal(str(alpha)))`."""
        return canonical_alpha_fraction(self.alpha)


@dataclass(frozen=True)
class MetricDistributionSummary:
    """Descriptive distribution summary over R matched replications (CIs descriptive only)."""

    metric_name: str
    units: str
    sample_size: int
    mean: float
    std_sample: float | None
    min_value: float
    median: float
    max_value: float
    ci95_low: float | None
    ci95_high: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.metric_name, str) or not self.metric_name.strip():
            raise ValueError("MetricDistributionSummary.metric_name must be non-empty.")
        n = _require_strict_int(self.sample_size, "sample_size")
        if n < 1:
            raise ValueError(f"MetricDistributionSummary.sample_size must be >= 1, got {n}.")
        for fn in ("mean", "min_value", "median", "max_value"):
            fv = getattr(self, fn)
            if isinstance(fv, (bool, np.bool_)) or not isinstance(fv, (int, float, np.floating)):
                raise TypeError(f"{fn} must be numeric, got {type(fv).__name__}.")
            if not math.isfinite(float(fv)):
                raise ValueError(f"{fn} must be finite, got {fv!r}.")
            object.__setattr__(self, fn, float(fv))
        for ofn in ("std_sample", "ci95_low", "ci95_high"):
            val = getattr(self, ofn)
            if val is not None:
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.floating)):
                    raise TypeError(f"{ofn} must be numeric or None, got {type(val).__name__}.")
                if not math.isfinite(float(val)):
                    raise ValueError(f"{ofn} must be finite, got {val!r}.")
                object.__setattr__(self, ofn, float(val))


@dataclass(frozen=True)
class ContainmentStatisticalSummary:
    """Containment-rate (exact Clopper-Pearson CI) & restricted vs conditional time summaries."""

    sample_size: int
    contained_count: int
    non_contained_count: int
    containment_rate: float
    non_containment_rate: float
    containment_rate_ci_low: float | None
    containment_rate_ci_high: float | None
    ci_alpha: float
    horizon_minutes: float
    restricted_containment_time_summary: MetricDistributionSummary
    unconditional_containment_time_mean_minutes: float | None
    conditional_containment_time_summary: MetricDistributionSummary | None

    def __post_init__(self) -> None:
        r = _require_strict_int(self.sample_size, "sample_size")
        k = _require_strict_int(self.contained_count, "contained_count")
        nk = _require_strict_int(self.non_contained_count, "non_contained_count")
        if r < 1 or k < 0 or nk < 0 or (k + nk) != r:
            raise ValueError(
                f"Invalid containment counts: R={r}, contained={k}, non_contained={nk}."
            )
        if nk > 0 and self.unconditional_containment_time_mean_minutes is not None:
            raise ValueError(
                "unconditional_containment_time_mean_minutes must be None when non_contained_count > 0."
            )
        if k == 0 and self.conditional_containment_time_summary is not None:
            raise ValueError(
                "conditional_containment_time_summary must be None when contained_count == 0."
            )
        if (self.containment_rate_ci_low is None) != (self.containment_rate_ci_high is None):
            raise ValueError("containment_rate_ci_low and _high must both be set or both None.")


@dataclass(frozen=True)
class AggregateLexicographicObjectiveKey:
    """Weight-free 5-tier lexicographic key over empirical sample means (matches R=1 exactly)."""

    asset_tier_enabled: bool
    cost_tier_enabled: bool
    newly_exposed_criticality_sum_mean: float | None
    newly_exposed_assets_count_mean: float | None
    rollout_new_ignited_area_ha_mean: float
    non_containment_rate: float
    restricted_containment_time_minutes_mean: float
    final_active_burning_area_ha_mean: float
    rollout_capacity_consumed_units_mean: float | None
    rollout_travel_distance_m_mean: float | None
    sample_size: int
    evaluation_horizon_steps: int
    horizon_minutes: float
    start_step: int
    causal_mode: CausalMode
    grid_cell_area_ha: float
    decision_context_id: str
    tiers: tuple[ObjectiveTierSpec, ...] = LEXICOGRAPHIC_OBJECTIVE_TIERS

    def __post_init__(self) -> None:
        _require_strict_bool(self.asset_tier_enabled, "asset_tier_enabled")
        _require_strict_bool(self.cost_tier_enabled, "cost_tier_enabled")
        r = _require_strict_int(self.sample_size, "sample_size")
        if r < 1:
            raise ValueError(f"sample_size must be >= 1, got {r}.")
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError("causal_mode must be CausalMode.")
        for fn in (
            "rollout_new_ignited_area_ha_mean",
            "non_containment_rate",
            "restricted_containment_time_minutes_mean",
            "final_active_burning_area_ha_mean",
            "horizon_minutes",
            "grid_cell_area_ha",
        ):
            object.__setattr__(self, fn, require_finite_non_negative_float(getattr(self, fn), fn))
        if not (0.0 <= self.non_containment_rate <= 1.0):
            raise ValueError(
                f"non_containment_rate must be in [0, 1], got {self.non_containment_rate!r}."
            )
        if self.asset_tier_enabled:
            object.__setattr__(
                self,
                "newly_exposed_criticality_sum_mean",
                require_finite_non_negative_float(
                    self.newly_exposed_criticality_sum_mean, "newly_exposed_criticality_sum_mean"
                ),
            )
            object.__setattr__(
                self,
                "newly_exposed_assets_count_mean",
                require_finite_non_negative_float(
                    self.newly_exposed_assets_count_mean, "newly_exposed_assets_count_mean"
                ),
            )
        else:
            if (
                self.newly_exposed_criticality_sum_mean is not None
                or self.newly_exposed_assets_count_mean is not None
            ):
                raise ValueError(
                    "Disabled asset tier requires None for aggregate asset objective fields."
                )
        if self.cost_tier_enabled:
            object.__setattr__(
                self,
                "rollout_capacity_consumed_units_mean",
                require_finite_non_negative_float(
                    self.rollout_capacity_consumed_units_mean,
                    "rollout_capacity_consumed_units_mean",
                ),
            )
            object.__setattr__(
                self,
                "rollout_travel_distance_m_mean",
                require_finite_non_negative_float(
                    self.rollout_travel_distance_m_mean, "rollout_travel_distance_m_mean"
                ),
            )
        else:
            if (
                self.rollout_capacity_consumed_units_mean is not None
                or self.rollout_travel_distance_m_mean is not None
            ):
                raise ValueError(
                    "Disabled cost tier requires None for aggregate cost objective fields."
                )
        object.__setattr__(self, "tiers", tuple(self.tiers))

    def as_comparison_tuple(self, *, float_tol: float | None = None) -> tuple[Any, ...]:
        """Deterministic transitive minimization tuple; matches Phase 7.2.1 bit-for-bit at R=1."""
        q = 0.0 if float_tol is None else require_finite_non_negative_float(float_tol, "float_tol")
        assert q is not None

        def _qf(v: float) -> int | float:
            return canonical_quantize_float(v, q)

        if self.asset_tier_enabled:
            crit_q = _qf(float(self.newly_exposed_criticality_sum_mean))  # type: ignore[arg-type]
            cnt_q: int | float = (
                int(round(float(self.newly_exposed_assets_count_mean)))  # type: ignore[arg-type]
                if self.sample_size == 1
                else _qf(float(self.newly_exposed_assets_count_mean))  # type: ignore[arg-type]
            )
            tier1: tuple[int | float, int | float] = (crit_q, cnt_q)
        else:
            tier1 = (0, 0)

        if self.sample_size == 1:
            if self.non_containment_rate == 0.0:
                tier3: tuple[int | float, int | float] = (
                    0,
                    _qf(float(self.restricted_containment_time_minutes_mean)),
                )
            else:
                tier3 = (1, 0 if q > 0.0 else math.inf)
        else:
            tier3 = (
                _qf(float(self.non_containment_rate)),
                _qf(float(self.restricted_containment_time_minutes_mean)),
            )

        tier5: tuple[int | float, int | float] = (
            (
                _qf(float(self.rollout_capacity_consumed_units_mean)),  # type: ignore[arg-type]
                _qf(float(self.rollout_travel_distance_m_mean)),  # type: ignore[arg-type]
            )
            if self.cost_tier_enabled
            else (0, 0)
        )
        return (
            tier1,
            _qf(float(self.rollout_new_ignited_area_ha_mean)),
            tier3,
            _qf(float(self.final_active_burning_area_ha_mean)),
            tier5,
        )


@dataclass(frozen=True)
class CandidateStatisticalSummary:
    """Descriptive per-candidate summaries across all R matched replications."""

    candidate_id: str
    sample_size: int
    context_asset_tier_available: bool
    context_cost_tier_available: bool
    new_exposed_criticality_sum: MetricDistributionSummary | None
    new_exposed_assets_count: MetricDistributionSummary | None
    new_ignited_area_ha: MetricDistributionSummary
    containment: ContainmentStatisticalSummary
    final_active_burning_area_ha: MetricDistributionSummary
    capacity_consumed_units: MetricDistributionSummary | None
    travel_distance_m: MetricDistributionSummary | None
    new_burned_area_ha: MetricDistributionSummary
    final_cumulative_affected_area_ha: MetricDistributionSummary
    informational_fuel_consumed_mass_kg: MetricDistributionSummary | None
    fuel_metric_informational_only: bool = True

    def __post_init__(self) -> None:
        if self.fuel_metric_informational_only is not True:
            raise ValueError("fuel_metric_informational_only must always be True.")
        if not self.context_asset_tier_available:
            if (
                self.new_exposed_criticality_sum is not None
                or self.new_exposed_assets_count is not None
            ):
                raise ValueError(
                    "Unavailable asset tier summaries must be None (never coerced to 0)."
                )
        if not self.context_cost_tier_available:
            if self.capacity_consumed_units is not None or self.travel_distance_m is not None:
                raise ValueError(
                    "Unavailable cost tier summaries must be None (never coerced to 0)."
                )


@dataclass(frozen=True)
class CandidateMetricHypothesisResult:
    """Immutable candidate-by-metric hypothesis record with lossless exact rational storage."""

    hypothesis_id: str
    candidate_id: str
    baseline_candidate_id: str
    tier_index: int
    tier_name: str
    sub_tier_index: int
    metric_name: str
    units: str
    test_procedure: HypothesisTestProcedure
    null_hypothesis: str
    validity_assumptions: str
    hypothesis_role: HypothesisRole
    sample_size: int
    effective_nonzero_pair_count: int
    tied_or_concordant_pair_count: int
    empirical_mean_delta: float
    quantization_quantum: float | None
    quantized_paired_sum: int
    quantized_sum_direction: int
    mcnemar_candidate_only_noncontainment_count: int | None
    mcnemar_baseline_only_noncontainment_count: int | None
    p_value_method: PValueMethod
    min_attainable_pvalue_numerator: int | None
    min_attainable_pvalue_denominator: int | None
    min_attainable_pvalue_display: float | None
    raw_alpha_attainable: bool | None
    exact_pvalue_numerator: int | None
    exact_pvalue_denominator: int | None
    exact_pvalue_display: float | None
    exact_enumeration_sign_vectors: int | None
    monte_carlo_pvalue_estimate: float | None
    monte_carlo_draws: int | None
    monte_carlo_exceedance_count: int | None
    monte_carlo_resolution: float | None
    monte_carlo_exceedance_probability_ci95: tuple[float, float] | None
    monte_carlo_seed_material_digest: str | None
    monte_carlo_generator: str | None
    alpha: float
    alpha_numerator: int
    alpha_denominator: int
    holm_step_index: int | None
    holm_adjusted_pvalue_numerator: int | None
    holm_adjusted_pvalue_denominator: int | None
    holm_adjusted_pvalue_display: float | None
    holm_rejected_null: bool | None
    holm_family_min_attainable_pvalue_numerator: int | None
    holm_family_min_attainable_pvalue_denominator: int | None
    holm_family_min_attainable_pvalue_display: float | None
    holm_step1_alpha_attainable: bool | None
    evidence_classification: MetricEvidenceClassification

    def __post_init__(self) -> None:
        # 1. Strict types and pair counts.
        if not isinstance(self.hypothesis_id, str) or not self.hypothesis_id.strip():
            raise ValueError("hypothesis_id must be non-empty.")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty.")
        if not isinstance(self.baseline_candidate_id, str) or not self.baseline_candidate_id.strip():
            raise ValueError("baseline_candidate_id must be non-empty.")
        tidx = _require_strict_int(self.tier_index, "tier_index")
        sidx = _require_strict_int(self.sub_tier_index, "sub_tier_index")
        if not (1 <= tidx <= 5) or sidx not in (0, 1):
            raise ValueError(f"Invalid tier indices: tier_index={tidx}, sub_tier_index={sidx}.")
        if not isinstance(self.test_procedure, HypothesisTestProcedure):
            raise TypeError("test_procedure must be HypothesisTestProcedure.")
        if not isinstance(self.hypothesis_role, HypothesisRole):
            raise TypeError("hypothesis_role must be HypothesisRole.")
        if not isinstance(self.p_value_method, PValueMethod):
            raise TypeError("p_value_method must be PValueMethod.")
        if not isinstance(self.evidence_classification, MetricEvidenceClassification):
            raise TypeError("evidence_classification must be MetricEvidenceClassification.")

        r = _require_strict_int(self.sample_size, "sample_size")
        n_eff = _require_strict_int(self.effective_nonzero_pair_count, "effective_nonzero_pair_count")
        n_tie = _require_strict_int(self.tied_or_concordant_pair_count, "tied_or_concordant_pair_count")
        if r < 1 or not (0 <= n_eff <= r) or n_tie != (r - n_eff):
            raise ValueError(
                f"Invalid pair counts: sample_size={r}, n_eff={n_eff}, tied={n_tie}."
            )
        if isinstance(self.empirical_mean_delta, (bool, np.bool_)) or not isinstance(
            self.empirical_mean_delta, (int, float, np.floating)
        ):
            raise TypeError("empirical_mean_delta must be numeric.")
        if not math.isfinite(float(self.empirical_mean_delta)):
            raise ValueError(f"empirical_mean_delta must be finite, got {self.empirical_mean_delta!r}.")
        object.__setattr__(self, "empirical_mean_delta", float(self.empirical_mean_delta))

        # 2. Quantized sum & direction.
        qsum = _require_strict_int(self.quantized_paired_sum, "quantized_paired_sum")
        qdir = _require_strict_int(self.quantized_sum_direction, "quantized_sum_direction")
        expected_dir = -1 if qsum < 0 else (1 if qsum > 0 else 0)
        if qdir != expected_dir:
            raise ValueError(
                f"quantized_sum_direction ({qdir}) != sign(quantized_paired_sum) ({expected_dir})."
            )
        if n_eff == 0 and qsum != 0:
            raise ValueError("n_eff == 0 requires quantized_paired_sum == 0.")

        # 3. Procedure <-> metric consistency.
        is_mcnemar = self.test_procedure == HypothesisTestProcedure.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL
        if is_mcnemar != (self.metric_name == "non_containment_rate"):
            raise ValueError(
                f"test_procedure {self.test_procedure.value} incompatible with metric {self.metric_name!r}."
            )
        if is_mcnemar:
            if self.quantization_quantum is not None:
                raise ValueError("McNemar hypothesis must have quantization_quantum=None.")
            ncb = _require_strict_int(
                self.mcnemar_candidate_only_noncontainment_count,
                "mcnemar_candidate_only_noncontainment_count",
            )
            nbc = _require_strict_int(
                self.mcnemar_baseline_only_noncontainment_count,
                "mcnemar_baseline_only_noncontainment_count",
            )
            if ncb < 0 or nbc < 0 or (ncb + nbc) != n_eff or (ncb - nbc) != qsum:
                raise ValueError(
                    f"McNemar counts inconsistent: n_cb={ncb}, n_bc={nbc}, n_eff={n_eff}, sum={qsum}."
                )
        else:
            qq = require_finite_non_negative_float(self.quantization_quantum, "quantization_quantum")
            assert qq is not None
            if qq <= 0.0:
                raise ValueError("Sign-flip hypothesis requires quantization_quantum > 0.")
            object.__setattr__(self, "quantization_quantum", qq)
            if (
                self.mcnemar_candidate_only_noncontainment_count is not None
                or self.mcnemar_baseline_only_noncontainment_count is not None
            ):
                raise ValueError("Sign-flip hypothesis must have None McNemar counts.")

        # 4. Method <-> procedure & triviality.
        method = self.p_value_method
        role = self.hypothesis_role
        if is_mcnemar and method in (
            PValueMethod.EXACT_SIGN_FLIP_ENUMERATION,
            PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE,
        ):
            raise ValueError(f"McNemar cannot use p_value_method {method.value}.")
        if (not is_mcnemar) and method == PValueMethod.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL:
            raise ValueError(f"Sign-flip cannot use p_value_method {method.value}.")
        if (role == HypothesisRole.NOT_TESTED) != (method == PValueMethod.NOT_COMPUTED):
            raise ValueError(
                f"NOT_TESTED role must pair iff with NOT_COMPUTED method (got {role.value}, {method.value})."
            )
        is_trivial = method == PValueMethod.ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL
        if is_trivial != (n_eff == 0 and method != PValueMethod.NOT_COMPUTED):
            raise ValueError(
                f"ALL_PAIRS_TIED_OR_CONCORDANT_TRIVIAL inconsistent with n_eff={n_eff}, method={method.value}."
            )

        # 6. Structural guarantee: MC never enters confirmatory Holm.
        if role == HypothesisRole.CONFIRMATORY_FAMILY_MEMBER and method not in EXACT_ELIGIBLE_P_VALUE_METHODS:
            raise ValueError(
                f"CONFIRMATORY_FAMILY_MEMBER requires exact-eligible method, got {method.value}."
            )

        # 5 & 9. Canonical alpha rational and all rational pairs.
        alpha_q = canonical_alpha_fraction(self.alpha)
        a_num, a_den = _validate_reduced_rational_pair(
            self.alpha_numerator, self.alpha_denominator, "alpha", allow_none=False, min_num=1
        )
        assert a_num is not None and a_den is not None
        if Fraction(a_num, a_den) != alpha_q:
            raise ValueError(
                f"Stored alpha rational {a_num}/{a_den} != canonical {alpha_q} for alpha={self.alpha!r}."
            )

        is_computed = method != PValueMethod.NOT_COMPUTED
        is_exact = method in EXACT_ELIGIBLE_P_VALUE_METHODS
        is_mc = method == PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE
        is_conf = role == HypothesisRole.CONFIRMATORY_FAMILY_MEMBER

        # min_attainable_pvalue
        min_num, min_den = _validate_reduced_rational_pair(
            self.min_attainable_pvalue_numerator,
            self.min_attainable_pvalue_denominator,
            "min_attainable_pvalue",
            allow_none=not is_computed,
            min_num=1,
        )
        if is_computed:
            assert min_num is not None and min_den is not None
            expected_pmin = Fraction(1, 1) if n_eff == 0 else Fraction(1, 1 << (n_eff - 1))
            if Fraction(min_num, min_den) != expected_pmin:
                raise ValueError(
                    f"min_attainable_pvalue {min_num}/{min_den} != expected {expected_pmin}."
                )
            if self.min_attainable_pvalue_display != (min_num / min_den):
                raise ValueError("min_attainable_pvalue_display mismatch with stored integers.")
            raw_att = _require_strict_bool(self.raw_alpha_attainable, "raw_alpha_attainable")
            if raw_att != (expected_pmin <= alpha_q):
                raise ValueError("raw_alpha_attainable contradicts exact rational comparison.")
        else:
            if self.min_attainable_pvalue_display is not None or self.raw_alpha_attainable is not None:
                raise ValueError("NOT_COMPUTED hypothesis must have None min_attainable/raw_alpha_attainable.")

        # exact_pvalue
        ex_num, ex_den = _validate_reduced_rational_pair(
            self.exact_pvalue_numerator,
            self.exact_pvalue_denominator,
            "exact_pvalue",
            allow_none=not is_exact,
            min_num=1,
        )
        if is_exact:
            assert ex_num is not None and ex_den is not None
            assert min_num is not None and min_den is not None
            ex_q = Fraction(ex_num, ex_den)
            if ex_q < Fraction(min_num, min_den):
                raise ValueError(
                    f"exact_pvalue ({ex_q}) < min_attainable_pvalue ({min_num}/{min_den})."
                )
            if is_trivial and (ex_num, ex_den) != (1, 1):
                raise ValueError(f"Trivial exact p-value must be canonical (1, 1), got ({ex_num}, {ex_den}).")
            if not _is_power_of_two(ex_den) or ((1 << n_eff) % ex_den) != 0:
                raise ValueError(
                    f"exact_pvalue_denominator ({ex_den}) must be a power of two dividing 2^{n_eff}."
                )
            if method == PValueMethod.EXACT_MCNEMAR_CONDITIONAL_BINOMIAL:
                assert self.mcnemar_candidate_only_noncontainment_count is not None
                assert self.mcnemar_baseline_only_noncontainment_count is not None
                k_min = min(
                    self.mcnemar_candidate_only_noncontainment_count,
                    self.mcnemar_baseline_only_noncontainment_count,
                )
                s_comb = sum(math.comb(n_eff, i) for i in range(k_min + 1))
                total = 1 << n_eff
                expected_mcn = Fraction(min(total, 2 * s_comb), total)
                if ex_q != expected_mcn:
                    raise ValueError(
                        f"McNemar exact_pvalue ({ex_q}) != expected binomial rational ({expected_mcn})."
                    )
            if self.exact_pvalue_display != (ex_num / ex_den):
                raise ValueError("exact_pvalue_display mismatch with stored integers.")
        else:
            if self.exact_pvalue_display is not None:
                raise ValueError("Non-exact hypothesis must have exact_pvalue_display=None.")

        if method == PValueMethod.EXACT_SIGN_FLIP_ENUMERATION:
            sv = _require_strict_int(
                self.exact_enumeration_sign_vectors, "exact_enumeration_sign_vectors"
            )
            if sv != (1 << n_eff):
                raise ValueError(
                    f"exact_enumeration_sign_vectors ({sv}) != 2^{n_eff} ({1 << n_eff})."
                )
        elif self.exact_enumeration_sign_vectors is not None:
            raise ValueError(
                "exact_enumeration_sign_vectors must be None unless EXACT_SIGN_FLIP_ENUMERATION."
            )

        # 8. Monte Carlo fields (all jointly present iff MC).
        mc_fields = (
            self.monte_carlo_pvalue_estimate,
            self.monte_carlo_draws,
            self.monte_carlo_exceedance_count,
            self.monte_carlo_resolution,
            self.monte_carlo_exceedance_probability_ci95,
            self.monte_carlo_seed_material_digest,
            self.monte_carlo_generator,
        )
        if is_mc:
            if any(v is None for v in mc_fields):
                raise ValueError("All Monte Carlo fields must be populated when method is MC.")
            b_draws = _require_strict_int(self.monte_carlo_draws, "monte_carlo_draws")
            x_exc = _require_strict_int(
                self.monte_carlo_exceedance_count, "monte_carlo_exceedance_count"
            )
            if b_draws < 1 or not (0 <= x_exc <= b_draws):
                raise ValueError(f"Invalid MC draws/exceedances: X={x_exc}, B={b_draws}.")
            p_mc = _require_strict_float(self.monte_carlo_pvalue_estimate, "monte_carlo_pvalue_estimate")
            res_mc = _require_strict_float(self.monte_carlo_resolution, "monte_carlo_resolution")
            expected_p_mc = (1 + x_exc) / (b_draws + 1)
            expected_res = 1.0 / (b_draws + 1)
            if p_mc != expected_p_mc:
                raise ValueError(
                    f"monte_carlo_pvalue_estimate ({p_mc}) != (1+X)/(B+1) ({expected_p_mc})."
                )
            if res_mc != expected_res:
                raise ValueError(
                    f"monte_carlo_resolution ({res_mc}) != 1/(B+1) ({expected_res})."
                )
            ci = tuple(self.monte_carlo_exceedance_probability_ci95)  # type: ignore[arg-type]
            if len(ci) != 2:
                raise ValueError("monte_carlo_exceedance_probability_ci95 must have length 2.")
            lo = _require_strict_float(ci[0], "mc_ci_low")
            hi = _require_strict_float(ci[1], "mc_ci_high")
            phat = x_exc / b_draws
            if not (0.0 <= lo <= phat + 1e-12 and phat - 1e-12 <= hi <= 1.0 and lo <= hi):
                raise ValueError(
                    f"Invalid MC Clopper-Pearson interval [{lo}, {hi}] for X/B={phat}."
                )
            object.__setattr__(self, "monte_carlo_exceedance_probability_ci95", (lo, hi))
            dig = self.monte_carlo_seed_material_digest
            assert isinstance(dig, str)
            if len(dig) != 64 or any(c not in "0123456789abcdef" for c in dig):
                raise ValueError(
                    "monte_carlo_seed_material_digest must be a 64-char lowercase hex SHA-256 digest."
                )
            if self.monte_carlo_generator != "numpy.random.PCG64":
                raise ValueError(
                    f"monte_carlo_generator must be 'numpy.random.PCG64', got {self.monte_carlo_generator!r}."
                )
        else:
            if any(v is not None for v in mc_fields):
                raise ValueError("All Monte Carlo fields must be None unless method is MC.")

        # Holm fields (all jointly present iff CONFIRMATORY_FAMILY_MEMBER).
        h_num, h_den = _validate_reduced_rational_pair(
            self.holm_adjusted_pvalue_numerator,
            self.holm_adjusted_pvalue_denominator,
            "holm_adjusted_pvalue",
            allow_none=not is_conf,
            min_num=0,
        )
        hm_num, hm_den = _validate_reduced_rational_pair(
            self.holm_family_min_attainable_pvalue_numerator,
            self.holm_family_min_attainable_pvalue_denominator,
            "holm_family_min_attainable_pvalue",
            allow_none=not is_conf,
            min_num=1,
        )
        if is_conf:
            assert ex_num is not None and ex_den is not None
            assert h_num is not None and h_den is not None
            assert hm_num is not None and hm_den is not None
            step_i = _require_strict_int(self.holm_step_index, "holm_step_index")
            if step_i < 1:
                raise ValueError(f"holm_step_index must be >= 1, got {step_i}.")
            h_q = Fraction(h_num, h_den)
            ex_q = Fraction(ex_num, ex_den)
            hm_q = Fraction(hm_num, hm_den)
            if h_q < ex_q:
                raise ValueError(
                    f"holm_adjusted_pvalue ({h_q}) < exact_pvalue ({ex_q})."
                )
            if self.holm_adjusted_pvalue_display != (h_num / h_den):
                raise ValueError("holm_adjusted_pvalue_display mismatch with stored integers.")
            if self.holm_family_min_attainable_pvalue_display != (hm_num / hm_den):
                raise ValueError(
                    "holm_family_min_attainable_pvalue_display mismatch with stored integers."
                )
            rej = _require_strict_bool(self.holm_rejected_null, "holm_rejected_null")
            if rej != (h_q <= alpha_q):
                raise ValueError("holm_rejected_null contradicts exact rational comparison.")
            s1_att = _require_strict_bool(
                self.holm_step1_alpha_attainable, "holm_step1_alpha_attainable"
            )
            if s1_att != (hm_q <= alpha_q):
                raise ValueError(
                    "holm_step1_alpha_attainable contradicts exact rational comparison."
                )
            if rej and qdir == 0:
                raise ValueError("holm_rejected_null=True cannot occur with quantized_paired_sum == 0.")
        else:
            if any(
                v is not None
                for v in (
                    self.holm_step_index,
                    self.holm_adjusted_pvalue_display,
                    self.holm_rejected_null,
                    self.holm_family_min_attainable_pvalue_display,
                    self.holm_step1_alpha_attainable,
                )
            ):
                raise ValueError("All Holm fields must be None unless CONFIRMATORY_FAMILY_MEMBER.")

        # 10. Classification compatibility (D2: universal states valid on all metrics).
        cls = self.evidence_classification
        if cls in UNIVERSAL_EVIDENCE_CLASSIFICATIONS:
            if cls == MetricEvidenceClassification.INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED:
                if role != HypothesisRole.NOT_TESTED:
                    raise ValueError(
                        "INFERENCE_NOT_APPLICABLE_DETERMINISTIC_OR_SINGLE_SEED requires role NOT_TESTED."
                    )
            else:
                if role != HypothesisRole.EXPLORATORY_UNADJUSTED:
                    raise ValueError(
                        "CONFIRMATORY_INFERENCE_SUPPRESSED requires role EXPLORATORY_UNADJUSTED."
                    )
        else:
            if role != HypothesisRole.CONFIRMATORY_FAMILY_MEMBER:
                raise ValueError(
                    f"Inferential classification {cls.value} requires role CONFIRMATORY_FAMILY_MEMBER."
                )
            if is_mcnemar:
                if cls not in MCNEMAR_NULL_CLASSIFICATIONS:
                    raise ValueError(
                        f"McNemar hypothesis cannot carry classification {cls.value}."
                    )
                expected_cls = (
                    MetricEvidenceClassification.NO_HOLM_REJECTION_OF_MCNEMAR_NULL
                    if not self.holm_rejected_null
                    else (
                        MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_FEWER_CANDIDATE_NONCONTAINMENT_SEEDS
                        if qdir < 0
                        else MetricEvidenceClassification.HOLM_REJECTS_MCNEMAR_NULL_MORE_CANDIDATE_NONCONTAINMENT_SEEDS
                    )
                )
            else:
                if cls not in SYMMETRY_NULL_CLASSIFICATIONS:
                    raise ValueError(
                        f"Sign-flip hypothesis cannot carry classification {cls.value}."
                    )
                expected_cls = (
                    MetricEvidenceClassification.NO_HOLM_REJECTION_OF_SYMMETRY_NULL
                    if not self.holm_rejected_null
                    else (
                        MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_NEGATIVE
                        if qdir < 0
                        else MetricEvidenceClassification.HOLM_REJECTS_SYMMETRY_NULL_QUANTIZED_SUM_POSITIVE
                    )
                )
            if cls != expected_cls:
                raise ValueError(
                    f"evidence_classification {cls.value} contradicts expected {expected_cls.value}."
                )

        _check_forbidden_claims(self.null_hypothesis, "null_hypothesis")
        _check_forbidden_claims(self.validity_assumptions, "validity_assumptions")

    @property
    def exact_pvalue(self) -> Fraction | None:
        if self.exact_pvalue_numerator is None or self.exact_pvalue_denominator is None:
            return None
        return Fraction(self.exact_pvalue_numerator, self.exact_pvalue_denominator)

    @property
    def min_attainable_pvalue(self) -> Fraction | None:
        if (
            self.min_attainable_pvalue_numerator is None
            or self.min_attainable_pvalue_denominator is None
        ):
            return None
        return Fraction(self.min_attainable_pvalue_numerator, self.min_attainable_pvalue_denominator)

    @property
    def holm_adjusted_pvalue(self) -> Fraction | None:
        if (
            self.holm_adjusted_pvalue_numerator is None
            or self.holm_adjusted_pvalue_denominator is None
        ):
            return None
        return Fraction(
            self.holm_adjusted_pvalue_numerator, self.holm_adjusted_pvalue_denominator
        )

    @property
    def holm_family_min_attainable_pvalue(self) -> Fraction | None:
        if (
            self.holm_family_min_attainable_pvalue_numerator is None
            or self.holm_family_min_attainable_pvalue_denominator is None
        ):
            return None
        return Fraction(
            self.holm_family_min_attainable_pvalue_numerator,
            self.holm_family_min_attainable_pvalue_denominator,
        )

    @property
    def alpha_fraction(self) -> Fraction:
        return Fraction(self.alpha_numerator, self.alpha_denominator)


@dataclass(frozen=True)
class PairedMetricComparison:
    """Descriptive paired comparison (candidate - baseline) across R matched CRN seeds.

    `exact_sign_pvalue` is an exploratory directional diagnostic testing P(S=-1)=P(S=+1)
    under seed independence alone (magnitude-insensitive). Sign-flip and McNemar p-values
    live exclusively on `CandidateMetricHypothesisResult`.
    """

    metric_name: str
    units: str
    sample_size: int
    effective_nonzero_pair_count: int
    tied_pair_count: int
    mean_delta: float
    std_delta_sample: float | None
    min_delta: float
    median_delta: float
    max_delta: float
    delta_ci95_low: float | None
    delta_ci95_high: float | None
    wins_candidate_better: int
    ties: int
    losses_candidate_worse: int
    exact_sign_pvalue: float | None


@dataclass(frozen=True)
class PairedContainmentComparison:
    """Paired binary containment table plus all-seed restricted & jointly-contained deltas."""

    sample_size: int
    concordant_both_contained: int  # n11
    candidate_only_contained: int  # n10 (baseline-only non-contained: n_bc)
    baseline_only_contained: int  # n01 (candidate-only non-contained: n_cb)
    concordant_both_not_contained: int  # n00
    discordant_count: int
    non_containment_rate_delta: float
    exact_mcnemar_pvalue_numerator: int | None
    exact_mcnemar_pvalue_denominator: int | None
    exact_mcnemar_pvalue_display: float | None
    restricted_containment_time_delta: PairedMetricComparison
    jointly_contained_time_delta: PairedMetricComparison | None

    @property
    def exact_mcnemar_pvalue(self) -> Fraction | None:
        if (
            self.exact_mcnemar_pvalue_numerator is None
            or self.exact_mcnemar_pvalue_denominator is None
        ):
            return None
        return Fraction(
            self.exact_mcnemar_pvalue_numerator, self.exact_mcnemar_pvalue_denominator
        )


@dataclass(frozen=True)
class PairedBaselineComparison:
    """Orthogonal descriptive relation and metric-level hypothesis evidence vs nearest_feasible."""

    candidate_id: str
    baseline_candidate_id: str
    empirical_relation: EmpiricalBaselineRelation
    empirical_deciding_tier_name: str | None
    empirical_deciding_metric_name: str | None
    paired_metrics: Mapping[str, PairedMetricComparison]
    containment_comparison: PairedContainmentComparison
    metric_evidence: Mapping[str, CandidateMetricHypothesisResult]
    holm_rejected_metrics_quantized_sum_negative: tuple[str, ...] | None
    holm_rejected_metrics_quantized_sum_positive: tuple[str, ...] | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "paired_metrics", freeze_nested(dict(self.paired_metrics)))
        object.__setattr__(self, "metric_evidence", freeze_nested(dict(self.metric_evidence)))
        if self.holm_rejected_metrics_quantized_sum_negative is not None:
            object.__setattr__(
                self,
                "holm_rejected_metrics_quantized_sum_negative",
                tuple(self.holm_rejected_metrics_quantized_sum_negative),
            )
        if self.holm_rejected_metrics_quantized_sum_positive is not None:
            object.__setattr__(
                self,
                "holm_rejected_metrics_quantized_sum_positive",
                tuple(self.holm_rejected_metrics_quantized_sum_positive),
            )


@dataclass(frozen=True)
class RankedCandidateRecord:
    """One EVALUATED candidate with empirical rank, statistical summaries & baseline comparison."""

    candidate_id: str
    canonical_signature: CandidateSignature
    tactical_signature: TacticalSignature
    category: CandidateCategory
    secondary_categories: tuple[CandidateCategory, ...]
    is_mandatory_anchor: bool
    mandatory_anchor_roles: tuple[str, ...]
    objective_rank: int
    dense_objective_rank: int
    tied_with_candidate_ids: tuple[str, ...]
    aggregate_objective_key: AggregateLexicographicObjectiveKey
    statistical_summary: CandidateStatisticalSummary
    baseline_comparison: PairedBaselineComparison
    evaluation_record: CandidateEvaluationRecord

    def __post_init__(self) -> None:
        object.__setattr__(self, "secondary_categories", tuple(self.secondary_categories))
        object.__setattr__(self, "mandatory_anchor_roles", tuple(self.mandatory_anchor_roles))
        object.__setattr__(self, "tied_with_candidate_ids", tuple(self.tied_with_candidate_ids))


@dataclass(frozen=True)
class ExcludedCandidateRecord:
    """Non-EVALUATED candidate excluded from ranking (retained for audit transparency)."""

    candidate_id: str
    canonical_signature: CandidateSignature
    status: CandidateEvaluationStatus
    is_mandatory_anchor: bool
    mandatory_anchor_roles: tuple[str, ...]
    error_type: str | None
    error_message: str | None
    evaluation_record: CandidateEvaluationRecord


@dataclass(frozen=True)
class CandidateRankingResult:
    """Immutable Phase 7.2.3.2 ranking and orthogonal statistical evidence result (Rev 2.3)."""

    decision_context: DecisionContextIdentity
    ranking_config: RankingConfig
    spread_model_name: str
    spread_model_crn_mode: str
    follow_on_policy_name: str
    effective_asset_tier_enabled: bool
    effective_cost_tier_enabled: bool
    context_asset_tier_available: bool
    context_cost_tier_available: bool
    tier_ablation_override_active: bool
    asset_catalogue_matches_generation: bool | None
    generation_asset_catalogue_digest: str | None
    generation_asset_provenance_kind: str | None
    official_ranking_scope: str
    operational_validation_status: OperationalValidationStatus
    operational_certification: bool
    batch_completeness: RankingCompletenessStatus
    batch_incompleteness_reasons: tuple[BatchIncompletenessReason, ...]
    inference_applicability: InferenceApplicability
    confirmatory_inference: ConfirmatoryInferenceStatus
    confirmatory_suppression_reasons: tuple[ConfirmatorySuppressionReason, ...]
    prespecified_family_cardinality: int | None
    confirmatory_family_cardinality: int | None
    monte_carlo_hypothesis_count: int
    metric_hypotheses: tuple[CandidateMetricHypothesisResult, ...]
    ranked_candidates: tuple[RankedCandidateRecord, ...]
    excluded_candidates: tuple[ExcludedCandidateRecord, ...]
    best_objective_candidate_ids: tuple[str, ...]
    official_ranking_eligible: bool
    official_ineligibility_reasons: tuple[str, ...]
    official_winner_candidate_id: str | None
    winner_resolved_from_objective_tie: bool
    mandatory_anchor_candidate_ids: Mapping[str, str]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    source_batch_warnings: tuple[str, ...]
    source_batch_limitations: tuple[str, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # 1. Operational scope, certification, and strict core types.
        if self.operational_certification is not False:
            raise ValueError("operational_certification must always be False.")
        if self.official_ranking_scope != OFFICIAL_RANKING_SCOPE:
            raise ValueError(
                f"official_ranking_scope must equal OFFICIAL_RANKING_SCOPE, got {self.official_ranking_scope!r}."
            )
        if self.operational_validation_status != (
            OperationalValidationStatus.NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES
        ):
            raise ValueError(
                "operational_validation_status must be NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES."
            )
        if not isinstance(self.decision_context, DecisionContextIdentity):
            raise TypeError(
                f"decision_context must be DecisionContextIdentity, got {type(self.decision_context).__name__}."
            )
        if not isinstance(self.ranking_config, RankingConfig):
            raise TypeError(
                f"ranking_config must be RankingConfig, got {type(self.ranking_config).__name__}."
            )
        for sname in ("spread_model_name", "spread_model_crn_mode", "follow_on_policy_name"):
            sval = getattr(self, sname)
            if not isinstance(sval, str) or not sval.strip():
                raise ValueError(f"CandidateRankingResult.{sname} must be a non-empty string.")
        if self.spread_model_name != self.decision_context.spread_model_name:
            raise ValueError(
                f"spread_model_name ({self.spread_model_name!r}) != "
                f"decision_context.spread_model_name ({self.decision_context.spread_model_name!r})."
            )
        if self.follow_on_policy_name != self.decision_context.follow_on_policy_name:
            raise ValueError(
                f"follow_on_policy_name ({self.follow_on_policy_name!r}) != "
                f"decision_context.follow_on_policy_name ({self.decision_context.follow_on_policy_name!r})."
            )
        if (
            self.spread_model_crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
            and self.decision_context.step_indexed_crn is not True
        ):
            raise ValueError(
                "VERIFIED_CELLWISE_STEP_INDEXED_CRN requires decision_context.step_indexed_crn=True."
            )
        if (
            self.spread_model_crn_mode == "DETERMINISTIC_PHYSICS_NO_RNG"
            and self.decision_context.step_indexed_crn is not False
        ):
            raise ValueError(
                "DETERMINISTIC_PHYSICS_NO_RNG requires decision_context.step_indexed_crn=False."
            )
        for bname in (
            "effective_asset_tier_enabled",
            "effective_cost_tier_enabled",
            "context_asset_tier_available",
            "context_cost_tier_available",
            "tier_ablation_override_active",
            "official_ranking_eligible",
            "winner_resolved_from_objective_tie",
        ):
            _require_strict_bool(getattr(self, bname), bname)

        incomp_r = tuple(self.batch_incompleteness_reasons)
        supp_r = tuple(self.confirmatory_suppression_reasons)
        inelig_r = tuple(self.official_ineligibility_reasons)
        hyps = tuple(self.metric_hypotheses)
        ranked = tuple(self.ranked_candidates)
        excluded = tuple(self.excluded_candidates)
        best_ids = tuple(self.best_objective_candidate_ids)
        warns = tuple(self.warnings)
        lims = tuple(self.limitations)

        object.__setattr__(self, "batch_incompleteness_reasons", incomp_r)
        object.__setattr__(self, "confirmatory_suppression_reasons", supp_r)
        object.__setattr__(self, "metric_hypotheses", hyps)
        object.__setattr__(self, "ranked_candidates", ranked)
        object.__setattr__(self, "excluded_candidates", excluded)
        object.__setattr__(self, "best_objective_candidate_ids", best_ids)
        object.__setattr__(self, "official_ineligibility_reasons", inelig_r)
        object.__setattr__(
            self,
            "mandatory_anchor_candidate_ids",
            freeze_nested(dict(self.mandatory_anchor_candidate_ids)),
        )
        object.__setattr__(self, "warnings", warns)
        object.__setattr__(self, "limitations", lims)
        object.__setattr__(self, "source_batch_warnings", tuple(self.source_batch_warnings))
        object.__setattr__(self, "source_batch_limitations", tuple(self.source_batch_limitations))
        object.__setattr__(self, "diagnostics", freeze_nested(dict(self.diagnostics)))

        # 2. Mandatory leading scope limitations block (exact order, positions 0..6).
        if len(lims) < len(REQUIRED_SCOPE_LIMITATIONS) or (
            lims[: len(REQUIRED_SCOPE_LIMITATIONS)] != REQUIRED_SCOPE_LIMITATIONS
        ):
            raise ValueError(
                "CandidateRankingResult.limitations must begin with the exact "
                "REQUIRED_SCOPE_LIMITATIONS block in canonical order."
            )

        # 2b. Asset identity tri-state consistency & config opt-in.
        matches = self.asset_catalogue_matches_generation
        gen_dig = self.generation_asset_catalogue_digest
        gen_prov = self.generation_asset_provenance_kind
        if matches is not None and not isinstance(matches, bool):
            raise TypeError(
                "asset_catalogue_matches_generation must be bool or None, "
                f"got {type(matches).__name__} ({matches!r})."
            )
        if matches is None:
            if gen_dig is not None or gen_prov is not None:
                raise ValueError(
                    "When asset_catalogue_matches_generation is None (unverified), "
                    "generation_asset_catalogue_digest and generation_asset_provenance_kind "
                    "must both be None."
                )
        else:
            if not isinstance(gen_prov, str) or not gen_prov.strip():
                raise ValueError(
                    "generation_asset_provenance_kind must be a non-empty string when "
                    "asset_catalogue_matches_generation is bool."
                )
            if gen_dig is None:
                if gen_prov != "UNAVAILABLE":
                    raise ValueError(
                        "generation_asset_provenance_kind must be 'UNAVAILABLE' when "
                        "generation_asset_catalogue_digest is None."
                    )
            else:
                if not isinstance(gen_dig, str) or not gen_dig.strip():
                    raise ValueError(
                        "generation_asset_catalogue_digest must be a non-empty string or None."
                    )
                if gen_prov == "UNAVAILABLE":
                    raise ValueError(
                        "generation_asset_provenance_kind cannot be 'UNAVAILABLE' when "
                        "generation_asset_catalogue_digest is populated."
                    )
            actual_match = (
                gen_dig == self.decision_context.asset_catalogue_digest
                and gen_prov == self.decision_context.asset_provenance_kind
            )
            if matches is True and not actual_match:
                raise ValueError(
                    "asset_catalogue_matches_generation=True contradicts "
                    "decision_context vs generation asset identity."
                )
            if matches is False and actual_match:
                raise ValueError(
                    "asset_catalogue_matches_generation=False contradicts "
                    "matching decision_context and generation asset identity."
                )
        if matches is not True and not self.ranking_config.allow_exploratory_asset_catalogue_mismatch:
            raise ValueError(
                f"asset_catalogue_matches_generation={matches!r} requires "
                "ranking_config.allow_exploratory_asset_catalogue_mismatch=True."
            )

        # 2c. Tier availability and tier-override consistency.
        if (
            self.decision_context.forbid_synthetic_assets
            and self.decision_context.asset_provenance_kind == "SYNTHETIC"
            and self.context_asset_tier_available
        ):
            raise ValueError(
                "context_asset_tier_available cannot be True when decision_context forbids synthetic assets."
            )
        if (
            self.decision_context.asset_provenance_kind == "UNAVAILABLE"
            and self.context_asset_tier_available
        ):
            raise ValueError(
                "context_asset_tier_available cannot be True when asset_provenance_kind='UNAVAILABLE'."
            )
        if self.ranking_config.include_asset_tier is True and not self.context_asset_tier_available:
            raise ValueError(
                "ranking_config.include_asset_tier=True cannot coexist with "
                "context_asset_tier_available=False."
            )
        if self.ranking_config.include_cost_tier is True and not self.context_cost_tier_available:
            raise ValueError(
                "ranking_config.include_cost_tier=True cannot coexist with "
                "context_cost_tier_available=False."
            )
        expected_eff_asset = (
            self.context_asset_tier_available
            if self.ranking_config.include_asset_tier is None
            else self.ranking_config.include_asset_tier
        )
        if self.effective_asset_tier_enabled != expected_eff_asset:
            raise ValueError(
                f"effective_asset_tier_enabled ({self.effective_asset_tier_enabled}) != "
                f"expected ({expected_eff_asset})."
            )
        expected_eff_cost = (
            self.context_cost_tier_available
            if self.ranking_config.include_cost_tier is None
            else self.ranking_config.include_cost_tier
        )
        if self.effective_cost_tier_enabled != expected_eff_cost:
            raise ValueError(
                f"effective_cost_tier_enabled ({self.effective_cost_tier_enabled}) != "
                f"expected ({expected_eff_cost})."
            )
        expected_ablation = (
            self.context_asset_tier_available and not self.effective_asset_tier_enabled
        ) or (self.context_cost_tier_available and not self.effective_cost_tier_enabled)
        if self.tier_ablation_override_active != expected_ablation:
            raise ValueError(
                f"tier_ablation_override_active ({self.tier_ablation_override_active}) != "
                f"expected ({expected_ablation})."
            )

        # 2d. Ranked candidates, excluded candidates, comparison-context integrity, & mandatory anchors.
        dctx = self.decision_context
        r_count = len(dctx.rollout_seeds)
        if r_count < 1:
            raise ValueError("decision_context.rollout_seeds must contain at least 1 entry.")
        if self.spread_model_crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN" and r_count >= 2:
            if any(
                isinstance(s, (bool, np.bool_)) or not isinstance(s, int) or s < 0
                for s in dctx.rollout_seeds
            ):
                raise ValueError(
                    "VERIFIED_CELLWISE_STEP_INDEXED_CRN multi-seed result requires non-negative "
                    f"integer rollout_seeds (got {dctx.rollout_seeds!r})."
                )
            if len(set(dctx.rollout_seeds)) != r_count:
                raise ValueError(
                    "VERIFIED_CELLWISE_STEP_INDEXED_CRN multi-seed result requires distinct "
                    f"rollout_seeds (got {dctx.rollout_seeds!r})."
                )

        for role in ("no_new_dispatch", "nearest_feasible"):
            aid = self.mandatory_anchor_candidate_ids.get(role)
            if not isinstance(aid, str) or not aid.strip():
                raise ValueError(
                    f"mandatory_anchor_candidate_ids missing valid candidate_id for role {role!r}."
                )
        no_disp_cid = self.mandatory_anchor_candidate_ids["no_new_dispatch"]
        base_cid = self.mandatory_anchor_candidate_ids["nearest_feasible"]

        ranked_ids: set[str] = set()
        sig_by_cid: dict[str, CandidateSignature] = {}
        for rr in ranked:
            if not isinstance(rr, RankedCandidateRecord):
                raise TypeError(
                    f"ranked_candidates entries must be RankedCandidateRecord, got {type(rr).__name__}."
                )
            if rr.candidate_id in ranked_ids:
                raise ValueError(f"Duplicate candidate_id {rr.candidate_id!r} in ranked_candidates.")
            ev_rec = rr.evaluation_record
            if ev_rec.candidate_id != rr.candidate_id:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} != evaluation_record.candidate_id {ev_rec.candidate_id!r}."
                )
            if ev_rec.canonical_signature != rr.canonical_signature:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} canonical_signature disagrees with evaluation_record."
                )
            if rr.statistical_summary.candidate_id != rr.candidate_id:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} != statistical_summary.candidate_id "
                    f"{rr.statistical_summary.candidate_id!r}."
                )
            if rr.baseline_comparison.candidate_id != rr.candidate_id:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} != baseline_comparison.candidate_id "
                    f"{rr.baseline_comparison.candidate_id!r}."
                )
            if ev_rec.status != CandidateEvaluationStatus.EVALUATED:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} has non-EVALUATED status "
                    f"{ev_rec.status.value}."
                )
            agg_key = rr.aggregate_objective_key
            stat_sum = rr.statistical_summary
            if (
                agg_key.asset_tier_enabled != self.effective_asset_tier_enabled
                or agg_key.cost_tier_enabled != self.effective_cost_tier_enabled
            ):
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} aggregate_objective_key tier flags "
                    "disagree with result effective tier flags."
                )
            if (
                stat_sum.context_asset_tier_available != self.context_asset_tier_available
                or stat_sum.context_cost_tier_available != self.context_cost_tier_available
            ):
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} statistical_summary tier availability "
                    "disagrees with result context tier availability."
                )
            if agg_key.decision_context_id != dctx.decision_context_id:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} aggregate_objective_key.decision_context_id "
                    f"({agg_key.decision_context_id!r}) != result decision_context_id ({dctx.decision_context_id!r})."
                )
            if (
                agg_key.sample_size != r_count
                or stat_sum.sample_size != r_count
                or stat_sum.containment.sample_size != r_count
            ):
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} sample_size disagrees with rollout_seeds count ({r_count})."
                )
            if (
                agg_key.evaluation_horizon_steps != dctx.rollout_horizon_steps
                or agg_key.start_step != dctx.start_step
                or agg_key.causal_mode != dctx.causal_mode
            ):
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} aggregate_objective_key context fields "
                    "disagree with decision_context."
                )
            if ev_rec.requested_horizon_steps != dctx.rollout_horizon_steps:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} requested_horizon_steps "
                    f"({ev_rec.requested_horizon_steps}) != decision_context.rollout_horizon_steps "
                    f"({dctx.rollout_horizon_steps})."
                )
            if tuple(ev_rec.rollout_replication_seeds) != dctx.rollout_seeds:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} rollout_replication_seeds "
                    f"{ev_rec.rollout_replication_seeds} != decision_context.rollout_seeds {dctx.rollout_seeds}."
                )
            if len(ev_rec.replications) != r_count:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} has {len(ev_rec.replications)} replications, "
                    f"expected {r_count}."
                )

            reps = ev_rec.replications
            for rep_idx, rep in enumerate(reps):
                if rep.replication_index != rep_idx:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} has "
                        f"replication_index={rep.replication_index}."
                    )
                exp_seed = dctx.rollout_seeds[rep_idx]
                if rep.rollout_seed != exp_seed:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} rollout_seed "
                        f"{rep.rollout_seed!r} != {exp_seed!r}."
                    )
                if (
                    self.spread_model_crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
                    and rep.effective_crn_seed != exp_seed
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} effective_crn_seed "
                        f"{rep.effective_crn_seed!r} != {exp_seed!r}."
                    )
                rm = rep.metrics
                if rep.comparison_context != rm.comparison_context:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} "
                        "comparison_context disagrees with metrics.comparison_context."
                    )
                rctx = rep.comparison_context
                if (
                    rctx.checkpoint_digest != dctx.legacy_checkpoint_digest
                    or rctx.grid_identity != dctx.grid_identity
                    or rctx.start_step != dctx.start_step
                    or rctx.evaluation_horizon_steps != dctx.rollout_horizon_steps
                    or rctx.causal_mode != dctx.causal_mode
                    or rctx.asset_catalogue_digest != dctx.asset_catalogue_digest
                    or rctx.asset_provenance_kind != dctx.asset_provenance_kind
                    or rctx.forbid_synthetic_assets != dctx.forbid_synthetic_assets
                    or rctx.objective_schema_version != dctx.objective_schema_version
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} comparison_context "
                        "disagrees with result decision_context."
                    )
                if (
                    rm.asset_tier_enabled != self.context_asset_tier_available
                    or rm.cost_tier_enabled != self.context_cost_tier_available
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} tier flags "
                        "disagree with result context tier availability."
                    )
                if rm.containment_status not in (
                    ContainmentStatus.CONTAINED_WITHIN_HORIZON,
                    ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON,
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} has non-rankable "
                        f"containment_status={rm.containment_status.value}."
                    )
                if rm.rollout_steps_executed <= 0:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} has "
                        "rollout_steps_executed <= 0."
                    )
                if dctx.forbid_synthetic_assets and rm.contains_synthetic_assets and rm.asset_tier_enabled:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} replication {rep_idx} has "
                        "asset_tier_enabled=True with synthetic assets while forbid_synthetic_assets=True."
                    )

            # Verify objective key & statistical summary means agree with underlying replications.
            ign_mean = math.fsum(float(rep.metrics.rollout_new_ignited_area_ha) for rep in reps) / r_count
            act_mean = math.fsum(float(rep.metrics.final_active_burning_area_ha) for rep in reps) / r_count
            k_cont = sum(
                1
                for rep in reps
                if rep.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
            )
            nk_cont = r_count - k_cont
            nc_rate = nk_cont / r_count
            rest_mean = (
                math.fsum(
                    float(rep.metrics.containment_time_minutes)  # type: ignore[arg-type]
                    if rep.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON
                    else agg_key.horizon_minutes
                    for rep in reps
                )
                / r_count
            )
            for label, observed, expected in (
                ("new_ignited_area_ha stat mean", stat_sum.new_ignited_area_ha.mean, ign_mean),
                ("new_ignited_area_ha key mean", agg_key.rollout_new_ignited_area_ha_mean, ign_mean),
                ("final_active_burning_area_ha stat mean", stat_sum.final_active_burning_area_ha.mean, act_mean),
                ("final_active_burning_area_ha key mean", agg_key.final_active_burning_area_ha_mean, act_mean),
                ("non_containment_rate stat", stat_sum.containment.non_containment_rate, nc_rate),
                ("non_containment_rate key", agg_key.non_containment_rate, nc_rate),
                (
                    "restricted_containment_time_minutes stat mean",
                    stat_sum.containment.restricted_containment_time_summary.mean,
                    rest_mean,
                ),
                (
                    "restricted_containment_time_minutes key mean",
                    agg_key.restricted_containment_time_minutes_mean,
                    rest_mean,
                ),
            ):
                if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} {label} ({observed}) contradicts "
                        f"replication metrics ({expected})."
                    )
            if (
                stat_sum.containment.contained_count != k_cont
                or stat_sum.containment.non_contained_count != nk_cont
            ):
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} containment counts disagree with replications."
                )
            if self.context_asset_tier_available:
                if (
                    stat_sum.new_exposed_criticality_sum is None
                    or stat_sum.new_exposed_assets_count is None
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} missing asset statistical summaries."
                    )
                crit_mean = (
                    math.fsum(
                        float(rep.metrics.rollout_new_exposed_criticality_sum)  # type: ignore[arg-type]
                        for rep in reps
                    )
                    / r_count
                )
                cnt_mean = (
                    math.fsum(
                        float(rep.metrics.rollout_new_exposed_assets_count)  # type: ignore[arg-type]
                        for rep in reps
                    )
                    / r_count
                )
                if not math.isclose(
                    stat_sum.new_exposed_criticality_sum.mean, crit_mean, rel_tol=1e-12, abs_tol=1e-12
                ) or not math.isclose(
                    stat_sum.new_exposed_assets_count.mean, cnt_mean, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} asset statistical summary means "
                        "contradict replication metrics."
                    )
                if self.effective_asset_tier_enabled:
                    if not math.isclose(
                        float(agg_key.newly_exposed_criticality_sum_mean),  # type: ignore[arg-type]
                        crit_mean,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ) or not math.isclose(
                        float(agg_key.newly_exposed_assets_count_mean),  # type: ignore[arg-type]
                        cnt_mean,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Ranked candidate {rr.candidate_id!r} asset objective key means "
                            "contradict replication metrics."
                        )
            if self.context_cost_tier_available:
                if stat_sum.capacity_consumed_units is None or stat_sum.travel_distance_m is None:
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} missing cost statistical summaries."
                    )
                cap_mean = (
                    math.fsum(
                        float(rep.metrics.rollout_capacity_consumed_units)  # type: ignore[arg-type]
                        for rep in reps
                    )
                    / r_count
                )
                dist_mean = (
                    math.fsum(
                        float(rep.metrics.rollout_travel_distance_m)  # type: ignore[arg-type]
                        for rep in reps
                    )
                    / r_count
                )
                if not math.isclose(
                    stat_sum.capacity_consumed_units.mean, cap_mean, rel_tol=1e-12, abs_tol=1e-12
                ) or not math.isclose(
                    stat_sum.travel_distance_m.mean, dist_mean, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"Ranked candidate {rr.candidate_id!r} cost statistical summary means "
                        "contradict replication metrics."
                    )
                if self.effective_cost_tier_enabled:
                    if not math.isclose(
                        float(agg_key.rollout_capacity_consumed_units_mean),  # type: ignore[arg-type]
                        cap_mean,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ) or not math.isclose(
                        float(agg_key.rollout_travel_distance_m_mean),  # type: ignore[arg-type]
                        dist_mean,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Ranked candidate {rr.candidate_id!r} cost objective key means "
                            "contradict replication metrics."
                        )

            ranked_ids.add(rr.candidate_id)
            sig_by_cid[rr.candidate_id] = rr.canonical_signature

        excluded_ids: set[str] = set()
        excluded_statuses: set[CandidateEvaluationStatus] = set()
        for ex in excluded:
            if not isinstance(ex, ExcludedCandidateRecord):
                raise TypeError(
                    f"excluded_candidates entries must be ExcludedCandidateRecord, got {type(ex).__name__}."
                )
            if ex.candidate_id in excluded_ids:
                raise ValueError(f"Duplicate candidate_id {ex.candidate_id!r} in excluded_candidates.")
            if ex.candidate_id in ranked_ids:
                raise ValueError(
                    f"Candidate {ex.candidate_id!r} cannot appear in both ranked_candidates and excluded_candidates."
                )
            if ex.status == CandidateEvaluationStatus.EVALUATED:
                raise ValueError(
                    f"Excluded candidate {ex.candidate_id!r} cannot have status EVALUATED."
                )
            if ex.evaluation_record.candidate_id != ex.candidate_id:
                raise ValueError(
                    f"Excluded candidate {ex.candidate_id!r} != evaluation_record.candidate_id "
                    f"{ex.evaluation_record.candidate_id!r}."
                )
            if ex.evaluation_record.canonical_signature != ex.canonical_signature:
                raise ValueError(
                    f"Excluded candidate {ex.candidate_id!r} canonical_signature disagrees with evaluation_record."
                )
            if ex.evaluation_record.status != ex.status:
                raise ValueError(
                    f"Excluded candidate {ex.candidate_id!r} status ({ex.status.value}) != "
                    f"evaluation_record.status ({ex.evaluation_record.status.value})."
                )
            if ex.is_mandatory_anchor or ex.mandatory_anchor_roles:
                raise ValueError(
                    f"Excluded candidate {ex.candidate_id!r} cannot be a mandatory anchor."
                )
            excluded_ids.add(ex.candidate_id)
            excluded_statuses.add(ex.status)

        for role, aid in self.mandatory_anchor_candidate_ids.items():
            if not isinstance(aid, str) or not aid.strip():
                raise ValueError(
                    f"mandatory_anchor_candidate_ids has invalid candidate_id for role {role!r}."
                )
            if aid in excluded_ids or aid not in ranked_ids:
                raise ValueError(
                    f"Mandatory anchor {role!r} ({aid!r}) must be present in ranked_candidates "
                    "and absent from excluded_candidates."
                )
        for rr in ranked:
            if rr.baseline_comparison.baseline_candidate_id != base_cid:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} baseline_comparison.baseline_candidate_id "
                    f"({rr.baseline_comparison.baseline_candidate_id!r}) != nearest_feasible ({base_cid!r})."
                )

        # Verify canonical lexicographic ordering, ranks, ties, and best_objective_candidate_ids.
        float_tol = self.ranking_config.float_tol
        expected_order = sorted(
            ranked,
            key=lambda r: (
                r.aggregate_objective_key.as_comparison_tuple(float_tol=float_tol),
                r.canonical_signature,
                r.candidate_id,
            ),
        )
        if [r.candidate_id for r in ranked] != [r.candidate_id for r in expected_order]:
            raise ValueError(
                "ranked_candidates is not ordered by canonical lexicographic objective key."
            )
        tuple_groups: dict[tuple[Any, ...], list[str]] = {}
        for rr in ranked:
            tk = rr.aggregate_objective_key.as_comparison_tuple(float_tol=float_tol)
            tuple_groups.setdefault(tk, []).append(rr.candidate_id)
        prev_tk: tuple[Any, ...] | None = None
        exp_comp_rank = 0
        exp_dense_rank = 0
        for pos, rr in enumerate(ranked, start=1):
            tk = rr.aggregate_objective_key.as_comparison_tuple(float_tol=float_tol)
            if tk != prev_tk:
                exp_comp_rank = pos
                exp_dense_rank += 1
                prev_tk = tk
            exp_tied = tuple(cid for cid in tuple_groups[tk] if cid != rr.candidate_id)
            if rr.objective_rank != exp_comp_rank:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} objective_rank ({rr.objective_rank}) != "
                    f"expected ({exp_comp_rank})."
                )
            if rr.dense_objective_rank != exp_dense_rank:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} dense_objective_rank ({rr.dense_objective_rank}) != "
                    f"expected ({exp_dense_rank})."
                )
            if rr.tied_with_candidate_ids != exp_tied:
                raise ValueError(
                    f"Ranked candidate {rr.candidate_id!r} tied_with_candidate_ids "
                    f"{rr.tied_with_candidate_ids} != expected {exp_tied}."
                )

        rank1_ids = tuple(rr.candidate_id for rr in ranked if rr.objective_rank == 1)
        if not best_ids or best_ids != rank1_ids:
            raise ValueError(
                f"best_objective_candidate_ids {best_ids} inconsistent with rank-1 candidates {rank1_ids}."
            )

        # 3 & 13. Completeness/reason non-contradiction.
        if not isinstance(self.batch_completeness, RankingCompletenessStatus):
            raise TypeError("batch_completeness must be RankingCompletenessStatus.")
        for r_item in incomp_r:
            if not isinstance(r_item, BatchIncompletenessReason):
                raise TypeError("batch_incompleteness_reasons entries must be BatchIncompletenessReason.")
        if self.batch_completeness == RankingCompletenessStatus.COMPLETE:
            if incomp_r:
                raise ValueError(
                    f"COMPLETE batch cannot carry batch_incompleteness_reasons: {incomp_r}."
                )
            if excluded:
                raise ValueError(
                    f"COMPLETE batch cannot carry excluded_candidates (got {len(excluded)})."
                )
        else:
            if not incomp_r:
                raise ValueError(
                    "INCOMPLETE batch must carry at least one BatchIncompletenessReason."
                )
            if self.ranking_config.require_complete_batch:
                raise ValueError(
                    "INCOMPLETE CandidateRankingResult cannot carry "
                    "ranking_config.require_complete_batch=True."
                )
        if BatchIncompletenessReason.RECORD_COUNT_MISMATCH in incomp_r and (
            self.batch_completeness != RankingCompletenessStatus.INCOMPLETE
        ):
            raise ValueError("RECORD_COUNT_MISMATCH requires batch_completeness == INCOMPLETE.")

        status_to_reason = {
            CandidateEvaluationStatus.NOT_EVALUATED_BUDGET: BatchIncompletenessReason.CANDIDATE_NOT_EVALUATED_BUDGET,
            CandidateEvaluationStatus.INCOMPLETE: BatchIncompletenessReason.CANDIDATE_INCOMPLETE,
            CandidateEvaluationStatus.EVALUATION_ERROR: BatchIncompletenessReason.CANDIDATE_EVALUATION_ERROR,
            CandidateEvaluationStatus.REJECTED_INFEASIBLE: BatchIncompletenessReason.CANDIDATE_REJECTED_INFEASIBLE,
        }
        for st, reason in status_to_reason.items():
            has_st = st in excluded_statuses
            has_reason = reason in incomp_r
            if has_st != has_reason:
                raise ValueError(
                    f"Excluded status {st.value} (present={has_st}) disagrees with "
                    f"batch_incompleteness_reasons {reason.value} (present={has_reason})."
                )

        # 4. CRN, inference applicability, & confirmatory status/reason consistency.
        if not isinstance(self.inference_applicability, InferenceApplicability):
            raise TypeError("inference_applicability must be InferenceApplicability.")
        if not isinstance(self.confirmatory_inference, ConfirmatoryInferenceStatus):
            raise TypeError("confirmatory_inference must be ConfirmatoryInferenceStatus.")
        for s_item in supp_r:
            if not isinstance(s_item, ConfirmatorySuppressionReason):
                raise TypeError(
                    "confirmatory_suppression_reasons entries must be ConfirmatorySuppressionReason."
                )
        if (self.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED) != (len(supp_r) == 0):
            raise ValueError(
                "confirmatory_inference == ENABLED iff confirmatory_suppression_reasons == ()."
            )

        if self.spread_model_crn_mode == "DETERMINISTIC_PHYSICS_NO_RNG":
            expected_app = InferenceApplicability.NOT_APPLICABLE_DETERMINISTIC
        elif r_count < 2:
            expected_app = InferenceApplicability.NOT_APPLICABLE_SINGLE_SEED
        elif len(ranked) <= 1:
            expected_app = InferenceApplicability.NOT_APPLICABLE_NO_CHALLENGER
        else:
            expected_app = InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED
        if self.inference_applicability != expected_app:
            raise ValueError(
                f"inference_applicability ({self.inference_applicability.value}) != "
                f"expected ({expected_app.value})."
            )

        mc_cnt = _require_strict_int(self.monte_carlo_hypothesis_count, "monte_carlo_hypothesis_count")
        actual_mc = sum(
            1 for h in hyps if h.p_value_method == PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE
        )
        if mc_cnt != actual_mc:
            raise ValueError(
                f"monte_carlo_hypothesis_count ({mc_cnt}) != actual MC count ({actual_mc})."
            )

        # 5 & 6. Enabled vs Suppressed invariants.
        if self.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED:
            if self.batch_completeness != RankingCompletenessStatus.COMPLETE:
                raise ValueError("Confirmatory inference cannot be ENABLED for an INCOMPLETE batch.")
            if self.inference_applicability != InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED:
                raise ValueError(
                    "Confirmatory inference cannot be ENABLED when not APPLICABLE_STOCHASTIC_MULTI_SEED."
                )
            if mc_cnt != 0:
                raise ValueError(
                    "Confirmatory inference cannot be ENABLED when any hypothesis uses Monte Carlo."
                )
            if self.confirmatory_family_cardinality != len(hyps):
                raise ValueError(
                    "ENABLED confirmatory_family_cardinality must equal len(metric_hypotheses)."
                )
            if any(h.hypothesis_role != HypothesisRole.CONFIRMATORY_FAMILY_MEMBER for h in hyps):
                raise ValueError(
                    "ENABLED requires every hypothesis role to be CONFIRMATORY_FAMILY_MEMBER."
                )
        else:
            if self.confirmatory_family_cardinality is not None:
                raise ValueError("SUPPRESSED requires confirmatory_family_cardinality=None.")
            if any(h.hypothesis_role == HypothesisRole.CONFIRMATORY_FAMILY_MEMBER for h in hyps):
                raise ValueError(
                    "SUPPRESSED cannot contain CONFIRMATORY_FAMILY_MEMBER hypotheses."
                )
            if any(h.holm_adjusted_pvalue_numerator is not None for h in hyps):
                raise ValueError("SUPPRESSED cannot carry Holm-adjusted p-values.")

        # 7. Incomplete gates.
        if self.batch_completeness == RankingCompletenessStatus.INCOMPLETE:
            if self.prespecified_family_cardinality is not None:
                raise ValueError("INCOMPLETE batch must have prespecified_family_cardinality=None.")
            if ConfirmatorySuppressionReason.BATCH_INCOMPLETE not in supp_r:
                raise ValueError("INCOMPLETE batch must include BATCH_INCOMPLETE suppression reason.")
            if self.official_ranking_eligible is not False:
                raise ValueError("INCOMPLETE batch must have official_ranking_eligible=False.")
            if self.official_winner_candidate_id is not None:
                raise ValueError("INCOMPLETE batch must have official_winner_candidate_id=None.")

        # 8. Not-applicable invariants.
        if self.inference_applicability != InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED:
            if ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE not in supp_r:
                raise ValueError(
                    "Non-applicable batch must include INFERENCE_NOT_APPLICABLE suppression reason."
                )
            if any(h.hypothesis_role != HypothesisRole.NOT_TESTED for h in hyps):
                raise ValueError("Non-applicable batch requires all hypotheses to be NOT_TESTED.")
        elif self.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED:
            if any(h.hypothesis_role != HypothesisRole.EXPLORATORY_UNADJUSTED for h in hyps):
                raise ValueError(
                    "Applicable suppressed batch requires all hypotheses to be EXPLORATORY_UNADJUSTED."
                )

        # 9. MC suppression invariant & complete canonical suppression-reason verification.
        if mc_cnt > 0 and ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS not in supp_r:
            raise ValueError(
                "Batch with MC hypotheses must include MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS reason."
            )
        applicable = (
            self.inference_applicability == InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED
        )
        expected_supp: list[ConfirmatorySuppressionReason] = []
        if not applicable:
            expected_supp.append(ConfirmatorySuppressionReason.INFERENCE_NOT_APPLICABLE)
        if self.batch_completeness == RankingCompletenessStatus.INCOMPLETE:
            expected_supp.append(ConfirmatorySuppressionReason.BATCH_INCOMPLETE)
        if self.asset_catalogue_matches_generation is not True:
            expected_supp.append(ConfirmatorySuppressionReason.ASSET_IDENTITY_NOT_VERIFIED_MATCH)
        if self.tier_ablation_override_active:
            expected_supp.append(
                ConfirmatorySuppressionReason.AVAILABLE_OBJECTIVE_TIER_DISABLED_BY_OVERRIDE
            )
        if applicable and (
            self.spread_model_crn_mode != "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
            or self.decision_context.step_indexed_crn is not True
        ):
            expected_supp.append(ConfirmatorySuppressionReason.SPREAD_MODEL_CRN_NOT_VERIFIED)
        if mc_cnt > 0:
            expected_supp.append(ConfirmatorySuppressionReason.MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS)
        if supp_r != tuple(expected_supp):
            raise ValueError(
                f"confirmatory_suppression_reasons {supp_r} != expected {tuple(expected_supp)}."
            )

        # 10. Official winner eligibility consistency.
        expected_inelig: list[str] = []
        if self.batch_completeness == RankingCompletenessStatus.INCOMPLETE:
            expected_inelig.append("BATCH_INCOMPLETE")
        if self.asset_catalogue_matches_generation is False:
            expected_inelig.append("ASSET_CATALOGUE_MISMATCH")
        elif self.asset_catalogue_matches_generation is None:
            expected_inelig.append("ASSET_IDENTITY_UNVERIFIED")
        if self.context_asset_tier_available and not self.effective_asset_tier_enabled:
            expected_inelig.append("AVAILABLE_ASSET_TIER_DISABLED_BY_OVERRIDE")
        if self.context_cost_tier_available and not self.effective_cost_tier_enabled:
            expected_inelig.append("AVAILABLE_COST_TIER_DISABLED_BY_OVERRIDE")
        if inelig_r != tuple(expected_inelig):
            raise ValueError(
                f"official_ineligibility_reasons {inelig_r} != expected {tuple(expected_inelig)}."
            )
        if self.official_ranking_eligible != (len(inelig_r) == 0):
            raise ValueError(
                "official_ranking_eligible must equal (len(official_ineligibility_reasons) == 0)."
            )
        if self.official_ranking_eligible:
            if self.official_winner_candidate_id is None:
                raise ValueError(
                    "official_winner_candidate_id must not be None when official_ranking_eligible is True."
                )
            if self.official_winner_candidate_id not in best_ids:
                raise ValueError(
                    f"official_winner_candidate_id ({self.official_winner_candidate_id!r}) must be in "
                    f"best_objective_candidate_ids {best_ids}."
                )
            if self.winner_resolved_from_objective_tie != (len(best_ids) > 1):
                raise ValueError(
                    "winner_resolved_from_objective_tie contradicts len(best_objective_candidate_ids)."
                )
            best_recs = [rr for rr in ranked if rr.objective_rank == 1]
            best_id_set = set(best_ids)
            if base_cid in best_id_set:
                expected_winner = base_cid
            elif no_disp_cid in best_id_set:
                expected_winner = no_disp_cid
            else:
                expected_winner = min(
                    best_recs, key=lambda rr: (rr.canonical_signature, rr.candidate_id)
                ).candidate_id
            if self.official_winner_candidate_id != expected_winner:
                raise ValueError(
                    f"official_winner_candidate_id ({self.official_winner_candidate_id!r}) != "
                    f"expected canonical winner ({expected_winner!r})."
                )
        else:
            if self.official_winner_candidate_id is not None:
                raise ValueError(
                    "official_winner_candidate_id must be None when official_ranking_eligible is False."
                )
            if self.winner_resolved_from_objective_tie is not False:
                raise ValueError(
                    "winner_resolved_from_objective_tie must be False when official_ranking_eligible is False."
                )

        # 12. Cardinality and hypothesis reconciliation (D3).
        expected_metric_names: tuple[str, ...] = (
            ("new_exposed_criticality_sum", "new_exposed_assets_count")
            if self.effective_asset_tier_enabled
            else ()
        ) + (
            "new_ignited_area_ha",
            "non_containment_rate",
            "restricted_containment_time_minutes",
            "final_active_burning_area_ha",
        ) + (
            ("capacity_consumed_units", "travel_distance_m")
            if self.effective_cost_tier_enabled
            else ()
        )
        m_obj_len = len(expected_metric_names)
        expected_k = (len(ranked) - 1) * m_obj_len
        if len(hyps) != expected_k:
            raise ValueError(
                f"len(metric_hypotheses) ({len(hyps)}) != expected ({expected_k})."
            )
        seen_hids: set[str] = set()
        hyp_by_cid_metric: dict[str, dict[str, CandidateMetricHypothesisResult]] = {
            rr.candidate_id: {} for rr in ranked
        }
        for h in hyps:
            if not isinstance(h, CandidateMetricHypothesisResult):
                raise TypeError(
                    f"metric_hypotheses entries must be CandidateMetricHypothesisResult, got {type(h).__name__}."
                )
            if h.hypothesis_id in seen_hids:
                raise ValueError(f"Duplicate hypothesis_id {h.hypothesis_id!r} in metric_hypotheses.")
            seen_hids.add(h.hypothesis_id)
            if h.baseline_candidate_id != base_cid:
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} baseline_candidate_id ({h.baseline_candidate_id!r}) "
                    f"!= mandatory nearest_feasible anchor ({base_cid!r})."
                )
            if h.candidate_id not in ranked_ids or h.candidate_id == base_cid:
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} candidate_id ({h.candidate_id!r}) "
                    "must be a ranked challenger."
                )
            if h.metric_name not in expected_metric_names:
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} metric_name {h.metric_name!r} is not in "
                    f"effective objective metric set {expected_metric_names}."
                )
            expected_hid = f"{h.candidate_id}::{h.metric_name}"
            if h.hypothesis_id != expected_hid:
                raise ValueError(
                    f"Hypothesis hypothesis_id ({h.hypothesis_id!r}) != expected ({expected_hid!r})."
                )
            if h.sample_size != r_count:
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} sample_size ({h.sample_size}) != "
                    f"len(decision_context.rollout_seeds) ({r_count})."
                )
            if h.alpha != self.ranking_config.alpha:
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} alpha ({h.alpha}) != "
                    f"ranking_config.alpha ({self.ranking_config.alpha})."
                )
            if (
                h.p_value_method == PValueMethod.EXACT_SIGN_FLIP_ENUMERATION
                and h.effective_nonzero_pair_count > self.ranking_config.exact_enumeration_max_n
            ):
                raise ValueError(
                    f"Hypothesis {h.hypothesis_id!r} uses EXACT_SIGN_FLIP_ENUMERATION with "
                    f"n_eff={h.effective_nonzero_pair_count} > exact_enumeration_max_n={self.ranking_config.exact_enumeration_max_n}."
                )
            if h.p_value_method == PValueMethod.MONTE_CARLO_SIGN_FLIP_PLUS_ONE:
                if h.effective_nonzero_pair_count <= self.ranking_config.exact_enumeration_max_n:
                    raise ValueError(
                        f"Hypothesis {h.hypothesis_id!r} uses MONTE_CARLO_SIGN_FLIP_PLUS_ONE with "
                        f"n_eff={h.effective_nonzero_pair_count} <= exact_enumeration_max_n={self.ranking_config.exact_enumeration_max_n}."
                    )
                if h.monte_carlo_draws != self.ranking_config.monte_carlo_draws:
                    raise ValueError(
                        f"Hypothesis {h.hypothesis_id!r} monte_carlo_draws ({h.monte_carlo_draws}) != "
                        f"ranking_config.monte_carlo_draws ({self.ranking_config.monte_carlo_draws})."
                    )
            hyp_by_cid_metric[h.candidate_id][h.metric_name] = h

        for rr in ranked:
            bc = rr.baseline_comparison
            if rr.candidate_id == base_cid:
                if dict(bc.metric_evidence):
                    raise ValueError(
                        f"Baseline {base_cid!r} baseline_comparison.metric_evidence must be empty."
                    )
            else:
                expected_map = hyp_by_cid_metric[rr.candidate_id]
                if set(expected_map.keys()) != set(expected_metric_names):
                    raise ValueError(
                        f"Challenger {rr.candidate_id!r} metric_hypotheses coverage "
                        f"{sorted(expected_map.keys())} != expected {sorted(expected_metric_names)}."
                    )
            if self.confirmatory_inference == ConfirmatoryInferenceStatus.SUPPRESSED:
                if (
                    bc.holm_rejected_metrics_quantized_sum_negative is not None
                    or bc.holm_rejected_metrics_quantized_sum_positive is not None
                ):
                    raise ValueError(
                        f"SUPPRESSED result cannot carry Holm rejected metric lists on {rr.candidate_id!r}."
                    )
            elif rr.candidate_id != base_cid:
                if (
                    bc.holm_rejected_metrics_quantized_sum_negative is None
                    or bc.holm_rejected_metrics_quantized_sum_positive is None
                ):
                    raise ValueError(
                        f"ENABLED result must populate Holm rejected metric lists on challenger {rr.candidate_id!r}."
                    )
                cand_hyps = [h for h in hyps if h.candidate_id == rr.candidate_id]
                exp_neg = tuple(
                    h.metric_name
                    for h in cand_hyps
                    if h.holm_rejected_null is True and h.quantized_sum_direction < 0
                )
                exp_pos = tuple(
                    h.metric_name
                    for h in cand_hyps
                    if h.holm_rejected_null is True and h.quantized_sum_direction > 0
                )
                if bc.holm_rejected_metrics_quantized_sum_negative != exp_neg:
                    raise ValueError(
                        f"holm_rejected_metrics_quantized_sum_negative on {rr.candidate_id!r} "
                        f"disagrees with metric_hypotheses ({bc.holm_rejected_metrics_quantized_sum_negative} != {exp_neg})."
                    )
                if bc.holm_rejected_metrics_quantized_sum_positive != exp_pos:
                    raise ValueError(
                        f"holm_rejected_metrics_quantized_sum_positive on {rr.candidate_id!r} "
                        f"disagrees with metric_hypotheses ({bc.holm_rejected_metrics_quantized_sum_positive} != {exp_pos})."
                    )

        if self.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED and hyps:
            step_indices = sorted(h.holm_step_index for h in hyps if h.holm_step_index is not None)
            if step_indices != list(range(1, len(hyps) + 1)):
                raise ValueError(
                    "ENABLED result must assign unique Holm step indices 1..K across all metric_hypotheses."
                )
            k_fam = len(hyps)
            sorted_hyps = sorted(
                hyps,
                key=lambda h: (
                    h.exact_pvalue,  # type: ignore[arg-type]
                    sig_by_cid[h.candidate_id],
                    h.candidate_id,
                    h.tier_index,
                    h.sub_tier_index,
                ),
            )
            running_max = Fraction(0, 1)
            one = Fraction(1, 1)
            for idx, h in enumerate(sorted_hyps, start=1):
                ex_p = h.exact_pvalue
                assert ex_p is not None
                scaled = (k_fam - idx + 1) * ex_p
                if scaled > running_max:
                    running_max = scaled
                expected_adj = running_max if running_max < one else one
                if h.holm_step_index != idx:
                    raise ValueError(
                        f"Hypothesis {h.hypothesis_id!r} holm_step_index ({h.holm_step_index}) != "
                        f"expected Holm order ({idx})."
                    )
                if h.holm_adjusted_pvalue != expected_adj:
                    raise ValueError(
                        f"Hypothesis {h.hypothesis_id!r} holm_adjusted_pvalue "
                        f"({h.holm_adjusted_pvalue}) != expected Holm step-down ({expected_adj})."
                    )
                pmin = h.min_attainable_pvalue
                assert pmin is not None
                exp_fam_pmin = min(one, k_fam * pmin)
                if h.holm_family_min_attainable_pvalue != exp_fam_pmin:
                    raise ValueError(
                        f"Hypothesis {h.hypothesis_id!r} holm_family_min_attainable_pvalue "
                        f"({h.holm_family_min_attainable_pvalue}) != expected ({exp_fam_pmin})."
                    )

        for rr in ranked:
            if rr.candidate_id != base_cid:
                if dict(rr.baseline_comparison.metric_evidence) != hyp_by_cid_metric[rr.candidate_id]:
                    raise ValueError(
                        f"Challenger {rr.candidate_id!r} baseline_comparison.metric_evidence "
                        "disagrees with metric_hypotheses."
                    )

        prespec_should_exist = (
            self.batch_completeness == RankingCompletenessStatus.COMPLETE
            and self.inference_applicability
            == InferenceApplicability.APPLICABLE_STOCHASTIC_MULTI_SEED
        )
        if prespec_should_exist:
            if self.prespecified_family_cardinality is None:
                raise ValueError(
                    "COMPLETE and APPLICABLE_STOCHASTIC_MULTI_SEED batch must set "
                    "prespecified_family_cardinality (suppression does not erase it)."
                )
            pfc = _require_strict_int(
                self.prespecified_family_cardinality, "prespecified_family_cardinality"
            )
            if pfc != expected_k or pfc != len(hyps):
                raise ValueError(
                    f"prespecified_family_cardinality ({pfc}) != expected ({expected_k}) "
                    f"or len(metric_hypotheses) ({len(hyps)})."
                )
        else:
            if self.prespecified_family_cardinality is not None:
                raise ValueError(
                    "prespecified_family_cardinality must be None unless COMPLETE and "
                    "APPLICABLE_STOCHASTIC_MULTI_SEED."
                )
        if (
            self.confirmatory_family_cardinality is not None
            and self.confirmatory_family_cardinality != self.prespecified_family_cardinality
        ):
            raise ValueError(
                "confirmatory_family_cardinality must equal prespecified_family_cardinality when set."
            )
        if (self.confirmatory_inference == ConfirmatoryInferenceStatus.ENABLED) != (
            self.confirmatory_family_cardinality is not None
        ):
            raise ValueError(
                "confirmatory_inference == ENABLED iff confirmatory_family_cardinality is not None."
            )

        # 11. Forbidden-claim scan (warnings, limitations[7:], hypothesis texts exempting REQUIRED_SCOPE_LIMITATIONS & source_batch_*).
        for w in warns:
            _check_forbidden_claims(w, "warnings[]")
        for l_str in lims[len(REQUIRED_SCOPE_LIMITATIONS) :]:
            _check_forbidden_claims(l_str, "limitations[]")

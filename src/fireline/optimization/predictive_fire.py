"""Causal predictive wildfire intelligence & interception evaluation (Phase 10 Workstream B).

Provides strictly causal (`CausalMode.CAUSAL_ONLY`), non-mutating multi-horizon
fire evolution predictions and interception opportunity evaluation reusing
FIRELINE's authoritative spread physics (`PhysicsInformedSpreadModel`),
4-stage spotting physics (`spotting.py`), causal weather resolution
(`weather_continuity.py`), and terrain-aware pathfinding (`pathfinding.py`).

Design & Scientific Integrity Contracts:
  - Strictly separates Observed (at ``decision_step``), Predicted (future
    horizon evolution under causal weather), and Planned (safe interception
    opportunities).
  - Enforces ``CausalMode.CAUSAL_ONLY``: never reads ``pending_ignitions_by_step``,
    never consumes future observations (``valid_step > decision_step`` or
    ``observation_step > decision_step``), and never consumes future-issued
    forecasts (``issue_step > decision_step``).
  - Dynamic front geometry (head / flank / rear / corridors) is derived from
    the causal wind TO vector and active spread front — zero hardcoded
    quadrant or West/East assumptions.
  - Bounded rollout budget: single deterministic causal pass by default, with
    optional lightweight uncertainty sampling (``n_uncertainty_samples > 1``)
    and thread-safe LRU memoization keyed on checkpoint, dataset, causal
    weather horizon, and config digests.

Complexity (grid R x C, effective horizon H_eff, uncertainty samples S,
            spotting sources B_s, interception candidates K, units U):
  - Forecasting time:  O(S * H_eff * R * C + B_s * D_spot^2)
  - Forecasting space: O(R * C)
  - Interception time: O(U * R * C log(R * C) + U * K)
  - Interception space: O(U * K + R * C)
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.contracts import AgentRuntimeState, initialize_agent_states
from fireline.agents.dispatch import HoldIdleDispatchPolicy
from fireline.agents.pathfinding import compute_single_source_routes
from fireline.agents.suppression import SuppressionConfig
from fireline.agents.targets import find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityPolicy,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import is_diagonal_corner_clear
from fireline.contracts.layers import BUILTUP_LANDCOVER_CODE, WATER_LANDCOVER_CODE
from fireline.contracts.resources import ResourceCategory
from fireline.contracts.units import UnitSpec, UnitStatus
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_enu_vector,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    WeatherInputCategory,
    WeatherMissingReport,
    WeatherResolutionResult,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    project_causal_weather_timeline,
    resolve_weather_for_step,
)
from fireline.simulation.checkpoint import (
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
)
from fireline.simulation.engine import (
    _clone_spread_model_for_checkpoint,
    _execute_single_interval,
    _resolve_interval_weather,
)
from fireline.simulation.events import CompletionReason
from fireline.simulation.physics_params import PhysicsSpreadParameters
from fireline.simulation.spotting import (
    SpottingParameters,
    compute_fireline_intensity_proxy_kw_per_m,
    compute_max_spotting_distance_m,
    evaluate_explicit_spotting_candidate,
    resolve_source_vegetation_lofting,
)
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.spread_physics import (
    PhysicsInformedSpreadModel,
    compute_fuel_factor,
    compute_moisture_factor,
    compute_wind_factor,
)
from fireline.simulation.state import CellState

CREW_MAX_INTENSITY_KW_PER_M: float = 346.0
ENGINE_MAX_INTENSITY_KW_PER_M: float = 1730.0
DEFAULT_HORIZON_MINUTES: tuple[int, ...] = (30, 60, 90)
_MAX_CACHE_ENTRIES: int = 64
_EPS: float = 1e-9

_MOORE8_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)


class FrontSectorRole(str, Enum):
    """Dynamic sector role derived from causal wind TO vector and spread front."""

    HEAD = "HEAD"
    FLANK = "FLANK"
    REAR = "REAR"
    SPOT_RISK = "SPOT_RISK"
    CORRIDOR = "CORRIDOR"


class PredictionConfidenceMode(str, Enum):
    """Explicit uncertainty provenance mode for predictive outputs."""

    DETERMINISTIC_CAUSAL = "DETERMINISTIC_CAUSAL"
    ENSEMBLE_WEATHER_PERTURBATION = "ENSEMBLE_WEATHER_PERTURBATION"
    STOCHASTIC_MONTE_CARLO = "STOCHASTIC_MONTE_CARLO"
    NO_ACTIVE_FIRE_OR_HORIZON_END = "NO_ACTIVE_FIRE_OR_HORIZON_END"


@dataclass(frozen=True)
class PredictiveFireConfig:
    """Configuration for causal multi-horizon fire spread forecasting."""

    horizon_minutes: tuple[int, ...] = DEFAULT_HORIZON_MINUTES
    max_horizon_steps: int | None = None
    clamp_to_simulation_horizon: bool = True
    n_uncertainty_samples: int = 1
    max_uncertainty_samples: int = 9
    fallback_wind_speed_std_m_s: float = 0.75
    fallback_wind_dir_std_deg: float = 12.0
    include_existing_committed_suppression: bool = True
    evaluate_spotting_risk: bool = True
    max_spotting_sources: int = 24
    max_spotting_targets_per_source: int = 24
    min_spotting_risk_threshold: float = 0.01
    head_alignment_cos_threshold: float = 0.45
    rear_alignment_cos_threshold: float = -0.35
    high_risk_corridor_top_k: int = 16
    min_corridor_downstream_cells: float = 1.0
    ignition_probability_threshold: float = 0.5
    use_cache: bool = True

    def __post_init__(self) -> None:
        horizons = tuple(sorted({int(h) for h in self.horizon_minutes}))
        if not horizons or any(h <= 0 for h in horizons):
            raise ValueError(
                f"horizon_minutes must contain positive integers, got {self.horizon_minutes!r}"
            )
        object.__setattr__(self, "horizon_minutes", horizons)
        if self.max_horizon_steps is not None and int(self.max_horizon_steps) < 1:
            raise ValueError(
                f"max_horizon_steps must be >= 1 or None, got {self.max_horizon_steps}"
            )
        if self.max_uncertainty_samples < 1:
            raise ValueError(
                f"max_uncertainty_samples must be >= 1, got {self.max_uncertainty_samples}"
            )
        if self.n_uncertainty_samples < 1 or self.n_uncertainty_samples > self.max_uncertainty_samples:
            raise ValueError(
                f"n_uncertainty_samples ({self.n_uncertainty_samples}) must lie in "
                f"[1, max_uncertainty_samples ({self.max_uncertainty_samples})]."
            )
        if not math.isfinite(self.fallback_wind_speed_std_m_s) or self.fallback_wind_speed_std_m_s < 0.0:
            raise ValueError("fallback_wind_speed_std_m_s must be finite and >= 0")
        if not math.isfinite(self.fallback_wind_dir_std_deg) or self.fallback_wind_dir_std_deg < 0.0:
            raise ValueError("fallback_wind_dir_std_deg must be finite and >= 0")
        if not (-1.0 < self.head_alignment_cos_threshold <= 1.0):
            raise ValueError("head_alignment_cos_threshold must lie in (-1, 1]")
        if not (-1.0 <= self.rear_alignment_cos_threshold < self.head_alignment_cos_threshold):
            raise ValueError(
                "rear_alignment_cos_threshold must lie in [-1, head_alignment_cos_threshold)"
            )
        if not (0.0 < self.ignition_probability_threshold <= 1.0):
            raise ValueError("ignition_probability_threshold must lie in (0, 1]")


@dataclass(frozen=True)
class InterceptionConfig:
    """Configuration for safety-filtered interception opportunity evaluation."""

    crew_max_intensity_kw_per_m: float = CREW_MAX_INTENSITY_KW_PER_M
    engine_max_intensity_kw_per_m: float = ENGINE_MAX_INTENSITY_KW_PER_M
    legacy_unit_max_intensity_kw_per_m: float | None = None
    default_crew_setup_minutes: float = 2.0
    default_engine_setup_minutes: float = 2.0
    default_legacy_setup_minutes: float = 0.0
    min_intervention_margin_minutes: float = 0.0
    uncertainty_z_score: float = 1.0
    min_candidate_ignition_probability: float = 0.25
    require_safe_approach: bool = True
    max_candidate_cells: int = 64
    include_cooldown_delay_in_eta: bool = False
    anchor_bonus_weight: float = 1.5
    margin_weight: float = 0.10
    spread_prevented_weight: float = 2.0
    eta_penalty_weight: float = 0.08
    default_engagement_range_cells: int = 1
    allow_direct_target_cell_fallback: bool = False

    def __post_init__(self) -> None:
        if self.crew_max_intensity_kw_per_m <= 0.0 or self.engine_max_intensity_kw_per_m <= 0.0:
            raise ValueError("Intensity thresholds must be > 0.")
        if (
            self.legacy_unit_max_intensity_kw_per_m is not None
            and self.legacy_unit_max_intensity_kw_per_m <= 0.0
        ):
            raise ValueError("legacy_unit_max_intensity_kw_per_m must be > 0 or None.")
        if self.max_candidate_cells < 1:
            raise ValueError("max_candidate_cells must be >= 1.")
        if self.uncertainty_z_score < 0.0:
            raise ValueError("uncertainty_z_score must be >= 0.")


@dataclass(frozen=True)
class SpotFireRiskCell:
    """Single deterministic spotting hazard target evaluated via spotting.py physics."""

    cell: tuple[int, int]
    source_cell: tuple[int, int]
    distance_m: float
    water_crossing: bool
    water_gap_m: float
    source_intensity_kw_per_m: float
    transport_likelihood: float
    ember_viability: float
    ignition_probability: float
    combined_risk: float
    spotting_enabled_in_model: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell": [int(self.cell[0]), int(self.cell[1])],
            "source_cell": [int(self.source_cell[0]), int(self.source_cell[1])],
            "distance_m": round(float(self.distance_m), 2),
            "water_crossing": bool(self.water_crossing),
            "water_gap_m": round(float(self.water_gap_m), 2),
            "source_intensity_kw_per_m": round(float(self.source_intensity_kw_per_m), 2),
            "transport_likelihood": round(float(self.transport_likelihood), 4),
            "ember_viability": round(float(self.ember_viability), 4),
            "ignition_probability": round(float(self.ignition_probability), 4),
            "combined_risk": round(float(self.combined_risk), 4),
            "spotting_enabled_in_model": bool(self.spotting_enabled_in_model),
        }


@dataclass(frozen=True)
class HorizonForecastSnapshot:
    """Predicted perimeter and sector classification at one horizon (+30/+60/+90 min)."""

    horizon_minutes: int
    horizon_steps: int
    available: bool
    unavailable_reason: str | None
    predicted_perimeter_cells: tuple[tuple[int, int], ...]
    predicted_newly_ignited_cells: tuple[tuple[int, int], ...]
    predicted_burning_cells: tuple[tuple[int, int], ...]
    predicted_affected_area_ha: float
    predicted_affected_area_ha_std: float
    predicted_new_ignited_area_ha: float
    predicted_new_ignited_area_ha_std: float
    expected_perimeter_growth_ha_per_step: float
    head_fire_cells: tuple[tuple[int, int], ...]
    flank_fire_cells: tuple[tuple[int, int], ...]
    rear_fire_cells: tuple[tuple[int, int], ...]
    spot_fire_risk_cells: tuple[tuple[int, int], ...]
    high_risk_corridor_cells: tuple[tuple[int, int], ...]
    wind_to_vector_drow_dcol: tuple[float, float] | None
    spread_vector_drow_dcol: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_minutes": int(self.horizon_minutes),
            "horizon_steps": int(self.horizon_steps),
            "available": bool(self.available),
            "unavailable_reason": self.unavailable_reason,
            "predicted_perimeter_count": len(self.predicted_perimeter_cells),
            "predicted_perimeter_cells": [list(c) for c in self.predicted_perimeter_cells],
            "predicted_newly_ignited_count": len(self.predicted_newly_ignited_cells),
            "predicted_burning_count": len(self.predicted_burning_cells),
            "predicted_affected_area_ha": round(float(self.predicted_affected_area_ha), 3),
            "predicted_affected_area_ha_std": round(float(self.predicted_affected_area_ha_std), 3),
            "predicted_new_ignited_area_ha": round(float(self.predicted_new_ignited_area_ha), 3),
            "predicted_new_ignited_area_ha_std": round(float(self.predicted_new_ignited_area_ha_std), 3),
            "expected_perimeter_growth_ha_per_step": round(
                float(self.expected_perimeter_growth_ha_per_step), 4
            ),
            "head_fire_cells": [list(c) for c in self.head_fire_cells],
            "flank_fire_cells": [list(c) for c in self.flank_fire_cells],
            "rear_fire_cells": [list(c) for c in self.rear_fire_cells],
            "spot_fire_risk_cells": [list(c) for c in self.spot_fire_risk_cells],
            "high_risk_corridor_cells": [list(c) for c in self.high_risk_corridor_cells],
            "wind_to_vector_drow_dcol": (
                [round(self.wind_to_vector_drow_dcol[0], 4), round(self.wind_to_vector_drow_dcol[1], 4)]
                if self.wind_to_vector_drow_dcol is not None
                else None
            ),
            "spread_vector_drow_dcol": [
                round(self.spread_vector_drow_dcol[0], 4),
                round(self.spread_vector_drow_dcol[1], 4),
            ],
        }


@dataclass(frozen=True)
class SpreadUncertaintySummary:
    """Summary of spread uncertainty across deterministic or Monte Carlo rollouts."""

    confidence_mode: PredictionConfidenceMode
    samples_executed: int
    new_ignited_area_ha_mean: float
    new_ignited_area_ha_std: float
    new_ignited_area_ha_p10: float
    new_ignited_area_ha_p90: float
    affected_area_ha_mean: float
    affected_area_ha_std: float
    mean_arrival_time_std_minutes: float
    max_arrival_time_std_minutes: float
    weather_perturbation_source: str
    wind_speed_perturbation_std_m_s: float
    wind_dir_perturbation_std_deg: float
    calibration_status: str = "UNCALIBRATED_REDUCED_ORDER_PHYSICS_INFORMED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_mode": self.confidence_mode.value,
            "samples_executed": int(self.samples_executed),
            "new_ignited_area_ha_mean": round(float(self.new_ignited_area_ha_mean), 3),
            "new_ignited_area_ha_std": round(float(self.new_ignited_area_ha_std), 3),
            "new_ignited_area_ha_p10": round(float(self.new_ignited_area_ha_p10), 3),
            "new_ignited_area_ha_p90": round(float(self.new_ignited_area_ha_p90), 3),
            "affected_area_ha_mean": round(float(self.affected_area_ha_mean), 3),
            "affected_area_ha_std": round(float(self.affected_area_ha_std), 3),
            "mean_arrival_time_std_minutes": round(float(self.mean_arrival_time_std_minutes), 3),
            "max_arrival_time_std_minutes": round(float(self.max_arrival_time_std_minutes), 3),
            "weather_perturbation_source": self.weather_perturbation_source,
            "wind_speed_perturbation_std_m_s": round(float(self.wind_speed_perturbation_std_m_s), 3),
            "wind_dir_perturbation_std_deg": round(float(self.wind_dir_perturbation_std_deg), 2),
            "calibration_status": self.calibration_status,
        }


@dataclass(frozen=True)
class PredictiveFireForecast:
    """Immutable causal multi-horizon predictive fire intelligence bundle.

    Strictly separates:
      - Observed state at ``decision_step`` (``observed_*`` fields), and
      - Predicted future evolution over ``[decision_step, decision_step + effective_horizon_steps)``.
    """

    simulation_id: str
    checkpoint_digest: str
    causal_mode: CausalMode
    boundary_kind: CheckpointBoundary
    decision_step: int
    decision_elapsed_minutes: float
    step_minutes: int
    requested_horizon_steps: int
    effective_horizon_steps: int
    observed_burning_cells: tuple[tuple[int, int], ...]
    observed_burned_cells: tuple[tuple[int, int], ...]
    observed_suppressed_cells: tuple[tuple[int, int], ...]
    observed_affected_area_ha: float
    fire_arrival_time_steps: np.ndarray
    fire_arrival_time_minutes: np.ndarray
    fire_arrival_time_std_minutes: np.ndarray
    fire_arrival_elapsed_minutes: np.ndarray
    cell_ignition_probability: np.ndarray
    cell_ignition_probability_std: np.ndarray
    predicted_new_ignition_probability: np.ndarray
    predicted_intensity_kw_per_m: np.ndarray
    predicted_ros_m_per_min: np.ndarray
    downstream_spread_cells: np.ndarray
    horizon_forecasts: Mapping[int, HorizonForecastSnapshot]
    predicted_perimeter_cells_by_horizon: Mapping[int, tuple[tuple[int, int], ...]]
    head_fire_cells: tuple[tuple[int, int], ...]
    flank_fire_cells: tuple[tuple[int, int], ...]
    rear_fire_cells: tuple[tuple[int, int], ...]
    sector_by_cell: Mapping[tuple[int, int], FrontSectorRole]
    spot_fire_risk_cells: tuple[SpotFireRiskCell, ...]
    spot_fire_risk_coords: tuple[tuple[int, int], ...]
    high_risk_corridor_cells: tuple[tuple[int, int], ...]
    expected_perimeter_growth_ha_per_step: float
    expected_perimeter_growth_ha_per_step_by_horizon: Mapping[int, float]
    spread_uncertainty_summary: SpreadUncertaintySummary
    weather_provenance_by_step: Mapping[int, str]
    weather_exhausted_at_step: int | None
    weather_missing_detail: str | None
    cache_hit: bool
    wall_time_ms: float
    limitations: tuple[str, ...] = (
        "CAUSAL_ONLY_FORECAST: excludes unrevealed future ignitions, future observations, and future-issued forecasts.",
        "UNCALIBRATED_REDUCED_ORDER_PHYSICS_INFORMED: parameters are NOT field-calibrated to Ooty/Nilgiris wildfires.",
        "SEPARATION_OF_PROVENANCE: observed state, predicted spread, and planned interceptions are strictly distinct.",
    )

    def __post_init__(self) -> None:
        arr_fields = (
            "fire_arrival_time_steps",
            "fire_arrival_time_minutes",
            "fire_arrival_time_std_minutes",
            "fire_arrival_elapsed_minutes",
            "cell_ignition_probability",
            "cell_ignition_probability_std",
            "predicted_new_ignition_probability",
            "predicted_intensity_kw_per_m",
            "predicted_ros_m_per_min",
            "downstream_spread_cells",
        )
        for name in arr_fields:
            arr = np.array(getattr(self, name), dtype=np.float64, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        object.__setattr__(
            self, "horizon_forecasts", MappingProxyType(dict(self.horizon_forecasts))
        )
        object.__setattr__(
            self,
            "predicted_perimeter_cells_by_horizon",
            MappingProxyType(dict(self.predicted_perimeter_cells_by_horizon)),
        )
        object.__setattr__(self, "sector_by_cell", MappingProxyType(dict(self.sector_by_cell)))
        object.__setattr__(
            self,
            "expected_perimeter_growth_ha_per_step_by_horizon",
            MappingProxyType(dict(self.expected_perimeter_growth_ha_per_step_by_horizon)),
        )
        object.__setattr__(
            self,
            "weather_provenance_by_step",
            MappingProxyType(dict(self.weather_provenance_by_step)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "checkpoint_digest": self.checkpoint_digest,
            "causal_mode": self.causal_mode.value,
            "boundary_kind": self.boundary_kind.value,
            "decision_step": int(self.decision_step),
            "decision_elapsed_minutes": round(float(self.decision_elapsed_minutes), 3),
            "step_minutes": int(self.step_minutes),
            "requested_horizon_steps": int(self.requested_horizon_steps),
            "effective_horizon_steps": int(self.effective_horizon_steps),
            "observed": {
                "burning_count": len(self.observed_burning_cells),
                "burned_count": len(self.observed_burned_cells),
                "suppressed_count": len(self.observed_suppressed_cells),
                "affected_area_ha": round(float(self.observed_affected_area_ha), 3),
            },
            "predicted": {
                "expected_perimeter_growth_ha_per_step": round(
                    float(self.expected_perimeter_growth_ha_per_step), 4
                ),
                "head_fire_count": len(self.head_fire_cells),
                "flank_fire_count": len(self.flank_fire_cells),
                "rear_fire_count": len(self.rear_fire_cells),
                "spot_fire_risk_count": len(self.spot_fire_risk_cells),
                "high_risk_corridor_count": len(self.high_risk_corridor_cells),
                "horizons": {
                    str(k): v.to_dict() for k, v in sorted(self.horizon_forecasts.items())
                },
                "spot_fire_risk_cells": [s.to_dict() for s in self.spot_fire_risk_cells],
                "uncertainty_summary": self.spread_uncertainty_summary.to_dict(),
            },
            "weather_provenance_by_step": {
                str(k): v for k, v in sorted(self.weather_provenance_by_step.items())
            },
            "weather_exhausted_at_step": self.weather_exhausted_at_step,
            "weather_missing_detail": self.weather_missing_detail,
            "cache_hit": bool(self.cache_hit),
            "wall_time_ms": round(float(self.wall_time_ms), 2),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class InterceptionOpportunity:
    """Single evaluated unit -> interception-cell opportunity."""

    unit_id: str
    unit_category: ResourceCategory
    target_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    sector_role: FrontSectorRole | None
    safe_and_feasible: bool
    rejection_reasons: tuple[str, ...]
    predicted_fire_arrival_minutes: float
    predicted_arrival_std_minutes: float
    conservative_arrival_minutes: float
    resource_eta_minutes: float
    route_distance_m: float
    setup_overhead_minutes: float
    suppression_work_minutes: float
    setup_duration_minutes: float
    remaining_intervention_window_minutes: float
    conservative_intervention_window_minutes: float
    required_effort_units: float
    predicted_intensity_kw_per_m: float
    unit_max_intensity_kw_per_m: float | None
    intensity_compatible: bool
    approach_safe: bool
    is_anchored: bool
    anchor_barrier_count: int
    anchor_types: tuple[str, ...]
    ignition_probability: float
    expected_downwind_spread_prevented_ha: float
    interception_score: float
    planned_route_waypoints: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_category": self.unit_category.value,
            "target_cell": [int(self.target_cell[0]), int(self.target_cell[1])],
            "engagement_cell": [int(self.engagement_cell[0]), int(self.engagement_cell[1])],
            "sector_role": self.sector_role.value if self.sector_role is not None else None,
            "safe_and_feasible": bool(self.safe_and_feasible),
            "rejection_reasons": list(self.rejection_reasons),
            "predicted_fire_arrival_minutes": round(float(self.predicted_fire_arrival_minutes), 3),
            "predicted_arrival_std_minutes": round(float(self.predicted_arrival_std_minutes), 3),
            "conservative_arrival_minutes": round(float(self.conservative_arrival_minutes), 3),
            "resource_eta_minutes": round(float(self.resource_eta_minutes), 3),
            "route_distance_m": round(float(self.route_distance_m), 2),
            "setup_overhead_minutes": round(float(self.setup_overhead_minutes), 3),
            "suppression_work_minutes": round(float(self.suppression_work_minutes), 3),
            "setup_duration_minutes": round(float(self.setup_duration_minutes), 3),
            "remaining_intervention_window_minutes": round(
                float(self.remaining_intervention_window_minutes), 3
            ),
            "conservative_intervention_window_minutes": round(
                float(self.conservative_intervention_window_minutes), 3
            ),
            "required_effort_units": round(float(self.required_effort_units), 3),
            "predicted_intensity_kw_per_m": round(float(self.predicted_intensity_kw_per_m), 2),
            "unit_max_intensity_kw_per_m": (
                round(float(self.unit_max_intensity_kw_per_m), 2)
                if self.unit_max_intensity_kw_per_m is not None
                else None
            ),
            "intensity_compatible": bool(self.intensity_compatible),
            "approach_safe": bool(self.approach_safe),
            "is_anchored": bool(self.is_anchored),
            "anchor_barrier_count": int(self.anchor_barrier_count),
            "anchor_types": list(self.anchor_types),
            "ignition_probability": round(float(self.ignition_probability), 4),
            "expected_downwind_spread_prevented_ha": round(
                float(self.expected_downwind_spread_prevented_ha), 3
            ),
            "interception_score": round(float(self.interception_score), 4),
        }


@dataclass(frozen=True)
class InterceptionEvaluationResult:
    """Ranked safe interception plan strictly separated from Observed & Predicted states."""

    decision_step: int
    decision_elapsed_minutes: float
    evaluated_candidate_cells: tuple[tuple[int, int], ...]
    safe_opportunities: tuple[InterceptionOpportunity, ...]
    recommended_assignments_by_unit: Mapping[str, InterceptionOpportunity]
    rejected_opportunities: tuple[InterceptionOpportunity, ...]
    unassigned_unit_reasons: Mapping[str, str]
    wall_time_ms: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "recommended_assignments_by_unit",
            MappingProxyType(dict(self.recommended_assignments_by_unit)),
        )
        object.__setattr__(
            self,
            "unassigned_unit_reasons",
            MappingProxyType(dict(self.unassigned_unit_reasons)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_step": int(self.decision_step),
            "decision_elapsed_minutes": round(float(self.decision_elapsed_minutes), 3),
            "evaluated_candidate_count": len(self.evaluated_candidate_cells),
            "safe_opportunity_count": len(self.safe_opportunities),
            "rejected_opportunity_count": len(self.rejected_opportunities),
            "recommended_assignments_by_unit": {
                uid: opp.to_dict()
                for uid, opp in sorted(self.recommended_assignments_by_unit.items())
            },
            "safe_opportunities": [opp.to_dict() for opp in self.safe_opportunities[:20]],
            "rejected_opportunities_sample": [
                opp.to_dict() for opp in self.rejected_opportunities[:20]
            ],
            "unassigned_unit_reasons": dict(self.unassigned_unit_reasons),
            "wall_time_ms": round(float(self.wall_time_ms), 2),
        }


# ---------------------------------------------------------------------------
# Thread-safe bounded memoization cache
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.RLock()
_FORECAST_CACHE: OrderedDict[tuple[Any, ...], PredictiveFireForecast] = OrderedDict()
_CACHE_HITS: int = 0
_CACHE_MISSES: int = 0


def clear_prediction_cache() -> None:
    """Clear the predictive fire memoization cache and reset counters."""
    global _CACHE_HITS, _CACHE_MISSES
    with _CACHE_LOCK:
        _FORECAST_CACHE.clear()
        _CACHE_HITS = 0
        _CACHE_MISSES = 0


def get_prediction_cache_stats() -> dict[str, int]:
    """Return bounded cache occupancy and hit/miss statistics."""
    with _CACHE_LOCK:
        return {
            "entries": len(_FORECAST_CACHE),
            "max_entries": _MAX_CACHE_ENTRIES,
            "hits": _CACHE_HITS,
            "misses": _CACHE_MISSES,
        }


def _hash_dataset_layers(dataset: FirelineDataset) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{dataset.dataset_name}|{dataset.grid.shape}|{dataset.grid.cell_size_m}|".encode("utf-8"))
    for name in ("burnable_mask", "fuel_load_kg_m2", "fuel_moisture_pct", "elevation_m", "landcover_code", "canopy_cover_fraction"):
        lyr = dataset.get_layer(name)
        if lyr is None:
            h.update(f"{name}:NONE|".encode("utf-8"))
        else:
            arr = np.ascontiguousarray(lyr.data)
            h.update(f"{name}:{arr.dtype.str}:{arr.shape}:".encode("utf-8"))
            h.update(arr.tobytes())
            if lyr.valid_mask is not None:
                vm = np.ascontiguousarray(lyr.valid_mask)
                h.update(vm.tobytes())
    return h.hexdigest()


def _hash_config(cfg: PredictiveFireConfig) -> str:
    h = hashlib.blake2b(digest_size=16)
    payload = (
        f"{cfg.horizon_minutes}|{cfg.max_horizon_steps}|{cfg.clamp_to_simulation_horizon}|"
        f"{cfg.n_uncertainty_samples}|{cfg.max_uncertainty_samples}|"
        f"{cfg.fallback_wind_speed_std_m_s}|{cfg.fallback_wind_dir_std_deg}|"
        f"{cfg.include_existing_committed_suppression}|{cfg.evaluate_spotting_risk}|"
        f"{cfg.max_spotting_sources}|{cfg.max_spotting_targets_per_source}|"
        f"{cfg.min_spotting_risk_threshold}|{cfg.head_alignment_cos_threshold}|"
        f"{cfg.rear_alignment_cos_threshold}|{cfg.high_risk_corridor_top_k}|"
        f"{cfg.min_corridor_downstream_cells}|{cfg.ignition_probability_threshold}"
    )
    h.update(payload.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Causal weather resolution & uncertainty perturbation helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _CausalWeatherStepEntry:
    step_idx: int
    weather_step: WeatherStep | None
    resolution: WeatherResolutionResult | None
    provenance_label: str
    wind_speed_std_m_s: float | None
    wind_dir_std_deg: float | None
    is_observed: bool


def _resolve_causal_weather_plan(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    weather_timeline: WeatherTimeline | None,
    max_steps: int,
) -> tuple[tuple[_CausalWeatherStepEntry, ...], int | None, str | None]:
    """Resolve strictly causal interval weather for [decision_step, decision_step + max_steps)."""
    decision_step = int(checkpoint.next_step_index)
    cfg = checkpoint.config
    model = checkpoint.spread_model_snapshot
    eff_tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    causal_tl = (
        project_causal_weather_timeline(eff_tl, decision_step=decision_step)
        if eff_tl is not None
        else None
    )

    entries: list[_CausalWeatherStepEntry] = []
    exhausted_step: int | None = None
    missing_detail: str | None = None

    for dt in range(1, max_steps + 1):
        step_idx = decision_step + dt - 1
        ws_resolved, res_w, missing_rep = _resolve_interval_weather(
            dataset,
            step_idx,
            cfg=cfg,
            model=model,
            weather_timeline_override=causal_tl,
            decision_step=decision_step,
            causal_only=True,
        )
        if missing_rep is not None:
            exhausted_step = step_idx
            missing_detail = f"{missing_rep.reason_code}: {missing_rep.detail}"
            break

        if res_w is not None:
            prov_label = (
                f"{res_w.status.value}:{res_w.category.value if res_w.category else 'UNKNOWN'}"
            )
            is_obs = res_w.category == WeatherInputCategory.OBSERVED
            u_spd = res_w.uncertainty_wind_speed_std
            u_dir = res_w.uncertainty_wind_dir_std_deg
        elif ws_resolved is not None:
            prov_label = f"SERIES:{ws_resolved.provenance}"
            is_obs = step_idx <= decision_step
            u_spd = None
            u_dir = None
        else:
            prov_label = "ESTIMATED_PROFILE"
            is_obs = False
            u_spd = None
            u_dir = None

        entries.append(
            _CausalWeatherStepEntry(
                step_idx=step_idx,
                weather_step=ws_resolved,
                resolution=res_w,
                provenance_label=prov_label,
                wind_speed_std_m_s=u_spd,
                wind_dir_std_deg=u_dir,
                is_observed=is_obs,
            )
        )

    return tuple(entries), exhausted_step, missing_detail


def _hash_causal_weather_plan(
    entries: Sequence[_CausalWeatherStepEntry],
    exhausted_step: int | None,
) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"EXH:{exhausted_step}|".encode("utf-8"))
    for e in entries:
        ws = e.weather_step
        if ws is None:
            h.update(f"{e.step_idx}:NONE:{e.provenance_label}|".encode("utf-8"))
        else:
            h.update(
                (
                    f"{e.step_idx}:{ws.wind_speed_m_s:.6f}:{ws.wind_direction_from_deg:.6f}:"
                    f"{ws.temperature_c:.4f}:{ws.relative_humidity_pct:.4f}:"
                    f"{ws.precipitation_mm_per_10min:.4f}:{e.provenance_label}:"
                    f"{e.wind_speed_std_m_s}:{e.wind_dir_std_deg}|"
                ).encode("utf-8")
            )
    return h.hexdigest()


def _perturb_weather_sequence(
    entries: Sequence[_CausalWeatherStepEntry],
    *,
    sample_idx: int,
    base_seed: int,
    decision_step: int,
    fallback_spd_std: float,
    fallback_dir_std: float,
) -> tuple[list[WeatherStep | None], float, float, str]:
    """Generate causal wind perturbations for ensemble sample >= 1 without touching past observations."""
    rng = np.random.default_rng(
        np.random.SeedSequence([max(0, int(base_seed)), int(decision_step), int(sample_idx), 7919])
    )
    bias_z_spd = float(rng.normal(0.0, 1.0))
    bias_z_dir = float(rng.normal(0.0, 1.0))

    perturbed: list[WeatherStep | None] = []
    spd_stds: list[float] = []
    dir_stds: list[float] = []
    used_forecast_std = False
    used_fallback_std = False

    for e in entries:
        ws = e.weather_step
        if ws is None or (e.is_observed and e.step_idx <= decision_step):
            perturbed.append(ws)
            continue

        if e.wind_speed_std_m_s is not None or e.wind_dir_std_deg is not None:
            s_spd = float(e.wind_speed_std_m_s if e.wind_speed_std_m_s is not None else fallback_spd_std)
            s_dir = float(e.wind_dir_std_deg if e.wind_dir_std_deg is not None else fallback_dir_std)
            used_forecast_std = True
        else:
            s_spd = float(fallback_spd_std)
            s_dir = float(fallback_dir_std)
            used_fallback_std = True

        spd_stds.append(s_spd)
        dir_stds.append(s_dir)

        step_z_spd = float(rng.normal(0.0, 1.0))
        step_z_dir = float(rng.normal(0.0, 1.0))
        # Correlated trajectory perturbation (70% persistent bias + 71% step noise -> unit variance)
        d_spd = s_spd * (0.70 * bias_z_spd + 0.71414 * step_z_spd)
        d_dir = s_dir * (0.70 * bias_z_dir + 0.71414 * step_z_dir)

        new_spd = max(0.0, min(35.0, float(ws.wind_speed_m_s) + d_spd))
        new_from = float(ws.wind_direction_from_deg + d_dir) % 360.0
        perturbed.append(
            replace(
                ws,
                wind_speed_m_s=new_spd,
                wind_direction_from_deg=new_from,
                wind_direction_to_deg=wind_from_deg_to_to_deg(new_from),
                wind_grid_vector=wind_from_deg_to_grid_vector(new_from),
                provenance=f"{ws.provenance}|PERTURBED_S{sample_idx}",
            )
        )

    mean_s_spd = float(np.mean(spd_stds)) if spd_stds else 0.0
    mean_s_dir = float(np.mean(dir_stds)) if dir_stds else 0.0
    if used_forecast_std and not used_fallback_std:
        src_label = "FORECAST_UNCERTAINTY_BOUNDS"
    elif used_forecast_std and used_fallback_std:
        src_label = "MIXED_FORECAST_AND_CONFIGURED_FALLBACK_STD"
    elif used_fallback_std:
        src_label = "CONFIGURED_FALLBACK_PERTURBATION_STD_UNCALIBRATED"
    else:
        src_label = "NO_PERTURBATION"
    return perturbed, mean_s_spd, mean_s_dir, src_label


# ---------------------------------------------------------------------------
# Dynamic geometry, DAG corridors, and spotting risk helpers
# ---------------------------------------------------------------------------

def _resolve_fuel_for_cell_array(
    model: Any,
    state_fuel_remaining: np.ndarray,
    dataset: FirelineDataset,
) -> np.ndarray:
    if dataset.fuel_load_kg_m2 is not None:
        return np.maximum(0.0, state_fuel_remaining.astype(np.float64, copy=False))
    prof_arr = getattr(model, "_profile_fuel_arr", None)
    if prof_arr is not None:
        return np.where(state_fuel_remaining > np.float32(0.0), prof_arr, 0.0)
    est_prof = getattr(model, "estimated_profile", None)
    if est_prof is not None and est_prof.fuel_load_kg_m2 is not None:
        return np.where(
            state_fuel_remaining > np.float32(0.0),
            float(est_prof.fuel_load_kg_m2),
            0.0,
        )
    return np.maximum(0.0, state_fuel_remaining.astype(np.float64, copy=False))


def _estimate_cell_ros_fallback(
    r: int,
    c: int,
    dataset: FirelineDataset,
    fuel_val: float,
    ws: WeatherStep | None,
    params: PhysicsSpreadParameters,
    moist_mult: float,
) -> float:
    if fuel_val <= 0.0:
        return 0.0
    f_fuel = float(compute_fuel_factor(fuel_val, params))
    if dataset.fuel_moisture_pct is not None:
        m_raw = float(dataset.fuel_moisture_pct.data[r, c]) * moist_mult
        f_moist = float(compute_moisture_factor(m_raw, params)) if math.isfinite(m_raw) else 0.0
    else:
        f_moist = 0.5
    if ws is not None:
        we, wn = wind_from_deg_to_enu_vector(float(ws.wind_direction_from_deg))
        f_wind, _ = compute_wind_factor(float(ws.wind_speed_m_s), float(ws.wind_direction_from_deg), we, wn, params)
        f_w = float(f_wind)
    else:
        f_w = 1.0
    return float(params.base_ros_m_per_min) * f_fuel * f_moist * f_w


def _extract_perimeter_cells(
    active_or_ever_mask: np.ndarray,
    burning_at_h_mask: np.ndarray,
    unburned_base_mask: np.ndarray,
    surface_passable: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    """Identify predicted fire perimeter cells (active front bordering unreached fuel or burning)."""
    if not active_or_ever_mask.any():
        return ()
    rows, cols = active_or_ever_mask.shape
    unreached_fuel = unburned_base_mask & (~active_or_ever_mask)
    rs, cs = np.nonzero(active_or_ever_mask)
    perimeter: list[tuple[int, int]] = []
    for r_i, c_i in zip(rs.tolist(), cs.tolist()):
        if burning_at_h_mask[r_i, c_i]:
            perimeter.append((r_i, c_i))
            continue
        has_unreached_nbr = False
        for dr, dc in _MOORE8_OFFSETS:
            nr, nc = r_i + dr, c_i + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                surface_passable, r_i, c_i, nr, nc, require_both_orthogonal=True
            ):
                continue
            if unreached_fuel[nr, nc]:
                has_unreached_nbr = True
                break
        if has_unreached_nbr:
            perimeter.append((r_i, c_i))
    perimeter.sort()
    return tuple(perimeter)


def _classify_perimeter_sectors(
    perimeter_cells: tuple[tuple[int, int], ...],
    footprint_mask: np.ndarray,
    unburned_base_mask: np.ndarray,
    surface_passable: np.ndarray,
    wind_to_vec: tuple[float, float] | None,
    wind_speed_m_s: float | None,
    spread_vec: tuple[float, float],
    *,
    head_cos_thresh: float,
    rear_cos_thresh: float,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    dict[tuple[int, int], FrontSectorRole],
]:
    """Dynamically classify perimeter cells into HEAD / FLANK / REAR using wind TO & spread geometry."""
    if not perimeter_cells:
        return (), (), (), {}

    rows, cols = footprint_mask.shape
    unreached_fuel = unburned_base_mask & (~footprint_mask)

    if footprint_mask.any():
        fr, fc = np.nonzero(footprint_mask)
        cent_r = float(fr.mean())
        cent_c = float(fc.mean())
    else:
        cent_r = float(np.mean([r for r, _ in perimeter_cells]))
        cent_c = float(np.mean([c for _, c in perimeter_cells]))

    ref_vec: tuple[float, float] | None = None
    if wind_to_vec is not None and (wind_speed_m_s is None or wind_speed_m_s > 1e-4):
        wnorm = math.hypot(wind_to_vec[0], wind_to_vec[1])
        if wnorm > 1e-6:
            ref_vec = (wind_to_vec[0] / wnorm, wind_to_vec[1] / wnorm)
    if ref_vec is None:
        snorm = math.hypot(spread_vec[0], spread_vec[1])
        if snorm > 1e-6:
            ref_vec = (spread_vec[0] / snorm, spread_vec[1] / snorm)

    head_list: list[tuple[int, int]] = []
    flank_list: list[tuple[int, int]] = []
    rear_list: list[tuple[int, int]] = []
    role_map: dict[tuple[int, int], FrontSectorRole] = {}

    for r, c in perimeter_cells:
        if ref_vec is None:
            flank_list.append((r, c))
            role_map[(r, c)] = FrontSectorRole.FLANK
            continue

        # Local outward unburned fuel direction
        out_dr = 0.0
        out_dc = 0.0
        for dr, dc in _MOORE8_OFFSETS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                surface_passable, r, c, nr, nc, require_both_orthogonal=True
            ):
                continue
            if unreached_fuel[nr, nc]:
                inv = 1.0 / math.hypot(dr, dc)
                out_dr += dr * inv
                out_dc += dc * inv
        out_norm = math.hypot(out_dr, out_dc)
        has_out = out_norm > 1e-6
        cos_out = ((out_dr * ref_vec[0] + out_dc * ref_vec[1]) / out_norm) if has_out else 0.0

        dr_c = float(r) - cent_r
        dc_c = float(c) - cent_c
        norm_c = math.hypot(dr_c, dc_c)
        if norm_c > 0.5:
            cos_cent = (dr_c * ref_vec[0] + dc_c * ref_vec[1]) / norm_c
            cos_align = (0.75 * cos_cent + 0.25 * cos_out) if has_out else cos_cent
        elif has_out:
            cos_align = cos_out
        else:
            cos_align = 0.0

        if cos_align >= head_cos_thresh:
            head_list.append((r, c))
            role_map[(r, c)] = FrontSectorRole.HEAD
        elif cos_align <= rear_cos_thresh:
            rear_list.append((r, c))
            role_map[(r, c)] = FrontSectorRole.REAR
        else:
            flank_list.append((r, c))
            role_map[(r, c)] = FrontSectorRole.FLANK

    return tuple(head_list), tuple(flank_list), tuple(rear_list), role_map


def _compute_prediction_dag_downstream(
    arrival_step: np.ndarray,
    max_t: int,
    surface_passable: np.ndarray,
) -> np.ndarray:
    """Compute O(R*C) reverse-chronological Moore-8 DAG downstream spread attribution."""
    rows, cols = arrival_step.shape
    cell_weight = np.zeros((rows, cols), dtype=np.float64)
    if max_t <= 0:
        return cell_weight

    for t in range(max_t, 0, -1):
        rs, cs = np.nonzero(arrival_step == t)
        for r_i, c_i in zip(rs.tolist(), cs.tolist()):
            parents: list[tuple[int, int]] = []
            for dr, dc in _MOORE8_OFFSETS:
                nr, nc = r_i + dr, c_i + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, nr, nc, r_i, c_i, require_both_orthogonal=True
                    ):
                        continue
                    pt = int(arrival_step[nr, nc])
                    if 0 <= pt < t:
                        parents.append((nr, nc))
            if not parents:
                continue
            share = (1.0 + float(cell_weight[r_i, c_i])) / float(len(parents))
            for pr, pc in parents:
                cell_weight[pr, pc] += share

    return cell_weight


def _evaluate_spotting_risk_cells(
    *,
    source_cells: Sequence[tuple[int, int]],
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    weather_step: WeatherStep | None,
    ros_grid_scalar: np.ndarray,
    fuel_grid: np.ndarray,
    config: PredictiveFireConfig,
) -> tuple[SpotFireRiskCell, ...]:
    """Deterministically evaluate spotting hazard targets via spotting.py Stages A-D."""
    if not config.evaluate_spotting_risk or not source_cells or weather_step is None:
        return ()

    wind_speed = float(weather_step.wind_speed_m_s)
    wind_from_deg = float(weather_step.wind_direction_from_deg)
    if not math.isfinite(wind_speed) or wind_speed <= 0.0:
        return ()

    snap_model = checkpoint.spread_model_snapshot
    if isinstance(snap_model, PhysicsInformedSpreadModel):
        p_spread = snap_model.params
        spot_params = p_spread.spotting_params
        spotting_enabled = bool(p_spread.enable_spotting)
        waf = float(p_spread.wind_adjustment_factor) if p_spread.wind_adjustment_factor is not None else 1.0
        moist_mult = float(snap_model._effective_moisture_multiplier)
    else:
        p_spread = PhysicsSpreadParameters()
        spot_params = SpottingParameters()
        spotting_enabled = False
        waf = 1.0
        moist_mult = 1.0

    eff_wind_speed = wind_speed * waf
    grid = dataset.grid
    rows, cols = grid.shape
    cs = checkpoint.current_state.cell_state

    elev_arr = (
        dataset.elevation_m.data.astype(np.float64, copy=False)
        if dataset.elevation_m is not None
        else np.zeros((rows, cols), dtype=np.float64)
    )
    elev_valid = (
        dataset.elevation_m.valid_mask
        if (dataset.elevation_m is not None and dataset.elevation_m.valid_mask is not None)
        else np.isfinite(elev_arr)
    )
    lc_arr = dataset.landcover_code.data if dataset.landcover_code is not None else None
    canopy_lyr = dataset.get_layer("canopy_cover_fraction")
    canopy_arr = canopy_lyr.data if canopy_lyr is not None else None

    if dataset.fuel_moisture_pct is not None:
        moist_arr = np.clip(
            dataset.fuel_moisture_pct.data.astype(np.float64, copy=False) * moist_mult,
            0.0,
            100.0,
        )
    else:
        est_prof = getattr(snap_model, "estimated_profile", None)
        m_val = float(est_prof.fuel_moisture_pct) if (est_prof and est_prof.fuel_moisture_pct is not None) else 15.0
        moist_arr = np.full((rows, cols), m_val * moist_mult, dtype=np.float64)

    w_dr, w_dc = wind_from_deg_to_grid_vector(wind_from_deg)
    sigma_theta_rad = math.radians(
        spot_params.plume_angular_dispersion_deg_at_ref_wind
        * max(0.35, min(2.0, spot_params.reference_wind_speed_m_s / max(eff_wind_speed, 0.5)))
    )
    min_cos = math.cos(min(math.pi * 0.48, 2.5 * sigma_theta_rad))

    # Prioritize highest-intensity sources within bounded cap
    ranked_sources = sorted(
        source_cells,
        key=lambda rc: (
            -float(fuel_grid[rc[0], rc[1]]) * max(1.0, float(ros_grid_scalar[rc[0], rc[1]])),
            rc[0],
            rc[1],
        ),
    )[: config.max_spotting_sources]

    best_by_target: dict[tuple[int, int], SpotFireRiskCell] = {}
    step_k = int(checkpoint.next_step_index)
    elapsed_k = float(checkpoint.current_state.elapsed_minutes)

    for sr, sc in ranked_sources:
        veg_factor, _, veg_reject = resolve_source_vegetation_lofting(
            sr, sc, landcover_arr=lc_arr, canopy_arr=canopy_arr, params=spot_params
        )
        if veg_reject is not None or veg_factor <= 0.0:
            continue

        # Intrinsic head ROS for Byram intensity proxy (matching PhysicsInformedSpreadModel)
        head_ros = max(
            float(ros_grid_scalar[sr, sc]),
            _estimate_cell_ros_fallback(
                sr, sc, dataset, float(fuel_grid[sr, sc]), weather_step, p_spread, moist_mult
            ),
        )
        intensity = compute_fireline_intensity_proxy_kw_per_m(
            float(fuel_grid[sr, sc]), head_ros, spot_params
        )
        max_dist_m = compute_max_spotting_distance_m(
            intensity, eff_wind_speed, veg_factor, spot_params
        )
        if max_dist_m < spot_params.min_transport_distance_m:
            continue

        max_cells_r = int(math.ceil(max_dist_m / grid.cell_size_m))
        r0, r1 = max(0, sr - max_cells_r), min(rows, sr + max_cells_r + 1)
        c0, c1 = max(0, sc - max_cells_r), min(cols, sc + max_cells_r + 1)

        cand_targets: list[tuple[float, int, int]] = []
        for tr in range(r0, r1):
            for tc in range(c0, c1):
                if (tr, tc) == (sr, sc):
                    continue
                if int(cs[tr, tc]) != int(CellState.UNBURNED) or float(fuel_grid[tr, tc]) <= 0.0:
                    continue
                d_cells = math.hypot(tr - sr, tc - sc)
                d_m = d_cells * grid.cell_size_m
                if d_m < spot_params.min_transport_distance_m or d_m > max_dist_m:
                    continue
                cos_align = ((tr - sr) * w_dr + (tc - sc) * w_dc) / max(d_cells, 1e-9)
                if cos_align < min_cos:
                    continue
                cand_targets.append((cos_align, tr, tc))

        cand_targets.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, tr, tc in cand_targets[: config.max_spotting_targets_per_source]:
            rec = evaluate_explicit_spotting_candidate(
                source_cell=(sr, sc),
                target_cell=(tr, tc),
                grid=grid,
                cell_state=cs,
                fuel_remaining=fuel_grid,
                moisture_arr=moist_arr,
                elev_arr=elev_arr,
                elev_valid=elev_valid,
                landcover_arr=lc_arr,
                canopy_arr=canopy_arr,
                head_ros_m_per_min=head_ros,
                wind_speed_m_s=eff_wind_speed,
                wind_direction_from_deg=wind_from_deg,
                weather_step=weather_step,
                params=spot_params,
                step=step_k,
                elapsed_start_min=elapsed_k,
                rng_event_id=f"pred_spot:s{step_k}:({sr},{sc})->({tr},{tc})",
            )
            if rec.ignition_outcome != "ELIGIBLE_RECEPTIVE_TARGET":
                continue
            combined = float(rec.estimated_transport_likelihood * rec.ignition_probability)
            if combined < config.min_spotting_risk_threshold:
                continue
            candidate_obj = SpotFireRiskCell(
                cell=(tr, tc),
                source_cell=(sr, sc),
                distance_m=rec.source_to_target_distance_m,
                water_crossing=rec.water_crossing,
                water_gap_m=rec.water_gap_m,
                source_intensity_kw_per_m=rec.source_intensity_kw_per_m,
                transport_likelihood=rec.estimated_transport_likelihood,
                ember_viability=rec.ember_viability,
                ignition_probability=rec.ignition_probability,
                combined_risk=combined,
                spotting_enabled_in_model=spotting_enabled,
            )
            prev = best_by_target.get((tr, tc))
            if prev is None or candidate_obj.combined_risk > prev.combined_risk:
                best_by_target[(tr, tc)] = candidate_obj

    ordered = sorted(
        best_by_target.values(),
        key=lambda s: (-round(s.combined_risk, 6), s.cell[0], s.cell[1]),
    )
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Single causal trajectory execution
# ---------------------------------------------------------------------------

@dataclass
class _TrajectorySample:
    arrival_step: np.ndarray
    arrival_min: np.ndarray
    arrival_ros: np.ndarray
    arrival_intensity: np.ndarray
    ever_by_step: dict[int, np.ndarray]
    burning_by_step: dict[int, np.ndarray]
    new_ignited_by_step: dict[int, int]
    affected_by_step: dict[int, int]
    horizon_wind_to_vec: dict[int, tuple[float, float] | None]
    horizon_wind_speed: dict[int, float | None]
    eff_horizon: int


def _run_single_causal_trajectory(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    weather_seq: Sequence[WeatherStep | None],
    *,
    horizon_steps_to_capture: set[int],
    sample_idx: int,
    config: PredictiveFireConfig,
    capture_state_snapshots: bool,
) -> _TrajectorySample:
    rows, cols = checkpoint.current_state.shape
    init_cs = checkpoint.current_state.cell_state
    init_burning = init_cs == int(CellState.BURNING)
    already_ever = (
        init_burning
        | (init_cs == int(CellState.BURNED))
        | (init_cs == int(CellState.SUPPRESSED))
    )
    init_affected_cnt = int(already_ever.sum())

    arrival_step = np.full((rows, cols), -1, dtype=np.int32)
    arrival_step[init_burning] = 0

    dt_min = float(checkpoint.config.step_minutes)
    t_decision = float(checkpoint.next_step_index) * dt_min

    arrival_min = np.full((rows, cols), np.inf, dtype=np.float64)
    arrival_min[init_burning] = 0.0

    arrival_ros = np.zeros((rows, cols), dtype=np.float64)
    arrival_intensity = np.zeros((rows, cols), dtype=np.float64)

    eff_horizon = len(weather_seq)
    ever_by_step: dict[int, np.ndarray] = {}
    burning_by_step: dict[int, np.ndarray] = {}
    new_ignited_by_step: dict[int, int] = {}
    affected_by_step: dict[int, int] = {}
    horizon_wind_to_vec: dict[int, tuple[float, float] | None] = {}
    horizon_wind_speed: dict[int, float | None] = {}

    if checkpoint.completed or eff_horizon == 0 or checkpoint.current_state.burning_count == 0:
        for h in horizon_steps_to_capture:
            if h <= eff_horizon:
                new_ignited_by_step[h] = 0
                affected_by_step[h] = init_affected_cnt
                if capture_state_snapshots:
                    ever_by_step[h] = already_ever.copy()
                    burning_by_step[h] = init_burning.copy()
        return _TrajectorySample(
            arrival_step=arrival_step,
            arrival_min=arrival_min,
            arrival_ros=arrival_ros,
            arrival_intensity=arrival_intensity,
            ever_by_step=ever_by_step,
            burning_by_step=burning_by_step,
            new_ignited_by_step=new_ignited_by_step,
            affected_by_step=affected_by_step,
            horizon_wind_to_vec=horizon_wind_to_vec,
            horizon_wind_speed=horizon_wind_speed,
            eff_horizon=eff_horizon,
        )

    model = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=False,
        freeze_dynamic=False,
    )
    controller = (
        checkpoint.controller_snapshot.clone(
            retain_history=False,
            dispatch_policy=HoldIdleDispatchPolicy(),
            freeze_buffers=False,
        )
        if (config.include_existing_committed_suppression and checkpoint.controller_snapshot is not None)
        else None
    )
    if sample_idx == 0:
        rng = checkpoint.restore_rng()
    else:
        rng = np.random.default_rng(
            np.random.SeedSequence([max(0, int(checkpoint.seed)), int(checkpoint.next_step_index), int(sample_idx)])
        )
    crn_seed = (
        int(checkpoint.seed) if sample_idx == 0 else int(checkpoint.seed) + 1009 * int(sample_idx)
    )

    ext_cut = (
        np.array(checkpoint.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if checkpoint.external_suppression_cutoff_minutes is not None
        else None
    )
    active_ids = list(checkpoint.active_ignition_ids)
    ever_ignited_mask = np.array(checkpoint.ever_ignited_mask, dtype=bool, copy=True)
    current_state = checkpoint.current_state
    start_step = int(checkpoint.next_step_index)
    cfg = checkpoint.config
    is_physics = isinstance(model, PhysicsInformedSpreadModel)
    p_spread = model.params if is_physics else PhysicsSpreadParameters()
    spot_params = p_spread.spotting_params if is_physics else SpottingParameters()
    moist_mult = float(getattr(model, "_effective_moisture_multiplier", getattr(model, "fuel_moisture_multiplier", 1.0)))

    # Initialize current-burning cells' ROS and intensity at step 0
    ws0 = weather_seq[0] if weather_seq else None
    init_fuel_arr = _resolve_fuel_for_cell_array(model, current_state.fuel_remaining, dataset)
    if init_burning.any():
        brs, bcs = np.nonzero(init_burning)
        for r_i, c_i in zip(brs.tolist(), bcs.tolist()):
            f_val = float(init_fuel_arr[r_i, c_i])
            ros_v = _estimate_cell_ros_fallback(r_i, c_i, dataset, f_val, ws0, p_spread, moist_mult)
            arrival_ros[r_i, c_i] = ros_v
            arrival_intensity[r_i, c_i] = compute_fireline_intensity_proxy_kw_per_m(f_val, ros_v, spot_params)

    cum_ever = already_ever.copy()
    cum_new_cnt = 0
    terminated: CompletionReason | None = None

    for dt in range(1, eff_horizon + 1):
        step_idx = start_step + dt - 1
        ws_here = weather_seq[dt - 1]
        if ws_here is not None:
            horizon_wind_to_vec[dt] = ws_here.wind_grid_vector
            horizon_wind_speed[dt] = float(ws_here.wind_speed_m_s)
        else:
            horizon_wind_to_vec[dt] = None
            horizon_wind_speed[dt] = None

        if terminated is None:
            pre_fuel_arr = _resolve_fuel_for_cell_array(model, current_state.fuel_remaining, dataset)
            is_stage1 = (
                dt == 1 and checkpoint.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
            )
            prep = checkpoint.prepared_pre_dispatch if is_stage1 else None
            inc_prep = not is_stage1

            current_state, _, terminated = _execute_single_interval(
                step_idx=step_idx,
                interval_start_state=current_state,
                dataset=dataset,
                cfg=cfg,
                model=model,
                rng=rng,
                step_indexed_crn=checkpoint.step_indexed_crn,
                crn_seed=crn_seed,
                controller=controller,
                prepared_pre_dispatch=prep,
                forced_dispatch_plan=None,
                weather_step_override=ws_here,
                include_prepared_events=inc_prep,
                external_cutoff_grid=ext_cut,
                active_ids=active_ids,
                ever_ignited_mask=ever_ignited_mask,
                events_log=None,
                snapshots=None,
                sim_id=checkpoint.simulation_id,
                by_step={},
            )

            cs_now = current_state.cell_state
            now_ever = (
                (cs_now == int(CellState.BURNING))
                | (cs_now == int(CellState.BURNED))
                | (cs_now == int(CellState.SUPPRESSED))
            )
            newly = now_ever & (~cum_ever)
            if newly.any():
                arrival_step[newly] = dt
                cum_new_cnt += int(newly.sum())
                cum_ever |= newly

                model_arr_min = (
                    model.get_arrival_time_minutes()
                    if (is_physics and model.params.allow_substep_chaining)
                    else None
                )
                last_ros = getattr(model, "_last_ros_grid", None) if is_physics else None
                arr_dir = getattr(model, "_arrival_dir", None) if is_physics else None
                par_r = getattr(model, "_parent_row", None) if is_physics else None
                par_c = getattr(model, "_parent_col", None) if is_physics else None

                n_rs, n_cs = np.nonzero(newly)
                for r_i, c_i in zip(n_rs.tolist(), n_cs.tolist()):
                    if model_arr_min is not None and math.isfinite(float(model_arr_min[r_i, c_i])):
                        arrival_min[r_i, c_i] = max(0.0, float(model_arr_min[r_i, c_i]) - t_decision)
                    else:
                        arrival_min[r_i, c_i] = float(dt) * dt_min

                    f_val = float(pre_fuel_arr[r_i, c_i])
                    ros_val = 0.0
                    if last_ros is not None and arr_dir is not None and par_r is not None and par_c is not None:
                        d_idx = int(arr_dir[r_i, c_i])
                        pr = int(par_r[r_i, c_i])
                        pc = int(par_c[r_i, c_i])
                        if 0 <= d_idx < 8 and pr >= 0 and pc >= 0:
                            ros_val = float(last_ros[d_idx, pr, pc])
                    if ros_val <= 0.0:
                        ros_val = _estimate_cell_ros_fallback(
                            r_i, c_i, dataset, f_val, ws_here, p_spread, moist_mult
                        )
                    arrival_ros[r_i, c_i] = ros_val
                    arrival_intensity[r_i, c_i] = compute_fireline_intensity_proxy_kw_per_m(
                        f_val, ros_val, spot_params
                    )

        if dt in horizon_steps_to_capture:
            new_ignited_by_step[dt] = cum_new_cnt
            affected_by_step[dt] = init_affected_cnt + cum_new_cnt
            if capture_state_snapshots:
                ever_by_step[dt] = cum_ever.copy()
                burning_by_step[dt] = (current_state.cell_state == int(CellState.BURNING)).copy()

    return _TrajectorySample(
        arrival_step=arrival_step,
        arrival_min=arrival_min,
        arrival_ros=arrival_ros,
        arrival_intensity=arrival_intensity,
        ever_by_step=ever_by_step,
        burning_by_step=burning_by_step,
        new_ignited_by_step=new_ignited_by_step,
        affected_by_step=affected_by_step,
        horizon_wind_to_vec=horizon_wind_to_vec,
        horizon_wind_speed=horizon_wind_speed,
        eff_horizon=eff_horizon,
    )


# ---------------------------------------------------------------------------
# Main Public API: predict_fire_evolution
# ---------------------------------------------------------------------------

def predict_fire_evolution(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    weather_timeline: WeatherTimeline | None = None,
    config: PredictiveFireConfig | None = None,
) -> PredictiveFireForecast:
    """Forecast multi-horizon wildfire spread strictly under CausalMode.CAUSAL_ONLY.

    Accepts ``STAGE1_PRE_DISPATCH`` or ``POST_STEP`` checkpoints without mutating
    the caller's checkpoint. Clamps weather resolution to ``decision_step`` so
    future observations and future-issued forecasts never leak into predictions.
    """
    t0 = time.perf_counter()
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}"
        )
    if checkpoint.boundary not in {
        CheckpointBoundary.STAGE1_PRE_DISPATCH,
        CheckpointBoundary.POST_STEP,
    }:
        raise ValueError(
            f"Unsupported checkpoint boundary: {checkpoint.boundary.value}"
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != dataset shape {dataset.grid.shape}."
        )

    cfg = config or PredictiveFireConfig()
    dt_min = int(checkpoint.config.step_minutes)
    decision_step = int(checkpoint.next_step_index)
    decision_elapsed = float(decision_step * dt_min)

    horizon_step_map: dict[int, int] = {
        h_min: max(1, int(math.ceil(float(h_min) / float(dt_min))))
        for h_min in cfg.horizon_minutes
    }
    req_steps = max(horizon_step_map.values())
    if cfg.max_horizon_steps is not None:
        req_steps = max(req_steps, int(cfg.max_horizon_steps))

    if cfg.clamp_to_simulation_horizon:
        remaining_sim = max(0, int(checkpoint.original_horizon_steps) - decision_step)
        max_rollout_steps = min(req_steps, remaining_sim)
    else:
        max_rollout_steps = req_steps

    weather_entries, exhausted_step, missing_detail = _resolve_causal_weather_plan(
        checkpoint, dataset, weather_timeline, max_rollout_steps
    )
    eff_horizon = len(weather_entries)

    cache_key: tuple[Any, ...] | None = None
    if cfg.use_cache:
        cache_key = (
            checkpoint.checkpoint_digest,
            int(checkpoint.seed),
            bool(checkpoint.step_indexed_crn),
            checkpoint.spread_model_snapshot.model_name,
            _hash_dataset_layers(dataset),
            _hash_causal_weather_plan(weather_entries, exhausted_step),
            _hash_config(cfg),
        )
        with _CACHE_LOCK:
            cached = _FORECAST_CACHE.get(cache_key)
            if cached is not None:
                global _CACHE_HITS
                _CACHE_HITS += 1
                _FORECAST_CACHE.move_to_end(cache_key)
                return replace(
                    cached,
                    cache_hit=True,
                    wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            global _CACHE_MISSES
            _CACHE_MISSES += 1

    # Observed state separation at decision_step
    cs_init = checkpoint.current_state.cell_state
    obs_burning = tuple(
        (int(r), int(c)) for r, c in zip(*np.nonzero(cs_init == int(CellState.BURNING)))
    )
    obs_burned = tuple(
        (int(r), int(c)) for r, c in zip(*np.nonzero(cs_init == int(CellState.BURNED)))
    )
    obs_suppressed = tuple(
        (int(r), int(c)) for r, c in zip(*np.nonzero(cs_init == int(CellState.SUPPRESSED)))
    )
    cell_area_ha = float(dataset.grid.cell_area_ha)
    obs_affected_cnt = len(obs_burning) + len(obs_burned) + len(obs_suppressed)
    obs_affected_ha = float(obs_affected_cnt) * cell_area_ha

    rows, cols = dataset.grid.shape
    bm = (dataset.burnable_mask.data != 0) if dataset.burnable_mask is not None else np.ones((rows, cols), dtype=bool)
    lc_data = dataset.landcover_code.data if dataset.landcover_code is not None else None
    surface_passable = bm & (cs_init != int(CellState.NON_BURNABLE))
    if lc_data is not None:
        surface_passable = surface_passable & (lc_data != WATER_LANDCOVER_CODE)

    unburned_base = (cs_init == int(CellState.UNBURNED)) & (checkpoint.current_state.fuel_remaining > np.float32(0.0))
    init_burning_mask = cs_init == int(CellState.BURNING)
    already_ever_mask = (
        init_burning_mask
        | (cs_init == int(CellState.BURNED))
        | (cs_init == int(CellState.SUPPRESSED))
    )

    capture_steps = {h_s for h_s in horizon_step_map.values() if h_s <= eff_horizon}
    if eff_horizon > 0:
        capture_steps.add(eff_horizon)

    is_stochastic_model = (
        type(checkpoint.spread_model_snapshot) is StochasticNeighborBaselineSpread
        or (
            isinstance(checkpoint.spread_model_snapshot, PhysicsInformedSpreadModel)
            and bool(checkpoint.spread_model_snapshot.params.enable_spotting)
        )
    )
    n_samples = int(cfg.n_uncertainty_samples)
    if checkpoint.completed or eff_horizon == 0 or not obs_burning:
        n_samples = 1

    nominal_weather = [e.weather_step for e in weather_entries]
    samples: list[_TrajectorySample] = []
    used_spd_std = 0.0
    used_dir_std = 0.0
    perturbation_source = "NONE"

    for s_idx in range(n_samples):
        if s_idx == 0:
            ws_seq = nominal_weather
        else:
            ws_seq, s_spd, s_dir, p_src = _perturb_weather_sequence(
                weather_entries,
                sample_idx=s_idx,
                base_seed=int(checkpoint.seed),
                decision_step=decision_step,
                fallback_spd_std=cfg.fallback_wind_speed_std_m_s,
                fallback_dir_std=cfg.fallback_wind_dir_std_deg,
            )
            used_spd_std = max(used_spd_std, s_spd)
            used_dir_std = max(used_dir_std, s_dir)
            perturbation_source = p_src

        samples.append(
            _run_single_causal_trajectory(
                checkpoint,
                dataset,
                ws_seq,
                horizon_steps_to_capture=capture_steps,
                sample_idx=s_idx,
                config=cfg,
                capture_state_snapshots=(s_idx == 0),
            )
        )

    nominal = samples[0]

    # Aggregate probabilities, arrival times, stds, ROS, and intensity across samples
    if n_samples == 1:
        ign_count = (nominal.arrival_step >= 0).astype(np.float64)
        cell_prob = ign_count
        cell_prob_std = np.zeros((rows, cols), dtype=np.float64)
        arr_step_out = np.where(nominal.arrival_step >= 0, nominal.arrival_step.astype(np.float64), np.inf)
        arr_min_out = nominal.arrival_min.copy()
        arr_std_out = np.zeros((rows, cols), dtype=np.float64)
        ros_out = nominal.arrival_ros.copy()
        int_out = nominal.arrival_intensity.copy()
    else:
        arr_steps_stack = np.stack([s.arrival_step for s in samples], axis=0)
        arr_mins_stack = np.stack([s.arrival_min for s in samples], axis=0)
        ros_stack = np.stack([s.arrival_ros for s in samples], axis=0)
        int_stack = np.stack([s.arrival_intensity for s in samples], axis=0)

        ign_bool = arr_steps_stack >= 0
        cell_prob = ign_bool.mean(axis=0)
        cell_prob_std = np.sqrt(np.maximum(0.0, cell_prob * (1.0 - cell_prob)))

        cnt = ign_bool.sum(axis=0)
        has_any = cnt > 0
        arr_step_out = np.full((rows, cols), np.inf, dtype=np.float64)
        arr_min_out = np.full((rows, cols), np.inf, dtype=np.float64)
        arr_std_out = np.zeros((rows, cols), dtype=np.float64)
        ros_out = np.zeros((rows, cols), dtype=np.float64)
        int_out = np.zeros((rows, cols), dtype=np.float64)

        safe_steps = np.where(ign_bool, arr_steps_stack.astype(np.float64), 0.0)
        safe_mins = np.where(ign_bool, arr_mins_stack, 0.0)
        safe_ros = np.where(ign_bool, ros_stack, 0.0)
        safe_int = np.where(ign_bool, int_stack, 0.0)

        arr_step_out[has_any] = safe_steps.sum(axis=0)[has_any] / cnt[has_any]
        arr_min_out[has_any] = safe_mins.sum(axis=0)[has_any] / cnt[has_any]
        ros_out[has_any] = safe_ros.sum(axis=0)[has_any] / cnt[has_any]
        int_out[has_any] = safe_int.sum(axis=0)[has_any] / cnt[has_any]

        multi = cnt > 1
        if multi.any():
            mean_expanded = np.where(has_any, arr_min_out, 0.0)[None, :, :]
            diff = np.where(ign_bool, safe_mins - mean_expanded, 0.0)
            var_m = (diff * diff).sum(axis=0)[multi] / cnt[multi]
            arr_std_out[multi] = np.sqrt(np.maximum(0.0, var_m))

    pred_new_prob = np.where(unburned_base, cell_prob, 0.0)
    arr_elapsed_out = np.where(
        np.isfinite(arr_min_out), decision_elapsed + arr_min_out, np.inf
    )

    # DAG downstream spread attribution on deterministic nominal trajectory
    downstream_grid = _compute_prediction_dag_downstream(
        nominal.arrival_step, eff_horizon, surface_passable
    )

    # Evaluate spotting risk cells under decision-step causal wind (using burning + initial front)
    ws0 = nominal_weather[0] if nominal_weather else None
    spot_sources = obs_burning
    spot_risk_cells = _evaluate_spotting_risk_cells(
        source_cells=spot_sources,
        checkpoint=checkpoint,
        dataset=dataset,
        weather_step=ws0,
        ros_grid_scalar=ros_out,
        fuel_grid=_resolve_fuel_for_cell_array(
            checkpoint.spread_model_snapshot, checkpoint.current_state.fuel_remaining, dataset
        ),
        config=cfg,
    )
    spot_coords_all = tuple(s.cell for s in spot_risk_cells)

    # Overall spread centroid & displacement vector
    if obs_burning:
        init_cent_r = float(np.mean([r for r, _ in obs_burning]))
        init_cent_c = float(np.mean([c for _, c in obs_burning]))
    else:
        init_cent_r, init_cent_c = 0.0, 0.0

    # Per-horizon snapshots (+30, +60, +90 min)
    horizon_snapshots: dict[int, HorizonForecastSnapshot] = {}
    perimeter_by_horizon: dict[int, tuple[tuple[int, int], ...]] = {}
    growth_by_horizon: dict[int, float] = {}

    for h_min, h_steps in sorted(horizon_step_map.items()):
        if h_steps > eff_horizon or eff_horizon == 0:
            reason = (
                "NO_ACTIVE_FIRE_OR_COMPLETED"
                if (checkpoint.completed or not obs_burning)
                else (
                    f"CAUSAL_WEATHER_EXHAUSTED_AT_STEP_{exhausted_step}"
                    if exhausted_step is not None
                    else "SIMULATION_HORIZON_REACHED"
                )
            )
            horizon_snapshots[h_min] = HorizonForecastSnapshot(
                horizon_minutes=h_min,
                horizon_steps=h_steps,
                available=False,
                unavailable_reason=reason,
                predicted_perimeter_cells=(),
                predicted_newly_ignited_cells=(),
                predicted_burning_cells=(),
                predicted_affected_area_ha=obs_affected_ha,
                predicted_affected_area_ha_std=0.0,
                predicted_new_ignited_area_ha=0.0,
                predicted_new_ignited_area_ha_std=0.0,
                expected_perimeter_growth_ha_per_step=0.0,
                head_fire_cells=(),
                flank_fire_cells=(),
                rear_fire_cells=(),
                spot_fire_risk_cells=(),
                high_risk_corridor_cells=(),
                wind_to_vector_drow_dcol=None,
                spread_vector_drow_dcol=(0.0, 0.0),
            )
            perimeter_by_horizon[h_min] = ()
            growth_by_horizon[h_min] = 0.0
            continue

        new_area_samples = [
            float(s.new_ignited_by_step.get(h_steps, 0)) * cell_area_ha for s in samples
        ]
        aff_area_samples = [
            float(s.affected_by_step.get(h_steps, obs_affected_cnt)) * cell_area_ha for s in samples
        ]
        mean_new_ha = float(np.mean(new_area_samples))
        std_new_ha = float(np.std(new_area_samples)) if len(new_area_samples) > 1 else 0.0
        mean_aff_ha = float(np.mean(aff_area_samples))
        std_aff_ha = float(np.std(aff_area_samples)) if len(aff_area_samples) > 1 else 0.0
        growth_rate = mean_new_ha / float(max(1, h_steps))

        # Cells ignited by h_steps
        ign_by_h = (arr_step_out >= 0.0) & (arr_step_out <= float(h_steps)) & (
            cell_prob >= cfg.ignition_probability_threshold
        )
        new_by_h = (arr_step_out >= 1.0) & (arr_step_out <= float(h_steps)) & (
            cell_prob >= cfg.ignition_probability_threshold
        )
        newly_ign_cells = tuple((int(r), int(c)) for r, c in zip(*np.nonzero(new_by_h)))

        burning_h_mask = nominal.burning_by_step.get(h_steps, init_burning_mask)
        burning_h_cells = tuple((int(r), int(c)) for r, c in zip(*np.nonzero(burning_h_mask)))
        footprint_h = already_ever_mask | new_by_h

        perim_h = _extract_perimeter_cells(
            ign_by_h, burning_h_mask, unburned_base, surface_passable
        )
        if new_by_h.any():
            nr, nc = np.nonzero(new_by_h)
            spread_vec_h = (float(nr.mean()) - init_cent_r, float(nc.mean()) - init_cent_c)
        else:
            spread_vec_h = (0.0, 0.0)

        w_to_h = nominal.horizon_wind_to_vec.get(h_steps)
        w_spd_h = nominal.horizon_wind_speed.get(h_steps)
        head_h, flank_h, rear_h, _ = _classify_perimeter_sectors(
            perim_h,
            footprint_h,
            unburned_base,
            surface_passable,
            w_to_h,
            w_spd_h,
            spread_vec_h,
            head_cos_thresh=cfg.head_alignment_cos_threshold,
            rear_cos_thresh=cfg.rear_alignment_cos_threshold,
        )

        # Corridors active up to horizon h_steps
        corr_cands = [
            (float(downstream_grid[r, c]) * float(cell_prob[r, c]), -float(arr_min_out[r, c]), r, c)
            for r, c in newly_ign_cells
            if float(downstream_grid[r, c]) >= cfg.min_corridor_downstream_cells
        ]
        if not corr_cands and newly_ign_cells:
            corr_cands = [
                (float(downstream_grid[r, c]) * float(cell_prob[r, c]), -float(arr_min_out[r, c]), r, c)
                for r, c in newly_ign_cells
            ]
        corr_cands.sort(key=lambda item: (-round(item[0], 6), -round(item[1], 6), item[2], item[3]))
        corr_h = tuple((r, c) for _, _, r, c in corr_cands[: cfg.high_risk_corridor_top_k])

        horizon_snapshots[h_min] = HorizonForecastSnapshot(
            horizon_minutes=h_min,
            horizon_steps=h_steps,
            available=True,
            unavailable_reason=None,
            predicted_perimeter_cells=perim_h,
            predicted_newly_ignited_cells=newly_ign_cells,
            predicted_burning_cells=burning_h_cells,
            predicted_affected_area_ha=mean_aff_ha,
            predicted_affected_area_ha_std=std_aff_ha,
            predicted_new_ignited_area_ha=mean_new_ha,
            predicted_new_ignited_area_ha_std=std_new_ha,
            expected_perimeter_growth_ha_per_step=growth_rate,
            head_fire_cells=head_h,
            flank_fire_cells=flank_h,
            rear_fire_cells=rear_h,
            spot_fire_risk_cells=spot_coords_all,
            high_risk_corridor_cells=corr_h,
            wind_to_vector_drow_dcol=w_to_h,
            spread_vector_drow_dcol=spread_vec_h,
        )
        perimeter_by_horizon[h_min] = perim_h
        growth_by_horizon[h_min] = growth_rate

    # Overall aggregated perimeter, sectors, and corridors at eff_horizon
    if eff_horizon > 0 and obs_burning:
        ign_all = (arr_step_out >= 0.0) & (cell_prob >= cfg.ignition_probability_threshold)
        new_all = (arr_step_out >= 1.0) & (cell_prob >= cfg.ignition_probability_threshold)
        burning_end = nominal.burning_by_step.get(eff_horizon, init_burning_mask)
        perim_all = _extract_perimeter_cells(
            ign_all, burning_end, unburned_base, surface_passable
        )
        if new_all.any():
            nr, nc = np.nonzero(new_all)
            spread_vec_all = (float(nr.mean()) - init_cent_r, float(nc.mean()) - init_cent_c)
        else:
            spread_vec_all = (0.0, 0.0)
        w_to_end = nominal.horizon_wind_to_vec.get(eff_horizon)
        w_spd_end = nominal.horizon_wind_speed.get(eff_horizon)
        head_all, flank_all, rear_all, sector_map = _classify_perimeter_sectors(
            perim_all,
            already_ever_mask | new_all,
            unburned_base,
            surface_passable,
            w_to_end,
            w_spd_end,
            spread_vec_all,
            head_cos_thresh=cfg.head_alignment_cos_threshold,
            rear_cos_thresh=cfg.rear_alignment_cos_threshold,
        )

        # Also classify predicted future cells (even interior newly-ignited) into sectors
        # so interception evaluation knows sector role for every predicted cell!
        new_rs, new_cs = np.nonzero(new_all)
        new_cells_all = tuple((int(r), int(c)) for r, c in zip(new_rs.tolist(), new_cs.tolist()))
        _, _, _, new_sector_map = _classify_perimeter_sectors(
            new_cells_all,
            already_ever_mask | new_all,
            unburned_base,
            surface_passable,
            w_to_end,
            w_spd_end,
            spread_vec_all,
            head_cos_thresh=cfg.head_alignment_cos_threshold,
            rear_cos_thresh=cfg.rear_alignment_cos_threshold,
        )
        for cell_rc, role in new_sector_map.items():
            sector_map.setdefault(cell_rc, role)

        corr_all_cands = [
            (float(downstream_grid[r, c]) * float(cell_prob[r, c]), -float(arr_min_out[r, c]), r, c)
            for r, c in new_cells_all
            if float(downstream_grid[r, c]) >= cfg.min_corridor_downstream_cells
        ]
        if not corr_all_cands and new_cells_all:
            corr_all_cands = [
                (float(downstream_grid[r, c]) * float(cell_prob[r, c]), -float(arr_min_out[r, c]), r, c)
                for r, c in new_cells_all
            ]
        corr_all_cands.sort(key=lambda item: (-round(item[0], 6), -round(item[1], 6), item[2], item[3]))
        corridors_all = tuple((r, c) for _, _, r, c in corr_all_cands[: cfg.high_risk_corridor_top_k])

        total_new_samples = [
            float(s.new_ignited_by_step.get(eff_horizon, 0)) * cell_area_ha for s in samples
        ]
        total_aff_samples = [
            float(s.affected_by_step.get(eff_horizon, obs_affected_cnt)) * cell_area_ha for s in samples
        ]
        mean_new_total = float(np.mean(total_new_samples))
        std_new_total = float(np.std(total_new_samples)) if len(total_new_samples) > 1 else 0.0
        p10_new = float(np.percentile(total_new_samples, 10))
        p90_new = float(np.percentile(total_new_samples, 90))
        mean_aff_total = float(np.mean(total_aff_samples))
        std_aff_total = float(np.std(total_aff_samples)) if len(total_aff_samples) > 1 else 0.0
        overall_growth = mean_new_total / float(eff_horizon)
    else:
        head_all, flank_all, rear_all, sector_map = (), (), (), {}
        corridors_all = ()
        mean_new_total = 0.0
        std_new_total = 0.0
        p10_new = 0.0
        p90_new = 0.0
        mean_aff_total = obs_affected_ha
        std_aff_total = 0.0
        overall_growth = 0.0

    # Uncertainty summary
    if checkpoint.completed or eff_horizon == 0 or not obs_burning:
        conf_mode = PredictionConfidenceMode.NO_ACTIVE_FIRE_OR_HORIZON_END
    elif n_samples > 1 and is_stochastic_model:
        conf_mode = PredictionConfidenceMode.STOCHASTIC_MONTE_CARLO
    elif n_samples > 1:
        conf_mode = PredictionConfidenceMode.ENSEMBLE_WEATHER_PERTURBATION
    elif is_stochastic_model:
        conf_mode = PredictionConfidenceMode.STOCHASTIC_MONTE_CARLO
    else:
        conf_mode = PredictionConfidenceMode.DETERMINISTIC_CAUSAL

    new_ign_mask = (arr_step_out >= 1.0) & np.isfinite(arr_min_out)
    if new_ign_mask.any():
        mean_arr_std = float(arr_std_out[new_ign_mask].mean())
        max_arr_std = float(arr_std_out[new_ign_mask].max())
    else:
        mean_arr_std = 0.0
        max_arr_std = 0.0

    unc_summary = SpreadUncertaintySummary(
        confidence_mode=conf_mode,
        samples_executed=n_samples,
        new_ignited_area_ha_mean=mean_new_total,
        new_ignited_area_ha_std=std_new_total,
        new_ignited_area_ha_p10=p10_new,
        new_ignited_area_ha_p90=p90_new,
        affected_area_ha_mean=mean_aff_total,
        affected_area_ha_std=std_aff_total,
        mean_arrival_time_std_minutes=mean_arr_std,
        max_arrival_time_std_minutes=max_arr_std,
        weather_perturbation_source=perturbation_source,
        wind_speed_perturbation_std_m_s=used_spd_std,
        wind_dir_perturbation_std_deg=used_dir_std,
    )

    wx_prov_map = {e.step_idx: e.provenance_label for e in weather_entries}

    forecast = PredictiveFireForecast(
        simulation_id=checkpoint.simulation_id,
        checkpoint_digest=checkpoint.checkpoint_digest,
        causal_mode=CausalMode.CAUSAL_ONLY,
        boundary_kind=checkpoint.boundary,
        decision_step=decision_step,
        decision_elapsed_minutes=decision_elapsed,
        step_minutes=dt_min,
        requested_horizon_steps=req_steps,
        effective_horizon_steps=eff_horizon,
        observed_burning_cells=obs_burning,
        observed_burned_cells=obs_burned,
        observed_suppressed_cells=obs_suppressed,
        observed_affected_area_ha=obs_affected_ha,
        fire_arrival_time_steps=arr_step_out,
        fire_arrival_time_minutes=arr_min_out,
        fire_arrival_time_std_minutes=arr_std_out,
        fire_arrival_elapsed_minutes=arr_elapsed_out,
        cell_ignition_probability=cell_prob,
        cell_ignition_probability_std=cell_prob_std,
        predicted_new_ignition_probability=pred_new_prob,
        predicted_intensity_kw_per_m=int_out,
        predicted_ros_m_per_min=ros_out,
        downstream_spread_cells=downstream_grid,
        horizon_forecasts=horizon_snapshots,
        predicted_perimeter_cells_by_horizon=perimeter_by_horizon,
        head_fire_cells=head_all,
        flank_fire_cells=flank_all,
        rear_fire_cells=rear_all,
        sector_by_cell=sector_map,
        spot_fire_risk_cells=spot_risk_cells,
        spot_fire_risk_coords=spot_coords_all,
        high_risk_corridor_cells=corridors_all,
        expected_perimeter_growth_ha_per_step=overall_growth,
        expected_perimeter_growth_ha_per_step_by_horizon=growth_by_horizon,
        spread_uncertainty_summary=unc_summary,
        weather_provenance_by_step=wx_prov_map,
        weather_exhausted_at_step=exhausted_step,
        weather_missing_detail=missing_detail,
        cache_hit=False,
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
    )

    if cfg.use_cache and cache_key is not None:
        with _CACHE_LOCK:
            _FORECAST_CACHE[cache_key] = forecast
            _FORECAST_CACHE.move_to_end(cache_key)
            while len(_FORECAST_CACHE) > _MAX_CACHE_ENTRIES:
                _FORECAST_CACHE.popitem(last=False)

    return forecast


# ---------------------------------------------------------------------------
# Predictive Interception Evaluation
# ---------------------------------------------------------------------------

def _resolve_unit_intensity_limit(
    unit: AgentRuntimeState,
    cfg: InterceptionConfig,
) -> float | None:
    prof = getattr(unit.spec, "resource_profile", None)
    if prof is not None and prof.capabilities.max_fireline_intensity_kw_per_m is not None:
        return float(prof.capabilities.max_fireline_intensity_kw_per_m)
    cat = unit.spec.resource_category
    if cat in {ResourceCategory.GROUND_CREW, ResourceCategory.SPECIALIST_SUPPRESSION_TEAM}:
        return float(cfg.crew_max_intensity_kw_per_m)
    if cat in {ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER}:
        return float(cfg.engine_max_intensity_kw_per_m)
    return cfg.legacy_unit_max_intensity_kw_per_m


def _resolve_unit_setup_overhead(
    unit: AgentRuntimeState,
    cfg: InterceptionConfig,
) -> float:
    cat = unit.spec.resource_category
    if cat in {ResourceCategory.GROUND_CREW, ResourceCategory.SPECIALIST_SUPPRESSION_TEAM}:
        return float(cfg.default_crew_setup_minutes)
    if cat in {ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER}:
        return float(cfg.default_engine_setup_minutes)
    return float(cfg.default_legacy_setup_minutes)


def _inspect_cell_anchors(
    cell: tuple[int, int],
    cell_state: np.ndarray,
    landcover_data: np.ndarray | None,
) -> tuple[bool, int, tuple[str, ...]]:
    r, c = cell
    rows, cols = cell_state.shape
    barrier_cnt = 0
    anchor_types: list[str] = []
    seen_types: set[str] = set()

    for dr, dc in _MOORE8_OFFSETS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        st = int(cell_state[nr, nc])
        lc = int(landcover_data[nr, nc]) if landcover_data is not None else -1
        if lc == WATER_LANDCOVER_CODE:
            barrier_cnt += 1
            if "WATER_BARRIER" not in seen_types:
                seen_types.add("WATER_BARRIER")
                anchor_types.append("WATER_BARRIER")
        elif lc == BUILTUP_LANDCOVER_CODE or st == int(CellState.NON_BURNABLE):
            barrier_cnt += 1
            if "NON_BURNABLE_ANCHOR" not in seen_types:
                seen_types.add("NON_BURNABLE_ANCHOR")
                anchor_types.append("NON_BURNABLE_ANCHOR")
        elif st == int(CellState.BURNED):
            barrier_cnt += 1
            if "BURNED_BLACK" not in seen_types:
                seen_types.add("BURNED_BLACK")
                anchor_types.append("BURNED_BLACK")
        elif st == int(CellState.SUPPRESSED):
            barrier_cnt += 1
            if "SUPPRESSED_LINE" not in seen_types:
                seen_types.add("SUPPRESSED_LINE")
                anchor_types.append("SUPPRESSED_LINE")

    return (barrier_cnt > 0), barrier_cnt, tuple(anchor_types)


def _evaluate_route_approach_safety(
    waypoints: tuple[tuple[int, int], ...],
    leg_times_min: tuple[float, ...],
    cooldown_delay_min: float,
    setup_duration_min: float,
    arrival_min_grid: np.ndarray,
    conservative_arrival_grid: np.ndarray,
    eng_cell: tuple[int, int],
    min_margin_min: float,
) -> tuple[bool, tuple[str, ...]]:
    """Verify unit neither crosses active/predicted-burning cells nor suffers burnover at engagement."""
    reasons: list[str] = []
    t_cum = float(cooldown_delay_min)

    # Check intermediate transit cells (skip start cell 0 where unit already stands)
    for idx in range(1, len(waypoints)):
        t_cum += float(leg_times_min[idx - 1])
        wr, wc = waypoints[idx]
        w_arr = float(arrival_min_grid[wr, wc])
        if math.isfinite(w_arr) and w_arr <= t_cum + 1e-6:
            reasons.append("UNSAFE_APPROACH_ROUTE_CROSSES_PREDICTED_FIRE")
            break

    er, ec = eng_cell
    eng_arr = float(conservative_arrival_grid[er, ec])
    if math.isfinite(eng_arr) and eng_arr < t_cum + setup_duration_min + min_margin_min - 1e-6:
        if "UNSAFE_ENGAGEMENT_CELL_BURNOVER" not in reasons:
            reasons.append("UNSAFE_ENGAGEMENT_CELL_BURNOVER")

    return (len(reasons) == 0), tuple(reasons)


def evaluate_interception_opportunities(
    forecast: PredictiveFireForecast,
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    units: Sequence[AgentRuntimeState | UnitSpec] | None = None,
    config: InterceptionConfig | None = None,
) -> InterceptionEvaluationResult:
    """Evaluate safe, physically reachable interception opportunities ahead of/flanking predicted fire.

    Explicitly enforces:
      - Physical travel ETA via ``compute_single_source_routes`` (no teleportation, no water crossing).
      - Remaining intervention window ``arrival - resource_eta - setup >= min_margin``.
      - Safe approach & engagement-cell burnover avoidance.
      - Intensity compatibility (``<= 346 kW/m`` crews vs ``<= 1730 kW/m`` engines).
      - Anchor proximity (water / non-burnable / black barriers) and expected downwind spread prevented.
    """
    t0 = time.perf_counter()
    cfg = config or InterceptionConfig()

    ctrl = checkpoint.controller_snapshot
    if units is not None:
        unit_states: list[AgentRuntimeState] = []
        raw_specs: list[UnitSpec] = []
        for item in units:
            if isinstance(item, AgentRuntimeState):
                unit_states.append(item)
            else:
                raw_specs.append(item)
        if raw_specs:
            unit_states.extend(initialize_agent_states(raw_specs, dataset.grid).values())
        unit_map = {u.unit_id: u for u in sorted(unit_states, key=lambda x: x.unit_id)}
    elif ctrl is not None:
        unit_map = {uid: ctrl.states[uid] for uid in sorted(ctrl.states)}
    elif dataset.units:
        unit_map = initialize_agent_states(dataset.units, dataset.grid)
    else:
        unit_map = {}

    sup_cfg: SuppressionConfig = ctrl.config.suppression if ctrl is not None else SuppressionConfig()
    trav_pol: TraversabilityPolicy = ctrl.config.traversability if ctrl is not None else TraversabilityPolicy()
    default_eng_r = ctrl.config.dispatch.engagement_range_cells if ctrl is not None else cfg.default_engagement_range_cells

    cs_now = checkpoint.current_state.cell_state
    fuel_now = checkpoint.current_state.fuel_remaining
    lc_data = dataset.landcover_code.data if dataset.landcover_code is not None else None
    cell_area_ha = float(dataset.grid.cell_area_ha)

    # Candidate future interception cells: unburned cells with finite predicted arrival
    arr_min = forecast.fire_arrival_time_minutes
    arr_std = forecast.fire_arrival_time_std_minutes
    prob = forecast.cell_ignition_probability
    downstream = forecast.downstream_spread_cells
    intensity_grid = forecast.predicted_intensity_kw_per_m

    cand_mask = (
        (cs_now == int(CellState.UNBURNED))
        & (fuel_now > np.float32(0.0))
        & np.isfinite(arr_min)
        & (arr_min > 0.0)
        & (prob >= cfg.min_candidate_ignition_probability)
    )
    cand_rs, cand_cs = np.nonzero(cand_mask)

    scored_cands: list[tuple[float, float, int, int]] = []
    for r_i, c_i in zip(cand_rs.tolist(), cand_cs.tolist()):
        is_anch, anch_cnt, _ = _inspect_cell_anchors((r_i, c_i), cs_now, lc_data)
        down_ha = (1.0 + float(downstream[r_i, c_i])) * float(prob[r_i, c_i]) * cell_area_ha
        prio = down_ha + (1.0 if is_anch else 0.0) * 0.5 * anch_cnt
        scored_cands.append((prio, -float(arr_min[r_i, c_i]), r_i, c_i))

    scored_cands.sort(key=lambda item: (-round(item[0], 6), -round(item[1], 6), item[2], item[3]))
    candidate_cells = tuple((r, c) for _, _, r, c in scored_cands[: cfg.max_candidate_cells])

    if not candidate_cells or not unit_map:
        unassigned = {
            uid: ("NO_PREDICTED_INTERCEPTION_CANDIDATES" if not candidate_cells else "NO_UNITS")
            for uid in sorted(unit_map)
        }
        return InterceptionEvaluationResult(
            decision_step=forecast.decision_step,
            decision_elapsed_minutes=forecast.decision_elapsed_minutes,
            evaluated_candidate_cells=candidate_cells,
            safe_opportunities=(),
            recommended_assignments_by_unit={},
            rejected_opportunities=(),
            unassigned_unit_reasons=unassigned,
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    conservative_arr = np.where(
        np.isfinite(arr_min),
        np.maximum(0.0, arr_min - cfg.uncertainty_z_score * arr_std),
        np.inf,
    )

    active_fire_mask = cs_now == int(CellState.BURNING)
    reserved_cells = {u.position for u in unit_map.values()}
    for u in unit_map.values():
        if u.assigned_target is not None:
            reserved_cells.add(u.assigned_target.engagement_cell)

    safe_opps: list[InterceptionOpportunity] = []
    rejected_opps: list[InterceptionOpportunity] = []
    unassigned_reasons: dict[str, str] = {}

    for uid in sorted(unit_map):
        u = unit_map[uid]
        if u.status == UnitStatus.UNAVAILABLE:
            unassigned_reasons[uid] = "UNIT_UNAVAILABLE"
            continue
        if u.remaining_cooldown_minutes > 1e-9 and not cfg.include_cooldown_delay_in_eta:
            unassigned_reasons[uid] = "UNIT_IN_COOLDOWN"
            continue

        cooldown_delay = float(u.remaining_cooldown_minutes) if cfg.include_cooldown_delay_in_eta else 0.0
        prof = getattr(u.spec, "resource_profile", None)
        eng_r = (
            prof.capabilities.effective_range_cells
            if (prof is not None and prof.capabilities.effective_range_cells is not None)
            else default_eng_r
        )
        allow_direct = eng_r == 0 or cfg.allow_direct_target_cell_fallback
        lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
        unit_max_int = _resolve_unit_intensity_limit(u, cfg)
        setup_overhead = _resolve_unit_setup_overhead(u, cfg)

        other_occ = reserved_cells - {u.position}
        base_trav, comp_labels = get_static_traversability_components(
            dataset, unit_constraints=u.movement_constraints, policy=trav_pol
        )
        u_comp = int(comp_labels[u.position]) if bool(base_trav[u.position]) else 0
        if u_comp <= 0:
            unassigned_reasons[uid] = "UNIT_POSITION_NOT_TRAVERSABLE"
            continue

        trav_grid = build_traversability_grid(
            dataset,
            unit_constraints=u.movement_constraints,
            policy=trav_pol,
            active_fire_mask=active_fire_mask,
            occupied_cells=other_occ,
            allowed_goal_cells=(),
        )

        eng_by_target: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
        goal_cells: set[tuple[int, int]] = set()
        for tc in candidate_cells:
            engs = find_engagement_cells(
                tc,
                trav_grid,
                dataset.grid,
                engagement_range_cells=eng_r,
                allow_direct_target_cell_fallback=allow_direct,
                occupied_cells=other_occ,
                unit_position=u.position,
            )
            valid_engs = tuple(ec for ec, _ in engs if int(comp_labels[ec]) == u_comp)
            if valid_engs:
                eng_by_target[tc] = valid_engs
                goal_cells.update(valid_engs)

        if not goal_cells:
            unassigned_reasons[uid] = "NO_REACHABLE_CANDIDATE_CELLS_WATER_OR_TERRAIN_BLOCKED"
            continue

        routes_map = compute_single_source_routes(
            u.position,
            goal_cells,
            trav_grid,
            dataset.grid,
            travel_speed_m_s=u.travel_speed_m_s,
            allow_start_blocked=True,
        )

        unit_had_safe = False
        unit_rejection_summary: list[str] = []

        for tc in candidate_cells:
            engs = eng_by_target.get(tc)
            if not engs:
                continue

            tr, tcol = tc
            req_effort = sup_cfg.required_effort_units(float(fuel_now[tr, tcol]))
            eff_rate = max(1e-9, float(u.suppression_rate_units_per_min) * float(u.suppression_effectiveness))
            work_min = req_effort / eff_rate
            setup_dur = setup_overhead + work_min

            pred_arr = float(arr_min[tr, tcol])
            pred_std = float(arr_std[tr, tcol])
            cons_arr = float(conservative_arr[tr, tcol])
            pred_int = float(intensity_grid[tr, tcol])
            p_ig = float(prob[tr, tcol])
            down_ha = (1.0 + float(downstream[tr, tcol])) * p_ig * cell_area_ha
            is_anch, anch_cnt, anch_types = _inspect_cell_anchors(tc, cs_now, lc_data)
            sec_role = forecast.sector_by_cell.get(tc)

            # Pick best engagement cell for this (unit, target)
            best_ec_route: tuple[tuple[int, int], Any] | None = None
            for ec in engs:
                rt = routes_map.get(ec)
                if rt is None:
                    continue
                if best_ec_route is None or rt.estimated_travel_minutes < best_ec_route[1].estimated_travel_minutes:
                    best_ec_route = (ec, rt)

            if best_ec_route is None:
                continue

            ec, rt = best_ec_route
            eta_min = float(rt.estimated_travel_minutes) + cooldown_delay
            rem_window = pred_arr - eta_min - setup_dur
            cons_window = cons_arr - eta_min - setup_dur

            reasons: list[str] = []
            if float(u.remaining_capacity_units) * float(u.suppression_effectiveness) < req_effort - 1e-9:
                reasons.append("INSUFFICIENT_CAPACITY")
            if (
                lpu is not None
                and u.water_tank_capacity_litres is not None
                and u.remaining_water_litres is not None
                and float(u.remaining_water_litres) + 1e-9 < (req_effort / max(1e-9, float(u.suppression_effectiveness))) * float(lpu)
            ):
                reasons.append("INSUFFICIENT_WATER_TANK")

            intensity_ok = unit_max_int is None or pred_int <= unit_max_int + 1e-9
            if not intensity_ok:
                reasons.append(
                    f"INTENSITY_EXCEEDS_UNIT_LIMIT({pred_int:.1f}>{unit_max_int:.1f}kW/m)"
                )

            if rem_window < cfg.min_intervention_margin_minutes - 1e-9:
                reasons.append("ARRIVAL_BEFORE_INTERVENTION_COMPLETION")
            elif cons_window < cfg.min_intervention_margin_minutes - 1e-9:
                reasons.append("UNCERTAINTY_ADJUSTED_WINDOW_INSUFFICIENT")

            approach_ok, approach_reasons = _evaluate_route_approach_safety(
                rt.waypoints,
                rt.leg_travel_times_min,
                cooldown_delay,
                setup_dur,
                arr_min,
                conservative_arr,
                ec,
                cfg.min_intervention_margin_minutes,
            )
            if cfg.require_safe_approach and not approach_ok:
                reasons.extend(approach_reasons)

            safe_feasible = len(reasons) == 0
            score = (
                cfg.spread_prevented_weight * down_ha
                + cfg.anchor_bonus_weight * float(min(3, anch_cnt))
                + cfg.margin_weight * min(30.0, max(0.0, cons_window))
                - cfg.eta_penalty_weight * eta_min
            )
            if not safe_feasible:
                score = -1e6 + cons_window

            opp = InterceptionOpportunity(
                unit_id=uid,
                unit_category=u.spec.resource_category,
                target_cell=tc,
                engagement_cell=ec,
                sector_role=sec_role,
                safe_and_feasible=safe_feasible,
                rejection_reasons=tuple(reasons),
                predicted_fire_arrival_minutes=pred_arr,
                predicted_arrival_std_minutes=pred_std,
                conservative_arrival_minutes=cons_arr,
                resource_eta_minutes=eta_min,
                route_distance_m=float(rt.total_distance_m),
                setup_overhead_minutes=setup_overhead,
                suppression_work_minutes=work_min,
                setup_duration_minutes=setup_dur,
                remaining_intervention_window_minutes=rem_window,
                conservative_intervention_window_minutes=cons_window,
                required_effort_units=req_effort,
                predicted_intensity_kw_per_m=pred_int,
                unit_max_intensity_kw_per_m=unit_max_int,
                intensity_compatible=intensity_ok,
                approach_safe=approach_ok,
                is_anchored=is_anch,
                anchor_barrier_count=anch_cnt,
                anchor_types=anch_types,
                ignition_probability=p_ig,
                expected_downwind_spread_prevented_ha=down_ha,
                interception_score=score,
                planned_route_waypoints=rt.waypoints,
            )
            if safe_feasible:
                safe_opps.append(opp)
                unit_had_safe = True
            else:
                rejected_opps.append(opp)
                for r_code in reasons:
                    if r_code not in unit_rejection_summary:
                        unit_rejection_summary.append(r_code)

        if not unit_had_safe:
            unassigned_reasons[uid] = (
                ";".join(unit_rejection_summary[:3])
                if unit_rejection_summary
                else "NO_REACHABLE_CANDIDATE_CELLS"
            )

    safe_opps.sort(
        key=lambda o: (
            -round(o.interception_score, 6),
            -round(o.expected_downwind_spread_prevented_ha, 6),
            o.resource_eta_minutes,
            o.unit_id,
            o.target_cell[0],
            o.target_cell[1],
        )
    )
    rejected_opps.sort(
        key=lambda o: (
            o.unit_id,
            -round(o.remaining_intervention_window_minutes, 4),
            o.target_cell[0],
            o.target_cell[1],
        )
    )

    # Greedy conflict-free assignment (respecting unique target_cell and engagement_cell occupancy)
    recommended: dict[str, InterceptionOpportunity] = {}
    claimed_targets: set[tuple[int, int]] = set()
    claimed_eng_cells: set[tuple[int, int]] = set()
    for opp in safe_opps:
        if opp.unit_id in recommended:
            continue
        if opp.target_cell in claimed_targets:
            continue
        if opp.engagement_cell in claimed_eng_cells and opp.engagement_cell != unit_map[opp.unit_id].position:
            continue
        recommended[opp.unit_id] = opp
        claimed_targets.add(opp.target_cell)
        claimed_eng_cells.add(opp.engagement_cell)

    for uid in sorted(unit_map):
        if uid not in recommended and uid not in unassigned_reasons:
            unassigned_reasons[uid] = "SAFE_TARGETS_CLAIMED_BY_HIGHER_RANKED_UNITS"

    return InterceptionEvaluationResult(
        decision_step=forecast.decision_step,
        decision_elapsed_minutes=forecast.decision_elapsed_minutes,
        evaluated_candidate_cells=candidate_cells,
        safe_opportunities=tuple(safe_opps),
        recommended_assignments_by_unit=recommended,
        rejected_opportunities=tuple(rejected_opps),
        unassigned_unit_reasons=unassigned_reasons,
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


__all__ = [
    "CREW_MAX_INTENSITY_KW_PER_M",
    "DEFAULT_HORIZON_MINUTES",
    "ENGINE_MAX_INTENSITY_KW_PER_M",
    "FrontSectorRole",
    "HorizonForecastSnapshot",
    "InterceptionConfig",
    "InterceptionEvaluationResult",
    "InterceptionOpportunity",
    "PredictionConfidenceMode",
    "PredictiveFireConfig",
    "PredictiveFireForecast",
    "SpotFireRiskCell",
    "SpreadUncertaintySummary",
    "clear_prediction_cache",
    "evaluate_interception_opportunities",
    "get_prediction_cache_stats",
    "predict_fire_evolution",
]

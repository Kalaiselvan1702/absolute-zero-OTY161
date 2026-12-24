"""Environment-driven dynamic incident resource-demand estimation (Phase 4).

Models available inventory, currently deployable units, committed units,
unavailable units, estimated unconstrained incident demand, optimal marginal
deployment, and honest resource shortfalls separately without fixed fleet-size
assumptions (no preset 4/6/8/10/20 unit caps).

Scientific & architectural contracts:
    - Consumes CAUSAL_ONLY decision views (never peeks at future ignitions or
      future weather beyond current checkpoint step).
    - Reuses Phase 2 diagonal-safe surface fire topology, Phase 3 spotting
      observability/intensity proxies, Phase 6 shortest-path routing & burnout
      feasibility, and Phase 7.3 strategic corridor/DAG projections.
    - Reports abstract operational unit counts & suppression effort capacity in
      engine units ONLY; never fabricates human firefighter headcounts, crew
      compositions, apparatus types, water tenders, or unverified protected assets.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np

from fireline.agents.contracts import AgentRuntimeState
from fireline.agents.dispatch import (
    DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
    DispatchConfig,
    compute_target_spread_risk,
    is_solo_action_burnout_feasible,
)
from fireline.agents.pathfinding import compute_single_source_routes
from fireline.agents.suppression import (
    DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
    SuppressionConfig,
)
from fireline.agents.targets import find_burning_targets, find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityPolicy,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import is_diagonal_corner_clear
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.units import (
    OperationalResourcePackage,
    ResourceCatalogue,
    ResourceLifecycleState,
    UnitStatus,
)
from fireline.contracts.validation import DatasetValidationError
from fireline.contracts.weather import wind_from_deg_to_enu_vector
from fireline.optimization.strategic import (
    StrategicContainmentAssessment,
    StrategicPlanConfig,
    assess_strategic_containment,
)
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import (
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
)
from fireline.simulation.events import SimulationEventType
from fireline.simulation.physics_params import PhysicsSpreadParameters
from fireline.simulation.spotting import SpottingParameters, compute_fireline_intensity_proxy_kw_per_m
from fireline.simulation.spread_physics import (
    compute_fuel_factor,
    compute_moisture_factor,
    compute_slope_factor,
    compute_wind_factor,
)
from fireline.simulation.state import CellState

_EPS = 1e-9
_MOORE8: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)
# Reference single abstract unit used ONLY to normalize workload into abstract unit
# equivalents when configured inventory is empty (not a fixed recommended fleet count).
DEFAULT_REFERENCE_UNIT_SPEED_M_S = 3.5
DEFAULT_REFERENCE_UNIT_CAPACITY_UNITS = 90.0
DEFAULT_REFERENCE_UNIT_RATE_UNITS_PER_MIN = 1.8
DEFAULT_REFERENCE_UNIT_COOLDOWN_MIN = 10.0


class OperationalTaskCategory(str, Enum):
    """Distinct operational task roles derived from fire & terrain context."""

    HEAD_FIRE_INTERCEPTION = "HEAD_FIRE_INTERCEPTION"
    ISOLATED_SPOT_FIRE_SUPPRESSION = "ISOLATED_SPOT_FIRE_SUPPRESSION"
    VULNERABLE_ASSET_PROTECTION = "VULNERABLE_ASSET_PROTECTION"
    STRATEGIC_CHOKEPOINT_DEFENSE = "STRATEGIC_CHOKEPOINT_DEFENSE"
    FLANK_SUPPRESSION = "FLANK_SUPPRESSION"
    ACTIVE_FRONT_SUPPRESSION = "ACTIVE_FRONT_SUPPRESSION"
    SELF_EXTINGUISHING_LOW_PRIORITY = "SELF_EXTINGUISHING_LOW_PRIORITY"


@dataclass(frozen=True)
class ReferenceUnitCapabilityProfile:
    """Explicit abstract unit capability profile used to translate workload into abstract units.

    Note: Represents ONE abstract depletable suppression unit as currently
    implemented by UnitSpec—NOT human crew headcount, apparatus type, or water tender.
    """

    travel_speed_m_s: float
    suppression_capacity_units: float
    suppression_rate_units_per_min: float
    suppression_effectiveness: float
    cooldown_minutes: float
    profile_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "travel_speed_m_s": round(self.travel_speed_m_s, 3),
            "suppression_capacity_units": round(self.suppression_capacity_units, 3),
            "suppression_rate_units_per_min": round(self.suppression_rate_units_per_min, 3),
            "suppression_effectiveness": round(self.suppression_effectiveness, 3),
            "cooldown_minutes": round(self.cooldown_minutes, 3),
            "profile_source": self.profile_source,
        }


@dataclass(frozen=True)
class OperationalTaskSpec:
    """Single candidate suppression task derived from current and forecast fire state."""

    task_id: str
    category: OperationalTaskCategory
    fire_cell: tuple[int, int]
    front_id: int
    traversability_component: int
    operationally_necessary: bool
    required_effort_units: float
    fireline_intensity_kw_per_m: float
    unburned_neighbor_count: int
    spread_risk_score: float
    projected_downstream_spread_cells: float
    asset_criticality: float
    fuel_remaining_kg_m2: float
    burnout_elapsed_minutes: float | None
    time_to_burnout_minutes: float | None
    operational_deadline_minutes: float | None
    reachable_by_configured_unit_ids: tuple[str, ...]
    min_configured_eta_minutes: float | None
    expected_spread_prevented_cells: float
    intervention_success_probability: float
    priority_score: float
    is_spot_ignition_front: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category.value,
            "fire_cell": [self.fire_cell[0], self.fire_cell[1]],
            "front_id": self.front_id,
            "traversability_component": self.traversability_component,
            "operationally_necessary": self.operationally_necessary,
            "required_effort_units": round(self.required_effort_units, 3),
            "fireline_intensity_kw_per_m": round(self.fireline_intensity_kw_per_m, 2),
            "unburned_neighbor_count": self.unburned_neighbor_count,
            "spread_risk_score": round(self.spread_risk_score, 4),
            "projected_downstream_spread_cells": round(self.projected_downstream_spread_cells, 3),
            "asset_criticality": round(self.asset_criticality, 4),
            "fuel_remaining_kg_m2": round(self.fuel_remaining_kg_m2, 4),
            "burnout_elapsed_minutes": (
                round(self.burnout_elapsed_minutes, 2)
                if self.burnout_elapsed_minutes is not None
                and math.isfinite(self.burnout_elapsed_minutes)
                else None
            ),
            "time_to_burnout_minutes": (
                round(self.time_to_burnout_minutes, 2)
                if self.time_to_burnout_minutes is not None
                and math.isfinite(self.time_to_burnout_minutes)
                else None
            ),
            "operational_deadline_minutes": (
                round(self.operational_deadline_minutes, 2)
                if self.operational_deadline_minutes is not None
                and math.isfinite(self.operational_deadline_minutes)
                else None
            ),
            "reachable_by_configured_unit_ids": list(self.reachable_by_configured_unit_ids),
            "min_configured_eta_minutes": (
                round(self.min_configured_eta_minutes, 2)
                if self.min_configured_eta_minutes is not None
                else None
            ),
            "expected_spread_prevented_cells": round(self.expected_spread_prevented_cells, 3),
            "intervention_success_probability": round(self.intervention_success_probability, 4),
            "priority_score": round(self.priority_score, 4),
            "is_spot_ignition_front": self.is_spot_ignition_front,
        }


@dataclass(frozen=True)
class InventoryAllocationBreakdown:
    """Explicit separation of available, deployable, committed, and unavailable inventory."""

    configured_count: int
    configured_unit_ids: tuple[str, ...]
    total_initial_capacity_units: float
    total_remaining_capacity_units: float
    deployable_count: int
    deployable_unit_ids: tuple[str, ...]
    deployable_remaining_capacity_units: float
    committed_count: int
    committed_unit_ids: tuple[str, ...]
    committed_remaining_capacity_units: float
    unavailable_count: int
    unavailable_unit_ids: tuple[str, ...]
    unavailable_reasons: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_count": self.configured_count,
            "configured_unit_ids": list(self.configured_unit_ids),
            "total_initial_capacity_units": round(self.total_initial_capacity_units, 3),
            "total_remaining_capacity_units": round(self.total_remaining_capacity_units, 3),
            "deployable_count": self.deployable_count,
            "deployable_unit_ids": list(self.deployable_unit_ids),
            "deployable_remaining_capacity_units": round(self.deployable_remaining_capacity_units, 3),
            "committed_count": self.committed_count,
            "committed_unit_ids": list(self.committed_unit_ids),
            "committed_remaining_capacity_units": round(self.committed_remaining_capacity_units, 3),
            "unavailable_count": self.unavailable_count,
            "unavailable_unit_ids": list(self.unavailable_unit_ids),
            "unavailable_reasons": dict(self.unavailable_reasons),
        }


@dataclass(frozen=True)
class DemandCurvePoint:
    """Single step on the marginal demand-versus-capacity curve."""

    abstract_units_count: int
    allocated_capacity_units: float
    tasks_covered_count: int
    expected_spread_prevented_cells: float
    marginal_spread_prevented_cells: float
    coverage_fraction_of_necessary_benefit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "abstract_units_count": self.abstract_units_count,
            "allocated_capacity_units": round(self.allocated_capacity_units, 3),
            "tasks_covered_count": self.tasks_covered_count,
            "expected_spread_prevented_cells": round(self.expected_spread_prevented_cells, 3),
            "marginal_spread_prevented_cells": round(self.marginal_spread_prevented_cells, 3),
            "coverage_fraction_of_necessary_benefit": round(
                self.coverage_fraction_of_necessary_benefit, 4
            ),
        }


@dataclass(frozen=True)
class RecommendedUnitAssignment:
    """Marginal-benefit task assignment for one currently deployable abstract unit."""

    unit_id: str
    task_id: str
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    eta_minutes: float
    distance_m: float
    required_effort_units: float
    expected_spread_prevented_cells: float
    task_category: OperationalTaskCategory

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "task_id": self.task_id,
            "fire_cell": [self.fire_cell[0], self.fire_cell[1]],
            "engagement_cell": [self.engagement_cell[0], self.engagement_cell[1]],
            "eta_minutes": round(self.eta_minutes, 2),
            "distance_m": round(self.distance_m, 1),
            "required_effort_units": round(self.required_effort_units, 3),
            "expected_spread_prevented_cells": round(self.expected_spread_prevented_cells, 3),
            "task_category": self.task_category.value,
        }


@dataclass(frozen=True)
class ResourceShortfallReport:
    """Explicit incident demand deficit relative to deliverable configured inventory."""

    shortfall_abstract_units: int
    shortfall_capacity_units: float
    unmet_necessary_tasks_count: int
    unreachable_necessary_tasks_count: int
    shortfall_by_partition: Mapping[str, int]
    shortfall_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shortfall_abstract_units": self.shortfall_abstract_units,
            "shortfall_capacity_units": round(self.shortfall_capacity_units, 3),
            "unmet_necessary_tasks_count": self.unmet_necessary_tasks_count,
            "unreachable_necessary_tasks_count": self.unreachable_necessary_tasks_count,
            "shortfall_by_partition": dict(self.shortfall_by_partition),
            "shortfall_reasons": list(self.shortfall_reasons),
        }


@dataclass(frozen=True)
class ResourceDemandConfig:
    """Configurable thresholds and triggers for dynamic demand estimation."""

    min_marginal_spread_prevented_cells: float = 0.25
    max_curve_units_cap: int = 32
    strategic_horizon_steps: int = 18
    burnout_safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN
    wind_shift_angle_threshold_deg: float = 30.0
    wind_shift_speed_delta_m_s: float = 1.5
    hysteresis_rel_workload_delta: float = 0.12
    hysteresis_min_step_gap: int = 1
    spot_ignition_recency_steps: int = 3

    def __post_init__(self) -> None:
        if self.min_marginal_spread_prevented_cells < 0.0:
            raise ValueError("min_marginal_spread_prevented_cells must be >= 0")
        if self.max_curve_units_cap < 1:
            raise ValueError("max_curve_units_cap must be >= 1")
        if self.strategic_horizon_steps < 1:
            raise ValueError("strategic_horizon_steps must be >= 1")


@dataclass(frozen=True)
class ResourceDemandAssessment:
    """Typed, provenance-tagged dynamic incident resource-demand output contract."""

    decision_step: int
    elapsed_minutes: int
    incident_id: str
    active_burning_cells_count: int
    active_fire_front_count: int
    active_perimeter_edges_count: int
    operational_task_count: int
    necessary_task_count: int
    estimated_required_abstract_units: int
    required_abstract_units_lower_bound: int
    required_abstract_units_upper_bound: int
    required_suppression_capacity_units: float
    inventory: InventoryAllocationBreakdown
    optimal_recommended_deployment: tuple[RecommendedUnitAssignment, ...]
    idle_deployable_unit_reasons: Mapping[str, str]
    shortfall: ResourceShortfallReport
    extinction_feasible_under_current_inventory: bool
    containment_feasible_under_current_inventory: bool
    reference_unit_profile: ReferenceUnitCapabilityProfile
    demand_versus_capacity_curve: tuple[DemandCurvePoint, ...]
    tasks: tuple[OperationalTaskSpec, ...]
    recalculation_reason: str
    confidence_status: str
    drivers_increasing_demand: tuple[str, ...]
    drivers_reducing_demand: tuple[str, ...]
    input_availability_matrix: Mapping[str, str]
    missing_input_warnings: tuple[str, ...]
    uncertainty_notes: tuple[str, ...]
    unit_semantics_disclaimer: str = (
        "ABSTRACT_UNIT_CONTRACT_ONLY: counts represent abstract depletable UnitSpec resources "
        "and engine capacity units—NOT human firefighter headcounts, crew types, engines, or tankers."
    )
    capability_mapping_status: str = "ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING"
    configured_resource_summary: Mapping[str, Any] = field(default_factory=dict)
    typed_demand_by_category: Mapping[str, int] = field(default_factory=dict)
    headcount_demand_estimate: int | None = None
    water_litres_demand_estimate: float | None = None
    logistics_forecast: Mapping[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "decision_step": self.decision_step,
            "elapsed_minutes": self.elapsed_minutes,
            "incident_id": self.incident_id,
            "active_burning_cells_count": self.active_burning_cells_count,
            "active_fire_front_count": self.active_fire_front_count,
            "active_perimeter_edges_count": self.active_perimeter_edges_count,
            "operational_task_count": self.operational_task_count,
            "necessary_task_count": self.necessary_task_count,
            "estimated_required_abstract_units": self.estimated_required_abstract_units,
            "required_abstract_units_bounds": [
                self.required_abstract_units_lower_bound,
                self.required_abstract_units_upper_bound,
            ],
            "required_suppression_capacity_units": round(
                self.required_suppression_capacity_units, 3
            ),
            "configured_inventory_count": self.inventory.configured_count,
            "deployable_inventory_count": self.inventory.deployable_count,
            "committed_inventory_count": self.inventory.committed_count,
            "unavailable_inventory_count": self.inventory.unavailable_count,
            "recommended_deployment_count": len(self.optimal_recommended_deployment),
            "shortfall_abstract_units": self.shortfall.shortfall_abstract_units,
            "shortfall_capacity_units": round(self.shortfall.shortfall_capacity_units, 3),
            "extinction_feasible_under_current_inventory": self.extinction_feasible_under_current_inventory,
            "containment_feasible_under_current_inventory": self.containment_feasible_under_current_inventory,
            "confidence_status": self.confidence_status,
            "capability_mapping_status": self.capability_mapping_status,
            "headcount_demand_estimate": self.headcount_demand_estimate,
            "water_litres_demand_estimate": (
                round(self.water_litres_demand_estimate, 1)
                if self.water_litres_demand_estimate is not None
                else None
            ),
            "typed_demand_by_category": dict(self.typed_demand_by_category),
            "configured_resource_summary": dict(self.configured_resource_summary),
            "logistics_forecast": dict(self.logistics_forecast) if self.logistics_forecast is not None else None,
            "recalculation_reason": self.recalculation_reason,
            "drivers_increasing_demand": list(self.drivers_increasing_demand),
            "drivers_reducing_demand": list(self.drivers_reducing_demand),
            "unit_semantics_disclaimer": self.unit_semantics_disclaimer,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.to_summary_dict(),
            "inventory": self.inventory.to_dict(),
            "optimal_recommended_deployment": [
                a.to_dict() for a in self.optimal_recommended_deployment
            ],
            "idle_deployable_unit_reasons": dict(self.idle_deployable_unit_reasons),
            "shortfall": self.shortfall.to_dict(),
            "reference_unit_profile": self.reference_unit_profile.to_dict(),
            "demand_versus_capacity_curve": [
                p.to_dict() for p in self.demand_versus_capacity_curve
            ],
            "tasks": [t.to_dict() for t in self.tasks],
            "input_availability_matrix": dict(self.input_availability_matrix),
            "missing_input_warnings": list(self.missing_input_warnings),
            "uncertainty_notes": list(self.uncertainty_notes),
        }


def _find_connected_fire_fronts(
    cell_state: np.ndarray,
    *,
    surface_passable: np.ndarray,
) -> tuple[dict[tuple[int, int], int], int]:
    """Group BURNING cells into 8-connected fire fronts respecting Phase 2 water corners."""
    rows, cols = cell_state.shape
    burning_mask = cell_state == int(CellState.BURNING)
    comp_by_cell: dict[tuple[int, int], int] = {}
    front_id = 0
    for r in range(rows):
        for c in range(cols):
            if not burning_mask[r, c] or (r, c) in comp_by_cell:
                continue
            q = deque([(r, c)])
            comp_by_cell[(r, c)] = front_id
            while q:
                cr, cc = q.popleft()
                for dr, dc in _MOORE8:
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    if not burning_mask[nr, nc] or (nr, nc) in comp_by_cell:
                        continue
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, cr, cc, nr, nc, require_both_orthogonal=True
                    ):
                        continue
                    comp_by_cell[(nr, nc)] = front_id
                    q.append((nr, nc))
            front_id += 1
    return comp_by_cell, front_id


def _resolve_causal_weather(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    step: int,
    weather_timeline: Any | None = None,
) -> tuple[float | None, float | None, str, tuple[float, float] | None]:
    """Return (wind_speed_m_s, wind_from_deg, source_status, wind_enu_vec) causally at `step`."""
    tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    if tl is not None:
        from fireline.data.weather_continuity import resolve_weather_for_step

        res = resolve_weather_for_step(
            tl,
            step,
            decision_step=int(checkpoint.next_step_index),
            causal_only=True,
        )
        if res.is_available and res.weather_step is not None:
            ws = res.weather_step
            spd = float(ws.wind_speed_m_s)
            deg = float(ws.wind_direction_from_deg)
            return spd, deg, f"CAUSAL_WEATHER_TIMELINE:{res.status.value}", wind_from_deg_to_enu_vector(deg)
    elif dataset.weather is not None and step in dataset.weather.records["step"].values:
        ws = dataset.weather.get_step(step)
        spd = float(ws.wind_speed_m_s)
        deg = float(ws.wind_direction_from_deg)
        prov = dataset.weather.provenance.kind.value if dataset.weather.provenance else str(ws.provenance)
        return spd, deg, f"CAUSAL_WEATHER_SERIES:{prov}", wind_from_deg_to_enu_vector(deg)

    snap = checkpoint.spread_model_snapshot
    est_prof = getattr(snap, "estimated_profile", None)
    if (
        est_prof is not None
        and est_prof.wind_speed_m_s is not None
        and est_prof.wind_direction_from_deg is not None
    ):
        spd = float(est_prof.wind_speed_m_s)
        deg = float(est_prof.wind_direction_from_deg)
        return spd, deg, f"ESTIMATED_PROFILE:{est_prof.profile_name}", wind_from_deg_to_enu_vector(deg)

    return None, None, "UNAVAILABLE", None


def _resolve_reference_profile(
    agents: Mapping[str, AgentRuntimeState],
) -> ReferenceUnitCapabilityProfile:
    """Derive reference single-unit capability from median unit traits (never fleet count)."""
    if not agents:
        return ReferenceUnitCapabilityProfile(
            travel_speed_m_s=DEFAULT_REFERENCE_UNIT_SPEED_M_S,
            suppression_capacity_units=DEFAULT_REFERENCE_UNIT_CAPACITY_UNITS,
            suppression_rate_units_per_min=DEFAULT_REFERENCE_UNIT_RATE_UNITS_PER_MIN,
            suppression_effectiveness=1.0,
            cooldown_minutes=DEFAULT_REFERENCE_UNIT_COOLDOWN_MIN,
            profile_source="CANONICAL_FALLBACK_ABSTRACT_UNIT (no configured inventory)",
        )
    speeds = [float(u.travel_speed_m_s) for u in agents.values()]
    caps = [float(u.total_capacity_units) for u in agents.values()]
    rates = [float(u.suppression_rate_units_per_min) for u in agents.values()]
    effs = [float(u.suppression_effectiveness) for u in agents.values()]
    cds = [float(u.cooldown_duration_minutes) for u in agents.values()]
    return ReferenceUnitCapabilityProfile(
        travel_speed_m_s=float(np.median(speeds)),
        suppression_capacity_units=float(np.median(caps)),
        suppression_rate_units_per_min=float(np.median(rates)),
        suppression_effectiveness=float(np.median(effs)),
        cooldown_minutes=float(np.median(cds)),
        profile_source="EMPIRICAL_MEDIAN_OF_CONFIGURED_ABSTRACT_UNITS",
    )


def _derive_required_units_for_tasks(
    necessary_tasks: tuple[OperationalTaskSpec, ...],
    *,
    dataset: FirelineDataset,
    ref_profile: ReferenceUnitCapabilityProfile,
    elapsed_minutes: float,
    safety_margin_min: float,
    urgency_scale: float = 1.0,
    capacity_efficiency_scale: float = 1.0,
) -> tuple[int, float, int, dict[str, int]]:
    """Compute unconstrained incident unit & capacity demand inside terrain partitions.

    Combines (a) total necessary workload capacity and (b) parallel deadline
    scheduling over each partition's burning-front tasks without capping at any
    preset fleet count or crossing uncrossable water barriers.
    """
    if not necessary_tasks:
        return 0, 0.0, 0, {}

    req_cap_total = sum(t.required_effort_units for t in necessary_tasks) / max(
        0.1, float(ref_profile.suppression_effectiveness)
    )
    eff_ref_rate = max(
        1e-6,
        ref_profile.suppression_rate_units_per_min
        * ref_profile.suppression_effectiveness
        * capacity_efficiency_scale,
    )
    usable_unit_cap = max(
        1e-6,
        ref_profile.suppression_capacity_units
        * ref_profile.suppression_effectiveness
        * capacity_efficiency_scale,
    )

    by_part: dict[int, list[OperationalTaskSpec]] = {}
    for t in necessary_tasks:
        by_part.setdefault(t.traversability_component, []).append(t)

    total_units = 0
    unreachable_cnt = 0
    part_units_map: dict[str, int] = {}
    cell_m = float(dataset.grid.cell_size_m)
    ref_speed_m_per_min = max(1.0, ref_profile.travel_speed_m_s * 60.0)

    for comp_id, pt_tasks in sorted(by_part.items()):
        # Sort tasks inside partition by earliest urgency deadline & highest downstream threat.
        ordered = sorted(
            pt_tasks,
            key=lambda t: (
                t.time_to_burnout_minutes if t.time_to_burnout_minutes is not None else 999.0,
                -t.priority_score,
                t.fire_cell[0],
                t.fire_cell[1],
            ),
        )
        part_effort = sum(t.required_effort_units for t in ordered)
        cap_lb = int(math.ceil(part_effort / usable_unit_cap))

        # Greedy spatial-temporal deadline packing: represent each hypothetical
        # abstract unit by (available_at_rel_min, last_cell, rem_effort_capacity).
        hypo_units: list[list[Any]] = []
        # Initial mobilization offset: median ETA observed or nominal 1-step staging travel (~3 cells)
        known_etas = [t.min_configured_eta_minutes for t in ordered if t.min_configured_eta_minutes is not None]
        nominal_init_travel_min = (
            min(known_etas) if known_etas else (3.0 * cell_m / ref_speed_m_per_min)
        )

        for t in ordered:
            dead_cand = [
                d
                for d in (t.time_to_burnout_minutes, t.operational_deadline_minutes)
                if d is not None and math.isfinite(d)
            ]
            base_deadline = min(dead_cand) if dead_cand else 60.0
            eff_deadline = max(1.0, (base_deadline / max(0.35, urgency_scale)) - safety_margin_min)
            service_dur = t.required_effort_units / eff_ref_rate

            if comp_id <= 0:
                unreachable_cnt += 1
                continue

            # Try reusing an already-allocated partition unit that finishes & travels in time
            best_idx = -1
            best_finish = math.inf
            for idx, (avail_t, last_cell, rem_eff) in enumerate(hypo_units):
                if rem_eff < t.required_effort_units - 1e-6:
                    continue
                if last_cell is None:
                    travel_min = nominal_init_travel_min
                else:
                    dist_m = cell_m * math.hypot(t.fire_cell[0] - last_cell[0], t.fire_cell[1] - last_cell[1])
                    travel_min = dist_m / ref_speed_m_per_min
                t_finish = avail_t + travel_min + service_dur
                if t_finish <= eff_deadline and t_finish < best_finish:
                    best_finish = t_finish
                    best_idx = idx

            if best_idx >= 0:
                rem_after = hypo_units[best_idx][2] - t.required_effort_units
                next_avail = best_finish + ref_profile.cooldown_minutes
                hypo_units[best_idx] = [next_avail, t.fire_cell, rem_after]
            else:
                # Need an additional abstract unit for this partition's concurrent workload
                first_finish = nominal_init_travel_min + service_dur
                hypo_units.append(
                    [
                        first_finish + ref_profile.cooldown_minutes,
                        t.fire_cell,
                        max(0.0, usable_unit_cap - t.required_effort_units),
                    ]
                )

        needed_here = max(cap_lb, len(hypo_units)) if comp_id > 0 else cap_lb
        total_units += needed_here
        part_units_map[f"partition_{comp_id}"] = needed_here

    return total_units, float(req_cap_total), unreachable_cnt, part_units_map


def should_recalculate_demand(
    previous_assessment: ResourceDemandAssessment | None,
    current_checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    last_weather: tuple[float, float] | None = None,
    config: ResourceDemandConfig | None = None,
    weather_timeline: Any | None = None,
) -> tuple[bool, str]:
    """Evaluate dynamic recalculation triggers with hysteresis to avoid churn."""
    cfg = config or ResourceDemandConfig()
    step = int(current_checkpoint.next_step_index)
    if previous_assessment is None:
        return True, "INITIAL_DEMAND_ASSESSMENT"

    if (step - previous_assessment.decision_step) < cfg.hysteresis_min_step_gap:
        return False, "HYSTERESIS_MIN_STEP_GAP"

    st = current_checkpoint.current_state
    burning_now = int(st.burning_count)
    prev_burning = previous_assessment.active_burning_cells_count

    # 1. Spot fire or new ignition delta in recent interval
    recent_spots = sum(
        1
        for ev in current_checkpoint.simulation_events
        if ev.event_type == SimulationEventType.SPOT_IGNITION and ev.step == step
    )
    if recent_spots > 0:
        return True, f"SPOT_IGNITION_TRIGGERED({recent_spots})"

    # 2. Weather wind direction / speed shift trigger
    spd, deg, _, _ = _resolve_causal_weather(
        current_checkpoint, dataset, step=step, weather_timeline=weather_timeline
    )
    if spd is not None and deg is not None and last_weather is not None:
        prev_deg, prev_spd = last_weather
        ang_delta = abs(((deg - prev_deg + 540.0) % 360.0) - 180.0)
        spd_delta = abs(spd - prev_spd)
        if (
            ang_delta >= cfg.wind_shift_angle_threshold_deg
            or spd_delta >= cfg.wind_shift_speed_delta_m_s
        ):
            return True, f"WIND_SHIFT_TRIGGERED(d_ang={ang_delta:.1f},d_spd={spd_delta:.2f})"

    # 3. Unit availability or logistics state transition
    if current_checkpoint.controller_snapshot is not None:
        cur_deployable = sum(
            1
            for u in current_checkpoint.controller_snapshot.states.values()
            if u.status == UnitStatus.AVAILABLE
            and u.remaining_cooldown_minutes <= _EPS
            and u.remaining_capacity_units > _EPS
        )
        if cur_deployable != previous_assessment.inventory.deployable_count:
            return True, "UNIT_AVAILABILITY_CHANGED"
        log_mgr = getattr(current_checkpoint.controller_snapshot, "logistics_manager", None)
        if log_mgr is not None:
            cur_dig = log_mgr.digest()
            prev_log = previous_assessment.logistics_forecast or {}
            if prev_log.get("logistics_digest") != cur_dig:
                return True, "LOGISTICS_STATE_CHANGED"

    # 4. Fire extinction or major perimeter change beyond hysteresis band
    if burning_now == 0 and prev_burning > 0:
        return True, "FIRE_EXTINGUISHED"
    if prev_burning == 0 and burning_now > 0:
        return True, "NEW_ACTIVE_FIRE_DETECTED"
    if prev_burning > 0:
        rel_change = abs(burning_now - prev_burning) / float(prev_burning)
        if rel_change >= cfg.hysteresis_rel_workload_delta:
            return True, f"ACTIVE_PERIMETER_CHANGED({prev_burning}->{burning_now})"

    return False, "WITHIN_HYSTERESIS_BAND"


def estimate_incident_resource_demand(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    strategic_assessment: StrategicContainmentAssessment | None = None,
    previous_assessment: ResourceDemandAssessment | None = None,
    recalculation_reason: str = "EXPLICIT_EVALUATION",
    config: ResourceDemandConfig | None = None,
    weather_timeline: Any | None = None,
) -> ResourceDemandAssessment:
    """Estimate dynamic incident resource demand from checkpoint state and environment.

    Strictly separates configured inventory, deployable inventory, committed units,
    unavailable units, unconstrained incident demand, optimal marginal allocation,
    and honest deficit/shortfall.
    """
    cfg = config or ResourceDemandConfig()
    sim_state = checkpoint.current_state
    step = int(checkpoint.next_step_index)
    elapsed_min = float(sim_state.elapsed_minutes)
    ctrl = checkpoint.controller_snapshot

    agents: Mapping[str, AgentRuntimeState] = ctrl.states if ctrl is not None else {}
    sup_cfg: SuppressionConfig = (
        ctrl.config.suppression if ctrl is not None else SuppressionConfig()
    )
    dcfg: DispatchConfig = ctrl.config.dispatch if ctrl is not None else DispatchConfig()
    trav_pol: TraversabilityPolicy = (
        ctrl.config.traversability if ctrl is not None else TraversabilityPolicy()
    )
    eff_grid = (
        ctrl.suppression_effort
        if ctrl is not None
        else (
            sim_state.suppression_effort
            if sim_state.suppression_effort is not None
            else np.zeros(dataset.grid.shape, dtype=np.float64)
        )
    )

    # 1. Explicit input & capability availability audit (zero fabricated data)
    wind_spd, wind_deg, wx_status, wind_vec = _resolve_causal_weather(
        checkpoint, dataset, step=step, weather_timeline=weather_timeline
    )
    has_fuel_lyr = dataset.fuel_load_kg_m2 is not None
    has_moist_lyr = dataset.fuel_moisture_pct is not None
    has_canopy_lyr = dataset.get_layer("canopy_cover_fraction") is not None
    has_lc_lyr = dataset.get_layer("landcover_code") is not None
    has_elev_lyr = dataset.elevation_m is not None
    has_assets = assets is not None and len(assets.records) > 0

    input_matrix: dict[str, str] = {
        "weather_wind": wx_status,
        "elevation_m": dataset.elevation_m.provenance.kind.value if has_elev_lyr else "UNAVAILABLE",
        "landcover_code": dataset.get_layer("landcover_code").provenance.kind.value if has_lc_lyr else "UNAVAILABLE",
        "fuel_load_kg_m2": dataset.fuel_load_kg_m2.provenance.kind.value if has_fuel_lyr else "ESTIMATED_PROFILE_OR_UNAVAILABLE",
        "fuel_moisture_pct": dataset.fuel_moisture_pct.provenance.kind.value if has_moist_lyr else "ESTIMATED_PROFILE_OR_UNAVAILABLE",
        "canopy_cover_fraction": dataset.get_layer("canopy_cover_fraction").provenance.kind.value if has_canopy_lyr else "UNAVAILABLE",
        "protected_assets": "VERIFIED_ASSET_CATALOGUE" if has_assets else "UNAVAILABLE",
        "unit_contracts": "ABSTRACT_DEPLETABLE_UNITSPEC_ONLY (human_headcount/apparatus=UNAVAILABLE)",
    }

    missing_warnings: list[str] = []
    uncertainty_notes: list[str] = [
        "DEMAND_ESTIMATE_UNCALIBRATED: Workload and spread prevented rely on reduced-order simulation physics/heuristics.",
        "ABSTRACT_RESOURCE_UNITS: Unit counts reflect abstract depletable suppression units, not crew headcounts or vehicles.",
    ]
    if wind_spd is None or wind_deg is None:
        missing_warnings.append("WEATHER_WIND_UNAVAILABLE: Computing demand from fuel, terrain, and geometry without wind forcing.")
        uncertainty_notes.append("MISSING_WEATHER_ELEVATED_UNCERTAINTY: Lower/upper demand bounds widened.")
    if not has_assets:
        missing_warnings.append("PROTECTED_ASSETS_UNAVAILABLE: No verified asset catalogue loaded.")
    if not has_canopy_lyr:
        missing_warnings.append("CANOPY_COVER_UNAVAILABLE: Spotting lofting uses WorldCover class proxy where present.")

    confidence_status = (
        "LOW_CONFIDENCE_MISSING_WEATHER"
        if wind_spd is None
        else ("SCENARIO_ESTIMATED_NO_FIELD_CALIBRATION" if not (has_fuel_lyr and has_moist_lyr) else "SYNTHETIC_OR_DERIVED_ESTIMATE")
    )

    # 2. Protected asset rasterization (only when genuinely supplied)
    asset_crit_map: np.ndarray | None = None
    if has_assets and assets is not None:
        rast = rasterize_assets_to_grid(assets, dataset.grid)
        asset_crit_map = np.maximum(
            rast.direct_criticality_map,
            rast.buffered_criticality_map,
        )

    # 3. Strategic causal assessment (only if burning > 0 and CAUSAL_ONLY)
    strat: StrategicContainmentAssessment | None = strategic_assessment
    if strat is None and sim_state.burning_count > 0:
        try:
            causal_ckpt = checkpoint
            # Normalize to CAUSAL_ONLY STAGE1 view safely via engine helpers when needed
            if (
                checkpoint.causal_mode != CausalMode.CAUSAL_ONLY
                or checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH
            ):
                if checkpoint.boundary == CheckpointBoundary.POST_STEP and ctrl is not None and not checkpoint.completed:
                    from fireline.simulation.engine import (
                        prepare_stage1_checkpoint,
                        project_causal_decision_checkpoint,
                    )

                    causal_ckpt = project_causal_decision_checkpoint(
                        prepare_stage1_checkpoint(checkpoint, dataset)
                    )
                elif (
                    checkpoint.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
                    and checkpoint.causal_mode != CausalMode.CAUSAL_ONLY
                ):
                    from fireline.simulation.engine import project_causal_decision_checkpoint

                    causal_ckpt = project_causal_decision_checkpoint(checkpoint)
            if (
                causal_ckpt.causal_mode == CausalMode.CAUSAL_ONLY
                and causal_ckpt.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
            ):
                strat = assess_strategic_containment(
                    causal_ckpt,
                    dataset,
                    assets=assets,
                    config=StrategicPlanConfig(strategic_horizon_steps=cfg.strategic_horizon_steps),
                )
        except DatasetValidationError as exc:
            missing_warnings.append(f"STRATEGIC_PROJECTION_SKIPPED: {exc}")
        except Exception as exc:
            missing_warnings.append(f"STRATEGIC_PROJECTION_UNAVAILABLE: {type(exc).__name__}")

    # 4. Discover active fronts (respecting Phase 2 water corners) & recent spot ignitions
    surface_passable = sim_state.cell_state != int(CellState.NON_BURNABLE)
    front_map, num_fronts = _find_connected_fire_fronts(
        sim_state.cell_state, surface_passable=surface_passable
    )
    spot_cells: set[tuple[int, int]] = set()
    for ev in checkpoint.simulation_events:
        if (
            ev.event_type == SimulationEventType.SPOT_IGNITION
            and ev.row is not None
            and ev.col is not None
            and (step - int(ev.step)) <= cfg.spot_ignition_recency_steps
        ):
            spot_cells.add((int(ev.row), int(ev.col)))
    front_has_spot: dict[int, bool] = {}
    for (sr, sc) in spot_cells:
        if (sr, sc) in front_map:
            front_has_spot[front_map[(sr, sc)]] = True

    # Partition traversability map (standard crew/ground policy respecting WATER_LANDCOVER_CODE == 80)
    base_trav, comp_labels = get_static_traversability_components(
        dataset, policy=trav_pol
    )
    active_fire_mask = sim_state.cell_state == int(CellState.BURNING)

    # 5. Inventory classification: configured / committed / unavailable / deployable candidates
    # Pre-cache immutable OperationalResourcePackage references cleanly once per step.
    prof_by_uid: dict[str, OperationalResourcePackage] = {
        uid: u.spec.as_resource_package() for uid, u in agents.items()
    }
    res_catalogue = ResourceCatalogue(
        catalogue_id=f"{checkpoint.simulation_id}:fleet",
        packages=tuple(prof_by_uid[uid] for uid in sorted(prof_by_uid)),
        provenance_note="SIMULATION_CHECKPOINT_INVENTORY",
    )

    min_cap = max(1e-12, float(dcfg.min_dispatch_capacity_units))
    configured_ids = tuple(sorted(agents))
    committed_ids: list[str] = []
    candidate_deployable: list[AgentRuntimeState] = []
    unavail_reasons: dict[str, str] = {}
    reserved_cells: set[tuple[int, int]] = {u.position for u in agents.values()}
    committed_targets: set[tuple[int, int]] = set()

    for uid in configured_ids:
        u = agents[uid]
        if u.assigned_target is not None:
            reserved_cells.add(u.assigned_target.engagement_cell)
            committed_targets.add(u.assigned_target.fire_cell)
        if u.status in {UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING}:
            committed_ids.append(uid)
        elif u.lifecycle_state == ResourceLifecycleState.REFILLING:
            unavail_reasons[uid] = "ON_REFILLING"
        elif u.lifecycle_state == ResourceLifecycleState.RECOVERING:
            unavail_reasons[uid] = "ON_RECOVERING"
        elif u.status == UnitStatus.COOLDOWN or u.remaining_cooldown_minutes > _EPS:
            unavail_reasons[uid] = "ON_COOLDOWN"
        elif u.status == UnitStatus.UNAVAILABLE or u.remaining_capacity_units < min_cap:
            unavail_reasons[uid] = "CAPACITY_EXHAUSTED_OR_UNAVAILABLE"
        elif (
            u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= _EPS
        ):
            unavail_reasons[uid] = "WATER_TANK_EMPTY"
        else:
            candidate_deployable.append(u)

    # 6. Precompute Dijkstra reachability for candidate_deployable units
    rows, cols = dataset.grid.shape
    default_eng_r = dcfg.engagement_range_cells
    unit_route_tables: dict[str, tuple[Any, dict[tuple[int, int], tuple[tuple[int, int], float]]]] = {}

    burning_cells = find_burning_targets(sim_state.cell_state)
    burning_unclaimed = [fc for fc in burning_cells if fc not in committed_targets]

    for u in candidate_deployable:
        u_prof = prof_by_uid[u.unit_id]
        eng_r = (
            u_prof.capabilities.effective_range_cells
            if u_prof.capabilities.effective_range_cells is not None
            else default_eng_r
        )
        allow_direct = eng_r == 0 or dcfg.allow_direct_target_cell_fallback
        u_trav, u_comps = get_static_traversability_components(
            dataset, unit_constraints=u.movement_constraints, policy=trav_pol
        )
        u_comp = int(u_comps[u.position]) if bool(u_trav[u.position]) else 0
        other_occ = reserved_cells - {u.position}
        trav_grid = build_traversability_grid(
            dataset,
            unit_constraints=u.movement_constraints,
            policy=trav_pol,
            active_fire_mask=active_fire_mask,
            occupied_cells=other_occ,
        )
        reach_map: dict[tuple[int, int], tuple[tuple[int, int], float]] = {}
        routes: dict[tuple[int, int], Any] = {}
        if u_comp > 0 and burning_unclaimed:
            eng_by_fc: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]] = {}
            goal_cells: set[tuple[int, int]] = set()
            for fc in burning_unclaimed:
                engs = find_engagement_cells(
                    fc,
                    trav_grid,
                    dataset.grid,
                    engagement_range_cells=eng_r,
                    allow_direct_target_cell_fallback=allow_direct,
                    occupied_cells=other_occ,
                    unit_position=u.position,
                )
                eng_by_fc[fc] = engs
                for ec, _ in engs:
                    goal_cells.add(ec)
            if goal_cells:
                routes = compute_single_source_routes(
                    u.position,
                    goal_cells,
                    trav_grid,
                    dataset.grid,
                    travel_speed_m_s=u.travel_speed_m_s,
                )
            for fc, engs in eng_by_fc.items():
                best_pair: tuple[tuple[int, int], float] | None = None
                for ec, _ in engs:
                    rt = routes.get(ec)
                    if rt is not None:
                        eta = float(rt.estimated_travel_minutes)
                        if best_pair is None or eta < best_pair[1]:
                            best_pair = (ec, eta)
                if best_pair is not None:
                    reach_map[fc] = best_pair
        unit_route_tables[u.unit_id] = (routes, reach_map)

    # 7. Resolve local intensity/ROS/burnout for each burning cell & build operational tasks
    fuel_rate = float(checkpoint.config.fuel_consumption_rate_kg_m2_per_min)
    snap_model = checkpoint.spread_model_snapshot
    p_spread: PhysicsSpreadParameters = (
        snap_model.params
        if isinstance(getattr(snap_model, "params", None), PhysicsSpreadParameters)
        else PhysicsSpreadParameters()
    )
    spot_params: SpottingParameters = p_spread.spotting_params

    # Estimate head wind amplification cleanly (neutral 1.0 when weather unavailable)
    if wind_spd is not None and wind_deg is not None and wind_vec is not None:
        f_wind_head, _ = compute_wind_factor(
            wind_spd, wind_deg, float(wind_vec[0]), float(wind_vec[1]), p_spread
        )
        w_spd_eff = float(wind_spd)
    else:
        f_wind_head = 1.0
        w_spd_eff = 0.0

    # Resolve fuel and moisture safely (falling back cleanly to profile when needed)
    est_prof = getattr(snap_model, "estimated_profile", None)
    chokepoint_set = set(strat.chokepoint_cells) if strat is not None else set()
    downstream_map = strat.downstream_spread_by_cell if strat is not None else {}
    priority_map = strat.priority_by_cell if strat is not None else {}

    tasks: list[OperationalTaskSpec] = []
    total_open_edges = 0
    for fc in burning_cells:
        r, c = fc
        unburned_nbrs = 0
        for dr, dc in _MOORE8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                surface_passable, r, c, nr, nc, require_both_orthogonal=True
            ):
                continue
            if (
                int(sim_state.cell_state[nr, nc]) == int(CellState.UNBURNED)
                and float(sim_state.fuel_remaining[nr, nc]) > 0.0
            ):
                unburned_nbrs += 1
        total_open_edges += unburned_nbrs

        if fc in committed_targets:
            continue

        fuel_rem = float(sim_state.fuel_remaining[r, c])
        t_rem_burnout = (fuel_rem / fuel_rate) if fuel_rate > 0.0 else math.inf
        burnout_el = elapsed_min + t_rem_burnout
        req_total = sup_cfg.required_effort_units(fuel_rem)
        cur_eff = float(eff_grid[r, c])
        rem_eff = max(0.0, req_total - cur_eff)

        if has_moist_lyr and dataset.fuel_moisture_pct is not None:
            m_val = float(dataset.fuel_moisture_pct.data[r, c])
        elif est_prof is not None and est_prof.fuel_moisture_pct is not None:
            m_val = float(est_prof.fuel_moisture_pct)
        else:
            m_val = 15.0  # neutral reference only if unattached
        moist_mult = float(getattr(snap_model, "_effective_moisture_multiplier", getattr(snap_model, "fuel_moisture_multiplier", 1.0)))
        m_val_eff = m_val * moist_mult
        f_moist = float(compute_moisture_factor(m_val_eff, p_spread)) if math.isfinite(m_val_eff) else 0.0
        f_fuel = float(compute_fuel_factor(fuel_rem, p_spread))
        max_slope_f = 1.0
        if has_elev_lyr and dataset.elevation_m is not None:
            elev_arr = dataset.elevation_m.data
            cell_m_f = float(dataset.grid.cell_size_m)
            for dr, dc in _MOORE8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    d_m = cell_m_f * (math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
                    sl = float((elev_arr[nr, nc] - elev_arr[r, c]) / d_m)
                    sf = float(compute_slope_factor(sl, p_spread))
                    if sf > max_slope_f:
                        max_slope_f = sf
        head_ros_est = float(p_spread.base_ros_m_per_min) * float(f_wind_head) * max_slope_f * f_fuel * f_moist
        intensity = compute_fireline_intensity_proxy_kw_per_m(fuel_rem, head_ros_est, spot_params)
        spread_esc_min = (float(dataset.grid.cell_size_m) / max(0.5, head_ros_est)) * 2.2
        op_deadline = (
            min(t_rem_burnout, max(8.0, spread_esc_min))
            if math.isfinite(t_rem_burnout)
            else max(8.0, spread_esc_min)
        )

        spread_risk = compute_target_spread_risk(fc, sim_state, dataset, wind_vec, w_spd_eff)
        downstream = float(downstream_map.get(fc, float(unburned_nbrs) * (1.0 + 0.15 * w_spd_eff)))
        asset_crit = float(asset_crit_map[r, c]) if asset_crit_map is not None else 0.0
        fid = front_map.get(fc, 0)
        is_spot = bool(front_has_spot.get(fid, False) or fc in spot_cells)
        p_comp = int(comp_labels[r, c]) if bool(base_trav[r, c]) else 0

        # Also check adjacent engagement traversability if target itself is steep/burning
        if p_comp <= 0:
            for dr, dc in _MOORE8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and bool(base_trav[nr, nc]):
                    p_comp = int(comp_labels[nr, nc])
                    break

        is_necessary = (unburned_nbrs > 0) or (downstream > 0.05) or (asset_crit > 0.0)
        if not is_necessary:
            cat = OperationalTaskCategory.SELF_EXTINGUISHING_LOW_PRIORITY
        elif asset_crit > 0.0:
            cat = OperationalTaskCategory.VULNERABLE_ASSET_PROTECTION
        elif is_spot:
            cat = OperationalTaskCategory.ISOLATED_SPOT_FIRE_SUPPRESSION
        elif fc in chokepoint_set:
            cat = OperationalTaskCategory.STRATEGIC_CHOKEPOINT_DEFENSE
        elif wind_spd is not None and wind_spd >= 6.0 and spread_risk >= 1.5 * max(1.0, float(unburned_nbrs)):
            cat = OperationalTaskCategory.HEAD_FIRE_INTERCEPTION
        elif unburned_nbrs >= 2:
            cat = OperationalTaskCategory.ACTIVE_FRONT_SUPPRESSION
        else:
            cat = OperationalTaskCategory.FLANK_SUPPRESSION

        reach_uids: list[str] = []
        min_eta: float | None = None
        for uid, (_, rmap) in sorted(unit_route_tables.items()):
            if fc in rmap:
                u = agents[uid]
                u_prof = prof_by_uid[uid]
                u_caps = u_prof.capabilities
                # Respect configured task-category & max fireline-intensity limits cleanly
                if u_prof.supported_task_categories and cat.value not in u_prof.supported_task_categories:
                    continue
                if (
                    u_caps.max_fireline_intensity_kw_per_m is not None
                    and intensity > float(u_caps.max_fireline_intensity_kw_per_m)
                ):
                    continue
                if (
                    u.water_tank_capacity_litres is not None
                    and u.remaining_water_litres is not None
                    and u_caps.litres_per_suppression_unit is not None
                    and float(u.remaining_water_litres) + 1e-6 < rem_eff * float(u_caps.litres_per_suppression_unit)
                ):
                    continue
                eta = rmap[fc][1]
                # Verify burnout & capacity feasibility for configured unit visibility
                if is_solo_action_burnout_feasible(
                    elapsed_minutes=elapsed_min,
                    eta_minutes=eta,
                    remaining_effort_units=rem_eff,
                    suppression_rate_units_per_min=u.suppression_rate_units_per_min,
                    suppression_effectiveness=u.suppression_effectiveness,
                    remaining_capacity_units=u.remaining_capacity_units,
                    burnout_elapsed_minutes=burnout_el,
                    safety_margin_min=cfg.burnout_safety_margin_min,
                ):
                    reach_uids.append(uid)
                    if min_eta is None or eta < min_eta:
                        min_eta = eta

        expected_saved = max(0.0, downstream) + 2.0 * asset_crit
        p_succ = min(1.0, max(0.15, (t_rem_burnout / 25.0) if math.isfinite(t_rem_burnout) else 0.9))
        prio = (
            10.0 * asset_crit
            + float(priority_map.get(fc, 0.0))
            + 1.5 * expected_saved
            + spread_risk
            + (1.0 if is_spot else 0.0)
        )

        tasks.append(
            OperationalTaskSpec(
                task_id=f"task_r{r}_c{c}",
                category=cat,
                fire_cell=fc,
                front_id=fid,
                traversability_component=p_comp,
                operationally_necessary=is_necessary,
                required_effort_units=rem_eff,
                fireline_intensity_kw_per_m=intensity,
                unburned_neighbor_count=unburned_nbrs,
                spread_risk_score=spread_risk,
                projected_downstream_spread_cells=downstream,
                asset_criticality=asset_crit,
                fuel_remaining_kg_m2=fuel_rem,
                burnout_elapsed_minutes=burnout_el if math.isfinite(burnout_el) else None,
                time_to_burnout_minutes=t_rem_burnout if math.isfinite(t_rem_burnout) else None,
                operational_deadline_minutes=op_deadline,
                reachable_by_configured_unit_ids=tuple(reach_uids),
                min_configured_eta_minutes=min_eta,
                expected_spread_prevented_cells=expected_saved,
                intervention_success_probability=p_succ,
                priority_score=prio,
                is_spot_ignition_front=is_spot,
            )
        )

    necessary_tasks = tuple(
        t
        for t in tasks
        if t.operationally_necessary and t.expected_spread_prevented_cells >= cfg.min_marginal_spread_prevented_cells
    )

    # 8. Separate truly deployable units from unreachable configured units
    deployable_ids: list[str] = []
    idle_reasons: dict[str, str] = {}
    task_by_fc = {t.fire_cell: t for t in necessary_tasks}

    for u in candidate_deployable:
        uid = u.unit_id
        _, rmap = unit_route_tables[uid]
        has_any_feasible_nec = any(
            fc in rmap and uid in task_by_fc[fc].reachable_by_configured_unit_ids
            for fc in task_by_fc
        )
        if has_any_feasible_nec:
            deployable_ids.append(uid)
        elif not burning_cells:
            unavail_reasons[uid] = "NO_ACTIVE_FIRE_NO_TASK"
            idle_reasons[uid] = "NO_ACTIVE_FIRE"
        elif not necessary_tasks:
            idle_reasons[uid] = "ALL_REMAINING_FIRE_SELF_EXTINGUISHING_OR_ZERO_BENEFIT"
        elif not rmap:
            unavail_reasons[uid] = "UNREACHABLE_ALL_TARGETS_WATER_OR_TERRAIN_BLOCKED"
            idle_reasons[uid] = "UNREACHABLE_WATER_OR_TERRAIN_BARRIER"
        else:
            unavail_reasons[uid] = "NO_BURNOUT_FEASIBLE_OR_CAPACITY_MATCHED_TASK"
            idle_reasons[uid] = "TARGET_BURNS_OUT_BEFORE_ARRIVAL_OR_CAPACITY_INSUFFICIENT"

    deployable_set = set(deployable_ids)

    # 9. Optimal marginal allocation across currently deployable units
    assigned_tasks: set[tuple[int, int]] = set()
    used_engagement_cells: set[tuple[int, int]] = set()
    assignments: list[RecommendedUnitAssignment] = []

    # Candidate pairs sorted by marginal benefit / ETA (anti-clustering & coordination bonus across fronts)
    pair_pool: list[tuple[float, str, OperationalTaskSpec, tuple[int, int], float]] = []
    for uid in deployable_ids:
        _, rmap = unit_route_tables[uid]
        for t in necessary_tasks:
            if uid in t.reachable_by_configured_unit_ids:
                ec, eta = rmap[t.fire_cell]
                eff_score = (t.expected_spread_prevented_cells + 0.35 * t.priority_score) / (
                    1.0 + 0.08 * eta
                )
                pair_pool.append((eff_score, uid, t, ec, eta))

    pair_pool.sort(key=lambda item: (-item[0], item[4], item[1], item[2].fire_cell))
    covered_fronts: set[int] = set()
    used_units: set[str] = set()

    # Two-pass selection: Pass 1 gives highest-benefit distinct fronts priority; Pass 2 fills remaining deployable units.
    for distinct_front_only in (True, False):
        for _, uid, t, ec, eta in pair_pool:
            if uid in used_units or t.fire_cell in assigned_tasks or ec in used_engagement_cells:
                continue
            if distinct_front_only and t.front_id in covered_fronts:
                continue
            u = agents[uid]
            routes_u, _ = unit_route_tables[uid]
            path_res = routes_u.get(ec)
            dist_m = float(path_res.total_distance_m) if path_res is not None else 0.0
            assignments.append(
                RecommendedUnitAssignment(
                    unit_id=uid,
                    task_id=t.task_id,
                    fire_cell=t.fire_cell,
                    engagement_cell=ec,
                    eta_minutes=eta,
                    distance_m=dist_m,
                    required_effort_units=t.required_effort_units,
                    expected_spread_prevented_cells=t.expected_spread_prevented_cells,
                    task_category=t.category,
                )
            )
            used_units.add(uid)
            assigned_tasks.add(t.fire_cell)
            used_engagement_cells.add(ec)
            covered_fronts.add(t.front_id)

    for uid in deployable_ids:
        if uid not in used_units and uid not in idle_reasons:
            idle_reasons[uid] = "ALL_BENEFICIAL_FEASIBLE_TASKS_COVERED_OR_NEGATIVE_MARGINAL_VALUE"

    # 10. Dynamic unconstrained demand & lower/upper bounds + marginal capacity curve
    ref_profile = _resolve_reference_profile(agents)
    nom_units, req_cap_units, unreachable_nec_cnt, part_units_map = _derive_required_units_for_tasks(
        necessary_tasks,
        dataset=dataset,
        ref_profile=ref_profile,
        elapsed_minutes=elapsed_min,
        safety_margin_min=cfg.burnout_safety_margin_min,
        urgency_scale=1.0,
        capacity_efficiency_scale=1.0,
    )

    # Lower / upper demand bounds reflecting genuine input/spread uncertainty (widen if weather missing)
    lo_urgency = 0.75 if wind_spd is not None else 0.65
    hi_urgency = 1.35 if wind_spd is not None else 1.55
    lo_units, _, _, _ = _derive_required_units_for_tasks(
        necessary_tasks,
        dataset=dataset,
        ref_profile=ref_profile,
        elapsed_minutes=elapsed_min,
        safety_margin_min=cfg.burnout_safety_margin_min,
        urgency_scale=lo_urgency,
        capacity_efficiency_scale=1.15,
    )
    hi_units, _, _, _ = _derive_required_units_for_tasks(
        necessary_tasks,
        dataset=dataset,
        ref_profile=ref_profile,
        elapsed_minutes=elapsed_min,
        safety_margin_min=cfg.burnout_safety_margin_min,
        urgency_scale=hi_urgency,
        capacity_efficiency_scale=0.85,
    )
    lo_units = min(lo_units, nom_units)
    hi_units = max(hi_units, nom_units)

    # Construct demand-versus-capacity curve adding capacity one reference unit at a time
    curve: list[DemandCurvePoint] = []
    ranked_nec = sorted(
        necessary_tasks,
        key=lambda t: (-t.expected_spread_prevented_cells, -t.priority_score, t.fire_cell),
    )
    total_benefit_available = sum(t.expected_spread_prevented_cells for t in ranked_nec)
    remaining_for_curve = list(ranked_nec)
    cum_cap = 0.0
    cum_covered = 0
    cum_saved = 0.0
    usable_ref_cap = ref_profile.suppression_capacity_units * ref_profile.suppression_effectiveness
    max_curve_k = min(cfg.max_curve_units_cap, max(nom_units + 2, len(configured_ids) + 2, 1))
    if not ranked_nec:
        curve.append(
            DemandCurvePoint(
                abstract_units_count=0,
                allocated_capacity_units=0.0,
                tasks_covered_count=0,
                expected_spread_prevented_cells=0.0,
                marginal_spread_prevented_cells=0.0,
                coverage_fraction_of_necessary_benefit=1.0,
            )
        )
    else:
        for k in range(1, max_curve_k + 1):
            unit_budget = usable_ref_cap
            gain_k = 0.0
            while remaining_for_curve and unit_budget >= remaining_for_curve[0].required_effort_units - 1e-6:
                t_cov = remaining_for_curve.pop(0)
                unit_budget -= t_cov.required_effort_units
                cum_covered += 1
                gain_k += t_cov.expected_spread_prevented_cells
            cum_cap += ref_profile.suppression_capacity_units
            cum_saved += gain_k
            cov_frac = (cum_saved / total_benefit_available) if total_benefit_available > 0.0 else 1.0
            curve.append(
                DemandCurvePoint(
                    abstract_units_count=k,
                    allocated_capacity_units=cum_cap,
                    tasks_covered_count=cum_covered,
                    expected_spread_prevented_cells=cum_saved,
                    marginal_spread_prevented_cells=gain_k,
                    coverage_fraction_of_necessary_benefit=cov_frac,
                )
            )
            if not remaining_for_curve or gain_k < cfg.min_marginal_spread_prevented_cells:
                break

    # 11. Honest shortfall against DELIVERABLE capacity & reachable deployable units
    dep_cap_total = sum(float(agents[uid].remaining_capacity_units) for uid in deployable_ids)
    com_cap_total = sum(float(agents[uid].remaining_capacity_units) for uid in committed_ids)
    deliverable_cap = dep_cap_total + com_cap_total

    shortfall_units = max(0, nom_units - (len(deployable_ids) + len(committed_ids)))
    shortfall_cap = max(0.0, req_cap_units - deliverable_cap)
    covered_by_recs = {a.fire_cell for a in assignments} | committed_targets
    unmet_nec_tasks = [t for t in necessary_tasks if t.fire_cell not in covered_by_recs]

    shortfall_reasons: list[str] = []
    if len(unavail_reasons) > 0:
        counts_by_reason: dict[str, int] = {}
        for rsn in unavail_reasons.values():
            counts_by_reason[rsn] = counts_by_reason.get(rsn, 0) + 1
        for rsn, cnt in sorted(counts_by_reason.items()):
            shortfall_reasons.append(f"{cnt}_UNIT(S)_{rsn}")
    if shortfall_units > 0:
        shortfall_reasons.append(
            f"CONCURRENT_WORKLOAD_DEFICIT_{shortfall_units}_ABSTRACT_UNITS"
        )
    if shortfall_cap > 1e-6:
        shortfall_reasons.append(
            f"SUPPRESSION_CAPACITY_DEFICIT_{shortfall_cap:.1f}_UNITS"
        )
    if unreachable_nec_cnt > 0:
        shortfall_reasons.append(
            f"TERRAIN_OR_WATER_ISOLATED_TASKS_{unreachable_nec_cnt}"
        )

    extinction_feasible = (
        len(necessary_tasks) == 0 and len(burning_cells) == 0
    ) or (
        shortfall_units == 0
        and shortfall_cap <= 1e-6
        and len(unmet_nec_tasks) == 0
        and unreachable_nec_cnt == 0
    )
    containment_feasible = (
        len(necessary_tasks) == 0
        or (len(unmet_nec_tasks) == 0 and shortfall_cap <= 1e-6 and unreachable_nec_cnt == 0)
    )

    # 12. Explain main environmental drivers increasing or reducing demand
    inc_drivers: list[str] = []
    red_drivers: list[str] = []
    if num_fronts > 1:
        inc_drivers.append(f"MULTIPLE_DISCONNECTED_FIRE_FRONTS({num_fronts})")
    if front_has_spot:
        inc_drivers.append("ACTIVE_SPOT_IGNITION_FRONT(S)")
    if wind_spd is not None:
        if wind_spd >= 8.0:
            inc_drivers.append(f"HIGH_WIND_SPEED({wind_spd:.1f}m/s)")
        elif wind_spd <= 2.5:
            red_drivers.append(f"LIGHT_WIND_SPEED({wind_spd:.1f}m/s)")
    if total_open_edges > len(burning_cells) * 2:
        inc_drivers.append(f"HIGH_OPEN_FUEL_EXPOSURE({total_open_edges}_edges)")
    elif len(necessary_tasks) < len(burning_cells):
        red_drivers.append(
            f"SELF_EXTINGUISHING_INTERIOR_CELLS({len(burning_cells) - len(necessary_tasks)})"
        )
    if unreachable_nec_cnt > 0:
        inc_drivers.append(f"WATER_OR_SLOPE_FRAGMENTATION({unreachable_nec_cnt}_isolated_tasks)")
    if has_assets:
        inc_drivers.append("VERIFIED_PROTECTED_ASSETS_EXPOSED")

    res_summary = res_catalogue.summary_dict()
    live_rem_water = sum(
        float(agents[uid].remaining_water_litres)
        for uid in configured_ids
        if agents[uid].remaining_water_litres is not None
    )
    res_summary["known_remaining_water_litres"] = round(live_rem_water, 1)

    typed_pkgs = [p for p in res_catalogue.packages if not p.is_abstract_legacy]
    has_productivity_mapping = bool(typed_pkgs) and (
        res_catalogue.abstract_legacy_count == 0
        and res_catalogue.exact_personnel_headcount is not None
        and all(
            p.capabilities.suppression_effectiveness is not None
            and p.capabilities.suppression_rate_units_per_min is not None
            and p.capabilities.capability_provenance != "UNSPECIFIED"
            and "UNVERIFIED" not in p.capabilities.capability_provenance
            and not p.capabilities.capability_provenance.startswith("LEGACY_")
            for p in typed_pkgs
        )
    )

    typed_demand_map: dict[str, int] = {}
    headcount_demand: int | None = None
    water_demand_litres: float | None = None

    if not typed_pkgs:
        cap_mapping_status = "ABSTRACT_UNITS_ONLY_MISSING_REAL_MAPPING"
        input_matrix["unit_contracts"] = "ABSTRACT_DEPLETABLE_UNITSPEC_ONLY (human_headcount/apparatus=UNAVAILABLE)"
        missing_warnings.append(
            "MISSING_REAL_CAPABILITY_MAPPING: Fleet uses legacy abstract UnitSpecs; preserving abstract demand without crew headcount or litre conversions."
        )
        sem_disclaimer = (
            "ABSTRACT_UNIT_CONTRACT_ONLY: counts represent abstract depletable UnitSpec resources "
            "and engine capacity units—NOT human firefighter headcounts, crew types, engines, or tankers."
        )
    else:
        input_matrix["unit_contracts"] = (
            f"TYPED_RESOURCE_PACKAGES(typed={len(typed_pkgs)}, abstract_legacy={res_catalogue.abstract_legacy_count})"
        )
        # Allocate necessary task counts proportionally into configured resource categories
        cat_weights: dict[str, float] = {}
        unassigned_tasks_cnt = 0
        for t in necessary_tasks:
            matched_cats = sorted(
                {
                    p.category.value
                    for p in res_catalogue.packages
                    if (
                        not p.supported_task_categories
                        or t.category.value in p.supported_task_categories
                    )
                    and (
                        p.capabilities.max_fireline_intensity_kw_per_m is None
                        or t.fireline_intensity_kw_per_m <= float(p.capabilities.max_fireline_intensity_kw_per_m)
                    )
                }
            )
            if matched_cats:
                non_leg = [c for c in matched_cats if c != "ABSTRACT_LEGACY_UNIT"]
                elig = non_leg if non_leg else matched_cats
                w = 1.0 / float(len(elig))
                for cname in elig:
                    cat_weights[cname] = cat_weights.get(cname, 0.0) + w
            else:
                unassigned_tasks_cnt += 1

        if nom_units > 0 and cat_weights:
            total_matched = sum(cat_weights.values())
            remaining_u = nom_units
            sorted_cats = sorted(cat_weights.items())
            for idx, (cname, wt) in enumerate(sorted_cats):
                if idx == len(sorted_cats) - 1:
                    alloc_u = max(0, remaining_u)
                else:
                    alloc_u = min(remaining_u, max(1, int(round(nom_units * (wt / max(1e-9, total_matched))))))
                if alloc_u > 0:
                    typed_demand_map[cname] = alloc_u
                    remaining_u -= alloc_u
        if unassigned_tasks_cnt > 0 and nom_units > sum(typed_demand_map.values()):
            typed_demand_map["UNMATCHED_CAPABILITY_GAP"] = nom_units - sum(typed_demand_map.values())

        if has_productivity_mapping:
            cap_mapping_status = "CONFIGURED_TYPED_CAPABILITY_MAPPING"
            hc_by_cat: dict[str, list[float]] = {}
            for p in typed_pkgs:
                hc = p.total_personnel_headcount
                if hc is not None:
                    hc_by_cat.setdefault(p.category.value, []).append(float(hc))
            hc_est = 0.0
            for cname, u_cnt in typed_demand_map.items():
                vals = hc_by_cat.get(cname)
                if vals:
                    hc_est += u_cnt * float(np.median(vals))
                else:
                    all_hc = [float(p.total_personnel_headcount) for p in typed_pkgs if p.total_personnel_headcount is not None]
                    if all_hc:
                        hc_est += u_cnt * float(np.median(all_hc))
            headcount_demand = int(round(hc_est)) if nom_units > 0 else 0
        else:
            cap_mapping_status = "PARTIAL_TYPED_RESOURCES_MISSING_PRODUCTIVITY_MAPPING"
            missing_warnings.append(
                "MISSING_CREW_PRODUCTIVITY_MAPPING: Preserving abstract unit demand without estimating firefighter headcount."
            )

        if res_catalogue.all_typed_have_explicit_water_mapping:
            lpu_vals = [
                float(p.capabilities.litres_per_suppression_unit)
                for p in typed_pkgs
                if p.capabilities.litres_per_suppression_unit is not None
            ]
            if lpu_vals:
                water_demand_litres = float(req_cap_units) * float(np.median(lpu_vals))
        else:
            missing_warnings.append(
                "MISSING_WATER_SUPPRESSION_CALIBRATION: Suppression capacity units not converted to litres without explicit calibration."
            )

        sem_disclaimer = (
            "MIXED_TYPED_AND_ENGINE_CAPABILITY_MODEL: Personnel headcount counts distinct crew roles "
            "(never double-counted with apparatus); physical capabilities remain explicit or UNAVAILABLE."
        )

    inv = InventoryAllocationBreakdown(
        configured_count=len(configured_ids),
        configured_unit_ids=configured_ids,
        total_initial_capacity_units=sum(float(agents[uid].total_capacity_units) for uid in configured_ids),
        total_remaining_capacity_units=sum(float(agents[uid].remaining_capacity_units) for uid in configured_ids),
        deployable_count=len(deployable_ids),
        deployable_unit_ids=tuple(deployable_ids),
        deployable_remaining_capacity_units=dep_cap_total,
        committed_count=len(committed_ids),
        committed_unit_ids=tuple(committed_ids),
        committed_remaining_capacity_units=com_cap_total,
        unavailable_count=len(unavail_reasons),
        unavailable_unit_ids=tuple(sorted(unavail_reasons)),
        unavailable_reasons=dict(sorted(unavail_reasons.items())),
    )

    shortfall = ResourceShortfallReport(
        shortfall_abstract_units=shortfall_units,
        shortfall_capacity_units=shortfall_cap,
        unmet_necessary_tasks_count=len(unmet_nec_tasks),
        unreachable_necessary_tasks_count=unreachable_nec_cnt,
        shortfall_by_partition=part_units_map,
        shortfall_reasons=tuple(shortfall_reasons),
    )

    # 13. Logistics arrival & replenishment forecast (incoming resources NEVER count as deployable now)
    log_forecast: dict[str, Any] | None = None
    log_mgr = getattr(ctrl, "logistics_manager", None) if ctrl is not None else None
    if log_mgr is not None:
        from fireline.contracts.logistics import ResourceLocationKind

        horizon_rem_min = max(
            float(cfg.strategic_horizon_steps * checkpoint.config.step_minutes),
            float((checkpoint.original_horizon_steps - step) * checkpoint.config.step_minutes),
        )
        phys_avail_now = sum(
            1
            for u in agents.values()
            if u.status == UnitStatus.AVAILABLE and u.lifecycle_state == ResourceLifecycleState.AVAILABLE
        )
        staged_avail = [
            r
            for r in log_mgr.records.values()
            if r.location_kind == ResourceLocationKind.STAGING_DEPOT
            and r.lifecycle_state == ResourceLifecycleState.AVAILABLE
        ]
        mobilising_recs = [
            r
            for r in log_mgr.records.values()
            if r.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
            and r.lifecycle_state == ResourceLifecycleState.MOBILISING
        ]
        travelling_recs = [
            r
            for r in log_mgr.records.values()
            if r.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
            and r.lifecycle_state == ResourceLifecycleState.TRAVELLING
        ]
        refilling_recs = [
            r
            for r in log_mgr.records.values()
            if r.lifecycle_state == ResourceLifecycleState.REFILLING
            or r.location_kind == ResourceLocationKind.IN_TRANSIT_TO_WATER
        ]
        recovering_recs = [
            r
            for r in log_mgr.records.values()
            if r.lifecycle_state == ResourceLifecycleState.RECOVERING
        ]

        incoming_within: list[dict[str, Any]] = []
        incoming_cap = 0.0
        for r in sorted(
            mobilising_recs + travelling_recs,
            key=lambda item: float(item.eta_minutes if item.eta_minutes is not None else math.inf),
        ):
            rel_eta = (
                max(0.0, float(r.eta_minutes) - elapsed_min)
                if r.eta_minutes is not None
                else None
            )
            within = rel_eta is not None and rel_eta <= horizon_rem_min + _EPS
            r_cap = float(
                r.runtime_capacity_units
                if r.runtime_capacity_units is not None
                else (r.package.capabilities.suppression_capacity_units or 0.0)
            )
            if within:
                incoming_cap += r_cap
                incoming_within.append(
                    {
                        "resource_id": r.resource_id,
                        "depot_id": r.depot_id,
                        "resource_category": r.package.category.value,
                        "lifecycle_state": r.lifecycle_state.value,
                        "eta_minutes": round(float(r.eta_minutes), 2) if r.eta_minutes is not None else None,
                        "eta_relative_min": round(float(rel_eta), 2) if rel_eta is not None else None,
                        "arrival_step": r.arrival_step,
                        "destination_cell": list(r.destination_cell) if r.destination_cell else None,
                        "capacity_units": round(r_cap, 2),
                    }
                )

        # Evaluate read-only wait-vs-immediate advisory when stronger reinforcements arrive soon
        wait_advisories: list[dict[str, Any]] = []
        rec_by_cell = {a.fire_cell: a for a in assignments}
        for inc in sorted(
            mobilising_recs + travelling_recs,
            key=lambda item: float(item.eta_minutes if item.eta_minutes is not None else math.inf),
        ):
            if inc.eta_minutes is None:
                continue
            rel_eta = max(0.0, float(inc.eta_minutes) - elapsed_min)
            if rel_eta > horizon_rem_min:
                continue
            inc_eff = float(inc.package.capabilities.suppression_effectiveness or 1.0)
            for t in necessary_tasks[:6]:
                imm = rec_by_cell.get(t.fire_cell)
                imm_eff = (
                    float(agents[imm.unit_id].suppression_effectiveness)
                    if imm is not None and imm.unit_id in agents
                    else 1.0
                )
                recommend_wait = False
                rsn = "IMMEDIATE_DISPATCH_PREFERRED"
                if imm is not None:
                    if (
                        inc_eff > imm_eff + 0.15
                        and rel_eta <= imm.eta_minutes + 5.0
                        and (t.time_to_burnout_minutes is None or rel_eta + 5.0 <= t.time_to_burnout_minutes)
                    ):
                        recommend_wait = True
                        rsn = (
                            f"WAIT_FOR_{inc.resource_id}_EFF_{inc_eff:.2f}_IN_{rel_eta:.1f}M"
                        )
                elif t.time_to_burnout_minutes is None or rel_eta <= t.time_to_burnout_minutes:
                    recommend_wait = True
                    rsn = f"INCOMING_{inc.resource_id}_ARRIVES_IN_{rel_eta:.1f}M"
                wait_advisories.append(
                    {
                        "task_id": t.task_id,
                        "fire_cell": list(t.fire_cell),
                        "incoming_resource_id": inc.resource_id,
                        "eta_relative_min": round(rel_eta, 2),
                        "immediate_unit_id": imm.unit_id if imm is not None else None,
                        "recommend_wait": recommend_wait,
                        "rationale": rsn,
                    }
                )
                break

        log_forecast = {
            "logistics_digest": log_mgr.digest(),
            "physically_available_now_count": phys_avail_now,
            "deployable_now_count": len(deployable_ids),
            "staged_available_now_count": len(staged_avail),
            "mobilising_count": len(mobilising_recs),
            "travelling_incoming_count": len(travelling_recs),
            "committed_elsewhere_count": len(committed_ids),
            "refilling_count": len(refilling_recs),
            "recovering_count": len(recovering_recs),
            "unavailable_count": len(unavail_reasons),
            "incoming_arrivals_within_horizon": incoming_within,
            "incoming_capacity_within_horizon_units": round(incoming_cap, 2),
            "net_shortfall_after_incoming_units": max(0, shortfall_units - len(incoming_within)),
            "wait_vs_immediate_advisories": wait_advisories,
        }

    return ResourceDemandAssessment(
        decision_step=step,
        elapsed_minutes=int(elapsed_min),
        incident_id=checkpoint.simulation_id,
        active_burning_cells_count=len(burning_cells),
        active_fire_front_count=num_fronts,
        active_perimeter_edges_count=total_open_edges,
        operational_task_count=len(tasks),
        necessary_task_count=len(necessary_tasks),
        estimated_required_abstract_units=nom_units,
        required_abstract_units_lower_bound=lo_units,
        required_abstract_units_upper_bound=hi_units,
        required_suppression_capacity_units=req_cap_units,
        inventory=inv,
        optimal_recommended_deployment=tuple(assignments),
        idle_deployable_unit_reasons=dict(sorted(idle_reasons.items())),
        shortfall=shortfall,
        extinction_feasible_under_current_inventory=extinction_feasible,
        containment_feasible_under_current_inventory=containment_feasible,
        reference_unit_profile=ref_profile,
        demand_versus_capacity_curve=tuple(curve),
        tasks=tuple(tasks),
        recalculation_reason=recalculation_reason,
        confidence_status=confidence_status,
        drivers_increasing_demand=tuple(inc_drivers),
        drivers_reducing_demand=tuple(red_drivers),
        input_availability_matrix=input_matrix,
        missing_input_warnings=tuple(missing_warnings),
        uncertainty_notes=tuple(uncertainty_notes),
        unit_semantics_disclaimer=sem_disclaimer,
        capability_mapping_status=cap_mapping_status,
        configured_resource_summary=res_summary,
        typed_demand_by_category=typed_demand_map,
        headcount_demand_estimate=headcount_demand,
        water_litres_demand_estimate=water_demand_litres,
        logistics_forecast=log_forecast,
    )

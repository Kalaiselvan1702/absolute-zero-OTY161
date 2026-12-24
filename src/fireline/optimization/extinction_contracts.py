"""Frozen shared interfaces for FIRELINE Phase 7 adaptive multi-agent extinction optimiser.

Owned exclusively by the Lead Orchestrator. All parallel Phase 7 workstreams
(operational tasks, multi-agent resource assignment, demand/logistics review,
unified coordinator, rolling-horizon/API integration, and independent tests)
import these contracts so there is a single authoritative definition of:
  - Dynamic incident sectors & operational tasks (extending Phase 4 OperationalTaskSpec)
  - Resource-to-task assignments & unassigned/rejection explanations
  - Adaptive replanning triggers
  - Explicit incident terminal & extinction verification states
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from fireline.agents.contracts import PlannedRoute
from fireline.agents.dispatch import DispatchPlan
from fireline.optimization.resource_demand import OperationalTaskSpec


class IncidentTerminalStatus(str, Enum):
    """Explicit incident terminal classification separating containment from extinction."""

    EXTINGUISHED = "EXTINGUISHED"
    CONTAINED = "CONTAINED"
    RESOURCE_LIMITED = "RESOURCE_LIMITED"
    UNREACHABLE = "UNREACHABLE"
    UNSAFE_TO_ATTACK = "UNSAFE_TO_ATTACK"
    HORIZON_REACHED = "HORIZON_REACHED"
    WEATHER_INPUT_EXHAUSTED = "WEATHER_INPUT_EXHAUSTED"
    ACTIVE = "ACTIVE"


class ExtendedTaskRole(str, Enum):
    """Fine-grained firefighting operational role for a task or cluster."""

    HEAD_FIRE = "HEAD_FIRE"
    LEFT_FLANK = "LEFT_FLANK"
    RIGHT_FLANK = "RIGHT_FLANK"
    REAR_FIRE = "REAR_FIRE"
    SEPARATE_FRONT = "SEPARATE_FRONT"
    RESIDUAL_FIRE = "RESIDUAL_FIRE"
    ISOLATED_SPOT_FIRE = "ISOLATED_SPOT_FIRE"
    STRATEGIC_CORRIDOR = "STRATEGIC_CORRIDOR"
    CHOKEPOINT_PROTECTION = "CHOKEPOINT_PROTECTION"
    VULNERABLE_ASSET_PROTECTION = "VULNERABLE_ASSET_PROTECTION"


@dataclass(frozen=True)
class FireSectorSummary:
    """Dynamically partitioned fire sector derived from current geometry & spread connectivity."""

    sector_id: str
    front_id: int
    centroid_row_col: tuple[float, float]
    azimuth_deg: float
    fire_cells: tuple[tuple[int, int], ...]
    unburned_adjacent_cells: int
    traversability_components: tuple[int, ...]
    has_spot_ignition: bool
    spot_reachability_exposed: bool
    dominant_intensity_kw_per_m: float
    projected_downstream_spread_cells: float

    def __post_init__(self) -> None:
        if not self.sector_id or not self.sector_id.strip():
            raise ValueError("FireSectorSummary.sector_id must be non-empty.")
        if not self.fire_cells:
            raise ValueError("FireSectorSummary.fire_cells must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sector_id": self.sector_id,
            "front_id": int(self.front_id),
            "centroid_row_col": [
                round(float(self.centroid_row_col[0]), 2),
                round(float(self.centroid_row_col[1]), 2),
            ],
            "azimuth_deg": round(float(self.azimuth_deg), 1),
            "cell_count": len(self.fire_cells),
            "fire_cells": [[int(r), int(c)] for r, c in self.fire_cells],
            "unburned_adjacent_cells": int(self.unburned_adjacent_cells),
            "traversability_components": [int(v) for v in self.traversability_components],
            "has_spot_ignition": bool(self.has_spot_ignition),
            "spot_reachability_exposed": bool(self.spot_reachability_exposed),
            "dominant_intensity_kw_per_m": round(float(self.dominant_intensity_kw_per_m), 2),
            "projected_downstream_spread_cells": round(
                float(self.projected_downstream_spread_cells), 3
            ),
        }


@dataclass(frozen=True)
class OperationalTaskDescriptor:
    """Typed Phase 7 operational task wrapping authoritative Phase 4 OperationalTaskSpec."""

    base_task: OperationalTaskSpec
    incident_id: str
    checkpoint_step: int
    role: ExtendedTaskRole
    sector_id: str
    target_cells: tuple[tuple[int, int], ...]
    surface_spread_component_id: int
    crew_access_component_ids: tuple[int, ...]
    spotting_reachable_risk: float
    required_capabilities: tuple[str, ...]
    required_capacity_units: float
    estimated_duration_minutes: float | None
    uncertainty_note: str
    feasible: bool
    rejection_reason: str | None = None

    @property
    def task_id(self) -> str:
        return self.base_task.task_id

    @property
    def fire_cell(self) -> tuple[int, int]:
        return self.base_task.fire_cell

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.base_task.to_dict(),
            "incident_id": self.incident_id,
            "checkpoint_step": int(self.checkpoint_step),
            "role": self.role.value,
            "sector_id": self.sector_id,
            "target_cells": [[int(r), int(c)] for r, c in self.target_cells],
            "surface_spread_component_id": int(self.surface_spread_component_id),
            "crew_access_component_ids": [int(v) for v in self.crew_access_component_ids],
            "spotting_reachable_risk": round(float(self.spotting_reachable_risk), 4),
            "required_capabilities": list(self.required_capabilities),
            "required_capacity_units": round(float(self.required_capacity_units), 3),
            "estimated_duration_minutes": (
                round(float(self.estimated_duration_minutes), 2)
                if self.estimated_duration_minutes is not None
                and math.isfinite(self.estimated_duration_minutes)
                else None
            ),
            "uncertainty_note": self.uncertainty_note,
            "feasible": bool(self.feasible),
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class OperationalTaskPlan:
    """Complete dynamic fire-front, sector, and operational task breakdown for one checkpoint."""

    incident_id: str
    step: int
    elapsed_minutes: float
    sectors: tuple[FireSectorSummary, ...]
    tasks: tuple[OperationalTaskDescriptor, ...]
    rejected_targets: tuple[tuple[tuple[int, int], str], ...] = ()
    water_separated_front_count: int = 0
    spotting_front_count: int = 0
    chokepoint_cells: tuple[tuple[int, int], ...] = ()
    wall_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 2),
            "sector_count": len(self.sectors),
            "sectors": [s.to_dict() for s in self.sectors],
            "task_count": len(self.tasks),
            "feasible_task_count": sum(1 for t in self.tasks if t.feasible),
            "tasks": [t.to_dict() for t in self.tasks],
            "rejected_targets": [
                {"fire_cell": [int(fc[0]), int(fc[1])], "reason": rsn}
                for fc, rsn in self.rejected_targets
            ],
            "water_separated_front_count": int(self.water_separated_front_count),
            "spotting_front_count": int(self.spotting_front_count),
            "chokepoint_cells": [[int(c[0]), int(c[1])] for c in self.chokepoint_cells],
            "wall_time_ms": round(float(self.wall_time_ms), 2),
        }


@dataclass(frozen=True)
class ResourceAssignmentDecision:
    """One authoritative feasible resource-to-task operational assignment."""

    resource_id: str
    task_id: str
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    route: PlannedRoute
    resource_category: str
    travel_eta_minutes: float
    arrival_elapsed_minutes: float
    effective_suppression_rate: float
    expected_suppression_completion_minutes: float | None
    expected_water_litres_used: float | None
    marginal_benefit_score: float
    expected_spread_prevented_cells: float
    cooperative_role: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "task_id": self.task_id,
            "fire_cell": [int(self.fire_cell[0]), int(self.fire_cell[1])],
            "engagement_cell": [int(self.engagement_cell[0]), int(self.engagement_cell[1])],
            "route_distance_m": round(float(self.route.total_distance_m), 1),
            "waypoints": [[int(r), int(c)] for r, c in self.route.waypoints],
            "resource_category": self.resource_category,
            "travel_eta_minutes": round(float(self.travel_eta_minutes), 2),
            "arrival_elapsed_minutes": round(float(self.arrival_elapsed_minutes), 2),
            "effective_suppression_rate": round(float(self.effective_suppression_rate), 3),
            "expected_suppression_completion_minutes": (
                round(float(self.expected_suppression_completion_minutes), 2)
                if self.expected_suppression_completion_minutes is not None
                and math.isfinite(self.expected_suppression_completion_minutes)
                else None
            ),
            "expected_water_litres_used": (
                round(float(self.expected_water_litres_used), 1)
                if self.expected_water_litres_used is not None
                else None
            ),
            "marginal_benefit_score": round(float(self.marginal_benefit_score), 4),
            "expected_spread_prevented_cells": round(float(self.expected_spread_prevented_cells), 3),
            "cooperative_role": self.cooperative_role,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class UnassignedResourceExplanation:
    """Explicit operational or safety explanation for an uncommitted configured resource."""

    resource_id: str
    lifecycle_state: str
    location_kind: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "lifecycle_state": self.lifecycle_state,
            "location_kind": self.location_kind,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MultiAgentAssignmentPlan:
    """Authoritative per-step multi-agent allocation backed by a validated DispatchPlan."""

    step: int
    elapsed_minutes: float
    assignments: tuple[ResourceAssignmentDecision, ...]
    unassigned_resources: tuple[UnassignedResourceExplanation, ...]
    rejected_task_pairs: tuple[tuple[str, str, str], ...]
    cooperative_groups: Mapping[tuple[int, int], tuple[str, ...]]
    total_marginal_benefit_cells: float
    duplicate_assignment_prevented_count: int
    dispatch_plan: DispatchPlan
    wall_time_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.cooperative_groups, MappingProxyType):
            object.__setattr__(
                self,
                "cooperative_groups",
                MappingProxyType({tuple(k): tuple(v) for k, v in self.cooperative_groups.items()}),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 2),
            "assigned_count": len(self.assignments),
            "assignments": [a.to_dict() for a in self.assignments],
            "unassigned_resources": [u.to_dict() for u in self.unassigned_resources],
            "rejected_task_pairs": [
                {"resource_id": rid, "task_id": tid, "reason": rsn}
                for rid, tid, rsn in self.rejected_task_pairs[:40]
            ],
            "cooperative_groups": {
                f"{int(fc[0])},{int(fc[1])}": list(rids)
                for fc, rids in sorted(self.cooperative_groups.items())
            },
            "total_marginal_benefit_cells": round(float(self.total_marginal_benefit_cells), 3),
            "duplicate_assignment_prevented_count": int(self.duplicate_assignment_prevented_count),
            "wall_time_ms": round(float(self.wall_time_ms), 2),
        }


@dataclass(frozen=True)
class ReplanTriggerEvent:
    """Audit record explaining why adaptive replanning ran or held steady at this step."""

    step: int
    trigger_codes: tuple[str, ...]
    should_replan: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "trigger_codes": list(self.trigger_codes),
            "should_replan": bool(self.should_replan),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class UnifiedExtinctionDecision:
    """End-to-end decision output integrating demand, logistics, tasks, allocation & terminal state."""

    step: int
    elapsed_minutes: float
    replan_trigger: ReplanTriggerEvent
    terminal_status: IncidentTerminalStatus
    terminal_reason_detail: str
    extinction_feasible: bool
    task_plan: OperationalTaskPlan
    assignment_plan: MultiAgentAssignmentPlan
    logistics_plan: Any | None
    demand_summary: Mapping[str, Any]
    total_step_wall_time_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.demand_summary, MappingProxyType):
            object.__setattr__(
                self, "demand_summary", MappingProxyType(dict(self.demand_summary))
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 2),
            "replan_trigger": self.replan_trigger.to_dict(),
            "terminal_status": self.terminal_status.value,
            "terminal_reason_detail": self.terminal_reason_detail,
            "extinction_feasible": bool(self.extinction_feasible),
            "task_plan": self.task_plan.to_dict(),
            "assignment_plan": self.assignment_plan.to_dict(),
            "logistics_plan": (
                self.logistics_plan.to_dict()
                if self.logistics_plan is not None and hasattr(self.logistics_plan, "to_dict")
                else None
            ),
            "demand_summary": dict(self.demand_summary),
            "total_step_wall_time_ms": round(float(self.total_step_wall_time_ms), 2),
        }

"""Structured agent event-log contracts and deterministic lifecycle reconstruction."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from fireline.contracts.units import UnitStatus


class AgentEventType(str, Enum):
    """Canonical lifecycle and conflict-resolution events for firefighting agents."""

    ASSIGNMENT_CREATED = "ASSIGNMENT_CREATED"
    ASSIGNMENT_REJECTED = "ASSIGNMENT_REJECTED"
    ROUTE_CALCULATED = "ROUTE_CALCULATED"
    MOVEMENT_STARTED = "MOVEMENT_STARTED"
    POSITION_UPDATED = "POSITION_UPDATED"
    AGENT_ARRIVED = "AGENT_ARRIVED"
    SUPPRESSION_STARTED = "SUPPRESSION_STARTED"
    SUPPRESSION_APPLIED = "SUPPRESSION_APPLIED"
    CAPACITY_CONSUMED = "CAPACITY_CONSUMED"
    TARGET_SUPPRESSED = "TARGET_SUPPRESSED"
    COOLDOWN_STARTED = "COOLDOWN_STARTED"
    COOLDOWN_COMPLETED = "COOLDOWN_COMPLETED"
    ASSIGNMENT_CANCELLED = "ASSIGNMENT_CANCELLED"
    AGENT_UNAVAILABLE = "AGENT_UNAVAILABLE"
    OCCUPANCY_CONFLICT_RESOLVED = "OCCUPANCY_CONFLICT_RESOLVED"


@dataclass(frozen=True)
class AgentEvent:
    """Immutable audit record emitted during multi-agent movement and suppression."""

    event_type: AgentEventType
    step: int
    elapsed_minutes: float
    unit_id: str | None = None
    prev_status: UnitStatus | None = None
    new_status: UnitStatus | None = None
    position: tuple[int, int] | None = None
    target_cell: tuple[int, int] | None = None
    engagement_cell: tuple[int, int] | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, AgentEventType):
            object.__setattr__(self, "event_type", AgentEventType(self.event_type))
        if self.prev_status is not None and not isinstance(self.prev_status, UnitStatus):
            object.__setattr__(self, "prev_status", UnitStatus(self.prev_status))
        if self.new_status is not None and not isinstance(self.new_status, UnitStatus):
            object.__setattr__(self, "new_status", UnitStatus(self.new_status))
        object.__setattr__(self, "elapsed_minutes", float(self.elapsed_minutes))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 4),
            "unit_id": self.unit_id,
            "prev_status": self.prev_status.value if self.prev_status is not None else None,
            "new_status": self.new_status.value if self.new_status is not None else None,
            "position": list(self.position) if self.position is not None else None,
            "target_cell": list(self.target_cell) if self.target_cell is not None else None,
            "engagement_cell": (
                list(self.engagement_cell) if self.engagement_cell is not None else None
            ),
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


def reconstruct_unit_lifecycle(
    events: Sequence[AgentEvent],
    unit_id: str,
) -> dict[str, Any]:
    """Reconstruct a unit's full operational lifecycle strictly from its AgentEvents."""
    unit_events = [ev for ev in events if ev.unit_id == unit_id]
    status_transitions: list[dict[str, Any]] = []
    visited_cells: list[tuple[int, int]] = []
    targets_assigned: list[tuple[int, int]] = []
    targets_suppressed: list[tuple[int, int]] = []
    assignments_cancelled = 0
    cooldown_started = 0
    cooldown_completed = 0
    total_distance_m = 0.0
    total_capacity_consumed = 0.0
    total_effort_applied = 0.0

    for ev in unit_events:
        if ev.prev_status is not None and ev.new_status is not None and ev.prev_status != ev.new_status:
            status_transitions.append(
                {
                    "step": ev.step,
                    "elapsed_minutes": round(ev.elapsed_minutes, 4),
                    "from": ev.prev_status.value,
                    "to": ev.new_status.value,
                    "event_type": ev.event_type.value,
                    "reason": ev.reason,
                }
            )
        if ev.position is not None and (not visited_cells or visited_cells[-1] != ev.position):
            visited_cells.append(ev.position)
        if ev.event_type == AgentEventType.ASSIGNMENT_CREATED and ev.target_cell is not None:
            targets_assigned.append(ev.target_cell)
        elif ev.event_type == AgentEventType.TARGET_SUPPRESSED and ev.target_cell is not None:
            targets_suppressed.append(ev.target_cell)
        elif ev.event_type == AgentEventType.ASSIGNMENT_CANCELLED:
            assignments_cancelled += 1
        elif ev.event_type == AgentEventType.COOLDOWN_STARTED:
            cooldown_started += 1
        elif ev.event_type == AgentEventType.COOLDOWN_COMPLETED:
            cooldown_completed += 1
        elif ev.event_type == AgentEventType.POSITION_UPDATED:
            total_distance_m += float(ev.metadata.get("distance_moved_m", 0.0))
        elif ev.event_type == AgentEventType.CAPACITY_CONSUMED:
            total_capacity_consumed += float(ev.metadata.get("capacity_consumed_units", 0.0))
        elif ev.event_type == AgentEventType.SUPPRESSION_APPLIED:
            total_effort_applied += float(ev.metadata.get("effective_effort_units", 0.0))

    return {
        "unit_id": unit_id,
        "event_count": len(unit_events),
        "status_transitions": status_transitions,
        "visited_cells": visited_cells,
        "targets_assigned": targets_assigned,
        "targets_suppressed": targets_suppressed,
        "assignments_cancelled": assignments_cancelled,
        "cooldown_started_count": cooldown_started,
        "cooldown_completed_count": cooldown_completed,
        "total_distance_m": round(total_distance_m, 4),
        "total_capacity_consumed_units": round(total_capacity_consumed, 6),
        "total_effective_effort_units": round(total_effort_applied, 6),
    }

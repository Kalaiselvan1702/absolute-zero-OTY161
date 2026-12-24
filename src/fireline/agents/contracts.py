"""Immutable agent data contracts and formal lifecycle state machine."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fireline.contracts.grid import GridSpec
from fireline.contracts.units import (
    OperationalResourcePackage,
    ResourceCatalogue,
    ResourceLifecycleState,
    UnitSpec,
    UnitStatus,
    unit_status_to_lifecycle_state,
)

_TOL = 1e-9

LEGAL_AGENT_TRANSITIONS: dict[UnitStatus, frozenset[UnitStatus]] = {
    UnitStatus.AVAILABLE: frozenset(
        {UnitStatus.AVAILABLE, UnitStatus.DISPATCHED, UnitStatus.UNAVAILABLE}
    ),
    UnitStatus.DISPATCHED: frozenset(
        {UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.AVAILABLE, UnitStatus.UNAVAILABLE}
    ),
    UnitStatus.MOVING: frozenset(
        {UnitStatus.MOVING, UnitStatus.SUPPRESSING, UnitStatus.AVAILABLE, UnitStatus.UNAVAILABLE}
    ),
    UnitStatus.SUPPRESSING: frozenset(
        {UnitStatus.SUPPRESSING, UnitStatus.COOLDOWN, UnitStatus.AVAILABLE, UnitStatus.UNAVAILABLE}
    ),
    UnitStatus.COOLDOWN: frozenset(
        {UnitStatus.COOLDOWN, UnitStatus.AVAILABLE, UnitStatus.UNAVAILABLE}
    ),
    UnitStatus.UNAVAILABLE: frozenset({UnitStatus.UNAVAILABLE}),
}


class InvalidAgentTransitionError(ValueError):
    """Raised when an agent attempts an illegal UnitStatus lifecycle transition."""


def is_legal_agent_transition(
    prev_status: UnitStatus | str,
    next_status: UnitStatus | str,
) -> bool:
    """Return True iff transitioning prev_status -> next_status is permitted."""
    p = prev_status if isinstance(prev_status, UnitStatus) else UnitStatus(str(prev_status))
    n = next_status if isinstance(next_status, UnitStatus) else UnitStatus(str(next_status))
    return n in LEGAL_AGENT_TRANSITIONS[p]


def validate_agent_transition(
    unit_id: str,
    prev_status: UnitStatus,
    next_status: UnitStatus,
) -> None:
    """Raise InvalidAgentTransitionError if transition is illegal."""
    if not is_legal_agent_transition(prev_status, next_status):
        raise InvalidAgentTransitionError(
            f"Unit {unit_id!r}: illegal agent state transition "
            f"{prev_status.value} -> {next_status.value}."
        )


@dataclass(frozen=True)
class MovementConstraints:
    """Explicit physical movement rules decoupled from fire burnability."""

    allow_water_traversal: bool = False
    max_traversable_slope_deg: float = 45.0
    allow_active_fire_traversal: bool = False

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.max_traversable_slope_deg)
            or not (0.0 < float(self.max_traversable_slope_deg) <= 90.0)
        ):
            raise ValueError(
                "max_traversable_slope_deg must be finite and in (0, 90.0], "
                f"got {self.max_traversable_slope_deg}"
            )


@dataclass(frozen=True)
class SuppressionTarget:
    """Distinguishes burning fire cell from the unit's engagement location."""

    target_id: str
    fire_row: int
    fire_col: int
    engagement_row: int
    engagement_col: int
    engagement_distance_m: float
    assigned_step: int
    assigned_at_minutes: float

    @property
    def fire_cell(self) -> tuple[int, int]:
        return (int(self.fire_row), int(self.fire_col))

    @property
    def engagement_cell(self) -> tuple[int, int]:
        return (int(self.engagement_row), int(self.engagement_col))

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "fire_cell": [int(self.fire_row), int(self.fire_col)],
            "engagement_cell": [int(self.engagement_row), int(self.engagement_col)],
            "engagement_distance_m": round(float(self.engagement_distance_m), 4),
            "assigned_step": int(self.assigned_step),
            "assigned_at_minutes": round(float(self.assigned_at_minutes), 4),
        }


@dataclass(frozen=True)
class PlannedRoute:
    """Immutable reconstructed grid route with per-leg geometric & weighted costs."""

    waypoints: tuple[tuple[int, int], ...]
    leg_distances_m: tuple[float, ...]
    leg_cost_multipliers: tuple[float, ...]
    leg_travel_times_min: tuple[float, ...]
    total_distance_m: float
    total_weighted_cost_m: float
    estimated_travel_minutes: float

    def __post_init__(self) -> None:
        if len(self.waypoints) < 1:
            raise ValueError("PlannedRoute.waypoints must contain at least one waypoint.")
        expected_legs = len(self.waypoints) - 1
        if (
            len(self.leg_distances_m) != expected_legs
            or len(self.leg_cost_multipliers) != expected_legs
            or len(self.leg_travel_times_min) != expected_legs
        ):
            raise ValueError(
                "PlannedRoute leg tuple lengths must equal len(waypoints) - 1."
            )
        object.__setattr__(self, "waypoints", tuple((int(r), int(c)) for r, c in self.waypoints))
        object.__setattr__(self, "leg_distances_m", tuple(float(v) for v in self.leg_distances_m))
        object.__setattr__(
            self, "leg_cost_multipliers", tuple(float(v) for v in self.leg_cost_multipliers)
        )
        object.__setattr__(
            self, "leg_travel_times_min", tuple(float(v) for v in self.leg_travel_times_min)
        )

    @property
    def start_cell(self) -> tuple[int, int]:
        return self.waypoints[0]

    @property
    def goal_cell(self) -> tuple[int, int]:
        return self.waypoints[-1]

    @property
    def num_legs(self) -> int:
        return len(self.leg_distances_m)


@dataclass(frozen=True)
class ResourceConsumptionRecord:
    """Single traceable suppression resource-expenditure entry."""

    step: int
    start_minutes: float
    end_minutes: float
    duration_minutes: float
    target_row: int
    target_col: int
    engagement_row: int
    engagement_col: int
    capacity_consumed_units: float
    effective_effort_units: float
    remaining_capacity_after_units: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "start_minutes": round(float(self.start_minutes), 4),
            "end_minutes": round(float(self.end_minutes), 4),
            "duration_minutes": round(float(self.duration_minutes), 4),
            "target_cell": [int(self.target_row), int(self.target_col)],
            "engagement_cell": [int(self.engagement_row), int(self.engagement_col)],
            "capacity_consumed_units": round(float(self.capacity_consumed_units), 6),
            "effective_effort_units": round(float(self.effective_effort_units), 6),
            "remaining_capacity_after_units": round(
                float(self.remaining_capacity_after_units), 6
            ),
        }


@dataclass(frozen=True)
class AgentRuntimeState:
    """Immutable validated operational state of one firefighting agent."""

    unit_id: str
    spec: UnitSpec
    row: int
    col: int
    travel_speed_m_s: float
    movement_constraints: MovementConstraints
    total_capacity_units: float
    remaining_capacity_units: float
    suppression_rate_units_per_min: float
    suppression_effectiveness: float
    cooldown_duration_minutes: float
    remaining_cooldown_minutes: float
    status: UnitStatus
    assigned_target: SuppressionTarget | None = None
    planned_route: PlannedRoute | None = None
    route_leg_index: int = 0
    leg_progress_m: float = 0.0
    accumulated_travel_distance_m: float = 0.0
    accumulated_suppression_effort_units: float = 0.0
    mission_effort_applied_units: float = 0.0
    targets_suppressed_count: int = 0
    resource_consumption_history: tuple[ResourceConsumptionRecord, ...] = ()
    lifecycle_state: ResourceLifecycleState | None = None
    water_tank_capacity_litres: float | None = None
    remaining_water_litres: float | None = None

    def __post_init__(self) -> None:
        if not self.unit_id or not self.unit_id.strip():
            raise ValueError("AgentRuntimeState.unit_id must be non-empty.")
        if not math.isfinite(self.travel_speed_m_s) or self.travel_speed_m_s <= 0.0:
            raise ValueError(
                f"Unit {self.unit_id!r}: travel_speed_m_s must be finite and > 0."
            )
        if not math.isfinite(self.total_capacity_units) or self.total_capacity_units < 0.0:
            raise ValueError(
                f"Unit {self.unit_id!r}: total_capacity_units must be finite and >= 0."
            )
        if not math.isfinite(self.remaining_capacity_units) or self.remaining_capacity_units < -_TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: remaining_capacity_units must be finite and >= 0."
            )
        if self.remaining_capacity_units > self.total_capacity_units + _TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: remaining_capacity_units ({self.remaining_capacity_units}) "
                f"exceeds total_capacity_units ({self.total_capacity_units})."
            )
        if (
            not math.isfinite(self.suppression_rate_units_per_min)
            or self.suppression_rate_units_per_min <= 0.0
        ):
            raise ValueError(
                f"Unit {self.unit_id!r}: suppression_rate_units_per_min must be > 0."
            )
        if (
            not math.isfinite(self.suppression_effectiveness)
            or not (0.0 < self.suppression_effectiveness <= 2.0)
        ):
            raise ValueError(
                f"Unit {self.unit_id!r}: suppression_effectiveness must be in (0, 2.0]."
            )
        if not math.isfinite(self.cooldown_duration_minutes) or self.cooldown_duration_minutes < 0.0:
            raise ValueError(
                f"Unit {self.unit_id!r}: cooldown_duration_minutes must be >= 0."
            )
        if (
            not math.isfinite(self.remaining_cooldown_minutes)
            or self.remaining_cooldown_minutes < -_TOL
        ):
            raise ValueError(
                f"Unit {self.unit_id!r}: remaining_cooldown_minutes must be >= 0."
            )
        if self.remaining_cooldown_minutes > self.cooldown_duration_minutes + _TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: remaining_cooldown_minutes ({self.remaining_cooldown_minutes}) "
                f"exceeds cooldown_duration_minutes ({self.cooldown_duration_minutes})."
            )
        if self.leg_progress_m < -_TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: leg_progress_m cannot be negative ({self.leg_progress_m})."
            )
        if self.route_leg_index < 0:
            raise ValueError(
                f"Unit {self.unit_id!r}: route_leg_index cannot be negative ({self.route_leg_index})."
            )
        if self.accumulated_travel_distance_m < -_TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: accumulated_travel_distance_m cannot be negative."
            )
        if self.mission_effort_applied_units < -_TOL:
            raise ValueError(
                f"Unit {self.unit_id!r}: mission_effort_applied_units cannot be negative."
            )

        object.__setattr__(
            self, "remaining_capacity_units", max(0.0, min(self.total_capacity_units, float(self.remaining_capacity_units)))
        )
        object.__setattr__(
            self,
            "remaining_cooldown_minutes",
            max(0.0, min(self.cooldown_duration_minutes, float(self.remaining_cooldown_minutes))),
        )
        object.__setattr__(self, "leg_progress_m", max(0.0, float(self.leg_progress_m)))
        object.__setattr__(
            self, "resource_consumption_history", tuple(self.resource_consumption_history)
        )
        if not isinstance(self.status, UnitStatus):
            object.__setattr__(self, "status", UnitStatus(self.status))
        if self.lifecycle_state is None:
            prof = getattr(self.spec, "resource_profile", None)
            if prof is not None and self.status == self.spec.initial_status:
                object.__setattr__(self, "lifecycle_state", prof.lifecycle_state)
            else:
                object.__setattr__(
                    self, "lifecycle_state", unit_status_to_lifecycle_state(self.status)
                )
        elif not isinstance(self.lifecycle_state, ResourceLifecycleState):
            object.__setattr__(
                self, "lifecycle_state", ResourceLifecycleState(str(self.lifecycle_state))
            )

        if self.water_tank_capacity_litres is not None:
            cap_w = float(self.water_tank_capacity_litres)
            if not math.isfinite(cap_w) or cap_w <= 0.0:
                raise ValueError(
                    f"Unit {self.unit_id!r}: water_tank_capacity_litres must be > 0 or None."
                )
            object.__setattr__(self, "water_tank_capacity_litres", cap_w)
            if self.remaining_water_litres is not None:
                rem_w = float(self.remaining_water_litres)
                if not math.isfinite(rem_w) or rem_w < -_TOL or rem_w > cap_w + _TOL:
                    raise ValueError(
                        f"Unit {self.unit_id!r}: remaining_water_litres ({rem_w}) must be in [0, {cap_w}]."
                    )
                object.__setattr__(
                    self, "remaining_water_litres", max(0.0, min(cap_w, rem_w))
                )
        elif self.remaining_water_litres is not None:
            raise ValueError(
                f"Unit {self.unit_id!r}: remaining_water_litres requires water_tank_capacity_litres."
            )

    @property
    def position(self) -> tuple[int, int]:
        return (int(self.row), int(self.col))

    @property
    def capacity_consumed_units(self) -> float:
        return max(0.0, self.total_capacity_units - self.remaining_capacity_units)

    def to_snapshot_dict(self) -> dict[str, Any]:
        prof = getattr(self.spec, "resource_profile", None)
        lc_state = (
            self.lifecycle_state.value
            if self.lifecycle_state is not None
            else unit_status_to_lifecycle_state(self.status).value
        )
        return {
            "unit_id": self.unit_id,
            "row": int(self.row),
            "col": int(self.col),
            "status": self.status.value,
            "lifecycle_state": lc_state,
            "resource_category": self.spec.resource_category.value,
            "is_abstract_legacy": bool(self.spec.is_abstract_legacy),
            "personnel_headcount": (
                prof.total_personnel_headcount if prof is not None else None
            ),
            "apparatus_id": (
                prof.apparatus.apparatus_id
                if (prof is not None and prof.apparatus is not None)
                else None
            ),
            "apparatus_type": (
                prof.apparatus.apparatus_type
                if (prof is not None and prof.apparatus is not None)
                else None
            ),
            "water_tank_capacity_litres": (
                round(float(self.water_tank_capacity_litres), 1)
                if self.water_tank_capacity_litres is not None
                else None
            ),
            "remaining_water_litres": (
                round(float(self.remaining_water_litres), 1)
                if self.remaining_water_litres is not None
                else None
            ),
            "remaining_capacity_units": round(self.remaining_capacity_units, 4),
            "total_capacity_units": round(self.total_capacity_units, 4),
            "remaining_cooldown_minutes": round(self.remaining_cooldown_minutes, 4),
            "assigned_target": (
                self.assigned_target.to_dict() if self.assigned_target is not None else None
            ),
            "route_leg_index": int(self.route_leg_index),
            "leg_progress_m": round(self.leg_progress_m, 4),
            "accumulated_travel_distance_m": round(self.accumulated_travel_distance_m, 4),
            "accumulated_suppression_effort_units": round(
                self.accumulated_suppression_effort_units, 4
            ),
            "targets_suppressed_count": int(self.targets_suppressed_count),
            "operating_profile_provenance": self.spec.operating_profile_provenance,
        }


def initialize_agent_states(
    units: Sequence[UnitSpec | OperationalResourcePackage],
    grid: GridSpec,
    *,
    allow_same_cell_occupancy: bool = False,
) -> dict[str, AgentRuntimeState]:
    """Validate UnitSpecs or OperationalResourcePackages and construct initial AgentRuntimeStates."""
    seen_ids: set[str] = set()
    seen_cells: dict[tuple[int, int], str] = {}
    states: dict[str, AgentRuntimeState] = {}

    normalized_specs: list[UnitSpec] = []
    for raw in units:
        spec = raw.to_unit_spec() if isinstance(raw, OperationalResourcePackage) else raw
        if spec.unit_id in seen_ids:
            raise ValueError(f"Duplicate firefighting unit_id: {spec.unit_id!r}")
        seen_ids.add(spec.unit_id)
        normalized_specs.append(spec)

    # Validate crew/apparatus/personnel uniqueness (prevents double-counting across packages)
    _ = ResourceCatalogue.from_mixed(normalized_specs, catalogue_id="runtime_agents")

    for spec in sorted(normalized_specs, key=lambda u: u.unit_id):
        if not grid.in_bounds(spec.row, spec.col):
            raise ValueError(
                f"Unit {spec.unit_id!r} position ({spec.row}, {spec.col}) is outside "
                f"grid bounds {grid.shape}."
            )
        pos = (int(spec.row), int(spec.col))
        if not allow_same_cell_occupancy and pos in seen_cells:
            raise ValueError(
                f"Units {seen_cells[pos]!r} and {spec.unit_id!r} occupy the same initial cell {pos}."
            )
        seen_cells[pos] = spec.unit_id

        prof = spec.resource_profile
        water_cap = prof.water_tank_capacity_litres if prof is not None else None
        water_rem = prof.remaining_water_litres if prof is not None else None
        lc_state = (
            prof.lifecycle_state
            if prof is not None
            else unit_status_to_lifecycle_state(spec.initial_status)
        )

        states[spec.unit_id] = AgentRuntimeState(
            unit_id=spec.unit_id,
            spec=spec,
            row=int(spec.row),
            col=int(spec.col),
            travel_speed_m_s=float(spec.travel_speed_m_s),
            movement_constraints=MovementConstraints(
                allow_water_traversal=bool(spec.allow_water_traversal),
                max_traversable_slope_deg=float(spec.max_traversable_slope_deg),
                allow_active_fire_traversal=bool(spec.allow_active_fire_traversal),
            ),
            total_capacity_units=float(spec.suppression_capacity_units),
            remaining_capacity_units=float(spec.suppression_capacity_units),
            suppression_rate_units_per_min=float(spec.suppression_rate_units_per_min),
            suppression_effectiveness=float(spec.suppression_effectiveness),
            cooldown_duration_minutes=float(spec.cooldown_minutes),
            remaining_cooldown_minutes=0.0,
            status=spec.initial_status,
            lifecycle_state=lc_state,
            water_tank_capacity_litres=water_cap,
            remaining_water_litres=water_rem,
        )
    return states

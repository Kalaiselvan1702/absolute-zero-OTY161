"""Firefighting unit specification contract."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.resources import (
    ApparatusSpec,
    CapabilityContract,
    CrewSpec,
    InvalidResourceLifecycleError,
    LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS,
    OperationalResourcePackage,
    PersonnelSpec,
    ResourceCatalogue,
    ResourceCategory,
    ResourceLifecycleState,
    is_legal_resource_lifecycle_transition,
    validate_resource_lifecycle_transition,
    wrap_legacy_unit_spec,
)

if TYPE_CHECKING:
    pass


class UnitStatus(str, Enum):
    """Canonical lifecycle states for a firefighting unit in the simulation tick loop."""

    AVAILABLE = "AVAILABLE"
    DISPATCHED = "DISPATCHED"
    MOVING = "MOVING"
    SUPPRESSING = "SUPPRESSING"
    COOLDOWN = "COOLDOWN"
    UNAVAILABLE = "UNAVAILABLE"


_UNIT_STATUS_TO_LIFECYCLE: dict[UnitStatus, ResourceLifecycleState] = {
    UnitStatus.AVAILABLE: ResourceLifecycleState.AVAILABLE,
    UnitStatus.DISPATCHED: ResourceLifecycleState.ASSIGNED,
    UnitStatus.MOVING: ResourceLifecycleState.TRAVELLING,
    UnitStatus.SUPPRESSING: ResourceLifecycleState.SUPPRESSING,
    UnitStatus.COOLDOWN: ResourceLifecycleState.COOLDOWN,
    UnitStatus.UNAVAILABLE: ResourceLifecycleState.UNAVAILABLE,
}

_LIFECYCLE_TO_UNIT_STATUS: dict[ResourceLifecycleState, UnitStatus] = {
    ResourceLifecycleState.AVAILABLE: UnitStatus.AVAILABLE,
    ResourceLifecycleState.MOBILISING: UnitStatus.DISPATCHED,
    ResourceLifecycleState.ASSIGNED: UnitStatus.DISPATCHED,
    ResourceLifecycleState.TRAVELLING: UnitStatus.MOVING,
    ResourceLifecycleState.SUPPRESSING: UnitStatus.SUPPRESSING,
    ResourceLifecycleState.RETURNING: UnitStatus.MOVING,
    ResourceLifecycleState.REFILLING: UnitStatus.COOLDOWN,
    ResourceLifecycleState.COOLDOWN: UnitStatus.COOLDOWN,
    ResourceLifecycleState.RECOVERING: UnitStatus.COOLDOWN,
    ResourceLifecycleState.UNAVAILABLE: UnitStatus.UNAVAILABLE,
}


def unit_status_to_lifecycle_state(status: UnitStatus | str) -> ResourceLifecycleState:
    st = status if isinstance(status, UnitStatus) else UnitStatus(str(status))
    return _UNIT_STATUS_TO_LIFECYCLE[st]


def lifecycle_state_to_unit_status(state: ResourceLifecycleState | str) -> UnitStatus:
    ls = state if isinstance(state, ResourceLifecycleState) else ResourceLifecycleState(str(state))
    return _LIFECYCLE_TO_UNIT_STATUS[ls]


@dataclass(frozen=True)
class UnitSpec:
    """Immutable specification of a firefighting unit loaded from input data.

    Backward-compatible with legacy abstract units while optionally carrying a
    typed ``OperationalResourcePackage`` in ``resource_profile``.
    """

    unit_id: str
    row: int
    col: int
    travel_speed_m_s: float
    suppression_capacity_units: float
    suppression_rate_units_per_min: float
    cooldown_minutes: float
    initial_status: UnitStatus = UnitStatus.AVAILABLE
    provenance: LayerProvenance | None = None
    # Phase 6 backward-compatible operational profile extensions (synthetic defaults if omitted).
    suppression_effectiveness: float = 1.0
    allow_water_traversal: bool = False
    max_traversable_slope_deg: float = 45.0
    allow_active_fire_traversal: bool = False
    operating_profile_provenance: str = "SYNTHETIC_DEFAULT_DEMO_PROFILE"
    resource_profile: OperationalResourcePackage | None = None

    def __post_init__(self) -> None:
        if not self.unit_id or not self.unit_id.strip():
            raise ValueError("UnitSpec.unit_id must be a non-empty string")
        if not math.isfinite(self.travel_speed_m_s) or self.travel_speed_m_s <= 0:
            raise ValueError(
                f"Unit {self.unit_id}: travel_speed_m_s must be finite and > 0, got {self.travel_speed_m_s}"
            )
        if (
            not math.isfinite(self.suppression_capacity_units)
            or self.suppression_capacity_units <= 0
        ):
            raise ValueError(
                f"Unit {self.unit_id}: suppression_capacity_units must be finite and > 0, "
                f"got {self.suppression_capacity_units}"
            )
        if (
            not math.isfinite(self.suppression_rate_units_per_min)
            or self.suppression_rate_units_per_min <= 0
        ):
            raise ValueError(
                f"Unit {self.unit_id}: suppression_rate_units_per_min must be finite and > 0, "
                f"got {self.suppression_rate_units_per_min}"
            )
        if not math.isfinite(self.cooldown_minutes) or self.cooldown_minutes < 0:
            raise ValueError(
                f"Unit {self.unit_id}: cooldown_minutes must be finite and >= 0, "
                f"got {self.cooldown_minutes}"
            )
        if (
            not math.isfinite(self.suppression_effectiveness)
            or not (0.0 < self.suppression_effectiveness <= 2.0)
        ):
            raise ValueError(
                f"Unit {self.unit_id}: suppression_effectiveness must be finite and in (0, 2.0], "
                f"got {self.suppression_effectiveness}"
            )
        if (
            not math.isfinite(self.max_traversable_slope_deg)
            or not (0.0 < self.max_traversable_slope_deg <= 90.0)
        ):
            raise ValueError(
                f"Unit {self.unit_id}: max_traversable_slope_deg must be finite and in (0, 90.0], "
                f"got {self.max_traversable_slope_deg}"
            )
        if not isinstance(self.initial_status, UnitStatus):
            object.__setattr__(self, "initial_status", UnitStatus(self.initial_status))
        if self.resource_profile is not None and self.resource_profile.resource_id != self.unit_id:
            raise ValueError(
                f"UnitSpec {self.unit_id!r}: resource_profile.resource_id "
                f"({self.resource_profile.resource_id!r}) does not match unit_id."
            )

    def as_resource_package(self) -> OperationalResourcePackage:
        """Return the typed OperationalResourcePackage (explicit or wrapped legacy abstract)."""
        if self.resource_profile is not None:
            return self.resource_profile
        return wrap_legacy_unit_spec(self)

    @property
    def is_abstract_legacy(self) -> bool:
        return self.resource_profile is None or self.resource_profile.is_abstract_legacy

    @property
    def resource_category(self) -> ResourceCategory:
        return (
            self.resource_profile.category
            if self.resource_profile is not None
            else ResourceCategory.ABSTRACT_LEGACY_UNIT
        )


__all__ = [
    "ApparatusSpec",
    "CapabilityContract",
    "CrewSpec",
    "InvalidResourceLifecycleError",
    "LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS",
    "OperationalResourcePackage",
    "PersonnelSpec",
    "ResourceCatalogue",
    "ResourceCategory",
    "ResourceLifecycleState",
    "UnitSpec",
    "UnitStatus",
    "is_legal_resource_lifecycle_transition",
    "lifecycle_state_to_unit_status",
    "unit_status_to_lifecycle_state",
    "validate_resource_lifecycle_transition",
    "wrap_legacy_unit_spec",
]

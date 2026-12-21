"""Firefighting unit specification contract."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from fireline.contracts.provenance import LayerProvenance


class UnitStatus(str, Enum):
    """Canonical lifecycle states for a firefighting unit."""

    AVAILABLE = "AVAILABLE"
    DISPATCHED = "DISPATCHED"
    MOVING = "MOVING"
    SUPPRESSING = "SUPPRESSING"
    COOLDOWN = "COOLDOWN"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class UnitSpec:
    """Immutable specification of a firefighting unit loaded from input data."""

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

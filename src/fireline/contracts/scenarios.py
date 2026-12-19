"""Scenario, ignition, and event specification contracts."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IgnitionPolicy(str, Enum):
    """Policy controlling how non-burnable ignition coordinates are handled."""

    STRICT_REJECT = "strict_reject"
    SNAP_NEAREST_BURNABLE = "snap_nearest_burnable"


@dataclass(frozen=True)
class IgnitionSpec:
    """Single ignition event specification on the simulation grid."""

    row: int
    col: int
    step: int = 0
    intensity: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.intensity) or self.intensity <= 0:
            raise ValueError(
                f"IgnitionSpec.intensity must be finite and > 0, got {self.intensity}"
            )


@dataclass(frozen=True)
class ScenarioEvent:
    """Scheduled or descriptive scenario event metadata."""

    step: int
    event_type: str
    note: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioSpec:
    """Immutable specification of a simulation scenario."""

    scenario_id: str
    description: str
    ignitions: tuple[IgnitionSpec, ...]
    weather_profile: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    events: tuple[ScenarioEvent, ...] = ()
    is_demonstration_variant: bool = False
    derived_from_scenario_id: str | None = None
    provenance_note: str = ""

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.scenario_id.strip():
            raise ValueError("ScenarioSpec.scenario_id must be a non-empty string")
        object.__setattr__(self, "ignitions", tuple(self.ignitions))
        object.__setattr__(self, "events", tuple(self.events))

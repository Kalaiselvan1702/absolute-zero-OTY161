"""Structured simulation event-log and snapshot contracts with explicit units."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class SimulationEventType(str, Enum):
    """Canonical structured event types emitted by the simulation kernel."""

    SIMULATION_STARTED = "SIMULATION_STARTED"
    IGNITION_ACCEPTED = "IGNITION_ACCEPTED"
    IGNITION_REJECTED = "IGNITION_REJECTED"
    CELL_IGNITED = "CELL_IGNITED"
    FIREBRAND_EVENT = "FIREBRAND_EVENT"
    SPOT_IGNITION = "SPOT_IGNITION"
    FUEL_CONSUMED = "FUEL_CONSUMED"
    CELL_BURNED_OUT = "CELL_BURNED_OUT"
    CELL_SUPPRESSED = "CELL_SUPPRESSED"
    SIMULATION_COMPLETED = "SIMULATION_COMPLETED"
    SIMULATION_TERMINATED = "SIMULATION_TERMINATED"


class CompletionReason(str, Enum):
    """Reason a simulation run stopped."""

    HORIZON_REACHED = "HORIZON_REACHED"
    EXTINGUISHED_NO_ACTIVE_FIRE = "EXTINGUISHED_NO_ACTIVE_FIRE"
    WEATHER_INPUT_EXHAUSTED = "WEATHER_INPUT_EXHAUSTED"


@dataclass(frozen=True)
class SimulationEvent:
    """Single reproducible log record emitted during simulation."""

    event_type: SimulationEventType
    step: int
    elapsed_minutes: int
    row: int | None = None
    col: int | None = None
    event_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "step": self.step,
            "elapsed_minutes": self.elapsed_minutes,
            "row": self.row,
            "col": self.col,
            "event_id": self.event_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SimulationSnapshot:
    """Compact state and aggregate snapshot recorded at discrete step boundaries.

    Per-cell arrays retain kg/m^2 units; aggregate fuel totals are reported
    explicitly in kilograms (kg) and metric tonnes (t).
    """

    simulation_id: str
    step: int
    elapsed_minutes: int
    cell_state: np.ndarray
    burning_count: int
    burned_count: int
    unburned_count: int
    non_burnable_count: int
    fuel_consumed_mass_kg: float
    fuel_consumed_mass_tonnes: float
    fuel_remaining_mass_kg: float
    fuel_remaining_mass_tonnes: float
    mean_burnable_fuel_remaining_kg_m2: float
    simulated_burned_area_ha: float
    active_ignition_count: int
    suppressed_count: int = 0
    simulated_suppressed_area_ha: float = 0.0
    unit_snapshots: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        arr = self.cell_state
        if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint8 and not arr.flags.writeable):
            arr = np.array(arr, dtype=np.uint8, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, "cell_state", arr)
        if not (
            type(self.unit_snapshots) is tuple
            and all(not isinstance(u, dict) for u in self.unit_snapshots)
        ):
            object.__setattr__(
                self,
                "unit_snapshots",
                tuple(u if not isinstance(u, dict) else dict(u) for u in self.unit_snapshots),
            )

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "simulation_id": self.simulation_id,
            "step": self.step,
            "elapsed_minutes": self.elapsed_minutes,
            "burning_count": self.burning_count,
            "burned_count": self.burned_count,
            "suppressed_count": self.suppressed_count,
            "unburned_count": self.unburned_count,
            "non_burnable_count": self.non_burnable_count,
            "fuel_consumed_mass_kg": round(self.fuel_consumed_mass_kg, 2),
            "fuel_consumed_mass_tonnes": round(self.fuel_consumed_mass_tonnes, 4),
            "fuel_remaining_mass_kg": round(self.fuel_remaining_mass_kg, 2),
            "fuel_remaining_mass_tonnes": round(self.fuel_remaining_mass_tonnes, 4),
            "mean_burnable_fuel_remaining_kg_m2": round(
                self.mean_burnable_fuel_remaining_kg_m2, 6
            ),
            "simulated_burned_area_ha": round(self.simulated_burned_area_ha, 4),
            "simulated_suppressed_area_ha": round(self.simulated_suppressed_area_ha, 4),
            "active_ignition_count": self.active_ignition_count,
        }
        if self.unit_snapshots:
            out["unit_count"] = len(self.unit_snapshots)
        return out

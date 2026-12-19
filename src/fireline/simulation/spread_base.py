"""Replaceable SpreadModel Protocol and environment/proposal contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.weather import WeatherStep
from fireline.simulation.state import SimulationState


@dataclass(frozen=True)
class SpreadEnvironment:
    """Read-only environmental context passed to a SpreadModel for one step."""

    dataset: FirelineDataset
    grid: GridSpec
    step: int
    elapsed_minutes: int
    weather_step: WeatherStep | None = None


@dataclass(frozen=True)
class SpreadProposal:
    """Immutable 2D boolean mask of proposed UNBURNED -> BURNING cell ignitions."""

    proposed_ignitions: np.ndarray
    model_name: str
    model_kind: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.array(self.proposed_ignitions, dtype=bool, copy=True)
        if arr.ndim != 2:
            raise ValueError(f"proposed_ignitions must be 2D, got shape {arr.shape}")
        arr.setflags(write=False)
        object.__setattr__(self, "proposed_ignitions", arr)
        object.__setattr__(self, "metadata", dict(self.metadata))


@runtime_checkable
class SpreadModel(Protocol):
    """Protocol allowing Phase 4 physics models to replace the Phase 3 baseline."""

    model_name: str
    model_kind: str

    def propose_spread(
        self,
        current_state: SimulationState,
        environment: SpreadEnvironment,
        rng: np.random.Generator,
    ) -> SpreadProposal: ...

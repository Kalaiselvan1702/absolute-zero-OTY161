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
    suppression_cutoff_minutes: np.ndarray | None = None
    fuel_consumption_rate_kg_m2_per_min: float | None = None

    def __post_init__(self) -> None:
        if self.suppression_cutoff_minutes is not None:
            arr = np.array(self.suppression_cutoff_minutes, dtype=np.float64, copy=True)
            if arr.ndim != 2:
                raise ValueError(
                    f"suppression_cutoff_minutes must be 2D, got shape {arr.shape}"
                )
            arr.setflags(write=False)
            object.__setattr__(self, "suppression_cutoff_minutes", arr)
        if self.fuel_consumption_rate_kg_m2_per_min is not None:
            rate = float(self.fuel_consumption_rate_kg_m2_per_min)
            if not np.isfinite(rate) or rate < 0.0:
                raise ValueError(
                    "fuel_consumption_rate_kg_m2_per_min must be finite and >= 0, "
                    f"got {self.fuel_consumption_rate_kg_m2_per_min}"
                )
            object.__setattr__(self, "fuel_consumption_rate_kg_m2_per_min", rate)


@dataclass(frozen=True)
class SpreadProposal:
    """Immutable 2D boolean mask of proposed UNBURNED -> BURNING cell ignitions.

    When ``ignition_times_minutes`` is provided (continuous sub-step arrival solvers
    such as ``PhysicsInformedSpreadModel`` with ``allow_substep_chaining=True``),
    every cell where ``proposed_ignitions`` is True must carry a finite elapsed
    ignition timestamp so the engine integrates fuel combustion over the exact
    sub-interval ``[t_ign, min(t_end, t_sup, t_burnout)]``.
    """

    proposed_ignitions: np.ndarray
    model_name: str
    model_kind: str
    metadata: dict[str, Any] = field(default_factory=dict)
    ignition_times_minutes: np.ndarray | None = None

    def __post_init__(self) -> None:
        arr = np.array(self.proposed_ignitions, dtype=bool, copy=True)
        if arr.ndim != 2:
            raise ValueError(f"proposed_ignitions must be 2D, got shape {arr.shape}")
        arr.setflags(write=False)
        object.__setattr__(self, "proposed_ignitions", arr)
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.ignition_times_minutes is not None:
            ign_arr = np.array(self.ignition_times_minutes, dtype=np.float64, copy=True)
            if ign_arr.shape != arr.shape:
                raise ValueError(
                    f"ignition_times_minutes shape {ign_arr.shape} must match "
                    f"proposed_ignitions shape {arr.shape}"
                )
            if arr.any() and not np.all(np.isfinite(ign_arr[arr])):
                raise ValueError(
                    "ignition_times_minutes must be finite for every cell where "
                    "proposed_ignitions is True."
                )
            ign_arr.setflags(write=False)
            object.__setattr__(self, "ignition_times_minutes", ign_arr)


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


@runtime_checkable
class CloneableSpreadModel(SpreadModel, Protocol):
    """SpreadModel supporting isolated deep runtime cloning for checkpoints/rollouts."""

    def clone_runtime(
        self,
        *,
        retain_history: bool = True,
        freeze_dynamic: bool = False,
    ) -> SpreadModel: ...

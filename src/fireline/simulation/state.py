"""Formal per-cell fire-state model, transition validation, and simulation state."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.scenarios import IgnitionPolicy
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)


class CellState(IntEnum):
    """Canonical discrete fire states for each grid cell."""

    NON_BURNABLE = 0
    UNBURNED = 1
    BURNING = 2
    BURNED = 3
    SUPPRESSED = 4


LEGAL_TRANSITIONS: dict[CellState, frozenset[CellState]] = {
    CellState.NON_BURNABLE: frozenset({CellState.NON_BURNABLE}),
    CellState.UNBURNED: frozenset({CellState.UNBURNED, CellState.BURNING}),
    CellState.BURNING: frozenset({CellState.BURNING, CellState.BURNED, CellState.SUPPRESSED}),
    CellState.BURNED: frozenset({CellState.BURNED}),
    CellState.SUPPRESSED: frozenset({CellState.SUPPRESSED}),
}

# Precomputed 5x5 boolean lookup matrix for fast vectorized transition validation.
_MAX_STATE_CODE = int(CellState.SUPPRESSED)
HARD_MAX_OPERATIONAL_HORIZON_STEPS: int = 1440
_LEGAL_TRANSITION_MATRIX = np.zeros((_MAX_STATE_CODE + 1, _MAX_STATE_CODE + 1), dtype=bool)
for _src, _dsts in LEGAL_TRANSITIONS.items():
    for _dst in _dsts:
        _LEGAL_TRANSITION_MATRIX[int(_src), int(_dst)] = True


class FuelPolicy(str, Enum):
    """Explicit policy governing how simulation fuel availability is initialized."""

    REQUIRE_DATASET_FUEL = "require_dataset_fuel"
    ABSTRACT_DEMO_FUEL = "abstract_demo_fuel"


class InvalidStateTransitionError(ValueError):
    """Raised when one or more cells attempt an illegal fire-state transition."""

    def __init__(
        self,
        message: str,
        violations: tuple[tuple[int, int, int, int], ...] = (),
    ) -> None:
        super().__init__(message)
        self.violations = violations


def is_legal_transition(prev_state: CellState | int, next_state: CellState | int) -> bool:
    """Return True if transitioning prev_state -> next_state is permitted."""
    p = int(prev_state)
    n = int(next_state)
    if not (0 <= p <= _MAX_STATE_CODE and 0 <= n <= _MAX_STATE_CODE):
        return False
    return bool(_LEGAL_TRANSITION_MATRIX[p, n])


def validate_state_transition(prev_grid: np.ndarray, next_grid: np.ndarray) -> None:
    """Validate every cell transition between two state grids (vectorized)."""
    if prev_grid.shape != next_grid.shape:
        raise InvalidStateTransitionError(
            f"State grid shape mismatch: {prev_grid.shape} vs {next_grid.shape}"
        )
    if not (
        np.issubdtype(prev_grid.dtype, np.integer)
        and np.issubdtype(next_grid.dtype, np.integer)
    ):
        raise InvalidStateTransitionError(
            f"State grids must be integer dtype, got {prev_grid.dtype} and {next_grid.dtype}"
        )

    out_of_domain = (
        (prev_grid < 0)
        | (prev_grid > _MAX_STATE_CODE)
        | (next_grid < 0)
        | (next_grid > _MAX_STATE_CODE)
    )
    if out_of_domain.any():
        bad_r, bad_c = np.nonzero(out_of_domain)
        samples = tuple(
            (int(r), int(c), int(prev_grid[r, c]), int(next_grid[r, c]))
            for r, c in zip(bad_r[:10], bad_c[:10])
        )
        raise InvalidStateTransitionError(
            f"Found {int(out_of_domain.sum())} cell(s) with invalid CellState code(s).",
            violations=samples,
        )

    illegal = ~_LEGAL_TRANSITION_MATRIX[prev_grid, next_grid]
    if illegal.any():
        bad_r, bad_c = np.nonzero(illegal)
        samples = tuple(
            (int(r), int(c), int(prev_grid[r, c]), int(next_grid[r, c]))
            for r, c in zip(bad_r[:10], bad_c[:10])
        )
        first = samples[0]
        raise InvalidStateTransitionError(
            f"Illegal fire-state transition(s) detected ({int(illegal.sum())} cell(s)); "
            f"first at ({first[0]}, {first[1]}): {first[2]} -> {first[3]}.",
            violations=samples,
        )


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable configuration governing a baseline simulation run."""

    horizon_steps: int = 72
    step_minutes: int = 10
    seed: int = 20261219
    fuel_policy: FuelPolicy = FuelPolicy.REQUIRE_DATASET_FUEL
    abstract_demo_fuel_kg_m2: float = 1.0
    fuel_consumption_rate_kg_m2_per_min: float = 0.05
    ignition_policy: IgnitionPolicy = IgnitionPolicy.STRICT_REJECT
    allow_demonstration_scenarios: bool = False
    snapshot_interval: int = 1
    early_stop: bool = True
    simulation_id: str | None = None
    enable_agents: bool = False
    max_operational_horizon_steps: int = 288
    weather_continuation_policy: Any | None = None
    require_humidity_input: bool = False
    require_temperature_input: bool = False
    strict_weather_continuity: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.horizon_steps, bool) or self.horizon_steps <= 0:
            raise ValueError(f"horizon_steps must be > 0, got {self.horizon_steps}")
        if (
            isinstance(self.max_operational_horizon_steps, bool)
            or not isinstance(self.max_operational_horizon_steps, int)
            or self.max_operational_horizon_steps <= 0
            or self.max_operational_horizon_steps > HARD_MAX_OPERATIONAL_HORIZON_STEPS
        ):
            raise ValueError(
                "max_operational_horizon_steps must be an int in "
                f"[1, {HARD_MAX_OPERATIONAL_HORIZON_STEPS}], got {self.max_operational_horizon_steps!r}"
            )
        if int(self.horizon_steps) > int(self.max_operational_horizon_steps):
            raise ValueError(
                f"horizon_steps ({self.horizon_steps}) exceeds bounded "
                f"max_operational_horizon_steps ({self.max_operational_horizon_steps})."
            )
        if self.weather_continuation_policy is not None:
            from fireline.contracts.weather_continuity import WeatherContinuationPolicy

            if not isinstance(self.weather_continuation_policy, WeatherContinuationPolicy):
                object.__setattr__(
                    self,
                    "weather_continuation_policy",
                    WeatherContinuationPolicy(self.weather_continuation_policy),
                )
        for flag_name, flag_val in (
            ("require_humidity_input", self.require_humidity_input),
            ("require_temperature_input", self.require_temperature_input),
            ("strict_weather_continuity", self.strict_weather_continuity),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"{flag_name} must be bool, got {type(flag_val).__name__}")
        if self.step_minutes <= 0:
            raise ValueError(f"step_minutes must be > 0, got {self.step_minutes}")
        if (
            not math.isfinite(self.abstract_demo_fuel_kg_m2)
            or self.abstract_demo_fuel_kg_m2 <= 0.0
        ):
            raise ValueError(
                f"abstract_demo_fuel_kg_m2 must be finite and > 0, got {self.abstract_demo_fuel_kg_m2}"
            )
        if (
            not math.isfinite(self.fuel_consumption_rate_kg_m2_per_min)
            or self.fuel_consumption_rate_kg_m2_per_min <= 0.0
        ):
            raise ValueError(
                "fuel_consumption_rate_kg_m2_per_min must be finite and > 0, "
                f"got {self.fuel_consumption_rate_kg_m2_per_min}"
            )
        if self.snapshot_interval < 1:
            raise ValueError(f"snapshot_interval must be >= 1, got {self.snapshot_interval}")
        if not isinstance(self.fuel_policy, FuelPolicy):
            raise TypeError(f"fuel_policy must be a FuelPolicy, got {type(self.fuel_policy).__name__}")
        if not isinstance(self.ignition_policy, IgnitionPolicy):
            raise TypeError(
                f"ignition_policy must be an IgnitionPolicy, got {type(self.ignition_policy).__name__}"
            )


@dataclass(frozen=True)
class SimulationState:
    """Immutable snapshot of simulation arrays at a single discrete timestep.

    All NumPy arrays are stored as defensive read-only copies to guarantee strict
    current-state / next-state separation and prevent accidental mutation.
    """

    step: int
    elapsed_minutes: int
    cell_state: np.ndarray
    fuel_remaining: np.ndarray
    fuel_consumed: np.ndarray
    active_ignition_ids: tuple[str, ...] = ()
    seed: int = 0
    config: SimulationConfig | None = None
    suppression_effort: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.step < 0 or self.elapsed_minutes < 0:
            raise ValueError("step and elapsed_minutes must be >= 0")

        cs = np.array(self.cell_state, dtype=np.uint8, copy=True)
        fr = np.array(self.fuel_remaining, dtype=np.float32, copy=True)
        fc = np.array(self.fuel_consumed, dtype=np.float32, copy=True)

        if cs.ndim != 2:
            raise ValueError(f"cell_state must be 2D, got shape {cs.shape}")
        if fr.shape != cs.shape or fc.shape != cs.shape:
            raise ValueError(
                f"State array shape mismatch: cell_state={cs.shape}, "
                f"fuel_remaining={fr.shape}, fuel_consumed={fc.shape}"
            )
        if (cs > _MAX_STATE_CODE).any():
            raise ValueError(f"cell_state contains values outside CellState [0..{_MAX_STATE_CODE}]")
        if not (np.isfinite(fr).all() and np.isfinite(fc).all()):
            raise ValueError("fuel_remaining and fuel_consumed must be finite")
        if (fr < 0.0).any() or (fc < 0.0).any():
            raise ValueError("fuel_remaining and fuel_consumed cannot be negative")

        nb = cs == int(CellState.NON_BURNABLE)
        if (fr[nb] != 0.0).any() or (fc[nb] != 0.0).any():
            raise ValueError("NON_BURNABLE cells must have zero fuel_remaining and fuel_consumed")

        if self.suppression_effort is not None:
            se = np.array(self.suppression_effort, dtype=np.float32, copy=True)
            if se.shape != cs.shape:
                raise ValueError(
                    f"suppression_effort shape {se.shape} does not match cell_state {cs.shape}"
                )
            if not np.isfinite(se).all():
                raise ValueError("suppression_effort must be finite")
            if (se < 0.0).any():
                raise ValueError("suppression_effort cannot be negative")
            if (se[nb] != 0.0).any():
                raise ValueError("NON_BURNABLE cells must have zero suppression_effort")
            se.setflags(write=False)
            object.__setattr__(self, "suppression_effort", se)

        cs.setflags(write=False)
        fr.setflags(write=False)
        fc.setflags(write=False)
        object.__setattr__(self, "cell_state", cs)
        object.__setattr__(self, "fuel_remaining", fr)
        object.__setattr__(self, "fuel_consumed", fc)
        object.__setattr__(self, "active_ignition_ids", tuple(self.active_ignition_ids))

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.cell_state.shape[0]), int(self.cell_state.shape[1]))

    @property
    def non_burnable_count(self) -> int:
        return int((self.cell_state == int(CellState.NON_BURNABLE)).sum())

    @property
    def unburned_count(self) -> int:
        return int((self.cell_state == int(CellState.UNBURNED)).sum())

    @property
    def burning_count(self) -> int:
        return int((self.cell_state == int(CellState.BURNING)).sum())

    @property
    def burned_count(self) -> int:
        return int((self.cell_state == int(CellState.BURNED)).sum())

    @property
    def suppressed_count(self) -> int:
        return int((self.cell_state == int(CellState.SUPPRESSED)).sum())


def initialize_simulation_state(
    dataset: FirelineDataset,
    config: SimulationConfig,
) -> tuple[SimulationState, LayerProvenance]:
    """Convert a validated FirelineDataset into an immutable initial SimulationState.

    Never mutates source dataset arrays.
    """
    from fireline.simulation.fuel import initialize_fuel_arrays

    if dataset.burnable_mask is None:
        raise DatasetValidationError(
            "Dataset is missing required 'burnable_mask' layer to initialize simulation state.",
            findings=(
                ValidationFinding(
                    code="MISSING_BURNABLE_MASK",
                    severity=FindingSeverity.ERROR,
                    component="simulation",
                    message="burnable_mask is required to separate NON_BURNABLE and UNBURNED cells.",
                ),
            ),
        )

    bm_layer = dataset.burnable_mask
    if bm_layer.shape != dataset.grid.shape:
        raise DatasetValidationError(
            f"burnable_mask shape {bm_layer.shape} does not match grid shape {dataset.grid.shape}."
        )

    is_burnable = bm_layer.data != 0
    if bm_layer.valid_mask is not None:
        # Invalid/nodata cells are conservatively treated as NON_BURNABLE.
        is_burnable = is_burnable & bm_layer.valid_mask

    cell_state = np.full(dataset.grid.shape, int(CellState.NON_BURNABLE), dtype=np.uint8)
    cell_state[is_burnable] = int(CellState.UNBURNED)

    fuel_remaining, fuel_consumed, fuel_provenance = initialize_fuel_arrays(
        dataset, config, burnable_bool=is_burnable
    )

    state = SimulationState(
        step=0,
        elapsed_minutes=0,
        cell_state=cell_state,
        fuel_remaining=fuel_remaining,
        fuel_consumed=fuel_consumed,
        active_ignition_ids=(),
        seed=config.seed,
        config=config,
    )
    return state, fuel_provenance

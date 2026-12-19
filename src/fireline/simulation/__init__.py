"""FIRELINE deterministic baseline fire-state simulation kernel (Phase 3)."""
from fireline.simulation.engine import SimulationResult, run_simulation
from fireline.simulation.events import (
    CompletionReason,
    SimulationEvent,
    SimulationEventType,
    SimulationSnapshot,
)
from fireline.simulation.fuel import (
    compute_fuel_consumption,
    compute_fuel_mass_kg,
    compute_fuel_mass_tonnes,
    compute_mean_burnable_density_kg_m2,
    initialize_fuel_arrays,
)
from fireline.simulation.ignitions import (
    IgnitionEvent,
    IgnitionStatus,
    build_ignition_events_from_scenario,
    resolve_step_ignitions,
    validate_unique_ignition_ids,
)
from fireline.simulation.metrics import SimulationMetrics, compute_simulation_metrics
from fireline.simulation.spread_base import (
    SpreadEnvironment,
    SpreadModel,
    SpreadProposal,
)
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.state import (
    LEGAL_TRANSITIONS,
    CellState,
    FuelPolicy,
    InvalidStateTransitionError,
    SimulationConfig,
    SimulationState,
    initialize_simulation_state,
    is_legal_transition,
    validate_state_transition,
)

__all__ = [
    "CellState",
    "CompletionReason",
    "FuelPolicy",
    "IgnitionEvent",
    "IgnitionStatus",
    "InvalidStateTransitionError",
    "LEGAL_TRANSITIONS",
    "SimulationConfig",
    "SimulationEvent",
    "SimulationEventType",
    "SimulationMetrics",
    "SimulationResult",
    "SimulationSnapshot",
    "SimulationState",
    "SpreadEnvironment",
    "SpreadModel",
    "SpreadProposal",
    "StochasticNeighborBaselineSpread",
    "build_ignition_events_from_scenario",
    "compute_fuel_consumption",
    "compute_fuel_mass_kg",
    "compute_fuel_mass_tonnes",
    "compute_mean_burnable_density_kg_m2",
    "compute_simulation_metrics",
    "initialize_fuel_arrays",
    "initialize_simulation_state",
    "is_legal_transition",
    "resolve_step_ignitions",
    "run_simulation",
    "validate_state_transition",
    "validate_unique_ignition_ids",
]

"""Independent simulation metric computation with explicit physical units."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fireline.contracts.grid import GridSpec
from fireline.simulation.events import CompletionReason
from fireline.simulation.fuel import (
    compute_fuel_mass_kg,
    compute_fuel_mass_tonnes,
    compute_mean_burnable_density_kg_m2,
    evaluate_fuel_mass_conservation,
)
from fireline.simulation.ignitions import IgnitionEvent, IgnitionStatus
from fireline.simulation.state import SimulationState


@dataclass(frozen=True)
class SimulationMetrics:
    """Quantitative metrics describing a software-baseline simulation run.

    Unit conventions:
        - simulated_burned_area_ha: hectares (strictly CellState.BURNED cells only).
        - *_mass_kg: kilograms (sum over cells of density_kg_m2 * grid.cell_area_m2).
        - *_mass_tonnes: metric tonnes (mass_kg / 1000).
        - mean_burnable_fuel_remaining_kg_m2: kg/m^2 over burnable domain area.
    """

    model_label: str
    burning_cells: int
    burned_cells: int
    unburned_cells: int
    non_burnable_cells: int
    total_affected_cells: int
    simulated_burned_area_ha: float
    initial_fuel_mass_kg: float
    initial_fuel_mass_tonnes: float
    fuel_consumed_mass_kg: float
    fuel_consumed_mass_tonnes: float
    fuel_remaining_mass_kg: float
    fuel_remaining_mass_tonnes: float
    final_total_fuel_mass_kg: float
    fuel_mass_conservation_error_kg: float
    mean_burnable_fuel_remaining_kg_m2: float
    first_ignition_step: int | None
    first_ignition_minutes: int | None
    accepted_ignitions: int
    rejected_ignitions: int
    steps_executed: int
    completion_reason: CompletionReason
    fuel_mass_relative_error: float = 0.0
    fuel_mass_tolerance_kg: float = 1.0
    fuel_mass_within_tolerance: bool = True
    suppressed_cells: int = 0
    simulated_suppressed_area_ha: float = 0.0
    suppression_capacity_consumed_units: float = 0.0
    targets_suppressed_count: int = 0
    potential_firebrand_events: int = 0
    successful_landings: int = 0
    successful_spot_ignitions: int = 0
    failed_ignition_attempts: int = 0
    spot_fires_across_water: int = 0
    spot_fires_across_non_burnable: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_label": self.model_label,
            "burning_cells": self.burning_cells,
            "burned_cells": self.burned_cells,
            "suppressed_cells": self.suppressed_cells,
            "unburned_cells": self.unburned_cells,
            "non_burnable_cells": self.non_burnable_cells,
            "total_affected_cells": self.total_affected_cells,
            "simulated_burned_area_ha": round(self.simulated_burned_area_ha, 4),
            "simulated_suppressed_area_ha": round(self.simulated_suppressed_area_ha, 4),
            "suppression_capacity_consumed_units": round(
                self.suppression_capacity_consumed_units, 4
            ),
            "targets_suppressed_count": self.targets_suppressed_count,
            "potential_firebrand_events": self.potential_firebrand_events,
            "successful_landings": self.successful_landings,
            "successful_spot_ignitions": self.successful_spot_ignitions,
            "failed_ignition_attempts": self.failed_ignition_attempts,
            "spot_fires_across_water": self.spot_fires_across_water,
            "spot_fires_across_non_burnable": self.spot_fires_across_non_burnable,
            "initial_fuel_mass_kg": round(self.initial_fuel_mass_kg, 2),
            "initial_fuel_mass_tonnes": round(self.initial_fuel_mass_tonnes, 4),
            "fuel_consumed_mass_kg": round(self.fuel_consumed_mass_kg, 2),
            "fuel_consumed_mass_tonnes": round(self.fuel_consumed_mass_tonnes, 4),
            "fuel_remaining_mass_kg": round(self.fuel_remaining_mass_kg, 2),
            "fuel_remaining_mass_tonnes": round(self.fuel_remaining_mass_tonnes, 4),
            "final_total_fuel_mass_kg": round(self.final_total_fuel_mass_kg, 2),
            "fuel_mass_conservation_error_kg": round(self.fuel_mass_conservation_error_kg, 6),
            "fuel_mass_relative_error": self.fuel_mass_relative_error,
            "fuel_mass_tolerance_kg": round(self.fuel_mass_tolerance_kg, 4),
            "fuel_mass_within_tolerance": self.fuel_mass_within_tolerance,
            "mean_burnable_fuel_remaining_kg_m2": round(
                self.mean_burnable_fuel_remaining_kg_m2, 6
            ),
            "first_ignition_step": self.first_ignition_step,
            "first_ignition_minutes": self.first_ignition_minutes,
            "accepted_ignitions": self.accepted_ignitions,
            "rejected_ignitions": self.rejected_ignitions,
            "steps_executed": self.steps_executed,
            "completion_reason": self.completion_reason.value,
        }


def compute_simulation_metrics(
    initial_state: SimulationState,
    final_state: SimulationState,
    grid: GridSpec,
    ignition_records: Sequence[IgnitionEvent],
    *,
    steps_executed: int,
    completion_reason: CompletionReason,
    model_label: str,
    suppression_capacity_consumed_units: float = 0.0,
    targets_suppressed_count: int = 0,
    potential_firebrand_events: int = 0,
    successful_landings: int = 0,
    successful_spot_ignitions: int = 0,
    failed_ignition_attempts: int = 0,
    spot_fires_across_water: int = 0,
    spot_fires_across_non_burnable: int = 0,
) -> SimulationMetrics:
    """Compute mass-consistent metrics strictly from initial/final states and records."""
    burning = final_state.burning_count
    burned = final_state.burned_count
    suppressed = final_state.suppressed_count
    unburned = final_state.unburned_count
    non_burnable = final_state.non_burnable_count
    total_affected = burning + burned + suppressed
    burned_area_ha = float(burned) * grid.cell_area_ha
    suppressed_area_ha = float(suppressed) * grid.cell_area_ha

    initial_mass_kg = compute_fuel_mass_kg(initial_state.fuel_remaining, grid)
    consumed_mass_kg = compute_fuel_mass_kg(final_state.fuel_consumed, grid)
    remaining_mass_kg = compute_fuel_mass_kg(final_state.fuel_remaining, grid)
    final_total_mass_kg = consumed_mass_kg + remaining_mass_kg
    within_tol, conservation_err_kg, rel_err, tol_kg = evaluate_fuel_mass_conservation(
        initial_mass_kg, final_total_mass_kg
    )
    mean_burnable_rem = compute_mean_burnable_density_kg_m2(
        final_state.fuel_remaining, final_state.cell_state, grid
    )

    accepted = [ev for ev in ignition_records if ev.status == IgnitionStatus.ACCEPTED]
    rejected = [ev for ev in ignition_records if ev.status == IgnitionStatus.REJECTED]

    if accepted:
        first_step: int | None = min(ev.step for ev in accepted)
        first_min: int | None = first_step * grid.step_minutes
    else:
        first_step = None
        first_min = None

    return SimulationMetrics(
        model_label=model_label,
        burning_cells=burning,
        burned_cells=burned,
        unburned_cells=unburned,
        non_burnable_cells=non_burnable,
        total_affected_cells=total_affected,
        simulated_burned_area_ha=burned_area_ha,
        initial_fuel_mass_kg=initial_mass_kg,
        initial_fuel_mass_tonnes=compute_fuel_mass_tonnes(initial_mass_kg),
        fuel_consumed_mass_kg=consumed_mass_kg,
        fuel_consumed_mass_tonnes=compute_fuel_mass_tonnes(consumed_mass_kg),
        fuel_remaining_mass_kg=remaining_mass_kg,
        fuel_remaining_mass_tonnes=compute_fuel_mass_tonnes(remaining_mass_kg),
        final_total_fuel_mass_kg=final_total_mass_kg,
        fuel_mass_conservation_error_kg=conservation_err_kg,
        mean_burnable_fuel_remaining_kg_m2=mean_burnable_rem,
        first_ignition_step=first_step,
        first_ignition_minutes=first_min,
        accepted_ignitions=len(accepted),
        rejected_ignitions=len(rejected),
        steps_executed=int(steps_executed),
        completion_reason=completion_reason,
        fuel_mass_relative_error=rel_err,
        fuel_mass_tolerance_kg=tol_kg,
        fuel_mass_within_tolerance=within_tol,
        suppressed_cells=suppressed,
        simulated_suppressed_area_ha=suppressed_area_ha,
        suppression_capacity_consumed_units=float(suppression_capacity_consumed_units),
        targets_suppressed_count=int(targets_suppressed_count),
        potential_firebrand_events=int(potential_firebrand_events),
        successful_landings=int(successful_landings),
        successful_spot_ignitions=int(successful_spot_ignitions),
        failed_ignition_attempts=int(failed_ignition_attempts),
        spot_fires_across_water=int(spot_fires_across_water),
        spot_fires_across_non_burnable=int(spot_fires_across_non_burnable),
    )

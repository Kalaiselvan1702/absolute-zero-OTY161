"""Fuel availability initialization and vectorized consumption mechanics."""
from __future__ import annotations

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.simulation.state import CellState, FuelPolicy, SimulationConfig

_EXHAUSTION_EPS = np.float32(1e-6)
# IEEE-754 float32 state arrays accumulate ~1e-8..5e-9 relative rounding residue across
# 4,096 cells and 72 steps (~0.01-0.2 kg on a 40.69M kg domain). Tolerance uses
# max(FUEL_MASS_ABS_TOL_KG, FUEL_MASS_REL_TOL * initial_mass_kg).
FUEL_MASS_REL_TOL: float = 1e-5
FUEL_MASS_ABS_TOL_KG: float = 1.0


def initialize_fuel_arrays(
    dataset: FirelineDataset,
    config: SimulationConfig,
    *,
    burnable_bool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, LayerProvenance]:
    """Initialize fuel_remaining and fuel_consumed arrays with explicit provenance.

    Never silently invents fuel load for datasets lacking fuel_load_kg_m2.
    """
    shape = dataset.grid.shape
    if burnable_bool.shape != shape:
        raise ValueError(
            f"burnable_bool shape {burnable_bool.shape} does not match grid shape {shape}"
        )

    if config.fuel_policy == FuelPolicy.REQUIRE_DATASET_FUEL:
        if dataset.fuel_load_kg_m2 is None:
            raise DatasetValidationError(
                "Dataset does not contain 'fuel_load_kg_m2' and fuel_policy is "
                "REQUIRE_DATASET_FUEL. Supply a fuel layer or explicitly opt into "
                "FuelPolicy.ABSTRACT_DEMO_FUEL for non-physical software testing.",
                findings=(
                    ValidationFinding(
                        code="MISSING_FUEL_LAYER",
                        severity=FindingSeverity.ERROR,
                        component="fuel",
                        message=(
                            "Refused to silently invent fuel load for a dataset without "
                            "'fuel_load_kg_m2'."
                        ),
                    ),
                ),
            )
        raw_layer = dataset.fuel_load_kg_m2
        if raw_layer.shape != shape:
            raise DatasetValidationError(
                f"fuel_load_kg_m2 shape {raw_layer.shape} does not match grid shape {shape}."
            )
        if not raw_layer.valid_values_finite:
            raise DatasetValidationError("fuel_load_kg_m2 contains non-finite valid values.")

        fuel_remaining = dataset.effective_fuel_load()
        fuel_remaining[~burnable_bool] = 0.0
        if (fuel_remaining < 0.0).any():
            raise DatasetValidationError("fuel_load_kg_m2 contains negative values.")
        fuel_provenance = raw_layer.provenance
    elif config.fuel_policy == FuelPolicy.ABSTRACT_DEMO_FUEL:
        fuel_remaining = np.zeros(shape, dtype=np.float32)
        fuel_remaining[burnable_bool] = np.float32(config.abstract_demo_fuel_kg_m2)
        fuel_provenance = LayerProvenance(
            kind=ProvenanceKind.ESTIMATED,
            source_name="Abstract demonstration fuel budget (configured)",
            source_identifier="SimulationConfig.abstract_demo_fuel_kg_m2",
            units="kg/m^2 (abstract software budget)",
            limitations=(
                "Abstract uniform demonstration fuel budget explicitly enabled for "
                "software testing. NOT measured fuel load and NOT derived from WorldCover."
            ),
            uncertainty_note=(
                f"Constant {config.abstract_demo_fuel_kg_m2} kg/m^2 assigned to burnable cells."
            ),
        )
    else:
        raise ValueError(f"Unsupported fuel_policy: {config.fuel_policy!r}")

    fuel_consumed = np.zeros(shape, dtype=np.float32)
    return fuel_remaining, fuel_consumed, fuel_provenance


def compute_fuel_consumption(
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    fuel_consumed: np.ndarray,
    *,
    rate_kg_m2_per_min: float,
    step_minutes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance fuel consumption strictly for currently BURNING cells.

    Returns:
        (next_fuel_remaining, next_fuel_consumed, step_burned, exhausted_mask)
    """
    if rate_kg_m2_per_min <= 0 or step_minutes <= 0:
        raise ValueError("rate_kg_m2_per_min and step_minutes must be positive")

    burning = cell_state == int(CellState.BURNING)
    budget = np.float32(rate_kg_m2_per_min * step_minutes)

    step_burned = np.where(burning, np.minimum(fuel_remaining, budget), np.float32(0.0)).astype(
        np.float32
    )
    next_remaining = np.maximum(np.float32(0.0), fuel_remaining - step_burned).astype(np.float32)

    # Snap negligible float32 residue on burning cells cleanly to zero while
    # transferring it to step_burned so total fuel is strictly conserved.
    residual_mask = burning & (next_remaining > np.float32(0.0)) & (next_remaining <= _EXHAUSTION_EPS)
    if residual_mask.any():
        step_burned = step_burned.copy()
        step_burned[residual_mask] = fuel_remaining[residual_mask]
        next_remaining[residual_mask] = np.float32(0.0)

    next_consumed = (fuel_consumed + step_burned).astype(np.float32)
    exhausted_mask = burning & (next_remaining == np.float32(0.0))
    return next_remaining, next_consumed, step_burned, exhausted_mask


def compute_fuel_mass_kg(
    fuel_density_kg_m2: np.ndarray,
    grid: GridSpec,
) -> float:
    """Convert per-cell fuel density (kg/m^2) into aggregate domain fuel mass (kg).

    Computes sum(fuel_density_kg_m2 * grid.cell_area_m2) in float64 to avoid
    float32 accumulation loss. Never hardcodes the cell area.
    """
    return float(np.sum(fuel_density_kg_m2.astype(np.float64) * float(grid.cell_area_m2)))


def compute_fuel_mass_tonnes(fuel_mass_kg: float) -> float:
    """Convert fuel mass from kilograms (kg) to metric tonnes (t)."""
    return float(fuel_mass_kg) / 1000.0


def compute_mean_burnable_density_kg_m2(
    fuel_density_kg_m2: np.ndarray,
    cell_state: np.ndarray,
    grid: GridSpec,
) -> float:
    """Compute mean fuel density (kg/m^2) strictly over burnable domain area."""
    burnable_cells = int((cell_state != int(CellState.NON_BURNABLE)).sum())
    if burnable_cells <= 0:
        return 0.0
    burnable_area_m2 = float(burnable_cells) * float(grid.cell_area_m2)
    return compute_fuel_mass_kg(fuel_density_kg_m2, grid) / burnable_area_m2


def evaluate_fuel_mass_conservation(
    initial_mass_kg: float,
    final_total_mass_kg: float,
    *,
    rel_tol: float = FUEL_MASS_REL_TOL,
    abs_tol_kg: float = FUEL_MASS_ABS_TOL_KG,
) -> tuple[bool, float, float, float]:
    """Evaluate fuel mass conservation within documented float32 relative & absolute tolerances.

    Returns:
        (within_tolerance, abs_error_kg, rel_error, allowed_tolerance_kg)
    """
    abs_error_kg = abs(float(initial_mass_kg) - float(final_total_mass_kg))
    rel_error = (abs_error_kg / abs(float(initial_mass_kg))) if abs(float(initial_mass_kg)) > 0.0 else 0.0
    allowed_tol_kg = max(float(abs_tol_kg), float(rel_tol) * abs(float(initial_mass_kg)))
    within_tolerance = abs_error_kg <= allowed_tol_kg
    return within_tolerance, abs_error_kg, rel_error, allowed_tol_kg

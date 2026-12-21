"""Fuel availability initialization and vectorized consumption mechanics."""
from __future__ import annotations

from dataclasses import dataclass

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


_EVENT_TIME_TOL: float = 1e-12
_WINDOW_BOUND_TOL: float = 1e-9


@dataclass(frozen=True)
class IntervalFuelAccountingResult:
    """Immutable per-cell sub-step combustion, timing, and state-transition result."""

    initial_fuel_remaining: np.ndarray
    ignition_time_minutes: np.ndarray
    active_burn_duration_minutes: np.ndarray
    natural_burnout_time_minutes: np.ndarray
    suppression_time_minutes: np.ndarray
    step_fuel_consumed: np.ndarray
    next_fuel_remaining: np.ndarray
    next_fuel_consumed: np.ndarray
    mid_cell_state: np.ndarray
    next_cell_state: np.ndarray
    exhausted_mask: np.ndarray
    suppressed_mask: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            "initial_fuel_remaining",
            "ignition_time_minutes",
            "active_burn_duration_minutes",
            "natural_burnout_time_minutes",
            "suppression_time_minutes",
            "step_fuel_consumed",
            "next_fuel_remaining",
            "next_fuel_consumed",
            "mid_cell_state",
            "next_cell_state",
            "exhausted_mask",
            "suppressed_mask",
        ):
            arr = np.array(getattr(self, name), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)


def integrate_interval_fuel_consumption(
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    fuel_consumed: np.ndarray,
    *,
    rate_kg_m2_per_min: float,
    t_start_minutes: float,
    t_end_minutes: float,
    spread_ignited_mask: np.ndarray | None = None,
    ignition_times_minutes: np.ndarray | None = None,
    suppression_cutoff_minutes: np.ndarray | None = None,
) -> IntervalFuelAccountingResult:
    """Integrate per-cell combustion across ``[t_start_minutes, t_end_minutes]``.

    Unifies interval-start ``BURNING`` cells (``t_ign = t_start``) and sub-step
    newly ignited secondary cells (``t_ign = ignition_times_minutes[r, c]`` when
    supplied, else discrete boundary activation ``t_ign = t_end`` with zero
    same-interval combustion).

    For every active cell with constant rate ``q = rate_kg_m2_per_min``:
        t_burnout = t_ign + fuel_remaining / q
        t_stop    = min(t_end, t_sup, t_burnout)
        duration  = max(0, t_stop - t_ign)
        consumed  = min(fuel_remaining, q * duration)

    Natural burnout takes precedence over simultaneous suppression
    (``t_burnout <= min(t_end, t_sup) + 1e-12``), so a fully exhausted cell
    transitions to ``CellState.BURNED`` and is never falsely labelled
    ``CellState.SUPPRESSED``.
    """
    q = float(rate_kg_m2_per_min)
    t_start = float(t_start_minutes)
    t_end = float(t_end_minutes)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError(f"rate_kg_m2_per_min must be finite and > 0, got {rate_kg_m2_per_min}")
    if not (np.isfinite(t_start) and np.isfinite(t_end)) or t_end <= t_start:
        raise ValueError(
            f"Require finite t_end_minutes > t_start_minutes, got [{t_start}, {t_end}]"
        )

    shape = cell_state.shape
    if cell_state.ndim != 2 or fuel_remaining.shape != shape or fuel_consumed.shape != shape:
        raise ValueError(
            f"Mismatched 2D array shapes: cell_state={cell_state.shape}, "
            f"fuel_remaining={fuel_remaining.shape}, fuel_consumed={fuel_consumed.shape}"
        )

    primary_burning = cell_state == int(CellState.BURNING)
    if spread_ignited_mask is not None:
        if spread_ignited_mask.shape != shape:
            raise ValueError(
                f"spread_ignited_mask shape {spread_ignited_mask.shape} != {shape}"
            )
        newly_ignited = spread_ignited_mask.astype(bool) & (cell_state == int(CellState.UNBURNED))
    else:
        newly_ignited = np.zeros(shape, dtype=bool)

    t_ign = np.full(shape, np.inf, dtype=np.float64)
    t_ign[primary_burning] = t_start
    if newly_ignited.any():
        if ignition_times_minutes is None:
            t_ign[newly_ignited] = t_end
        else:
            if ignition_times_minutes.shape != shape:
                raise ValueError(
                    f"ignition_times_minutes shape {ignition_times_minutes.shape} != {shape}"
                )
            sub_t = ignition_times_minutes[newly_ignited].astype(np.float64)
            if not np.all(np.isfinite(sub_t)):
                raise ValueError(
                    "ignition_times_minutes must be finite for every newly ignited cell."
                )
            if np.any(sub_t < t_start - _WINDOW_BOUND_TOL) or np.any(
                sub_t > t_end + _WINDOW_BOUND_TOL
            ):
                raise ValueError(
                    f"ignition_times_minutes out of interval bounds [{t_start}, {t_end}]."
                )
            t_ign[newly_ignited] = np.clip(sub_t, t_start, t_end)

    active_mask = primary_burning | newly_ignited

    t_burnout = np.full(shape, np.inf, dtype=np.float64)
    init_rem = fuel_remaining.astype(np.float32, copy=True)
    if active_mask.any():
        t_burnout[active_mask] = t_ign[active_mask] + (
            np.maximum(0.0, init_rem[active_mask].astype(np.float64)) / q
        )

    t_sup = np.full(shape, np.inf, dtype=np.float64)
    if suppression_cutoff_minutes is not None:
        if suppression_cutoff_minutes.shape != shape:
            raise ValueError(
                f"suppression_cutoff_minutes shape {suppression_cutoff_minutes.shape} != {shape}"
            )
        cut_arr = suppression_cutoff_minutes.astype(np.float64)
        valid_cut = (
            active_mask
            & np.isfinite(cut_arr)
            & (cut_arr >= t_ign - _EVENT_TIME_TOL)
            & (cut_arr <= t_end + _WINDOW_BOUND_TOL)
        )
        if valid_cut.any():
            t_sup[valid_cut] = np.maximum(t_ign[valid_cut], np.minimum(t_end, cut_arr[valid_cut]))

    t_stop = np.minimum(t_end, np.minimum(t_sup, t_burnout))
    burn_duration = np.where(active_mask, np.maximum(0.0, t_stop - t_ign), 0.0)

    next_remaining = init_rem.copy()
    step_burned = np.zeros(shape, dtype=np.float32)

    analytically_exhausted = active_mask & (
        t_burnout <= np.minimum(t_end, t_sup) + _EVENT_TIME_TOL
    )
    if analytically_exhausted.any():
        next_remaining[analytically_exhausted] = np.float32(0.0)
        step_burned[analytically_exhausted] = init_rem[analytically_exhausted]

    partial_active = active_mask & (~analytically_exhausted)
    if partial_active.any():
        avail = init_rem[partial_active]
        raw_b = np.minimum(avail, (q * burn_duration[partial_active]).astype(np.float32))
        rem = np.maximum(np.float32(0.0), avail - raw_b).astype(np.float32)
        dust = (rem > np.float32(0.0)) & (rem <= _EXHAUSTION_EPS)
        if dust.any():
            rem = rem.copy()
            rem[dust] = np.float32(0.0)
        next_remaining[partial_active] = rem
        step_burned[partial_active] = np.maximum(np.float32(0.0), avail - rem).astype(np.float32)

    next_consumed = (fuel_consumed.astype(np.float32) + step_burned).astype(np.float32)

    exhausted_mask = active_mask & (next_remaining == np.float32(0.0))
    suppressed_mask = active_mask & np.isfinite(t_sup) & (~exhausted_mask)

    mid_cell_state = cell_state.astype(np.uint8, copy=True)
    mid_cell_state[newly_ignited] = int(CellState.BURNING)

    next_cell_state = mid_cell_state.copy()
    next_cell_state[exhausted_mask] = int(CellState.BURNED)
    next_cell_state[suppressed_mask] = int(CellState.SUPPRESSED)

    return IntervalFuelAccountingResult(
        initial_fuel_remaining=init_rem,
        ignition_time_minutes=t_ign,
        active_burn_duration_minutes=burn_duration,
        natural_burnout_time_minutes=t_burnout,
        suppression_time_minutes=t_sup,
        step_fuel_consumed=step_burned,
        next_fuel_remaining=next_remaining,
        next_fuel_consumed=next_consumed,
        mid_cell_state=mid_cell_state,
        next_cell_state=next_cell_state,
        exhausted_mask=exhausted_mask,
        suppressed_mask=suppressed_mask,
    )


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

"""Reproducible one-at-a-time sensitivity analysis over spread parameters.

Produces empirical scenario-frequency maps across controlled parameter sweeps.
These empirical frequencies are NOT statistically calibrated wildfire probabilities.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from affine import Affine

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.scenarios import ScenarioSpec
from fireline.simulation.engine import SimulationResult, run_simulation
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.physics_params import (
    EstimatedFuelWeatherProfile,
    PhysicsInputMode,
    PhysicsSpreadParameters,
)
from fireline.simulation.spread_physics import PhysicsInformedSpreadModel
from fireline.simulation.state import SimulationConfig


@dataclass(frozen=True)
class ParameterRangeSpec:
    """Controlled low/nominal/high variation for a single PhysicsSpreadParameters field."""

    parameter_name: str
    low_value: float
    nominal_value: float
    high_value: float
    units: str
    rationale: str


DEFAULT_SENSITIVITY_PARAMETERS: tuple[ParameterRangeSpec, ...] = (
    ParameterRangeSpec(
        parameter_name="base_ros_m_per_min",
        low_value=2.0,
        nominal_value=4.0,
        high_value=8.0,
        units="m/min",
        rationale="Controlled low/nominal/high baseline surface spread sensitivity.",
    ),
    ParameterRangeSpec(
        parameter_name="wind_coeff_downwind_s_per_m",
        low_value=0.10,
        nominal_value=0.18,
        high_value=0.30,
        units="s/m",
        rationale="Wind amplification uncertainty across moderate-to-strong alignment.",
    ),
    ParameterRangeSpec(
        parameter_name="slope_coeff_uphill",
        low_value=2.0,
        nominal_value=3.533,
        high_value=5.0,
        units="dimensionless",
        rationale=(
            "Uncalibrated reduced-order uphill tangent-gradient coefficient sensitivity "
            "[2.0, 5.0] around 3.533 nominal heuristic (not calibrated to Noble et al. 1980)."
        ),
    ),
    ParameterRangeSpec(
        parameter_name="fuel_load_multiplier",
        low_value=0.70,
        nominal_value=1.0,
        high_value=1.30,
        units="dimensionless",
        rationale="Controlled fuel-load uncertainty (+/-30%).",
    ),
    ParameterRangeSpec(
        parameter_name="moisture_extinction_pct",
        low_value=30.0,
        nominal_value=40.0,
        high_value=50.0,
        units="%",
        rationale="Fuel moisture extinction threshold sensitivity.",
    ),
)


@dataclass(frozen=True)
class SensitivityCaseResult:
    """Outcome summary for one controlled parameter variation."""

    case_id: str
    parameter_name: str
    level: str
    parameter_value: float
    units: str
    simulated_burned_area_ha: float
    total_affected_cells: int
    final_burning_cells: int
    final_burned_cells: int
    max_front_extent_m: float
    mean_arrival_time_diff_min: float | None
    fuel_consumed_mass_tonnes: float
    fuel_mass_conservation_error_kg: float
    runtime_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "parameter_name": self.parameter_name,
            "level": self.level,
            "parameter_value": self.parameter_value,
            "units": self.units,
            "simulated_burned_area_ha": round(self.simulated_burned_area_ha, 4),
            "total_affected_cells": self.total_affected_cells,
            "final_burning_cells": self.final_burning_cells,
            "final_burned_cells": self.final_burned_cells,
            "max_front_extent_m": round(self.max_front_extent_m, 2),
            "mean_arrival_time_diff_min": (
                round(self.mean_arrival_time_diff_min, 4)
                if self.mean_arrival_time_diff_min is not None
                else None
            ),
            "fuel_consumed_mass_tonnes": round(self.fuel_consumed_mass_tonnes, 4),
            "fuel_mass_conservation_error_kg": round(self.fuel_mass_conservation_error_kg, 6),
            "runtime_ms": round(self.runtime_ms, 2),
        }


@dataclass(frozen=True)
class SensitivityAnalysisReport:
    """Complete sensitivity-analysis bundle with empirical frequency map."""

    dataset_name: str
    scenario_id: str | None
    input_mode: PhysicsInputMode
    provenance_summary: dict[str, str]
    nominal_case: SensitivityCaseResult
    cases: tuple[SensitivityCaseResult, ...]
    empirical_arrival_frequency: np.ndarray
    frequency_label: str = "EMPIRICAL_SCENARIO_FREQUENCY_NOT_CALIBRATED_PROBABILITY"

    def __post_init__(self) -> None:
        arr = np.array(self.empirical_arrival_frequency, dtype=np.float32, copy=True)
        arr.setflags(write=False)
        object.__setattr__(self, "empirical_arrival_frequency", arr)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "scenario_id": self.scenario_id,
            "input_mode": self.input_mode.value,
            "frequency_label": self.frequency_label,
            "provenance_summary": dict(self.provenance_summary),
            "nominal": self.nominal_case.to_dict(),
            "cases": [c.to_dict() for c in self.cases],
        }


def _max_front_extent_m(result: SimulationResult, dataset: FirelineDataset) -> float:
    arrival = result.arrival_time_minutes
    if arrival is None:
        return 0.0
    arrived = np.isfinite(arrival)
    if not arrived.any():
        return 0.0
    origins = arrival == 0.0
    if not origins.any():
        # Fallback to first arrived cell(s) if no step-0 ignition existed
        min_t = float(arrival[arrived].min())
        origins = arrival == min_t

    t = Affine(*dataset.grid.transform)
    o_rs, o_cs = np.nonzero(origins)
    a_rs, a_cs = np.nonzero(arrived)
    o_xs = t.c + (o_cs + 0.5) * t.a
    o_ys = t.f + (o_rs + 0.5) * t.e
    a_xs = t.c + (a_cs + 0.5) * t.a
    a_ys = t.f + (a_rs + 0.5) * t.e

    # Minimum Euclidean distance from each arrived cell to any initial ignition, then max.
    dx = a_xs[:, None] - o_xs[None, :]
    dy = a_ys[:, None] - o_ys[None, :]
    min_dist = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
    return float(min_dist.max())


def _summarize_case(
    *,
    case_id: str,
    parameter_name: str,
    level: str,
    parameter_value: float,
    units: str,
    result: SimulationResult,
    dataset: FirelineDataset,
    nominal_arrival: np.ndarray | None,
    runtime_ms: float,
) -> SensitivityCaseResult:
    mean_diff: float | None = None
    if nominal_arrival is not None and result.arrival_time_minutes is not None:
        both = np.isfinite(nominal_arrival) & np.isfinite(result.arrival_time_minutes)
        if both.any():
            mean_diff = float((result.arrival_time_minutes[both] - nominal_arrival[both]).mean())

    m = result.metrics
    return SensitivityCaseResult(
        case_id=case_id,
        parameter_name=parameter_name,
        level=level,
        parameter_value=float(parameter_value),
        units=units,
        simulated_burned_area_ha=m.simulated_burned_area_ha,
        total_affected_cells=m.total_affected_cells,
        final_burning_cells=m.burning_cells,
        final_burned_cells=m.burned_cells,
        max_front_extent_m=_max_front_extent_m(result, dataset),
        mean_arrival_time_diff_min=mean_diff,
        fuel_consumed_mass_tonnes=m.fuel_consumed_mass_tonnes,
        fuel_mass_conservation_error_kg=m.fuel_mass_conservation_error_kg,
        runtime_ms=runtime_ms,
    )


def run_sensitivity_analysis(
    dataset: FirelineDataset,
    *,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    base_params: PhysicsSpreadParameters | None = None,
    parameter_specs: Sequence[ParameterRangeSpec] | None = None,
    sim_config: SimulationConfig | None = None,
    input_mode: PhysicsInputMode = PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    estimated_profile: EstimatedFuelWeatherProfile | None = None,
) -> SensitivityAnalysisReport:
    """Execute reproducible low/nominal/high sensitivity runs under identical conditions."""
    base = base_params or PhysicsSpreadParameters()
    specs = tuple(parameter_specs) if parameter_specs is not None else DEFAULT_SENSITIVITY_PARAMETERS
    cfg = sim_config or SimulationConfig(
        horizon_steps=dataset.grid.horizon_steps,
        step_minutes=dataset.grid.step_minutes,
    )

    def _run_one(p: PhysicsSpreadParameters) -> tuple[SimulationResult, float]:
        model = PhysicsInformedSpreadModel(
            params=p,
            input_mode=input_mode,
            estimated_profile=estimated_profile,
        )
        t0 = time.perf_counter()
        res = run_simulation(
            dataset,
            scenario=scenario,
            ignitions=ignitions,
            config=cfg,
            spread_model=model,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, elapsed_ms

    nom_res, nom_ms = _run_one(base)
    nom_arrival = nom_res.arrival_time_minutes
    assert nom_arrival is not None
    nom_case = _summarize_case(
        case_id="nominal",
        parameter_name="nominal",
        level="nominal",
        parameter_value=0.0,
        units="baseline",
        result=nom_res,
        dataset=dataset,
        nominal_arrival=nom_arrival,
        runtime_ms=nom_ms,
    )

    arrived_counts = np.isfinite(nom_arrival).astype(np.float64)
    total_runs = 1
    cases: list[SensitivityCaseResult] = []

    for spec in specs:
        for level, val in (("low", spec.low_value), ("high", spec.high_value)):
            varied_params = replace(base, **{spec.parameter_name: val})
            res, ms = _run_one(varied_params)
            if res.arrival_time_minutes is not None:
                arrived_counts += np.isfinite(res.arrival_time_minutes).astype(np.float64)
            total_runs += 1
            cases.append(
                _summarize_case(
                    case_id=f"{spec.parameter_name}:{level}",
                    parameter_name=spec.parameter_name,
                    level=level,
                    parameter_value=val,
                    units=spec.units,
                    result=res,
                    dataset=dataset,
                    nominal_arrival=nom_arrival,
                    runtime_ms=ms,
                )
            )

    emp_freq = (arrived_counts / float(total_runs)).astype(np.float32)
    return SensitivityAnalysisReport(
        dataset_name=dataset.dataset_name,
        scenario_id=nom_res.scenario_id,
        input_mode=input_mode,
        provenance_summary=dataset.provenance_summary(),
        nominal_case=nom_case,
        cases=tuple(cases),
        empirical_arrival_frequency=emp_freq,
    )

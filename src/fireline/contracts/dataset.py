"""Canonical FirelineDataset container uniting grid, layers, forcing, units, and scenarios."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.logistics import LogisticsNetworkConfig
from fireline.contracts.scenarios import IgnitionPolicy, IgnitionSpec, ScenarioSpec
from fireline.contracts.units import OperationalResourcePackage, ResourceCatalogue, UnitSpec
from fireline.contracts.validation import (
    CapabilityCheckResult,
    CapabilityRequirement,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherSeries
from fireline.contracts.weather_continuity import WeatherTimeline


@dataclass(frozen=True)
class FirelineDataset:
    """Canonical immutable representation of a loaded FIRELINE dataset.

    All simulation, prediction, optimization, and UI modules consume this
    contract rather than reading raw files directly.
    """

    dataset_name: str
    dataset_status: str
    grid: GridSpec
    layers: dict[str, Layer2D] = field(default_factory=dict)
    weather: WeatherSeries | None = None
    units: tuple[UnitSpec, ...] = ()
    scenarios: dict[str, ScenarioSpec] = field(default_factory=dict)
    demonstration_scenarios: dict[str, ScenarioSpec] = field(default_factory=dict)
    extra_layers: dict[str, Layer2D] = field(default_factory=dict)
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: tuple[ValidationFinding, ...] = ()
    logistics: LogisticsNetworkConfig | None = None
    weather_timeline: WeatherTimeline | None = None

    def __post_init__(self) -> None:
        if not self.dataset_name or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string")
        object.__setattr__(self, "layers", dict(self.layers))
        normalized_units = tuple(
            u.to_unit_spec() if isinstance(u, OperationalResourcePackage) else u
            for u in self.units
        )
        object.__setattr__(self, "units", normalized_units)
        if self.logistics is not None:
            merged_layers = {**self.layers, **self.extra_layers}
            self.logistics.validate_for_grid_and_fleet(
                self.grid,
                normalized_units,
                available_layers=merged_layers,
            )
        if self.weather_timeline is not None:
            if not isinstance(self.weather_timeline, WeatherTimeline):
                raise TypeError(
                    "weather_timeline must be WeatherTimeline or None, "
                    f"got {type(self.weather_timeline).__name__}"
                )
            if int(self.weather_timeline.step_minutes) != int(self.grid.step_minutes):
                raise ValueError(
                    f"weather_timeline.step_minutes ({self.weather_timeline.step_minutes}) != "
                    f"grid.step_minutes ({self.grid.step_minutes})"
                )
        object.__setattr__(self, "scenarios", dict(self.scenarios))
        object.__setattr__(
            self, "demonstration_scenarios", dict(self.demonstration_scenarios)
        )
        object.__setattr__(self, "extra_layers", dict(self.extra_layers))
        object.__setattr__(
            self,
            "extra_tables",
            {k: v.copy(deep=True) for k, v in self.extra_tables.items()},
        )
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    # --- Typed convenience accessors for optional canonical layers ---

    @property
    def elevation_m(self) -> Layer2D | None:
        return self.layers.get("elevation_m")

    @property
    def slope_deg(self) -> Layer2D | None:
        return self.layers.get("slope_deg")

    @property
    def aspect_deg(self) -> Layer2D | None:
        return self.layers.get("aspect_deg")

    @property
    def landcover_code(self) -> Layer2D | None:
        return self.layers.get("landcover_code")

    @property
    def resource_catalogue(self) -> ResourceCatalogue:
        """Validated typed ResourceCatalogue view over this dataset's configured units."""
        return ResourceCatalogue.from_mixed(
            self.units,
            catalogue_id=f"{self.dataset_name}:resources",
            provenance_note=self.dataset_status,
        )

    @property
    def burnable_mask(self) -> Layer2D | None:
        return self.layers.get("burnable_mask")

    @property
    def fuel_load_kg_m2(self) -> Layer2D | None:
        return self.layers.get("fuel_load_kg_m2")

    @property
    def fuel_moisture_pct(self) -> Layer2D | None:
        return self.layers.get("fuel_moisture_pct")

    @property
    def canopy_cover_fraction(self) -> Layer2D | None:
        return self.layers.get("canopy_cover_fraction")

    @property
    def latitude(self) -> Layer2D | None:
        return self.layers.get("latitude")

    @property
    def longitude(self) -> Layer2D | None:
        return self.layers.get("longitude")

    # --- Layer and scenario lookup helpers ---

    def get_layer(self, name: str) -> Layer2D | None:
        """Look up a layer in canonical layers first, then extra_layers."""
        if name in self.layers:
            return self.layers[name]
        return self.extra_layers.get(name)

    def has_layer(self, name: str) -> bool:
        """Return True if a layer exists in canonical layers or extra_layers."""
        return name in self.layers or name in self.extra_layers

    def list_layers(self) -> list[str]:
        """Return sorted list of all canonical and extra layer names."""
        return sorted(set(self.layers) | set(self.extra_layers))

    def get_scenario(self, scenario_id: str, *, include_demo: bool = True) -> ScenarioSpec:
        """Retrieve a scenario by ID from raw scenarios (or demo variants if enabled)."""
        if scenario_id in self.scenarios:
            return self.scenarios[scenario_id]
        if include_demo and scenario_id in self.demonstration_scenarios:
            return self.demonstration_scenarios[scenario_id]
        available = sorted(
            set(self.scenarios)
            | (set(self.demonstration_scenarios) if include_demo else set())
        )
        raise KeyError(f"Scenario {scenario_id!r} not found. Available: {available}")

    # --- Capability checking ---

    def check_capabilities(
        self, requirement: CapabilityRequirement
    ) -> CapabilityCheckResult:
        """Verify whether this dataset satisfies a component's declared requirements."""
        missing = tuple(
            name for name in requirement.required_layers if not self.has_layer(name)
        )
        available_optional = tuple(
            name for name in requirement.optional_layers if self.has_layer(name)
        )
        issues: list[str] = []

        if missing:
            issues.append(f"Missing required layers: {', '.join(missing)}")
        if requirement.requires_weather and self.weather is None:
            issues.append("Weather time series is required but missing")
        if requirement.requires_units and not self.units:
            issues.append("At least one firefighting unit is required but missing")
        if requirement.requires_scenarios and not (
            self.scenarios or self.demonstration_scenarios
        ):
            issues.append("At least one scenario is required but missing")

        if requirement.forbid_synthetic:
            for layer_name in requirement.required_layers:
                layer = self.get_layer(layer_name)
                if layer is not None and layer.provenance.is_synthetic:
                    issues.append(
                        f"Layer {layer_name!r} is synthetic but forbid_synthetic=True"
                    )
            if (
                requirement.requires_weather
                and self.weather is not None
                and self.weather.provenance is not None
                and self.weather.provenance.is_synthetic
            ):
                issues.append("Weather series is synthetic but forbid_synthetic=True")
            if requirement.requires_units:
                for unit in self.units:
                    if unit.provenance is not None and unit.provenance.is_synthetic:
                        issues.append(
                            f"Unit {unit.unit_id!r} is synthetic but forbid_synthetic=True"
                        )
                        break

        return CapabilityCheckResult(
            component_name=requirement.component_name,
            satisfied=not issues,
            missing_layers=missing,
            available_optional_layers=available_optional,
            issues=tuple(issues),
        )

    # --- Derived simulation-safe helpers (never mutate raw layers) ---

    def effective_fuel_load(self) -> np.ndarray:
        """Return a new float32 fuel array masked strictly by burnable_mask.

        Treats burnable_mask == 0 as authoritative without mutating raw
        fuel_load_kg_m2.data.
        """
        if self.fuel_load_kg_m2 is None:
            raise KeyError("Layer 'fuel_load_kg_m2' is required to compute effective fuel load")
        if self.burnable_mask is None:
            raise KeyError("Layer 'burnable_mask' is required to compute effective fuel load")
        fuel = self.fuel_load_kg_m2.data.astype(np.float32, copy=True)
        mask = self.burnable_mask.data != 0
        fuel[~mask] = 0.0
        return fuel

    def validate_ignition(
        self,
        ignition: IgnitionSpec,
        *,
        policy: IgnitionPolicy = IgnitionPolicy.STRICT_REJECT,
    ) -> tuple[bool, IgnitionSpec | None, ValidationFinding | None]:
        """Validate a single ignition against grid bounds, horizon, and burnable_mask.

        Returns:
            (accepted, resolved_ignition, diagnostic_finding)
        """
        if not self.grid.in_bounds(ignition.row, ignition.col):
            return (
                False,
                None,
                ValidationFinding(
                    code="IGNITION_OUT_OF_BOUNDS",
                    severity=FindingSeverity.ERROR,
                    component="scenarios",
                    message=(
                        f"Ignition ({ignition.row}, {ignition.col}) is outside "
                        f"grid bounds {self.grid.shape}."
                    ),
                    details={"row": ignition.row, "col": ignition.col},
                ),
            )

        if not (0 <= ignition.step < self.grid.horizon_steps):
            return (
                False,
                None,
                ValidationFinding(
                    code="IGNITION_STEP_OUT_OF_RANGE",
                    severity=FindingSeverity.ERROR,
                    component="scenarios",
                    message=(
                        f"Ignition step {ignition.step} is outside valid range "
                        f"[0, {self.grid.horizon_steps - 1}]."
                    ),
                    details={
                        "step": ignition.step,
                        "horizon_steps": self.grid.horizon_steps,
                    },
                ),
            )

        if self.burnable_mask is not None and self.burnable_mask.data[ignition.row, ignition.col] == 0:
            landcover_val: int | None = None
            if self.landcover_code is not None:
                landcover_val = int(self.landcover_code.data[ignition.row, ignition.col])

            if policy == IgnitionPolicy.STRICT_REJECT:
                return (
                    False,
                    None,
                    ValidationFinding(
                        code="IGNITION_ON_NON_BURNABLE",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Ignition at ({ignition.row}, {ignition.col}) rejected under "
                            f"STRICT_REJECT policy because burnable_mask == 0"
                            + (
                                f" (landcover_code={landcover_val})."
                                if landcover_val is not None
                                else "."
                            )
                        ),
                        details={
                            "row": ignition.row,
                            "col": ignition.col,
                            "step": ignition.step,
                            "landcover_code": landcover_val,
                            "policy": policy.value,
                        },
                    ),
                )

            if policy == IgnitionPolicy.SNAP_NEAREST_BURNABLE:
                burn_rows, burn_cols = np.nonzero(self.burnable_mask.data != 0)
                if len(burn_rows) == 0:
                    return (
                        False,
                        None,
                        ValidationFinding(
                            code="NO_BURNABLE_CELLS_AVAILABLE",
                            severity=FindingSeverity.ERROR,
                            component="scenarios",
                            message="Cannot snap ignition: grid contains no burnable cells.",
                            details={"row": ignition.row, "col": ignition.col},
                        ),
                    )
                dr = burn_rows.astype(np.int64) - ignition.row
                dc = burn_cols.astype(np.int64) - ignition.col
                dist_sq = dr * dr + dc * dc
                # Deterministic tie-break: smallest (dist_sq, row, col).
                order = np.lexsort((burn_cols, burn_rows, dist_sq))
                best_idx = int(order[0])
                snapped = IgnitionSpec(
                    row=int(burn_rows[best_idx]),
                    col=int(burn_cols[best_idx]),
                    step=ignition.step,
                    intensity=ignition.intensity,
                )
                return (
                    True,
                    snapped,
                    ValidationFinding(
                        code="IGNITION_SNAPPED_TO_BURNABLE",
                        severity=FindingSeverity.WARNING,
                        component="scenarios",
                        message=(
                            f"Ignition at non-burnable ({ignition.row}, {ignition.col}) "
                            f"snapped to nearest burnable cell ({snapped.row}, {snapped.col}) "
                            f"under opt-in SNAP_NEAREST_BURNABLE policy."
                        ),
                        details={
                            "original_row": ignition.row,
                            "original_col": ignition.col,
                            "snapped_row": snapped.row,
                            "snapped_col": snapped.col,
                            "landcover_code": landcover_val,
                            "dist_sq_cells": int(dist_sq[best_idx]),
                            "policy": policy.value,
                        },
                    ),
                )

        return (True, ignition, None)

    def provenance_summary(self) -> dict[str, str]:
        """Return a mapping of dataset components to their ProvenanceKind value."""
        summary: dict[str, str] = {}
        for name in sorted(self.layers):
            summary[name] = self.layers[name].provenance.kind.value
        for name in sorted(self.extra_layers):
            summary[f"extra:{name}"] = self.extra_layers[name].provenance.kind.value
        if self.weather is not None and self.weather.provenance is not None:
            summary["weather"] = self.weather.provenance.kind.value
        if self.units:
            kinds = sorted(
                {u.provenance.kind.value for u in self.units if u.provenance is not None}
            )
            summary["units"] = ",".join(kinds) if kinds else "UNKNOWN"
        return summary

    def with_diagnostics(
        self, findings: Sequence[ValidationFinding]
    ) -> FirelineDataset:
        """Return a new frozen FirelineDataset with updated diagnostics."""
        return replace(self, diagnostics=tuple(findings))

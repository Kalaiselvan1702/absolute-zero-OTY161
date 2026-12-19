"""Structural validation and Phase 0 anomaly diagnostics for FirelineDataset."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as ndimage_label

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.layers import Layer2D, WATER_LANDCOVER_CODE
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import REQUIRED_WEATHER_COLUMNS

# Expected numeric range constraints for canonical layers (when present).
_FLOAT_RANGE_SPECS: dict[str, tuple[float | None, float | None]] = {
    "slope_deg": (0.0, 90.0),
    "aspect_deg": (0.0, 360.0),
    "fuel_load_kg_m2": (0.0, None),
    "fuel_moisture_pct": (0.0, 100.0),
    "canopy_cover_fraction": (0.0, 1.0),
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
}

_WEATHER_NUMERIC_COLUMNS: tuple[str, ...] = (
    "step",
    "elapsed_minutes",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "wind_direction_from_deg",
    "precipitation_mm_per_10min",
)


def _validate_layer(
    name: str,
    layer: Layer2D,
    expected_shape: tuple[int, int],
    findings: list[ValidationFinding],
) -> None:
    if layer.shape != expected_shape:
        findings.append(
            ValidationFinding(
                code="LAYER_SHAPE_MISMATCH",
                severity=FindingSeverity.ERROR,
                component="layers",
                message=(
                    f"Layer {name!r} has shape {layer.shape}, expected {expected_shape}."
                ),
                details={"layer": name, "actual_shape": layer.shape, "expected_shape": expected_shape},
            )
        )
        return

    arr = layer.data
    mask = layer.valid_mask
    if mask is not None:
        valid_arr = arr[mask]
        if layer.has_nodata:
            findings.append(
                ValidationFinding(
                    code="LAYER_PARTIAL_COVERAGE",
                    severity=FindingSeverity.WARNING,
                    component="layers",
                    message=(
                        f"Layer {name!r} has partial valid coverage: "
                        f"{layer.coverage_pct:.2f}% valid, {layer.nodata_pct:.2f}% nodata."
                    ),
                    details={
                        "layer": name,
                        "coverage_pct": round(layer.coverage_pct, 4),
                        "nodata_pct": round(layer.nodata_pct, 4),
                        "valid_cells": int(mask.sum()),
                        "total_cells": int(mask.size),
                    },
                )
            )
    else:
        valid_arr = arr

    if np.issubdtype(arr.dtype, np.number) and valid_arr.size > 0 and not np.isfinite(valid_arr).all():
        bad_count = int((~np.isfinite(valid_arr)).sum())
        findings.append(
            ValidationFinding(
                code="LAYER_NON_FINITE_VALUES",
                severity=FindingSeverity.ERROR,
                component="layers",
                message=f"Layer {name!r} contains {bad_count} non-finite value(s).",
                details={"layer": name, "non_finite_count": bad_count},
            )
        )
        return

    if valid_arr.size == 0:
        return

    if name == "landcover_code":
        if not np.issubdtype(arr.dtype, np.integer):
            findings.append(
                ValidationFinding(
                    code="LAYER_DTYPE_INVALID",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message=f"Layer 'landcover_code' must be integer dtype, got {arr.dtype}.",
                    details={"layer": name, "dtype": str(arr.dtype)},
                )
            )
        elif (valid_arr < 0).any():
            findings.append(
                ValidationFinding(
                    code="LAYER_VALUE_OUT_OF_RANGE",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message="Layer 'landcover_code' contains negative class codes.",
                    details={"layer": name, "min": int(valid_arr.min())},
                )
            )
        return

    if name == "burnable_mask":
        if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_)):
            findings.append(
                ValidationFinding(
                    code="LAYER_DTYPE_INVALID",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message=f"Layer 'burnable_mask' must be integer/bool dtype, got {arr.dtype}.",
                    details={"layer": name, "dtype": str(arr.dtype)},
                )
            )
        else:
            unique_vals = sorted(int(v) for v in np.unique(valid_arr))
            if not set(unique_vals).issubset({0, 1}):
                findings.append(
                    ValidationFinding(
                        code="LAYER_VALUE_OUT_OF_RANGE",
                        severity=FindingSeverity.ERROR,
                        component="layers",
                        message=f"Layer 'burnable_mask' must contain only 0/1, got {unique_vals}.",
                        details={"layer": name, "unique_values": unique_vals},
                    )
                )
        return

    if name in _FLOAT_RANGE_SPECS:
        if not np.issubdtype(arr.dtype, np.floating):
            findings.append(
                ValidationFinding(
                    code="LAYER_DTYPE_INVALID",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message=f"Layer {name!r} must have floating dtype, got {arr.dtype}.",
                    details={"layer": name, "dtype": str(arr.dtype)},
                )
            )
            return
        lo, hi = _FLOAT_RANGE_SPECS[name]
        arr_min = float(valid_arr.min())
        arr_max = float(valid_arr.max())
        if lo is not None and arr_min < lo:
            findings.append(
                ValidationFinding(
                    code="LAYER_VALUE_OUT_OF_RANGE",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message=f"Layer {name!r} min {arr_min} is below allowed minimum {lo}.",
                    details={"layer": name, "min": arr_min, "allowed_min": lo},
                )
            )
        if hi is not None and arr_max > hi:
            findings.append(
                ValidationFinding(
                    code="LAYER_VALUE_OUT_OF_RANGE",
                    severity=FindingSeverity.ERROR,
                    component="layers",
                    message=f"Layer {name!r} max {arr_max} exceeds allowed maximum {hi}.",
                    details={"layer": name, "max": arr_max, "allowed_max": hi},
                )
            )


def _validate_weather(
    dataset: FirelineDataset,
    *,
    strict_weather_horizon: bool,
    findings: list[ValidationFinding],
) -> None:
    weather = dataset.weather
    if weather is None:
        return

    df = weather.records
    missing_cols = [c for c in REQUIRED_WEATHER_COLUMNS if c not in df.columns]
    if missing_cols:
        findings.append(
            ValidationFinding(
                code="WEATHER_MISSING_COLUMNS",
                severity=FindingSeverity.ERROR,
                component="weather",
                message=f"Weather table is missing required columns: {missing_cols}.",
                details={"missing_columns": missing_cols},
            )
        )
        return

    if df.empty:
        findings.append(
            ValidationFinding(
                code="WEATHER_EMPTY",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="Weather time series contains zero rows.",
            )
        )
        return

    # Check numeric finiteness and nulls.
    for col in _WEATHER_NUMERIC_COLUMNS:
        series = df[col]
        if series.isna().any():
            findings.append(
                ValidationFinding(
                    code="WEATHER_MISSING_VALUES",
                    severity=FindingSeverity.ERROR,
                    component="weather",
                    message=f"Weather column {col!r} contains {int(series.isna().sum())} missing value(s).",
                    details={"column": col, "null_count": int(series.isna().sum())},
                )
            )
            return
        vals = series.to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            findings.append(
                ValidationFinding(
                    code="WEATHER_NON_FINITE_VALUES",
                    severity=FindingSeverity.ERROR,
                    component="weather",
                    message=f"Weather column {col!r} contains non-finite values.",
                    details={"column": col},
                )
            )
            return

    if df["provenance"].isna().any() or (df["provenance"].astype(str).str.strip() == "").any():
        findings.append(
            ValidationFinding(
                code="WEATHER_MISSING_PROVENANCE",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="Weather table contains blank or missing provenance entries.",
            )
        )

    steps = df["step"].to_numpy()
    if not np.issubdtype(steps.dtype, np.integer):
        findings.append(
            ValidationFinding(
                code="WEATHER_STEP_DTYPE_INVALID",
                severity=FindingSeverity.ERROR,
                component="weather",
                message=f"Weather 'step' column must be integer dtype, got {steps.dtype}.",
            )
        )
    else:
        expected_steps = np.arange(len(df), dtype=np.int64)
        if not np.array_equal(steps.astype(np.int64), expected_steps):
            findings.append(
                ValidationFinding(
                    code="WEATHER_CHRONOLOGY_INVALID",
                    severity=FindingSeverity.ERROR,
                    component="weather",
                    message=(
                        "Weather 'step' values must be strictly sequential integers "
                        f"0..{len(df) - 1}."
                    ),
                    details={"actual_first": int(steps[0]), "actual_last": int(steps[-1])},
                )
            )
        else:
            expected_elapsed = expected_steps * weather.step_minutes
            actual_elapsed = df["elapsed_minutes"].to_numpy(dtype=np.int64)
            if not np.array_equal(actual_elapsed, expected_elapsed):
                findings.append(
                    ValidationFinding(
                        code="WEATHER_ELAPSED_MISMATCH",
                        severity=FindingSeverity.ERROR,
                        component="weather",
                        message=(
                            "Weather 'elapsed_minutes' does not match interval-start "
                            f"step * {weather.step_minutes} minutes."
                        ),
                    )
                )

    if strict_weather_horizon:
        if (
            weather.num_steps != dataset.grid.horizon_steps
            or weather.horizon_minutes != dataset.grid.horizon_minutes
        ):
            findings.append(
                ValidationFinding(
                    code="WEATHER_HORIZON_MISMATCH",
                    severity=FindingSeverity.ERROR,
                    component="weather",
                    message=(
                        f"Weather horizon ({weather.num_steps} steps, {weather.horizon_minutes} min) "
                        f"does not match grid horizon ({dataset.grid.horizon_steps} steps, "
                        f"{dataset.grid.horizon_minutes} min)."
                    ),
                    details={
                        "weather_steps": weather.num_steps,
                        "weather_horizon_minutes": weather.horizon_minutes,
                        "grid_steps": dataset.grid.horizon_steps,
                        "grid_horizon_minutes": dataset.grid.horizon_minutes,
                    },
                )
            )

    # Physical range checks.
    rh = df["relative_humidity_pct"].to_numpy(dtype=np.float64)
    if (rh < 0.0).any() or (rh > 100.0).any():
        findings.append(
            ValidationFinding(
                code="WEATHER_VALUE_OUT_OF_RANGE",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="relative_humidity_pct must be within [0, 100].",
                details={"min": float(rh.min()), "max": float(rh.max())},
            )
        )
    ws = df["wind_speed_m_s"].to_numpy(dtype=np.float64)
    if (ws < 0.0).any():
        findings.append(
            ValidationFinding(
                code="WEATHER_VALUE_OUT_OF_RANGE",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="wind_speed_m_s must be >= 0.",
                details={"min": float(ws.min())},
            )
        )
    wdir = df["wind_direction_from_deg"].to_numpy(dtype=np.float64)
    if (wdir < 0.0).any() or (wdir > 360.0).any():
        findings.append(
            ValidationFinding(
                code="WEATHER_VALUE_OUT_OF_RANGE",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="wind_direction_from_deg must be within [0, 360].",
                details={"min": float(wdir.min()), "max": float(wdir.max())},
            )
        )
    precip = df["precipitation_mm_per_10min"].to_numpy(dtype=np.float64)
    if (precip < 0.0).any():
        findings.append(
            ValidationFinding(
                code="WEATHER_VALUE_OUT_OF_RANGE",
                severity=FindingSeverity.ERROR,
                component="weather",
                message="precipitation_mm_per_10min must be >= 0.",
                details={"min": float(precip.min())},
            )
        )


def _validate_units(
    dataset: FirelineDataset,
    findings: list[ValidationFinding],
) -> None:
    seen: set[str] = set()
    for unit in dataset.units:
        if unit.unit_id in seen:
            findings.append(
                ValidationFinding(
                    code="DUPLICATE_UNIT_ID",
                    severity=FindingSeverity.ERROR,
                    component="units",
                    message=f"Duplicate firefighting unit_id detected: {unit.unit_id!r}.",
                    details={"unit_id": unit.unit_id},
                )
            )
        seen.add(unit.unit_id)

        if not dataset.grid.in_bounds(unit.row, unit.col):
            findings.append(
                ValidationFinding(
                    code="UNIT_OUT_OF_BOUNDS",
                    severity=FindingSeverity.ERROR,
                    component="units",
                    message=(
                        f"Unit {unit.unit_id!r} position ({unit.row}, {unit.col}) "
                        f"is outside grid shape {dataset.grid.shape}."
                    ),
                    details={"unit_id": unit.unit_id, "row": unit.row, "col": unit.col},
                )
            )


def _validate_scenarios(
    dataset: FirelineDataset,
    findings: list[ValidationFinding],
) -> None:
    burnable = dataset.burnable_mask.data if dataset.burnable_mask is not None else None
    landcover = dataset.landcover_code.data if dataset.landcover_code is not None else None

    for scenario_id, scenario in dataset.scenarios.items():
        if scenario.weather_profile is None:
            findings.append(
                ValidationFinding(
                    code="SCENARIO_WEATHER_PROFILE_DEFAULTED",
                    severity=FindingSeverity.INFO,
                    component="scenarios",
                    message=(
                        f"Scenario {scenario_id!r} omits weather_profile; "
                        "dataset default weather series applies."
                    ),
                    details={"scenario_id": scenario_id},
                )
            )
        for idx, ig in enumerate(scenario.ignitions):
            if not dataset.grid.in_bounds(ig.row, ig.col):
                findings.append(
                    ValidationFinding(
                        code="IGNITION_OUT_OF_BOUNDS",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Scenario {scenario_id!r} ignition[{idx}] "
                            f"({ig.row}, {ig.col}) is outside grid shape {dataset.grid.shape}."
                        ),
                        details={
                            "scenario_id": scenario_id,
                            "ignition_index": idx,
                            "row": ig.row,
                            "col": ig.col,
                        },
                    )
                )
                continue
            if not (0 <= ig.step < dataset.grid.horizon_steps):
                findings.append(
                    ValidationFinding(
                        code="IGNITION_STEP_OUT_OF_RANGE",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Scenario {scenario_id!r} ignition[{idx}] step {ig.step} "
                            f"is outside [0, {dataset.grid.horizon_steps - 1}]."
                        ),
                        details={
                            "scenario_id": scenario_id,
                            "ignition_index": idx,
                            "step": ig.step,
                        },
                    )
                )
                continue
            if burnable is not None and burnable[ig.row, ig.col] == 0:
                lc_val = int(landcover[ig.row, ig.col]) if landcover is not None else None
                findings.append(
                    ValidationFinding(
                        code="SCENARIO_IGNITION_NON_BURNABLE",
                        severity=FindingSeverity.WARNING,
                        component="scenarios",
                        message=(
                            f"Raw scenario {scenario_id!r} ignition[{idx}] at "
                            f"({ig.row}, {ig.col}) lies on a non-burnable cell"
                            + (f" (landcover_code={lc_val})." if lc_val is not None else ".")
                            + " Strict rejection is the default simulation policy; raw scenario preserved."
                        ),
                        details={
                            "scenario_id": scenario_id,
                            "ignition_index": idx,
                            "row": ig.row,
                            "col": ig.col,
                            "step": ig.step,
                            "landcover_code": lc_val,
                        },
                    )
                )

    for scenario_id, scenario in dataset.demonstration_scenarios.items():
        if not scenario.is_demonstration_variant:
            findings.append(
                ValidationFinding(
                    code="DEMO_SCENARIO_FLAG_MISSING",
                    severity=FindingSeverity.ERROR,
                    component="scenarios",
                    message=(
                        f"Demonstration scenario {scenario_id!r} must have "
                        "is_demonstration_variant=True."
                    ),
                    details={"scenario_id": scenario_id},
                )
            )
        for idx, ig in enumerate(scenario.ignitions):
            if not dataset.grid.in_bounds(ig.row, ig.col):
                findings.append(
                    ValidationFinding(
                        code="IGNITION_OUT_OF_BOUNDS",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Demo scenario {scenario_id!r} ignition[{idx}] "
                            f"({ig.row}, {ig.col}) is outside grid shape {dataset.grid.shape}."
                        ),
                        details={"scenario_id": scenario_id, "ignition_index": idx},
                    )
                )
            elif not (0 <= ig.step < dataset.grid.horizon_steps):
                findings.append(
                    ValidationFinding(
                        code="IGNITION_STEP_OUT_OF_RANGE",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Demo scenario {scenario_id!r} ignition[{idx}] step "
                            f"{ig.step} is outside [0, {dataset.grid.horizon_steps - 1}]."
                        ),
                        details={"scenario_id": scenario_id, "ignition_index": idx},
                    )
                )
            elif burnable is not None and burnable[ig.row, ig.col] == 0:
                findings.append(
                    ValidationFinding(
                        code="DEMO_SCENARIO_IGNITION_NON_BURNABLE",
                        severity=FindingSeverity.ERROR,
                        component="scenarios",
                        message=(
                            f"Demo scenario {scenario_id!r} ignition[{idx}] at "
                            f"({ig.row}, {ig.col}) must lie on a burnable cell."
                        ),
                        details={"scenario_id": scenario_id, "ignition_index": idx},
                    )
                )


def _diagnose_aspect_sign(
    dataset: FirelineDataset,
    findings: list[ValidationFinding],
) -> None:
    if dataset.elevation_m is None or dataset.aspect_deg is None:
        return
    if dataset.elevation_m.shape != dataset.grid.shape:
        return
    if dataset.aspect_deg.shape != dataset.grid.shape:
        return

    el = dataset.elevation_m.data.astype(np.float64, copy=True)
    if dataset.elevation_m.valid_mask is not None:
        el[~dataset.elevation_m.valid_mask] = np.nan
    raw_aspect = dataset.aspect_deg.data.astype(np.float64, copy=True)
    if dataset.aspect_deg.valid_mask is not None:
        raw_aspect[~dataset.aspect_deg.valid_mask] = np.nan

    dx = abs(dataset.grid.transform[0])
    dy = abs(dataset.grid.transform[4])
    dzdy_south, dzdx = np.gradient(el, dy, dx)
    dzdy_north = -dzdy_south
    # Standard downslope aspect: steepest descent vector (-dzdx, -dzdy_north),
    # clockwise from true North (0=N, 90=E, 180=S, 270=W).
    std_downslope = (np.degrees(np.arctan2(-dzdx, -dzdy_north)) + 360.0) % 360.0

    valid_mask = np.isfinite(raw_aspect) & np.isfinite(std_downslope)
    if dataset.slope_deg is not None and dataset.slope_deg.shape == dataset.grid.shape:
        valid_mask &= np.isfinite(dataset.slope_deg.data) & (dataset.slope_deg.data > 1.0)
    if not valid_mask.any():
        return

    diff = np.abs(((raw_aspect[valid_mask] - std_downslope[valid_mask] + 180.0) % 360.0) - 180.0)
    mean_diff = float(diff.mean())
    max_diff = float(diff.max())
    if mean_diff > 15.0:
        findings.append(
            ValidationFinding(
                code="ASPECT_SIGN_MISMATCH",
                severity=FindingSeverity.WARNING,
                component="terrain",
                message=(
                    f"Raw aspect_deg diverges from standard downslope aspect by mean "
                    f"{mean_diff:.2f}° (max {max_diff:.2f}°). Raw layer preserved; "
                    "physics propagation must derive directional slope directly from elevation_m."
                ),
                details={
                    "mean_abs_diff_deg": round(mean_diff, 4),
                    "max_abs_diff_deg": round(max_diff, 4),
                    "evaluated_cells": int(valid_mask.sum()),
                },
            )
        )


def _diagnose_water_corridor_and_units(
    dataset: FirelineDataset,
    findings: list[ValidationFinding],
) -> None:
    burnable = dataset.burnable_mask.data if dataset.burnable_mask is not None else None
    landcover = dataset.landcover_code.data if dataset.landcover_code is not None else None

    if landcover is not None and landcover.shape == dataset.grid.shape:
        non_water = landcover != WATER_LANDCOVER_CODE
        struct8 = np.ones((3, 3), dtype=int)
        comp_labels, num_comp = ndimage_label(non_water, structure=struct8)
        if num_comp > 1:
            comp_sizes = {
                int(cid): int((comp_labels == cid).sum())
                for cid in range(1, num_comp + 1)
            }
            unit_components = {
                u.unit_id: int(comp_labels[u.row, u.col])
                for u in dataset.units
                if dataset.grid.in_bounds(u.row, u.col)
            }
            ignition_components: dict[str, list[dict[str, int]]] = {}
            for sid, sc in dataset.scenarios.items():
                entries: list[dict[str, int]] = []
                for ig in sc.ignitions:
                    if dataset.grid.in_bounds(ig.row, ig.col):
                        entries.append(
                            {
                                "row": ig.row,
                                "col": ig.col,
                                "component": int(comp_labels[ig.row, ig.col]),
                            }
                        )
                ignition_components[sid] = entries

            findings.append(
                ValidationFinding(
                    code="WATER_CORRIDOR_PARTITION",
                    severity=FindingSeverity.WARNING,
                    component="traversability",
                    message=(
                        f"Water cells (code={WATER_LANDCOVER_CODE}) partition non-water "
                        f"terrain into {num_comp} disconnected 8-connected components "
                        f"(sizes={list(comp_sizes.values())}). Agent traversability must be "
                        "configured separately from fire burnability."
                    ),
                    details={
                        "num_components": int(num_comp),
                        "component_sizes": comp_sizes,
                        "water_cell_count": int((~non_water).sum()),
                        "unit_components": unit_components,
                        "ignition_components": ignition_components,
                    },
                )
            )

    if burnable is not None and burnable.shape == dataset.grid.shape:
        for unit in dataset.units:
            if (
                dataset.grid.in_bounds(unit.row, unit.col)
                and burnable[unit.row, unit.col] == 0
            ):
                lc_val = (
                    int(landcover[unit.row, unit.col])
                    if landcover is not None and landcover.shape == dataset.grid.shape
                    else None
                )
                findings.append(
                    ValidationFinding(
                        code="UNIT_ON_NON_BURNABLE_LANDCOVER",
                        severity=FindingSeverity.INFO,
                        component="traversability",
                        message=(
                            f"Unit {unit.unit_id!r} starts on non-burnable cell "
                            f"({unit.row}, {unit.col})"
                            + (f" (landcover_code={lc_val})." if lc_val is not None else ".")
                            + " Burnability and agent traversability remain decoupled."
                        ),
                        details={
                            "unit_id": unit.unit_id,
                            "row": unit.row,
                            "col": unit.col,
                            "landcover_code": lc_val,
                        },
                    )
                )


def _diagnose_non_burnable_noise(
    dataset: FirelineDataset,
    findings: list[ValidationFinding],
) -> None:
    if dataset.burnable_mask is None or dataset.burnable_mask.shape != dataset.grid.shape:
        return
    nb = dataset.burnable_mask.data == 0
    nb_total = int(nb.sum())
    if nb_total == 0:
        return

    if (
        dataset.fuel_load_kg_m2 is not None
        and dataset.fuel_load_kg_m2.shape == dataset.grid.shape
        and dataset.fuel_load_kg_m2.is_finite
    ):
        fuel = dataset.fuel_load_kg_m2.data
        bad = (fuel > 0) & nb
        count = int(bad.sum())
        if count > 0:
            findings.append(
                ValidationFinding(
                    code="NON_BURNABLE_FUEL_NOISE",
                    severity=FindingSeverity.WARNING,
                    component="fuel",
                    message=(
                        f"{count}/{nb_total} non-burnable cells contain non-zero raw "
                        f"fuel_load_kg_m2 (max={float(fuel[nb].max()):.4f} kg/m²). "
                        "Raw array preserved; use dataset.effective_fuel_load() for authoritative masking."
                    ),
                    details={
                        "affected_cells": count,
                        "non_burnable_cells": nb_total,
                        "max_value": float(fuel[nb].max()),
                    },
                )
            )

    if (
        dataset.canopy_cover_fraction is not None
        and dataset.canopy_cover_fraction.shape == dataset.grid.shape
        and dataset.canopy_cover_fraction.is_finite
    ):
        canopy = dataset.canopy_cover_fraction.data
        bad = (canopy > 0) & nb
        count = int(bad.sum())
        if count > 0:
            findings.append(
                ValidationFinding(
                    code="NON_BURNABLE_CANOPY_NOISE",
                    severity=FindingSeverity.WARNING,
                    component="fuel",
                    message=(
                        f"{count}/{nb_total} non-burnable cells contain non-zero raw "
                        f"canopy_cover_fraction (max={float(canopy[nb].max()):.4f}). "
                        "Raw array preserved; burnable_mask remains authoritative."
                    ),
                    details={
                        "affected_cells": count,
                        "non_burnable_cells": nb_total,
                        "max_value": float(canopy[nb].max()),
                    },
                )
            )


def validate_dataset(
    dataset: FirelineDataset,
    *,
    strict_weather_horizon: bool = True,
    raise_on_error: bool = True,
) -> tuple[ValidationFinding, ...]:
    """Run fatal structural checks and non-fatal Phase 0 anomaly diagnostics.

    Raises DatasetValidationError if any ERROR-severity findings are detected
    and raise_on_error is True.
    """
    findings: list[ValidationFinding] = []
    expected_shape = dataset.grid.shape

    for name, layer in dataset.layers.items():
        _validate_layer(name, layer, expected_shape, findings)
    for name, layer in dataset.extra_layers.items():
        _validate_layer(name, layer, expected_shape, findings)

    _validate_weather(
        dataset, strict_weather_horizon=strict_weather_horizon, findings=findings
    )
    _validate_units(dataset, findings)
    _validate_scenarios(dataset, findings)

    # Non-fatal Phase 0 anomaly diagnostics (never mutate raw data).
    _diagnose_aspect_sign(dataset, findings)
    _diagnose_water_corridor_and_units(dataset, findings)
    _diagnose_non_burnable_noise(dataset, findings)

    errors = tuple(f for f in findings if f.severity == FindingSeverity.ERROR)
    if errors and raise_on_error:
        summary = "; ".join(f"{e.code}: {e.message}" for e in errors)
        raise DatasetValidationError(
            f"Dataset {dataset.dataset_name!r} failed validation ({len(errors)} error(s)): {summary}",
            findings=tuple(findings),
        )
    return tuple(findings)

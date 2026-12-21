"""Provenance-safe builders and override utilities for controlled simulation scenarios.

Scientific integrity guarantees:
    1. Every controlled override or experimental surface explicitly refuses
       `ProvenanceKind.MEASURED` and `ProvenanceKind.DERIVED`.
    2. Original `FirelineDataset`, `Layer2D`, and `WeatherSeries` objects are
       never mutated in place; overrides create new datasets while recording
       parent source lineage.
    3. Overriding `elevation_m` automatically recomputes `slope_deg` and
       `aspect_deg` with the override provenance (`SYNTHETIC` or `ESTIMATED`) so
       measured-terrain derivatives never remain paired with a synthetic plane.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherSeries
from fireline.data.terrain import derive_slope_and_aspect

ALLOWED_OVERRIDE_PROVENANCE_KINDS: frozenset[ProvenanceKind] = frozenset(
    {ProvenanceKind.SYNTHETIC, ProvenanceKind.ESTIMATED}
)


def _assert_valid_override_kind(override_kind: ProvenanceKind, target: str) -> None:
    if not isinstance(override_kind, ProvenanceKind):
        raise TypeError(
            f"override_kind must be a ProvenanceKind, got {type(override_kind).__name__}"
        )
    if override_kind not in ALLOWED_OVERRIDE_PROVENANCE_KINDS:
        raise DatasetValidationError(
            f"Controlled override of {target!r} cannot use provenance kind "
            f"{override_kind.value!r}. Allowed kinds: "
            f"{sorted(k.value for k in ALLOWED_OVERRIDE_PROVENANCE_KINDS)}.",
            findings=(
                ValidationFinding(
                    code="CONTROLLED_OVERRIDE_INVALID_PROVENANCE",
                    severity=FindingSeverity.ERROR,
                    component="controlled_scenarios",
                    message=(
                        f"Refused to tag controlled scenario override for {target!r} as "
                        f"{override_kind.value}. Controlled or fabricated surfaces must carry "
                        "SYNTHETIC or ESTIMATED provenance."
                    ),
                    details={"target": target, "rejected_kind": override_kind.value},
                ),
            ),
        )


def apply_controlled_layer_override(
    dataset: FirelineDataset,
    layer_name: str,
    new_data: np.ndarray,
    *,
    reason: str,
    override_kind: ProvenanceKind = ProvenanceKind.SYNTHETIC,
    units: str | None = None,
    is_categorical: bool | None = None,
    nodata_value: float | int | None = None,
    valid_mask: np.ndarray | None = None,
    recompute_terrain_derivatives: bool = True,
) -> FirelineDataset:
    """Return a new FirelineDataset with one layer safely replaced by a controlled override.

    Original dataset layers remain completely untouched. Refuses `MEASURED` or `DERIVED`.
    """
    _assert_valid_override_kind(override_kind, layer_name)
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty description of the controlled override")

    parent_layer = dataset.get_layer(layer_name)
    resolved_units = units or (parent_layer.units if parent_layer is not None else "unknown")
    resolved_cat = (
        bool(is_categorical)
        if is_categorical is not None
        else (parent_layer.is_categorical if parent_layer is not None else False)
    )
    resolved_nodata = (
        nodata_value
        if nodata_value is not None
        else (parent_layer.nodata_value if parent_layer is not None else None)
    )

    if parent_layer is not None:
        parent_desc = f"{parent_layer.provenance.kind.value}:{parent_layer.provenance.source_name}"
        parent_steps = parent_layer.provenance.processing_steps
        parent_src_id = parent_layer.provenance.source_identifier
        derived_from: tuple[str, ...] = (f"override_of:{layer_name}:{parent_layer.provenance.source_name}",)
    else:
        parent_desc = "none (new controlled layer)"
        parent_steps = ()
        parent_src_id = None
        derived_from = ()

    prov = LayerProvenance(
        kind=override_kind,
        source_name=f"Controlled override ({reason})",
        source_identifier=f"controlled_override:{layer_name}",
        units=resolved_units,
        native_resolution=f"{dataset.grid.cell_size_m:.0f} m (controlled scenario grid)",
        target_crs=dataset.grid.crs,
        target_resolution=f"{dataset.grid.cell_size_m:.1f} m x {dataset.grid.cell_size_m:.1f} m",
        resampling_method="none (controlled analytical surface)",
        processing_steps=(
            *parent_steps,
            f"controlled_override(target={layer_name}, parent={parent_desc}, reason={reason})",
        ),
        limitations=(
            f"Controlled experimental override of {layer_name} (parent={parent_desc}); "
            "NOT measured site data."
        ),
        uncertainty_note=f"Override provenance={override_kind.value}; parent_id={parent_src_id}.",
    )

    new_layer = Layer2D(
        name=layer_name,
        data=np.array(new_data, copy=True),
        units=resolved_units,
        provenance=prov,
        is_categorical=resolved_cat,
        nodata_value=resolved_nodata,
        derived_from=derived_from,
        valid_mask=np.array(valid_mask, dtype=bool, copy=True) if valid_mask is not None else None,
    )

    new_layers = dict(dataset.layers)
    new_extra = dict(dataset.extra_layers)
    if layer_name in new_extra and layer_name not in new_layers:
        new_extra[layer_name] = new_layer
    else:
        new_layers[layer_name] = new_layer

    override_records = list(dataset.metadata.get("controlled_overrides", []))
    override_records.append(
        {
            "target": layer_name,
            "override_kind": override_kind.value,
            "parent": parent_desc,
            "reason": reason,
        }
    )

    # Ensure slope/aspect are never left stale or tagged DERIVED from a previous MEASURED DEM.
    if layer_name == "elevation_m" and recompute_terrain_derivatives and (
        "slope_deg" in new_layers or "aspect_deg" in new_layers
    ):
        slope_lyr, aspect_lyr, _ = derive_slope_and_aspect(new_layer, dataset.grid)
        new_layers["slope_deg"] = slope_lyr
        new_layers["aspect_deg"] = aspect_lyr
        override_records.append(
            {
                "target": "slope_deg,aspect_deg",
                "override_kind": slope_lyr.provenance.kind.value,
                "parent": f"recomputed from overridden elevation_m ({override_kind.value})",
                "reason": f"Prevent stale measured DEM derivatives after overriding elevation_m ({reason})",
            }
        )

    new_meta = dict(dataset.metadata)
    new_meta["controlled_overrides"] = override_records
    new_meta["controlled_override_notes"] = override_records

    return FirelineDataset(
        dataset_name=f"{dataset.dataset_name} [controlled:{layer_name}]",
        dataset_status="CONTROLLED_EXPERIMENTAL_SCENARIO",
        grid=dataset.grid,
        layers=new_layers,
        weather=dataset.weather,
        units=dataset.units,
        scenarios=dataset.scenarios,
        demonstration_scenarios=dataset.demonstration_scenarios,
        extra_layers=new_extra,
        extra_tables=dataset.extra_tables,
        metadata=new_meta,
        diagnostics=dataset.diagnostics,
    )


def apply_controlled_weather_override(
    dataset: FirelineDataset,
    *,
    wind_speed_m_s: float | Sequence[float],
    wind_direction_from_deg: float | Sequence[float],
    reason: str,
    override_kind: ProvenanceKind = ProvenanceKind.SYNTHETIC,
    wind_reference_height_m: float | None = 10.0,
    wind_height_semantics: str = "10m_controlled_scenario_forcing",
    temperature_c: float = 24.0,
    relative_humidity_pct: float = 40.0,
    precipitation_mm_per_10min: float = 0.0,
    horizon_steps: int | None = None,
) -> FirelineDataset:
    """Return a new FirelineDataset with controlled weather forcing and explicit wind height."""
    _assert_valid_override_kind(override_kind, "weather")
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty description of the weather override")

    n_steps = int(horizon_steps if horizon_steps is not None else dataset.grid.horizon_steps)
    dt = int(dataset.grid.step_minutes)
    ws_arr = (
        np.full(n_steps, float(wind_speed_m_s), dtype=np.float64)
        if np.ndim(wind_speed_m_s) == 0
        else np.asarray(wind_speed_m_s, dtype=np.float64)
    )
    wd_arr = (
        np.full(n_steps, float(wind_direction_from_deg), dtype=np.float64)
        if np.ndim(wind_direction_from_deg) == 0
        else np.asarray(wind_direction_from_deg, dtype=np.float64)
    )
    if len(ws_arr) != n_steps or len(wd_arr) != n_steps:
        raise ValueError(
            f"Wind arrays must match n_steps={n_steps}, got lengths {len(ws_arr)} and {len(wd_arr)}"
        )

    parent_desc = (
        f"{dataset.weather.provenance.kind.value}:{dataset.weather.provenance.source_name}"
        if dataset.weather is not None and dataset.weather.provenance is not None
        else "none"
    )
    prov = LayerProvenance(
        kind=override_kind,
        source_name=f"Controlled weather override ({reason})",
        source_identifier="controlled_override:weather",
        units="C, %, m/s, deg_from, mm/10min",
        native_resolution=f"{dt} min",
        processing_steps=(f"controlled_weather_override(parent={parent_desc}, reason={reason})",),
        limitations=(
            f"Controlled synthetic/estimated weather override ({reason}); "
            "NOT measured meteorology."
        ),
    )
    df = pd.DataFrame(
        {
            "step": np.arange(n_steps, dtype=np.int64),
            "elapsed_minutes": np.arange(n_steps, dtype=np.int64) * dt,
            "temperature_c": float(temperature_c),
            "relative_humidity_pct": float(relative_humidity_pct),
            "wind_speed_m_s": ws_arr,
            "wind_direction_from_deg": wd_arr,
            "precipitation_mm_per_10min": float(precipitation_mm_per_10min),
            "provenance": f"CONTROLLED_OVERRIDE_{override_kind.value}",
        }
    )
    weather = WeatherSeries(
        records=df,
        step_minutes=dt,
        provenance=prov,
        wind_reference_height_m=wind_reference_height_m,
        wind_height_semantics=wind_height_semantics,
    )

    override_records = list(dataset.metadata.get("controlled_overrides", []))
    override_records.append(
        {
            "target": "weather",
            "override_kind": override_kind.value,
            "parent": parent_desc,
            "reason": reason,
        }
    )
    new_meta = dict(dataset.metadata)
    new_meta["controlled_overrides"] = override_records

    return replace(
        dataset,
        dataset_name=f"{dataset.dataset_name} [controlled:weather]",
        dataset_status="CONTROLLED_EXPERIMENTAL_SCENARIO",
        weather=weather,
        metadata=new_meta,
    )


def build_controlled_base_dataset(
    grid: GridSpec | None = None,
    *,
    dataset_name: str = "controlled_experimental_grid",
    elevation_m: float = 2000.0,
    fuel_load_kg_m2: float = 1.0,
    fuel_moisture_pct: float = 15.0,
    wind_speed_m_s: float = 0.0,
    wind_direction_from_deg: float = 0.0,
    wind_reference_height_m: float | None = 10.0,
    wind_height_semantics: str = "10m_controlled_scenario_forcing",
) -> FirelineDataset:
    """Build a purely SYNTHETIC controlled experimental dataset (never tagged MEASURED)."""
    g = grid or GridSpec(
        rows=25,
        cols=25,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=18,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, 2500.0),
    )

    def _syn_prov(units: str, role: str) -> LayerProvenance:
        return LayerProvenance(
            kind=ProvenanceKind.SYNTHETIC,
            source_name=f"controlled_experimental_fixture ({role})",
            source_identifier=f"controlled_fixture:{role}",
            units=units,
            native_resolution=f"{g.cell_size_m:.0f} m",
            target_crs=g.crs,
            target_resolution=f"{g.cell_size_m:.1f} m x {g.cell_size_m:.1f} m",
            limitations="Controlled analytical test fixture — NOT measured environmental data.",
        )

    elev_layer = Layer2D(
        name="elevation_m",
        data=np.full(g.shape, float(elevation_m), dtype=np.float32),
        units="m",
        provenance=_syn_prov("m", f"uniform_flat_{elevation_m:g}m"),
    )
    slope_layer, aspect_layer, _ = derive_slope_and_aspect(elev_layer, g)
    bm_layer = Layer2D(
        name="burnable_mask",
        data=np.ones(g.shape, dtype=np.uint8),
        units="binary {0,1}",
        provenance=_syn_prov("binary {0,1}", "uniform_burnable"),
        is_categorical=True,
    )
    fuel_layer = Layer2D(
        name="fuel_load_kg_m2",
        data=np.full(g.shape, float(fuel_load_kg_m2), dtype=np.float32),
        units="kg/m^2",
        provenance=_syn_prov("kg/m^2", f"uniform_fuel_{fuel_load_kg_m2:g}"),
    )
    moist_layer = Layer2D(
        name="fuel_moisture_pct",
        data=np.full(g.shape, float(fuel_moisture_pct), dtype=np.float32),
        units="percent",
        provenance=_syn_prov("percent", f"uniform_moisture_{fuel_moisture_pct:g}"),
    )

    n_steps = g.horizon_steps
    wdf = pd.DataFrame(
        {
            "step": np.arange(n_steps, dtype=np.int64),
            "elapsed_minutes": np.arange(n_steps, dtype=np.int64) * g.step_minutes,
            "temperature_c": 24.0,
            "relative_humidity_pct": 40.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_direction_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "CONTROLLED_SYNTHETIC_FIXTURE",
        }
    )
    weather = WeatherSeries(
        records=wdf,
        step_minutes=g.step_minutes,
        provenance=_syn_prov("C, %, m/s, deg_from, mm/10min", "uniform_weather"),
        wind_reference_height_m=wind_reference_height_m,
        wind_height_semantics=wind_height_semantics,
    )

    return FirelineDataset(
        dataset_name=dataset_name,
        dataset_status="CONTROLLED_EXPERIMENTAL_SCENARIO",
        grid=g,
        layers={
            "elevation_m": elev_layer,
            "slope_deg": slope_layer,
            "aspect_deg": aspect_layer,
            "burnable_mask": bm_layer,
            "fuel_load_kg_m2": fuel_layer,
            "fuel_moisture_pct": moist_layer,
        },
        weather=weather,
        metadata={
            "controlled_overrides": [
                {
                    "target": "all_layers,weather",
                    "override_kind": ProvenanceKind.SYNTHETIC.value,
                    "parent": "none (constructed from scratch)",
                    "reason": "Controlled analytical scenario baseline",
                }
            ]
        },
    )


def build_scenario_a_flat_zero_wind(grid: GridSpec | None = None) -> FirelineDataset:
    """Scenario A: Controlled flat terrain (2000 m), zero wind, uniform fuel/moisture."""
    return build_controlled_base_dataset(
        grid=grid,
        dataset_name="Scenario_A_Flat_Zero_Wind",
        elevation_m=2000.0,
        fuel_load_kg_m2=1.0,
        fuel_moisture_pct=15.0,
        wind_speed_m_s=0.0,
        wind_direction_from_deg=0.0,
    )


def build_scenario_b_cardinal_wind(
    wind_direction_from_deg: float,
    *,
    wind_speed_m_s: float = 6.0,
    grid: GridSpec | None = None,
) -> FirelineDataset:
    """Scenario B: Controlled flat terrain with cardinal wind forcing."""
    return build_controlled_base_dataset(
        grid=grid,
        dataset_name=f"Scenario_B_Wind_{wind_direction_from_deg:g}deg",
        elevation_m=2000.0,
        fuel_load_kg_m2=1.0,
        fuel_moisture_pct=15.0,
        wind_speed_m_s=wind_speed_m_s,
        wind_direction_from_deg=wind_direction_from_deg,
    )


def build_scenario_c_planar_slope(
    *,
    slope_deg: float = 15.0,
    downslope_aspect_deg: float = 180.0,
    grid: GridSpec | None = None,
) -> FirelineDataset:
    """Scenario C: Controlled planar slope rising opposite `downslope_aspect_deg`."""
    base = build_controlled_base_dataset(
        grid=grid,
        dataset_name=f"Scenario_C_Planar_Slope_{slope_deg:g}deg_Aspect_{downslope_aspect_deg:g}",
        wind_speed_m_s=0.0,
        wind_direction_from_deg=0.0,
    )
    g = base.grid
    tan_s = math.tan(math.radians(float(slope_deg)))
    # Downslope aspect theta_down -> upslope direction is opposite = (downslope + 180).
    uphill_rad = math.radians((float(downslope_aspect_deg) + 180.0) % 360.0)
    dz_dx = tan_s * math.sin(uphill_rad)
    dz_dy_north = tan_s * math.cos(uphill_rad)

    dx = abs(float(g.transform[0]))
    dy = abs(float(g.transform[4]))
    r_idx, c_idx = np.indices(g.shape)
    x = c_idx * dx
    y_north = (g.rows - 1 - r_idx) * dy
    elev = (2000.0 + dz_dx * x + dz_dy_north * y_north).astype(np.float32)

    return apply_controlled_layer_override(
        base,
        "elevation_m",
        elev,
        reason=f"Controlled {slope_deg:g}-deg planar slope (downslope aspect={downslope_aspect_deg:g} deg)",
        override_kind=ProvenanceKind.SYNTHETIC,
        recompute_terrain_derivatives=True,
    )


def build_scenario_d_fuel_moisture(
    *,
    fuel_load_kg_m2: float,
    fuel_moisture_pct: float,
    grid: GridSpec | None = None,
) -> FirelineDataset:
    """Scenario D: Controlled flat calm grid isolating fuel load & moisture effects."""
    return build_controlled_base_dataset(
        grid=grid,
        dataset_name=f"Scenario_D_Fuel_{fuel_load_kg_m2:g}_Moist_{fuel_moisture_pct:g}",
        elevation_m=2000.0,
        fuel_load_kg_m2=fuel_load_kg_m2,
        fuel_moisture_pct=fuel_moisture_pct,
        wind_speed_m_s=0.0,
        wind_direction_from_deg=0.0,
    )


def summarize_scenario_provenance(dataset: FirelineDataset) -> list[dict[str, Any]]:
    """Return structured per-input provenance audit rows for any scenario dataset."""
    rows: list[dict[str, Any]] = []
    for lname in sorted(dataset.layers):
        lyr = dataset.layers[lname]
        p = lyr.provenance
        rows.append(
            {
                "input_name": lname,
                "provenance_kind": p.kind.value,
                "source_name": p.source_name,
                "derived_from": list(lyr.derived_from),
                "is_override": lyr.provenance.source_identifier is not None
                and str(lyr.provenance.source_identifier).startswith("controlled_override:"),
                "units": lyr.units,
            }
        )
    if dataset.weather is not None:
        wp = dataset.weather.provenance
        rows.append(
            {
                "input_name": "weather",
                "provenance_kind": wp.kind.value if wp is not None else "UNKNOWN",
                "source_name": wp.source_name if wp is not None else "weather_series",
                "derived_from": [],
                "is_override": wp is not None
                and wp.source_identifier == "controlled_override:weather",
                "units": f"m/s @ {dataset.weather.wind_height_semantics}",
            }
        )
    else:
        rows.append(
            {
                "input_name": "weather",
                "provenance_kind": "MISSING",
                "source_name": "none",
                "derived_from": [],
                "is_override": False,
                "units": "n/a",
            }
        )
    return rows

"""Extensible dataset adapter protocol, registry, and SyntheticDevAdapter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from fireline.config import DatasetLoadConfig
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.scenarios import (
    IgnitionPolicy,
    IgnitionSpec,
    ScenarioEvent,
    ScenarioSpec,
)
from fireline.contracts.units import UnitSpec, UnitStatus
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherSeries
from fireline.data.validators import validate_dataset

_REQUIRED_SYNTHETIC_FILES: tuple[str, ...] = (
    "metadata.json",
    "fireline_dev_64x64.npz",
    "weather_timeseries.csv",
    "firefighting_units.csv",
    "scenarios.json",
)

# (units, is_categorical, nodata_value, derived_from, limitations)
_SYNTHETIC_LAYER_SPECS: dict[
    str, tuple[str, bool, float | int | None, tuple[str, ...], str]
] = {
    "elevation_m": (
        "m",
        False,
        -9999.0,
        (),
        "Synthetic surface elevation field; not measured Copernicus/DEM data.",
    ),
    "slope_deg": (
        "degrees",
        False,
        -9999.0,
        ("elevation_m",),
        "Derived from synthetic elevation_m; not measured terrain slope.",
    ),
    "aspect_deg": (
        "degrees",
        False,
        -9999.0,
        ("elevation_m",),
        "Derived from synthetic elevation_m using generator formula with known N-S sign mismatch; preserved raw.",
    ),
    "landcover_code": (
        "ESA WorldCover class code",
        True,
        0,
        (),
        "Synthetic categorical mosaic using ESA WorldCover vocabulary; not ESA observations.",
    ),
    "fuel_load_kg_m2": (
        "kg/m^2",
        False,
        -9999.0,
        ("landcover_code",),
        "Invented class-based fuel proxy with unmasked Gaussian noise on non-burnable cells.",
    ),
    "fuel_moisture_pct": (
        "percent",
        False,
        -9999.0,
        ("elevation_m", "landcover_code"),
        "Synthetic moisture parameter (100% on water); not field-measured moisture.",
    ),
    "canopy_cover_fraction": (
        "fraction [0-1]",
        False,
        -9999.0,
        ("landcover_code",),
        "Synthetic canopy proxy with unmasked noise on non-burnable cells.",
    ),
    "burnable_mask": (
        "binary {0,1}",
        True,
        None,
        ("landcover_code",),
        "Derived synthetic burnability mask (1=burnable; 50=Built-up and 80=Water set to 0).",
    ),
    "latitude": (
        "decimal degrees",
        False,
        None,
        (),
        "Cell-centre geographic anchor coordinates only; does not validate synthetic layers.",
    ),
    "longitude": (
        "decimal degrees",
        False,
        None,
        (),
        "Cell-centre geographic anchor coordinates only; does not validate synthetic layers.",
    ),
}


@runtime_checkable
class DatasetAdapter(Protocol):
    """Protocol implemented by all FIRELINE dataset adapters."""

    name: str

    def load(
        self,
        source_path: Path,
        config: DatasetLoadConfig | None = None,
    ) -> FirelineDataset: ...


class AdapterRegistry:
    """Registry mapping adapter identifiers to DatasetAdapter implementations."""

    def __init__(self) -> None:
        self._adapters: dict[str, DatasetAdapter] = {}

    def register(self, adapter: DatasetAdapter, *, overwrite: bool = False) -> None:
        if not adapter.name or not adapter.name.strip():
            raise ValueError("Adapter name must be a non-empty string")
        if adapter.name in self._adapters and not overwrite:
            raise ValueError(
                f"Adapter {adapter.name!r} is already registered. "
                "Pass overwrite=True to replace it."
            )
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> DatasetAdapter:
        if name not in self._adapters:
            available = ", ".join(self.list_adapters()) or "<none>"
            raise KeyError(
                f"Unknown dataset adapter {name!r}. Registered adapters: {available}"
            )
        return self._adapters[name]

    def list_adapters(self) -> list[str]:
        return sorted(self._adapters)

    def load(
        self,
        name: str,
        source_path: str | Path,
        config: DatasetLoadConfig | None = None,
    ) -> FirelineDataset:
        adapter = self.get(name)
        return adapter.load(Path(source_path), config=config)


class SyntheticDevAdapter:
    """Deterministic adapter for the bundled synthetic 64x64 development dataset.

    Preserves all raw files on disk and never silently synthesizes missing files.
    """

    name: str = "synthetic_dev"

    def load(
        self,
        source_path: Path,
        config: DatasetLoadConfig | None = None,
    ) -> FirelineDataset:
        cfg = config or DatasetLoadConfig()
        root = Path(source_path)

        if cfg.forbid_synthetic:
            raise DatasetValidationError(
                "SyntheticDevAdapter refused to load because config.forbid_synthetic=True.",
                findings=(
                    ValidationFinding(
                        code="SYNTHETIC_DATA_FORBIDDEN",
                        severity=FindingSeverity.ERROR,
                        component="adapter",
                        message=(
                            "Attempted to load a synthetic development dataset while "
                            "forbid_synthetic=True. Supply real data via a real-data adapter."
                        ),
                    ),
                ),
            )

        for filename in _REQUIRED_SYNTHETIC_FILES:
            candidate = root / filename
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Required dataset file missing: {candidate}. "
                    "SyntheticDevAdapter never silently invents missing input files."
                )

        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        grid_meta = metadata["grid"]
        grid = GridSpec(
            rows=int(grid_meta["rows"]),
            cols=int(grid_meta["cols"]),
            cell_size_m=float(grid_meta["cell_size_m"]),
            step_minutes=int(grid_meta["simulation_interval_minutes"]),
            horizon_steps=int(grid_meta["horizon_steps"]),
            crs=str(grid_meta["crs"]),
            transform=tuple(float(v) for v in grid_meta["transform"]),
        )

        # Load NPZ arrays strictly read-only into provenance-tagged Layer2D objects.
        layers: dict[str, Layer2D] = {}
        with np.load(root / "fireline_dev_64x64.npz") as npz:
            if "cell_size_m" in npz.files:
                npz_cell_m = float(npz["cell_size_m"].item())
                if abs(npz_cell_m - grid.cell_size_m) > 1e-6:
                    raise DatasetValidationError(
                        f"NPZ cell_size_m ({npz_cell_m}) disagrees with "
                        f"metadata.json ({grid.cell_size_m})."
                    )
            for layer_name, (
                units,
                is_cat,
                nodata,
                derived_from,
                limitations,
            ) in _SYNTHETIC_LAYER_SPECS.items():
                if layer_name not in npz.files:
                    raise KeyError(
                        f"Expected array {layer_name!r} missing from fireline_dev_64x64.npz"
                    )
                prov = LayerProvenance(
                    kind=ProvenanceKind.SYNTHETIC,
                    source_name="fireline_dev_64x64.npz",
                    units=units,
                    product_version="v0.1",
                    native_resolution=f"{grid.cell_size_m:.0f} m",
                    resampling_method="none (native synthetic grid)",
                    nodata_policy=f"nodata={nodata}" if nodata is not None else "none",
                    limitations=limitations,
                    uncertainty_note="Synthetic development data — not measured observations.",
                )
                layers[layer_name] = Layer2D(
                    name=layer_name,
                    data=npz[layer_name],
                    units=units,
                    provenance=prov,
                    is_categorical=is_cat,
                    nodata_value=nodata,
                    derived_from=derived_from,
                )

        # Load weather time series.
        weather_df = pd.read_csv(root / "weather_timeseries.csv")
        weather_prov = LayerProvenance(
            kind=ProvenanceKind.SYNTHETIC,
            source_name="weather_timeseries.csv",
            units="mixed (C, %, m/s, deg_from, mm/10min)",
            product_version="v0.1",
            native_resolution=f"{grid.step_minutes} min",
            limitations=str(metadata.get("weather_provenance", "Synthetic weather forcing.")),
            uncertainty_note=(
                "Interval-start forcing; wind_direction_from_deg is meteorological FROM. "
                "Wind reference height is unspecified in the synthetic CSV."
            ),
        )
        weather = WeatherSeries(
            records=weather_df,
            step_minutes=grid.step_minutes,
            provenance=weather_prov,
            wind_reference_height_m=None,
            wind_height_semantics="unspecified_synthetic_scenario",
        )

        # Load firefighting units.
        units_df = pd.read_csv(root / "firefighting_units.csv")
        unit_prov = LayerProvenance(
            kind=ProvenanceKind.SYNTHETIC,
            source_name="firefighting_units.csv",
            units="m/s, capacity_units, units/min, min",
            product_version="v0.1",
            limitations=str(metadata.get("units_provenance", "Synthetic test-unit specs.")),
        )
        units: list[UnitSpec] = []
        for row in units_df.itertuples(index=False):
            units.append(
                UnitSpec(
                    unit_id=str(row.unit_id),
                    row=int(row.row),
                    col=int(row.col),
                    travel_speed_m_s=float(row.travel_speed_m_s),
                    suppression_capacity_units=float(row.suppression_capacity_units),
                    suppression_rate_units_per_min=float(row.suppression_rate_units_per_min),
                    cooldown_minutes=float(row.cooldown_minutes),
                    initial_status=UnitStatus(str(row.status)),
                    provenance=unit_prov,
                )
            )

        # Load raw scenarios untouched.
        raw_scenarios_json = json.loads((root / "scenarios.json").read_text(encoding="utf-8"))
        scenarios: dict[str, ScenarioSpec] = {}
        for entry in raw_scenarios_json.get("scenarios", []):
            sid = str(entry["scenario_id"])
            ignitions = tuple(
                IgnitionSpec(
                    row=int(ig["row"]),
                    col=int(ig["col"]),
                    step=int(ig["step"]),
                    intensity=float(ig.get("intensity", 1.0)),
                )
                for ig in entry.get("ignitions", [])
            )
            events = tuple(
                ScenarioEvent(
                    step=int(ev["step"]),
                    event_type=str(ev["type"]),
                    note=str(ev.get("note", "")),
                    payload={
                        k: v for k, v in ev.items() if k not in {"step", "type", "note"}
                    },
                )
                for ev in entry.get("events", [])
            )
            scenarios[sid] = ScenarioSpec(
                scenario_id=sid,
                description=str(entry.get("description", "")),
                ignitions=ignitions,
                weather_profile=entry.get("weather_profile"),
                overrides=dict(entry.get("overrides", {})),
                events=events,
                is_demonstration_variant=False,
                provenance_note="Loaded verbatim from synthetic scenarios.json.",
            )

        dataset = FirelineDataset(
            dataset_name=str(metadata.get("dataset_name", "FIRELINE Synthetic Dev Dataset")),
            dataset_status=str(metadata.get("status", "SYNTHETIC_DEVELOPMENT_DATASET")),
            grid=grid,
            layers=layers,
            weather=weather,
            units=tuple(units),
            scenarios=scenarios,
            metadata=metadata,
        )

        # Optionally attach separately documented corrected demo scenarios without
        # mutating raw scenarios.json or raw ScenarioSpec entries.
        demo_scenarios: dict[str, ScenarioSpec] = {}
        if cfg.include_corrected_demo_scenarios:
            for sid, sc in scenarios.items():
                has_non_burnable = any(
                    not dataset.validate_ignition(
                        ig, policy=IgnitionPolicy.STRICT_REJECT
                    )[0]
                    and dataset.grid.in_bounds(ig.row, ig.col)
                    and 0 <= ig.step < dataset.grid.horizon_steps
                    for ig in sc.ignitions
                )
                if has_non_burnable:
                    resolved: list[IgnitionSpec] = []
                    notes: list[str] = []
                    for idx, ig in enumerate(sc.ignitions):
                        ok, snapped, finding = dataset.validate_ignition(
                            ig, policy=IgnitionPolicy.SNAP_NEAREST_BURNABLE
                        )
                        if ok and snapped is not None:
                            resolved.append(snapped)
                            if finding is not None:
                                notes.append(
                                    f"ign[{idx}] shifted ({ig.row},{ig.col})->({snapped.row},{snapped.col})"
                                )
                    demo_id = f"{sid}_CORRECTED_DEMO"
                    demo_scenarios[demo_id] = ScenarioSpec(
                        scenario_id=demo_id,
                        description=(
                            f"Corrected demonstration variant of {sid} with non-burnable "
                            "ignition(s) relocated to nearest burnable cell."
                        ),
                        ignitions=tuple(resolved),
                        weather_profile=sc.weather_profile,
                        overrides=dict(sc.overrides),
                        events=sc.events,
                        is_demonstration_variant=True,
                        derived_from_scenario_id=sid,
                        provenance_note=(
                            "Separately documented demo variant (raw scenario untouched): "
                            + "; ".join(notes)
                        ),
                    )

        if demo_scenarios:
            dataset = FirelineDataset(
                dataset_name=dataset.dataset_name,
                dataset_status=dataset.dataset_status,
                grid=dataset.grid,
                layers=dataset.layers,
                weather=dataset.weather,
                units=dataset.units,
                scenarios=dataset.scenarios,
                demonstration_scenarios=demo_scenarios,
                extra_layers=dataset.extra_layers,
                extra_tables=dataset.extra_tables,
                metadata=dataset.metadata,
            )

        diagnostics = validate_dataset(
            dataset,
            strict_weather_horizon=cfg.strict_weather_horizon,
            raise_on_error=True,
        )
        return dataset.with_diagnostics(diagnostics)


def create_default_registry() -> AdapterRegistry:
    """Create an AdapterRegistry pre-populated with bundled adapters."""
    from fireline.data.real_adapter import RealGeospatialAdapter

    registry = AdapterRegistry()
    registry.register(SyntheticDevAdapter())
    registry.register(RealGeospatialAdapter())
    return registry

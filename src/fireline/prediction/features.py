"""Deterministic, provenance-aware environmental feature extraction.

Strictly extracts only genuinely available environmental inputs and documented
derivatives. Missing terrain, fuel, weather, temporal, or human-influence inputs
are reported transparently in FeatureCapabilityReport and never fabricated.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.layers import ESA_WORLDCOVER_2021_LABELS, Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.data.terrain import derive_slope_and_aspect
from fireline.prediction.contracts import (
    ExtractedFeatureBundle,
    FeatureCapabilityReport,
    FeatureDescriptor,
    FeatureDomain,
)

# Conservative land-cover heuristic flammability priors (used ONLY as documented
# fallback when fuel_load_kg_m2 is absent — never calibrated combustion metrics).
LANDCOVER_FLAMMABILITY_PRIOR: dict[int, float] = {
    10: 0.65,   # Tree cover
    20: 0.80,   # Shrubland
    30: 0.85,   # Grassland
    40: 0.45,   # Cropland
    50: 0.00,   # Built-up
    60: 0.15,   # Bare/sparse vegetation
    70: 0.00,   # Snow and ice
    80: 0.00,   # Permanent water
    90: 0.20,   # Herbaceous wetland
    95: 0.20,   # Mangroves
    100: 0.20,  # Moss and lichen
}

HUMAN_INFLUENCE_LAYER_SPECS: tuple[tuple[str, str], ...] = (
    ("distance_to_roads_m", "m"),
    ("settlement_proximity_m", "m"),
    ("infrastructure_proximity_m", "m"),
    ("human_activity_index", "index"),
)


def _layer_valid_mask(layer: Layer2D) -> np.ndarray:
    arr = layer.data
    finite = np.isfinite(arr) if np.issubdtype(arr.dtype, np.number) else np.ones(arr.shape, dtype=bool)
    if layer.valid_mask is not None:
        return layer.valid_mask & finite
    return finite


def _validate_dataset_inputs(
    dataset: FirelineDataset,
    *,
    forbid_synthetic: bool,
) -> None:
    shape = dataset.grid.shape
    if not dataset.grid.crs or not dataset.grid.crs.strip():
        raise DatasetValidationError("Dataset GridSpec has an empty CRS.")

    for lname in dataset.list_layers():
        lyr = dataset.get_layer(lname)
        if lyr is None:
            continue
        if lyr.shape != shape:
            raise DatasetValidationError(
                f"Layer {lname!r} shape {lyr.shape} does not match canonical grid {shape}."
            )
        if forbid_synthetic and lyr.provenance.is_synthetic:
            raise DatasetValidationError(
                f"Feature extraction refused synthetic layer {lname!r} under forbid_synthetic=True.",
                findings=(
                    ValidationFinding(
                        code="SYNTHETIC_DATA_FORBIDDEN",
                        severity=FindingSeverity.ERROR,
                        component="prediction.features",
                        message=f"Layer {lname!r} carries SYNTHETIC provenance.",
                    ),
                ),
            )

    if (
        forbid_synthetic
        and dataset.weather is not None
        and dataset.weather.provenance is not None
        and dataset.weather.provenance.is_synthetic
    ):
        raise DatasetValidationError(
            "Feature extraction refused synthetic WeatherSeries under forbid_synthetic=True.",
            findings=(
                ValidationFinding(
                    code="SYNTHETIC_DATA_FORBIDDEN",
                    severity=FindingSeverity.ERROR,
                    component="prediction.features",
                    message="WeatherSeries carries SYNTHETIC provenance.",
                ),
            ),
        )


def _resolve_weather_window(
    dataset: FirelineDataset,
    *,
    step: int,
    step_window: tuple[int, int] | None,
    observation_timestamp_utc: str | None,
) -> tuple[dict[str, float] | None, int | None, int | None, str | None, LayerProvenance | None, str]:
    """Extract weather scalar summary & UTC timestamp strictly within [0, s1]."""
    ts_iso: str | None = None
    if observation_timestamp_utc is not None:
        parsed = pd.to_datetime(observation_timestamp_utc, utc=True, errors="raise")
        ts_iso = parsed.isoformat()

    if dataset.weather is None:
        return None, None, None, ts_iso, None, "weather unavailable"

    df = dataset.weather.records
    n = dataset.weather.num_steps
    if n <= 0:
        return None, None, None, ts_iso, dataset.weather.provenance, "weather table empty"

    if step_window is not None:
        s0, s1 = int(step_window[0]), int(step_window[1])
        if s0 < 0 or s1 < s0:
            raise ValueError(f"Invalid step_window {step_window}; must satisfy 0 <= s0 <= s1.")
        sel = df.loc[(df["step"] >= s0) & (df["step"] <= s1)]
        if sel.empty:
            raise KeyError(f"No weather records found within step_window={step_window}.")
        ref_step = int(sel["step"].max())
        ref_elapsed = int(sel.loc[sel["step"] == ref_step, "elapsed_minutes"].iloc[0])
        temp_mode = f"causal window average over steps [{s0}, {s1}] ({len(sel)} step(s))"
    else:
        s_req = int(step)
        if s_req < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        sel = df.loc[df["step"] == s_req]
        if sel.empty:
            raise KeyError(f"Weather record for step {s_req} not found.")
        ref_step = int(sel["step"].iloc[0])
        ref_elapsed = int(sel["elapsed_minutes"].iloc[0])
        temp_mode = f"point-in-time interval-start step {ref_step}"

    if ts_iso is None and "timestamp_utc" in sel.columns:
        raw_ts = sel.loc[sel["step"] == ref_step, "timestamp_utc"].iloc[0]
        if pd.notna(raw_ts) and str(raw_ts).strip():
            ts_iso = pd.to_datetime(raw_ts, utc=True).isoformat()

    ws_vals = sel["wind_speed_m_s"].to_numpy(dtype=np.float64)
    wd_vals = sel["wind_direction_from_deg"].to_numpy(dtype=np.float64)
    # Circular vector mean via meteorological vector components to prevent 0/360 wraparound error.
    wd_rad = np.radians(wd_vals)
    u_mean = float(np.mean(-ws_vals * np.sin(wd_rad)))
    v_mean = float(np.mean(-ws_vals * np.cos(wd_rad)))
    if math.hypot(u_mean, v_mean) < 1e-12:
        wd_mean_deg = float(wd_vals[-1]) % 360.0
    else:
        wd_mean_deg = (math.degrees(math.atan2(-u_mean, -v_mean)) + 360.0) % 360.0

    summary = {
        "temperature_c": float(sel["temperature_c"].mean()),
        "relative_humidity_pct": float(sel["relative_humidity_pct"].mean()),
        "wind_speed_m_s": float(ws_vals.mean()),
        "wind_direction_from_deg": wd_mean_deg,
        "precipitation_mm_per_10min": float(sel["precipitation_mm_per_10min"].mean()),
    }
    return summary, ref_step, ref_elapsed, ts_iso, dataset.weather.provenance, temp_mode


def extract_environmental_features(
    dataset: FirelineDataset,
    *,
    step: int = 0,
    step_window: tuple[int, int] | None = None,
    observation_timestamp_utc: str | None = None,
    moisture_multiplier: float = 1.0,
    forbid_synthetic: bool = False,
    derive_missing_terrain: bool = True,
) -> ExtractedFeatureBundle:
    """Extract deterministic, spatially aligned features with complete provenance.

    Never invents missing layers, weather, timestamps, or human-influence maps.
    """
    if not math.isfinite(moisture_multiplier) or moisture_multiplier <= 0.0:
        raise ValueError(
            f"moisture_multiplier must be finite and > 0, got {moisture_multiplier}"
        )

    _validate_dataset_inputs(dataset, forbid_synthetic=forbid_synthetic)
    grid = dataset.grid
    shape = grid.shape
    spatial_res = f"{grid.cell_size_m:.1f} m x {grid.cell_size_m:.1f} m"

    features: dict[str, np.ndarray] = {}
    valid_masks: dict[str, np.ndarray] = {}
    descriptors: dict[str, FeatureDescriptor] = {}
    missing_features: dict[str, str] = {}
    warnings: list[str] = []

    def _add_feature(
        name: str,
        arr: np.ndarray,
        vmask: np.ndarray,
        desc: FeatureDescriptor,
    ) -> None:
        clean_mask = np.asarray(vmask, dtype=bool)
        if np.issubdtype(arr.dtype, np.number):
            clean_mask = clean_mask & np.isfinite(arr)
        out = np.where(clean_mask, arr.astype(np.float32), np.float32(np.nan))
        features[name] = out
        valid_masks[name] = clean_mask
        descriptors[name] = desc

    # --- 1. Terrain features ---
    elev_lyr = dataset.elevation_m
    derived_slope: Layer2D | None = None
    derived_aspect: Layer2D | None = None
    if elev_lyr is not None:
        _add_feature(
            "elevation_m",
            elev_lyr.data,
            _layer_valid_mask(elev_lyr),
            FeatureDescriptor(
                name="elevation_m",
                domain=FeatureDomain.TERRAIN,
                units=elev_lyr.units,
                source_name=elev_lyr.provenance.source_name,
                provenance=elev_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN propagated in valid_mask; never filled",
                transformation="identity",
            ),
        )
        if derive_missing_terrain:
            # Always compute consistent north-up derivatives for aspect_slope_drying_proxy
            # (keeps raw dataset.aspect_deg untouched while avoiding its Phase 0 N-S bug).
            derived_slope, derived_aspect, _ = derive_slope_and_aspect(elev_lyr, grid)
    else:
        missing_features["elevation_m"] = "elevation_m layer absent"

    slope_lyr = dataset.slope_deg if dataset.slope_deg is not None else derived_slope
    if slope_lyr is not None:
        _add_feature(
            "slope_deg",
            slope_lyr.data,
            _layer_valid_mask(slope_lyr),
            FeatureDescriptor(
                name="slope_deg",
                domain=FeatureDomain.TERRAIN,
                units=slope_lyr.units,
                source_name=slope_lyr.provenance.source_name,
                provenance=slope_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN stencil propagated from elevation",
                transformation="slope_deg from north-up DEM gradients"
                if dataset.slope_deg is None
                else "identity (dataset slope_deg)",
                is_fallback_or_derived=(dataset.slope_deg is None),
            ),
        )
    else:
        missing_features["slope_deg"] = "neither slope_deg nor elevation_m available"

    aspect_lyr = dataset.aspect_deg if dataset.aspect_deg is not None else derived_aspect
    if aspect_lyr is not None:
        _add_feature(
            "aspect_deg",
            aspect_lyr.data,
            _layer_valid_mask(aspect_lyr),
            FeatureDescriptor(
                name="aspect_deg",
                domain=FeatureDomain.TERRAIN,
                units=aspect_lyr.units,
                source_name=aspect_lyr.provenance.source_name,
                provenance=aspect_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN stencil propagated from elevation",
                transformation="downslope aspect (0=N, 90=E, 180=S, 270=W)"
                if dataset.aspect_deg is None
                else "identity (raw dataset aspect_deg)",
                is_fallback_or_derived=(dataset.aspect_deg is None),
            ),
        )
    else:
        missing_features["aspect_deg"] = "neither aspect_deg nor elevation_m available"

    if any(d.code == "ASPECT_SIGN_MISMATCH" for d in dataset.diagnostics):
        warnings.append(
            "Dataset carries Phase 0 synthetic aspect N-S sign defect; aspect_slope_drying_proxy "
            "recomputes consistent north-up derivatives from elevation_m without mutating raw aspect_deg."
        )

    if derived_slope is not None and derived_aspect is not None and elev_lyr is not None:
        s_valid = _layer_valid_mask(derived_slope) & _layer_valid_mask(derived_aspect)
        s_arr = np.where(s_valid, derived_slope.data.astype(np.float64), 0.0)
        a_arr = np.where(s_valid, derived_aspect.data.astype(np.float64), 0.0)
        # Uncalibrated topographic SSW orientation proxy (NOT solar position / radiative drying).
        proxy_raw = 0.5 + 0.5 * np.minimum(1.0, s_arr / 20.0) * np.cos(
            np.radians(a_arr - 202.5)
        )
        parent_prov = elev_lyr.provenance
        proxy_kind = (
            ProvenanceKind.SYNTHETIC
            if parent_prov.is_synthetic
            else ProvenanceKind.ESTIMATED
        )
        proxy_prov = LayerProvenance(
            kind=proxy_kind,
            source_name=f"Estimated topographic aspect-slope drying proxy from {parent_prov.source_name}",
            source_identifier=parent_prov.source_identifier,
            source_date=parent_prov.source_date,
            units="dimensionless [0-1]",
            native_crs=parent_prov.native_crs or grid.crs,
            native_resolution=parent_prov.native_resolution or spatial_res,
            target_crs=grid.crs,
            target_resolution=spatial_res,
            processing_steps=(
                *derived_aspect.provenance.processing_steps,
                "aspect_slope_drying_proxy(0.5 + 0.5*min(1, slope_deg/20)*cos(aspect_deg - 202.5 deg))",
            ),
            limitations=(
                "Uncalibrated topographic aspect-slope heuristic ONLY; does NOT compute solar position "
                "from latitude, date, or time, and does NOT measure solar irradiance or physical fuel drying."
            ),
        )
        _add_feature(
            "aspect_slope_drying_proxy",
            proxy_raw,
            s_valid,
            FeatureDescriptor(
                name="aspect_slope_drying_proxy",
                domain=FeatureDomain.TERRAIN,
                units="dimensionless [0-1]",
                source_name=proxy_prov.source_name,
                provenance=proxy_prov,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN where terrain derivative stencil invalid",
                transformation="0.5 + 0.5 * min(1, slope_deg/20) * cos(aspect_deg - 202.5 deg)",
                is_fallback_or_derived=True,
            ),
        )
    else:
        missing_features["aspect_slope_drying_proxy"] = "requires elevation_m"

    # --- 2. Vegetation & fuel features ---
    bm_lyr = dataset.burnable_mask
    burnable_bool: np.ndarray | None = None
    if bm_lyr is not None:
        bm_valid = _layer_valid_mask(bm_lyr)
        burnable_bool = bm_valid & (bm_lyr.data != 0)
        _add_feature(
            "burnable_mask",
            (bm_lyr.data != 0).astype(np.float32),
            bm_valid,
            FeatureDescriptor(
                name="burnable_mask",
                domain=FeatureDomain.VEGETATION_FUEL,
                units=bm_lyr.units,
                source_name=bm_lyr.provenance.source_name,
                provenance=bm_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="False on nodata cells",
                transformation="binary != 0",
            ),
        )
    else:
        missing_features["burnable_mask"] = "burnable_mask layer absent"

    lc_lyr = dataset.landcover_code
    if lc_lyr is not None:
        lc_valid = _layer_valid_mask(lc_lyr)
        _add_feature(
            "landcover_code",
            lc_lyr.data,
            lc_valid,
            FeatureDescriptor(
                name="landcover_code",
                domain=FeatureDomain.VEGETATION_FUEL,
                units=lc_lyr.units,
                source_name=lc_lyr.provenance.source_name,
                provenance=lc_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN on nodata cells",
                transformation="identity categorical class code",
            ),
        )
        prior_arr = np.zeros(shape, dtype=np.float32)
        lc_int = np.where(lc_valid, lc_lyr.data.astype(np.int64), -1)
        for code, pval in LANDCOVER_FLAMMABILITY_PRIOR.items():
            prior_arr[lc_int == code] = float(pval)
        unknown_codes = sorted(
            int(c)
            for c in np.unique(lc_int[lc_valid])
            if int(c) not in ESA_WORLDCOVER_2021_LABELS
        )
        if unknown_codes:
            warnings.append(
                f"Unknown landcover codes {unknown_codes} assigned conservative 0.0 prior."
            )
        prior_prov = LayerProvenance(
            kind=(
                ProvenanceKind.SYNTHETIC
                if lc_lyr.provenance.is_synthetic
                else ProvenanceKind.ESTIMATED
            ),
            source_name=f"Land-cover heuristic prior from {lc_lyr.provenance.source_name}",
            units="dimensionless [0-1]",
            native_crs=grid.crs,
            native_resolution=spatial_res,
            processing_steps=(
                *lc_lyr.provenance.processing_steps,
                "map_esa_worldcover_to_uncalibrated_flammability_prior",
            ),
            limitations=(
                "Heuristic categorical susceptibility prior ONLY; NOT measured fuel load or flammability."
            ),
        )
        _add_feature(
            "landcover_flammability_prior",
            prior_arr,
            lc_valid,
            FeatureDescriptor(
                name="landcover_flammability_prior",
                domain=FeatureDomain.VEGETATION_FUEL,
                units="dimensionless [0-1]",
                source_name=prior_prov.source_name,
                provenance=prior_prov,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="Unknown classes conservatively set to 0.0",
                transformation="categorical LUT prior (used as fallback only when fuel_load missing)",
                is_fallback_or_derived=True,
            ),
        )
    else:
        missing_features["landcover_code"] = "landcover_code layer absent"
        missing_features["landcover_flammability_prior"] = "requires landcover_code"

    fuel_lyr = dataset.fuel_load_kg_m2
    if fuel_lyr is not None:
        eff_fuel = dataset.effective_fuel_load()
        f_valid = _layer_valid_mask(fuel_lyr)
        _add_feature(
            "fuel_load_kg_m2",
            eff_fuel,
            f_valid,
            FeatureDescriptor(
                name="fuel_load_kg_m2",
                domain=FeatureDomain.VEGETATION_FUEL,
                units=fuel_lyr.units,
                source_name=fuel_lyr.provenance.source_name,
                provenance=fuel_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="masked to 0.0 on burnable_mask==0; NaN on invalid cells",
                transformation="effective_fuel_load (zeroed outside burnable_mask)",
            ),
        )
    else:
        missing_features["fuel_load_kg_m2"] = (
            "fuel_load_kg_m2 absent (never fabricated from WorldCover classes)"
        )

    moist_lyr = dataset.fuel_moisture_pct
    if moist_lyr is not None:
        m_valid = _layer_valid_mask(moist_lyr)
        m_data = np.clip(moist_lyr.data.astype(np.float32) * float(moisture_multiplier), 0.0, 100.0)
        m_prov = moist_lyr.provenance
        if abs(float(moisture_multiplier) - 1.0) > 1e-12:
            m_prov = replace(
                m_prov,
                kind=(
                    ProvenanceKind.SYNTHETIC
                    if m_prov.is_synthetic
                    else ProvenanceKind.ESTIMATED
                ),
                processing_steps=(
                    *m_prov.processing_steps,
                    f"in_memory_moisture_multiplier(x{moisture_multiplier:g})",
                ),
                limitations=(
                    f"{m_prov.limitations} In-memory moisture override x{moisture_multiplier:g} applied."
                ).strip(),
            )
            m_trans = f"clip(raw * {moisture_multiplier:g}, 0, 100)"
        else:
            m_trans = "clip(raw, 0, 100)"
        _add_feature(
            "fuel_moisture_pct",
            m_data,
            m_valid,
            FeatureDescriptor(
                name="fuel_moisture_pct",
                domain=FeatureDomain.VEGETATION_FUEL,
                units=moist_lyr.units,
                source_name=m_prov.source_name,
                provenance=m_prov,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="NaN on invalid cells",
                transformation=m_trans,
                is_fallback_or_derived=(abs(float(moisture_multiplier) - 1.0) > 1e-12),
            ),
        )
    else:
        missing_features["fuel_moisture_pct"] = (
            "fuel_moisture_pct absent (never fabricated from weather)"
        )

    canopy_lyr = dataset.canopy_cover_fraction
    if canopy_lyr is not None:
        c_valid = _layer_valid_mask(canopy_lyr)
        c_data = canopy_lyr.data.astype(np.float32, copy=True)
        if burnable_bool is not None:
            c_data = np.where(burnable_bool, c_data, np.float32(0.0))
        _add_feature(
            "canopy_cover_fraction",
            c_data,
            c_valid,
            FeatureDescriptor(
                name="canopy_cover_fraction",
                domain=FeatureDomain.VEGETATION_FUEL,
                units=canopy_lyr.units,
                source_name=canopy_lyr.provenance.source_name,
                provenance=canopy_lyr.provenance,
                spatial_resolution=spatial_res,
                temporal_resolution="static",
                missing_data_policy="masked to 0.0 on burnable_mask==0",
                transformation="masked by burnable_mask",
            ),
        )
    else:
        missing_features["canopy_cover_fraction"] = "canopy_cover_fraction absent"

    # --- 3. Weather features ---
    w_summary, ref_step, ref_elapsed, ts_iso, w_prov, w_temp_mode = _resolve_weather_window(
        dataset,
        step=step,
        step_window=step_window,
        observation_timestamp_utc=observation_timestamp_utc,
    )
    weather_spec_meta = (
        ("temperature_c", "deg C"),
        ("relative_humidity_pct", "percent"),
        ("wind_speed_m_s", "m/s"),
        ("wind_direction_from_deg", "degrees FROM north"),
        ("precipitation_mm_per_10min", "mm/10min"),
    )
    if w_summary is not None:
        wp = w_prov or LayerProvenance(
            kind=ProvenanceKind.UNKNOWN,
            source_name="weather_series",
            units="mixed",
        )
        w_res_str = wp.native_resolution or f"{grid.step_minutes} min"
        for wname, wunits in weather_spec_meta:
            val = float(w_summary[wname])
            if not math.isfinite(val):
                missing_features[wname] = "non-finite value in selected weather window"
                continue
            arr = np.full(shape, val, dtype=np.float32)
            _add_feature(
                wname,
                arr,
                np.ones(shape, dtype=bool),
                FeatureDescriptor(
                    name=wname,
                    domain=FeatureDomain.WEATHER,
                    units=wunits,
                    source_name=wp.source_name,
                    provenance=wp,
                    spatial_resolution=f"domain-uniform regional forcing on {spatial_res} grid",
                    temporal_resolution=w_res_str,
                    missing_data_policy="refuses non-finite weather; never zero-filled",
                    transformation=w_temp_mode,
                    is_dynamic=True,
                ),
            )
    else:
        for wname, _ in weather_spec_meta:
            missing_features[wname] = f"weather unavailable ({w_temp_mode})"

    # --- 4. Temporal features ---
    temporal_available = False
    if ts_iso is not None:
        temporal_available = True
        ts_dt = pd.to_datetime(ts_iso, utc=True)
        hod = float(ts_dt.hour) + float(ts_dt.minute) / 60.0
        doy = float(ts_dt.day_of_year)
        t_prov = LayerProvenance(
            kind=(w_prov.kind if w_prov is not None else ProvenanceKind.DERIVED),
            source_name="observation_timestamp_utc",
            units="UTC time features",
            source_date=ts_iso,
        )
        _add_feature(
            "hour_of_day_utc",
            np.full(shape, hod, dtype=np.float32),
            np.ones(shape, dtype=bool),
            FeatureDescriptor(
                name="hour_of_day_utc",
                domain=FeatureDomain.TEMPORAL,
                units="hours UTC [0-24)",
                source_name="timestamp_utc",
                provenance=t_prov,
                spatial_resolution="domain-uniform timestamp",
                temporal_resolution=f"{grid.step_minutes} min",
                missing_data_policy="omitted if no UTC timestamp provided",
                transformation="hour + minute/60 from UTC timestamp",
                is_dynamic=True,
            ),
        )
        _add_feature(
            "day_of_year",
            np.full(shape, doy, dtype=np.float32),
            np.ones(shape, dtype=bool),
            FeatureDescriptor(
                name="day_of_year",
                domain=FeatureDomain.TEMPORAL,
                units="day [1-366]",
                source_name="timestamp_utc",
                provenance=t_prov,
                spatial_resolution="domain-uniform timestamp",
                temporal_resolution="daily",
                missing_data_policy="omitted if no UTC timestamp provided",
                transformation="UTC calendar day_of_year",
                is_dynamic=True,
            ),
        )
    else:
        missing_features["hour_of_day_utc"] = "no UTC timestamp available in weather or argument"
        missing_features["day_of_year"] = "no UTC timestamp available in weather or argument"

    # --- 5. Human-influence features (strictly genuine supplied extra layers only) ---
    human_available = False
    for hname, hunits in HUMAN_INFLUENCE_LAYER_SPECS:
        h_lyr = dataset.get_layer(hname)
        if h_lyr is not None:
            human_available = True
            _add_feature(
                hname,
                h_lyr.data,
                _layer_valid_mask(h_lyr),
                FeatureDescriptor(
                    name=hname,
                    domain=FeatureDomain.HUMAN_INFLUENCE,
                    units=h_lyr.units or hunits,
                    source_name=h_lyr.provenance.source_name,
                    provenance=h_lyr.provenance,
                    spatial_resolution=spatial_res,
                    temporal_resolution="static",
                    missing_data_policy="NaN on nodata cells",
                    transformation="identity (supplied extra layer)",
                ),
            )
        else:
            missing_features[hname] = (
                "human-influence raster absent (never fabricated without genuine OSM/census source)"
            )

    cap = FeatureCapabilityReport(
        dataset_name=dataset.dataset_name,
        dataset_status=dataset.dataset_status,
        crs=grid.crs,
        grid_shape=shape,
        step_index=ref_step,
        step_window=step_window,
        elapsed_minutes=ref_elapsed,
        timestamp_utc=ts_iso,
        available_features=tuple(sorted(features)),
        missing_features=dict(sorted(missing_features.items())),
        human_influence_available=human_available,
        temporal_features_available=temporal_available,
        warnings=tuple(warnings),
    )

    return ExtractedFeatureBundle(
        dataset_name=dataset.dataset_name,
        dataset_status=dataset.dataset_status,
        grid=grid,
        features=features,
        valid_masks=valid_masks,
        descriptors=descriptors,
        capability_report=cap,
        burnable_mask=burnable_bool,
        step_index=ref_step,
        elapsed_minutes=ref_elapsed,
        timestamp_utc=ts_iso,
    )

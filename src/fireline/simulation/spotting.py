"""Physics-informed four-stage wildland firebrand spotting model (Phase 3).

Scientific & technical grounding:
    - NWCG Fire Behavior Field Reference Guide (PMS 437): Spotting fire behavior
      and Albini maximum spotting distance framework vs. probability of ignition
      (P_ig) separation.
    - Albini, F. A. (1979, 1981, 1983): Convective lofting from torching/active
      wildland combustion vs. downwind particle transport bounds. Because
      stand-level tree species, tree height, DBH, bark/firebrand particle size,
      and terminal fall velocity are unavailable in current FIRELINE datasets,
      this module implements an explicitly tagged, reduced-order Albini/NWCG-
      inspired heuristic parameterized for sensitivity analysis—NOT exact
      Albini (1979/1983) nomograms.
    - Schroeder / NWCG PMS 437 fine dead fuel moisture ignition concepts:
      receiving-bed ignition evaluated separately after landing from local
      moisture, fuel availability, landcover, and interval weather.
    - National Research Council Canada (NRCan / CNRC NR24-60/2021E): Wildfire
      firebrand generation -> transport -> landing -> ignition hazard cascade.

Architectural boundaries:
    - Separate mechanism from Phase 2 direct surface Moore-8 spread.
    - Water bodies (``WATER_LANDCOVER_CODE == 80``) remain strictly unignitable
      and block direct surface propagation; embers can cross continuous water
      only when independent transport distance, wind alignment, in-flight
      burnout/cooling, and receiving-fuel ignition checks all succeed.
    - Uses explicit world-unit distances (``cell_size_m``) and local Bresenham
      line geometry rather than fixed 2-cell / 3-cell rules.
    - Consumes deterministic step-local RNG streams; never touches global RNG
      or future weather intervals beyond ``environment.step``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import (
    BUILTUP_LANDCOVER_CODE,
    WATER_LANDCOVER_CODE,
)
from fireline.contracts.weather import WeatherStep, wind_from_deg_to_to_deg
from fireline.simulation.state import CellState

# WorldCover codes recognized by FIRELINE (2021 vocabulary + Phase 2 classes)
VALID_WORLDCOVER_CODES: frozenset[int] = frozenset(
    {10, 20, 30, 40, BUILTUP_LANDCOVER_CODE, 60, 70, WATER_LANDCOVER_CODE, 90, 95, 100}
)

# Default lofting/spotting propensity by WorldCover class (model-assumption heuristic;
# trees loft higher than shrubs, shrubs higher than grass/cropland; non-burnable = 0).
DEFAULT_SOURCE_VEGETATION_LOFTING: dict[int, float] = {
    10: 1.00,   # Tree cover (highest convective lofting / bark torching potential)
    20: 0.55,   # Shrubland
    30: 0.22,   # Grassland
    40: 0.20,   # Cropland
    90: 0.20,   # Herbaceous wetland (when marked burnable)
    95: 0.45,   # Mangroves (when marked burnable)
    100: 0.15,  # Moss and lichen (when marked burnable)
}

# Default receiving-fuel spotting ignition susceptibility multiplier by WorldCover class.
DEFAULT_TARGET_IGNITION_CLASS_FACTOR: dict[int, float] = {
    10: 0.85,
    20: 0.95,
    30: 1.00,   # Flashy dry grass litter ignites most readily when dry
    40: 0.90,
    90: 0.50,
    95: 0.45,
    100: 0.55,
}


@dataclass(frozen=True)
class SpottingParameters:
    """Explicitly parameterized reduced-order constants for firebrand spotting.

    None of these defaults represent field-calibrated Nilgiris ember observations;
    each parameter belongs to a bounded sensitivity range for open inspection.
    """

    # Stage A: Firebrand generation & intensity threshold
    heat_of_combustion_kj_per_kg: float = 18_000.0
    min_spotting_intensity_kw_per_m: float = 180.0
    reference_intensity_kw_per_m: float = 1_500.0
    reference_wind_speed_m_s: float = 8.0
    base_brands_per_cell_per_step: float = 1.6
    intensity_generation_exponent: float = 0.70
    wind_generation_exponent: float = 0.90
    max_brands_per_burning_cell: int = 12
    missing_vegetation_fallback_factor: float = 0.35
    reject_invalid_source_vegetation: bool = True

    # Stage B: Transport range (Albini/NWCG-inspired world-unit scaling), distance & angle spread
    distance_scale_m: float = 280.0
    distance_intensity_exponent: float = 0.35
    distance_wind_exponent: float = 0.85
    max_transport_distance_hard_cap_m: float = 4_000.0
    min_transport_distance_m: float = 85.0
    landing_distance_lognormal_median_frac: float = 0.38
    landing_distance_lognormal_sigma: float = 0.55
    plume_angular_dispersion_deg_at_ref_wind: float = 18.0
    terrain_elevation_slope_sensitivity: float = 0.30

    # Stage C: Flight burnout, water cooling & ambient humidity damping
    in_flight_burnout_rate_per_s: float = 0.0085
    water_crossing_cooling_rate_per_km: float = 0.55
    air_humidity_damping_coeff: float = 0.35

    # Stage D: Receiving-fuel ignition (Schroeder / PMS 437-inspired fine-fuel curve)
    base_ignition_probability: float = 0.65
    spotting_moisture_extinction_pct: float = 32.0
    ignition_moisture_exponent: float = 1.60
    precipitation_suppression_mm_per_step: float = 1.5
    max_ignition_probability: float = 0.95

    def __post_init__(self) -> None:
        positive_gt0 = (
            ("heat_of_combustion_kj_per_kg", self.heat_of_combustion_kj_per_kg),
            ("min_spotting_intensity_kw_per_m", self.min_spotting_intensity_kw_per_m),
            ("reference_intensity_kw_per_m", self.reference_intensity_kw_per_m),
            ("reference_wind_speed_m_s", self.reference_wind_speed_m_s),
            ("distance_scale_m", self.distance_scale_m),
            ("max_transport_distance_hard_cap_m", self.max_transport_distance_hard_cap_m),
            ("min_transport_distance_m", self.min_transport_distance_m),
            ("landing_distance_lognormal_sigma", self.landing_distance_lognormal_sigma),
            ("spotting_moisture_extinction_pct", self.spotting_moisture_extinction_pct),
            ("ignition_moisture_exponent", self.ignition_moisture_exponent),
            ("precipitation_suppression_mm_per_step", self.precipitation_suppression_mm_per_step),
        )
        for name, val in positive_gt0:
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val}")

        nonneg = (
            ("base_brands_per_cell_per_step", self.base_brands_per_cell_per_step),
            ("intensity_generation_exponent", self.intensity_generation_exponent),
            ("wind_generation_exponent", self.wind_generation_exponent),
            ("missing_vegetation_fallback_factor", self.missing_vegetation_fallback_factor),
            ("distance_intensity_exponent", self.distance_intensity_exponent),
            ("distance_wind_exponent", self.distance_wind_exponent),
            ("plume_angular_dispersion_deg_at_ref_wind", self.plume_angular_dispersion_deg_at_ref_wind),
            ("terrain_elevation_slope_sensitivity", self.terrain_elevation_slope_sensitivity),
            ("in_flight_burnout_rate_per_s", self.in_flight_burnout_rate_per_s),
            ("water_crossing_cooling_rate_per_km", self.water_crossing_cooling_rate_per_km),
            ("air_humidity_damping_coeff", self.air_humidity_damping_coeff),
        )
        for name, val in nonneg:
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")

        if not (0.0 < self.landing_distance_lognormal_median_frac < 1.0):
            raise ValueError(
                "landing_distance_lognormal_median_frac must be in (0, 1), "
                f"got {self.landing_distance_lognormal_median_frac}"
            )
        if not (0.0 <= self.base_ignition_probability <= 1.0):
            raise ValueError(
                f"base_ignition_probability must be in [0, 1], got {self.base_ignition_probability}"
            )
        if not (0.0 <= self.max_ignition_probability <= 1.0):
            raise ValueError(
                f"max_ignition_probability must be in [0, 1], got {self.max_ignition_probability}"
            )
        if self.max_brands_per_burning_cell < 0:
            raise ValueError(
                f"max_brands_per_burning_cell must be >= 0, got {self.max_brands_per_burning_cell}"
            )

    @staticmethod
    def uncertainty_ranges() -> dict[str, tuple[float, float]]:
        """Documented sensitivity bounds for uncertain reduced-order spotting parameters."""
        return {
            "base_brands_per_cell_per_step": (0.4, 3.2),
            "distance_scale_m": (140.0, 560.0),
            "water_crossing_cooling_rate_per_km": (0.15, 1.25),
            "base_ignition_probability": (0.30, 0.90),
            "spotting_moisture_extinction_pct": (22.0, 40.0),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "heat_of_combustion_kj_per_kg": self.heat_of_combustion_kj_per_kg,
            "min_spotting_intensity_kw_per_m": self.min_spotting_intensity_kw_per_m,
            "reference_intensity_kw_per_m": self.reference_intensity_kw_per_m,
            "reference_wind_speed_m_s": self.reference_wind_speed_m_s,
            "base_brands_per_cell_per_step": self.base_brands_per_cell_per_step,
            "intensity_generation_exponent": self.intensity_generation_exponent,
            "wind_generation_exponent": self.wind_generation_exponent,
            "max_brands_per_burning_cell": self.max_brands_per_burning_cell,
            "missing_vegetation_fallback_factor": self.missing_vegetation_fallback_factor,
            "reject_invalid_source_vegetation": self.reject_invalid_source_vegetation,
            "distance_scale_m": self.distance_scale_m,
            "distance_intensity_exponent": self.distance_intensity_exponent,
            "distance_wind_exponent": self.distance_wind_exponent,
            "max_transport_distance_hard_cap_m": self.max_transport_distance_hard_cap_m,
            "min_transport_distance_m": self.min_transport_distance_m,
            "landing_distance_lognormal_median_frac": self.landing_distance_lognormal_median_frac,
            "landing_distance_lognormal_sigma": self.landing_distance_lognormal_sigma,
            "plume_angular_dispersion_deg_at_ref_wind": self.plume_angular_dispersion_deg_at_ref_wind,
            "terrain_elevation_slope_sensitivity": self.terrain_elevation_slope_sensitivity,
            "in_flight_burnout_rate_per_s": self.in_flight_burnout_rate_per_s,
            "water_crossing_cooling_rate_per_km": self.water_crossing_cooling_rate_per_km,
            "air_humidity_damping_coeff": self.air_humidity_damping_coeff,
            "base_ignition_probability": self.base_ignition_probability,
            "spotting_moisture_extinction_pct": self.spotting_moisture_extinction_pct,
            "ignition_moisture_exponent": self.ignition_moisture_exponent,
            "precipitation_suppression_mm_per_step": self.precipitation_suppression_mm_per_step,
            "max_ignition_probability": self.max_ignition_probability,
        }


@dataclass(frozen=True)
class PathCrossingGeometry:
    """Actual world-unit barrier crossing geometry between source and landing cell."""

    euclidean_distance_m: float
    crossed_water_cells: int
    water_crossing_distance_m: float
    water_crossing: bool
    crossed_non_burnable_cells: int
    non_burnable_crossing: bool
    water_segments: int


@dataclass(frozen=True)
class SpottingAttemptRecord:
    """Structured audit record for a single firebrand transport/landing/ignition evaluation."""

    step: int
    elapsed_start_min: float
    source_cell: tuple[int, int]
    potential_landing_cell: tuple[int, int]
    source_to_target_distance_m: float
    max_spotting_distance_m: float
    wind_vector_drow_dcol: tuple[float, float]
    wind_speed_m_s: float
    water_crossing: bool
    water_gap_m: float
    non_burnable_crossing: bool
    available_source_inputs: dict[str, Any]
    source_intensity_kw_per_m: float
    estimated_transport_likelihood: float
    ember_viability: float
    landing_outcome: str
    ignition_probability: float
    ignition_outcome: str
    rejection_reason: str | None
    rng_event_id: str
    ignition_time_minutes: float | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "source_cell": list(self.source_cell),
            "potential_landing_cell": list(self.potential_landing_cell),
            "source_to_target_distance_m": round(self.source_to_target_distance_m, 3),
            "max_spotting_distance_m": round(self.max_spotting_distance_m, 3),
            "wind_vector": [
                round(self.wind_vector_drow_dcol[0], 5),
                round(self.wind_vector_drow_dcol[1], 5),
            ],
            "wind_speed_m_s": round(self.wind_speed_m_s, 3),
            "water_crossing": self.water_crossing,
            "water_gap_m": round(self.water_gap_m, 3),
            "non_burnable_crossing": self.non_burnable_crossing,
            "available_source_inputs": dict(self.available_source_inputs),
            "source_intensity_kw_per_m": round(self.source_intensity_kw_per_m, 3),
            "estimated_transport_likelihood": round(self.estimated_transport_likelihood, 6),
            "ember_viability": round(self.ember_viability, 6),
            "landing_outcome": self.landing_outcome,
            "ignition_probability": round(self.ignition_probability, 6),
            "ignition_outcome": self.ignition_outcome,
            "rejection_reason": self.rejection_reason,
            "rng_event_id": self.rng_event_id,
            **(
                {"ignition_time_minutes": round(self.ignition_time_minutes, 6)}
                if self.ignition_time_minutes is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class SpottingStepResult:
    """Per-interval spotting output bundle returned into PhysicsInformedSpreadModel."""

    ignited_mask: np.ndarray
    ignition_times_minutes: np.ndarray
    source_rows: np.ndarray
    source_cols: np.ndarray
    attempt_records: tuple[SpottingAttemptRecord, ...]
    potential_firebrand_events: int
    successful_landings: int
    successful_spot_ignitions: int
    failed_ignition_attempts: int
    spot_fires_across_water: int
    spot_fires_across_non_burnable: int


def _bresenham_cells(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """Return ordered integer grid cells along segment (r0,c0) -> (r1,c1) excluding endpoints."""
    cells: list[tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1
    err = dr - dc
    r, c = r0, c0
    while (r, c) != (r1, c1):
        if (r, c) != (r0, c0):
            cells.append((r, c))
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


def trace_flight_path_geometry(
    sr: int,
    sc: int,
    tr: int,
    tc: int,
    *,
    cell_size_m: float,
    landcover_arr: np.ndarray | None,
    cell_state: np.ndarray,
) -> PathCrossingGeometry:
    """Compute true world distance and water/non-burnable path geometry along (sr,sc)->(tr,tc)."""
    rows, cols = cell_state.shape
    dist_m = float(cell_size_m * math.hypot(tr - sr, tc - sc))
    if (sr, sc) == (tr, tc):
        return PathCrossingGeometry(
            euclidean_distance_m=0.0,
            crossed_water_cells=0,
            water_crossing_distance_m=0.0,
            water_crossing=False,
            crossed_non_burnable_cells=0,
            non_burnable_crossing=False,
            water_segments=0,
        )

    ray = _bresenham_cells(sr, sc, tr, tc)
    n_interior = len(ray)
    if n_interior == 0:
        return PathCrossingGeometry(
            euclidean_distance_m=dist_m,
            crossed_water_cells=0,
            water_crossing_distance_m=0.0,
            water_crossing=False,
            crossed_non_burnable_cells=0,
            non_burnable_crossing=False,
            water_segments=0,
        )

    water_cnt = 0
    non_burn_cnt = 0
    water_segs = 0
    in_water_seg = False
    for rr, cc in ray:
        if not (0 <= rr < rows and 0 <= cc < cols):
            in_water_seg = False
            continue
        is_water = (
            landcover_arr is not None and int(landcover_arr[rr, cc]) == WATER_LANDCOVER_CODE
        )
        if is_water:
            water_cnt += 1
            if not in_water_seg:
                water_segs += 1
                in_water_seg = True
        else:
            in_water_seg = False
            if int(cell_state[rr, cc]) == int(CellState.NON_BURNABLE):
                non_burn_cnt += 1

    # Estimate geometric water span proportionally to chord length (not fixed cell count).
    step_span_m = dist_m / float(n_interior + 1)
    water_gap_m = float(water_cnt) * step_span_m
    return PathCrossingGeometry(
        euclidean_distance_m=dist_m,
        crossed_water_cells=water_cnt,
        water_crossing_distance_m=water_gap_m,
        water_crossing=water_cnt > 0,
        crossed_non_burnable_cells=non_burn_cnt,
        non_burnable_crossing=non_burn_cnt > 0,
        water_segments=water_segs,
    )


def resolve_source_vegetation_lofting(
    sr: int,
    sc: int,
    *,
    landcover_arr: np.ndarray | None,
    canopy_arr: np.ndarray | None,
    params: SpottingParameters,
) -> tuple[float, dict[str, Any], str | None]:
    """Resolve source canopy/vegetation lofting factor strictly from available inputs.

    Never invents missing tree height, DBH, or species; returns explicit
    availability metadata and rejects invalid/corrupted vegetation codes.
    """
    info: dict[str, Any] = {
        "tree_height_m": "UNAVAILABLE",
        "tree_species": "UNAVAILABLE",
        "dbh_cm": "UNAVAILABLE",
        "wind_gusts_m_s": "UNAVAILABLE",
    }

    if landcover_arr is None:
        info["landcover_code"] = "UNAVAILABLE"
        info["canopy_cover_fraction"] = (
            "UNAVAILABLE" if canopy_arr is None else float(canopy_arr[sr, sc])
        )
        if canopy_arr is not None:
            cov = float(canopy_arr[sr, sc])
            if not math.isfinite(cov) or not (0.0 <= cov <= 1.0):
                info["source_veg_status"] = "INVALID_CANOPY_FRACTION"
                return (
                    0.0,
                    info,
                    "INVALID_SOURCE_VEGETATION" if params.reject_invalid_source_vegetation else None,
                )
            info["source_veg_status"] = "CANOPY_ONLY_WITHOUT_LANDCOVER"
            return 0.25 + 0.75 * cov, info, None
        info["source_veg_status"] = "UNAVAILABLE_CONSERVATIVE_FALLBACK"
        return params.missing_vegetation_fallback_factor, info, None

    code = int(landcover_arr[sr, sc])
    info["landcover_code"] = code
    if code not in VALID_WORLDCOVER_CODES:
        info["canopy_cover_fraction"] = "UNAVAILABLE" if canopy_arr is None else "UNCHECKED"
        info["source_veg_status"] = f"INVALID_LANDCOVER_CODE:{code}"
        if params.reject_invalid_source_vegetation:
            return 0.0, info, "INVALID_SOURCE_VEGETATION"
        return params.missing_vegetation_fallback_factor, info, None

    base_veg = DEFAULT_SOURCE_VEGETATION_LOFTING.get(code, 0.0)
    if canopy_arr is None:
        info["canopy_cover_fraction"] = "UNAVAILABLE"
        info["source_veg_status"] = "WORLDCOVER_PROXY_CANOPY_UNAVAILABLE"
        return base_veg, info, None

    cov = float(canopy_arr[sr, sc])
    if not math.isfinite(cov) or not (0.0 <= cov <= 1.0):
        info["canopy_cover_fraction"] = "INVALID"
        info["source_veg_status"] = "INVALID_CANOPY_FRACTION"
        if params.reject_invalid_source_vegetation:
            return 0.0, info, "INVALID_SOURCE_VEGETATION"
        cov = 0.5
    else:
        info["canopy_cover_fraction"] = round(cov, 4)
        info["source_veg_status"] = "WORLDCOVER_PLUS_CANOPY_FRACTION"
    return base_veg * (0.4 + 0.6 * cov), info, None


def compute_fireline_intensity_proxy_kw_per_m(
    fuel_avail_kg_m2: float,
    head_ros_m_per_min: float,
    params: SpottingParameters,
) -> float:
    """Byram-style intensity proxy I = H * w * (ROS / 60) from available fuel & head ROS."""
    if not math.isfinite(fuel_avail_kg_m2) or not math.isfinite(head_ros_m_per_min):
        return 0.0
    if fuel_avail_kg_m2 <= 0.0 or head_ros_m_per_min <= 0.0:
        return 0.0
    w_eff = min(float(fuel_avail_kg_m2), 4.0)
    ros_m_s = float(head_ros_m_per_min) / 60.0
    return float(params.heat_of_combustion_kj_per_kg * w_eff * ros_m_s)


def compute_max_spotting_distance_m(
    intensity_kw_per_m: float,
    wind_speed_m_s: float,
    veg_lofting_factor: float,
    params: SpottingParameters,
) -> float:
    """Reduced-order Albini/NWCG-inspired upper bound on downwind spotting range (meters)."""
    if (
        intensity_kw_per_m < params.min_spotting_intensity_kw_per_m
        or wind_speed_m_s <= 0.0
        or veg_lofting_factor <= 0.0
    ):
        return 0.0
    raw = (
        params.distance_scale_m
        * (max(veg_lofting_factor, 0.0) ** 0.5)
        * ((intensity_kw_per_m / 1_000.0) ** params.distance_intensity_exponent)
        * ((wind_speed_m_s / params.reference_wind_speed_m_s) ** params.distance_wind_exponent)
    )
    return float(min(params.max_transport_distance_hard_cap_m, max(0.0, raw)))


def compute_transport_likelihood_and_viability(
    distance_m: float,
    max_dist_m: float,
    wind_speed_m_s: float,
    alignment_cos: float,
    water_gap_m: float,
    elev_delta_m: float,
    weather_step: WeatherStep | None,
    params: SpottingParameters,
) -> tuple[float, float]:
    """Compute (transport_likelihood, ember_viability) in [0, 1].

    Distinguishes transport plausibility (being lofted to range & direction
    `(D, theta)` given elevation delta) from in-flight ember viability at landing
    (surviving combustion duration, humidity, and crossing evaporative/cooling).
    """
    if max_dist_m <= 0.0 or distance_m <= 0.0 or distance_m > max_dist_m:
        return 0.0, 0.0
    if alignment_cos <= 0.0:
        return 0.0, 0.0

    # Lognormal relative range factor peaked near median fraction, fading smoothly at D_max
    mu_rel = math.log(params.landing_distance_lognormal_median_frac)
    sigma = params.landing_distance_lognormal_sigma
    rel_d = max(1e-4, distance_m / max_dist_m)
    z_d = (math.log(rel_d) - mu_rel) / sigma
    dist_density = math.exp(-0.5 * z_d * z_d)
    edge_taper = max(0.0, 1.0 - (rel_d ** 3))
    dir_align = alignment_cos ** 2
    elev_factor = max(
        0.45,
        min(
            1.25,
            1.0
            - params.terrain_elevation_slope_sensitivity
            * (elev_delta_m / max(distance_m, 100.0)),
        ),
    )
    transport_likelihood = float(
        min(1.0, max(0.0, dist_density * (0.25 + 0.75 * edge_taper) * dir_align * elev_factor))
    )

    flight_time_s = distance_m / max(wind_speed_m_s, 0.75)
    rh_frac = (
        max(0.0, min(1.0, float(weather_step.relative_humidity_pct) / 100.0))
        if weather_step is not None and math.isfinite(weather_step.relative_humidity_pct)
        else 0.45
    )
    water_km = water_gap_m / 1_000.0
    viability = math.exp(
        -params.in_flight_burnout_rate_per_s * flight_time_s
        - params.air_humidity_damping_coeff * rh_frac * (flight_time_s / 60.0)
        - params.water_crossing_cooling_rate_per_km * water_km
    )
    return transport_likelihood, float(min(1.0, max(0.0, viability)))


def compute_receiving_ignition_probability(
    target_row: int,
    target_col: int,
    *,
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    moisture_arr: np.ndarray,
    landcover_arr: np.ndarray | None,
    ember_viability: float,
    weather_step: WeatherStep | None,
    params: SpottingParameters,
) -> tuple[float, str | None]:
    """Stage D: Schroeder/NWCG-inspired probability of ignition of receiving fuel bed."""
    rows, cols = cell_state.shape
    if not (0 <= target_row < rows and 0 <= target_col < cols):
        return 0.0, "TARGET_OUT_OF_BOUNDS"

    if landcover_arr is not None and int(landcover_arr[target_row, target_col]) == WATER_LANDCOVER_CODE:
        return 0.0, "TARGET_IS_WATER"

    state_val = int(cell_state[target_row, target_col])
    if state_val == int(CellState.NON_BURNABLE):
        return 0.0, "TARGET_NON_BURNABLE"
    if state_val != int(CellState.UNBURNED):
        return 0.0, "TARGET_NOT_UNBURNED"

    fuel_val = float(fuel_remaining[target_row, target_col])
    if not math.isfinite(fuel_val) or fuel_val <= 0.0:
        return 0.0, "NO_AVAILABLE_FUEL"

    moist_val = float(moisture_arr[target_row, target_col])
    if not math.isfinite(moist_val):
        return 0.0, "TARGET_MOISTURE_NODATA"
    if moist_val >= params.spotting_moisture_extinction_pct:
        return 0.0, "MOISTURE_AT_OR_ABOVE_SPOTTING_EXTINCTION"

    if (
        weather_step is not None
        and math.isfinite(weather_step.precipitation_mm_per_10min)
        and weather_step.precipitation_mm_per_10min >= params.precipitation_suppression_mm_per_step
    ):
        return 0.0, "PRECIPITATION_SUPPRESSION"

    moist_ratio = max(0.0, min(1.0, moist_val / params.spotting_moisture_extinction_pct))
    f_moist = (1.0 - moist_ratio) ** params.ignition_moisture_exponent
    f_fuel = min(1.25, max(0.25, fuel_val ** 0.35))
    if landcover_arr is not None:
        lc_code = int(landcover_arr[target_row, target_col])
        f_class = DEFAULT_TARGET_IGNITION_CLASS_FACTOR.get(lc_code, 0.75)
    else:
        f_class = 0.85

    f_wx = 1.0
    if weather_step is not None:
        if math.isfinite(weather_step.temperature_c):
            # Modest warm-temperature increase in fine-fuel preheating receptivity
            f_wx *= min(1.20, max(0.75, 1.0 + 0.008 * (weather_step.temperature_c - 22.0)))
        if (
            math.isfinite(weather_step.precipitation_mm_per_10min)
            and weather_step.precipitation_mm_per_10min > 0.0
        ):
            rain_frac = (
                weather_step.precipitation_mm_per_10min
                / params.precipitation_suppression_mm_per_step
            )
            f_wx *= max(0.0, 1.0 - rain_frac)

    raw_p = params.base_ignition_probability * f_moist * f_fuel * f_class * f_wx * ember_viability
    p_ig = float(min(params.max_ignition_probability, max(0.0, raw_p)))
    if p_ig <= 0.0:
        return 0.0, "ZERO_IGNITION_PROBABILITY"
    return p_ig, None


def evaluate_explicit_spotting_candidate(
    *,
    source_cell: tuple[int, int],
    target_cell: tuple[int, int],
    grid: GridSpec,
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    moisture_arr: np.ndarray,
    elev_arr: np.ndarray,
    elev_valid: np.ndarray,
    landcover_arr: np.ndarray | None,
    canopy_arr: np.ndarray | None,
    head_ros_m_per_min: float,
    wind_speed_m_s: float,
    wind_direction_from_deg: float,
    weather_step: WeatherStep | None,
    params: SpottingParameters,
    step: int = 0,
    elapsed_start_min: float = 0.0,
    rng_event_id: str = "deterministic_eval",
) -> SpottingAttemptRecord:
    """Evaluate Stages A-D for an explicit (source -> target) query cleanly and deterministically.

    Separates transport capability (`max_spotting_distance_m`, direction alignment),
    flight crossing geometry (`water_crossing`, `water_gap_m`), landing viability,
    and target fuel ignition probability (`P_ig`). Does NOT draw random numbers.
    """
    sr, sc = source_cell
    tr, tc = target_cell
    rows, cols = cell_state.shape
    to_deg = wind_from_deg_to_to_deg(wind_direction_from_deg)
    to_rad = math.radians(to_deg)
    w_dr, w_dc = -math.cos(to_rad), math.sin(to_rad)

    veg_factor, avail_inputs, veg_reject = resolve_source_vegetation_lofting(
        sr, sc, landcover_arr=landcover_arr, canopy_arr=canopy_arr, params=params
    )
    intensity = compute_fireline_intensity_proxy_kw_per_m(
        float(fuel_remaining[sr, sc]), head_ros_m_per_min, params
    )
    max_dist = compute_max_spotting_distance_m(intensity, wind_speed_m_s, veg_factor, params)
    path_geom = trace_flight_path_geometry(
        sr,
        sc,
        tr,
        tc,
        cell_size_m=grid.cell_size_m,
        landcover_arr=landcover_arr,
        cell_state=cell_state,
    )
    dist_m = path_geom.euclidean_distance_m

    if (sr, sc) == (tr, tc):
        return SpottingAttemptRecord(
            step=step,
            elapsed_start_min=elapsed_start_min,
            source_cell=source_cell,
            potential_landing_cell=target_cell,
            source_to_target_distance_m=0.0,
            max_spotting_distance_m=max_dist,
            wind_vector_drow_dcol=(w_dr, w_dc),
            wind_speed_m_s=wind_speed_m_s,
            water_crossing=False,
            water_gap_m=0.0,
            non_burnable_crossing=False,
            available_source_inputs=avail_inputs,
            source_intensity_kw_per_m=intensity,
            estimated_transport_likelihood=0.0,
            ember_viability=0.0,
            landing_outcome="LANDED_ON_SOURCE_CELL",
            ignition_probability=0.0,
            ignition_outcome="REJECTED",
            rejection_reason="LANDED_ON_SOURCE_CELL",
            rng_event_id=rng_event_id,
        )

    if not (0 <= tr < rows and 0 <= tc < cols):
        return SpottingAttemptRecord(
            step=step,
            elapsed_start_min=elapsed_start_min,
            source_cell=source_cell,
            potential_landing_cell=target_cell,
            source_to_target_distance_m=dist_m,
            max_spotting_distance_m=max_dist,
            wind_vector_drow_dcol=(w_dr, w_dc),
            wind_speed_m_s=wind_speed_m_s,
            water_crossing=path_geom.water_crossing,
            water_gap_m=path_geom.water_crossing_distance_m,
            non_burnable_crossing=path_geom.non_burnable_crossing,
            available_source_inputs=avail_inputs,
            source_intensity_kw_per_m=intensity,
            estimated_transport_likelihood=0.0,
            ember_viability=0.0,
            landing_outcome="OUT_OF_BOUNDS",
            ignition_probability=0.0,
            ignition_outcome="REJECTED",
            rejection_reason="TARGET_OUT_OF_BOUNDS",
            rng_event_id=rng_event_id,
        )

    if veg_reject is not None:
        return SpottingAttemptRecord(
            step=step,
            elapsed_start_min=elapsed_start_min,
            source_cell=source_cell,
            potential_landing_cell=target_cell,
            source_to_target_distance_m=dist_m,
            max_spotting_distance_m=0.0,
            wind_vector_drow_dcol=(w_dr, w_dc),
            wind_speed_m_s=wind_speed_m_s,
            water_crossing=path_geom.water_crossing,
            water_gap_m=path_geom.water_crossing_distance_m,
            non_burnable_crossing=path_geom.non_burnable_crossing,
            available_source_inputs=avail_inputs,
            source_intensity_kw_per_m=intensity,
            estimated_transport_likelihood=0.0,
            ember_viability=0.0,
            landing_outcome="GENERATION_REJECTED",
            ignition_probability=0.0,
            ignition_outcome="REJECTED",
            rejection_reason=veg_reject,
            rng_event_id=rng_event_id,
        )

    if max_dist <= 0.0 or dist_m > max_dist:
        return SpottingAttemptRecord(
            step=step,
            elapsed_start_min=elapsed_start_min,
            source_cell=source_cell,
            potential_landing_cell=target_cell,
            source_to_target_distance_m=dist_m,
            max_spotting_distance_m=max_dist,
            wind_vector_drow_dcol=(w_dr, w_dc),
            wind_speed_m_s=wind_speed_m_s,
            water_crossing=path_geom.water_crossing,
            water_gap_m=path_geom.water_crossing_distance_m,
            non_burnable_crossing=path_geom.non_burnable_crossing,
            available_source_inputs=avail_inputs,
            source_intensity_kw_per_m=intensity,
            estimated_transport_likelihood=0.0,
            ember_viability=0.0,
            landing_outcome="EXCEEDED_MAX_SPOTTING_DISTANCE",
            ignition_probability=0.0,
            ignition_outcome="REJECTED",
            rejection_reason="EXCEEDED_MAX_SPOTTING_DISTANCE",
            rng_event_id=rng_event_id,
        )

    vec_norm = math.hypot(tr - sr, tc - sc)
    cos_align = ((tr - sr) * w_dr + (tc - sc) * w_dc) / max(vec_norm, 1e-9)
    if cos_align <= 0.0:
        return SpottingAttemptRecord(
            step=step,
            elapsed_start_min=elapsed_start_min,
            source_cell=source_cell,
            potential_landing_cell=target_cell,
            source_to_target_distance_m=dist_m,
            max_spotting_distance_m=max_dist,
            wind_vector_drow_dcol=(w_dr, w_dc),
            wind_speed_m_s=wind_speed_m_s,
            water_crossing=path_geom.water_crossing,
            water_gap_m=path_geom.water_crossing_distance_m,
            non_burnable_crossing=path_geom.non_burnable_crossing,
            available_source_inputs=avail_inputs,
            source_intensity_kw_per_m=intensity,
            estimated_transport_likelihood=0.0,
            ember_viability=0.0,
            landing_outcome="UPWIND_UNREACHABLE",
            ignition_probability=0.0,
            ignition_outcome="REJECTED",
            rejection_reason="UPWIND_DIRECTION_MISMATCH",
            rng_event_id=rng_event_id,
        )

    elev_delta = (
        float(elev_arr[tr, tc] - elev_arr[sr, sc])
        if elev_valid[sr, sc] and elev_valid[tr, tc]
        else 0.0
    )
    trans_like, viability = compute_transport_likelihood_and_viability(
        dist_m,
        max_dist,
        wind_speed_m_s,
        cos_align,
        path_geom.water_crossing_distance_m,
        elev_delta,
        weather_step,
        params,
    )
    p_ig, ig_reject = compute_receiving_ignition_probability(
        tr,
        tc,
        cell_state=cell_state,
        fuel_remaining=fuel_remaining,
        moisture_arr=moisture_arr,
        landcover_arr=landcover_arr,
        ember_viability=viability,
        weather_step=weather_step,
        params=params,
    )
    return SpottingAttemptRecord(
        step=step,
        elapsed_start_min=elapsed_start_min,
        source_cell=source_cell,
        potential_landing_cell=target_cell,
        source_to_target_distance_m=dist_m,
        max_spotting_distance_m=max_dist,
        wind_vector_drow_dcol=(w_dr, w_dc),
        wind_speed_m_s=wind_speed_m_s,
        water_crossing=path_geom.water_crossing,
        water_gap_m=path_geom.water_crossing_distance_m,
        non_burnable_crossing=path_geom.non_burnable_crossing,
        available_source_inputs=avail_inputs,
        source_intensity_kw_per_m=intensity,
        estimated_transport_likelihood=trans_like,
        ember_viability=viability,
        landing_outcome="LANDED_IN_BOUNDS_VIABLE" if viability > 0.0 else "BURNED_OUT_IN_FLIGHT",
        ignition_probability=p_ig,
        ignition_outcome="ELIGIBLE_RECEPTIVE_TARGET" if ig_reject is None else "REJECTED",
        rejection_reason=ig_reject,
        rng_event_id=rng_event_id,
    )


def execute_spotting_step(
    *,
    step: int,
    t_start_min: float,
    dt_min: float,
    burning_mask: np.ndarray,
    claimed_direct_mask: np.ndarray,
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    moisture_arr: np.ndarray,
    elev_arr: np.ndarray,
    elev_valid: np.ndarray,
    landcover_arr: np.ndarray | None,
    canopy_arr: np.ndarray | None,
    ros_grid: np.ndarray,
    grid: GridSpec,
    wind_speed_m_s: float,
    wind_direction_from_deg: float,
    weather_step: WeatherStep | None,
    suppression_cutoff_minutes: np.ndarray | None,
    fuel_rate_kg_m2_per_min: float | None,
    params: SpottingParameters,
    rng: np.random.Generator,
    intrinsic_head_ros: np.ndarray | None = None,
) -> SpottingStepResult:
    """Execute deterministic four-stage spotting pass for one interval [t_start, t_start+dt)."""
    rows, cols = cell_state.shape
    spot_ignited = np.zeros((rows, cols), dtype=bool)
    spot_times = np.full((rows, cols), np.inf, dtype=np.float64)
    spot_src_rows = np.full((rows, cols), -1, dtype=np.int32)
    spot_src_cols = np.full((rows, cols), -1, dtype=np.int32)

    if (
        not burning_mask.any()
        or params.base_brands_per_cell_per_step <= 0.0
        or params.max_brands_per_burning_cell <= 0
        or wind_speed_m_s <= 0.0
    ):
        return SpottingStepResult(
            ignited_mask=spot_ignited,
            ignition_times_minutes=spot_times,
            source_rows=spot_src_rows,
            source_cols=spot_src_cols,
            attempt_records=(),
            potential_firebrand_events=0,
            successful_landings=0,
            successful_spot_ignitions=0,
            failed_ignition_attempts=0,
            spot_fires_across_water=0,
            spot_fires_across_non_burnable=0,
        )

    # Single step-level RNG draw isolates source cell order & counterfactual suppressions
    step_spot_seed = int(rng.integers(0, (1 << 62) - 1, dtype=np.int64))
    to_deg = wind_from_deg_to_to_deg(wind_direction_from_deg)
    to_rad = math.radians(to_deg)
    w_dr, w_dc = -math.cos(to_rad), math.sin(to_rad)
    t_end = t_start_min + dt_min
    sigma_theta_rad = math.radians(
        params.plume_angular_dispersion_deg_at_ref_wind
        * max(0.35, min(2.0, params.reference_wind_speed_m_s / max(wind_speed_m_s, 0.5)))
    )
    mu_rel = math.log(params.landing_distance_lognormal_median_frac)

    head_ros_grid = np.max(ros_grid, axis=0)
    if intrinsic_head_ros is not None:
        head_ros_grid = np.maximum(head_ros_grid, intrinsic_head_ros)
    src_rs, src_cs = np.nonzero(burning_mask)

    attempts: list[SpottingAttemptRecord] = []
    potential_events = 0
    landings = 0
    ignitions = 0
    cross_water_igns = 0
    cross_nonburn_igns = 0

    for sr, sc in zip(src_rs.tolist(), src_cs.tolist()):
        t_sup_src = (
            float(suppression_cutoff_minutes[sr, sc])
            if suppression_cutoff_minutes is not None
            and np.isfinite(suppression_cutoff_minutes[sr, sc])
            else math.inf
        )
        if t_sup_src <= t_start_min + 1e-9:
            continue

        fuel_src = float(fuel_remaining[sr, sc])
        if fuel_src <= 0.0:
            continue
        t_burn_src = (
            t_start_min + fuel_src / float(fuel_rate_kg_m2_per_min)
            if fuel_rate_kg_m2_per_min is not None and fuel_rate_kg_m2_per_min > 0.0
            else math.inf
        )
        t_active_end = min(t_end, t_sup_src, t_burn_src)
        active_frac = max(0.0, min(1.0, (t_active_end - t_start_min) / max(dt_min, 1e-9)))
        if active_frac <= 0.0:
            continue

        veg_factor, avail_inputs, veg_reject = resolve_source_vegetation_lofting(
            sr, sc, landcover_arr=landcover_arr, canopy_arr=canopy_arr, params=params
        )
        head_ros = float(head_ros_grid[sr, sc])
        intensity = compute_fireline_intensity_proxy_kw_per_m(fuel_src, head_ros, params)

        if veg_reject is not None:
            potential_events += 1
            attempts.append(
                SpottingAttemptRecord(
                    step=step,
                    elapsed_start_min=t_start_min,
                    source_cell=(sr, sc),
                    potential_landing_cell=(sr, sc),
                    source_to_target_distance_m=0.0,
                    max_spotting_distance_m=0.0,
                    wind_vector_drow_dcol=(w_dr, w_dc),
                    wind_speed_m_s=wind_speed_m_s,
                    water_crossing=False,
                    water_gap_m=0.0,
                    non_burnable_crossing=False,
                    available_source_inputs=avail_inputs,
                    source_intensity_kw_per_m=intensity,
                    estimated_transport_likelihood=0.0,
                    ember_viability=0.0,
                    landing_outcome="GENERATION_REJECTED",
                    ignition_probability=0.0,
                    ignition_outcome="REJECTED",
                    rejection_reason=veg_reject,
                    rng_event_id=f"spot:s{step}:src({sr},{sc}):veg_reject:seed{step_spot_seed}",
                )
            )
            continue

        if (
            intensity < params.min_spotting_intensity_kw_per_m
            or veg_factor <= 0.0
        ):
            continue

        moist_src = float(moisture_arr[sr, sc])
        if not math.isfinite(moist_src) or moist_src >= params.spotting_moisture_extinction_pct:
            continue
        moist_src_damp = max(
            0.0, 1.0 - moist_src / params.spotting_moisture_extinction_pct
        ) ** 0.5
        lambda_gen = (
            params.base_brands_per_cell_per_step
            * veg_factor
            * ((intensity / params.reference_intensity_kw_per_m) ** params.intensity_generation_exponent)
            * ((wind_speed_m_s / params.reference_wind_speed_m_s) ** params.wind_generation_exponent)
            * moist_src_damp
            * active_frac
        )
        if lambda_gen <= 0.0:
            continue

        cell_rng = np.random.default_rng(
            np.random.SeedSequence([step_spot_seed, int(sr), int(sc)])
        )
        n_brands = int(min(params.max_brands_per_burning_cell, cell_rng.poisson(lambda_gen)))
        if n_brands <= 0:
            continue

        max_dist_m = compute_max_spotting_distance_m(intensity, wind_speed_m_s, veg_factor, params)
        if max_dist_m < params.min_transport_distance_m:
            continue

        for b_idx in range(n_brands):
            potential_events += 1
            rng_id = f"spot:s{step}:src({sr},{sc}):b{b_idx}:seed{step_spot_seed}"

            # Stage B: Sample transport distance inside [min_transport_distance_m, max_dist_m]
            # and plume-dispersed wind TO direction.
            u_d_rel = float(
                math.exp(mu_rel + params.landing_distance_lognormal_sigma * cell_rng.normal())
            )
            sampled_dist_m = min(max_dist_m, max(params.min_transport_distance_m, u_d_rel * max_dist_m))
            d_theta = float(cell_rng.normal(0.0, sigma_theta_rad))
            brand_to_rad = to_rad + d_theta
            b_dr = -math.cos(brand_to_rad)
            b_dc = math.sin(brand_to_rad)

            # World-unit displacement converted to grid cell indices using grid.cell_size_m
            disp_r_m = sampled_dist_m * b_dr
            disp_c_m = sampled_dist_m * b_dc
            tr = sr + int(round(disp_r_m / grid.cell_size_m))
            tc = sc + int(round(disp_c_m / grid.cell_size_m))

            cos_align = max(-1.0, min(1.0, math.cos(d_theta)))
            u_launch = float(cell_rng.uniform(0.0, active_frac))
            t_launch = t_start_min + u_launch * dt_min

            in_bounds = 0 <= tr < rows and 0 <= tc < cols
            if not in_bounds:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=sampled_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=False,
                        water_gap_m=0.0,
                        non_burnable_crossing=False,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=0.0,
                        ember_viability=0.0,
                        landing_outcome="OUT_OF_BOUNDS",
                        ignition_probability=0.0,
                        ignition_outcome="REJECTED",
                        rejection_reason="TARGET_OUT_OF_BOUNDS",
                        rng_event_id=rng_id,
                    )
                )
                continue

            if (tr, tc) == (sr, sc):
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=0.0,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=False,
                        water_gap_m=0.0,
                        non_burnable_crossing=False,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=0.0,
                        ember_viability=0.0,
                        landing_outcome="LANDED_ON_SOURCE_CELL",
                        ignition_probability=0.0,
                        ignition_outcome="REJECTED",
                        rejection_reason="LANDED_ON_SOURCE_CELL",
                        rng_event_id=rng_id,
                    )
                )
                continue

            path_geom = trace_flight_path_geometry(
                sr,
                sc,
                tr,
                tc,
                cell_size_m=grid.cell_size_m,
                landcover_arr=landcover_arr,
                cell_state=cell_state,
            )
            true_dist_m = path_geom.euclidean_distance_m
            if true_dist_m > max_dist_m:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=true_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=path_geom.water_crossing,
                        water_gap_m=path_geom.water_crossing_distance_m,
                        non_burnable_crossing=path_geom.non_burnable_crossing,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=0.0,
                        ember_viability=0.0,
                        landing_outcome="EXCEEDED_MAX_SPOTTING_DISTANCE",
                        ignition_probability=0.0,
                        ignition_outcome="REJECTED",
                        rejection_reason="EXCEEDED_MAX_SPOTTING_DISTANCE",
                        rng_event_id=rng_id,
                    )
                )
                continue

            elev_delta = (
                float(elev_arr[tr, tc] - elev_arr[sr, sc])
                if elev_valid[sr, sc] and elev_valid[tr, tc]
                else 0.0
            )
            trans_like, viability = compute_transport_likelihood_and_viability(
                true_dist_m,
                max_dist_m,
                wind_speed_m_s,
                cos_align,
                path_geom.water_crossing_distance_m,
                elev_delta,
                weather_step,
                params,
            )

            # Stage C: Viable landing arrival draw
            u_viable = float(cell_rng.random())
            if u_viable >= viability:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=true_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=path_geom.water_crossing,
                        water_gap_m=path_geom.water_crossing_distance_m,
                        non_burnable_crossing=path_geom.non_burnable_crossing,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=trans_like,
                        ember_viability=viability,
                        landing_outcome="BURNED_OUT_IN_FLIGHT",
                        ignition_probability=0.0,
                        ignition_outcome="REJECTED",
                        rejection_reason="EMBER_NON_VIABLE_ON_ARRIVAL",
                        rng_event_id=rng_id,
                    )
                )
                continue

            landings += 1
            if claimed_direct_mask[tr, tc] or spot_ignited[tr, tc]:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=true_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=path_geom.water_crossing,
                        water_gap_m=path_geom.water_crossing_distance_m,
                        non_burnable_crossing=path_geom.non_burnable_crossing,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=trans_like,
                        ember_viability=viability,
                        landing_outcome="LANDED_IN_BOUNDS_VIABLE",
                        ignition_probability=0.0,
                        ignition_outcome="REJECTED",
                        rejection_reason="TARGET_ALREADY_IGNITED_OR_CLAIMED",
                        rng_event_id=rng_id,
                    )
                )
                continue

            # Stage D: Receiving-fuel ignition evaluation
            p_ig, ig_reject = compute_receiving_ignition_probability(
                tr,
                tc,
                cell_state=cell_state,
                fuel_remaining=fuel_remaining,
                moisture_arr=moisture_arr,
                landcover_arr=landcover_arr,
                ember_viability=viability,
                weather_step=weather_step,
                params=params,
            )
            if ig_reject is not None:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=true_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=path_geom.water_crossing,
                        water_gap_m=path_geom.water_crossing_distance_m,
                        non_burnable_crossing=path_geom.non_burnable_crossing,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=trans_like,
                        ember_viability=viability,
                        landing_outcome="LANDED_IN_BOUNDS_VIABLE",
                        ignition_probability=p_ig,
                        ignition_outcome="REJECTED",
                        rejection_reason=ig_reject,
                        rng_event_id=rng_id,
                    )
                )
                continue

            u_ig = float(cell_rng.random())
            if u_ig >= p_ig:
                attempts.append(
                    SpottingAttemptRecord(
                        step=step,
                        elapsed_start_min=t_start_min,
                        source_cell=(sr, sc),
                        potential_landing_cell=(tr, tc),
                        source_to_target_distance_m=true_dist_m,
                        max_spotting_distance_m=max_dist_m,
                        wind_vector_drow_dcol=(w_dr, w_dc),
                        wind_speed_m_s=wind_speed_m_s,
                        water_crossing=path_geom.water_crossing,
                        water_gap_m=path_geom.water_crossing_distance_m,
                        non_burnable_crossing=path_geom.non_burnable_crossing,
                        available_source_inputs=avail_inputs,
                        source_intensity_kw_per_m=intensity,
                        estimated_transport_likelihood=trans_like,
                        ember_viability=viability,
                        landing_outcome="LANDED_IN_BOUNDS_VIABLE",
                        ignition_probability=p_ig,
                        ignition_outcome="FAILED_IGNITION_DRAW",
                        rejection_reason="IGNITION_PROBABILITY_DRAW_FAILED",
                        rng_event_id=rng_id,
                    )
                )
                continue

            flight_min = (true_dist_m / max(wind_speed_m_s, 0.75)) / 60.0
            t_spot = min(t_end - 1e-6, t_launch + flight_min)
            if suppression_cutoff_minutes is not None and np.isfinite(
                suppression_cutoff_minutes[tr, tc]
            ):
                if t_spot >= float(suppression_cutoff_minutes[tr, tc]) - 1e-9:
                    attempts.append(
                        SpottingAttemptRecord(
                            step=step,
                            elapsed_start_min=t_start_min,
                            source_cell=(sr, sc),
                            potential_landing_cell=(tr, tc),
                            source_to_target_distance_m=true_dist_m,
                            max_spotting_distance_m=max_dist_m,
                            wind_vector_drow_dcol=(w_dr, w_dc),
                            wind_speed_m_s=wind_speed_m_s,
                            water_crossing=path_geom.water_crossing,
                            water_gap_m=path_geom.water_crossing_distance_m,
                            non_burnable_crossing=path_geom.non_burnable_crossing,
                            available_source_inputs=avail_inputs,
                            source_intensity_kw_per_m=intensity,
                            estimated_transport_likelihood=trans_like,
                            ember_viability=viability,
                            landing_outcome="LANDED_IN_BOUNDS_VIABLE",
                            ignition_probability=p_ig,
                            ignition_outcome="REJECTED",
                            rejection_reason="TARGET_SUPPRESSED_BEFORE_ARRIVAL",
                            rng_event_id=rng_id,
                        )
                    )
                    continue

            spot_ignited[tr, tc] = True
            spot_times[tr, tc] = t_spot
            spot_src_rows[tr, tc] = sr
            spot_src_cols[tr, tc] = sc
            ignitions += 1
            if path_geom.water_crossing:
                cross_water_igns += 1
            if path_geom.non_burnable_crossing:
                cross_nonburn_igns += 1
            attempts.append(
                SpottingAttemptRecord(
                    step=step,
                    elapsed_start_min=t_start_min,
                    source_cell=(sr, sc),
                    potential_landing_cell=(tr, tc),
                    source_to_target_distance_m=true_dist_m,
                    max_spotting_distance_m=max_dist_m,
                    wind_vector_drow_dcol=(w_dr, w_dc),
                    wind_speed_m_s=wind_speed_m_s,
                    water_crossing=path_geom.water_crossing,
                    water_gap_m=path_geom.water_crossing_distance_m,
                    non_burnable_crossing=path_geom.non_burnable_crossing,
                    available_source_inputs=avail_inputs,
                    source_intensity_kw_per_m=intensity,
                    estimated_transport_likelihood=trans_like,
                    ember_viability=viability,
                    landing_outcome="LANDED_IN_BOUNDS_VIABLE",
                    ignition_probability=p_ig,
                    ignition_outcome="IGNITED",
                    rejection_reason=None,
                    rng_event_id=rng_id,
                    ignition_time_minutes=t_spot,
                )
            )

    return SpottingStepResult(
        ignited_mask=spot_ignited,
        ignition_times_minutes=spot_times,
        source_rows=spot_src_rows,
        source_cols=spot_src_cols,
        attempt_records=tuple(attempts),
        potential_firebrand_events=potential_events,
        successful_landings=landings,
        successful_spot_ignitions=ignitions,
        failed_ignition_attempts=potential_events - ignitions,
        spot_fires_across_water=cross_water_igns,
        spot_fires_across_non_burnable=cross_nonburn_igns,
    )

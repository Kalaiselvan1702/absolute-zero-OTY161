"""Reduced-order terrain- and weather-aware directional ROS & MTT approximation.

Solver identity:
    8-neighbour time-dependent minimum-travel-time approximation
    (preserving `model_name = "reduced_order_physics_mtt"` for contract stability).

Distinctions from classical Finney (2002) / FlamMap Minimum Travel Time (MTT):
    1. 8-neighbour graph discretization: propagation uses only Moore graph links
       with world-coordinate lengths L_d (100 m cardinal, 100*sqrt(2) m diagonal)
       rather than 16/32-neighbour stencils or continuous Huygens wavelets,
       introducing up to sec(22.5 deg) - 1 ~= 8.21% octagonal path anisotropy.
    2. Deterministic shortest-arrival resolution: competing links resolve to the
       earliest arrival time via a deterministic min-heap keyed on (t, r, c, dir).
    3. Piecewise-constant temporal forcing: wind speed/direction and moisture
       parameters are held piecewise constant over each 10-minute interval.
    4. Stateful fractional edge progress: unfinished links carry dimensionless
       progress p in [0, 1) across 10-minute boundaries so wind shifts rescale the
       remaining distance (1 - p) * L_d / ROS_new.
    5. Source burnout vs front persistence: governed explicitly by
       `FrontPersistencePolicy` (default `PERSIST_PAST_BOUNDARY`, threshold 0.50).
    6. Factorized reduced-order ROS: direct directional elevation gradients and
       target-cell fuel/moisture replace calibrated Huygens elliptical dimensions.
    7. Unimplemented classical MTT/FARSITE physics: super-cell long links,
       continuous wavelet shape, crown-fire transition, ember spotting, and
       radiant preheating are not modelled.

Mathematical formulation:
    1. Grid link geometry (derived from Affine(*grid.transform)):
       For each of the 8 Moore neighbours d in {N, NE, E, SE, S, SW, W, NW}
       with raster offset (drow, dcol):
           d_east_m  = a * dcol + b * drow
           d_north_m = d * dcol + e * drow
           L_d       = hypot(d_east_m, d_north_m)        [m]
           u_d       = (d_east_m / L_d, d_north_m / L_d)  [unit vector]

    2. Directional Rate of Spread (m/min) from burning cell A to burnable cell B:
           ROS(A -> B) = ROS_base * F_wind * F_slope * F_fuel * F_moisture * F_class

       where:
         - Wind alignment (reusing wind_from_deg_to_enu_vector; u_adj = u * WAF):
             cos_w = u_d . w_to
             F_wind = clip(exp(u_eff * (k_down * max(0, cos_w)
                                        - k_up * max(0, -cos_w))), w_min, w_max)
         - Terrain slope (positive uphill A -> B; uncalibrated tangent-gradient heuristic):
             s_AB = (elev_B - elev_A) / L_d = tan(theta_AB)  [m/m]
             s_eff = clip(s_AB, -s_max, s_max)
             F_slope = clip(exp(c_up * max(0, s_eff)
                                - c_down * max(0, -s_eff)), s_min, s_max)
             Note: differs from Noble et al. (1980) 1D head-fire equation
             exp(0.069 * (180/pi) * atan(s)) ~= exp(3.9534 * atan(s)) over [-10, +20] deg.
         - Fuel load (target cell B, kg/m^2):
             w_eff = fuel_load_B * fuel_load_multiplier
             F_fuel = min(f_max, (w_eff / w_ref) ** p_fuel) if w_eff > 0 else 0
         - Fuel moisture damping (target cell B, %):
             F_moisture = (1 - M_B / M_ext) ** q_moist if M_B < M_ext else 0
         - Landcover class factor F_class (optional explicit multiplier; default 1.0).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from affine import Affine

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import (
    GridSpec,
    diagonal_corner_clearance_slice,
    is_diagonal_corner_clear,
)
from fireline.contracts.scenarios import ScenarioSpec
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.contracts.weather import WeatherStep, wind_from_deg_to_enu_vector
from fireline.simulation.physics_params import (
    EstimatedFuelWeatherProfile,
    FrontPersistencePolicy,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    SimulationCapabilityReport,
    assess_physics_capabilities,
)
from fireline.simulation.spotting import (
    SpottingAttemptRecord,
    execute_spotting_step,
)
from fireline.simulation.spread_base import SpreadEnvironment, SpreadProposal
from fireline.simulation.state import CellState, SimulationConfig, SimulationState

SOLVER_FORMULATION_NAME: str = "8-neighbour time-dependent minimum-travel-time approximation"

# Numerical tolerances for continuous event-time ordering and progress persistence.
_TIME_TOL: float = 1e-12
_PROG_TOL: float = 1e-12
_SUPPRESSION_WINDOW_TOL: float = 1e-9

_NEIGHBOR_OFFSETS: tuple[tuple[str, int, int], ...] = (
    ("N", -1, 0),
    ("NE", -1, 1),
    ("E", 0, 1),
    ("SE", 1, 1),
    ("S", 1, 0),
    ("SW", 1, -1),
    ("W", 0, -1),
    ("NW", -1, -1),
)


@dataclass(frozen=True)
class NeighborDirectionSpec:
    """World-coordinate geometry for one of the 8 grid-neighbour directions."""

    index: int
    name: str
    drow: int
    dcol: int
    d_east_m: float
    d_north_m: float
    distance_m: float
    unit_east: float
    unit_north: float
    bearing_deg: float


@dataclass(frozen=True)
class DirectionalLinkDiagnostic:
    """Pairwise diagnostic output for spread from source cell A to neighbour B."""

    direction: str
    source_row: int
    source_col: int
    target_row: int | None
    target_col: int | None
    distance_m: float
    directional_slope: float | None
    wind_alignment_cos: float | None
    f_wind: float
    f_slope: float
    f_fuel: float
    f_moisture: float
    f_class: float
    ros_m_per_min: float
    travel_time_min: float
    blocked_reason: str | None
    provenance_summary: dict[str, str]


def compute_neighbor_geometry(grid: GridSpec) -> tuple[NeighborDirectionSpec, ...]:
    """Compute exact 8-neighbour distances and unit ENU vectors from GridSpec."""
    t = Affine(*grid.transform)
    specs: list[NeighborDirectionSpec] = []
    for idx, (name, dr, dc) in enumerate(_NEIGHBOR_OFFSETS):
        d_east = float(t.a * dc + t.b * dr)
        d_north = float(t.d * dc + t.e * dr)
        dist = math.hypot(d_east, d_north)
        if not math.isfinite(dist) or dist <= 0.0:
            raise ValueError(f"Invalid neighbour distance for offset ({dr}, {dc}): {dist}")
        u_east = d_east / dist
        u_north = d_north / dist
        bearing = (math.degrees(math.atan2(d_east, d_north)) + 360.0) % 360.0
        specs.append(
            NeighborDirectionSpec(
                index=idx,
                name=name,
                drow=dr,
                dcol=dc,
                d_east_m=d_east,
                d_north_m=d_north,
                distance_m=dist,
                unit_east=u_east,
                unit_north=u_north,
                bearing_deg=bearing,
            )
        )
    return tuple(specs)


def compute_wind_factor(
    wind_speed_m_s: float,
    wind_direction_from_deg: float,
    u_east: float | np.ndarray,
    u_north: float | np.ndarray,
    params: PhysicsSpreadParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless directional wind factor and alignment cosine."""
    if not math.isfinite(wind_speed_m_s) or wind_speed_m_s < 0.0:
        raise ValueError(f"wind_speed_m_s must be finite and >= 0, got {wind_speed_m_s}")
    if not math.isfinite(wind_direction_from_deg):
        raise ValueError(
            f"wind_direction_from_deg must be finite, got {wind_direction_from_deg}"
        )

    w_east, w_north = wind_from_deg_to_enu_vector(float(wind_direction_from_deg))
    cos_align = np.clip(
        np.asarray(u_east, dtype=np.float64) * w_east
        + np.asarray(u_north, dtype=np.float64) * w_north,
        -1.0,
        1.0,
    )
    waf = float(params.wind_adjustment_factor) if params.wind_adjustment_factor is not None else 1.0
    u_adjusted = float(wind_speed_m_s) * waf
    u_eff = min(u_adjusted, params.max_effective_wind_m_s)
    exponent = u_eff * (
        params.wind_coeff_downwind_s_per_m * np.maximum(0.0, cos_align)
        - params.wind_coeff_upwind_s_per_m * np.maximum(0.0, -cos_align)
    )
    lo, hi = params.wind_factor_bounds
    f_wind = np.clip(np.exp(exponent), lo, hi)
    return f_wind, cos_align


def compute_slope_factor(
    directional_slope: float | np.ndarray,
    params: PhysicsSpreadParameters,
) -> np.ndarray:
    """Compute dimensionless directional slope factor from s = (elev_B - elev_A) / dist_AB = tan(theta).

    Implements the uncalibrated reduced-order exponential tangent-gradient heuristic:
        s_eff = clip(s, -max_abs_directional_slope, +max_abs_directional_slope)
        F_slope = clip(exp(c_up * max(0, s_eff) - c_down * max(0, -s_eff)), lo, hi)

    Distinct from Noble, Bary & Gill (1980) exp(0.069 * (180/pi) * atan(s)) (small-angle
    coefficient ~3.9534 for 1D wind-aligned effective slope over [-10 deg, +20 deg]).
    """
    s = np.asarray(directional_slope, dtype=np.float64)
    s_eff = np.clip(s, -params.max_abs_directional_slope, params.max_abs_directional_slope)
    exponent = (
        params.slope_coeff_uphill * np.maximum(0.0, s_eff)
        - params.slope_coeff_downhill * np.maximum(0.0, -s_eff)
    )
    lo, hi = params.slope_factor_bounds
    return np.clip(np.exp(exponent), lo, hi)


def compute_fuel_factor(
    fuel_load_kg_m2: float | np.ndarray,
    params: PhysicsSpreadParameters,
) -> np.ndarray:
    """Compute dimensionless fuel-load factor; strictly 0 where fuel <= 0."""
    w = np.maximum(0.0, np.asarray(fuel_load_kg_m2, dtype=np.float64)) * params.fuel_load_multiplier
    out = np.zeros_like(w, dtype=np.float64)
    pos = w > 0.0
    out[pos] = np.minimum(
        params.max_fuel_factor,
        np.power(w[pos] / params.reference_fuel_load_kg_m2, params.fuel_load_exponent),
    )
    return out


def compute_moisture_factor(
    fuel_moisture_pct: float | np.ndarray,
    params: PhysicsSpreadParameters,
) -> np.ndarray:
    """Compute dimensionless moisture damping factor; strictly 0 at/above extinction."""
    m = np.maximum(0.0, np.asarray(fuel_moisture_pct, dtype=np.float64))
    out = np.zeros_like(m, dtype=np.float64)
    dry = m < params.moisture_extinction_pct
    out[dry] = np.power(
        1.0 - (m[dry] / params.moisture_extinction_pct),
        params.moisture_exponent,
    )
    return out


def _resolve_moisture_array(
    dataset: FirelineDataset,
    estimated_profile: EstimatedFuelWeatherProfile | None,
    multiplier: float,
) -> np.ndarray:
    if dataset.fuel_moisture_pct is not None:
        m = dataset.fuel_moisture_pct.data.astype(np.float64, copy=True)
        if dataset.fuel_moisture_pct.valid_mask is not None:
            m[~dataset.fuel_moisture_pct.valid_mask] = np.nan
    elif estimated_profile is not None and estimated_profile.fuel_moisture_pct is not None:
        m = np.full(dataset.grid.shape, float(estimated_profile.fuel_moisture_pct), dtype=np.float64)
    else:
        raise DatasetValidationError(
            "No fuel moisture input available.",
            findings=(
                ValidationFinding(
                    code="MISSING_PHYSICAL_INPUT",
                    severity=FindingSeverity.ERROR,
                    component="physics",
                    message="Missing fuel_moisture_pct layer and no estimated profile moisture.",
                ),
            ),
        )
    return np.clip(m * float(multiplier), 0.0, 100.0)


def _resolve_fuel_load_for_spread(
    dataset: FirelineDataset,
    estimated_profile: EstimatedFuelWeatherProfile | None,
    fuel_remaining: np.ndarray | None = None,
) -> np.ndarray:
    if dataset.fuel_load_kg_m2 is not None:
        if fuel_remaining is not None:
            return np.maximum(0.0, fuel_remaining.astype(np.float64, copy=False))
        return dataset.effective_fuel_load().astype(np.float64)

    if estimated_profile is not None:
        arr = np.zeros(dataset.grid.shape, dtype=np.float64)
        if estimated_profile.landcover_fuel_load_kg_m2 and dataset.landcover_code is not None:
            lc = dataset.landcover_code.data
            for code, val in estimated_profile.landcover_fuel_load_kg_m2.items():
                arr[lc == int(code)] = float(val)
        elif estimated_profile.fuel_load_kg_m2 is not None:
            arr.fill(float(estimated_profile.fuel_load_kg_m2))
        if dataset.burnable_mask is not None:
            arr[dataset.burnable_mask.data == 0] = 0.0
        if fuel_remaining is not None:
            # Respect actual dynamic fuel exhaustion on target cells.
            arr = np.where(fuel_remaining > 0.0, arr, 0.0)
        return arr

    if fuel_remaining is not None:
        return np.maximum(0.0, fuel_remaining.astype(np.float64, copy=False))

    raise DatasetValidationError("No fuel load input available for physics spread.")


def _resolve_class_multipliers(
    dataset: FirelineDataset,
    params: PhysicsSpreadParameters,
) -> np.ndarray:
    mult = np.ones(dataset.grid.shape, dtype=np.float64)
    if params.landcover_class_multipliers and dataset.landcover_code is not None:
        lc = dataset.landcover_code.data
        for code, val in params.landcover_class_multipliers.items():
            mult[lc == int(code)] = float(val)
    return mult


def _resolve_wind(
    weather_step: WeatherStep | None,
    estimated_profile: EstimatedFuelWeatherProfile | None,
) -> tuple[float, float, str, float | None, str]:
    if weather_step is not None:
        return (
            float(weather_step.wind_speed_m_s),
            float(weather_step.wind_direction_from_deg),
            weather_step.provenance,
            weather_step.wind_reference_height_m,
            weather_step.wind_height_semantics,
        )
    if (
        estimated_profile is not None
        and estimated_profile.wind_speed_m_s is not None
        and estimated_profile.wind_direction_from_deg is not None
    ):
        h = estimated_profile.wind_reference_height_m
        h_sem = (
            f"{h:g}m_estimated_profile:{estimated_profile.profile_name}"
            if h is not None
            else f"unspecified_estimated_profile:{estimated_profile.profile_name}"
        )
        return (
            float(estimated_profile.wind_speed_m_s),
            float(estimated_profile.wind_direction_from_deg),
            f"ESTIMATED_PROFILE:{estimated_profile.profile_name}",
            h,
            h_sem,
        )
    raise DatasetValidationError(
        "Wind forcing (wind_speed_m_s, wind_direction_from_deg) is unavailable. "
        "Missing wind never silently defaults to zero wind.",
        findings=(
            ValidationFinding(
                code="MISSING_WIND_INPUT",
                severity=FindingSeverity.ERROR,
                component="physics",
                message="Weather forcing missing and no explicit estimated wind profile supplied.",
            ),
        ),
    )


def evaluate_neighbor_links(
    dataset: FirelineDataset,
    source_row: int,
    source_col: int,
    *,
    fuel_remaining: np.ndarray | None = None,
    weather_step: WeatherStep | None = None,
    params: PhysicsSpreadParameters | None = None,
    input_mode: PhysicsInputMode = PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    estimated_profile: EstimatedFuelWeatherProfile | None = None,
    moisture_multiplier: float = 1.0,
) -> tuple[DirectionalLinkDiagnostic, ...]:
    """Compute exact directional ROS and travel-time diagnostics for all 8 neighbours."""
    p = params or PhysicsSpreadParameters()
    cap = assess_physics_capabilities(
        dataset,
        p,
        input_mode,
        estimated_profile,
        fuel_moisture_multiplier=moisture_multiplier,
    )
    if not dataset.grid.in_bounds(source_row, source_col):
        raise ValueError(f"Source ({source_row}, {source_col}) out of grid bounds {dataset.grid.shape}")

    ws_step = weather_step
    if ws_step is None and dataset.weather is not None:
        ws_step = dataset.weather.get_step(0)
    wind_speed, wind_from_deg, wind_prov, _, _ = _resolve_wind(ws_step, estimated_profile)

    assert dataset.elevation_m is not None and dataset.burnable_mask is not None
    elev = dataset.elevation_m.data.astype(np.float64)
    elev_valid = (
        dataset.elevation_m.valid_mask
        if dataset.elevation_m.valid_mask is not None
        else np.isfinite(elev)
    )
    bm = dataset.burnable_mask.data != 0
    if dataset.burnable_mask.valid_mask is not None:
        bm = bm & dataset.burnable_mask.valid_mask

    fuel_arr = _resolve_fuel_load_for_spread(dataset, estimated_profile, fuel_remaining)
    moist_arr = _resolve_moisture_array(dataset, estimated_profile, moisture_multiplier)
    class_arr = _resolve_class_multipliers(dataset, p)
    geom = compute_neighbor_geometry(dataset.grid)

    prov_summary = {
        "elevation": dataset.elevation_m.provenance.kind.value,
        "weather": wind_prov,
        "fuel": (
            dataset.fuel_load_kg_m2.provenance.kind.value
            if dataset.fuel_load_kg_m2 is not None
            else "ESTIMATED"
        ),
        "moisture": (
            dataset.fuel_moisture_pct.provenance.kind.value
            if dataset.fuel_moisture_pct is not None
            else "ESTIMATED"
        ),
        "parameters": p.parameter_provenance.value,
    }
    if cap.applied_estimated_profile is not None:
        prov_summary["estimated_profile"] = str(cap.applied_estimated_profile["profile_name"])

    results: list[DirectionalLinkDiagnostic] = []
    src_elev_ok = bool(elev_valid[source_row, source_col] and np.isfinite(elev[source_row, source_col]))

    for g in geom:
        tr = source_row + g.drow
        tc = source_col + g.dcol
        if not dataset.grid.in_bounds(tr, tc):
            results.append(
                DirectionalLinkDiagnostic(
                    direction=g.name,
                    source_row=source_row,
                    source_col=source_col,
                    target_row=None,
                    target_col=None,
                    distance_m=g.distance_m,
                    directional_slope=None,
                    wind_alignment_cos=None,
                    f_wind=0.0,
                    f_slope=0.0,
                    f_fuel=0.0,
                    f_moisture=0.0,
                    f_class=0.0,
                    ros_m_per_min=0.0,
                    travel_time_min=float("inf"),
                    blocked_reason="OUT_OF_BOUNDS",
                    provenance_summary=prov_summary,
                )
            )
            continue

        f_wind_arr, cos_arr = compute_wind_factor(
            wind_speed, wind_from_deg, g.unit_east, g.unit_north, p
        )
        fw = float(f_wind_arr)
        cos_w = float(cos_arr)

        if not bm[tr, tc]:
            results.append(
                DirectionalLinkDiagnostic(
                    direction=g.name,
                    source_row=source_row,
                    source_col=source_col,
                    target_row=tr,
                    target_col=tc,
                    distance_m=g.distance_m,
                    directional_slope=None,
                    wind_alignment_cos=cos_w,
                    f_wind=fw,
                    f_slope=0.0,
                    f_fuel=0.0,
                    f_moisture=0.0,
                    f_class=float(class_arr[tr, tc]),
                    ros_m_per_min=0.0,
                    travel_time_min=float("inf"),
                    blocked_reason="NON_BURNABLE_TARGET",
                    provenance_summary=prov_summary,
                )
            )
            continue

        if abs(g.drow) == 1 and abs(g.dcol) == 1 and not is_diagonal_corner_clear(
            bm, source_row, source_col, tr, tc, require_both_orthogonal=True
        ):
            results.append(
                DirectionalLinkDiagnostic(
                    direction=g.name,
                    source_row=source_row,
                    source_col=source_col,
                    target_row=tr,
                    target_col=tc,
                    distance_m=g.distance_m,
                    directional_slope=None,
                    wind_alignment_cos=cos_w,
                    f_wind=fw,
                    f_slope=0.0,
                    f_fuel=float(compute_fuel_factor(fuel_arr[tr, tc], p)),
                    f_moisture=float(compute_moisture_factor(moist_arr[tr, tc], p)),
                    f_class=float(class_arr[tr, tc]),
                    ros_m_per_min=0.0,
                    travel_time_min=float("inf"),
                    blocked_reason="DIAGONAL_CORNER_OBSTRUCTED",
                    provenance_summary=prov_summary,
                )
            )
            continue

        dst_elev_ok = bool(elev_valid[tr, tc] and np.isfinite(elev[tr, tc]))
        corner_elev_ok = True
        if abs(g.drow) == 1 and abs(g.dcol) == 1:
            corner_elev_ok = bool(
                elev_valid[source_row, tc]
                and np.isfinite(elev[source_row, tc])
                and elev_valid[tr, source_col]
                and np.isfinite(elev[tr, source_col])
            )
        if not (src_elev_ok and dst_elev_ok and corner_elev_ok):
            results.append(
                DirectionalLinkDiagnostic(
                    direction=g.name,
                    source_row=source_row,
                    source_col=source_col,
                    target_row=tr,
                    target_col=tc,
                    distance_m=g.distance_m,
                    directional_slope=None,
                    wind_alignment_cos=cos_w,
                    f_wind=fw,
                    f_slope=0.0,
                    f_fuel=float(compute_fuel_factor(fuel_arr[tr, tc], p)),
                    f_moisture=float(compute_moisture_factor(moist_arr[tr, tc], p)),
                    f_class=float(class_arr[tr, tc]),
                    ros_m_per_min=0.0,
                    travel_time_min=float("inf"),
                    blocked_reason="ELEVATION_NODATA",
                    provenance_summary=prov_summary,
                )
            )
            continue

        dir_slope = float((elev[tr, tc] - elev[source_row, source_col]) / g.distance_m)
        fs = float(compute_slope_factor(dir_slope, p))
        ff = float(compute_fuel_factor(fuel_arr[tr, tc], p))
        fm = float(compute_moisture_factor(moist_arr[tr, tc], p))
        fc = float(class_arr[tr, tc])
        m_val = float(moist_arr[tr, tc])

        blocked: str | None = None
        if not np.isfinite(m_val):
            fm = 0.0
            blocked = "MOISTURE_NODATA"
        elif fuel_arr[tr, tc] <= 0.0:
            blocked = "NO_AVAILABLE_FUEL"
        elif fm <= 0.0:
            blocked = "MOISTURE_AT_OR_ABOVE_EXTINCTION"

        raw_ros = p.base_ros_m_per_min * fw * fs * ff * fm * fc
        if blocked is not None or raw_ros <= 0.0:
            ros = 0.0
            travel_t = float("inf")
        else:
            ros = float(min(p.max_ros_m_per_min, max(p.min_effective_ros_m_per_min, raw_ros)))
            travel_t = float(g.distance_m / ros)

        results.append(
            DirectionalLinkDiagnostic(
                direction=g.name,
                source_row=source_row,
                source_col=source_col,
                target_row=tr,
                target_col=tc,
                distance_m=g.distance_m,
                directional_slope=dir_slope,
                wind_alignment_cos=cos_w,
                f_wind=fw,
                f_slope=fs,
                f_fuel=ff,
                f_moisture=fm,
                f_class=fc,
                ros_m_per_min=ros,
                travel_time_min=travel_t,
                blocked_reason=blocked,
                provenance_summary=prov_summary,
            )
        )
    return tuple(results)


class PhysicsInformedSpreadModel:
    """8-neighbour time-dependent minimum-travel-time approximation SpreadModel.

    Implements the Phase 3 `SpreadModel` Protocol while tracking continuous
    sub-step fire-front arrival times (`arrival_time_minutes`) and cumulative
    fractional progress across 10-minute discrete intervals.
    """

    model_name: str = "reduced_order_physics_mtt"
    model_kind: str = "REDUCED_ORDER_PHYSICS_INFORMED_UNCALIBRATED"
    formulation_name: str = SOLVER_FORMULATION_NAME

    # Exhaustive attribute partition verified by runtime-completeness tests.
    _CONFIG_ATTRS: frozenset[str] = frozenset(
        {
            "params",
            "input_mode",
            "estimated_profile",
            "fuel_moisture_multiplier",
        }
    )
    _STATIC_CACHE_ATTRS: frozenset[str] = frozenset(
        {
            "_initialized",
            "_capability_report",
            "_geom",
            "_elev",
            "_elev_valid",
            "_dir_slope_factor",
            "_link_valid_static",
            "_moisture_factor",
            "_moist_arr",
            "_class_mult",
            "_landcover_arr",
            "_canopy_arr",
            "_dataset_has_fuel_layer",
            "_profile_fuel_arr",
        }
    )
    _DYNAMIC_MUTABLE_ATTRS: frozenset[str] = frozenset(
        {
            "_arrival_time",
            "_parent_row",
            "_parent_col",
            "_arrival_dir",
            "_edge_progress",
            "_prev_burning_mask",
            "_last_ros_grid",
            "_wind_history",
            "_effective_moisture_multiplier",
            "_max_ros_observed",
            "_mean_ros_active_sum",
            "_ros_step_samples",
            "_spotting_potential_events",
            "_spotting_successful_landings",
            "_spotting_successful_ignitions",
            "_spotting_failed_attempts",
            "_spotting_across_water",
            "_spotting_across_non_burnable",
        }
    )

    def __init__(
        self,
        params: PhysicsSpreadParameters | None = None,
        *,
        input_mode: PhysicsInputMode = PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        estimated_profile: EstimatedFuelWeatherProfile | None = None,
        fuel_moisture_multiplier: float = 1.0,
    ) -> None:
        if not math.isfinite(fuel_moisture_multiplier) or fuel_moisture_multiplier <= 0.0:
            raise ValueError(
                f"fuel_moisture_multiplier must be finite and > 0, got {fuel_moisture_multiplier}"
            )
        self.params = params or PhysicsSpreadParameters()
        self.input_mode = input_mode
        self.estimated_profile = estimated_profile
        self.fuel_moisture_multiplier = float(fuel_moisture_multiplier)

        # Per-run state populated by initialize_run()
        self._initialized: bool = False
        self._capability_report: SimulationCapabilityReport | None = None
        self._geom: tuple[NeighborDirectionSpec, ...] = ()
        self._elev: np.ndarray | None = None
        self._elev_valid: np.ndarray | None = None
        self._dir_slope_factor: np.ndarray | None = None  # (8, H, W)
        self._link_valid_static: np.ndarray | None = None  # (8, H, W) bool
        self._moisture_factor: np.ndarray | None = None  # (H, W)
        self._moist_arr: np.ndarray | None = None  # (H, W) raw % for spotting stage D
        self._class_mult: np.ndarray | None = None  # (H, W)
        self._landcover_arr: np.ndarray | None = None  # (H, W) int32 or None
        self._canopy_arr: np.ndarray | None = None  # (H, W) float64 or None
        self._dataset_has_fuel_layer: bool = True
        self._profile_fuel_arr: np.ndarray | None = None

        self._arrival_time: np.ndarray | None = None
        self._parent_row: np.ndarray | None = None
        self._parent_col: np.ndarray | None = None
        self._arrival_dir: np.ndarray | None = None
        self._edge_progress: np.ndarray | None = None
        self._prev_burning_mask: np.ndarray | None = None
        self._last_ros_grid: np.ndarray | None = None
        self._wind_history: list[dict[str, Any]] = []
        self._effective_moisture_multiplier: float = float(fuel_moisture_multiplier)
        self._max_ros_observed: float = 0.0
        self._mean_ros_active_sum: float = 0.0
        self._ros_step_samples: int = 0
        self._spotting_potential_events: int = 0
        self._spotting_successful_landings: int = 0
        self._spotting_successful_ignitions: int = 0
        self._spotting_failed_attempts: int = 0
        self._spotting_across_water: int = 0
        self._spotting_across_non_burnable: int = 0

    def initialize_run(
        self,
        initial_state: SimulationState,
        dataset: FirelineDataset,
        *,
        scenario: ScenarioSpec | None = None,
        config: SimulationConfig | None = None,
    ) -> None:
        """Prepare immutable spatial factors and arrival buffers for a simulation run."""
        del config
        scenario_moist_mult = 1.0
        scenario_overrides: dict[str, Any] | None = None
        if scenario is not None:
            scenario_overrides = dict(scenario.overrides) if scenario.overrides else None
            if "fuel_moisture_multiplier" in scenario.overrides:
                scenario_moist_mult = float(scenario.overrides["fuel_moisture_multiplier"])
        self._effective_moisture_multiplier = self.fuel_moisture_multiplier * scenario_moist_mult

        self._capability_report = assess_physics_capabilities(
            dataset,
            self.params,
            self.input_mode,
            self.estimated_profile,
            scenario_overrides=scenario_overrides,
            fuel_moisture_multiplier=self._effective_moisture_multiplier,
        )
        grid = dataset.grid
        rows, cols = grid.shape
        self._geom = compute_neighbor_geometry(grid)

        assert dataset.elevation_m is not None and dataset.burnable_mask is not None
        # Defensively copy elevation buffers so static read-only views never mutate
        # the caller's FirelineDataset arrays and cannot be modified across clones.
        elev = np.array(dataset.elevation_m.data, dtype=np.float64, copy=True)
        elev.setflags(write=False)
        elev_valid = np.array(
            dataset.elevation_m.valid_mask
            if dataset.elevation_m.valid_mask is not None
            else np.isfinite(elev),
            dtype=bool,
            copy=True,
        )
        elev_valid.setflags(write=False)
        self._elev = elev
        self._elev_valid = elev_valid

        moist_arr = np.array(
            _resolve_moisture_array(
                dataset, self.estimated_profile, self._effective_moisture_multiplier
            ),
            dtype=np.float64,
            copy=True,
        )
        moist_arr.setflags(write=False)
        self._moist_arr = moist_arr
        moist_valid = np.isfinite(moist_arr)
        f_moist = np.where(moist_valid, compute_moisture_factor(moist_arr, self.params), 0.0)
        f_moist.setflags(write=False)
        self._moisture_factor = f_moist
        lc_layer = dataset.get_layer("landcover_code")
        if lc_layer is not None:
            lc_arr = np.array(lc_layer.data, dtype=np.int32, copy=True)
            lc_arr.setflags(write=False)
            self._landcover_arr = lc_arr
        else:
            self._landcover_arr = None
        canopy_layer = dataset.get_layer("canopy_cover_fraction")
        if canopy_layer is not None:
            cov_arr = np.array(canopy_layer.data, dtype=np.float64, copy=True)
            cov_arr.setflags(write=False)
            self._canopy_arr = cov_arr
        else:
            self._canopy_arr = None
        class_mult = np.array(_resolve_class_multipliers(dataset, self.params), dtype=np.float64, copy=True)
        class_mult.setflags(write=False)
        self._class_mult = class_mult

        self._dataset_has_fuel_layer = dataset.fuel_load_kg_m2 is not None
        if not self._dataset_has_fuel_layer:
            prof_fuel = np.array(
                _resolve_fuel_load_for_spread(dataset, self.estimated_profile, fuel_remaining=None),
                dtype=np.float64,
                copy=True,
            )
            prof_fuel.setflags(write=False)
            self._profile_fuel_arr = prof_fuel
        else:
            self._profile_fuel_arr = None

        # Precompute static directional slope factor and static validity across all 8 links.
        # Diagonal transitions require both intervening orthogonal cells to be statically
        # passable (non-water / burnable with valid elevation) so fire cannot cut across
        # pinched water or non-burnable corners.
        surface_passable = elev_valid & (initial_state.cell_state != int(CellState.NON_BURNABLE))
        dir_slope_factor = np.zeros((8, rows, cols), dtype=np.float64)
        link_valid_static = np.zeros((8, rows, cols), dtype=bool)
        for g in self._geom:
            dr, dc = g.drow, g.dcol
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)

            valid_pair = (
                elev_valid[r_src_s:r_src_e, c_src_s:c_src_e]
                & elev_valid[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
                & (initial_state.cell_state[r_dst_s:r_dst_e, c_dst_s:c_dst_e] != int(CellState.NON_BURNABLE))
            )
            corner_ok = diagonal_corner_clearance_slice(
                surface_passable, dr, dc, require_both_orthogonal=True
            )
            if corner_ok is not None:
                valid_pair = valid_pair & corner_ok
            slope_ab = (
                elev[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
                - elev[r_src_s:r_src_e, c_src_s:c_src_e]
            ) / g.distance_m
            sf = compute_slope_factor(slope_ab, self.params)
            dir_slope_factor[g.index, r_src_s:r_src_e, c_src_s:c_src_e] = np.where(
                valid_pair, sf, 0.0
            )
            link_valid_static[g.index, r_src_s:r_src_e, c_src_s:c_src_e] = valid_pair

        dir_slope_factor.setflags(write=False)
        link_valid_static.setflags(write=False)
        self._dir_slope_factor = dir_slope_factor
        self._link_valid_static = link_valid_static

        # Initialize arrival time raster: 0.0 on step-0 active ignitions, +inf elsewhere.
        arrival = np.full((rows, cols), np.inf, dtype=np.float64)
        init_burning = initial_state.cell_state == int(CellState.BURNING)
        arrival[init_burning] = 0.0
        self._arrival_time = arrival
        self._parent_row = np.full((rows, cols), -1, dtype=np.int16)
        self._parent_col = np.full((rows, cols), -1, dtype=np.int16)
        self._arrival_dir = np.full((rows, cols), -1, dtype=np.int8)
        self._edge_progress = np.zeros((8, rows, cols), dtype=np.float64)
        self._prev_burning_mask = np.zeros((rows, cols), dtype=bool)
        self._last_ros_grid = None
        self._wind_history = []
        self._max_ros_observed = 0.0
        self._mean_ros_active_sum = 0.0
        self._ros_step_samples = 0
        self._spotting_potential_events = 0
        self._spotting_successful_landings = 0
        self._spotting_successful_ignitions = 0
        self._spotting_failed_attempts = 0
        self._spotting_across_water = 0
        self._spotting_across_non_burnable = 0
        self._initialized = True

    def _compute_step_ros_grid(
        self,
        wind_speed_m_s: float,
        wind_direction_from_deg: float,
        current_state: SimulationState,
    ) -> np.ndarray:
        """Compute (8, H, W) directional ROS (m/min) for all cells in one interval."""
        assert self._dir_slope_factor is not None
        assert self._link_valid_static is not None
        assert self._moisture_factor is not None
        assert self._class_mult is not None

        rows, cols = current_state.shape
        if self._dataset_has_fuel_layer:
            fuel_for_ros = current_state.fuel_remaining.astype(np.float64, copy=False)
        else:
            assert self._profile_fuel_arr is not None
            fuel_for_ros = np.where(
                current_state.fuel_remaining > np.float32(0.0),
                self._profile_fuel_arr,
                0.0,
            )

        f_fuel_cell = compute_fuel_factor(fuel_for_ros, self.params)
        target_base_ros = (
            self.params.base_ros_m_per_min
            * f_fuel_cell
            * self._moisture_factor
            * self._class_mult
        )
        target_burnable_now = (
            (current_state.cell_state == int(CellState.UNBURNED))
            & (current_state.fuel_remaining > np.float32(0.0))
            & (target_base_ros > 0.0)
        )

        ros_grid = np.zeros((8, rows, cols), dtype=np.float64)
        u_e = np.array([g.unit_east for g in self._geom], dtype=np.float64)
        u_n = np.array([g.unit_north for g in self._geom], dtype=np.float64)
        f_wind_dirs, _ = compute_wind_factor(
            wind_speed_m_s, wind_direction_from_deg, u_e, u_n, self.params
        )

        for g in self._geom:
            dr, dc = g.drow, g.dcol
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)

            valid = (
                self._link_valid_static[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
                & target_burnable_now[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
            )
            raw = (
                target_base_ros[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
                * float(f_wind_dirs[g.index])
                * self._dir_slope_factor[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
            )
            bounded = np.where(
                valid & (raw > 0.0),
                np.clip(raw, self.params.min_effective_ros_m_per_min, self.params.max_ros_m_per_min),
                0.0,
            )
            ros_grid[g.index, r_src_s:r_src_e, c_src_s:c_src_e] = bounded
        return ros_grid

    @staticmethod
    def _source_burnout_time(
        t_0: float,
        fuel_avail: float,
        fuel_rate: float | None,
        is_burning_src: bool,
    ) -> float:
        """Return continuous natural burnout elapsed time (min) for an active burning cell."""
        if not is_burning_src or fuel_rate is None or fuel_rate <= 0.0:
            return math.inf
        return t_0 + max(0.0, float(fuel_avail)) / float(fuel_rate)

    def _resolve_candidate_arrival(
        self,
        t_0: float,
        prog_0: float,
        dist_m: float,
        rate: float,
        *,
        t_end: float,
        t_sup: float,
        t_burnout: float,
        is_burning_src: bool,
    ) -> float | None:
        """Evaluate whether a directed link reaches its neighbour within the source active window.

        Boundary conventions:
            - Outer interval window: propagation requires ``t_cand <= t_end``.
            - Suppression cutoff (strict pre-suppression): propagation requires
              ``t_cand < t_sup - _TIME_TOL`` (if ``t_cand == t_sup``, suppression
              extinguishes the front before target ignition commits).
            - Natural fuel burnout: if ``t_burnout < t_cand - _TIME_TOL``, survival
              past burnout follows ``params.front_persistence_policy`` evaluated
              using the fractional progress reached at ``t_burnout``.
        """
        rem_dist = max(0.0, dist_m * (1.0 - prog_0))
        t_cand = t_0 + rem_dist / rate
        if t_cand > t_end:
            return None
        if t_sup <= t_end + _SUPPRESSION_WINDOW_TOL:
            if t_sup <= t_0 + _TIME_TOL or t_cand > t_sup - _TIME_TOL:
                return None
        if is_burning_src and t_burnout < t_cand - _TIME_TOL:
            burn_dt = max(0.0, t_burnout - t_0)
            p_burn = prog_0 + (rate * burn_dt) / dist_m
            policy = self.params.front_persistence_policy
            if policy == FrontPersistencePolicy.CANCEL_ON_BURNOUT:
                return None
            if policy == FrontPersistencePolicy.PERSIST_PAST_BOUNDARY:
                if p_burn < self.params.front_persistence_min_progress - _PROG_TOL:
                    return None
            elif policy == FrontPersistencePolicy.PERSIST_AFTER_LAUNCH:
                if p_burn <= _PROG_TOL:
                    return None
        return t_cand

    def _resolve_end_of_step_progress(
        self,
        t_0: float,
        prog_0: float,
        dist_m: float,
        rate: float,
        *,
        t_end: float,
        t_sup: float,
        t_burnout: float,
        is_burning_src: bool,
    ) -> float:
        """Compute end-of-interval persistent fractional link progress respecting cutoffs."""
        if rate <= 0.0 or t_end <= t_0:
            return 0.0
        if t_sup <= t_end + _SUPPRESSION_WINDOW_TOL:
            return 0.0
        p_end = min(1.0 - _PROG_TOL, prog_0 + (rate * (t_end - t_0)) / dist_m)
        if not is_burning_src or t_burnout >= t_end - _TIME_TOL:
            return p_end
        burn_dt = max(0.0, t_burnout - t_0)
        p_burn = prog_0 + (rate * burn_dt) / dist_m
        policy = self.params.front_persistence_policy
        if policy == FrontPersistencePolicy.CANCEL_ON_BURNOUT:
            return 0.0
        if policy == FrontPersistencePolicy.PERSIST_PAST_BOUNDARY:
            return p_end if p_burn >= self.params.front_persistence_min_progress - _PROG_TOL else 0.0
        if policy == FrontPersistencePolicy.PERSIST_AFTER_LAUNCH:
            return p_end if p_burn > _PROG_TOL else 0.0
        return p_end

    def propose_spread(
        self,
        current_state: SimulationState,
        environment: SpreadEnvironment,
        rng: np.random.Generator,
    ) -> SpreadProposal:
        """Advance piecewise-constant MTT front across interval [t_start, t_end)."""
        if not self.params.enable_spotting:
            del rng  # Strictly deterministic solver when spotting is disabled.

        if not self._initialized:
            self.initialize_run(current_state, environment.dataset)

        assert self._arrival_time is not None
        assert self._parent_row is not None
        assert self._parent_col is not None
        assert self._arrival_dir is not None
        assert self._edge_progress is not None
        assert self._prev_burning_mask is not None

        rows, cols = current_state.shape
        if self._arrival_time.shape != (rows, cols):
            raise ValueError(
                f"PhysicsInformedSpreadModel initialized for shape {self._arrival_time.shape}, "
                f"cannot advance state with shape {(rows, cols)}."
            )
        if not self._arrival_time.flags.writeable or not self._edge_progress.flags.writeable:
            raise RuntimeError(
                "Cannot advance a frozen PhysicsInformedSpreadModel snapshot; "
                "call clone_runtime() first."
            )
        dt_min = float(environment.grid.step_minutes)
        t_start = float(environment.elapsed_minutes)
        t_end = t_start + dt_min

        # Resolve wind forcing for this interval (no silent zero-wind fallback).
        ws_step = environment.weather_step
        if ws_step is None and environment.dataset.weather is not None:
            if environment.step in environment.dataset.weather.records["step"].values:
                ws_step = environment.dataset.weather.get_step(environment.step)
        wind_speed, wind_from_deg, wind_prov, wind_ref_h, wind_h_sem = _resolve_wind(
            ws_step, self.estimated_profile
        )
        waf = (
            float(self.params.wind_adjustment_factor)
            if self.params.wind_adjustment_factor is not None
            else 1.0
        )
        self._wind_history.append(
            {
                "step": environment.step,
                "t_start_min": t_start,
                "raw_wind_speed_m_s": round(wind_speed, 4),
                "adjusted_wind_speed_m_s": round(wind_speed * waf, 4),
                "wind_speed_m_s": round(wind_speed, 4),
                "wind_direction_from_deg": round(wind_from_deg, 4),
                "wind_reference_height_m": wind_ref_h,
                "wind_height_semantics": wind_h_sem,
                "wind_adjustment_factor": self.params.wind_adjustment_factor,
                "provenance": wind_prov,
            }
        )

        burning_now = current_state.cell_state == int(CellState.BURNING)
        unburned_now = (current_state.cell_state == int(CellState.UNBURNED)) & (
            current_state.fuel_remaining > np.float32(0.0)
        )

        # Clear any link whose target is no longer eligible unburned fuel.
        for g in self._geom:
            dr, dc = g.drow, g.dcol
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)
            target_ok = unburned_now[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
            cur_p = self._edge_progress[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
            self._edge_progress[g.index, r_src_s:r_src_e, c_src_s:c_src_e] = np.where(
                target_ok, cur_p, 0.0
            )

        # Apply FrontPersistencePolicy on cells that transitioned out of BURNING.
        stopped_burning = self._prev_burning_mask & (~burning_now)
        if stopped_burning.any():
            policy = self.params.front_persistence_policy
            if policy == FrontPersistencePolicy.CANCEL_ON_BURNOUT:
                self._edge_progress[:, stopped_burning] = 0.0
            elif policy == FrontPersistencePolicy.PERSIST_PAST_BOUNDARY:
                sub = self._edge_progress[:, stopped_burning]
                self._edge_progress[:, stopped_burning] = np.where(
                    sub >= self.params.front_persistence_min_progress, sub, 0.0
                )
            elif policy == FrontPersistencePolicy.PERSIST_AFTER_LAUNCH:
                pass

        # Unconditionally cancel any outgoing edge progress from SUPPRESSED cells so
        # extinguished fire fronts never continue propagating regardless of policy.
        suppressed_now = current_state.cell_state == int(CellState.SUPPRESSED)
        if suppressed_now.any():
            self._edge_progress[:, suppressed_now] = 0.0

        # Register newly activated scheduled ignitions (step >= 1) at t_start.
        newly_scheduled = burning_now & (~np.isfinite(self._arrival_time))
        if newly_scheduled.any():
            self._arrival_time[newly_scheduled] = t_start

        persisting_mask = (~burning_now) & ((self._edge_progress > 0.0).any(axis=0))
        if not burning_now.any() and not persisting_mask.any():
            self._prev_burning_mask = burning_now.copy()
            self._last_ros_grid = None
            return SpreadProposal(
                proposed_ignitions=np.zeros((rows, cols), dtype=bool),
                model_name=self.model_name,
                model_kind=self.model_kind,
                metadata={"active_burning": 0, "persisting_fronts": 0, "arrived_this_interval": 0},
                ignition_times_minutes=(
                    np.full((rows, cols), np.inf, dtype=np.float64)
                    if self.params.allow_substep_chaining
                    else None
                ),
            )

        ros_grid = self._compute_step_ros_grid(wind_speed, wind_from_deg, current_state)
        self._last_ros_grid = ros_grid

        # Drop any detached persisting link whose current interval ROS is zero.
        if persisting_mask.any():
            zero_detached = persisting_mask[None, :, :] & (ros_grid <= 0.0)
            if zero_detached.any():
                self._edge_progress[zero_detached] = 0.0

        pos_ros = ros_grid > 0.0
        if pos_ros.any():
            self._max_ros_observed = max(self._max_ros_observed, float(ros_grid[pos_ros].max()))
            self._mean_ros_active_sum += float(ros_grid[pos_ros].mean())
            self._ros_step_samples += 1

        # Push initial candidate arrivals from BURNING cells and surviving persisting links.
        # Every source cell (initial or secondary chained hop) enforces its own active
        # burning window [t_0, min(t_sup, t_burnout)) with strict pre-suppression boundary
        # convention (t_cand < t_sup - _TIME_TOL) and FrontPersistencePolicy at natural burnout.
        cutoff_map = environment.suppression_cutoff_minutes
        fuel_rate = environment.fuel_consumption_rate_kg_m2_per_min
        suppressed_during_step = (
            (np.isfinite(cutoff_map) & (cutoff_map <= t_end + _SUPPRESSION_WINDOW_TOL))
            if cutoff_map is not None
            else np.zeros((rows, cols), dtype=bool)
        )
        burned_out_midstep = np.zeros((rows, cols), dtype=bool)

        # Heap tuple: (t_cand, target_r, target_c, dir_idx, src_r, src_c)
        heap: list[tuple[float, int, int, int, int, int]] = []
        active_sources = burning_now | ((self._edge_progress > 0.0).any(axis=0))
        src_rs, src_cs = np.nonzero(active_sources)
        for sr, sc in zip(src_rs.tolist(), src_cs.tolist()):
            is_burning_src = bool(burning_now[sr, sc])
            t_sup_src = (
                float(cutoff_map[sr, sc])  # type: ignore[index]
                if cutoff_map is not None and np.isfinite(cutoff_map[sr, sc])
                else math.inf
            )
            t_burnout_src = self._source_burnout_time(
                t_start, float(current_state.fuel_remaining[sr, sc]), fuel_rate, is_burning_src
            )
            if is_burning_src and t_burnout_src < t_end - _TIME_TOL:
                burned_out_midstep[sr, sc] = True
            for g in self._geom:
                prog = float(self._edge_progress[g.index, sr, sc])
                if not is_burning_src and prog <= 0.0:
                    continue
                rate = float(ros_grid[g.index, sr, sc])
                if rate <= 0.0:
                    continue
                t_cand = self._resolve_candidate_arrival(
                    t_start,
                    prog,
                    g.distance_m,
                    rate,
                    t_end=t_end,
                    t_sup=t_sup_src,
                    t_burnout=t_burnout_src,
                    is_burning_src=is_burning_src,
                )
                if t_cand is not None:
                    heapq.heappush(
                        heap,
                        (t_cand, sr + g.drow, sc + g.dcol, g.index, sr, sc),
                    )

        claimed = np.zeros((rows, cols), dtype=bool)
        new_active_start_times: dict[tuple[int, int], float] = {}

        while heap:
            t_cand, tr, tc, dir_idx, sr, sc = heapq.heappop(heap)
            if not unburned_now[tr, tc]:
                continue
            if claimed[tr, tc]:
                continue
            if t_cand >= self._arrival_time[tr, tc]:
                continue

            claimed[tr, tc] = True
            self._arrival_time[tr, tc] = t_cand
            self._parent_row[tr, tc] = sr
            self._parent_col[tr, tc] = sc
            self._arrival_dir[tr, tc] = dir_idx
            new_active_start_times[(tr, tc)] = t_cand

            if self.params.allow_substep_chaining and t_cand < t_end:
                t_sup_sec = (
                    float(cutoff_map[tr, tc])  # type: ignore[index]
                    if cutoff_map is not None and np.isfinite(cutoff_map[tr, tc])
                    else math.inf
                )
                t_burnout_sec = self._source_burnout_time(
                    t_cand, float(current_state.fuel_remaining[tr, tc]), fuel_rate, True
                )
                if t_burnout_sec < t_end - _TIME_TOL:
                    burned_out_midstep[tr, tc] = True
                for g in self._geom:
                    rate = float(ros_grid[g.index, tr, tc])
                    if rate <= 0.0:
                        continue
                    nr, nc = tr + g.drow, tc + g.dcol
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    if not unburned_now[nr, nc] or claimed[nr, nc]:
                        continue
                    t_next = self._resolve_candidate_arrival(
                        t_cand,
                        0.0,
                        g.distance_m,
                        rate,
                        t_end=t_end,
                        t_sup=t_sup_sec,
                        t_burnout=t_burnout_sec,
                        is_burning_src=True,
                    )
                    if t_next is not None and t_next < self._arrival_time[nr, nc]:
                        heapq.heappush(heap, (t_next, nr, nc, g.index, tr, tc))

        # Advance link progress over remaining interval duration for all incomplete links
        # (both currently BURNING sources and surviving detached persisting fronts).
        still_unburned = unburned_now & (~claimed)
        for g in self._geom:
            dr, dc = g.drow, g.dcol
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)

            prev_p = self._edge_progress[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
            active_links = (
                (burning_now[r_src_s:r_src_e, c_src_s:c_src_e] | (prev_p > 0.0))
                & still_unburned[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
                & (ros_grid[g.index, r_src_s:r_src_e, c_src_s:c_src_e] > 0.0)
            )
            inc = ros_grid[g.index, r_src_s:r_src_e, c_src_s:c_src_e] * dt_min / g.distance_m
            updated_p = np.minimum(1.0 - _PROG_TOL, prev_p + inc)
            self._edge_progress[g.index, r_src_s:r_src_e, c_src_s:c_src_e] = np.where(
                active_links, updated_p, 0.0
            )

        # Apply mid-interval burnout persistence rule to initially burning sources that
        # exhausted their fuel strictly before t_end.
        init_midstep_burnout = burning_now & burned_out_midstep & (~suppressed_during_step)
        if init_midstep_burnout.any():
            b_rs, b_cs = np.nonzero(init_midstep_burnout)
            for sr, sc in zip(b_rs.tolist(), b_cs.tolist()):
                t_burnout_src = self._source_burnout_time(
                    t_start, float(current_state.fuel_remaining[sr, sc]), fuel_rate, True
                )
                t_sup_src = (
                    float(cutoff_map[sr, sc])  # type: ignore[index]
                    if cutoff_map is not None and np.isfinite(cutoff_map[sr, sc])
                    else math.inf
                )
                for g in self._geom:
                    nr, nc = sr + g.drow, sc + g.dcol
                    if not (0 <= nr < rows and 0 <= nc < cols) or not still_unburned[nr, nc]:
                        self._edge_progress[g.index, sr, sc] = 0.0
                        continue
                    rate = float(ros_grid[g.index, sr, sc])
                    if rate <= 0.0:
                        self._edge_progress[g.index, sr, sc] = 0.0
                        continue
                    # Reconstruct prog_0 before the vectorized increment above.
                    inc_here = rate * dt_min / g.distance_m
                    p_after = float(self._edge_progress[g.index, sr, sc])
                    prog_0 = max(0.0, p_after - inc_here) if p_after > 0.0 else 0.0
                    if p_after >= 1.0 - _PROG_TOL:
                        # Recover exact prog_0 safely when clipped at 1 - _PROG_TOL.
                        prog_0 = min(prog_0, 1.0 - _PROG_TOL)
                    self._edge_progress[g.index, sr, sc] = self._resolve_end_of_step_progress(
                        t_start,
                        prog_0,
                        g.distance_m,
                        rate,
                        t_end=t_end,
                        t_sup=t_sup_src,
                        t_burnout=t_burnout_src,
                        is_burning_src=True,
                    )

        # Sub-step fractional progress for cells that newly arrived at t_cand < t_end,
        # bounded by each secondary cell's own suppression and natural burnout cutoffs.
        if self.params.allow_substep_chaining and new_active_start_times:
            for (ar, ac), t_arr in new_active_start_times.items():
                if t_end <= t_arr:
                    continue
                t_sup_sec = (
                    float(cutoff_map[ar, ac])  # type: ignore[index]
                    if cutoff_map is not None and np.isfinite(cutoff_map[ar, ac])
                    else math.inf
                )
                t_burnout_sec = self._source_burnout_time(
                    t_arr, float(current_state.fuel_remaining[ar, ac]), fuel_rate, True
                )
                for g in self._geom:
                    rate = float(ros_grid[g.index, ar, ac])
                    if rate <= 0.0:
                        continue
                    nr, nc = ar + g.drow, ac + g.dcol
                    if 0 <= nr < rows and 0 <= nc < cols and still_unburned[nr, nc]:
                        self._edge_progress[g.index, ar, ac] = self._resolve_end_of_step_progress(
                            t_arr,
                            0.0,
                            g.distance_m,
                            rate,
                            t_end=t_end,
                            t_sup=t_sup_sec,
                            t_burnout=t_burnout_sec,
                            is_burning_src=True,
                        )

        # Unconditionally clear outgoing fronts from cells suppressed during this step
        # so they never persist into subsequent intervals.
        if suppressed_during_step.any():
            self._edge_progress[:, suppressed_during_step] = 0.0

        # Stage 5B (optional): Separate physics-informed four-stage firebrand spotting.
        # Runs strictly after direct MTT arrival resolution so it never overrides direct
        # Moore-8 surface spread or masks water-barrier corner topology.
        spotting_attempts_meta: tuple[dict[str, Any], ...] = ()
        spotting_ignited_coords: tuple[tuple[int, int], ...] = ()
        spotting_step_counts: dict[str, int] = {}
        if self.params.enable_spotting and burning_now.any():
            assert self._elev is not None
            assert self._elev_valid is not None
            assert self._moist_arr is not None
            assert self._moisture_factor is not None
            assert self._class_mult is not None

            w_east, w_north = wind_from_deg_to_enu_vector(wind_from_deg)
            f_wind_head, _ = compute_wind_factor(
                wind_speed, wind_from_deg, float(w_east), float(w_north), self.params
            )
            if self._dataset_has_fuel_layer:
                fuel_for_spot = current_state.fuel_remaining.astype(np.float64, copy=False)
            else:
                assert self._profile_fuel_arr is not None
                fuel_for_spot = np.where(
                    current_state.fuel_remaining > np.float32(0.0),
                    self._profile_fuel_arr,
                    0.0,
                )
            f_fuel_src = compute_fuel_factor(fuel_for_spot, self.params)
            intrinsic_head_ros = np.where(
                burning_now,
                self.params.base_ros_m_per_min
                * float(f_wind_head)
                * f_fuel_src
                * self._moisture_factor
                * self._class_mult,
                0.0,
            )

            spot_res = execute_spotting_step(
                step=environment.step,
                t_start_min=t_start,
                dt_min=dt_min,
                burning_mask=burning_now,
                claimed_direct_mask=claimed,
                cell_state=current_state.cell_state,
                fuel_remaining=fuel_for_spot,
                moisture_arr=self._moist_arr,
                elev_arr=self._elev,
                elev_valid=self._elev_valid,
                landcover_arr=self._landcover_arr,
                canopy_arr=self._canopy_arr,
                ros_grid=ros_grid,
                grid=environment.grid,
                wind_speed_m_s=wind_speed * waf,
                wind_direction_from_deg=wind_from_deg,
                weather_step=ws_step,
                suppression_cutoff_minutes=cutoff_map,
                fuel_rate_kg_m2_per_min=fuel_rate,
                params=self.params.spotting_params,
                rng=rng,
                intrinsic_head_ros=intrinsic_head_ros,
            )

            if spot_res.ignited_mask.any():
                s_rs, s_cs = np.nonzero(spot_res.ignited_mask)
                spot_coords_list: list[tuple[int, int]] = []
                for tr, tc in zip(s_rs.tolist(), s_cs.tolist()):
                    t_spot = float(spot_res.ignition_times_minutes[tr, tc])
                    claimed[tr, tc] = True
                    self._arrival_time[tr, tc] = t_spot
                    self._parent_row[tr, tc] = int(spot_res.source_rows[tr, tc])
                    self._parent_col[tr, tc] = int(spot_res.source_cols[tr, tc])
                    self._arrival_dir[tr, tc] = -2  # Sentinel for firebrand spot ignition
                    new_active_start_times[(tr, tc)] = t_spot
                    spot_coords_list.append((tr, tc))
                spotting_ignited_coords = tuple(spot_coords_list)

            self._spotting_potential_events += spot_res.potential_firebrand_events
            self._spotting_successful_landings += spot_res.successful_landings
            self._spotting_successful_ignitions += spot_res.successful_spot_ignitions
            self._spotting_failed_attempts += spot_res.failed_ignition_attempts
            self._spotting_across_water += spot_res.spot_fires_across_water
            self._spotting_across_non_burnable += spot_res.spot_fires_across_non_burnable

            spotting_attempts_meta = tuple(
                rec.to_metadata_dict() for rec in spot_res.attempt_records
            )
            spotting_step_counts = {
                "potential_firebrand_events": spot_res.potential_firebrand_events,
                "successful_landings": spot_res.successful_landings,
                "successful_spot_ignitions": spot_res.successful_spot_ignitions,
                "failed_ignition_attempts": spot_res.failed_ignition_attempts,
                "spot_fires_across_water": spot_res.spot_fires_across_water,
                "spot_fires_across_non_burnable": spot_res.spot_fires_across_non_burnable,
            }

        self._prev_burning_mask = (
            (burning_now | claimed) & (~suppressed_during_step) & (~burned_out_midstep)
        )

        step_ignition_times: np.ndarray | None = None
        if self.params.allow_substep_chaining:
            step_ignition_times = np.full((rows, cols), np.inf, dtype=np.float64)
            for (ar, ac), t_arr in new_active_start_times.items():
                step_ignition_times[ar, ac] = float(t_arr)

        proposal_meta: dict[str, Any] = {
            "t_start_min": t_start,
            "t_end_min": t_end,
            "wind_speed_m_s": wind_speed,
            "adjusted_wind_speed_m_s": wind_speed * waf,
            "wind_direction_from_deg": wind_from_deg,
            "persisting_source_cells": int(persisting_mask.sum()),
            "arrived_this_interval": int(claimed.sum()),
        }
        if spotting_attempts_meta or spotting_step_counts:
            proposal_meta["spotting_attempts"] = spotting_attempts_meta
            proposal_meta["spotting_ignited_coords"] = spotting_ignited_coords
            proposal_meta["spotting_summary"] = spotting_step_counts

        return SpreadProposal(
            proposed_ignitions=claimed,
            model_name=self.model_name,
            model_kind=self.model_kind,
            metadata=proposal_meta,
            ignition_times_minutes=step_ignition_times,
        )

    def clone_runtime(
        self,
        *,
        retain_history: bool = True,
        freeze_dynamic: bool = False,
    ) -> PhysicsInformedSpreadModel:
        """Return an isolated clone sharing only read-only static spatial caches.

        Every dynamic mutable buffer (all 12 attributes including ``_last_ros_grid``)
        is copied independently. When ``freeze_dynamic=True``, copied dynamic arrays
        and nested Python containers (``_wind_history``, parameter dicts, and
        capability report dicts) are marked read-only so checkpointed snapshots
        cannot be mutated in place; when ``freeze_dynamic=False``, all dynamic
        buffers and containers are returned as fresh mutable copies.
        """
        from dataclasses import replace as _dc_replace

        from fireline.simulation.checkpoint import freeze_nested, thaw_nested

        clone = object.__new__(PhysicsInformedSpreadModel)

        # Immutable configuration references (nested dicts frozen on snapshot, thawed on clone).
        params_copy = _dc_replace(
            self.params,
            landcover_class_multipliers=thaw_nested(dict(self.params.landcover_class_multipliers)),
        )
        if freeze_dynamic:
            object.__setattr__(
                params_copy,
                "landcover_class_multipliers",
                freeze_nested(self.params.landcover_class_multipliers),
            )
        clone.params = params_copy
        clone.input_mode = self.input_mode

        if self.estimated_profile is not None:
            prof_copy = _dc_replace(
                self.estimated_profile,
                landcover_fuel_load_kg_m2=thaw_nested(
                    dict(self.estimated_profile.landcover_fuel_load_kg_m2)
                ),
            )
            if freeze_dynamic:
                object.__setattr__(
                    prof_copy,
                    "landcover_fuel_load_kg_m2",
                    freeze_nested(self.estimated_profile.landcover_fuel_load_kg_m2),
                )
            clone.estimated_profile = prof_copy
        else:
            clone.estimated_profile = None
        clone.fuel_moisture_multiplier = float(self.fuel_moisture_multiplier)

        # Static spatial caches: verify read-only before sharing across branches.
        clone._initialized = bool(self._initialized)
        if self._capability_report is not None:
            cap = self._capability_report
            conv = freeze_nested if freeze_dynamic else thaw_nested
            clone._capability_report = _dc_replace(
                cap,
                measured_inputs=conv(dict(cap.measured_inputs)),
                derived_inputs=conv(dict(cap.derived_inputs)),
                estimated_or_synthetic_inputs=conv(dict(cap.estimated_or_synthetic_inputs)),
                applied_estimated_profile=(
                    conv(dict(cap.applied_estimated_profile))
                    if cap.applied_estimated_profile is not None
                    else None
                ),
                applied_scenario_overrides=conv(dict(cap.applied_scenario_overrides)),
                wind_height_metadata=conv(dict(cap.wind_height_metadata)),
            )
        else:
            clone._capability_report = None
        clone._geom = self._geom
        clone._dataset_has_fuel_layer = bool(self._dataset_has_fuel_layer)
        for attr in (
            "_elev",
            "_elev_valid",
            "_dir_slope_factor",
            "_link_valid_static",
            "_moisture_factor",
            "_moist_arr",
            "_class_mult",
            "_landcover_arr",
            "_canopy_arr",
            "_profile_fuel_arr",
        ):
            arr = getattr(self, attr)
            if arr is not None and arr.flags.writeable:
                ro = np.array(arr, copy=True)
                ro.setflags(write=False)
                setattr(clone, attr, ro)
            else:
                setattr(clone, attr, arr)

        def _dup_dyn(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            out = np.array(arr, copy=True)
            if freeze_dynamic:
                out.setflags(write=False)
            return out

        # All 12 dynamic mutable runtime attributes.
        clone._arrival_time = _dup_dyn(self._arrival_time)
        clone._parent_row = _dup_dyn(self._parent_row)
        clone._parent_col = _dup_dyn(self._parent_col)
        clone._arrival_dir = _dup_dyn(self._arrival_dir)
        clone._edge_progress = _dup_dyn(self._edge_progress)
        clone._prev_burning_mask = _dup_dyn(self._prev_burning_mask)
        clone._last_ros_grid = _dup_dyn(self._last_ros_grid)
        if not retain_history:
            clone._wind_history = () if freeze_dynamic else []
        elif freeze_dynamic:
            clone._wind_history = tuple(freeze_nested(dict(entry)) for entry in self._wind_history)  # type: ignore[assignment]
        else:
            clone._wind_history = [thaw_nested(dict(entry)) for entry in self._wind_history]
        clone._effective_moisture_multiplier = float(self._effective_moisture_multiplier)
        clone._max_ros_observed = float(self._max_ros_observed)
        clone._mean_ros_active_sum = float(self._mean_ros_active_sum)
        clone._ros_step_samples = int(self._ros_step_samples)
        clone._spotting_potential_events = int(self._spotting_potential_events)
        clone._spotting_successful_landings = int(self._spotting_successful_landings)
        clone._spotting_successful_ignitions = int(self._spotting_successful_ignitions)
        clone._spotting_failed_attempts = int(self._spotting_failed_attempts)
        clone._spotting_across_water = int(self._spotting_across_water)
        clone._spotting_across_non_burnable = int(self._spotting_across_non_burnable)
        return clone

    def has_active_fronts(self, state: SimulationState) -> bool:
        """Return True if any fire cells or persisting post-burnout fronts can propagate."""
        if state.burning_count > 0:
            return True
        if (
            not self._initialized
            or self._edge_progress is None
            or self.params.front_persistence_policy == FrontPersistencePolicy.CANCEL_ON_BURNOUT
        ):
            return False

        rows, cols = state.shape
        unburned_ok = (state.cell_state == int(CellState.UNBURNED)) & (
            state.fuel_remaining > np.float32(0.0)
        )
        policy = self.params.front_persistence_policy
        min_prog = self.params.front_persistence_min_progress

        for g in self._geom:
            dr, dc = g.drow, g.dcol
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)

            prog = self._edge_progress[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
            if policy == FrontPersistencePolicy.PERSIST_PAST_BOUNDARY:
                prog_ok = prog >= min_prog
            else:
                prog_ok = prog > 0.0
            if not prog_ok.any():
                continue
            dst_ok = unburned_ok[r_dst_s:r_dst_e, c_dst_s:c_dst_e]
            if self._last_ros_grid is not None:
                ros_ok = self._last_ros_grid[g.index, r_src_s:r_src_e, c_src_s:c_src_e] > 0.0
            elif self._link_valid_static is not None:
                ros_ok = self._link_valid_static[g.index, r_src_s:r_src_e, c_src_s:c_src_e]
            else:
                ros_ok = True
            if (prog_ok & dst_ok & ros_ok).any():
                return True
        return False

    def get_arrival_time_minutes(self) -> np.ndarray:
        """Return defensive read-only copy of fire-front arrival times (min; inf if unreached)."""
        if self._arrival_time is None:
            raise RuntimeError("PhysicsInformedSpreadModel has not been initialized yet.")
        out = self._arrival_time.copy()
        out.setflags(write=False)
        return out

    def get_spotting_summary(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.params.enable_spotting),
            "potential_firebrand_events": self._spotting_potential_events,
            "successful_landings": self._spotting_successful_landings,
            "successful_spot_ignitions": self._spotting_successful_ignitions,
            "failed_ignition_attempts": self._spotting_failed_attempts,
            "spot_fires_across_water": self._spotting_across_water,
            "spot_fires_across_non_burnable": self._spotting_across_non_burnable,
        }

    def get_spread_diagnostics(self) -> dict[str, Any]:
        if self._arrival_time is None:
            return {}
        finite = np.isfinite(self._arrival_time)
        out: dict[str, Any] = {
            "solver_formulation": SOLVER_FORMULATION_NAME,
            "front_persistence_policy": self.params.front_persistence_policy.value,
            "front_persistence_min_progress": self.params.front_persistence_min_progress,
            "arrived_cell_count": int(finite.sum()),
            "unarrived_cell_count": int((~finite).sum()),
            "min_arrival_time_min": round(float(self._arrival_time[finite].min()), 4)
            if finite.any()
            else None,
            "max_arrival_time_min": round(float(self._arrival_time[finite].max()), 4)
            if finite.any()
            else None,
            "max_ros_observed_m_per_min": round(self._max_ros_observed, 4),
            "mean_active_ros_m_per_min": round(
                self._mean_ros_active_sum / self._ros_step_samples, 4
            )
            if self._ros_step_samples > 0
            else 0.0,
            "effective_moisture_multiplier": self._effective_moisture_multiplier,
        }
        if self.params.enable_spotting or self._spotting_potential_events > 0:
            out["spotting"] = self.get_spotting_summary()
        return out

    def get_capability_report(self) -> dict[str, Any]:
        return self._capability_report.to_dict() if self._capability_report else {}

    def get_effective_config(self) -> dict[str, Any]:
        return self.params.to_dict()

    def get_forcing_summary(self) -> dict[str, Any]:
        if not self._wind_history:
            return {"steps_recorded": 0}
        raw_speeds = [w["raw_wind_speed_m_s"] for w in self._wind_history]
        adj_speeds = [w["adjusted_wind_speed_m_s"] for w in self._wind_history]
        return {
            "steps_recorded": len(self._wind_history),
            "temporal_assumption": "piecewise_constant_per_10min_interval",
            "wind_reference_height_m": self._wind_history[0]["wind_reference_height_m"],
            "wind_height_semantics": self._wind_history[0]["wind_height_semantics"],
            "wind_adjustment_factor": self.params.wind_adjustment_factor,
            "wind_adjustment_provenance": self.params.wind_adjustment_provenance,
            "wind_speed_min_m_s": min(raw_speeds),
            "wind_speed_max_m_s": max(raw_speeds),
            "adjusted_wind_speed_min_m_s": min(adj_speeds),
            "adjusted_wind_speed_max_m_s": max(adj_speeds),
            "first_step": self._wind_history[0],
            "last_step": self._wind_history[-1],
        }

    def get_limitations(self) -> tuple[str, ...]:
        spotting_note = (
            "Firebrand spotting enabled via reduced-order Albini/NWCG & Schroeder-inspired "
            "approximation (stand tree height, species, DBH, particle size, and wind gusts are "
            "unavailable; results are NOT calibrated historical spot predictions)."
            if self.params.enable_spotting
            else "Does not model super-links, ember spotting, crown-fire transition, or radiant preheating."
        )
        return (
            f"Solver is an {SOLVER_FORMULATION_NAME}, NOT classical continuous-wavelet Finney (2002) FlamMap MTT (up to ~8.21% octagonal path anisotropy).",
            "Reduced-order factorized ROS model; NOT a calibrated Rothermel (1972) fuel-bed or midflame-wind implementation.",
            (
                "Slope factor F_slope = clip(exp(c_up*max(0,tan(theta)) - c_down*max(0,-tan(theta))), 0.25, 6.0) "
                "is an uncalibrated tangent-gradient heuristic (NOT equivalent to Noble et al. 1980 exp(0.069*theta_deg))."
            ),
            f"Wind adjustment factor: {self.params.wind_adjustment_factor} ({self.params.wind_adjustment_provenance}).",
            f"Source-cell burnout front-persistence policy: {self.params.front_persistence_policy.value} (min_progress={self.params.front_persistence_min_progress}).",
            "Piecewise-constant environmental forcing within each 10-minute interval.",
            spotting_note,
            f"Calibration status: {self.params.calibration_status}.",
        )

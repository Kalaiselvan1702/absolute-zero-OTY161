"""Phase 10 Physical Resource Productivity, Water Hydraulics, Fatigue & Coalition Physics.

Implements literature-grounded, strictly ``UNCALIBRATED`` reduced-order physical
models locked to FIRELINE's canonical ``100 m x 100 m`` (``10,000 m^2 = 1.0 ha``)
grid cells and ``600 s`` (``10 min``) simulation timesteps.

All outputs carry ``calibration_status = "UNCALIBRATED"`` because published North
American / international references (NWCG, NFPA, Broyles 2011, Holmes & Calkin 2013,
Campbell et al. 2017, Tobler 1993, Byram 1959) have not been calibrated against
Ooty/Nilgiris field wildfire suppression logs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fireline.agents.contracts import AgentRuntimeState
from fireline.contracts.resources import (
    CapabilityContract,
    ResourceCategory,
    ResourceLifecycleState,
)

# Exact physical & grid constants
CALIBRATION_STATUS: str = "UNCALIBRATED"
CHAIN_TO_METERS: float = 20.1168
US_GALLON_TO_LITRES: float = 3.785411784
STANDARD_CELL_SIZE_M: float = 100.0
STANDARD_CELL_AREA_M2: float = 10_000.0
STANDARD_CELL_AREA_HA: float = 1.0
STANDARD_STEP_SECONDS: float = 600.0
STANDARD_STEP_MINUTES: float = 10.0
STANDARD_BASE_EFFORT_UNITS: float = 18.0

HAND_CREW_MAX_INTENSITY_KW_PER_M: float = 346.0
MECHANIZED_MAX_INTENSITY_KW_PER_M: float = 1730.0
NWCG_WORK_REST_RATIO: float = 2.0

# ESA WorldCover 2021 landcover code -> canonical fuel-production class
LANDCOVER_TO_FUEL_CLASS: dict[int, str] = {
    10: "timber",
    20: "brush",
    30: "grass",
    40: "grass",
    50: "grass",
    60: "grass",
    90: "timber",
    100: "timber",
}

_VALID_ATTACK_MODES = frozenset({"HEAD", "DIRECT_FLANK", "REAR", "INDIRECT"})
_TIME_EPS = 1e-12
_EFFORT_EPS = 1e-9


# ---------------------------------------------------------------------------
# 1. Exact Unit Conversions
# ---------------------------------------------------------------------------


def chains_per_hour_to_m_per_600s(chains_per_hour: float) -> float:
    """Convert NWCG handline production from chains/hour to meters per 600 s step."""
    val = float(chains_per_hour)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"chains_per_hour must be finite >= 0, got {chains_per_hour!r}")
    return val * CHAIN_TO_METERS / 6.0


def gallons_to_litres(us_gallons: float) -> float:
    """Convert US gallons to litres using the exact SI factor (3.785411784 L/gal)."""
    val = float(us_gallons)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"us_gallons must be finite >= 0, got {us_gallons!r}")
    return val * US_GALLON_TO_LITRES


def gpm_to_litres_per_min(gpm: float) -> float:
    """Convert US gallons/minute to litres/minute."""
    return gallons_to_litres(gpm)


def handline_m_per_600s_to_effort_rate_units_per_min(
    prod_m_per_600s: float,
    *,
    cell_edge_m: float = STANDARD_CELL_SIZE_M,
    base_effort_units_per_cell: float = STANDARD_BASE_EFFORT_UNITS,
    step_minutes: float = STANDARD_STEP_MINUTES,
) -> float:
    """Map physical line production (m / 600 s) onto FIRELINE effort units / min.

    For the canonical 100 m cell, 18.0 effort units, and 10 min (600 s) step:
        rate_units_per_min = (P / 10.0) * (18.0 / 100.0) = 0.018 * P
    """
    p = float(prod_m_per_600s)
    edge = float(cell_edge_m)
    base = float(base_effort_units_per_cell)
    step_m = float(step_minutes)
    if not math.isfinite(p) or p < 0.0:
        raise ValueError(f"prod_m_per_600s must be finite >= 0, got {prod_m_per_600s!r}")
    if not math.isfinite(edge) or edge <= 0.0:
        raise ValueError(f"cell_edge_m must be > 0, got {cell_edge_m!r}")
    if not math.isfinite(base) or base <= 0.0:
        raise ValueError(f"base_effort_units_per_cell must be > 0, got {base_effort_units_per_cell!r}")
    if not math.isfinite(step_m) or step_m <= 0.0:
        raise ValueError(f"step_minutes must be > 0, got {step_minutes!r}")
    return (p / step_m) * (base / edge)


def resolve_fuel_class(
    *,
    fuel_class: str | None = None,
    landcover_code: int | None = None,
) -> str:
    """Resolve canonical fuel class ('grass', 'brush', 'timber', 'chaparral') cleanly."""
    if fuel_class is not None and str(fuel_class).strip():
        return str(fuel_class).strip().lower()
    if landcover_code is not None:
        return LANDCOVER_TO_FUEL_CLASS.get(int(landcover_code), "timber")
    return "timber"


# ---------------------------------------------------------------------------
# 2. Terrain Slope, Foot Speed & Intensity Safety Gating
# ---------------------------------------------------------------------------


def compute_tobler_foot_speed_m_s(
    slope_deg: float,
    *,
    off_path_factor: float = 0.60,
    on_path_base_km_h: float = 6.0,
) -> float:
    """Tobler (1993) hiking speed in m/s with optional off-path wildland factor."""
    s_deg = float(slope_deg)
    if not math.isfinite(s_deg):
        raise ValueError(f"slope_deg must be finite, got {slope_deg!r}")
    off_f = float(off_path_factor)
    if not math.isfinite(off_f) or not (0.0 < off_f <= 1.0):
        raise ValueError(f"off_path_factor must be in (0, 1], got {off_path_factor!r}")
    slope_tan = math.tan(math.radians(max(-80.0, min(80.0, s_deg))))
    km_h = float(on_path_base_km_h) * math.exp(-3.5 * abs(slope_tan + 0.05)) * off_f
    return km_h / 3.6


def compute_slope_productivity_factor(
    slope_deg: float,
    max_traversable_slope_deg: float = 40.0,
    *,
    category: ResourceCategory = ResourceCategory.GROUND_CREW,
) -> float:
    """Return dimensionless line-production multiplier in [0, 1] for terrain slope.

    Returns 0.0 strictly when ``slope_deg > max_traversable_slope_deg``.
    """
    s_deg = abs(float(slope_deg))
    max_deg = float(max_traversable_slope_deg)
    if not math.isfinite(s_deg) or not math.isfinite(max_deg) or max_deg <= 0.0:
        raise ValueError(f"Invalid slope parameters: slope={slope_deg!r}, max={max_traversable_slope_deg!r}")
    if s_deg > max_deg:
        return 0.0
    if s_deg <= 2.0:
        return 1.0
    decay_rate = 0.032 if category == ResourceCategory.SPECIALIST_SUPPRESSION_TEAM else 0.022
    return max(0.25, math.exp(-decay_rate * (s_deg - 2.0)))


def compute_effective_fireline_intensity_kw_per_m(
    fuel_load_kg_m2: float,
    head_ros_m_per_min: float,
    *,
    flaming_front_surface_fraction: float = 0.30,
    attack_mode: str = "DIRECT_FLANK",
    flank_ros_multiplier: float = 0.45,
    rear_ros_multiplier: float = 0.20,
    heat_of_combustion_kj_per_kg: float = 18_000.0,
) -> float:
    """Compute Byram fireline intensity separating flaming-front surface fuel & attack mode.

    Addresses the Workstream D audit finding that evaluating Byram intensity on total
    cell fuel load at full head-fire ROS locks out all hand crews even on moderate fires.
    """
    mode = str(attack_mode).strip().upper()
    if mode not in _VALID_ATTACK_MODES:
        raise ValueError(f"attack_mode must be one of {sorted(_VALID_ATTACK_MODES)}, got {attack_mode!r}")
    if mode == "INDIRECT":
        return 0.0
    w_tot = float(fuel_load_kg_m2)
    ros = float(head_ros_m_per_min)
    surf_frac = float(flaming_front_surface_fraction)
    if not (math.isfinite(w_tot) and math.isfinite(ros) and math.isfinite(surf_frac)):
        return 0.0
    if w_tot <= 0.0 or ros <= 0.0 or surf_frac <= 0.0:
        return 0.0
    surf_frac = min(1.0, surf_frac)
    mode_mult = {
        "HEAD": 1.0,
        "DIRECT_FLANK": float(flank_ros_multiplier),
        "REAR": float(rear_ros_multiplier),
    }[mode]
    w_front = min(w_tot, 4.0) * surf_frac
    ros_m_s = (ros * mode_mult) / 60.0
    return float(heat_of_combustion_kj_per_kg) * w_front * ros_m_s


@dataclass(frozen=True)
class IntensityGateOutcome:
    """Safety gate decision comparing effective fireline intensity to capability ceiling."""

    permitted: bool
    effective_intensity_kw_per_m: float
    limit_kw_per_m: float | None
    margin_kw_per_m: float | None
    attack_mode: str
    recommended_fallback_mode: str | None
    reason: str
    calibration_status: str = CALIBRATION_STATUS


def check_intensity_safety_gate(
    *,
    max_fireline_intensity_kw_per_m: float | None,
    fuel_load_kg_m2: float,
    head_ros_m_per_min: float,
    attack_mode: str = "DIRECT_FLANK",
    flaming_front_surface_fraction: float = 0.30,
    flank_ros_multiplier: float = 0.45,
    rear_ros_multiplier: float = 0.20,
) -> IntensityGateOutcome:
    """Enforce direct-attack fireline intensity limits (346 kW/m crews; 1730 kW/m engines/dozers)."""
    eff_i = compute_effective_fireline_intensity_kw_per_m(
        fuel_load_kg_m2=fuel_load_kg_m2,
        head_ros_m_per_min=head_ros_m_per_min,
        flaming_front_surface_fraction=flaming_front_surface_fraction,
        attack_mode=attack_mode,
        flank_ros_multiplier=flank_ros_multiplier,
        rear_ros_multiplier=rear_ros_multiplier,
    )
    mode = str(attack_mode).strip().upper()
    if max_fireline_intensity_kw_per_m is None:
        return IntensityGateOutcome(
            permitted=True,
            effective_intensity_kw_per_m=eff_i,
            limit_kw_per_m=None,
            margin_kw_per_m=None,
            attack_mode=mode,
            recommended_fallback_mode=None,
            reason="NO_INTENSITY_LIMIT_CONFIGURED",
        )
    limit = float(max_fireline_intensity_kw_per_m)
    margin = limit - eff_i
    if eff_i <= limit + 1e-9:
        return IntensityGateOutcome(
            permitted=True,
            effective_intensity_kw_per_m=eff_i,
            limit_kw_per_m=limit,
            margin_kw_per_m=margin,
            attack_mode=mode,
            recommended_fallback_mode=None,
            reason="WITHIN_INTENSITY_SAFETY_LIMIT",
        )
    # Suggest flanking if head fire exceeded limit and flank would pass, else indirect.
    fallback = "INDIRECT"
    if mode == "HEAD":
        flank_i = compute_effective_fireline_intensity_kw_per_m(
            fuel_load_kg_m2=fuel_load_kg_m2,
            head_ros_m_per_min=head_ros_m_per_min,
            flaming_front_surface_fraction=flaming_front_surface_fraction,
            attack_mode="DIRECT_FLANK",
            flank_ros_multiplier=flank_ros_multiplier,
            rear_ros_multiplier=rear_ros_multiplier,
        )
        if flank_i <= limit + 1e-9:
            fallback = "DIRECT_FLANK"
    return IntensityGateOutcome(
        permitted=False,
        effective_intensity_kw_per_m=eff_i,
        limit_kw_per_m=limit,
        margin_kw_per_m=margin,
        attack_mode=mode,
        recommended_fallback_mode=fallback,
        reason="EXCEEDS_MAX_FIRELINE_INTENSITY",
    )


# ---------------------------------------------------------------------------
# 3. NWCG 2:1 Cumulative Fatigue & Recovery Dynamics
# ---------------------------------------------------------------------------


def compute_fatigue_productivity_multiplier(
    fatigue_fraction: float,
    *,
    threshold_fraction: float = 0.85,
    min_working_multiplier: float = 0.35,
) -> float:
    """Monotonically map cumulative fatigue in [0, 1] to productivity multiplier in [0, 1].

    Returns 0.0 once ``fatigue_fraction >= threshold_fraction`` (mandatory recovery).
    """
    f = float(fatigue_fraction)
    thresh = float(threshold_fraction)
    min_m = float(min_working_multiplier)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise ValueError(f"fatigue_fraction must be in [0, 1], got {fatigue_fraction!r}")
    if not math.isfinite(thresh) or not (0.0 < thresh <= 1.0):
        raise ValueError(f"threshold_fraction must be in (0, 1], got {threshold_fraction!r}")
    if not math.isfinite(min_m) or not (0.0 <= min_m <= 1.0):
        raise ValueError(f"min_working_multiplier must be in [0, 1], got {min_working_multiplier!r}")
    if f >= thresh - 1e-12:
        return 0.0
    progress = f / thresh
    return max(min_m, 1.0 - (1.0 - min_m) * progress)


@dataclass(frozen=True)
class FatigueUpdateOutcome:
    """Result of updating continuous fatigue & NWCG 2:1 work/rest accounting."""

    previous_fatigue_fraction: float
    new_fatigue_fraction: float
    cumulative_work_minutes: float
    cumulative_rest_minutes: float
    productivity_multiplier: float
    requires_recovery: bool
    recommended_lifecycle_state: ResourceLifecycleState
    recommended_rest_minutes: float
    reason: str
    calibration_status: str = CALIBRATION_STATUS


def update_resource_fatigue_and_recovery(
    *,
    activity_kind: str,
    elapsed_seconds: float,
    current_fatigue_fraction: float,
    cumulative_work_minutes: float = 0.0,
    cumulative_rest_minutes: float = 0.0,
    work_rest_ratio: float = NWCG_WORK_REST_RATIO,
    fatigue_threshold_fraction: float = 0.85,
    recovery_clearance_fraction: float = 0.25,
    fatigue_per_600s_work: float = 0.020,
    fatigue_per_600s_travel: float = 0.010,
    recovery_per_600s_rest: float | None = None,
) -> FatigueUpdateOutcome:
    """Advance continuous fatigue accumulator and enforce NWCG 2:1 work/rest recovery.

    Default ``recovery_per_600s_rest = work_rest_ratio * fatigue_per_600s_work`` so
    that 1 unit of rest time offsets ``work_rest_ratio`` (2.0) units of active work time.
    """
    dt_s = float(elapsed_seconds)
    f_prev = float(current_fatigue_fraction)
    w_min = float(cumulative_work_minutes)
    r_min = float(cumulative_rest_minutes)
    ratio = float(work_rest_ratio)
    thresh = float(fatigue_threshold_fraction)
    clear_f = float(recovery_clearance_fraction)

    if not math.isfinite(dt_s) or dt_s < 0.0:
        raise ValueError(f"elapsed_seconds must be >= 0, got {elapsed_seconds!r}")
    if not math.isfinite(f_prev) or not (0.0 <= f_prev <= 1.0):
        raise ValueError(f"current_fatigue_fraction must be in [0, 1], got {current_fatigue_fraction!r}")
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"work_rest_ratio must be > 0, got {work_rest_ratio!r}")

    rec_rate = (
        float(recovery_per_600s_rest)
        if recovery_per_600s_rest is not None
        else ratio * float(fatigue_per_600s_work)
    )
    steps = dt_s / STANDARD_STEP_SECONDS
    dt_min = dt_s / 60.0
    act = str(activity_kind).strip().upper()

    if act in ("SUPPRESSING", "WORKING", "ACTIVE_WORK"):
        f_new = min(1.0, f_prev + float(fatigue_per_600s_work) * steps)
        w_min += dt_min
    elif act in ("TRAVELLING", "MOVING"):
        f_new = min(1.0, f_prev + float(fatigue_per_600s_travel) * steps)
        w_min += dt_min
    elif act in ("RESTING", "RECOVERING", "COOLDOWN"):
        f_new = max(0.0, f_prev - rec_rate * steps)
        r_min += dt_min
    elif act in ("IDLE", "AVAILABLE"):
        f_new = max(0.0, f_prev - 0.5 * rec_rate * steps)
        r_min += 0.5 * dt_min
    elif act == "REFILLING":
        f_new = max(0.0, f_prev - 0.25 * rec_rate * steps)
    else:
        raise ValueError(f"Unsupported activity_kind {activity_kind!r}")

    # Hysteresis: enter recovery at >= threshold, clear only once <= recovery_clearance_fraction
    in_recovery_mode = act in ("RESTING", "RECOVERING")
    if f_new >= thresh - 1e-12:
        requires_recovery = True
        rec_state = ResourceLifecycleState.RECOVERING
        reason = "FATIGUE_THRESHOLD_EXCEEDED_REQUIRES_2_TO_1_REST"
    elif in_recovery_mode and f_new > clear_f + 1e-12:
        requires_recovery = True
        rec_state = ResourceLifecycleState.RECOVERING
        reason = "RECOVERY_IN_PROGRESS_BELOW_CLEARANCE_TARGET"
    else:
        requires_recovery = False
        rec_state = ResourceLifecycleState.AVAILABLE
        reason = "FATIGUE_WITHIN_OPERATIONAL_LIMITS"

    mult = 0.0 if requires_recovery else compute_fatigue_productivity_multiplier(
        f_new, threshold_fraction=thresh
    )
    # Time required to drop to recovery_clearance_fraction + satisfy 2:1 rest deficit
    rest_for_fatigue = (
        max(0.0, (f_new - clear_f) / rec_rate) * STANDARD_STEP_MINUTES
        if rec_rate > 0.0 and f_new > clear_f
        else 0.0
    )
    rest_for_ratio = max(0.0, (w_min / ratio) - r_min)
    rec_rest_min = max(rest_for_fatigue, rest_for_ratio) if requires_recovery else 0.0

    return FatigueUpdateOutcome(
        previous_fatigue_fraction=f_prev,
        new_fatigue_fraction=f_new,
        cumulative_work_minutes=w_min,
        cumulative_rest_minutes=r_min,
        productivity_multiplier=mult,
        requires_recovery=requires_recovery,
        recommended_lifecycle_state=rec_state,
        recommended_rest_minutes=rec_rest_min,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 4. Ground Crew / Dozer Handline Productivity Scaling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductivityOutcome:
    """Scaled physical line production and effort rate for one ground/dozer unit."""

    fuel_class: str
    base_m_per_600s: float
    effective_m_per_600s: float
    effective_rate_units_per_min: float
    derating_factor: float
    slope_factor: float
    fatigue_factor: float
    intensity_gate: IntensityGateOutcome
    reason: str
    calibration_status: str = CALIBRATION_STATUS


def compute_ground_crew_productivity(
    capabilities: CapabilityContract,
    *,
    category: ResourceCategory = ResourceCategory.GROUND_CREW,
    slope_deg: float = 0.0,
    landcover_code: int | None = None,
    fuel_class: str | None = None,
    fuel_load_kg_m2: float = 1.0,
    head_ros_m_per_min: float = 3.0,
    attack_mode: str = "DIRECT_FLANK",
    fatigue_fraction: float = 0.0,
    flaming_front_surface_fraction: float = 0.30,
    cell_edge_m: float = STANDARD_CELL_SIZE_M,
    base_effort_units_per_cell: float = STANDARD_BASE_EFFORT_UNITS,
    step_minutes: float = STANDARD_STEP_MINUTES,
) -> ProductivityOutcome:
    """Compute slope-, fuel-, intensity-, and fatigue-scaled line production & effort rate."""
    f_class = resolve_fuel_class(fuel_class=fuel_class, landcover_code=landcover_code)

    # Resolve base production rate in m / 600 s
    by_fuel = capabilities.line_production_m_per_600s_by_fuel
    if by_fuel:
        if f_class in by_fuel:
            base_m = float(by_fuel[f_class])
        elif "timber" in by_fuel:
            base_m = float(by_fuel["timber"])
        else:
            base_m = float(next(iter(by_fuel.values())))
    elif capabilities.suppression_rate_units_per_min is not None:
        base_m = (
            float(capabilities.suppression_rate_units_per_min)
            * float(step_minutes)
            * float(cell_edge_m)
            / float(base_effort_units_per_cell)
        )
    else:
        base_m = 0.0

    derate = (
        float(capabilities.large_fire_derating_factor)
        if capabilities.large_fire_derating_factor is not None
        else 1.0
    )
    slope_f = compute_slope_productivity_factor(
        slope_deg,
        capabilities.max_traversable_slope_deg,
        category=category,
    )
    thresh_f = (
        float(capabilities.fatigue_threshold_fraction)
        if capabilities.fatigue_threshold_fraction is not None
        else 0.85
    )
    fatigue_f = compute_fatigue_productivity_multiplier(
        fatigue_fraction,
        threshold_fraction=thresh_f,
    )
    gate = check_intensity_safety_gate(
        max_fireline_intensity_kw_per_m=capabilities.max_fireline_intensity_kw_per_m,
        fuel_load_kg_m2=fuel_load_kg_m2,
        head_ros_m_per_min=head_ros_m_per_min,
        attack_mode=attack_mode,
        flaming_front_surface_fraction=flaming_front_surface_fraction,
    )

    if slope_f <= 0.0:
        eff_m = 0.0
        reason = "BLOCKED_BY_MAX_TRAVERSABLE_SLOPE"
    elif not gate.permitted:
        eff_m = 0.0
        reason = f"BLOCKED_BY_INTENSITY_GATE({gate.recommended_fallback_mode})"
    elif fatigue_f <= 0.0:
        eff_m = 0.0
        reason = "BLOCKED_BY_FATIGUE_RECOVERY_THRESHOLD"
    else:
        eff_m = base_m * derate * slope_f * fatigue_f
        reason = "ACTIVE_LINE_PRODUCTION"

    eff_rate = handline_m_per_600s_to_effort_rate_units_per_min(
        eff_m,
        cell_edge_m=cell_edge_m,
        base_effort_units_per_cell=base_effort_units_per_cell,
        step_minutes=step_minutes,
    )
    return ProductivityOutcome(
        fuel_class=f_class,
        base_m_per_600s=base_m,
        effective_m_per_600s=eff_m,
        effective_rate_units_per_min=eff_rate,
        derating_factor=derate,
        slope_factor=slope_f,
        fatigue_factor=fatigue_f,
        intensity_gate=gate,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 5. Fire Engine & Water Tender Hydraulics (Strict Water Conservation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WaterHydraulicsOutcome:
    """Water consumption, effort delivery, and refill gating for water apparatus."""

    water_consumed_litres: float
    remaining_water_litres: float
    effective_application_lpm: float
    effective_suppression_rate_units_per_min: float
    effort_units_applied: float
    active_suppression_seconds: float
    water_exhausted: bool
    requires_refill: bool
    reason: str
    calibration_status: str = CALIBRATION_STATUS


def compute_engine_water_application(
    *,
    tank_capacity_litres: float,
    remaining_water_litres: float,
    sustainable_application_lpm: float,
    litres_per_suppression_unit: float,
    elapsed_seconds: float,
    pump_flow_lpm: float | None = None,
    fatigue_factor: float = 1.0,
    intensity_gate_permitted: bool = True,
    target_distance_cells: int = 1,
    effective_range_cells: int | None = None,
) -> WaterHydraulicsOutcome:
    """Integrate water-limited apparatus suppression strictly conserving tank volume."""
    cap_l = float(tank_capacity_litres)
    rem_l = float(remaining_water_litres)
    app_lpm = float(sustainable_application_lpm)
    lpu = float(litres_per_suppression_unit)
    dt_s = float(elapsed_seconds)
    fat_f = float(fatigue_factor)

    if not math.isfinite(cap_l) or cap_l <= 0.0:
        raise ValueError(f"tank_capacity_litres must be > 0, got {tank_capacity_litres!r}")
    if not math.isfinite(rem_l) or rem_l < -1e-9 or rem_l > cap_l + 1e-6:
        raise ValueError(f"remaining_water_litres ({rem_l}) out of [0, {cap_l}]")
    rem_l = max(0.0, min(cap_l, rem_l))
    if not math.isfinite(app_lpm) or app_lpm <= 0.0:
        raise ValueError(f"sustainable_application_lpm must be > 0, got {sustainable_application_lpm!r}")
    if not math.isfinite(lpu) or lpu <= 0.0:
        raise ValueError(f"litres_per_suppression_unit must be > 0, got {litres_per_suppression_unit!r}")
    if not math.isfinite(dt_s) or dt_s < 0.0:
        raise ValueError(f"elapsed_seconds must be >= 0, got {elapsed_seconds!r}")

    eff_lpm = min(app_lpm, float(pump_flow_lpm)) if pump_flow_lpm is not None else app_lpm
    eff_lpm *= max(0.0, min(1.0, fat_f))
    eff_rate = eff_lpm / lpu if eff_lpm > 0.0 else 0.0

    if not intensity_gate_permitted:
        return WaterHydraulicsOutcome(
            water_consumed_litres=0.0,
            remaining_water_litres=rem_l,
            effective_application_lpm=0.0,
            effective_suppression_rate_units_per_min=0.0,
            effort_units_applied=0.0,
            active_suppression_seconds=0.0,
            water_exhausted=(rem_l <= 1e-9),
            requires_refill=(rem_l <= 1e-9),
            reason="BLOCKED_BY_INTENSITY_GATE",
        )
    if effective_range_cells is not None and int(target_distance_cells) > int(effective_range_cells):
        return WaterHydraulicsOutcome(
            water_consumed_litres=0.0,
            remaining_water_litres=rem_l,
            effective_application_lpm=0.0,
            effective_suppression_rate_units_per_min=0.0,
            effort_units_applied=0.0,
            active_suppression_seconds=0.0,
            water_exhausted=(rem_l <= 1e-9),
            requires_refill=(rem_l <= 1e-9),
            reason="OUT_OF_HOSE_LAY_EFFECTIVE_RANGE",
        )
    if rem_l <= 1e-9 or dt_s <= 0.0 or eff_lpm <= 0.0:
        exhausted = rem_l <= 1e-9
        return WaterHydraulicsOutcome(
            water_consumed_litres=0.0,
            remaining_water_litres=rem_l,
            effective_application_lpm=0.0 if exhausted else eff_lpm,
            effective_suppression_rate_units_per_min=0.0 if exhausted else eff_rate,
            effort_units_applied=0.0,
            active_suppression_seconds=0.0,
            water_exhausted=exhausted,
            requires_refill=exhausted,
            reason="WATER_TANK_EMPTY_REQUIRES_REFILL" if exhausted else "ZERO_ACTIVE_DURATION",
        )

    demanded_l = eff_lpm * (dt_s / 60.0)
    consumed_l = min(rem_l, demanded_l)
    new_rem_l = max(0.0, rem_l - consumed_l)
    active_s = dt_s * (consumed_l / demanded_l) if demanded_l > 0.0 else 0.0
    units_applied = consumed_l / lpu
    exhausted_now = new_rem_l <= 1e-9

    return WaterHydraulicsOutcome(
        water_consumed_litres=consumed_l,
        remaining_water_litres=new_rem_l,
        effective_application_lpm=eff_lpm,
        effective_suppression_rate_units_per_min=eff_rate,
        effort_units_applied=units_applied,
        active_suppression_seconds=active_s,
        water_exhausted=exhausted_now,
        requires_refill=exhausted_now,
        reason="WATER_EXHAUSTED_MID_INTERVAL" if exhausted_now else "WATER_APPLIED",
    )


def compute_refill_duration_minutes(
    litres_needed: float,
    refill_rate_lpm: float,
    *,
    refill_hookup_min: float = 3.0,
) -> float:
    """Compute realistic refill duration (hookup/prime/disconnect + pumping time)."""
    need = float(litres_needed)
    rate = float(refill_rate_lpm)
    hookup = float(refill_hookup_min)
    if not math.isfinite(need) or need < 0.0:
        raise ValueError(f"litres_needed must be >= 0, got {litres_needed!r}")
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"refill_rate_lpm must be > 0, got {refill_rate_lpm!r}")
    if not math.isfinite(hookup) or hookup < 0.0:
        raise ValueError(f"refill_hookup_min must be >= 0, got {refill_hookup_min!r}")
    if need <= 1e-9:
        return 0.0
    return hookup + (need / rate)


@dataclass(frozen=True)
class WaterTransferOutcome:
    """Result of transferring water from a tender to an engine (strictly conserved)."""

    transferred_litres: float
    tender_remaining_litres: float
    engine_remaining_litres: float
    transfer_duration_minutes: float
    reason: str
    calibration_status: str = CALIBRATION_STATUS


def transfer_water_tender_to_engine(
    *,
    tender_remaining_litres: float,
    engine_tank_capacity_litres: float,
    engine_remaining_litres: float,
    transfer_rate_lpm: float = 946.4,
    hookup_min: float = 2.0,
    max_transfer_litres: float | None = None,
) -> WaterTransferOutcome:
    """Transfer water from a tender into an engine tank with exact mass conservation."""
    t_rem = float(tender_remaining_litres)
    e_cap = float(engine_tank_capacity_litres)
    e_rem = float(engine_remaining_litres)
    rate = float(transfer_rate_lpm)
    hook = float(hookup_min)

    if not math.isfinite(t_rem) or t_rem < 0.0:
        raise ValueError(f"tender_remaining_litres must be >= 0, got {tender_remaining_litres!r}")
    if not math.isfinite(e_cap) or e_cap <= 0.0:
        raise ValueError(f"engine_tank_capacity_litres must be > 0, got {engine_tank_capacity_litres!r}")
    if not math.isfinite(e_rem) or e_rem < 0.0 or e_rem > e_cap + 1e-6:
        raise ValueError(f"engine_remaining_litres ({e_rem}) out of [0, {e_cap}]")

    engine_deficit = max(0.0, e_cap - e_rem)
    cap_limit = (
        min(t_rem, engine_deficit, float(max_transfer_litres))
        if max_transfer_litres is not None
        else min(t_rem, engine_deficit)
    )
    transferred = max(0.0, cap_limit)
    if transferred <= 1e-9:
        reason = "TENDER_EMPTY" if t_rem <= 1e-9 else "ENGINE_TANK_ALREADY_FULL"
        return WaterTransferOutcome(
            transferred_litres=0.0,
            tender_remaining_litres=t_rem,
            engine_remaining_litres=e_rem,
            transfer_duration_minutes=0.0,
            reason=reason,
        )
    duration = compute_refill_duration_minutes(
        transferred, rate, refill_hookup_min=hook
    )
    return WaterTransferOutcome(
        transferred_litres=transferred,
        tender_remaining_litres=t_rem - transferred,
        engine_remaining_litres=min(e_cap, e_rem + transferred),
        transfer_duration_minutes=duration,
        reason="WATER_TRANSFERRED",
    )


# ---------------------------------------------------------------------------
# 6. Cooperative Coalition Suppression Aggregation (Zero Double-Counting)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoalitionContributor:
    """Single distinct operational unit contributing to a shared suppression target."""

    unit_id: str
    rate_units_per_min: float
    remaining_capacity_units: float
    effectiveness: float = 1.0
    remaining_water_litres: float | None = None
    litres_per_suppression_unit: float | None = None
    crew_id: str | None = None
    apparatus_id: str | None = None
    personnel_ids: tuple[str, ...] = ()

    @classmethod
    def from_agent_state(
        cls,
        agent: AgentRuntimeState,
        *,
        rate_override_units_per_min: float | None = None,
    ) -> CoalitionContributor:
        prof = getattr(agent.spec, "resource_profile", None)
        lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
        crew_id = prof.crew.crew_id if (prof is not None and prof.crew is not None) else None
        app_id = prof.apparatus.apparatus_id if (prof is not None and prof.apparatus is not None) else None
        p_ids = prof.personnel_ids if prof is not None else ()
        rate = (
            float(rate_override_units_per_min)
            if rate_override_units_per_min is not None
            else float(agent.suppression_rate_units_per_min)
        )
        return cls(
            unit_id=agent.unit_id,
            rate_units_per_min=rate,
            remaining_capacity_units=float(agent.remaining_capacity_units),
            effectiveness=float(agent.suppression_effectiveness),
            remaining_water_litres=agent.remaining_water_litres,
            litres_per_suppression_unit=lpu,
            crew_id=crew_id,
            apparatus_id=app_id,
            personnel_ids=p_ids,
        )

    @property
    def usable_capacity_units(self) -> float:
        cap = max(0.0, float(self.remaining_capacity_units))
        if self.remaining_water_litres is not None and self.litres_per_suppression_unit is not None:
            water_cap = max(0.0, float(self.remaining_water_litres)) / float(
                self.litres_per_suppression_unit
            )
            cap = min(cap, water_cap)
        return cap


@dataclass(frozen=True)
class CoalitionAggregationOutcome:
    """Aggregated cooperative suppression capability without double-counting."""

    contributor_ids: tuple[str, ...]
    total_effective_rate_units_per_min: float
    total_achievable_effort_units: float
    effort_within_window_units: float
    required_remaining_effort_units: float
    coalition_can_complete_cell: bool
    completes_within_window: bool
    estimated_completion_minutes: float | None
    remaining_deficit_units: float
    calibration_status: str = CALIBRATION_STATUS


def aggregate_coalition_suppression_rate(
    contributors: Sequence[CoalitionContributor | AgentRuntimeState],
    *,
    required_effort_units: float = STANDARD_BASE_EFFORT_UNITS,
    current_cell_effort_units: float = 0.0,
    time_window_minutes: float = STANDARD_STEP_MINUTES,
    interference_factor_per_extra_unit: float = 0.0,
) -> CoalitionAggregationOutcome:
    """Aggregate multiple cooperating units cleanly without double-counting.

    Enables legal collaboration of sub-threshold partial-capacity units (e.g., ``13 + 5 = 18``)
    while rejecting duplicate ``unit_id``, ``crew_id``, ``apparatus_id``, or ``personnel_id``
    entries so a crew and its apparatus are never counted twice.
    """
    req_rem = max(0.0, float(required_effort_units) - float(current_cell_effort_units))
    window_min = float(time_window_minutes)
    if not math.isfinite(window_min) or window_min < 0.0:
        raise ValueError(f"time_window_minutes must be >= 0, got {time_window_minutes!r}")
    interf = float(interference_factor_per_extra_unit)
    if not math.isfinite(interf) or not (0.0 <= interf < 1.0):
        raise ValueError(
            f"interference_factor_per_extra_unit must be in [0, 1), got {interference_factor_per_extra_unit!r}"
        )

    normalized: list[CoalitionContributor] = []
    seen_units: set[str] = set()
    seen_crews: set[str] = set()
    seen_apps: set[str] = set()
    seen_pers: set[str] = set()

    for raw in contributors:
        c = (
            CoalitionContributor.from_agent_state(raw)
            if isinstance(raw, AgentRuntimeState)
            else raw
        )
        if c.unit_id in seen_units:
            raise ValueError(f"Duplicate unit_id in coalition (double-count forbidden): {c.unit_id!r}")
        seen_units.add(c.unit_id)
        if c.crew_id is not None:
            if c.crew_id in seen_crews:
                raise ValueError(f"Duplicate crew_id in coalition (double-count forbidden): {c.crew_id!r}")
            seen_crews.add(c.crew_id)
        if c.apparatus_id is not None:
            if c.apparatus_id in seen_apps:
                raise ValueError(
                    f"Duplicate apparatus_id in coalition (double-count forbidden): {c.apparatus_id!r}"
                )
            seen_apps.add(c.apparatus_id)
        for pid in c.personnel_ids:
            if pid in seen_pers:
                raise ValueError(
                    f"Duplicate personnel_id in coalition (double-count forbidden): {pid!r}"
                )
            seen_pers.add(pid)
        normalized.append(c)

    if not normalized:
        return CoalitionAggregationOutcome(
            contributor_ids=(),
            total_effective_rate_units_per_min=0.0,
            total_achievable_effort_units=0.0,
            effort_within_window_units=0.0,
            required_remaining_effort_units=req_rem,
            coalition_can_complete_cell=(req_rem <= _EFFORT_EPS),
            completes_within_window=(req_rem <= _EFFORT_EPS),
            estimated_completion_minutes=(0.0 if req_rem <= _EFFORT_EPS else None),
            remaining_deficit_units=req_rem,
        )

    # Crowding attenuation applies only for >= 2 contributors and never > 1.0 (no free synergy)
    n_active = sum(1 for c in normalized if c.usable_capacity_units > _EFFORT_EPS and c.rate_units_per_min > 0.0)
    crowding_scale = max(0.25, 1.0 - interf * max(0, n_active - 1))

    eff_rates = {
        c.unit_id: max(0.0, float(c.rate_units_per_min)) * float(c.effectiveness) * crowding_scale
        for c in normalized
        if c.usable_capacity_units > _EFFORT_EPS
    }
    max_efforts = {
        c.unit_id: c.usable_capacity_units * float(c.effectiveness)
        for c in normalized
    }
    total_rate = sum(eff_rates.values())
    total_achievable = sum(max_efforts.values())
    can_complete = total_achievable >= req_rem - _EFFORT_EPS

    # Exact piecewise integration across exhaustion breakpoints
    exhaust_times = sorted(
        {
            max_efforts[c.unit_id] / eff_rates[c.unit_id]
            for c in normalized
            if c.unit_id in eff_rates and eff_rates[c.unit_id] > _TIME_EPS
        }
    )

    def _integrate(t_limit: float | None) -> tuple[float, float | None]:
        bps = [0.0] + [t for t in exhaust_times if t_limit is None or t < t_limit]
        if t_limit is not None:
            bps.append(t_limit)
        acc = 0.0
        for t0, t1 in zip(bps, bps[1:]):
            dt = t1 - t0
            if dt <= _TIME_EPS:
                continue
            seg_rate = sum(
                eff_rates[c.unit_id]
                for c in normalized
                if c.unit_id in eff_rates
                and (max_efforts[c.unit_id] / eff_rates[c.unit_id]) > t0 + _TIME_EPS
            )
            if seg_rate <= _TIME_EPS:
                break
            needed = req_rem - acc
            if needed <= _EFFORT_EPS:
                return acc, t0
            if seg_rate * dt >= needed - _EFFORT_EPS:
                return req_rem, t0 + (needed / seg_rate)
            acc += seg_rate * dt
        return acc, (bps[-1] if acc >= req_rem - _EFFORT_EPS else None)

    effort_in_window, comp_in_window = _integrate(window_min)
    _, comp_unbounded = _integrate(None) if can_complete else (total_achievable, None)

    return CoalitionAggregationOutcome(
        contributor_ids=tuple(sorted(c.unit_id for c in normalized)),
        total_effective_rate_units_per_min=total_rate,
        total_achievable_effort_units=total_achievable,
        effort_within_window_units=min(effort_in_window, req_rem),
        required_remaining_effort_units=req_rem,
        coalition_can_complete_cell=can_complete,
        completes_within_window=(comp_in_window is not None),
        estimated_completion_minutes=comp_unbounded,
        remaining_deficit_units=max(0.0, req_rem - total_achievable),
    )


__all__ = [
    "CALIBRATION_STATUS",
    "CHAIN_TO_METERS",
    "CoalitionAggregationOutcome",
    "CoalitionContributor",
    "FatigueUpdateOutcome",
    "HAND_CREW_MAX_INTENSITY_KW_PER_M",
    "IntensityGateOutcome",
    "LANDCOVER_TO_FUEL_CLASS",
    "MECHANIZED_MAX_INTENSITY_KW_PER_M",
    "NWCG_WORK_REST_RATIO",
    "ProductivityOutcome",
    "STANDARD_BASE_EFFORT_UNITS",
    "STANDARD_CELL_AREA_HA",
    "STANDARD_CELL_AREA_M2",
    "STANDARD_CELL_SIZE_M",
    "STANDARD_STEP_MINUTES",
    "STANDARD_STEP_SECONDS",
    "US_GALLON_TO_LITRES",
    "WaterHydraulicsOutcome",
    "WaterTransferOutcome",
    "aggregate_coalition_suppression_rate",
    "chains_per_hour_to_m_per_600s",
    "check_intensity_safety_gate",
    "compute_effective_fireline_intensity_kw_per_m",
    "compute_engine_water_application",
    "compute_fatigue_productivity_multiplier",
    "compute_ground_crew_productivity",
    "compute_refill_duration_minutes",
    "compute_slope_productivity_factor",
    "compute_tobler_foot_speed_m_s",
    "gallons_to_litres",
    "gpm_to_litres_per_min",
    "handline_m_per_600s_to_effort_rate_units_per_min",
    "resolve_fuel_class",
    "transfer_water_tender_to_engine",
    "update_resource_fatigue_and_recovery",
]

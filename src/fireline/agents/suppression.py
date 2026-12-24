"""Explicit numerical suppression mechanics preserving fuel mass conservation."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from fireline.agents.contracts import AgentRuntimeState, ResourceConsumptionRecord
from fireline.agents.resource_physics import (
    CALIBRATION_STATUS,
    check_intensity_safety_gate,
    compute_fatigue_productivity_multiplier,
)

DEFAULT_BASE_EFFORT_THRESHOLD_UNITS: float = 18.0
_TIME_EPS = 1e-12
_EFFORT_EPS = 1e-9


@dataclass(frozen=True)
class SuppressionConfig:
    """Configurable uncalibrated software suppression threshold parameters.

    Equation:
        required_effort_units(r, c) =
            base_effort_threshold_units
            + fuel_effort_scale_units_per_kg_m2 * current_fuel_kg_m2(r, c)

        cap_used = min(remaining_capacity_units, rate_units_per_min * active_minutes,
                       remaining_effort_needed / effectiveness)
        effort_added = effectiveness * cap_used

    A burning cell transitions BURNING -> SUPPRESSED strictly when accumulated
    effort reaches required_effort_units BEFORE natural fuel burnout occurs.
    Unburned fuel in a suppressed cell is preserved (never marked BURNED or consumed).
    """

    base_effort_threshold_units: float = DEFAULT_BASE_EFFORT_THRESHOLD_UNITS
    fuel_effort_scale_units_per_kg_m2: float = 0.0
    provenance_label: str = "SYNTHETIC_SOFTWARE_SUPPRESSION_BASELINE_UNCALIBRATED"
    # Phase 10 optional physical scaling & safety gates (inactive by default for Phase 1-9 parity)
    phase10_physics_enabled: bool = False
    calibration_status: str = CALIBRATION_STATUS
    slope_effort_scale_per_deg: float = 0.0
    flaming_front_surface_fraction: float = 0.30
    enforce_intensity_safety_gates: bool = False
    enforce_fatigue_scaling: bool = False
    landcover_effort_multipliers: Mapping[int, float] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.base_effort_threshold_units)
            or self.base_effort_threshold_units <= 0.0
        ):
            raise ValueError(
                "base_effort_threshold_units must be finite and > 0, "
                f"got {self.base_effort_threshold_units}"
            )
        if (
            not math.isfinite(self.fuel_effort_scale_units_per_kg_m2)
            or self.fuel_effort_scale_units_per_kg_m2 < 0.0
        ):
            raise ValueError(
                "fuel_effort_scale_units_per_kg_m2 must be finite and >= 0, "
                f"got {self.fuel_effort_scale_units_per_kg_m2}"
            )
        if (
            not math.isfinite(self.slope_effort_scale_per_deg)
            or self.slope_effort_scale_per_deg < 0.0
        ):
            raise ValueError(
                "slope_effort_scale_per_deg must be finite and >= 0, "
                f"got {self.slope_effort_scale_per_deg}"
            )
        if (
            not math.isfinite(self.flaming_front_surface_fraction)
            or not (0.0 < self.flaming_front_surface_fraction <= 1.0)
        ):
            raise ValueError(
                "flaming_front_surface_fraction must be finite and in (0, 1], "
                f"got {self.flaming_front_surface_fraction}"
            )
        clean_lc: dict[int, float] = {}
        for k, v in self.landcover_effort_multipliers.items():
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(
                    f"landcover_effort_multipliers[{k}] must be finite > 0, got {v}"
                )
            clean_lc[int(k)] = fv
        object.__setattr__(
            self,
            "landcover_effort_multipliers",
            MappingProxyType(dict(sorted(clean_lc.items()))),
        )

    @property
    def is_threshold_overridden(self) -> bool:
        return abs(self.base_effort_threshold_units - DEFAULT_BASE_EFFORT_THRESHOLD_UNITS) > 1e-12

    def required_effort_units(
        self,
        fuel_kg_m2: float,
        *,
        slope_deg: float = 0.0,
        landcover_code: int | None = None,
    ) -> float:
        base = float(self.base_effort_threshold_units) + (
            float(self.fuel_effort_scale_units_per_kg_m2) * max(0.0, float(fuel_kg_m2))
        )
        if not self.phase10_physics_enabled and self.slope_effort_scale_per_deg <= 0.0 and not self.landcover_effort_multipliers:
            return base
        slope_mult = 1.0 + float(self.slope_effort_scale_per_deg) * max(0.0, abs(float(slope_deg)))
        lc_mult = (
            float(self.landcover_effort_multipliers.get(int(landcover_code), 1.0))
            if landcover_code is not None
            else 1.0
        )
        return base * slope_mult * lc_mult


@dataclass(frozen=True)
class SuppressionApplicationOutcome:
    """Result of one unit applying suppression effort over its active window."""

    capacity_consumed_units: float
    effective_effort_units: float
    new_remaining_capacity_units: float
    new_cell_effort_units: float
    target_suppressed: bool
    completion_elapsed_minutes: float | None
    consumption_record: ResourceConsumptionRecord


def apply_unit_suppression(
    agent: AgentRuntimeState,
    *,
    current_cell_effort_units: float,
    required_effort_units: float,
    step: int,
    active_start_minutes: float,
    interval_end_minutes: float,
    burnout_elapsed_minutes: float | None = None,
    config: SuppressionConfig | None = None,
    cell_fuel_kg_m2: float | None = None,
    cell_head_ros_m_per_min: float | None = None,
    attack_mode: str = "DIRECT_FLANK",
    fatigue_fraction: float | None = None,
) -> SuppressionApplicationOutcome:
    """Apply numerical suppression for one unit strictly over [active_start, t_end]."""
    fatigue_map = {agent.unit_id: float(fatigue_fraction)} if fatigue_fraction is not None else None
    outcomes, new_effort, suppressed, completion_t = resolve_cell_suppression_interval(
        [(agent, active_start_minutes)],
        current_cell_effort_units=current_cell_effort_units,
        required_effort_units=required_effort_units,
        step=step,
        interval_end_minutes=interval_end_minutes,
        burnout_elapsed_minutes=burnout_elapsed_minutes,
        config=config,
        cell_fuel_kg_m2=cell_fuel_kg_m2,
        cell_head_ros_m_per_min=cell_head_ros_m_per_min,
        attack_mode=attack_mode,
        fatigue_fractions=fatigue_map,
    )
    out = outcomes[agent.unit_id]
    return SuppressionApplicationOutcome(
        capacity_consumed_units=out.capacity_consumed_units,
        effective_effort_units=out.effective_effort_units,
        new_remaining_capacity_units=out.new_remaining_capacity_units,
        new_cell_effort_units=new_effort,
        target_suppressed=suppressed,
        completion_elapsed_minutes=completion_t,
        consumption_record=out.consumption_record,
    )


def resolve_cell_suppression_interval(
    unit_windows: Sequence[tuple[AgentRuntimeState, float]],
    *,
    current_cell_effort_units: float,
    required_effort_units: float,
    step: int,
    interval_end_minutes: float,
    burnout_elapsed_minutes: float | None = None,
    config: SuppressionConfig | None = None,
    cell_fuel_kg_m2: float | None = None,
    cell_head_ros_m_per_min: float | None = None,
    attack_mode: str = "DIRECT_FLANK",
    fatigue_fractions: Mapping[str, float] | None = None,
) -> tuple[dict[str, SuppressionApplicationOutcome], float, bool, float | None]:
    """Piecewise-linearly integrate 1+ concurrent units suppressing one target cell.

    Handles staggered arrival times, individual capacity exhaustion breakpoints,
    and natural fuel burnout races cleanly without over-consuming past E_req or t_burnout.
    When optional Phase 10 ``config`` physics are enabled, enforces water-tank bounds,
    fireline intensity safety gates, and NWCG fatigue scaling per unit.

    Returns:
        (outcomes_by_unit_id, final_cell_effort, target_suppressed, completion_time_min)
    """
    if not unit_windows:
        return {}, float(current_cell_effort_units), False, None

    t_end = float(interval_end_minutes)
    t_fire_end = (
        min(t_end, float(burnout_elapsed_minutes))
        if burnout_elapsed_minutes is not None
        else t_end
    )

    ordered = sorted(unit_windows, key=lambda item: (float(item[1]), item[0].unit_id))
    for u, _ in ordered:
        if u.assigned_target is None:
            raise ValueError(f"Unit {u.unit_id!r} has no assigned_target.")
        if not math.isfinite(u.suppression_effectiveness) or u.suppression_effectiveness <= 0.0:
            raise ValueError(
                f"Unit {u.unit_id!r}: suppression_effectiveness must be > 0, "
                f"got {u.suppression_effectiveness}"
            )

    use_phase10 = config is not None and (
        config.phase10_physics_enabled
        or config.enforce_intensity_safety_gates
        or config.enforce_fatigue_scaling
    )

    # Track per-unit remaining capacity, effective rate & expenditure inside this interval.
    rem_cap: dict[str, float] = {}
    unit_rate: dict[str, float] = {}
    for u, _ in ordered:
        cap_u = float(u.remaining_capacity_units)
        rate_u = float(u.suppression_rate_units_per_min)
        if use_phase10 and config is not None:
            prof = getattr(u.spec, "resource_profile", None)
            cap_contract = prof.capabilities if prof is not None else None
            # Water tank capacity gating when water calibration is present
            if (
                u.remaining_water_litres is not None
                and cap_contract is not None
                and cap_contract.litres_per_suppression_unit is not None
            ):
                water_units = max(
                    0.0,
                    float(u.remaining_water_litres) / float(cap_contract.litres_per_suppression_unit),
                )
                cap_u = min(cap_u, water_units)
            # Intensity safety gate
            if (
                (config.phase10_physics_enabled or config.enforce_intensity_safety_gates)
                and cap_contract is not None
                and cap_contract.max_fireline_intensity_kw_per_m is not None
                and cell_fuel_kg_m2 is not None
                and cell_head_ros_m_per_min is not None
            ):
                gate = check_intensity_safety_gate(
                    max_fireline_intensity_kw_per_m=cap_contract.max_fireline_intensity_kw_per_m,
                    fuel_load_kg_m2=float(cell_fuel_kg_m2),
                    head_ros_m_per_min=float(cell_head_ros_m_per_min),
                    attack_mode=attack_mode,
                    flaming_front_surface_fraction=config.flaming_front_surface_fraction,
                )
                if not gate.permitted:
                    rate_u = 0.0
            # Fatigue scaling
            if rate_u > 0.0 and (config.phase10_physics_enabled or config.enforce_fatigue_scaling):
                fat_val: float | None = None
                if fatigue_fractions is not None and u.unit_id in fatigue_fractions:
                    fat_val = float(fatigue_fractions[u.unit_id])
                elif prof is not None and prof.crew is not None and prof.crew.personnel:
                    known_f = [
                        p.fatigue_fraction for p in prof.crew.personnel if p.fatigue_fraction is not None
                    ]
                    if known_f:
                        fat_val = max(known_f)
                if fat_val is not None:
                    thresh = (
                        float(cap_contract.fatigue_threshold_fraction)
                        if (cap_contract is not None and cap_contract.fatigue_threshold_fraction is not None)
                        else 0.85
                    )
                    rate_u *= compute_fatigue_productivity_multiplier(
                        fat_val, threshold_fraction=thresh
                    )
        rem_cap[u.unit_id] = cap_u
        unit_rate[u.unit_id] = rate_u

    cap_used: dict[str, float] = {u.unit_id: 0.0 for u, _ in ordered}
    eff_used: dict[str, float] = {u.unit_id: 0.0 for u, _ in ordered}
    start_t_map: dict[str, float] = {u.unit_id: float(t_s) for u, t_s in ordered}
    last_t_map: dict[str, float] = {u.unit_id: float(t_s) for u, t_s in ordered}

    # Build sorted event breakpoints: unit arrivals, capacity-exhaustion times, and t_fire_end.
    bp_set: set[float] = {t_fire_end}
    for u, t_s in ordered:
        ts = float(t_s)
        if ts < t_fire_end:
            bp_set.add(ts)
            if rem_cap[u.unit_id] > 0.0 and unit_rate[u.unit_id] > 0.0:
                t_exh = ts + rem_cap[u.unit_id] / unit_rate[u.unit_id]
                if t_exh < t_fire_end:
                    bp_set.add(t_exh)
    breakpoints = sorted(bp_set)

    effort = float(current_cell_effort_units)
    req = float(required_effort_units)
    completion_t: float | None = None
    target_suppressed = False

    if effort >= req - _EFFORT_EPS:
        t_first = min(start_t_map.values())
        if burnout_elapsed_minutes is None or t_first < float(burnout_elapsed_minutes) - _EFFORT_EPS:
            target_suppressed = True
            completion_t = t_first
            effort = req
    else:
        for i in range(len(breakpoints) - 1):
            t0 = breakpoints[i]
            t1 = breakpoints[i + 1]
            dt = t1 - t0
            if dt <= _TIME_EPS:
                continue

            active_units = [
                u
                for u, t_s in ordered
                if float(t_s) <= t0 + _TIME_EPS
                and rem_cap[u.unit_id] > _TIME_EPS
                and unit_rate[u.unit_id] > _TIME_EPS
            ]
            if not active_units:
                continue

            total_eff_rate = sum(
                unit_rate[u.unit_id] * u.suppression_effectiveness
                for u in active_units
            )
            rem_needed = max(0.0, req - effort)
            if total_eff_rate <= 0.0 or rem_needed <= _EFFORT_EPS:
                continue

            dt_need = rem_needed / total_eff_rate
            if dt_need <= dt + _TIME_EPS:
                dt_act = min(dt, dt_need)
                t_finish = t0 + dt_act
                for u in active_units:
                    uid = u.unit_id
                    dc = min(rem_cap[uid], unit_rate[uid] * dt_act)
                    rem_cap[uid] = max(0.0, rem_cap[uid] - dc)
                    if rem_cap[uid] <= 1e-12:
                        rem_cap[uid] = 0.0
                    cap_used[uid] += dc
                    eff_used[uid] += dc * u.suppression_effectiveness
                    last_t_map[uid] = t_finish

                # If natural burnout occurs at or before t_finish, natural burnout wins.
                if burnout_elapsed_minutes is not None and t_finish >= float(burnout_elapsed_minutes) - _EFFORT_EPS:
                    effort = min(req, effort + dt_act * total_eff_rate)
                    target_suppressed = False
                    completion_t = None
                else:
                    effort = req
                    target_suppressed = True
                    completion_t = min(t_fire_end, t_finish)
                break

            # Full sub-segment consumed without reaching threshold yet.
            for u in active_units:
                uid = u.unit_id
                dc = min(rem_cap[uid], unit_rate[uid] * dt)
                rem_cap[uid] = max(0.0, rem_cap[uid] - dc)
                if rem_cap[uid] <= 1e-12:
                    rem_cap[uid] = 0.0
                cap_used[uid] += dc
                eff_used[uid] += dc * u.suppression_effectiveness
                last_t_map[uid] = t1
            effort += dt * total_eff_rate

    outcomes: dict[str, SuppressionApplicationOutcome] = {}
    for u, t_s in ordered:
        uid = u.unit_id
        tgt = u.assigned_target
        assert tgt is not None
        t_start_u = float(t_s)
        t_end_u = max(t_start_u, last_t_map[uid])
        # Preserve actual remaining_capacity_units accounting (including water-capped consumption)
        new_rem_cap_actual = max(0.0, float(u.remaining_capacity_units) - cap_used[uid])
        if new_rem_cap_actual <= 1e-12:
            new_rem_cap_actual = 0.0
        rec = ResourceConsumptionRecord(
            step=step,
            start_minutes=t_start_u,
            end_minutes=t_end_u,
            duration_minutes=max(0.0, t_end_u - t_start_u),
            target_row=tgt.fire_row,
            target_col=tgt.fire_col,
            engagement_row=tgt.engagement_row,
            engagement_col=tgt.engagement_col,
            capacity_consumed_units=cap_used[uid],
            effective_effort_units=eff_used[uid],
            remaining_capacity_after_units=new_rem_cap_actual,
        )
        outcomes[uid] = SuppressionApplicationOutcome(
            capacity_consumed_units=cap_used[uid],
            effective_effort_units=eff_used[uid],
            new_remaining_capacity_units=new_rem_cap_actual,
            new_cell_effort_units=effort,
            target_suppressed=target_suppressed,
            completion_elapsed_minutes=completion_t,
            consumption_record=rec,
        )

    return outcomes, effort, target_suppressed, completion_t

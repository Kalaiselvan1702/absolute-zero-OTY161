"""Explicit numerical suppression mechanics preserving fuel mass conservation."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from fireline.agents.contracts import AgentRuntimeState, ResourceConsumptionRecord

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

    @property
    def is_threshold_overridden(self) -> bool:
        return abs(self.base_effort_threshold_units - DEFAULT_BASE_EFFORT_THRESHOLD_UNITS) > 1e-12

    def required_effort_units(self, fuel_kg_m2: float) -> float:
        return float(self.base_effort_threshold_units) + (
            float(self.fuel_effort_scale_units_per_kg_m2) * max(0.0, float(fuel_kg_m2))
        )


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
) -> SuppressionApplicationOutcome:
    """Apply numerical suppression for one unit strictly over [active_start, t_end]."""
    outcomes, new_effort, suppressed, completion_t = resolve_cell_suppression_interval(
        [(agent, active_start_minutes)],
        current_cell_effort_units=current_cell_effort_units,
        required_effort_units=required_effort_units,
        step=step,
        interval_end_minutes=interval_end_minutes,
        burnout_elapsed_minutes=burnout_elapsed_minutes,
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
) -> tuple[dict[str, SuppressionApplicationOutcome], float, bool, float | None]:
    """Piecewise-linearly integrate 1+ concurrent units suppressing one target cell.

    Handles staggered arrival times, individual capacity exhaustion breakpoints,
    and natural fuel burnout races cleanly without over-consuming past E_req or t_burnout.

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

    # Track per-unit remaining capacity & cumulative expenditure inside this interval.
    rem_cap: dict[str, float] = {u.unit_id: float(u.remaining_capacity_units) for u, _ in ordered}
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
            if rem_cap[u.unit_id] > 0.0:
                t_exh = ts + rem_cap[u.unit_id] / u.suppression_rate_units_per_min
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
                if float(t_s) <= t0 + _TIME_EPS and rem_cap[u.unit_id] > _TIME_EPS
            ]
            if not active_units:
                continue

            total_eff_rate = sum(
                u.suppression_rate_units_per_min * u.suppression_effectiveness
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
                    dc = min(rem_cap[uid], u.suppression_rate_units_per_min * dt_act)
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
                dc = min(rem_cap[uid], u.suppression_rate_units_per_min * dt)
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
            remaining_capacity_after_units=rem_cap[uid],
        )
        outcomes[uid] = SuppressionApplicationOutcome(
            capacity_consumed_units=cap_used[uid],
            effective_effort_units=eff_used[uid],
            new_remaining_capacity_units=rem_cap[uid],
            new_cell_effort_units=effort,
            target_suppressed=target_suppressed,
            completion_elapsed_minutes=completion_t,
            consumption_record=rec,
        )

    return outcomes, effort, target_suppressed, completion_t

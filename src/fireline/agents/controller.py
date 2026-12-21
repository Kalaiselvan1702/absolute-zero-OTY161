"""Multi-agent orchestration controller integrated with the 10-minute fire loop."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from fireline.agents.contracts import (
    AgentRuntimeState,
    initialize_agent_states,
    validate_agent_transition,
)
from fireline.agents.dispatch import (
    DispatchConfig,
    DispatchPolicy,
    NearestFeasibleDispatchPolicy,
)
from fireline.agents.events import AgentEvent, AgentEventType
from fireline.agents.movement import advance_agent_movement
from fireline.agents.suppression import (
    DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
    SuppressionConfig,
    resolve_cell_suppression_interval,
)
from fireline.agents.traversability import TraversabilityPolicy, build_traversability_grid
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.units import UnitSpec, UnitStatus
from fireline.simulation.state import CellState, SimulationState

_EPS = 1e-9


@dataclass(frozen=True)
class AgentSystemConfig:
    """Unified configuration for traversability, baseline dispatch, and suppression."""

    traversability: TraversabilityPolicy = field(default_factory=TraversabilityPolicy)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    suppression: SuppressionConfig = field(default_factory=SuppressionConfig)
    allow_same_cell_occupancy: bool = False


@dataclass(frozen=True)
class PreSpreadAgentOutcome:
    """Agent outputs produced during Stages 1-4 before fire propagation."""

    suppressed_mask: np.ndarray
    suppression_completion_minutes: dict[tuple[int, int], float]
    suppression_effort_grid: np.ndarray
    new_agent_events: tuple[AgentEvent, ...]


class MultiAgentController:
    """Deterministic stateful controller executing Stages 1-4 and 6 on the engine clock.

    Interval ordering on [t_k, t_{k+1}):
        Stage 1 (at t_k):       Baseline dispatch (AVAILABLE -> DISPATCHED).
        Stage 2 ([t_k, t_{k+1}): Speed-limited movement (DISPATCHED -> MOVING -> SUPPRESSING).
        Stage 3 (post-arrival):  Suppression effort accumulation & capacity consumption.
        Stage 4 (by t_{k+1}):    Mark BURNING -> SUPPRESSED where effort >= threshold;
                                 transition unit to UNAVAILABLE (exhausted) or COOLDOWN/AVAILABLE.
        Stage 5 (in engine.py):  Fire propagation & prorated/natural fuel consumption.
        Stage 6 (at t_{k+1}):    Cancel MOVING units whose target became BURNED/SUPPRESSED;
                                 decrement cooldown for units already in COOLDOWN at t_k.
        Stage 7 (in engine.py):  Record snapshot & structured event logs.
    """

    def __init__(
        self,
        units: Sequence[UnitSpec],
        dataset: FirelineDataset,
        *,
        config: AgentSystemConfig | None = None,
        dispatch_policy: DispatchPolicy | None = None,
    ) -> None:
        self.config = config or AgentSystemConfig()
        self.dispatch_policy: DispatchPolicy = (
            dispatch_policy or NearestFeasibleDispatchPolicy(self.config.dispatch)
        )
        self.dataset = dataset
        self.states: dict[str, AgentRuntimeState] = initialize_agent_states(
            units,
            dataset.grid,
            allow_same_cell_occupancy=self.config.allow_same_cell_occupancy,
        )
        self.suppression_effort: np.ndarray = np.zeros(dataset.grid.shape, dtype=np.float32)
        self.events: list[AgentEvent] = []
        self.total_capacity_consumed: float = 0.0
        self.targets_suppressed_count: int = 0
        self._suppressed_cells_seen: set[tuple[int, int]] = set()
        self._units_in_cooldown_at_step_start: set[str] = set()

        # Units initialized directly as UNAVAILABLE are logged explicitly at t=0.
        for uid in sorted(self.states):
            u = self.states[uid]
            if u.status == UnitStatus.UNAVAILABLE:
                self._emit(
                    AgentEventType.AGENT_UNAVAILABLE,
                    step=0,
                    elapsed_minutes=0.0,
                    unit_id=uid,
                    prev_status=u.status,
                    new_status=UnitStatus.UNAVAILABLE,
                    position=u.position,
                    reason="INITIAL_STATUS_UNAVAILABLE",
                )

    def _emit(
        self,
        event_type: AgentEventType,
        *,
        step: int,
        elapsed_minutes: float,
        unit_id: str | None = None,
        prev_status: UnitStatus | None = None,
        new_status: UnitStatus | None = None,
        position: tuple[int, int] | None = None,
        target_cell: tuple[int, int] | None = None,
        engagement_cell: tuple[int, int] | None = None,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AgentEvent:
        ev = AgentEvent(
            event_type=event_type,
            step=step,
            elapsed_minutes=elapsed_minutes,
            unit_id=unit_id,
            prev_status=prev_status,
            new_status=new_status,
            position=position,
            target_cell=target_cell,
            engagement_cell=engagement_cell,
            reason=reason,
            metadata=metadata or {},
        )
        self.events.append(ev)
        return ev

    def _transition_unit(
        self,
        unit: AgentRuntimeState,
        new_status: UnitStatus,
        **kwargs: Any,
    ) -> AgentRuntimeState:
        validate_agent_transition(unit.unit_id, unit.status, new_status)
        return replace(unit, status=new_status, **kwargs)

    def _release_target(
        self,
        unit: AgentRuntimeState,
        *,
        step: int,
        elapsed_minutes: float,
        reason: str,
        enter_cooldown: bool,
        new_events: list[AgentEvent],
    ) -> AgentRuntimeState:
        tgt_cell = unit.assigned_target.fire_cell if unit.assigned_target else None
        eng_cell = unit.assigned_target.engagement_cell if unit.assigned_target else None
        prev = unit.status

        if unit.remaining_capacity_units <= _EPS:
            nxt = self._transition_unit(
                unit,
                UnitStatus.UNAVAILABLE,
                remaining_capacity_units=0.0,
                remaining_cooldown_minutes=0.0,
                assigned_target=None,
                planned_route=None,
                route_leg_index=0,
                leg_progress_m=0.0,
                mission_effort_applied_units=0.0,
            )
            new_events.append(
                self._emit(
                    AgentEventType.AGENT_UNAVAILABLE,
                    step=step,
                    elapsed_minutes=elapsed_minutes,
                    unit_id=unit.unit_id,
                    prev_status=prev,
                    new_status=UnitStatus.UNAVAILABLE,
                    position=nxt.position,
                    target_cell=tgt_cell,
                    engagement_cell=eng_cell,
                    reason="CAPACITY_EXHAUSTED",
                )
            )
            return nxt

        if enter_cooldown:
            if unit.cooldown_duration_minutes > _EPS:
                nxt = self._transition_unit(
                    unit,
                    UnitStatus.COOLDOWN,
                    remaining_cooldown_minutes=unit.cooldown_duration_minutes,
                    assigned_target=None,
                    planned_route=None,
                    route_leg_index=0,
                    leg_progress_m=0.0,
                    mission_effort_applied_units=0.0,
                )
                new_events.append(
                    self._emit(
                        AgentEventType.COOLDOWN_STARTED,
                        step=step,
                        elapsed_minutes=elapsed_minutes,
                        unit_id=unit.unit_id,
                        prev_status=prev,
                        new_status=UnitStatus.COOLDOWN,
                        position=nxt.position,
                        target_cell=tgt_cell,
                        engagement_cell=eng_cell,
                        reason=reason,
                        metadata={"cooldown_minutes": unit.cooldown_duration_minutes},
                    )
                )
                return nxt
            nxt = self._transition_unit(
                unit,
                UnitStatus.AVAILABLE,
                remaining_cooldown_minutes=0.0,
                assigned_target=None,
                planned_route=None,
                route_leg_index=0,
                leg_progress_m=0.0,
                mission_effort_applied_units=0.0,
            )
            new_events.append(
                self._emit(
                    AgentEventType.COOLDOWN_COMPLETED,
                    step=step,
                    elapsed_minutes=elapsed_minutes,
                    unit_id=unit.unit_id,
                    prev_status=prev,
                    new_status=UnitStatus.AVAILABLE,
                    position=nxt.position,
                    target_cell=tgt_cell,
                    engagement_cell=eng_cell,
                    reason=f"{reason}_ZERO_COOLDOWN",
                    metadata={"cooldown_minutes": 0.0},
                )
            )
            return nxt

        nxt = self._transition_unit(
            unit,
            UnitStatus.AVAILABLE,
            remaining_cooldown_minutes=0.0,
            assigned_target=None,
            planned_route=None,
            route_leg_index=0,
            leg_progress_m=0.0,
            mission_effort_applied_units=0.0,
        )
        new_events.append(
            self._emit(
                AgentEventType.ASSIGNMENT_CANCELLED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                unit_id=unit.unit_id,
                prev_status=prev,
                new_status=UnitStatus.AVAILABLE,
                position=nxt.position,
                target_cell=tgt_cell,
                engagement_cell=eng_cell,
                reason=reason,
            )
        )
        return nxt

    def unit_snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.states[uid].to_snapshot_dict() for uid in sorted(self.states))

    def step_pre_spread(
        self,
        sim_state: SimulationState,
        *,
        step: int,
        elapsed_start: float,
        dt_minutes: float,
        fuel_consumption_rate_kg_m2_per_min: float | None = None,
    ) -> PreSpreadAgentOutcome:
        """Execute Stages 1-4: dispatch, movement, piecewise suppression, and event times."""
        elapsed_end = elapsed_start + dt_minutes
        new_events: list[AgentEvent] = []
        suppressed_mask = np.zeros(sim_state.shape, dtype=bool)
        completion_times: dict[tuple[int, int], float] = {}

        # Snapshot which units were ALREADY in COOLDOWN at t_k so newly cooled units
        # do not receive a spurious cooldown decrement in the same interval.
        self._units_in_cooldown_at_step_start = {
            uid for uid, u in self.states.items() if u.status == UnitStatus.COOLDOWN
        }

        # Pre-check assigned targets that are no longer BURNING at interval start.
        for uid in sorted(self.states):
            u = self.states[uid]
            if u.assigned_target is not None:
                fr, fc = u.assigned_target.fire_cell
                if int(sim_state.cell_state[fr, fc]) != int(CellState.BURNING):
                    had_effort = u.status == UnitStatus.SUPPRESSING and u.mission_effort_applied_units > _EPS
                    self.states[uid] = self._release_target(
                        u,
                        step=step,
                        elapsed_minutes=elapsed_start,
                        reason="TARGET_NO_LONGER_BURNING_AT_STEP_START",
                        enter_cooldown=had_effort,
                        new_events=new_events,
                    )

        # Build required effort & natural fuel-burnout maps for burning cells.
        burn_rs, burn_cs = np.nonzero(sim_state.cell_state == int(CellState.BURNING))
        req_effort_map = {
            (int(r), int(c)): self.config.suppression.required_effort_units(
                float(sim_state.fuel_remaining[r, c])
            )
            for r, c in zip(burn_rs.tolist(), burn_cs.tolist())
        }
        burnout_map: dict[tuple[int, int], float] = {}
        if fuel_consumption_rate_kg_m2_per_min is not None and fuel_consumption_rate_kg_m2_per_min > 0.0:
            rate_f = float(fuel_consumption_rate_kg_m2_per_min)
            for r, c in zip(burn_rs.tolist(), burn_cs.tolist()):
                burnout_map[(int(r), int(c))] = elapsed_start + (
                    float(sim_state.fuel_remaining[r, c]) / rate_f
                )

        # Stage 1: Baseline dispatch at t_k.
        plan = self.dispatch_policy.plan_dispatch(
            self.states,
            sim_state,
            self.dataset,
            step=step,
            elapsed_minutes=elapsed_start,
            traversability_policy=self.config.traversability,
            required_effort_fn=req_effort_map,
        )
        for rej in plan.rejections:
            new_events.append(
                self._emit(
                    AgentEventType.ASSIGNMENT_REJECTED,
                    step=step,
                    elapsed_minutes=elapsed_start,
                    unit_id=rej.unit_id,
                    target_cell=rej.fire_cell,
                    reason=rej.reason,
                )
            )
        for dec in plan.decisions:
            u = self.states[dec.unit_id]
            prev = u.status
            u_disp = self._transition_unit(
                u,
                UnitStatus.DISPATCHED,
                assigned_target=dec.target,
                planned_route=dec.route,
                route_leg_index=0,
                leg_progress_m=0.0,
                mission_effort_applied_units=0.0,
            )
            self.states[dec.unit_id] = u_disp
            new_events.append(
                self._emit(
                    AgentEventType.ASSIGNMENT_CREATED,
                    step=step,
                    elapsed_minutes=elapsed_start,
                    unit_id=u_disp.unit_id,
                    prev_status=prev,
                    new_status=UnitStatus.DISPATCHED,
                    position=u_disp.position,
                    target_cell=dec.target.fire_cell,
                    engagement_cell=dec.target.engagement_cell,
                    reason=dec.reason,
                    metadata={
                        "target_id": dec.target.target_id,
                        "engagement_distance_m": round(dec.target.engagement_distance_m, 4),
                        "objective_name": dec.objective_name,
                        "objective_value": round(dec.objective_value, 4),
                    },
                )
            )
            new_events.append(
                self._emit(
                    AgentEventType.ROUTE_CALCULATED,
                    step=step,
                    elapsed_minutes=elapsed_start,
                    unit_id=u_disp.unit_id,
                    position=u_disp.position,
                    target_cell=dec.target.fire_cell,
                    engagement_cell=dec.target.engagement_cell,
                    metadata={
                        "waypoint_count": len(dec.route.waypoints),
                        "total_distance_m": round(dec.route.total_distance_m, 4),
                        "total_weighted_cost_m": round(dec.route.total_weighted_cost_m, 4),
                        "estimated_travel_minutes": round(dec.route.estimated_travel_minutes, 4),
                    },
                )
            )

        # Stage 2: Movement progression across [t_k, t_{k+1}).
        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        suppress_windows: list[tuple[str, float]] = []

        for uid in sorted(self.states):
            u = self.states[uid]
            if u.status == UnitStatus.SUPPRESSING and u.assigned_target is not None:
                suppress_windows.append((uid, elapsed_start))
                continue
            if u.status not in (UnitStatus.DISPATCHED, UnitStatus.MOVING):
                continue

            assert u.assigned_target is not None and u.planned_route is not None
            if u.status == UnitStatus.DISPATCHED:
                prev = u.status
                u = self._transition_unit(u, UnitStatus.MOVING)
                self.states[uid] = u
                new_events.append(
                    self._emit(
                        AgentEventType.MOVEMENT_STARTED,
                        step=step,
                        elapsed_minutes=elapsed_start,
                        unit_id=uid,
                        prev_status=prev,
                        new_status=UnitStatus.MOVING,
                        position=u.position,
                        target_cell=u.assigned_target.fire_cell,
                        engagement_cell=u.assigned_target.engagement_cell,
                        reason="DEPARTED_ALONG_PLANNED_ROUTE",
                    )
                )

            other_occupied = {
                other.position for oid, other in self.states.items() if oid != uid
            }
            allowed_goals = (
                (u.assigned_target.fire_cell,)
                if u.assigned_target.engagement_cell == u.assigned_target.fire_cell
                else ()
            )
            trav = build_traversability_grid(
                self.dataset,
                unit_constraints=u.movement_constraints,
                policy=self.config.traversability,
                active_fire_mask=active_fire_mask,
                occupied_cells=set() if self.config.allow_same_cell_occupancy else other_occupied,
                allowed_goal_cells=allowed_goals,
            )
            move_out = advance_agent_movement(
                u,
                dt_minutes=dt_minutes,
                elapsed_start_minutes=elapsed_start,
                traversability=trav,
                occupied_cells=other_occupied,
                allow_same_cell_occupancy=self.config.allow_same_cell_occupancy,
            )
            self.states[uid] = move_out.agent

            if move_out.distance_moved_m > 0.0:
                new_events.append(
                    self._emit(
                        AgentEventType.POSITION_UPDATED,
                        step=step,
                        elapsed_minutes=elapsed_end,
                        unit_id=uid,
                        position=move_out.agent.position,
                        target_cell=u.assigned_target.fire_cell,
                        engagement_cell=u.assigned_target.engagement_cell,
                        metadata={
                            "distance_moved_m": round(move_out.distance_moved_m, 4),
                            "cells_entered": [list(c) for c in move_out.cells_entered],
                            "route_leg_index": move_out.agent.route_leg_index,
                            "leg_progress_m": round(move_out.agent.leg_progress_m, 4),
                        },
                    )
                )

            if move_out.blocked_reason is not None:
                ev_type = (
                    AgentEventType.OCCUPANCY_CONFLICT_RESOLVED
                    if move_out.blocked_reason == "OCCUPANCY_CONFLICT"
                    else AgentEventType.ASSIGNMENT_CANCELLED
                )
                new_events.append(
                    self._emit(
                        ev_type,
                        step=step,
                        elapsed_minutes=elapsed_end,
                        unit_id=uid,
                        position=move_out.agent.position,
                        target_cell=u.assigned_target.fire_cell,
                        engagement_cell=u.assigned_target.engagement_cell,
                        reason=move_out.blocked_reason,
                        metadata={
                            "conflict_cell": (
                                list(move_out.conflict_cell) if move_out.conflict_cell else None
                            )
                        },
                    )
                )
                self.states[uid] = self._release_target(
                    move_out.agent,
                    step=step,
                    elapsed_minutes=elapsed_end,
                    reason=move_out.blocked_reason,
                    enter_cooldown=False,
                    new_events=new_events,
                )
                continue

            if move_out.arrived:
                arr_t = (
                    move_out.arrival_time_minutes
                    if move_out.arrival_time_minutes is not None
                    else elapsed_end
                )
                fc_arr = move_out.agent.assigned_target.fire_cell  # type: ignore[union-attr]
                burnout_t = burnout_map.get(fc_arr)
                if burnout_t is not None and arr_t >= burnout_t - _EPS:
                    new_events.append(
                        self._emit(
                            AgentEventType.AGENT_ARRIVED,
                            step=step,
                            elapsed_minutes=arr_t,
                            unit_id=uid,
                            prev_status=move_out.agent.status,
                            new_status=move_out.agent.status,
                            position=move_out.agent.position,
                            target_cell=fc_arr,
                            engagement_cell=move_out.agent.assigned_target.engagement_cell,  # type: ignore[union-attr]
                            reason="TARGET_BURNED_OUT_UPON_ARRIVAL",
                        )
                    )
                    self.states[uid] = self._release_target(
                        move_out.agent,
                        step=step,
                        elapsed_minutes=arr_t,
                        reason="TARGET_BURNED_OUT_UPON_ARRIVAL",
                        enter_cooldown=False,
                        new_events=new_events,
                    )
                    continue

                prev_st = move_out.agent.status
                u_sup = self._transition_unit(move_out.agent, UnitStatus.SUPPRESSING)
                self.states[uid] = u_sup
                new_events.append(
                    self._emit(
                        AgentEventType.AGENT_ARRIVED,
                        step=step,
                        elapsed_minutes=arr_t,
                        unit_id=uid,
                        prev_status=prev_st,
                        new_status=UnitStatus.SUPPRESSING,
                        position=u_sup.position,
                        target_cell=fc_arr,
                        engagement_cell=u_sup.assigned_target.engagement_cell,  # type: ignore[union-attr]
                        reason="REACHED_ENGAGEMENT_LOCATION",
                    )
                )
                new_events.append(
                    self._emit(
                        AgentEventType.SUPPRESSION_STARTED,
                        step=step,
                        elapsed_minutes=arr_t,
                        unit_id=uid,
                        position=u_sup.position,
                        target_cell=fc_arr,
                        engagement_cell=u_sup.assigned_target.engagement_cell,  # type: ignore[union-attr]
                        reason="ENGAGEMENT_ACTIVE_POST_ARRIVAL",
                    )
                )
                suppress_windows.append((uid, arr_t))

        # Stages 3-4: Piecewise-linear multi-unit suppression grouped by target cell.
        by_target: dict[tuple[int, int], list[tuple[AgentRuntimeState, float]]] = {}
        for uid, act_start in suppress_windows:
            u = self.states[uid]
            assert u.assigned_target is not None
            by_target.setdefault(u.assigned_target.fire_cell, []).append((u, act_start))

        for fc in sorted(by_target):
            fr, fcol = fc
            req_e = req_effort_map.get(
                fc,
                self.config.suppression.required_effort_units(float(sim_state.fuel_remaining[fr, fcol])),
            )
            cur_e = float(self.suppression_effort[fr, fcol])
            burnout_t = burnout_map.get(fc)
            outcomes, final_effort, is_suppressed, t_done = resolve_cell_suppression_interval(
                by_target[fc],
                current_cell_effort_units=cur_e,
                required_effort_units=req_e,
                step=step,
                interval_end_minutes=elapsed_end,
                burnout_elapsed_minutes=burnout_t,
            )
            self.suppression_effort[fr, fcol] = np.float32(final_effort)

            for uid in sorted(outcomes):
                u = self.states[uid]
                assert u.assigned_target is not None
                sup_out = outcomes[uid]
                self.total_capacity_consumed += sup_out.capacity_consumed_units
                u_updated = replace(
                    u,
                    remaining_capacity_units=sup_out.new_remaining_capacity_units,
                    accumulated_suppression_effort_units=(
                        u.accumulated_suppression_effort_units + sup_out.effective_effort_units
                    ),
                    mission_effort_applied_units=(
                        u.mission_effort_applied_units + sup_out.effective_effort_units
                    ),
                    targets_suppressed_count=(
                        u.targets_suppressed_count
                        + (1 if (is_suppressed and sup_out.capacity_consumed_units > 0.0) else 0)
                    ),
                    resource_consumption_history=(
                        *u.resource_consumption_history,
                        sup_out.consumption_record,
                    ),
                )
                self.states[uid] = u_updated

                if sup_out.capacity_consumed_units > 0.0:
                    new_events.append(
                        self._emit(
                            AgentEventType.SUPPRESSION_APPLIED,
                            step=step,
                            elapsed_minutes=sup_out.consumption_record.end_minutes,
                            unit_id=uid,
                            position=u_updated.position,
                            target_cell=fc,
                            engagement_cell=u.assigned_target.engagement_cell,
                            metadata={
                                "effective_effort_units": round(sup_out.effective_effort_units, 6),
                                "cell_effort_total_units": round(final_effort, 6),
                                "required_effort_units": round(req_e, 6),
                                "active_duration_minutes": round(
                                    sup_out.consumption_record.duration_minutes, 4
                                ),
                            },
                        )
                    )
                    new_events.append(
                        self._emit(
                            AgentEventType.CAPACITY_CONSUMED,
                            step=step,
                            elapsed_minutes=sup_out.consumption_record.end_minutes,
                            unit_id=uid,
                            position=u_updated.position,
                            target_cell=fc,
                            engagement_cell=u.assigned_target.engagement_cell,
                            metadata={
                                "capacity_consumed_units": round(sup_out.capacity_consumed_units, 6),
                                "remaining_capacity_units": round(
                                    sup_out.new_remaining_capacity_units, 6
                                ),
                            },
                        )
                    )

            if is_suppressed:
                suppressed_mask[fr, fcol] = True
                t_sup = t_done if t_done is not None else elapsed_end
                completion_times[fc] = t_sup
                if fc not in self._suppressed_cells_seen:
                    self._suppressed_cells_seen.add(fc)
                    self.targets_suppressed_count += 1
                # Credit TARGET_SUPPRESSED to the first active contributor in sorted order.
                for uid in sorted(outcomes):
                    u_now = self.states[uid]
                    if outcomes[uid].capacity_consumed_units > 0.0 or len(outcomes) == 1:
                        new_events.append(
                            self._emit(
                                AgentEventType.TARGET_SUPPRESSED,
                                step=step,
                                elapsed_minutes=t_sup,
                                unit_id=uid,
                                position=u_now.position,
                                target_cell=fc,
                                engagement_cell=(
                                    u_now.assigned_target.engagement_cell
                                    if u_now.assigned_target
                                    else None
                                ),
                                reason="EFFORT_THRESHOLD_REACHED",
                                metadata={
                                    "effort_units": round(final_effort, 6),
                                    "required_effort_units": round(req_e, 6),
                                },
                            )
                        )
                        break
                for uid in sorted(outcomes):
                    u_now = self.states[uid]
                    had_effort = u_now.mission_effort_applied_units > _EPS
                    self.states[uid] = self._release_target(
                        u_now,
                        step=step,
                        elapsed_minutes=t_sup,
                        reason="TARGET_SUPPRESSED",
                        enter_cooldown=had_effort,
                        new_events=new_events,
                    )
            else:
                for uid in sorted(outcomes):
                    u_now = self.states[uid]
                    if u_now.remaining_capacity_units <= _EPS:
                        self.states[uid] = self._release_target(
                            u_now,
                            step=step,
                            elapsed_minutes=(
                                burnout_t
                                if (burnout_t is not None and burnout_t < elapsed_end)
                                else elapsed_end
                            ),
                            reason="CAPACITY_EXHAUSTED_INCOMPLETE_SUPPRESSION",
                            enter_cooldown=False,
                            new_events=new_events,
                        )

        return PreSpreadAgentOutcome(
            suppressed_mask=suppressed_mask,
            suppression_completion_minutes=completion_times,
            suppression_effort_grid=self.suppression_effort.copy(),
            new_agent_events=tuple(new_events),
        )

    def step_post_spread(
        self,
        next_sim_state: SimulationState,
        *,
        step: int,
        elapsed_end: float,
        dt_minutes: float,
    ) -> tuple[AgentEvent, ...]:
        """Execute Stage 6: invalidate burned/suppressed targets & tick active cooldowns."""
        new_events: list[AgentEvent] = []

        for uid in sorted(self.states):
            u = self.states[uid]
            # Cancel units whose target ceased to be BURNING after spread/burnout.
            if (
                u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING)
                and u.assigned_target is not None
            ):
                fr, fc = u.assigned_target.fire_cell
                if int(next_sim_state.cell_state[fr, fc]) != int(CellState.BURNING):
                    had_effort = (
                        u.status == UnitStatus.SUPPRESSING
                        and u.mission_effort_applied_units > _EPS
                    )
                    self.states[uid] = self._release_target(
                        u,
                        step=step,
                        elapsed_minutes=elapsed_end,
                        reason="TARGET_EXTINGUISHED_OR_BURNED_OUT",
                        enter_cooldown=had_effort,
                        new_events=new_events,
                    )
                    continue

            # Decrement cooldown strictly for units that were already in COOLDOWN at t_k.
            if u.status == UnitStatus.COOLDOWN and uid in self._units_in_cooldown_at_step_start:
                new_cd = max(0.0, u.remaining_cooldown_minutes - float(dt_minutes))
                if new_cd <= _EPS:
                    u_avail = self._transition_unit(
                        u,
                        UnitStatus.AVAILABLE,
                        remaining_cooldown_minutes=0.0,
                    )
                    self.states[uid] = u_avail
                    new_events.append(
                        self._emit(
                            AgentEventType.COOLDOWN_COMPLETED,
                            step=step,
                            elapsed_minutes=elapsed_end,
                            unit_id=uid,
                            prev_status=UnitStatus.COOLDOWN,
                            new_status=UnitStatus.AVAILABLE,
                            position=u_avail.position,
                            reason="COOLDOWN_DURATION_ELAPSED",
                        )
                    )
                else:
                    self.states[uid] = replace(u, remaining_cooldown_minutes=new_cd)

        return tuple(new_events)

    def summary(self) -> dict[str, Any]:
        return {
            "dispatch_policy": self.dispatch_policy.policy_name,
            "suppression_provenance": self.config.suppression.provenance_label,
            "base_effort_threshold_units": self.config.suppression.base_effort_threshold_units,
            "default_base_effort_threshold_units": DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
            "fuel_effort_scale_units_per_kg_m2": (
                self.config.suppression.fuel_effort_scale_units_per_kg_m2
            ),
            "is_threshold_overridden": self.config.suppression.is_threshold_overridden,
            "traversability_provenance": self.config.traversability.provenance_note,
            "unit_count": len(self.states),
            "targets_suppressed_count": self.targets_suppressed_count,
            "total_capacity_consumed_units": round(self.total_capacity_consumed, 4),
            "agent_event_count": len(self.events),
            "final_unit_statuses": {
                uid: self.states[uid].status.value for uid in sorted(self.states)
            },
        }

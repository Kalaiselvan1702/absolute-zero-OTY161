"""Multi-agent orchestration controller integrated with the 10-minute fire loop."""
from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.contracts import (
    AgentRuntimeState,
    initialize_agent_states,
    validate_agent_transition,
)
from fireline.agents.dispatch import (
    DispatchConfig,
    DispatchPlan,
    DispatchPolicy,
    NearestFeasibleDispatchPolicy,
)
from fireline.agents.events import AgentEvent, AgentEventType
from fireline.agents.logistics import LogisticsRuntimeManager
from fireline.agents.movement import (
    UnitTravelState,
    advance_agent_movement,
    build_unit_travel_state,
    validate_route_continuity,
)
from fireline.agents.resource_physics import (
    compute_fatigue_productivity_multiplier,
    update_resource_fatigue_and_recovery,
)
from fireline.agents.suppression import (
    DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
    SuppressionConfig,
    resolve_cell_suppression_interval,
)
from fireline.agents.traversability import TraversabilityPolicy, build_traversability_grid
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.units import (
    OperationalResourcePackage,
    ResourceLifecycleState,
    UnitSpec,
    UnitStatus,
    unit_status_to_lifecycle_state,
)
from fireline.simulation.state import CellState, SimulationState

_EPS = 1e-9


@dataclass(frozen=True)
class AgentSystemConfig:
    """Unified configuration for traversability, baseline dispatch, and suppression."""

    traversability: TraversabilityPolicy = field(default_factory=TraversabilityPolicy)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    suppression: SuppressionConfig = field(default_factory=SuppressionConfig)
    allow_same_cell_occupancy: bool = False
    phase10_enabled: bool = False
    enable_fatigue_tracking: bool = False
    fatigue_per_600s_work: float = 0.020
    fatigue_per_600s_travel: float = 0.010
    fatigue_threshold_fraction: float = 0.85
    fatigue_recovery_clearance_fraction: float = 0.25
    work_rest_ratio: float = 2.0


@dataclass(frozen=True)
class PreSpreadAgentOutcome:
    """Agent outputs produced during Stages 1-4 before fire propagation."""

    suppressed_mask: np.ndarray
    suppression_completion_minutes: dict[tuple[int, int], float]
    suppression_effort_grid: np.ndarray
    new_agent_events: tuple[AgentEvent, ...]


@dataclass(frozen=True)
class PreparedPreDispatch:
    """Immutable snapshot of Stage-1 pre-dispatch bookkeeping already executed at t_k.

    Captures cooldown-start tracking, released extinguished targets, required
    suppression efforts, and natural burnout bounds so a STAGE1_PRE_DISPATCH
    checkpoint resumes cleanly at dispatch without repeating step-k cleanup.
    """

    step: int
    elapsed_start: float
    dt_minutes: float
    fuel_consumption_rate_kg_m2_per_min: float | None
    req_effort_map: tuple[tuple[tuple[int, int], float], ...]
    burnout_map: tuple[tuple[tuple[int, int], float], ...]
    pre_dispatch_events: tuple[AgentEvent, ...] = ()

    def req_effort_dict(self) -> dict[tuple[int, int], float]:
        return dict(self.req_effort_map)

    def burnout_dict(self) -> dict[tuple[int, int], float]:
        return dict(self.burnout_map)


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

    _CONTROLLER_ATTRS: frozenset[str] = frozenset(
        {
            "config",
            "dispatch_policy",
            "dataset",
            "states",
            "suppression_effort",
            "events",
            "total_capacity_consumed",
            "targets_suppressed_count",
            "_suppressed_cells_seen",
            "_units_in_cooldown_at_step_start",
            "logistics_manager",
            "fatigue_fractions",
            "cumulative_work_minutes",
            "cumulative_rest_minutes",
            "travel_states",
        }
    )

    def __init__(
        self,
        units: Sequence[UnitSpec | OperationalResourcePackage],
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
        self.suppression_effort: np.ndarray = np.zeros(dataset.grid.shape, dtype=np.float64)
        self.events: list[AgentEvent] = []
        self.total_capacity_consumed: float = 0.0
        self.targets_suppressed_count: int = 0
        self._suppressed_cells_seen: set[tuple[int, int]] = set()
        self._units_in_cooldown_at_step_start: set[str] = set()
        self.logistics_manager: LogisticsRuntimeManager | None = (
            LogisticsRuntimeManager(
                dataset.logistics,
                dataset,
                self.states,
                traversability_policy=self.config.traversability,
            )
            if getattr(dataset, "logistics", None) is not None
            else None
        )
        self.fatigue_fractions: dict[str, float] = {}
        self.cumulative_work_minutes: dict[str, float] = {}
        self.cumulative_rest_minutes: dict[str, float] = {}
        self.travel_states: dict[str, UnitTravelState] = {}
        for uid in sorted(self.states):
            self._init_phase10_unit_tracking(uid, self.states[uid])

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
        kwargs.setdefault("lifecycle_state", unit_status_to_lifecycle_state(new_status))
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
            prof = getattr(unit.spec, "resource_profile", None)
            refill_ok = bool(prof is not None and prof.capabilities.refill_compatible is True)
            has_water_aps = bool(
                self.logistics_manager is not None
                and self.logistics_manager.network.water_access_points
            )
            if (
                self.config.phase10_enabled
                and refill_ok
                and has_water_aps
                and unit.water_tank_capacity_litres is not None
            ):
                nxt = self._transition_unit(
                    unit,
                    UnitStatus.AVAILABLE,
                    remaining_capacity_units=0.0,
                    remaining_water_litres=0.0,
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
                        reason="WATER_TANK_EMPTY_REQUIRES_REFILL",
                    )
                )
                return nxt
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

    def _init_phase10_unit_tracking(self, uid: str, state: AgentRuntimeState) -> None:
        prof = getattr(state.spec, "resource_profile", None)
        init_fat = 0.0
        if prof is not None and prof.crew is not None and prof.crew.personnel:
            init_fat = float(
                max(
                    (float(p.fatigue_fraction) if p.fatigue_fraction is not None else 0.0)
                    for p in prof.crew.personnel
                )
            )
        self.fatigue_fractions.setdefault(uid, max(0.0, min(1.0, init_fat)))
        self.cumulative_work_minutes.setdefault(uid, 0.0)
        self.cumulative_rest_minutes.setdefault(uid, 0.0)

    def add_dynamic_unit(
        self,
        unit: UnitSpec | OperationalResourcePackage,
        *,
        step: int = 0,
        elapsed_minutes: float = 0.0,
    ) -> AgentRuntimeState:
        """Dynamically add a new unit to the active controller roster (Phase 10)."""
        if not self.suppression_effort.flags.writeable:
            raise RuntimeError(
                "Cannot add dynamic unit to a frozen MultiAgentController snapshot; call clone() first."
            )
        new_states = initialize_agent_states(
            [unit],
            self.dataset.grid,
            allow_same_cell_occupancy=self.config.allow_same_cell_occupancy,
        )
        uid, u_state = next(iter(new_states.items()))
        if uid in self.states:
            raise ValueError(f"Dynamic unit {uid!r} already exists in controller roster.")
        if not self.config.allow_same_cell_occupancy:
            occupied = {other.position for other in self.states.values()}
            if u_state.position in occupied:
                raise ValueError(
                    f"Dynamic unit {uid!r} position {u_state.position} conflicts with existing unit."
                )
        self.states[uid] = u_state
        self._init_phase10_unit_tracking(uid, u_state)
        if self.logistics_manager is not None:
            self.logistics_manager.sync_incident_states(self.states)
        self._emit(
            AgentEventType.POSITION_UPDATED,
            step=int(step),
            elapsed_minutes=float(elapsed_minutes),
            unit_id=uid,
            new_status=u_state.status,
            position=u_state.position,
            reason="DYNAMIC_UNIT_ADDED",
        )
        return u_state

    def unit_snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.states[uid].to_snapshot_dict() for uid in sorted(self.states))

    def clone(
        self,
        *,
        retain_history: bool = True,
        dispatch_policy: DispatchPolicy | None = None,
        freeze_buffers: bool = False,
    ) -> MultiAgentController:
        """Create an isolated runtime clone of this controller.

        Args:
            retain_history: When True (continuation mode), copies full ``events``
                history for exact split-run equivalence. When False (lightweight
                counterfactual mode), drops prior event records while retaining
                every runtime/cumulative state variable required for simulation
                and metrics.
            dispatch_policy: Optional override dispatch policy for the cloned
                controller (never mutates the parent controller's policy).
            freeze_buffers: When True, marks ``suppression_effort`` and all nested
                Python containers (``states``, ``events``, tracking sets, and
                traversability multiplier map) read-only inside stored checkpoints;
                when False, thaws them into fresh mutable copies for active execution.

        Note (T1):
            When ``dispatch_policy=None``, the parent's ``self.dispatch_policy``
            reference is aliased directly onto the clone. Existing baseline policies
            (``NearestFeasibleDispatchPolicy``, ``HoldIdleDispatchPolicy``) are
            stateless; any future stateful policy MUST either remain stateless or
            be overridden explicitly via ``dispatch_policy=...`` during rollouts.
        """
        from fireline.simulation.checkpoint import (
            freeze_event,
            freeze_nested,
            thaw_event,
            thaw_nested,
        )

        cloned = object.__new__(MultiAgentController)
        # Defensively copy nested mutable dict inside TraversabilityPolicy.
        trav_copy = replace(
            self.config.traversability,
            landcover_cost_multipliers=thaw_nested(
                dict(self.config.traversability.landcover_cost_multipliers)
            ),
        )
        if freeze_buffers:
            object.__setattr__(
                trav_copy,
                "landcover_cost_multipliers",
                freeze_nested(dict(self.config.traversability.landcover_cost_multipliers)),
            )
        cloned.config = replace(self.config, traversability=trav_copy)
        cloned.dispatch_policy = (
            dispatch_policy if dispatch_policy is not None else self.dispatch_policy
        )
        cloned.dataset = self.dataset

        states_dict = {uid: self.states[uid] for uid in sorted(self.states)}
        cloned.states = MappingProxyType(states_dict) if freeze_buffers else states_dict  # type: ignore[assignment]

        eff = np.array(self.suppression_effort, dtype=np.float64, copy=True)
        if freeze_buffers:
            eff.setflags(write=False)
        cloned.suppression_effort = eff

        if not retain_history:
            cloned.events = () if freeze_buffers else []  # type: ignore[assignment]
        elif freeze_buffers:
            cloned.events = tuple(freeze_event(ev) for ev in self.events)  # type: ignore[assignment]
        else:
            cloned.events = [thaw_event(ev) for ev in self.events]

        cloned.total_capacity_consumed = float(self.total_capacity_consumed)
        cloned.targets_suppressed_count = int(self.targets_suppressed_count)
        cloned._suppressed_cells_seen = (
            frozenset(self._suppressed_cells_seen)  # type: ignore[assignment]
            if freeze_buffers
            else set(self._suppressed_cells_seen)
        )
        cloned._units_in_cooldown_at_step_start = (
            frozenset(self._units_in_cooldown_at_step_start)  # type: ignore[assignment]
            if freeze_buffers
            else set(self._units_in_cooldown_at_step_start)
        )
        cloned.logistics_manager = (
            self.logistics_manager.clone(
                freeze_buffers=freeze_buffers,
                retain_history=retain_history,
            )
            if self.logistics_manager is not None
            else None
        )
        fat_copy = dict(sorted(self.fatigue_fractions.items()))
        work_copy = dict(sorted(self.cumulative_work_minutes.items()))
        rest_copy = dict(sorted(self.cumulative_rest_minutes.items()))
        tv_copy = dict(sorted(self.travel_states.items()))
        cloned.fatigue_fractions = MappingProxyType(fat_copy) if freeze_buffers else fat_copy  # type: ignore[assignment]
        cloned.cumulative_work_minutes = MappingProxyType(work_copy) if freeze_buffers else work_copy  # type: ignore[assignment]
        cloned.cumulative_rest_minutes = MappingProxyType(rest_copy) if freeze_buffers else rest_copy  # type: ignore[assignment]
        cloned.travel_states = MappingProxyType(tv_copy) if freeze_buffers else tv_copy  # type: ignore[assignment]
        return cloned

    def _validate_forced_dispatch_plan(
        self,
        plan: DispatchPlan,
        sim_state: SimulationState,
        *,
        required_effort_fn: Mapping[tuple[int, int], float] | None = None,
    ) -> None:
        """Strictly validate forced Stage-1 dispatch against all policy and route constraints."""
        dcfg = self.config.dispatch
        if self.config.phase10_enabled:
            max_per_target = max(dcfg.max_units_per_target, 4)
        else:
            max_per_target = dcfg.max_units_per_target if dcfg.allow_multi_unit_same_target else 1

        seen_units: set[str] = set()
        target_claims: dict[tuple[int, int], int] = {}
        reserved_eng: dict[tuple[int, int], str] = {}
        for uid, u in self.states.items():
            reserved_eng[u.position] = uid
            if u.assigned_target is not None:
                fc_active = u.assigned_target.fire_cell
                target_claims[fc_active] = target_claims.get(fc_active, 0) + 1
                reserved_eng[u.assigned_target.engagement_cell] = uid

        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        all_positions = {u.position for u in self.states.values()}

        for dec in plan.decisions:
            if dec.unit_id not in self.states:
                raise ValueError(f"Forced dispatch references unknown unit {dec.unit_id!r}.")
            if dec.unit_id in seen_units:
                raise ValueError(f"Forced dispatch contains duplicate assignment for unit {dec.unit_id!r}.")
            seen_units.add(dec.unit_id)

            u = self.states[dec.unit_id]
            if u.status != UnitStatus.AVAILABLE:
                raise ValueError(
                    f"Forced dispatch unit {dec.unit_id!r} is not AVAILABLE (status={u.status.value})."
                )
            if u.remaining_cooldown_minutes > _EPS:
                raise ValueError(
                    f"Forced dispatch unit {dec.unit_id!r} is still in cooldown "
                    f"({u.remaining_cooldown_minutes} min)."
                )
            min_cap = max(1e-12, float(dcfg.min_dispatch_capacity_units))
            if u.remaining_capacity_units < min_cap:
                raise ValueError(
                    f"Forced dispatch unit {dec.unit_id!r} has insufficient remaining capacity "
                    f"({u.remaining_capacity_units} < {min_cap})."
                )

            fr, fc = dec.target.fire_cell
            if not self.dataset.grid.in_bounds(fr, fc):
                raise ValueError(f"Forced dispatch target {(fr, fc)} is out of bounds.")
            if int(sim_state.cell_state[fr, fc]) != int(CellState.BURNING):
                raise ValueError(
                    f"Forced dispatch target {(fr, fc)} is not BURNING at interval start "
                    f"(state={int(sim_state.cell_state[fr, fc])})."
                )

            fire_cell = (fr, fc)
            new_claims = target_claims.get(fire_cell, 0) + 1
            if new_claims > max_per_target:
                raise ValueError(
                    f"Forced dispatch unit {dec.unit_id!r} targeting {fire_cell} violates "
                    f"max_units_per_target={max_per_target} "
                    f"(allow_multi_unit_same_target={dcfg.allow_multi_unit_same_target})."
                )
            target_claims[fire_cell] = new_claims

            if dcfg.require_full_suppression_capacity:
                if required_effort_fn is not None and fire_cell in required_effort_fn:
                    req_e = float(required_effort_fn[fire_cell])
                else:
                    req_e = self.config.suppression.required_effort_units(
                        float(sim_state.fuel_remaining[fr, fc])
                    )
                if u.remaining_capacity_units * u.suppression_effectiveness < req_e - _EPS:
                    raise ValueError(
                        f"Forced dispatch unit {dec.unit_id!r} lacks full suppression capacity "
                        f"for target {fire_cell} (effective={u.remaining_capacity_units * u.suppression_effectiveness:.4f} < {req_e:.4f})."
                    )

            ecell = dec.target.engagement_cell
            if not self.dataset.grid.in_bounds(ecell[0], ecell[1]):
                raise ValueError(f"Forced dispatch engagement cell {ecell} is out of bounds.")
            cheb_dist = max(abs(fr - ecell[0]), abs(fc - ecell[1]))
            if cheb_dist > dcfg.engagement_range_cells:
                raise ValueError(
                    f"Forced dispatch engagement cell {ecell} exceeds "
                    f"engagement_range_cells={dcfg.engagement_range_cells} from {fire_cell}."
                )
            if (
                ecell == fire_cell
                and dcfg.engagement_range_cells > 0
                and not dcfg.allow_direct_target_cell_fallback
            ):
                raise ValueError(
                    f"Forced dispatch direct engagement at active fire cell {fire_cell} is "
                    "disabled (allow_direct_target_cell_fallback=False)."
                )

            if not self.config.allow_same_cell_occupancy:
                holder = reserved_eng.get(ecell)
                if holder is not None and holder != dec.unit_id:
                    raise ValueError(
                        f"Forced dispatch engagement cell {ecell} for unit {dec.unit_id!r} "
                        f"conflicts with cell occupied/reserved by unit {holder!r}."
                    )
                reserved_eng[ecell] = dec.unit_id

            if dec.route is None:
                raise ValueError(
                    f"Forced dispatch decision for unit {dec.unit_id!r} has route=None."
                )
            validate_route_continuity(dec.route)
            if (
                not math.isfinite(dec.route.total_distance_m)
                or dec.route.total_distance_m < 0.0
                or not math.isfinite(dec.route.total_weighted_cost_m)
                or dec.route.total_weighted_cost_m < 0.0
                or not math.isfinite(dec.route.estimated_travel_minutes)
                or dec.route.estimated_travel_minutes < 0.0
            ):
                raise ValueError(
                    f"Forced dispatch route for unit {dec.unit_id!r} contains invalid aggregate route metrics."
                )
            for idx in range(dec.route.num_legs):
                leg_d = float(dec.route.leg_distances_m[idx])
                leg_m = float(dec.route.leg_cost_multipliers[idx])
                leg_t = float(dec.route.leg_travel_times_min[idx])
                if not math.isfinite(leg_d) or leg_d <= 0.0:
                    raise ValueError(
                        f"Forced dispatch route for unit {dec.unit_id!r} has non-positive or "
                        f"non-finite leg_distances_m[{idx}]={leg_d}."
                    )
                if not math.isfinite(leg_m) or leg_m < 1.0 - _EPS:
                    raise ValueError(
                        f"Forced dispatch route for unit {dec.unit_id!r} has invalid "
                        f"leg_cost_multipliers[{idx}]={leg_m} (< 1.0)."
                    )
                if not math.isfinite(leg_t) or leg_t < 0.0:
                    raise ValueError(
                        f"Forced dispatch route for unit {dec.unit_id!r} has invalid "
                        f"leg_travel_times_min[{idx}]={leg_t}."
                    )
            if dec.route.start_cell != u.position:
                raise ValueError(
                    f"Forced dispatch route start {dec.route.start_cell} != unit "
                    f"{dec.unit_id!r} position {u.position}."
                )
            if dec.route.goal_cell != ecell:
                raise ValueError(
                    f"Forced dispatch route goal {dec.route.goal_cell} != engagement cell {ecell}."
                )

            other_occupied = all_positions - {u.position}
            allowed_goals = (fire_cell,) if ecell == fire_cell else ()
            trav = build_traversability_grid(
                self.dataset,
                unit_constraints=u.movement_constraints,
                policy=self.config.traversability,
                active_fire_mask=active_fire_mask,
                occupied_cells=set() if self.config.allow_same_cell_occupancy else other_occupied,
                allowed_goal_cells=allowed_goals,
            )
            wps = dec.route.waypoints
            for idx in range(len(wps) - 1):
                r0, c0 = wps[idx]
                r1, c1 = wps[idx + 1]
                if not self.dataset.grid.in_bounds(r1, c1):
                    raise ValueError(f"Forced dispatch route waypoint {(r1, c1)} out of bounds.")
                if not trav.is_traversable(r1, c1):
                    raise ValueError(
                        f"Forced dispatch route for unit {dec.unit_id!r} enters non-traversable "
                        f"or blocked cell {(r1, c1)}."
                    )
                if abs(r1 - r0) == 1 and abs(c1 - c0) == 1 and not trav.can_step_diagonal(r0, c0, r1, c1):
                    raise ValueError(
                        f"Forced dispatch route for unit {dec.unit_id!r} cuts across blocked "
                        f"diagonal corner {(r0, c0)} -> {(r1, c1)}."
                    )

    def prepare_pre_dispatch(
        self,
        sim_state: SimulationState,
        *,
        step: int,
        elapsed_start: float,
        dt_minutes: float,
        fuel_consumption_rate_kg_m2_per_min: float | None = None,
    ) -> PreparedPreDispatch:
        """Execute Stage-1 pre-dispatch bookkeeping (cleanup & cooldown snapshot).

        Captures the exact boundary immediately preceding new dispatch decisions
        for interval ``[elapsed_start, elapsed_start + dt_minutes)``.
        """
        if not self.suppression_effort.flags.writeable:
            raise RuntimeError(
                "Cannot advance a frozen MultiAgentController snapshot; call clone() first."
            )
        new_events: list[AgentEvent] = []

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
                    had_effort = (
                        u.status == UnitStatus.SUPPRESSING
                        and u.mission_effort_applied_units > _EPS
                    )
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
        req_effort_items = tuple(
            (
                (int(r), int(c)),
                self.config.suppression.required_effort_units(float(sim_state.fuel_remaining[r, c])),
            )
            for r, c in zip(burn_rs.tolist(), burn_cs.tolist())
        )
        burnout_items: list[tuple[tuple[int, int], float]] = []
        if (
            fuel_consumption_rate_kg_m2_per_min is not None
            and fuel_consumption_rate_kg_m2_per_min > 0.0
        ):
            rate_f = float(fuel_consumption_rate_kg_m2_per_min)
            for r, c in zip(burn_rs.tolist(), burn_cs.tolist()):
                burnout_items.append(
                    (
                        (int(r), int(c)),
                        elapsed_start + (float(sim_state.fuel_remaining[r, c]) / rate_f),
                    )
                )

        return PreparedPreDispatch(
            step=int(step),
            elapsed_start=float(elapsed_start),
            dt_minutes=float(dt_minutes),
            fuel_consumption_rate_kg_m2_per_min=(
                float(fuel_consumption_rate_kg_m2_per_min)
                if fuel_consumption_rate_kg_m2_per_min is not None
                else None
            ),
            req_effort_map=req_effort_items,
            burnout_map=tuple(burnout_items),
            pre_dispatch_events=tuple(new_events),
        )

    def apply_logistics_plan(
        self,
        logistics_plan: Any,
        *,
        sim_state: SimulationState,
        step: int,
        elapsed_minutes: float,
    ) -> None:
        """Apply bounded cancellations, depot mobilisations, and water refills on mutable controller."""
        if self.logistics_manager is None or logistics_plan is None:
            return
        self.logistics_manager.sync_incident_states(self.states)
        for rid in getattr(logistics_plan, "cancellations", ()):
            self.logistics_manager.cancel_mobilisation(
                rid, step=step, elapsed_minutes=elapsed_minutes
            )
        for mob in getattr(logistics_plan, "mobilisations", ()):
            self.logistics_manager.request_mobilisation(
                mob.resource_id,
                mob.destination_cell,
                sim_state=sim_state,
                step=step,
                elapsed_minutes=elapsed_minutes,
                incident_states=self.states,
            )
        for rf in getattr(logistics_plan, "refills", ()):
            self.logistics_manager.request_water_refill(
                rf.resource_id,
                sim_state=sim_state,
                incident_states=self.states,
                step=step,
                elapsed_minutes=elapsed_minutes,
                access_id=rf.access_id,
            )

    def execute_post_prepare_pre_spread(
        self,
        sim_state: SimulationState,
        prepared: PreparedPreDispatch,
        *,
        forced_dispatch_plan: DispatchPlan | None = None,
        forced_logistics_plan: Any | None = None,
        include_prepared_events: bool = True,
    ) -> PreSpreadAgentOutcome:
        """Execute Stage-1 dispatch through Stage-4 suppression after bookkeeping."""
        if not self.suppression_effort.flags.writeable:
            raise RuntimeError(
                "Cannot advance a frozen MultiAgentController snapshot; call clone() first."
            )
        from fireline.simulation.checkpoint import thaw_event

        step = prepared.step
        elapsed_start = prepared.elapsed_start
        dt_minutes = prepared.dt_minutes
        elapsed_end = elapsed_start + dt_minutes
        if forced_logistics_plan is not None:
            self.apply_logistics_plan(
                forced_logistics_plan,
                sim_state=sim_state,
                step=step,
                elapsed_minutes=elapsed_start,
            )
        new_events: list[AgentEvent] = (
            [thaw_event(ev) for ev in prepared.pre_dispatch_events]
            if include_prepared_events
            else []
        )
        suppressed_mask = np.zeros(sim_state.shape, dtype=bool)
        completion_times: dict[tuple[int, int], float] = {}
        req_effort_map = prepared.req_effort_dict()
        burnout_map = prepared.burnout_dict()

        # Stage 1: Dispatch at t_k (forced plan overrides policy exactly for this step).
        if forced_dispatch_plan is not None:
            self._validate_forced_dispatch_plan(
                forced_dispatch_plan, sim_state, required_effort_fn=req_effort_map
            )
            plan = forced_dispatch_plan
        else:
            extra_kwargs: dict[str, Any] = {}
            try:
                sig_params = inspect.signature(self.dispatch_policy.plan_dispatch).parameters
                if "burnout_elapsed_minutes_fn" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                ):
                    extra_kwargs["burnout_elapsed_minutes_fn"] = burnout_map
                if "suppression_effort_grid" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                ):
                    extra_kwargs["suppression_effort_grid"] = self.suppression_effort
            except (TypeError, ValueError):
                pass
            plan = self.dispatch_policy.plan_dispatch(
                self.states,
                sim_state,
                self.dataset,
                step=step,
                elapsed_minutes=elapsed_start,
                traversability_policy=self.config.traversability,
                required_effort_fn=req_effort_map,
                **extra_kwargs,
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
            if u.assigned_target is None:
                # Logistics-managed travel (e.g. IN_TRANSIT_TO_WATER) advances in step_post_spread.
                continue

            assert u.planned_route is not None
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
                use_traversability_multipliers=(
                    self.config.traversability.enable_terrain_cost_multipliers
                    if self.config.phase10_enabled or self.config.traversability.enable_terrain_cost_multipliers
                    else False
                ),
            )
            self.states[uid] = move_out.agent
            if self.config.phase10_enabled:
                self.travel_states[uid] = build_unit_travel_state(
                    move_out.agent,
                    current_step=step,
                    elapsed_minutes=elapsed_end,
                    step_minutes=dt_minutes,
                    traversability=trav,
                    actual_arrival_step=(step + 1 if move_out.arrived else None),
                    actual_arrival_minutes=move_out.arrival_time_minutes,
                )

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
            contributors = by_target[fc]
            if self.config.phase10_enabled and self.config.enable_fatigue_tracking:
                scaled_contributors: list[tuple[AgentRuntimeState, float]] = []
                for u_c, act_t in contributors:
                    fat_f = float(self.fatigue_fractions.get(u_c.unit_id, 0.0))
                    fat_mult = compute_fatigue_productivity_multiplier(
                        fat_f,
                        threshold_fraction=self.config.fatigue_threshold_fraction,
                    )
                    if fat_mult > 0.0 and fat_mult < 1.0 - _EPS:
                        scaled_contributors.append(
                            (replace(u_c, suppression_effectiveness=u_c.suppression_effectiveness * fat_mult), act_t)
                        )
                    else:
                        scaled_contributors.append((u_c, act_t))
                contributors = scaled_contributors
            outcomes, final_effort, is_suppressed, t_done = resolve_cell_suppression_interval(
                contributors,
                current_cell_effort_units=cur_e,
                required_effort_units=req_e,
                step=step,
                interval_end_minutes=elapsed_end,
                burnout_elapsed_minutes=burnout_t,
            )
            self.suppression_effort[fr, fcol] = float(final_effort)

            for uid in sorted(outcomes):
                u = self.states[uid]
                assert u.assigned_target is not None
                sup_out = outcomes[uid]
                self.total_capacity_consumed += sup_out.capacity_consumed_units
                next_water_rem = u.remaining_water_litres
                prof = getattr(u.spec, "resource_profile", None)
                lpu = (
                    prof.capabilities.litres_per_suppression_unit
                    if prof is not None
                    else None
                )
                if (
                    next_water_rem is not None
                    and lpu is not None
                    and sup_out.capacity_consumed_units > 0.0
                ):
                    next_water_rem = max(
                        0.0,
                        float(next_water_rem)
                        - (float(sup_out.capacity_consumed_units) * float(lpu)),
                    )
                u_updated = replace(
                    u,
                    remaining_capacity_units=sup_out.new_remaining_capacity_units,
                    remaining_water_litres=next_water_rem,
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
                    prof_now = getattr(u_now.spec, "resource_profile", None)
                    lpu_now = prof_now.capabilities.litres_per_suppression_unit if prof_now is not None else None
                    water_empty = (
                        self.config.phase10_enabled
                        and lpu_now is not None
                        and u_now.remaining_water_litres is not None
                        and u_now.remaining_water_litres <= _EPS
                    )
                    if u_now.remaining_capacity_units <= _EPS or water_empty:
                        self.states[uid] = self._release_target(
                            u_now,
                            step=step,
                            elapsed_minutes=(
                                burnout_t
                                if (burnout_t is not None and burnout_t < elapsed_end)
                                else elapsed_end
                            ),
                            reason=(
                                "WATER_TANK_EMPTY_INCOMPLETE_SUPPRESSION"
                                if water_empty and u_now.remaining_capacity_units > _EPS
                                else "CAPACITY_EXHAUSTED_INCOMPLETE_SUPPRESSION"
                            ),
                            enter_cooldown=False,
                            new_events=new_events,
                        )

        return PreSpreadAgentOutcome(
            suppressed_mask=suppressed_mask,
            suppression_completion_minutes=completion_times,
            suppression_effort_grid=self.suppression_effort.copy(),
            new_agent_events=tuple(new_events),
        )

    def step_pre_spread(
        self,
        sim_state: SimulationState,
        *,
        step: int,
        elapsed_start: float,
        dt_minutes: float,
        fuel_consumption_rate_kg_m2_per_min: float | None = None,
        forced_dispatch_plan: DispatchPlan | None = None,
    ) -> PreSpreadAgentOutcome:
        """Execute Stages 1-4: bookkeeping, dispatch, movement, suppression, and event times."""
        prepared = self.prepare_pre_dispatch(
            sim_state,
            step=step,
            elapsed_start=elapsed_start,
            dt_minutes=dt_minutes,
            fuel_consumption_rate_kg_m2_per_min=fuel_consumption_rate_kg_m2_per_min,
        )
        return self.execute_post_prepare_pre_spread(
            sim_state,
            prepared,
            forced_dispatch_plan=forced_dispatch_plan,
            include_prepared_events=True,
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

            # Decrement cooldown strictly for units that were already in COOLDOWN at t_k
            # (never auto-clearing explicit REFILLING or RECOVERING logistics holds).
            if (
                u.status == UnitStatus.COOLDOWN
                and uid in self._units_in_cooldown_at_step_start
                and u.lifecycle_state not in (ResourceLifecycleState.REFILLING, ResourceLifecycleState.RECOVERING)
            ):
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

        if self.logistics_manager is not None:
            self.logistics_manager.sync_incident_states(self.states)
            self.logistics_manager.step_advance(
                incident_states=self.states,
                sim_state=next_sim_state,
                step=step,
                elapsed_start=float(elapsed_end) - float(dt_minutes),
                elapsed_end=float(elapsed_end),
                dt_minutes=float(dt_minutes),
            )
            self.logistics_manager.sync_incident_states(self.states)
            for uid in sorted(self.states):
                if uid not in self.fatigue_fractions:
                    self._init_phase10_unit_tracking(uid, self.states[uid])

        if self.config.phase10_enabled and self.config.enable_fatigue_tracking:
            elapsed_sec = float(dt_minutes) * 60.0
            for uid in sorted(self.states):
                u = self.states[uid]
                self._init_phase10_unit_tracking(uid, u)
                if u.status == UnitStatus.UNAVAILABLE:
                    continue
                if u.lifecycle_state == ResourceLifecycleState.REFILLING:
                    act_kind = "REFILLING"
                elif u.lifecycle_state == ResourceLifecycleState.RECOVERING:
                    act_kind = "RECOVERING"
                elif u.status == UnitStatus.COOLDOWN:
                    act_kind = "COOLDOWN"
                elif u.status == UnitStatus.SUPPRESSING:
                    act_kind = "SUPPRESSING"
                elif u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING):
                    act_kind = "TRAVELLING"
                else:
                    act_kind = "IDLE"
                fat_out = update_resource_fatigue_and_recovery(
                    activity_kind=act_kind,
                    elapsed_seconds=elapsed_sec,
                    current_fatigue_fraction=self.fatigue_fractions[uid],
                    cumulative_work_minutes=self.cumulative_work_minutes[uid],
                    cumulative_rest_minutes=self.cumulative_rest_minutes[uid],
                    work_rest_ratio=self.config.work_rest_ratio,
                    fatigue_threshold_fraction=self.config.fatigue_threshold_fraction,
                    recovery_clearance_fraction=self.config.fatigue_recovery_clearance_fraction,
                    fatigue_per_600s_work=self.config.fatigue_per_600s_work,
                    fatigue_per_600s_travel=self.config.fatigue_per_600s_travel,
                )
                self.fatigue_fractions[uid] = fat_out.new_fatigue_fraction
                self.cumulative_work_minutes[uid] = fat_out.cumulative_work_minutes
                self.cumulative_rest_minutes[uid] = fat_out.cumulative_rest_minutes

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

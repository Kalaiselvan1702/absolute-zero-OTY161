"""Stateful/clonable finite-resource operational logistics runtime, route cache & recovery (Phase 6).

Manages:
    - Bounded deterministic route caching across unmodified terrain & dynamic fire states.
    - Staged depot resource inventories with real mobilisation delays and continuous travel.
    - Strict single-location ownership (a resource is never simultaneously at a depot and incident).
    - Finite water-source & compatible extraction-point replenishment with non-zero fill durations.
    - Configurable non-cooldown operational recovery (maintenance, fatigue clearance, downtime).
    - Immutable checkpoint cloning/freezing parity with MultiAgentController.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.contracts import AgentRuntimeState, MovementConstraints, PlannedRoute
from fireline.agents.movement import advance_agent_movement
from fireline.agents.pathfinding import find_shortest_path
from fireline.agents.traversability import TraversabilityPolicy, build_traversability_grid
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.logistics import (
    LogisticsNetworkConfig,
    RecoveryKind,
    RecoveryPolicyConfig,
    ResourceLocationKind,
    StagingStatus,
    WaterAccessPoint,
)
from fireline.contracts.units import (
    OperationalResourcePackage,
    ResourceCategory,
    ResourceLifecycleState,
    UnitStatus,
    lifecycle_state_to_unit_status,
    validate_resource_lifecycle_transition,
)
from fireline.simulation.state import CellState, SimulationState

_EPS = 1e-9


class LogisticsEventType(str, Enum):
    """Auditable logistics lifecycle events."""

    MOBILISATION_REQUESTED = "MOBILISATION_REQUESTED"
    MOBILISATION_STARTED = "MOBILISATION_STARTED"
    MOBILISATION_CANCELLED = "MOBILISATION_CANCELLED"
    MOBILISATION_REJECTED = "MOBILISATION_REJECTED"
    TRANSIT_STARTED = "TRANSIT_STARTED"
    RESOURCE_ARRIVED_AT_INCIDENT = "RESOURCE_ARRIVED_AT_INCIDENT"
    RESOURCE_RETURNED_TO_DEPOT = "RESOURCE_RETURNED_TO_DEPOT"
    REFILL_REQUESTED = "REFILL_REQUESTED"
    REFILL_REJECTED = "REFILL_REJECTED"
    REFILL_STARTED = "REFILL_STARTED"
    REFILL_COMPLETED = "REFILL_COMPLETED"
    RECOVERY_STARTED = "RECOVERY_STARTED"
    RECOVERY_BLOCKED = "RECOVERY_BLOCKED"
    RECOVERY_COMPLETED = "RECOVERY_COMPLETED"
    ROUTE_REROUTED = "ROUTE_REROUTED"
    ROUTE_BLOCKED = "ROUTE_BLOCKED"


@dataclass(frozen=True)
class LogisticsEvent:
    """Immutable audit record emitted by LogisticsRuntimeManager."""

    event_type: LogisticsEventType
    step: int
    elapsed_minutes: float
    resource_id: str
    prev_state: ResourceLifecycleState | None = None
    new_state: ResourceLifecycleState | None = None
    depot_id: str | None = None
    water_source_id: str | None = None
    water_access_id: str | None = None
    position: tuple[int, int] | None = None
    destination: tuple[int, int] | None = None
    reason: str = ""
    metadata: Mapping[str, Any] = MappingProxyType({})

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 3),
            "resource_id": self.resource_id,
            "prev_state": self.prev_state.value if self.prev_state else None,
            "new_state": self.new_state.value if self.new_state else None,
            "depot_id": self.depot_id,
            "water_source_id": self.water_source_id,
            "water_access_id": self.water_access_id,
            "position": list(self.position) if self.position else None,
            "destination": list(self.destination) if self.destination else None,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class WaterSourceRuntimeState:
    """Clonable runtime reserve state of one hydrological WaterSource."""

    source_id: str
    available_water_litres: float | None
    is_assumed_inexhaustible: bool
    operational_status: StagingStatus
    total_extracted_litres: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "available_water_litres": (
                round(self.available_water_litres, 1)
                if self.available_water_litres is not None
                else None
            ),
            "is_assumed_inexhaustible": self.is_assumed_inexhaustible,
            "operational_status": self.operational_status.value,
            "total_extracted_litres": round(self.total_extracted_litres, 1),
        }


@dataclass(frozen=True)
class ResourceLogisticsRecord:
    """Immutable per-resource logistics state tracked across checkpoints."""

    resource_id: str
    package: OperationalResourcePackage
    lifecycle_state: ResourceLifecycleState
    location_kind: ResourceLocationKind
    current_position: tuple[int, int]
    depot_id: str | None = None
    destination_cell: tuple[int, int] | None = None
    planned_route: PlannedRoute | None = None
    route_leg_index: int = 0
    leg_progress_m: float = 0.0
    mobilisation_started_step: int | None = None
    mobilisation_delay_remaining_min: float = 0.0
    eta_minutes: float | None = None
    arrival_step: int | None = None
    water_access_id: str | None = None
    water_source_id: str | None = None
    refill_remaining_minutes: float = 0.0
    refill_pending_litres: float = 0.0
    recovery_kind: RecoveryKind | None = None
    recovery_remaining_minutes: float = 0.0
    maintenance_cleared: bool = True
    fatigue_cleared: bool = True
    unavailability_reason: str | None = None
    runtime_water_litres: float | None = None
    runtime_capacity_units: float | None = None

    def to_dict(self) -> dict[str, Any]:
        pkg = self.package
        return {
            "resource_id": self.resource_id,
            "resource_category": pkg.category.value,
            "is_abstract_legacy": pkg.is_abstract_legacy,
            "crew": pkg.crew.to_dict() if pkg.crew is not None else None,
            "apparatus": pkg.apparatus.to_dict() if pkg.apparatus is not None else None,
            "lifecycle_state": self.lifecycle_state.value,
            "location_kind": self.location_kind.value,
            "depot_id": self.depot_id,
            "current_location": [self.current_position[0], self.current_position[1]],
            "destination": (
                [self.destination_cell[0], self.destination_cell[1]]
                if self.destination_cell is not None
                else None
            ),
            "route": (
                {
                    "waypoints": [list(wp) for wp in self.planned_route.waypoints],
                    "total_distance_m": round(self.planned_route.total_distance_m, 1),
                    "estimated_travel_minutes": round(
                        self.planned_route.estimated_travel_minutes, 2
                    ),
                }
                if self.planned_route is not None
                else None
            ),
            "mobilisation_started_step": self.mobilisation_started_step,
            "mobilisation_delay_remaining_min": round(
                self.mobilisation_delay_remaining_min, 2
            ),
            "eta_minutes": round(self.eta_minutes, 2) if self.eta_minutes is not None else None,
            "arrival_step": self.arrival_step,
            "remaining_suppression_capacity_units": (
                round(self.runtime_capacity_units, 3)
                if self.runtime_capacity_units is not None
                else pkg.capabilities.suppression_capacity_units
            ),
            "remaining_water_litres": (
                round(self.runtime_water_litres, 1)
                if self.runtime_water_litres is not None
                else None
            ),
            "water_calibration_present": pkg.capabilities.litres_per_suppression_unit is not None,
            "replenishment_status": (
                "IN_PROGRESS"
                if self.lifecycle_state == ResourceLifecycleState.REFILLING
                else (
                    "EN_ROUTE_TO_WATER"
                    if self.location_kind == ResourceLocationKind.IN_TRANSIT_TO_WATER
                    else (
                        "NEEDS_REFILL"
                        if (
                            self.runtime_water_litres is not None
                            and pkg.water_tank_capacity_litres is not None
                            and self.runtime_water_litres <= _EPS
                        )
                        else ("CALIBRATED_OK" if self.runtime_water_litres is not None else "UNCALIBRATED")
                    )
                )
            ),
            "water_access_id": self.water_access_id,
            "refill_remaining_minutes": round(self.refill_remaining_minutes, 2),
            "recovery_status": (
                {
                    "active": self.lifecycle_state == ResourceLifecycleState.RECOVERING,
                    "recovery_kind": (
                        self.recovery_kind.value if self.recovery_kind is not None else None
                    ),
                    "recovery_remaining_minutes": round(self.recovery_remaining_minutes, 2),
                    "maintenance_cleared": self.maintenance_cleared,
                    "fatigue_cleared": self.fatigue_cleared,
                }
            ),
            "unavailability_reason": self.unavailability_reason,
        }


def _digest_fire_and_occupied(
    active_fire_mask: np.ndarray | None,
    occupied_cells: frozenset[tuple[int, int]],
) -> tuple[str, tuple[tuple[int, int], ...]]:
    fire_sig = (
        hashlib.blake2b(active_fire_mask.tobytes(), digest_size=8).hexdigest()
        if active_fire_mask is not None
        else "NO_FIRE"
    )
    return fire_sig, tuple(sorted(occupied_cells))


class RoutePlanCache:
    """Bounded deterministic route cache keyed by terrain accessibility & barrier digests."""

    def __init__(self, *, max_entries: int = 512) -> None:
        self.max_entries = max(16, int(max_entries))
        self._cache: OrderedDict[tuple[Any, ...], PlannedRoute | None] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def find_route(
        self,
        *,
        start: tuple[int, int],
        goal: tuple[int, int],
        dataset: FirelineDataset,
        constraints: MovementConstraints,
        policy: TraversabilityPolicy,
        travel_speed_m_s: float,
        active_fire_mask: np.ndarray | None = None,
        occupied_cells: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
        allow_start_blocked: bool = True,
    ) -> PlannedRoute | None:
        occ_frozen = frozenset(occupied_cells)
        fire_sig, occ_sig = _digest_fire_and_occupied(active_fire_mask, occ_frozen)
        key = (
            id(dataset),
            (int(start[0]), int(start[1])),
            (int(goal[0]), int(goal[1])),
            round(float(travel_speed_m_s), 6),
            bool(constraints.allow_water_traversal),
            round(float(constraints.max_traversable_slope_deg), 4),
            bool(constraints.allow_active_fire_traversal),
            bool(allow_start_blocked),
            policy.corner_cutting_rule.value,
            fire_sig,
            occ_sig,
        )
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.misses += 1
        trav = build_traversability_grid(
            dataset,
            unit_constraints=constraints,
            policy=policy,
            active_fire_mask=active_fire_mask,
            occupied_cells=set(occ_frozen),
        )
        route = find_shortest_path(
            start,
            goal,
            trav,
            dataset.grid,
            travel_speed_m_s=float(travel_speed_m_s),
            allow_start_blocked=allow_start_blocked,
        )
        self._cache[key] = route
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return route

    def invalidate(self) -> None:
        self._cache.clear()


def _make_runtime_agent_for_arrival(
    rec: ResourceLogisticsRecord,
    *,
    position: tuple[int, int],
) -> AgentRuntimeState:
    """Instantiate an incident AgentRuntimeState strictly when a depot unit physically arrives."""
    spec = rec.package.to_unit_spec()
    cap_total = float(spec.suppression_capacity_units)
    cap_rem = (
        float(rec.runtime_capacity_units)
        if rec.runtime_capacity_units is not None
        else cap_total
    )
    return AgentRuntimeState(
        unit_id=rec.resource_id,
        spec=spec,
        row=int(position[0]),
        col=int(position[1]),
        travel_speed_m_s=float(spec.travel_speed_m_s),
        movement_constraints=MovementConstraints(
            allow_water_traversal=bool(spec.allow_water_traversal),
            max_traversable_slope_deg=float(spec.max_traversable_slope_deg),
            allow_active_fire_traversal=bool(spec.allow_active_fire_traversal),
        ),
        total_capacity_units=cap_total,
        remaining_capacity_units=min(cap_total, max(0.0, cap_rem)),
        suppression_rate_units_per_min=float(spec.suppression_rate_units_per_min),
        suppression_effectiveness=float(spec.suppression_effectiveness),
        cooldown_duration_minutes=float(spec.cooldown_minutes),
        remaining_cooldown_minutes=0.0,
        status=UnitStatus.AVAILABLE,
        lifecycle_state=ResourceLifecycleState.AVAILABLE,
        water_tank_capacity_litres=rec.package.water_tank_capacity_litres,
        remaining_water_litres=rec.runtime_water_litres,
    )


class LogisticsRuntimeManager:
    """Checkpoint-clonable runtime engine for staging, mobilisation, water refill & recovery."""

    def __init__(
        self,
        network: LogisticsNetworkConfig,
        dataset: FirelineDataset,
        incident_states: Mapping[str, AgentRuntimeState],
        *,
        traversability_policy: TraversabilityPolicy | None = None,
    ) -> None:
        network.validate_for_grid_and_fleet(
            dataset.grid,
            tuple(s.spec for s in incident_states.values()),
            available_layers={**dataset.layers, **dataset.extra_layers},
        )
        self.network = network
        self.dataset = dataset
        self.traversability_policy = traversability_policy or TraversabilityPolicy()
        self.route_cache = RoutePlanCache()

        self.records: dict[str, ResourceLogisticsRecord] = {}
        for uid in sorted(incident_states):
            st = incident_states[uid]
            pkg = st.spec.as_resource_package()
            self.records[uid] = ResourceLogisticsRecord(
                resource_id=uid,
                package=pkg,
                lifecycle_state=(
                    st.lifecycle_state
                    if st.lifecycle_state is not None
                    else ResourceLifecycleState.AVAILABLE
                ),
                location_kind=ResourceLocationKind.AT_INCIDENT,
                current_position=st.position,
                depot_id=None,
                runtime_water_litres=st.remaining_water_litres,
                runtime_capacity_units=st.remaining_capacity_units,
            )

        for depot in network.depots:
            for pkg in depot.inventory.packages:
                if pkg.resource_id in self.records:
                    raise ValueError(
                        f"Duplicate resource {pkg.resource_id!r} in depot {depot.depot_id!r}."
                    )
                init_lc = pkg.lifecycle_state
                if (
                    depot.operational_status == StagingStatus.CLOSED
                    and init_lc == ResourceLifecycleState.AVAILABLE
                ):
                    unavail_rsn: str | None = f"DEPOT_{depot.depot_id}_CLOSED"
                else:
                    unavail_rsn = None
                self.records[pkg.resource_id] = ResourceLogisticsRecord(
                    resource_id=pkg.resource_id,
                    package=pkg,
                    lifecycle_state=init_lc,
                    location_kind=ResourceLocationKind.STAGING_DEPOT,
                    current_position=(int(depot.row), int(depot.col)),
                    depot_id=depot.depot_id,
                    unavailability_reason=unavail_rsn,
                    runtime_water_litres=pkg.remaining_water_litres,
                    runtime_capacity_units=pkg.capabilities.suppression_capacity_units,
                )

        self.water_sources: dict[str, WaterSourceRuntimeState] = {
            src.source_id: WaterSourceRuntimeState(
                source_id=src.source_id,
                available_water_litres=src.available_water_litres,
                is_assumed_inexhaustible=src.is_assumed_inexhaustible,
                operational_status=src.operational_status,
                total_extracted_litres=0.0,
            )
            for src in network.water_sources
        }
        self.events: list[LogisticsEvent] = []

    def clone(
        self,
        *,
        freeze_buffers: bool = False,
        retain_history: bool = True,
    ) -> LogisticsRuntimeManager:
        cloned = object.__new__(LogisticsRuntimeManager)
        cloned.network = self.network
        cloned.dataset = self.dataset
        cloned.traversability_policy = self.traversability_policy
        # Each runtime clone gets its own clean bounded route cache if mutable, empty tuple/proxy if frozen
        cloned.route_cache = RoutePlanCache()
        rec_copy = {k: self.records[k] for k in sorted(self.records)}
        src_copy = {k: self.water_sources[k] for k in sorted(self.water_sources)}
        cloned.records = MappingProxyType(rec_copy) if freeze_buffers else rec_copy  # type: ignore[assignment]
        cloned.water_sources = MappingProxyType(src_copy) if freeze_buffers else src_copy  # type: ignore[assignment]
        if not retain_history:
            cloned.events = () if freeze_buffers else []  # type: ignore[assignment]
        elif freeze_buffers:
            cloned.events = tuple(self.events)  # type: ignore[assignment]
        else:
            cloned.events = list(self.events)
        return cloned

    def _assert_mutable(self) -> None:
        if isinstance(self.records, MappingProxyType):
            raise RuntimeError("Cannot mutate frozen LogisticsRuntimeManager; call clone() first.")

    def _emit(
        self,
        event_type: LogisticsEventType,
        *,
        step: int,
        elapsed_minutes: float,
        resource_id: str,
        prev_state: ResourceLifecycleState | None = None,
        new_state: ResourceLifecycleState | None = None,
        depot_id: str | None = None,
        water_source_id: str | None = None,
        water_access_id: str | None = None,
        position: tuple[int, int] | None = None,
        destination: tuple[int, int] | None = None,
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> LogisticsEvent:
        ev = LogisticsEvent(
            event_type=event_type,
            step=int(step),
            elapsed_minutes=float(elapsed_minutes),
            resource_id=resource_id,
            prev_state=prev_state,
            new_state=new_state,
            depot_id=depot_id,
            water_source_id=water_source_id,
            water_access_id=water_access_id,
            position=position,
            destination=destination,
            reason=reason,
            metadata=MappingProxyType(dict(metadata or {})),
        )
        self.events.append(ev)
        return ev

    def sync_incident_states(self, states: Mapping[str, AgentRuntimeState]) -> None:
        """Mirror incident-agent positions, capacities, water, and states into logistics records."""
        self._assert_mutable()
        for uid, u in states.items():
            rec = self.records.get(uid)
            if rec is None:
                self.records[uid] = ResourceLogisticsRecord(
                    resource_id=uid,
                    package=u.spec.as_resource_package(),
                    lifecycle_state=(
                        u.lifecycle_state
                        if u.lifecycle_state is not None
                        else ResourceLifecycleState.AVAILABLE
                    ),
                    location_kind=ResourceLocationKind.AT_INCIDENT,
                    current_position=u.position,
                    runtime_water_litres=u.remaining_water_litres,
                    runtime_capacity_units=u.remaining_capacity_units,
                )
            elif rec.location_kind in (
                ResourceLocationKind.AT_INCIDENT,
                ResourceLocationKind.INCIDENT_BASE,
            ):
                next_lc = (
                    u.lifecycle_state
                    if u.lifecycle_state is not None
                    else rec.lifecycle_state
                )
                # Preserve RECOVERING / REFILLING explicitly when tracked by logistics
                if rec.lifecycle_state in (
                    ResourceLifecycleState.RECOVERING,
                    ResourceLifecycleState.REFILLING,
                ):
                    next_lc = rec.lifecycle_state
                self.records[uid] = replace(
                    rec,
                    lifecycle_state=next_lc,
                    current_position=u.position,
                    destination_cell=(
                        u.assigned_target.engagement_cell if u.assigned_target else rec.destination_cell
                    ),
                    runtime_water_litres=u.remaining_water_litres,
                    runtime_capacity_units=u.remaining_capacity_units,
                )

    def digest(self) -> str:
        """Deterministic state digest covering depots, transit, refills, and recovery."""
        parts = []
        for rid in sorted(self.records):
            r = self.records[rid]
            parts.append(
                f"{rid}:{r.lifecycle_state.value}:{r.location_kind.value}:"
                f"{r.current_position}:{r.destination_cell}:"
                f"{r.mobilisation_delay_remaining_min:.3f}:{r.leg_progress_m:.3f}:"
                f"{r.refill_remaining_minutes:.3f}:{r.recovery_remaining_minutes:.3f}:"
                f"{r.runtime_water_litres}:{r.maintenance_cleared}:{r.fatigue_cleared}"
            )
        for sid in sorted(self.water_sources):
            ws = self.water_sources[sid]
            parts.append(
                f"{sid}:{ws.operational_status.value}:{ws.available_water_litres}:{ws.total_extracted_litres:.3f}"
            )
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    # --- Explicit Mobilisation Lifecycle ---

    def request_mobilisation(
        self,
        resource_id: str,
        destination_cell: tuple[int, int],
        *,
        sim_state: SimulationState,
        step: int,
        elapsed_minutes: float,
        incident_states: Mapping[str, AgentRuntimeState] | None = None,
    ) -> tuple[bool, str]:
        """Request mobilisation of a staged depot resource to an incident destination."""
        self._assert_mutable()
        rec = self.records.get(resource_id)
        if rec is None:
            return False, f"UNKNOWN_RESOURCE_{resource_id}"
        if rec.location_kind != ResourceLocationKind.STAGING_DEPOT:
            reason = f"DUPLICATE_OR_INVALID_LOCATION({rec.location_kind.value})"
            self._emit(
                LogisticsEventType.MOBILISATION_REJECTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                position=rec.current_position,
                destination=destination_cell,
                reason=reason,
            )
            return False, reason
        if rec.lifecycle_state != ResourceLifecycleState.AVAILABLE:
            reason = f"RESOURCE_NOT_AVAILABLE({rec.lifecycle_state.value})"
            self._emit(
                LogisticsEventType.MOBILISATION_REJECTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                depot_id=rec.depot_id,
                position=rec.current_position,
                destination=destination_cell,
                reason=reason,
            )
            return False, reason

        assert rec.depot_id is not None
        depot = self.network.depot_by_id(rec.depot_id)
        if depot.operational_status != StagingStatus.OPERATIONAL:
            reason = f"DEPOT_{depot.operational_status.value}"
            self._emit(
                LogisticsEventType.MOBILISATION_REJECTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                depot_id=depot.depot_id,
                reason=reason,
            )
            return False, reason

        if depot.max_concurrent_mobilisations is not None:
            active_mob = sum(
                1
                for other in self.records.values()
                if other.depot_id == depot.depot_id
                and other.lifecycle_state == ResourceLifecycleState.MOBILISING
            )
            if active_mob >= depot.max_concurrent_mobilisations:
                reason = "DEPOT_MOBILISATION_BAY_FULL"
                self._emit(
                    LogisticsEventType.MOBILISATION_REJECTED,
                    step=step,
                    elapsed_minutes=elapsed_minutes,
                    resource_id=resource_id,
                    depot_id=depot.depot_id,
                    reason=reason,
                )
                return False, reason

        dst = (int(destination_cell[0]), int(destination_cell[1]))
        if not self.dataset.grid.in_bounds(dst[0], dst[1]):
            return False, "DESTINATION_OUT_OF_BOUNDS"

        caps = rec.package.capabilities
        if caps.travel_speed_m_s is None:
            return False, "UNKNOWN_TRAVEL_SPEED"
        cons = MovementConstraints(
            allow_water_traversal=bool(caps.allow_water_traversal),
            max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
            allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
        )
        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        occupied = {u.position for u in (incident_states or {}).values()}
        route = self.route_cache.find_route(
            start=rec.current_position,
            goal=dst,
            dataset=self.dataset,
            constraints=cons,
            policy=self.traversability_policy,
            travel_speed_m_s=float(caps.travel_speed_m_s),
            active_fire_mask=active_fire_mask,
            occupied_cells=occupied - {rec.current_position},
        )
        if route is None:
            reason = "UNREACHABLE_WATER_OR_TERRAIN_BLOCKED"
            self._emit(
                LogisticsEventType.MOBILISATION_REJECTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                depot_id=depot.depot_id,
                position=rec.current_position,
                destination=dst,
                reason=reason,
            )
            return False, reason

        delay_min = depot.mobilisation_delay_for(rec.package.category)
        validate_resource_lifecycle_transition(
            resource_id, rec.lifecycle_state, ResourceLifecycleState.MOBILISING
        )
        total_eta_rel = delay_min + route.estimated_travel_minutes
        abs_eta = float(elapsed_minutes) + total_eta_rel
        step_min = float(self.dataset.grid.step_minutes)
        est_arr_step = int(step + math.ceil(max(total_eta_rel, _EPS) / step_min))

        # Preserve explicit MOBILISING lifecycle state (zero instant teleportation even if delay == 0)
        self.records[resource_id] = replace(
            rec,
            lifecycle_state=ResourceLifecycleState.MOBILISING,
            location_kind=ResourceLocationKind.IN_TRANSIT_TO_INCIDENT,
            destination_cell=dst,
            planned_route=route,
            route_leg_index=0,
            leg_progress_m=0.0,
            mobilisation_started_step=int(step),
            mobilisation_delay_remaining_min=float(delay_min),
            eta_minutes=abs_eta,
            arrival_step=est_arr_step,
            unavailability_reason=None,
        )
        self._emit(
            LogisticsEventType.MOBILISATION_STARTED,
            step=step,
            elapsed_minutes=elapsed_minutes,
            resource_id=resource_id,
            prev_state=rec.lifecycle_state,
            new_state=ResourceLifecycleState.MOBILISING,
            depot_id=depot.depot_id,
            position=rec.current_position,
            destination=dst,
            reason="STAGED_MOBILISATION_INITIATED",
            metadata={
                "delay_min": round(delay_min, 2),
                "route_distance_m": round(route.total_distance_m, 1),
                "eta_minutes": round(abs_eta, 2),
                "est_arrival_step": est_arr_step,
            },
        )
        return True, "MOBILISING"

    def cancel_mobilisation(
        self,
        resource_id: str,
        *,
        step: int,
        elapsed_minutes: float,
        reason: str = "NO_LONGER_NEEDED",
    ) -> tuple[bool, str]:
        """Cancel an active mobilisation or incoming transit without teleporting."""
        self._assert_mutable()
        rec = self.records.get(resource_id)
        if rec is None:
            return False, f"UNKNOWN_RESOURCE_{resource_id}"
        if rec.location_kind != ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
            return False, f"NOT_MOBILISING_OR_IN_TRANSIT({rec.location_kind.value})"

        prev = rec.lifecycle_state
        if prev == ResourceLifecycleState.MOBILISING and rec.depot_id is not None:
            depot = self.network.depot_by_id(rec.depot_id)
            if rec.current_position == (int(depot.row), int(depot.col)):
                validate_resource_lifecycle_transition(
                    resource_id, prev, ResourceLifecycleState.AVAILABLE
                )
                self.records[resource_id] = replace(
                    rec,
                    lifecycle_state=ResourceLifecycleState.AVAILABLE,
                    location_kind=ResourceLocationKind.STAGING_DEPOT,
                    destination_cell=None,
                    planned_route=None,
                    route_leg_index=0,
                    leg_progress_m=0.0,
                    mobilisation_delay_remaining_min=0.0,
                    eta_minutes=None,
                    arrival_step=None,
                )
                self._emit(
                    LogisticsEventType.MOBILISATION_CANCELLED,
                    step=step,
                    elapsed_minutes=elapsed_minutes,
                    resource_id=resource_id,
                    prev_state=prev,
                    new_state=ResourceLifecycleState.AVAILABLE,
                    depot_id=rec.depot_id,
                    position=rec.current_position,
                    reason=reason,
                )
                return True, "CANCELLED_AT_DEPOT"

        # En route: transition to RETURNING along path back to home depot if depot known
        validate_resource_lifecycle_transition(
            resource_id, prev, ResourceLifecycleState.RETURNING
        )
        depot_cell = (
            (int(self.network.depot_by_id(rec.depot_id).row), int(self.network.depot_by_id(rec.depot_id).col))
            if rec.depot_id is not None
            else rec.current_position
        )
        caps = rec.package.capabilities
        cons = MovementConstraints(
            allow_water_traversal=bool(caps.allow_water_traversal),
            max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
            allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
        )
        ret_route = self.route_cache.find_route(
            start=rec.current_position,
            goal=depot_cell,
            dataset=self.dataset,
            constraints=cons,
            policy=self.traversability_policy,
            travel_speed_m_s=float(caps.travel_speed_m_s or 3.5),
        )
        self.records[resource_id] = replace(
            rec,
            lifecycle_state=ResourceLifecycleState.RETURNING,
            location_kind=ResourceLocationKind.RETURNING_TO_DEPOT,
            destination_cell=depot_cell,
            planned_route=ret_route,
            route_leg_index=0,
            leg_progress_m=0.0,
            eta_minutes=(
                float(elapsed_minutes) + ret_route.estimated_travel_minutes
                if ret_route is not None
                else None
            ),
            arrival_step=None,
        )
        self._emit(
            LogisticsEventType.MOBILISATION_CANCELLED,
            step=step,
            elapsed_minutes=elapsed_minutes,
            resource_id=resource_id,
            prev_state=prev,
            new_state=ResourceLifecycleState.RETURNING,
            depot_id=rec.depot_id,
            position=rec.current_position,
            destination=depot_cell,
            reason=reason,
        )
        return True, "RETURNING_TO_DEPOT"

    # --- Finite Water Extraction & Refill ---

    def request_water_refill(
        self,
        resource_id: str,
        *,
        sim_state: SimulationState,
        incident_states: dict[str, AgentRuntimeState],
        step: int,
        elapsed_minutes: float,
        access_id: str | None = None,
    ) -> tuple[bool, str]:
        """Dispatch a water-compatible incident unit toward a reachable WaterAccessPoint."""
        self._assert_mutable()
        rec = self.records.get(resource_id)
        u = incident_states.get(resource_id)
        if rec is None or u is None:
            return False, f"UNIT_NOT_AT_INCIDENT_{resource_id}"
        pkg = rec.package
        if pkg.apparatus is None:
            reason = "NO_APPARATUS_FOR_REFILL"
            self._emit(LogisticsEventType.REFILL_REJECTED, step=step, elapsed_minutes=elapsed_minutes, resource_id=resource_id, reason=reason)
            return False, reason
        if pkg.water_tank_capacity_litres is None:
            reason = "NO_CONFIGURED_WATER_TANK"
            self._emit(LogisticsEventType.REFILL_REJECTED, step=step, elapsed_minutes=elapsed_minutes, resource_id=resource_id, reason=reason)
            return False, reason
        if pkg.capabilities.refill_compatible is not True:
            reason = "APPARATUS_NOT_REFILL_COMPATIBLE"
            self._emit(LogisticsEventType.REFILL_REJECTED, step=step, elapsed_minutes=elapsed_minutes, resource_id=resource_id, reason=reason)
            return False, reason

        cur_w = float(u.remaining_water_litres if u.remaining_water_litres is not None else pkg.water_tank_capacity_litres)
        deficit = max(0.0, float(pkg.water_tank_capacity_litres) - cur_w)
        if deficit <= _EPS:
            return False, "WATER_TANK_ALREADY_FULL"
        if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING):
            return False, f"UNIT_CURRENTLY_COMMITTED({u.status.value})"

        candidates: list[WaterAccessPoint]
        if access_id is not None:
            matches = [a for a in self.network.water_access_points if a.access_id == access_id]
            if not matches:
                return False, f"UNKNOWN_WATER_ACCESS_POINT_{access_id}"
            candidates = matches
        else:
            candidates = list(self.network.water_access_points)

        if not candidates:
            reason = "NO_CONFIGURED_WATER_ACCESS_POINTS"
            self._emit(LogisticsEventType.REFILL_REJECTED, step=step, elapsed_minutes=elapsed_minutes, resource_id=resource_id, reason=reason)
            return False, reason

        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        occupied = {other.position for oid, other in incident_states.items() if oid != resource_id}

        best_choice: tuple[float, WaterAccessPoint, PlannedRoute, float] | None = None
        last_reject = "NO_COMPATIBLE_ACCESS_POINT"

        for ap in candidates:
            ok_pkg, reason_pkg = ap.supports_package(pkg)
            if not ok_pkg:
                last_reject = reason_pkg
                continue
            src = self.water_sources.get(ap.source_id)
            if src is None or src.operational_status != StagingStatus.OPERATIONAL:
                last_reject = f"WATER_SOURCE_{src.operational_status.value if src else 'MISSING'}"
                continue
            if not src.is_assumed_inexhaustible and (
                src.available_water_litres is None or src.available_water_litres <= _EPS
            ):
                last_reject = "WATER_SOURCE_DEPLETED"
                continue
            route = self.route_cache.find_route(
                start=u.position,
                goal=(ap.row, ap.col),
                dataset=self.dataset,
                constraints=u.movement_constraints,
                policy=self.traversability_policy,
                travel_speed_m_s=float(u.travel_speed_m_s),
                active_fire_mask=active_fire_mask,
                occupied_cells=occupied,
            )
            if route is None:
                last_reject = "WATER_ACCESS_UNREACHABLE"
                continue
            fill_litres = (
                deficit
                if src.is_assumed_inexhaustible
                else min(deficit, float(src.available_water_litres or 0.0))
            )
            fill_dur = fill_litres / float(ap.extraction_rate_litres_per_min)
            tot_time = route.estimated_travel_minutes + fill_dur
            if best_choice is None or tot_time < best_choice[0]:
                best_choice = (tot_time, ap, route, fill_litres)

        if best_choice is None:
            self._emit(
                LogisticsEventType.REFILL_REJECTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                position=u.position,
                reason=last_reject,
            )
            return False, last_reject

        tot_time, ap, route, fill_litres = best_choice
        fill_dur = fill_litres / float(ap.extraction_rate_litres_per_min)
        prev_lc = rec.lifecycle_state

        if u.position == (ap.row, ap.col):
            validate_resource_lifecycle_transition(resource_id, prev_lc, ResourceLifecycleState.REFILLING)
            incident_states[resource_id] = replace(
                u,
                status=lifecycle_state_to_unit_status(ResourceLifecycleState.REFILLING),
                lifecycle_state=ResourceLifecycleState.REFILLING,
                assigned_target=None,
                planned_route=None,
            )
            self.records[resource_id] = replace(
                rec,
                lifecycle_state=ResourceLifecycleState.REFILLING,
                location_kind=ResourceLocationKind.AT_WATER_ACCESS_POINT,
                current_position=u.position,
                destination_cell=(ap.row, ap.col),
                planned_route=None,
                water_access_id=ap.access_id,
                water_source_id=ap.source_id,
                refill_remaining_minutes=float(fill_dur),
                refill_pending_litres=float(fill_litres),
                eta_minutes=float(elapsed_minutes) + fill_dur,
            )
            self._emit(
                LogisticsEventType.REFILL_STARTED,
                step=step,
                elapsed_minutes=elapsed_minutes,
                resource_id=resource_id,
                prev_state=prev_lc,
                new_state=ResourceLifecycleState.REFILLING,
                water_source_id=ap.source_id,
                water_access_id=ap.access_id,
                position=u.position,
                metadata={"fill_litres": round(fill_litres, 1), "fill_duration_min": round(fill_dur, 2)},
            )
            return True, "REFILLING"

        validate_resource_lifecycle_transition(resource_id, prev_lc, ResourceLifecycleState.TRAVELLING)
        incident_states[resource_id] = replace(
            u,
            status=UnitStatus.MOVING,
            lifecycle_state=ResourceLifecycleState.TRAVELLING,
            planned_route=route,
            route_leg_index=0,
            leg_progress_m=0.0,
        )
        self.records[resource_id] = replace(
            rec,
            lifecycle_state=ResourceLifecycleState.TRAVELLING,
            location_kind=ResourceLocationKind.IN_TRANSIT_TO_WATER,
            current_position=u.position,
            destination_cell=(ap.row, ap.col),
            planned_route=route,
            route_leg_index=0,
            leg_progress_m=0.0,
            water_access_id=ap.access_id,
            water_source_id=ap.source_id,
            refill_remaining_minutes=float(fill_dur),
            refill_pending_litres=float(fill_litres),
            eta_minutes=float(elapsed_minutes) + tot_time,
        )
        self._emit(
            LogisticsEventType.TRANSIT_STARTED,
            step=step,
            elapsed_minutes=elapsed_minutes,
            resource_id=resource_id,
            prev_state=prev_lc,
            new_state=ResourceLifecycleState.TRAVELLING,
            water_source_id=ap.source_id,
            water_access_id=ap.access_id,
            position=u.position,
            destination=(ap.row, ap.col),
            reason="TRAVELLING_TO_WATER_ACCESS_POINT",
        )
        return True, "TRAVELLING_TO_WATER"

    # --- Explicit Non-Cooldown Recovery & Clearance ---

    def start_recovery(
        self,
        resource_id: str,
        *,
        policy: RecoveryPolicyConfig | None = None,
        incident_states: dict[str, AgentRuntimeState] | None = None,
        step: int = 0,
        elapsed_minutes: float = 0.0,
    ) -> tuple[bool, str]:
        """Transition a resource into explicit Recovery (maintenance / crew recovery / vehicle downtime)."""
        self._assert_mutable()
        rec = self.records.get(resource_id)
        if rec is None:
            return False, f"UNKNOWN_RESOURCE_{resource_id}"
        eff_pol = policy or self.network.recovery_policies.get(
            resource_id,
            self.network.recovery_policies.get(rec.package.category.value),
        )
        if eff_pol is None:
            return False, "NO_CONFIGURED_RECOVERY_POLICY"

        validate_resource_lifecycle_transition(
            resource_id, rec.lifecycle_state, ResourceLifecycleState.RECOVERING
        )
        self.records[resource_id] = replace(
            rec,
            lifecycle_state=ResourceLifecycleState.RECOVERING,
            recovery_kind=eff_pol.recovery_kind,
            recovery_remaining_minutes=float(eff_pol.recovery_duration_minutes),
            maintenance_cleared=not bool(eff_pol.require_maintenance_clearance),
            fatigue_cleared=not bool(eff_pol.require_fatigue_clearance),
            unavailability_reason=eff_pol.recovery_kind.value,
        )
        if incident_states is not None and resource_id in incident_states:
            u = incident_states[resource_id]
            incident_states[resource_id] = replace(
                u,
                status=lifecycle_state_to_unit_status(ResourceLifecycleState.RECOVERING),
                lifecycle_state=ResourceLifecycleState.RECOVERING,
                assigned_target=None,
                planned_route=None,
            )
        self._emit(
            LogisticsEventType.RECOVERY_STARTED,
            step=step,
            elapsed_minutes=elapsed_minutes,
            resource_id=resource_id,
            prev_state=rec.lifecycle_state,
            new_state=ResourceLifecycleState.RECOVERING,
            position=rec.current_position,
            reason=eff_pol.recovery_kind.value,
            metadata={"duration_min": round(eff_pol.recovery_duration_minutes, 2)},
        )
        return True, "RECOVERING"

    def set_recovery_clearances(
        self,
        resource_id: str,
        *,
        maintenance_cleared: bool | None = None,
        fatigue_cleared: bool | None = None,
    ) -> None:
        self._assert_mutable()
        rec = self.records.get(resource_id)
        if rec is None:
            raise KeyError(f"Unknown resource {resource_id!r}")
        self.records[resource_id] = replace(
            rec,
            maintenance_cleared=(
                bool(maintenance_cleared)
                if maintenance_cleared is not None
                else rec.maintenance_cleared
            ),
            fatigue_cleared=(
                bool(fatigue_cleared)
                if fatigue_cleared is not None
                else rec.fatigue_cleared
            ),
        )

    # --- Interval Progression Hooked into Engine Clock ---

    def step_advance(
        self,
        *,
        incident_states: dict[str, AgentRuntimeState],
        sim_state: SimulationState,
        step: int,
        elapsed_start: float,
        elapsed_end: float,
        dt_minutes: float,
    ) -> list[LogisticsEvent]:
        """Advance mobilisation delays, depot/water transit, water refills & recovery timers."""
        self._assert_mutable()
        step_events: list[LogisticsEvent] = []
        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        occupied = {u.position for u in incident_states.values()}

        for rid in sorted(self.records):
            rec = self.records[rid]
            rem_dt = float(dt_minutes)

            # 1. Mobilisation preparation countdown (non-instantaneous delay)
            if rec.lifecycle_state == ResourceLifecycleState.MOBILISING:
                if rec.mobilisation_delay_remaining_min > rem_dt + _EPS:
                    new_delay = rec.mobilisation_delay_remaining_min - rem_dt
                    self.records[rid] = replace(rec, mobilisation_delay_remaining_min=new_delay)
                    continue
                rem_after_delay = max(0.0, rem_dt - rec.mobilisation_delay_remaining_min)
                t_depart = float(elapsed_start) + rec.mobilisation_delay_remaining_min
                validate_resource_lifecycle_transition(
                    rid, rec.lifecycle_state, ResourceLifecycleState.TRAVELLING
                )
                rec = replace(
                    rec,
                    lifecycle_state=ResourceLifecycleState.TRAVELLING,
                    mobilisation_delay_remaining_min=0.0,
                )
                self.records[rid] = rec
                step_events.append(
                    self._emit(
                        LogisticsEventType.TRANSIT_STARTED,
                        step=step,
                        elapsed_minutes=t_depart,
                        resource_id=rid,
                        prev_state=ResourceLifecycleState.MOBILISING,
                        new_state=ResourceLifecycleState.TRAVELLING,
                        depot_id=rec.depot_id,
                        position=rec.current_position,
                        destination=rec.destination_cell,
                        reason="MOBILISATION_DELAY_COMPLETED",
                    )
                )
                rem_dt = rem_after_delay
                if rem_dt <= _EPS:
                    continue

            # 2. En-route travel (to incident, back to depot, or to water access point)
            if rec.lifecycle_state in (
                ResourceLifecycleState.TRAVELLING,
                ResourceLifecycleState.RETURNING,
            ) and rec.location_kind in (
                ResourceLocationKind.IN_TRANSIT_TO_INCIDENT,
                ResourceLocationKind.RETURNING_TO_DEPOT,
                ResourceLocationKind.IN_TRANSIT_TO_WATER,
            ):
                if rec.planned_route is None:
                    validate_resource_lifecycle_transition(
                        rid, rec.lifecycle_state, ResourceLifecycleState.UNAVAILABLE
                    )
                    self.records[rid] = replace(
                        rec,
                        lifecycle_state=ResourceLifecycleState.UNAVAILABLE,
                        unavailability_reason="NO_PLANNED_ROUTE",
                    )
                    continue

                caps = rec.package.capabilities
                cons = MovementConstraints(
                    allow_water_traversal=bool(caps.allow_water_traversal),
                    max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
                    allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
                )
                trav = build_traversability_grid(
                    self.dataset,
                    unit_constraints=cons,
                    policy=self.traversability_policy,
                    active_fire_mask=active_fire_mask,
                    occupied_cells=set(),
                )
                temp_agent = AgentRuntimeState(
                    unit_id=rid,
                    spec=rec.package.to_unit_spec(),
                    row=int(rec.current_position[0]),
                    col=int(rec.current_position[1]),
                    travel_speed_m_s=float(caps.travel_speed_m_s or 3.5),
                    movement_constraints=cons,
                    total_capacity_units=float(rec.runtime_capacity_units or 90.0),
                    remaining_capacity_units=float(rec.runtime_capacity_units or 90.0),
                    suppression_rate_units_per_min=float(caps.suppression_rate_units_per_min or 1.8),
                    suppression_effectiveness=float(caps.suppression_effectiveness or 1.0),
                    cooldown_duration_minutes=float(rec.package.cooldown_minutes),
                    remaining_cooldown_minutes=0.0,
                    status=UnitStatus.MOVING,
                    planned_route=rec.planned_route,
                    route_leg_index=rec.route_leg_index,
                    leg_progress_m=rec.leg_progress_m,
                )
                move_out = advance_agent_movement(
                    temp_agent,
                    dt_minutes=rem_dt,
                    elapsed_start_minutes=float(elapsed_end) - rem_dt,
                    traversability=trav,
                    occupied_cells=occupied - {rec.current_position},
                    allow_same_cell_occupancy=True,
                )
                if move_out.blocked_reason is not None and rec.destination_cell is not None:
                    reroute = self.route_cache.find_route(
                        start=move_out.agent.position,
                        goal=rec.destination_cell,
                        dataset=self.dataset,
                        constraints=cons,
                        policy=self.traversability_policy,
                        travel_speed_m_s=float(caps.travel_speed_m_s or 3.5),
                        active_fire_mask=active_fire_mask,
                        allow_start_blocked=True,
                    )
                    if reroute is None:
                        validate_resource_lifecycle_transition(
                            rid, rec.lifecycle_state, ResourceLifecycleState.UNAVAILABLE
                        )
                        self.records[rid] = replace(
                            rec,
                            lifecycle_state=ResourceLifecycleState.UNAVAILABLE,
                            current_position=move_out.agent.position,
                            unavailability_reason=move_out.blocked_reason,
                        )
                        step_events.append(
                            self._emit(
                                LogisticsEventType.ROUTE_BLOCKED,
                                step=step,
                                elapsed_minutes=elapsed_end,
                                resource_id=rid,
                                prev_state=rec.lifecycle_state,
                                new_state=ResourceLifecycleState.UNAVAILABLE,
                                position=move_out.agent.position,
                                reason=move_out.blocked_reason,
                            )
                        )
                        continue
                    rec = replace(
                        rec,
                        current_position=move_out.agent.position,
                        planned_route=reroute,
                        route_leg_index=0,
                        leg_progress_m=0.0,
                    )
                    self.records[rid] = rec
                    continue

                if move_out.arrived:
                    arr_t = (
                        move_out.arrival_time_minutes
                        if move_out.arrival_time_minutes is not None
                        else float(elapsed_end)
                    )
                    arr_pos = move_out.agent.position
                    if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                        validate_resource_lifecycle_transition(
                            rid, rec.lifecycle_state, ResourceLifecycleState.AVAILABLE
                        )
                        self.records[rid] = replace(
                            rec,
                            lifecycle_state=ResourceLifecycleState.AVAILABLE,
                            location_kind=ResourceLocationKind.AT_INCIDENT,
                            current_position=arr_pos,
                            destination_cell=None,
                            planned_route=None,
                            route_leg_index=0,
                            leg_progress_m=0.0,
                            eta_minutes=arr_t,
                            arrival_step=int(step + 1),
                        )
                        incident_states[rid] = _make_runtime_agent_for_arrival(
                            self.records[rid], position=arr_pos
                        )
                        step_events.append(
                            self._emit(
                                LogisticsEventType.RESOURCE_ARRIVED_AT_INCIDENT,
                                step=step,
                                elapsed_minutes=arr_t,
                                resource_id=rid,
                                prev_state=rec.lifecycle_state,
                                new_state=ResourceLifecycleState.AVAILABLE,
                                depot_id=rec.depot_id,
                                position=arr_pos,
                                reason="ARRIVED_AT_INCIDENT_STAGING",
                            )
                        )
                    elif rec.location_kind == ResourceLocationKind.RETURNING_TO_DEPOT:
                        validate_resource_lifecycle_transition(
                            rid, rec.lifecycle_state, ResourceLifecycleState.AVAILABLE
                        )
                        self.records[rid] = replace(
                            rec,
                            lifecycle_state=ResourceLifecycleState.AVAILABLE,
                            location_kind=ResourceLocationKind.STAGING_DEPOT,
                            current_position=arr_pos,
                            destination_cell=None,
                            planned_route=None,
                            route_leg_index=0,
                            leg_progress_m=0.0,
                            eta_minutes=None,
                            arrival_step=None,
                        )
                        incident_states.pop(rid, None)
                        step_events.append(
                            self._emit(
                                LogisticsEventType.RESOURCE_RETURNED_TO_DEPOT,
                                step=step,
                                elapsed_minutes=arr_t,
                                resource_id=rid,
                                prev_state=rec.lifecycle_state,
                                new_state=ResourceLifecycleState.AVAILABLE,
                                depot_id=rec.depot_id,
                                position=arr_pos,
                                reason="RETURNED_TO_STAGING_DEPOT",
                            )
                        )
                    elif rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_WATER:
                        validate_resource_lifecycle_transition(
                            rid, rec.lifecycle_state, ResourceLifecycleState.REFILLING
                        )
                        rec = replace(
                            rec,
                            lifecycle_state=ResourceLifecycleState.REFILLING,
                            location_kind=ResourceLocationKind.AT_WATER_ACCESS_POINT,
                            current_position=arr_pos,
                            planned_route=None,
                            route_leg_index=0,
                            leg_progress_m=0.0,
                        )
                        self.records[rid] = rec
                        if rid in incident_states:
                            incident_states[rid] = replace(
                                incident_states[rid],
                                row=arr_pos[0],
                                col=arr_pos[1],
                                status=lifecycle_state_to_unit_status(ResourceLifecycleState.REFILLING),
                                lifecycle_state=ResourceLifecycleState.REFILLING,
                                planned_route=None,
                            )
                        step_events.append(
                            self._emit(
                                LogisticsEventType.REFILL_STARTED,
                                step=step,
                                elapsed_minutes=arr_t,
                                resource_id=rid,
                                prev_state=ResourceLifecycleState.TRAVELLING,
                                new_state=ResourceLifecycleState.REFILLING,
                                water_source_id=rec.water_source_id,
                                water_access_id=rec.water_access_id,
                                position=arr_pos,
                                reason="ARRIVED_AT_WATER_ACCESS_POINT",
                            )
                        )
                        rem_post = float(move_out.post_arrival_minutes)
                        if rem_post > _EPS:
                            self._advance_refill(rid, incident_states, rem_post, step, elapsed_end, step_events)
                else:
                    self.records[rid] = replace(
                        rec,
                        current_position=move_out.agent.position,
                        route_leg_index=move_out.agent.route_leg_index,
                        leg_progress_m=move_out.agent.leg_progress_m,
                    )
                    if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_WATER and rid in incident_states:
                        incident_states[rid] = replace(
                            incident_states[rid],
                            row=move_out.agent.row,
                            col=move_out.agent.col,
                            route_leg_index=move_out.agent.route_leg_index,
                            leg_progress_m=move_out.agent.leg_progress_m,
                        )
                continue

            # 3. Active Water Refilling at Access Point
            if rec.lifecycle_state == ResourceLifecycleState.REFILLING:
                self._advance_refill(rid, incident_states, dt_minutes, step, elapsed_end, step_events)
                continue

            # 4. Operational / Crew Recovery
            if rec.lifecycle_state == ResourceLifecycleState.RECOVERING:
                new_rem = max(0.0, rec.recovery_remaining_minutes - float(dt_minutes))
                if new_rem <= _EPS and rec.maintenance_cleared and rec.fatigue_cleared:
                    validate_resource_lifecycle_transition(
                        rid, rec.lifecycle_state, ResourceLifecycleState.AVAILABLE
                    )
                    self.records[rid] = replace(
                        rec,
                        lifecycle_state=ResourceLifecycleState.AVAILABLE,
                        recovery_remaining_minutes=0.0,
                        unavailability_reason=None,
                    )
                    if rid in incident_states:
                        incident_states[rid] = replace(
                            incident_states[rid],
                            status=UnitStatus.AVAILABLE,
                            lifecycle_state=ResourceLifecycleState.AVAILABLE,
                        )
                    step_events.append(
                        self._emit(
                            LogisticsEventType.RECOVERY_COMPLETED,
                            step=step,
                            elapsed_minutes=elapsed_end,
                            resource_id=rid,
                            prev_state=ResourceLifecycleState.RECOVERING,
                            new_state=ResourceLifecycleState.AVAILABLE,
                            position=rec.current_position,
                            reason="RECOVERY_CONDITIONS_SATISFIED",
                        )
                    )
                else:
                    block_rsn = (
                        rec.unavailability_reason
                        if new_rem > _EPS
                        else (
                            "MAINTENANCE_CLEARANCE_REQUIRED"
                            if not rec.maintenance_cleared
                            else "CREW_FATIGUE_CLEARANCE_REQUIRED"
                        )
                    )
                    self.records[rid] = replace(
                        rec,
                        recovery_remaining_minutes=new_rem,
                        unavailability_reason=block_rsn,
                    )
                    if new_rem <= _EPS:
                        step_events.append(
                            self._emit(
                                LogisticsEventType.RECOVERY_BLOCKED,
                                step=step,
                                elapsed_minutes=elapsed_end,
                                resource_id=rid,
                                prev_state=ResourceLifecycleState.RECOVERING,
                                new_state=ResourceLifecycleState.RECOVERING,
                                position=rec.current_position,
                                reason=block_rsn or "RECOVERY_CONDITION_UNMET",
                            )
                        )

        return step_events

    def _advance_refill(
        self,
        resource_id: str,
        incident_states: dict[str, AgentRuntimeState],
        dt_minutes: float,
        step: int,
        elapsed_end: float,
        step_events: list[LogisticsEvent],
    ) -> None:
        rec = self.records[resource_id]
        if rec.water_access_id is None or rec.water_source_id is None:
            return
        ap = next(a for a in self.network.water_access_points if a.access_id == rec.water_access_id)
        src = self.water_sources[rec.water_source_id]
        tank_cap = rec.package.water_tank_capacity_litres
        if tank_cap is None:
            return

        cur_w = float(rec.runtime_water_litres or 0.0)
        want_litres = min(float(ap.extraction_rate_litres_per_min) * float(dt_minutes), max(0.0, float(tank_cap) - cur_w), rec.refill_pending_litres)
        if not src.is_assumed_inexhaustible:
            src_avail = float(src.available_water_litres or 0.0)
            granted_litres = min(want_litres, src_avail)
            new_src_avail = max(0.0, src_avail - granted_litres)
            self.water_sources[src.source_id] = replace(
                src,
                available_water_litres=new_src_avail,
                operational_status=(
                    StagingStatus.DEPLETED if new_src_avail <= _EPS else src.operational_status
                ),
                total_extracted_litres=src.total_extracted_litres + granted_litres,
            )
        else:
            granted_litres = want_litres
            self.water_sources[src.source_id] = replace(
                src,
                total_extracted_litres=src.total_extracted_litres + granted_litres,
            )

        new_w = min(float(tank_cap), cur_w + granted_litres)
        rem_pending = max(0.0, rec.refill_pending_litres - granted_litres)
        rem_time = max(0.0, rec.refill_remaining_minutes - float(dt_minutes))

        # Restore calibrated suppression capacity ONLY if explicit calibration exists
        lpu = rec.package.capabilities.litres_per_suppression_unit
        new_cap = rec.runtime_capacity_units
        if lpu is not None and rec.package.capabilities.suppression_capacity_units is not None:
            max_cap = float(rec.package.capabilities.suppression_capacity_units)
            new_cap = min(max_cap, max(float(new_cap or 0.0), new_w / float(lpu)))

        done = (rem_pending <= _EPS) or (rem_time <= _EPS) or (new_w >= float(tank_cap) - _EPS) or (
            not src.is_assumed_inexhaustible and self.water_sources[src.source_id].operational_status == StagingStatus.DEPLETED
        )
        if done:
            validate_resource_lifecycle_transition(
                resource_id, rec.lifecycle_state, ResourceLifecycleState.AVAILABLE
            )
            self.records[resource_id] = replace(
                rec,
                lifecycle_state=ResourceLifecycleState.AVAILABLE,
                location_kind=ResourceLocationKind.AT_INCIDENT,
                destination_cell=None,
                water_access_id=None,
                water_source_id=None,
                refill_remaining_minutes=0.0,
                refill_pending_litres=0.0,
                eta_minutes=None,
                runtime_water_litres=new_w,
                runtime_capacity_units=new_cap,
            )
            if resource_id in incident_states:
                u = incident_states[resource_id]
                incident_states[resource_id] = replace(
                    u,
                    status=UnitStatus.AVAILABLE,
                    lifecycle_state=ResourceLifecycleState.AVAILABLE,
                    remaining_water_litres=new_w,
                    remaining_capacity_units=(
                        float(new_cap) if new_cap is not None else u.remaining_capacity_units
                    ),
                )
            step_events.append(
                self._emit(
                    LogisticsEventType.REFILL_COMPLETED,
                    step=step,
                    elapsed_minutes=elapsed_end,
                    resource_id=resource_id,
                    prev_state=ResourceLifecycleState.REFILLING,
                    new_state=ResourceLifecycleState.AVAILABLE,
                    water_source_id=src.source_id,
                    water_access_id=ap.access_id,
                    position=rec.current_position,
                    reason="REFILL_COMPLETE" if new_w >= float(tank_cap) - _EPS else "SOURCE_EXHAUSTED_PARTIAL_REFILL",
                    metadata={"remaining_water_litres": round(new_w, 1)},
                )
            )
        else:
            self.records[resource_id] = replace(
                rec,
                refill_remaining_minutes=rem_time,
                refill_pending_litres=rem_pending,
                runtime_water_litres=new_w,
                runtime_capacity_units=new_cap,
            )
            if resource_id in incident_states:
                u = incident_states[resource_id]
                incident_states[resource_id] = replace(
                    u,
                    remaining_water_litres=new_w,
                    remaining_capacity_units=(
                        float(new_cap) if new_cap is not None else u.remaining_capacity_units
                    ),
                )

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "depots": [d.to_dict() for d in self.network.depots],
            "water_sources": [self.water_sources[sid].to_dict() for sid in sorted(self.water_sources)],
            "water_access_points": [a.to_dict() for a in self.network.water_access_points],
            "resources": [self.records[rid].to_dict() for rid in sorted(self.records)],
            "route_cache_stats": {
                "hits": self.route_cache.hits,
                "misses": self.route_cache.misses,
                "entries": len(self.route_cache._cache),
            },
            "recent_events": [e.to_dict() for e in self.events[-25:]],
        }


__all__ = [
    "LogisticsEvent",
    "LogisticsEventType",
    "LogisticsRuntimeManager",
    "ResourceLogisticsRecord",
    "RoutePlanCache",
    "WaterSourceRuntimeState",
]

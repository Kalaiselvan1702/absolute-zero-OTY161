"""Phase 10 Dynamic Detection, Finite Inventory Ledger & Reserve Mobilisation.

Implements:
    - Strict CAUSAL_ONLY detection delay timeline (`ignition_step`, `detection_step`,
      `dispatch_step`, `mobilisation_start_step`, `departure_step`, `eta_step`,
      `actual_arrival_step`, `suppression_start_step`).
    - Full 10-category finite fleet inventory ledger (no 4-unit cap) with exact
      conservation across active, reserve, mobilising, travelling, committed,
      unavailable, fatigued/resting, refilling/maintenance, and unfulfilled requests.
    - Finite reserve mobilisation from configured depots only (zero free unit
      spawning; zero fabrication on REAL_OOTY_PUBLIC or zero-infrastructure inputs).
    - Opt-in ``build_synthetic_reserve_catalogue`` helper explicitly tagged
      ``SYNTHETIC`` / ``UNCALIBRATED`` for Phase 10 benchmarks and demonstrations.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.ndimage import label as _ndimage_label

from fireline.agents.contracts import AgentRuntimeState, MovementConstraints
from fireline.agents.logistics import (
    LogisticsEventType,
    LogisticsRuntimeManager,
    ResourceLogisticsRecord,
)
from fireline.agents.movement import (
    MovementPhaseState,
    UnitTravelState,
    compute_distance_remaining_m,
    compute_effective_speed_mps,
)
from fireline.agents.traversability import (
    MobilityMode,
    StaticDijkstraCache,
    TraversabilityPolicy,
    build_traversability_grid,
    get_cached_static_dijkstra_map,
    resolve_mobility_mode,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.logistics import (
    LogisticsNetworkConfig,
    RecoveryKind,
    ResourceDepot,
    ResourceLocationKind,
    StagingStatus,
    WaterAccessPoint,
    WaterSource,
)
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.resources import (
    ApparatusSpec,
    CapabilityContract,
    CrewSpec,
    OperationalResourcePackage,
    PersonnelSpec,
    ResourceCatalogue,
    ResourceCategory,
    ResourceLifecycleState,
)
from fireline.contracts.scenarios import IgnitionSpec
from fireline.contracts.units import UnitStatus
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.state import CellState, SimulationState

_EPS = 1e-9
_MOORE8 = np.ones((3, 3), dtype=np.int32)

PHASE10_SYNTHETIC_PROVENANCE_TAG = "SYNTHETIC_UNCALIBRATED_PHASE10_RESERVE_CATALOGUE"
PHASE10_CALIBRATION_STATUS = "UNCALIBRATED"


# ---------------------------------------------------------------------------
# 1. Causal Detection Delay & Deployment Timeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionConfig:
    """Configuration for causal wildfire detection lag before dispatch/optimisation."""

    detection_delay_steps: int = 0
    causal_only: bool = True
    provenance_note: str = "CONFIGURED_DETECTION_DELAY_POLICY"

    def __post_init__(self) -> None:
        if isinstance(self.detection_delay_steps, bool) or int(self.detection_delay_steps) < 0:
            raise ValueError(
                f"detection_delay_steps must be an integer >= 0, got {self.detection_delay_steps!r}"
            )
        object.__setattr__(self, "detection_delay_steps", int(self.detection_delay_steps))


@dataclass(frozen=True)
class IgnitionDetectionRecord:
    """Immutable detection record for one ignition event under CAUSAL_ONLY gating."""

    ignition_id: str
    cell: tuple[int, int]
    ignition_step: int
    detection_step: int

    def is_detected_at(self, step: int) -> bool:
        return int(step) >= int(self.detection_step)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ignition_id": self.ignition_id,
            "cell": [int(self.cell[0]), int(self.cell[1])],
            "ignition_step": int(self.ignition_step),
            "detection_step": int(self.detection_step),
        }


@dataclass(frozen=True)
class UnitDeploymentTimeline:
    """End-to-end milestone timeline for a single firefighting resource."""

    resource_id: str
    ignition_id: str | None = None
    ignition_step: int | None = None
    detection_step: int | None = None
    dispatch_step: int | None = None
    mobilisation_start_step: int | None = None
    departure_step: int | None = None
    eta_step: int | None = None
    actual_arrival_step: int | None = None
    suppression_start_step: int | None = None

    def validate_ordering(self) -> None:
        """Enforce causal monotonic step ordering across detection, mobilisation & suppression."""
        if (
            self.ignition_step is not None
            and self.detection_step is not None
            and self.detection_step < self.ignition_step
        ):
            raise ValueError("detection_step cannot precede ignition_step.")
        if (
            self.detection_step is not None
            and self.dispatch_step is not None
            and self.dispatch_step < self.detection_step
        ):
            raise ValueError(
                f"Causal violation for {self.resource_id!r}: dispatch_step ({self.dispatch_step}) "
                f"< detection_step ({self.detection_step})."
            )
        if (
            self.dispatch_step is not None
            and self.mobilisation_start_step is not None
            and self.mobilisation_start_step < self.dispatch_step
        ):
            raise ValueError("mobilisation_start_step cannot precede dispatch_step.")
        if (
            self.mobilisation_start_step is not None
            and self.departure_step is not None
            and self.departure_step < self.mobilisation_start_step
        ):
            raise ValueError("departure_step cannot precede mobilisation_start_step.")
        if (
            self.departure_step is not None
            and self.eta_step is not None
            and self.eta_step < self.departure_step
        ):
            raise ValueError("eta_step cannot precede departure_step.")
        if (
            self.departure_step is not None
            and self.actual_arrival_step is not None
            and self.actual_arrival_step < self.departure_step
        ):
            raise ValueError("actual_arrival_step cannot precede departure_step.")
        if (
            self.actual_arrival_step is not None
            and self.suppression_start_step is not None
            and self.suppression_start_step < self.actual_arrival_step
        ):
            raise ValueError(
                f"Physical violation for {self.resource_id!r}: suppression_start_step "
                f"({self.suppression_start_step}) < actual_arrival_step ({self.actual_arrival_step})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "ignition_id": self.ignition_id,
            "ignition_step": self.ignition_step,
            "detection_step": self.detection_step,
            "dispatch_step": self.dispatch_step,
            "mobilisation_start_step": self.mobilisation_start_step,
            "departure_step": self.departure_step,
            "eta_step": self.eta_step,
            "actual_arrival_step": self.actual_arrival_step,
            "suppression_start_step": self.suppression_start_step,
        }


# ---------------------------------------------------------------------------
# 2. Full 10-Category Fleet Inventory Ledger (No 4-Unit Cap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FleetInventoryLedger:
    """Full 10-category finite fleet inventory ledger without any unit-count cap."""

    total_configured: int
    initial_active: int
    deployable_reserves: int
    mobilising: int
    travelling: int
    committed: int
    unavailable: int
    fatigued_resting: int
    refilling_maintenance: int
    unfulfilled_external_requests: int
    by_resource_category: Mapping[str, int] = MappingProxyType({})
    resource_ids_by_bucket: Mapping[str, tuple[str, ...]] = MappingProxyType({})

    def __post_init__(self) -> None:
        self.verify_conservation()

    def verify_conservation(self) -> None:
        bucket_sum = (
            int(self.initial_active)
            + int(self.deployable_reserves)
            + int(self.mobilising)
            + int(self.travelling)
            + int(self.committed)
            + int(self.unavailable)
            + int(self.fatigued_resting)
            + int(self.refilling_maintenance)
        )
        if bucket_sum != int(self.total_configured):
            raise ValueError(
                f"Fleet inventory conservation violated: state buckets sum to {bucket_sum} "
                f"!= total_configured={self.total_configured}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_configured": int(self.total_configured),
            "initial_active": int(self.initial_active),
            "deployable_reserves": int(self.deployable_reserves),
            "mobilising": int(self.mobilising),
            "travelling": int(self.travelling),
            "committed": int(self.committed),
            "unavailable": int(self.unavailable),
            "fatigued_resting": int(self.fatigued_resting),
            "refilling_maintenance": int(self.refilling_maintenance),
            "unfulfilled_external_requests": int(self.unfulfilled_external_requests),
            "by_resource_category": dict(self.by_resource_category),
            "resource_ids_by_bucket": {
                k: list(v) for k, v in self.resource_ids_by_bucket.items()
            },
        }


# ---------------------------------------------------------------------------
# 3. Finite Reserve Mobilisation & Honest Shortfall Reporting
# ---------------------------------------------------------------------------


class ReserveRequestStatus(str, Enum):
    """Outcome classification for a reserve mobilisation request."""

    MOBILISED = "MOBILISED"
    PARTIALLY_MOBILISED = "PARTIALLY_MOBILISED"
    UNFULFILLED_SHORTFALL = "UNFULFILLED_SHORTFALL"
    REJECTED_PRE_DETECTION = "REJECTED_PRE_DETECTION"
    REJECTED_DUPLICATE = "REJECTED_DUPLICATE"
    REJECTED_BLOCKED = "REJECTED_BLOCKED"


@dataclass(frozen=True)
class ReserveShortfallReport:
    """Honest, non-fabricated report when reserve infrastructure/inventory cannot satisfy demand."""

    request_id: str
    requested_step: int
    target_cell: tuple[int, int]
    requested_count: int
    fulfilled_count: int
    shortfall: int
    missing_category: str
    estimated_lead_time_min: float | None
    infeasible_reason: str
    dataset_status: str
    provenance_note: str = "EXPLICIT_NON_FABRICATION_SHORTFALL_REPORT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "requested_step": int(self.requested_step),
            "target_cell": [int(self.target_cell[0]), int(self.target_cell[1])],
            "requested_count": int(self.requested_count),
            "fulfilled_count": int(self.fulfilled_count),
            "shortfall": int(self.shortfall),
            "missing_category": self.missing_category,
            "estimated_lead_time_min": (
                round(float(self.estimated_lead_time_min), 2)
                if self.estimated_lead_time_min is not None
                else None
            ),
            "infeasible_reason": self.infeasible_reason,
            "dataset_status": self.dataset_status,
            "provenance_note": self.provenance_note,
        }


@dataclass(frozen=True)
class ReserveMobilisationOutcome:
    """Result of requesting reserve resources from DynamicFleetManager."""

    request_id: str
    status: ReserveRequestStatus
    step: int
    target_cell: tuple[int, int]
    mobilised_resource_ids: tuple[str, ...] = ()
    shortfall_report: ReserveShortfallReport | None = None
    reason: str = ""
    timelines: tuple[UnitDeploymentTimeline, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status.value,
            "step": int(self.step),
            "target_cell": [int(self.target_cell[0]), int(self.target_cell[1])],
            "mobilised_resource_ids": list(self.mobilised_resource_ids),
            "shortfall_report": (
                self.shortfall_report.to_dict() if self.shortfall_report is not None else None
            ),
            "reason": self.reason,
            "timelines": [t.to_dict() for t in self.timelines],
        }


def _extract_ignition_records(
    ignitions: Sequence[IgnitionEvent | IgnitionSpec],
    detection_config: DetectionConfig,
) -> tuple[IgnitionDetectionRecord, ...]:
    records: list[IgnitionDetectionRecord] = []
    for idx, ig in enumerate(ignitions):
        ig_id = getattr(ig, "event_id", None) or f"ign_{idx}"
        ig_step = int(ig.step)
        det_step = ig_step + (
            int(detection_config.detection_delay_steps) if detection_config.causal_only else 0
        )
        records.append(
            IgnitionDetectionRecord(
                ignition_id=str(ig_id),
                cell=(int(ig.row), int(ig.col)),
                ignition_step=ig_step,
                detection_step=det_step,
            )
        )
    records.sort(key=lambda r: (r.ignition_step, r.detection_step, r.cell, r.ignition_id))
    return tuple(records)


def _classify_bucket_for_record(
    rec: ResourceLogisticsRecord,
    *,
    incident_state: AgentRuntimeState | None,
    depot_status: StagingStatus | None,
) -> str:
    """Assign each resource to exactly one mutually exclusive inventory bucket."""
    lc = rec.lifecycle_state
    if incident_state is not None and rec.location_kind == ResourceLocationKind.AT_INCIDENT:
        st = incident_state.status
        if st == UnitStatus.UNAVAILABLE or lc == ResourceLifecycleState.UNAVAILABLE:
            return "unavailable"
        if lc == ResourceLifecycleState.REFILLING or (
            lc == ResourceLifecycleState.RECOVERING
            and rec.recovery_kind
            in (
                RecoveryKind.EQUIPMENT_MAINTENANCE,
                RecoveryKind.VEHICLE_DOWNTIME,
                RecoveryKind.WATER_DEPLETION,
            )
        ):
            return "refilling_maintenance"
        if st == UnitStatus.COOLDOWN or lc in (
            ResourceLifecycleState.COOLDOWN,
            ResourceLifecycleState.RECOVERING,
        ):
            return "fatigued_resting"
        if st == UnitStatus.MOVING or lc in (
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.RETURNING,
        ):
            return "travelling"
        if st in (UnitStatus.DISPATCHED, UnitStatus.SUPPRESSING) or lc in (
            ResourceLifecycleState.ASSIGNED,
            ResourceLifecycleState.SUPPRESSING,
        ):
            return "committed"
        return "initial_active"

    if lc == ResourceLifecycleState.UNAVAILABLE or (
        rec.location_kind == ResourceLocationKind.STAGING_DEPOT
        and depot_status == StagingStatus.CLOSED
    ):
        return "unavailable"
    if lc == ResourceLifecycleState.REFILLING or (
        lc == ResourceLifecycleState.RECOVERING
        and rec.recovery_kind
        in (
            RecoveryKind.EQUIPMENT_MAINTENANCE,
            RecoveryKind.VEHICLE_DOWNTIME,
            RecoveryKind.WATER_DEPLETION,
        )
    ):
        return "refilling_maintenance"
    if lc in (ResourceLifecycleState.COOLDOWN, ResourceLifecycleState.RECOVERING):
        return "fatigued_resting"
    if lc == ResourceLifecycleState.MOBILISING:
        return "mobilising"
    if lc in (ResourceLifecycleState.TRAVELLING, ResourceLifecycleState.RETURNING):
        return "travelling"
    if lc in (ResourceLifecycleState.ASSIGNED, ResourceLifecycleState.SUPPRESSING):
        return "committed"
    if rec.location_kind == ResourceLocationKind.STAGING_DEPOT:
        return "deployable_reserves"
    return "initial_active"


def _classify_bucket_for_agent(agent: AgentRuntimeState) -> str:
    st = agent.status
    lc = agent.lifecycle_state
    if st == UnitStatus.UNAVAILABLE or lc == ResourceLifecycleState.UNAVAILABLE:
        return "unavailable"
    if lc == ResourceLifecycleState.REFILLING:
        return "refilling_maintenance"
    if st == UnitStatus.COOLDOWN or lc in (
        ResourceLifecycleState.COOLDOWN,
        ResourceLifecycleState.RECOVERING,
    ):
        return "fatigued_resting"
    if st == UnitStatus.MOVING or lc in (
        ResourceLifecycleState.TRAVELLING,
        ResourceLifecycleState.RETURNING,
    ):
        return "travelling"
    if st in (UnitStatus.DISPATCHED, UnitStatus.SUPPRESSING) or lc in (
        ResourceLifecycleState.ASSIGNED,
        ResourceLifecycleState.SUPPRESSING,
    ):
        return "committed"
    return "initial_active"


class DynamicFleetManager:
    """Clonable Phase 10 manager for causal detection, finite reserves & travel timelines."""

    def __init__(
        self,
        dataset: FirelineDataset,
        *,
        ignitions: Sequence[IgnitionEvent | IgnitionSpec] = (),
        detection_config: DetectionConfig | None = None,
        traversability_policy: TraversabilityPolicy | None = None,
        incident_states: Mapping[str, AgentRuntimeState] | None = None,
        logistics_manager: LogisticsRuntimeManager | None = None,
        dijkstra_cache: StaticDijkstraCache | None = None,
    ) -> None:
        self.dataset = dataset
        self.detection_config = detection_config or DetectionConfig()
        self.traversability_policy = traversability_policy or TraversabilityPolicy()
        self.dijkstra_cache = dijkstra_cache or StaticDijkstraCache(max_entries=256)
        self.ignition_records: tuple[IgnitionDetectionRecord, ...] = _extract_ignition_records(
            ignitions, self.detection_config
        )

        self._incident_states: dict[str, AgentRuntimeState] = dict(incident_states or {})
        if not self._incident_states and dataset.units:
            from fireline.agents.contracts import initialize_agent_states

            self._incident_states = initialize_agent_states(
                dataset.units,
                dataset.grid,
                allow_same_cell_occupancy=True,
            )

        if logistics_manager is not None:
            self.logistics_manager: LogisticsRuntimeManager | None = logistics_manager
        elif dataset.logistics is not None:
            self.logistics_manager = LogisticsRuntimeManager(
                dataset.logistics,
                dataset,
                self._incident_states,
                traversability_policy=self.traversability_policy,
            )
        else:
            self.logistics_manager = None

        self._timelines: dict[str, UnitDeploymentTimeline] = {}
        self._travel_states: dict[str, UnitTravelState] = {}
        self._processed_requests: dict[str, ReserveMobilisationOutcome] = {}
        self._shortfalls: list[ReserveShortfallReport] = []
        self._unfulfilled_external_requests: int = 0

        # Register configured units with empty pre-dispatch timelines
        for uid in self._all_configured_resource_ids():
            self._timelines[uid] = UnitDeploymentTimeline(resource_id=uid)

    def _all_configured_resource_ids(self) -> tuple[str, ...]:
        if self.logistics_manager is not None:
            return tuple(sorted(self.logistics_manager.records))
        return tuple(sorted(self._incident_states))

    def clone(
        self,
        *,
        freeze_buffers: bool = False,
        retain_history: bool = True,
    ) -> DynamicFleetManager:
        cloned = object.__new__(DynamicFleetManager)
        cloned.dataset = self.dataset
        cloned.detection_config = self.detection_config
        cloned.traversability_policy = self.traversability_policy
        cloned.dijkstra_cache = StaticDijkstraCache(max_entries=self.dijkstra_cache.max_entries)
        cloned.ignition_records = self.ignition_records
        cloned.logistics_manager = (
            self.logistics_manager.clone(
                freeze_buffers=freeze_buffers, retain_history=retain_history
            )
            if self.logistics_manager is not None
            else None
        )
        inc_copy = dict(sorted(self._incident_states.items()))
        tl_copy = dict(sorted(self._timelines.items()))
        tv_copy = dict(sorted(self._travel_states.items()))
        req_copy = dict(sorted(self._processed_requests.items()))
        cloned._incident_states = MappingProxyType(inc_copy) if freeze_buffers else inc_copy  # type: ignore[assignment]
        cloned._timelines = MappingProxyType(tl_copy) if freeze_buffers else tl_copy  # type: ignore[assignment]
        cloned._travel_states = MappingProxyType(tv_copy) if freeze_buffers else tv_copy  # type: ignore[assignment]
        cloned._processed_requests = MappingProxyType(req_copy) if freeze_buffers else req_copy  # type: ignore[assignment]
        if not retain_history:
            cloned._shortfalls = () if freeze_buffers else []  # type: ignore[assignment]
        elif freeze_buffers:
            cloned._shortfalls = tuple(self._shortfalls)  # type: ignore[assignment]
        else:
            cloned._shortfalls = list(self._shortfalls)
        cloned._unfulfilled_external_requests = int(self._unfulfilled_external_requests)
        return cloned

    def _assert_mutable(self) -> None:
        if isinstance(self._timelines, MappingProxyType):
            raise RuntimeError("Cannot mutate frozen DynamicFleetManager; call clone() first.")

    # --- Causal Detection Queries ---

    def earliest_detection_step(self) -> int | None:
        if not self.ignition_records:
            return None
        return min(r.detection_step for r in self.ignition_records)

    def is_incident_detected(self, step: int) -> bool:
        if not self.detection_config.causal_only:
            return bool(self.ignition_records)
        return any(r.is_detected_at(step) for r in self.ignition_records)

    def get_causal_visible_ignitions(self, step: int) -> tuple[IgnitionDetectionRecord, ...]:
        if not self.detection_config.causal_only:
            return self.ignition_records
        return tuple(r for r in self.ignition_records if r.is_detected_at(step))

    def get_causal_visible_burning_mask(
        self,
        sim_state: SimulationState,
        step: int,
    ) -> np.ndarray:
        """Return burning mask strictly hiding fire components not yet detected at ``step``."""
        burning = np.asarray(sim_state.cell_state == int(CellState.BURNING), dtype=bool)
        if not self.detection_config.causal_only or not self.ignition_records:
            return burning
        detected = self.get_causal_visible_ignitions(step)
        if not detected:
            return np.zeros_like(burning, dtype=bool)
        if len(detected) == len(self.ignition_records):
            return burning

        # Hide connected fire components that contain ONLY undetected ignitions.
        active_or_burned = (sim_state.cell_state == int(CellState.BURNING)) | (
            sim_state.cell_state == int(CellState.BURNED)
        )
        comp_labels, _ = _ndimage_label(active_or_burned, structure=_MOORE8)
        visible_comp_ids: set[int] = set()
        for rec in detected:
            cid = int(comp_labels[rec.cell[0], rec.cell[1]])
            if cid > 0:
                visible_comp_ids.add(cid)
        if not visible_comp_ids:
            return np.zeros_like(burning, dtype=bool)
        visible_comps = np.isin(comp_labels, list(visible_comp_ids))
        return burning & visible_comps

    # --- 10-Category Inventory Ledger ---

    def sync_incident_states(self, incident_states: Mapping[str, AgentRuntimeState]) -> None:
        self._assert_mutable()
        self._incident_states = dict(incident_states)
        if self.logistics_manager is not None:
            self.logistics_manager.sync_incident_states(self._incident_states)

    def get_ledger(self) -> FleetInventoryLedger:
        buckets: dict[str, list[str]] = {
            "initial_active": [],
            "deployable_reserves": [],
            "mobilising": [],
            "travelling": [],
            "committed": [],
            "unavailable": [],
            "fatigued_resting": [],
            "refilling_maintenance": [],
        }
        cat_counts: dict[str, int] = {}

        if self.logistics_manager is not None:
            for rid in sorted(self.logistics_manager.records):
                rec = self.logistics_manager.records[rid]
                cat_val = rec.package.category.value
                cat_counts[cat_val] = cat_counts.get(cat_val, 0) + 1
                dep_status = (
                    self.logistics_manager.network.depot_by_id(rec.depot_id).operational_status
                    if rec.depot_id is not None
                    else None
                )
                bucket = _classify_bucket_for_record(
                    rec,
                    incident_state=self._incident_states.get(rid),
                    depot_status=dep_status,
                )
                buckets[bucket].append(rid)
            total_cfg = len(self.logistics_manager.records)
        else:
            for rid in sorted(self._incident_states):
                u = self._incident_states[rid]
                cat_val = u.spec.resource_category.value
                cat_counts[cat_val] = cat_counts.get(cat_val, 0) + 1
                bucket = _classify_bucket_for_agent(u)
                buckets[bucket].append(rid)
            total_cfg = len(self._incident_states)

        return FleetInventoryLedger(
            total_configured=total_cfg,
            initial_active=len(buckets["initial_active"]),
            deployable_reserves=len(buckets["deployable_reserves"]),
            mobilising=len(buckets["mobilising"]),
            travelling=len(buckets["travelling"]),
            committed=len(buckets["committed"]),
            unavailable=len(buckets["unavailable"]),
            fatigued_resting=len(buckets["fatigued_resting"]),
            refilling_maintenance=len(buckets["refilling_maintenance"]),
            unfulfilled_external_requests=int(self._unfulfilled_external_requests),
            by_resource_category=MappingProxyType(dict(sorted(cat_counts.items()))),
            resource_ids_by_bucket=MappingProxyType(
                {k: tuple(v) for k, v in buckets.items()}
            ),
        )

    # --- Reserve Mobilisation & Timeline Recording ---

    def _resolve_detection_context(
        self, step: int, ignition_id: str | None
    ) -> tuple[bool, IgnitionDetectionRecord | None]:
        if ignition_id is not None:
            for rec in self.ignition_records:
                if rec.ignition_id == ignition_id:
                    return rec.is_detected_at(step), rec
        detected = self.get_causal_visible_ignitions(step)
        if not detected:
            first_rec = self.ignition_records[0] if self.ignition_records else None
            return False, first_rec
        return True, detected[0]

    def record_incident_dispatch(
        self,
        resource_id: str,
        *,
        step: int,
        eta_step: int | None = None,
        ignition_id: str | None = None,
    ) -> UnitDeploymentTimeline:
        """Record causal dispatch step for an incident unit (enforcing detection gate)."""
        self._assert_mutable()
        ok_det, ig_rec = self._resolve_detection_context(step, ignition_id)
        if self.detection_config.causal_only and self.ignition_records and not ok_det:
            det_s = ig_rec.detection_step if ig_rec is not None else None
            raise ValueError(
                f"Causal violation: cannot dispatch {resource_id!r} at step {step} "
                f"before detection_step={det_s}."
            )
        prev = self._timelines.get(resource_id, UnitDeploymentTimeline(resource_id=resource_id))
        updated = replace(
            prev,
            ignition_id=prev.ignition_id or (ig_rec.ignition_id if ig_rec else ignition_id),
            ignition_step=(
                prev.ignition_step
                if prev.ignition_step is not None
                else (ig_rec.ignition_step if ig_rec else None)
            ),
            detection_step=(
                prev.detection_step
                if prev.detection_step is not None
                else (ig_rec.detection_step if ig_rec else None)
            ),
            dispatch_step=int(step) if prev.dispatch_step is None else prev.dispatch_step,
            departure_step=int(step) if prev.departure_step is None else prev.departure_step,
            eta_step=eta_step if eta_step is not None else prev.eta_step,
        )
        updated.validate_ordering()
        self._timelines[resource_id] = updated
        return updated

    def record_suppression_started(
        self,
        resource_id: str,
        *,
        step: int,
        actual_arrival_step: int | None = None,
    ) -> UnitDeploymentTimeline:
        """Record suppression start enforcing actual_arrival_step <= suppression_start_step."""
        self._assert_mutable()
        prev = self._timelines.get(resource_id, UnitDeploymentTimeline(resource_id=resource_id))
        arr_step = (
            actual_arrival_step
            if actual_arrival_step is not None
            else (prev.actual_arrival_step if prev.actual_arrival_step is not None else int(step))
        )
        updated = replace(
            prev,
            actual_arrival_step=arr_step,
            suppression_start_step=(
                int(step)
                if prev.suppression_start_step is None
                else prev.suppression_start_step
            ),
        )
        updated.validate_ordering()
        self._timelines[resource_id] = updated
        return updated

    def _estimate_pipeline_lead_time_min(
        self,
        cat_filter: str | None,
        *,
        elapsed_minutes: float,
    ) -> float | None:
        if self.logistics_manager is None:
            return None
        leads: list[float] = []
        for rec in self.logistics_manager.records.values():
            if cat_filter is not None and rec.package.category.value != cat_filter:
                continue
            if rec.lifecycle_state in (
                ResourceLifecycleState.MOBILISING,
                ResourceLifecycleState.TRAVELLING,
            ) and rec.eta_minutes is not None:
                leads.append(max(0.0, float(rec.eta_minutes) - float(elapsed_minutes)))
            elif rec.lifecycle_state == ResourceLifecycleState.REFILLING:
                leads.append(max(0.0, float(rec.refill_remaining_minutes)))
            elif rec.lifecycle_state == ResourceLifecycleState.RECOVERING:
                leads.append(max(0.0, float(rec.recovery_remaining_minutes)))
        return min(leads) if leads else None

    def request_reserve_mobilisation(
        self,
        request_id: str,
        target_cell: tuple[int, int],
        *,
        sim_state: SimulationState,
        step: int,
        elapsed_minutes: float,
        required_category: ResourceCategory | str | None = None,
        count: int = 1,
        ignition_id: str | None = None,
    ) -> ReserveMobilisationOutcome:
        """Mobilise up to ``count`` finite reserve units; report honest shortfalls without spawning."""
        self._assert_mutable()
        if isinstance(count, bool) or int(count) <= 0:
            raise ValueError(f"count must be int > 0, got {count!r}")
        req_count = int(count)
        dst = (int(target_cell[0]), int(target_cell[1]))
        cat_str = (
            required_category.value
            if isinstance(required_category, ResourceCategory)
            else (str(required_category) if required_category is not None else "ANY_RESERVE_RESOURCE")
        )
        cat_filter = (
            required_category.value
            if isinstance(required_category, ResourceCategory)
            else (str(required_category) if required_category is not None else None)
        )

        # 1. Duplicate request prevention
        if request_id in self._processed_requests:
            dup_out = ReserveMobilisationOutcome(
                request_id=request_id,
                status=ReserveRequestStatus.REJECTED_DUPLICATE,
                step=int(step),
                target_cell=dst,
                reason="DUPLICATE_MOBILISATION_REQUEST_ID",
            )
            return dup_out

        # 2. Strict CAUSAL_ONLY detection gate
        ok_det, ig_rec = self._resolve_detection_context(step, ignition_id)
        if self.detection_config.causal_only and self.ignition_records and not ok_det:
            det_s = ig_rec.detection_step if ig_rec is not None else None
            out = ReserveMobilisationOutcome(
                request_id=request_id,
                status=ReserveRequestStatus.REJECTED_PRE_DETECTION,
                step=int(step),
                target_cell=dst,
                reason=f"PRE_DETECTION_CAUSAL_HOLD(detection_step={det_s})",
            )
            return out

        # 3. Zero infrastructure / Real Ooty honesty (never fabricate depots, roads, or units)
        if self.logistics_manager is None or len(self.logistics_manager.network.depots) == 0:
            ds_stat = self.dataset.dataset_status
            infeasible_reason = (
                "NO_CONFIGURED_RESERVE_INFRASTRUCTURE_REAL_OOTY"
                if "REAL" in ds_stat.upper() or "OOTY" in ds_stat.upper()
                else "NO_CONFIGURED_RESERVE_DEPOTS"
            )
            report = ReserveShortfallReport(
                request_id=request_id,
                requested_step=int(step),
                target_cell=dst,
                requested_count=req_count,
                fulfilled_count=0,
                shortfall=req_count,
                missing_category=cat_str,
                estimated_lead_time_min=None,
                infeasible_reason=infeasible_reason,
                dataset_status=ds_stat,
            )
            self._unfulfilled_external_requests += req_count
            self._shortfalls.append(report)
            out = ReserveMobilisationOutcome(
                request_id=request_id,
                status=ReserveRequestStatus.UNFULFILLED_SHORTFALL,
                step=int(step),
                target_cell=dst,
                shortfall_report=report,
                reason=infeasible_reason,
            )
            self._processed_requests[request_id] = out
            return out

        # 4. Evaluate finite staged depot inventory via cached static Dijkstra + dynamic fire check
        lm = self.logistics_manager
        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        occupied = {u.position for u in self._incident_states.values()}

        all_staged = [
            rec
            for rec in sorted(lm.records.values(), key=lambda r: r.resource_id)
            if rec.location_kind == ResourceLocationKind.STAGING_DEPOT
        ]
        matching_staged = [
            rec
            for rec in all_staged
            if cat_filter is None or rec.package.category.value == cat_filter
        ]
        avail_candidates = [
            rec
            for rec in matching_staged
            if rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
            and rec.depot_id is not None
        ]

        feasible: list[tuple[float, float, str, ResourceLogisticsRecord, tuple[int, int], Any]] = []
        last_fail_reason = (
            "NO_MATCHING_CATEGORY_IN_RESERVES"
            if (all_staged and not matching_staged)
            else "RESERVE_INVENTORY_EXHAUSTED"
        )

        for rec in avail_candidates:
            assert rec.depot_id is not None
            depot = lm.network.depot_by_id(rec.depot_id)
            if depot.operational_status != StagingStatus.OPERATIONAL:
                last_fail_reason = f"DEPOT_{depot.operational_status.value}"
                continue
            caps = rec.package.capabilities
            if caps.travel_speed_m_s is None:
                last_fail_reason = "UNKNOWN_TRAVEL_SPEED"
                continue
            cons = MovementConstraints(
                allow_water_traversal=bool(caps.allow_water_traversal),
                max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
                allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
            )
            app_type = rec.package.apparatus.apparatus_type if rec.package.apparatus else None
            mob_mode = resolve_mobility_mode(
                rec.package.category,
                apparatus_type=app_type,
                phase10_terrain_physics=self.traversability_policy.phase10_terrain_physics,
            )
            req_road = mob_mode == MobilityMode.ROAD_ONLY_VEHICLE
            trav = build_traversability_grid(
                self.dataset,
                unit_constraints=cons,
                policy=self.traversability_policy,
                active_fire_mask=active_fire_mask,
                occupied_cells=occupied - {rec.current_position},
                agent_category=rec.package.category,
                require_road_access=req_road,
                mobility_mode=mob_mode,
                apparatus_type=app_type,
            )
            eff_dst = dst
            if bool(active_fire_mask[dst[0], dst[1]]) and not cons.allow_active_fire_traversal:
                from fireline.agents.targets import find_engagement_cells

                engs = find_engagement_cells(
                    dst,
                    trav,
                    self.dataset.grid,
                    engagement_range_cells=max(1, int(caps.effective_range_cells or 1)),
                    allow_direct_target_cell_fallback=False,
                )
                if not engs:
                    last_fail_reason = "ALL_CANDIDATE_ROUTES_BLOCKED_WATER_OR_TERRAIN"
                    continue
                eff_dst = engs[0][0]

            dmap = get_cached_static_dijkstra_map(
                rec.current_position,
                trav,
                self.dataset.grid,
                agent_category=rec.package.category,
                require_road_access=req_road,
                allow_start_blocked=True,
                cache=self.dijkstra_cache,
            )
            route_p10 = dmap.reconstruct_route(
                eff_dst, trav, self.dataset.grid, float(caps.travel_speed_m_s)
            )
            if route_p10 is None:
                last_fail_reason = (
                    "ALL_CANDIDATE_ROUTES_BLOCKED_WATER_OR_TERRAIN"
                    if not req_road
                    else "ROAD_ACCESS_OR_TERRAIN_UNREACHABLE"
                )
                continue
            travel_min = route_p10.estimated_travel_minutes
            delay_min = depot.mobilisation_delay_for(rec.package.category)
            feasible.append((delay_min + travel_min, delay_min, rec.resource_id, rec, eff_dst, route_p10))

        feasible.sort(key=lambda item: (item[0], item[1], item[2]))
        mobilised_ids: list[str] = []
        created_timelines: list[UnitDeploymentTimeline] = []
        step_min = float(self.dataset.grid.step_minutes)

        for _, _, rid, rec, eff_dst, route_p10 in feasible:
            if len(mobilised_ids) >= req_count:
                break
            ok, msg = lm.request_mobilisation(
                rid,
                eff_dst,
                sim_state=sim_state,
                step=int(step),
                elapsed_minutes=float(elapsed_minutes),
                incident_states=self._incident_states,
            )
            if not ok:
                last_fail_reason = msg
                continue
            updated_rec = lm.records[rid]
            delay_min = float(updated_rec.mobilisation_delay_remaining_min)
            # Align LogisticsRuntimeManager route with Phase 10 category/road-constrained route
            if updated_rec.planned_route != route_p10:
                tot_eta_rel = delay_min + route_p10.estimated_travel_minutes
                abs_eta = float(elapsed_minutes) + tot_eta_rel
                est_arr_step = int(step + math.ceil(max(tot_eta_rel, _EPS) / step_min))
                updated_rec = replace(
                    updated_rec,
                    planned_route=route_p10,
                    eta_minutes=abs_eta,
                    arrival_step=est_arr_step,
                )
                lm.records[rid] = updated_rec
            dep_step = int(step + math.ceil(max(delay_min, 0.0) / step_min)) if delay_min > _EPS else int(step)
            tl = UnitDeploymentTimeline(
                resource_id=rid,
                ignition_id=ig_rec.ignition_id if ig_rec else ignition_id,
                ignition_step=ig_rec.ignition_step if ig_rec else None,
                detection_step=ig_rec.detection_step if ig_rec else None,
                dispatch_step=int(step),
                mobilisation_start_step=int(step),
                departure_step=dep_step if delay_min <= _EPS else None,
                eta_step=updated_rec.arrival_step,
            )
            tl.validate_ordering()
            self._timelines[rid] = tl
            created_timelines.append(tl)

            route = updated_rec.planned_route
            base_spd = float(updated_rec.package.capabilities.travel_speed_m_s or 1.0)
            self._travel_states[rid] = UnitTravelState(
                unit_id=rid,
                current_position=updated_rec.current_position,
                destination=eff_dst,
                planned_route=route,
                distance_remaining_m=compute_distance_remaining_m(route, 0, 0.0),
                effective_speed_mps=compute_effective_speed_mps(base_spd, route, 0),
                estimated_arrival_step=updated_rec.arrival_step,
                actual_arrival_step=None,
                movement_state=(
                    MovementPhaseState.MOBILISING
                    if updated_rec.lifecycle_state == ResourceLifecycleState.MOBILISING
                    else MovementPhaseState.TRAVELLING
                ),
                base_speed_mps=base_spd,
                estimated_arrival_minutes=updated_rec.eta_minutes,
            )
            mobilised_ids.append(rid)

        fulfilled = len(mobilised_ids)
        shortfall_cnt = req_count - fulfilled
        shortfall_report: ReserveShortfallReport | None = None

        if shortfall_cnt > 0:
            lead_min = self._estimate_pipeline_lead_time_min(
                cat_filter, elapsed_minutes=elapsed_minutes
            )
            shortfall_report = ReserveShortfallReport(
                request_id=request_id,
                requested_step=int(step),
                target_cell=dst,
                requested_count=req_count,
                fulfilled_count=fulfilled,
                shortfall=shortfall_cnt,
                missing_category=cat_str,
                estimated_lead_time_min=lead_min,
                infeasible_reason=last_fail_reason,
                dataset_status=self.dataset.dataset_status,
            )
            self._unfulfilled_external_requests += shortfall_cnt
            self._shortfalls.append(shortfall_report)

        if fulfilled == req_count:
            status = ReserveRequestStatus.MOBILISED
            reason = "MOBILISED_FROM_CONFIGURED_DEPOT"
        elif fulfilled > 0:
            status = ReserveRequestStatus.PARTIALLY_MOBILISED
            reason = last_fail_reason
        else:
            status = ReserveRequestStatus.UNFULFILLED_SHORTFALL
            reason = last_fail_reason

        out = ReserveMobilisationOutcome(
            request_id=request_id,
            status=status,
            step=int(step),
            target_cell=dst,
            mobilised_resource_ids=tuple(mobilised_ids),
            shortfall_report=shortfall_report,
            reason=reason,
            timelines=tuple(created_timelines),
        )
        self._processed_requests[request_id] = out
        return out

    def step_advance(
        self,
        sim_state: SimulationState,
        *,
        step: int,
        elapsed_start: float,
        elapsed_end: float,
        dt_minutes: float,
        incident_states: dict[str, AgentRuntimeState] | None = None,
    ) -> list[Any]:
        """Advance logistics & travel timelines cleanly across one interval."""
        self._assert_mutable()
        if incident_states is not None:
            self._incident_states = incident_states
        if self.logistics_manager is None:
            return []

        events = self.logistics_manager.step_advance(
            incident_states=self._incident_states,
            sim_state=sim_state,
            step=int(step),
            elapsed_start=float(elapsed_start),
            elapsed_end=float(elapsed_end),
            dt_minutes=float(dt_minutes),
        )
        for ev in events:
            rid = ev.resource_id
            prev_tl = self._timelines.get(rid, UnitDeploymentTimeline(resource_id=rid))
            if ev.event_type == LogisticsEventType.TRANSIT_STARTED and prev_tl.departure_step is None:
                upd = replace(prev_tl, departure_step=int(step))
                upd.validate_ordering()
                self._timelines[rid] = upd
            elif ev.event_type == LogisticsEventType.RESOURCE_ARRIVED_AT_INCIDENT:
                arr_step = int(step + 1)
                upd = replace(
                    prev_tl,
                    departure_step=prev_tl.departure_step if prev_tl.departure_step is not None else int(step),
                    actual_arrival_step=arr_step,
                )
                upd.validate_ordering()
                self._timelines[rid] = upd

        # Keep explicit per-unit travel states synchronized
        for rid, rec in self.logistics_manager.records.items():
            prev_tv = self._travel_states.get(rid)
            if prev_tv is None and rec.location_kind != ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                continue
            base_spd = float(rec.package.capabilities.travel_speed_m_s or 1.0)
            if rec.location_kind == ResourceLocationKind.AT_INCIDENT and prev_tv is not None:
                self._travel_states[rid] = replace(
                    prev_tv,
                    current_position=rec.current_position,
                    distance_remaining_m=0.0,
                    actual_arrival_step=rec.arrival_step,
                    actual_arrival_minutes=rec.eta_minutes,
                    movement_state=MovementPhaseState.ARRIVED,
                )
            elif rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                m_state = (
                    MovementPhaseState.MOBILISING
                    if rec.lifecycle_state == ResourceLifecycleState.MOBILISING
                    else MovementPhaseState.TRAVELLING
                )
                self._travel_states[rid] = UnitTravelState(
                    unit_id=rid,
                    current_position=rec.current_position,
                    destination=rec.destination_cell,
                    planned_route=rec.planned_route,
                    distance_remaining_m=compute_distance_remaining_m(
                        rec.planned_route, rec.route_leg_index, rec.leg_progress_m
                    ),
                    effective_speed_mps=compute_effective_speed_mps(
                        base_spd, rec.planned_route, rec.route_leg_index
                    ),
                    estimated_arrival_step=rec.arrival_step,
                    actual_arrival_step=None,
                    movement_state=m_state,
                    route_leg_index=rec.route_leg_index,
                    leg_progress_m=rec.leg_progress_m,
                    base_speed_mps=base_spd,
                    estimated_arrival_minutes=rec.eta_minutes,
                )
        return events

    def get_timeline(self, resource_id: str) -> UnitDeploymentTimeline | None:
        return self._timelines.get(resource_id)

    def get_travel_state(self, resource_id: str) -> UnitTravelState | None:
        return self._travel_states.get(resource_id)

    @property
    def shortfalls(self) -> tuple[ReserveShortfallReport, ...]:
        return tuple(self._shortfalls)

    def digest(self) -> str:
        parts = [
            f"det={self.detection_config.detection_delay_steps}:{int(self.detection_config.causal_only)}",
            f"unful={self._unfulfilled_external_requests}",
            self.logistics_manager.digest() if self.logistics_manager is not None else "NO_LOGISTICS",
        ]
        for rid in sorted(self._timelines):
            tl = self._timelines[rid]
            parts.append(
                f"{rid}:{tl.dispatch_step}:{tl.departure_step}:{tl.actual_arrival_step}:{tl.suppression_start_step}"
            )
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def to_snapshot_dict(self, *, current_step: int | None = None) -> dict[str, Any]:
        return {
            "detection_config": {
                "detection_delay_steps": self.detection_config.detection_delay_steps,
                "causal_only": self.detection_config.causal_only,
                "provenance_note": self.detection_config.provenance_note,
            },
            "incident_detected": (
                self.is_incident_detected(current_step) if current_step is not None else None
            ),
            "ignitions": [r.to_dict() for r in self.ignition_records],
            "ledger": self.get_ledger().to_dict(),
            "timelines": {
                rid: self._timelines[rid].to_dict() for rid in sorted(self._timelines)
            },
            "shortfalls": [s.to_dict() for s in self._shortfalls],
        }


# ---------------------------------------------------------------------------
# 4. Opt-In Synthetic Reserve Catalogue Helper (SYNTHETIC / UNCALIBRATED)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticReserveCatalogueBundle:
    """Explicit synthetic staging & heterogeneous reserve bundle (UNCALIBRATED)."""

    logistics: LogisticsNetworkConfig
    depots: tuple[ResourceDepot, ...]
    water_sources: tuple[WaterSource, ...]
    water_access_points: tuple[WaterAccessPoint, ...]
    reserve_packages: tuple[OperationalResourcePackage, ...]
    initial_units: tuple[OperationalResourcePackage, ...]
    catalogue: ResourceCatalogue
    provenance_tag: str = PHASE10_SYNTHETIC_PROVENANCE_TAG
    calibration_status: str = PHASE10_CALIBRATION_STATUS

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance_tag": self.provenance_tag,
            "calibration_status": self.calibration_status,
            "initial_units_count": len(self.initial_units),
            "reserve_packages_count": len(self.reserve_packages),
            "depots": [d.to_dict() for d in self.depots],
            "water_sources": [w.to_dict() for w in self.water_sources],
            "water_access_points": [a.to_dict() for a in self.water_access_points],
        }


def _make_synthetic_preset_package(
    resource_id: str,
    preset_kind: str,
    row: int,
    col: int,
    *,
    provenance: LayerProvenance,
) -> OperationalResourcePackage:
    """Build one UNCALIBRATED literature-grounded synthetic OperationalResourcePackage."""
    kind = preset_kind.upper()
    if kind == "GROUND_CREW":
        crew = CrewSpec(
            crew_id=f"crew_{resource_id}",
            personnel=(PersonnelSpec(personnel_id=f"pers_{resource_id}", headcount=20),),
            nominal_headcount=20,
            qualification_categories=("TYPE_1_IHC",),
            supported_task_categories=("FLANK_CONTAINMENT", "DIRECT_ATTACK", "INDIRECT_LINE"),
        )
        caps = CapabilityContract(
            suppression_capacity_units=180.0,
            suppression_rate_units_per_min=0.65,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            travel_speed_m_s=1.20,
            allow_water_traversal=False,
            max_traversable_slope_deg=40.0,
            max_fireline_intensity_kw_per_m=346.0,
            crew_size=20,
            supported_task_categories=("FLANK_CONTAINMENT", "DIRECT_ATTACK", "INDIRECT_LINE"),
            capability_provenance="SYNTHETIC_UNCALIBRATED_T1_IHC_CREW_20",
        )
        return OperationalResourcePackage(
            resource_id=resource_id,
            category=ResourceCategory.GROUND_CREW,
            row=row,
            col=col,
            crew=crew,
            apparatus=None,
            capabilities=caps,
            cooldown_minutes=20.0,
            provenance=provenance,
            operating_profile_provenance="SYNTHETIC_UNCALIBRATED_PHASE10_PRESET",
        )

    if kind == "TYPE_3_ENGINE":
        crew = CrewSpec(
            crew_id=f"crew_{resource_id}",
            personnel=(PersonnelSpec(personnel_id=f"pers_{resource_id}", headcount=4),),
            nominal_headcount=4,
            qualification_categories=("WILDLAND_ENGINE_CREW",),
            supported_task_categories=("HEAD_FIRE", "FLANK_CONTAINMENT", "CHOKEPOINT_PROTECTION"),
        )
        app = ApparatusSpec(
            apparatus_id=f"app_{resource_id}",
            apparatus_type="TYPE_3_ENGINE",
            transport_capacity_personnel=5,
            suppression_equipment=("PUMP_150GPM", "HOSE_LINE_305M"),
            water_tank_capacity_litres=1893.0,
            remaining_water_litres=1893.0,
            refill_compatible=True,
        )
        caps = CapabilityContract(
            suppression_capacity_units=37.9,
            suppression_rate_units_per_min=2.28,
            suppression_effectiveness=1.15,
            effective_range_cells=2,
            water_tank_capacity_litres=1893.0,
            remaining_water_litres=1893.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            travel_speed_m_s=5.56,
            allow_water_traversal=False,
            max_traversable_slope_deg=18.0,
            max_fireline_intensity_kw_per_m=1730.0,
            crew_size=4,
            supported_task_categories=("HEAD_FIRE", "FLANK_CONTAINMENT", "CHOKEPOINT_PROTECTION"),
            capability_provenance="SYNTHETIC_UNCALIBRATED_TYPE_3_ENGINE",
        )
        return OperationalResourcePackage(
            resource_id=resource_id,
            category=ResourceCategory.FIRE_ENGINE,
            row=row,
            col=col,
            crew=crew,
            apparatus=app,
            capabilities=caps,
            cooldown_minutes=10.0,
            provenance=provenance,
            operating_profile_provenance="SYNTHETIC_UNCALIBRATED_PHASE10_PRESET",
        )

    if kind == "TYPE_6_ENGINE":
        crew = CrewSpec(
            crew_id=f"crew_{resource_id}",
            personnel=(PersonnelSpec(personnel_id=f"pers_{resource_id}", headcount=2),),
            nominal_headcount=2,
            qualification_categories=("BRUSH_ENGINE_CREW",),
            supported_task_categories=("FLANK_CONTAINMENT", "HEAD_FIRE", "SPOT_FIRE_RESPONSE"),
        )
        app = ApparatusSpec(
            apparatus_id=f"app_{resource_id}",
            apparatus_type="TYPE_6_BRUSH_ENGINE",
            transport_capacity_personnel=3,
            suppression_equipment=("PUMP_50GPM", "HOSE_LINE_91M"),
            water_tank_capacity_litres=568.0,
            remaining_water_litres=568.0,
            refill_compatible=True,
        )
        caps = CapabilityContract(
            suppression_capacity_units=11.4,
            suppression_rate_units_per_min=1.14,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            water_tank_capacity_litres=568.0,
            remaining_water_litres=568.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            travel_speed_m_s=8.33,
            allow_water_traversal=False,
            max_traversable_slope_deg=22.0,
            max_fireline_intensity_kw_per_m=1730.0,
            crew_size=2,
            supported_task_categories=("FLANK_CONTAINMENT", "HEAD_FIRE", "SPOT_FIRE_RESPONSE"),
            capability_provenance="SYNTHETIC_UNCALIBRATED_TYPE_6_BRUSH_ENGINE",
        )
        return OperationalResourcePackage(
            resource_id=resource_id,
            category=ResourceCategory.FIRE_ENGINE,
            row=row,
            col=col,
            crew=crew,
            apparatus=app,
            capabilities=caps,
            cooldown_minutes=5.0,
            provenance=provenance,
            operating_profile_provenance="SYNTHETIC_UNCALIBRATED_PHASE10_PRESET",
        )

    if kind == "WATER_TENDER":
        crew = CrewSpec(
            crew_id=f"crew_{resource_id}",
            personnel=(PersonnelSpec(personnel_id=f"pers_{resource_id}", headcount=2),),
            nominal_headcount=2,
            qualification_categories=("TACTICAL_WATER_TENDER_OPERATOR",),
            supported_task_categories=("WATER_SHUTTLE", "FLANK_CONTAINMENT"),
        )
        app = ApparatusSpec(
            apparatus_id=f"app_{resource_id}",
            apparatus_type="TACTICAL_TENDER_T1",
            transport_capacity_personnel=2,
            suppression_equipment=("PUMP_250GPM", "TANK_7571L", "GRAVITY_DUMP"),
            water_tank_capacity_litres=7571.0,
            remaining_water_litres=7571.0,
            refill_compatible=True,
        )
        caps = CapabilityContract(
            suppression_capacity_units=151.4,
            suppression_rate_units_per_min=2.28,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            water_tank_capacity_litres=7571.0,
            remaining_water_litres=7571.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            travel_speed_m_s=5.56,
            allow_water_traversal=False,
            max_traversable_slope_deg=18.0,
            max_fireline_intensity_kw_per_m=1730.0,
            crew_size=2,
            supported_task_categories=("WATER_SHUTTLE", "FLANK_CONTAINMENT"),
            capability_provenance="SYNTHETIC_UNCALIBRATED_TACTICAL_TENDER_T1",
        )
        return OperationalResourcePackage(
            resource_id=resource_id,
            category=ResourceCategory.WATER_TENDER,
            row=row,
            col=col,
            crew=crew,
            apparatus=app,
            capabilities=caps,
            cooldown_minutes=10.0,
            provenance=provenance,
            operating_profile_provenance="SYNTHETIC_UNCALIBRATED_PHASE10_PRESET",
        )

    raise ValueError(f"Unsupported synthetic preset kind: {preset_kind!r}")


def _find_valid_cell(
    preferred: tuple[int, int],
    grid: GridSpec,
    dataset: FirelineDataset | None,
    *,
    avoid_cells: set[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    r0 = max(0, min(grid.rows - 1, int(preferred[0])))
    c0 = max(0, min(grid.cols - 1, int(preferred[1])))
    avoid = avoid_cells or set()
    lc = (
        dataset.landcover_code.data
        if (dataset is not None and dataset.landcover_code is not None)
        else None
    )
    if (r0, c0) not in avoid and (lc is None or int(lc[r0, c0]) != WATER_LANDCOVER_CODE):
        return (r0, c0)
    # Deterministic spiral search for nearest non-water, unoccupied in-bounds cell
    best: tuple[int, int, int] | None = None
    for rr in range(grid.rows):
        for cc in range(grid.cols):
            if (rr, cc) in avoid:
                continue
            if lc is not None and int(lc[rr, cc]) == WATER_LANDCOVER_CODE:
                continue
            d2 = (rr - r0) ** 2 + (cc - c0) ** 2
            cand = (d2, rr, cc)
            if best is None or cand < best:
                best = cand
    if best is None:
        raise ValueError("Grid contains no non-water unoccupied cells for synthetic staging placement.")
    return (best[1], best[2])


def build_synthetic_reserve_catalogue(
    *,
    dataset: FirelineDataset | None = None,
    grid: GridSpec | None = None,
    depot_positions: Sequence[tuple[int, int]] | None = None,
    water_source_cells: Sequence[tuple[int, int]] | None = None,
    water_access_positions: Sequence[tuple[int, int]] | None = None,
    initial_ground_crews: int = 2,
    initial_type3_engines: int = 1,
    reserve_ground_crews: int = 3,
    reserve_type3_engines: int = 2,
    reserve_type6_engines: int = 2,
    reserve_water_tenders: int = 2,
    depot_mobilisation_delay_minutes: float = 15.0,
    road_layer_name: str | None = None,
) -> SyntheticReserveCatalogueBundle:
    """Build an explicit opt-in SYNTHETIC / UNCALIBRATED Phase 10 reserve & water network.

    Strictly separate from Phases 1-9 curated scenarios; never alters existing
    scenarios unless explicitly invoked.
    """
    eff_grid = dataset.grid if dataset is not None else (grid or GridSpec(rows=64, cols=64))
    prov = LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC,
        source_name=PHASE10_SYNTHETIC_PROVENANCE_TAG,
        units="uncalibrated_phase10_preset",
    )
    max_r, max_c = eff_grid.rows - 1, eff_grid.cols - 1

    raw_depots = (
        list(depot_positions)
        if depot_positions is not None
        else [
            (max(1, eff_grid.rows // 8), max(1, eff_grid.cols - max(2, eff_grid.cols // 8))),
            (min(max_r - 1, max_r - eff_grid.rows // 8), min(max_c - 1, max_c - eff_grid.cols // 8)),
        ]
    )
    valid_depot_cells = [_find_valid_cell(p, eff_grid, dataset) for p in raw_depots]

    # Initial active incident units (supports >4 units, zero artificial cap)
    init_units: list[OperationalResourcePackage] = []
    used_init_cells: set[tuple[int, int]] = set()
    base_init_row = max(1, eff_grid.rows // 6)
    base_init_col = max(1, eff_grid.cols - max(2, eff_grid.cols // 5))
    for i in range(int(initial_ground_crews)):
        pos = _find_valid_cell(
            (base_init_row + i, base_init_col),
            eff_grid,
            dataset,
            avoid_cells=used_init_cells,
        )
        used_init_cells.add(pos)
        init_units.append(
            _make_synthetic_preset_package(
                f"SYN_INIT_GC_{i + 1:02d}", "GROUND_CREW", pos[0], pos[1], provenance=prov
            )
        )
    for i in range(int(initial_type3_engines)):
        pos = _find_valid_cell(
            (base_init_row + len(init_units), base_init_col),
            eff_grid,
            dataset,
            avoid_cells=used_init_cells,
        )
        used_init_cells.add(pos)
        init_units.append(
            _make_synthetic_preset_package(
                f"SYN_INIT_E3_{i + 1:02d}", "TYPE_3_ENGINE", pos[0], pos[1], provenance=prov
            )
        )

    # Distribute reserve units across configured synthetic depots
    reserve_specs: list[tuple[str, str]] = []
    for i in range(int(reserve_ground_crews)):
        reserve_specs.append((f"SYN_RES_GC_{i + 1:02d}", "GROUND_CREW"))
    for i in range(int(reserve_type3_engines)):
        reserve_specs.append((f"SYN_RES_E3_{i + 1:02d}", "TYPE_3_ENGINE"))
    for i in range(int(reserve_type6_engines)):
        reserve_specs.append((f"SYN_RES_E6_{i + 1:02d}", "TYPE_6_ENGINE"))
    for i in range(int(reserve_water_tenders)):
        reserve_specs.append((f"SYN_RES_WT_{i + 1:02d}", "WATER_TENDER"))

    depot_buckets: list[list[OperationalResourcePackage]] = [[] for _ in valid_depot_cells]
    all_reserves: list[OperationalResourcePackage] = []
    for idx, (rid, pkind) in enumerate(reserve_specs):
        d_idx = idx % len(valid_depot_cells)
        dr, dc = valid_depot_cells[d_idx]
        pkg = _make_synthetic_preset_package(rid, pkind, dr, dc, provenance=prov)
        depot_buckets[d_idx].append(pkg)
        all_reserves.append(pkg)

    depots: list[ResourceDepot] = []
    for d_idx, (dr, dc) in enumerate(valid_depot_cells):
        pkgs = tuple(depot_buckets[d_idx])
        depots.append(
            ResourceDepot(
                depot_id=f"SYN_DEPOT_{d_idx + 1:02d}",
                name=f"Synthetic Staging Depot {d_idx + 1} (UNCALIBRATED)",
                row=dr,
                col=dc,
                inventory=ResourceCatalogue(
                    catalogue_id=f"syn_depot_{d_idx + 1:02d}_inv",
                    packages=pkgs,
                    provenance_note=PHASE10_SYNTHETIC_PROVENANCE_TAG,
                ),
                operational_status=StagingStatus.OPERATIONAL,
                mobilisation_delay_minutes=float(depot_mobilisation_delay_minutes),
                category_mobilisation_delays_min={
                    ResourceCategory.GROUND_CREW.value: float(depot_mobilisation_delay_minutes),
                    ResourceCategory.FIRE_ENGINE.value: max(5.0, float(depot_mobilisation_delay_minutes) * 0.5),
                    ResourceCategory.WATER_TENDER.value: float(depot_mobilisation_delay_minutes),
                },
                provenance_note=PHASE10_SYNTHETIC_PROVENANCE_TAG,
            )
        )

    # Synthetic water source + access points
    if water_source_cells is not None:
        ws_cells = tuple((int(r), int(c)) for r, c in water_source_cells)
    elif dataset is not None and dataset.landcover_code is not None:
        w_rows, w_cols = np.nonzero(dataset.landcover_code.data == WATER_LANDCOVER_CODE)
        ws_cells = tuple((int(w_rows[i]), int(w_cols[i])) for i in range(min(8, int(w_rows.size))))
    else:
        ws_cells = ()

    w_src = WaterSource(
        source_id="SYN_WATER_RES_01",
        name="Synthetic Drafting Reservoir (UNCALIBRATED)",
        water_cells=ws_cells,
        available_water_litres=120000.0,
        is_assumed_inexhaustible=False,
        operational_status=StagingStatus.OPERATIONAL,
        source_type="SYNTHETIC_RESERVOIR",
        provenance_note=PHASE10_SYNTHETIC_PROVENANCE_TAG,
    )

    raw_aps = (
        list(water_access_positions)
        if water_access_positions is not None
        else [valid_depot_cells[0]]
    )
    access_points = tuple(
        WaterAccessPoint(
            access_id=f"SYN_AP_{idx + 1:02d}",
            source_id=w_src.source_id,
            row=_find_valid_cell(ap_pos, eff_grid, dataset)[0],
            col=_find_valid_cell(ap_pos, eff_grid, dataset)[1],
            extraction_rate_litres_per_min=1000.0,
            permitted_apparatus_types=(
                "TYPE_3_ENGINE",
                "TYPE_6_BRUSH_ENGINE",
                "TACTICAL_TENDER_T1",
            ),
            requires_pump=True,
            require_road_access=road_layer_name is not None,
            restriction_note=PHASE10_SYNTHETIC_PROVENANCE_TAG,
        )
        for idx, ap_pos in enumerate(raw_aps)
    )

    logistics = LogisticsNetworkConfig(
        depots=tuple(depots),
        water_sources=(w_src,),
        water_access_points=access_points,
        road_layer_name=road_layer_name,
    )
    full_cat = ResourceCatalogue.from_mixed(
        tuple(init_units) + tuple(all_reserves),
        catalogue_id="phase10_synthetic_reserve_catalogue",
        provenance_note=PHASE10_SYNTHETIC_PROVENANCE_TAG,
    )
    return SyntheticReserveCatalogueBundle(
        logistics=logistics,
        depots=tuple(depots),
        water_sources=(w_src,),
        water_access_points=access_points,
        reserve_packages=tuple(all_reserves),
        initial_units=tuple(init_units),
        catalogue=full_cat,
    )


__all__ = [
    "DetectionConfig",
    "DynamicFleetManager",
    "FleetInventoryLedger",
    "IgnitionDetectionRecord",
    "PHASE10_CALIBRATION_STATUS",
    "PHASE10_SYNTHETIC_PROVENANCE_TAG",
    "ReserveMobilisationOutcome",
    "ReserveRequestStatus",
    "ReserveShortfallReport",
    "SyntheticReserveCatalogueBundle",
    "UnitDeploymentTimeline",
    "build_synthetic_reserve_catalogue",
]

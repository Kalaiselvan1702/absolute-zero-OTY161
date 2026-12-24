"""Immutable simulation checkpoint boundaries and counterfactual rollout contracts."""
from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.scenarios import ScenarioSpec
from fireline.simulation.events import CompletionReason, SimulationEvent, SimulationSnapshot
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.spread_base import SpreadModel
from fireline.simulation.state import SimulationConfig, SimulationState


class CheckpointBoundary(str, Enum):
    """Unambiguous temporal boundary represented by a SimulationCheckpoint.

    - ``POST_STEP``: Exact state boundary ``t_k = k * dt`` after interval
      ``[t_{k-1}, t_k)`` finished completely (or at ``t = 0`` after step-0
      ignitions activated and ``snapshots[0]`` recorded). Next interval to run
      is ``next_step_index = k`` starting from ignition activation (for ``k>=1``).
    - ``STAGE1_PRE_DISPATCH``: Exact mid-interval Stage-1 boundary at ``t_k``
      AFTER step-``k`` scheduled ignitions have activated and controller
      pre-dispatch bookkeeping (dead-target cleanup & cooldown-start snapshot)
      has completed, BEFORE new dispatch decisions are applied. Next operation
      must execute Stage-1 dispatch through Stage-7 for interval ``k`` without
      repeating ignition activation or pre-dispatch cleanup.
    """

    POST_STEP = "POST_STEP"
    STAGE1_PRE_DISPATCH = "STAGE1_PRE_DISPATCH"


class CausalMode(str, Enum):
    """Explicit watermark declaring whether unrevealed future ignitions are excluded."""

    CAUSAL_ONLY = "CAUSAL_ONLY"
    ORACLE_HINDSIGHT_BOUND = "ORACLE_HINDSIGHT_BOUND"


ASSET_EXPOSURE_UNAVAILABLE: str = "ASSET_EXPOSURE_DATA_UNAVAILABLE"
ASSET_EXPOSURE_EVALUATED: str = "ASSET_EXPOSURE_EVALUATED"


_PRIMITIVE_TYPES = (bool, int, float, str, bytes)


def _is_deeply_immutable_value(val: Any) -> bool:
    t = type(val)
    if val is None or t in _PRIMITIVE_TYPES:
        return True
    if t is tuple or t is frozenset:
        return all(_is_deeply_immutable_value(x) for x in val)
    if t is MappingProxyType:
        return all(_is_deeply_immutable_value(v) for v in val.values())
    if isinstance(val, np.ndarray):
        return not val.flags.writeable
    return False


def _is_flat_immutable_mapping(val: Any) -> bool:
    if type(val) is not MappingProxyType:
        return False
    for v in val.values():
        if not _is_deeply_immutable_value(v):
            return False
    return True


@dataclass(frozen=True)
class _VerifiedCheckpointSequences:
    simulation_events: tuple[SimulationEvent, ...]
    agent_events: tuple[Any, ...]
    snapshots: tuple[SimulationSnapshot, ...]


_VERIFIED_CHECKPOINT_SEQUENCES: ContextVar[_VerifiedCheckpointSequences | None] = ContextVar(
    "_VERIFIED_CHECKPOINT_SEQUENCES", default=None
)


def freeze_nested(value: Any) -> Any:
    """Recursively freeze dicts, lists, sets, and ndarrays into read-only structures."""
    if value is None or type(value) in _PRIMITIVE_TYPES:
        return value
    if isinstance(value, np.ndarray):
        if not value.flags.writeable:
            return value
        arr = np.array(value, copy=True)
        arr.setflags(write=False)
        return arr
    if _is_flat_immutable_mapping(value):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze_nested(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_nested(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_nested(v) for v in value)
    return copy.deepcopy(value)


def thaw_nested(value: Any) -> Any:
    """Convert frozen nested structures back into fresh mutable copies."""
    if value is None or type(value) in _PRIMITIVE_TYPES:
        return value
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, Mapping):
        return {k: thaw_nested(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thaw_nested(v) for v in value]
    if isinstance(value, frozenset):
        return set(thaw_nested(v) for v in value)
    return copy.deepcopy(value)


def freeze_event(event: Any) -> Any:
    """Return a copy of SimulationEvent/AgentEvent with deeply frozen metadata."""
    meta = event.metadata
    if _is_flat_immutable_mapping(meta):
        return event
    cloned = replace(event)
    object.__setattr__(cloned, "metadata", freeze_nested(meta))
    return cloned


def thaw_event(event: Any) -> Any:
    """Return a copy of SimulationEvent/AgentEvent with fresh mutable metadata dicts."""
    return replace(event, metadata=thaw_nested(event.metadata))


def freeze_snapshot(snap: SimulationSnapshot) -> SimulationSnapshot:
    """Return a copy of SimulationSnapshot with read-only nested unit_snapshots."""
    if (
        isinstance(snap.cell_state, np.ndarray)
        and snap.cell_state.dtype == np.uint8
        and not snap.cell_state.flags.writeable
        and all(_is_flat_immutable_mapping(u) for u in snap.unit_snapshots)
    ):
        return snap
    cloned = replace(snap)
    object.__setattr__(
        cloned,
        "unit_snapshots",
        tuple(freeze_nested(u) for u in snap.unit_snapshots),
    )
    return cloned


def thaw_snapshot(snap: SimulationSnapshot) -> SimulationSnapshot:
    """Return a copy of SimulationSnapshot with mutable unit_snapshots dicts."""
    return replace(
        snap,
        unit_snapshots=tuple(thaw_nested(u) for u in snap.unit_snapshots),
    )


def _derive_checkpoint_digest(
    *,
    simulation_id: str,
    boundary: CheckpointBoundary,
    next_step_index: int,
    steps_executed: int,
    causal_mode: CausalMode,
    step_indexed_crn: bool,
    current_state: SimulationState,
    ever_ignited_mask: np.ndarray,
    completed: bool,
    active_ignition_ids: tuple[str, ...],
    logistics_digest: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(f"{simulation_id}|{boundary.value}|{next_step_index}|{steps_executed}|".encode("utf-8"))
    h.update(f"{causal_mode.value}|{int(step_indexed_crn)}|{int(completed)}|".encode("utf-8"))
    h.update(f"{','.join(active_ignition_ids)}|".encode("utf-8"))
    h.update(current_state.cell_state.tobytes())
    h.update(current_state.fuel_remaining.tobytes())
    h.update(current_state.fuel_consumed.tobytes())
    h.update(ever_ignited_mask.tobytes())
    if current_state.suppression_effort is not None:
        h.update(current_state.suppression_effort.tobytes())
    if logistics_digest:
        h.update(f"|LOG:{logistics_digest}".encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class SimulationCheckpoint:
    """Frozen, self-contained runtime checkpoint supporting safe continuation & branching.

    Every NumPy buffer and nested mapping inside a stored checkpoint is
    defensively copied and marked read-only so divergent counterfactual branches
    cannot contaminate parent runtime state or one another.
    """

    boundary: CheckpointBoundary
    simulation_id: str
    dataset_name: str
    scenario_id: str | None
    scenario_spec: ScenarioSpec | None
    scenario_overrides: Mapping[str, Any]
    config: SimulationConfig
    original_horizon_steps: int
    steps_executed: int
    next_step_index: int
    initial_state: SimulationState
    current_state: SimulationState
    fuel_provenance: LayerProvenance
    ever_ignited_mask: np.ndarray
    ignition_event_count: int
    spread_model_snapshot: SpreadModel
    controller_snapshot: Any | None
    prepared_pre_dispatch: Any | None
    external_suppression_cutoff_minutes: np.ndarray | None
    rng_bit_generator_type: str
    rng_state: Mapping[str, Any]
    seed: int
    step_indexed_crn: bool
    active_ignition_ids: tuple[str, ...]
    resolved_ignition_records: tuple[IgnitionEvent, ...]
    pending_ignitions_by_step: tuple[tuple[int, tuple[IgnitionEvent, ...]], ...]
    causal_mode: CausalMode
    simulation_events: tuple[SimulationEvent, ...]
    agent_events: tuple[Any, ...]
    snapshots: tuple[SimulationSnapshot, ...]
    completed: bool
    completion_reason: CompletionReason
    history_retained: bool
    total_capacity_consumed_units: float
    targets_suppressed_count: int
    initial_fuel_mass_kg: float
    current_consumed_mass_kg: float
    current_remaining_mass_kg: float
    checkpoint_digest: str = ""
    weather_missing_report: Any | None = None
    weather_resolution_summary: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.boundary, CheckpointBoundary):
            raise TypeError(
                f"SimulationCheckpoint.boundary must be CheckpointBoundary, got {type(self.boundary).__name__}"
            )
        if not isinstance(self.causal_mode, CausalMode):
            raise TypeError(
                f"SimulationCheckpoint.causal_mode must be CausalMode, got {type(self.causal_mode).__name__}"
            )
        if self.next_step_index < 0 or self.steps_executed < 0:
            raise ValueError("next_step_index and steps_executed must be >= 0.")
        if self.next_step_index > self.original_horizon_steps:
            raise ValueError(
                f"next_step_index ({self.next_step_index}) exceeds "
                f"original_horizon_steps ({self.original_horizon_steps})."
            )
        if self.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH:
            if self.completed:
                raise ValueError(
                    "STAGE1_PRE_DISPATCH checkpoint cannot represent a completed simulation."
                )
            if self.controller_snapshot is None:
                raise ValueError(
                    "STAGE1_PRE_DISPATCH checkpoint requires controller_snapshot (agents enabled)."
                )
            if self.prepared_pre_dispatch is None:
                raise ValueError(
                    "STAGE1_PRE_DISPATCH checkpoint requires prepared_pre_dispatch bookkeeping."
                )
            if self.prepared_pre_dispatch.step != self.next_step_index:
                raise ValueError(
                    f"prepared_pre_dispatch.step ({self.prepared_pre_dispatch.step}) != "
                    f"next_step_index ({self.next_step_index})."
                )
        else:
            if self.prepared_pre_dispatch is not None:
                raise ValueError(
                    "POST_STEP checkpoint must not carry prepared_pre_dispatch bookkeeping."
                )
            if self.current_state.step != self.next_step_index:
                raise ValueError(
                    f"POST_STEP current_state.step ({self.current_state.step}) != "
                    f"next_step_index ({self.next_step_index})."
                )

        if self.current_state.shape != self.initial_state.shape:
            raise ValueError(
                f"current_state shape {self.current_state.shape} != initial_state shape {self.initial_state.shape}."
            )

        ev_mask = np.array(self.ever_ignited_mask, dtype=bool, copy=True)
        if ev_mask.shape != self.current_state.shape:
            raise ValueError(
                f"ever_ignited_mask shape {ev_mask.shape} != grid shape {self.current_state.shape}."
            )
        ev_mask.setflags(write=False)
        object.__setattr__(self, "ever_ignited_mask", ev_mask)

        if self.external_suppression_cutoff_minutes is not None:
            ext = np.array(self.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
            if ext.shape != self.current_state.shape:
                raise ValueError(
                    f"external_suppression_cutoff_minutes shape {ext.shape} != {self.current_state.shape}."
                )
            ext.setflags(write=False)
            object.__setattr__(self, "external_suppression_cutoff_minutes", ext)

        if self.scenario_spec is not None:
            frozen_sc_events = []
            for ev in self.scenario_spec.events:
                ev_copy = replace(ev)
                object.__setattr__(ev_copy, "payload", freeze_nested(ev.payload))
                frozen_sc_events.append(ev_copy)
            sc_copy = replace(
                self.scenario_spec,
                events=tuple(frozen_sc_events),
                overrides=dict(self.scenario_spec.overrides),
            )
            object.__setattr__(sc_copy, "overrides", freeze_nested(self.scenario_spec.overrides))
            object.__setattr__(self, "scenario_spec", sc_copy)

        object.__setattr__(self, "scenario_overrides", freeze_nested(dict(self.scenario_overrides)))
        if self.weather_resolution_summary is not None:
            object.__setattr__(
                self,
                "weather_resolution_summary",
                freeze_nested(dict(self.weather_resolution_summary)),
            )
        object.__setattr__(self, "rng_state", freeze_nested(dict(self.rng_state)))
        object.__setattr__(self, "active_ignition_ids", tuple(self.active_ignition_ids))
        object.__setattr__(self, "resolved_ignition_records", tuple(self.resolved_ignition_records))
        object.__setattr__(
            self,
            "pending_ignitions_by_step",
            tuple(
                (int(step_k), tuple(ev_list))
                for step_k, ev_list in sorted(self.pending_ignitions_by_step, key=lambda x: x[0])
            ),
        )
        verified = _VERIFIED_CHECKPOINT_SEQUENCES.get()
        if verified is None or self.simulation_events is not verified.simulation_events:
            object.__setattr__(
                self,
                "simulation_events",
                tuple(freeze_event(ev) for ev in self.simulation_events),
            )
        if verified is None or self.agent_events is not verified.agent_events:
            object.__setattr__(
                self,
                "agent_events",
                tuple(freeze_event(ev) for ev in self.agent_events),
            )
        if verified is None or self.snapshots is not verified.snapshots:
            object.__setattr__(
                self,
                "snapshots",
                tuple(freeze_snapshot(s) for s in self.snapshots),
            )
        if self.prepared_pre_dispatch is not None:
            frozen_prep_events = tuple(
                freeze_event(ev) for ev in self.prepared_pre_dispatch.pre_dispatch_events
            )
            object.__setattr__(
                self,
                "prepared_pre_dispatch",
                replace(self.prepared_pre_dispatch, pre_dispatch_events=frozen_prep_events),
            )

        if not self.checkpoint_digest:
            log_mgr = (
                getattr(self.controller_snapshot, "logistics_manager", None)
                if self.controller_snapshot is not None
                else None
            )
            log_dig = log_mgr.digest() if log_mgr is not None else ""
            digest = _derive_checkpoint_digest(
                simulation_id=self.simulation_id,
                boundary=self.boundary,
                next_step_index=self.next_step_index,
                steps_executed=self.steps_executed,
                causal_mode=self.causal_mode,
                step_indexed_crn=self.step_indexed_crn,
                current_state=self.current_state,
                ever_ignited_mask=ev_mask,
                completed=self.completed,
                active_ignition_ids=self.active_ignition_ids,
                logistics_digest=log_dig,
            )
            object.__setattr__(self, "checkpoint_digest", digest)

    def pending_ignitions_dict(self) -> dict[int, list[IgnitionEvent]]:
        return {int(step_k): list(evs) for step_k, evs in self.pending_ignitions_by_step}

    def restore_rng(self) -> np.random.Generator:
        """Instantiate an isolated numpy Generator from the frozen checkpoint RNG state."""
        bg_cls = getattr(np.random, self.rng_bit_generator_type, None)
        if bg_cls is None:
            raise ValueError(
                f"Unsupported numpy BitGenerator type in checkpoint: {self.rng_bit_generator_type!r}."
            )
        bg = bg_cls()
        bg.state = thaw_nested(self.rng_state)
        return np.random.Generator(bg)

    @property
    def unique_ignited_cells_count(self) -> int:
        return int(self.ever_ignited_mask.sum())


@dataclass(frozen=True)
class RolloutOutcome:
    """Immutable factual outcome of a continuation or isolated counterfactual rollout.

    Intentionally contains physical/state outcomes only — no benefit scoring,
    no optimization weights, and no damage/loss claims.
    """

    simulation_id: str
    scenario_id: str | None
    spread_model_name: str
    boundary_kind: CheckpointBoundary
    causal_mode: CausalMode
    seed: int
    step_indexed_crn: bool
    crn_mode_label: str
    agents_enabled: bool
    start_step: int
    end_step: int
    start_elapsed_minutes: int
    end_elapsed_minutes: int
    steps_executed: int
    completion_reason: CompletionReason
    initial_state: SimulationState
    final_state: SimulationState
    burning_cells: int
    burned_cells: int
    suppressed_cells: int
    unburned_cells: int
    non_burnable_cells: int
    final_burned_area_ha: float
    final_burning_area_ha: float
    suppressed_area_ha: float
    ever_ignited_mask: np.ndarray
    unique_ignited_cells_count: int
    cumulative_ever_ignited_area_ha: float
    rollout_new_ignited_cells_count: int
    rollout_new_ignited_area_ha: float
    ignition_event_count: int
    global_initial_fuel_mass_kg: float
    cumulative_fuel_consumed_mass_kg: float
    cumulative_fuel_consumed_mass_tonnes: float
    rollout_fuel_consumed_mass_kg: float
    rollout_fuel_consumed_mass_tonnes: float
    fuel_remaining_mass_kg: float
    fuel_mass_conservation_error_kg: float
    fuel_mass_within_tolerance: bool
    suppression_capacity_consumed_units: float
    rollout_capacity_consumed_units: float
    targets_suppressed_count: int
    asset_exposure_status: str = ASSET_EXPOSURE_UNAVAILABLE
    exposed_asset_ids: tuple[str, ...] = ()
    exposed_assets_count: int = 0
    exposed_asset_criticality_sum: float = 0.0
    arrival_time_minutes: np.ndarray | None = None
    final_agent_states: Mapping[str, Any] = field(default_factory=dict)
    snapshots: tuple[SimulationSnapshot, ...] | None = None
    simulation_events: tuple[SimulationEvent, ...] | None = None
    agent_events: tuple[Any, ...] | None = None
    provenance_summary: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ev = np.array(self.ever_ignited_mask, dtype=bool, copy=True)
        ev.setflags(write=False)
        object.__setattr__(self, "ever_ignited_mask", ev)
        if self.arrival_time_minutes is not None:
            arr = np.array(self.arrival_time_minutes, dtype=np.float64, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, "arrival_time_minutes", arr)
        object.__setattr__(self, "exposed_asset_ids", tuple(self.exposed_asset_ids))
        object.__setattr__(self, "final_agent_states", MappingProxyType(dict(self.final_agent_states)))
        object.__setattr__(self, "provenance_summary", MappingProxyType(dict(self.provenance_summary)))
        if self.snapshots is not None:
            object.__setattr__(self, "snapshots", tuple(self.snapshots))
        if self.simulation_events is not None:
            object.__setattr__(self, "simulation_events", tuple(self.simulation_events))
        if self.agent_events is not None:
            object.__setattr__(self, "agent_events", tuple(self.agent_events))

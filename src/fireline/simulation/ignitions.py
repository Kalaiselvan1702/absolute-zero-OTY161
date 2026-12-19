"""Structured ignition-event contract, validation, and deterministic resolution."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.scenarios import IgnitionPolicy, IgnitionSpec, ScenarioSpec
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.simulation.state import CellState, SimulationConfig, SimulationState


class IgnitionStatus(str, Enum):
    """Processing lifecycle status of an IgnitionEvent."""

    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class IgnitionEvent:
    """Structured ignition event with identity, provenance, and resolution status."""

    event_id: str
    row: int
    col: int
    step: int
    intensity: float = 1.0
    source: str = "scenario"
    provenance: str = "SYNTHETIC_SCENARIO"
    status: IgnitionStatus = IgnitionStatus.PENDING
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id or not self.event_id.strip():
            raise ValueError("IgnitionEvent.event_id must be a non-empty string")
        if not math.isfinite(self.intensity) or self.intensity <= 0.0:
            raise ValueError(
                f"IgnitionEvent({self.event_id!r}).intensity must be finite and > 0, "
                f"got {self.intensity}"
            )


def build_ignition_events_from_scenario(
    scenario: ScenarioSpec,
    *,
    config: SimulationConfig,
) -> tuple[IgnitionEvent, ...]:
    """Convert a ScenarioSpec's ignitions into traceable IgnitionEvent records."""
    if scenario.is_demonstration_variant and not config.allow_demonstration_scenarios:
        raise DatasetValidationError(
            f"Scenario {scenario.scenario_id!r} is a demonstration variant and requires "
            "SimulationConfig(allow_demonstration_scenarios=True).",
            findings=(
                ValidationFinding(
                    code="DEMO_SCENARIO_NOT_ENABLED",
                    severity=FindingSeverity.ERROR,
                    component="ignitions",
                    message=(
                        f"Refused to execute demonstration variant {scenario.scenario_id!r} "
                        "without explicit allow_demonstration_scenarios=True."
                    ),
                    details={"scenario_id": scenario.scenario_id},
                ),
            ),
        )

    source = "demo_variant" if scenario.is_demonstration_variant else "scenario"
    prov = (
        scenario.provenance_note
        if scenario.provenance_note
        else ("DEMONSTRATION_VARIANT" if scenario.is_demonstration_variant else "SCENARIO_DEFINITION")
    )
    events = tuple(
        IgnitionEvent(
            event_id=f"{scenario.scenario_id}:ign:{idx}",
            row=ig.row,
            col=ig.col,
            step=ig.step,
            intensity=ig.intensity,
            source=source,
            provenance=prov,
        )
        for idx, ig in enumerate(scenario.ignitions)
    )
    validate_unique_ignition_ids(events)
    return events


def validate_unique_ignition_ids(events: Sequence[IgnitionEvent]) -> None:
    """Reject duplicate ignition event IDs."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for ev in events:
        if ev.event_id in seen:
            duplicates.append(ev.event_id)
        seen.add(ev.event_id)
    if duplicates:
        raise DatasetValidationError(
            f"Duplicate ignition event_id(s) detected: {sorted(set(duplicates))}.",
            findings=(
                ValidationFinding(
                    code="DUPLICATE_IGNITION_EVENT_ID",
                    severity=FindingSeverity.ERROR,
                    component="ignitions",
                    message=f"Duplicate ignition event_id(s): {sorted(set(duplicates))}.",
                    details={"duplicates": sorted(set(duplicates))},
                ),
            ),
        )


def resolve_step_ignitions(
    events_for_step: Sequence[IgnitionEvent],
    current_state: SimulationState,
    dataset: FirelineDataset,
    *,
    policy: IgnitionPolicy,
    horizon_steps: int,
) -> tuple[np.ndarray, tuple[IgnitionEvent, ...]]:
    """Deterministically validate and resolve all ignition events scheduled for a step.

    Returns:
        (accepted_mask, resolved_events)
    """
    accepted_mask = np.zeros(current_state.shape, dtype=bool)
    ordered = sorted(events_for_step, key=lambda e: (e.event_id, e.row, e.col))
    resolved: list[IgnitionEvent] = []

    for ev in ordered:
        if not dataset.grid.in_bounds(ev.row, ev.col):
            resolved.append(
                replace(ev, status=IgnitionStatus.REJECTED, rejection_reason="IGNITION_OUT_OF_BOUNDS")
            )
            continue

        if not (0 <= ev.step < horizon_steps):
            resolved.append(
                replace(
                    ev,
                    status=IgnitionStatus.REJECTED,
                    rejection_reason="IGNITION_STEP_OUT_OF_RANGE",
                )
            )
            continue

        target_r, target_c = ev.row, ev.col
        note_reason: str | None = None

        if current_state.cell_state[target_r, target_c] == int(CellState.NON_BURNABLE):
            ok, snapped, finding = dataset.validate_ignition(
                IgnitionSpec(row=ev.row, col=ev.col, step=ev.step, intensity=ev.intensity),
                policy=policy,
            )
            if not ok or snapped is None:
                reason = finding.code if finding is not None else "IGNITION_ON_NON_BURNABLE"
                resolved.append(
                    replace(ev, status=IgnitionStatus.REJECTED, rejection_reason=reason)
                )
                continue
            target_r, target_c = snapped.row, snapped.col
            note_reason = f"SNAPPED_FROM_({ev.row},{ev.col})_TO_({target_r},{target_c})"

        cell_st = int(current_state.cell_state[target_r, target_c])
        if cell_st == int(CellState.NON_BURNABLE):
            resolved.append(
                replace(
                    ev,
                    row=target_r,
                    col=target_c,
                    status=IgnitionStatus.REJECTED,
                    rejection_reason="IGNITION_ON_NON_BURNABLE",
                )
            )
            continue

        if cell_st in (int(CellState.BURNING), int(CellState.BURNED)):
            resolved.append(
                replace(
                    ev,
                    row=target_r,
                    col=target_c,
                    status=IgnitionStatus.REJECTED,
                    rejection_reason="CELL_ALREADY_BURNING_OR_BURNED",
                )
            )
            continue

        if accepted_mask[target_r, target_c]:
            resolved.append(
                replace(
                    ev,
                    row=target_r,
                    col=target_c,
                    status=IgnitionStatus.REJECTED,
                    rejection_reason="DUPLICATE_TARGET_IN_STEP",
                )
            )
            continue

        if float(current_state.fuel_remaining[target_r, target_c]) <= 0.0:
            resolved.append(
                replace(
                    ev,
                    row=target_r,
                    col=target_c,
                    status=IgnitionStatus.REJECTED,
                    rejection_reason="NO_AVAILABLE_FUEL",
                )
            )
            continue

        accepted_mask[target_r, target_c] = True
        resolved.append(
            replace(
                ev,
                row=target_r,
                col=target_c,
                status=IgnitionStatus.ACCEPTED,
                rejection_reason=note_reason,
            )
        )

    return accepted_mask, tuple(resolved)

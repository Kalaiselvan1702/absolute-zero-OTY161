"""Deterministic double-buffered 10-minute wildfire simulation engine.

Unambiguous interval-start timing convention:
    - Simulation spans `horizon_steps` intervals of length `dt = step_minutes`:
      interval `k` covers `[k*dt, (k+1)*dt)` minutes, connecting state boundary
      `step = k` (`t = k*dt`) to state boundary `step = k + 1` (`t = (k+1)*dt`).
    - Step-0 scheduled ignitions activate at `t = 0` BEFORE the initial snapshot
      (`snapshots[0]`), so `initial_state.burning_count` includes them.
    - A scheduled ignition at step `k` activates at the start of interval
      `[k*dt, (k+1)*dt)` and CAN propagate and consume fuel during that interval
      (zero unintended one-step delay).
    - Discrete step-boundary spread models (e.g., StochasticNeighborBaselineSpread,
      or PhysicsInformedSpreadModel with allow_substep_chaining=False) leave
      ``SpreadProposal.ignition_times_minutes=None``: newly reached cells activate
      at `step = k + 1` (`t = (k+1)*dt`) with zero same-interval cascade or burn.
    - Continuous sub-step arrival models (PhysicsInformedSpreadModel with
      allow_substep_chaining=True) supply exact ``ignition_times_minutes`` so the
      engine integrates per-cell fuel combustion over
      ``[t_ign, min(t_end, t_sup, t_burnout)]`` consistently with propagation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import LayerProvenance
from fireline.contracts.scenarios import ScenarioSpec
from fireline.contracts.weather_continuity import (
    WeatherContinuationPolicy,
    WeatherMissingReport,
    WeatherResolutionResult,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    project_causal_weather_timeline,
    resolve_weather_for_step,
    validate_weather_variables,
    weather_timeline_from_dataset,
)
from fireline.simulation.checkpoint import (
    ASSET_EXPOSURE_EVALUATED,
    ASSET_EXPOSURE_UNAVAILABLE,
    CausalMode,
    CheckpointBoundary,
    RolloutOutcome,
    SimulationCheckpoint,
    _VERIFIED_CHECKPOINT_SEQUENCES,
    _VerifiedCheckpointSequences,
    freeze_event,
    freeze_snapshot,
    thaw_event,
    thaw_snapshot,
)
from fireline.simulation.events import (
    CompletionReason,
    SimulationEvent,
    SimulationEventType,
    SimulationSnapshot,
)
from fireline.simulation.fuel import (
    compute_fuel_mass_kg,
    compute_fuel_mass_tonnes,
    compute_mean_burnable_density_kg_m2,
    evaluate_fuel_mass_conservation,
    integrate_interval_fuel_consumption,
)
from fireline.simulation.ignitions import (
    IgnitionEvent,
    IgnitionStatus,
    build_ignition_events_from_scenario,
    resolve_step_ignitions,
    validate_unique_ignition_ids,
)
from fireline.simulation.metrics import SimulationMetrics, compute_simulation_metrics
from fireline.simulation.spread_base import CloneableSpreadModel, SpreadEnvironment, SpreadModel
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.state import (
    CellState,
    SimulationConfig,
    SimulationState,
    initialize_simulation_state,
    validate_state_transition,
)


def _derive_simulation_id(
    dataset_name: str,
    scenario_id: str | None,
    config: SimulationConfig,
    spread_model_name: str,
    *,
    agents_active: bool = False,
    step_indexed_crn: bool = False,
) -> str:
    if config.simulation_id:
        return config.simulation_id
    agent_tag = "|agents_v1" if agents_active else ""
    crn_tag = "|crn_v1" if step_indexed_crn else ""
    payload = (
        f"{dataset_name}|{scenario_id}|{config.seed}|{config.horizon_steps}|"
        f"{config.step_minutes}|{config.fuel_policy.value}|{config.ignition_policy.value}|"
        f"{spread_model_name}|interval_start_v2{agent_tag}{crn_tag}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"sim_{digest}"


def _make_snapshot(
    simulation_id: str,
    state: SimulationState,
    grid: GridSpec,
    *,
    unit_snapshots: tuple[dict[str, Any], ...] = (),
) -> SimulationSnapshot:
    burned = state.burned_count
    suppressed = state.suppressed_count
    consumed_kg = compute_fuel_mass_kg(state.fuel_consumed, grid)
    remaining_kg = compute_fuel_mass_kg(state.fuel_remaining, grid)
    mean_rem_density = compute_mean_burnable_density_kg_m2(
        state.fuel_remaining, state.cell_state, grid
    )
    return SimulationSnapshot(
        simulation_id=simulation_id,
        step=state.step,
        elapsed_minutes=state.elapsed_minutes,
        cell_state=state.cell_state,
        burning_count=state.burning_count,
        burned_count=burned,
        unburned_count=state.unburned_count,
        non_burnable_count=state.non_burnable_count,
        fuel_consumed_mass_kg=consumed_kg,
        fuel_consumed_mass_tonnes=compute_fuel_mass_tonnes(consumed_kg),
        fuel_remaining_mass_kg=remaining_kg,
        fuel_remaining_mass_tonnes=compute_fuel_mass_tonnes(remaining_kg),
        mean_burnable_fuel_remaining_kg_m2=mean_rem_density,
        simulated_burned_area_ha=float(burned) * grid.cell_area_ha,
        active_ignition_count=len(state.active_ignition_ids),
        suppressed_count=suppressed,
        simulated_suppressed_area_ha=float(suppressed) * grid.cell_area_ha,
        unit_snapshots=unit_snapshots,
    )


def _activate_scheduled_ignitions(
    step_idx: int,
    elapsed_min: int,
    step_events: Sequence[IgnitionEvent],
    state: SimulationState,
    dataset: FirelineDataset,
    cfg: SimulationConfig,
    model_name: str,
    active_ids: list[str],
    resolved_ignition_records: list[IgnitionEvent],
    events_log: list[SimulationEvent],
) -> SimulationState:
    """Activate scheduled ignitions at the start boundary of interval step_idx."""
    if not step_events:
        return state

    accepted_mask, resolved = resolve_step_ignitions(
        step_events,
        state,
        dataset,
        policy=cfg.ignition_policy,
        horizon_steps=cfg.horizon_steps,
    )
    for rev in resolved:
        resolved_ignition_records.append(rev)
        if rev.status == IgnitionStatus.ACCEPTED:
            active_ids.append(rev.event_id)
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.IGNITION_ACCEPTED,
                    step=step_idx,
                    elapsed_minutes=elapsed_min,
                    row=rev.row,
                    col=rev.col,
                    event_id=rev.event_id,
                    metadata={
                        "source": rev.source,
                        "provenance": rev.provenance,
                        "intensity": rev.intensity,
                        "note": rev.rejection_reason,
                    },
                )
            )
        else:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.IGNITION_REJECTED,
                    step=step_idx,
                    elapsed_minutes=elapsed_min,
                    row=rev.row,
                    col=rev.col,
                    event_id=rev.event_id,
                    metadata={"reason": rev.rejection_reason, "source": rev.source},
                )
            )

    if not accepted_mask.any():
        return state

    next_cell_state = state.cell_state.copy()
    next_cell_state[accepted_mask] = int(CellState.BURNING)
    validate_state_transition(state.cell_state, next_cell_state)

    ign_rows, ign_cols = np.nonzero(accepted_mask)
    for r, c in zip(ign_rows.tolist(), ign_cols.tolist()):
        events_log.append(
            SimulationEvent(
                event_type=SimulationEventType.CELL_IGNITED,
                step=step_idx,
                elapsed_minutes=elapsed_min,
                row=r,
                col=c,
                event_id=f"cell:{r},{c}",
                metadata={"cause": "ignition_event", "model": model_name},
            )
        )

    return SimulationState(
        step=state.step,
        elapsed_minutes=state.elapsed_minutes,
        cell_state=next_cell_state,
        fuel_remaining=state.fuel_remaining,
        fuel_consumed=state.fuel_consumed,
        active_ignition_ids=tuple(active_ids),
        seed=cfg.seed,
        config=cfg,
        suppression_effort=state.suppression_effort,
    )


@dataclass(frozen=True)
class SimulationResult:
    """Complete immutable output bundle of one simulation run."""

    simulation_id: str
    dataset_name: str
    scenario_id: str | None
    seed: int
    config: SimulationConfig
    spread_model_name: str
    spread_model_kind: str
    fuel_provenance: LayerProvenance
    initial_state: SimulationState
    final_state: SimulationState
    snapshots: tuple[SimulationSnapshot, ...]
    events: tuple[SimulationEvent, ...]
    ignition_records: tuple[IgnitionEvent, ...]
    metrics: SimulationMetrics
    cell_area_m2: float = 10_000.0
    arrival_time_minutes: np.ndarray | None = None
    spread_diagnostics: dict[str, Any] = field(default_factory=dict)
    capability_report: dict[str, Any] = field(default_factory=dict)
    effective_model_config: dict[str, Any] = field(default_factory=dict)
    environmental_forcing_summary: dict[str, Any] = field(default_factory=dict)
    model_limitations: tuple[str, ...] = ()
    agents_enabled: bool = False
    agent_events: tuple[Any, ...] = ()
    final_agent_states: dict[str, Any] = field(default_factory=dict)
    agent_summary: dict[str, Any] = field(default_factory=dict)
    weather_missing_report: WeatherMissingReport | None = None

    def __post_init__(self) -> None:
        if self.arrival_time_minutes is not None:
            arr = np.array(self.arrival_time_minutes, dtype=np.float64, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, "arrival_time_minutes", arr)
        object.__setattr__(self, "spread_diagnostics", dict(self.spread_diagnostics))
        object.__setattr__(self, "capability_report", dict(self.capability_report))
        object.__setattr__(self, "effective_model_config", dict(self.effective_model_config))
        object.__setattr__(
            self,
            "environmental_forcing_summary",
            dict(self.environmental_forcing_summary),
        )
        object.__setattr__(self, "model_limitations", tuple(self.model_limitations))
        object.__setattr__(self, "agent_events", tuple(self.agent_events))
        object.__setattr__(self, "final_agent_states", dict(self.final_agent_states))
        object.__setattr__(self, "agent_summary", dict(self.agent_summary))

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable summary with explicit physical units."""
        out: dict[str, Any] = {
            "simulation_id": self.simulation_id,
            "dataset_name": self.dataset_name,
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "spread_model_name": self.spread_model_name,
            "spread_model_kind": self.spread_model_kind,
            "timing_convention": "interval_start_activation_v2",
            "fuel_policy": self.config.fuel_policy.value,
            "fuel_provenance_kind": self.fuel_provenance.kind.value,
            "ignition_policy": self.config.ignition_policy.value,
            "cell_area_m2": self.cell_area_m2,
            "snapshot_count": len(self.snapshots),
            "event_count": len(self.events),
            "initial_burning_cells": self.initial_state.burning_count,
            "agents_enabled": self.agents_enabled,
            "metrics": self.metrics.to_dict(),
        }
        if self.spread_diagnostics:
            out["spread_diagnostics"] = dict(self.spread_diagnostics)
        if self.effective_model_config:
            out["calibration_status"] = self.effective_model_config.get("calibration_status")
        if self.agent_summary:
            out["agent_summary"] = dict(self.agent_summary)
        if self.weather_missing_report is not None:
            out["weather_missing_report"] = self.weather_missing_report.to_dict()
        return out

    def to_json_summary(self) -> str:
        return json.dumps(self.summary(), indent=2)


def _derive_step_rng(base_seed: int, step_idx: int) -> np.random.Generator:
    """Derive a deterministic per-step Generator unaffected by prior-step draw counts.

    Note (T2):
        The negative-seed SHA-256 fallback is defensive only; upstream
        ``np.random.default_rng(cfg.seed)`` in ``_prepare_run_setup`` enforces
        non-negative integer seeds per NumPy SeedSequence conventions.
    """
    if base_seed >= 0:
        seed_entropy = int(base_seed)
    else:
        seed_entropy = int.from_bytes(
            hashlib.sha256(str(int(base_seed)).encode("utf-8")).digest()[:8], "big"
        )
    return np.random.default_rng(np.random.SeedSequence([seed_entropy, int(step_idx)]))


def _clone_spread_model_for_checkpoint(
    model: SpreadModel,
    *,
    retain_history: bool,
    freeze_dynamic: bool,
) -> SpreadModel:
    if not isinstance(model, CloneableSpreadModel):
        raise TypeError(
            f"SpreadModel {model.model_name!r} ({type(model).__name__}) does not implement "
            "clone_runtime() and cannot be safely checkpointed or branched."
        )
    return model.clone_runtime(retain_history=retain_history, freeze_dynamic=freeze_dynamic)


def _execute_single_interval(
    *,
    step_idx: int,
    interval_start_state: SimulationState,
    dataset: FirelineDataset,
    cfg: SimulationConfig,
    model: SpreadModel,
    rng: np.random.Generator,
    step_indexed_crn: bool,
    crn_seed: int | None = None,
    controller: Any | None,
    prepared_pre_dispatch: Any | None,
    forced_dispatch_plan: Any | None,
    forced_logistics_plan: Any | None = None,
    weather_step_override: Any | None = None,
    include_prepared_events: bool,
    external_cutoff_grid: np.ndarray | None,
    active_ids: list[str],
    ever_ignited_mask: np.ndarray,
    events_log: list[SimulationEvent] | None,
    snapshots: list[SimulationSnapshot] | None,
    sim_id: str,
    by_step: dict[int, list[IgnitionEvent]],
) -> tuple[SimulationState, int, CompletionReason | None]:
    """Single authoritative interval kernel shared by full runs and checkpoints.

    Expects ``interval_start_state`` to already include step-``step_idx`` scheduled
    ignitions. Executes Stages 1-7 on ``[step_idx*dt, (step_idx+1)*dt)``.

    Returns:
        (next_state, newly_ignited_spread_count, termination_reason_or_None)
    """
    elapsed_start = step_idx * cfg.step_minutes
    elapsed_end = (step_idx + 1) * cfg.step_minutes

    # Stages 1-4 (when agents enabled): dispatch, movement, suppression & event times.
    pre_out = None
    suppression_cutoff_grid: np.ndarray | None = (
        external_cutoff_grid.copy() if external_cutoff_grid is not None else None
    )
    if controller is not None:
        if prepared_pre_dispatch is not None:
            pre_out = controller.execute_post_prepare_pre_spread(
                interval_start_state,
                prepared_pre_dispatch,
                forced_dispatch_plan=forced_dispatch_plan,
                forced_logistics_plan=forced_logistics_plan,
                include_prepared_events=include_prepared_events,
            )
        else:
            if forced_logistics_plan is not None and hasattr(controller, "apply_logistics_plan"):
                controller.apply_logistics_plan(
                    forced_logistics_plan,
                    sim_state=interval_start_state,
                    step=step_idx,
                    elapsed_minutes=float(elapsed_start),
                )
            pre_out = controller.step_pre_spread(
                interval_start_state,
                step=step_idx,
                elapsed_start=float(elapsed_start),
                dt_minutes=float(cfg.step_minutes),
                fuel_consumption_rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
                forced_dispatch_plan=forced_dispatch_plan,
            )
        if pre_out.suppression_completion_minutes:
            if suppression_cutoff_grid is None:
                suppression_cutoff_grid = np.full(
                    interval_start_state.shape, np.inf, dtype=np.float64
                )
            for (sr, sc), t_sup in pre_out.suppression_completion_minutes.items():
                suppression_cutoff_grid[sr, sc] = min(
                    float(suppression_cutoff_grid[sr, sc]), float(t_sup)
                )

    # Stage 5: Propose spread strictly from interval_start_state, supplying exact
    # suppression_cutoff_minutes so pre-suppression spread is NEVER retroactively cancelled.
    weather_step = weather_step_override
    if (
        weather_step is None
        and dataset.weather is not None
        and step_idx in dataset.weather.records["step"].values
    ):
        weather_step = dataset.weather.get_step(step_idx)
    env = SpreadEnvironment(
        dataset=dataset,
        grid=dataset.grid,
        step=step_idx,
        elapsed_minutes=elapsed_start,
        weather_step=weather_step,
        suppression_cutoff_minutes=suppression_cutoff_grid,
        fuel_consumption_rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
    )
    step_rng = (
        _derive_step_rng(cfg.seed if crn_seed is None else crn_seed, step_idx)
        if step_indexed_crn
        else rng
    )
    proposal = model.propose_spread(interval_start_state, env, step_rng)
    if proposal.proposed_ignitions.shape != interval_start_state.shape:
        raise ValueError(
            f"SpreadModel {model.model_name!r} returned shape "
            f"{proposal.proposed_ignitions.shape}, expected {interval_start_state.shape}."
        )

    eligible_unburned = (
        (interval_start_state.cell_state == int(CellState.UNBURNED))
        & (interval_start_state.fuel_remaining > np.float32(0.0))
    )
    spread_ignited = eligible_unburned & proposal.proposed_ignitions
    spread_ignited_count = int(spread_ignited.sum())
    if spread_ignited_count > 0:
        ever_ignited_mask |= spread_ignited

    # Unified per-cell fuel integration covering interval-start BURNING cells,
    # sub-step newly ignited cells (when ignition_times_minutes is supplied),
    # natural fuel burnout, and mid-interval suppression cutoffs.
    acct = integrate_interval_fuel_consumption(
        interval_start_state.cell_state,
        interval_start_state.fuel_remaining,
        interval_start_state.fuel_consumed,
        rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
        t_start_minutes=float(elapsed_start),
        t_end_minutes=float(elapsed_end),
        spread_ignited_mask=spread_ignited,
        ignition_times_minutes=proposal.ignition_times_minutes,
        suppression_cutoff_minutes=suppression_cutoff_grid,
    )
    validate_state_transition(interval_start_state.cell_state, acct.mid_cell_state)
    validate_state_transition(acct.mid_cell_state, acct.next_cell_state)

    next_fuel_rem = acct.next_fuel_remaining
    next_fuel_cons = acct.next_fuel_consumed
    step_burned = acct.step_fuel_consumed
    exhausted_mask = acct.exhausted_mask
    suppressed_final_mask = acct.suppressed_mask
    next_cell_state = acct.next_cell_state

    next_state = SimulationState(
        step=step_idx + 1,
        elapsed_minutes=elapsed_end,
        cell_state=next_cell_state,
        fuel_remaining=next_fuel_rem,
        fuel_consumed=next_fuel_cons,
        active_ignition_ids=tuple(active_ids),
        seed=cfg.seed,
        config=cfg,
        suppression_effort=(
            pre_out.suppression_effort_grid if pre_out is not None else None
        ),
    )

    # Stage 6 (when agents enabled): invalidate burned/suppressed targets & tick cooldowns.
    if controller is not None:
        controller.step_post_spread(
            next_state,
            step=step_idx,
            elapsed_end=float(elapsed_end),
            dt_minutes=float(cfg.step_minutes),
        )

    # Stage 7: Deterministic row-major event logging & snapshot capture.
    if events_log is not None:
        spot_ignited_set = frozenset(proposal.metadata.get("spotting_ignited_coords", ()))
        ign_rows, ign_cols = np.nonzero(spread_ignited)
        for r, c in zip(ign_rows.tolist(), ign_cols.tolist()):
            if (r, c) in spot_ignited_set:
                continue
            ign_meta: dict[str, Any] = {"cause": "spread_proposal", "model": model.model_name}
            if proposal.ignition_times_minutes is not None:
                ign_meta["ignition_time_minutes"] = round(
                    float(acct.ignition_time_minutes[r, c]), 6
                )
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.CELL_IGNITED,
                    step=step_idx + 1,
                    elapsed_minutes=elapsed_end,
                    row=r,
                    col=c,
                    event_id=f"cell:{r},{c}",
                    metadata=ign_meta,
                )
            )

        for spot_rec in proposal.metadata.get("spotting_attempts", ()):
            t_cell = spot_rec.get("potential_landing_cell", (None, None))
            tr_val, tc_val = int(t_cell[0]), int(t_cell[1])
            in_bounds = 0 <= tr_val < dataset.grid.rows and 0 <= tc_val < dataset.grid.cols
            is_spot_ign = spot_rec.get("ignition_outcome") == "IGNITED"
            events_log.append(
                SimulationEvent(
                    event_type=(
                        SimulationEventType.SPOT_IGNITION
                        if is_spot_ign
                        else SimulationEventType.FIREBRAND_EVENT
                    ),
                    step=step_idx + 1,
                    elapsed_minutes=elapsed_end,
                    row=(tr_val if in_bounds else None),
                    col=(tc_val if in_bounds else None),
                    event_id=str(spot_rec.get("rng_event_id", f"spot:{step_idx}")),
                    metadata=dict(spot_rec),
                )
            )

        step_mass_kg = compute_fuel_mass_kg(step_burned, dataset.grid)
        if step_mass_kg > 0.0:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.FUEL_CONSUMED,
                    step=step_idx + 1,
                    elapsed_minutes=elapsed_end,
                    metadata={
                        "step_fuel_consumed_mass_kg": round(step_mass_kg, 4),
                        "step_fuel_consumed_mass_tonnes": round(
                            compute_fuel_mass_tonnes(step_mass_kg), 6
                        ),
                        "cell_area_m2": dataset.grid.cell_area_m2,
                        "burning_cells_during_interval": int((step_burned > 0.0).sum()),
                    },
                )
            )

        sup_rows, sup_cols = np.nonzero(suppressed_final_mask)
        for r, c in zip(sup_rows.tolist(), sup_cols.tolist()):
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.CELL_SUPPRESSED,
                    step=step_idx + 1,
                    elapsed_minutes=elapsed_end,
                    row=r,
                    col=c,
                    event_id=f"cell:{r},{c}",
                    metadata={
                        "effort_units": (
                            round(float(pre_out.suppression_effort_grid[r, c]), 6)
                            if pre_out is not None
                            else None
                        ),
                        "remaining_fuel_kg_m2": round(float(next_fuel_rem[r, c]), 6),
                    },
                )
            )

        out_rows, out_cols = np.nonzero(exhausted_mask)
        for r, c in zip(out_rows.tolist(), out_cols.tolist()):
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.CELL_BURNED_OUT,
                    step=step_idx + 1,
                    elapsed_minutes=elapsed_end,
                    row=r,
                    col=c,
                    event_id=f"cell:{r},{c}",
                )
            )

    if snapshots is not None and (step_idx + 1) % cfg.snapshot_interval == 0:
        snapshots.append(
            _make_snapshot(
                sim_id,
                next_state,
                dataset.grid,
                unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
            )
        )

    has_future_ignitions = any(s > step_idx for s in by_step)
    has_persisting_fronts = (
        bool(model.has_active_fronts(next_state))
        if hasattr(model, "has_active_fronts")
        else False
    )
    terminated_reason: CompletionReason | None = None
    if (
        cfg.early_stop
        and next_state.burning_count == 0
        and not has_future_ignitions
        and not has_persisting_fronts
    ):
        terminated_reason = CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
        if events_log is not None:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_TERMINATED,
                    step=next_state.step,
                    elapsed_minutes=next_state.elapsed_minutes,
                    metadata={"reason": terminated_reason.value},
                )
            )

    return next_state, spread_ignited_count, terminated_reason


def _build_simulation_result(
    *,
    sim_id: str,
    dataset: FirelineDataset,
    scenario_id: str | None,
    cfg: SimulationConfig,
    model: SpreadModel,
    fuel_provenance: LayerProvenance,
    initial_state: SimulationState,
    current_state: SimulationState,
    snapshots: list[SimulationSnapshot],
    events_log: list[SimulationEvent],
    resolved_ignition_records: list[IgnitionEvent],
    steps_executed: int,
    completion_reason: CompletionReason,
    agents_active: bool,
    controller: Any | None,
    weather_missing_report: WeatherMissingReport | None = None,
) -> SimulationResult:
    if not snapshots or snapshots[-1].step != current_state.step:
        snapshots.append(
            _make_snapshot(
                sim_id,
                current_state,
                dataset.grid,
                unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
            )
        )

    spot_sum = model.get_spotting_summary() if hasattr(model, "get_spotting_summary") else {}
    metrics = compute_simulation_metrics(
        initial_state,
        current_state,
        dataset.grid,
        resolved_ignition_records,
        steps_executed=steps_executed,
        completion_reason=completion_reason,
        model_label=f"{model.model_name} ({model.model_kind})",
        suppression_capacity_consumed_units=(
            controller.total_capacity_consumed if controller is not None else 0.0
        ),
        targets_suppressed_count=(
            controller.targets_suppressed_count
            if controller is not None
            else int(current_state.suppressed_count)
        ),
        potential_firebrand_events=int(spot_sum.get("potential_firebrand_events", 0)),
        successful_landings=int(spot_sum.get("successful_landings", 0)),
        successful_spot_ignitions=int(spot_sum.get("successful_spot_ignitions", 0)),
        failed_ignition_attempts=int(spot_sum.get("failed_ignition_attempts", 0)),
        spot_fires_across_water=int(spot_sum.get("spot_fires_across_water", 0)),
        spot_fires_across_non_burnable=int(spot_sum.get("spot_fires_across_non_burnable", 0)),
    )

    arrival_map = (
        model.get_arrival_time_minutes()
        if hasattr(model, "get_arrival_time_minutes")
        else None
    )
    spread_diag = (
        model.get_spread_diagnostics()
        if hasattr(model, "get_spread_diagnostics")
        else {}
    )
    cap_report = (
        model.get_capability_report()
        if hasattr(model, "get_capability_report")
        else {}
    )
    eff_cfg = (
        model.get_effective_config()
        if hasattr(model, "get_effective_config")
        else {}
    )
    forcing_sum = (
        model.get_forcing_summary()
        if hasattr(model, "get_forcing_summary")
        else {}
    )
    limitations = (
        tuple(model.get_limitations())
        if hasattr(model, "get_limitations")
        else ()
    )

    return SimulationResult(
        simulation_id=sim_id,
        dataset_name=dataset.dataset_name,
        scenario_id=scenario_id,
        seed=cfg.seed,
        config=cfg,
        spread_model_name=model.model_name,
        spread_model_kind=model.model_kind,
        fuel_provenance=fuel_provenance,
        initial_state=initial_state,
        final_state=current_state,
        snapshots=tuple(snapshots),
        events=tuple(events_log),
        ignition_records=tuple(resolved_ignition_records),
        metrics=metrics,
        cell_area_m2=dataset.grid.cell_area_m2,
        arrival_time_minutes=arrival_map,
        spread_diagnostics=spread_diag,
        capability_report=cap_report,
        effective_model_config=eff_cfg,
        environmental_forcing_summary=forcing_sum,
        model_limitations=limitations,
        agents_enabled=agents_active,
        agent_events=(tuple(controller.events) if controller is not None else ()),
        final_agent_states=(dict(controller.states) if controller is not None else {}),
        agent_summary=(controller.summary() if controller is not None else {}),
        weather_missing_report=weather_missing_report,
    )


def _model_has_explicit_estimated_wind(model: Any) -> bool:
    mode = getattr(model, "input_mode", None)
    prof = getattr(model, "estimated_profile", None)
    return (
        mode is not None
        and getattr(mode, "value", str(mode)) == "explicit_estimated_scenario"
        and prof is not None
        and getattr(prof, "wind_speed_m_s", None) is not None
        and getattr(prof, "wind_direction_from_deg", None) is not None
    )


def _resolve_interval_weather(
    dataset: FirelineDataset,
    step_idx: int,
    *,
    cfg: SimulationConfig,
    model: Any,
    weather_timeline_override: WeatherTimeline | None = None,
    decision_step: int | None = None,
    causal_only: bool = False,
) -> tuple[Any | None, WeatherResolutionResult | None, WeatherMissingReport | None]:
    """Resolve interval weather forcing cleanly without last-value extrapolation."""
    eff_timeline = (
        weather_timeline_override
        if weather_timeline_override is not None
        else dataset.weather_timeline
    )
    if eff_timeline is not None:
        if causal_only and decision_step is not None:
            eff_timeline = project_causal_weather_timeline(
                eff_timeline, decision_step=decision_step
            )
        if cfg.require_humidity_input and not eff_timeline.require_humidity:
            eff_timeline = replace(eff_timeline, require_humidity=True)
        if cfg.require_temperature_input and not eff_timeline.require_temperature:
            eff_timeline = replace(eff_timeline, require_temperature=True)
        res = resolve_weather_for_step(
            eff_timeline,
            step_idx,
            decision_step=decision_step,
            causal_only=causal_only,
        )
        if res.is_available:
            return res.weather_step, res, None
        return None, res, res.missing_report

    if (
        cfg.strict_weather_continuity
        or cfg.weather_continuation_policy is not None
        or cfg.require_humidity_input
        or cfg.require_temperature_input
    ):
        pol = (
            cfg.weather_continuation_policy
            if cfg.weather_continuation_policy is not None
            else WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
        )
        lifted = weather_timeline_from_dataset(
            dataset,
            policy=pol,
            require_wind=True,
            require_humidity=bool(cfg.require_humidity_input),
            require_temperature=bool(cfg.require_temperature_input),
        )
        if causal_only and decision_step is not None:
            lifted = project_causal_weather_timeline(lifted, decision_step=decision_step)
        res = resolve_weather_for_step(
            lifted,
            step_idx,
            decision_step=decision_step,
            causal_only=causal_only,
        )
        if res.is_available:
            return res.weather_step, res, None
        return None, res, res.missing_report

    # Legacy default path when no timeline or strict continuity flag is requested:
    if dataset.weather is not None:
        dt_min = int(cfg.step_minutes)
        s_min = int(step_idx) * dt_min
        e_min = s_min + dt_min
        if step_idx in dataset.weather.records["step"].values:
            ws = dataset.weather.get_step(step_idx)
            bad = validate_weather_variables(
                ws, require_wind=True, require_humidity=False, require_temperature=False
            )
            if bad:
                return (
                    None,
                    None,
                    WeatherMissingReport(
                        step=int(step_idx),
                        elapsed_start_min=s_min,
                        elapsed_end_min=e_min,
                        missing_variables=bad,
                        reason_code="OBSERVED_MISSING_REQUIRED_VARIABLES",
                        detail=(
                            f"Weather record at step {step_idx} has missing/invalid variables: "
                            f"{list(bad)}."
                        ),
                        attempted_policies=(WeatherContinuationPolicy.CONTINUE_OBSERVED.value,),
                    ),
                )
            return ws, None, None
        if not _model_has_explicit_estimated_wind(model):
            return (
                None,
                None,
                WeatherMissingReport(
                    step=int(step_idx),
                    elapsed_start_min=s_min,
                    elapsed_end_min=e_min,
                    missing_variables=("wind_speed_m_s", "wind_direction_from_deg"),
                    reason_code="WEATHER_INPUT_EXHAUSTED",
                    detail=(
                        f"Weather input exhausted at step {step_idx}: dataset weather "
                        f"covers {dataset.weather.num_steps} step(s)."
                    ),
                    attempted_policies=(WeatherContinuationPolicy.CONTINUE_OBSERVED.value,),
                ),
            )
    return None, None, None


def _prepare_run_setup(
    dataset: FirelineDataset,
    *,
    scenario: ScenarioSpec | str | None,
    ignitions: Sequence[IgnitionEvent] | None,
    config: SimulationConfig | None,
    spread_model: SpreadModel | None,
    enable_agents: bool | None,
    agent_config: Any | None,
    units: Sequence[Any] | None,
    dispatch_policy: Any | None,
    suppression_cutoff_minutes: np.ndarray | None,
    step_indexed_crn: bool = False,
) -> dict[str, Any]:
    cfg = config or SimulationConfig(
        horizon_steps=dataset.grid.horizon_steps,
        step_minutes=dataset.grid.step_minutes,
    )
    external_cutoff_grid: np.ndarray | None = None
    if suppression_cutoff_minutes is not None:
        ext_cut = np.array(suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if ext_cut.shape != dataset.grid.shape:
            raise ValueError(
                f"suppression_cutoff_minutes shape {ext_cut.shape} must match "
                f"grid shape {dataset.grid.shape}"
            )
        external_cutoff_grid = ext_cut
    model: SpreadModel = spread_model or StochasticNeighborBaselineSpread()
    agents_active = bool(cfg.enable_agents if enable_agents is None else enable_agents)

    if scenario is not None and ignitions is not None:
        raise ValueError("Provide either 'scenario' or 'ignitions', not both.")

    scenario_id: str | None = None
    sc_obj: ScenarioSpec | None = None
    scheduled_events: tuple[IgnitionEvent, ...]
    if isinstance(scenario, str):
        sc_obj = dataset.get_scenario(
            scenario, include_demo=cfg.allow_demonstration_scenarios
        )
        scenario_id = sc_obj.scenario_id
        scheduled_events = build_ignition_events_from_scenario(sc_obj, config=cfg)
    elif isinstance(scenario, ScenarioSpec):
        sc_obj = scenario
        scenario_id = scenario.scenario_id
        scheduled_events = build_ignition_events_from_scenario(scenario, config=cfg)
    elif ignitions is not None:
        scheduled_events = tuple(ignitions)
        validate_unique_ignition_ids(scheduled_events)
    else:
        scheduled_events = ()

    sim_id = _derive_simulation_id(
        dataset.dataset_name,
        scenario_id,
        cfg,
        model.model_name,
        agents_active=agents_active,
        step_indexed_crn=step_indexed_crn,
    )
    base_state, fuel_provenance = initialize_simulation_state(dataset, cfg)
    rng = np.random.default_rng(cfg.seed)

    controller: Any | None = None
    if agents_active:
        from fireline.agents.controller import MultiAgentController

        unit_specs = units if units is not None else dataset.units
        controller = MultiAgentController(
            unit_specs,
            dataset,
            config=agent_config,
            dispatch_policy=dispatch_policy,
        )
        base_state = SimulationState(
            step=base_state.step,
            elapsed_minutes=base_state.elapsed_minutes,
            cell_state=base_state.cell_state,
            fuel_remaining=base_state.fuel_remaining,
            fuel_consumed=base_state.fuel_consumed,
            active_ignition_ids=base_state.active_ignition_ids,
            seed=base_state.seed,
            config=base_state.config,
            suppression_effort=controller.suppression_effort,
        )

    events_log: list[SimulationEvent] = [
        SimulationEvent(
            event_type=SimulationEventType.SIMULATION_STARTED,
            step=0,
            elapsed_minutes=0,
            event_id=sim_id,
            metadata={
                "scenario_id": scenario_id,
                "seed": cfg.seed,
                "horizon_steps": cfg.horizon_steps,
                "step_minutes": cfg.step_minutes,
                "cell_area_m2": dataset.grid.cell_area_m2,
                "timing_convention": "interval_start_activation_v2",
                "spread_model_name": model.model_name,
                "spread_model_kind": model.model_kind,
                "fuel_policy": cfg.fuel_policy.value,
                "ignition_policy": cfg.ignition_policy.value,
            },
        )
    ]

    # Immediately resolve out-of-horizon ignition events so none are silently dropped.
    resolved_ignition_records: list[IgnitionEvent] = []
    by_step: dict[int, list[IgnitionEvent]] = {}
    for ev in sorted(scheduled_events, key=lambda e: (e.step, e.event_id, e.row, e.col)):
        if not (0 <= ev.step < cfg.horizon_steps):
            rej = replace(
                ev,
                status=IgnitionStatus.REJECTED,
                rejection_reason="IGNITION_STEP_OUT_OF_RANGE",
            )
            resolved_ignition_records.append(rej)
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.IGNITION_REJECTED,
                    step=0,
                    elapsed_minutes=0,
                    row=rej.row,
                    col=rej.col,
                    event_id=rej.event_id,
                    metadata={"reason": rej.rejection_reason, "scheduled_step": rej.step},
                )
            )
        else:
            by_step.setdefault(ev.step, []).append(ev)

    # Activate step-0 ignitions at t = 0 BEFORE recording initial snapshot.
    active_ids: list[str] = []
    initial_state = _activate_scheduled_ignitions(
        step_idx=0,
        elapsed_min=0,
        step_events=by_step.get(0, []),
        state=base_state,
        dataset=dataset,
        cfg=cfg,
        model_name=model.model_name,
        active_ids=active_ids,
        resolved_ignition_records=resolved_ignition_records,
        events_log=events_log,
    )
    ever_ignited_mask = initial_state.cell_state == int(CellState.BURNING)
    ignition_event_count = int(ever_ignited_mask.sum())

    snapshots: list[SimulationSnapshot] = [
        _make_snapshot(
            sim_id,
            initial_state,
            dataset.grid,
            unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
        )
    ]

    if hasattr(model, "initialize_run"):
        model.initialize_run(initial_state, dataset, scenario=sc_obj, config=cfg)

    return {
        "cfg": cfg,
        "external_cutoff_grid": external_cutoff_grid,
        "model": model,
        "agents_active": agents_active,
        "scenario_id": scenario_id,
        "sc_obj": sc_obj,
        "sim_id": sim_id,
        "fuel_provenance": fuel_provenance,
        "rng": rng,
        "controller": controller,
        "events_log": events_log,
        "resolved_ignition_records": resolved_ignition_records,
        "by_step": by_step,
        "active_ids": active_ids,
        "initial_state": initial_state,
        "ever_ignited_mask": ever_ignited_mask,
        "ignition_event_count": ignition_event_count,
        "snapshots": snapshots,
    }


def _build_checkpoint(
    *,
    boundary: CheckpointBoundary,
    dataset: FirelineDataset,
    sim_id: str,
    scenario_id: str | None,
    sc_obj: ScenarioSpec | None,
    cfg: SimulationConfig,
    steps_executed: int,
    next_step_index: int,
    initial_state: SimulationState,
    current_state: SimulationState,
    fuel_provenance: LayerProvenance,
    ever_ignited_mask: np.ndarray,
    ignition_event_count: int,
    model: SpreadModel,
    controller: Any | None,
    prepared_pre_dispatch: Any | None,
    external_cutoff_grid: np.ndarray | None,
    rng: np.random.Generator,
    step_indexed_crn: bool,
    active_ids: Sequence[str],
    resolved_ignition_records: Sequence[IgnitionEvent],
    by_step: dict[int, list[IgnitionEvent]],
    causal_mode: CausalMode,
    events_log: Sequence[SimulationEvent],
    snapshots: Sequence[SimulationSnapshot],
    completed: bool,
    completion_reason: CompletionReason,
    retain_history: bool,
    weather_missing_report: WeatherMissingReport | None = None,
    weather_resolution_summary: Mapping[str, Any] | None = None,
    base_checkpoint: SimulationCheckpoint | None = None,
) -> SimulationCheckpoint:
    # Filter pending ignitions strictly according to boundary & causal mode.
    if causal_mode == CausalMode.CAUSAL_ONLY:
        pending_items: tuple[tuple[int, tuple[IgnitionEvent, ...]], ...] = ()
    else:
        min_pending_step = (
            next_step_index + 1
            if boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
            else max(1, next_step_index)
        )
        pending_items = tuple(
            (s, tuple(evs))
            for s, evs in sorted(by_step.items())
            if s >= min_pending_step
        )

    model_snap = _clone_spread_model_for_checkpoint(
        model, retain_history=retain_history, freeze_dynamic=True
    )
    initial_mass_kg = compute_fuel_mass_kg(initial_state.fuel_remaining, dataset.grid)
    cur_cons_kg = compute_fuel_mass_kg(current_state.fuel_consumed, dataset.grid)
    cur_rem_kg = compute_fuel_mass_kg(current_state.fuel_remaining, dataset.grid)

    if retain_history and base_checkpoint is not None:
        sim_events_tuple = base_checkpoint.simulation_events + tuple(
            freeze_event(ev) for ev in events_log
        )
        snapshots_tuple = base_checkpoint.snapshots + tuple(
            freeze_snapshot(s) for s in snapshots
        )
        if controller is not None:
            ctrl_snap = controller.clone(retain_history=False, freeze_buffers=True)
            if controller.logistics_manager is not None:
                ctrl_snap.logistics_manager = controller.logistics_manager.clone(
                    freeze_buffers=True, retain_history=True
                )
            agent_events_tuple = base_checkpoint.agent_events + tuple(
                freeze_event(ev) for ev in controller.events
            )
            ctrl_snap.events = agent_events_tuple
        else:
            ctrl_snap = None
            agent_events_tuple = ()
        verified_ctx: _VerifiedCheckpointSequences | None = _VerifiedCheckpointSequences(
            simulation_events=sim_events_tuple,
            agent_events=agent_events_tuple,
            snapshots=snapshots_tuple,
        )
    else:
        ctrl_snap = (
            controller.clone(retain_history=retain_history, freeze_buffers=True)
            if controller is not None
            else None
        )
        sim_events_tuple = tuple(events_log) if retain_history else ()
        agent_events_tuple = (
            tuple(ctrl_snap.events)
            if (retain_history and ctrl_snap is not None)
            else ()
        )
        snapshots_tuple = tuple(snapshots) if retain_history else ()
        verified_ctx = None

    token = _VERIFIED_CHECKPOINT_SEQUENCES.set(verified_ctx) if verified_ctx is not None else None
    try:
        return SimulationCheckpoint(
            boundary=boundary,
            simulation_id=sim_id,
            dataset_name=dataset.dataset_name,
            scenario_id=scenario_id,
            scenario_spec=sc_obj,
            scenario_overrides=(dict(sc_obj.overrides) if sc_obj is not None and sc_obj.overrides else {}),
            config=cfg,
            original_horizon_steps=cfg.horizon_steps,
            steps_executed=steps_executed,
            next_step_index=next_step_index,
            initial_state=initial_state,
            current_state=current_state,
            fuel_provenance=fuel_provenance,
            ever_ignited_mask=ever_ignited_mask,
            ignition_event_count=ignition_event_count,
            spread_model_snapshot=model_snap,
            controller_snapshot=ctrl_snap,
            prepared_pre_dispatch=prepared_pre_dispatch,
            external_suppression_cutoff_minutes=external_cutoff_grid,
            rng_bit_generator_type=type(rng.bit_generator).__name__,
            rng_state=copy.deepcopy(rng.bit_generator.state),
            seed=cfg.seed,
            step_indexed_crn=step_indexed_crn,
            active_ignition_ids=tuple(active_ids),
            resolved_ignition_records=tuple(resolved_ignition_records),
            pending_ignitions_by_step=pending_items,
            causal_mode=causal_mode,
            simulation_events=sim_events_tuple,
            agent_events=agent_events_tuple,
            snapshots=snapshots_tuple,
            completed=completed,
            completion_reason=completion_reason,
            history_retained=retain_history,
            total_capacity_consumed_units=(
                float(controller.total_capacity_consumed) if controller is not None else 0.0
            ),
            targets_suppressed_count=(
                int(controller.targets_suppressed_count)
                if controller is not None
                else int(current_state.suppressed_count)
            ),
            initial_fuel_mass_kg=initial_mass_kg,
            current_consumed_mass_kg=cur_cons_kg,
            current_remaining_mass_kg=cur_rem_kg,
            weather_missing_report=weather_missing_report,
            weather_resolution_summary=(
                dict(weather_resolution_summary)
                if weather_resolution_summary is not None
                else None
            ),
        )
    finally:
        if token is not None:
            _VERIFIED_CHECKPOINT_SEQUENCES.reset(token)

    return SimulationCheckpoint(
        boundary=boundary,
        simulation_id=sim_id,
        dataset_name=dataset.dataset_name,
        scenario_id=scenario_id,
        scenario_spec=sc_obj,
        scenario_overrides=(dict(sc_obj.overrides) if sc_obj is not None and sc_obj.overrides else {}),
        config=cfg,
        original_horizon_steps=cfg.horizon_steps,
        steps_executed=steps_executed,
        next_step_index=next_step_index,
        initial_state=initial_state,
        current_state=current_state,
        fuel_provenance=fuel_provenance,
        ever_ignited_mask=ever_ignited_mask,
        ignition_event_count=ignition_event_count,
        spread_model_snapshot=model_snap,
        controller_snapshot=ctrl_snap,
        prepared_pre_dispatch=prepared_pre_dispatch,
        external_suppression_cutoff_minutes=external_cutoff_grid,
        rng_bit_generator_type=type(rng.bit_generator).__name__,
        rng_state=copy.deepcopy(rng.bit_generator.state),
        seed=cfg.seed,
        step_indexed_crn=step_indexed_crn,
        active_ignition_ids=tuple(active_ids),
        resolved_ignition_records=tuple(resolved_ignition_records),
        pending_ignitions_by_step=pending_items,
        causal_mode=causal_mode,
        simulation_events=(tuple(events_log) if retain_history else ()),
        agent_events=(
            tuple(controller.events)
            if (retain_history and controller is not None)
            else ()
        ),
        snapshots=(tuple(snapshots) if retain_history else ()),
        completed=completed,
        completion_reason=completion_reason,
        history_retained=retain_history,
        total_capacity_consumed_units=(
            float(controller.total_capacity_consumed) if controller is not None else 0.0
        ),
        targets_suppressed_count=(
            int(controller.targets_suppressed_count)
            if controller is not None
            else int(current_state.suppressed_count)
        ),
        initial_fuel_mass_kg=initial_mass_kg,
        current_consumed_mass_kg=cur_cons_kg,
        current_remaining_mass_kg=cur_rem_kg,
        weather_missing_report=weather_missing_report,
        weather_resolution_summary=(
            dict(weather_resolution_summary)
            if weather_resolution_summary is not None
            else None
        ),
    )


def run_simulation(
    dataset: FirelineDataset,
    *,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    enable_agents: bool | None = None,
    agent_config: Any | None = None,
    units: Sequence[Any] | None = None,
    dispatch_policy: Any | None = None,
    suppression_cutoff_minutes: np.ndarray | None = None,
    step_indexed_crn: bool = False,
    weather_timeline: WeatherTimeline | None = None,
) -> SimulationResult:
    """Execute a deterministic simulation with optional multi-agent firefighting."""
    ctx = _prepare_run_setup(
        dataset,
        scenario=scenario,
        ignitions=ignitions,
        config=config,
        spread_model=spread_model,
        enable_agents=enable_agents,
        agent_config=agent_config,
        units=units,
        dispatch_policy=dispatch_policy,
        suppression_cutoff_minutes=suppression_cutoff_minutes,
        step_indexed_crn=step_indexed_crn,
    )
    cfg: SimulationConfig = ctx["cfg"]
    model: SpreadModel = ctx["model"]
    controller = ctx["controller"]
    events_log: list[SimulationEvent] = ctx["events_log"]
    resolved_ignition_records: list[IgnitionEvent] = ctx["resolved_ignition_records"]
    by_step: dict[int, list[IgnitionEvent]] = ctx["by_step"]
    active_ids: list[str] = ctx["active_ids"]
    initial_state: SimulationState = ctx["initial_state"]
    ever_ignited_mask: np.ndarray = ctx["ever_ignited_mask"]
    snapshots: list[SimulationSnapshot] = ctx["snapshots"]
    rng: np.random.Generator = ctx["rng"]
    external_cutoff_grid: np.ndarray | None = ctx["external_cutoff_grid"]
    sim_id: str = ctx["sim_id"]

    current_state = initial_state
    completion_reason = CompletionReason.HORIZON_REACHED
    steps_executed = 0
    weather_missing_report: WeatherMissingReport | None = None

    has_future_after_0 = any(s > 0 for s in by_step)
    if cfg.early_stop and current_state.burning_count == 0 and not has_future_after_0:
        completion_reason = CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
        events_log.append(
            SimulationEvent(
                event_type=SimulationEventType.SIMULATION_TERMINATED,
                step=0,
                elapsed_minutes=0,
                metadata={"reason": completion_reason.value},
            )
        )
    else:
        for step_idx in range(cfg.horizon_steps):
            elapsed_start = step_idx * cfg.step_minutes
            ws_resolved, _, missing_rep = _resolve_interval_weather(
                dataset,
                step_idx,
                cfg=cfg,
                model=model,
                weather_timeline_override=weather_timeline,
            )
            if missing_rep is not None:
                weather_missing_report = missing_rep
                completion_reason = CompletionReason.WEATHER_INPUT_EXHAUSTED
                events_log.append(
                    SimulationEvent(
                        event_type=SimulationEventType.SIMULATION_TERMINATED,
                        step=current_state.step,
                        elapsed_minutes=current_state.elapsed_minutes,
                        metadata={
                            "reason": completion_reason.value,
                            "missing_report": missing_rep.to_dict(),
                        },
                    )
                )
                break

            steps_executed = step_idx + 1

            if step_idx == 0:
                interval_start_state = current_state
            else:
                prev_ign_len = len(active_ids)
                interval_start_state = _activate_scheduled_ignitions(
                    step_idx=step_idx,
                    elapsed_min=elapsed_start,
                    step_events=by_step.get(step_idx, []),
                    state=current_state,
                    dataset=dataset,
                    cfg=cfg,
                    model_name=model.model_name,
                    active_ids=active_ids,
                    resolved_ignition_records=resolved_ignition_records,
                    events_log=events_log,
                )
                if len(active_ids) > prev_ign_len:
                    ever_ignited_mask |= interval_start_state.cell_state == int(CellState.BURNING)

            current_state, _, terminated = _execute_single_interval(
                step_idx=step_idx,
                interval_start_state=interval_start_state,
                dataset=dataset,
                cfg=cfg,
                model=model,
                rng=rng,
                step_indexed_crn=step_indexed_crn,
                controller=controller,
                prepared_pre_dispatch=None,
                forced_dispatch_plan=None,
                weather_step_override=ws_resolved,
                include_prepared_events=True,
                external_cutoff_grid=external_cutoff_grid,
                active_ids=active_ids,
                ever_ignited_mask=ever_ignited_mask,
                events_log=events_log,
                snapshots=snapshots,
                sim_id=sim_id,
                by_step=by_step,
            )
            if terminated is not None:
                completion_reason = terminated
                break

        if completion_reason == CompletionReason.HORIZON_REACHED:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_COMPLETED,
                    step=current_state.step,
                    elapsed_minutes=current_state.elapsed_minutes,
                    metadata={"reason": completion_reason.value},
                )
            )

    return _build_simulation_result(
        sim_id=sim_id,
        dataset=dataset,
        scenario_id=ctx["scenario_id"],
        cfg=cfg,
        model=model,
        fuel_provenance=ctx["fuel_provenance"],
        initial_state=initial_state,
        current_state=current_state,
        snapshots=snapshots,
        events_log=events_log,
        resolved_ignition_records=resolved_ignition_records,
        steps_executed=steps_executed,
        completion_reason=completion_reason,
        agents_active=ctx["agents_active"],
        controller=controller,
        weather_missing_report=weather_missing_report,
    )


def capture_simulation_checkpoint(
    dataset: FirelineDataset,
    *,
    at_step: int,
    boundary: CheckpointBoundary = CheckpointBoundary.POST_STEP,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    enable_agents: bool | None = None,
    agent_config: Any | None = None,
    units: Sequence[Any] | None = None,
    dispatch_policy: Any | None = None,
    suppression_cutoff_minutes: np.ndarray | None = None,
    step_indexed_crn: bool = False,
    causal_only: bool | None = None,
    retain_history: bool = True,
    weather_timeline: WeatherTimeline | None = None,
) -> SimulationCheckpoint:
    """Run deterministically up to ``(at_step, boundary)`` and return a frozen checkpoint.

    Defaults:
        - ``POST_STEP``: ``causal_only`` defaults to ``False`` (retaining pending
          scheduled ignitions for exact split-run continuation).
        - ``STAGE1_PRE_DISPATCH``: ``causal_only`` defaults to ``True`` (excluding
          unrevealed future ignitions ``s > at_step`` from counterfactual forks).
    """
    if not isinstance(boundary, CheckpointBoundary):
        raise TypeError(f"boundary must be CheckpointBoundary, got {type(boundary).__name__}")
    resolved_causal = (
        (boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH)
        if causal_only is None
        else bool(causal_only)
    )
    causal_mode = (
        CausalMode.CAUSAL_ONLY if resolved_causal else CausalMode.ORACLE_HINDSIGHT_BOUND
    )

    ctx = _prepare_run_setup(
        dataset,
        scenario=scenario,
        ignitions=ignitions,
        config=config,
        spread_model=spread_model,
        enable_agents=enable_agents,
        agent_config=agent_config,
        units=units,
        dispatch_policy=dispatch_policy,
        suppression_cutoff_minutes=suppression_cutoff_minutes,
        step_indexed_crn=step_indexed_crn,
    )
    cfg: SimulationConfig = ctx["cfg"]
    if at_step < 0:
        raise ValueError(f"at_step must be >= 0, got {at_step}")
    if boundary == CheckpointBoundary.POST_STEP and at_step > cfg.horizon_steps:
        raise ValueError(f"POST_STEP at_step ({at_step}) exceeds horizon_steps ({cfg.horizon_steps}).")
    if boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH:
        if at_step >= cfg.horizon_steps:
            raise ValueError(
                f"STAGE1_PRE_DISPATCH at_step ({at_step}) must be < horizon_steps ({cfg.horizon_steps})."
            )
        if ctx["controller"] is None:
            raise ValueError(
                "STAGE1_PRE_DISPATCH checkpoint requires agents to be enabled."
            )

    model: SpreadModel = ctx["model"]
    controller = ctx["controller"]
    events_log: list[SimulationEvent] = ctx["events_log"]
    resolved_ignition_records: list[IgnitionEvent] = ctx["resolved_ignition_records"]
    by_step: dict[int, list[IgnitionEvent]] = ctx["by_step"]
    active_ids: list[str] = ctx["active_ids"]
    initial_state: SimulationState = ctx["initial_state"]
    ever_ignited_mask: np.ndarray = ctx["ever_ignited_mask"]
    ignition_event_count: int = ctx["ignition_event_count"]
    snapshots: list[SimulationSnapshot] = ctx["snapshots"]
    rng: np.random.Generator = ctx["rng"]
    external_cutoff_grid: np.ndarray | None = ctx["external_cutoff_grid"]
    sim_id: str = ctx["sim_id"]

    current_state = initial_state
    completion_reason = CompletionReason.HORIZON_REACHED
    steps_executed = 0
    completed = False
    weather_missing_report: WeatherMissingReport | None = None
    last_weather_summary: dict[str, Any] | None = None

    has_future_after_0 = any(s > 0 for s in by_step)
    if cfg.early_stop and current_state.burning_count == 0 and not has_future_after_0:
        completion_reason = CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
        completed = True
        events_log.append(
            SimulationEvent(
                event_type=SimulationEventType.SIMULATION_TERMINATED,
                step=0,
                elapsed_minutes=0,
                metadata={"reason": completion_reason.value},
            )
        )
        if boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH:
            raise ValueError(
                "Cannot capture STAGE1_PRE_DISPATCH checkpoint: simulation terminated early at step 0."
            )
    else:
        for step_idx in range(at_step):
            elapsed_start = step_idx * cfg.step_minutes
            ws_resolved, res_w, missing_rep = _resolve_interval_weather(
                dataset,
                step_idx,
                cfg=cfg,
                model=model,
                weather_timeline_override=weather_timeline,
            )
            if missing_rep is not None:
                weather_missing_report = missing_rep
                if res_w is not None:
                    last_weather_summary = res_w.to_dict()
                completion_reason = CompletionReason.WEATHER_INPUT_EXHAUSTED
                completed = True
                events_log.append(
                    SimulationEvent(
                        event_type=SimulationEventType.SIMULATION_TERMINATED,
                        step=current_state.step,
                        elapsed_minutes=current_state.elapsed_minutes,
                        metadata={
                            "reason": completion_reason.value,
                            "missing_report": missing_rep.to_dict(),
                        },
                    )
                )
                break
            if res_w is not None:
                last_weather_summary = res_w.to_dict()

            steps_executed = step_idx + 1
            if step_idx == 0:
                interval_start_state = current_state
            else:
                prev_ign_accepted = sum(
                    1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
                )
                interval_start_state = _activate_scheduled_ignitions(
                    step_idx=step_idx,
                    elapsed_min=elapsed_start,
                    step_events=by_step.get(step_idx, []),
                    state=current_state,
                    dataset=dataset,
                    cfg=cfg,
                    model_name=model.model_name,
                    active_ids=active_ids,
                    resolved_ignition_records=resolved_ignition_records,
                    events_log=events_log,
                )
                now_ign_accepted = sum(
                    1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
                )
                if now_ign_accepted > prev_ign_accepted:
                    ignition_event_count += now_ign_accepted - prev_ign_accepted
                    ever_ignited_mask |= interval_start_state.cell_state == int(CellState.BURNING)

            current_state, spread_new_cnt, terminated = _execute_single_interval(
                step_idx=step_idx,
                interval_start_state=interval_start_state,
                dataset=dataset,
                cfg=cfg,
                model=model,
                rng=rng,
                step_indexed_crn=step_indexed_crn,
                controller=controller,
                prepared_pre_dispatch=None,
                forced_dispatch_plan=None,
                weather_step_override=ws_resolved,
                include_prepared_events=True,
                external_cutoff_grid=external_cutoff_grid,
                active_ids=active_ids,
                ever_ignited_mask=ever_ignited_mask,
                events_log=events_log,
                snapshots=snapshots,
                sim_id=sim_id,
                by_step=by_step,
            )
            ignition_event_count += spread_new_cnt
            if terminated is not None:
                completion_reason = terminated
                completed = True
                break

        if not completed and boundary == CheckpointBoundary.POST_STEP and at_step == cfg.horizon_steps:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_COMPLETED,
                    step=current_state.step,
                    elapsed_minutes=current_state.elapsed_minutes,
                    metadata={"reason": completion_reason.value},
                )
            )
            completed = True

    prepared_pre = None
    next_step_idx = current_state.step
    if boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH:
        if completed:
            raise ValueError(
                f"Cannot capture STAGE1_PRE_DISPATCH at step {at_step}: simulation already "
                f"completed at step {current_state.step} ({completion_reason.value})."
            )
        elapsed_start = at_step * cfg.step_minutes
        if at_step > 0:
            prev_ign_accepted = sum(
                1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
            )
            current_state = _activate_scheduled_ignitions(
                step_idx=at_step,
                elapsed_min=elapsed_start,
                step_events=by_step.get(at_step, []),
                state=current_state,
                dataset=dataset,
                cfg=cfg,
                model_name=model.model_name,
                active_ids=active_ids,
                resolved_ignition_records=resolved_ignition_records,
                events_log=events_log,
            )
            now_ign_accepted = sum(
                1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
            )
            if now_ign_accepted > prev_ign_accepted:
                ignition_event_count += now_ign_accepted - prev_ign_accepted
                ever_ignited_mask |= current_state.cell_state == int(CellState.BURNING)

        prepared_pre = controller.prepare_pre_dispatch(
            current_state,
            step=at_step,
            elapsed_start=float(elapsed_start),
            dt_minutes=float(cfg.step_minutes),
            fuel_consumption_rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
        )
        next_step_idx = at_step

    return _build_checkpoint(
        boundary=boundary,
        dataset=dataset,
        sim_id=sim_id,
        scenario_id=ctx["scenario_id"],
        sc_obj=ctx["sc_obj"],
        cfg=cfg,
        steps_executed=steps_executed,
        next_step_index=next_step_idx,
        initial_state=initial_state,
        current_state=current_state,
        fuel_provenance=ctx["fuel_provenance"],
        ever_ignited_mask=ever_ignited_mask,
        ignition_event_count=ignition_event_count,
        model=model,
        controller=controller,
        prepared_pre_dispatch=prepared_pre,
        external_cutoff_grid=external_cutoff_grid,
        rng=rng,
        step_indexed_crn=step_indexed_crn,
        active_ids=active_ids,
        resolved_ignition_records=resolved_ignition_records,
        by_step=by_step,
        causal_mode=causal_mode,
        events_log=events_log,
        snapshots=snapshots,
        completed=completed,
        completion_reason=completion_reason,
        retain_history=retain_history,
        weather_missing_report=weather_missing_report,
        weather_resolution_summary=last_weather_summary,
    )


def _evaluate_rollout_asset_exposure(
    assets: Any | None,
    ever_ignited_mask: np.ndarray,
    grid: GridSpec,
) -> tuple[str, tuple[str, ...], int, float]:
    if assets is None:
        return ASSET_EXPOSURE_UNAVAILABLE, (), 0, 0.0
    from fireline.prediction.assets import rasterize_assets_to_grid

    rast = rasterize_assets_to_grid(assets, grid)
    exposed_ids: list[str] = []
    crit_sum = 0.0
    for rec in sorted(assets.records, key=lambda r: r.asset_id):
        fp_cells = rast.per_asset_footprints.get(rec.asset_id, ())
        buf_cells = rast.per_asset_buffers.get(rec.asset_id, ())
        eval_cells = buf_cells if buf_cells else fp_cells
        if any(bool(ever_ignited_mask[r, c]) for r, c in eval_cells):
            exposed_ids.append(rec.asset_id)
            crit_sum += float(rec.priority_criticality)
    return ASSET_EXPOSURE_EVALUATED, tuple(exposed_ids), len(exposed_ids), crit_sum


def run_simulation_from_checkpoint(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    rollout_steps: int | None = None,
    causal_only: bool = True,
    retain_history: bool = False,
    collect_snapshots: bool = False,
    collect_events: bool = False,
    override_dispatch_policy: Any | None = None,
    forced_first_step_plan: Any | None = None,
    assets: Any | None = None,
    step_indexed_crn: bool | None = None,
    rollout_seed: int | None = None,
    external_suppression_cutoff_minutes: np.ndarray | None = None,
    weather_timeline: WeatherTimeline | None = None,
) -> RolloutOutcome:
    """Resume an isolated branch from a frozen checkpoint without mutating parent state.

    By default ``causal_only=True`` strips any scheduled ignitions strictly after
    the checkpoint boundary so counterfactual rollouts cannot peek at unrevealed
    future events. Passing ``causal_only=False`` explicitly opts into non-causal
    hindsight execution watermarked ``ORACLE_HINDSIGHT_BOUND``.

    Passing ``rollout_seed`` overrides ONLY the step-indexed CRN seed for this
    rollout (requiring ``step_indexed_crn=True``) without mutating the checkpoint
    RNG state, ``checkpoint.config.seed``, or legacy simulation IDs.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}"
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != dataset grid {dataset.grid.shape}."
        )
    if forced_first_step_plan is not None:
        if checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
            raise ValueError(
                "forced_first_step_plan is only permitted on STAGE1_PRE_DISPATCH checkpoints "
                f"(got {checkpoint.boundary.value})."
            )
        if rollout_steps is not None and rollout_steps < 1:
            raise ValueError("forced_first_step_plan requires rollout_steps >= 1.")
    if rollout_steps is not None and rollout_steps < 0:
        raise ValueError(f"rollout_steps must be >= 0, got {rollout_steps}")

    if retain_history and not checkpoint.history_retained:
        raise ValueError(
            "Cannot run with retain_history=True from a checkpoint captured with "
            "retain_history=False."
        )

    cfg = checkpoint.config
    use_crn = checkpoint.step_indexed_crn if step_indexed_crn is None else bool(step_indexed_crn)
    effective_rollout_seed: int | None = None
    if rollout_seed is not None:
        if isinstance(rollout_seed, (bool, np.bool_)):
            raise TypeError(f"rollout_seed must be a non-negative int, not bool ({rollout_seed!r}).")
        if not isinstance(rollout_seed, (int, np.integer)):
            raise TypeError(f"rollout_seed must be a non-negative int, got {type(rollout_seed).__name__}.")
        effective_rollout_seed = int(rollout_seed)
        if effective_rollout_seed < 0:
            raise ValueError(f"rollout_seed must be >= 0, got {effective_rollout_seed}.")
        if not use_crn:
            raise ValueError(
                "rollout_seed requires step_indexed_crn=True (or checkpoint.step_indexed_crn=True)."
            )
    effective_causal_mode = (
        CausalMode.CAUSAL_ONLY if causal_only else CausalMode.ORACLE_HINDSIGHT_BOUND
    )

    # Restore isolated runtime clones (never mutating checkpoint or parent state).
    # When retain_history=False, controller starts with empty rollout-only events
    # regardless of collect_events so pre-checkpoint prefixes never leak into rollouts.
    model = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=retain_history,
        freeze_dynamic=False,
    )
    controller = (
        checkpoint.controller_snapshot.clone(
            retain_history=retain_history,
            dispatch_policy=override_dispatch_policy,
            freeze_buffers=False,
        )
        if checkpoint.controller_snapshot is not None
        else None
    )
    rng = checkpoint.restore_rng()

    ext_cut: np.ndarray | None = None
    if external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if ext_cut.shape != dataset.grid.shape:
            raise ValueError(
                f"external_suppression_cutoff_minutes shape {ext_cut.shape} != {dataset.grid.shape}."
            )
    elif checkpoint.external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(checkpoint.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)

    start_step = checkpoint.next_step_index
    start_elapsed = start_step * cfg.step_minutes
    end_step_limit = (
        checkpoint.original_horizon_steps
        if rollout_steps is None
        else min(checkpoint.original_horizon_steps, start_step + int(rollout_steps))
    )

    # Enforce causal boundary: strip unrevealed future ignitions under causal_only=True.
    raw_pending = checkpoint.pending_ignitions_dict()
    if causal_only:
        by_step: dict[int, list[IgnitionEvent]] = {}
    else:
        by_step = {
            s: evs
            for s, evs in raw_pending.items()
            if s >= start_step and s < checkpoint.original_horizon_steps
        }

    active_ids = list(checkpoint.active_ignition_ids)
    resolved_ignition_records = list(checkpoint.resolved_ignition_records)
    ever_ignited_mask = np.array(checkpoint.ever_ignited_mask, dtype=bool, copy=True)
    initial_ever_count = int(ever_ignited_mask.sum())
    ignition_event_count = int(checkpoint.ignition_event_count)

    events_log: list[SimulationEvent] | None = (
        [thaw_event(ev) for ev in checkpoint.simulation_events]
        if retain_history
        else ([] if collect_events else None)
    )
    snapshots: list[SimulationSnapshot] | None = (
        [thaw_snapshot(s) for s in checkpoint.snapshots]
        if retain_history
        else ([] if collect_snapshots else None)
    )
    cap_before = float(controller.total_capacity_consumed) if controller is not None else 0.0
    cons_before_kg = compute_fuel_mass_kg(checkpoint.current_state.fuel_consumed, dataset.grid)

    current_state = checkpoint.current_state
    completion_reason = checkpoint.completion_reason
    branch_steps_executed = 0

    if not checkpoint.completed:
        completion_reason = CompletionReason.HORIZON_REACHED
        for step_idx in range(start_step, end_step_limit):
            ws_resolved, _, missing_rep = _resolve_interval_weather(
                dataset,
                step_idx,
                cfg=cfg,
                model=model,
                weather_timeline_override=weather_timeline,
                decision_step=start_step,
                causal_only=causal_only,
            )
            if missing_rep is not None:
                completion_reason = CompletionReason.WEATHER_INPUT_EXHAUSTED
                if events_log is not None:
                    events_log.append(
                        SimulationEvent(
                            event_type=SimulationEventType.SIMULATION_TERMINATED,
                            step=current_state.step,
                            elapsed_minutes=current_state.elapsed_minutes,
                            metadata={
                                "reason": completion_reason.value,
                                "missing_report": missing_rep.to_dict(),
                            },
                        )
                    )
                break

            is_resume_stage1 = (
                step_idx == start_step
                and checkpoint.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
            )
            if is_resume_stage1:
                interval_start_state = current_state
                prep = checkpoint.prepared_pre_dispatch
                forced_here = forced_first_step_plan
                inc_prep_events = False
            elif step_idx == 0 and checkpoint.boundary == CheckpointBoundary.POST_STEP:
                interval_start_state = current_state
                prep = None
                forced_here = None
                inc_prep_events = True
            else:
                elapsed_start = step_idx * cfg.step_minutes
                prev_ign_accepted = sum(
                    1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
                )
                interval_start_state = _activate_scheduled_ignitions(
                    step_idx=step_idx,
                    elapsed_min=elapsed_start,
                    step_events=by_step.get(step_idx, []),
                    state=current_state,
                    dataset=dataset,
                    cfg=cfg,
                    model_name=model.model_name,
                    active_ids=active_ids,
                    resolved_ignition_records=resolved_ignition_records,
                    events_log=(events_log if events_log is not None else []),
                )
                now_ign_accepted = sum(
                    1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
                )
                if now_ign_accepted > prev_ign_accepted:
                    ignition_event_count += now_ign_accepted - prev_ign_accepted
                    ever_ignited_mask |= interval_start_state.cell_state == int(CellState.BURNING)
                prep = None
                forced_here = None
                inc_prep_events = True

            current_state, spread_new_cnt, terminated = _execute_single_interval(
                step_idx=step_idx,
                interval_start_state=interval_start_state,
                dataset=dataset,
                cfg=cfg,
                model=model,
                rng=rng,
                step_indexed_crn=use_crn,
                crn_seed=effective_rollout_seed,
                controller=controller,
                prepared_pre_dispatch=prep,
                forced_dispatch_plan=forced_here,
                weather_step_override=ws_resolved,
                include_prepared_events=inc_prep_events,
                external_cutoff_grid=ext_cut,
                active_ids=active_ids,
                ever_ignited_mask=ever_ignited_mask,
                events_log=events_log,
                snapshots=snapshots,
                sim_id=checkpoint.simulation_id,
                by_step=by_step,
            )
            ignition_event_count += spread_new_cnt
            branch_steps_executed += 1
            if terminated is not None:
                completion_reason = terminated
                break

        if (
            completion_reason == CompletionReason.HORIZON_REACHED
            and current_state.step == checkpoint.original_horizon_steps
            and events_log is not None
        ):
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_COMPLETED,
                    step=current_state.step,
                    elapsed_minutes=current_state.elapsed_minutes,
                    metadata={"reason": completion_reason.value},
                )
            )

    if (
        snapshots is not None
        and (retain_history or branch_steps_executed > 0)
        and (not snapshots or snapshots[-1].step != current_state.step)
    ):
        snapshots.append(
            _make_snapshot(
                checkpoint.simulation_id,
                current_state,
                dataset.grid,
                unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
            )
        )

    grid = dataset.grid
    cum_cons_kg = compute_fuel_mass_kg(current_state.fuel_consumed, grid)
    rem_kg = compute_fuel_mass_kg(current_state.fuel_remaining, grid)
    rollout_cons_kg = max(0.0, cum_cons_kg - cons_before_kg)
    within_tol, cons_err_kg, _, _ = evaluate_fuel_mass_conservation(
        checkpoint.initial_fuel_mass_kg, cum_cons_kg + rem_kg
    )
    unique_ign = int(ever_ignited_mask.sum())
    new_ign = max(0, unique_ign - initial_ever_count)

    cap_after = float(controller.total_capacity_consumed) if controller is not None else 0.0
    targets_sup = (
        int(controller.targets_suppressed_count)
        if controller is not None
        else int(current_state.suppressed_count)
    )
    asset_status, exp_ids, exp_cnt, exp_crit = _evaluate_rollout_asset_exposure(
        assets, ever_ignited_mask, grid
    )
    arrival_map = (
        model.get_arrival_time_minutes()
        if hasattr(model, "get_arrival_time_minutes")
        else None
    )
    spotting_enabled = bool(hasattr(model, "params") and getattr(model.params, "enable_spotting", False))
    crn_label = (
        "STEP_INDEXED_SEED_SEQUENCE_CRN"
        if use_crn
        else (
            "DETERMINISTIC_PHYSICS_NO_RNG"
            if (model.model_name == "reduced_order_physics_mtt" and not spotting_enabled)
            else "SEQUENTIAL_RNG_STATE_ONLY"
        )
    )

    return RolloutOutcome(
        simulation_id=checkpoint.simulation_id,
        scenario_id=checkpoint.scenario_id,
        spread_model_name=model.model_name,
        boundary_kind=checkpoint.boundary,
        causal_mode=effective_causal_mode,
        seed=checkpoint.seed,
        step_indexed_crn=use_crn,
        crn_mode_label=crn_label,
        agents_enabled=controller is not None,
        start_step=start_step,
        end_step=current_state.step,
        start_elapsed_minutes=start_elapsed,
        end_elapsed_minutes=current_state.elapsed_minutes,
        steps_executed=branch_steps_executed,
        completion_reason=completion_reason,
        initial_state=checkpoint.current_state,
        final_state=current_state,
        burning_cells=current_state.burning_count,
        burned_cells=current_state.burned_count,
        suppressed_cells=current_state.suppressed_count,
        unburned_cells=current_state.unburned_count,
        non_burnable_cells=current_state.non_burnable_count,
        final_burned_area_ha=float(current_state.burned_count) * grid.cell_area_ha,
        final_burning_area_ha=float(current_state.burning_count) * grid.cell_area_ha,
        suppressed_area_ha=float(current_state.suppressed_count) * grid.cell_area_ha,
        ever_ignited_mask=ever_ignited_mask,
        unique_ignited_cells_count=unique_ign,
        cumulative_ever_ignited_area_ha=float(unique_ign) * grid.cell_area_ha,
        rollout_new_ignited_cells_count=new_ign,
        rollout_new_ignited_area_ha=float(new_ign) * grid.cell_area_ha,
        ignition_event_count=ignition_event_count,
        global_initial_fuel_mass_kg=checkpoint.initial_fuel_mass_kg,
        cumulative_fuel_consumed_mass_kg=cum_cons_kg,
        cumulative_fuel_consumed_mass_tonnes=compute_fuel_mass_tonnes(cum_cons_kg),
        rollout_fuel_consumed_mass_kg=rollout_cons_kg,
        rollout_fuel_consumed_mass_tonnes=compute_fuel_mass_tonnes(rollout_cons_kg),
        fuel_remaining_mass_kg=rem_kg,
        fuel_mass_conservation_error_kg=cons_err_kg,
        fuel_mass_within_tolerance=within_tol,
        suppression_capacity_consumed_units=cap_after,
        rollout_capacity_consumed_units=max(0.0, cap_after - cap_before),
        targets_suppressed_count=targets_sup,
        asset_exposure_status=asset_status,
        exposed_asset_ids=exp_ids,
        exposed_assets_count=exp_cnt,
        exposed_asset_criticality_sum=exp_crit,
        arrival_time_minutes=arrival_map,
        final_agent_states=(dict(controller.states) if controller is not None else {}),
        snapshots=(tuple(snapshots) if snapshots is not None else None),
        simulation_events=(tuple(events_log) if events_log is not None else None),
        agent_events=(
            tuple(controller.events)
            if (controller is not None and (retain_history or collect_events))
            else None
        ),
        provenance_summary={
            "fuel_provenance_kind": checkpoint.fuel_provenance.kind.value,
            "causal_mode": effective_causal_mode.value,
            "boundary_kind": checkpoint.boundary.value,
            "crn_mode": crn_label,
            **(
                {
                    "rollout_seed": str(effective_rollout_seed),
                    "rollout_seed_override": "true",
                }
                if effective_rollout_seed is not None
                else {"rollout_seed_override": "false"}
            ),
        },
    )


def continue_simulation_from_checkpoint(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    override_dispatch_policy: Any | None = None,
    step_indexed_crn: bool | None = None,
    external_suppression_cutoff_minutes: np.ndarray | None = None,
    weather_timeline: WeatherTimeline | None = None,
) -> SimulationResult:
    """Continue a POST_STEP checkpoint to original horizon returning a full SimulationResult."""
    if checkpoint.boundary != CheckpointBoundary.POST_STEP:
        raise ValueError(
            "continue_simulation_from_checkpoint requires a POST_STEP checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if not checkpoint.history_retained:
        raise ValueError(
            "Cannot produce exact SimulationResult continuation from a checkpoint "
            "captured with retain_history=False."
        )
    if checkpoint.causal_mode == CausalMode.CAUSAL_ONLY and checkpoint.next_step_index < checkpoint.original_horizon_steps:
        # Allowed if caller deliberately created a causal POST_STEP checkpoint; pending ignitions empty.
        pass

    cfg = checkpoint.config
    use_crn = checkpoint.step_indexed_crn if step_indexed_crn is None else bool(step_indexed_crn)
    model = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=True,
        freeze_dynamic=False,
    )
    controller = (
        checkpoint.controller_snapshot.clone(
            retain_history=True,
            dispatch_policy=override_dispatch_policy,
            freeze_buffers=False,
        )
        if checkpoint.controller_snapshot is not None
        else None
    )
    rng = checkpoint.restore_rng()

    ext_cut: np.ndarray | None = None
    if external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if ext_cut.shape != dataset.grid.shape:
            raise ValueError(
                f"external_suppression_cutoff_minutes shape {ext_cut.shape} != {dataset.grid.shape}."
            )
    elif checkpoint.external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(checkpoint.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)

    by_step = checkpoint.pending_ignitions_dict()
    active_ids = list(checkpoint.active_ignition_ids)
    resolved_ignition_records = list(checkpoint.resolved_ignition_records)
    ever_ignited_mask = np.array(checkpoint.ever_ignited_mask, dtype=bool, copy=True)
    events_log = [thaw_event(ev) for ev in checkpoint.simulation_events]
    snapshots = [thaw_snapshot(s) for s in checkpoint.snapshots]

    current_state = checkpoint.current_state
    completion_reason = checkpoint.completion_reason
    steps_executed = checkpoint.steps_executed
    weather_missing_report: WeatherMissingReport | None = checkpoint.weather_missing_report

    if not checkpoint.completed:
        completion_reason = CompletionReason.HORIZON_REACHED
        for step_idx in range(checkpoint.next_step_index, checkpoint.original_horizon_steps):
            elapsed_start = step_idx * cfg.step_minutes
            ws_resolved, _, missing_rep = _resolve_interval_weather(
                dataset,
                step_idx,
                cfg=cfg,
                model=model,
                weather_timeline_override=weather_timeline,
            )
            if missing_rep is not None:
                weather_missing_report = missing_rep
                completion_reason = CompletionReason.WEATHER_INPUT_EXHAUSTED
                events_log.append(
                    SimulationEvent(
                        event_type=SimulationEventType.SIMULATION_TERMINATED,
                        step=current_state.step,
                        elapsed_minutes=current_state.elapsed_minutes,
                        metadata={
                            "reason": completion_reason.value,
                            "missing_report": missing_rep.to_dict(),
                        },
                    )
                )
                break

            steps_executed = step_idx + 1
            if step_idx == 0:
                interval_start_state = current_state
            else:
                prev_ign_len = len(active_ids)
                interval_start_state = _activate_scheduled_ignitions(
                    step_idx=step_idx,
                    elapsed_min=elapsed_start,
                    step_events=by_step.get(step_idx, []),
                    state=current_state,
                    dataset=dataset,
                    cfg=cfg,
                    model_name=model.model_name,
                    active_ids=active_ids,
                    resolved_ignition_records=resolved_ignition_records,
                    events_log=events_log,
                )
                if len(active_ids) > prev_ign_len:
                    ever_ignited_mask |= interval_start_state.cell_state == int(CellState.BURNING)

            current_state, _, terminated = _execute_single_interval(
                step_idx=step_idx,
                interval_start_state=interval_start_state,
                dataset=dataset,
                cfg=cfg,
                model=model,
                rng=rng,
                step_indexed_crn=use_crn,
                controller=controller,
                prepared_pre_dispatch=None,
                forced_dispatch_plan=None,
                weather_step_override=ws_resolved,
                include_prepared_events=True,
                external_cutoff_grid=ext_cut,
                active_ids=active_ids,
                ever_ignited_mask=ever_ignited_mask,
                events_log=events_log,
                snapshots=snapshots,
                sim_id=checkpoint.simulation_id,
                by_step=by_step,
            )
            if terminated is not None:
                completion_reason = terminated
                break

        if completion_reason == CompletionReason.HORIZON_REACHED:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_COMPLETED,
                    step=current_state.step,
                    elapsed_minutes=current_state.elapsed_minutes,
                    metadata={"reason": completion_reason.value},
                )
            )

    return _build_simulation_result(
        sim_id=checkpoint.simulation_id,
        dataset=dataset,
        scenario_id=checkpoint.scenario_id,
        cfg=cfg,
        model=model,
        fuel_provenance=checkpoint.fuel_provenance,
        initial_state=checkpoint.initial_state,
        current_state=current_state,
        snapshots=snapshots,
        events_log=events_log,
        resolved_ignition_records=resolved_ignition_records,
        steps_executed=steps_executed,
        completion_reason=completion_reason,
        agents_active=controller is not None,
        controller=controller,
        weather_missing_report=weather_missing_report,
    )


def prepare_stage1_checkpoint(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
) -> SimulationCheckpoint:
    """Advance a ``POST_STEP(k)`` checkpoint to ``STAGE1_PRE_DISPATCH(k)`` once.

    For ``k > 0``, activates scheduled ignitions at ``step = k`` (updating
    ``active_ignition_ids``, ``resolved_ignition_records``, and
    ``ever_ignited_mask``) and executes ``controller.prepare_pre_dispatch()``
    exactly once for interval ``[k*dt, (k+1)*dt)`` without mutating the parent
    checkpoint.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}"
        )
    if checkpoint.boundary != CheckpointBoundary.POST_STEP:
        raise ValueError(
            "prepare_stage1_checkpoint requires a POST_STEP checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.completed:
        raise ValueError(
            "Cannot prepare STAGE1_PRE_DISPATCH from a completed checkpoint "
            f"(step={checkpoint.next_step_index}, reason={checkpoint.completion_reason.value})."
        )
    cfg = checkpoint.config
    if checkpoint.next_step_index >= checkpoint.original_horizon_steps:
        raise ValueError(
            f"next_step_index ({checkpoint.next_step_index}) >= "
            f"original_horizon_steps ({checkpoint.original_horizon_steps})."
        )
    if checkpoint.controller_snapshot is None:
        raise ValueError("STAGE1_PRE_DISPATCH checkpoint requires agents to be enabled.")
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != dataset grid {dataset.grid.shape}."
        )

    retain_history = bool(checkpoint.history_retained)
    model = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=retain_history,
        freeze_dynamic=False,
    )
    controller = checkpoint.controller_snapshot.clone(
        retain_history=False,
        freeze_buffers=False,
    )
    if retain_history and checkpoint.controller_snapshot.logistics_manager is not None:
        controller.logistics_manager = checkpoint.controller_snapshot.logistics_manager.clone(
            freeze_buffers=False,
            retain_history=True,
        )
    rng = checkpoint.restore_rng()

    ext_cut = (
        np.array(checkpoint.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if checkpoint.external_suppression_cutoff_minutes is not None
        else None
    )
    by_step = checkpoint.pending_ignitions_dict()
    active_ids = list(checkpoint.active_ignition_ids)
    resolved_ignition_records = list(checkpoint.resolved_ignition_records)
    ever_ignited_mask = np.array(checkpoint.ever_ignited_mask, dtype=bool, copy=True)
    ignition_event_count = int(checkpoint.ignition_event_count)
    # Only accumulate delta events emitted during this preparation step; _build_checkpoint
    # structurally shares checkpoint's frozen prefix in O(1).
    events_log: list[SimulationEvent] = []
    snapshots: list[SimulationSnapshot] = []

    step_idx = checkpoint.next_step_index
    elapsed_start = step_idx * cfg.step_minutes
    current_state = checkpoint.current_state
    if step_idx > 0:
        prev_ign_accepted = sum(
            1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
        )
        current_state = _activate_scheduled_ignitions(
            step_idx=step_idx,
            elapsed_min=elapsed_start,
            step_events=by_step.get(step_idx, []),
            state=current_state,
            dataset=dataset,
            cfg=cfg,
            model_name=model.model_name,
            active_ids=active_ids,
            resolved_ignition_records=resolved_ignition_records,
            events_log=events_log,
        )
        now_ign_accepted = sum(
            1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
        )
        if now_ign_accepted > prev_ign_accepted:
            ignition_event_count += now_ign_accepted - prev_ign_accepted
            ever_ignited_mask |= current_state.cell_state == int(CellState.BURNING)

    prepared_pre = controller.prepare_pre_dispatch(
        current_state,
        step=step_idx,
        elapsed_start=float(elapsed_start),
        dt_minutes=float(cfg.step_minutes),
        fuel_consumption_rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
    )

    return _build_checkpoint(
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        dataset=dataset,
        sim_id=checkpoint.simulation_id,
        scenario_id=checkpoint.scenario_id,
        sc_obj=checkpoint.scenario_spec,
        cfg=cfg,
        steps_executed=checkpoint.steps_executed,
        next_step_index=step_idx,
        initial_state=checkpoint.initial_state,
        current_state=current_state,
        fuel_provenance=checkpoint.fuel_provenance,
        ever_ignited_mask=ever_ignited_mask,
        ignition_event_count=ignition_event_count,
        model=model,
        controller=controller,
        prepared_pre_dispatch=prepared_pre,
        external_cutoff_grid=ext_cut,
        rng=rng,
        step_indexed_crn=checkpoint.step_indexed_crn,
        active_ids=active_ids,
        resolved_ignition_records=resolved_ignition_records,
        by_step=by_step,
        causal_mode=checkpoint.causal_mode,
        events_log=events_log,
        snapshots=snapshots,
        completed=False,
        completion_reason=checkpoint.completion_reason,
        retain_history=retain_history,
        base_checkpoint=checkpoint,
    )


def advance_checkpoint_one_step(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    forced_dispatch_plan: Any | None = None,
    forced_logistics_plan: Any | None = None,
    override_dispatch_policy: Any | None = None,
    external_suppression_cutoff_minutes: np.ndarray | None = None,
    weather_timeline: WeatherTimeline | None = None,
) -> SimulationCheckpoint:
    """Advance an uncompleted checkpoint by exactly one interval ``k -> k + 1``.

    Accepts either a ``STAGE1_PRE_DISPATCH(k)`` checkpoint (executing Stage-1
    dispatch through Stage-7 without repeating ignition activation or
    pre-dispatch cleanup) or a ``POST_STEP(k)`` checkpoint (running step-``k``
    ignition activation and pre-dispatch preparation first when agents are
    enabled), returning a new frozen ``POST_STEP(k + 1)`` checkpoint without
    mutating the input checkpoint.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}"
        )
    if checkpoint.completed:
        raise ValueError(
            "Cannot advance a completed checkpoint "
            f"(step={checkpoint.next_step_index}, reason={checkpoint.completion_reason.value})."
        )
    cfg = checkpoint.config
    if checkpoint.next_step_index >= checkpoint.original_horizon_steps:
        raise ValueError(
            f"next_step_index ({checkpoint.next_step_index}) >= "
            f"original_horizon_steps ({checkpoint.original_horizon_steps})."
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != dataset grid {dataset.grid.shape}."
        )
    if forced_dispatch_plan is not None and checkpoint.controller_snapshot is None:
        raise ValueError("forced_dispatch_plan requires agents to be enabled.")

    # Resolve interval weather BEFORE prepare_stage1_checkpoint so a weather pause at
    # POST_STEP(k) never triggers Stage-0/1 mutations (scheduled ignitions, agent prep).
    pre_model = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=False,
        freeze_dynamic=False,
    )
    ws_resolved, res_w, missing_rep = _resolve_interval_weather(
        dataset,
        checkpoint.next_step_index,
        cfg=cfg,
        model=pre_model,
        weather_timeline_override=weather_timeline,
    )
    if missing_rep is not None:
        retain_history_pause = bool(checkpoint.history_retained)
        pause_events: list[SimulationEvent] | None = [] if retain_history_pause else None
        if pause_events is not None:
            pause_events.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_TERMINATED,
                    step=checkpoint.current_state.step,
                    elapsed_minutes=checkpoint.current_state.elapsed_minutes,
                    metadata={
                        "reason": CompletionReason.WEATHER_INPUT_EXHAUSTED.value,
                        "missing_report": missing_rep.to_dict(),
                    },
                )
            )
        pause_snapshots: tuple[SimulationSnapshot, ...] = ()
        pause_cut: np.ndarray | None = None
        if external_suppression_cutoff_minutes is not None:
            pause_cut = np.array(
                external_suppression_cutoff_minutes, dtype=np.float64, copy=True
            )
            if pause_cut.shape != dataset.grid.shape:
                raise ValueError(
                    f"external_suppression_cutoff_minutes shape {pause_cut.shape} != {dataset.grid.shape}."
                )
        elif checkpoint.external_suppression_cutoff_minutes is not None:
            pause_cut = np.array(
                checkpoint.external_suppression_cutoff_minutes, dtype=np.float64, copy=True
            )
        if checkpoint.controller_snapshot is not None:
            pause_ctrl = checkpoint.controller_snapshot.clone(
                retain_history=False,
                dispatch_policy=override_dispatch_policy,
                freeze_buffers=False,
            )
            if retain_history_pause and checkpoint.controller_snapshot.logistics_manager is not None:
                pause_ctrl.logistics_manager = checkpoint.controller_snapshot.logistics_manager.clone(
                    freeze_buffers=False,
                    retain_history=True,
                )
        else:
            pause_ctrl = None
        return _build_checkpoint(
            boundary=CheckpointBoundary.POST_STEP,
            dataset=dataset,
            sim_id=checkpoint.simulation_id,
            scenario_id=checkpoint.scenario_id,
            sc_obj=checkpoint.scenario_spec,
            cfg=cfg,
            steps_executed=checkpoint.steps_executed,
            next_step_index=checkpoint.next_step_index,
            initial_state=checkpoint.initial_state,
            current_state=checkpoint.current_state,
            fuel_provenance=checkpoint.fuel_provenance,
            ever_ignited_mask=np.array(checkpoint.ever_ignited_mask, dtype=bool, copy=True),
            ignition_event_count=int(checkpoint.ignition_event_count),
            model=pre_model,
            controller=pause_ctrl,
            prepared_pre_dispatch=None,
            external_cutoff_grid=pause_cut,
            rng=checkpoint.restore_rng(),
            step_indexed_crn=checkpoint.step_indexed_crn,
            active_ids=checkpoint.active_ignition_ids,
            resolved_ignition_records=checkpoint.resolved_ignition_records,
            by_step=checkpoint.pending_ignitions_dict(),
            causal_mode=checkpoint.causal_mode,
            events_log=(pause_events if pause_events is not None else ()),
            snapshots=pause_snapshots,
            completed=True,
            completion_reason=CompletionReason.WEATHER_INPUT_EXHAUSTED,
            retain_history=retain_history_pause,
            weather_missing_report=missing_rep,
            weather_resolution_summary=(res_w.to_dict() if res_w is not None else None),
            base_checkpoint=checkpoint,
        )

    if checkpoint.boundary == CheckpointBoundary.POST_STEP and checkpoint.controller_snapshot is not None:
        working = prepare_stage1_checkpoint(checkpoint, dataset)
    else:
        working = checkpoint

    retain_history = bool(working.history_retained)
    model = _clone_spread_model_for_checkpoint(
        working.spread_model_snapshot,
        retain_history=retain_history,
        freeze_dynamic=False,
    )
    if working.controller_snapshot is not None:
        controller = working.controller_snapshot.clone(
            retain_history=False,
            dispatch_policy=override_dispatch_policy,
            freeze_buffers=False,
        )
        if retain_history and working.controller_snapshot.logistics_manager is not None:
            controller.logistics_manager = working.controller_snapshot.logistics_manager.clone(
                freeze_buffers=False,
                retain_history=True,
            )
    else:
        controller = None
    rng = working.restore_rng()

    ext_cut: np.ndarray | None = None
    if external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(external_suppression_cutoff_minutes, dtype=np.float64, copy=True)
        if ext_cut.shape != dataset.grid.shape:
            raise ValueError(
                f"external_suppression_cutoff_minutes shape {ext_cut.shape} != {dataset.grid.shape}."
            )
    elif working.external_suppression_cutoff_minutes is not None:
        ext_cut = np.array(working.external_suppression_cutoff_minutes, dtype=np.float64, copy=True)

    by_step = working.pending_ignitions_dict()
    active_ids = list(working.active_ignition_ids)
    resolved_ignition_records = list(working.resolved_ignition_records)
    ever_ignited_mask = np.array(working.ever_ignited_mask, dtype=bool, copy=True)
    ignition_event_count = int(working.ignition_event_count)

    events_log: list[SimulationEvent] | None = [] if retain_history else None
    snapshots: list[SimulationSnapshot] | None = [] if retain_history else None

    step_idx = working.next_step_index
    interval_start_state = working.current_state
    if working.boundary == CheckpointBoundary.POST_STEP and step_idx > 0:
        elapsed_start = step_idx * cfg.step_minutes
        prev_ign_accepted = sum(
            1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
        )
        interval_start_state = _activate_scheduled_ignitions(
            step_idx=step_idx,
            elapsed_min=elapsed_start,
            step_events=by_step.get(step_idx, []),
            state=interval_start_state,
            dataset=dataset,
            cfg=cfg,
            model_name=model.model_name,
            active_ids=active_ids,
            resolved_ignition_records=resolved_ignition_records,
            events_log=(events_log if events_log is not None else []),
        )
        now_ign_accepted = sum(
            1 for r in resolved_ignition_records if r.status == IgnitionStatus.ACCEPTED
        )
        if now_ign_accepted > prev_ign_accepted:
            ignition_event_count += now_ign_accepted - prev_ign_accepted
            ever_ignited_mask |= interval_start_state.cell_state == int(CellState.BURNING)

    next_state, spread_new_cnt, terminated = _execute_single_interval(
        step_idx=step_idx,
        interval_start_state=interval_start_state,
        dataset=dataset,
        cfg=cfg,
        model=model,
        rng=rng,
        step_indexed_crn=working.step_indexed_crn,
        controller=controller,
        prepared_pre_dispatch=working.prepared_pre_dispatch,
        forced_dispatch_plan=forced_dispatch_plan,
        forced_logistics_plan=forced_logistics_plan,
        weather_step_override=ws_resolved,
        include_prepared_events=False,
        external_cutoff_grid=ext_cut,
        active_ids=active_ids,
        ever_ignited_mask=ever_ignited_mask,
        events_log=events_log,
        snapshots=snapshots,
        sim_id=working.simulation_id,
        by_step=by_step,
    )
    ignition_event_count += spread_new_cnt
    steps_executed = working.steps_executed + 1

    completed = False
    completion_reason = CompletionReason.HORIZON_REACHED
    if terminated is not None:
        completion_reason = terminated
        completed = True
    elif next_state.step == cfg.horizon_steps:
        completed = True
        if events_log is not None:
            events_log.append(
                SimulationEvent(
                    event_type=SimulationEventType.SIMULATION_COMPLETED,
                    step=next_state.step,
                    elapsed_minutes=next_state.elapsed_minutes,
                    metadata={"reason": completion_reason.value},
                )
            )

    return _build_checkpoint(
        boundary=CheckpointBoundary.POST_STEP,
        dataset=dataset,
        sim_id=working.simulation_id,
        scenario_id=working.scenario_id,
        sc_obj=working.scenario_spec,
        cfg=cfg,
        steps_executed=steps_executed,
        next_step_index=next_state.step,
        initial_state=working.initial_state,
        current_state=next_state,
        fuel_provenance=working.fuel_provenance,
        ever_ignited_mask=ever_ignited_mask,
        ignition_event_count=ignition_event_count,
        model=model,
        controller=controller,
        prepared_pre_dispatch=None,
        external_cutoff_grid=ext_cut,
        rng=rng,
        step_indexed_crn=working.step_indexed_crn,
        active_ids=active_ids,
        resolved_ignition_records=resolved_ignition_records,
        by_step=by_step,
        causal_mode=working.causal_mode,
        events_log=(events_log if events_log is not None else ()),
        snapshots=(snapshots if snapshots is not None else ()),
        completed=completed,
        completion_reason=completion_reason,
        retain_history=retain_history,
        weather_missing_report=None,
        weather_resolution_summary=(res_w.to_dict() if res_w is not None else None),
        base_checkpoint=working,
    )


def project_causal_decision_checkpoint(
    checkpoint: SimulationCheckpoint,
) -> SimulationCheckpoint:
    """Return an isolated ``CAUSAL_ONLY`` decision view of a ``STAGE1_PRE_DISPATCH`` checkpoint.

    Strips ``pending_ignitions_by_step``, ``scenario_spec``, and event/snapshot
    history so downstream candidate generation and counterfactual evaluation
    cannot observe unrevealed future ignitions or historical rollout prefixes,
    while preserving full current physical, agent, and pre-dispatch state.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}"
        )
    if checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
        raise ValueError(
            "project_causal_decision_checkpoint requires a STAGE1_PRE_DISPATCH checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.completed:
        raise ValueError("Cannot project a completed checkpoint for decision optimization.")

    model_snap = _clone_spread_model_for_checkpoint(
        checkpoint.spread_model_snapshot,
        retain_history=False,
        freeze_dynamic=True,
    )
    ctrl_snap = (
        checkpoint.controller_snapshot.clone(
            retain_history=False,
            freeze_buffers=True,
        )
        if checkpoint.controller_snapshot is not None
        else None
    )
    # Preserve only strictly causal, already-realized ignition/spotting events (step <= next_step_index)
    # so downstream demand, task, and adaptive triggers can detect SPOT_IGNITION / IGNITION_ACCEPTED
    # without retaining bulky history buffers or leaking future scheduled ignitions.
    _CAUSAL_EVENT_TYPES = frozenset({
        SimulationEventType.SPOT_IGNITION,
        SimulationEventType.IGNITION_ACCEPTED,
        SimulationEventType.IGNITION_REJECTED,
    })
    causal_sim_events = tuple(
        ev
        for ev in checkpoint.simulation_events
        if int(ev.step) <= int(checkpoint.next_step_index)
        and ev.event_type in _CAUSAL_EVENT_TYPES
    )
    return SimulationCheckpoint(
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        simulation_id=checkpoint.simulation_id,
        dataset_name=checkpoint.dataset_name,
        scenario_id=checkpoint.scenario_id,
        scenario_spec=None,
        scenario_overrides=dict(checkpoint.scenario_overrides),
        config=checkpoint.config,
        original_horizon_steps=checkpoint.original_horizon_steps,
        steps_executed=checkpoint.steps_executed,
        next_step_index=checkpoint.next_step_index,
        initial_state=checkpoint.initial_state,
        current_state=checkpoint.current_state,
        fuel_provenance=checkpoint.fuel_provenance,
        ever_ignited_mask=checkpoint.ever_ignited_mask,
        ignition_event_count=checkpoint.ignition_event_count,
        spread_model_snapshot=model_snap,
        controller_snapshot=ctrl_snap,
        prepared_pre_dispatch=checkpoint.prepared_pre_dispatch,
        external_suppression_cutoff_minutes=checkpoint.external_suppression_cutoff_minutes,
        rng_bit_generator_type=checkpoint.rng_bit_generator_type,
        rng_state=dict(checkpoint.rng_state),
        seed=checkpoint.seed,
        step_indexed_crn=checkpoint.step_indexed_crn,
        active_ignition_ids=checkpoint.active_ignition_ids,
        resolved_ignition_records=checkpoint.resolved_ignition_records,
        pending_ignitions_by_step=(),
        causal_mode=CausalMode.CAUSAL_ONLY,
        simulation_events=causal_sim_events,
        agent_events=(),
        snapshots=(),
        completed=False,
        completion_reason=checkpoint.completion_reason,
        history_retained=False,
        total_capacity_consumed_units=checkpoint.total_capacity_consumed_units,
        targets_suppressed_count=checkpoint.targets_suppressed_count,
        initial_fuel_mass_kg=checkpoint.initial_fuel_mass_kg,
        current_consumed_mass_kg=checkpoint.current_consumed_mass_kg,
        current_remaining_mass_kg=checkpoint.current_remaining_mass_kg,
        checkpoint_digest="",
    )

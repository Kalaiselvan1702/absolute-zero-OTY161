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
from fireline.simulation.spread_base import SpreadEnvironment, SpreadModel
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
) -> str:
    if config.simulation_id:
        return config.simulation_id
    agent_tag = "|agents_v1" if agents_active else ""
    payload = (
        f"{dataset_name}|{scenario_id}|{config.seed}|{config.horizon_steps}|"
        f"{config.step_minutes}|{config.fuel_policy.value}|{config.ignition_policy.value}|"
        f"{spread_model_name}|interval_start_v2{agent_tag}"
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
        return out

    def to_json_summary(self) -> str:
        return json.dumps(self.summary(), indent=2)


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
) -> SimulationResult:
    """Execute a deterministic simulation with optional multi-agent firefighting."""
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

    current_state = initial_state
    completion_reason = CompletionReason.HORIZON_REACHED
    steps_executed = 0

    # Pre-check early stop when step 0 has zero active fires and no future ignitions exist.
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
            elapsed_end = (step_idx + 1) * cfg.step_minutes
            steps_executed = step_idx + 1

            # 1. Start-of-interval scheduled ignitions (step 0 already active in initial_state).
            if step_idx == 0:
                interval_start_state = current_state
            else:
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

            # Stages 1-4 (when agents enabled): dispatch, movement, suppression effort & event times.
            pre_out = None
            suppression_cutoff_grid: np.ndarray | None = (
                external_cutoff_grid.copy() if external_cutoff_grid is not None else None
            )
            if controller is not None:
                pre_out = controller.step_pre_spread(
                    interval_start_state,
                    step=step_idx,
                    elapsed_start=float(elapsed_start),
                    dt_minutes=float(cfg.step_minutes),
                    fuel_consumption_rate_kg_m2_per_min=cfg.fuel_consumption_rate_kg_m2_per_min,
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
            weather_step = None
            if (
                dataset.weather is not None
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
            proposal = model.propose_spread(interval_start_state, env, rng)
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

            # 5. Deterministic row-major event logging at interval end boundary.
            ign_rows, ign_cols = np.nonzero(spread_ignited)
            for r, c in zip(ign_rows.tolist(), ign_cols.tolist()):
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

            current_state = next_state

            if (step_idx + 1) % cfg.snapshot_interval == 0:
                snapshots.append(
                    _make_snapshot(
                        sim_id,
                        current_state,
                        dataset.grid,
                        unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
                    )
                )

            has_future_ignitions = any(s > step_idx for s in by_step)
            has_persisting_fronts = (
                bool(model.has_active_fronts(current_state))
                if hasattr(model, "has_active_fronts")
                else False
            )
            if (
                cfg.early_stop
                and current_state.burning_count == 0
                and not has_future_ignitions
                and not has_persisting_fronts
            ):
                completion_reason = CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
                events_log.append(
                    SimulationEvent(
                        event_type=SimulationEventType.SIMULATION_TERMINATED,
                        step=current_state.step,
                        elapsed_minutes=current_state.elapsed_minutes,
                        metadata={"reason": completion_reason.value},
                    )
                )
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

    if snapshots[-1].step != current_state.step:
        snapshots.append(
            _make_snapshot(
                sim_id,
                current_state,
                dataset.grid,
                unit_snapshots=(controller.unit_snapshots() if controller is not None else ()),
            )
        )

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
    )

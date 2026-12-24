"""Bounded operational horizon extension, weather-pause resume, and continuation orchestration.

Reuses the authoritative simulation kernel (`engine.py`), immutable checkpoint
boundaries (`checkpoint.py`), weather-continuity resolver (`weather_continuity.py`),
and adaptive rolling-horizon/extinction coordinator (`rolling_horizon.py`,
`extinction_coordinator.py`) without duplicating spread, agent, or logistics logic.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.scenarios import ScenarioSpec
from fireline.contracts.weather_continuity import (
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherCoverageSummary,
    WeatherMissingReport,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    resolve_weather_for_step,
    summarize_weather_coverage,
    weather_timeline_from_dataset,
)
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.extinction_coordinator import (
    CoordinatorStepContext,
    classify_incident_terminal_status,
)
from fireline.optimization.rolling_horizon import (
    RollingHorizonConfig,
    RollingHorizonResult,
    run_rolling_horizon,
)
from fireline.prediction.assets import AssetDataset
from fireline.simulation.checkpoint import (
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
)
from fireline.simulation.engine import (
    SimulationResult,
    _model_has_explicit_estimated_wind,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
)
from fireline.simulation.events import CompletionReason
from fireline.simulation.ignitions import IgnitionEvent, validate_unique_ignition_ids
from fireline.simulation.spread_base import SpreadModel
from fireline.simulation.state import (
    HARD_MAX_OPERATIONAL_HORIZON_STEPS,
    SimulationConfig,
)


def _require_int_in_range(
    value: Any,
    name: str,
    *,
    min_val: int,
    max_val: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < min_val or value > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {value}.")
    return int(value)


@dataclass(frozen=True)
class OperationalHorizonConfig:
    """Bounded operational horizon & weather-continuation policy configuration."""

    initial_horizon_steps: int = 72
    max_operational_horizon_steps: int = 288
    continuation_policy: WeatherContinuationPolicy = (
        WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
    )
    synthetic_config: SyntheticWeatherConfig | None = None
    require_wind: bool = True
    require_humidity: bool = False
    require_temperature: bool = False

    def __post_init__(self) -> None:
        max_h = _require_int_in_range(
            self.max_operational_horizon_steps,
            "max_operational_horizon_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )
        init_h = _require_int_in_range(
            self.initial_horizon_steps,
            "initial_horizon_steps",
            min_val=1,
            max_val=max_h,
        )
        object.__setattr__(self, "max_operational_horizon_steps", max_h)
        object.__setattr__(self, "initial_horizon_steps", init_h)

        if not isinstance(self.continuation_policy, WeatherContinuationPolicy):
            object.__setattr__(
                self,
                "continuation_policy",
                WeatherContinuationPolicy(self.continuation_policy),
            )
        if self.synthetic_config is not None and not isinstance(
            self.synthetic_config, SyntheticWeatherConfig
        ):
            raise TypeError(
                "synthetic_config must be SyntheticWeatherConfig or None, "
                f"got {type(self.synthetic_config).__name__}."
            )
        for fname, fval in (
            ("require_wind", self.require_wind),
            ("require_humidity", self.require_humidity),
            ("require_temperature", self.require_temperature),
        ):
            if not isinstance(fval, bool):
                raise TypeError(f"{fname} must be bool, got {type(fval).__name__}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_horizon_steps": int(self.initial_horizon_steps),
            "max_operational_horizon_steps": int(self.max_operational_horizon_steps),
            "continuation_policy": self.continuation_policy.value,
            "synthetic_seed": (
                int(self.synthetic_config.seed)
                if self.synthetic_config is not None
                else None
            ),
            "require_wind": bool(self.require_wind),
            "require_humidity": bool(self.require_humidity),
            "require_temperature": bool(self.require_temperature),
        }


@dataclass(frozen=True)
class HorizonExtensionRecord:
    """Immutable audit record of one bounded operational horizon extension."""

    at_step: int
    previous_horizon_steps: int
    new_horizon_steps: int
    max_operational_horizon_steps: int
    previous_completion_reason: CompletionReason
    reason: str = "OPERATIONAL_HORIZON_EXTENDED"
    additional_ignitions_count: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.at_step, bool) or self.at_step < 0:
            raise ValueError(f"at_step must be >= 0, got {self.at_step!r}.")
        if (
            isinstance(self.new_horizon_steps, bool)
            or self.new_horizon_steps < self.previous_horizon_steps
        ):
            raise ValueError(
                f"new_horizon_steps ({self.new_horizon_steps}) must be >= "
                f"previous_horizon_steps ({self.previous_horizon_steps})."
            )
        if not isinstance(self.previous_completion_reason, CompletionReason):
            raise TypeError("previous_completion_reason must be CompletionReason.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "at_step": int(self.at_step),
            "previous_horizon_steps": int(self.previous_horizon_steps),
            "new_horizon_steps": int(self.new_horizon_steps),
            "max_operational_horizon_steps": int(self.max_operational_horizon_steps),
            "previous_completion_reason": self.previous_completion_reason.value,
            "reason": self.reason,
            "additional_ignitions_count": int(self.additional_ignitions_count),
        }


@dataclass(frozen=True)
class OperationalHorizonResult:
    """Immutable bundle returned by `run_operational_horizon`."""

    checkpoint: SimulationCheckpoint
    simulation_result: SimulationResult | None
    rolling_horizon_result: RollingHorizonResult | None
    coordinator_context: CoordinatorStepContext | None
    initial_step: int
    final_step: int
    requested_horizon_steps: int
    effective_max_horizon_steps: int
    steps_executed_in_call: int
    completed: bool
    completion_reason: CompletionReason
    resumable: bool
    pause_reason: str | None
    terminal_status: IncidentTerminalStatus
    terminal_reason_detail: str
    extinction_verified: bool
    weather_continuation_policy_used: WeatherContinuationPolicy
    weather_coverage_summary: WeatherCoverageSummary | None = None
    missing_weather_report: WeatherMissingReport | None = None
    weather_resolution_summary: tuple[Mapping[str, Any], ...] = ()
    extension_history: tuple[HorizonExtensionRecord, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "weather_resolution_summary",
            tuple(dict(r) for r in self.weather_resolution_summary),
        )
        object.__setattr__(self, "extension_history", tuple(self.extension_history))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "simulation_id": self.checkpoint.simulation_id,
            "dataset_name": self.checkpoint.dataset_name,
            "scenario_id": self.checkpoint.scenario_id,
            "initial_step": int(self.initial_step),
            "final_step": int(self.final_step),
            "requested_horizon_steps": int(self.requested_horizon_steps),
            "effective_max_horizon_steps": int(self.effective_max_horizon_steps),
            "steps_executed_in_call": int(self.steps_executed_in_call),
            "completed": bool(self.completed),
            "completion_reason": self.completion_reason.value,
            "resumable": bool(self.resumable),
            "pause_reason": self.pause_reason,
            "terminal_status": self.terminal_status.value,
            "terminal_reason_detail": self.terminal_reason_detail,
            "extinction_verified": bool(self.extinction_verified),
            "weather_continuation_policy_used": self.weather_continuation_policy_used.value,
            "weather_coverage": (
                self.weather_coverage_summary.to_dict()
                if self.weather_coverage_summary is not None
                else None
            ),
            "missing_weather_report": (
                self.missing_weather_report.to_dict()
                if self.missing_weather_report is not None
                else None
            ),
            "extension_history": [rec.to_dict() for rec in self.extension_history],
            "warnings": list(self.warnings),
            "checkpoint_digest": self.checkpoint.checkpoint_digest,
        }


def _checkpoint_has_remaining_fire_or_ignitions(
    checkpoint: SimulationCheckpoint,
    *,
    additional_ignitions: Sequence[IgnitionEvent] = (),
) -> bool:
    if checkpoint.current_state.burning_count > 0:
        return True
    model = checkpoint.spread_model_snapshot
    if hasattr(model, "has_active_fronts") and bool(model.has_active_fronts(checkpoint.current_state)):
        return True
    if any(s >= checkpoint.next_step_index for s in checkpoint.pending_ignitions_dict()):
        return True
    return any(int(ev.step) >= checkpoint.next_step_index for ev in additional_ignitions)


def extend_checkpoint_horizon(
    checkpoint: SimulationCheckpoint,
    *,
    new_horizon_steps: int | None = None,
    additional_steps: int | None = None,
    max_operational_horizon_steps: int | None = None,
    additional_ignitions: Sequence[IgnitionEvent] = (),
) -> SimulationCheckpoint:
    """Extend the bounded horizon of a `POST_STEP` checkpoint preserving all §7 state.

    Preserves cell states, fuel arrays, suppression effort, spread-model and
    spotting state, RNG state, pending ignitions, controller/unit states,
    water/cooldown/recovery, and depot/water-source/route/mobilisation logistics.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    if checkpoint.boundary != CheckpointBoundary.POST_STEP:
        raise ValueError(
            "extend_checkpoint_horizon requires a POST_STEP checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.causal_mode == CausalMode.CAUSAL_ONLY:
        raise ValueError(
            "Cannot extend a CAUSAL_ONLY checkpoint whose pending_ignitions_by_step "
            "and scenario_spec have been stripped; extend the factual POST_STEP checkpoint."
        )

    if new_horizon_steps is None and additional_steps is None:
        raise ValueError("Provide either new_horizon_steps or additional_steps.")
    if additional_steps is not None:
        add_int = _require_int_in_range(
            additional_steps,
            "additional_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )
        computed_horizon = int(checkpoint.original_horizon_steps) + add_int
        if new_horizon_steps is not None:
            req_int = _require_int_in_range(
                new_horizon_steps,
                "new_horizon_steps",
                min_val=1,
                max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
            )
            if req_int != computed_horizon:
                raise ValueError(
                    f"Conflicting new_horizon_steps ({req_int}) and "
                    f"original_horizon_steps + additional_steps ({computed_horizon})."
                )
        target_horizon = computed_horizon
    else:
        target_horizon = _require_int_in_range(
            new_horizon_steps,
            "new_horizon_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )

    eff_max = (
        int(checkpoint.config.max_operational_horizon_steps)
        if max_operational_horizon_steps is None
        else _require_int_in_range(
            max_operational_horizon_steps,
            "max_operational_horizon_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )
    )
    if target_horizon < checkpoint.original_horizon_steps:
        raise ValueError(
            f"new_horizon_steps ({target_horizon}) cannot be less than "
            f"current original_horizon_steps ({checkpoint.original_horizon_steps})."
        )
    if target_horizon < checkpoint.next_step_index:
        raise ValueError(
            f"new_horizon_steps ({target_horizon}) cannot be less than "
            f"next_step_index ({checkpoint.next_step_index})."
        )
    if target_horizon > eff_max:
        raise ValueError(
            f"new_horizon_steps ({target_horizon}) exceeds bounded "
            f"max_operational_horizon_steps ({eff_max})."
        )

    if (
        checkpoint.completed
        and checkpoint.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE
        and not _checkpoint_has_remaining_fire_or_ignitions(
            checkpoint, additional_ignitions=additional_ignitions
        )
    ):
        raise ValueError(
            "Cannot extend horizon of an EXTINGUISHED_NO_ACTIVE_FIRE checkpoint "
            "with zero active fire, zero persisting fronts, and zero future ignitions."
        )

    pending_dict = checkpoint.pending_ignitions_dict()
    if additional_ignitions:
        existing_events: list[IgnitionEvent] = [
            *checkpoint.resolved_ignition_records,
            *(ev for evs in pending_dict.values() for ev in evs),
            *additional_ignitions,
        ]
        validate_unique_ignition_ids(existing_events)
        for ev in additional_ignitions:
            if not (checkpoint.next_step_index <= int(ev.step) < target_horizon):
                raise ValueError(
                    f"Additional ignition {ev.event_id!r} step {ev.step} must lie in "
                    f"[{checkpoint.next_step_index}, {target_horizon})."
                )
            pending_dict.setdefault(int(ev.step), []).append(ev)

    pending_items = tuple(
        (int(s), tuple(sorted(evs, key=lambda e: (e.event_id, e.row, e.col))))
        for s, evs in sorted(pending_dict.items())
    )

    new_cfg = replace(
        checkpoint.config,
        horizon_steps=target_horizon,
        max_operational_horizon_steps=eff_max,
    )
    new_current_state = replace(checkpoint.current_state, config=new_cfg)

    return SimulationCheckpoint(
        boundary=CheckpointBoundary.POST_STEP,
        simulation_id=checkpoint.simulation_id,
        dataset_name=checkpoint.dataset_name,
        scenario_id=checkpoint.scenario_id,
        scenario_spec=checkpoint.scenario_spec,
        scenario_overrides=checkpoint.scenario_overrides,
        config=new_cfg,
        original_horizon_steps=target_horizon,
        steps_executed=checkpoint.steps_executed,
        next_step_index=checkpoint.next_step_index,
        initial_state=checkpoint.initial_state,
        current_state=new_current_state,
        fuel_provenance=checkpoint.fuel_provenance,
        ever_ignited_mask=checkpoint.ever_ignited_mask,
        ignition_event_count=checkpoint.ignition_event_count,
        spread_model_snapshot=checkpoint.spread_model_snapshot,
        controller_snapshot=checkpoint.controller_snapshot,
        prepared_pre_dispatch=None,
        external_suppression_cutoff_minutes=checkpoint.external_suppression_cutoff_minutes,
        rng_bit_generator_type=checkpoint.rng_bit_generator_type,
        rng_state=checkpoint.rng_state,
        seed=checkpoint.seed,
        step_indexed_crn=checkpoint.step_indexed_crn,
        active_ignition_ids=checkpoint.active_ignition_ids,
        resolved_ignition_records=checkpoint.resolved_ignition_records,
        pending_ignitions_by_step=pending_items,
        causal_mode=checkpoint.causal_mode,
        simulation_events=checkpoint.simulation_events,
        agent_events=checkpoint.agent_events,
        snapshots=checkpoint.snapshots,
        completed=False,
        completion_reason=CompletionReason.HORIZON_REACHED,
        history_retained=checkpoint.history_retained,
        total_capacity_consumed_units=checkpoint.total_capacity_consumed_units,
        targets_suppressed_count=checkpoint.targets_suppressed_count,
        initial_fuel_mass_kg=checkpoint.initial_fuel_mass_kg,
        current_consumed_mass_kg=checkpoint.current_consumed_mass_kg,
        current_remaining_mass_kg=checkpoint.current_remaining_mass_kg,
        checkpoint_digest="",
        weather_missing_report=None,
        weather_resolution_summary=checkpoint.weather_resolution_summary,
    )


def resume_weather_paused_checkpoint(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    weather_timeline: WeatherTimeline,
    new_horizon_steps: int | None = None,
    max_operational_horizon_steps: int | None = None,
) -> SimulationCheckpoint:
    """Validate available weather at `checkpoint.next_step_index` and unpause `POST_STEP(k)`."""
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    if checkpoint.boundary != CheckpointBoundary.POST_STEP:
        raise ValueError(
            "resume_weather_paused_checkpoint requires a POST_STEP checkpoint "
            f"(got {checkpoint.boundary.value})."
        )
    if checkpoint.completion_reason != CompletionReason.WEATHER_INPUT_EXHAUSTED:
        raise ValueError(
            "resume_weather_paused_checkpoint requires a checkpoint paused with "
            "CompletionReason.WEATHER_INPUT_EXHAUSTED "
            f"(got {checkpoint.completion_reason.value})."
        )
    if checkpoint.current_state.shape != dataset.grid.shape:
        raise ValueError(
            f"Checkpoint shape {checkpoint.current_state.shape} != "
            f"dataset grid shape {dataset.grid.shape}."
        )
    if not isinstance(weather_timeline, WeatherTimeline):
        raise TypeError(
            f"weather_timeline must be WeatherTimeline, got {type(weather_timeline).__name__}."
        )

    eff_timeline = weather_timeline
    if checkpoint.config.require_humidity_input and not eff_timeline.require_humidity:
        eff_timeline = replace(eff_timeline, require_humidity=True)
    if checkpoint.config.require_temperature_input and not eff_timeline.require_temperature:
        eff_timeline = replace(eff_timeline, require_temperature=True)

    step_idx = int(checkpoint.next_step_index)
    res = resolve_weather_for_step(eff_timeline, step_idx)
    if not res.is_available:
        detail = (
            res.missing_report.detail
            if res.missing_report is not None
            else f"Weather unavailable at step {step_idx}."
        )
        raise ValueError(
            f"Cannot resume weather-paused checkpoint at step {step_idx}: {detail}"
        )

    target_horizon = (
        int(checkpoint.original_horizon_steps)
        if new_horizon_steps is None
        else _require_int_in_range(
            new_horizon_steps,
            "new_horizon_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )
    )
    if target_horizon <= step_idx:
        raise ValueError(
            f"Target horizon ({target_horizon}) must exceed paused step ({step_idx}) "
            "to resume execution."
        )

    eff_max = (
        int(checkpoint.config.max_operational_horizon_steps)
        if max_operational_horizon_steps is None
        else _require_int_in_range(
            max_operational_horizon_steps,
            "max_operational_horizon_steps",
            min_val=1,
            max_val=HARD_MAX_OPERATIONAL_HORIZON_STEPS,
        )
    )
    if target_horizon > eff_max:
        raise ValueError(
            f"Target horizon ({target_horizon}) exceeds bounded "
            f"max_operational_horizon_steps ({eff_max})."
        )

    if (
        target_horizon != checkpoint.original_horizon_steps
        or eff_max != checkpoint.config.max_operational_horizon_steps
    ):
        return extend_checkpoint_horizon(
            checkpoint,
            new_horizon_steps=target_horizon,
            max_operational_horizon_steps=eff_max,
        )

    return SimulationCheckpoint(
        boundary=CheckpointBoundary.POST_STEP,
        simulation_id=checkpoint.simulation_id,
        dataset_name=checkpoint.dataset_name,
        scenario_id=checkpoint.scenario_id,
        scenario_spec=checkpoint.scenario_spec,
        scenario_overrides=checkpoint.scenario_overrides,
        config=checkpoint.config,
        original_horizon_steps=checkpoint.original_horizon_steps,
        steps_executed=checkpoint.steps_executed,
        next_step_index=checkpoint.next_step_index,
        initial_state=checkpoint.initial_state,
        current_state=checkpoint.current_state,
        fuel_provenance=checkpoint.fuel_provenance,
        ever_ignited_mask=checkpoint.ever_ignited_mask,
        ignition_event_count=checkpoint.ignition_event_count,
        spread_model_snapshot=checkpoint.spread_model_snapshot,
        controller_snapshot=checkpoint.controller_snapshot,
        prepared_pre_dispatch=None,
        external_suppression_cutoff_minutes=checkpoint.external_suppression_cutoff_minutes,
        rng_bit_generator_type=checkpoint.rng_bit_generator_type,
        rng_state=checkpoint.rng_state,
        seed=checkpoint.seed,
        step_indexed_crn=checkpoint.step_indexed_crn,
        active_ignition_ids=checkpoint.active_ignition_ids,
        resolved_ignition_records=checkpoint.resolved_ignition_records,
        pending_ignitions_by_step=checkpoint.pending_ignitions_by_step,
        causal_mode=checkpoint.causal_mode,
        simulation_events=checkpoint.simulation_events,
        agent_events=checkpoint.agent_events,
        snapshots=checkpoint.snapshots,
        completed=False,
        completion_reason=CompletionReason.HORIZON_REACHED,
        history_retained=checkpoint.history_retained,
        total_capacity_consumed_units=checkpoint.total_capacity_consumed_units,
        targets_suppressed_count=checkpoint.targets_suppressed_count,
        initial_fuel_mass_kg=checkpoint.initial_fuel_mass_kg,
        current_consumed_mass_kg=checkpoint.current_consumed_mass_kg,
        current_remaining_mass_kg=checkpoint.current_remaining_mass_kg,
        checkpoint_digest="",
        weather_missing_report=None,
        weather_resolution_summary=res.to_dict(),
    )


def _resolve_effective_timeline(
    dataset: FirelineDataset,
    *,
    explicit_timeline: WeatherTimeline | None,
    rolling_config: RollingHorizonConfig | None,
    horizon_config: OperationalHorizonConfig | None,
    sim_config: SimulationConfig,
    model: SpreadModel | None,
) -> tuple[WeatherTimeline | None, WeatherContinuationPolicy]:
    if explicit_timeline is not None:
        tl = explicit_timeline
    elif rolling_config is not None and rolling_config.weather_timeline is not None:
        tl = rolling_config.weather_timeline
    elif dataset.weather_timeline is not None:
        tl = dataset.weather_timeline
    else:
        pol = (
            horizon_config.continuation_policy
            if horizon_config is not None
            else (
                rolling_config.weather_continuation_policy
                if rolling_config is not None and rolling_config.weather_continuation_policy is not None
                else (
                    sim_config.weather_continuation_policy
                    if sim_config.weather_continuation_policy is not None
                    else WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE
                )
            )
        )
        syn_cfg = horizon_config.synthetic_config if horizon_config is not None else None
        req_hum = bool(
            sim_config.require_humidity_input
            or (horizon_config is not None and horizon_config.require_humidity)
        )
        req_temp = bool(
            sim_config.require_temperature_input
            or (horizon_config is not None and horizon_config.require_temperature)
        )
        req_wind = horizon_config.require_wind if horizon_config is not None else True

        if (
            dataset.weather is None
            and model is not None
            and _model_has_explicit_estimated_wind(model)
            and horizon_config is None
            and syn_cfg is None
            and not sim_config.strict_weather_continuity
            and sim_config.weather_continuation_policy is None
        ):
            return None, pol

        tl = weather_timeline_from_dataset(
            dataset,
            policy=pol,
            synthetic_config=syn_cfg,
            require_wind=req_wind,
            require_humidity=req_hum,
            require_temperature=req_temp,
        )

    if horizon_config is not None:
        tl = replace(
            tl,
            continuation_policy=horizon_config.continuation_policy,
            synthetic_config=(
                horizon_config.synthetic_config
                if horizon_config.synthetic_config is not None
                else tl.synthetic_config
            ),
            require_wind=bool(tl.require_wind and horizon_config.require_wind),
            require_humidity=bool(tl.require_humidity or horizon_config.require_humidity),
            require_temperature=bool(tl.require_temperature or horizon_config.require_temperature),
        )
    if sim_config.require_humidity_input and not tl.require_humidity:
        tl = replace(tl, require_humidity=True)
    if sim_config.require_temperature_input and not tl.require_temperature:
        tl = replace(tl, require_temperature=True)
    return tl, tl.continuation_policy


def run_operational_horizon(
    dataset: FirelineDataset,
    *,
    checkpoint: SimulationCheckpoint | None = None,
    scenario: ScenarioSpec | str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    config: SimulationConfig | None = None,
    horizon_config: OperationalHorizonConfig | None = None,
    weather_timeline: WeatherTimeline | None = None,
    target_horizon_steps: int | None = None,
    spread_model: SpreadModel | None = None,
    enable_agents: bool | None = None,
    agent_config: Any | None = None,
    units: Sequence[Any] | None = None,
    dispatch_policy: Any | None = None,
    assets: AssetDataset | None = None,
    step_indexed_crn: bool = False,
    rolling_config: RollingHorizonConfig | None = None,
    coordinator_context: CoordinatorStepContext | None = None,
    retain_history: bool = True,
) -> OperationalHorizonResult:
    """Execute or continue a bounded operational horizon run with safe weather pauses.

    Supports both direct engine stepping and Phase 7.3 / adaptive multi-agent
    rolling-horizon execution, preserving full `POST_STEP` checkpoint state across
    horizon extensions and `WEATHER_INPUT_EXHAUSTED` pause/resume transitions.
    """
    if horizon_config is not None and not isinstance(horizon_config, OperationalHorizonConfig):
        raise TypeError(
            f"horizon_config must be OperationalHorizonConfig or None, got {type(horizon_config).__name__}."
        )
    if rolling_config is not None and not isinstance(rolling_config, RollingHorizonConfig):
        raise TypeError(
            f"rolling_config must be RollingHorizonConfig or None, got {type(rolling_config).__name__}."
        )

    if checkpoint is not None:
        if any(
            arg is not None
            for arg in (
                scenario,
                ignitions,
                config,
                spread_model,
                enable_agents,
                agent_config,
                units,
            )
        ) or step_indexed_crn is not False:
            raise ValueError(
                "When checkpoint is supplied, do not also pass scenario, ignitions, config, "
                "spread_model, enable_agents, agent_config, units, or step_indexed_crn."
            )
        if not isinstance(checkpoint, SimulationCheckpoint):
            raise TypeError(
                f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
            )
        if checkpoint.boundary != CheckpointBoundary.POST_STEP:
            raise ValueError(
                "run_operational_horizon requires a POST_STEP checkpoint "
                f"(got {checkpoint.boundary.value})."
            )
        if checkpoint.causal_mode == CausalMode.CAUSAL_ONLY:
            raise ValueError(
                "run_operational_horizon requires a factual checkpoint (causal_mode != CAUSAL_ONLY)."
            )
        base_cfg = checkpoint.config
    else:
        default_init_h = (
            horizon_config.initial_horizon_steps
            if horizon_config is not None
            else (
                target_horizon_steps
                if target_horizon_steps is not None
                else dataset.grid.horizon_steps
            )
        )
        default_max_h = (
            horizon_config.max_operational_horizon_steps
            if horizon_config is not None
            else max(288, int(default_init_h))
        )
        if config is not None:
            base_cfg = config
        else:
            base_cfg = SimulationConfig(
                horizon_steps=int(default_init_h),
                step_minutes=dataset.grid.step_minutes,
                enable_agents=(True if rolling_config is not None else bool(enable_agents)),
                max_operational_horizon_steps=int(default_max_h),
                weather_continuation_policy=(
                    horizon_config.continuation_policy
                    if horizon_config is not None
                    else None
                ),
                require_humidity_input=(
                    horizon_config.require_humidity if horizon_config is not None else False
                ),
                require_temperature_input=(
                    horizon_config.require_temperature if horizon_config is not None else False
                ),
            )

    max_candidates = [
        int(base_cfg.max_operational_horizon_steps),
        HARD_MAX_OPERATIONAL_HORIZON_STEPS,
    ]
    if horizon_config is not None:
        max_candidates.append(int(horizon_config.max_operational_horizon_steps))
    if rolling_config is not None and rolling_config.max_operational_horizon_steps is not None:
        max_candidates.append(int(rolling_config.max_operational_horizon_steps))
    eff_max_horizon = min(max_candidates)

    if target_horizon_steps is not None:
        req_target_horizon = _require_int_in_range(
            target_horizon_steps,
            "target_horizon_steps",
            min_val=1,
            max_val=eff_max_horizon,
        )
    elif checkpoint is not None:
        req_target_horizon = (
            max(int(checkpoint.original_horizon_steps), int(horizon_config.initial_horizon_steps))
            if horizon_config is not None
            else int(checkpoint.original_horizon_steps)
        )
        if req_target_horizon > eff_max_horizon:
            raise ValueError(
                f"Requested horizon ({req_target_horizon}) exceeds bounded "
                f"max_operational_horizon_steps ({eff_max_horizon})."
            )
    else:
        req_target_horizon = int(base_cfg.horizon_steps)
        if req_target_horizon > eff_max_horizon:
            raise ValueError(
                f"Requested horizon ({req_target_horizon}) exceeds bounded "
                f"max_operational_horizon_steps ({eff_max_horizon})."
            )

    ref_model = checkpoint.spread_model_snapshot if checkpoint is not None else spread_model
    eff_timeline, eff_policy = _resolve_effective_timeline(
        dataset,
        explicit_timeline=weather_timeline,
        rolling_config=rolling_config,
        horizon_config=horizon_config,
        sim_config=base_cfg,
        model=ref_model,
    )

    extensions: list[HorizonExtensionRecord] = []
    warnings_list: list[str] = []

    if checkpoint is None:
        init_cfg = replace(
            base_cfg,
            horizon_steps=req_target_horizon,
            max_operational_horizon_steps=eff_max_horizon,
            enable_agents=(True if rolling_config is not None else base_cfg.enable_agents),
            weather_continuation_policy=eff_policy,
            require_humidity_input=(
                eff_timeline.require_humidity
                if eff_timeline is not None
                else base_cfg.require_humidity_input
            ),
            require_temperature_input=(
                eff_timeline.require_temperature
                if eff_timeline is not None
                else base_cfg.require_temperature_input
            ),
        )
        working_ckpt = capture_simulation_checkpoint(
            dataset,
            at_step=0,
            boundary=CheckpointBoundary.POST_STEP,
            scenario=scenario,
            ignitions=ignitions,
            config=init_cfg,
            spread_model=spread_model,
            enable_agents=(True if rolling_config is not None else enable_agents),
            agent_config=agent_config,
            units=units,
            dispatch_policy=dispatch_policy,
            step_indexed_crn=step_indexed_crn,
            causal_only=False,
            retain_history=retain_history,
        )
    else:
        working_ckpt = checkpoint
        if (
            eff_timeline is not None
            and (
                working_ckpt.config.weather_continuation_policy != eff_policy
                or working_ckpt.config.require_humidity_input != eff_timeline.require_humidity
                or working_ckpt.config.require_temperature_input != eff_timeline.require_temperature
            )
        ):
            synced_cfg = replace(
                working_ckpt.config,
                weather_continuation_policy=eff_policy,
                require_humidity_input=bool(eff_timeline.require_humidity),
                require_temperature_input=bool(eff_timeline.require_temperature),
            )
            working_ckpt = replace(
                working_ckpt,
                config=synced_cfg,
                current_state=replace(working_ckpt.current_state, config=synced_cfg),
                checkpoint_digest="",
            )

        if working_ckpt.completed:
            if working_ckpt.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                if eff_timeline is None:
                    raise ValueError(
                        "Cannot evaluate resume for WEATHER_INPUT_EXHAUSTED without WeatherTimeline."
                    )
                probe = resolve_weather_for_step(eff_timeline, working_ckpt.next_step_index)
                if probe.is_available:
                    prev_h = int(working_ckpt.original_horizon_steps)
                    working_ckpt = resume_weather_paused_checkpoint(
                        working_ckpt,
                        dataset,
                        weather_timeline=eff_timeline,
                        new_horizon_steps=req_target_horizon,
                        max_operational_horizon_steps=eff_max_horizon,
                    )
                    if req_target_horizon > prev_h:
                        extensions.append(
                            HorizonExtensionRecord(
                                at_step=int(working_ckpt.next_step_index),
                                previous_horizon_steps=prev_h,
                                new_horizon_steps=req_target_horizon,
                                max_operational_horizon_steps=eff_max_horizon,
                                previous_completion_reason=CompletionReason.WEATHER_INPUT_EXHAUSTED,
                                reason="RESUME_WEATHER_AND_EXTEND_HORIZON",
                            )
                        )
            elif (
                working_ckpt.completion_reason == CompletionReason.HORIZON_REACHED
                and req_target_horizon > working_ckpt.original_horizon_steps
            ):
                prev_h = int(working_ckpt.original_horizon_steps)
                working_ckpt = extend_checkpoint_horizon(
                    working_ckpt,
                    new_horizon_steps=req_target_horizon,
                    max_operational_horizon_steps=eff_max_horizon,
                )
                extensions.append(
                    HorizonExtensionRecord(
                        at_step=int(working_ckpt.next_step_index),
                        previous_horizon_steps=prev_h,
                        new_horizon_steps=req_target_horizon,
                        max_operational_horizon_steps=eff_max_horizon,
                        previous_completion_reason=CompletionReason.HORIZON_REACHED,
                    )
                )
        elif req_target_horizon > working_ckpt.original_horizon_steps:
            prev_h = int(working_ckpt.original_horizon_steps)
            working_ckpt = extend_checkpoint_horizon(
                working_ckpt,
                new_horizon_steps=req_target_horizon,
                max_operational_horizon_steps=eff_max_horizon,
            )
            extensions.append(
                HorizonExtensionRecord(
                    at_step=int(working_ckpt.next_step_index),
                    previous_horizon_steps=prev_h,
                    new_horizon_steps=req_target_horizon,
                    max_operational_horizon_steps=eff_max_horizon,
                    previous_completion_reason=working_ckpt.completion_reason,
                )
            )

    initial_step = int(working_ckpt.next_step_index)
    weather_res_records: list[Mapping[str, Any]] = []
    rh_result: RollingHorizonResult | None = None
    next_coord_ctx: CoordinatorStepContext | None = coordinator_context
    sim_result: SimulationResult | None = None

    if not working_ckpt.completed and working_ckpt.next_step_index < req_target_horizon:
        if rolling_config is not None:
            if working_ckpt.controller_snapshot is None:
                raise ValueError(
                    "rolling_config requires agents to be enabled (controller_snapshot present)."
                )
            eff_rcfg = replace(
                rolling_config,
                retain_step_checkpoints=True,
                weather_timeline=eff_timeline,
                weather_continuation_policy=eff_policy,
                max_operational_horizon_steps=req_target_horizon,
            )
            rh_result = run_rolling_horizon(
                dataset,
                initial_checkpoint=working_ckpt,
                assets=assets,
                rolling_config=eff_rcfg,
                weather_timeline=eff_timeline,
                initial_coordinator_context=coordinator_context,
            )
            if rh_result.retained_factual_checkpoints:
                working_ckpt = rh_result.retained_factual_checkpoints[-1]
            sim_result = rh_result.simulation_result
            next_coord_ctx = rh_result.latest_coordinator_context
            weather_res_records.extend(rh_result.weather_resolution_summary)
            warnings_list.extend(rh_result.warnings)
        else:
            while (
                not working_ckpt.completed
                and working_ckpt.next_step_index < req_target_horizon
            ):
                nxt = advance_checkpoint_one_step(
                    working_ckpt,
                    dataset,
                    override_dispatch_policy=dispatch_policy,
                    weather_timeline=eff_timeline,
                )
                if nxt.weather_resolution_summary is not None:
                    weather_res_records.append(dict(nxt.weather_resolution_summary))
                working_ckpt = nxt
                if working_ckpt.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
                    break

    if (
        not working_ckpt.completed
        and working_ckpt.next_step_index == req_target_horizon
        and req_target_horizon < working_ckpt.original_horizon_steps
    ):
        working_ckpt = replace(
            working_ckpt,
            completed=True,
            completion_reason=CompletionReason.HORIZON_REACHED,
            checkpoint_digest="",
        )

    if sim_result is None and working_ckpt.history_retained:
        sim_result = continue_simulation_from_checkpoint(
            working_ckpt,
            dataset,
            weather_timeline=eff_timeline,
        )

    ext_dec = rh_result.latest_extinction_decision if rh_result is not None else None
    fin_log = (
        getattr(working_ckpt.controller_snapshot, "logistics_manager", None)
        if working_ckpt.controller_snapshot is not None
        else None
    )
    term_status, term_detail, _ = classify_incident_terminal_status(
        working_ckpt,
        dataset,
        task_plan=(ext_dec.task_plan if ext_dec is not None else None),
        demand_assessment=(
            rh_result.latest_resource_demand
            if rh_result is not None
            else (coordinator_context.last_demand if coordinator_context is not None else None)
        ),
        assignment_plan=(ext_dec.assignment_plan if ext_dec is not None else None),
        logistics_manager=fin_log,
    )

    final_step = int(working_ckpt.next_step_index)
    coverage_sum: WeatherCoverageSummary | None = None
    if eff_timeline is not None:
        coverage_sum = summarize_weather_coverage(
            eff_timeline,
            current_step=initial_step,
            requested_horizon_steps=req_target_horizon,
            decision_step=final_step,
            causal_only=True,
        )
    is_weather_paused = (
        working_ckpt.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    )
    missing_report = (
        working_ckpt.weather_missing_report
        if working_ckpt.weather_missing_report is not None
        else (
            rh_result.weather_missing_report
            if rh_result is not None
            else (
                coverage_sum.first_missing_report
                if is_weather_paused and coverage_sum is not None
                else None
            )
        )
    )
    resumable = (not working_ckpt.completed) or is_weather_paused
    pause_reason = (
        CompletionReason.WEATHER_INPUT_EXHAUSTED.value if is_weather_paused else None
    )
    if is_weather_paused and missing_report is not None:
        warnings_list.append(
            f"WEATHER_INPUT_EXHAUSTED_AT_STEP_{final_step}: {missing_report.detail}"
        )

    return OperationalHorizonResult(
        checkpoint=working_ckpt,
        simulation_result=sim_result,
        rolling_horizon_result=rh_result,
        coordinator_context=next_coord_ctx,
        initial_step=initial_step,
        final_step=final_step,
        requested_horizon_steps=req_target_horizon,
        effective_max_horizon_steps=eff_max_horizon,
        steps_executed_in_call=max(0, final_step - initial_step),
        completed=bool(working_ckpt.completed),
        completion_reason=working_ckpt.completion_reason,
        resumable=resumable,
        pause_reason=pause_reason,
        terminal_status=term_status,
        terminal_reason_detail=term_detail,
        extinction_verified=(term_status == IncidentTerminalStatus.EXTINGUISHED),
        weather_continuation_policy_used=eff_policy,
        weather_coverage_summary=coverage_sum,
        missing_weather_report=missing_report,
        weather_resolution_summary=tuple(weather_res_records),
        extension_history=tuple(extensions),
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


__all__ = [
    "HorizonExtensionRecord",
    "OperationalHorizonConfig",
    "OperationalHorizonResult",
    "extend_checkpoint_horizon",
    "resume_weather_paused_checkpoint",
    "run_operational_horizon",
]

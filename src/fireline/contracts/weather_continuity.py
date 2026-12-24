"""Typed contracts for FIRELINE weather input, forecast causality, and continuity."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from fireline.contracts.weather import WeatherStep


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class WeatherInputCategory(str, Enum):
    """Provenance category of a weather forcing input."""

    OBSERVED = "OBSERVED"
    FORECAST = "FORECAST"
    SYNTHETIC_FUTURE = "SYNTHETIC_FUTURE"


class WeatherContinuationPolicy(str, Enum):
    """Explicit policy governing weather continuation across operational horizons."""

    CONTINUE_OBSERVED = "CONTINUE_OBSERVED"
    CONTINUE_FORECAST = "CONTINUE_FORECAST"
    CONTINUE_SYNTHETIC = "CONTINUE_SYNTHETIC"
    PAUSE_WEATHER_UNAVAILABLE = "PAUSE_WEATHER_UNAVAILABLE"


class WeatherContinuationStatus(str, Enum):
    """Outcome status returned when resolving weather forcing for a step."""

    CONTINUE_OBSERVED = "CONTINUE_OBSERVED"
    CONTINUE_FORECAST = "CONTINUE_FORECAST"
    CONTINUE_SYNTHETIC = "CONTINUE_SYNTHETIC"
    PAUSE_WEATHER_UNAVAILABLE = "PAUSE_WEATHER_UNAVAILABLE"
    WEATHER_INPUT_EXHAUSTED = "WEATHER_INPUT_EXHAUSTED"


@dataclass(frozen=True)
class ObservedWeatherRecord:
    """Immutable observed/reanalysis interval-start weather record with metadata."""

    weather_step: WeatherStep
    observation_step: int | None = None
    observation_time_utc: str | None = None
    valid_interval_start_min: int | None = None
    valid_interval_end_min: int | None = None
    source: str = "unspecified_observed"
    spatial_coverage: str = "domain"
    variables_available: tuple[str, ...] = ()
    quality_flag: str = "OK"
    missing_variables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.weather_step, WeatherStep):
            raise TypeError(
                f"weather_step must be a WeatherStep, got {type(self.weather_step).__name__}"
            )
        obs_step = (
            int(self.weather_step.step)
            if self.observation_step is None
            else self.observation_step
        )
        if not _is_non_bool_int(obs_step) or obs_step < 0:
            raise ValueError(
                f"observation_step must be a non-negative integer, got {self.observation_step!r}"
            )
        object.__setattr__(self, "observation_step", int(obs_step))

        start_min = (
            int(self.weather_step.elapsed_minutes)
            if self.valid_interval_start_min is None
            else self.valid_interval_start_min
        )
        if not _is_non_bool_int(start_min) or start_min < 0:
            raise ValueError(
                "valid_interval_start_min must be a non-negative integer, "
                f"got {self.valid_interval_start_min!r}"
            )
        object.__setattr__(self, "valid_interval_start_min", int(start_min))

        if self.valid_interval_end_min is not None:
            if not _is_non_bool_int(self.valid_interval_end_min):
                raise ValueError(
                    "valid_interval_end_min must be an integer, "
                    f"got {self.valid_interval_end_min!r}"
                )
            if int(self.valid_interval_end_min) < int(start_min):
                raise ValueError(
                    f"valid_interval_end_min ({self.valid_interval_end_min}) must be >= "
                    f"valid_interval_start_min ({start_min})"
                )
            object.__setattr__(self, "valid_interval_end_min", int(self.valid_interval_end_min))

        if not self.source or not str(self.source).strip():
            raise ValueError("source must be a non-empty string")
        if not self.quality_flag or not str(self.quality_flag).strip():
            raise ValueError("quality_flag must be a non-empty string")

        object.__setattr__(
            self,
            "variables_available",
            tuple(str(v) for v in self.variables_available),
        )
        object.__setattr__(
            self,
            "missing_variables",
            tuple(str(v) for v in self.missing_variables),
        )

    @property
    def valid_step(self) -> int:
        """Simulation step index covered by this observed weather record."""
        return int(self.weather_step.step)

    @property
    def step(self) -> int:
        """Alias for valid_step matching WeatherStep.step."""
        return int(self.weather_step.step)

    def to_dict(self) -> dict[str, Any]:
        """Serialize observed weather metadata to a JSON-compatible dictionary."""
        return {
            "category": WeatherInputCategory.OBSERVED.value,
            "valid_step": self.valid_step,
            "observation_step": self.observation_step,
            "observation_time_utc": self.observation_time_utc,
            "valid_interval_start_min": self.valid_interval_start_min,
            "valid_interval_end_min": self.valid_interval_end_min,
            "source": self.source,
            "spatial_coverage": self.spatial_coverage,
            "variables_available": list(self.variables_available),
            "quality_flag": self.quality_flag,
            "missing_variables": list(self.missing_variables),
            "provenance": self.weather_step.provenance,
        }


@dataclass(frozen=True)
class ForecastWeatherRecord:
    """Immutable forecast interval-start weather record with causal issue/valid times."""

    weather_step: WeatherStep
    forecast_id: str = "forecast_default"
    issue_step: int = 0
    issue_time_utc: str | None = None
    valid_step: int | None = None
    valid_time_utc: str | None = None
    lead_steps: int | None = None
    lead_minutes: int | None = None
    source: str = "unspecified_forecast"
    uncertainty_wind_speed_std: float | None = None
    uncertainty_wind_dir_std_deg: float | None = None
    uncertainty_note: str = "FORECAST_UNCERTAINTY_UNSPECIFIED"
    variables_available: tuple[str, ...] = ()
    missing_variables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.weather_step, WeatherStep):
            raise TypeError(
                f"weather_step must be a WeatherStep, got {type(self.weather_step).__name__}"
            )
        if not self.forecast_id or not str(self.forecast_id).strip():
            raise ValueError("forecast_id must be a non-empty string")
        if not _is_non_bool_int(self.issue_step) or self.issue_step < 0:
            raise ValueError(
                f"issue_step must be a non-negative integer, got {self.issue_step!r}"
            )
        v_step = int(self.weather_step.step) if self.valid_step is None else self.valid_step
        if not _is_non_bool_int(v_step) or v_step < 0:
            raise ValueError(
                f"valid_step must be a non-negative integer, got {self.valid_step!r}"
            )
        if int(v_step) != int(self.weather_step.step):
            raise ValueError(
                f"valid_step ({v_step}) must match weather_step.step ({self.weather_step.step})"
            )
        if int(v_step) < int(self.issue_step):
            raise ValueError(
                f"valid_step ({v_step}) cannot precede issue_step ({self.issue_step})"
            )
        object.__setattr__(self, "valid_step", int(v_step))

        computed_lead = int(v_step) - int(self.issue_step)
        if self.lead_steps is None:
            object.__setattr__(self, "lead_steps", computed_lead)
        else:
            if not _is_non_bool_int(self.lead_steps) or int(self.lead_steps) != computed_lead:
                raise ValueError(
                    f"lead_steps ({self.lead_steps}) must equal valid_step - issue_step ({computed_lead})"
                )
            object.__setattr__(self, "lead_steps", int(self.lead_steps))

        if self.lead_minutes is not None:
            if not _is_non_bool_int(self.lead_minutes) or int(self.lead_minutes) < 0:
                raise ValueError(
                    f"lead_minutes must be a non-negative integer, got {self.lead_minutes!r}"
                )
            object.__setattr__(self, "lead_minutes", int(self.lead_minutes))
        elif computed_lead == 0:
            object.__setattr__(self, "lead_minutes", 0)

        if not self.source or not str(self.source).strip():
            raise ValueError("source must be a non-empty string")
        if not self.uncertainty_note or not str(self.uncertainty_note).strip():
            raise ValueError("uncertainty_note must be a non-empty string")

        if self.uncertainty_wind_speed_std is not None:
            val = float(self.uncertainty_wind_speed_std)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    "uncertainty_wind_speed_std must be finite and >= 0, "
                    f"got {self.uncertainty_wind_speed_std!r}"
                )
            object.__setattr__(self, "uncertainty_wind_speed_std", val)

        if self.uncertainty_wind_dir_std_deg is not None:
            val = float(self.uncertainty_wind_dir_std_deg)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    "uncertainty_wind_dir_std_deg must be finite and >= 0, "
                    f"got {self.uncertainty_wind_dir_std_deg!r}"
                )
            object.__setattr__(self, "uncertainty_wind_dir_std_deg", val)

        object.__setattr__(
            self,
            "variables_available",
            tuple(str(v) for v in self.variables_available),
        )
        object.__setattr__(
            self,
            "missing_variables",
            tuple(str(v) for v in self.missing_variables),
        )

    @property
    def uncertainty(self) -> dict[str, Any]:
        """Structured uncertainty metadata for this forecast step."""
        return {
            "wind_speed_std_m_s": self.uncertainty_wind_speed_std,
            "wind_dir_std_deg": self.uncertainty_wind_dir_std_deg,
            "note": self.uncertainty_note,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize forecast weather metadata to a JSON-compatible dictionary."""
        return {
            "category": WeatherInputCategory.FORECAST.value,
            "forecast_id": self.forecast_id,
            "issue_step": self.issue_step,
            "issue_time_utc": self.issue_time_utc,
            "valid_step": self.valid_step,
            "valid_time_utc": self.valid_time_utc,
            "lead_steps": self.lead_steps,
            "lead_minutes": self.lead_minutes,
            "source": self.source,
            "uncertainty": self.uncertainty,
            "variables_available": list(self.variables_available),
            "missing_variables": list(self.missing_variables),
            "provenance": self.weather_step.provenance,
        }


@dataclass(frozen=True)
class SyntheticWeatherConfig:
    """Explicit configuration for deterministic synthetic future weather continuation."""

    seed: int = 0
    step_minutes: int = 10
    start_step: int = 0
    initial_wind_speed_m_s: float = 5.0
    initial_wind_direction_from_deg: float = 240.0
    wind_speed_drift_std_m_s: float = 0.25
    wind_dir_drift_std_deg: float = 5.0
    shift_schedule: tuple[tuple[int, float, float], ...] = ()
    base_temperature_c: float = 24.0
    diurnal_temp_amplitude_c: float = 4.0
    base_relative_humidity_pct: float = 50.0
    diurnal_rh_amplitude_pct: float = 15.0
    precipitation_mm_per_10min: float = 0.0
    uncertainty_note: str = "SYNTHETIC_UNVALIDATED_FUTURE_WEATHER"
    allow_on_real_dataset: bool = False

    def __post_init__(self) -> None:
        if not _is_non_bool_int(self.seed):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if not _is_non_bool_int(self.step_minutes) or self.step_minutes <= 0:
            raise ValueError(f"step_minutes must be > 0, got {self.step_minutes!r}")
        if not _is_non_bool_int(self.start_step) or self.start_step < 0:
            raise ValueError(f"start_step must be >= 0, got {self.start_step!r}")
        if not isinstance(self.allow_on_real_dataset, bool):
            raise TypeError(
                f"allow_on_real_dataset must be bool, got {type(self.allow_on_real_dataset).__name__}"
            )

        ws0 = float(self.initial_wind_speed_m_s)
        if not math.isfinite(ws0) or ws0 < 0.0:
            raise ValueError(
                f"initial_wind_speed_m_s must be finite and >= 0, got {self.initial_wind_speed_m_s!r}"
            )
        object.__setattr__(self, "initial_wind_speed_m_s", ws0)

        wd0 = float(self.initial_wind_direction_from_deg)
        if not math.isfinite(wd0):
            raise ValueError(
                f"initial_wind_direction_from_deg must be finite, got {self.initial_wind_direction_from_deg!r}"
            )
        object.__setattr__(self, "initial_wind_direction_from_deg", wd0 % 360.0)

        for name, val in (
            ("wind_speed_drift_std_m_s", self.wind_speed_drift_std_m_s),
            ("wind_dir_drift_std_deg", self.wind_dir_drift_std_deg),
            ("diurnal_temp_amplitude_c", self.diurnal_temp_amplitude_c),
            ("diurnal_rh_amplitude_pct", self.diurnal_rh_amplitude_pct),
            ("precipitation_mm_per_10min", self.precipitation_mm_per_10min),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
            object.__setattr__(self, name, fv)

        bt = float(self.base_temperature_c)
        if not math.isfinite(bt) or bt <= -900.0:
            raise ValueError(
                f"base_temperature_c must be finite and > -900, got {self.base_temperature_c!r}"
            )
        object.__setattr__(self, "base_temperature_c", bt)

        rh = float(self.base_relative_humidity_pct)
        if not math.isfinite(rh) or rh < 0.0 or rh > 100.0:
            raise ValueError(
                f"base_relative_humidity_pct must be within [0, 100], got {self.base_relative_humidity_pct!r}"
            )
        object.__setattr__(self, "base_relative_humidity_pct", rh)

        if not self.uncertainty_note or not str(self.uncertainty_note).strip():
            raise ValueError("uncertainty_note must be a non-empty string")

        normalized_shifts: list[tuple[int, float, float]] = []
        seen_steps: set[int] = set()
        for entry in self.shift_schedule:
            if len(entry) != 3:
                raise ValueError(
                    f"Each shift_schedule entry must be (step, wind_speed_m_s, wind_direction_from_deg), got {entry!r}"
                )
            s_step, s_spd, s_dir = entry
            if not _is_non_bool_int(s_step) or int(s_step) < self.start_step:
                raise ValueError(
                    f"shift_schedule step {s_step!r} must be an integer >= start_step ({self.start_step})"
                )
            if int(s_step) in seen_steps:
                raise ValueError(f"Duplicate shift_schedule step {int(s_step)}")
            seen_steps.add(int(s_step))
            spd_f = float(s_spd)
            dir_f = float(s_dir)
            if not math.isfinite(spd_f) or spd_f < 0.0:
                raise ValueError(
                    f"shift_schedule wind_speed_m_s must be finite and >= 0, got {s_spd!r}"
                )
            if not math.isfinite(dir_f):
                raise ValueError(
                    f"shift_schedule wind_direction_from_deg must be finite, got {s_dir!r}"
                )
            normalized_shifts.append((int(s_step), spd_f, dir_f % 360.0))
        normalized_shifts.sort(key=lambda item: item[0])
        object.__setattr__(self, "shift_schedule", tuple(normalized_shifts))


@dataclass(frozen=True)
class WeatherMissingReport:
    """Explicit diagnostic emitted when weather forcing is missing or invalid."""

    step: int
    elapsed_start_min: int
    elapsed_end_min: int
    missing_variables: tuple[str, ...] = ()
    reason_code: str = "WEATHER_INPUT_EXHAUSTED"
    detail: str = ""
    attempted_policies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _is_non_bool_int(self.step) or self.step < 0:
            raise ValueError(f"step must be a non-negative integer, got {self.step!r}")
        if not _is_non_bool_int(self.elapsed_start_min) or self.elapsed_start_min < 0:
            raise ValueError(
                f"elapsed_start_min must be a non-negative integer, got {self.elapsed_start_min!r}"
            )
        if (
            not _is_non_bool_int(self.elapsed_end_min)
            or self.elapsed_end_min < self.elapsed_start_min
        ):
            raise ValueError(
                f"elapsed_end_min ({self.elapsed_end_min!r}) must be >= elapsed_start_min ({self.elapsed_start_min!r})"
            )
        if not self.reason_code or not str(self.reason_code).strip():
            raise ValueError("reason_code must be a non-empty string")
        object.__setattr__(
            self,
            "missing_variables",
            tuple(str(v) for v in self.missing_variables),
        )
        object.__setattr__(
            self,
            "attempted_policies",
            tuple(str(p) for p in self.attempted_policies),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize missing weather report to a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "elapsed_start_min": self.elapsed_start_min,
            "elapsed_end_min": self.elapsed_end_min,
            "missing_variables": list(self.missing_variables),
            "reason_code": self.reason_code,
            "detail": self.detail,
            "attempted_policies": list(self.attempted_policies),
        }


@dataclass(frozen=True)
class WeatherResolutionResult:
    """Result of resolving weather forcing for a single simulation step."""

    step: int
    status: WeatherContinuationStatus
    category: WeatherInputCategory | None = None
    weather_step: WeatherStep | None = None
    source: str = ""
    provenance: str = ""
    is_synthetic: bool = False
    issue_step: int | None = None
    valid_step: int | None = None
    lead_steps: int | None = None
    lead_minutes: int | None = None
    uncertainty_note: str = ""
    uncertainty_wind_speed_std: float | None = None
    uncertainty_wind_dir_std_deg: float | None = None
    missing_report: WeatherMissingReport | None = None
    decision_step: int | None = None
    causal_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.status, WeatherContinuationStatus):
            raise TypeError(
                f"status must be WeatherContinuationStatus, got {type(self.status).__name__}"
            )
        is_ok_status = self.status in {
            WeatherContinuationStatus.CONTINUE_OBSERVED,
            WeatherContinuationStatus.CONTINUE_FORECAST,
            WeatherContinuationStatus.CONTINUE_SYNTHETIC,
        }
        if is_ok_status and self.weather_step is None:
            raise ValueError(
                f"weather_step must be provided when status is {self.status.value}"
            )
        if not is_ok_status:
            if self.weather_step is not None:
                raise ValueError(
                    f"weather_step must be None when status is {self.status.value}"
                )
            if self.missing_report is None:
                raise ValueError(
                    f"missing_report must be provided when status is {self.status.value}"
                )

    @property
    def is_available(self) -> bool:
        """Return True if valid weather forcing was resolved for this step."""
        return self.weather_step is not None and self.status in {
            WeatherContinuationStatus.CONTINUE_OBSERVED,
            WeatherContinuationStatus.CONTINUE_FORECAST,
            WeatherContinuationStatus.CONTINUE_SYNTHETIC,
        }

    @property
    def exhausted(self) -> bool:
        """Return True if weather forcing could not be resolved for this step."""
        return not self.is_available

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolution outcome metadata to a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "status": self.status.value,
            "is_available": self.is_available,
            "category": self.category.value if self.category is not None else None,
            "source": self.source,
            "provenance": self.provenance,
            "is_synthetic": self.is_synthetic,
            "issue_step": self.issue_step,
            "valid_step": self.valid_step,
            "lead_steps": self.lead_steps,
            "lead_minutes": self.lead_minutes,
            "uncertainty_note": self.uncertainty_note,
            "uncertainty_wind_speed_std": self.uncertainty_wind_speed_std,
            "uncertainty_wind_dir_std_deg": self.uncertainty_wind_dir_std_deg,
            "decision_step": self.decision_step,
            "causal_only": self.causal_only,
            "missing_report": (
                self.missing_report.to_dict() if self.missing_report is not None else None
            ),
        }


@dataclass(frozen=True)
class WeatherCoverageSummary:
    """Summary of available weather forcing over a requested operational horizon."""

    current_step: int
    requested_horizon_steps: int
    step_minutes: int
    contiguous_horizon_steps: int
    available_steps_in_window: int
    covered_until_step: int | None
    first_missing_step: int | None
    observed_steps: tuple[int, ...]
    forecast_steps: tuple[int, ...]
    synthetic_steps: tuple[int, ...]
    missing_steps: tuple[int, ...]
    observed_count: int
    forecast_count: int
    synthetic_count: int
    missing_count: int
    covers_requested_horizon: bool
    continuation_available: bool
    continuation_policy: WeatherContinuationPolicy
    active_sources: tuple[str, ...]
    first_missing_report: WeatherMissingReport | None = None
    causal_only: bool = False
    decision_step: int | None = None
    is_real_dataset: bool = False
    synthetic_permitted: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize coverage summary to a JSON-compatible dictionary."""
        return {
            "current_step": self.current_step,
            "requested_horizon_steps": self.requested_horizon_steps,
            "step_minutes": self.step_minutes,
            "contiguous_horizon_steps": self.contiguous_horizon_steps,
            "available_steps_in_window": self.available_steps_in_window,
            "covered_until_step": self.covered_until_step,
            "first_missing_step": self.first_missing_step,
            "observed_count": self.observed_count,
            "forecast_count": self.forecast_count,
            "synthetic_count": self.synthetic_count,
            "missing_count": self.missing_count,
            "covers_requested_horizon": self.covers_requested_horizon,
            "continuation_available": self.continuation_available,
            "continuation_policy": self.continuation_policy.value,
            "active_sources": list(self.active_sources),
            "causal_only": self.causal_only,
            "decision_step": self.decision_step,
            "is_real_dataset": self.is_real_dataset,
            "synthetic_permitted": self.synthetic_permitted,
            "first_missing_report": (
                self.first_missing_report.to_dict()
                if self.first_missing_report is not None
                else None
            ),
        }


@dataclass(frozen=True)
class WeatherTimeline:
    """Immutable timeline uniting observed, forecast, and optional synthetic weather."""

    observed: tuple[ObservedWeatherRecord, ...] = ()
    forecasts: tuple[ForecastWeatherRecord, ...] = ()
    synthetic_config: SyntheticWeatherConfig | None = None
    continuation_policy: WeatherContinuationPolicy = WeatherContinuationPolicy.CONTINUE_OBSERVED
    step_minutes: int = 10
    require_wind: bool = True
    require_humidity: bool = False
    require_temperature: bool = False
    is_real_dataset: bool = False
    source_name: str = "unspecified"
    provenance_summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.continuation_policy, WeatherContinuationPolicy):
            raise TypeError(
                "continuation_policy must be WeatherContinuationPolicy, "
                f"got {type(self.continuation_policy).__name__}"
            )
        if not _is_non_bool_int(self.step_minutes) or self.step_minutes <= 0:
            raise ValueError(f"step_minutes must be positive, got {self.step_minutes!r}")
        for flag_name, flag_val in (
            ("require_wind", self.require_wind),
            ("require_humidity", self.require_humidity),
            ("require_temperature", self.require_temperature),
            ("is_real_dataset", self.is_real_dataset),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(
                    f"{flag_name} must be bool, got {type(flag_val).__name__}"
                )

        obs_list = list(self.observed)
        for rec in obs_list:
            if not isinstance(rec, ObservedWeatherRecord):
                raise TypeError(
                    f"observed items must be ObservedWeatherRecord, got {type(rec).__name__}"
                )
        obs_list.sort(key=lambda r: (r.valid_step, r.observation_step or 0))
        object.__setattr__(self, "observed", tuple(obs_list))

        fc_list = list(self.forecasts)
        for rec in fc_list:
            if not isinstance(rec, ForecastWeatherRecord):
                raise TypeError(
                    f"forecasts items must be ForecastWeatherRecord, got {type(rec).__name__}"
                )
        fc_list.sort(key=lambda r: (r.valid_step or 0, r.issue_step, r.forecast_id))
        object.__setattr__(self, "forecasts", tuple(fc_list))

    @property
    def observed_steps(self) -> tuple[int, ...]:
        """Sorted unique valid_step indices present in observed records."""
        return tuple(sorted({rec.valid_step for rec in self.observed}))

    @property
    def forecast_steps(self) -> tuple[int, ...]:
        """Sorted unique valid_step indices present in forecast records."""
        return tuple(sorted({int(rec.valid_step) for rec in self.forecasts if rec.valid_step is not None}))

    @property
    def forecast_issue_steps(self) -> tuple[int, ...]:
        """Sorted unique issue_step indices present in forecast records."""
        return tuple(sorted({int(rec.issue_step) for rec in self.forecasts}))

    @property
    def max_observed_step(self) -> int | None:
        """Latest valid_step present in observed records, or None if empty."""
        if not self.observed:
            return None
        return max(rec.valid_step for rec in self.observed)

    @property
    def max_forecast_valid_step(self) -> int | None:
        """Latest valid_step present in forecast records, or None if empty."""
        if not self.forecasts:
            return None
        return max(int(rec.valid_step) for rec in self.forecasts if rec.valid_step is not None)

    def with_policy(self, policy: WeatherContinuationPolicy) -> WeatherTimeline:
        """Return a new WeatherTimeline with an updated continuation policy."""
        return WeatherTimeline(
            observed=self.observed,
            forecasts=self.forecasts,
            synthetic_config=self.synthetic_config,
            continuation_policy=policy,
            step_minutes=self.step_minutes,
            require_wind=self.require_wind,
            require_humidity=self.require_humidity,
            require_temperature=self.require_temperature,
            is_real_dataset=self.is_real_dataset,
            source_name=self.source_name,
            provenance_summary=self.provenance_summary,
        )

    def with_observed(self, records: Sequence[ObservedWeatherRecord]) -> WeatherTimeline:
        """Return a new WeatherTimeline appending additional observed records."""
        return WeatherTimeline(
            observed=(*self.observed, *records),
            forecasts=self.forecasts,
            synthetic_config=self.synthetic_config,
            continuation_policy=self.continuation_policy,
            step_minutes=self.step_minutes,
            require_wind=self.require_wind,
            require_humidity=self.require_humidity,
            require_temperature=self.require_temperature,
            is_real_dataset=self.is_real_dataset,
            source_name=self.source_name,
            provenance_summary=self.provenance_summary,
        )

    def with_forecasts(self, records: Sequence[ForecastWeatherRecord]) -> WeatherTimeline:
        """Return a new WeatherTimeline appending additional forecast records."""
        return WeatherTimeline(
            observed=self.observed,
            forecasts=(*self.forecasts, *records),
            synthetic_config=self.synthetic_config,
            continuation_policy=self.continuation_policy,
            step_minutes=self.step_minutes,
            require_wind=self.require_wind,
            require_humidity=self.require_humidity,
            require_temperature=self.require_temperature,
            is_real_dataset=self.is_real_dataset,
            source_name=self.source_name,
            provenance_summary=self.provenance_summary,
        )

    def with_synthetic_config(
        self,
        synthetic_config: SyntheticWeatherConfig | None,
        *,
        policy: WeatherContinuationPolicy | None = None,
    ) -> WeatherTimeline:
        """Return a new WeatherTimeline with updated synthetic continuation settings."""
        return WeatherTimeline(
            observed=self.observed,
            forecasts=self.forecasts,
            synthetic_config=synthetic_config,
            continuation_policy=(
                self.continuation_policy if policy is None else policy
            ),
            step_minutes=self.step_minutes,
            require_wind=self.require_wind,
            require_humidity=self.require_humidity,
            require_temperature=self.require_temperature,
            is_real_dataset=self.is_real_dataset,
            source_name=self.source_name,
            provenance_summary=self.provenance_summary,
        )

    @property
    def timeline_digest(self) -> str:
        """Deterministic SHA-256 digest of timeline records, policies, and forcing values."""
        def _safe_num(val: float | None) -> float | None:
            if val is None or not math.isfinite(float(val)):
                return None
            return round(float(val), 6)

        payload = {
            "continuation_policy": self.continuation_policy.value,
            "step_minutes": int(self.step_minutes),
            "require_wind": bool(self.require_wind),
            "require_humidity": bool(self.require_humidity),
            "require_temperature": bool(self.require_temperature),
            "is_real_dataset": bool(self.is_real_dataset),
            "observed": [
                {
                    "step": int(r.weather_step.step),
                    "obs_step": r.observation_step,
                    "wind_spd": _safe_num(r.weather_step.wind_speed_m_s),
                    "wind_deg": _safe_num(r.weather_step.wind_direction_from_deg),
                    "temp": _safe_num(r.weather_step.temperature_c),
                    "rh": _safe_num(r.weather_step.relative_humidity_pct),
                    "source": r.source,
                }
                for r in self.observed
            ],
            "forecasts": [
                {
                    "forecast_id": r.forecast_id,
                    "issue_step": int(r.issue_step),
                    "valid_step": int(r.valid_step) if r.valid_step is not None else None,
                    "wind_spd": _safe_num(r.weather_step.wind_speed_m_s),
                    "wind_deg": _safe_num(r.weather_step.wind_direction_from_deg),
                    "temp": _safe_num(r.weather_step.temperature_c),
                    "rh": _safe_num(r.weather_step.relative_humidity_pct),
                    "source": r.source,
                }
                for r in self.forecasts
            ],
            "synthetic_config": (
                {
                    "seed": int(self.synthetic_config.seed),
                    "step_minutes": int(self.synthetic_config.step_minutes),
                    "start_step": int(self.synthetic_config.start_step),
                    "initial_wind_speed_m_s": _safe_num(
                        self.synthetic_config.initial_wind_speed_m_s
                    ),
                    "initial_wind_direction_from_deg": _safe_num(
                        self.synthetic_config.initial_wind_direction_from_deg
                    ),
                    "shift_schedule": [list(x) for x in self.synthetic_config.shift_schedule],
                    "allow_on_real_dataset": bool(
                        self.synthetic_config.allow_on_real_dataset
                    ),
                }
                if self.synthetic_config is not None
                else None
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

"""Weather continuity resolution, causal projection, validation, and synthetic future generation."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.provenance import ProvenanceKind
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    ObservedWeatherRecord,
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherContinuationStatus,
    WeatherCoverageSummary,
    WeatherInputCategory,
    WeatherMissingReport,
    WeatherResolutionResult,
    WeatherTimeline,
)

_SENTINEL_MISSING_THRESHOLD: float = -900.0
_MAX_SYNTHETIC_WIND_SPEED_M_S: float = 35.0
_DIURNAL_PERIOD_MINUTES: float = 1440.0


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_missing_or_sentinel(value: Any) -> bool:
    if value is None:
        return True
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(fv) or fv <= _SENTINEL_MISSING_THRESHOLD


def _is_synthetic_provenance_text(provenance: str, source: str = "") -> bool:
    combined = f"{provenance} {source}".upper()
    return "SYNTHETIC" in combined


def validate_weather_variables(
    weather_step: WeatherStep | None,
    *,
    require_wind: bool = True,
    require_humidity: bool = False,
    require_temperature: bool = False,
    declared_missing: Sequence[str] = (),
) -> tuple[str, ...]:
    """Validate weather step variables strictly without replacing missing values.

    Catches None, NaN/Inf, sentinel values (<= -900.0, e.g. -999), out-of-range
    humidity (< 0 or > 100), out-of-range wind direction (< 0 or > 360), and
    negative wind speed or precipitation. Never substitutes zero or prior values.
    """
    if weather_step is None:
        missing: list[str] = []
        if require_wind:
            missing.extend(["wind_speed_m_s", "wind_direction_from_deg"])
        if require_humidity:
            missing.append("relative_humidity_pct")
        if require_temperature:
            missing.append("temperature_c")
        if not missing:
            missing.append("weather_step")
        return tuple(missing)

    declared = {str(item).strip() for item in declared_missing if str(item).strip()}
    invalid: list[str] = []

    def _add_invalid(name: str) -> None:
        if name not in invalid:
            invalid.append(name)

    ws_val = getattr(weather_step, "wind_speed_m_s", None)
    if require_wind and ("wind_speed_m_s" in declared or "wind" in declared):
        _add_invalid("wind_speed_m_s")
    elif _is_missing_or_sentinel(ws_val):
        if require_wind:
            _add_invalid("wind_speed_m_s")
    elif float(ws_val) < 0.0:
        _add_invalid("wind_speed_m_s")

    wd_val = getattr(weather_step, "wind_direction_from_deg", None)
    if require_wind and ("wind_direction_from_deg" in declared or "wind" in declared):
        _add_invalid("wind_direction_from_deg")
    elif _is_missing_or_sentinel(wd_val):
        if require_wind:
            _add_invalid("wind_direction_from_deg")
    else:
        wd_f = float(wd_val)
        if wd_f < 0.0 or wd_f > 360.0:
            _add_invalid("wind_direction_from_deg")

    rh_val = getattr(weather_step, "relative_humidity_pct", None)
    if require_humidity and ("relative_humidity_pct" in declared or "humidity" in declared):
        _add_invalid("relative_humidity_pct")
    elif _is_missing_or_sentinel(rh_val):
        if require_humidity:
            _add_invalid("relative_humidity_pct")
    else:
        rh_f = float(rh_val)
        if rh_f < 0.0 or rh_f > 100.0:
            _add_invalid("relative_humidity_pct")

    temp_val = getattr(weather_step, "temperature_c", None)
    if require_temperature and ("temperature_c" in declared or "temperature" in declared):
        _add_invalid("temperature_c")
    elif _is_missing_or_sentinel(temp_val):
        if require_temperature:
            _add_invalid("temperature_c")

    precip_val = getattr(weather_step, "precipitation_mm_per_10min", None)
    if _is_missing_or_sentinel(precip_val) or float(precip_val) < 0.0:
        _add_invalid("precipitation_mm_per_10min")

    return tuple(invalid)


def generate_synthetic_weather_step(
    config: SyntheticWeatherConfig,
    step: int,
    *,
    step_minutes: int | None = None,
) -> WeatherStep:
    """Generate a deterministic, seeded, temporally continuous synthetic WeatherStep.

    Strictly step-indexed from ``config.start_step`` through ``step`` so calling
    this function for step ``k`` yields identical output regardless of prior
    call history. Always tags provenance explicitly as ``SYNTHETIC_FUTURE``.
    """
    if not _is_non_bool_int(step) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    if step < config.start_step:
        raise ValueError(
            f"Requested synthetic weather step {step} precedes config.start_step ({config.start_step})"
        )

    dt_min = int(config.step_minutes if step_minutes is None else step_minutes)
    if not _is_non_bool_int(dt_min) or dt_min <= 0:
        raise ValueError(f"step_minutes must be positive, got {dt_min!r}")

    shifts = {s_step: (s_spd, s_dir) for s_step, s_spd, s_dir in config.shift_schedule}
    rng = np.random.default_rng(int(config.seed))

    speed = float(config.initial_wind_speed_m_s)
    direction = float(config.initial_wind_direction_from_deg) % 360.0

    for k in range(config.start_step, step + 1):
        if k in shifts:
            speed, direction = shifts[k]
        elif k > config.start_step:
            ds = float(rng.normal(0.0, config.wind_speed_drift_std_m_s))
            dd = float(rng.normal(0.0, config.wind_dir_drift_std_deg))
            speed = max(0.0, min(_MAX_SYNTHETIC_WIND_SPEED_M_S, speed + ds))
            direction = (direction + dd) % 360.0

    elapsed_minutes = int(step) * dt_min
    phase = 2.0 * math.pi * ((elapsed_minutes % _DIURNAL_PERIOD_MINUTES) / _DIURNAL_PERIOD_MINUTES)
    temperature_c = float(
        config.base_temperature_c - config.diurnal_temp_amplitude_c * math.cos(phase)
    )
    relative_humidity_pct = float(
        max(
            0.0,
            min(
                100.0,
                config.base_relative_humidity_pct
                + config.diurnal_rh_amplitude_pct * math.cos(phase),
            ),
        )
    )

    return WeatherStep(
        step=int(step),
        elapsed_minutes=elapsed_minutes,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_m_s=float(speed),
        wind_direction_from_deg=float(direction),
        wind_direction_to_deg=wind_from_deg_to_to_deg(float(direction)),
        wind_grid_vector=wind_from_deg_to_grid_vector(float(direction)),
        precipitation_mm_per_10min=float(config.precipitation_mm_per_10min),
        provenance="SYNTHETIC_FUTURE",
        wind_reference_height_m=10.0,
        wind_height_semantics="10m_synthetic_future_continuation",
    )


def _elapsed_bounds(step: int, step_minutes: int) -> tuple[int, int]:
    start_min = int(step) * int(step_minutes)
    return start_min, start_min + int(step_minutes)


def _select_observed_candidate(
    timeline: WeatherTimeline,
    step: int,
    *,
    decision_step: int | None,
    causal_only: bool,
) -> tuple[ObservedWeatherRecord | None, str | None, str]:
    """Return latest eligible ObservedWeatherRecord for ``step`` or a causal rejection code."""
    step_matches = [rec for rec in timeline.observed if rec.valid_step == step]
    if not step_matches:
        return None, None, ""

    if causal_only and decision_step is not None:
        eligible = [
            rec
            for rec in step_matches
            if rec.valid_step <= decision_step
            and (rec.observation_step is None or rec.observation_step <= decision_step)
        ]
        if not eligible:
            return (
                None,
                "OBSERVED_FUTURE_REJECTED_BY_CAUSALITY",
                (
                    f"Observed weather for step {step} is non-causal at decision_step={decision_step} "
                    "(valid_step/observation_step > decision_step)."
                ),
            )
    else:
        eligible = step_matches

    eligible.sort(key=lambda r: (r.observation_step or 0, r.source), reverse=True)
    return eligible[0], None, ""


def _select_forecast_candidate(
    timeline: WeatherTimeline,
    step: int,
    *,
    effective_decision_step: int,
) -> tuple[ForecastWeatherRecord | None, str | None, str]:
    """Return latest-issued ForecastWeatherRecord with issue_step <= effective_decision_step."""
    step_matches = [rec for rec in timeline.forecasts if rec.valid_step == step]
    if not step_matches:
        return None, None, ""

    eligible = [rec for rec in step_matches if rec.issue_step <= effective_decision_step]
    if not eligible:
        earliest_issue = min(rec.issue_step for rec in step_matches)
        return (
            None,
            "FORECAST_FUTURE_ISSUE_REJECTED_BY_CAUSALITY",
            (
                f"Forecast(s) for valid_step={step} exist only from future issue_step>={earliest_issue} "
                f"> decision_step={effective_decision_step}."
            ),
        )

    eligible.sort(key=lambda r: (r.issue_step, r.forecast_id), reverse=True)
    return eligible[0], None, ""


def resolve_weather_for_step(
    timeline: WeatherTimeline,
    step: int,
    *,
    decision_step: int | None = None,
    causal_only: bool = False,
) -> WeatherResolutionResult:
    """Resolve valid weather forcing for ``step`` strictly respecting policy and causality.

    Never extrapolates the last observed step when weather is unavailable or
    invalid, and never permits synthetic future weather on a real dataset
    unless ``allow_on_real_dataset=True``.
    """
    if not _is_non_bool_int(step) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    if decision_step is not None and (not _is_non_bool_int(decision_step) or decision_step < 0):
        raise ValueError(
            f"decision_step must be a non-negative integer or None, got {decision_step!r}"
        )

    effective_decision_step = int(step if decision_step is None else decision_step)
    start_min, end_min = _elapsed_bounds(step, timeline.step_minutes)
    policy = timeline.continuation_policy

    attempted: list[str] = []
    missing_vars: list[str] = []
    reason_code = "WEATHER_INPUT_EXHAUSTED"
    detail_parts: list[str] = []

    def _record_missing(vars_bad: Sequence[str], code: str, detail: str) -> None:
        nonlocal reason_code
        for v in vars_bad:
            if v not in missing_vars:
                missing_vars.append(v)
        reason_code = code
        if detail:
            detail_parts.append(detail)

    # 1. Observed forcing (checked first under all policies).
    attempted.append(WeatherContinuationPolicy.CONTINUE_OBSERVED.value)
    obs_rec, obs_causal_code, obs_causal_detail = _select_observed_candidate(
        timeline,
        step,
        decision_step=decision_step,
        causal_only=causal_only,
    )
    if obs_rec is not None:
        bad_vars = validate_weather_variables(
            obs_rec.weather_step,
            require_wind=timeline.require_wind,
            require_humidity=timeline.require_humidity,
            require_temperature=timeline.require_temperature,
            declared_missing=obs_rec.missing_variables,
        )
        if not bad_vars:
            ws = obs_rec.weather_step
            return WeatherResolutionResult(
                step=int(step),
                status=WeatherContinuationStatus.CONTINUE_OBSERVED,
                category=WeatherInputCategory.OBSERVED,
                weather_step=ws,
                source=obs_rec.source,
                provenance=ws.provenance,
                is_synthetic=_is_synthetic_provenance_text(ws.provenance, obs_rec.source),
                valid_step=obs_rec.valid_step,
                decision_step=decision_step,
                causal_only=causal_only,
            )
        _record_missing(
            bad_vars,
            "OBSERVED_MISSING_REQUIRED_VARIABLES",
            f"Observed weather at step {step} invalid/missing variables: {list(bad_vars)}.",
        )
    elif obs_causal_code is not None:
        _record_missing((), obs_causal_code, obs_causal_detail)
    else:
        detail_parts.append(f"No observed weather record available for step {step}.")

    # Policy stop check: PAUSE_WEATHER_UNAVAILABLE pauses immediately when no valid observation exists.
    if policy == WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE:
        attempted.append(WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE.value)
        final_code = (
            reason_code
            if reason_code in {"OBSERVED_MISSING_REQUIRED_VARIABLES", "OBSERVED_FUTURE_REJECTED_BY_CAUSALITY"}
            else "PAUSE_WEATHER_UNAVAILABLE"
        )
        return WeatherResolutionResult(
            step=int(step),
            status=WeatherContinuationStatus.PAUSE_WEATHER_UNAVAILABLE,
            missing_report=WeatherMissingReport(
                step=int(step),
                elapsed_start_min=start_min,
                elapsed_end_min=end_min,
                missing_variables=tuple(missing_vars),
                reason_code=final_code,
                detail=" ".join(detail_parts).strip(),
                attempted_policies=tuple(attempted),
            ),
            decision_step=decision_step,
            causal_only=causal_only,
        )

    # 2. Forecast forcing (permitted under CONTINUE_FORECAST and CONTINUE_SYNTHETIC).
    if policy in {
        WeatherContinuationPolicy.CONTINUE_FORECAST,
        WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
    }:
        attempted.append(WeatherContinuationPolicy.CONTINUE_FORECAST.value)
        fc_rec, fc_causal_code, fc_causal_detail = _select_forecast_candidate(
            timeline,
            step,
            effective_decision_step=effective_decision_step,
        )
        if fc_rec is not None:
            bad_vars = validate_weather_variables(
                fc_rec.weather_step,
                require_wind=timeline.require_wind,
                require_humidity=timeline.require_humidity,
                require_temperature=timeline.require_temperature,
                declared_missing=fc_rec.missing_variables,
            )
            if not bad_vars:
                ws = fc_rec.weather_step
                lead_min = (
                    fc_rec.lead_minutes
                    if fc_rec.lead_minutes is not None
                    else int(fc_rec.lead_steps or 0) * timeline.step_minutes
                )
                return WeatherResolutionResult(
                    step=int(step),
                    status=WeatherContinuationStatus.CONTINUE_FORECAST,
                    category=WeatherInputCategory.FORECAST,
                    weather_step=ws,
                    source=fc_rec.source,
                    provenance=ws.provenance,
                    is_synthetic=_is_synthetic_provenance_text(ws.provenance, fc_rec.source),
                    issue_step=fc_rec.issue_step,
                    valid_step=fc_rec.valid_step,
                    lead_steps=fc_rec.lead_steps,
                    lead_minutes=lead_min,
                    uncertainty_note=fc_rec.uncertainty_note,
                    uncertainty_wind_speed_std=fc_rec.uncertainty_wind_speed_std,
                    uncertainty_wind_dir_std_deg=fc_rec.uncertainty_wind_dir_std_deg,
                    decision_step=decision_step,
                    causal_only=causal_only,
                )
            _record_missing(
                bad_vars,
                "FORECAST_MISSING_REQUIRED_VARIABLES",
                (
                    f"Forecast {fc_rec.forecast_id!r} (issue_step={fc_rec.issue_step}) "
                    f"at step {step} invalid/missing variables: {list(bad_vars)}."
                ),
            )
        elif fc_causal_code is not None:
            _record_missing((), fc_causal_code, fc_causal_detail)
        else:
            detail_parts.append(f"No forecast weather record available for valid_step={step}.")

    # 3. Synthetic future continuation (only when explicitly enabled via CONTINUE_SYNTHETIC).
    if policy == WeatherContinuationPolicy.CONTINUE_SYNTHETIC:
        attempted.append(WeatherContinuationPolicy.CONTINUE_SYNTHETIC.value)
        syn_cfg = timeline.synthetic_config
        if timeline.is_real_dataset and (syn_cfg is None or not syn_cfg.allow_on_real_dataset):
            _record_missing(
                (),
                "SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET",
                "Synthetic weather continuation is disabled on real datasets unless allow_on_real_dataset=True.",
            )
        elif syn_cfg is None:
            _record_missing(
                (),
                "SYNTHETIC_CONFIG_MISSING",
                "CONTINUE_SYNTHETIC selected without a SyntheticWeatherConfig.",
            )
        elif step < syn_cfg.start_step:
            _record_missing(
                (),
                "SYNTHETIC_BEFORE_START_STEP",
                f"Requested step {step} precedes synthetic_config.start_step={syn_cfg.start_step}.",
            )
        else:
            syn_ws = generate_synthetic_weather_step(
                syn_cfg,
                step,
                step_minutes=timeline.step_minutes,
            )
            bad_vars = validate_weather_variables(
                syn_ws,
                require_wind=timeline.require_wind,
                require_humidity=timeline.require_humidity,
                require_temperature=timeline.require_temperature,
            )
            if not bad_vars:
                return WeatherResolutionResult(
                    step=int(step),
                    status=WeatherContinuationStatus.CONTINUE_SYNTHETIC,
                    category=WeatherInputCategory.SYNTHETIC_FUTURE,
                    weather_step=syn_ws,
                    source=f"synthetic_seed:{syn_cfg.seed}",
                    provenance=syn_ws.provenance,
                    is_synthetic=True,
                    valid_step=int(step),
                    uncertainty_note=syn_cfg.uncertainty_note,
                    decision_step=decision_step,
                    causal_only=causal_only,
                )
            _record_missing(
                bad_vars,
                "SYNTHETIC_MISSING_REQUIRED_VARIABLES",
                f"Synthetic weather step {step} failed validation: {list(bad_vars)}.",
            )

    return WeatherResolutionResult(
        step=int(step),
        status=WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED,
        missing_report=WeatherMissingReport(
            step=int(step),
            elapsed_start_min=start_min,
            elapsed_end_min=end_min,
            missing_variables=tuple(missing_vars),
            reason_code=reason_code,
            detail=" ".join(detail_parts).strip(),
            attempted_policies=tuple(attempted),
        ),
        decision_step=decision_step,
        causal_only=causal_only,
    )


def project_causal_weather_timeline(
    timeline: WeatherTimeline,
    *,
    decision_step: int,
) -> WeatherTimeline:
    """Return a causally projected WeatherTimeline as of ``decision_step``.

    Strips future observations (``valid_step > decision_step`` or
    ``observation_step > decision_step``) and future-issued forecasts
    (``issue_step > decision_step``), while preserving forecasts issued at or
    before ``decision_step`` for future valid steps.
    """
    if not _is_non_bool_int(decision_step) or decision_step < 0:
        raise ValueError(
            f"decision_step must be a non-negative integer, got {decision_step!r}"
        )

    causal_observed = tuple(
        rec
        for rec in timeline.observed
        if rec.valid_step <= decision_step
        and (rec.observation_step is None or rec.observation_step <= decision_step)
    )
    causal_forecasts = tuple(
        rec for rec in timeline.forecasts if rec.issue_step <= decision_step
    )
    summary = (
        f"{timeline.provenance_summary} [causal_projected<=step_{decision_step}]".strip()
        if timeline.provenance_summary
        else f"causal_projected<=step_{decision_step}"
    )
    return WeatherTimeline(
        observed=causal_observed,
        forecasts=causal_forecasts,
        synthetic_config=timeline.synthetic_config,
        continuation_policy=timeline.continuation_policy,
        step_minutes=timeline.step_minutes,
        require_wind=timeline.require_wind,
        require_humidity=timeline.require_humidity,
        require_temperature=timeline.require_temperature,
        is_real_dataset=timeline.is_real_dataset,
        source_name=timeline.source_name,
        provenance_summary=summary,
    )


def _infer_is_real_dataset(dataset: FirelineDataset) -> bool:
    status_upper = (dataset.dataset_status or "").upper()
    name_lower = (dataset.dataset_name or "").lower()
    if "SYNTHETIC" in status_upper or "CONTROLLED" in status_upper:
        return False
    if "REAL" in status_upper or "real_ooty" in name_lower or "real geospatial" in name_lower:
        return True
    has_non_synthetic_terrain = any(
        lyr.provenance.kind in {ProvenanceKind.MEASURED, ProvenanceKind.DERIVED}
        for lyr in dataset.layers.values()
    )
    has_synthetic_terrain = any(
        lyr.provenance.is_synthetic for lyr in dataset.layers.values()
    )
    return has_non_synthetic_terrain and not has_synthetic_terrain


def _safe_float(value: Any) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _row_to_weather_step(row: pd.Series, *, step_minutes: int, wind_ref_h: float | None, wind_h_sem: str) -> tuple[WeatherStep, tuple[str, ...]]:
    step = int(row["step"])
    elapsed = int(row["elapsed_minutes"]) if "elapsed_minutes" in row and not pd.isna(row["elapsed_minutes"]) else step * step_minutes
    temp_c = _safe_float(row.get("temperature_c"))
    rh_pct = _safe_float(row.get("relative_humidity_pct"))
    ws = _safe_float(row.get("wind_speed_m_s"))
    wd = _safe_float(row.get("wind_direction_from_deg"))
    precip = _safe_float(row.get("precipitation_mm_per_10min"))
    prov = str(row.get("provenance", "UNKNOWN")).strip() or "UNKNOWN"

    declared_missing: list[str] = []
    for col in (
        "temperature_c",
        "relative_humidity_pct",
        "wind_speed_m_s",
        "wind_direction_from_deg",
        "precipitation_mm_per_10min",
    ):
        val = row.get(col)
        if _is_missing_or_sentinel(val):
            declared_missing.append(col)

    if math.isfinite(wd) and wd > _SENTINEL_MISSING_THRESHOLD and 0.0 <= wd <= 360.0:
        to_deg = wind_from_deg_to_to_deg(wd)
        grid_vec = wind_from_deg_to_grid_vector(wd)
    else:
        to_deg = float("nan")
        grid_vec = (float("nan"), float("nan"))

    return (
        WeatherStep(
            step=step,
            elapsed_minutes=elapsed,
            temperature_c=temp_c,
            relative_humidity_pct=rh_pct,
            wind_speed_m_s=ws,
            wind_direction_from_deg=wd,
            wind_direction_to_deg=to_deg,
            wind_grid_vector=grid_vec,
            precipitation_mm_per_10min=precip,
            provenance=prov,
            wind_reference_height_m=wind_ref_h,
            wind_height_semantics=wind_h_sem,
        ),
        tuple(declared_missing),
    )


def weather_timeline_from_dataset(
    dataset: FirelineDataset,
    *,
    policy: WeatherContinuationPolicy = WeatherContinuationPolicy.CONTINUE_OBSERVED,
    synthetic_config: SyntheticWeatherConfig | None = None,
    require_wind: bool = True,
    require_humidity: bool = False,
    require_temperature: bool = False,
    category: WeatherInputCategory | None = None,
    is_real_dataset: bool | None = None,
) -> WeatherTimeline:
    """Lift ``dataset.weather`` into an immutable ``WeatherTimeline``.

    Preserves synthetic vs measured/estimated provenance and ``is_real_dataset``
    strictly without inventing missing steps or values.
    """
    real_flag = _infer_is_real_dataset(dataset) if is_real_dataset is None else bool(is_real_dataset)
    weather = dataset.weather
    step_minutes = weather.step_minutes if weather is not None else dataset.grid.step_minutes

    if weather is None:
        return WeatherTimeline(
            observed=(),
            forecasts=(),
            synthetic_config=synthetic_config,
            continuation_policy=policy,
            step_minutes=step_minutes,
            require_wind=require_wind,
            require_humidity=require_humidity,
            require_temperature=require_temperature,
            is_real_dataset=real_flag,
            source_name=dataset.dataset_name,
            provenance_summary="no_weather_attached",
        )

    prov = weather.provenance
    prov_kind = prov.kind if prov is not None else ProvenanceKind.UNKNOWN
    prov_source = prov.source_name if prov is not None else "dataset.weather"
    source_label = f"{prov_kind.value}:{prov_source}"

    target_category = WeatherInputCategory.OBSERVED if category is None else category
    if target_category == WeatherInputCategory.SYNTHETIC_FUTURE and synthetic_config is None:
        raise ValueError(
            "category=SYNTHETIC_FUTURE requires synthetic_config when lifting a dataset; "
            "use OBSERVED or FORECAST for existing WeatherSeries tables."
        )

    observed_records: list[ObservedWeatherRecord] = []
    forecast_records: list[ForecastWeatherRecord] = []

    for _, row in weather.records.iterrows():
        ws, declared_missing = _row_to_weather_step(
            row,
            step_minutes=step_minutes,
            wind_ref_h=weather.wind_reference_height_m,
            wind_h_sem=weather.wind_height_semantics,
        )
        all_vars = (
            "wind_speed_m_s",
            "wind_direction_from_deg",
            "temperature_c",
            "relative_humidity_pct",
            "precipitation_mm_per_10min",
        )
        avail_vars = tuple(v for v in all_vars if v not in declared_missing)

        if target_category == WeatherInputCategory.FORECAST:
            forecast_records.append(
                ForecastWeatherRecord(
                    weather_step=ws,
                    forecast_id=f"{prov_source}:issue0",
                    issue_step=0,
                    valid_step=ws.step,
                    lead_steps=ws.step,
                    lead_minutes=ws.step * step_minutes,
                    source=source_label,
                    uncertainty_note=(
                        prov.uncertainty_note if prov is not None and prov.uncertainty_note else "DATASET_FORECAST"
                    ),
                    variables_available=avail_vars,
                    missing_variables=declared_missing,
                )
            )
        elif target_category == WeatherInputCategory.OBSERVED:
            observed_records.append(
                ObservedWeatherRecord(
                    weather_step=ws,
                    observation_step=ws.step,
                    valid_interval_start_min=ws.elapsed_minutes,
                    valid_interval_end_min=ws.elapsed_minutes + step_minutes,
                    source=source_label,
                    variables_available=avail_vars,
                    quality_flag="MISSING_FIELDS" if declared_missing else "OK",
                    missing_variables=declared_missing,
                )
            )

    return WeatherTimeline(
        observed=tuple(observed_records),
        forecasts=tuple(forecast_records),
        synthetic_config=synthetic_config,
        continuation_policy=policy,
        step_minutes=step_minutes,
        require_wind=require_wind,
        require_humidity=require_humidity,
        require_temperature=require_temperature,
        is_real_dataset=real_flag,
        source_name=source_label,
        provenance_summary=f"{prov_kind.value}:{prov_source} (is_real_dataset={real_flag})",
    )


def summarize_weather_coverage(
    timeline: WeatherTimeline,
    *,
    current_step: int = 0,
    requested_horizon_steps: int = 72,
    decision_step: int | None = None,
    causal_only: bool = False,
) -> WeatherCoverageSummary:
    """Summarize weather availability and provenance over ``[current_step, requested_horizon_steps)``."""
    if not _is_non_bool_int(current_step) or current_step < 0:
        raise ValueError(f"current_step must be a non-negative integer, got {current_step!r}")
    if not _is_non_bool_int(requested_horizon_steps) or requested_horizon_steps < 0:
        raise ValueError(
            "requested_horizon_steps must be a non-negative integer, "
            f"got {requested_horizon_steps!r}"
        )

    observed_steps: list[int] = []
    forecast_steps: list[int] = []
    synthetic_steps: list[int] = []
    missing_steps: list[int] = []
    active_sources: list[str] = []

    contiguous_steps = 0
    covered_until: int | None = None
    first_missing_step: int | None = None
    first_missing_report: WeatherMissingReport | None = None
    still_contiguous = True

    for step in range(current_step, requested_horizon_steps):
        res = resolve_weather_for_step(
            timeline,
            step,
            decision_step=decision_step,
            causal_only=causal_only,
        )
        if res.is_available and res.category is not None:
            if res.category == WeatherInputCategory.OBSERVED:
                observed_steps.append(step)
            elif res.category == WeatherInputCategory.FORECAST:
                forecast_steps.append(step)
            elif res.category == WeatherInputCategory.SYNTHETIC_FUTURE:
                synthetic_steps.append(step)
            if res.category.value not in active_sources:
                active_sources.append(res.category.value)
            if still_contiguous:
                contiguous_steps += 1
                covered_until = step
        else:
            missing_steps.append(step)
            if still_contiguous:
                still_contiguous = False
                first_missing_step = step
                first_missing_report = res.missing_report

    available_count = len(observed_steps) + len(forecast_steps) + len(synthetic_steps)
    covers_all = first_missing_step is None
    synthetic_permitted = (not timeline.is_real_dataset) or (
        timeline.synthetic_config is not None and timeline.synthetic_config.allow_on_real_dataset
    )

    return WeatherCoverageSummary(
        current_step=int(current_step),
        requested_horizon_steps=int(requested_horizon_steps),
        step_minutes=timeline.step_minutes,
        contiguous_horizon_steps=contiguous_steps,
        available_steps_in_window=available_count,
        covered_until_step=covered_until,
        first_missing_step=first_missing_step,
        observed_steps=tuple(observed_steps),
        forecast_steps=tuple(forecast_steps),
        synthetic_steps=tuple(synthetic_steps),
        missing_steps=tuple(missing_steps),
        observed_count=len(observed_steps),
        forecast_count=len(forecast_steps),
        synthetic_count=len(synthetic_steps),
        missing_count=len(missing_steps),
        covers_requested_horizon=covers_all,
        continuation_available=(contiguous_steps > 0),
        continuation_policy=timeline.continuation_policy,
        active_sources=tuple(active_sources),
        first_missing_report=first_missing_report,
        causal_only=causal_only,
        decision_step=decision_step,
        is_real_dataset=timeline.is_real_dataset,
        synthetic_permitted=synthetic_permitted,
    )

"""Unit tests for FIRELINE weather continuity, causality, validation, and synthetic future."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    WeatherSeries,
    WeatherStep,
    load_dev_dataset,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    ObservedWeatherRecord,
    SyntheticWeatherConfig,
    WeatherContinuationPolicy,
    WeatherContinuationStatus,
    WeatherInputCategory,
    WeatherTimeline,
)
from fireline.data.weather_continuity import (
    generate_synthetic_weather_step,
    project_causal_weather_timeline,
    resolve_weather_for_step,
    summarize_weather_coverage,
    validate_weather_variables,
    weather_timeline_from_dataset,
)


def _make_step(
    step: int,
    *,
    step_minutes: int = 10,
    temperature_c: float = 24.0,
    relative_humidity_pct: float = 45.0,
    wind_speed_m_s: float = 5.5,
    wind_direction_from_deg: float = 240.0,
    precipitation_mm_per_10min: float = 0.0,
    provenance: str = "MEASURED_AWS",
) -> WeatherStep:
    if math.isfinite(wind_direction_from_deg) and 0.0 <= wind_direction_from_deg <= 360.0:
        to_deg = wind_from_deg_to_to_deg(wind_direction_from_deg)
        gvec = wind_from_deg_to_grid_vector(wind_direction_from_deg)
    else:
        to_deg = float("nan")
        gvec = (float("nan"), float("nan"))
    return WeatherStep(
        step=step,
        elapsed_minutes=step * step_minutes,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_m_s=wind_speed_m_s,
        wind_direction_from_deg=wind_direction_from_deg,
        wind_direction_to_deg=to_deg,
        wind_grid_vector=gvec,
        precipitation_mm_per_10min=precipitation_mm_per_10min,
        provenance=provenance,
    )


def _make_minimal_real_dataset(*, with_weather: bool = False) -> FirelineDataset:
    grid = GridSpec(rows=8, cols=8, horizon_steps=72)
    dem_prov = LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name="Copernicus DEM GLO-30",
        units="m",
    )
    elev = Layer2D(
        name="elevation_m",
        data=np.full((8, 8), 2100.0, dtype=np.float32),
        units="m",
        provenance=dem_prov,
    )
    weather = None
    if with_weather:
        rows = [
            {
                "step": s,
                "elapsed_minutes": s * 10,
                "temperature_c": 22.0,
                "relative_humidity_pct": 52.0,
                "wind_speed_m_s": 4.2,
                "wind_direction_from_deg": 230.0,
                "precipitation_mm_per_10min": 0.0,
                "provenance": "ESTIMATED_ERA5_LAND",
            }
            for s in range(12)
        ]
        weather = WeatherSeries(
            records=pd.DataFrame(rows),
            step_minutes=10,
            provenance=LayerProvenance(
                kind=ProvenanceKind.ESTIMATED,
                source_name="ERA5-Land regional forcing",
                units="mixed",
            ),
        )
    return FirelineDataset(
        dataset_name="Real Ooty Public Test",
        dataset_status="REAL_PARTIAL_PUBLIC_LAYERS",
        grid=grid,
        layers={"elevation_m": elev},
        weather=weather,
    )


# ---------------------------------------------------------------------------
# 1. Variable validation: NaN / Inf / -999 / None / out-of-range
# ---------------------------------------------------------------------------


def test_validate_weather_variables_catches_missing_sentinels_and_ranges() -> None:
    valid = _make_step(0)
    assert (
        validate_weather_variables(
            valid,
            require_wind=True,
            require_humidity=True,
            require_temperature=True,
        )
        == ()
    )

    # None WeatherStep
    assert validate_weather_variables(None, require_wind=True, require_humidity=True) == (
        "wind_speed_m_s",
        "wind_direction_from_deg",
        "relative_humidity_pct",
    )

    # NaN / Inf / -999 / negative wind
    ws_nan = _make_step(1, wind_speed_m_s=float("nan"))
    assert "wind_speed_m_s" in validate_weather_variables(ws_nan, require_wind=True)

    ws_inf = _make_step(1, wind_direction_from_deg=float("inf"))
    assert "wind_direction_from_deg" in validate_weather_variables(ws_inf, require_wind=True)

    ws_sentinel = _make_step(1, wind_speed_m_s=-999.0, wind_direction_from_deg=-999.0)
    assert validate_weather_variables(ws_sentinel, require_wind=True) == (
        "wind_speed_m_s",
        "wind_direction_from_deg",
    )

    ws_neg_wind = _make_step(1, wind_speed_m_s=-0.5)
    assert "wind_speed_m_s" in validate_weather_variables(ws_neg_wind, require_wind=True)

    ws_neg_precip = _make_step(1, precipitation_mm_per_10min=-1.2)
    assert "precipitation_mm_per_10min" in validate_weather_variables(ws_neg_precip)

    # Out-of-range humidity (<0 or >100) vs missing humidity (-999 / NaN)
    ws_bad_rh_high = _make_step(2, relative_humidity_pct=105.0)
    assert "relative_humidity_pct" in validate_weather_variables(
        ws_bad_rh_high, require_humidity=True
    )
    assert "relative_humidity_pct" in validate_weather_variables(
        ws_bad_rh_high, require_humidity=False
    )

    ws_bad_rh_low = _make_step(2, relative_humidity_pct=-5.0)
    assert "relative_humidity_pct" in validate_weather_variables(
        ws_bad_rh_low, require_humidity=True
    )

    ws_missing_rh = _make_step(2, relative_humidity_pct=-999.0)
    assert validate_weather_variables(ws_missing_rh, require_humidity=False) == ()
    assert validate_weather_variables(ws_missing_rh, require_humidity=True) == (
        "relative_humidity_pct",
    )

    ws_missing_temp = _make_step(2, temperature_c=float("nan"))
    assert validate_weather_variables(ws_missing_temp, require_temperature=False) == ()
    assert validate_weather_variables(ws_missing_temp, require_temperature=True) == (
        "temperature_c",
    )

    # declared_missing overrides even numeric fields
    assert validate_weather_variables(
        valid,
        require_wind=True,
        require_humidity=True,
        declared_missing=("wind_speed_m_s", "relative_humidity_pct"),
    ) == ("wind_speed_m_s", "relative_humidity_pct")


def test_resolve_rejects_missing_wind_humidity_and_never_extrapolates() -> None:
    obs = (
        ObservedWeatherRecord(weather_step=_make_step(0, wind_speed_m_s=6.0), source="aws"),
        ObservedWeatherRecord(weather_step=_make_step(1, wind_speed_m_s=-999.0), source="aws"),
        ObservedWeatherRecord(
            weather_step=_make_step(2, relative_humidity_pct=float("nan")),
            source="aws",
        ),
    )
    timeline = WeatherTimeline(
        observed=obs,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_OBSERVED,
        require_wind=True,
        require_humidity=True,
    )

    r0 = resolve_weather_for_step(timeline, 0)
    assert r0.is_available
    assert r0.status == WeatherContinuationStatus.CONTINUE_OBSERVED
    assert r0.weather_step is not None and r0.weather_step.wind_speed_m_s == 6.0

    # Step 1: -999 wind rejected; must NOT extrapolate step 0
    r1 = resolve_weather_for_step(timeline, 1)
    assert not r1.is_available
    assert r1.exhausted
    assert r1.weather_step is None
    assert r1.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED
    assert r1.missing_report is not None
    assert "wind_speed_m_s" in r1.missing_report.missing_variables
    assert r1.missing_report.reason_code == "OBSERVED_MISSING_REQUIRED_VARIABLES"

    # Step 2: NaN required humidity rejected
    r2 = resolve_weather_for_step(timeline, 2)
    assert not r2.is_available
    assert r2.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED
    assert r2.missing_report is not None
    assert "relative_humidity_pct" in r2.missing_report.missing_variables

    # Step 3: past end of observations -> NEVER extrapolates last observed step
    r3 = resolve_weather_for_step(timeline, 3)
    assert not r3.is_available
    assert r3.weather_step is None
    assert r3.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED
    assert r3.missing_report is not None
    assert r3.missing_report.step == 3
    assert r3.missing_report.elapsed_start_min == 30
    assert r3.missing_report.elapsed_end_min == 40
    assert r3.missing_report.reason_code == "WEATHER_INPUT_EXHAUSTED"


def test_continue_observed_does_not_leak_forecast_or_synthetic() -> None:
    observed = (ObservedWeatherRecord(weather_step=_make_step(0), observation_step=0),)
    forecasts = (
        ForecastWeatherRecord(
            weather_step=_make_step(1, provenance="FORECAST_NWP"),
            forecast_id="fc0",
            issue_step=0,
            valid_step=1,
        ),
    )
    syn_cfg = SyntheticWeatherConfig(seed=1, start_step=1)
    timeline = WeatherTimeline(
        observed=observed,
        forecasts=forecasts,
        synthetic_config=syn_cfg,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_OBSERVED,
    )
    r1 = resolve_weather_for_step(timeline, 1)
    assert not r1.is_available
    assert r1.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED

    # CONTINUE_FORECAST must NOT fall back to synthetic at step 2
    tl_fc = timeline.with_policy(WeatherContinuationPolicy.CONTINUE_FORECAST)
    r1_fc = resolve_weather_for_step(tl_fc, 1)
    assert r1_fc.is_available
    assert r1_fc.status == WeatherContinuationStatus.CONTINUE_FORECAST
    r2_fc = resolve_weather_for_step(tl_fc, 2)
    assert not r2_fc.is_available
    assert r2_fc.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED


def test_contract_validation_and_dataset_forecast_lifting() -> None:
    with pytest.raises(ValueError, match="cannot precede issue_step"):
        ForecastWeatherRecord(
            weather_step=_make_step(3),
            issue_step=5,
            valid_step=3,
        )

    with pytest.raises(ValueError, match="shift_schedule"):
        SyntheticWeatherConfig(
            seed=1,
            start_step=10,
            shift_schedule=((5, 6.0, 180.0),),
        )

    ds = load_dev_dataset()
    tl_fc = weather_timeline_from_dataset(
        ds,
        policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        category=WeatherInputCategory.FORECAST,
    )
    assert len(tl_fc.observed) == 0
    assert len(tl_fc.forecasts) == 72
    r5 = resolve_weather_for_step(tl_fc, 5, decision_step=0, causal_only=True)
    assert r5.is_available
    assert r5.status == WeatherContinuationStatus.CONTINUE_FORECAST
    assert r5.lead_steps == 5
    assert r5.lead_minutes == 50
    assert isinstance(r5.to_dict(), dict)


# ---------------------------------------------------------------------------
# 2. Observed -> Forecast handoff & strict issue/valid time causality
# ---------------------------------------------------------------------------


def test_observed_to_forecast_handoff_and_latest_eligible_issue_selection() -> None:
    observed = tuple(
        ObservedWeatherRecord(
            weather_step=_make_step(s, wind_speed_m_s=4.0 + 0.1 * s, provenance="MEASURED_AWS"),
            observation_step=s,
            source="aws_station",
        )
        for s in range(15)
    )
    forecasts = (
        ForecastWeatherRecord(
            weather_step=_make_step(16, wind_speed_m_s=7.0, provenance="FORECAST_NWP"),
            forecast_id="nwp_issue0",
            issue_step=0,
            valid_step=16,
            lead_steps=16,
            lead_minutes=160,
            source="nwp_run_00z",
            uncertainty_wind_speed_std=1.2,
            uncertainty_wind_dir_std_deg=15.0,
        ),
        ForecastWeatherRecord(
            weather_step=_make_step(16, wind_speed_m_s=8.5, provenance="FORECAST_NWP"),
            forecast_id="nwp_issue10",
            issue_step=10,
            valid_step=16,
            lead_steps=6,
            lead_minutes=60,
            source="nwp_run_10",
            uncertainty_wind_speed_std=0.6,
            uncertainty_wind_dir_std_deg=8.0,
        ),
        ForecastWeatherRecord(
            weather_step=_make_step(16, wind_speed_m_s=11.0, provenance="FORECAST_NWP"),
            forecast_id="nwp_issue14",
            issue_step=14,
            valid_step=16,
            lead_steps=2,
            lead_minutes=20,
            source="nwp_run_14",
            uncertainty_wind_speed_std=0.3,
            uncertainty_wind_dir_std_deg=5.0,
        ),
    )

    timeline = WeatherTimeline(
        observed=observed,
        forecasts=forecasts,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )

    # At decision_step=12, causal_only=True:
    # Step 10 uses observed (valid_step 10 <= 12)
    r10 = resolve_weather_for_step(timeline, 10, decision_step=12, causal_only=True)
    assert r10.status == WeatherContinuationStatus.CONTINUE_OBSERVED
    assert r10.category == WeatherInputCategory.OBSERVED
    assert r10.weather_step is not None and math.isclose(r10.weather_step.wind_speed_m_s, 5.0)

    # Step 14 has an observed record in timeline, MUST NOT be used when decision_step=12 & causal_only=True
    r14 = resolve_weather_for_step(timeline, 14, decision_step=12, causal_only=True)
    assert not r14.is_available
    assert r14.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED
    assert r14.missing_report is not None
    assert r14.missing_report.reason_code == "OBSERVED_FUTURE_REJECTED_BY_CAUSALITY"

    # Step 16: future observed does not exist; future forecast issue_step=14 > 12 MUST be rejected;
    # latest eligible issue_step <= 12 is issue_step=10 (8.5 m/s)
    r16_at_12 = resolve_weather_for_step(timeline, 16, decision_step=12, causal_only=True)
    assert r16_at_12.is_available
    assert r16_at_12.status == WeatherContinuationStatus.CONTINUE_FORECAST
    assert r16_at_12.category == WeatherInputCategory.FORECAST
    assert r16_at_12.issue_step == 10
    assert r16_at_12.lead_steps == 6
    assert r16_at_12.lead_minutes == 60
    assert r16_at_12.weather_step is not None
    assert math.isclose(r16_at_12.weather_step.wind_speed_m_s, 8.5)

    # When decision_step=14, issue_step=14 becomes eligible and wins
    r16_at_14 = resolve_weather_for_step(timeline, 16, decision_step=14, causal_only=True)
    assert r16_at_14.is_available
    assert r16_at_14.issue_step == 14
    assert r16_at_14.weather_step is not None
    assert math.isclose(r16_at_14.weather_step.wind_speed_m_s, 11.0)

    # If ONLY future-issued forecasts exist for valid_step=20, causal lookup rejects them
    future_only = WeatherTimeline(
        forecasts=(
            ForecastWeatherRecord(
                weather_step=_make_step(20, provenance="FORECAST_NWP"),
                forecast_id="future_fc",
                issue_step=15,
                valid_step=20,
            ),
        ),
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )
    r20 = resolve_weather_for_step(future_only, 20, decision_step=12, causal_only=True)
    assert not r20.is_available
    assert r20.missing_report is not None
    assert r20.missing_report.reason_code == "FORECAST_FUTURE_ISSUE_REJECTED_BY_CAUSALITY"


def test_project_causal_weather_timeline_strips_future_observations_and_future_forecasts() -> None:
    observed = tuple(
        ObservedWeatherRecord(weather_step=_make_step(s), observation_step=s) for s in range(20)
    )
    forecasts = (
        ForecastWeatherRecord(weather_step=_make_step(15), forecast_id="fc5", issue_step=5, valid_step=15),
        ForecastWeatherRecord(weather_step=_make_step(15), forecast_id="fc10", issue_step=10, valid_step=15),
        ForecastWeatherRecord(weather_step=_make_step(18), forecast_id="fc14", issue_step=14, valid_step=18),
    )
    timeline = WeatherTimeline(
        observed=observed,
        forecasts=forecasts,
        continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
    )

    projected = project_causal_weather_timeline(timeline, decision_step=10)
    assert projected.observed_steps == tuple(range(11))
    assert all(rec.valid_step <= 10 for rec in projected.observed)
    assert [rec.forecast_id for rec in projected.forecasts] == ["fc5", "fc10"]


# ---------------------------------------------------------------------------
# 3. Synthetic future weather: determinism, continuity, wind shifts, policy & real safeguard
# ---------------------------------------------------------------------------


def test_synthetic_weather_step_deterministic_seeded_continuity_and_shifts() -> None:
    cfg = SyntheticWeatherConfig(
        seed=12345,
        step_minutes=10,
        start_step=72,
        initial_wind_speed_m_s=6.0,
        initial_wind_direction_from_deg=240.0,
        wind_speed_drift_std_m_s=0.3,
        wind_dir_drift_std_deg=4.0,
        shift_schedule=((80, 10.5, 65.0),),
    )

    # Start step matches exact initial wind
    s72 = generate_synthetic_weather_step(cfg, 72)
    assert s72.provenance == "SYNTHETIC_FUTURE"
    assert s72.elapsed_minutes == 720
    assert math.isclose(s72.wind_speed_m_s, 6.0)
    assert math.isclose(s72.wind_direction_from_deg, 240.0)

    # Calling step 85 directly matches sequential generation and is strictly reproducible
    seq = [generate_synthetic_weather_step(cfg, s) for s in range(72, 90)]
    s85_direct = generate_synthetic_weather_step(cfg, 85)
    assert s85_direct == seq[85 - 72]

    # Scheduled shift at step 80 lands at target (10.5 m/s, 65 deg)
    s80 = seq[80 - 72]
    assert math.isclose(s80.wind_speed_m_s, 10.5)
    assert math.isclose(s80.wind_direction_from_deg, 65.0)

    # Different seed alters drifted trajectory
    cfg_other = SyntheticWeatherConfig(
        seed=999,
        step_minutes=10,
        start_step=72,
        initial_wind_speed_m_s=6.0,
        initial_wind_direction_from_deg=240.0,
        wind_speed_drift_std_m_s=0.3,
        wind_dir_drift_std_deg=4.0,
        shift_schedule=((80, 10.5, 65.0),),
    )
    assert generate_synthetic_weather_step(cfg_other, 78) != seq[78 - 72]


def test_real_dataset_blocks_synthetic_continuation_unless_explicitly_allowed() -> None:
    real_ds = _make_minimal_real_dataset(with_weather=True)
    syn_cfg = SyntheticWeatherConfig(
        seed=7,
        start_step=12,
        initial_wind_speed_m_s=4.2,
        initial_wind_direction_from_deg=230.0,
        allow_on_real_dataset=False,
    )

    tl_blocked = weather_timeline_from_dataset(
        real_ds,
        policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC,
        synthetic_config=syn_cfg,
    )
    assert tl_blocked.is_real_dataset is True

    # Observed step 5 still resolves with ESTIMATED provenance preserved
    r5 = resolve_weather_for_step(tl_blocked, 5)
    assert r5.is_available
    assert r5.status == WeatherContinuationStatus.CONTINUE_OBSERVED
    assert r5.is_synthetic is False
    assert "ESTIMATED" in r5.provenance

    # Step 12 MUST fail closed on real dataset when allow_on_real_dataset=False
    r12 = resolve_weather_for_step(tl_blocked, 12)
    assert not r12.is_available
    assert r12.status == WeatherContinuationStatus.WEATHER_INPUT_EXHAUSTED
    assert r12.missing_report is not None
    assert r12.missing_report.reason_code == "SYNTHETIC_NOT_PERMITTED_ON_REAL_DATASET"

    # Explicit opt-in allow_on_real_dataset=True enables synthetic continuation
    syn_opt_in = SyntheticWeatherConfig(
        seed=7,
        start_step=12,
        initial_wind_speed_m_s=4.2,
        initial_wind_direction_from_deg=230.0,
        allow_on_real_dataset=True,
    )
    tl_allowed = tl_blocked.with_synthetic_config(syn_opt_in)
    r12_ok = resolve_weather_for_step(tl_allowed, 12)
    assert r12_ok.is_available
    assert r12_ok.status == WeatherContinuationStatus.CONTINUE_SYNTHETIC
    assert r12_ok.category == WeatherInputCategory.SYNTHETIC_FUTURE
    assert r12_ok.is_synthetic is True
    assert r12_ok.provenance == "SYNTHETIC_FUTURE"


# ---------------------------------------------------------------------------
# 4. Dataset lifting, PAUSE_WEATHER_UNAVAILABLE, and coverage summary
# ---------------------------------------------------------------------------


def test_weather_timeline_from_dev_dataset_preserves_synthetic_provenance_and_coverage() -> None:
    ds = load_dev_dataset()
    tl_obs = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_OBSERVED
    )
    assert tl_obs.is_real_dataset is False
    assert tl_obs.observed_steps == tuple(range(72))

    # Synthetic dev weather must stay flagged as synthetic provenance
    r0 = resolve_weather_for_step(tl_obs, 0)
    assert r0.is_available
    assert r0.is_synthetic is True
    assert "SYNTHETIC" in r0.provenance

    # Exhausts cleanly at step 72 under CONTINUE_OBSERVED
    cov_72_100 = summarize_weather_coverage(
        tl_obs, current_step=0, requested_horizon_steps=100
    )
    assert cov_72_100.contiguous_horizon_steps == 72
    assert cov_72_100.covered_until_step == 71
    assert cov_72_100.first_missing_step == 72
    assert cov_72_100.covers_requested_horizon is False
    assert cov_72_100.observed_count == 72
    assert cov_72_100.missing_count == 28

    # PAUSE_WEATHER_UNAVAILABLE returns PAUSE_WEATHER_UNAVAILABLE at step 72
    tl_pause = tl_obs.with_policy(WeatherContinuationPolicy.PAUSE_WEATHER_UNAVAILABLE)
    r72_pause = resolve_weather_for_step(tl_pause, 72)
    assert not r72_pause.is_available
    assert r72_pause.status == WeatherContinuationStatus.PAUSE_WEATHER_UNAVAILABLE
    assert r72_pause.missing_report is not None
    assert r72_pause.missing_report.reason_code == "PAUSE_WEATHER_UNAVAILABLE"

    # Extending with synthetic config under CONTINUE_SYNTHETIC covers full 144-step horizon
    last_ws = ds.weather.get_step(71)
    syn_cfg = SyntheticWeatherConfig(
        seed=2026,
        start_step=72,
        initial_wind_speed_m_s=last_ws.wind_speed_m_s,
        initial_wind_direction_from_deg=last_ws.wind_direction_from_deg,
    )
    tl_ext = tl_obs.with_synthetic_config(
        syn_cfg, policy=WeatherContinuationPolicy.CONTINUE_SYNTHETIC
    )
    cov_144 = summarize_weather_coverage(
        tl_ext, current_step=0, requested_horizon_steps=144
    )
    assert cov_144.covers_requested_horizon is True
    assert cov_144.observed_count == 72
    assert cov_144.synthetic_count == 72
    assert cov_144.missing_count == 0
    assert cov_144.active_sources == ("OBSERVED", "SYNTHETIC_FUTURE")

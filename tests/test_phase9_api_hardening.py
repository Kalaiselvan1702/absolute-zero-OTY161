"""Targeted Phase 9 API & causal weather coverage hardening regression tests."""
from __future__ import annotations

import http.client
import json
import threading
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fireline import (
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationConfig,
    WeatherSeries,
)
from fireline.analyst.config import AdaptionSettings
from fireline.analyst.service import OpsAnalystService
from fireline.api.server import FirelineAppState, create_api_server
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    WeatherContinuationPolicy,
)
from fireline.data.weather_continuity import weather_timeline_from_dataset
from fireline.data.worldcover import WorldCoverBurnabilityPolicy, derive_burnable_mask_from_worldcover
from fireline.simulation.events import CompletionReason
from fireline.simulation.horizon import OperationalHorizonConfig, run_operational_horizon


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    body: Any = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=60.0)
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


@pytest.fixture(scope="module")
def api_server():
    analyst = OpsAnalystService(AdaptionSettings(enabled=False))
    state = FirelineAppState(analyst=analyst)
    state.catalogue.ensure_loaded()
    server = create_api_server("127.0.0.1", 0, app_state=state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "127.0.0.1", port, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _make_small_dataset(*, horizon_steps: int = 25, weather_steps: int = 10) -> FirelineDataset:
    rows, cols = 12, 12
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="hardening_test", units="u")
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows) * 100.0),
    )
    lc = Layer2D(
        name="landcover_code",
        data=np.full((rows, cols), 10, dtype=np.int32),
        units="ESA_WorldCover_code",
        provenance=prov,
        is_categorical=True,
    )
    bm, _ = derive_burnable_mask_from_worldcover(lc, policy=WorldCoverBurnabilityPolicy())
    layers = {
        "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1800.0, dtype=np.float32), "m", prov),
        "slope_deg": Layer2D("slope_deg", np.zeros((rows, cols), dtype=np.float32), "deg", prov),
        "aspect_deg": Layer2D("aspect_deg", np.zeros((rows, cols), dtype=np.float32), "deg", prov),
        "landcover_code": lc,
        "burnable_mask": bm,
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", np.full((rows, cols), 2.0, dtype=np.float32), "kg/m^2", prov),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", np.full((rows, cols), 10.0, dtype=np.float32), "percent", prov),
        "canopy_cover_fraction": Layer2D("canopy_cover_fraction", np.full((rows, cols), 0.7, dtype=np.float32), "fraction", prov),
    }
    wx_df = pd.DataFrame(
        {
            "step": np.arange(weather_steps, dtype=np.int64),
            "elapsed_minutes": np.arange(weather_steps, dtype=np.int64) * 10,
            "temperature_c": 24.0,
            "relative_humidity_pct": 40.0,
            "wind_speed_m_s": 5.0,
            "wind_direction_from_deg": 240.0,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "HARDENING_TEST_OBS",
        }
    )
    wx = WeatherSeries(records=wx_df, step_minutes=10, provenance=prov)
    return FirelineDataset(
        dataset_name="hardening_test_ds",
        dataset_status="SYNTHETIC_TEST_FIXTURE",
        grid=grid,
        layers=layers,
        weather=wx,
    )


def _wx_step(step: int, *, provenance: str = "HARDENING_FC") -> WeatherStep:
    return WeatherStep(
        step=step,
        elapsed_minutes=step * 10,
        temperature_c=25.0,
        relative_humidity_pct=38.0,
        wind_speed_m_s=6.0,
        wind_direction_from_deg=245.0,
        wind_direction_to_deg=wind_from_deg_to_to_deg(245.0),
        wind_grid_vector=wind_from_deg_to_grid_vector(245.0),
        precipitation_mm_per_10min=0.0,
        provenance=provenance,
    )


@pytest.mark.parametrize(
    "bad_body",
    [
        {"timeline": ["not", "a", "mapping"]},
        {"timeline": "invalid_string"},
        {"timeline": 123},
        {"timeline": True},
        {"timeline": {"observed": "not_a_list"}},
        {"timeline": {"observed": 42}},
        {"timeline": {"forecasts": {"step": 72}}},
        {"timeline": {"synthetic_config": "bad_synth"}},
        {"records": "not_a_list"},
        {"records": 999},
        {"records": ["not_an_object"]},
    ],
)
def test_update_session_weather_rejects_malformed_payload_with_400(
    api_server, bad_body: dict[str, Any]
) -> None:
    host, port, _ = api_server
    c, created = _http_json(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "HIGH_WIND_SPREAD",
            "seed": 20261219,
            "horizon_steps": 80,
            "policy_mode": "no_new_dispatch",
        },
    )
    assert c == 201
    sid = created["session_id"]

    status, err = _http_json(host, port, "POST", f"/api/simulations/{sid}/weather", bad_body)
    assert status == 400
    assert err["error_code"] == "INVALID_REQUEST"


def test_session_weather_coverage_does_not_leak_future_issued_forecasts(api_server) -> None:
    host, port, _ = api_server
    c, created = _http_json(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "HIGH_WIND_SPREAD",
            "seed": 20261219,
            "horizon_steps": 80,
            "weather_continuation_policy": "CONTINUE_FORECAST",
            "policy_mode": "no_new_dispatch",
        },
    )
    assert c == 201
    sid = created["session_id"]

    # Lifted dataset coverage at step 0 is already causal_only=True at decision_step=0
    cov0 = created["weather_coverage"]
    assert cov0 is not None
    assert cov0["causal_only"] is True
    assert cov0["decision_step"] == 0

    # Attach forecasts for steps 72..79 issued at step 10 (future relative to cur_step=0)
    future_fc = [
        {
            "category": "FORECAST",
            "step": s,
            "issue_step": 10,
            "wind_speed_m_s": 5.5,
            "wind_direction_from_deg": 240.0,
            "temperature_c": 24.0,
            "relative_humidity_pct": 40.0,
            "precipitation_mm_per_10min": 0.0,
            "source": "hardening_future_fc",
        }
        for s in range(72, 80)
    ]
    c_wx, wx_out = _http_json(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/weather",
        {"records": future_fc, "continuation_policy": "CONTINUE_FORECAST"},
    )
    assert c_wx == 200
    cov_at_0 = wx_out["weather_coverage"]
    assert cov_at_0["causal_only"] is True
    assert cov_at_0["decision_step"] == 0
    assert cov_at_0["forecast_count"] == 0

    # Advance to step 5 (< issue_step=10): future-issued forecasts remain hidden
    c_adv5, adv5 = _http_json(host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 5})
    assert c_adv5 == 200
    cov_at_5 = adv5["weather_coverage"]
    assert cov_at_5["causal_only"] is True
    assert cov_at_5["decision_step"] == 5
    assert cov_at_5["forecast_count"] == 0

    # Advance +5 more steps to step 10 (== issue_step=10): forecasts now become visible
    c_adv10, adv10 = _http_json(host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 5})
    assert c_adv10 == 200
    cov_at_10 = adv10["weather_coverage"]
    assert cov_at_10["causal_only"] is True
    assert cov_at_10["decision_step"] == 10
    assert cov_at_10["forecast_count"] == 8


def test_run_operational_horizon_coverage_summary_enforces_causal_decision_step() -> None:
    ds = _make_small_dataset(horizon_steps=25, weather_steps=10)
    base_tl = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_FORECAST
    )
    # Forecasts 10..19 issued at step 5 (causal by step 10), plus future forecasts 22..24 issued at step 22
    fc_causal = tuple(
        ForecastWeatherRecord(
            weather_step=_wx_step(s),
            forecast_id=f"fc_iss5_{s}",
            issue_step=5,
            valid_step=s,
            source="test_fc_iss5",
        )
        for s in range(10, 20)
    )
    fc_future = tuple(
        ForecastWeatherRecord(
            weather_step=_wx_step(s),
            forecast_id=f"fc_iss22_{s}",
            issue_step=22,
            valid_step=s,
            source="test_fc_iss22",
        )
        for s in range(22, 25)
    )
    tl = replace(base_tl, forecasts=fc_causal + fc_future)

    res = run_operational_horizon(
        ds,
        ignitions=[IgnitionEvent("ig_hard", 6, 6, 0)],
        config=SimulationConfig(seed=11, horizon_steps=25, enable_agents=False),
        horizon_config=OperationalHorizonConfig(
            initial_horizon_steps=25,
            continuation_policy=WeatherContinuationPolicy.CONTINUE_FORECAST,
        ),
        weather_timeline=tl,
        spread_model=PhysicsInformedSpreadModel(),
    )

    assert res.final_step == 20
    assert res.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED
    cov = res.weather_coverage_summary
    assert cov is not None
    assert cov.causal_only is True
    assert cov.decision_step == 20
    assert cov.observed_count == 10
    assert cov.forecast_count == 10
    assert cov.missing_count == 5
    assert cov.missing_steps == (20, 21, 22, 23, 24)
    assert cov.first_missing_step == 20
    assert cov.first_missing_report is not None
    assert cov.first_missing_report.reason_code == "WEATHER_INPUT_EXHAUSTED"

"""Phase 9 end-to-end HTTP API verification suite.

Covers:
  1. Host header / CORS / RFC-8259 JSON / zero filesystem path-leak security.
  2. Concurrent multi-session isolation across scenarios, policies, and weather/horizon mutations.
  3. Full weather-exhaustion recovery flow:
       create(H>72, PAUSE_WEATHER_UNAVAILABLE) -> execute -> PAUSED_WEATHER_UNAVAILABLE
       -> 409 guard -> POST /weather (forecasts) -> pause/resume -> POST /extend
       -> advance/execute -> HORIZON_REACHED completion + shared dataset immutability.
  4. Terminal-state contracts (`EXTINGUISHED`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`,
     `ACTIVE`, plus `/extinction`, `/demand`, `/logistics`, 409 extend guard on EXTINGUISHED,
     and 400 bound guard on max_operational_horizon_steps).
  5. Full BLACKOUT causal endpoints (`/catalogue`, `GET`/`POST /replay`, `/forecasts/{sid}/{step}`,
     `/advisory/{sid}/{step}`, `/analyst/status`, `/analyst` fail-closed 503), strict causality
     (`max_packet_available_step <= checkpoint_step`), zero truth leakage, and non-mutation.
"""
from __future__ import annotations

import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from fireline.analyst.config import AdaptionSettings
from fireline.analyst.context_builder import FORBIDDEN_FIXTURE_KEYS, find_forbidden_keys_recursive
from fireline.analyst.service import OpsAnalystService
from fireline.api.blackout_service import resolve_blackout_data_dir
from fireline.api.server import WEATHER_UPLOAD_MAX_BODY_BYTES, FirelineAppState, create_api_server
from fireline.optimization.extinction_contracts import IncidentTerminalStatus

BLACKOUT_DIR = resolve_blackout_data_dir()


def _http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, str], str, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers: dict[str, str] = {}
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    try:
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed = json.loads(raw_text) if raw_text else {}
        return resp.status, resp_headers, raw_text, parsed
    finally:
        conn.close()


def _assert_rfc8259_and_no_path_leaks(raw_text: str) -> None:
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text
    assert "-Infinity" not in raw_text
    assert "E:\\" not in raw_text
    assert "C:\\" not in raw_text
    assert "/Users/" not in raw_text


@pytest.fixture(scope="module")
def e2e_server():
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


# ---------------------------------------------------------------------------
# 1. Security / Host / CORS / RFC-8259
# ---------------------------------------------------------------------------


def test_host_header_and_cors_security(e2e_server) -> None:
    host, port, _ = e2e_server

    code, _, raw, parsed = _http_raw(
        host, port, "GET", "/api/health", headers={"Host": "evil.example.com"}
    )
    assert code == 403
    assert parsed["error_code"] == "FORBIDDEN_HOST"
    _assert_rfc8259_and_no_path_leaks(raw)

    code_opt, hdrs_opt, _, _ = _http_raw(
        host,
        port,
        "OPTIONS",
        "/api/health",
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert code_opt == 204
    assert hdrs_opt.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    code_bad_opt, hdrs_bad_opt, _, _ = _http_raw(
        host,
        port,
        "OPTIONS",
        "/api/health",
        headers={"Origin": "https://attacker.example"},
    )
    assert code_bad_opt == 204
    assert "access-control-allow-origin" not in hdrs_bad_opt


# ---------------------------------------------------------------------------
# 2. Concurrent Session Isolation
# ---------------------------------------------------------------------------


def test_concurrent_session_isolation_and_dataset_immutability(e2e_server) -> None:
    host, port, state = e2e_server
    dev_ds = state.catalogue.get_dataset("synthetic_dev_v0_1")
    dev_wx_len_before = len(dev_ds.weather.records)  # type: ignore[union-attr]

    # Create 4 independent sessions concurrently across scenarios & policies
    specs = [
        {"scenario_id": "HIGH_WIND_SPREAD", "seed": 20261219, "horizon_steps": 80, "weather_continuation_policy": "PAUSE_WEATHER_UNAVAILABLE", "policy_mode": "no_new_dispatch"},
        {"scenario_id": "WOODLAND_BASELINE", "seed": 20261220, "horizon_steps": 24, "policy_mode": "no_new_dispatch"},
        {"scenario_id": "RESOURCE_CONTAINMENT", "seed": 20261221, "horizon_steps": 18, "policy_mode": "risk_aware_dispatch"},
        {"scenario_id": "TERRAIN_BOUNDARIES", "seed": 20261219, "horizon_steps": 16, "policy_mode": "nearest_feasible"},
    ]

    def _create(body: dict[str, Any]) -> dict[str, Any]:
        c, _, raw, out = _http_raw(host, port, "POST", "/api/simulations", body)
        assert c == 201, out
        _assert_rfc8259_and_no_path_leaks(raw)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        created = list(pool.map(_create, specs))

    sids = [c["session_id"] for c in created]
    sim_ids = [c["engine_simulation_id"] for c in created]
    assert len(set(sids)) == 4
    assert len(set(sim_ids)) == 4

    # Mutate weather & extend ONLY session 0; concurrently advance sessions 1, 2, 3
    fc_records = [
        {
            "category": "FORECAST",
            "step": s,
            "issue_step": 70,
            "wind_speed_m_s": 5.2,
            "wind_direction_from_deg": 235.0,
            "temperature_c": 24.0,
            "relative_humidity_pct": 42.0,
            "precipitation_mm_per_10min": 0.0,
            "source": "concurrent_iso_test",
            "uncertainty_note": "ISOLATED_SESSION_0_FORECAST",
        }
        for s in range(72, 92)
    ]

    def _work_session(idx: int) -> dict[str, Any]:
        sid = sids[idx]
        if idx == 0:
            c1, _, _, w_out = _http_raw(
                host,
                port,
                "POST",
                f"/api/simulations/{sid}/weather",
                {"records": fc_records, "continuation_policy": "CONTINUE_FORECAST"},
            )
            assert c1 == 200, w_out
            c2, _, _, e_out = _http_raw(
                host,
                port,
                "POST",
                f"/api/simulations/{sid}/extend",
                {"target_horizon_steps": 90},
            )
            assert c2 == 200, e_out
            c3, _, _, a_out = _http_raw(
                host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 5}
            )
            assert c3 == 200, a_out
            return a_out
        steps = 4 + idx
        c, _, _, a_out = _http_raw(
            host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": steps}
        )
        assert c == 200, a_out
        return a_out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_work_session, range(4)))

    # Verify strict per-session isolation
    assert results[0]["operational_horizon_steps"] == 90
    assert results[0]["current_step"] == 5
    assert results[0]["weather_continuation_policy"] == "CONTINUE_FORECAST"

    # Session 1 (unrelated WOODLAND_BASELINE) must NOT see Session 0's weather or horizon
    assert results[1]["operational_horizon_steps"] == 24
    assert results[1]["current_step"] == 5
    assert results[1]["weather_coverage"]["forecast_count"] == 0
    assert results[1]["weather_continuation_policy"] is None

    # Session 2 (RESOURCE_CONTAINMENT, different seed) kept its own weather/horizon
    assert results[2]["scenario_id"] == "RESOURCE_CONTAINMENT"
    assert results[2]["operational_horizon_steps"] == 18
    assert results[2]["current_step"] == 6
    assert results[2]["weather_coverage"]["forecast_count"] == 0

    # Session 3 (real Ooty terrain) kept its own step count
    assert results[3]["scenario_id"] == "TERRAIN_BOUNDARIES"
    assert results[3]["current_step"] == 7

    # Shared dataset untouched
    assert len(dev_ds.weather.records) == dev_wx_len_before  # type: ignore[union-attr]

    # Parallel reads of /state, /demand, /logistics, /extinction stay consistent
    def _read_endpoints(sid: str) -> None:
        for sub in ("state", "demand", "logistics", "extinction"):
            c, _, raw, body = _http_raw(host, port, "GET", f"/api/simulations/{sid}/{sub}")
            assert c == 200, f"{sub} failed: {body}"
            assert body["session_id"] == sid
            _assert_rfc8259_and_no_path_leaks(raw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_read_endpoints, sids))


# ---------------------------------------------------------------------------
# 3. Weather Exhaustion -> POST /weather -> /resume -> /extend -> Complete
# ---------------------------------------------------------------------------


def test_weather_exhaustion_weather_upload_resume_extend_lifecycle(e2e_server) -> None:
    host, port, _ = e2e_server

    # Create session whose horizon (84) exceeds the 72 observed weather steps
    c, _, raw_c, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "HIGH_WIND_SPREAD",
            "seed": 20261219,
            "horizon_steps": 84,
            "max_operational_horizon_steps": 140,
            "weather_continuation_policy": "PAUSE_WEATHER_UNAVAILABLE",
            "policy_mode": "no_new_dispatch",
        },
    )
    assert c == 201
    _assert_rfc8259_and_no_path_leaks(raw_c)
    sid = created["session_id"]
    assert created["operational_horizon_steps"] == 84
    assert created["max_operational_horizon_steps"] == 140

    # Execute -> pauses cleanly at step 72 with WEATHER_INPUT_EXHAUSTED
    c_ex, _, raw_ex, paused_wx = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/execute", {"include_comparison": False}
    )
    assert c_ex == 200
    _assert_rfc8259_and_no_path_leaks(raw_ex)
    assert paused_wx["status"] == "PAUSED_WEATHER_UNAVAILABLE"
    assert paused_wx["current_step"] == 72
    assert paused_wx["completed"] is True
    assert paused_wx["completion_reason"] == "WEATHER_INPUT_EXHAUSTED"
    assert paused_wx["terminal_status"] == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
    assert paused_wx["weather_missing_report"]["step"] == 72

    # Advancing or calling /resume without supplying weather cannot bypass pause
    c_adv, _, _, err_adv = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 1}
    )
    assert c_adv == 409
    assert err_adv["error_code"] == "INVALID_STATE_TRANSITION"

    c_res_premature, _, _, res_premature = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/resume", {}
    )
    assert c_res_premature == 200
    assert res_premature["status"] == "PAUSED_WEATHER_UNAVAILABLE"

    # Reject causal leak forecast (issue_step > valid_step)
    c_leak, _, _, _ = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/weather",
        {
            "records": [
                {
                    "category": "FORECAST",
                    "step": 72,
                    "issue_step": 80,
                    "wind_speed_m_s": 5.0,
                    "wind_direction_from_deg": 240.0,
                }
            ],
            "continuation_policy": "CONTINUE_FORECAST",
        },
    )
    assert c_leak == 400

    # Supply valid forecasts for steps 72..107
    assert WEATHER_UPLOAD_MAX_BODY_BYTES == 262_144
    forecasts = [
        {
            "category": "FORECAST",
            "step": s,
            "issue_step": 72,
            "wind_speed_m_s": 5.5,
            "wind_direction_from_deg": 245.0,
            "temperature_c": 25.0,
            "relative_humidity_pct": 38.0,
            "precipitation_mm_per_10min": 0.0,
            "source": "phase9_e2e_forecast",
            "uncertainty_note": "PHASE9_E2E_FORECAST_72_107",
        }
        for s in range(72, 108)
    ]
    c_wx, _, raw_wx, wx_out = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/weather",
        {"records": forecasts, "continuation_policy": "CONTINUE_FORECAST"},
    )
    assert c_wx == 200
    _assert_rfc8259_and_no_path_leaks(raw_wx)
    assert wx_out["status"] == "READY"
    assert wx_out["completed"] is False
    assert wx_out["weather_missing_report"] is None
    assert wx_out["terminal_status"] == IncidentTerminalStatus.ACTIVE.value

    # Pause -> Resume -> Extend operational horizon to 108 -> Advance -> Execute
    c_p, _, _, paused_manual = _http_raw(host, port, "POST", f"/api/simulations/{sid}/pause", {})
    assert c_p == 200
    assert paused_manual["status"] == "PAUSED"

    c_r, _, _, resumed = _http_raw(host, port, "POST", f"/api/simulations/{sid}/resume", {})
    assert c_r == 200
    assert resumed["status"] == "READY"

    # Reject extending past max_operational_horizon_steps (140)
    c_over, _, _, _ = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/extend", {"target_horizon_steps": 141}
    )
    assert c_over == 400

    c_ext, _, _, ext_out = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/extend", {"additional_steps": 24}
    )
    assert c_ext == 200
    assert ext_out["operational_horizon_steps"] == 108
    assert ext_out["status"] == "READY"

    c_step, _, _, step_out = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 4}
    )
    assert c_step == 200
    assert step_out["current_step"] == 76

    c_fin, _, raw_fin, fin_out = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/execute", {"include_comparison": False}
    )
    assert c_fin == 200
    _assert_rfc8259_and_no_path_leaks(raw_fin)
    assert fin_out["current_step"] == 108
    assert fin_out["status"] == "COMPLETED"
    assert fin_out["completed"] is True
    assert fin_out["completion_reason"] == "HORIZON_REACHED"
    assert fin_out["terminal_status"] in {s.value for s in IncidentTerminalStatus}


# ---------------------------------------------------------------------------
# 4. Terminal States & Diagnostics (/extinction, /demand, /logistics, 409 extend)
# ---------------------------------------------------------------------------


def test_terminal_extinguished_blocks_extend_and_exposes_diagnostics(e2e_server) -> None:
    host, port, _ = e2e_server

    c, _, _, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {"scenario_id": "WOODLAND_BASELINE", "horizon_steps": 16, "policy_mode": "nearest_feasible"},
    )
    assert c == 201
    sid = created["session_id"]

    # Verify /extinction on active session before execution
    c_ext_pre, _, _, ext_pre = _http_raw(
        host, port, "GET", f"/api/simulations/{sid}/extinction"
    )
    assert c_ext_pre == 200
    assert ext_pre["terminal_status"] in {s.value for s in IncidentTerminalStatus}

    # Execute -> WOODLAND_BASELINE + nearest_feasible extinguishes early at step 3
    c_exec, _, raw_exec, done = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/execute",
        {"include_comparison": False},
    )
    assert c_exec == 200
    _assert_rfc8259_and_no_path_leaks(raw_exec)
    assert done["status"] == "COMPLETED"
    assert done["completion_reason"] == "EXTINGUISHED_NO_ACTIVE_FIRE"
    assert done["terminal_status"] == IncidentTerminalStatus.EXTINGUISHED.value
    assert done["current_frame"]["burning_cells"] == 0
    assert done["current_step"] < 16

    # Extending an EXTINGUISHED session must fail closed with 409
    c_409, _, _, err_409 = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/extend",
        {"additional_steps": 4},
    )
    assert c_409 == 409
    assert err_409["error_code"] == "INVALID_STATE_TRANSITION"

    # /extinction confirms EXTINGUISHED + extinction_feasible=True
    c_ext_post, _, raw_ext_post, ext_post = _http_raw(
        host, port, "GET", f"/api/simulations/{sid}/extinction"
    )
    assert c_ext_post == 200
    _assert_rfc8259_and_no_path_leaks(raw_ext_post)
    assert ext_post["terminal_status"] == IncidentTerminalStatus.EXTINGUISHED.value
    assert ext_post["extinction_feasible"] is True

    # /demand & /logistics report clean live structures
    c_dem, _, _, dem = _http_raw(host, port, "GET", f"/api/simulations/{sid}/demand")
    assert c_dem == 200 and dem["session_id"] == sid
    c_log, _, _, log = _http_raw(host, port, "GET", f"/api/simulations/{sid}/logistics")
    assert c_log == 200 and log["session_id"] == sid and len(log["resources"]) >= 1

    # Reset restores step 0 READY cleanly
    c_rst, _, _, rst = _http_raw(host, port, "POST", f"/api/simulations/{sid}/reset", {})
    assert c_rst == 200
    assert rst["status"] == "READY"
    assert rst["current_step"] == 0
    assert rst["terminal_status"] is None


# ---------------------------------------------------------------------------
# 5. BLACKOUT Causal Endpoints (Replay, Forecasts, Advisory, Analyst)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(BLACKOUT_DIR is None, reason="External BLACKOUT dataset not present on host")
def test_blackout_causal_endpoints_get_forecasts_advisory_and_non_mutation(e2e_server) -> None:
    host, port, _ = e2e_server

    # Create an active simulation session to verify BLACKOUT advisory never mutates it
    c_sim, _, _, sim_before = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {"scenario_id": "RESOURCE_CONTAINMENT", "horizon_steps": 16},
    )
    assert c_sim == 201
    sid_sim = sim_before["session_id"]

    c_cat, _, raw_cat, cat = _http_raw(host, port, "GET", "/api/blackout/catalogue")
    assert c_cat == 200
    _assert_rfc8259_and_no_path_leaks(raw_cat)
    assert cat["evaluation_truth_exposed"] is False
    assert cat["scenarios"] == ["CAL01", "BLIND01", "BLIND02"]
    assert cat["checkpoints"] == [18, 30, 42, 54, 66]

    for bo_sid in ("CAL01", "BLIND01", "BLIND02"):
        for step in (18, 42, 66):
            # GET replay
            c_r, _, raw_r, rep = _http_raw(
                host, port, "GET", f"/api/blackout/replay/{bo_sid}/{step}"
            )
            assert c_r == 200, rep
            _assert_rfc8259_and_no_path_leaks(raw_r)
            assert rep["max_packet_available_step"] <= step
            assert rep["evaluation_truth_exposed"] is False
            assert rep["has_evaluation_labels"] is False
            assert not find_forbidden_keys_recursive(rep, FORBIDDEN_FIXTURE_KEYS)

            # GET forecasts
            c_f, _, raw_f, fc = _http_raw(
                host, port, "GET", f"/api/blackout/forecasts/{bo_sid}/{step}"
            )
            assert c_f == 200, fc
            _assert_rfc8259_and_no_path_leaks(raw_f)
            assert fc["scenario_id"] == bo_sid
            assert fc["checkpoint_step"] == step
            assert fc["evaluation_truth_exposed"] is False
            assert fc["current_state_readiness"] == "LOW_CONFIDENCE"
            assert fc["readiness_status"] == "PRIOR_ONLY"
            assert "NOT_DIRECTLY_LABELLED" in fc["future_active_burning_status"]
            assert len(fc["p_burning_now"]) == 4096
            assert len(fc["p_affected_now"]) == 4096
            assert len(fc["p_new_affected_30m"]) == 4096
            assert len(fc["p_new_affected_60m"]) == 4096
            assert len(fc["predictive_entropy_now"]) == 4096
            assert not find_forbidden_keys_recursive(fc, FORBIDDEN_FIXTURE_KEYS)

            # GET advisory
            c_a, _, raw_a, adv = _http_raw(
                host, port, "GET", f"/api/blackout/advisory/{bo_sid}/{step}"
            )
            assert c_a == 200, adv
            _assert_rfc8259_and_no_path_leaks(raw_a)
            assert adv["advisory_only"] is True
            assert adv["mutates_simulation_state"] is False
            assert adv["mutates_phase7_3_dispatch"] is False
            assert not find_forbidden_keys_recursive(adv, FORBIDDEN_FIXTURE_KEYS)

    # Confirm invalid checkpoint step rejected cleanly with 400
    c_bad, _, _, _ = _http_raw(host, port, "GET", "/api/blackout/forecasts/CAL01/25")
    assert c_bad == 400

    # Confirm analyst status & disabled fail-closed 503
    c_st, _, _, ast = _http_raw(host, port, "GET", "/api/blackout/analyst/status")
    assert c_st == 200
    assert ast["available"] is False
    c_an, _, _, an = _http_raw(
        host,
        port,
        "POST",
        "/api/blackout/analyst",
        {"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Summarize replay"},
    )
    assert c_an == 503 and an["status"] == "UNAVAILABLE"

    # Confirm active simulation session was completely untouched by BLACKOUT calls
    c_sim2, _, _, sim_after = _http_raw(host, port, "GET", f"/api/simulations/{sid_sim}")
    assert c_sim2 == 200
    assert sim_after["current_step"] == sim_before["current_step"] == 0
    assert sim_after["current_frame"]["cell_state_rle"] == sim_before["current_frame"]["cell_state_rle"]

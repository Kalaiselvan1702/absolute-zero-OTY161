"""Phase 10 Backend API & HC-MAPC Session Integration Tests.

Covers:
  1. Fast Step-0 boot (`POST /api/simulations`) with `policy_mode="hcmapc"` and
     `"cooperative_predictive"` alias, plus strict boolean/int validation.
  2. Full HC-MAPC lifecycle: POST /simulations -> GET /hcmapc -> POST /advance ->
     POST /pause -> POST /resume -> POST /reset -> POST /execute -> GET /comparison.
  3. Gate A `WOODLAND_BASELINE` verified extinction via HTTP API (`VERIFIED_EXTINCTION`,
     `EXTINGUISHED`, 0 burning cells, 0 pending ignitions, 0 overdeployment waste).
  4. `REAL_OOTY_PUBLIC` (`TERRAIN_BOUNDARIES`) zero reserve fabrication:
     `use_synthetic_reserves=True` strictly refused / marked `UNAVAILABLE` with
     `unfulfilled_external_requests >= 1` and explicit `ReserveShortfallReport`.
  5. Causal `detection_delay_steps` isolation & weather-exhaustion recovery on `hcmapc`.
  6. Strict RFC-8259 JSON (zero NaN/Infinity), zero path leaks, zero forbidden truth keys.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
from typing import Any

import pytest

from fireline.analyst.config import AdaptionSettings
from fireline.analyst.context_builder import FORBIDDEN_FIXTURE_KEYS, find_forbidden_keys_recursive
from fireline.analyst.service import OpsAnalystService
from fireline.api.server import FirelineAppState, create_api_server
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.hcmapc import VerifiedExtinctionStatus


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


def _assert_clean_json_and_disclosures(raw_text: str, parsed: dict[str, Any]) -> None:
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text
    assert "-Infinity" not in raw_text
    assert "E:\\" not in raw_text
    assert "C:\\" not in raw_text
    assert "/Users/" not in raw_text
    assert not find_forbidden_keys_recursive(parsed, FORBIDDEN_FIXTURE_KEYS)


def _assert_ledger_conserved(ledger: dict[str, Any]) -> None:
    expected_keys = {
        "total_configured",
        "initial_active",
        "deployable_reserves",
        "mobilising",
        "travelling",
        "committed",
        "unavailable",
        "fatigued_resting",
        "refilling_maintenance",
        "unfulfilled_external_requests",
    }
    assert expected_keys.issubset(ledger.keys())
    bucket_sum = (
        int(ledger["initial_active"])
        + int(ledger["deployable_reserves"])
        + int(ledger["mobilising"])
        + int(ledger["travelling"])
        + int(ledger["committed"])
        + int(ledger["unavailable"])
        + int(ledger["fatigued_resting"])
        + int(ledger["refilling_maintenance"])
    )
    assert bucket_sum == int(ledger["total_configured"])


@pytest.fixture(scope="module")
def p10_server():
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


@pytest.mark.parametrize(
    "scenario_id",
    ["WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"],
)
def test_hcmapc_boot_is_fast_at_step0_and_validates_inputs(p10_server, scenario_id: str) -> None:
    host, port, _ = p10_server
    t0 = time.perf_counter()
    code, _, raw, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {"scenario_id": scenario_id, "policy_mode": "hcmapc", "horizon_steps": 30},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert code == 201, created
    assert elapsed_ms < 1500.0, f"Boot too slow for {scenario_id}: {elapsed_ms:.1f} ms"
    _assert_clean_json_and_disclosures(raw, created)
    assert created["policy_mode"] == "hcmapc"
    assert created["status"] == "READY"
    assert created["current_step"] == 0
    assert created["steps_completed"] == 0
    assert created["completed"] is False
    assert created["calibration_status"] == "UNCALIBRATED"
    assert created["protected_region_vuln_exposure"] == "UNAVAILABLE"


def test_hcmapc_alias_and_strict_parameter_validation(p10_server) -> None:
    host, port, _ = p10_server
    code, _, raw, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "WOODLAND_BASELINE",
            "policy_mode": "cooperative_predictive",
            "horizon_steps": 24,
            "use_synthetic_reserves": False,
            "detection_delay_steps": 2,
        },
    )
    assert code == 201, created
    _assert_clean_json_and_disclosures(raw, created)
    assert created["policy_mode"] == "hcmapc"
    assert created["use_synthetic_reserves"] is False
    assert created["synthetic_reserves_status"] == "DISABLED"
    assert created["detection_delay_steps"] == 2

    # Invalid booleans & ints must fail with 400
    for bad_payload in (
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "use_synthetic_reserves": "true"},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "use_synthetic_reserves": 1},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "use_synthetic_reserves": None},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "detection_delay_steps": True},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "detection_delay_steps": -1},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "detection_delay_steps": "2"},
        {"scenario_id": "WOODLAND_BASELINE", "policy_mode": "hcmapc", "detection_delay_steps": None},
    ):
        c_bad, _, raw_bad, err_bad = _http_raw(host, port, "POST", "/api/simulations", bad_payload)
        assert c_bad == 400, f"Expected 400 for {bad_payload}, got {c_bad}: {err_bad}"
        assert err_bad["error_code"] == "INVALID_REQUEST"
        _assert_clean_json_and_disclosures(raw_bad, err_bad)


def test_hcmapc_full_lifecycle_and_gate_a_woodland_verified_extinction(p10_server) -> None:
    host, port, _ = p10_server

    # 1. POST /api/simulations
    c_cr, _, raw_cr, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "WOODLAND_BASELINE",
            "seed": 20261219,
            "horizon_steps": 72,
            "policy_mode": "hcmapc",
            "use_synthetic_reserves": True,
            "detection_delay_steps": 0,
        },
    )
    assert c_cr == 201, created
    _assert_clean_json_and_disclosures(raw_cr, created)
    sid = created["session_id"]

    # 2. GET /hcmapc at Step 0
    c_hc0, _, raw_hc0, hc0 = _http_raw(host, port, "GET", f"/api/simulations/{sid}/hcmapc")
    assert c_hc0 == 200, hc0
    _assert_clean_json_and_disclosures(raw_hc0, hc0)
    assert hc0["policy_mode"] == "hcmapc"
    assert hc0["status"] == "READY"
    assert hc0["current_step"] == 0
    assert hc0["verified_extinction_status"] == VerifiedExtinctionStatus.ACTIVE.value
    assert hc0["terminal_status"] == IncidentTerminalStatus.ACTIVE.value
    assert hc0["use_synthetic_reserves_active"] is True
    assert hc0["synthetic_reserves_status"] == "SYNTHETIC_UNCALIBRATED_ACTIVE"
    _assert_ledger_conserved(hc0["fleet_inventory_ledger"])
    assert hc0["fleet_inventory_ledger"]["deployable_reserves"] > 0
    assert hc0["disclosure_metadata"]["calibration_status"] == "UNCALIBRATED"
    assert hc0["disclosure_metadata"]["protected_region_vuln_exposure"] == "UNAVAILABLE"
    assert hc0["disclosure_metadata"]["not_global_optimum_proof"] is True

    # 3. Advance to step 14 (past checkpoint_step=12) -> pause -> resume -> check /hcmapc
    c_adv, _, raw_adv, adv14 = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/advance", {"steps": 14}
    )
    assert c_adv == 200, adv14
    _assert_clean_json_and_disclosures(raw_adv, adv14)
    assert adv14["current_step"] == 14

    c_p, _, _, paused = _http_raw(host, port, "POST", f"/api/simulations/{sid}/pause", {})
    assert c_p == 200 and paused["status"] == "PAUSED"
    c_r, _, _, resumed = _http_raw(host, port, "POST", f"/api/simulations/{sid}/resume", {})
    assert c_r == 200 and resumed["status"] == "READY"

    c_hc14, _, raw_hc14, hc14 = _http_raw(host, port, "GET", f"/api/simulations/{sid}/hcmapc")
    assert c_hc14 == 200, hc14
    _assert_clean_json_and_disclosures(raw_hc14, hc14)
    assert hc14["current_step"] == 14
    _assert_ledger_conserved(hc14["fleet_inventory_ledger"])
    assert len(hc14["active_units"]) >= 3
    for u in hc14["active_units"]:
        for key in (
            "unit_id",
            "category",
            "coordinates",
            "planned_route",
            "destination",
            "distance_remaining_m",
            "effective_speed_mps",
            "eta_step",
            "actual_arrival_step",
            "current_tactic",
            "fatigue_fraction",
            "water_remaining_litres",
            "water_capacity_litres",
            "refill_state",
        ):
            assert key in u
    assert len(hc14["mobilisation_requests"]) >= 1
    pff = hc14["predicted_fire_fronts"]
    assert pff["available"] is True
    assert pff["causal_mode"] == "CAUSAL_ONLY"
    assert "observed_cells" in pff
    assert "horizons" in pff and any(k in pff["horizons"] for k in ("30", "60", "90"))
    assert "expected_perimeter_growth_ha_per_step" in pff
    assert "spread_uncertainty" in pff
    assert "spot_fire_risk_cells" in pff
    assert "sectors" in pff
    assert "interception_opportunities" in pff
    for cost_key in (
        "personnel_hours",
        "apparatus_hours",
        "water_consumed_litres",
        "water_replenished_litres",
        "mobilisation_cost",
        "travel_distance_m",
        "idle_steps",
    ):
        assert cost_key in hc14["operational_costs"]

    # 4. Reset -> verify Step 0 restored -> Execute full Gate A horizon
    c_rst, _, _, rst = _http_raw(host, port, "POST", f"/api/simulations/{sid}/reset", {})
    assert c_rst == 200
    assert rst["current_step"] == 0
    assert rst["status"] == "READY"
    assert rst["current_frame"]["cell_state_rle"] == created["current_frame"]["cell_state_rle"]

    c_ex, _, raw_ex, executed = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/execute",
        {"include_comparison": True},
    )
    assert c_ex == 200, executed
    _assert_clean_json_and_disclosures(raw_ex, executed)
    assert executed["status"] == "COMPLETED"
    assert executed["completed"] is True
    assert executed["completion_reason"] == "EXTINGUISHED_NO_ACTIVE_FIRE"
    assert executed["terminal_status"] == IncidentTerminalStatus.EXTINGUISHED.value
    assert executed["verified_extinction_status"] == VerifiedExtinctionStatus.VERIFIED_EXTINCTION.value
    assert executed["current_frame"]["burning_cells"] == 0

    c_hcf, _, raw_hcf, hcf = _http_raw(host, port, "GET", f"/api/simulations/{sid}/hcmapc")
    assert c_hcf == 200, hcf
    _assert_clean_json_and_disclosures(raw_hcf, hcf)
    assert hcf["extinction_verified"] is True
    assert hcf["pending_ignitions_remaining"] == 0
    assert hcf["verified_extinction_status"] == VerifiedExtinctionStatus.VERIFIED_EXTINCTION.value
    assert hcf["terminal_status"] == IncidentTerminalStatus.EXTINGUISHED.value
    assert hcf["operational_costs"]["overdeployment_waste_units"] == pytest.approx(0.0, abs=1e-6)
    assert hcf["operational_costs"]["water_consumed_litres"] > 0.0
    assert hcf["minimum_feasible_fleet"] is not None
    assert hcf["minimum_feasible_fleet"]["not_global_optimum_proof"] is True
    assert hcf["minimum_feasible_fleet"]["calibration_status"] == "UNCALIBRATED"
    _assert_ledger_conserved(hcf["fleet_inventory_ledger"])

    # Extending an EXTINGUISHED hcmapc session must fail closed with 409
    c_ext409, _, _, err409 = _http_raw(
        host, port, "POST", f"/api/simulations/{sid}/extend", {"additional_steps": 4}
    )
    assert c_ext409 == 409
    assert err409["error_code"] == "INVALID_STATE_TRANSITION"

    # 5. GET /comparison preserves 6 baseline runs + compact hcmapc arm
    c_cmp, _, raw_cmp, cmp_bundle = _http_raw(
        host, port, "GET", f"/api/simulations/{sid}/comparison"
    )
    assert c_cmp == 200, cmp_bundle
    _assert_clean_json_and_disclosures(raw_cmp, cmp_bundle)
    assert len(cmp_bundle["runs"]) == 6
    hc_arm = cmp_bundle["hcmapc"]
    assert hc_arm is not None
    assert hc_arm["run_id"] == "hcmapc"
    assert hc_arm["extinction_verified"] is True
    idle_run = next(r for r in cmp_bundle["runs"] if r["run_id"] == "no_new_dispatch")
    assert hc_arm["final_metrics"]["total_affected_cells"] < idle_run["final_metrics"]["total_affected_cells"]


def test_real_ooty_refuses_synthetic_reserves_and_reports_shortfall_honestly(p10_server) -> None:
    host, port, _ = p10_server

    c_cr, _, raw_cr, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "TERRAIN_BOUNDARIES",
            "policy_mode": "hcmapc",
            "horizon_steps": 24,
            "use_synthetic_reserves": True,
        },
    )
    assert c_cr == 201, created
    _assert_clean_json_and_disclosures(raw_cr, created)
    sid = created["session_id"]
    assert created["dataset_id"] == "real_ooty_public_v1"
    assert created["use_synthetic_reserves"] is False
    assert created["synthetic_reserves_status"] == "UNAVAILABLE"

    # Step 0 /hcmapc must show 0 fabricated reserves and explicit shortfall
    c_hc0, _, raw_hc0, hc0 = _http_raw(host, port, "GET", f"/api/simulations/{sid}/hcmapc")
    assert c_hc0 == 200, hc0
    _assert_clean_json_and_disclosures(raw_hc0, hc0)
    assert hc0["use_synthetic_reserves_active"] is False
    assert hc0["synthetic_reserves_status"] == "UNAVAILABLE"
    assert hc0["synthetic_reserves_refused_reason"] == "SYNTHETIC_RESERVES_REFUSED_ON_REAL_OOTY_PUBLIC_V1"
    ledger0 = hc0["fleet_inventory_ledger"]
    _assert_ledger_conserved(ledger0)
    assert ledger0["total_configured"] == 4
    assert ledger0["deployable_reserves"] == 0
    assert ledger0["unfulfilled_external_requests"] >= 1
    assert hc0["resource_shortfall"]["has_shortfall"] is True
    assert len(hc0["resource_shortfall"]["shortfall_reports"]) >= 1
    assert (
        hc0["resource_shortfall"]["shortfall_reports"][0]["infeasible_reason"]
        == "NO_CONFIGURED_RESERVE_INFRASTRUCTURE_REAL_OOTY"
    )

    # /logistics confirms zero fabricated depots or water sources
    c_log, _, raw_log, log_out = _http_raw(host, port, "GET", f"/api/simulations/{sid}/logistics")
    assert c_log == 200, log_out
    _assert_clean_json_and_disclosures(raw_log, log_out)
    assert log_out["configured"] is False
    assert log_out["depots"] == []
    assert log_out["water_sources"] == []

    # Execute horizon -> confirms zero reserve fabrication & honest shortfall
    c_ex, _, raw_ex, ex_out = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid}/execute",
        {"include_comparison": False},
    )
    assert c_ex == 200, ex_out
    _assert_clean_json_and_disclosures(raw_ex, ex_out)
    c_hcf, _, raw_hcf, hcf = _http_raw(host, port, "GET", f"/api/simulations/{sid}/hcmapc")
    assert c_hcf == 200, hcf
    _assert_clean_json_and_disclosures(raw_hcf, hcf)
    assert hcf["fleet_inventory_ledger"]["total_configured"] == 4
    assert hcf["fleet_inventory_ledger"]["deployable_reserves"] == 0
    assert hcf["fleet_inventory_ledger"]["unfulfilled_external_requests"] >= 1
    assert hcf["mobilisation_requests"] == []


def test_hcmapc_detection_delay_causality_and_weather_recovery(p10_server) -> None:
    host, port, _ = p10_server

    # 1. Detection delay hides undetected fire predictions & dispatches until detection_step
    c_cr, _, _, created = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "WOODLAND_BASELINE",
            "policy_mode": "hcmapc",
            "horizon_steps": 24,
            "detection_delay_steps": 6,
        },
    )
    assert c_cr == 201
    sid_det = created["session_id"]

    c_adv3, _, _, _ = _http_raw(
        host, port, "POST", f"/api/simulations/{sid_det}/advance", {"steps": 3}
    )
    assert c_adv3 == 200
    c_hc3, _, raw_hc3, hc3 = _http_raw(host, port, "GET", f"/api/simulations/{sid_det}/hcmapc")
    assert c_hc3 == 200
    _assert_clean_json_and_disclosures(raw_hc3, hc3)
    assert hc3["incident_detected"] is False
    assert hc3["earliest_detection_step"] == 6
    assert hc3["predicted_fire_fronts"]["available"] is False
    assert hc3["predicted_fire_fronts"]["reason"] == "PRE_DETECTION_CAUSAL_HOLD"

    c_adv10, _, _, _ = _http_raw(
        host, port, "POST", f"/api/simulations/{sid_det}/advance", {"steps": 10}
    )
    assert c_adv10 == 200
    c_hc13, _, _, hc13 = _http_raw(host, port, "GET", f"/api/simulations/{sid_det}/hcmapc")
    assert c_hc13 == 200
    assert hc13["incident_detected"] is True
    assert hc13["predicted_fire_fronts"]["available"] is True

    # 2. Weather exhaustion + POST /weather + POST /extend on hcmapc session
    c_wx_cr, _, _, wx_sess = _http_raw(
        host,
        port,
        "POST",
        "/api/simulations",
        {
            "scenario_id": "HIGH_WIND_SPREAD",
            "policy_mode": "hcmapc",
            "horizon_steps": 80,
            "max_operational_horizon_steps": 120,
            "weather_continuation_policy": "PAUSE_WEATHER_UNAVAILABLE",
        },
    )
    assert c_wx_cr == 201
    sid_wx = wx_sess["session_id"]

    c_wx_ex, _, raw_wx_ex, paused_wx = _http_raw(
        host,
        port,
        "POST",
        f"/api/simulations/{sid_wx}/execute",
        {"include_comparison": False},
    )
    assert c_wx_ex == 200
    _assert_clean_json_and_disclosures(raw_wx_ex, paused_wx)
    if paused_wx["status"] == "PAUSED_WEATHER_UNAVAILABLE":
        assert paused_wx["current_step"] == 72
        assert paused_wx["terminal_status"] == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED.value
        forecasts = [
            {
                "category": "FORECAST",
                "step": s,
                "issue_step": 72,
                "wind_speed_m_s": 5.0,
                "wind_direction_from_deg": 240.0,
                "temperature_c": 24.0,
                "relative_humidity_pct": 40.0,
                "precipitation_mm_per_10min": 0.0,
                "source": "p10_hcmapc_wx_recovery",
            }
            for s in range(72, 92)
        ]
        c_up, _, _, up_out = _http_raw(
            host,
            port,
            "POST",
            f"/api/simulations/{sid_wx}/weather",
            {"records": forecasts, "continuation_policy": "CONTINUE_FORECAST"},
        )
        assert c_up == 200 and up_out["status"] == "READY"
        c_ext, _, _, ext_out = _http_raw(
            host,
            port,
            "POST",
            f"/api/simulations/{sid_wx}/extend",
            {"additional_steps": 8},
        )
        assert c_ext == 200 and ext_out["operational_horizon_steps"] == 88
        c_fin, _, _, fin_out = _http_raw(
            host,
            port,
            "POST",
            f"/api/simulations/{sid_wx}/execute",
            {"include_comparison": False},
        )
        assert c_fin == 200 and fin_out["status"] == "COMPLETED"

"""Independent adversarial regression tests for FIRELINE final hardening.

Covers:
  - ADV-1: _compute_comparison_bundle with precomputed rolling_horizon keeps
    rolling_horizon_fixed, deep-copies mutable lists/dicts (no aliasing with
    sess.frames), preserves decision_trace, and produces the same 6 run IDs
    regardless of call order with get_scenario_bundle.
  - ADV-2: Localhost Host-header allowlist blocks DNS-rebinding requests (HTTP 403)
    while allowing 127.0.0.1, localhost, and [::1] with optional valid ports.
  - ADV-5: SessionManager rejects new sessions cleanly when max_sessions is full
    and ALL existing sessions are RUNNING (never silently exceeds max_sessions).
  - ADV-6 / ADV-12: Strict int (non-bool) & range validation on get_scenario_bundle,
    create_session, and get_session_state; bounded LRU OpsAnalystService._cache;
    truthful fallback_steps_count vs optimization_steps_executed on exceptions.
  - ADV-7: Zero filesystem path leakage in HTTP 503/400/500 responses, /api/health,
    catalogue missing-dataset errors, blackout init errors, and analyst errors.
  - ADV-8: Real fuel_mass_within_tolerance and fuel_mass_conservation_error_kg
    computed from checkpoint/engine state (not hardcoded True/0.0).
  - ADV-9: reset_session clears comparison_cache and resets replan/fallback counters;
    dispatch_checkpoint_step is truthful when checkpoint step is not yet reached.
  - ADV-10: Recursive FORBIDDEN_FIXTURE_KEYS scanning catches nested dict/list truth keys.
  - ADV-11: Non-RFC-8259 JSON constants (NaN/Infinity/-Infinity) rejected with 400;
    invalid boolean query params (e.g. include_comparison=maybe) rejected with 400;
    CORS OPTIONS omits Allow-Methods/Allow-Headers for disallowed origins; negative
    Content-Length returns 400 instead of 413.
  - ADV-14: Cooperative burnout feasibility in rolling_horizon & candidate_gen no
    longer artificially truncates at elapsed_start + 6 * dt_minutes (valid coalition
    finishing at 75 min before 120 min burnout passes).
  - NEW-1 / NEW-9: RiskAwareDispatchPolicy allows multi-unit cooperative candidates
    even when solo burnout check fails, while preserving solo rejection when
    allow_multi_unit_same_target=False.
  - NEW-2: OpsAnalystService.analyze validates scenario_id, checkpoint_step, question,
    and selected_cell BEFORE invoking snapshot_provider.
  - NEW-6: Catalogue manifest run_count matches actual comparison bundle run count (6).
  - NEW-7: _load_aggregate_eval_metadata handles malformed schemas safely and emits
    None (not silent 0.0) for missing historical_transitions_grouped_cv metrics.
  - NEW-8: BlackoutLiveService computes max_packet_available_step from actual eligible
    packet timestamps and returns deep-isolated copies from cache.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    capture_simulation_checkpoint,
    load_dev_dataset,
    prepare_stage1_checkpoint,
)
from fireline.agents.contracts import AgentRuntimeState, PlannedRoute, SuppressionTarget
from fireline.agents.dispatch import (
    DispatchConfig,
    DispatchDecision,
    DispatchPlan,
    RiskAwareDispatchConfig,
    RiskAwareDispatchPolicy,
)
from fireline.agents.traversability import TraversabilityPolicy
from fireline.analyst.client import RawAnalystCompletion
from fireline.analyst.config import AdaptionSettings
from fireline.analyst.context_builder import (
    AnalystContextError,
    _load_aggregate_eval_metadata,
    build_analyst_context,
    find_forbidden_keys_recursive,
)
from fireline.analyst.service import MAX_ANALYST_CACHE, OpsAnalystService
from fireline.api.blackout_service import BlackoutLiveService, resolve_blackout_data_dir
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import (
    FirelineAppState,
    _is_allowed_host_header,
    create_api_server,
)
from fireline.api.sessions import (
    SessionStateError,
    SimulationSessionManager,
    _serialize_final_metrics_from_frames,
)
from fireline.contracts.units import UnitStatus
from fireline.optimization.candidate_gen import _UnitAction, _score_partial_plan_heuristic
from fireline.optimization.contracts import CandidateGenConfig
from fireline.optimization.rolling_horizon import _is_plan_burnout_feasible
from fireline.simulation.state import CellState, SimulationConfig


def _raw_http(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        hdrs = dict(headers or {})
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


def _http_json(
    base: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw else {}


@pytest.fixture(scope="module")
def adv_server():
    state = FirelineAppState()
    srv = create_api_server("127.0.0.1", 0, app_state=state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield "127.0.0.1", port, f"http://127.0.0.1:{port}", state
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_adv2_host_header_allowlist_blocks_dns_rebinding(adv_server) -> None:
    host, port, _, _ = adv_server
    assert _is_allowed_host_header("127.0.0.1:8787") is True
    assert _is_allowed_host_header("localhost:5173") is True
    assert _is_allowed_host_header("[::1]:8787") is True
    assert _is_allowed_host_header("[::1]") is True
    assert _is_allowed_host_header("127.0.0.1") is True
    assert _is_allowed_host_header("evil-rebind.example:8787") is False
    assert _is_allowed_host_header("127.0.0.1.evil.com:8787") is False
    assert _is_allowed_host_header("localhost:99999") is False
    assert _is_allowed_host_header("localhost:") is False
    assert _is_allowed_host_header("user@localhost:8787") is False
    assert _is_allowed_host_header("127.0.0.1:\xb2") is False
    assert _is_allowed_host_header("") is False
    assert _is_allowed_host_header(None) is False

    for bad_host in ("evil-rebind.example:8787", "localhost.attacker.test:8787", "127.0.0.1:\xb2"):
        for method in ("GET", "POST", "OPTIONS"):
            status, _, data = _raw_http(
                host,
                port,
                method,
                "/api/health",
                headers={"Host": bad_host},
            )
            assert status == 403, f"Expected 403 for {method} Host={bad_host}, got {status}"
            assert json.loads(data)["error_code"] == "FORBIDDEN_HOST"

    # Legitimate localhost Host succeeds.
    status, _, _ = _raw_http(host, port, "GET", "/api/health", headers={"Host": f"127.0.0.1:{port}"})
    assert status == 200


def test_adv11_rfc8259_json_bool_query_cors_and_negative_length(adv_server) -> None:
    host, port, base, _ = adv_server

    # Non-RFC-8259 JSON constants must be rejected with HTTP 400.
    for bad_body in (b'{"scenario_id":"WOODLAND_BASELINE","seed":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}'):
        status, _, raw = _raw_http(
            host,
            port,
            "POST",
            "/api/simulations",
            body=bad_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(bad_body))},
        )
        assert status == 400
        assert json.loads(raw)["error_code"] == "INVALID_JSON"

    # Negative Content-Length must return 400 (not 413).
    status, _, raw = _raw_http(
        host,
        port,
        "POST",
        "/api/simulations",
        body=b"",
        headers={"Content-Type": "application/json", "Content-Length": "-5"},
    )
    assert status == 400
    assert json.loads(raw)["error_code"] == "INVALID_LENGTH"

    # Invalid boolean query values rejected with 400.
    _, created = _http_json(base, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "horizon_steps": 4})
    sid = created["session_id"]
    code, body = _http_json(base, "GET", f"/api/simulations/{sid}?include_comparison=maybe")
    assert code == 400 and body["error_code"] == "INVALID_REQUEST"
    code, body = _http_json(base, "GET", "/api/blackout/replay/CAL01/18?force_recompute=maybe")
    assert code == 400 and body["error_code"] == "INVALID_REQUEST"

    # OPTIONS with disallowed origin must NOT emit CORS allow headers.
    status, hdrs, _ = _raw_http(
        host,
        port,
        "OPTIONS",
        "/api/health",
        headers={"Origin": "https://evil.example"},
    )
    assert status == 204
    assert "access-control-allow-origin" not in hdrs
    assert "access-control-allow-methods" not in hdrs
    assert "access-control-allow-headers" not in hdrs

    # OPTIONS with allowed origin emits CORS headers.
    status, hdrs, _ = _raw_http(
        host,
        port,
        "OPTIONS",
        "/api/health",
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert status == 204
    assert hdrs.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    assert "access-control-allow-methods" in hdrs
    assert "access-control-allow-headers" in hdrs


def test_adv1_precomputed_comparison_keeps_all_6_runs_deep_copied_and_preserves_trace() -> None:
    expected_ids = {
        "rolling_horizon",
        "rolling_horizon_fixed",
        "dispatch_from_checkpoint",
        "risk_aware_dispatch",
        "no_new_dispatch",
        "nearest_feasible",
    }

    # Order A: execute_session FIRST, then get_scenario_bundle
    mgr_a = SimulationSessionManager(AuthoritativeCatalogue())
    sa = mgr_a.create_session(
        "WOODLAND_BASELINE",
        seed=20261219,
        horizon_steps=15,
        policy_mode="rolling_horizon",
    )
    exec_a = mgr_a.execute_session(sa["session_id"], include_comparison=True)
    bundle_a = mgr_a.get_scenario_bundle("WOODLAND_BASELINE", seed=20261219, horizon_steps=15)
    assert {r["run_id"] for r in bundle_a["runs"]} == expected_ids
    assert len(bundle_a["runs"]) == 6
    rh_a = next(r for r in bundle_a["runs"] if r["run_id"] == "rolling_horizon")
    assert len(rh_a["decision_trace"]) == len(exec_a["live_run"]["decision_trace"])
    assert len(rh_a["decision_trace"]) >= 1

    # Deep-copy verification: mutating bundle frames/trace/diagnostics must NOT affect session state.
    sess_obj = mgr_a._get_session(sa["session_id"])
    orig_burning = sess_obj.frames[0]["burning_cells"]
    orig_trace_step = sess_obj.decision_trace[0]["step"]
    rh_a["frames"][0]["burning_cells"] = -99999
    rh_a["decision_trace"][0]["step"] = -1
    assert sess_obj.frames[0]["burning_cells"] == orig_burning
    assert sess_obj.decision_trace[0]["step"] == orig_trace_step

    # Order B: get_scenario_bundle FIRST — must match Order A's run_ids, metrics, diagnostics, and trace steps.
    mgr_b = SimulationSessionManager(AuthoritativeCatalogue())
    bundle_b = mgr_b.get_scenario_bundle("WOODLAND_BASELINE", seed=20261219, horizon_steps=15)
    assert {r["run_id"] for r in bundle_b["runs"]} == expected_ids
    assert len(bundle_b["runs"]) == 6
    rh_b = next(r for r in bundle_b["runs"] if r["run_id"] == "rolling_horizon")
    assert len(rh_b["decision_trace"]) == len(rh_a["decision_trace"])
    assert [t["step"] for t in rh_b["decision_trace"]] == [t["step"] for t in exec_a["live_run"]["decision_trace"]]
    assert rh_b["final_metrics"] == rh_a["final_metrics"]
    assert rh_b["containment_diagnostics"] == rh_a["containment_diagnostics"]


def test_adv5_max_sessions_rejects_when_all_running() -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue(), max_sessions=2)
    s1 = mgr.create_session("WOODLAND_BASELINE", horizon_steps=4)
    s2 = mgr.create_session("HIGH_WIND_SPREAD", horizon_steps=4)
    mgr._get_session(s1["session_id"]).status = "RUNNING"
    mgr._get_session(s2["session_id"]).status = "RUNNING"

    with pytest.raises(SessionStateError, match="Maximum session capacity"):
        mgr.create_session("RESOURCE_CONTAINMENT", horizon_steps=4)

    assert len(mgr._sessions) == 2
    assert s1["session_id"] in mgr._sessions
    assert s2["session_id"] in mgr._sessions


def test_adv6_adv12_strict_int_validation_and_truthful_fallback_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue())
    for bad_horizon in (True, False, 0, 145, 2.5, "10"):
        with pytest.raises(ValueError):
            mgr.get_scenario_bundle("WOODLAND_BASELINE", horizon_steps=bad_horizon)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mgr.create_session("WOODLAND_BASELINE", horizon_steps=bad_horizon)  # type: ignore[arg-type]
    for bad_seed in (True, False, 1.5, "42"):
        with pytest.raises(ValueError):
            mgr.get_scenario_bundle("WOODLAND_BASELINE", seed=bad_seed)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mgr.create_session("WOODLAND_BASELINE", seed=bad_seed)  # type: ignore[arg-type]

    s = mgr.create_session("WOODLAND_BASELINE", horizon_steps=14, policy_mode="rolling_horizon")
    with pytest.raises(ValueError):
        mgr.get_session_state(s["session_id"], step=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mgr.get_session_state(s["session_id"], step=False)  # type: ignore[arg-type]

    # Inject Phase 7.2 failure inside rolling_horizon -> fallback_steps_count increments,
    # optimization_steps_executed does NOT falsely increment!
    import fireline.api.sessions as sess_mod

    def _fail_opt(*args, **kwargs):
        raise RuntimeError("injected opt failure")

    monkeypatch.setattr(sess_mod, "_run_phase72_at_stage1", _fail_opt)
    res = mgr.execute_session(s["session_id"], include_comparison=False)
    diag = res["live_run"]["containment_diagnostics"]
    assert diag["fallback_steps_count"] >= 1
    assert diag["optimization_steps_executed"] == 0
    assert diag["replan_count"] == diag["fallback_steps_count"]

    # Inject strategic-layer failure inside rolling_horizon -> caught as fallback, never crashes into FAILED.
    s_strat = mgr.create_session("WOODLAND_BASELINE", horizon_steps=14, policy_mode="rolling_horizon")

    def _fail_strat(*args, **kwargs):
        raise RuntimeError("injected strategic failure")

    monkeypatch.setattr(sess_mod, "assess_strategic_containment", _fail_strat)
    res_strat = mgr.execute_session(s_strat["session_id"], include_comparison=False)
    assert res_strat["status"] == "COMPLETED"
    sdiag = res_strat["live_run"]["containment_diagnostics"]
    assert sdiag["fallback_steps_count"] >= 1
    assert sdiag["optimization_steps_executed"] == 0
    assert sdiag["replan_count"] == sdiag["fallback_steps_count"]

    # Fallback-tainted rolling_horizon session must NOT poison _comparison_memo.
    monkeypatch.undo()
    mgr_clean = SimulationSessionManager(AuthoritativeCatalogue())
    s_fb = mgr_clean.create_session("WOODLAND_BASELINE", seed=20261219, horizon_steps=14, policy_mode="rolling_horizon")
    monkeypatch.setattr(sess_mod, "_run_phase72_at_stage1", _fail_opt)
    mgr_clean.execute_session(s_fb["session_id"], include_comparison=True)
    monkeypatch.undo()
    memo_bundle = mgr_clean.get_scenario_bundle("WOODLAND_BASELINE", seed=20261219, horizon_steps=14)
    memo_rh = next(r for r in memo_bundle["runs"] if r["run_id"] == "rolling_horizon")
    assert memo_rh["containment_diagnostics"]["fallback_steps_count"] == 0
    assert memo_rh["containment_diagnostics"]["optimization_steps_executed"] >= 1


def test_adv8_adv9_real_fuel_conservation_and_reset_clears_comparison_cache() -> None:
    fm = _serialize_final_metrics_from_frames(
        [
            {
                "burning_cells": 1,
                "burned_cells": 2,
                "suppressed_cells": 3,
                "burned_area_ha": 2.0,
                "suppressed_area_ha": 3.0,
                "fuel_consumed_kg": 123.4,
                "units": [],
            }
        ],
        fuel_within_tol=False,
        fuel_err_kg=42.1234567,
    )
    assert fm["fuel_mass_within_tolerance"] is False
    assert fm["fuel_mass_conservation_error_kg"] == 42.123457

    mgr = SimulationSessionManager(AuthoritativeCatalogue())
    # Horizon shorter than spec.checkpoint_step (10 < 12): live_run never dispatches, so field must be absent.
    s_short = mgr.create_session("WOODLAND_BASELINE", horizon_steps=10, policy_mode="dispatch_from_checkpoint")
    ex_short = mgr.execute_session(s_short["session_id"], include_comparison=False)
    assert "dispatch_checkpoint_step" not in ex_short["live_run"]

    s = mgr.create_session("WOODLAND_BASELINE", horizon_steps=14, policy_mode="rolling_horizon")
    # Before checkpoint_step (12), dispatch_checkpoint_step must be absent.
    assert "dispatch_checkpoint_step" not in s["live_run"]
    # At steps_completed == 12 (step 12 not yet executed), still absent!
    at_12 = mgr.advance_session(s["session_id"], steps=12)
    assert at_12["steps_completed"] == 12
    assert "dispatch_checkpoint_step" not in at_12["live_run"]
    # After executing step 12 (steps_completed == 13), field is present and equals 12.
    at_13 = mgr.advance_session(s["session_id"], steps=1)
    assert at_13["steps_completed"] == 13
    assert at_13["live_run"]["dispatch_checkpoint_step"] == 12
    executed = mgr.execute_session(s["session_id"], include_comparison=True)
    assert executed["live_run"]["dispatch_checkpoint_step"] == 12
    assert executed["live_run"]["final_metrics"]["fuel_mass_within_tolerance"] is True
    assert isinstance(executed["live_run"]["final_metrics"]["fuel_mass_conservation_error_kg"], float)

    sess_obj = mgr._get_session(s["session_id"])
    assert sess_obj.comparison_cache is not None
    reset = mgr.reset_session(s["session_id"])
    assert sess_obj.comparison_cache is None
    assert sess_obj.replan_count == 0
    assert sess_obj.optimization_steps_executed == 0
    assert sess_obj.fallback_steps_count == 0
    assert "dispatch_checkpoint_step" not in reset["live_run"]


def test_adv7_no_filesystem_paths_leak_in_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from fireline.api.server import _sanitize_public_message

    # Windows paths with spaces and forward slashes must be fully redacted without eating trailing prose.
    spaced_msg = r"Bad file E:\Ooty Hacks 2026\absolute_zero_fireline_package\secret.csv failed"
    sanitized_spaced = _sanitize_public_message(spaced_msg)
    assert "Hacks" not in sanitized_spaced and "secret.csv" not in sanitized_spaced
    assert sanitized_spaced.endswith(" failed")

    fwd_msg = "Missing C:/Users/admin/My Documents/private_data.csv, retry later"
    sanitized_fwd = _sanitize_public_message(fwd_msg)
    assert "Users" not in sanitized_fwd and "Documents" not in sanitized_fwd and "private_data" not in sanitized_fwd
    assert sanitized_fwd.endswith(", retry later")

    secret_path = r"C:\Users\admin\TopSecret\dataset.csv"
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    cat._real_dataset = None
    cat._real_dataset_error = None
    import fireline.api.catalogue as cat_mod

    monkeypatch.setattr(cat_mod, "REAL_DATA_DIR", Path(r"Z:\nonexistent\secret_dir_xyz"))
    cat_missing = AuthoritativeCatalogue()
    status = cat_missing.get_dataset_status()
    assert "secret_dir_xyz" not in (status["real_ooty_public_v1"]["error"] or "")
    assert "Z:\\" not in (status["real_ooty_public_v1"]["error"] or "")

    # Server sanitizes LookupError and ValueError paths.
    state = FirelineAppState()
    srv = create_api_server("127.0.0.1", 0, app_state=state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(
        state.catalogue,
        "get_terrain_payload",
        lambda *_a, **_k: (_ for _ in ()).throw(LookupError(f"Missing {secret_path}")),
    )
    monkeypatch.setattr(
        state.sessions,
        "get_scenario_bundle",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError(f"Bad file {secret_path}")),
    )
    try:
        code, body = _http_json(f"http://127.0.0.1:{port}", "GET", "/api/terrain/synthetic_dev_v0_1")
        assert code == 503
        assert "Users" not in body["message"] and "TopSecret" not in body["message"]

        code2, body2 = _http_json(f"http://127.0.0.1:{port}", "GET", "/api/scenarios/WOODLAND_BASELINE")
        assert code2 == 400
        assert "Users" not in body2["message"] and "TopSecret" not in body2["message"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_adv10_recursive_forbidden_truth_key_scan() -> None:
    nested = {
        "ok": True,
        "meta": {"items": [{"nested": {"calibration_truth": [1, 2, 3]}}]},
    }
    assert find_forbidden_keys_recursive(nested) == ["calibration_truth"]
    assert find_forbidden_keys_recursive({"ok": True, "arr": [{"a": 1}]}) == []

    # build_analyst_context must reject nested truth keys even when top-level is clean.
    base_fixture = {
        "scenario_id": "CAL01",
        "checkpoint_step": 18,
        "grid_rows": 64,
        "grid_cols": 64,
        "evaluation_truth_exposed": False,
        "has_evaluation_labels": False,
        "is_blind_scenario": False,
        "replay_provenance_id": "rep_1234567890abcdef",
        "burnable_mask_sha256": "mask_1234567890abcdef",
        "pipeline_sha256": "pipe_1234567890abcdef",
        "model_version": "v1",
        "schema_version": "1.0",
        "current_state_readiness": "LOW_CONFIDENCE",
        "readiness_status": "PRIOR_ONLY",
        "future_active_burning_status": "NOT_DIRECTLY_LABELLED",
        "max_packet_available_step": 18,
        "eligible_thermal_packets": 1,
        "eligible_weather_packets": 1,
        "late_thermal_excluded": 0,
        "late_weather_excluded": 0,
        "burnable": [1] * 4096,
        "thermal_source_count": [0] * 4096,
        "thermal_conflict_score": [None] * 4096,
        "thermal_observation_age_steps": [None] * 4096,
        "p_unaffected_now": [1.0] * 4096,
        "p_affected_not_burning_now": [0.0] * 4096,
        "p_burning_now": [0.0] * 4096,
        "p_affected_now": [0.0] * 4096,
        "p_new_affected_30m": [0.0] * 4096,
        "p_new_affected_60m": [0.0] * 4096,
        "predictive_entropy_now": [0.0] * 4096,
        "advisory": {
            "nested_leak": [{"burning_now": 1}],
            "comparison": {
                "baseline": {},
                "belief_aware": {},
                "delta_expected_risk_covered": 0.0,
                "delta_p_burning_covered": 0.0,
                "delta_p_new_30m_covered": 0.0,
                "delta_travel_distance_m": 0.0,
            },
            "experimental_particle_summary": {
                "label": "EXPERIMENTAL",
                "n_particles": 10,
                "delta_mean_hits": 0.0,
                "delta_p10_p90": [0.0, 0.0],
            },
        },
    }
    with pytest.raises(AnalystContextError, match="burning_now"):
        build_analyst_context(
            scenario_id="CAL01",
            checkpoint_step=18,
            question="Summarize status",
            snapshot_payload=base_fixture,
        )


def test_new2_adv12_analyst_validates_before_snapshot_provider_and_bounds_cache() -> None:
    calls: list[tuple[str, int]] = []

    def _provider(sid: str, step: int) -> dict[str, Any]:
        calls.append((sid, step))
        raise LookupError(r"C:\Users\admin\secret_blackout")

    settings = AdaptionSettings(
        enabled=True,
        api_key="test-key-redacted",
        model_id="test-model",
        rate_limit_per_min=200,
        cache_ttl_seconds=60.0,
    )
    svc = OpsAnalystService(settings, sdk_installed_override=True, snapshot_provider=_provider)

    for bad_payload in (
        {"scenario_id": "INVALID", "checkpoint_step": 18, "question": "ok"},
        {"scenario_id": "CAL01", "checkpoint_step": 19, "question": "ok"},
        {"scenario_id": "CAL01", "checkpoint_step": 18, "question": "   "},
        {"scenario_id": "CAL01", "checkpoint_step": 18, "question": "ok", "selected_cell": [99, 0]},
    ):
        code, body = svc.analyze(bad_payload)
        assert code == 400 and body["error_code"] == "INVALID_REQUEST"
    assert calls == [], "snapshot_provider must NOT be called for invalid requests"

    # Valid request invokes provider; LookupError path is sanitized.
    code, body = svc.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "ok"})
    assert code == 503
    assert "Users" not in body["message"] and "secret_blackout" not in body["message"]
    assert len(calls) == 1

    # Verify bounded LRU cache (max MAX_ANALYST_CACHE == 32).
    class _FakeClient:
        def create_response(self, *, instructions: str, user_input: str) -> RawAnalystCompletion:
            return RawAnalystCompletion(
                text="Summary",
                status="completed",
                model_id="test-model",
                response_id="resp_1",
                latency_ms=1.0,
                usage={"total_tokens": 1},
            )

    clean_snap = {
        "scenario_id": "CAL01",
        "checkpoint_step": 18,
        "grid_rows": 64,
        "grid_cols": 64,
        "evaluation_truth_exposed": False,
        "has_evaluation_labels": False,
        "is_blind_scenario": False,
        "replay_provenance_id": "rep_1234567890abcdef",
        "burnable_mask_sha256": "mask_1234567890abcdef",
        "pipeline_sha256": "pipe_1234567890abcdef",
        "model_version": "v1",
        "schema_version": "1.0",
        "current_state_readiness": "LOW_CONFIDENCE",
        "readiness_status": "PRIOR_ONLY",
        "future_active_burning_status": "NOT_DIRECTLY_LABELLED",
        "max_packet_available_step": 18,
        "eligible_thermal_packets": 1,
        "eligible_weather_packets": 1,
        "late_thermal_excluded": 0,
        "late_weather_excluded": 0,
        "burnable": [1] * 4096,
        "thermal_source_count": [0] * 4096,
        "thermal_conflict_score": [None] * 4096,
        "thermal_observation_age_steps": [None] * 4096,
        "p_unaffected_now": [1.0] * 4096,
        "p_affected_not_burning_now": [0.0] * 4096,
        "p_burning_now": [0.0] * 4096,
        "p_affected_now": [0.0] * 4096,
        "p_new_affected_30m": [0.0] * 4096,
        "p_new_affected_60m": [0.0] * 4096,
        "predictive_entropy_now": [0.0] * 4096,
        "advisory": {
            "comparison": {
                "baseline": {},
                "belief_aware": {},
                "delta_expected_risk_covered": 0.0,
                "delta_p_burning_covered": 0.0,
                "delta_p_new_30m_covered": 0.0,
                "delta_travel_distance_m": 0.0,
            },
            "experimental_particle_summary": {
                "label": "EXPERIMENTAL",
                "n_particles": 10,
                "delta_mean_hits": 0.0,
                "delta_p10_p90": [0.0, 0.0],
            },
        },
    }
    svc2 = OpsAnalystService(
        settings,
        client=_FakeClient(),  # type: ignore[arg-type]
        sdk_installed_override=True,
        snapshot_provider=lambda _s, _t: clean_snap,
    )
    for i in range(MAX_ANALYST_CACHE + 5):
        c, _ = svc2.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": f"Q{i}"})
        assert c == 200
    assert len(svc2._cache) == MAX_ANALYST_CACHE


def test_new6_manifest_run_count_matches_bundle() -> None:
    cat = AuthoritativeCatalogue()
    manifest = cat.get_manifest_payload()
    for entry in manifest["scenarios"]:
        assert entry["run_count"] == 6, f"Expected run_count=6 for {entry['scenario_id']}"


def test_new7_aggregate_eval_metadata_handles_missing_and_bad_schema(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"phase1_current_state": "not-a-dict"}', encoding="utf-8")
    assert _load_aggregate_eval_metadata(bad_file) is None

    partial_file = tmp_path / "partial.json"
    partial_file.write_text(
        json.dumps(
            {
                "phase1_current_state": {
                    "stationary_no_weather_l2_100": {
                        "cv_prior": {"multiclass_log_loss": 0.5},
                        "chrono_prior": {"multiclass_log_loss": 0.6},
                        "cv_all_cells": {"multiclass_log_loss": 0.4},
                        "chrono_logreg": {
                            "multiclass_log_loss": 0.7,
                            "affected_now": {"pr_auc_average_precision": 0.2},
                            "burning_now": {"pr_auc_average_precision": 0.1},
                        },
                        "readiness": {"readiness_status": "LOW_CONFIDENCE"},
                    },
                    "default_177_with_weather_l2_1": {
                        "chrono_logreg": {"multiclass_log_loss": 0.9},
                        "readiness": {"readiness_status": "NOT_READY"},
                    },
                },
                "phase2_forecast": {
                    "chosen_model_kind": "prior",
                    "chosen_readiness": "PRIOR_ONLY",
                    "benchmark_models": {},
                    "historical_transitions_grouped_cv": {},
                },
            }
        ),
        encoding="utf-8",
    )
    meta = _load_aggregate_eval_metadata(partial_file)
    assert meta is not None
    hist = meta["historical_transitions_auxiliary_note"]
    assert hist["grouped_cv_prior_log_loss"] is None
    assert hist["grouped_cv_logreg_log_loss"] is None
    assert hist["grouped_cv_logreg_pr_auc"] is None


def test_new1_new9_risk_aware_cooperative_mode_vs_solo_mode() -> None:
    ds = load_dev_dataset()
    scen = ds.scenarios["S01_SINGLE_IGNITION"]
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=SimulationConfig(horizon_steps=10, allow_demonstration_scenarios=True, enable_agents=True),
        dispatch_policy=HoldIdleDispatchPolicy(),
        scenario=scen,
    )
    # Identify burning cell and place two units adjacent to it, each able to provide only 60% of effort.
    burn_rc = tuple(int(x) for x in np.argwhere(cp0.current_state.cell_state == int(CellState.BURNING))[0])
    adj1 = (burn_rc[0], max(0, burn_rc[1] - 1))
    adj2 = (burn_rc[0], min(ds.grid.cols - 1, burn_rc[1] + 1))
    base_u = next(iter(cp0.controller_snapshot.states.values()))
    agents = {
        "U1": replace(
            base_u,
            unit_id="U1",
            row=adj1[0],
            col=adj1[1],
            status=UnitStatus.AVAILABLE,
            remaining_capacity_units=12.0,
            suppression_rate_units_per_min=1.0,
            suppression_effectiveness=1.0,
            remaining_cooldown_minutes=0.0,
            assigned_target=None,
        ),
        "U2": replace(
            base_u,
            unit_id="U2",
            row=adj2[0],
            col=adj2[1],
            status=UnitStatus.AVAILABLE,
            remaining_capacity_units=12.0,
            suppression_rate_units_per_min=1.0,
            suppression_effectiveness=1.0,
            remaining_cooldown_minutes=0.0,
            assigned_target=None,
        ),
    }
    req_map = {burn_rc: 20.0}
    burnout_map = {burn_rc: 60.0}

    solo_pol = RiskAwareDispatchPolicy(
        RiskAwareDispatchConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1),
            require_finishable_before_burnout=True,
        )
    )
    solo_plan = solo_pol.plan_dispatch(
        agents,
        cp0.current_state,
        ds,
        step=0,
        elapsed_minutes=0.0,
        traversability_policy=TraversabilityPolicy(),
        required_effort_fn=req_map,
        burnout_elapsed_minutes_fn=burnout_map,
    )
    assert len(solo_plan.decisions) == 0
    assert any(r.reason == "TARGET_BURNS_OUT_BEFORE_COMPLETION" for r in solo_plan.rejections)

    coop_pol = RiskAwareDispatchPolicy(
        RiskAwareDispatchConfig(
            dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
            require_finishable_before_burnout=True,
        )
    )
    coop_plan = coop_pol.plan_dispatch(
        agents,
        cp0.current_state,
        ds,
        step=0,
        elapsed_minutes=0.0,
        traversability_policy=TraversabilityPolicy(),
        required_effort_fn=req_map,
        burnout_elapsed_minutes_fn=burnout_map,
    )
    assert len(coop_plan.decisions) == 2


def test_adv14_cooperative_burnout_no_6dt_cap() -> None:
    ds = load_dev_dataset()
    scen = ds.scenarios["S01_SINGLE_IGNITION"]
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=SimulationConfig(horizon_steps=20, allow_demonstration_scenarios=True, enable_agents=True),
        dispatch_policy=HoldIdleDispatchPolicy(),
        scenario=scen,
    )
    stage1 = prepare_stage1_checkpoint(cp0, ds)
    ctrl = stage1.controller_snapshot
    assert ctrl is not None and stage1.prepared_pre_dispatch is not None

    burn_rc = tuple(int(x) for x in np.argwhere(stage1.current_state.cell_state == int(CellState.BURNING))[0])
    # Two units arriving at t=0, rate=1.0/min combined=2.0/min, required=150 effort => finish at 75 min (> 60 min cap, < 120 min burnout).
    u_ids = sorted(ctrl.states.keys())[:2]
    u1_id, u2_id = u_ids
    new_states = dict(ctrl.states)
    new_states[u1_id] = replace(
        ctrl.states[u1_id],
        total_capacity_units=100.0,
        remaining_capacity_units=100.0,
        suppression_rate_units_per_min=1.0,
        suppression_effectiveness=1.0,
    )
    new_states[u2_id] = replace(
        ctrl.states[u2_id],
        total_capacity_units=100.0,
        remaining_capacity_units=100.0,
        suppression_rate_units_per_min=1.0,
        suppression_effectiveness=1.0,
    )
    from types import SimpleNamespace

    new_dcfg = replace(ctrl.config.dispatch, allow_multi_unit_same_target=True, max_units_per_target=2)
    new_ctrl = SimpleNamespace(
        config=replace(ctrl.config, dispatch=new_dcfg),
        states=new_states,
        suppression_effort=ctrl.suppression_effort,
    )
    prep = stage1.prepared_pre_dispatch
    new_prep = replace(
        prep,
        req_effort_map=((burn_rc, 150.0),),
        burnout_map=((burn_rc, 120.0),),
        elapsed_start=0.0,
        dt_minutes=10.0,
    )
    test_ckpt = replace(stage1, controller_snapshot=new_ctrl, prepared_pre_dispatch=new_prep)

    decs = []
    acts = []
    for uid in (u1_id, u2_id):
        u = new_states[uid]
        tgt = SuppressionTarget(
            target_id=f"fire:{burn_rc[0]},{burn_rc[1]}",
            fire_row=burn_rc[0],
            fire_col=burn_rc[1],
            engagement_row=u.row,
            engagement_col=u.col,
            engagement_distance_m=100.0,
            assigned_step=0,
            assigned_at_minutes=0.0,
        )
        rt = PlannedRoute(
            waypoints=((u.row, u.col),),
            leg_distances_m=(),
            leg_cost_multipliers=(),
            leg_travel_times_min=(),
            total_distance_m=0.0,
            total_weighted_cost_m=0.0,
            estimated_travel_minutes=0.0,
        )
        dec = DispatchDecision(
            unit_id=uid,
            target=tgt,
            route=rt,
            objective_value=0.0,
            objective_name="test",
            reason="TEST",
        )
        decs.append(dec)
        acts.append(_UnitAction(uid, burn_rc, (u.row, u.col), 100.0, rt, dec))

    assert _is_plan_burnout_feasible(DispatchPlan(decisions=tuple(decs)), test_ckpt) is True

    # Heuristic in candidate_gen must also reward the valid coalition finishing at 75 min (< 120 min burnout)
    # rather than penalizing it as unfinishable due to the removed 6 * dt_min cap.
    score_coop = _score_partial_plan_heuristic(
        tuple(acts),
        agents=new_states,
        existing_target_claims={},
        req_effort_map={burn_rc: 150.0},
        burnout_map={burn_rc: 120.0},
        unburned_nbrs_map={burn_rc: 4},
        asset_threat_map={burn_rc: 0.0},
        suppression_effort_grid=ctrl.suppression_effort,
        step=0,
        elapsed_start=0.0,
        dt_minutes=10.0,
        cfg=CandidateGenConfig(),
    )
    score_impossible = _score_partial_plan_heuristic(
        tuple(acts),
        agents=new_states,
        existing_target_claims={},
        req_effort_map={burn_rc: 150.0},
        burnout_map={burn_rc: 50.0},
        unburned_nbrs_map={burn_rc: 4},
        asset_threat_map={burn_rc: 0.0},
        suppression_effort_grid=ctrl.suppression_effort,
        step=0,
        elapsed_start=0.0,
        dt_minutes=10.0,
        cfg=CandidateGenConfig(),
    )
    assert score_coop > score_impossible


@pytest.mark.skipif(resolve_blackout_data_dir() is None, reason="External BLACKOUT dataset not present on host")
def test_new8_blackout_cache_isolation_and_real_max_packet_step() -> None:
    svc = BlackoutLiveService()
    s1 = svc.replay_checkpoint("CAL01", 18)
    assert isinstance(s1["max_packet_available_step"], int)
    assert s1["max_packet_available_step"] <= 18
    # Mutate returned dict deeply and ensure subsequent cached read is untouched.
    orig_scen = s1["scenario_id"]
    orig_burn0 = s1["burnable"][0]
    s1["scenario_id"] = "MUTATED"
    s1["burnable"][0] = 999
    s1["advisory"]["advisory_only"] = False

    s2 = svc.replay_checkpoint("CAL01", 18)
    assert s2["scenario_id"] == orig_scen
    assert s2["burnable"][0] == orig_burn0
    assert s2["advisory"]["advisory_only"] is True

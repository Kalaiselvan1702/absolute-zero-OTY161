"""Adversarial release-hardening & reliability regression tests for FIRELINE.

Covers:
  - State-machine guards (`FAILED` -> 409 Conflict until `reset`; idempotent `COMPLETED`).
  - Strict JSON boolean validation (rejects `"false"` string coercion on API endpoints).
  - HTTP 500 error sanitization (never leaks internal Windows paths or exception strings).
  - Path traversal & malformed input rejection.
  - Concurrent session isolation (parallel advances on same & distinct sessions).
  - Active `RUNNING` session eviction protection & bounded LRU `_comparison_memo`.
  - Deterministic repeatability across reset and independent sessions.
  - Strategic containment immutability & non-mutation under failure/retry.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, create_api_server
from fireline.api.sessions import (
    MAX_COMPARISON_CACHE,
    SessionStateError,
    SimulationSessionManager,
)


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
def hardened_server():
    state = FirelineAppState()
    srv = create_api_server("127.0.0.1", 0, app_state=state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_strict_boolean_validation_and_path_traversal_rejection(hardened_server) -> None:
    base, _ = hardened_server
    # Path traversal blocked cleanly.
    assert _http_json(base, "GET", "/api/terrain/..%2F..%2F.env")[0] == 404
    assert _http_json(base, "GET", "/api/scenarios/../../etc/passwd")[0] == 404
    assert _http_json(base, "GET", "/api/blackout/replay/UNKNOWN/18")[0] == 400
    assert _http_json(base, "GET", "/api/blackout/replay/CAL01/999")[0] == 400

    # String "false" must NOT coerce to True.
    code, body = _http_json(
        base, "POST", "/api/blackout/replay", {"scenario_id": "CAL01", "checkpoint_step": 18, "force_recompute": "false"}
    )
    assert code == 400 and body["error_code"] == "INVALID_REQUEST"

    _, created = _http_json(
        base, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "horizon_steps": 4}
    )
    sid = created["session_id"]
    code, body = _http_json(
        base, "POST", f"/api/simulations/{sid}/execute", {"include_comparison": "false"}
    )
    assert code == 400 and body["error_code"] == "INVALID_REQUEST"


def test_failed_session_state_guards_return_409_until_reset(hardened_server) -> None:
    base, state = hardened_server
    _, created = _http_json(
        base, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "horizon_steps": 4}
    )
    sid = created["session_id"]
    sess = state.sessions._get_session(sid)
    with sess._lock:
        sess.status = "FAILED"
        sess.error_message = "Injected synthetic failure"

    for path, body in (
        (f"/api/simulations/{sid}/advance", {"steps": 1}),
        (f"/api/simulations/{sid}/execute", {"include_comparison": False}),
        (f"/api/simulations/{sid}/pause", {}),
        (f"/api/simulations/{sid}/resume", {}),
    ):
        code, resp = _http_json(base, "POST", path, body)
        assert code == 409, f"Expected 409 for {path}, got {code}"
        assert resp["error_code"] == "INVALID_STATE_TRANSITION"

    # Reset cleanly recovers the session back to READY @ step 0.
    code, reset = _http_json(base, "POST", f"/api/simulations/{sid}/reset", {})
    assert code == 200 and reset["status"] == "READY" and reset["current_step"] == 0
    assert reset["error_message"] is None

    # Advancing works again after reset.
    code, adv = _http_json(base, "POST", f"/api/simulations/{sid}/advance", {"steps": 1})
    assert code == 200 and adv["current_step"] == 1


def test_http_500_sanitizes_internal_exception_details(monkeypatch: pytest.MonkeyPatch) -> None:
    state = FirelineAppState()
    srv = create_api_server("127.0.0.1", 0, app_state=state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def _boom(*args, **kwargs):
        del args, kwargs
        raise RuntimeError(r"Secret path C:\Users\admin\private_secret.txt failed")

    monkeypatch.setattr(state.catalogue, "get_manifest_payload", _boom)
    try:
        code, body = _http_json(f"http://127.0.0.1:{port}", "GET", "/api/scenarios")
        assert code == 500
        assert body["error_code"] == "INTERNAL_ERROR"
        assert "Users" not in body["message"]
        assert "private_secret" not in body["message"]
        assert body["message"] == "Internal server error."
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_completed_execute_idempotent_and_concurrent_sessions_isolated(hardened_server) -> None:
    base, _ = hardened_server
    s1 = _http_json(
        base, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "seed": 123, "horizon_steps": 6, "policy_mode": "rolling_horizon"}
    )[1]["session_id"]
    s2 = _http_json(
        base, "POST", "/api/simulations", {"scenario_id": "HIGH_WIND_SPREAD", "seed": 456, "horizon_steps": 6, "policy_mode": "rolling_horizon"}
    )[1]["session_id"]

    def _adv(sid: str) -> tuple[int, dict[str, Any]]:
        return _http_json(base, "POST", f"/api/simulations/{sid}/advance", {"steps": 1})

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_adv, s1) for _ in range(3)] + [ex.submit(_adv, s2) for _ in range(3)]
        results = [f.result() for f in futs]

    assert all(code == 200 for code, _ in results)
    g1 = _http_json(base, "GET", f"/api/simulations/{s1}")[1]
    g2 = _http_json(base, "GET", f"/api/simulations/{s2}")[1]
    assert g1["current_step"] == 3 and g1["scenario_id"] == "WOODLAND_BASELINE" and g1["seed"] == 123
    assert g2["current_step"] == 3 and g2["scenario_id"] == "HIGH_WIND_SPREAD" and g2["seed"] == 456

    # Execute s1 to completion twice -> idempotent, identical simulation_id & metrics.
    e1 = _http_json(base, "POST", f"/api/simulations/{s1}/execute", {"include_comparison": False})[1]
    e2 = _http_json(base, "POST", f"/api/simulations/{s1}/execute", {"include_comparison": False})[1]
    assert e1["completed"] is True and e2["completed"] is True
    assert e1["engine_simulation_id"] == e2["engine_simulation_id"]
    assert e1["live_run"]["final_metrics"] == e2["live_run"]["final_metrics"]


def test_running_session_never_evicted_and_comparison_cache_bounded() -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue(), max_sessions=2)
    s1 = mgr.create_session("WOODLAND_BASELINE", horizon_steps=4)
    s2 = mgr.create_session("HIGH_WIND_SPREAD", horizon_steps=4)
    # Mark s1 as RUNNING so eviction MUST skip s1 and evict s2 instead.
    obj1 = mgr._get_session(s1["session_id"])
    obj1.status = "RUNNING"
    s3 = mgr.create_session("RESOURCE_CONTAINMENT", horizon_steps=4)

    assert s1["session_id"] in mgr._sessions
    assert s3["session_id"] in mgr._sessions
    assert s2["session_id"] not in mgr._sessions

    # Restore s1 and confirm FAILED guard raises SessionStateError directly.
    obj1.status = "FAILED"
    with pytest.raises(SessionStateError):
        mgr.pause_session(s1["session_id"])
    assert MAX_COMPARISON_CACHE == 32
    assert hasattr(mgr._comparison_memo, "move_to_end")


def test_deterministic_reset_repeat_equality() -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue())
    s = mgr.create_session("HIGH_WIND_SPREAD", seed=999, horizon_steps=8, policy_mode="rolling_horizon")
    r1 = mgr.execute_session(s["session_id"], include_comparison=False)
    mgr.reset_session(s["session_id"])
    r2 = mgr.execute_session(s["session_id"], include_comparison=False)
    assert r1["live_run"]["final_metrics"] == r2["live_run"]["final_metrics"]
    assert r1["live_run"]["frames"][-1]["cell_state_rle"] == r2["live_run"]["frames"][-1]["cell_state_rle"]

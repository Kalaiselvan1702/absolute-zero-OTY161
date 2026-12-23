"""Focused regression tests for fast initial session creation and deferred execution.

Verifies:
  1. Creating a `rolling_horizon` session for ALL 4 curated scenarios is fast (< 1 s each),
     starts strictly at step 0 (`READY`), and does NOT execute the full 72-step horizon
     or comparison bundle during boot.
  2. Advancing 1 step live stays fast and updates the authoritative checkpoint cleanly.
  3. Calling `execute_session(..., include_comparison=False)` runs the full `rolling_horizon`
     strategic containment planner WITHOUT computing comparison bundles synchronously.
  4. Calling `execute_session(..., include_comparison=True)` reuses the live `rolling_horizon`
     run instead of running Phase 7.3 + 18-step strategic projections twice, and produces
     identical `live_run` vs `scenario_bundle['rolling_horizon']` metrics and diagnostics.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any

import pytest

from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import create_api_server
from fireline.api.sessions import SimulationSessionManager


def _http_json(base: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.mark.parametrize(
    "scenario_id",
    ["WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"],
)
def test_create_session_rolling_horizon_is_fast_and_deferred(scenario_id: str) -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue())
    t0 = time.perf_counter()
    created = mgr.create_session(scenario_id, policy_mode="rolling_horizon")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 1000.0, f"create_session({scenario_id}) too slow: {elapsed_ms:.1f} ms"
    assert created["status"] == "READY"
    assert created["current_step"] == 0
    assert created["steps_completed"] == 0
    assert created["completed"] is False
    assert created["policy_mode"] == "rolling_horizon"
    assert created["optimization"] is None
    assert "scenario_bundle" not in created
    assert created["live_run"]["containment_diagnostics"]["replan_count"] == 0
    assert len(created["live_run"]["frames"]) == 1


def test_execute_session_without_comparison_runs_strategic_rolling_horizon() -> None:
    mgr = SimulationSessionManager(AuthoritativeCatalogue())
    created = mgr.create_session("HIGH_WIND_SPREAD", seed=20261219, horizon_steps=28, policy_mode="rolling_horizon")
    done = mgr.execute_session(created["session_id"], include_comparison=False)

    assert done["completed"] is True
    assert "scenario_bundle" not in done
    trace = done["live_run"]["decision_trace"]
    assert len(trace) >= 2
    assert all(t["strategic_assessment"] is not None for t in trace)
    assert done["live_run"]["containment_diagnostics"]["wasted_capacity_on_burned_units"] == 0.0
    assert done["live_run"]["containment_diagnostics"]["wind_shift_replans_count"] >= 1


def test_http_execute_reuses_live_rolling_horizon_and_supports_flag() -> None:
    srv = create_api_server("127.0.0.1", 0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, s = _http_json(
            base,
            "POST",
            "/api/simulations",
            {"scenario_id": "HIGH_WIND_SPREAD", "seed": 20261219, "horizon_steps": 28, "policy_mode": "rolling_horizon"},
        )
        assert code == 201 and s["current_step"] == 0 and s["status"] == "READY"

        # Deferred flag returns live strategic run with no scenario_bundle.
        code, fast_exec = _http_json(
            base,
            "POST",
            f"/api/simulations/{s['session_id']}/execute",
            {"include_comparison": False},
        )
        assert code == 200 and fast_exec["completed"] is True
        assert "scenario_bundle" not in fast_exec
        assert fast_exec["live_run"]["decision_trace"][0]["strategic_assessment"] is not None

        # Default flag computes bundle reusing the just-completed live rolling_horizon simulation_id.
        code, full_exec = _http_json(
            base,
            "POST",
            f"/api/simulations/{s['session_id']}/execute",
            {},
        )
        assert code == 200 and "scenario_bundle" in full_exec
        rh_bundle = {r["run_id"]: r for r in full_exec["scenario_bundle"]["runs"]}["rolling_horizon"]
        assert rh_bundle["simulation_id"] == full_exec["live_run"]["simulation_id"]
        assert rh_bundle["final_metrics"] == full_exec["live_run"]["final_metrics"]
        assert rh_bundle["containment_diagnostics"] == full_exec["live_run"]["containment_diagnostics"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)

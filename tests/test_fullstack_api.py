"""Comprehensive HTTP integration tests for the unified FIRELINE API server.

Verifies:
    - GET /api/health contract and dataset availability
    - Curated scenario catalogue contains EXACTLY 4 user-facing scenarios
      (hiding S03_DRY_FUEL and raw dev clutter)
    - Complete simulation lifecycle across all 4 curated scenarios:
      create -> advance (+1, +3) -> pause -> resume -> reset -> deterministic repeat -> execute/comparison
    - Non-burnable & permanent water (code=80) invariants preserved on live backend frames
    - API error validation (400, 404, 413, 503 when BLACKOUT dataset unavailable)
    - Live BLACKOUT causal replay across CAL01, BLIND01, BLIND02 at ALL 5 checkpoints
      (18, 30, 42, 54, 66) with strict causality, zero truth keys, LOW_CONFIDENCE/PRIOR_ONLY,
      and non-mutating advisory invariants
    - OPS Analyst isolation (disabled by default, 0 live Adaption credits spent)
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fireline.analyst.config import AdaptionSettings
from fireline.analyst.context_builder import FORBIDDEN_FIXTURE_KEYS
from fireline.analyst.service import OpsAnalystService
from fireline.api.blackout_service import resolve_blackout_data_dir
from fireline.api.server import FirelineAppState, create_api_server

BLACKOUT_DIR = resolve_blackout_data_dir()


def _http_json(base_url: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw else {}


def _decode_rle(rle: list[int], expected: int = 4096) -> np.ndarray:
    out = np.zeros(expected, dtype=np.uint8)
    pos = 0
    for i in range(0, len(rle), 2):
        val, cnt = int(rle[i]), int(rle[i + 1])
        out[pos : pos + cnt] = val
        pos += cnt
    assert pos == expected
    return out


@pytest.fixture(scope="module")
def live_api_server():
    analyst = OpsAnalystService(AdaptionSettings(enabled=False))
    state = FirelineAppState(analyst=analyst)
    server = create_api_server("127.0.0.1", 0, app_state=state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_health_and_curated_four_scenario_catalogue(live_api_server) -> None:
    base_url, _ = live_api_server
    code, health = _http_json(base_url, "GET", "/api/health")
    assert code == 200
    assert health["status"] == "OK"
    assert health["source"] == "LIVE_PYTHON_BACKEND"
    assert health["engine_ready"] is True
    assert health["curated_scenario_count"] == 4
    assert health["datasets"]["synthetic_dev_v0_1"]["available"] is True
    assert health["datasets"]["real_ooty_public_v1"]["available"] is True
    assert health["analyst"]["available"] is False

    code, cat = _http_json(base_url, "GET", "/api/scenarios")
    assert code == 200
    assert cat["source"] == "LIVE_PYTHON_BACKEND"
    ids = [s["scenario_id"] for s in cat["scenarios"]]
    assert ids == [
        "WOODLAND_BASELINE",
        "HIGH_WIND_SPREAD",
        "TERRAIN_BOUNDARIES",
        "RESOURCE_CONTAINMENT",
    ]
    assert "S03_DRY_FUEL" not in ids
    assert "S04_MULTI_IGNITION" not in ids
    for s in cat["scenarios"]:
        assert s["provenance_banner"] == "SYNTHETIC DEMONSTRATION"
        assert s["demonstration_objective"]
        assert s["weather_wind_config"]
        assert s["resource_config"]
        assert s["seed"] == 20261219


def test_evidence_and_terrain_endpoints(live_api_server) -> None:
    base_url, _ = live_api_server
    for ds_id in ("synthetic_dev_v0_1", "real_ooty_public_v1"):
        code, ter = _http_json(base_url, "GET", f"/api/terrain/{ds_id}")
        assert code == 200
        assert ter["source"] == "LIVE_PYTHON_BACKEND"
        assert ter["grid"]["rows"] == 64 and ter["grid"]["cols"] == 64
        bm = _decode_rle(ter["layers"]["burnable_mask"])
        lc = _decode_rle(ter["layers"]["landcover_code"])
        # Permanent water (80) must NEVER be burnable
        assert int(bm[lc == 80].sum()) == 0
        assert ter["dataset_identity"]["dataset_id"] == ds_id

    code, ev = _http_json(base_url, "GET", "/api/evidence")
    assert code == 200
    by_id = {r["id"]: r["status"] for r in ev["mission01_compliance_matrix"]}
    assert by_id["M01-9"] == "IMPLEMENTED"
    assert by_id["M01-10"] == "IMPLEMENTED"
    assert by_id["M01-8"] == "NOT AVAILABLE / BLOCKED"


@pytest.mark.parametrize(
    "scenario_id",
    ["WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"],
)
def test_simulation_session_lifecycle_and_invariants(live_api_server, scenario_id: str) -> None:
    base_url, _ = live_api_server

    # 1. Create session at step 0 with 16-step test horizon
    code, created = _http_json(
        base_url,
        "POST",
        "/api/simulations",
        {"scenario_id": scenario_id, "seed": 20261219, "horizon_steps": 16},
    )
    assert code == 201
    sid = created["session_id"]
    assert sid.startswith("sim_sess_")
    assert created["status"] == "READY"
    assert created["current_step"] == 0
    assert created["steps_completed"] == 0
    frame0 = created["current_frame"]
    assert frame0["step"] == 0

    # Fetch matching terrain to assert water/non-burnable invariants
    _, ter = _http_json(base_url, "GET", f"/api/terrain/{created['dataset_id']}")
    bm = _decode_rle(ter["layers"]["burnable_mask"])
    lc = _decode_rle(ter["layers"]["landcover_code"])

    # 2. Advance +1 then +3 steps
    code, s1 = _http_json(base_url, "POST", f"/api/simulations/{sid}/advance", {"steps": 1})
    assert code == 200 and s1["current_step"] == 1 and s1["steps_completed"] == 1
    code, s4 = _http_json(base_url, "POST", f"/api/simulations/{sid}/advance", {"steps": 3})
    assert code == 200 and s4["current_step"] == 4 and s4["steps_completed"] == 4

    # Validate invariants at step 4
    cs4 = _decode_rle(s4["current_frame"]["cell_state_rle"])
    assert int(np.isin(cs4[bm == 0], [2, 3, 4]).sum()) == 0
    assert int(np.isin(cs4[lc == 80], [2, 3, 4]).sum()) == 0

    # 3. State retrieval endpoint
    code, st = _http_json(base_url, "GET", f"/api/simulations/{sid}/state?step=1")
    assert code == 200 and st["frame"]["step"] == 1

    # 4. Pause & Resume
    code, paused = _http_json(base_url, "POST", f"/api/simulations/{sid}/pause", {})
    assert code == 200 and paused["status"] == "PAUSED"
    code, resumed = _http_json(base_url, "POST", f"/api/simulations/{sid}/resume", {})
    assert code == 200 and resumed["status"] == "READY"

    # 5. Reset returns exact step-0 initial conditions
    code, reset = _http_json(base_url, "POST", f"/api/simulations/{sid}/reset", {})
    assert code == 200
    assert reset["current_step"] == 0 and reset["steps_completed"] == 0
    assert reset["current_frame"]["cell_state_rle"] == frame0["cell_state_rle"]
    assert reset["current_frame"]["fuel_remaining_kg"] == frame0["fuel_remaining_kg"]

    # 6. Deterministic repeatability
    code, s4_repeat = _http_json(base_url, "POST", f"/api/simulations/{sid}/advance", {"steps": 4})
    assert code == 200
    assert s4_repeat["current_frame"]["cell_state_rle"] == s4["current_frame"]["cell_state_rle"]
    assert s4_repeat["current_frame"]["burned_area_ha"] == s4["current_frame"]["burned_area_ha"]

    # 7. Execute remaining horizon + baseline comparison
    code, done = _http_json(base_url, "POST", f"/api/simulations/{sid}/execute", {})
    assert code == 200
    assert done["status"] == "COMPLETED"
    assert done["completed"] is True
    assert done["scenario_bundle"]["source"] == "LIVE_PYTHON_BACKEND"
    run_ids = [r["run_id"] for r in done["scenario_bundle"]["runs"]]
    assert "no_new_dispatch" in run_ids
    assert "nearest_feasible" in run_ids
    opt = done["scenario_bundle"]["optimization"]
    assert opt is not None, f"Expected non-null Phase 7.2 optimization payload for {scenario_id}"
    assert opt["official_ranking_eligible"] is True
    assert len(opt["ranked_candidates"]) >= 2


def test_api_validation_and_error_handling(live_api_server) -> None:
    base_url, _ = live_api_server
    assert _http_json(base_url, "GET", "/api/nonexistent")[0] == 404
    assert _http_json(base_url, "GET", "/api/scenarios/S03_DRY_FUEL")[0] == 404
    assert _http_json(base_url, "POST", "/api/simulations", {"scenario_id": "S03_DRY_FUEL"})[0] == 404
    assert _http_json(base_url, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "seed": "bad"})[0] == 400
    assert _http_json(base_url, "POST", "/api/simulations", {"scenario_id": "WOODLAND_BASELINE", "horizon_steps": 999})[0] == 400
    assert _http_json(base_url, "POST", "/api/blackout/replay", {"scenario_id": "CAL01", "checkpoint_step": 19})[0] == 400

    # Oversized payload rejected with 413
    req = urllib.request.Request(
        f"{base_url}/api/simulations",
        data=b"x" * 20_000,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 413

    # OPS Analyst fails closed with 503 when disabled (0 credits spent)
    code, resp = _http_json(
        base_url,
        "POST",
        "/api/blackout/analyst",
        {"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Explain state"},
    )
    assert code == 503
    assert resp["status"] == "UNAVAILABLE"


def test_blackout_unavailable_dataset_fails_closed_503(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist_blackout"
    state = FirelineAppState(blackout_data_dir=missing)
    server = create_api_server("127.0.0.1", 0, app_state=state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        code, body = _http_json(f"http://127.0.0.1:{port}", "GET", "/api/blackout/catalogue")
        assert code == 503
        assert body["error_code"] == "BLACKOUT_DATASET_UNAVAILABLE"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


@pytest.mark.skipif(BLACKOUT_DIR is None, reason="External BLACKOUT dataset not present on host")
def test_live_blackout_all_scenarios_all_checkpoints_truth_isolated(live_api_server) -> None:
    base_url, _ = live_api_server
    code, cat = _http_json(base_url, "GET", "/api/blackout/catalogue")
    assert code == 200
    assert cat["source"] == "LIVE_PYTHON_BACKEND"
    assert cat["evaluation_truth_exposed"] is False
    assert cat["scenarios"] == ["CAL01", "BLIND01", "BLIND02"]
    assert cat["checkpoints"] == [18, 30, 42, 54, 66]

    for sid in ("CAL01", "BLIND01", "BLIND02"):
        for step in (18, 30, 42, 54, 66):
            code, snap = _http_json(
                base_url,
                "POST",
                "/api/blackout/replay",
                {"scenario_id": sid, "checkpoint_step": step},
            )
            assert code == 200, f"Failed {sid} T{step}: {snap}"
            assert snap["source"] == "LIVE_PYTHON_BACKEND"
            assert snap["scenario_id"] == sid
            assert snap["checkpoint_step"] == step
            assert snap["max_packet_available_step"] == step
            assert snap["evaluation_truth_exposed"] is False
            assert snap["has_evaluation_labels"] is False
            assert snap["is_blind_scenario"] is sid.startswith("BLIND")
            assert FORBIDDEN_FIXTURE_KEYS.isdisjoint(snap.keys())
            assert len(snap["burnable"]) == 4096
            assert len(snap["terrain_elevation_m"]) == 4096
            assert snap["current_state_readiness"] == "LOW_CONFIDENCE"
            assert snap["readiness_status"] == "PRIOR_ONLY"
            assert "NOT_DIRECTLY_LABELLED" in snap["future_active_burning_status"]
            adv = snap["advisory"]
            assert adv["advisory_only"] is True
            assert adv["mutates_simulation_state"] is False
            assert adv["mutates_phase7_3_dispatch"] is False

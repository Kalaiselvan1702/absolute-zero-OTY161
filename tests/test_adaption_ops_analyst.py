"""Offline mocked unit & HTTP-service tests for FIRELINE-OPS-ANALYST (Adaption).

Zero live inference calls. Zero Adaption credits spent. Zero secrets used.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fireline.analyst import (
    AI_EXPLANATION_DISCLAIMER,
    DEFAULT_ADAPTION_MODEL_ID,
    AdaptionResponsesClient,
    AdaptionSettings,
    AnalystContextError,
    OpsAnalystService,
    build_analyst_context,
    parse_analyst_response,
    redact_secrets,
)
from fireline.analyst.server import create_server

FIXTURES_DIR = Path("frontend/public/fixtures/blackout")
DELIVERY_MANIFEST = Path(r"E:\Ooty Hacks 2026\FIRELINE_BLACKOUT_DELIVERY_ARTIFACTS\delivery_manifest.json")
FAKE_KEY = "adp_test_fake_secret_key_DO_NOT_LEAK_12345"


class _FakeResponses:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeSdkClient:
    def __init__(self, handler):
        self.responses = _FakeResponses(handler)


def _valid_structured_json(ref: str = "fixture:CAL01_T18") -> str:
    return json.dumps({
        "situation_summary": "CAL01 T18 is a synthetic checkpoint with PRIOR_ONLY forecast readiness.",
        "verified_findings": ["Eligible thermal packets recorded."],
        "estimates_and_readiness": ["Current state is LOW_CONFIDENCE; forecast is PRIOR_ONLY."],
        "uncertainties": ["Unobserved cells are not zero risk."],
        "operational_implications": ["Non-command advisory only; does not alter Phase 7.3 dispatch."],
        "unknowns": ["No cause of missingness is given."],
        "limitations": ["Future active-burning is NOT_DIRECTLY_LABELLED / NOT_VALIDATED."],
        "evidence_refs": [ref, "invented:fake_ref_should_be_dropped"],
        "disclaimer": AI_EXPLANATION_DISCLAIMER,
    })


def _make_fake_response(text: str, status: str = "completed") -> Any:
    return SimpleNamespace(
        id="resp_test_001",
        status=status,
        output_text=text,
        usage=SimpleNamespace(input_tokens=210, output_tokens=95, total_tokens=305),
    )


def _write_minimal_fixture(tmp_path: Path, scenario: str = "CAL01", step: int = 18, extra: dict[str, Any] | None = None) -> Path:
    d = tmp_path / "fx"
    d.mkdir(parents=True, exist_ok=True)
    n = 64 * 64
    payload: dict[str, Any] = {
        "schema_version": "blackout_forecast_v1",
        "scenario_id": scenario,
        "checkpoint_step": step,
        "checkpoint_minute": step * 10,
        "grid_rows": 64,
        "grid_cols": 64,
        "cell_size_m": 100,
        "burnable_mask_sha256": "a" * 64,
        "evaluation_truth_exposed": False,
        "has_evaluation_labels": False,
        "is_blind_scenario": scenario.startswith("BLIND"),
        "readiness_status": "PRIOR_ONLY",
        "current_state_readiness": "LOW_CONFIDENCE",
        "model_version": "blackout_forecast_prior_v1",
        "pipeline_sha256": "b" * 64,
        "replay_provenance_id": "c" * 64,
        "max_packet_available_step": step,
        "eligible_thermal_packets": 100,
        "eligible_weather_packets": 20,
        "late_thermal_excluded": 10,
        "late_weather_excluded": 2,
        "future_active_burning_status": "NOT_DIRECTLY_LABELLED / NOT_VALIDATED",
        "burnable": [0 if i < 206 else 1 for i in range(n)],
        "p_unaffected_now": [1.0 if i < 206 else 0.9 for i in range(n)],
        "p_affected_not_burning_now": [0.0 if i < 206 else 0.06 for i in range(n)],
        "p_burning_now": [0.0 if i < 206 else 0.04 for i in range(n)],
        "p_affected_now": [0.0 if i < 206 else 0.10 for i in range(n)],
        "p_new_affected_30m": [0.0 if i < 206 else 0.03 for i in range(n)],
        "p_new_affected_60m": [0.0 if i < 206 else 0.07 for i in range(n)],
        "predictive_entropy_now": [0.0 if i < 206 else 0.35 for i in range(n)],
        "thermal_source_count": [0 if i % 3 == 0 else 2 for i in range(n)],
        "thermal_conflict_score": [None if i % 3 == 0 else 0.3 for i in range(n)],
        "thermal_observation_age_steps": [None if i % 3 == 0 else 1.0 for i in range(n)],
        "advisory": {
            "comparison": {
                "baseline": {"total_expected_risk_covered": 0.5},
                "belief_aware": {"total_expected_risk_covered": 0.7},
                "delta_expected_risk_covered": 0.2,
                "delta_p_burning_covered": 0.05,
                "delta_p_new_30m_covered": 0.08,
                "delta_travel_distance_m": 100.0,
            },
            "experimental_particle_summary": {
                "label": "EXPERIMENTAL_SYNTHETIC_FUEL_ASSUMPTION",
                "n_particles": 64,
                "delta_mean_hits": 0.12,
                "delta_p10_p90": [-1.0, 1.0],
            },
        },
    }
    if extra:
        payload.update(extra)
    (d / f"{scenario}_T{step:02d}.json").write_text(json.dumps(payload), encoding="utf-8")
    return d


def test_disabled_missing_key_and_missing_sdk_return_safe_unavailable(tmp_path: Path):
    fx = _write_minimal_fixture(tmp_path)
    # Disabled by default
    svc_off = OpsAnalystService(AdaptionSettings(fixtures_dir=fx, delivery_manifest_path=None), sdk_installed_override=True)
    assert svc_off.get_status()["status"] == "DISABLED"
    code, body = svc_off.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Status?"})
    assert code == 503 and body["error_code"] == "DISABLED"
    assert body["explanatory_only"] is True

    # Enabled, SDK missing
    svc_nosdk = OpsAnalystService(
        AdaptionSettings(enabled=True, api_key=FAKE_KEY, fixtures_dir=fx, delivery_manifest_path=None),
        sdk_installed_override=False,
    )
    assert svc_nosdk.get_status()["status"] == "SDK_NOT_INSTALLED"
    code2, body2 = svc_nosdk.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Status?"})
    assert code2 == 503 and body2["error_code"] == "SDK_NOT_INSTALLED"
    assert FAKE_KEY not in json.dumps(body2)

    # Enabled, SDK present, key missing
    svc_nokey = OpsAnalystService(
        AdaptionSettings(enabled=True, api_key="", fixtures_dir=fx, delivery_manifest_path=None),
        sdk_installed_override=True,
    )
    assert svc_nokey.get_status()["status"] == "NOT_CONFIGURED"
    code3, body3 = svc_nokey.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Status?"})
    assert code3 == 503 and body3["error_code"] == "NOT_CONFIGURED"


def test_settings_repr_and_secret_redaction():
    s = AdaptionSettings(enabled=True, api_key=FAKE_KEY)
    assert FAKE_KEY not in repr(s)
    assert FAKE_KEY not in json.dumps(s.to_safe_status_dict(sdk_installed=True))
    scrubbed = redact_secrets(f"Bearer {FAKE_KEY} failed with {FAKE_KEY}", FAKE_KEY)
    assert FAKE_KEY not in scrubbed


def test_client_enforces_exact_model_id_disabled_tools_memory_and_store(tmp_path: Path, caplog):
    fx = _write_minimal_fixture(tmp_path)
    fake_sdk = _FakeSdkClient(lambda **kw: _make_fake_response(_valid_structured_json()))
    settings = AdaptionSettings(
        enabled=True, api_key=FAKE_KEY, model_id=DEFAULT_ADAPTION_MODEL_ID,
        fixtures_dir=fx, delivery_manifest_path=None,
    )
    client = AdaptionResponsesClient(settings, sdk_client=fake_sdk)
    svc = OpsAnalystService(settings, client=client, sdk_installed_override=True)

    with caplog.at_level(logging.INFO, logger="fireline.analyst.client"):
        code, body = svc.analyze({
            "scenario_id": "CAL01",
            "checkpoint_step": 18,
            "question": "Why is this forecast PRIOR_ONLY?",
            "selected_cell": [10, 12],
        })

    assert code == 200
    assert body["model_id"] == "stack/fireline-ops-analyst"
    assert body["response_format"] == "STRUCTURED_JSON"
    assert body["explanatory_only"] is True
    assert "invented:fake_ref_should_be_dropped" not in body["content"]["evidence_refs"]
    assert "fixture:CAL01_T18" in body["content"]["evidence_refs"]
    assert body["content"]["dropped_unverified_refs_count"] == 1
    assert FAKE_KEY not in json.dumps(body)
    assert FAKE_KEY not in caplog.text

    assert len(fake_sdk.responses.calls) == 1
    kw = fake_sdk.responses.calls[0]
    assert kw["model"] == "stack/fireline-ops-analyst"
    assert kw["tools"] == []
    assert kw["agentic_memory"] is False
    assert kw["store"] is False
    assert kw["max_output_tokens"] == 800

    # Cached repeat makes ZERO extra provider calls.
    code2, body2 = svc.analyze({
        "scenario_id": "CAL01",
        "checkpoint_step": 18,
        "question": "Why is this forecast PRIOR_ONLY?",
        "selected_cell": [10, 12],
    })
    assert code2 == 200 and body2["cached"] is True
    assert len(fake_sdk.responses.calls) == 1


def test_client_retries_without_store_only_when_sdk_rejects_store_kwarg():
    seen = []

    def _handler(**kw: Any) -> Any:
        seen.append(dict(kw))
        if "store" in kw:
            raise TypeError("create() got an unexpected keyword argument 'store'")
        return _make_fake_response("plain analyst response")

    settings = AdaptionSettings(enabled=True, api_key=FAKE_KEY)
    client = AdaptionResponsesClient(settings, sdk_client=_FakeSdkClient(_handler))
    res = client.create_response(instructions="sys", user_input="q")
    assert res.status == "completed"
    assert len(seen) == 2
    assert seen[1]["tools"] == []
    assert seen[1]["agentic_memory"] is False
    assert "store" not in seen[1]

    # Unstructured text falls back safely without fabricating fields.
    content, fmt = parse_analyst_response(res.text, ("fixture:CAL01_T18",))
    assert fmt == "UNSTRUCTURED_ANALYST_RESPONSE"
    assert content["raw_text"] == "plain analyst response"
    assert "situation_summary" not in content


@pytest.mark.parametrize(
    ("exc", "expected_code", "expected_http"),
    [
        (type("AuthErr", (Exception,), {"status_code": 401})(f"bad {FAKE_KEY}"), "AUTHENTICATION_ERROR", 503),
        (type("PermErr", (Exception,), {"status_code": 403})("forbidden"), "AUTHENTICATION_ERROR", 503),
        (type("RateErr", (Exception,), {"status_code": 429})("too many"), "RATE_LIMITED", 429),
        (TimeoutError("timed out"), "TIMEOUT", 504),
        (type("NotFoundErr", (Exception,), {"status_code": 404})("inactive"), "STACK_UNAVAILABLE", 503),
        (type("SrvErr", (Exception,), {"status_code": 500})("boom"), "PROVIDER_ERROR", 502),
    ],
)
def test_provider_errors_mapped_safely_without_leaking_key(tmp_path: Path, exc: Exception, expected_code: str, expected_http: int):
    fx = _write_minimal_fixture(tmp_path)

    def _boom(**_kw: Any) -> Any:
        raise exc

    settings = AdaptionSettings(enabled=True, api_key=FAKE_KEY, fixtures_dir=fx, delivery_manifest_path=None)
    svc = OpsAnalystService(settings, client=AdaptionResponsesClient(settings, sdk_client=_FakeSdkClient(_boom)), sdk_installed_override=True)
    code, body = svc.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Explain"})
    assert code == expected_http
    assert body["error_code"] == expected_code
    assert FAKE_KEY not in json.dumps(body)


def test_context_builder_excludes_truth_raw_arrays_and_rejects_bad_inputs(tmp_path: Path):
    fx = _write_minimal_fixture(tmp_path)
    bundle, q = build_analyst_context(
        scenario_id="CAL01",
        checkpoint_step=18,
        question="  Explain state  ",
        fixtures_dir=fx,
        selected_cell=[5, 6],
        delivery_manifest_path=None,
    )
    assert q == "Explain state"
    assert len(bundle.context_json.encode("utf-8")) < 4096
    assert bundle.context["model_readiness_and_estimates"]["current_state_readiness"] == "LOW_CONFIDENCE"
    assert bundle.context["model_readiness_and_estimates"]["forecast_readiness"] == "PRIOR_ONLY"
    assert "NOT_VALIDATED" in bundle.context["model_readiness_and_estimates"]["future_active_burning_plus_30m_60m"]
    assert "p_burning_now" not in bundle.context["incident"]
    assert bundle.context["selected_cell"]["row"] == 5

    # Invalid scenario / checkpoint / cell / oversized question
    with pytest.raises(AnalystContextError, match="Unsupported scenario_id"):
        build_analyst_context(scenario_id="INVALID", checkpoint_step=18, question="hi", fixtures_dir=fx)
    with pytest.raises(AnalystContextError, match="Unsupported checkpoint_step"):
        build_analyst_context(scenario_id="CAL01", checkpoint_step=99, question="hi", fixtures_dir=fx)
    with pytest.raises(AnalystContextError, match="out of bounds"):
        build_analyst_context(scenario_id="CAL01", checkpoint_step=18, question="hi", fixtures_dir=fx, selected_cell=[64, 0])
    with pytest.raises(AnalystContextError, match="exceeds max length"):
        build_analyst_context(scenario_id="CAL01", checkpoint_step=18, question="x" * 600, fixtures_dir=fx)

    # Truth-contaminated fixture fails closed
    bad_fx = _write_minimal_fixture(tmp_path / "bad", extra={"burning_now": [0]})
    with pytest.raises(AnalystContextError, match="forbidden truth keys"):
        build_analyst_context(scenario_id="CAL01", checkpoint_step=18, question="hi", fixtures_dir=bad_fx)


def test_real_exported_fixture_context_smoke():
    if not FIXTURES_DIR.is_dir():
        pytest.skip("exported blackout fixtures missing")
    bundle, _ = build_analyst_context(
        scenario_id="BLIND01",
        checkpoint_step=42,
        question="Summarize coverage and forecast readiness.",
        fixtures_dir=FIXTURES_DIR,
        delivery_manifest_path=DELIVERY_MANIFEST if DELIVERY_MANIFEST.is_file() else None,
    )
    assert bundle.context["incident"]["is_blind_scenario"] is True
    assert bundle.context["incident"]["has_evaluation_labels"] is False
    assert bundle.context["model_readiness_and_estimates"]["forecast_readiness"] == "PRIOR_ONLY"
    if DELIVERY_MANIFEST.is_file():
        assert bundle.context["aggregate_evaluation_metadata"]["epistemic_label"] == "EVALUATION_METADATA_NOT_INCIDENT_EVIDENCE"


def test_concurrent_duplicate_and_rate_limit(tmp_path: Path):
    fx = _write_minimal_fixture(tmp_path)
    gate = threading.Event()

    def _slow(**_kw: Any) -> Any:
        gate.wait(timeout=2.0)
        return _make_fake_response(_valid_structured_json())

    settings = AdaptionSettings(
        enabled=True, api_key=FAKE_KEY, fixtures_dir=fx, delivery_manifest_path=None,
        rate_limit_per_min=1, cache_ttl_seconds=0.0,
    )
    svc = OpsAnalystService(settings, client=AdaptionResponsesClient(settings, sdk_client=_FakeSdkClient(_slow)), sdk_installed_override=True)
    res_holder: list[tuple[int, dict[str, Any]]] = []
    t = threading.Thread(target=lambda: res_holder.append(svc.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Same?"})))
    t.start()
    time.sleep(0.08)
    c_dup, b_dup = svc.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Same?"})
    assert c_dup == 409 and b_dup["error_code"] == "CONCURRENT_REQUEST"
    gate.set()
    t.join(timeout=3.0)
    assert res_holder[0][0] == 200
    # Rate limit of 1/min hit on next distinct question
    c_rl, b_rl = svc.analyze({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Different?"})
    assert c_rl == 429 and b_rl["error_code"] == "RATE_LIMITED"


def test_http_server_status_and_mocked_post(tmp_path: Path):
    fx = _write_minimal_fixture(tmp_path)
    fake_sdk = _FakeSdkClient(lambda **_kw: _make_fake_response(_valid_structured_json()))
    settings = AdaptionSettings(enabled=True, api_key=FAKE_KEY, fixtures_dir=fx, delivery_manifest_path=None)
    svc = OpsAnalystService(settings, client=AdaptionResponsesClient(settings, sdk_client=fake_sdk), sdk_installed_override=True)
    server = create_server(host="127.0.0.1", port=0, service=svc)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/blackout/analyst/status") as resp:
            status_body = json.loads(resp.read().decode("utf-8"))
        assert status_body["available"] is True
        assert status_body["tools_enabled"] is False
        assert FAKE_KEY not in json.dumps(status_body)
        # Status call must trigger ZERO inference calls.
        assert len(fake_sdk.responses.calls) == 0

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/blackout/analyst",
            data=json.dumps({"scenario_id": "CAL01", "checkpoint_step": 18, "question": "Explain"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            post_body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert post_body["explanatory_only"] is True
        assert len(fake_sdk.responses.calls) == 1

        # Oversized body rejected (413)
        big_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/blackout/analyst",
            data=(b" " * 5000),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(big_req)
        assert exc_info.value.code == 413
    finally:
        server.shutdown()
        server.server_close()

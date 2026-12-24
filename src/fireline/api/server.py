"""Unified authoritative stdlib HTTP server for FIRELINE.

Binds strictly to localhost (`127.0.0.1:8787`) by default. Zero external web
framework dependencies. Run with:
    .\\.venv\\Scripts\\python.exe -m fireline.api.server --host 127.0.0.1 --port 8787

Endpoints:
    GET  /api/health
    GET  /api/catalogue | /api/scenarios
    GET  /api/scenarios/{scenario_id}
    GET  /api/terrain/{dataset_id}
    GET  /api/evidence
    POST /api/simulations
    GET  /api/simulations/{session_id}
    GET  /api/simulations/{session_id}/state[?step=k]
    GET  /api/simulations/{session_id}/comparison
    GET  /api/simulations/{session_id}/demand
    GET  /api/simulations/{session_id}/logistics
    GET  /api/simulations/{session_id}/extinction
    GET  /api/simulations/{session_id}/hcmapc
    POST /api/simulations/{session_id}/advance
    POST /api/simulations/{session_id}/execute
    POST /api/simulations/{session_id}/pause
    POST /api/simulations/{session_id}/resume
    POST /api/simulations/{session_id}/reset
    GET  /api/blackout/catalogue
    GET  /api/blackout/replay/{scenario_id}/{checkpoint_step}
    POST /api/blackout/replay
    GET  /api/blackout/forecasts/{scenario_id}/{checkpoint_step}
    GET  /api/blackout/advisory/{scenario_id}/{checkpoint_step}
    GET  /api/blackout/analyst/status
    POST /api/blackout/analyst
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import fireline
from fireline.analyst.config import AdaptionSettings
from fireline.analyst.service import OpsAnalystService
from fireline.api.blackout_service import (
    BlackoutDatasetUnavailableError,
    BlackoutLiveService,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.sessions import SessionStateError, SimulationSessionManager

MAX_REQUEST_BODY_BYTES = 16_384
WEATHER_UPLOAD_MAX_BODY_BYTES = 262_144
ALLOWED_ORIGINS = frozenset({
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
})

_SCENARIO_RE = re.compile(r"^/api/scenarios/([A-Za-z0-9_]+)$")
_TERRAIN_RE = re.compile(r"^/api/terrain/([A-Za-z0-9_.\-]+)$")
_SIM_RE = re.compile(r"^/api/simulations/([A-Za-z0-9_]+)$")
_SIM_ACTION_RE = re.compile(
    r"^/api/simulations/([A-Za-z0-9_]+)/(state|comparison|demand|logistics|extinction|hcmapc|advance|execute|pause|resume|reset|extend|weather)$"
)
_BLACKOUT_RE = re.compile(r"^/api/blackout/(replay|forecasts|advisory)/([A-Za-z0-9_]+)/(\d+)$")

_ALLOWED_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/](?:[^\\/:*?\"<>|\r\n]+[\\/])*[^\\/:*?\"<>|\r\n\s,;)]+")
_POSIX_PATH_RE = re.compile(
    r"/(?:home|Users|etc|tmp|var|opt|root)/(?:[^/:*?\"<>|\r\n,;)]+/)*[^/:*?\"<>|\r\n\s,;)]+"
)


def _is_allowed_host_header(host_header: str | None) -> bool:
    """Validate HTTP Host header to block DNS-rebinding attacks."""
    if not host_header:
        return False
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw or "/" in raw or "\\" in raw:
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return False
        hostname = raw[: end + 1].lower()
        rest = raw[end + 1 :]
        if rest:
            if not rest.startswith(":") or not _ASCII_DIGITS_RE.fullmatch(rest[1:]):
                return False
            port = int(rest[1:])
            if not (1 <= port <= 65535):
                return False
        return hostname in _ALLOWED_HOSTNAMES
    if raw.count(":") > 1:
        return False
    if ":" in raw:
        hostname, port_s = raw.split(":", 1)
        if not _ASCII_DIGITS_RE.fullmatch(port_s):
            return False
        port = int(port_s)
        if not (1 <= port <= 65535):
            return False
    else:
        hostname = raw
    return hostname.lower() in _ALLOWED_HOSTNAMES


def _sanitize_public_message(msg: str) -> str:
    """Strip Windows/POSIX absolute filesystem paths from public API error messages."""
    cleaned = _WIN_PATH_RE.sub("[redacted-path]", str(msg))
    cleaned = _POSIX_PATH_RE.sub("[redacted-path]", cleaned)
    return cleaned


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _parse_bool_query(raw: str, param_name: str) -> bool:
    val = raw.strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    raise ValueError(
        f"Invalid boolean query value for {param_name!r}: {raw!r}; "
        "expected true/false/1/0/yes/no."
    )


class FirelineAppState:
    """Shared thread-safe backend state for all HTTP request handlers."""

    def __init__(
        self,
        *,
        catalogue: AuthoritativeCatalogue | None = None,
        sessions: SimulationSessionManager | None = None,
        blackout: BlackoutLiveService | None = None,
        analyst: OpsAnalystService | None = None,
        blackout_data_dir: Path | str | None = None,
    ) -> None:
        self.started_monotonic = time.monotonic()
        self.catalogue = catalogue or AuthoritativeCatalogue()
        self.sessions = sessions or SimulationSessionManager(self.catalogue)
        self.blackout = blackout or BlackoutLiveService(data_dir=blackout_data_dir)
        self.analyst = analyst or OpsAnalystService(
            AdaptionSettings.from_env(),
            snapshot_provider=lambda sid, step: self.blackout.replay_checkpoint(sid, step),
        )


def make_api_handler(app: FirelineAppState) -> type[BaseHTTPRequestHandler]:
    logger = logging.getLogger("fireline.api.server")

    class FirelineApiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s", format % args)

        def _cors_headers(self) -> None:
            origin = self.headers.get("Origin", "")
            if origin in ALLOWED_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _check_host(self) -> bool:
            if not _is_allowed_host_header(self.headers.get("Host")):
                self._send_error(403, "FORBIDDEN_HOST", "Host header is not allowed.")
                return False
            return True

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            try:
                raw = json.dumps(
                    body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
            except (TypeError, ValueError):
                logger.exception("Failed to serialize JSON response for status %s", code)
                raw = b'{"status":"ERROR","error_code":"INTERNAL_ERROR","message":"Internal server error."}'
                code = 500
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_error(self, code: int, error_code: str, message: str) -> None:
            self._send_json(
                code,
                {
                    "status": "ERROR",
                    "error_code": error_code,
                    "message": _sanitize_public_message(message),
                },
            )

        def _read_json_body(
            self, *, allow_empty: bool = False, max_bytes: int = MAX_REQUEST_BODY_BYTES
        ) -> tuple[bool, dict[str, Any]]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or raw_len == "" or raw_len == "0":
                if allow_empty:
                    return True, {}
                self._send_error(400, "EMPTY_BODY", "Request body is required.")
                return False, {}
            try:
                length = int(raw_len)
            except ValueError:
                self._send_error(400, "INVALID_LENGTH", "Invalid Content-Length header.")
                return False, {}
            if length < 0:
                self._send_error(400, "INVALID_LENGTH", "Content-Length must be non-negative.")
                return False, {}
            if length > max_bytes:
                self.close_connection = True
                # Drain bounded unread payload bytes so Windows localhost sockets do not emit TCP RST before the client reads 413.
                if length <= 1_048_576:
                    try:
                        self.rfile.read(length)
                    except OSError:
                        pass
                self._send_error(
                    413,
                    "PAYLOAD_TOO_LARGE",
                    f"Request body must be 0..{max_bytes} bytes.",
                )
                return False, {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
            except Exception:
                self._send_error(400, "INVALID_JSON", "Request body must be valid RFC-8259 UTF-8 JSON.")
                return False, {}
            if not isinstance(parsed, dict):
                self._send_error(400, "INVALID_REQUEST", "Request body must be a JSON object.")
                return False, {}
            return True, parsed

        def do_OPTIONS(self) -> None:
            if not self._check_host():
                return
            self.send_response(204)
            self._cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/api/health":
                    self._send_json(200, {
                        "status": "OK",
                        "source": "LIVE_PYTHON_BACKEND",
                        "fireline_version": fireline.__version__,
                        "python_version": platform.python_version(),
                        "uptime_seconds": round(time.monotonic() - app.started_monotonic, 2),
                        "engine_ready": True,
                        "curated_scenario_count": len(app.catalogue.list_scenarios()),
                        "datasets": app.catalogue.get_dataset_status(),
                        "blackout": app.blackout.get_dataset_status(),
                        "analyst": app.analyst.get_status(),
                    })
                    return

                if path in ("/api/catalogue", "/api/scenarios"):
                    self._send_json(200, app.catalogue.get_manifest_payload())
                    return

                m_scen = _SCENARIO_RE.match(path)
                if m_scen:
                    sid = m_scen.group(1)
                    seed_arg = int(qs["seed"][0]) if "seed" in qs else None
                    horizon_arg = int(qs["horizon_steps"][0]) if "horizon_steps" in qs else None
                    self._send_json(
                        200,
                        app.sessions.get_scenario_bundle(sid, seed=seed_arg, horizon_steps=horizon_arg),
                    )
                    return

                m_ter = _TERRAIN_RE.match(path)
                if m_ter:
                    self._send_json(200, app.catalogue.get_terrain_payload(m_ter.group(1)))
                    return

                if path == "/api/evidence":
                    self._send_json(200, app.catalogue.get_evidence_payload())
                    return

                m_sim = _SIM_RE.match(path)
                if m_sim:
                    inc = (
                        _parse_bool_query(qs["include_comparison"][0], "include_comparison")
                        if "include_comparison" in qs
                        else False
                    )
                    self._send_json(200, app.sessions.get_session(m_sim.group(1), include_comparison=inc))
                    return

                m_sact = _SIM_ACTION_RE.match(path)
                if m_sact:
                    sess_id, action = m_sact.group(1), m_sact.group(2)
                    if action == "state":
                        step_arg = int(qs["step"][0]) if "step" in qs else None
                        self._send_json(200, app.sessions.get_session_state(sess_id, step=step_arg))
                        return
                    if action == "comparison":
                        self._send_json(200, app.sessions.get_comparison(sess_id))
                        return
                    if action == "demand":
                        self._send_json(200, app.sessions.get_session_demand(sess_id))
                        return
                    if action == "logistics":
                        self._send_json(200, app.sessions.get_session_logistics(sess_id))
                        return
                    if action == "extinction":
                        self._send_json(200, app.sessions.get_session_extinction(sess_id))
                        return
                    if action == "hcmapc":
                        self._send_json(200, app.sessions.get_session_hcmapc(sess_id))
                        return

                if path == "/api/blackout/catalogue":
                    self._send_json(200, app.blackout.get_catalogue())
                    return

                if path == "/api/blackout/analyst/status":
                    self._send_json(200, app.analyst.get_status())
                    return

                m_bo = _BLACKOUT_RE.match(path)
                if m_bo:
                    kind, sid, step_s = m_bo.group(1), m_bo.group(2), m_bo.group(3)
                    force = (
                        _parse_bool_query(qs["force_recompute"][0], "force_recompute")
                        if "force_recompute" in qs
                        else False
                    )
                    payload = app.blackout.replay_checkpoint(sid, int(step_s), force_recompute=force)
                    if kind == "replay":
                        self._send_json(200, payload)
                    elif kind == "forecasts":
                        self._send_json(200, {
                            "source": "LIVE_PYTHON_BACKEND",
                            "scenario_id": payload["scenario_id"],
                            "checkpoint_step": payload["checkpoint_step"],
                            "evaluation_truth_exposed": False,
                            "current_state_readiness": payload["current_state_readiness"],
                            "readiness_status": payload["readiness_status"],
                            "future_active_burning_status": payload["future_active_burning_status"],
                            "p_burning_now": payload["p_burning_now"],
                            "p_affected_now": payload["p_affected_now"],
                            "p_new_affected_30m": payload["p_new_affected_30m"],
                            "p_new_affected_60m": payload["p_new_affected_60m"],
                            "predictive_entropy_now": payload["predictive_entropy_now"],
                        })
                    else:
                        self._send_json(200, payload["advisory"])
                    return

                self._send_error(404, "NOT_FOUND", f"Endpoint not found: {path}")
            except SessionStateError as exc:
                self._send_error(409, "INVALID_STATE_TRANSITION", str(exc))
            except BlackoutDatasetUnavailableError as exc:
                self._send_error(503, "BLACKOUT_DATASET_UNAVAILABLE", str(exc))
            except KeyError as exc:
                self._send_error(404, "NOT_FOUND", str(exc))
            except LookupError:
                logger.warning("Dataset unavailable for %s", path, exc_info=True)
                self._send_error(503, "DATASET_UNAVAILABLE", "Requested dataset is unavailable.")
            except ValueError as exc:
                self._send_error(400, "INVALID_REQUEST", str(exc))
            except Exception:
                logger.exception("GET %s failed", path)
                self._send_error(500, "INTERNAL_ERROR", "Internal server error.")

        def do_POST(self) -> None:
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/simulations":
                    ok, body = self._read_json_body(allow_empty=False)
                    if not ok:
                        return
                    scenario_id = str(body.get("scenario_id", "")).strip()
                    seed = body.get("seed")
                    horizon_steps = body.get("horizon_steps")
                    max_op_horizon = body.get("max_operational_horizon_steps")
                    weather_pol = body.get("weather_continuation_policy")
                    policy_mode = str(body.get("policy_mode", "dispatch_from_checkpoint")).strip()
                    use_synthetic_reserves = body.get("use_synthetic_reserves", True)
                    detection_delay_steps = body.get("detection_delay_steps", 0)
                    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
                        self._send_error(400, "INVALID_REQUEST", "seed must be an integer")
                        return
                    if horizon_steps is not None and (
                        isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int)
                    ):
                        self._send_error(400, "INVALID_REQUEST", "horizon_steps must be an integer")
                        return
                    if max_op_horizon is not None and (
                        isinstance(max_op_horizon, bool) or not isinstance(max_op_horizon, int)
                    ):
                        self._send_error(
                            400,
                            "INVALID_REQUEST",
                            "max_operational_horizon_steps must be an integer",
                        )
                        return
                    if weather_pol is not None and not isinstance(weather_pol, str):
                        self._send_error(
                            400,
                            "INVALID_REQUEST",
                            "weather_continuation_policy must be a string",
                        )
                        return
                    if not isinstance(use_synthetic_reserves, bool):
                        self._send_error(
                            400,
                            "INVALID_REQUEST",
                            "use_synthetic_reserves must be a boolean",
                        )
                        return
                    if (
                        isinstance(detection_delay_steps, bool)
                        or not isinstance(detection_delay_steps, int)
                        or detection_delay_steps < 0
                    ):
                        self._send_error(
                            400,
                            "INVALID_REQUEST",
                            "detection_delay_steps must be a non-negative integer",
                        )
                        return
                    sess = app.sessions.create_session(
                        scenario_id,
                        seed=seed,
                        horizon_steps=horizon_steps,
                        policy_mode=policy_mode,
                        max_operational_horizon_steps=max_op_horizon,
                        weather_continuation_policy=weather_pol,
                        use_synthetic_reserves=use_synthetic_reserves,
                        detection_delay_steps=detection_delay_steps,
                    )
                    self._send_json(201, sess)
                    return

                m_sact = _SIM_ACTION_RE.match(path)
                if m_sact:
                    sess_id, action = m_sact.group(1), m_sact.group(2)
                    if action == "advance":
                        ok, body = self._read_json_body(allow_empty=True)
                        if not ok:
                            return
                        steps = body.get("steps", 1)
                        self._send_json(200, app.sessions.advance_session(sess_id, steps=steps))
                        return
                    if action == "execute":
                        ok, body = self._read_json_body(allow_empty=True)
                        if not ok:
                            return
                        inc_comp = body.get("include_comparison", True)
                        if not isinstance(inc_comp, bool):
                            self._send_error(400, "INVALID_REQUEST", "include_comparison must be a boolean")
                            return
                        self._send_json(
                            200,
                            app.sessions.execute_session(sess_id, include_comparison=inc_comp),
                        )
                        return
                    if action == "pause":
                        ok, _ = self._read_json_body(allow_empty=True)
                        if not ok:
                            return
                        self._send_json(200, app.sessions.pause_session(sess_id))
                        return
                    if action == "resume":
                        ok, _ = self._read_json_body(allow_empty=True)
                        if not ok:
                            return
                        self._send_json(200, app.sessions.resume_session(sess_id))
                        return
                    if action == "reset":
                        ok, _ = self._read_json_body(allow_empty=True)
                        if not ok:
                            return
                        self._send_json(200, app.sessions.reset_session(sess_id))
                        return
                    if action == "extend":
                        ok, body = self._read_json_body(allow_empty=False)
                        if not ok:
                            return
                        tgt_h = body.get("target_horizon_steps")
                        add_h = body.get("additional_steps")
                        self._send_json(
                            200,
                            app.sessions.extend_session_horizon(
                                sess_id,
                                target_horizon_steps=tgt_h,
                                additional_steps=add_h,
                            ),
                        )
                        return
                    if action == "weather":
                        ok, body = self._read_json_body(
                            allow_empty=False,
                            max_bytes=WEATHER_UPLOAD_MAX_BODY_BYTES,
                        )
                        if not ok:
                            return
                        self._send_json(
                            200,
                            app.sessions.update_session_weather(
                                sess_id,
                                timeline_payload=body.get("timeline"),
                                records=body.get("records"),
                                continuation_policy=body.get("continuation_policy"),
                                require_humidity=body.get("require_humidity"),
                                require_temperature=body.get("require_temperature"),
                            ),
                        )
                        return

                if path == "/api/blackout/replay":
                    ok, body = self._read_json_body(allow_empty=False)
                    if not ok:
                        return
                    sid = str(body.get("scenario_id", "")).strip()
                    step = body.get("checkpoint_step")
                    force = body.get("force_recompute", False)
                    if isinstance(step, bool) or not isinstance(step, int):
                        self._send_error(400, "INVALID_REQUEST", "checkpoint_step must be an integer")
                        return
                    if not isinstance(force, bool):
                        self._send_error(400, "INVALID_REQUEST", "force_recompute must be a boolean")
                        return
                    self._send_json(
                        200,
                        app.blackout.replay_checkpoint(sid, step, force_recompute=force),
                    )
                    return

                if path == "/api/blackout/analyst":
                    ok, body = self._read_json_body(allow_empty=False)
                    if not ok:
                        return
                    code, resp = app.analyst.analyze(body)
                    self._send_json(code, resp)
                    return

                self._send_error(404, "NOT_FOUND", f"Endpoint not found: {path}")
            except SessionStateError as exc:
                self._send_error(409, "INVALID_STATE_TRANSITION", str(exc))
            except BlackoutDatasetUnavailableError as exc:
                self._send_error(503, "BLACKOUT_DATASET_UNAVAILABLE", str(exc))
            except KeyError as exc:
                self._send_error(404, "NOT_FOUND", str(exc))
            except LookupError:
                logger.warning("Dataset unavailable for %s", path, exc_info=True)
                self._send_error(503, "DATASET_UNAVAILABLE", "Requested dataset is unavailable.")
            except ValueError as exc:
                self._send_error(400, "INVALID_REQUEST", str(exc))
            except Exception:
                logger.exception("POST %s failed", path)
                self._send_error(500, "INTERNAL_ERROR", "Internal server error.")

    return FirelineApiHandler


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that fails fast on Windows if port is already occupied."""

    allow_reuse_address = sys.platform != "win32"


def create_api_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    *,
    app_state: FirelineAppState | None = None,
    blackout_data_dir: Path | str | None = None,
) -> ThreadingHTTPServer:
    state = app_state or FirelineAppState(blackout_data_dir=blackout_data_dir)
    return ExclusiveThreadingHTTPServer((host, port), make_api_handler(state))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost only)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    state = FirelineAppState()
    state.catalogue.ensure_loaded()
    server = create_api_server(host=args.host, port=args.port, app_state=state)
    print(f"FIRELINE Authoritative API server listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

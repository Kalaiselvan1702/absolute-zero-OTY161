"""Minimal optional stdlib HTTP server for FIRELINE-OPS-ANALYST.

Binds strictly to localhost (`127.0.0.1:8787`) by default. Zero external web
framework dependencies. Run manually with:
    python -m fireline.analyst.server

Endpoints:
    GET  /api/blackout/analyst/status   -> read-only non-secret status
    POST /api/blackout/analyst          -> single explicit operator query
"""
from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fireline.analyst.config import AdaptionSettings
from fireline.analyst.service import OpsAnalystService

MAX_REQUEST_BODY_BYTES = 4096
ALLOWED_ORIGINS = frozenset({
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
})


def make_handler(service: OpsAnalystService) -> type[BaseHTTPRequestHandler]:
    class AnalystRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress raw request payload logging; emit method/path/status only.
            logging.getLogger("fireline.analyst.server").info("%s", format % args)

        def _cors_headers(self) -> None:
            origin = self.headers.get("Origin", "")
            if origin in ALLOWED_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/api/blackout/analyst/status":
                self._send_json(200, service.get_status())
                return
            self._send_json(404, {"status": "ERROR", "error_code": "NOT_FOUND", "message": "Endpoint not found."})

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/blackout/analyst":
                self._send_json(404, {"status": "ERROR", "error_code": "NOT_FOUND", "message": "Endpoint not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"status": "ERROR", "error_code": "INVALID_LENGTH", "message": "Invalid Content-Length header."})
                return
            if length <= 0 or length > MAX_REQUEST_BODY_BYTES:
                self._send_json(413, {"status": "ERROR", "error_code": "PAYLOAD_TOO_LARGE", "message": f"Request body must be 1..{MAX_REQUEST_BODY_BYTES} bytes."})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"status": "ERROR", "error_code": "INVALID_JSON", "message": "Request body must be valid UTF-8 JSON."})
                return
            code, body = service.analyze(payload)
            self._send_json(code, body)

    return AnalystRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    service: OpsAnalystService | None = None,
) -> ThreadingHTTPServer:
    svc = service or OpsAnalystService(AdaptionSettings.from_env())
    return ThreadingHTTPServer((host, port), make_handler(svc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost only)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    server = create_server(host=args.host, port=args.port)
    print(f"FIRELINE-OPS-ANALYST server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

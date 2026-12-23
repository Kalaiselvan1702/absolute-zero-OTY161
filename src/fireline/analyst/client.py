"""Optional, lazy-imported Adaption Responses API client wrapper.

Security guarantees:
    - Lazy-imports `adaption` ONLY when enabled and an analyst request runs.
    - Never creates, renames, or reconfigures stacks.
    - Forces `tools=[]`, `agentic_memory=False`, and `store=False` (where supported).
    - Never logs or leaks `ADAPTION_API_KEY` or full sensitive prompt contents.
    - Maps provider/auth/rate-limit/timeout/incomplete/malformed errors safely.
"""
from __future__ import annotations

import importlib.util
import logging
import time
from dataclasses import dataclass
from typing import Any

from fireline.analyst.config import AdaptionSettings, redact_secrets

logger = logging.getLogger("fireline.analyst.client")


def is_adaption_sdk_installed() -> bool:
    """Return True if optional `adaption` package is importable without importing it."""
    return importlib.util.find_spec("adaption") is not None


@dataclass(frozen=True)
class AnalystProviderError(Exception):
    """Safe, secret-free error returned by the Adaption client wrapper."""

    code: str
    message: str
    http_status: int = 502

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass(frozen=True)
class RawAnalystCompletion:
    """Sanitized response metadata and text from one Adaption Responses call."""

    text: str
    status: str
    model_id: str
    response_id: str | None
    latency_ms: float
    usage: dict[str, int | None]


def _extract_output_text(response: Any) -> str:
    direct = getattr(response, "output_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    output = getattr(response, "output", None)
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if content is None and isinstance(item, dict):
                content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    txt = getattr(block, "text", None)
                    if txt is None and isinstance(block, dict):
                        txt = block.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
        joined = "\n".join(parts).strip()
        if joined:
            return joined
    return ""


def _extract_usage(response: Any) -> dict[str, int | None]:
    u = getattr(response, "usage", None)
    if u is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    def _get_int(name: str) -> int | None:
        val = getattr(u, name, None)
        if val is None and isinstance(u, dict):
            val = u.get(name)
        return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    return {
        "input_tokens": _get_int("input_tokens"),
        "output_tokens": _get_int("output_tokens"),
        "total_tokens": _get_int("total_tokens"),
    }


def _classify_provider_exception(exc: Exception, api_key: str) -> AnalystProviderError:
    name = type(exc).__name__.lower()
    raw_msg = redact_secrets(str(exc), api_key)
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)

    if status_code in (401, 403) or "auth" in name or "permission" in name:
        return AnalystProviderError(
            code="AUTHENTICATION_ERROR",
            message="Adaption authentication or permission check failed. Verify server-side ADAPTION_API_KEY and stack access.",
            http_status=503,
        )
    if status_code == 429 or "ratelimit" in name or "rate_limit" in name:
        return AnalystProviderError(
            code="RATE_LIMITED",
            message="Adaption provider rate limit reached. Please wait briefly before retrying.",
            http_status=429,
        )
    if "timeout" in name or status_code in (408, 504):
        return AnalystProviderError(
            code="TIMEOUT",
            message="Adaption request timed out before completing.",
            http_status=504,
        )
    if status_code == 404 or "notfound" in name or "inactive" in raw_msg.lower():
        return AnalystProviderError(
            code="STACK_UNAVAILABLE",
            message="Configured Adaption stack is unavailable or inactive.",
            http_status=503,
        )
    if isinstance(status_code, int) and 500 <= status_code < 600:
        return AnalystProviderError(
            code="PROVIDER_ERROR",
            message="Adaption provider encountered a temporary server error.",
            http_status=502,
        )
    return AnalystProviderError(
        code="PROVIDER_ERROR",
        message=f"Adaption request failed ({type(exc).__name__}).",
        http_status=502,
    )


class AdaptionResponsesClient:
    """Thin wrapper over the official `adaption` SDK Responses API."""

    def __init__(self, settings: AdaptionSettings, *, sdk_client: Any | None = None) -> None:
        self.settings = settings
        self._injected_client = sdk_client

    def _build_sdk_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        if not is_adaption_sdk_installed():
            raise AnalystProviderError(
                code="SDK_NOT_INSTALLED",
                message="Optional `adaption` SDK is not installed in the server environment.",
                http_status=503,
            )
        if not self.settings.has_api_key:
            raise AnalystProviderError(
                code="NOT_CONFIGURED",
                message="ADAPTION_API_KEY is not configured on the server.",
                http_status=503,
            )
        # Lazy import — never executed unless enabled & invoked explicitly.
        from adaption import Adaption  # type: ignore[import-not-found]

        return Adaption(api_key=self.settings.api_key, timeout=self.settings.timeout_seconds)

    def create_response(
        self,
        *,
        instructions: str,
        user_input: str,
    ) -> RawAnalystCompletion:
        client = self._build_sdk_client()
        t0 = time.monotonic()

        base_kwargs: dict[str, Any] = {
            "model": self.settings.model_id,
            "instructions": instructions,
            "input": user_input,
            "tools": [],
            "agentic_memory": False,
            "max_output_tokens": self.settings.max_output_tokens,
        }

        try:
            try:
                response = client.responses.create(**base_kwargs, store=False)
            except TypeError as te:
                # Only retry without `store` if the installed SDK signature rejects that kwarg.
                if "store" in str(te):
                    response = client.responses.create(**base_kwargs)
                else:
                    raise
        except AnalystProviderError:
            raise
        except Exception as exc:
            err = _classify_provider_exception(exc, self.settings.api_key)
            logger.warning(
                "adaption_call_failed status=%s code=%s model_id=%s latency_ms=%.1f",
                err.http_status,
                err.code,
                self.settings.model_id,
                (time.monotonic() - t0) * 1000.0,
            )
            raise err from None

        latency_ms = (time.monotonic() - t0) * 1000.0
        status = str(getattr(response, "status", "unknown") or "unknown").lower()
        response_id = getattr(response, "id", None)
        if response_id is not None:
            response_id = str(response_id)
        usage = _extract_usage(response)
        text = _extract_output_text(response)

        # Log safe operational metadata ONLY — never API key or full prompt.
        logger.info(
            "adaption_call_completed status=%s model_id=%s response_id=%s latency_ms=%.1f in_tok=%s out_tok=%s",
            status,
            self.settings.model_id,
            response_id or "none",
            latency_ms,
            usage["input_tokens"],
            usage["output_tokens"],
        )

        if status not in ("completed", "incomplete"):
            raise AnalystProviderError(
                code="MALFORMED_RESPONSE",
                message=f"Adaption returned unexpected response status: {status!r}.",
                http_status=502,
            )
        if not text:
            raise AnalystProviderError(
                code="MALFORMED_RESPONSE",
                message="Adaption returned an empty response body.",
                http_status=502,
            )
        return RawAnalystCompletion(
            text=text,
            status=status,
            model_id=self.settings.model_id,
            response_id=response_id,
            latency_ms=round(latency_ms, 1),
            usage=usage,
        )

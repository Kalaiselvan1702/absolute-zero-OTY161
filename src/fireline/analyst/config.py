"""Server-side configuration for the optional Adaption OPS Analyst integration.

Reads credentials strictly from environment variables. Never hardcodes, prints,
logs, or serializes `ADAPTION_API_KEY`. Default is disabled (`false`) so core
FIRELINE operates 100% offline with zero network or SDK dependency.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

DEFAULT_ADAPTION_MODEL_ID = "stack/fireline-ops-analyst"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 800
DEFAULT_MAX_QUESTION_CHARS = 500
DEFAULT_MAX_CONTEXT_BYTES = 16_384
DEFAULT_RATE_LIMIT_PER_MIN = 10
DEFAULT_CACHE_TTL_SECONDS = 120.0

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BLACKOUT_FIXTURES_DIR = REPO_ROOT / "frontend" / "public" / "fixtures" / "blackout"
DEFAULT_DELIVERY_MANIFEST_PATH = Path(
    r"E:\Ooty Hacks 2026\FIRELINE_BLACKOUT_DELIVERY_ARTIFACTS\delivery_manifest.json"
)

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE_VALUES


def _parse_float(raw: str | None, default: float, *, min_val: float, max_val: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _parse_int(raw: str | None, default: int, *, min_val: int, max_val: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def redact_secrets(text: str, api_key: str | None = None) -> str:
    """Scrub any API key or bearer token pattern from error/log strings."""
    out = str(text)
    if api_key and api_key.strip():
        out = out.replace(api_key.strip(), "[REDACTED]")
    out = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}", r"\1[REDACTED]", out)
    out = re.sub(r"\b(adp|sk|ak)[_\-][A-Za-z0-9_\-]{12,}\b", "[REDACTED]", out)
    return out


@dataclass(frozen=True)
class AdaptionSettings:
    """Immutable server-side settings with secret-safe representation."""

    enabled: bool = False
    api_key: str = field(default="", repr=False)
    model_id: str = DEFAULT_ADAPTION_MODEL_ID
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS
    max_context_bytes: int = DEFAULT_MAX_CONTEXT_BYTES
    rate_limit_per_min: int = DEFAULT_RATE_LIMIT_PER_MIN
    cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS
    fixtures_dir: Path = DEFAULT_BLACKOUT_FIXTURES_DIR
    delivery_manifest_path: Path | None = DEFAULT_DELIVERY_MANIFEST_PATH

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def to_safe_status_dict(self, *, sdk_installed: bool) -> dict[str, object]:
        """Serialize non-secret operational configuration for status endpoints."""
        if not self.enabled:
            available = False
            status = "DISABLED"
            reason = "Adaption OPS Analyst is disabled (set FIRELINE_ADAPTION_ENABLED=true on the server to enable)."
        elif not sdk_installed:
            available = False
            status = "SDK_NOT_INSTALLED"
            reason = "Optional dependency `adaption` is not installed in the server environment."
        elif not self.has_api_key:
            available = False
            status = "NOT_CONFIGURED"
            reason = "Server environment variable ADAPTION_API_KEY is not set."
        else:
            available = True
            status = "READY"
            reason = "Server-side Adaption OPS Analyst is configured and ready for explicit operator queries."
        return {
            "enabled": self.enabled,
            "configured": self.has_api_key,
            "sdk_installed": sdk_installed,
            "available": available,
            "status": status,
            "reason": reason,
            "model_id": self.model_id,
            "timeout_seconds": self.timeout_seconds,
            "max_output_tokens": self.max_output_tokens,
            "max_question_chars": self.max_question_chars,
            "rate_limit_per_min": self.rate_limit_per_min,
            "tools_enabled": False,
            "agentic_memory_enabled": False,
            "store_enabled": False,
            "explanatory_only": True,
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AdaptionSettings":
        src = os.environ if env is None else env
        fixtures_raw = (src.get("FIRELINE_BLACKOUT_FIXTURES_DIR") or "").strip()
        manifest_raw = (src.get("FIRELINE_BLACKOUT_DELIVERY_MANIFEST") or "").strip()
        model_raw = (src.get("ADAPTION_MODEL_ID") or "").strip()
        return cls(
            enabled=_parse_bool(src.get("FIRELINE_ADAPTION_ENABLED"), default=False),
            api_key=(src.get("ADAPTION_API_KEY") or "").strip(),
            model_id=model_raw if model_raw else DEFAULT_ADAPTION_MODEL_ID,
            timeout_seconds=_parse_float(
                src.get("ADAPTION_TIMEOUT_SECONDS"), DEFAULT_TIMEOUT_SECONDS, min_val=1.0, max_val=120.0
            ),
            max_output_tokens=_parse_int(
                src.get("ADAPTION_MAX_OUTPUT_TOKENS"), DEFAULT_MAX_OUTPUT_TOKENS, min_val=100, max_val=1500
            ),
            max_question_chars=_parse_int(
                src.get("ADAPTION_MAX_QUESTION_CHARS"), DEFAULT_MAX_QUESTION_CHARS, min_val=40, max_val=1000
            ),
            max_context_bytes=_parse_int(
                src.get("ADAPTION_MAX_CONTEXT_BYTES"), DEFAULT_MAX_CONTEXT_BYTES, min_val=1024, max_val=32_768
            ),
            rate_limit_per_min=_parse_int(
                src.get("ADAPTION_RATE_LIMIT_PER_MIN"), DEFAULT_RATE_LIMIT_PER_MIN, min_val=1, max_val=60
            ),
            cache_ttl_seconds=_parse_float(
                src.get("ADAPTION_CACHE_TTL_SECONDS"), DEFAULT_CACHE_TTL_SECONDS, min_val=0.0, max_val=600.0
            ),
            fixtures_dir=Path(fixtures_raw) if fixtures_raw else DEFAULT_BLACKOUT_FIXTURES_DIR,
            delivery_manifest_path=(
                Path(manifest_raw) if manifest_raw else DEFAULT_DELIVERY_MANIFEST_PATH
            ),
        )

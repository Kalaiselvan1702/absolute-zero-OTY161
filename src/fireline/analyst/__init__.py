"""Optional, read-only FIRELINE-OPS-ANALYST integration (Adaption Responses API)."""
from fireline.analyst.client import (
    AdaptionResponsesClient,
    AnalystProviderError,
    RawAnalystCompletion,
    is_adaption_sdk_installed,
)
from fireline.analyst.config import (
    DEFAULT_ADAPTION_MODEL_ID,
    AdaptionSettings,
    redact_secrets,
)
from fireline.analyst.context_builder import (
    ALLOWED_CHECKPOINTS,
    ALLOWED_SCENARIOS,
    AnalystContextBundle,
    AnalystContextError,
    build_analyst_context,
)
from fireline.analyst.instructions import (
    AI_EXPLANATION_DISCLAIMER,
    OPS_ANALYST_PROMPT_VERSION,
    OPS_ANALYST_SYSTEM_INSTRUCTION,
    parse_analyst_response,
)
from fireline.analyst.service import OpsAnalystService

__all__ = [
    "AI_EXPLANATION_DISCLAIMER",
    "ALLOWED_CHECKPOINTS",
    "ALLOWED_SCENARIOS",
    "DEFAULT_ADAPTION_MODEL_ID",
    "OPS_ANALYST_PROMPT_VERSION",
    "OPS_ANALYST_SYSTEM_INSTRUCTION",
    "AdaptionResponsesClient",
    "AdaptionSettings",
    "AnalystContextBundle",
    "AnalystContextError",
    "AnalystProviderError",
    "OpsAnalystService",
    "RawAnalystCompletion",
    "build_analyst_context",
    "is_adaption_sdk_installed",
    "parse_analyst_response",
    "redact_secrets",
]

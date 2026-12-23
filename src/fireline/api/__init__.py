"""Unified authoritative HTTP API package for FIRELINE.

Owns the single backend simulation engine lifecycle, curated 4-scenario
catalogue, terrain/evidence payloads, live BLACKOUT causal replay/forecasts/
non-mutating advisory, and optional read-only Adaption OPS Analyst endpoint.
"""
from fireline.api.blackout_service import (
    BlackoutDatasetUnavailableError,
    BlackoutLiveService,
)
from fireline.api.catalogue import (
    AuthoritativeCatalogue,
    CuratedScenarioSpec,
    build_dataset_identity,
    rle_encode_u8,
)
from fireline.api.sessions import SimulationSessionManager

__all__ = [
    "AuthoritativeCatalogue",
    "BlackoutDatasetUnavailableError",
    "BlackoutLiveService",
    "CuratedScenarioSpec",
    "SimulationSessionManager",
    "build_dataset_identity",
    "create_api_server",
    "rle_encode_u8",
]


def __getattr__(name: str):
    if name == "create_api_server":
        from fireline.api.server import create_api_server

        return create_api_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Provenance metadata contracts for all FIRELINE data layers and tables."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ProvenanceKind(str, Enum):
    """Classification of data origin for scientific transparency."""

    SYNTHETIC = "SYNTHETIC"
    MEASURED = "MEASURED"
    DERIVED = "DERIVED"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class LayerProvenance:
    """Immutable provenance record attached to every spatial layer or table."""

    kind: ProvenanceKind
    source_name: str
    units: str
    source_url: str | None = None
    product_version: str | None = None
    access_date: str | None = None
    native_resolution: str | None = None
    resampling_method: str | None = None
    nodata_policy: str | None = None
    limitations: str = ""
    uncertainty_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ProvenanceKind):
            raise TypeError(
                f"kind must be a ProvenanceKind instance, got {type(self.kind).__name__}"
            )
        if not self.source_name or not self.source_name.strip():
            raise ValueError("source_name must be a non-empty string")
        if not self.units or not self.units.strip():
            raise ValueError("units must be a non-empty string")

    @property
    def is_synthetic(self) -> bool:
        """Return True if the layer originates from synthetic generation."""
        return self.kind == ProvenanceKind.SYNTHETIC

"""Provenance metadata contracts for all FIRELINE data layers and tables."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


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
    # Backward-compatible Phase 2 metadata extensions
    source_identifier: str | None = None
    source_date: str | None = None
    acquisition_timestamp: str | None = None
    native_crs: str | None = None
    processing_steps: tuple[str, ...] = ()
    attribution: str = ""
    license_name: str = ""
    coverage_pct: float | None = None
    nodata_pct: float | None = None
    # Backward-compatible Phase 2.1 metadata extensions
    processing_timestamp: str | None = None
    target_crs: str | None = None
    target_resolution: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ProvenanceKind):
            raise TypeError(
                f"kind must be a ProvenanceKind instance, got {type(self.kind).__name__}"
            )
        if not self.source_name or not self.source_name.strip():
            raise ValueError("source_name must be a non-empty string")
        if not self.units or not self.units.strip():
            raise ValueError("units must be a non-empty string")
        object.__setattr__(self, "processing_steps", tuple(self.processing_steps))

    @property
    def is_synthetic(self) -> bool:
        """Return True if the layer originates from synthetic generation."""
        return self.kind == ProvenanceKind.SYNTHETIC

    def to_dict(self) -> dict[str, Any]:
        """Serialize provenance metadata to a JSON-compatible dictionary."""
        return {
            "kind": self.kind.value,
            "source_name": self.source_name,
            "source_identifier": self.source_identifier,
            "units": self.units,
            "source_url": self.source_url,
            "product_version": self.product_version,
            "source_date": self.source_date,
            "access_date": self.access_date,
            "acquisition_timestamp": self.acquisition_timestamp,
            "processing_timestamp": self.processing_timestamp,
            "native_crs": self.native_crs,
            "native_resolution": self.native_resolution,
            "target_crs": self.target_crs,
            "target_resolution": self.target_resolution,
            "resampling_method": self.resampling_method,
            "nodata_policy": self.nodata_policy,
            "processing_steps": list(self.processing_steps),
            "coverage_pct": self.coverage_pct,
            "nodata_pct": self.nodata_pct,
            "limitations": self.limitations,
            "uncertainty_note": self.uncertainty_note,
            "attribution": self.attribution,
            "license_name": self.license_name,
        }

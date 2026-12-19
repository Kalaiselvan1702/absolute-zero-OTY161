"""Validation findings, exceptions, and capability-requirement contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FindingSeverity(str, Enum):
    """Severity level for validation diagnostics."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class ValidationFinding:
    """Structured diagnostic emitted during dataset loading or validation."""

    code: str
    severity: FindingSeverity
    component: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class DatasetValidationError(ValueError):
    """Raised when a dataset fails fatal structural or policy validation."""

    def __init__(self, message: str, findings: tuple[ValidationFinding, ...] = ()) -> None:
        super().__init__(message)
        self.findings = tuple(findings)


@dataclass(frozen=True)
class CapabilityRequirement:
    """Declares environmental inputs required by a downstream module."""

    component_name: str
    required_layers: tuple[str, ...] = ()
    optional_layers: tuple[str, ...] = ()
    requires_weather: bool = False
    requires_units: bool = False
    requires_scenarios: bool = False
    forbid_synthetic: bool = False


@dataclass(frozen=True)
class CapabilityCheckResult:
    """Result of evaluating a CapabilityRequirement against a FirelineDataset."""

    component_name: str
    satisfied: bool
    missing_layers: tuple[str, ...] = ()
    available_optional_layers: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

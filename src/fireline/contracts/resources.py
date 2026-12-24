"""Typed firefighting resource, crew, apparatus, capability, and lifecycle contracts (Phase 5).

Separates personnel, crews, apparatus, operational packages, and capabilities
cleanly while preserving full backward compatibility with legacy abstract
``UnitSpec`` definitions.

Invariants enforced by this module:
    - Unknown physical capabilities (crew headcount, apparatus water tank,
      maximum fireline intensity, calibration ratios) remain ``None`` rather
      than being replaced with zero or invented operational constants.
    - Personnel attached to a crew that operates an apparatus are counted once
      for the combined ``OperationalResourcePackage``—never double-counted as
      independent apparatus or added across crew + vehicle wrappers.
    - ``ResourceLifecycleState`` transitions follow an explicit directed graph
      via ``validate_resource_lifecycle_transition``; impossible transitions
      (such as ``COOLDOWN -> SUPPRESSING`` or ``UNAVAILABLE -> ASSIGNED``)
      raise ``InvalidResourceLifecycleError``.
    - ``ResourceCatalogue`` enforces unique ``resource_id``, ``crew_id``,
      ``apparatus_id``, and ``personnel_id`` across arbitrary variable fleet
      sizes with no preset unit-count cap.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from fireline.contracts.provenance import LayerProvenance


def _validate_optional_float(
    value: float | None,
    *,
    field_name: str,
    allow_zero: bool = False,
) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        cmp_str = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{field_name} must be finite {cmp_str} or None, got {value!r}")
    return val


def _freeze_float_mapping(
    raw: Mapping[str, float] | None,
    *,
    field_name: str,
    allow_zero: bool = False,
) -> MappingProxyType[str, float]:
    if not raw:
        return MappingProxyType({})
    cleaned: dict[str, float] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            raise ValueError(f"{field_name} keys must be non-empty.")
        val = _validate_optional_float(v, field_name=f"{field_name}[{key!r}]", allow_zero=allow_zero)
        assert val is not None
        cleaned[key] = val
    return MappingProxyType(dict(sorted(cleaned.items())))


def _freeze_uncertainty_ranges(
    raw: Mapping[str, tuple[float, float]] | None,
    *,
    field_name: str = "uncertainty_ranges",
) -> MappingProxyType[str, tuple[float, float]]:
    if not raw:
        return MappingProxyType({})
    cleaned: dict[str, tuple[float, float]] = {}
    for k, bounds in raw.items():
        key = str(k).strip()
        if not key:
            raise ValueError(f"{field_name} keys must be non-empty.")
        lo_raw, hi_raw = bounds
        lo = float(lo_raw)
        hi = float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"{field_name}[{key!r}] must have finite lo <= hi, got {bounds!r}")
        cleaned[key] = (lo, hi)
    return MappingProxyType(dict(sorted(cleaned.items())))


class ResourceCategory(str, Enum):
    """Canonical firefighting resource categories supported by FIRELINE."""

    ABSTRACT_LEGACY_UNIT = "ABSTRACT_LEGACY_UNIT"
    GROUND_CREW = "GROUND_CREW"
    FIRE_ENGINE = "FIRE_ENGINE"
    WATER_TENDER = "WATER_TENDER"
    SPECIALIST_SUPPRESSION_TEAM = "SPECIALIST_SUPPRESSION_TEAM"
    CUSTOM_SUPPRESSION_RESOURCE = "CUSTOM_SUPPRESSION_RESOURCE"


class ResourceLifecycleState(str, Enum):
    """Extended firefighting resource lifecycle states."""

    AVAILABLE = "AVAILABLE"
    MOBILISING = "MOBILISING"
    TRAVELLING = "TRAVELLING"
    ASSIGNED = "ASSIGNED"
    SUPPRESSING = "SUPPRESSING"
    RETURNING = "RETURNING"
    REFILLING = "REFILLING"
    COOLDOWN = "COOLDOWN"
    RECOVERING = "RECOVERING"
    UNAVAILABLE = "UNAVAILABLE"


class InvalidResourceLifecycleError(ValueError):
    """Raised on an illegal ResourceLifecycleState transition."""


LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS: dict[
    ResourceLifecycleState, frozenset[ResourceLifecycleState]
] = {
    ResourceLifecycleState.AVAILABLE: frozenset(
        {
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.MOBILISING,
            ResourceLifecycleState.ASSIGNED,
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.MOBILISING: frozenset(
        {
            ResourceLifecycleState.MOBILISING,
            ResourceLifecycleState.ASSIGNED,
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.ASSIGNED: frozenset(
        {
            ResourceLifecycleState.ASSIGNED,
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.SUPPRESSING,
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.TRAVELLING: frozenset(
        {
            ResourceLifecycleState.TRAVELLING,
            ResourceLifecycleState.ASSIGNED,
            ResourceLifecycleState.SUPPRESSING,
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.SUPPRESSING: frozenset(
        {
            ResourceLifecycleState.SUPPRESSING,
            ResourceLifecycleState.COOLDOWN,
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.RETURNING: frozenset(
        {
            ResourceLifecycleState.RETURNING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.REFILLING: frozenset(
        {
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.COOLDOWN,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.COOLDOWN: frozenset(
        {
            ResourceLifecycleState.COOLDOWN,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.RECOVERING: frozenset(
        {
            ResourceLifecycleState.RECOVERING,
            ResourceLifecycleState.AVAILABLE,
            ResourceLifecycleState.UNAVAILABLE,
        }
    ),
    ResourceLifecycleState.UNAVAILABLE: frozenset(
        {
            ResourceLifecycleState.UNAVAILABLE,
            ResourceLifecycleState.REFILLING,
            ResourceLifecycleState.RECOVERING,
        }
    ),
}


def is_legal_resource_lifecycle_transition(
    prev_state: ResourceLifecycleState | str,
    next_state: ResourceLifecycleState | str,
) -> bool:
    """Return True iff prev_state -> next_state is a legal lifecycle transition."""
    p = (
        prev_state
        if isinstance(prev_state, ResourceLifecycleState)
        else ResourceLifecycleState(str(prev_state))
    )
    n = (
        next_state
        if isinstance(next_state, ResourceLifecycleState)
        else ResourceLifecycleState(str(next_state))
    )
    return n in LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS[p]


def validate_resource_lifecycle_transition(
    resource_id: str,
    prev_state: ResourceLifecycleState | str,
    next_state: ResourceLifecycleState | str,
) -> ResourceLifecycleState:
    """Validate and return target ResourceLifecycleState, or raise InvalidResourceLifecycleError."""
    p = (
        prev_state
        if isinstance(prev_state, ResourceLifecycleState)
        else ResourceLifecycleState(str(prev_state))
    )
    n = (
        next_state
        if isinstance(next_state, ResourceLifecycleState)
        else ResourceLifecycleState(str(next_state))
    )
    if n not in LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS[p]:
        raise InvalidResourceLifecycleError(
            f"Resource {resource_id!r}: illegal lifecycle transition {p.value} -> {n.value}."
        )
    return n


@dataclass(frozen=True)
class PersonnelSpec:
    """Configured personnel roster/role entry (distinct from apparatus).

    ``headcount`` may be positive integer or ``None`` (unknown). Zero is rejected
    only when constructing a positive staffing entry explicitly with ``headcount=0``;
    leave ``headcount=None`` when personnel headcount is not configured.
    """

    personnel_id: str
    headcount: int | None = None
    qualification_categories: tuple[str, ...] = ()
    availability: ResourceLifecycleState = ResourceLifecycleState.AVAILABLE
    fatigue_fraction: float | None = None
    recovery_minutes_remaining: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.personnel_id or not self.personnel_id.strip():
            raise ValueError("PersonnelSpec.personnel_id must be non-empty.")
        if self.headcount is not None:
            if isinstance(self.headcount, bool) or int(self.headcount) <= 0:
                raise ValueError(
                    f"PersonnelSpec {self.personnel_id!r}: headcount must be a positive int or None, got {self.headcount!r}."
                )
            object.__setattr__(self, "headcount", int(self.headcount))
        object.__setattr__(
            self,
            "qualification_categories",
            tuple(str(q).strip() for q in self.qualification_categories if str(q).strip()),
        )
        if not isinstance(self.availability, ResourceLifecycleState):
            object.__setattr__(
                self, "availability", ResourceLifecycleState(str(self.availability))
            )
        if self.fatigue_fraction is not None:
            fv = float(self.fatigue_fraction)
            if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
                raise ValueError(
                    f"PersonnelSpec {self.personnel_id!r}: fatigue_fraction must be in [0, 1], got {self.fatigue_fraction}."
                )
            object.__setattr__(self, "fatigue_fraction", fv)
        if self.recovery_minutes_remaining is not None:
            rv = float(self.recovery_minutes_remaining)
            if not math.isfinite(rv) or rv < 0.0:
                raise ValueError(
                    f"PersonnelSpec {self.personnel_id!r}: recovery_minutes_remaining must be >= 0, got {self.recovery_minutes_remaining}."
                )
            object.__setattr__(self, "recovery_minutes_remaining", rv)

    def to_dict(self) -> dict[str, Any]:
        return {
            "personnel_id": self.personnel_id,
            "headcount": self.headcount,
            "qualification_categories": list(self.qualification_categories),
            "availability": self.availability.value,
            "fatigue_fraction": self.fatigue_fraction,
            "recovery_minutes_remaining": self.recovery_minutes_remaining,
        }


@dataclass(frozen=True)
class CrewSpec:
    """Typed firefighting crew composition (independent of apparatus count)."""

    crew_id: str
    personnel: tuple[PersonnelSpec, ...] = ()
    nominal_headcount: int | None = None
    qualification_categories: tuple[str, ...] = ()
    supported_task_categories: tuple[str, ...] = ()
    status: ResourceLifecycleState = ResourceLifecycleState.AVAILABLE
    assigned_task_id: str | None = None

    def __post_init__(self) -> None:
        if not self.crew_id or not self.crew_id.strip():
            raise ValueError("CrewSpec.crew_id must be non-empty.")
        seen_pids: set[str] = set()
        for p in self.personnel:
            if p.personnel_id in seen_pids:
                raise ValueError(
                    f"CrewSpec {self.crew_id!r}: duplicate personnel_id {p.personnel_id!r}."
                )
            seen_pids.add(p.personnel_id)
        object.__setattr__(self, "personnel", tuple(self.personnel))

        if self.nominal_headcount is not None:
            if isinstance(self.nominal_headcount, bool) or int(self.nominal_headcount) <= 0:
                raise ValueError(
                    f"CrewSpec {self.crew_id!r}: nominal_headcount must be positive int or None."
                )
            object.__setattr__(self, "nominal_headcount", int(self.nominal_headcount))

        if self.personnel:
            known_counts = [p.headcount for p in self.personnel if p.headcount is not None]
            if len(known_counts) == len(self.personnel) and self.nominal_headcount is not None:
                summed = sum(known_counts)
                if summed != self.nominal_headcount:
                    raise ValueError(
                        f"CrewSpec {self.crew_id!r}: sum of personnel headcounts ({summed}) "
                        f"does not match nominal_headcount ({self.nominal_headcount})."
                    )

        object.__setattr__(
            self,
            "qualification_categories",
            tuple(str(q).strip() for q in self.qualification_categories if str(q).strip()),
        )
        object.__setattr__(
            self,
            "supported_task_categories",
            tuple(str(c).strip() for c in self.supported_task_categories if str(c).strip()),
        )
        if not isinstance(self.status, ResourceLifecycleState):
            object.__setattr__(self, "status", ResourceLifecycleState(str(self.status)))

    @property
    def total_headcount(self) -> int | None:
        """Return unambiguous crew headcount if fully known, else None (never invented)."""
        if self.nominal_headcount is not None:
            return int(self.nominal_headcount)
        if not self.personnel:
            return None
        if any(p.headcount is None for p in self.personnel):
            return None
        return sum(int(p.headcount) for p in self.personnel if p.headcount is not None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "crew_id": self.crew_id,
            "total_headcount": self.total_headcount,
            "personnel": [p.to_dict() for p in self.personnel],
            "qualification_categories": list(self.qualification_categories),
            "supported_task_categories": list(self.supported_task_categories),
            "status": self.status.value,
            "assigned_task_id": self.assigned_task_id,
        }


@dataclass(frozen=True)
class ApparatusSpec:
    """Typed firefighting apparatus/vehicle specification (distinct from personnel)."""

    apparatus_id: str
    apparatus_type: str
    transport_capacity_personnel: int | None = None
    suppression_equipment: tuple[str, ...] = ()
    water_tank_capacity_litres: float | None = None
    remaining_water_litres: float | None = None
    refill_compatible: bool | None = None
    status: ResourceLifecycleState = ResourceLifecycleState.AVAILABLE
    equipment_class: str | None = None
    pump_flow_lpm: float | None = None
    sustainable_application_lpm: float | None = None
    refill_rate_lpm: float | None = None
    refill_hookup_min: float | None = None
    road_only: bool = False
    calibration_status: str = "UNCALIBRATED"
    source_citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.apparatus_id or not self.apparatus_id.strip():
            raise ValueError("ApparatusSpec.apparatus_id must be non-empty.")
        if not self.apparatus_type or not self.apparatus_type.strip():
            raise ValueError("ApparatusSpec.apparatus_type must be non-empty.")
        if self.transport_capacity_personnel is not None:
            if (
                isinstance(self.transport_capacity_personnel, bool)
                or int(self.transport_capacity_personnel) <= 0
            ):
                raise ValueError(
                    f"ApparatusSpec {self.apparatus_id!r}: transport_capacity_personnel must be positive int or None."
                )
            object.__setattr__(
                self, "transport_capacity_personnel", int(self.transport_capacity_personnel)
            )
        object.__setattr__(
            self,
            "suppression_equipment",
            tuple(str(e).strip() for e in self.suppression_equipment if str(e).strip()),
        )
        cap = self.water_tank_capacity_litres
        rem = self.remaining_water_litres
        if cap is not None:
            cap_f = float(cap)
            if not math.isfinite(cap_f) or cap_f <= 0.0:
                raise ValueError(
                    f"ApparatusSpec {self.apparatus_id!r}: water_tank_capacity_litres must be finite and > 0 when specified, got {cap}."
                )
            object.__setattr__(self, "water_tank_capacity_litres", cap_f)
            if rem is not None:
                rem_f = float(rem)
                if not math.isfinite(rem_f) or rem_f < 0.0 or rem_f > cap_f + 1e-9:
                    raise ValueError(
                        f"ApparatusSpec {self.apparatus_id!r}: remaining_water_litres ({rem}) "
                        f"must lie in [0, water_tank_capacity_litres ({cap_f})]."
                    )
                object.__setattr__(self, "remaining_water_litres", min(cap_f, max(0.0, rem_f)))
        elif rem is not None:
            raise ValueError(
                f"ApparatusSpec {self.apparatus_id!r}: remaining_water_litres specified without water_tank_capacity_litres."
            )
        if not isinstance(self.status, ResourceLifecycleState):
            object.__setattr__(self, "status", ResourceLifecycleState(str(self.status)))
        object.__setattr__(
            self,
            "pump_flow_lpm",
            _validate_optional_float(
                self.pump_flow_lpm,
                field_name=f"ApparatusSpec {self.apparatus_id!r}.pump_flow_lpm",
            ),
        )
        object.__setattr__(
            self,
            "sustainable_application_lpm",
            _validate_optional_float(
                self.sustainable_application_lpm,
                field_name=f"ApparatusSpec {self.apparatus_id!r}.sustainable_application_lpm",
            ),
        )
        object.__setattr__(
            self,
            "refill_rate_lpm",
            _validate_optional_float(
                self.refill_rate_lpm,
                field_name=f"ApparatusSpec {self.apparatus_id!r}.refill_rate_lpm",
            ),
        )
        object.__setattr__(
            self,
            "refill_hookup_min",
            _validate_optional_float(
                self.refill_hookup_min,
                field_name=f"ApparatusSpec {self.apparatus_id!r}.refill_hookup_min",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "source_citations",
            tuple(str(s).strip() for s in self.source_citations if str(s).strip()),
        )
        if not self.calibration_status or not str(self.calibration_status).strip():
            raise ValueError(f"ApparatusSpec {self.apparatus_id!r}: calibration_status must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "apparatus_id": self.apparatus_id,
            "apparatus_type": self.apparatus_type,
            "transport_capacity_personnel": self.transport_capacity_personnel,
            "suppression_equipment": list(self.suppression_equipment),
            "water_tank_capacity_litres": self.water_tank_capacity_litres,
            "remaining_water_litres": self.remaining_water_litres,
            "refill_compatible": self.refill_compatible,
            "status": self.status.value,
            "equipment_class": self.equipment_class,
            "pump_flow_lpm": self.pump_flow_lpm,
            "sustainable_application_lpm": self.sustainable_application_lpm,
            "refill_rate_lpm": self.refill_rate_lpm,
            "refill_hookup_min": self.refill_hookup_min,
            "road_only": self.road_only,
            "calibration_status": self.calibration_status,
            "source_citations": list(self.source_citations),
        }


@dataclass(frozen=True)
class CapabilityContract:
    """Validated physical and engine-level suppression capabilities.

    Attributes left as ``None`` indicate that the capability is genuinely unknown
    or unconfigured rather than zero or fabricated.
    """

    suppression_capacity_units: float | None = None
    suppression_rate_units_per_min: float | None = None
    suppression_effectiveness: float | None = None
    effective_range_cells: int | None = None
    water_tank_capacity_litres: float | None = None
    remaining_water_litres: float | None = None
    litres_per_suppression_unit: float | None = None
    refill_compatible: bool | None = None
    travel_speed_m_s: float | None = None
    allow_water_traversal: bool = False
    max_traversable_slope_deg: float = 45.0
    allow_active_fire_traversal: bool = False
    max_fireline_intensity_kw_per_m: float | None = None
    crew_size: int | None = None
    supported_task_categories: tuple[str, ...] = ()
    capability_provenance: str = "UNSPECIFIED"
    # Phase 10 additive physical parameter specs & provenance (all uncalibrated by default)
    calibration_status: str = "UNCALIBRATED"
    source_citations: tuple[str, ...] = ()
    uncertainty_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )
    equipment_class: str | None = None
    line_production_m_per_600s_by_fuel: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )
    large_fire_derating_factor: float | None = None
    pump_flow_lpm: float | None = None
    sustainable_application_lpm: float | None = None
    refill_rate_lpm: float | None = None
    refill_hookup_min: float | None = None
    road_only: bool = False
    work_rest_ratio: float | None = None
    max_shift_hours: float | None = None
    fatigue_threshold_fraction: float | None = None
    fatigue_accumulation_per_600s_work: float | None = None
    fatigue_accumulation_per_600s_travel: float | None = None
    recovery_rate_per_600s_rest: float | None = None

    def __post_init__(self) -> None:
        if self.suppression_capacity_units is not None:
            v = float(self.suppression_capacity_units)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(
                    f"CapabilityContract.suppression_capacity_units must be finite > 0 or None, got {v}"
                )
            object.__setattr__(self, "suppression_capacity_units", v)
        if self.suppression_rate_units_per_min is not None:
            v = float(self.suppression_rate_units_per_min)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(
                    f"CapabilityContract.suppression_rate_units_per_min must be finite > 0 or None, got {v}"
                )
            object.__setattr__(self, "suppression_rate_units_per_min", v)
        if self.suppression_effectiveness is not None:
            v = float(self.suppression_effectiveness)
            if not math.isfinite(v) or not (0.0 < v <= 2.0):
                raise ValueError(
                    f"CapabilityContract.suppression_effectiveness must be in (0, 2.0] or None, got {v}"
                )
            object.__setattr__(self, "suppression_effectiveness", v)
        if self.effective_range_cells is not None:
            if isinstance(self.effective_range_cells, bool) or int(self.effective_range_cells) < 0:
                raise ValueError(
                    f"CapabilityContract.effective_range_cells must be int >= 0 or None, got {self.effective_range_cells!r}"
                )
            object.__setattr__(self, "effective_range_cells", int(self.effective_range_cells))
        if self.water_tank_capacity_litres is not None:
            cap_f = float(self.water_tank_capacity_litres)
            if not math.isfinite(cap_f) or cap_f <= 0.0:
                raise ValueError(
                    f"CapabilityContract.water_tank_capacity_litres must be finite > 0 or None, got {cap_f}"
                )
            object.__setattr__(self, "water_tank_capacity_litres", cap_f)
            if self.remaining_water_litres is not None:
                rem_f = float(self.remaining_water_litres)
                if not math.isfinite(rem_f) or rem_f < 0.0 or rem_f > cap_f + 1e-9:
                    raise ValueError(
                        f"CapabilityContract.remaining_water_litres ({rem_f}) out of [0, {cap_f}]."
                    )
                object.__setattr__(self, "remaining_water_litres", min(cap_f, max(0.0, rem_f)))
        elif self.remaining_water_litres is not None:
            raise ValueError(
                "CapabilityContract.remaining_water_litres requires water_tank_capacity_litres."
            )
        if self.litres_per_suppression_unit is not None:
            lv = float(self.litres_per_suppression_unit)
            if not math.isfinite(lv) or lv <= 0.0:
                raise ValueError(
                    f"CapabilityContract.litres_per_suppression_unit must be finite > 0 or None, got {lv}"
                )
            object.__setattr__(self, "litres_per_suppression_unit", lv)
        if self.travel_speed_m_s is not None:
            sv = float(self.travel_speed_m_s)
            if not math.isfinite(sv) or sv <= 0.0:
                raise ValueError(
                    f"CapabilityContract.travel_speed_m_s must be finite > 0 or None, got {sv}"
                )
            object.__setattr__(self, "travel_speed_m_s", sv)
        slope = float(self.max_traversable_slope_deg)
        if not math.isfinite(slope) or not (0.0 < slope <= 90.0):
            raise ValueError(
                f"CapabilityContract.max_traversable_slope_deg must be in (0, 90.0], got {slope}"
            )
        object.__setattr__(self, "max_traversable_slope_deg", slope)
        if self.max_fireline_intensity_kw_per_m is not None:
            iv = float(self.max_fireline_intensity_kw_per_m)
            if not math.isfinite(iv) or iv <= 0.0:
                raise ValueError(
                    f"CapabilityContract.max_fireline_intensity_kw_per_m must be finite > 0 or None, got {iv}"
                )
            object.__setattr__(self, "max_fireline_intensity_kw_per_m", iv)
        if self.crew_size is not None:
            if isinstance(self.crew_size, bool) or int(self.crew_size) <= 0:
                raise ValueError(
                    f"CapabilityContract.crew_size must be positive int or None, got {self.crew_size!r}"
                )
            object.__setattr__(self, "crew_size", int(self.crew_size))
        object.__setattr__(
            self,
            "supported_task_categories",
            tuple(str(t).strip() for t in self.supported_task_categories if str(t).strip()),
        )
        if not self.calibration_status or not str(self.calibration_status).strip():
            raise ValueError("CapabilityContract.calibration_status must be non-empty.")
        object.__setattr__(
            self,
            "source_citations",
            tuple(str(s).strip() for s in self.source_citations if str(s).strip()),
        )
        object.__setattr__(
            self,
            "uncertainty_ranges",
            _freeze_uncertainty_ranges(self.uncertainty_ranges),
        )
        object.__setattr__(
            self,
            "line_production_m_per_600s_by_fuel",
            _freeze_float_mapping(
                self.line_production_m_per_600s_by_fuel,
                field_name="CapabilityContract.line_production_m_per_600s_by_fuel",
                allow_zero=True,
            ),
        )
        if self.large_fire_derating_factor is not None:
            df = float(self.large_fire_derating_factor)
            if not math.isfinite(df) or not (0.0 < df <= 2.0):
                raise ValueError(
                    f"CapabilityContract.large_fire_derating_factor must be in (0, 2.0], got {df}"
                )
            object.__setattr__(self, "large_fire_derating_factor", df)
        for fname, allow_z in (
            ("pump_flow_lpm", False),
            ("sustainable_application_lpm", False),
            ("refill_rate_lpm", False),
            ("refill_hookup_min", True),
            ("work_rest_ratio", False),
            ("max_shift_hours", False),
            ("fatigue_accumulation_per_600s_work", True),
            ("fatigue_accumulation_per_600s_travel", True),
            ("recovery_rate_per_600s_rest", True),
        ):
            object.__setattr__(
                self,
                fname,
                _validate_optional_float(
                    getattr(self, fname),
                    field_name=f"CapabilityContract.{fname}",
                    allow_zero=allow_z,
                ),
            )
        if self.fatigue_threshold_fraction is not None:
            ft = float(self.fatigue_threshold_fraction)
            if not math.isfinite(ft) or not (0.0 < ft <= 1.0):
                raise ValueError(
                    f"CapabilityContract.fatigue_threshold_fraction must be in (0, 1.0], got {ft}"
                )
            object.__setattr__(self, "fatigue_threshold_fraction", ft)

    @property
    def unknown_capabilities(self) -> tuple[str, ...]:
        fields_to_check = (
            ("suppression_capacity_units", self.suppression_capacity_units),
            ("suppression_rate_units_per_min", self.suppression_rate_units_per_min),
            ("effective_range_cells", self.effective_range_cells),
            ("water_tank_capacity_litres", self.water_tank_capacity_litres),
            ("litres_per_suppression_unit", self.litres_per_suppression_unit),
            ("refill_compatible", self.refill_compatible),
            ("max_fireline_intensity_kw_per_m", self.max_fireline_intensity_kw_per_m),
            ("crew_size", self.crew_size),
        )
        unknown = [name for name, val in fields_to_check if val is None]
        if not self.supported_task_categories:
            unknown.append("supported_task_categories")
        return tuple(unknown)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suppression_capacity_units": self.suppression_capacity_units,
            "suppression_rate_units_per_min": self.suppression_rate_units_per_min,
            "suppression_effectiveness": self.suppression_effectiveness,
            "effective_range_cells": self.effective_range_cells,
            "water_tank_capacity_litres": self.water_tank_capacity_litres,
            "remaining_water_litres": self.remaining_water_litres,
            "litres_per_suppression_unit": self.litres_per_suppression_unit,
            "refill_compatible": self.refill_compatible,
            "travel_speed_m_s": self.travel_speed_m_s,
            "allow_water_traversal": self.allow_water_traversal,
            "max_traversable_slope_deg": self.max_traversable_slope_deg,
            "allow_active_fire_traversal": self.allow_active_fire_traversal,
            "max_fireline_intensity_kw_per_m": self.max_fireline_intensity_kw_per_m,
            "crew_size": self.crew_size,
            "supported_task_categories": list(self.supported_task_categories),
            "capability_provenance": self.capability_provenance,
            "calibration_status": self.calibration_status,
            "source_citations": list(self.source_citations),
            "uncertainty_ranges": {k: list(v) for k, v in self.uncertainty_ranges.items()},
            "equipment_class": self.equipment_class,
            "line_production_m_per_600s_by_fuel": dict(self.line_production_m_per_600s_by_fuel),
            "large_fire_derating_factor": self.large_fire_derating_factor,
            "pump_flow_lpm": self.pump_flow_lpm,
            "sustainable_application_lpm": self.sustainable_application_lpm,
            "refill_rate_lpm": self.refill_rate_lpm,
            "refill_hookup_min": self.refill_hookup_min,
            "road_only": self.road_only,
            "work_rest_ratio": self.work_rest_ratio,
            "max_shift_hours": self.max_shift_hours,
            "fatigue_threshold_fraction": self.fatigue_threshold_fraction,
            "unknown_capabilities": list(self.unknown_capabilities),
        }


@dataclass(frozen=True)
class OperationalResourcePackage:
    """Single deployable firefighting resource unit unifying crew, optional apparatus, & capabilities.

    Enforces single counting: personnel associated with a crew on an apparatus
    are counted once for the package (never added to apparatus count or spun off
    into extra standalone units).
    """

    resource_id: str
    category: ResourceCategory
    row: int
    col: int
    capabilities: CapabilityContract
    crew: CrewSpec | None = None
    apparatus: ApparatusSpec | None = None
    lifecycle_state: ResourceLifecycleState = ResourceLifecycleState.AVAILABLE
    cooldown_minutes: float = 10.0
    provenance: LayerProvenance | None = None
    operating_profile_provenance: str = "CONFIGURED_TYPED_RESOURCE_PACKAGE"
    calibration_status: str = "UNCALIBRATED"
    source_citations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.calibration_status or not str(self.calibration_status).strip():
            raise ValueError(
                f"OperationalResourcePackage {self.resource_id!r}: calibration_status must be non-empty."
            )
        object.__setattr__(
            self,
            "source_citations",
            tuple(str(s).strip() for s in self.source_citations if str(s).strip()),
        )
        if not self.resource_id or not self.resource_id.strip():
            raise ValueError("OperationalResourcePackage.resource_id must be non-empty.")
        if not isinstance(self.category, ResourceCategory):
            object.__setattr__(self, "category", ResourceCategory(str(self.category)))
        if not isinstance(self.lifecycle_state, ResourceLifecycleState):
            object.__setattr__(
                self, "lifecycle_state", ResourceLifecycleState(str(self.lifecycle_state))
            )
        cd = float(self.cooldown_minutes)
        if not math.isfinite(cd) or cd < 0.0:
            raise ValueError(
                f"Resource {self.resource_id!r}: cooldown_minutes must be >= 0, got {cd}"
            )
        object.__setattr__(self, "cooldown_minutes", cd)

        # Consistency checks between crew / apparatus / capabilities without inventing values:
        if self.crew is not None and self.capabilities.crew_size is not None:
            crew_hc = self.crew.total_headcount
            if crew_hc is not None and crew_hc != self.capabilities.crew_size:
                raise ValueError(
                    f"Resource {self.resource_id!r}: crew.total_headcount ({crew_hc}) != "
                    f"capabilities.crew_size ({self.capabilities.crew_size})."
                )
        if (
            self.apparatus is not None
            and self.crew is not None
            and self.apparatus.transport_capacity_personnel is not None
            and self.crew.total_headcount is not None
            and self.crew.total_headcount > self.apparatus.transport_capacity_personnel
        ):
            raise ValueError(
                f"Resource {self.resource_id!r}: crew headcount ({self.crew.total_headcount}) "
                f"exceeds apparatus transport_capacity_personnel ({self.apparatus.transport_capacity_personnel})."
            )
        if self.apparatus is not None and self.capabilities.water_tank_capacity_litres is not None:
            if (
                self.apparatus.water_tank_capacity_litres is not None
                and abs(
                    self.apparatus.water_tank_capacity_litres
                    - self.capabilities.water_tank_capacity_litres
                )
                > 1e-6
            ):
                raise ValueError(
                    f"Resource {self.resource_id!r}: apparatus tank capacity ({self.apparatus.water_tank_capacity_litres} L) "
                    f"!= capabilities.water_tank_capacity_litres ({self.capabilities.water_tank_capacity_litres} L)."
                )

    @property
    def is_abstract_legacy(self) -> bool:
        return self.category == ResourceCategory.ABSTRACT_LEGACY_UNIT

    @property
    def total_personnel_headcount(self) -> int | None:
        """Exact distinct headcount for this package without double-counting."""
        if self.is_abstract_legacy:
            return None
        if self.crew is not None and self.crew.total_headcount is not None:
            return self.crew.total_headcount
        return self.capabilities.crew_size

    @property
    def apparatus_count(self) -> int:
        return 1 if self.apparatus is not None else 0

    @property
    def water_tank_capacity_litres(self) -> float | None:
        if self.apparatus is not None and self.apparatus.water_tank_capacity_litres is not None:
            return self.apparatus.water_tank_capacity_litres
        return self.capabilities.water_tank_capacity_litres

    @property
    def remaining_water_litres(self) -> float | None:
        if self.apparatus is not None and self.apparatus.remaining_water_litres is not None:
            return self.apparatus.remaining_water_litres
        if self.capabilities.remaining_water_litres is not None:
            return self.capabilities.remaining_water_litres
        return self.water_tank_capacity_litres

    @property
    def supported_task_categories(self) -> tuple[str, ...]:
        if self.capabilities.supported_task_categories:
            return self.capabilities.supported_task_categories
        if self.crew is not None and self.crew.supported_task_categories:
            return self.crew.supported_task_categories
        return ()

    @property
    def personnel_ids(self) -> tuple[str, ...]:
        if self.crew is None:
            return ()
        return tuple(p.personnel_id for p in self.crew.personnel)

    def to_unit_spec(self) -> Any:
        """Convert into engine-compatible UnitSpec preserving typed profile (strict validation)."""
        from fireline.contracts.units import UnitSpec, UnitStatus

        cap = self.capabilities
        if (
            cap.travel_speed_m_s is None
            or cap.suppression_capacity_units is None
            or cap.suppression_rate_units_per_min is None
        ):
            raise ValueError(
                f"OperationalResourcePackage {self.resource_id!r} cannot run in simulation without "
                "explicit travel_speed_m_s, suppression_capacity_units, and suppression_rate_units_per_min."
            )
        status_map = {
            ResourceLifecycleState.AVAILABLE: UnitStatus.AVAILABLE,
            ResourceLifecycleState.MOBILISING: UnitStatus.DISPATCHED,
            ResourceLifecycleState.ASSIGNED: UnitStatus.DISPATCHED,
            ResourceLifecycleState.TRAVELLING: UnitStatus.MOVING,
            ResourceLifecycleState.SUPPRESSING: UnitStatus.SUPPRESSING,
            ResourceLifecycleState.REFILLING: UnitStatus.COOLDOWN,
            ResourceLifecycleState.COOLDOWN: UnitStatus.COOLDOWN,
            ResourceLifecycleState.RECOVERING: UnitStatus.COOLDOWN,
            ResourceLifecycleState.UNAVAILABLE: UnitStatus.UNAVAILABLE,
        }
        return UnitSpec(
            unit_id=self.resource_id,
            row=int(self.row),
            col=int(self.col),
            travel_speed_m_s=float(cap.travel_speed_m_s),
            suppression_capacity_units=float(cap.suppression_capacity_units),
            suppression_rate_units_per_min=float(cap.suppression_rate_units_per_min),
            cooldown_minutes=float(self.cooldown_minutes),
            initial_status=status_map[self.lifecycle_state],
            provenance=self.provenance,
            suppression_effectiveness=float(
                cap.suppression_effectiveness if cap.suppression_effectiveness is not None else 1.0
            ),
            allow_water_traversal=bool(cap.allow_water_traversal),
            max_traversable_slope_deg=float(cap.max_traversable_slope_deg),
            allow_active_fire_traversal=bool(cap.allow_active_fire_traversal),
            operating_profile_provenance=self.operating_profile_provenance,
            resource_profile=self,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "category": self.category.value,
            "is_abstract_legacy": self.is_abstract_legacy,
            "row": int(self.row),
            "col": int(self.col),
            "lifecycle_state": self.lifecycle_state.value,
            "cooldown_minutes": round(self.cooldown_minutes, 3),
            "total_personnel_headcount": self.total_personnel_headcount,
            "apparatus_count": self.apparatus_count,
            "water_tank_capacity_litres": self.water_tank_capacity_litres,
            "remaining_water_litres": self.remaining_water_litres,
            "supported_task_categories": list(self.supported_task_categories),
            "crew": self.crew.to_dict() if self.crew is not None else None,
            "apparatus": self.apparatus.to_dict() if self.apparatus is not None else None,
            "capabilities": self.capabilities.to_dict(),
            "operating_profile_provenance": self.operating_profile_provenance,
            "calibration_status": self.calibration_status,
            "source_citations": list(self.source_citations),
        }


def wrap_legacy_unit_spec(unit: Any) -> OperationalResourcePackage:
    """Wrap a legacy abstract UnitSpec as OperationalResourcePackage without inventing capabilities."""
    if getattr(unit, "resource_profile", None) is not None:
        prof = unit.resource_profile
        assert isinstance(prof, OperationalResourcePackage)
        return prof

    from fireline.contracts.units import UnitStatus

    status_to_lc = {
        UnitStatus.AVAILABLE: ResourceLifecycleState.AVAILABLE,
        UnitStatus.DISPATCHED: ResourceLifecycleState.ASSIGNED,
        UnitStatus.MOVING: ResourceLifecycleState.TRAVELLING,
        UnitStatus.SUPPRESSING: ResourceLifecycleState.SUPPRESSING,
        UnitStatus.COOLDOWN: ResourceLifecycleState.COOLDOWN,
        UnitStatus.UNAVAILABLE: ResourceLifecycleState.UNAVAILABLE,
    }
    caps = CapabilityContract(
        suppression_capacity_units=float(unit.suppression_capacity_units),
        suppression_rate_units_per_min=float(unit.suppression_rate_units_per_min),
        suppression_effectiveness=float(unit.suppression_effectiveness),
        effective_range_cells=None,
        water_tank_capacity_litres=None,
        remaining_water_litres=None,
        litres_per_suppression_unit=None,
        refill_compatible=None,
        travel_speed_m_s=float(unit.travel_speed_m_s),
        allow_water_traversal=bool(unit.allow_water_traversal),
        max_traversable_slope_deg=float(unit.max_traversable_slope_deg),
        allow_active_fire_traversal=bool(unit.allow_active_fire_traversal),
        max_fireline_intensity_kw_per_m=None,
        crew_size=None,
        supported_task_categories=(),
        capability_provenance=f"LEGACY_ABSTRACT_UNIT:{unit.operating_profile_provenance}",
    )
    return OperationalResourcePackage(
        resource_id=unit.unit_id,
        category=ResourceCategory.ABSTRACT_LEGACY_UNIT,
        row=int(unit.row),
        col=int(unit.col),
        capabilities=caps,
        crew=None,
        apparatus=None,
        lifecycle_state=status_to_lc.get(unit.initial_status, ResourceLifecycleState.AVAILABLE),
        cooldown_minutes=float(unit.cooldown_minutes),
        provenance=unit.provenance,
        operating_profile_provenance=unit.operating_profile_provenance,
    )


@dataclass(frozen=True)
class ResourceCatalogue:
    """Validated, deterministically ordered variable-size inventory of firefighting resources.

    Prevents duplicate resource, crew, apparatus, or personnel IDs (preventing
    double-counting across packages) and supports arbitrary fleet sizes without
    fixed 4-unit assumptions.
    """

    catalogue_id: str
    packages: tuple[OperationalResourcePackage, ...]
    provenance_note: str = "SCENARIO_CONFIGURED_INVENTORY"

    def __post_init__(self) -> None:
        if not self.catalogue_id or not self.catalogue_id.strip():
            raise ValueError("ResourceCatalogue.catalogue_id must be non-empty.")

        sorted_pkgs = tuple(sorted(self.packages, key=lambda p: p.resource_id))
        seen_rids: set[str] = set()
        seen_cids: set[str] = set()
        seen_aids: set[str] = set()
        seen_pids: set[str] = set()

        for pkg in sorted_pkgs:
            if pkg.resource_id in seen_rids:
                raise ValueError(f"Duplicate resource_id in ResourceCatalogue: {pkg.resource_id!r}")
            seen_rids.add(pkg.resource_id)

            if pkg.crew is not None:
                if pkg.crew.crew_id in seen_cids:
                    raise ValueError(
                        f"Duplicate crew_id across packages (preventing double-count): {pkg.crew.crew_id!r}"
                    )
                seen_cids.add(pkg.crew.crew_id)
                for pid in pkg.personnel_ids:
                    if pid in seen_pids:
                        raise ValueError(
                            f"Duplicate personnel_id {pid!r} assigned to multiple operational packages."
                        )
                    seen_pids.add(pid)

            if pkg.apparatus is not None:
                if pkg.apparatus.apparatus_id in seen_aids:
                    raise ValueError(
                        f"Duplicate apparatus_id {pkg.apparatus.apparatus_id!r} across packages "
                        "(one apparatus cannot count as multiple independent fleet units)."
                    )
                seen_aids.add(pkg.apparatus.apparatus_id)

        object.__setattr__(self, "packages", sorted_pkgs)

    @classmethod
    def from_mixed(
        cls,
        resources: Iterable[Any],
        *,
        catalogue_id: str = "configured_fleet",
        provenance_note: str = "SCENARIO_CONFIGURED_INVENTORY",
    ) -> ResourceCatalogue:
        """Deterministically construct a ResourceCatalogue from packages and/or legacy UnitSpecs."""
        pkgs: list[OperationalResourcePackage] = []
        for item in resources:
            if isinstance(item, OperationalResourcePackage):
                pkgs.append(item)
            else:
                pkgs.append(wrap_legacy_unit_spec(item))
        return cls(catalogue_id=catalogue_id, packages=tuple(pkgs), provenance_note=provenance_note)

    @property
    def total_packages(self) -> int:
        return len(self.packages)

    @property
    def counts_by_category(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.packages:
            k = p.category.value
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    @property
    def abstract_legacy_count(self) -> int:
        return sum(1 for p in self.packages if p.is_abstract_legacy)

    @property
    def apparatus_count(self) -> int:
        return sum(p.apparatus_count for p in self.packages)

    @property
    def crew_count(self) -> int:
        return sum(1 for p in self.packages if p.crew is not None)

    @property
    def known_personnel_headcount(self) -> int:
        """Sum of personnel headcounts where known (zero if none known; zero double-counting)."""
        return sum(
            int(p.total_personnel_headcount)
            for p in self.packages
            if p.total_personnel_headcount is not None
        )

    @property
    def exact_personnel_headcount(self) -> int | None:
        """Return total headcount iff EVERY package carries known headcount; else None."""
        if not self.packages:
            return 0
        if any(p.total_personnel_headcount is None for p in self.packages):
            return None
        return self.known_personnel_headcount

    @property
    def known_water_tank_litres(self) -> float:
        return sum(
            float(p.water_tank_capacity_litres)
            for p in self.packages
            if p.water_tank_capacity_litres is not None
        )

    @property
    def known_remaining_water_litres(self) -> float:
        return sum(
            float(p.remaining_water_litres)
            for p in self.packages
            if p.remaining_water_litres is not None
        )

    @property
    def has_any_typed_capability_profile(self) -> bool:
        return any(not p.is_abstract_legacy for p in self.packages)

    @property
    def all_typed_have_explicit_water_mapping(self) -> bool:
        typed = [p for p in self.packages if not p.is_abstract_legacy]
        if not typed:
            return False
        return all(p.capabilities.litres_per_suppression_unit is not None for p in typed)

    def to_unit_specs(self) -> tuple[Any, ...]:
        return tuple(p.to_unit_spec() for p in self.packages)

    def summary_dict(self) -> dict[str, Any]:
        unknown_hc = sum(1 for p in self.packages if p.total_personnel_headcount is None)
        unknown_water = sum(1 for p in self.packages if p.water_tank_capacity_litres is None)
        return {
            "catalogue_id": self.catalogue_id,
            "provenance_note": self.provenance_note,
            "total_operational_packages": self.total_packages,
            "counts_by_category": self.counts_by_category,
            "abstract_legacy_unit_count": self.abstract_legacy_count,
            "configured_crew_count": self.crew_count,
            "configured_apparatus_count": self.apparatus_count,
            "exact_personnel_headcount": self.exact_personnel_headcount,
            "known_personnel_headcount": self.known_personnel_headcount,
            "packages_with_unknown_headcount": unknown_hc,
            "known_water_tank_capacity_litres": round(self.known_water_tank_litres, 1),
            "known_remaining_water_litres": round(self.known_remaining_water_litres, 1),
            "packages_with_unknown_water_capacity": unknown_water,
        }


# Backward-compatible Phase 10 aliases
ResourceCapabilityProfile = CapabilityContract
ResourceSpec = OperationalResourcePackage


def build_default_phase10_capability_profiles() -> dict[str, CapabilityContract]:
    """Return literature-backed Phase 10 capability presets tagged UNCALIBRATED.

    All values derive from NWCG PMS 200 / PMS 410-1 / PMS 461, Broyles (2011),
    Holmes & Calkin (2013), Campbell et al. (2017), NFPA 1906/1901, and Byram (1959)
    as documented in ``docs/PHASE10_RESOURCE_MODEL_AND_CALIBRATION.md``. Every preset
    retains ``calibration_status="UNCALIBRATED"`` with explicit sensitivity bounds.
    """
    return {
        "T1_IHC_CREW_20": CapabilityContract(
            equipment_class="T1_IHC_CREW_20",
            crew_size=20,
            travel_speed_m_s=1.20,
            max_traversable_slope_deg=40.0,
            max_fireline_intensity_kw_per_m=346.0,
            suppression_capacity_units=180.0,
            suppression_rate_units_per_min=0.65,
            suppression_effectiveness=1.0,
            effective_range_cells=0,
            refill_compatible=False,
            road_only=False,
            line_production_m_per_600s_by_fuel={
                "grass": 57.0,
                "brush": 55.3,
                "timber": 35.2,
                "chaparral": 22.1,
                "indirect_grass": 31.9,
                "indirect_brush": 16.8,
                "indirect_timber": 23.1,
            },
            large_fire_derating_factor=0.75,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.020,
            fatigue_accumulation_per_600s_travel=0.010,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "FLANK_SUPPRESSION",
                "DIRECT_LINE_CONSTRUCTION",
                "INDIRECT_CONTAINMENT",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200",
                "NWCG PMS 410-1",
                "NWCG PMS 461 (2:1 work/rest)",
                "Broyles (2011) 1151-1805-SDTDC",
                "Holmes & Calkin (2013) doi:10.1071/WF11098",
                "Campbell et al. (2017) doi:10.1071/WF17031",
                "Byram (1959) / Andrews & Rothermel (1982)",
            ),
            uncertainty_ranges={
                "crew_size": (18.0, 22.0),
                "travel_speed_m_s": (0.84, 1.31),
                "max_traversable_slope_deg": (35.0, 45.0),
                "max_fireline_intensity_kw_per_m": (250.0, 450.0),
                "large_fire_derating_factor": (0.14, 0.93),
                "suppression_rate_units_per_min": (0.20, 1.03),
                "suppression_capacity_units": (90.0, 270.0),
                "line_production_grass_m_per_600s": (11.4, 70.4),
                "line_production_timber_m_per_600s": (7.0, 40.2),
            },
        ),
        "T2_HAND_CREW_20": CapabilityContract(
            equipment_class="T2_HAND_CREW_20",
            crew_size=20,
            travel_speed_m_s=1.11,
            max_traversable_slope_deg=40.0,
            max_fireline_intensity_kw_per_m=346.0,
            suppression_capacity_units=144.0,
            suppression_rate_units_per_min=0.42,
            suppression_effectiveness=1.0,
            effective_range_cells=0,
            refill_compatible=False,
            road_only=False,
            line_production_m_per_600s_by_fuel={
                "grass": 33.5,
                "brush": 23.5,
                "timber": 23.5,
                "chaparral": 23.5,
                "indirect": 14.1,
            },
            large_fire_derating_factor=0.75,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.020,
            fatigue_accumulation_per_600s_travel=0.010,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "FLANK_SUPPRESSION",
                "INDIRECT_CONTAINMENT",
                "HOLDING_MOP_UP",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200",
                "NWCG PMS 410-1",
                "NWCG PMS 461 (2:1 work/rest)",
                "Broyles (2011) 1151-1805-SDTDC",
                "Holmes & Calkin (2013) doi:10.1071/WF11098",
                "Campbell et al. (2017) doi:10.1071/WF17031",
            ),
            uncertainty_ranges={
                "crew_size": (10.0, 20.0),
                "travel_speed_m_s": (0.80, 1.25),
                "max_traversable_slope_deg": (35.0, 45.0),
                "max_fireline_intensity_kw_per_m": (250.0, 450.0),
                "large_fire_derating_factor": (0.14, 0.93),
                "suppression_rate_units_per_min": (0.15, 0.65),
                "suppression_capacity_units": (72.0, 216.0),
            },
        ),
        "TYPE_3_ENGINE": CapabilityContract(
            equipment_class="TYPE_3_ENGINE",
            crew_size=4,
            travel_speed_m_s=5.56,
            max_traversable_slope_deg=18.0,
            max_fireline_intensity_kw_per_m=1730.0,
            water_tank_capacity_litres=1892.7,
            remaining_water_litres=1892.7,
            pump_flow_lpm=567.8,
            sustainable_application_lpm=114.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            refill_rate_lpm=1135.6,
            refill_hookup_min=3.0,
            effective_range_cells=2,
            road_only=True,
            suppression_capacity_units=37.854,
            suppression_rate_units_per_min=2.28,
            suppression_effectiveness=1.0,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.015,
            fatigue_accumulation_per_600s_travel=0.005,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "ACTIVE_FRONT_SUPPRESSION",
                "FLANK_SUPPRESSION",
                "WUI_STRUCTURE_PROTECTION",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200",
                "NFPA 1906 / NFPA 1900",
                "NWCG PMS 461",
                "Byram (1959) / Andrews & Rothermel (1982)",
            ),
            uncertainty_ranges={
                "crew_size": (3.0, 5.0),
                "travel_speed_m_s": (3.5, 22.0),
                "max_traversable_slope_deg": (15.0, 22.0),
                "water_tank_capacity_litres": (1892.7, 2839.1),
                "sustainable_application_lpm": (57.0, 227.0),
                "litres_per_suppression_unit": (20.0, 100.0),
                "refill_rate_lpm": (380.0, 3785.0),
                "refill_hookup_min": (2.0, 5.0),
                "effective_range_cells": (1.0, 4.0),
                "max_fireline_intensity_kw_per_m": (1200.0, 2000.0),
                "suppression_rate_units_per_min": (1.14, 3.80),
            },
        ),
        "TYPE_6_BRUSH_ENGINE": CapabilityContract(
            equipment_class="TYPE_6_BRUSH_ENGINE",
            crew_size=2,
            travel_speed_m_s=8.33,
            max_traversable_slope_deg=22.0,
            max_fireline_intensity_kw_per_m=1730.0,
            water_tank_capacity_litres=567.8,
            remaining_water_litres=567.8,
            pump_flow_lpm=189.3,
            sustainable_application_lpm=57.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            refill_rate_lpm=757.1,
            refill_hookup_min=2.5,
            effective_range_cells=1,
            road_only=True,
            suppression_capacity_units=11.356,
            suppression_rate_units_per_min=1.14,
            suppression_effectiveness=1.0,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.015,
            fatigue_accumulation_per_600s_travel=0.005,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "ACTIVE_FRONT_SUPPRESSION",
                "FLANK_SUPPRESSION",
                "INITIAL_ATTACK_MOBILE",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200",
                "NFPA 1906",
                "NWCG PMS 461",
                "Byram (1959) / Andrews & Rothermel (1982)",
            ),
            uncertainty_ranges={
                "crew_size": (2.0, 3.0),
                "travel_speed_m_s": (5.5, 25.0),
                "max_traversable_slope_deg": (18.0, 26.0),
                "water_tank_capacity_litres": (567.8, 1135.6),
                "sustainable_application_lpm": (38.0, 114.0),
                "litres_per_suppression_unit": (20.0, 100.0),
                "refill_rate_lpm": (380.0, 1893.0),
                "refill_hookup_min": (2.0, 4.0),
                "effective_range_cells": (1.0, 2.0),
                "max_fireline_intensity_kw_per_m": (1200.0, 2000.0),
                "suppression_rate_units_per_min": (0.76, 2.28),
            },
        ),
        "SUPPORT_TENDER_S2": CapabilityContract(
            equipment_class="SUPPORT_TENDER_S2",
            crew_size=1,
            travel_speed_m_s=5.00,
            max_traversable_slope_deg=14.0,
            max_fireline_intensity_kw_per_m=None,
            water_tank_capacity_litres=9463.5,
            remaining_water_litres=9463.5,
            pump_flow_lpm=757.1,
            sustainable_application_lpm=None,
            litres_per_suppression_unit=None,
            refill_compatible=True,
            refill_rate_lpm=1577.0,
            refill_hookup_min=2.0,
            effective_range_cells=0,
            road_only=True,
            suppression_capacity_units=None,
            suppression_rate_units_per_min=None,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.010,
            fatigue_accumulation_per_600s_travel=0.005,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=("WATER_SHUTTLE_LOGISTICS",),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200 (Support Tender S2)",
                "NFPA 1906 / NFPA 1901",
                "NWCG PMS 461",
            ),
            uncertainty_ranges={
                "travel_speed_m_s": (4.5, 22.0),
                "max_traversable_slope_deg": (12.0, 16.0),
                "water_tank_capacity_litres": (3785.4, 15141.6),
                "refill_rate_lpm": (757.1, 3785.4),
                "refill_hookup_min": (1.5, 3.5),
            },
        ),
        "TACTICAL_TENDER_T1": CapabilityContract(
            equipment_class="TACTICAL_TENDER_T1",
            crew_size=2,
            travel_speed_m_s=5.56,
            max_traversable_slope_deg=18.0,
            max_fireline_intensity_kw_per_m=1730.0,
            water_tank_capacity_litres=7570.8,
            remaining_water_litres=7570.8,
            pump_flow_lpm=946.4,
            sustainable_application_lpm=114.0,
            litres_per_suppression_unit=50.0,
            refill_compatible=True,
            refill_rate_lpm=1135.6,
            refill_hookup_min=2.5,
            effective_range_cells=1,
            road_only=True,
            suppression_capacity_units=151.416,
            suppression_rate_units_per_min=2.28,
            suppression_effectiveness=1.0,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.015,
            fatigue_accumulation_per_600s_travel=0.005,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "WATER_SHUTTLE_LOGISTICS",
                "FLANK_SUPPRESSION",
                "ACTIVE_FRONT_SUPPRESSION",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200 (Tactical Tender T1)",
                "NFPA 1906",
                "NWCG PMS 461",
            ),
            uncertainty_ranges={
                "travel_speed_m_s": (4.5, 22.0),
                "max_traversable_slope_deg": (15.0, 20.0),
                "water_tank_capacity_litres": (3785.4, 7570.8),
                "sustainable_application_lpm": (57.0, 227.0),
                "litres_per_suppression_unit": (20.0, 100.0),
                "refill_rate_lpm": (757.1, 1892.7),
                "max_fireline_intensity_kw_per_m": (1200.0, 2000.0),
            },
        ),
        "WFM_SPECIALIST_8": CapabilityContract(
            equipment_class="WFM_SPECIALIST_8",
            crew_size=8,
            travel_speed_m_s=1.25,
            max_traversable_slope_deg=42.0,
            max_fireline_intensity_kw_per_m=346.0,
            suppression_capacity_units=90.0,
            suppression_rate_units_per_min=0.30,
            suppression_effectiveness=1.0,
            effective_range_cells=1,
            refill_compatible=False,
            road_only=False,
            line_production_m_per_600s_by_fuel={
                "grass": 22.8,
                "brush": 22.1,
                "timber": 14.1,
                "indirect": 10.0,
            },
            large_fire_derating_factor=0.75,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.020,
            fatigue_accumulation_per_600s_travel=0.010,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "STRATEGIC_CHOKEPOINT_DEFENSE",
                "FLANK_SUPPRESSION",
                "INDIRECT_CONTAINMENT",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200 (Wildland Fire Module)",
                "NWCG PMS 410-1",
                "NWCG PMS 461",
                "Campbell et al. (2017) doi:10.1071/WF17031",
            ),
            uncertainty_ranges={
                "crew_size": (7.0, 10.0),
                "travel_speed_m_s": (0.90, 1.35),
                "max_traversable_slope_deg": (35.0, 45.0),
                "max_fireline_intensity_kw_per_m": (250.0, 450.0),
                "suppression_rate_units_per_min": (0.12, 0.50),
                "suppression_capacity_units": (54.0, 144.0),
            },
        ),
        "DOZER_TYPE_2": CapabilityContract(
            equipment_class="DOZER_TYPE_2",
            crew_size=2,
            travel_speed_m_s=1.20,
            max_traversable_slope_deg=20.0,
            max_fireline_intensity_kw_per_m=1730.0,
            suppression_capacity_units=270.0,
            suppression_rate_units_per_min=1.50,
            suppression_effectiveness=1.0,
            effective_range_cells=0,
            refill_compatible=False,
            road_only=False,
            line_production_m_per_600s_by_fuel={
                "grass": 184.4,
                "brush": 92.2,
                "timber": 36.9,
            },
            large_fire_derating_factor=0.50,
            work_rest_ratio=2.0,
            max_shift_hours=16.0,
            fatigue_threshold_fraction=0.85,
            fatigue_accumulation_per_600s_work=0.015,
            fatigue_accumulation_per_600s_travel=0.005,
            recovery_rate_per_600s_rest=0.040,
            supported_task_categories=(
                "MECHANIZED_LINE_CONSTRUCTION",
                "FLANK_SUPPRESSION",
                "INDIRECT_CONTAINMENT",
            ),
            capability_provenance="LITERATURE_GROUNDED_PHASE10_UNCALIBRATED",
            calibration_status="UNCALIBRATED",
            source_citations=(
                "NWCG PMS 200 (Dozer Type 2)",
                "NWCG PMS 410-1",
                "Broyles (2011) 1151-1805-SDTDC",
                "Holmes & Calkin (2013) doi:10.1071/WF11098",
                "Byram (1959) / Andrews & Rothermel (1982)",
            ),
            uncertainty_ranges={
                "travel_speed_m_s": (0.80, 1.80),
                "max_traversable_slope_deg": (15.0, 25.0),
                "max_fireline_intensity_kw_per_m": (1200.0, 2000.0),
                "large_fire_derating_factor": (0.25, 1.00),
                "suppression_rate_units_per_min": (0.25, 3.50),
                "suppression_capacity_units": (180.0, 360.0),
            },
        ),
    }


def instantiate_phase10_resource_package(
    preset_id: str,
    *,
    resource_id: str,
    row: int,
    col: int,
    cooldown_minutes: float = 20.0,
) -> OperationalResourcePackage:
    """Instantiate an OperationalResourcePackage from a literature-backed Phase 10 preset."""
    profiles = build_default_phase10_capability_profiles()
    if preset_id not in profiles:
        raise KeyError(f"Unknown Phase 10 preset_id {preset_id!r}; expected one of {sorted(profiles)}.")
    cap = profiles[preset_id]
    cat_map = {
        "T1_IHC_CREW_20": ResourceCategory.GROUND_CREW,
        "T2_HAND_CREW_20": ResourceCategory.GROUND_CREW,
        "TYPE_3_ENGINE": ResourceCategory.FIRE_ENGINE,
        "TYPE_6_BRUSH_ENGINE": ResourceCategory.FIRE_ENGINE,
        "SUPPORT_TENDER_S2": ResourceCategory.WATER_TENDER,
        "TACTICAL_TENDER_T1": ResourceCategory.WATER_TENDER,
        "WFM_SPECIALIST_8": ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
        "DOZER_TYPE_2": ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
    }
    category = cat_map[preset_id]
    crew = CrewSpec(
        crew_id=f"crew_{resource_id}",
        personnel=(
            PersonnelSpec(
                personnel_id=f"pers_{resource_id}",
                headcount=cap.crew_size,
                qualification_categories=(preset_id,),
                fatigue_fraction=0.0,
            ),
        ),
        nominal_headcount=cap.crew_size,
        qualification_categories=(preset_id,),
        supported_task_categories=cap.supported_task_categories,
    )
    apparatus: ApparatusSpec | None = None
    if category in (ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER) or preset_id == "DOZER_TYPE_2":
        equip = (
            ("CRAWLER_BLADE",)
            if preset_id == "DOZER_TYPE_2"
            else ("PUMP", "HOSE_LINE", "WATER_TANK")
        )
        apparatus = ApparatusSpec(
            apparatus_id=f"app_{resource_id}",
            apparatus_type=preset_id,
            transport_capacity_personnel=max(int(cap.crew_size or 1), 1),
            suppression_equipment=equip,
            water_tank_capacity_litres=cap.water_tank_capacity_litres,
            remaining_water_litres=cap.remaining_water_litres,
            refill_compatible=cap.refill_compatible,
            equipment_class=cap.equipment_class,
            pump_flow_lpm=cap.pump_flow_lpm,
            sustainable_application_lpm=cap.sustainable_application_lpm,
            refill_rate_lpm=cap.refill_rate_lpm,
            refill_hookup_min=cap.refill_hookup_min,
            road_only=cap.road_only,
            calibration_status=cap.calibration_status,
            source_citations=cap.source_citations,
        )
    return OperationalResourcePackage(
        resource_id=resource_id,
        category=category,
        row=int(row),
        col=int(col),
        capabilities=cap,
        crew=crew,
        apparatus=apparatus,
        cooldown_minutes=float(cooldown_minutes),
        operating_profile_provenance=f"PHASE10_{preset_id}_UNCALIBRATED",
        calibration_status=cap.calibration_status,
        source_citations=cap.source_citations,
    )


__all__ = [
    "ApparatusSpec",
    "CapabilityContract",
    "CrewSpec",
    "InvalidResourceLifecycleError",
    "LEGAL_RESOURCE_LIFECYCLE_TRANSITIONS",
    "OperationalResourcePackage",
    "PersonnelSpec",
    "ResourceCapabilityProfile",
    "ResourceCatalogue",
    "ResourceCategory",
    "ResourceLifecycleState",
    "ResourceSpec",
    "build_default_phase10_capability_profiles",
    "instantiate_phase10_resource_package",
    "is_legal_resource_lifecycle_transition",
    "validate_resource_lifecycle_transition",
    "wrap_legacy_unit_spec",
]

"""Staging, resource depot, water source/extraction, and recovery contracts (Phase 6).

All contracts in this module are immutable configuration definitions. Mutable
runtime tracking (remaining depot stock, active mobilisation timers, bounded
water depletion, and recovery countdowns) lives inside cloned/frozen snapshots
managed by ``LogisticsRuntimeManager`` so checkpoints remain isolated and
deterministic.

Invariants enforced:
    - Depots hold explicit, finite ``ResourceCatalogue`` inventories; zero
      magical resource generation.
    - No resource, crew, apparatus, or personnel ID may reside in more than one
      depot or duplicate an existing incident-fleet unit.
    - ``WaterSource`` (the water body & finite reserve) is strictly separate
      from ``WaterAccessPoint`` (a reachable drafting/refill point with explicit
      apparatus compatibility and finite pumping rate).
    - Bounded vs assumed-inexhaustible water sources are tagged explicitly
      (never granting silent infinite water refills).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from fireline.contracts.grid import GridSpec
from fireline.contracts.resources import (
    OperationalResourcePackage,
    ResourceCatalogue,
    ResourceCategory,
)


class StagingStatus(str, Enum):
    """Operational availability of a staging depot, water source, or access point."""

    OPERATIONAL = "OPERATIONAL"
    LIMITED = "LIMITED"
    CLOSED = "CLOSED"
    DEPLETED = "DEPLETED"


class ResourceLocationKind(str, Enum):
    """Explicit physical location/commitment compartment of a tracked resource."""

    INCIDENT_BASE = "INCIDENT_BASE"
    STAGING_DEPOT = "STAGING_DEPOT"
    IN_TRANSIT_TO_INCIDENT = "IN_TRANSIT_TO_INCIDENT"
    AT_INCIDENT = "AT_INCIDENT"
    RETURNING_TO_DEPOT = "RETURNING_TO_DEPOT"
    IN_TRANSIT_TO_WATER = "IN_TRANSIT_TO_WATER"
    AT_WATER_ACCESS_POINT = "AT_WATER_ACCESS_POINT"


class RecoveryKind(str, Enum):
    """Distinct physical/operational causes of non-cooldown recovery or downtime."""

    VEHICLE_DOWNTIME = "VEHICLE_DOWNTIME"
    WATER_DEPLETION = "WATER_DEPLETION"
    CREW_RECOVERY = "CREW_RECOVERY"
    EQUIPMENT_MAINTENANCE = "EQUIPMENT_MAINTENANCE"
    OPERATIONAL_UNAVAILABILITY = "OPERATIONAL_UNAVAILABILITY"


@dataclass(frozen=True)
class RecoveryPolicyConfig:
    """Configured post-operation recovery or maintenance requirements (no guessed human physiology)."""

    recovery_kind: RecoveryKind = RecoveryKind.OPERATIONAL_UNAVAILABILITY
    recovery_duration_minutes: float = 20.0
    require_maintenance_clearance: bool = False
    require_fatigue_clearance: bool = False
    provenance_note: str = "CONFIGURED_OPERATIONAL_RECOVERY_POLICY"

    def __post_init__(self) -> None:
        if not isinstance(self.recovery_kind, RecoveryKind):
            object.__setattr__(self, "recovery_kind", RecoveryKind(str(self.recovery_kind)))
        dur = float(self.recovery_duration_minutes)
        if not math.isfinite(dur) or dur < 0.0:
            raise ValueError(
                f"RecoveryPolicyConfig.recovery_duration_minutes must be >= 0, got {dur}"
            )
        object.__setattr__(self, "recovery_duration_minutes", dur)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recovery_kind": self.recovery_kind.value,
            "recovery_duration_minutes": round(self.recovery_duration_minutes, 2),
            "require_maintenance_clearance": bool(self.require_maintenance_clearance),
            "require_fatigue_clearance": bool(self.require_fatigue_clearance),
            "provenance_note": self.provenance_note,
        }


@dataclass(frozen=True)
class ResourceDepot:
    """Configured finite staging location or depot holding staged reserve resources."""

    depot_id: str
    name: str
    row: int
    col: int
    inventory: ResourceCatalogue
    operational_status: StagingStatus = StagingStatus.OPERATIONAL
    mobilisation_delay_minutes: float = 10.0
    category_mobilisation_delays_min: Mapping[str, float] = field(default_factory=dict)
    max_concurrent_mobilisations: int | None = None
    provenance_note: str = "CONFIGURED_STAGING_DEPOT"

    def __post_init__(self) -> None:
        if not self.depot_id or not self.depot_id.strip():
            raise ValueError("ResourceDepot.depot_id must be non-empty.")
        if not self.name or not self.name.strip():
            raise ValueError("ResourceDepot.name must be non-empty.")
        if not isinstance(self.operational_status, StagingStatus):
            object.__setattr__(
                self, "operational_status", StagingStatus(str(self.operational_status))
            )
        delay = float(self.mobilisation_delay_minutes)
        if not math.isfinite(delay) or delay < 0.0:
            raise ValueError(
                f"ResourceDepot {self.depot_id!r}: mobilisation_delay_minutes must be >= 0, got {delay}"
            )
        object.__setattr__(self, "mobilisation_delay_minutes", delay)

        clean_cat_delays: dict[str, float] = {}
        for k, v in self.category_mobilisation_delays_min.items():
            dv = float(v)
            if not math.isfinite(dv) or dv < 0.0:
                raise ValueError(
                    f"ResourceDepot {self.depot_id!r}: category delay for {k!r} must be >= 0, got {v}"
                )
            clean_cat_delays[str(k)] = dv
        object.__setattr__(
            self,
            "category_mobilisation_delays_min",
            MappingProxyType(dict(sorted(clean_cat_delays.items()))),
        )
        if self.max_concurrent_mobilisations is not None:
            if (
                isinstance(self.max_concurrent_mobilisations, bool)
                or int(self.max_concurrent_mobilisations) <= 0
            ):
                raise ValueError(
                    f"ResourceDepot {self.depot_id!r}: max_concurrent_mobilisations must be int > 0 or None."
                )
            object.__setattr__(
                self, "max_concurrent_mobilisations", int(self.max_concurrent_mobilisations)
            )

    def mobilisation_delay_for(self, category: ResourceCategory | str) -> float:
        key = category.value if isinstance(category, ResourceCategory) else str(category)
        return float(self.category_mobilisation_delays_min.get(key, self.mobilisation_delay_minutes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "depot_id": self.depot_id,
            "name": self.name,
            "row": int(self.row),
            "col": int(self.col),
            "operational_status": self.operational_status.value,
            "mobilisation_delay_minutes": round(self.mobilisation_delay_minutes, 2),
            "category_mobilisation_delays_min": dict(self.category_mobilisation_delays_min),
            "max_concurrent_mobilisations": self.max_concurrent_mobilisations,
            "inventory": self.inventory.summary_dict(),
            "resource_ids": [p.resource_id for p in self.inventory.packages],
            "provenance_note": self.provenance_note,
        }


# Clear alias per prompt naming
StagingLocation = ResourceDepot


@dataclass(frozen=True)
class WaterSource:
    """Physical water body / reservoir inventory (separate from extraction points)."""

    source_id: str
    name: str
    water_cells: tuple[tuple[int, int], ...] = ()
    available_water_litres: float | None = None
    is_assumed_inexhaustible: bool = False
    operational_status: StagingStatus = StagingStatus.OPERATIONAL
    source_type: str = "LAKE_OR_RESERVOIR"
    provenance_note: str = "CONFIGURED_WATER_SOURCE"

    def __post_init__(self) -> None:
        if not self.source_id or not self.source_id.strip():
            raise ValueError("WaterSource.source_id must be non-empty.")
        if not self.name or not self.name.strip():
            raise ValueError("WaterSource.name must be non-empty.")
        if not isinstance(self.operational_status, StagingStatus):
            object.__setattr__(
                self, "operational_status", StagingStatus(str(self.operational_status))
            )
        cells = tuple((int(r), int(c)) for r, c in self.water_cells)
        object.__setattr__(self, "water_cells", cells)

        if self.is_assumed_inexhaustible:
            if self.available_water_litres is not None:
                avail_f = float(self.available_water_litres)
                if not math.isfinite(avail_f) or avail_f < 0.0:
                    raise ValueError(
                        f"WaterSource {self.source_id!r}: available_water_litres must be >= 0, got {avail_f}"
                    )
                object.__setattr__(self, "available_water_litres", avail_f)
        else:
            if self.available_water_litres is None:
                raise ValueError(
                    f"WaterSource {self.source_id!r}: finite available_water_litres is required "
                    "unless is_assumed_inexhaustible=True explicitly."
                )
            avail_f = float(self.available_water_litres)
            if not math.isfinite(avail_f) or avail_f < 0.0:
                raise ValueError(
                    f"WaterSource {self.source_id!r}: available_water_litres must be >= 0, got {avail_f}"
                )
            object.__setattr__(self, "available_water_litres", avail_f)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "name": self.name,
            "water_cell_count": len(self.water_cells),
            "available_water_litres": (
                round(self.available_water_litres, 1)
                if self.available_water_litres is not None
                else None
            ),
            "is_assumed_inexhaustible": self.is_assumed_inexhaustible,
            "operational_status": self.operational_status.value,
            "source_type": self.source_type,
            "provenance_note": self.provenance_note,
        }


@dataclass(frozen=True)
class WaterAccessPoint:
    """Reachable physical drafting/extraction/hydrant point linked to one WaterSource."""

    access_id: str
    source_id: str
    row: int
    col: int
    extraction_rate_litres_per_min: float
    permitted_apparatus_types: tuple[str, ...] = ()
    requires_pump: bool = True
    require_road_access: bool = False
    operational_status: StagingStatus = StagingStatus.OPERATIONAL
    restriction_note: str = ""

    def __post_init__(self) -> None:
        if not self.access_id or not self.access_id.strip():
            raise ValueError("WaterAccessPoint.access_id must be non-empty.")
        if not self.source_id or not self.source_id.strip():
            raise ValueError("WaterAccessPoint.source_id must be non-empty.")
        rate = float(self.extraction_rate_litres_per_min)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError(
                f"WaterAccessPoint {self.access_id!r}: extraction_rate_litres_per_min must be > 0, got {rate}"
            )
        object.__setattr__(self, "extraction_rate_litres_per_min", rate)
        object.__setattr__(
            self,
            "permitted_apparatus_types",
            tuple(str(t).strip() for t in self.permitted_apparatus_types if str(t).strip()),
        )
        if not isinstance(self.operational_status, StagingStatus):
            object.__setattr__(
                self, "operational_status", StagingStatus(str(self.operational_status))
            )

    def supports_package(self, pkg: OperationalResourcePackage) -> tuple[bool, str]:
        """Verify apparatus, refill compatibility, and operational permissions (never grants silent access)."""
        if self.operational_status != StagingStatus.OPERATIONAL:
            return False, f"ACCESS_POINT_{self.operational_status.value}"
        if pkg.apparatus is None:
            return False, "NO_APPARATUS_FOR_WATER_REFILL"
        if pkg.water_tank_capacity_litres is None:
            return False, "NO_CONFIGURED_WATER_TANK"
        if pkg.capabilities.refill_compatible is not True:
            return False, "APPARATUS_NOT_REFILL_COMPATIBLE"
        if self.permitted_apparatus_types and (
            pkg.apparatus.apparatus_type not in self.permitted_apparatus_types
        ):
            return (
                False,
                f"APPARATUS_TYPE_INCOMPATIBLE({pkg.apparatus.apparatus_type})",
            )
        if self.requires_pump:
            eq_upper = {e.upper() for e in pkg.apparatus.suppression_equipment}
            has_pump_tag = any("PUMP" in e or "HOSE" in e or "DRAFT" in e or "TANK" in e for e in eq_upper)
            if not has_pump_tag and pkg.category not in (
                ResourceCategory.FIRE_ENGINE,
                ResourceCategory.WATER_TENDER,
            ):
                return False, "NO_PUMP_OR_DRAFTING_EQUIPMENT"
        return True, "COMPATIBLE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "access_id": self.access_id,
            "source_id": self.source_id,
            "row": int(self.row),
            "col": int(self.col),
            "extraction_rate_litres_per_min": round(self.extraction_rate_litres_per_min, 2),
            "permitted_apparatus_types": list(self.permitted_apparatus_types),
            "requires_pump": self.requires_pump,
            "require_road_access": self.require_road_access,
            "operational_status": self.operational_status.value,
            "restriction_note": self.restriction_note,
        }


@dataclass(frozen=True)
class LogisticsNetworkConfig:
    """Validated bundle of configured depots, water sources, extraction points, and recovery rules."""

    depots: tuple[ResourceDepot, ...] = ()
    water_sources: tuple[WaterSource, ...] = ()
    water_access_points: tuple[WaterAccessPoint, ...] = ()
    road_layer_name: str | None = None
    recovery_policies: Mapping[str, RecoveryPolicyConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        depots_sorted = tuple(sorted(self.depots, key=lambda d: d.depot_id))
        sources_sorted = tuple(sorted(self.water_sources, key=lambda s: s.source_id))
        access_sorted = tuple(sorted(self.water_access_points, key=lambda a: a.access_id))

        seen_depots: set[str] = set()
        seen_rids: set[str] = set()
        seen_cids: set[str] = set()
        seen_aids: set[str] = set()
        seen_pids: set[str] = set()

        for d in depots_sorted:
            if d.depot_id in seen_depots:
                raise ValueError(f"Duplicate depot_id in LogisticsNetworkConfig: {d.depot_id!r}")
            seen_depots.add(d.depot_id)
            for pkg in d.inventory.packages:
                if pkg.resource_id in seen_rids:
                    raise ValueError(
                        f"Resource {pkg.resource_id!r} appears in multiple depots (duplicate location forbidden)."
                    )
                seen_rids.add(pkg.resource_id)
                if pkg.crew is not None:
                    if pkg.crew.crew_id in seen_cids:
                        raise ValueError(
                            f"Crew {pkg.crew.crew_id!r} assigned across multiple depots."
                        )
                    seen_cids.add(pkg.crew.crew_id)
                if pkg.apparatus is not None:
                    if pkg.apparatus.apparatus_id in seen_aids:
                        raise ValueError(
                            f"Apparatus {pkg.apparatus.apparatus_id!r} assigned across multiple depots."
                        )
                    seen_aids.add(pkg.apparatus.apparatus_id)
                for pid in pkg.personnel_ids:
                    if pid in seen_pids:
                        raise ValueError(
                            f"Personnel {pid!r} assigned across multiple depots."
                        )
                    seen_pids.add(pid)

        seen_sources: set[str] = set()
        for src in sources_sorted:
            if src.source_id in seen_sources:
                raise ValueError(f"Duplicate WaterSource source_id: {src.source_id!r}")
            seen_sources.add(src.source_id)

        seen_access: set[str] = set()
        for ap in access_sorted:
            if ap.access_id in seen_access:
                raise ValueError(f"Duplicate WaterAccessPoint access_id: {ap.access_id!r}")
            if ap.source_id not in seen_sources:
                raise ValueError(
                    f"WaterAccessPoint {ap.access_id!r} references unknown WaterSource {ap.source_id!r}."
                )
            seen_access.add(ap.access_id)

        object.__setattr__(self, "depots", depots_sorted)
        object.__setattr__(self, "water_sources", sources_sorted)
        object.__setattr__(self, "water_access_points", access_sorted)
        object.__setattr__(
            self,
            "recovery_policies",
            MappingProxyType(dict(sorted(self.recovery_policies.items()))),
        )

    def validate_for_grid_and_fleet(
        self,
        grid: GridSpec,
        incident_units: tuple[Any, ...],
        *,
        available_layers: Mapping[str, Any] | None = None,
    ) -> None:
        """Verify coordinates in bounds, optional road layer presence, and zero fleet/depot ID overlap."""
        incident_ids = {getattr(u, "unit_id", None) for u in incident_units}
        for d in self.depots:
            if not grid.in_bounds(d.row, d.col):
                raise ValueError(
                    f"Depot {d.depot_id!r} location {(d.row, d.col)} outside grid {grid.shape}."
                )
            for pkg in d.inventory.packages:
                if pkg.resource_id in incident_ids:
                    raise ValueError(
                        f"Resource {pkg.resource_id!r} exists in both incident units and depot {d.depot_id!r}."
                    )
        for src in self.water_sources:
            for wr, wc in src.water_cells:
                if not grid.in_bounds(wr, wc):
                    raise ValueError(
                        f"WaterSource {src.source_id!r} water cell {(wr, wc)} outside grid {grid.shape}."
                    )
        for ap in self.water_access_points:
            if not grid.in_bounds(ap.row, ap.col):
                raise ValueError(
                    f"WaterAccessPoint {ap.access_id!r} location {(ap.row, ap.col)} outside grid {grid.shape}."
                )
        if self.road_layer_name is not None:
            if available_layers is None or self.road_layer_name not in available_layers:
                raise ValueError(
                    f"Configured road_layer_name={self.road_layer_name!r} is missing from dataset layers (no silent road fabrication)."
                )

    def depot_by_id(self, depot_id: str) -> ResourceDepot:
        for d in self.depots:
            if d.depot_id == depot_id:
                return d
        raise KeyError(f"Unknown depot_id: {depot_id!r}")

    def water_source_by_id(self, source_id: str) -> WaterSource:
        for s in self.water_sources:
            if s.source_id == source_id:
                return s
        raise KeyError(f"Unknown water source_id: {source_id!r}")

    def access_points_for_source(self, source_id: str) -> tuple[WaterAccessPoint, ...]:
        return tuple(a for a in self.water_access_points if a.source_id == source_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "depots": [d.to_dict() for d in self.depots],
            "water_sources": [s.to_dict() for s in self.water_sources],
            "water_access_points": [a.to_dict() for a in self.water_access_points],
            "road_layer_name": self.road_layer_name,
            "recovery_policies": {k: v.to_dict() for k, v in self.recovery_policies.items()},
        }


__all__ = [
    "LogisticsNetworkConfig",
    "RecoveryKind",
    "RecoveryPolicyConfig",
    "ResourceDepot",
    "ResourceLocationKind",
    "StagingLocation",
    "StagingStatus",
    "WaterAccessPoint",
    "WaterSource",
]

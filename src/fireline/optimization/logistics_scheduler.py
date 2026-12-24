"""Bounded resource-logistics scheduler for mobilisation, replenishment & incoming waits (Phase 6).

Determines in bounded O(|D| * |S_staged| + |T_nec| * |R_cand|):
    - Which staged depot resources should be mobilised (respecting bays, water
      barriers, corners, slopes, capabilities & task deadlines).
    - Which active/mobilising units should be cancelled if no longer needed.
    - Which tank-depleted calibrated units should be routed to compatible
      WaterAccessPoints (and exact fill duration / source availability).
    - Forecast arrival timeline & bounded wait-vs-immediate-dispatch advisories
      feeding Phase 4 dynamic demand estimation and rolling-horizon decisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fireline.agents.contracts import AgentRuntimeState, MovementConstraints
from fireline.agents.logistics import (
    LogisticsRuntimeManager,
    ResourceLogisticsRecord,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.logistics import ResourceLocationKind, StagingStatus
from fireline.contracts.units import ResourceLifecycleState
from fireline.optimization.resource_demand import (
    OperationalTaskSpec,
    ResourceDemandAssessment,
)
from fireline.simulation.state import CellState, SimulationState

_EPS = 1e-9


@dataclass(frozen=True)
class LogisticsSchedulerConfig:
    """Bounded operational limits for logistics scheduling."""

    max_mobilisations_per_decision: int = 8
    max_refills_per_decision: int = 8
    planning_horizon_minutes: float = 180.0
    wait_advantage_margin_cells: float = 0.75
    cancel_idle_incoming_when_no_fire: bool = True

    def __post_init__(self) -> None:
        if self.max_mobilisations_per_decision < 0:
            raise ValueError("max_mobilisations_per_decision must be >= 0")
        if self.max_refills_per_decision < 0:
            raise ValueError("max_refills_per_decision must be >= 0")
        if not math.isfinite(self.planning_horizon_minutes) or self.planning_horizon_minutes <= 0.0:
            raise ValueError("planning_horizon_minutes must be > 0")


@dataclass(frozen=True)
class MobilisationCandidateDecision:
    resource_id: str
    depot_id: str
    destination_cell: tuple[int, int]
    task_id: str
    mobilisation_delay_min: float
    travel_eta_minutes: float
    total_eta_minutes: float
    expected_spread_prevented_cells: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "depot_id": self.depot_id,
            "destination_cell": list(self.destination_cell),
            "task_id": self.task_id,
            "mobilisation_delay_min": round(self.mobilisation_delay_min, 2),
            "travel_eta_minutes": round(self.travel_eta_minutes, 2),
            "total_eta_minutes": round(self.total_eta_minutes, 2),
            "expected_spread_prevented_cells": round(self.expected_spread_prevented_cells, 3),
        }


@dataclass(frozen=True)
class RefillPlanDecision:
    resource_id: str
    access_id: str
    source_id: str
    travel_eta_minutes: float
    fill_duration_minutes: float
    refill_litres: float
    total_return_minutes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "access_id": self.access_id,
            "source_id": self.source_id,
            "travel_eta_minutes": round(self.travel_eta_minutes, 2),
            "fill_duration_minutes": round(self.fill_duration_minutes, 2),
            "refill_litres": round(self.refill_litres, 1),
            "total_return_minutes": round(self.total_return_minutes, 2),
        }


@dataclass(frozen=True)
class WaitVsImmediateAdvisory:
    task_id: str
    fire_cell: tuple[int, int]
    incoming_resource_id: str
    incoming_eta_rel_min: float
    immediate_unit_id: str | None
    recommend_wait: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fire_cell": list(self.fire_cell),
            "incoming_resource_id": self.incoming_resource_id,
            "incoming_eta_rel_min": round(self.incoming_eta_rel_min, 2),
            "immediate_unit_id": self.immediate_unit_id,
            "recommend_wait": self.recommend_wait,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class LogisticsSchedulePlan:
    """Deterministic bounded logistics recommendation & execution plan."""

    step: int
    elapsed_minutes: float
    mobilisations: tuple[MobilisationCandidateDecision, ...] = ()
    cancellations: tuple[str, ...] = ()
    refills: tuple[RefillPlanDecision, ...] = ()
    wait_advisories: tuple[WaitVsImmediateAdvisory, ...] = ()
    rejected_candidates: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "elapsed_minutes": round(self.elapsed_minutes, 2),
            "mobilisations": [m.to_dict() for m in self.mobilisations],
            "cancellations": list(self.cancellations),
            "refills": [r.to_dict() for r in self.refills],
            "wait_advisories": [w.to_dict() for w in self.wait_advisories],
            "rejected_candidates": [
                {"resource_id": rid, "reason": rsn} for rid, rsn in self.rejected_candidates
            ],
        }


def _find_nearest_engagement_neighbor(
    fc: tuple[int, int],
    dataset: FirelineDataset,
    active_fire_mask: np.ndarray,
    constraints: MovementConstraints,
    manager: LogisticsRuntimeManager,
) -> tuple[int, int]:
    from fireline.agents.targets import find_engagement_cells
    from fireline.agents.traversability import build_traversability_grid

    trav = build_traversability_grid(
        dataset,
        unit_constraints=constraints,
        policy=manager.traversability_policy,
        active_fire_mask=active_fire_mask,
    )
    engs = find_engagement_cells(
        fc,
        trav,
        dataset.grid,
        engagement_range_cells=1,
        allow_direct_target_cell_fallback=True,
    )
    if engs:
        return engs[0][0]
    return fc


def schedule_logistics_actions(
    manager: LogisticsRuntimeManager,
    demand: ResourceDemandAssessment,
    *,
    sim_state: SimulationState,
    dataset: FirelineDataset,
    incident_states: dict[str, AgentRuntimeState],
    step: int,
    elapsed_minutes: float,
    config: LogisticsSchedulerConfig | None = None,
    execute_actions: bool = False,
) -> LogisticsSchedulePlan:
    """Compute bounded depot mobilisation, refill, cancellation, and wait-vs-dispatch plan."""
    cfg = config or LogisticsSchedulerConfig()
    active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
    necessary = sorted(
        (t for t in demand.tasks if t.operationally_necessary),
        key=lambda t: (-t.priority_score, -t.expected_spread_prevented_cells, t.fire_cell),
    )

    # 1. Cancellations when fire is gone or incoming route misses every deadline
    cancellations: list[str] = []
    if cfg.cancel_idle_incoming_when_no_fire and demand.active_burning_cells_count == 0:
        for rid in sorted(manager.records):
            rec = manager.records[rid]
            if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                cancellations.append(rid)

    # 2. Bounded mobilisation selection for uncovered shortfall/unmet tasks
    mobilisations: list[MobilisationCandidateDecision] = []
    rejected: list[tuple[str, str]] = []
    covered_cells = {a.fire_cell for a in demand.optimal_recommended_deployment}
    unserved_tasks: list[OperationalTaskSpec] = [
        t for t in necessary if t.fire_cell not in covered_cells
    ]
    # Also allow backup mobilisation if shortfall_abstract_units > 0
    if (unserved_tasks or demand.shortfall.shortfall_abstract_units > 0) and necessary:
        staged_avail = [
            rec
            for rec in sorted(manager.records.values(), key=lambda r: r.resource_id)
            if rec.location_kind == ResourceLocationKind.STAGING_DEPOT
            and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
            and rec.depot_id is not None
        ]
        candidate_targets = unserved_tasks if unserved_tasks else necessary
        ranked_mobs: list[tuple[float, float, MobilisationCandidateDecision]] = []
        used_mob_rids: set[str] = set()
        used_mob_tasks: set[tuple[int, int]] = set()
        depot_bay_used: dict[str, int] = {}
        for rec in manager.records.values():
            if (
                rec.depot_id is not None
                and rec.lifecycle_state == ResourceLifecycleState.MOBILISING
            ):
                depot_bay_used[rec.depot_id] = depot_bay_used.get(rec.depot_id, 0) + 1

        for rec in staged_avail:
            assert rec.depot_id is not None
            depot = manager.network.depot_by_id(rec.depot_id)
            if depot.operational_status != StagingStatus.OPERATIONAL:
                rejected.append((rec.resource_id, f"DEPOT_{depot.operational_status.value}"))
                continue
            caps = rec.package.capabilities
            if caps.travel_speed_m_s is None:
                rejected.append((rec.resource_id, "UNKNOWN_TRAVEL_SPEED"))
                continue
            cons = MovementConstraints(
                allow_water_traversal=bool(caps.allow_water_traversal),
                max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
                allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
            )
            delay_min = depot.mobilisation_delay_for(rec.package.category)
            best_for_rec: tuple[float, float, MobilisationCandidateDecision] | None = None
            last_fail = "NO_COMPATIBLE_REACHABLE_TASK"

            for t in candidate_targets[:12]:  # bounded lookahead target set
                if (
                    rec.package.supported_task_categories
                    and t.category.value not in rec.package.supported_task_categories
                ):
                    last_fail = "TASK_CATEGORY_UNSUPPORTED"
                    continue
                if (
                    caps.max_fireline_intensity_kw_per_m is not None
                    and t.fireline_intensity_kw_per_m > float(caps.max_fireline_intensity_kw_per_m)
                ):
                    last_fail = "INTENSITY_EXCEEDS_CAPABILITY"
                    continue
                dst = _find_nearest_engagement_neighbor(
                    t.fire_cell, dataset, active_fire_mask, cons, manager
                )
                rt = manager.route_cache.find_route(
                    start=rec.current_position,
                    goal=dst,
                    dataset=dataset,
                    constraints=cons,
                    policy=manager.traversability_policy,
                    travel_speed_m_s=float(caps.travel_speed_m_s),
                    active_fire_mask=active_fire_mask,
                )
                if rt is None:
                    last_fail = "ROUTE_BLOCKED_BY_WATER_OR_TERRAIN"
                    continue
                tot_eta = delay_min + rt.estimated_travel_minutes
                if tot_eta > cfg.planning_horizon_minutes:
                    last_fail = "ETA_EXCEEDS_PLANNING_HORIZON"
                    continue
                score = (t.expected_spread_prevented_cells + 0.3 * t.priority_score) / (
                    1.0 + 0.05 * tot_eta
                )
                dec = MobilisationCandidateDecision(
                    resource_id=rec.resource_id,
                    depot_id=depot.depot_id,
                    destination_cell=dst,
                    task_id=t.task_id,
                    mobilisation_delay_min=delay_min,
                    travel_eta_minutes=rt.estimated_travel_minutes,
                    total_eta_minutes=tot_eta,
                    expected_spread_prevented_cells=t.expected_spread_prevented_cells,
                )
                if best_for_rec is None or score > best_for_rec[0]:
                    best_for_rec = (score, -tot_eta, dec)

            if best_for_rec is not None:
                ranked_mobs.append(best_for_rec)
            else:
                rejected.append((rec.resource_id, last_fail))

        ranked_mobs.sort(key=lambda item: (-item[0], -item[1], item[2].resource_id))
        for _, _, dec in ranked_mobs:
            if len(mobilisations) >= cfg.max_mobilisations_per_decision:
                break
            depot = manager.network.depot_by_id(dec.depot_id)
            cur_bays = depot_bay_used.get(dec.depot_id, 0)
            if (
                depot.max_concurrent_mobilisations is not None
                and cur_bays >= depot.max_concurrent_mobilisations
            ):
                rejected.append((dec.resource_id, "DEPOT_MOBILISATION_BAY_FULL"))
                continue
            if dec.resource_id in used_mob_rids or dec.destination_cell in used_mob_tasks:
                continue
            mobilisations.append(dec)
            used_mob_rids.add(dec.resource_id)
            used_mob_tasks.add(dec.destination_cell)
            depot_bay_used[dec.depot_id] = cur_bays + 1

    # 3. Refill planning for tank-depleted calibrated incident units
    refills: list[RefillPlanDecision] = []
    if manager.network.water_access_points:
        depleted_units = [
            u
            for uid, u in sorted(incident_states.items())
            if u.water_tank_capacity_litres is not None
            and u.remaining_water_litres is not None
            and u.remaining_water_litres <= 1e-6
            and u.spec.as_resource_package().capabilities.refill_compatible is True
            and manager.records.get(uid) is not None
            and manager.records[uid].lifecycle_state == ResourceLifecycleState.AVAILABLE
        ]
        for u in depleted_units[: cfg.max_refills_per_decision]:
            pkg = u.spec.as_resource_package()
            deficit = float(u.water_tank_capacity_litres or 0.0) - float(u.remaining_water_litres or 0.0)
            best_rf: tuple[float, RefillPlanDecision] | None = None
            last_rf_err = "NO_COMPATIBLE_WATER_ACCESS"
            for ap in manager.network.water_access_points:
                ok_pkg, rsn_pkg = ap.supports_package(pkg)
                if not ok_pkg:
                    last_rf_err = rsn_pkg
                    continue
                src = manager.water_sources.get(ap.source_id)
                if src is None or src.operational_status != StagingStatus.OPERATIONAL:
                    last_rf_err = "WATER_SOURCE_UNAVAILABLE"
                    continue
                if not src.is_assumed_inexhaustible and (
                    src.available_water_litres is None or src.available_water_litres <= _EPS
                ):
                    last_rf_err = "WATER_SOURCE_DEPLETED"
                    continue
                rt = manager.route_cache.find_route(
                    start=u.position,
                    goal=(ap.row, ap.col),
                    dataset=dataset,
                    constraints=u.movement_constraints,
                    policy=manager.traversability_policy,
                    travel_speed_m_s=float(u.travel_speed_m_s),
                    active_fire_mask=active_fire_mask,
                )
                if rt is None:
                    last_rf_err = "WATER_ACCESS_UNREACHABLE"
                    continue
                fill_q = (
                    deficit
                    if src.is_assumed_inexhaustible
                    else min(deficit, float(src.available_water_litres or 0.0))
                )
                fill_d = fill_q / float(ap.extraction_rate_litres_per_min)
                tot_r = rt.estimated_travel_minutes + fill_d
                rf_dec = RefillPlanDecision(
                    resource_id=u.unit_id,
                    access_id=ap.access_id,
                    source_id=ap.source_id,
                    travel_eta_minutes=rt.estimated_travel_minutes,
                    fill_duration_minutes=fill_d,
                    refill_litres=fill_q,
                    total_return_minutes=tot_r,
                )
                if best_rf is None or tot_r < best_rf[0]:
                    best_rf = (tot_r, rf_dec)
            if best_rf is not None:
                refills.append(best_rf[1])
            else:
                rejected.append((u.unit_id, last_rf_err))

    # 4. Wait-vs-immediate-dispatch comparison for incoming transit units
    wait_advisories: list[WaitVsImmediateAdvisory] = []
    incoming = [
        r
        for r in manager.records.values()
        if r.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
        and r.eta_minutes is not None
    ]
    rec_by_cell = {a.fire_cell: a for a in demand.optimal_recommended_deployment}
    for inc in sorted(incoming, key=lambda r: float(r.eta_minutes or 0.0)):
        rel_eta = max(0.0, float(inc.eta_minutes or elapsed_minutes) - float(elapsed_minutes))
        if rel_eta > cfg.planning_horizon_minutes:
            continue
        inc_eff = float(inc.package.capabilities.suppression_effectiveness or 1.0)
        for t in necessary[:8]:
            imm = rec_by_cell.get(t.fire_cell)
            imm_id = imm.unit_id if imm is not None else None
            imm_eta = imm.eta_minutes if imm is not None else math.inf
            # Recommend wait when incoming unit has meaningfully higher effectiveness and arrives before
            # immediate weak unit OR within quick delta without losing burnout window.
            should_wait = False
            rsn = "IMMEDIATE_DISPATCH_PREFERRED"
            if imm is not None:
                imm_u = incident_states.get(imm.unit_id)
                imm_eff = float(imm_u.suppression_effectiveness) if imm_u is not None else 1.0
                if (
                    inc_eff > imm_eff + 0.15
                    and rel_eta <= imm_eta + 5.0
                    and (t.time_to_burnout_minutes is None or rel_eta + 5.0 <= t.time_to_burnout_minutes)
                ):
                    should_wait = True
                    rsn = (
                        f"WAIT_FOR_HIGHER_EFFECTIVENESS_INCOMING({inc.resource_id} "
                        f"eff={inc_eff:.2f} > {imm.unit_id} eff={imm_eff:.2f}, eta={rel_eta:.1f}m)"
                    )
            elif t.time_to_burnout_minutes is None or rel_eta <= t.time_to_burnout_minutes:
                should_wait = True
                rsn = f"INCOMING_ARRIVES_IN_{rel_eta:.1f}_MIN"
            wait_advisories.append(
                WaitVsImmediateAdvisory(
                    task_id=t.task_id,
                    fire_cell=t.fire_cell,
                    incoming_resource_id=inc.resource_id,
                    incoming_eta_rel_min=rel_eta,
                    immediate_unit_id=imm_id,
                    recommend_wait=should_wait,
                    rationale=rsn,
                )
            )
            break

    # Execute mutations strictly if requested (never inside read-only forecast queries)
    if execute_actions:
        for rid in cancellations:
            manager.cancel_mobilisation(rid, step=step, elapsed_minutes=elapsed_minutes)
        for m in mobilisations:
            manager.request_mobilisation(
                m.resource_id,
                m.destination_cell,
                sim_state=sim_state,
                step=step,
                elapsed_minutes=elapsed_minutes,
                incident_states=incident_states,
            )
        for rf in refills:
            manager.request_water_refill(
                rf.resource_id,
                sim_state=sim_state,
                incident_states=incident_states,
                step=step,
                elapsed_minutes=elapsed_minutes,
                access_id=rf.access_id,
            )

    return LogisticsSchedulePlan(
        step=int(step),
        elapsed_minutes=float(elapsed_minutes),
        mobilisations=tuple(mobilisations),
        cancellations=tuple(cancellations),
        refills=tuple(refills),
        wait_advisories=tuple(wait_advisories),
        rejected_candidates=tuple(rejected),
    )


__all__ = [
    "LogisticsSchedulePlan",
    "LogisticsSchedulerConfig",
    "MobilisationCandidateDecision",
    "RefillPlanDecision",
    "WaitVsImmediateAdvisory",
    "schedule_logistics_actions",
]

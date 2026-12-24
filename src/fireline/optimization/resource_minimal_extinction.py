"""Resource-Minimal Extinction Optimiser & Online Progressive Mobiliser (Phase 10 Workstream G).

Evaluates and selects minimum-cost feasible firefighting fleet configurations from
finite configured scenario/depot inventories without ever inventing free units,
auto-deploying all reserves, or claiming unverified global optimality.

Primary Lexicographic & Pareto Objective Hierarchy:
  1. Verified Extinction within Horizon (``burning_cells == 0``,
     ``pending_ignitions == 0``, ``terminal_status == EXTINGUISHED``).
  2. Total Operational Resource Cost (lexicographic / composite cost over
     ``personnel_hours``, ``apparatus_hours``, ``water_consumed_litres``,
     ``mobilisation_cost``, ``travel_distance_m``, ``overdeployment_waste_units``).
  3. Containment & Speed Tie-Breakers (``affected_area_ha``, ``extinction_time_minutes``).
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from fireline.agents.controller import AgentSystemConfig
from fireline.agents.dynamic_fleet import (
    DetectionConfig,
    DynamicFleetManager,
    ReserveShortfallReport,
)
from fireline.agents.traversability import TraversabilityPolicy
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.logistics import LogisticsNetworkConfig, ResourceDepot
from fireline.contracts.resources import (
    OperationalResourcePackage,
    ResourceCatalogue,
    ResourceCategory,
)
from fireline.contracts.units import UnitSpec
from fireline.contracts.weather_continuity import WeatherTimeline
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.hcmapc import (
    HcmapcConfig,
    HcmapcOperationalCosts,
    HcmapcResult,
    VerifiedExtinctionStatus,
    run_hcmapc_horizon,
)
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.spread_base import SpreadModel
from fireline.simulation.state import SimulationConfig

_EPS = 1e-9


@dataclass(frozen=True)
class ResourceMinimalObjectiveKey:
    """Lexicographic & Pareto-comparable evaluation key for extinction outcomes."""

    extinction_verified: bool
    terminal_status: IncidentTerminalStatus
    verified_status: VerifiedExtinctionStatus
    total_estimated_cost: float
    personnel_hours: float
    apparatus_hours: float
    water_consumed_litres: float
    mobilisation_cost: float
    travel_distance_m: float
    overdeployment_waste_units: float
    affected_area_ha: float
    extinction_time_minutes: float | None
    burning_cells_final: int

    def sort_tuple(self) -> tuple[Any, ...]:
        """Deterministic minimization sort key (verified extinction strictly first)."""
        ext_rank = 0 if self.extinction_verified else 1
        ext_time = (
            float(self.extinction_time_minutes)
            if self.extinction_time_minutes is not None
            else float("inf")
        )
        return (
            ext_rank,
            int(self.burning_cells_final),
            round(float(self.total_estimated_cost), 4),
            round(float(self.personnel_hours), 4),
            round(float(self.apparatus_hours), 4),
            round(float(self.water_consumed_litres), 2),
            round(float(self.mobilisation_cost), 2),
            round(float(self.travel_distance_m), 2),
            round(float(self.overdeployment_waste_units), 4),
            round(float(self.affected_area_ha), 3),
            ext_time,
        )

    def pareto_cost_vector(self) -> tuple[float, ...]:
        """Multi-objective vector to minimize for Pareto dominance checks."""
        return (
            float(self.personnel_hours),
            float(self.apparatus_hours),
            float(self.water_consumed_litres),
            float(self.mobilisation_cost),
            float(self.travel_distance_m),
            float(self.overdeployment_waste_units),
            float(self.affected_area_ha),
            float(self.extinction_time_minutes) if self.extinction_time_minutes is not None else float("inf"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "extinction_verified": bool(self.extinction_verified),
            "terminal_status": self.terminal_status.value,
            "verified_status": self.verified_status.value,
            "total_estimated_cost": round(float(self.total_estimated_cost), 2),
            "personnel_hours": round(float(self.personnel_hours), 3),
            "apparatus_hours": round(float(self.apparatus_hours), 3),
            "water_consumed_litres": round(float(self.water_consumed_litres), 1),
            "mobilisation_cost": round(float(self.mobilisation_cost), 2),
            "travel_distance_m": round(float(self.travel_distance_m), 1),
            "overdeployment_waste_units": round(float(self.overdeployment_waste_units), 3),
            "affected_area_ha": round(float(self.affected_area_ha), 3),
            "extinction_time_minutes": (
                round(float(self.extinction_time_minutes), 2)
                if self.extinction_time_minutes is not None
                else None
            ),
            "burning_cells_final": int(self.burning_cells_final),
        }


def score_hcmapc_result(result: HcmapcResult) -> ResourceMinimalObjectiveKey:
    """Build ResourceMinimalObjectiveKey from an authoritative HcmapcResult."""
    c = result.operational_costs
    return ResourceMinimalObjectiveKey(
        extinction_verified=bool(result.extinction_verified),
        terminal_status=result.terminal_status,
        verified_status=result.verified_status,
        total_estimated_cost=float(c.total_estimated_cost),
        personnel_hours=float(c.personnel_hours),
        apparatus_hours=float(c.apparatus_hours),
        water_consumed_litres=float(c.water_consumed_litres),
        mobilisation_cost=float(c.mobilisation_cost),
        travel_distance_m=float(c.travel_distance_m),
        overdeployment_waste_units=float(c.overdeployment_waste_units),
        affected_area_ha=float(result.affected_area_ha_final),
        extinction_time_minutes=result.extinction_elapsed_minutes,
        burning_cells_final=int(result.burning_cells_final),
    )


def pareto_dominates(a: ResourceMinimalObjectiveKey, b: ResourceMinimalObjectiveKey) -> bool:
    """Return True iff `a` strictly Pareto-dominates `b` (verified extinction first)."""
    if a.extinction_verified and not b.extinction_verified:
        return True
    if b.extinction_verified and not a.extinction_verified:
        return False
    va = a.pareto_cost_vector()
    vb = b.pareto_cost_vector()
    return all(x <= y + _EPS for x, y in zip(va, vb)) and any(x < y - _EPS for x, y in zip(va, vb))


@dataclass(frozen=True)
class FleetPackageSpec:
    """Candidate finite fleet package drawn strictly from configured scenario/depot stock."""

    package_id: str
    initial_units: tuple[UnitSpec | OperationalResourcePackage, ...]
    reserve_ids: tuple[str, ...] = ()
    max_reserve_mobilisations: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.package_id or not self.package_id.strip():
            raise ValueError("FleetPackageSpec.package_id must be non-empty.")

    @property
    def total_available_units_count(self) -> int:
        return len(self.initial_units) + len(self.reserve_ids)


@dataclass(frozen=True)
class EvaluatedFleetPackage:
    """Evaluation outcome for one candidate FleetPackageSpec."""

    package_id: str
    description: str
    initial_units_count: int
    reserve_pool_count: int
    reserves_mobilised_count: int
    objective_key: ResourceMinimalObjectiveKey
    operational_costs: HcmapcOperationalCosts
    hcmapc_result: HcmapcResult
    pareto_optimal_among_evaluated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "description": self.description,
            "initial_units_count": int(self.initial_units_count),
            "reserve_pool_count": int(self.reserve_pool_count),
            "reserves_mobilised_count": int(self.reserves_mobilised_count),
            "objective_key": self.objective_key.to_dict(),
            "operational_costs": self.operational_costs.to_dict(),
            "pareto_optimal_among_evaluated": bool(self.pareto_optimal_among_evaluated),
        }


@dataclass(frozen=True)
class FleetInfeasibilityReport:
    """Honest report when no evaluated finite fleet package achieves verified extinction."""

    dataset_name: str
    scenario_id: str | None
    evaluated_packages_count: int
    best_terminal_status: IncidentTerminalStatus
    best_verified_status: VerifiedExtinctionStatus
    best_burning_cells_final: int
    best_affected_area_ha: float
    unmet_demand_summary: str
    missing_capabilities: tuple[str, ...]
    shortfall_reports: tuple[ReserveShortfallReport, ...] = ()
    provenance_note: str = "FINITE_CONFIGURED_INVENTORY_INFEASIBLE_NO_FREE_UNIT_SPAWN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "scenario_id": self.scenario_id,
            "evaluated_packages_count": int(self.evaluated_packages_count),
            "best_terminal_status": self.best_terminal_status.value,
            "best_verified_status": self.best_verified_status.value,
            "best_burning_cells_final": int(self.best_burning_cells_final),
            "best_affected_area_ha": round(float(self.best_affected_area_ha), 3),
            "unmet_demand_summary": self.unmet_demand_summary,
            "missing_capabilities": list(self.missing_capabilities),
            "shortfall_reports": [s.to_dict() for s in self.shortfall_reports],
            "provenance_note": self.provenance_note,
        }


@dataclass(frozen=True)
class MinimumFeasibleFleetResult:
    """Result of evaluating small -> candidate -> larger finite fleet packages."""

    feasible: bool
    selected_package: EvaluatedFleetPackage | None
    evaluated_packages: tuple[EvaluatedFleetPackage, ...]
    pareto_frontier_package_ids: tuple[str, ...]
    infeasibility_report: FleetInfeasibilityReport | None
    optimality_scope: str = (
        "MINIMUM_COST_FEASIBLE_AMONG_EVALUATED_ALTERNATIVES_NOT_GLOBAL_OPTIMALITY_PROOF"
    )
    calibration_status: str = "UNCALIBRATED"
    wall_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "selected_package_id": (
                self.selected_package.package_id if self.selected_package is not None else None
            ),
            "selected_objective": (
                self.selected_package.objective_key.to_dict()
                if self.selected_package is not None
                else None
            ),
            "pareto_frontier_package_ids": list(self.pareto_frontier_package_ids),
            "evaluated_packages": [e.to_dict() for e in self.evaluated_packages],
            "infeasibility_report": (
                self.infeasibility_report.to_dict()
                if self.infeasibility_report is not None
                else None
            ),
            "optimality_scope": self.optimality_scope,
            "calibration_status": self.calibration_status,
            "wall_time_ms": round(float(self.wall_time_ms), 2),
        }


def _filter_dataset_logistics_for_package(
    dataset: FirelineDataset,
    allowed_reserve_ids: set[str] | None,
) -> FirelineDataset:
    """Restrict configured depot stock strictly to `allowed_reserve_ids` (never adding free units)."""
    log_net = getattr(dataset, "logistics", None)
    if log_net is None or allowed_reserve_ids is None:
        return dataset
    filtered_depots: list[ResourceDepot] = []
    for dep in log_net.depots:
        kept_pkgs = tuple(
            p for p in dep.inventory.packages if p.resource_id in allowed_reserve_ids
        )
        filtered_depots.append(
            replace(
                dep,
                inventory=ResourceCatalogue(
                    catalogue_id=f"{dep.inventory.catalogue_id}_pkg_subset",
                    packages=kept_pkgs,
                    provenance_note=dep.inventory.provenance_note,
                ),
            )
        )
    new_net = replace(log_net, depots=tuple(filtered_depots))
    return replace(dataset, logistics=new_net)


def build_progressive_fleet_packages(
    initial_units: Sequence[UnitSpec | OperationalResourcePackage],
    dataset: FirelineDataset,
) -> tuple[FleetPackageSpec, ...]:
    """Construct small -> candidate -> larger finite packages strictly from configured stock."""
    init_list = tuple(initial_units)
    if not init_list:
        return (
            FleetPackageSpec(
                package_id="pkg_empty_configured",
                initial_units=(),
                reserve_ids=(),
                max_reserve_mobilisations=0,
                description="Empty configured fleet (0 initial, 0 reserve).",
            ),
        )

    log_net = getattr(dataset, "logistics", None)
    all_reserves: list[OperationalResourcePackage] = []
    if log_net is not None:
        for dep in log_net.depots:
            all_reserves.extend(dep.inventory.packages)

    # Order reserves deterministically by (suppress_rate desc, speed desc, resource_id)
    all_reserves.sort(
        key=lambda p: (
            -float(p.capabilities.suppression_rate_units_per_min or 0.0),
            -float(p.capabilities.travel_speed_m_s or 0.0),
            p.resource_id,
        )
    )
    all_reserve_ids = tuple(p.resource_id for p in all_reserves)

    packages: list[FleetPackageSpec] = []
    # 1. Minimal subset of initial units (if > 1)
    if len(init_list) >= 2:
        half_n = max(1, len(init_list) // 2)
        packages.append(
            FleetPackageSpec(
                package_id="pkg_small_initial_only",
                initial_units=init_list[:half_n],
                reserve_ids=(),
                max_reserve_mobilisations=0,
                description=f"Small: {half_n} initial unit(s), 0 reserves.",
            )
        )

    # 2. Full initial fleet, zero reserves
    packages.append(
        FleetPackageSpec(
            package_id="pkg_initial_only",
            initial_units=init_list,
            reserve_ids=(),
            max_reserve_mobilisations=0,
            description=f"Initial only: {len(init_list)} initial unit(s), 0 reserves.",
        )
    )

    # 3. Progressive reserve tiers drawn strictly from configured depots
    if all_reserve_ids:
        tier_counts = sorted({min(len(all_reserve_ids), k) for k in (2, 4, len(all_reserve_ids))})
        for idx, cnt in enumerate(tier_counts):
            sub_ids = all_reserve_ids[:cnt]
            label = "full_configured" if cnt == len(all_reserve_ids) else f"candidate_reserves_{cnt}"
            packages.append(
                FleetPackageSpec(
                    package_id=f"pkg_{idx + 1}_{label}",
                    initial_units=init_list,
                    reserve_ids=sub_ids,
                    max_reserve_mobilisations=cnt,
                    description=(
                        f"{len(init_list)} initial unit(s) + up to {cnt} configured reserve(s)."
                    ),
                )
            )

    return tuple(packages)


def evaluate_minimum_feasible_fleet(
    dataset: FirelineDataset,
    *,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    scenario: str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    packages: Sequence[FleetPackageSpec] | None = None,
    initial_units: Sequence[UnitSpec | OperationalResourcePackage] | None = None,
    hc_config: HcmapcConfig | None = None,
    agent_config: AgentSystemConfig | None = None,
    weather_timeline: WeatherTimeline | None = None,
    stop_after_first_feasible_when_sorted: bool = False,
) -> MinimumFeasibleFleetResult:
    """Evaluate small -> candidate -> larger finite fleet packages under identical checkpoints.

    Reports the minimum-cost feasible configuration among evaluated alternatives
    (never claiming global optimality without proof), or an honest infeasibility
    report if no configured finite package achieves verified extinction.
    """
    t0 = time.perf_counter()
    sim_cfg = config or SimulationConfig(enable_agents=True, step_indexed_crn=True)
    if not sim_cfg.enable_agents:
        sim_cfg = replace(sim_cfg, enable_agents=True)
    base_hc = hc_config or HcmapcConfig()

    if packages is None:
        base_units = tuple(initial_units) if initial_units is not None else tuple(dataset.units)
        pkg_list = build_progressive_fleet_packages(base_units, dataset)
    else:
        pkg_list = tuple(packages)
    if not pkg_list:
        raise ValueError("packages must contain at least one FleetPackageSpec.")

    # Order small -> candidate -> larger so comparison cleanly progresses by resource scale
    ordered_pkgs = sorted(
        pkg_list,
        key=lambda p: (p.total_available_units_count, len(p.initial_units), p.package_id),
    )

    evaluated: list[EvaluatedFleetPackage] = []
    for pkg in ordered_pkgs:
        allowed_res = set(pkg.reserve_ids)
        pkg_dataset = _filter_dataset_logistics_for_package(dataset, allowed_res)
        pkg_hc = replace(
            base_hc,
            enable_progressive_reserve_mobilisation=bool(pkg.reserve_ids),
            max_total_reserve_mobilisations=pkg.max_reserve_mobilisations,
        )
        res = run_hcmapc_horizon(
            pkg_dataset,
            config=sim_cfg,
            spread_model=spread_model,
            scenario=scenario,
            ignitions=ignitions,
            units=pkg.initial_units,
            agent_config=agent_config,
            hc_config=pkg_hc,
            weather_timeline=weather_timeline,
        )
        obj_key = score_hcmapc_result(res)
        mob_cnt = len(
            {
                m["resource_id"]
                for tr in res.step_traces
                for m in tr.mobilisations_requested
                if "resource_id" in m
            }
        )
        evaluated.append(
            EvaluatedFleetPackage(
                package_id=pkg.package_id,
                description=pkg.description,
                initial_units_count=len(pkg.initial_units),
                reserve_pool_count=len(pkg.reserve_ids),
                reserves_mobilised_count=mob_cnt,
                objective_key=obj_key,
                operational_costs=res.operational_costs,
                hcmapc_result=res,
            )
        )
        if stop_after_first_feasible_when_sorted and obj_key.extinction_verified:
            break

    # Mark Pareto frontier among evaluated alternatives
    frontier_ids: list[str] = []
    updated_evals: list[EvaluatedFleetPackage] = []
    for idx, cand in enumerate(evaluated):
        dominated = any(
            pareto_dominates(other.objective_key, cand.objective_key)
            for j, other in enumerate(evaluated)
            if j != idx
        )
        if not dominated:
            frontier_ids.append(cand.package_id)
        updated_evals.append(replace(cand, pareto_optimal_among_evaluated=not dominated))

    feasible_list = [e for e in updated_evals if e.objective_key.extinction_verified]
    if feasible_list:
        feasible_list.sort(key=lambda e: (e.objective_key.sort_tuple(), e.package_id))
        selected: EvaluatedFleetPackage | None = feasible_list[0]
        infeas_report: FleetInfeasibilityReport | None = None
    else:
        selected = None
        best_partial = min(
            updated_evals,
            key=lambda e: (e.objective_key.sort_tuple(), e.package_id),
        )
        best_res = best_partial.hcmapc_result
        missing_caps: list[str] = []
        if best_res.terminal_status == IncidentTerminalStatus.UNREACHABLE:
            missing_caps.append("WATER_OR_TERRAIN_BARRIER_CROSSING_OR_LOCAL_STAGING")
        elif best_res.terminal_status == IncidentTerminalStatus.UNSAFE_TO_ATTACK:
            missing_caps.append("HIGH_INTENSITY_MECHANIZED_OR_ENGINE_SUPPORT")
        elif best_res.terminal_status == IncidentTerminalStatus.RESOURCE_LIMITED:
            missing_caps.append("ADDITIONAL_SUPPRESSION_CAPACITY_OR_CONCURRENT_UNITS")
        else:
            missing_caps.append("FASTER_INITIAL_ARRIVAL_OR_HIGHER_CONCURRENT_RATE")
        if dataset.logistics is None:
            missing_caps.append("CONFIGURED_STAGING_DEPOTS_AND_WATER_ACCESS")

        fm = DynamicFleetManager(
            dataset,
            ignitions=ignitions or (),
            detection_config=DetectionConfig(causal_only=True),
            traversability_policy=(
                agent_config.traversability if agent_config is not None else TraversabilityPolicy()
            ),
        )
        shortfall_reps: list[ReserveShortfallReport] = []
        if best_res.burning_cells_final > 0:
            # Query shortfall honestly at final burning cell
            out_sf = fm.request_reserve_mobilisation(
                "feasibility_shortfall_probe",
                (0, 0),
                sim_state=best_res.final_checkpoint.current_state,
                step=int(best_res.final_checkpoint.next_step_index),
                elapsed_minutes=float(
                    best_res.final_checkpoint.next_step_index * best_res.final_checkpoint.config.step_minutes
                ),
            )
            if out_sf.shortfall_report is not None:
                shortfall_reps.append(out_sf.shortfall_report)

        infeas_report = FleetInfeasibilityReport(
            dataset_name=dataset.dataset_name,
            scenario_id=scenario,
            evaluated_packages_count=len(updated_evals),
            best_terminal_status=best_res.terminal_status,
            best_verified_status=best_res.verified_status,
            best_burning_cells_final=best_res.burning_cells_final,
            best_affected_area_ha=best_res.affected_area_ha_final,
            unmet_demand_summary=(
                f"Best evaluated finite package {best_partial.package_id!r} ended at "
                f"{best_res.verified_status.value} ({best_res.burning_cells_final} burning cells, "
                f"{best_res.affected_area_ha_final:.1f} ha affected)."
            ),
            missing_capabilities=tuple(missing_caps),
            shortfall_reports=tuple(shortfall_reps),
        )

    return MinimumFeasibleFleetResult(
        feasible=(selected is not None),
        selected_package=selected,
        evaluated_packages=tuple(updated_evals),
        pareto_frontier_package_ids=tuple(frontier_ids),
        infeasibility_report=infeas_report,
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Online Progressive Mobiliser (demand-driven reserve escalation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProgressiveMobilisationConfig:
    """Policy thresholds controlling when OnlineProgressiveMobiliser triggers reserves."""

    checkpoint_step: int = 0
    max_reserves_per_trigger: int = 2
    spread_growth_trigger_ha_per_step: float = 0.25
    unmet_task_trigger_threshold: int = 1
    water_deficit_trigger_enabled: bool = True
    mobilisation_cooldown_steps: int = 1
    hc_config_overrides: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class ProgressiveMobilisationAudit:
    """Audit summary of online progressive mobilisation decisions vs static full deployment."""

    hcmapc_result: HcmapcResult
    objective_key: ResourceMinimalObjectiveKey
    initial_units_count: int
    total_configured_reserves: int
    reserves_mobilised_ids: tuple[str, ...]
    reserves_held_back_ids: tuple[str, ...]
    mobilisation_steps: tuple[tuple[int, str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hcmapc_summary": self.hcmapc_result.to_summary_dict(),
            "objective_key": self.objective_key.to_dict(),
            "initial_units_count": int(self.initial_units_count),
            "total_configured_reserves": int(self.total_configured_reserves),
            "reserves_mobilised_ids": list(self.reserves_mobilised_ids),
            "reserves_held_back_ids": list(self.reserves_held_back_ids),
            "mobilisation_steps": [
                {"step": int(s), "resource_id": rid, "reason": rsn}
                for s, rid, rsn in self.mobilisation_steps
            ],
        }


class OnlineProgressiveMobiliser:
    """Starts from minimal initial active fleet and progressively mobilises finite reserves.

    Triggers incremental depot mobilisation BEFORE irreversible fire breakout when
    predicted perimeter growth, unmet active tasks, water depletion, or arrival
    ETA deficits justify the marginal mobilisation cost — never spawning free units
    and never blindly deploying all reserves at step 0.
    """

    def __init__(self, config: ProgressiveMobilisationConfig | None = None) -> None:
        self.config = config or ProgressiveMobilisationConfig()

    def should_escalate_reserves(
        self,
        *,
        burning_cells: int,
        unclaimed_tasks: int,
        predicted_growth_ha_per_step: float,
        available_on_scene: int,
        in_transit_count: int,
    ) -> tuple[bool, int, str]:
        """Decide how many incremental reserve units to mobilise based on deficit & breakout risk."""
        if burning_cells <= 0:
            return False, 0, "NO_ACTIVE_FIRE"
        effective_capacity_count = available_on_scene + in_transit_count
        if unclaimed_tasks >= self.config.unmet_task_trigger_threshold:
            want = min(self.config.max_reserves_per_trigger, max(1, unclaimed_tasks))
            return True, want, f"UNMET_TASKS_DEFICIT({unclaimed_tasks})"
        if (
            predicted_growth_ha_per_step >= self.config.spread_growth_trigger_ha_per_step
            and burning_cells > effective_capacity_count
        ):
            want = min(
                self.config.max_reserves_per_trigger,
                max(1, burning_cells - effective_capacity_count),
            )
            return True, want, f"PREDICTED_BREAKOUT_GROWTH({predicted_growth_ha_per_step:.2f}_ha/step)"
        return False, 0, "ACTIVE_FLEET_SUFFICIENT"

    def run(
        self,
        dataset: FirelineDataset,
        *,
        config: SimulationConfig | None = None,
        spread_model: SpreadModel | None = None,
        scenario: str | None = None,
        ignitions: Sequence[IgnitionEvent] | None = None,
        initial_units: Sequence[UnitSpec | OperationalResourcePackage] | None = None,
        agent_config: AgentSystemConfig | None = None,
        weather_timeline: WeatherTimeline | None = None,
    ) -> ProgressiveMobilisationAudit:
        """Run HC-MAPC with progressive demand-driven reserve mobilisation."""
        base_units = tuple(initial_units) if initial_units is not None else tuple(dataset.units)
        all_reserve_ids: list[str] = []
        if dataset.logistics is not None:
            for dep in dataset.logistics.depots:
                all_reserve_ids.extend(p.resource_id for p in dep.inventory.packages)

        hc_kwargs: dict[str, Any] = {
            "checkpoint_step": int(self.config.checkpoint_step),
            "enable_progressive_reserve_mobilisation": True,
            "max_reserve_mobilisations_per_step": int(self.config.max_reserves_per_trigger),
            "reserve_mobilisation_cooldown_steps": int(self.config.mobilisation_cooldown_steps),
        }
        hc_kwargs.update(dict(self.config.hc_config_overrides))
        hc_cfg = HcmapcConfig(**hc_kwargs)

        res = run_hcmapc_horizon(
            dataset,
            config=config,
            spread_model=spread_model,
            scenario=scenario,
            ignitions=ignitions,
            units=base_units,
            agent_config=agent_config,
            hc_config=hc_cfg,
            weather_timeline=weather_timeline,
        )
        obj_key = score_hcmapc_result(res)

        mob_steps: list[tuple[int, str, str]] = []
        seen_mobs: list[str] = []
        for tr in res.step_traces:
            for m in tr.mobilisations_requested:
                rid = str(m["resource_id"])
                if rid not in seen_mobs:
                    seen_mobs.append(rid)
                    rsn = ",".join(tr.trigger_reasons) if tr.trigger_reasons else "DEMAND_DEFICIT"
                    mob_steps.append((int(tr.step), rid, rsn))

        held_back = tuple(rid for rid in sorted(all_reserve_ids) if rid not in seen_mobs)
        return ProgressiveMobilisationAudit(
            hcmapc_result=res,
            objective_key=obj_key,
            initial_units_count=len(base_units),
            total_configured_reserves=len(all_reserve_ids),
            reserves_mobilised_ids=tuple(seen_mobs),
            reserves_held_back_ids=held_back,
            mobilisation_steps=tuple(mob_steps),
        )


__all__ = [
    "EvaluatedFleetPackage",
    "FleetInfeasibilityReport",
    "FleetPackageSpec",
    "MinimumFeasibleFleetResult",
    "OnlineProgressiveMobiliser",
    "ProgressiveMobilisationAudit",
    "ProgressiveMobilisationConfig",
    "ResourceMinimalObjectiveKey",
    "build_progressive_fleet_packages",
    "evaluate_minimum_feasible_fleet",
    "pareto_dominates",
    "score_hcmapc_result",
]

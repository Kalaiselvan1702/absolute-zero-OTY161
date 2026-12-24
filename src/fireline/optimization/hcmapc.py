"""Hierarchical Cooperative Multi-Agent Predictive Control (HC-MAPC) for wildfire extinction.

Implements an explicit multi-agent predictive control architecture operating
strictly on ``CausalMode.CAUSAL_ONLY`` checkpoints without mutating factual
checkpoints or leaking future ignitions/observations.

Cooperating Agent Roles (each exposing typed ``state``, ``observations``,
``actions``, ``decision_policy``, ``utility``, ``constraints``, ``communication``):
  - ``IncidentCommanderAgent``: incident objectives, demand & shortfall analysis,
    progressive reserve mobilisation trigger, Contract-Net coordination, safety
    gate oversight, and 11-state verified extinction classification.
  - ``FireBehaviourIntelligenceAgent``: wraps ``predict_fire_evolution`` and
    ``evaluate_interception_opportunities`` on ``CausalMode.CAUSAL_ONLY``
    checkpoints across +30/+60/+90 min horizons.
  - ``DynamicSectorAgent``: dynamically partitions active & predicted fire
    perimeters into ``HEAD``, ``FLANK``, ``REAR``, ``SPOT``,
    ``TERRAIN_CONSTRAINED``, and ``INDEPENDENT_FRONT`` sectors from the causal
    wind TO vector and local front geometry (zero static quadrants).
  - ``GroundCrewAgent``, ``EngineAgent``, ``WaterTenderAgent``: capability-,
    intensity-, road/foot-, water-, and fatigue-aware Contract-Net bidders.
  - ``LogisticsAndRecoveryAgent``: tender transfers, depot mobilisation,
    water-source refilling, and NWCG 2:1 work/rest fatigue scheduling.
  - ``SafetyAgent``: enforces burnover time-window margins, direct-attack
    fireline intensity limits (``<= 346 kW/m`` hand crews, ``<= 1730 kW/m``
    engines/dozers), and safe approach/escape routes.

Complexity per replanning step (grid R x C, units U, active targets T):
  - Fire behaviour prediction: O(H_pred * R * C) (memoized across identical state).
  - Dynamic sectoring & task lifecycle: O(R * C + B log B).
  - Contract-Net route & bid evaluation: O(U * R * C log(R * C) + U * T).
  - Coalition assembly & safety gating: O(T * U).
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.contracts import (
    AgentRuntimeState,
    MovementConstraints,
    PlannedRoute,
    SuppressionTarget,
)
from fireline.agents.controller import AgentSystemConfig
from fireline.agents.dispatch import (
    DEFAULT_BURNOUT_SAFETY_MARGIN_MIN,
    DispatchConfig,
    DispatchDecision,
    DispatchPlan,
    HoldIdleDispatchPolicy,
    is_solo_action_burnout_feasible,
)
from fireline.agents.dynamic_fleet import (
    DetectionConfig,
    DynamicFleetManager,
    FleetInventoryLedger,
)
from fireline.agents.logistics import LogisticsRuntimeManager
from fireline.agents.pathfinding import compute_single_source_routes
from fireline.agents.resource_physics import (
    HAND_CREW_MAX_INTENSITY_KW_PER_M,
    MECHANIZED_MAX_INTENSITY_KW_PER_M,
    NWCG_WORK_REST_RATIO,
    CoalitionContributor,
    aggregate_coalition_suppression_rate,
    check_intensity_safety_gate,
    compute_effective_fireline_intensity_kw_per_m,
    compute_fatigue_productivity_multiplier,
)
from fireline.agents.suppression import SuppressionConfig
from fireline.agents.targets import find_engagement_cells
from fireline.agents.traversability import (
    MobilityMode,
    StaticDijkstraCache,
    TraversabilityPolicy,
    build_traversability_grid,
    get_cached_static_dijkstra_map,
    get_static_traversability_components,
    resolve_mobility_mode,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import is_diagonal_corner_clear
from fireline.contracts.logistics import ResourceLocationKind, StagingStatus
from fireline.contracts.resources import ResourceCategory, ResourceLifecycleState
from fireline.contracts.units import UnitSpec, UnitStatus
from fireline.contracts.weather import WeatherStep, wind_from_deg_to_grid_vector
from fireline.contracts.weather_continuity import WeatherTimeline
from fireline.optimization.extinction_contracts import IncidentTerminalStatus
from fireline.optimization.extinction_coordinator import classify_incident_terminal_status
from fireline.optimization.logistics_scheduler import (
    LogisticsSchedulePlan,
    MobilisationCandidateDecision,
    RefillPlanDecision,
)
from fireline.optimization.predictive_fire import (
    InterceptionConfig,
    InterceptionEvaluationResult,
    PredictiveFireConfig,
    PredictiveFireForecast,
    evaluate_interception_opportunities,
    predict_fire_evolution,
)
from fireline.simulation.checkpoint import (
    CausalMode,
    CheckpointBoundary,
    SimulationCheckpoint,
)
from fireline.simulation.engine import (
    SimulationResult,
    _resolve_interval_weather,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    prepare_stage1_checkpoint,
    project_causal_decision_checkpoint,
)
from fireline.simulation.events import CompletionReason, SimulationEventType
from fireline.simulation.ignitions import IgnitionEvent
from fireline.simulation.physics_params import PhysicsSpreadParameters
from fireline.simulation.spread_base import SpreadModel
from fireline.simulation.spread_physics import (
    PhysicsInformedSpreadModel,
    compute_fuel_factor,
    compute_moisture_factor,
    compute_wind_factor,
)
from fireline.simulation.state import CellState, SimulationConfig, SimulationState

_EPS = 1e-9
_MOORE8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


class DynamicSectorType(str, Enum):
    """Dynamic operational fire sector derived from causal wind TO vector & geometry."""

    HEAD = "HEAD"
    FLANK = "FLANK"
    REAR = "REAR"
    SPOT = "SPOT"
    TERRAIN_CONSTRAINED = "TERRAIN_CONSTRAINED"
    INDEPENDENT_FRONT = "INDEPENDENT_FRONT"


class OperationalTactic(str, Enum):
    """Explicit operational tactics executable by HC-MAPC field and logistics agents."""

    DIRECT_ATTACK = "DIRECT_ATTACK"
    FLANK_ATTACK = "FLANK_ATTACK"
    HEAD_INTERCEPTION = "HEAD_INTERCEPTION"
    ANCHOR_ESTABLISHMENT = "ANCHOR_ESTABLISHMENT"
    CONTAINMENT_LINE = "CONTAINMENT_LINE"
    INDIRECT_SUPPRESSION = "INDIRECT_SUPPRESSION"
    SPOT_INTERVENTION = "SPOT_INTERVENTION"
    WATER_APPLICATION = "WATER_APPLICATION"
    MOP_UP = "MOP_UP"
    PATROL = "PATROL"
    REFILL = "REFILL"
    REST = "REST"
    RETREAT = "RETREAT"
    REPOSITION = "REPOSITION"


class VerifiedExtinctionStatus(str, Enum):
    """11-state verified extinction taxonomy alongside canonical IncidentTerminalStatus."""

    ACTIVE = "ACTIVE"
    SUPPRESSED = "SUPPRESSED"
    CONTAINED = "CONTAINED"
    RESIDUAL_BURNING = "RESIDUAL_BURNING"
    MOP_UP = "MOP_UP"
    VERIFIED_EXTINCTION = "VERIFIED_EXTINCTION"
    RESOURCE_LIMITED = "RESOURCE_LIMITED"
    UNREACHABLE = "UNREACHABLE"
    UNSAFE_TO_ATTACK = "UNSAFE_TO_ATTACK"
    HORIZON_REACHED = "HORIZON_REACHED"
    WEATHER_INPUT_EXHAUSTED = "WEATHER_INPUT_EXHAUSTED"


def map_verified_to_terminal_status(
    v_status: VerifiedExtinctionStatus,
) -> IncidentTerminalStatus:
    """Map 11-state VerifiedExtinctionStatus onto canonical 8-state IncidentTerminalStatus."""
    mapping = {
        VerifiedExtinctionStatus.ACTIVE: IncidentTerminalStatus.ACTIVE,
        VerifiedExtinctionStatus.SUPPRESSED: IncidentTerminalStatus.ACTIVE,
        VerifiedExtinctionStatus.CONTAINED: IncidentTerminalStatus.CONTAINED,
        VerifiedExtinctionStatus.RESIDUAL_BURNING: IncidentTerminalStatus.ACTIVE,
        VerifiedExtinctionStatus.MOP_UP: IncidentTerminalStatus.ACTIVE,
        VerifiedExtinctionStatus.VERIFIED_EXTINCTION: IncidentTerminalStatus.EXTINGUISHED,
        VerifiedExtinctionStatus.RESOURCE_LIMITED: IncidentTerminalStatus.RESOURCE_LIMITED,
        VerifiedExtinctionStatus.UNREACHABLE: IncidentTerminalStatus.UNREACHABLE,
        VerifiedExtinctionStatus.UNSAFE_TO_ATTACK: IncidentTerminalStatus.UNSAFE_TO_ATTACK,
        VerifiedExtinctionStatus.HORIZON_REACHED: IncidentTerminalStatus.HORIZON_REACHED,
        VerifiedExtinctionStatus.WEATHER_INPUT_EXHAUSTED: IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED,
    }
    return mapping[v_status]


# ---------------------------------------------------------------------------
# Inter-agent messaging & task contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentMessage:
    """Typed inter-agent message transmitted over the HC-MAPC communication bus."""

    sender_agent: str
    recipient_agent: str
    message_type: str
    step: int
    payload: Mapping[str, Any] = MappingProxyType({})

    def __post_init__(self) -> None:
        if not isinstance(self.payload, MappingProxyType):
            object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sender_agent": self.sender_agent,
            "recipient_agent": self.recipient_agent,
            "message_type": self.message_type,
            "step": int(self.step),
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class DynamicSectorCluster:
    """One dynamically clustered fire perimeter sector."""

    sector_id: str
    sector_type: DynamicSectorType
    front_id: int
    cells: tuple[tuple[int, int], ...]
    centroid_row_col: tuple[float, float]
    unburned_adjacent_count: int
    max_intensity_kw_per_m: float
    mean_downstream_cells: float
    priority_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sector_id": self.sector_id,
            "sector_type": self.sector_type.value,
            "front_id": int(self.front_id),
            "cell_count": len(self.cells),
            "cells": [[int(r), int(c)] for r, c in self.cells],
            "centroid_row_col": [
                round(float(self.centroid_row_col[0]), 2),
                round(float(self.centroid_row_col[1]), 2),
            ],
            "unburned_adjacent_count": int(self.unburned_adjacent_count),
            "max_intensity_kw_per_m": round(float(self.max_intensity_kw_per_m), 2),
            "mean_downstream_cells": round(float(self.mean_downstream_cells), 3),
            "priority_score": round(float(self.priority_score), 3),
        }


@dataclass(frozen=True)
class HcmapcTask:
    """Operational task managed across creation, splitting, merging, and retirement."""

    task_id: str
    fire_cell: tuple[int, int]
    sector_id: str
    sector_type: DynamicSectorType
    tactic: OperationalTactic
    required_effort_units: float
    remaining_effort_units: float
    burnout_elapsed_min: float | None
    predicted_intensity_kw_per_m: float
    downstream_spread_cells: float
    unburned_neighbors: int
    is_anchor_adjacent: bool
    is_spot: bool
    priority_score: float
    merged_cells: tuple[tuple[int, int], ...] = ()
    status: str = "OPEN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fire_cell": [int(self.fire_cell[0]), int(self.fire_cell[1])],
            "sector_id": self.sector_id,
            "sector_type": self.sector_type.value,
            "tactic": self.tactic.value,
            "required_effort_units": round(float(self.required_effort_units), 3),
            "remaining_effort_units": round(float(self.remaining_effort_units), 3),
            "burnout_elapsed_min": (
                round(float(self.burnout_elapsed_min), 2)
                if self.burnout_elapsed_min is not None and math.isfinite(self.burnout_elapsed_min)
                else None
            ),
            "predicted_intensity_kw_per_m": round(float(self.predicted_intensity_kw_per_m), 2),
            "downstream_spread_cells": round(float(self.downstream_spread_cells), 3),
            "unburned_neighbors": int(self.unburned_neighbors),
            "is_anchor_adjacent": bool(self.is_anchor_adjacent),
            "is_spot": bool(self.is_spot),
            "priority_score": round(float(self.priority_score), 3),
            "merged_cells": [[int(r), int(c)] for r, c in self.merged_cells],
            "status": self.status,
        }


@dataclass(frozen=True)
class ContractNetBid:
    """Contract-Net bid submitted by a GroundCrewAgent, EngineAgent, or WaterTenderAgent."""

    unit_id: str
    agent_role: str
    task_id: str
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    tactic: OperationalTactic
    route: PlannedRoute
    eta_minutes: float
    effective_rate_units_per_min: float
    usable_capacity_units: float
    expected_completion_minutes: float
    burnout_margin_minutes: float
    water_required_litres: float | None
    marginal_benefit_score: float
    utility_score: float
    safe: bool
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "agent_role": self.agent_role,
            "task_id": self.task_id,
            "fire_cell": [int(self.fire_cell[0]), int(self.fire_cell[1])],
            "engagement_cell": [int(self.engagement_cell[0]), int(self.engagement_cell[1])],
            "tactic": self.tactic.value,
            "eta_minutes": round(float(self.eta_minutes), 2),
            "effective_rate_units_per_min": round(float(self.effective_rate_units_per_min), 3),
            "usable_capacity_units": round(float(self.usable_capacity_units), 2),
            "expected_completion_minutes": round(float(self.expected_completion_minutes), 2),
            "burnout_margin_minutes": round(float(self.burnout_margin_minutes), 2),
            "water_required_litres": (
                round(float(self.water_required_litres), 1)
                if self.water_required_litres is not None
                else None
            ),
            "marginal_benefit_score": round(float(self.marginal_benefit_score), 3),
            "utility_score": round(float(self.utility_score), 3),
            "safe": bool(self.safe),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class SafetyGateVerdict:
    """SafetyAgent verdict for a candidate action or active committed mission."""

    unit_id: str
    fire_cell: tuple[int, int]
    engagement_cell: tuple[int, int]
    permitted: bool
    requires_retreat: bool
    effective_intensity_kw_per_m: float
    unit_max_intensity_kw_per_m: float | None
    burnout_margin_minutes: float
    escape_route_clear: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "fire_cell": [int(self.fire_cell[0]), int(self.fire_cell[1])],
            "engagement_cell": [int(self.engagement_cell[0]), int(self.engagement_cell[1])],
            "permitted": bool(self.permitted),
            "requires_retreat": bool(self.requires_retreat),
            "effective_intensity_kw_per_m": round(float(self.effective_intensity_kw_per_m), 2),
            "unit_max_intensity_kw_per_m": (
                round(float(self.unit_max_intensity_kw_per_m), 2)
                if self.unit_max_intensity_kw_per_m is not None
                else None
            ),
            "burnout_margin_minutes": round(float(self.burnout_margin_minutes), 2),
            "escape_route_clear": bool(self.escape_route_clear),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class AgentTaskAllocationRecord:
    """Per-agent trace record for one HC-MAPC step."""

    unit_id: str
    category: str
    status: str
    tactic: OperationalTactic
    task_id: str | None
    fire_cell: tuple[int, int] | None
    engagement_cell: tuple[int, int] | None
    route_waypoints: tuple[tuple[int, int], ...]
    remaining_capacity_units: float
    remaining_water_litres: float | None
    fatigue_fraction: float
    is_coalition_member: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "category": self.category,
            "status": self.status,
            "tactic": self.tactic.value,
            "task_id": self.task_id,
            "fire_cell": list(self.fire_cell) if self.fire_cell is not None else None,
            "engagement_cell": (
                list(self.engagement_cell) if self.engagement_cell is not None else None
            ),
            "route_waypoints": [[int(r), int(c)] for r, c in self.route_waypoints],
            "remaining_capacity_units": round(float(self.remaining_capacity_units), 3),
            "remaining_water_litres": (
                round(float(self.remaining_water_litres), 1)
                if self.remaining_water_litres is not None
                else None
            ),
            "fatigue_fraction": round(float(self.fatigue_fraction), 4),
            "is_coalition_member": bool(self.is_coalition_member),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class HcmapcConfig:
    """Configuration for HC-MAPC cooperative predictive control."""

    checkpoint_step: int = 0
    replan_interval_steps: int = 1
    allow_cooperative_coalitions: bool = True
    max_units_per_coalition: int = 3
    enable_progressive_reserve_mobilisation: bool = True
    max_reserve_mobilisations_per_step: int = 2
    max_total_reserve_mobilisations: int | None = None
    mobilisation_demand_multiplier: float = 1.0
    burnout_safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN
    task_continuity_switch_margin: float = 2.0
    wind_shift_angle_threshold_deg: float = 25.0
    wind_shift_speed_delta_m_s: float = 1.25
    rapid_growth_rel_delta: float = 0.15
    fatigue_rest_threshold_fraction: float = 0.85
    water_refill_trigger_fraction: float = 0.25
    enable_terrain_cost_multipliers: bool = False
    phase10_terrain_physics: bool | None = None
    predictive_horizon_minutes: tuple[int, ...] = (30, 60, 90)
    use_prediction_cache: bool = True
    detection_delay_steps: int = 0
    personnel_cost_per_hour: float = 65.0
    apparatus_cost_per_hour: float = 220.0
    mobilisation_base_cost_per_unit: float = 450.0
    reserve_mobilisation_cooldown_steps: int = 1
    max_candidate_tasks: int = 24

    def __post_init__(self) -> None:
        if self.checkpoint_step < 0:
            raise ValueError("checkpoint_step must be >= 0")
        if self.replan_interval_steps < 1:
            raise ValueError("replan_interval_steps must be >= 1")
        if self.max_units_per_coalition < 1:
            raise ValueError("max_units_per_coalition must be >= 1")
        if self.max_reserve_mobilisations_per_step < 0:
            raise ValueError("max_reserve_mobilisations_per_step must be >= 0")
        if not (0.0 <= self.water_refill_trigger_fraction <= 1.0):
            raise ValueError("water_refill_trigger_fraction must be in [0, 1]")
        if not (0.0 < self.fatigue_rest_threshold_fraction <= 1.0):
            raise ValueError("fatigue_rest_threshold_fraction must be in (0, 1]")


# ---------------------------------------------------------------------------
# Explicit Cooperating Agents (state, observations, actions, policy, utility,
# constraints, communication)
# ---------------------------------------------------------------------------


class HcmapcAgent:
    """Base protocol-style class for typed HC-MAPC cooperating agents."""

    agent_name: str
    state: dict[str, Any]
    observations: dict[str, Any]
    actions: tuple[str, ...]
    constraints: dict[str, Any]
    communication: list[AgentMessage]

    def __init__(self, agent_name: str, *, constraints: dict[str, Any] | None = None) -> None:
        self.agent_name = agent_name
        self.state = {}
        self.observations = {}
        self.actions = ()
        self.constraints = dict(constraints or {})
        self.communication = []

    def utility(self, *args: Any, **kwargs: Any) -> float:
        return 0.0

    def decision_policy(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def send_message(
        self,
        recipient: str,
        message_type: str,
        *,
        step: int,
        payload: Mapping[str, Any] | None = None,
    ) -> AgentMessage:
        msg = AgentMessage(
            sender_agent=self.agent_name,
            recipient_agent=recipient,
            message_type=message_type,
            step=step,
            payload=payload or {},
        )
        self.communication.append(msg)
        return msg


class FireBehaviourIntelligenceAgent(HcmapcAgent):
    """Wraps causal multi-horizon fire spread forecasting (+30/+60/+90m) & interception."""

    def __init__(self, config: PredictiveFireConfig | None = None) -> None:
        super().__init__(
            "FireBehaviourIntelligenceAgent",
            constraints={"causal_mode": CausalMode.CAUSAL_ONLY.value},
        )
        self.actions = ("PREDICT_EVOLUTION", "EVALUATE_INTERCEPTION")
        self.pred_config = config or PredictiveFireConfig()
        self.state = {"last_prediction_step": None, "cache_hits": 0}

    def utility(self, forecast: PredictiveFireForecast) -> float:
        return float(forecast.effective_horizon_steps) - 0.01 * float(forecast.wall_time_ms)

    def decision_policy(
        self,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        *,
        weather_timeline: WeatherTimeline | None = None,
        interception_config: InterceptionConfig | None = None,
    ) -> tuple[PredictiveFireForecast, InterceptionEvaluationResult]:
        if decision_ckpt.causal_mode != CausalMode.CAUSAL_ONLY:
            raise ValueError("FireBehaviourIntelligenceAgent requires CausalMode.CAUSAL_ONLY.")
        self.observations = {
            "step": int(decision_ckpt.next_step_index),
            "burning_count": int(decision_ckpt.current_state.burning_count),
        }
        forecast = predict_fire_evolution(
            decision_ckpt,
            dataset,
            weather_timeline=weather_timeline,
            config=self.pred_config,
        )
        interception = evaluate_interception_opportunities(
            forecast,
            decision_ckpt,
            dataset,
            config=interception_config,
        )
        self.state["last_prediction_step"] = int(decision_ckpt.next_step_index)
        if forecast.cache_hit:
            self.state["cache_hits"] = int(self.state["cache_hits"]) + 1
        self.send_message(
            "DynamicSectorAgent",
            "FIRE_BEHAVIOUR_FORECAST_READY",
            step=int(decision_ckpt.next_step_index),
            payload={
                "effective_horizon_steps": forecast.effective_horizon_steps,
                "predicted_growth_ha_per_step": round(forecast.expected_perimeter_growth_ha_per_step, 4),
                "spot_risk_count": len(forecast.spot_fire_risk_cells),
                "safe_interception_count": len(interception.safe_opportunities),
            },
        )
        return forecast, interception


class DynamicSectorAgent(HcmapcAgent):
    """Clusters active/predicted perimeter dynamically using wind TO vector & fire geometry."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "DynamicSectorAgent",
            constraints={"zero_static_quadrants": True, "diagonal_corner_safe": True},
        )
        self.actions = (
            "CLUSTER_DYNAMIC_SECTORS",
            "CREATE_TASKS",
            "SPLIT_LARGE_SECTOR",
            "MERGE_RESIDUAL_TASKS",
            "RETIRE_STALE_TASKS",
        )
        self.hc_config = config or HcmapcConfig()
        self.state = {
            "active_tasks_by_cell": {},
            "retired_task_ids": [],
            "split_count": 0,
            "merged_count": 0,
        }

    def utility(self, task: HcmapcTask) -> float:
        return float(task.priority_score)

    def decision_policy(
        self,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        forecast: PredictiveFireForecast,
        interception: InterceptionEvaluationResult,
        *,
        weather_step: WeatherStep | None,
        suppression_config: SuppressionConfig,
        current_effort_grid: np.ndarray,
        spot_cells_recent: set[tuple[int, int]],
        traversability_policy: TraversabilityPolicy,
    ) -> tuple[tuple[DynamicSectorCluster, ...], tuple[HcmapcTask, ...], tuple[str, ...]]:
        step = int(decision_ckpt.next_step_index)
        sim_state = decision_ckpt.current_state
        cs = sim_state.cell_state
        rows, cols = cs.shape
        burning_mask = cs == int(CellState.BURNING)
        self.observations = {"step": step, "burning_cells": int(burning_mask.sum())}

        # 1. Retire stale tasks whose cells ceased burning
        prev_tasks: dict[tuple[int, int], HcmapcTask] = dict(self.state["active_tasks_by_cell"])
        retired_ids: list[str] = []
        for fc, old_task in prev_tasks.items():
            if not bool(burning_mask[fc[0], fc[1]]):
                retired_ids.append(old_task.task_id)
        self.state["retired_task_ids"] = retired_ids

        if not burning_mask.any():
            self.state["active_tasks_by_cell"] = {}
            return (), (), tuple(retired_ids)

        # 2. Identify connected surface fronts (corner-safe Moore-8)
        bm = (
            (dataset.burnable_mask.data != 0)
            if dataset.burnable_mask is not None
            else np.ones((rows, cols), dtype=bool)
        )
        lc_arr = dataset.landcover_code.data if dataset.landcover_code is not None else None
        surface_passable = bm & (cs != int(CellState.NON_BURNABLE))
        if lc_arr is not None:
            surface_passable = surface_passable & (lc_arr != 80)

        front_by_cell: dict[tuple[int, int], int] = {}
        fronts: list[list[tuple[int, int]]] = []
        br, bc = np.nonzero(burning_mask)
        for r_i, c_i in zip(br.tolist(), bc.tolist()):
            st = (int(r_i), int(c_i))
            if st in front_by_cell:
                continue
            fid = len(fronts)
            q = deque([st])
            front_by_cell[st] = fid
            f_cells: list[tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                f_cells.append((cr, cc))
                for dr, dc in _MOORE8:
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    if not burning_mask[nr, nc] or (nr, nc) in front_by_cell:
                        continue
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, cr, cc, nr, nc, require_both_orthogonal=True
                    ):
                        continue
                    front_by_cell[(nr, nc)] = fid
                    q.append((nr, nc))
            fronts.append(sorted(f_cells))

        # Wind TO vector for dynamic HEAD/FLANK/REAR classification
        wind_to: tuple[float, float] | None = None
        if weather_step is not None and float(weather_step.wind_speed_m_s) > 1e-4:
            wind_to = weather_step.wind_grid_vector
        elif forecast.horizon_forecasts:
            for snap in forecast.horizon_forecasts.values():
                if snap.wind_to_vector_drow_dcol is not None:
                    wind_to = snap.wind_to_vector_drow_dcol
                    break

        # Terrain constraint check (steep slopes or limited burnable neighbors)
        slope_arr = (
            dataset.get_layer("slope_deg").data
            if dataset.get_layer("slope_deg") is not None
            else None
        )
        base_trav, _ = get_static_traversability_components(
            dataset, unit_constraints=MovementConstraints(), policy=traversability_policy
        )
        dt_min = float(decision_ckpt.config.step_minutes)
        elapsed_now = float(step) * dt_min
        model = decision_ckpt.spread_model_snapshot
        fuel_rate = getattr(model, "fuel_consumption_rate_kg_m2_per_min", 0.05) or 0.05

        # Estimate cell ROS/intensity under causal weather
        is_phys = isinstance(model, PhysicsInformedSpreadModel)
        p_spread = model.params if is_phys else PhysicsSpreadParameters()
        moist_mult = float(getattr(model, "_effective_moisture_multiplier", 1.0))

        clusters_map: dict[tuple[int, DynamicSectorType], list[tuple[int, int]]] = {}
        tasks: list[HcmapcTask] = []
        new_tasks_by_cell: dict[tuple[int, int], HcmapcTask] = {}

        # Compute centroid per front
        front_centroids = {
            fid: (
                float(np.mean([r for r, _ in cells])),
                float(np.mean([c for _, c in cells])),
            )
            for fid, cells in enumerate(fronts)
        }

        unburned_mask = (cs == int(CellState.UNBURNED)) & (sim_state.fuel_remaining > np.float32(0.0))

        # Precompute safe interception targets set for tactic selection
        safe_interception_cells = {opp.target_cell for opp in interception.safe_opportunities}

        for fid, cells in enumerate(fronts):
            cent_r, cent_c = front_centroids[fid]
            is_independent_front = len(fronts) > 1 and fid > 0
            for fr, fc in cells:
                unburned_nbrs = 0
                anchor_adj = False
                out_dr, out_dc = 0.0, 0.0
                for dr, dc in _MOORE8:
                    nr, nc = fr + dr, fc + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    nst = int(cs[nr, nc])
                    if nst in (int(CellState.NON_BURNABLE), int(CellState.BURNED), int(CellState.SUPPRESSED)):
                        anchor_adj = True
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, fr, fc, nr, nc, require_both_orthogonal=True
                    ):
                        continue
                    if bool(unburned_mask[nr, nc]):
                        unburned_nbrs += 1
                        inv = 1.0 / math.hypot(dr, dc)
                        out_dr += dr * inv
                        out_dc += dc * inv

                # Determine dynamic sector type
                is_spot = (fr, fc) in spot_cells_recent or (len(cells) == 1 and len(fronts) > 1)
                cell_slope = float(slope_arr[fr, fc]) if slope_arr is not None else 0.0
                is_terrain_constrained = (not bool(base_trav[fr, fc])) or (cell_slope >= 22.0)

                if is_spot:
                    sec_type = DynamicSectorType.SPOT
                elif is_terrain_constrained:
                    sec_type = DynamicSectorType.TERRAIN_CONSTRAINED
                elif is_independent_front and len(cells) <= 3:
                    sec_type = DynamicSectorType.INDEPENDENT_FRONT
                elif wind_to is not None:
                    wnorm = math.hypot(wind_to[0], wind_to[1])
                    ref_r, ref_c = (wind_to[0] / wnorm, wind_to[1] / wnorm) if wnorm > 1e-6 else (0.0, 0.0)
                    out_norm = math.hypot(out_dr, out_dc)
                    d_cent_r, d_cent_c = float(fr) - cent_r, float(fc) - cent_c
                    cent_norm = math.hypot(d_cent_r, d_cent_c)
                    if out_norm > 1e-6 and cent_norm > 0.5:
                        cos_a = 0.6 * ((d_cent_r * ref_r + d_cent_c * ref_c) / cent_norm) + 0.4 * (
                            (out_dr * ref_r + out_dc * ref_c) / out_norm
                        )
                    elif out_norm > 1e-6:
                        cos_a = (out_dr * ref_r + out_dc * ref_c) / out_norm
                    elif cent_norm > 0.5:
                        cos_a = (d_cent_r * ref_r + d_cent_c * ref_c) / cent_norm
                    else:
                        cos_a = 0.0
                    if cos_a >= 0.40:
                        sec_type = DynamicSectorType.HEAD
                    elif cos_a <= -0.35:
                        sec_type = DynamicSectorType.REAR
                    else:
                        sec_type = DynamicSectorType.FLANK
                else:
                    sec_type = DynamicSectorType.FLANK

                clusters_map.setdefault((fid, sec_type), []).append((fr, fc))

                fuel_val = float(sim_state.fuel_remaining[fr, fc])
                req_e = suppression_config.required_effort_units(fuel_val)
                cur_e = float(current_effort_grid[fr, fc])
                rem_e = max(0.0, req_e - cur_e)
                burnout_t = elapsed_now + (fuel_val / float(fuel_rate)) if fuel_rate > 0.0 else None

                # Estimate cell head ROS & intensity
                head_ros = float(forecast.predicted_ros_m_per_min[fr, fc])
                if head_ros <= 0.0:
                    f_fuel = float(compute_fuel_factor(fuel_val, p_spread))
                    if dataset.fuel_moisture_pct is not None:
                        m_raw = float(dataset.fuel_moisture_pct.data[fr, fc]) * moist_mult
                        f_moist = float(compute_moisture_factor(m_raw, p_spread)) if math.isfinite(m_raw) else 0.5
                    else:
                        f_moist = 0.5
                    if weather_step is not None:
                        from fireline.contracts.weather import wind_from_deg_to_enu_vector

                        we, wn = wind_from_deg_to_enu_vector(float(weather_step.wind_direction_from_deg))
                        f_w, _ = compute_wind_factor(
                            float(weather_step.wind_speed_m_s),
                            float(weather_step.wind_direction_from_deg),
                            we,
                            wn,
                            p_spread,
                        )
                    else:
                        f_w = 1.0
                    head_ros = float(p_spread.base_ros_m_per_min) * f_fuel * f_moist * float(f_w)

                attack_mode = (
                    "HEAD"
                    if sec_type in (DynamicSectorType.HEAD, DynamicSectorType.SPOT)
                    else ("REAR" if sec_type == DynamicSectorType.REAR else "DIRECT_FLANK")
                )
                eff_int = compute_effective_fireline_intensity_kw_per_m(
                    fuel_val,
                    head_ros,
                    attack_mode=attack_mode,
                    flaming_front_surface_fraction=suppression_config.flaming_front_surface_fraction,
                )

                # Local unburned downstream heuristic + forecast attribution
                down_cells = float(forecast.downstream_spread_cells[fr, fc])
                if down_cells <= _EPS:
                    down_cells = float(unburned_nbrs) * 1.5

                # Select tactic cleanly
                if is_spot:
                    tactic = OperationalTactic.SPOT_INTERVENTION
                elif sec_type == DynamicSectorType.HEAD:
                    tactic = (
                        OperationalTactic.HEAD_INTERCEPTION
                        if any(
                            max(abs(fr - sc[0]), abs(fc - sc[1])) <= 1
                            for sc in safe_interception_cells
                        )
                        else OperationalTactic.DIRECT_ATTACK
                    )
                elif sec_type == DynamicSectorType.FLANK:
                    tactic = (
                        OperationalTactic.ANCHOR_ESTABLISHMENT
                        if anchor_adj
                        else OperationalTactic.FLANK_ATTACK
                    )
                elif unburned_nbrs == 0:
                    tactic = OperationalTactic.MOP_UP
                else:
                    tactic = OperationalTactic.DIRECT_ATTACK

                role_w = {
                    DynamicSectorType.SPOT: 4.0,
                    DynamicSectorType.HEAD: 3.5,
                    DynamicSectorType.INDEPENDENT_FRONT: 2.5,
                    DynamicSectorType.FLANK: 2.0,
                    DynamicSectorType.TERRAIN_CONSTRAINED: 1.5,
                    DynamicSectorType.REAR: 0.75,
                }[sec_type]
                anch_bonus = 0.8 if anchor_adj else 0.0
                prog_bonus = 1.2 if cur_e > _EPS else 0.0
                prio = role_w + down_cells + 0.5 * float(unburned_nbrs) + anch_bonus + prog_bonus
                # Penalize cells that already have zero spread risk when active spreaders exist
                if unburned_nbrs == 0:
                    prio *= 0.25

                sec_id = f"F{fid}_{sec_type.value}"
                task_id = f"task_f{fid}_{fr}_{fc}"
                task_obj = HcmapcTask(
                    task_id=task_id,
                    fire_cell=(fr, fc),
                    sector_id=sec_id,
                    sector_type=sec_type,
                    tactic=tactic,
                    required_effort_units=req_e,
                    remaining_effort_units=rem_e,
                    burnout_elapsed_min=burnout_t,
                    predicted_intensity_kw_per_m=eff_int,
                    downstream_spread_cells=down_cells,
                    unburned_neighbors=unburned_nbrs,
                    is_anchor_adjacent=anchor_adj,
                    is_spot=is_spot,
                    priority_score=prio,
                )
                tasks.append(task_obj)
                new_tasks_by_cell[(fr, fc)] = task_obj

        # 3. Merge low-priority residual tasks if active task count exceeds cap,
        # and track splitting for large sectors
        clusters: list[DynamicSectorCluster] = []
        for (fid, s_type), c_list in sorted(clusters_map.items(), key=lambda x: (x[0][0], x[0][1].value)):
            c_arr = np.asarray(c_list, dtype=np.float64)
            sec_tasks = [new_tasks_by_cell[rc] for rc in c_list]
            if len(c_list) > 6:
                self.state["split_count"] = int(self.state["split_count"]) + 1
            clusters.append(
                DynamicSectorCluster(
                    sector_id=f"F{fid}_{s_type.value}",
                    sector_type=s_type,
                    front_id=fid,
                    cells=tuple(sorted(c_list)),
                    centroid_row_col=(float(c_arr[:, 0].mean()), float(c_arr[:, 1].mean())),
                    unburned_adjacent_count=sum(t.unburned_neighbors for t in sec_tasks),
                    max_intensity_kw_per_m=max(t.predicted_intensity_kw_per_m for t in sec_tasks),
                    mean_downstream_cells=float(np.mean([t.downstream_spread_cells for t in sec_tasks])),
                    priority_score=max(t.priority_score for t in sec_tasks),
                )
            )

        # Sort tasks deterministically by priority descending
        tasks.sort(key=lambda t: (-round(t.priority_score, 6), t.fire_cell[0], t.fire_cell[1]))
        max_tasks = self.hc_config.max_candidate_tasks
        if len(tasks) > max_tasks:
            # Merge trailing residual/rear tasks' metadata into the last kept sector representative
            kept = tasks[: max_tasks - 1]
            tail = tasks[max_tasks - 1 :]
            lead = tail[0]
            merged_coords = tuple(t.fire_cell for t in tail[1:])
            kept.append(replace(lead, merged_cells=merged_coords))
            tasks = kept
            self.state["merged_count"] = int(self.state["merged_count"]) + len(merged_coords)

        self.state["active_tasks_by_cell"] = {t.fire_cell: t for t in tasks}
        self.send_message(
            "IncidentCommanderAgent",
            "DYNAMIC_SECTORS_AND_TASKS",
            step=step,
            payload={
                "sector_count": len(clusters),
                "task_count": len(tasks),
                "retired_count": len(retired_ids),
            },
        )
        return tuple(clusters), tuple(tasks), tuple(retired_ids)


class SafetyAgent(HcmapcAgent):
    """Enforces burnover margins, fireline intensity ceilings, and escape clearance."""

    def __init__(self, burnout_safety_margin_min: float = DEFAULT_BURNOUT_SAFETY_MARGIN_MIN) -> None:
        super().__init__(
            "SafetyAgent",
            constraints={
                "crew_max_intensity_kw_per_m": HAND_CREW_MAX_INTENSITY_KW_PER_M,
                "engine_max_intensity_kw_per_m": MECHANIZED_MAX_INTENSITY_KW_PER_M,
                "burnout_safety_margin_min": float(burnout_safety_margin_min),
            },
        )
        self.actions = ("GATE_BID", "FLAG_RETREAT")
        self.burnout_safety_margin_min = float(burnout_safety_margin_min)
        self.state = {"vetoed_bids": 0, "retreat_orders": 0}

    def utility(self, verdict: SafetyGateVerdict) -> float:
        return 1.0 if verdict.permitted else -100.0

    def _unit_intensity_limit(self, unit: AgentRuntimeState) -> float | None:
        prof = getattr(unit.spec, "resource_profile", None)
        if prof is not None and prof.capabilities.max_fireline_intensity_kw_per_m is not None:
            return float(prof.capabilities.max_fireline_intensity_kw_per_m)
        cat = unit.spec.resource_category
        if cat in (ResourceCategory.GROUND_CREW, ResourceCategory.SPECIALIST_SUPPRESSION_TEAM):
            return HAND_CREW_MAX_INTENSITY_KW_PER_M
        if cat in (ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER):
            return MECHANIZED_MAX_INTENSITY_KW_PER_M
        return None

    def decision_policy(
        self,
        unit: AgentRuntimeState,
        task: HcmapcTask,
        engagement_cell: tuple[int, int],
        *,
        eta_minutes: float,
        elapsed_now_minutes: float,
        forecast: PredictiveFireForecast,
        sim_state: SimulationState,
        step: int,
    ) -> SafetyGateVerdict:
        reasons: list[str] = []
        unit_limit = self._unit_intensity_limit(unit)
        attack_mode = (
            "HEAD"
            if task.sector_type in (DynamicSectorType.HEAD, DynamicSectorType.SPOT)
            else ("REAR" if task.sector_type == DynamicSectorType.REAR else "DIRECT_FLANK")
        )
        fuel_val = float(sim_state.fuel_remaining[task.fire_cell[0], task.fire_cell[1]])
        ros_val = max(0.5, float(forecast.predicted_ros_m_per_min[task.fire_cell[0], task.fire_cell[1]]))
        gate = check_intensity_safety_gate(
            max_fireline_intensity_kw_per_m=unit_limit,
            fuel_load_kg_m2=fuel_val,
            head_ros_m_per_min=ros_val,
            attack_mode=attack_mode,
        )
        eff_int = min(task.predicted_intensity_kw_per_m, gate.effective_intensity_kw_per_m)
        if unit_limit is not None and eff_int > unit_limit + 1e-9:
            reasons.append(
                f"INTENSITY_EXCEEDS_SAFETY_LIMIT({eff_int:.1f}>{unit_limit:.1f})"
            )

        # Burnover margin check at engagement cell
        er, ec = engagement_cell
        eng_arr_min = float(forecast.fire_arrival_time_minutes[er, ec])
        if math.isfinite(eng_arr_min) and eng_arr_min > 0.0:
            # Engagement cell is predicted to ignite before or soon after arrival
            if eng_arr_min < eta_minutes + self.burnout_safety_margin_min:
                reasons.append("ENGAGEMENT_CELL_BURNOVER_RISK")

        burn_t = task.burnout_elapsed_min
        if burn_t is not None:
            margin_min = (burn_t - (elapsed_now_minutes + eta_minutes))
        else:
            margin_min = 60.0

        # Escape route clearance: engagement cell has at least one non-burning neighbor
        rows, cols = sim_state.shape
        cs = sim_state.cell_state
        escape_ok = False
        for dr, dc in _MOORE8:
            nr, nc = er + dr, ec + dc
            if 0 <= nr < rows and 0 <= nc < cols and int(cs[nr, nc]) != int(CellState.BURNING):
                escape_ok = True
                break
        if not escape_ok:
            reasons.append("NO_ESCAPE_ROUTE_CLEAR")

        permitted = len(reasons) == 0
        requires_retreat = (not permitted) and (unit.status in (UnitStatus.MOVING, UnitStatus.SUPPRESSING))
        if not permitted:
            self.state["vetoed_bids"] = int(self.state["vetoed_bids"]) + 1
            if requires_retreat:
                self.state["retreat_orders"] = int(self.state["retreat_orders"]) + 1
                self.send_message(
                    unit.unit_id,
                    "SAFETY_RETREAT_ADVISORY",
                    step=step,
                    payload={"fire_cell": list(task.fire_cell), "reasons": list(reasons)},
                )
        return SafetyGateVerdict(
            unit_id=unit.unit_id,
            fire_cell=task.fire_cell,
            engagement_cell=engagement_cell,
            permitted=permitted,
            requires_retreat=requires_retreat,
            effective_intensity_kw_per_m=eff_int,
            unit_max_intensity_kw_per_m=unit_limit,
            burnout_margin_minutes=margin_min,
            escape_route_clear=escape_ok,
            reasons=tuple(reasons),
        )


class LogisticsAndRecoveryAgent(HcmapcAgent):
    """Manages depot mobilisations, water-source refills, tender transfers & NWCG 2:1 rest."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "LogisticsAndRecoveryAgent",
            constraints={"nwcg_work_rest_ratio": NWCG_WORK_REST_RATIO},
        )
        self.actions = ("SCHEDULE_REFILL", "SCHEDULE_REST", "TENDER_TRANSFER", "MOBILISE_RESERVE")
        self.hc_config = config or HcmapcConfig()
        self.state = {"refills_scheduled": 0, "rests_scheduled": 0, "mobilisations_requested": 0}

    def utility(self, plan: LogisticsSchedulePlan) -> float:
        return float(len(plan.mobilisations) + len(plan.refills))

    def units_needing_rest(
        self,
        states: Mapping[str, AgentRuntimeState],
        fatigue_fractions: Mapping[str, float],
    ) -> tuple[str, ...]:
        needing: list[str] = []
        thresh = float(self.hc_config.fatigue_rest_threshold_fraction)
        for uid in sorted(states):
            u = states[uid]
            if u.status == UnitStatus.UNAVAILABLE:
                continue
            fat = float(fatigue_fractions.get(uid, 0.0))
            if fat >= thresh - 1e-9 or u.lifecycle_state == ResourceLifecycleState.RECOVERING:
                needing.append(uid)
        return tuple(needing)

    def decision_policy(
        self,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        tasks: Sequence[HcmapcTask],
        *,
        logistics_manager: LogisticsRuntimeManager | None,
        fatigue_fractions: Mapping[str, float],
        traversability_policy: TraversabilityPolicy,
        dijkstra_cache: StaticDijkstraCache,
        mobilise_count: int = 0,
        last_mobilise_step: int | None = None,
        committed_unit_ids: frozenset[str] | set[str] = frozenset(),
        fire_arrival_min_grid: np.ndarray | None = None,
        step: int,
        elapsed_minutes: float,
    ) -> tuple[LogisticsSchedulePlan | None, tuple[str, ...], dict[str, Any]]:
        if logistics_manager is None:
            rest_ids = self.units_needing_rest(
                decision_ckpt.controller_snapshot.states if decision_ckpt.controller_snapshot else {},
                fatigue_fractions,
            )
            return None, rest_ids, {"water_refill_requests": [], "mobilisations": []}

        ctrl = decision_ckpt.controller_snapshot
        assert ctrl is not None
        sim_state = decision_ckpt.current_state
        active_fire_mask = sim_state.cell_state == int(CellState.BURNING)
        occupied = {u.position for u in ctrl.states.values()}

        # 1. Cancellations when fire is extinguished
        cancellations: list[str] = []
        if sim_state.burning_count == 0:
            for rid in sorted(logistics_manager.records):
                rec = logistics_manager.records[rid]
                if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                    cancellations.append(rid)

        # 2. Water refill planning for depleted or low-water refillable incident apparatus
        refills: list[RefillPlanDecision] = []
        if logistics_manager.network.water_access_points:
            for uid in sorted(ctrl.states):
                if uid in committed_unit_ids:
                    continue
                u = ctrl.states[uid]
                if u.status != UnitStatus.AVAILABLE or u.remaining_cooldown_minutes > _EPS:
                    continue
                if u.lifecycle_state != ResourceLifecycleState.AVAILABLE:
                    continue
                rec_log = logistics_manager.records.get(uid)
                if rec_log is None or rec_log.lifecycle_state != ResourceLifecycleState.AVAILABLE:
                    continue
                if u.water_tank_capacity_litres is None or u.remaining_water_litres is None:
                    continue
                pkg = u.spec.as_resource_package()
                if pkg.capabilities.refill_compatible is not True:
                    continue
                ratio = float(u.remaining_water_litres) / max(1e-9, float(u.water_tank_capacity_litres))
                # Trigger refill immediately if empty or below trigger threshold when idle
                lpu = pkg.capabilities.litres_per_suppression_unit
                min_task_litres = (
                    min((t.remaining_effort_units for t in tasks), default=18.0) * float(lpu)
                    if lpu is not None
                    else 0.0
                )
                cannot_finish_task = (
                    lpu is not None and float(u.remaining_water_litres) + 1e-6 < min_task_litres
                )
                if not (ratio <= self.hc_config.water_refill_trigger_fraction or cannot_finish_task):
                    continue
                deficit = max(0.0, float(u.water_tank_capacity_litres) - float(u.remaining_water_litres))
                if deficit <= _EPS:
                    continue
                best_rf: tuple[float, RefillPlanDecision] | None = None
                for ap in logistics_manager.network.water_access_points:
                    ok_pkg, _ = ap.supports_package(pkg)
                    if not ok_pkg:
                        continue
                    src = logistics_manager.water_sources.get(ap.source_id)
                    if src is None or src.operational_status != StagingStatus.OPERATIONAL:
                        continue
                    if not src.is_assumed_inexhaustible and (
                        src.available_water_litres is None or src.available_water_litres <= _EPS
                    ):
                        continue
                    rt = logistics_manager.route_cache.find_route(
                        start=u.position,
                        goal=(ap.row, ap.col),
                        dataset=dataset,
                        constraints=u.movement_constraints,
                        policy=traversability_policy,
                        travel_speed_m_s=float(u.travel_speed_m_s),
                        active_fire_mask=active_fire_mask,
                        occupied_cells=occupied - {u.position},
                    )
                    if rt is None:
                        continue
                    fill_l = (
                        deficit
                        if src.is_assumed_inexhaustible
                        else min(deficit, float(src.available_water_litres or 0.0))
                    )
                    fill_min = fill_l / float(ap.extraction_rate_litres_per_min)
                    tot_min = rt.estimated_travel_minutes + fill_min
                    dec = RefillPlanDecision(
                        resource_id=uid,
                        access_id=ap.access_id,
                        source_id=ap.source_id,
                        travel_eta_minutes=rt.estimated_travel_minutes,
                        fill_duration_minutes=fill_min,
                        refill_litres=fill_l,
                        total_return_minutes=tot_min,
                    )
                    if best_rf is None or tot_min < best_rf[0]:
                        best_rf = (tot_min, dec)
                if best_rf is not None:
                    refills.append(best_rf[1])

        # 3. Reserve mobilisation from finite depot inventory when commander requests > 0
        mobilisations: list[MobilisationCandidateDecision] = []
        can_mobilise = (
            mobilise_count > 0
            and bool(tasks)
            and (
                last_mobilise_step is None
                or (step - last_mobilise_step) >= self.hc_config.reserve_mobilisation_cooldown_steps
            )
        )
        if can_mobilise:
            staged_avail = [
                rec
                for rec in sorted(logistics_manager.records.values(), key=lambda r: r.resource_id)
                if rec.location_kind == ResourceLocationKind.STAGING_DEPOT
                and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
                and rec.depot_id is not None
            ]
            depot_bay_used: dict[str, int] = {}
            for rec in logistics_manager.records.values():
                if rec.depot_id is not None and rec.lifecycle_state == ResourceLifecycleState.MOBILISING:
                    depot_bay_used[rec.depot_id] = depot_bay_used.get(rec.depot_id, 0) + 1

            arr_min_grid = fire_arrival_min_grid
            rows_g, cols_g = dataset.grid.shape
            ranked_cands: list[tuple[float, float, MobilisationCandidateDecision]] = []
            for rec in staged_avail:
                assert rec.depot_id is not None
                depot = logistics_manager.network.depot_by_id(rec.depot_id)
                if depot.operational_status != StagingStatus.OPERATIONAL:
                    continue
                caps = rec.package.capabilities
                if caps.travel_speed_m_s is None:
                    continue
                # Support-only tenders (no suppression rate) are mobilised only if incident has refillable engines
                has_suppression_cap = (
                    caps.suppression_rate_units_per_min is not None
                    and float(caps.suppression_rate_units_per_min) > 0.0
                    and caps.suppression_capacity_units is not None
                    and float(caps.suppression_capacity_units) > 0.0
                )
                if not has_suppression_cap:
                    continue
                cons = MovementConstraints(
                    allow_water_traversal=bool(caps.allow_water_traversal),
                    max_traversable_slope_deg=float(caps.max_traversable_slope_deg),
                    allow_active_fire_traversal=bool(caps.allow_active_fire_traversal),
                )
                app_type = rec.package.apparatus.apparatus_type if rec.package.apparatus else None
                mob_mode = resolve_mobility_mode(
                    rec.package.category,
                    apparatus_type=app_type,
                    phase10_terrain_physics=traversability_policy.phase10_terrain_physics,
                )
                req_road = mob_mode == MobilityMode.ROAD_ONLY_VEHICLE
                trav = build_traversability_grid(
                    dataset,
                    unit_constraints=cons,
                    policy=traversability_policy,
                    active_fire_mask=active_fire_mask,
                    occupied_cells=occupied - {rec.current_position},
                    agent_category=rec.package.category,
                    require_road_access=req_road,
                    mobility_mode=mob_mode,
                    apparatus_type=app_type,
                )
                dmap = get_cached_static_dijkstra_map(
                    rec.current_position,
                    trav,
                    dataset.grid,
                    agent_category=rec.package.category,
                    require_road_access=req_road,
                    allow_start_blocked=True,
                    cache=dijkstra_cache,
                )
                delay_min = depot.mobilisation_delay_for(rec.package.category)
                best_for_rec: tuple[float, float, MobilisationCandidateDecision] | None = None
                for t in tasks[:10]:
                    if (
                        caps.max_fireline_intensity_kw_per_m is not None
                        and t.predicted_intensity_kw_per_m > float(caps.max_fireline_intensity_kw_per_m) + 1e-6
                    ):
                        continue
                    # Pick safe staging ring (1-3 cells out) so destination doesn't ignite during transit
                    fr, fc = t.fire_cell
                    cand_staging: list[tuple[int, int, int]] = []
                    for rad in (2, 3, 1):
                        for dr in range(-rad, rad + 1):
                            for dc in range(-rad, rad + 1):
                                if max(abs(dr), abs(dc)) != rad:
                                    continue
                                sr, sc = fr + dr, fc + dc
                                if not (0 <= sr < rows_g and 0 <= sc < cols_g):
                                    continue
                                if not trav.is_traversable(sr, sc):
                                    continue
                                if int(sim_state.cell_state[sr, sc]) != int(CellState.UNBURNED) and int(
                                    sim_state.cell_state[sr, sc]
                                ) != int(CellState.NON_BURNABLE):
                                    continue
                                cand_staging.append((rad, sr, sc))
                    cand_staging.sort(key=lambda x: (0 if x[0] == 2 else (1 if x[0] == 3 else 2), x[1], x[2]))
                    for rad, sr, sc in cand_staging[:12]:
                        ec = (sr, sc)
                        rt = dmap.reconstruct_route(
                            ec, trav, dataset.grid, float(caps.travel_speed_m_s)
                        )
                        if rt is None:
                            continue
                        tot_eta = delay_min + rt.estimated_travel_minutes
                        if arr_min_grid is not None:
                            fire_arr = float(arr_min_grid[sr, sc])
                            if math.isfinite(fire_arr) and fire_arr <= tot_eta + 12.0:
                                continue
                        eff_rate = float(caps.suppression_rate_units_per_min or 1.0) * float(
                            caps.suppression_effectiveness or 1.0
                        )
                        score = (t.priority_score * eff_rate) / max(1.0, tot_eta)
                        if rad >= 2:
                            score *= 1.15
                        dec = MobilisationCandidateDecision(
                            resource_id=rec.resource_id,
                            depot_id=depot.depot_id,
                            destination_cell=ec,
                            task_id=t.task_id,
                            mobilisation_delay_min=delay_min,
                            travel_eta_minutes=rt.estimated_travel_minutes,
                            total_eta_minutes=tot_eta,
                            expected_spread_prevented_cells=t.downstream_spread_cells,
                        )
                        if best_for_rec is None or score > best_for_rec[0]:
                            best_for_rec = (score, -tot_eta, dec)
                        break
                if best_for_rec is not None:
                    ranked_cands.append(best_for_rec)

            ranked_cands.sort(key=lambda x: (-round(x[0], 6), -round(x[1], 4), x[2].resource_id))
            used_rids: set[str] = set()
            for _, _, dec in ranked_cands:
                if len(mobilisations) >= mobilise_count:
                    break
                if dec.resource_id in used_rids:
                    continue
                depot = logistics_manager.network.depot_by_id(dec.depot_id)
                cur_bays = depot_bay_used.get(dec.depot_id, 0)
                if (
                    depot.max_concurrent_mobilisations is not None
                    and cur_bays >= depot.max_concurrent_mobilisations
                ):
                    continue
                mobilisations.append(dec)
                used_rids.add(dec.resource_id)
                depot_bay_used[dec.depot_id] = cur_bays + 1

        rest_ids = self.units_needing_rest(ctrl.states, fatigue_fractions)
        self.state["refills_scheduled"] = int(self.state["refills_scheduled"]) + len(refills)
        self.state["rests_scheduled"] = int(self.state["rests_scheduled"]) + len(rest_ids)
        self.state["mobilisations_requested"] = int(self.state["mobilisations_requested"]) + len(
            mobilisations
        )

        if mobilisations or refills or cancellations:
            plan: LogisticsSchedulePlan | None = LogisticsSchedulePlan(
                step=step,
                elapsed_minutes=elapsed_minutes,
                mobilisations=tuple(mobilisations),
                cancellations=tuple(cancellations),
                refills=tuple(refills),
            )
            self.send_message(
                "IncidentCommanderAgent",
                "LOGISTICS_PLAN_PROPOSED",
                step=step,
                payload={
                    "mobilisations": [m.resource_id for m in mobilisations],
                    "refills": [r.resource_id for r in refills],
                    "rest_units": list(rest_ids),
                },
            )
        else:
            plan = None

        summary = {
            "mobilisations": [m.to_dict() for m in mobilisations],
            "refills": [r.to_dict() for r in refills],
            "cancellations": cancellations,
            "rest_units": list(rest_ids),
        }
        return plan, rest_ids, summary


class FieldResourceAgent(HcmapcAgent):
    """Base Contract-Net bidder for GroundCrewAgent, EngineAgent, and WaterTenderAgent."""

    def __init__(
        self,
        agent_role: str,
        supported_categories: tuple[ResourceCategory, ...],
        *,
        config: HcmapcConfig,
    ) -> None:
        super().__init__(
            agent_role,
            constraints={
                "supported_categories": tuple(c.value for c in supported_categories),
                "no_suppression_before_arrival": True,
            },
        )
        self.actions = ("SUBMIT_CONTRACT_NET_BID", "HOLD_OR_RECOVER")
        self.supported_categories = supported_categories
        self.hc_config = config

    def utility(self, bid: ContractNetBid) -> float:
        return float(bid.utility_score)

    def decision_policy(
        self,
        unit: AgentRuntimeState,
        tasks: Sequence[HcmapcTask],
        *,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        forecast: PredictiveFireForecast,
        safety_agent: SafetyAgent,
        traversability_policy: TraversabilityPolicy,
        dijkstra_cache: StaticDijkstraCache,
        fatigue_fraction: float,
        reserved_cells: set[tuple[int, int]],
        elapsed_now: float,
        step: int,
    ) -> tuple[ContractNetBid, ...]:
        prof = getattr(unit.spec, "resource_profile", None)
        lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
        usable_cap = float(unit.remaining_capacity_units)
        if (
            unit.water_tank_capacity_litres is not None
            and unit.remaining_water_litres is not None
            and lpu is not None
            and float(lpu) > 0.0
        ):
            usable_cap = min(usable_cap, float(unit.remaining_water_litres) / float(lpu))

        fat_mult = compute_fatigue_productivity_multiplier(
            fatigue_fraction,
            threshold_fraction=self.hc_config.fatigue_rest_threshold_fraction,
        )
        eff_rate = (
            float(unit.suppression_rate_units_per_min)
            * float(unit.suppression_effectiveness)
            * fat_mult
        )
        if eff_rate <= _EPS or usable_cap <= _EPS:
            return ()

        cs_now = decision_ckpt.current_state.cell_state
        active_fire_mask = cs_now == int(CellState.BURNING)
        other_occ = reserved_cells - {unit.position}

        app_type = prof.apparatus.apparatus_type if (prof is not None and prof.apparatus is not None) else None
        mob_mode = resolve_mobility_mode(
            unit.spec.resource_category,
            apparatus_type=app_type,
            phase10_terrain_physics=traversability_policy.phase10_terrain_physics,
        )
        req_road = mob_mode == MobilityMode.ROAD_ONLY_VEHICLE
        dcfg_range = int(decision_ckpt.controller_snapshot.config.dispatch.engagement_range_cells) if decision_ckpt.controller_snapshot is not None else 1
        eng_r = (
            min(dcfg_range, int(prof.capabilities.effective_range_cells))
            if (prof is not None and prof.capabilities.effective_range_cells is not None)
            else dcfg_range
        )
        base_trav, comp_labels = get_static_traversability_components(
            dataset,
            unit_constraints=unit.movement_constraints,
            policy=traversability_policy,
            agent_category=unit.spec.resource_category,
            require_road_access=req_road,
            mobility_mode=mob_mode,
            apparatus_type=app_type,
        )
        u_comp = int(comp_labels[unit.position]) if bool(base_trav[unit.position]) else 0
        if u_comp <= 0 and not req_road:
            return ()

        trav_grid = build_traversability_grid(
            dataset,
            unit_constraints=unit.movement_constraints,
            policy=traversability_policy,
            active_fire_mask=active_fire_mask,
            occupied_cells=other_occ,
            agent_category=unit.spec.resource_category,
            require_road_access=req_road,
            mobility_mode=mob_mode,
            apparatus_type=app_type,
        )
        dmap = get_cached_static_dijkstra_map(
            unit.position,
            trav_grid,
            dataset.grid,
            agent_category=unit.spec.resource_category,
            require_road_access=req_road,
            allow_start_blocked=True,
            cache=dijkstra_cache,
        )

        bids: list[ContractNetBid] = []
        allow_coalitions = bool(self.hc_config.allow_cooperative_coalitions)

        for task in tasks:
            fr, fc = task.fire_cell
            # Filter out tasks on unreachable components quickly
            if u_comp > 0:
                rows, cols = dataset.grid.shape
                r0, r1 = max(0, fr - eng_r), min(rows, fr + eng_r + 1)
                c0, c1 = max(0, fc - eng_r), min(cols, fc + eng_r + 1)
                if not bool((comp_labels[r0:r1, c0:c1] == u_comp).any()):
                    continue

            engs = find_engagement_cells(
                task.fire_cell,
                trav_grid,
                dataset.grid,
                engagement_range_cells=eng_r,
                allow_direct_target_cell_fallback=(eng_r == 0),
                occupied_cells=other_occ,
                unit_position=unit.position,
            )
            if not engs:
                continue

            best_opt: tuple[float, tuple[int, int], PlannedRoute] | None = None
            for ec, _ in engs:
                if u_comp > 0 and int(comp_labels[ec]) != u_comp:
                    continue
                rt = dmap.reconstruct_route(ec, trav_grid, dataset.grid, float(unit.travel_speed_m_s))
                if rt is None:
                    continue
                if best_opt is None or rt.estimated_travel_minutes < best_opt[0]:
                    best_opt = (rt.estimated_travel_minutes, ec, rt)
            if best_opt is None:
                continue

            eta_min, ec, rt = best_opt
            safety_verdict = safety_agent.decision_policy(
                unit,
                task,
                ec,
                eta_minutes=eta_min,
                elapsed_now_minutes=elapsed_now,
                forecast=forecast,
                sim_state=decision_ckpt.current_state,
                step=step,
            )
            if not safety_verdict.permitted:
                continue

            req_rem = task.remaining_effort_units
            # Solo feasibility vs coalition partial contribution
            solo_feasible = usable_cap * float(unit.suppression_effectiveness) >= req_rem - 1e-6
            if not solo_feasible and not allow_coalitions:
                continue

            work_min = req_rem / eff_rate
            comp_min = elapsed_now + eta_min + work_min
            if task.burnout_elapsed_min is not None:
                margin_min = task.burnout_elapsed_min - (elapsed_now + eta_min)
                is_reposition = False
                if margin_min < self.hc_config.burnout_safety_margin_min - 1e-6:
                    # Distant foot crews/units that cannot reach current cells before burnout
                    # can still advance safely along the route toward the active perimeter
                    # (REPOSITION) when no close targets exist, without ever suppressing early.
                    if eta_min > 15.0 and task.unburned_neighbors > 0:
                        is_reposition = True
                    else:
                        continue
                if (
                    not is_reposition
                    and solo_feasible
                    and comp_min > task.burnout_elapsed_min + 1e-6
                    and not allow_coalitions
                ):
                    continue
            else:
                margin_min = 60.0
                is_reposition = False

            tactic = OperationalTactic.REPOSITION if is_reposition else task.tactic
            if not is_reposition and unit.spec.resource_category in (
                ResourceCategory.FIRE_ENGINE,
                ResourceCategory.WATER_TENDER,
            ) and lpu is not None and tactic == OperationalTactic.DIRECT_ATTACK:
                tactic = OperationalTactic.WATER_APPLICATION

            water_need = (
                min(usable_cap, req_rem / max(1e-9, float(unit.suppression_effectiveness))) * float(lpu)
                if lpu is not None
                else None
            )

            # Marginal benefit combines task priority, speed of arrival, and solo completion bonus
            steps_to_done = max(1, int(math.ceil((eta_min + work_min) / float(decision_ckpt.config.step_minutes))))
            capture_frac = 1.0 if steps_to_done == 1 else max(0.30, 1.0 / (1.0 + 0.30 * (steps_to_done - 1)))
            marg_benefit = task.priority_score * capture_frac
            if is_reposition:
                marg_benefit = 0.25 * task.priority_score
            elif solo_feasible and (task.burnout_elapsed_min is None or comp_min <= task.burnout_elapsed_min + 1e-6):
                marg_benefit += 1.5
            # Slight preference for keeping fast apparatus vs foot crews well-matched
            if unit.spec.resource_category == ResourceCategory.GROUND_CREW and task.sector_type == DynamicSectorType.FLANK:
                marg_benefit += 0.35
            elif unit.spec.resource_category == ResourceCategory.FIRE_ENGINE and task.sector_type in (
                DynamicSectorType.HEAD,
                DynamicSectorType.SPOT,
            ):
                marg_benefit += 0.45

            utility_val = marg_benefit - 0.05 * eta_min - 0.002 * (rt.total_distance_m / 100.0)
            bids.append(
                ContractNetBid(
                    unit_id=unit.unit_id,
                    agent_role=self.agent_name,
                    task_id=task.task_id,
                    fire_cell=task.fire_cell,
                    engagement_cell=ec,
                    tactic=tactic,
                    route=rt,
                    eta_minutes=eta_min,
                    effective_rate_units_per_min=eff_rate,
                    usable_capacity_units=usable_cap,
                    expected_completion_minutes=comp_min,
                    burnout_margin_minutes=margin_min,
                    water_required_litres=water_need,
                    marginal_benefit_score=marg_benefit,
                    utility_score=utility_val,
                    safe=True,
                )
            )

        bids.sort(key=lambda b: (-round(b.utility_score, 6), b.eta_minutes, b.fire_cell))
        return tuple(bids)


class GroundCrewAgent(FieldResourceAgent):
    """Contract-Net agent for foot hand crews and specialist ground modules."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "GroundCrewAgent",
            (
                ResourceCategory.GROUND_CREW,
                ResourceCategory.SPECIALIST_SUPPRESSION_TEAM,
                ResourceCategory.ABSTRACT_LEGACY_UNIT,
                ResourceCategory.CUSTOM_SUPPRESSION_RESOURCE,
            ),
            config=config or HcmapcConfig(),
        )


class EngineAgent(FieldResourceAgent):
    """Contract-Net agent for Type 1/3/4/5/6 wildland/structural fire engines."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "EngineAgent",
            (ResourceCategory.FIRE_ENGINE,),
            config=config or HcmapcConfig(),
        )


class WaterTenderAgent(FieldResourceAgent):
    """Contract-Net agent for support & tactical water tenders."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "WaterTenderAgent",
            (ResourceCategory.WATER_TENDER,),
            config=config or HcmapcConfig(),
        )


class IncidentCommanderAgent(HcmapcAgent):
    """Top-level HC-MAPC coordinator executing Contract-Net, coalitions & extinction verification."""

    def __init__(self, config: HcmapcConfig | None = None) -> None:
        super().__init__(
            "IncidentCommanderAgent",
            constraints={"causal_only": True, "zero_duplicate_targets": True},
        )
        self.actions = (
            "COORDINATE_CONTRACT_NET",
            "ASSEMBLE_COALITION",
            "TRIGGER_RESERVE_MOBILISATION",
            "VERIFY_EXTINCTION",
        )
        self.hc_config = config or HcmapcConfig()
        self.intelligence_agent = FireBehaviourIntelligenceAgent(
            PredictiveFireConfig(
                horizon_minutes=self.hc_config.predictive_horizon_minutes,
                use_cache=self.hc_config.use_prediction_cache,
            )
        )
        self.sector_agent = DynamicSectorAgent(self.hc_config)
        self.safety_agent = SafetyAgent(self.hc_config.burnout_safety_margin_min)
        self.logistics_agent = LogisticsAndRecoveryAgent(self.hc_config)
        self.ground_crew_agent = GroundCrewAgent(self.hc_config)
        self.engine_agent = EngineAgent(self.hc_config)
        self.water_tender_agent = WaterTenderAgent(self.hc_config)
        self.dijkstra_cache = StaticDijkstraCache(max_entries=256)
        self.state = {
            "last_replan_step": None,
            "last_weather": None,
            "last_burning_count": 0,
            "last_deployable_ids": (),
            "last_mobilise_step": None,
            "total_reserves_mobilised": 0,
            "replan_count": 0,
        }

    def utility(self, dispatch_plan: DispatchPlan, forecast: PredictiveFireForecast) -> float:
        return float(len(dispatch_plan.decisions)) - 0.1 * float(
            forecast.expected_perimeter_growth_ha_per_step
        )

    def _select_bidder_for_unit(self, unit: AgentRuntimeState) -> FieldResourceAgent:
        cat = unit.spec.resource_category
        if cat == ResourceCategory.FIRE_ENGINE:
            return self.engine_agent
        if cat == ResourceCategory.WATER_TENDER:
            return self.water_tender_agent
        return self.ground_crew_agent

    def _should_replan(
        self,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        *,
        weather_step: WeatherStep | None,
        fatigue_fractions: Mapping[str, float],
        prev_step: int | None,
    ) -> tuple[bool, tuple[str, ...]]:
        step = int(decision_ckpt.next_step_index)
        ctrl = decision_ckpt.controller_snapshot
        assert ctrl is not None
        burning_now = int(decision_ckpt.current_state.burning_count)
        reasons: list[str] = []

        if self.state["last_replan_step"] is None:
            reasons.append("INITIAL_HC_MAPC_PLAN")
        if burning_now == 0 and int(self.state["last_burning_count"]) > 0:
            reasons.append("FIRE_EXTINGUISHED")
        elif burning_now > 0 and int(self.state["last_burning_count"]) == 0:
            reasons.append("NEW_IGNITION_DETECTED")

        # Event-triggered replanning: spot ignition, wind shift, rapid growth, depot arrival,
        # water depletion, fatigue threshold, assignment cancellation
        if prev_step is not None:
            if any(
                ev.event_type == SimulationEventType.SPOT_IGNITION and prev_step < int(ev.step) <= step
                for ev in decision_ckpt.simulation_events
            ):
                reasons.append("SPOT_IGNITION")
            if any(
                ev.event_type.value in ("ASSIGNMENT_CANCELLED", "OCCUPANCY_CONFLICT_RESOLVED")
                and prev_step <= int(ev.step) <= step
                for ev in decision_ckpt.agent_events
            ):
                reasons.append("TASK_OR_ROUTE_FAILURE")

        if weather_step is not None:
            cur_w = (float(weather_step.wind_direction_from_deg), float(weather_step.wind_speed_m_s))
            prev_w = self.state["last_weather"]
            if prev_w is not None:
                ang_d = abs(((cur_w[0] - prev_w[0] + 540.0) % 360.0) - 180.0)
                spd_d = abs(cur_w[1] - prev_w[1])
                if (
                    ang_d >= self.hc_config.wind_shift_angle_threshold_deg
                    or spd_d >= self.hc_config.wind_shift_speed_delta_m_s
                ):
                    reasons.append("WIND_SHIFT")

        prev_b = int(self.state["last_burning_count"])
        if burning_now > 0 and prev_b > 0:
            if abs(burning_now - prev_b) / float(prev_b) >= self.hc_config.rapid_growth_rel_delta:
                reasons.append("RAPID_FIRE_GROWTH")

        deployable_now = tuple(
            uid
            for uid in sorted(ctrl.states)
            if ctrl.states[uid].status == UnitStatus.AVAILABLE
            and ctrl.states[uid].remaining_cooldown_minutes <= _EPS
            and ctrl.states[uid].remaining_capacity_units >= 1e-6
        )
        if deployable_now != tuple(self.state["last_deployable_ids"]):
            reasons.append("FLEET_AVAILABILITY_OR_ARRIVAL_CHANGED")

        for uid, u in ctrl.states.items():
            if float(fatigue_fractions.get(uid, 0.0)) >= self.hc_config.fatigue_rest_threshold_fraction:
                reasons.append("FATIGUE_THRESHOLD")
                break
            if (
                u.water_tank_capacity_litres is not None
                and u.remaining_water_litres is not None
                and u.remaining_water_litres <= _EPS
            ):
                reasons.append("WATER_DEPLETION")
                break

        if burning_now > 0 and (
            self.state["last_replan_step"] is None
            or (step - int(self.state["last_replan_step"])) >= self.hc_config.replan_interval_steps
        ):
            reasons.append("PERIODIC_HORIZON_STRIDE")

        return (len(reasons) > 0), tuple(dict.fromkeys(reasons))

    def decision_policy(
        self,
        decision_ckpt: SimulationCheckpoint,
        dataset: FirelineDataset,
        *,
        weather_timeline: WeatherTimeline | None,
        fatigue_fractions: Mapping[str, float],
        prev_step: int | None,
        traversability_policy: TraversabilityPolicy,
    ) -> dict[str, Any]:
        step = int(decision_ckpt.next_step_index)
        dt_min = float(decision_ckpt.config.step_minutes)
        elapsed_now = float(step) * dt_min
        ctrl = decision_ckpt.controller_snapshot
        assert ctrl is not None
        log_mgr: LogisticsRuntimeManager | None = getattr(ctrl, "logistics_manager", None)

        ws_resolved, _, _ = _resolve_interval_weather(
            dataset,
            step,
            cfg=decision_ckpt.config,
            model=decision_ckpt.spread_model_snapshot,
            weather_timeline_override=weather_timeline,
            decision_step=step,
            causal_only=True,
        )

        # Clear step messages
        for ag in (
            self,
            self.intelligence_agent,
            self.sector_agent,
            self.safety_agent,
            self.logistics_agent,
            self.ground_crew_agent,
            self.engine_agent,
            self.water_tender_agent,
        ):
            ag.communication.clear()

        should_replan, trigger_reasons = self._should_replan(
            decision_ckpt,
            dataset,
            weather_step=ws_resolved,
            fatigue_fractions=fatigue_fractions,
            prev_step=prev_step,
        )

        forecast, interception = self.intelligence_agent.decision_policy(
            decision_ckpt,
            dataset,
            weather_timeline=weather_timeline,
        )

        spot_recent = {
            (int(ev.metadata.get("target_row", -1)), int(ev.metadata.get("target_col", -1)))
            for ev in decision_ckpt.simulation_events
            if ev.event_type == SimulationEventType.SPOT_IGNITION
            and (step - int(ev.step)) <= 3
            and "target_row" in ev.metadata
            and "target_col" in ev.metadata
        }

        clusters, tasks, retired_ids = self.sector_agent.decision_policy(
            decision_ckpt,
            dataset,
            forecast,
            interception,
            weather_step=ws_resolved,
            suppression_config=ctrl.config.suppression,
            current_effort_grid=ctrl.suppression_effort,
            spot_cells_recent=spot_recent,
            traversability_policy=traversability_policy,
        )

        # Safety check on currently committed missions (task continuity vs retreat)
        retreat_units: set[str] = set()
        task_by_cell = {t.fire_cell: t for t in tasks}
        for uid in sorted(ctrl.states):
            u = ctrl.states[uid]
            if u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING) and u.assigned_target is not None:
                fc_cur = u.assigned_target.fire_cell
                t_cur = task_by_cell.get(fc_cur)
                if t_cur is not None:
                    verdict = self.safety_agent.decision_policy(
                        u,
                        t_cur,
                        u.assigned_target.engagement_cell,
                        eta_minutes=0.0,
                        elapsed_now_minutes=elapsed_now,
                        forecast=forecast,
                        sim_state=decision_ckpt.current_state,
                        step=step,
                    )
                    if verdict.requires_retreat:
                        retreat_units.add(uid)

        # Identify units resting due to NWCG 2:1 fatigue or already committed
        rest_needed = set(self.logistics_agent.units_needing_rest(ctrl.states, fatigue_fractions))

        # Collect eligible deployable units & generate Contract-Net bids.
        # Reserve engagement cells for ALL units with a non-None assigned_target
        # (including COOLDOWN/RESTING) to mirror MultiAgentController._validate_forced_dispatch_plan.
        reserved_cells: set[tuple[int, int]] = {u.position for u in ctrl.states.values()}
        claimed_targets: dict[tuple[int, int], list[str]] = {}
        controller_target_claims: dict[tuple[int, int], int] = {}
        for uid, u in ctrl.states.items():
            if u.assigned_target is not None:
                fc_c = u.assigned_target.fire_cell
                controller_target_claims[fc_c] = controller_target_claims.get(fc_c, 0) + 1
                reserved_cells.add(u.assigned_target.engagement_cell)
                if u.status in (
                    UnitStatus.DISPATCHED,
                    UnitStatus.MOVING,
                    UnitStatus.SUPPRESSING,
                ):
                    claimed_targets.setdefault(fc_c, []).append(uid)

        deployable_units: list[AgentRuntimeState] = []
        for uid in sorted(ctrl.states):
            u = ctrl.states[uid]
            if uid in rest_needed:
                continue
            if u.status != UnitStatus.AVAILABLE or u.remaining_cooldown_minutes > _EPS:
                continue
            if u.lifecycle_state in (
                ResourceLifecycleState.REFILLING,
                ResourceLifecycleState.RECOVERING,
                ResourceLifecycleState.MOBILISING,
                ResourceLifecycleState.TRAVELLING,
                ResourceLifecycleState.RETURNING,
            ):
                continue
            if u.remaining_capacity_units < 1e-6:
                continue
            prof = getattr(u.spec, "resource_profile", None)
            lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
            if (
                u.water_tank_capacity_litres is not None
                and u.remaining_water_litres is not None
                and lpu is not None
                and u.remaining_water_litres <= _EPS
            ):
                continue
            deployable_units.append(u)

        all_bids: dict[str, tuple[ContractNetBid, ...]] = {}
        if should_replan and tasks and deployable_units:
            for u in deployable_units:
                bidder = self._select_bidder_for_unit(u)
                all_bids[u.unit_id] = bidder.decision_policy(
                    u,
                    tasks,
                    decision_ckpt=decision_ckpt,
                    dataset=dataset,
                    forecast=forecast,
                    safety_agent=self.safety_agent,
                    traversability_policy=traversability_policy,
                    dijkstra_cache=self.dijkstra_cache,
                    fatigue_fraction=float(fatigue_fractions.get(u.unit_id, 0.0)),
                    reserved_cells=reserved_cells,
                    elapsed_now=elapsed_now,
                    step=step,
                )

        # Contract-Net winner determination:
        # Pass 1: Assign highest-utility solo-feasible bids without duplicate targets
        chosen_decisions: list[DispatchDecision] = []
        chosen_bids: dict[str, ContractNetBid] = {}
        coalition_cells: set[tuple[int, int]] = set()
        used_units: set[str] = set()

        flat_solo: list[tuple[float, ContractNetBid]] = []
        flat_partial: list[tuple[float, ContractNetBid]] = []
        for uid, b_list in all_bids.items():
            for b in b_list:
                u_obj = ctrl.states[uid]
                task_obj = task_by_cell[b.fire_cell]
                is_solo = b.usable_capacity_units * float(u_obj.suppression_effectiveness) >= task_obj.remaining_effort_units - 1e-6
                if is_solo and (
                    task_obj.burnout_elapsed_min is None
                    or b.expected_completion_minutes <= task_obj.burnout_elapsed_min + 1e-6
                ):
                    flat_solo.append((b.utility_score, b))
                else:
                    flat_partial.append((b.utility_score, b))

        flat_solo.sort(key=lambda x: (-round(x[0], 6), x[1].eta_minutes, x[1].unit_id, x[1].fire_cell))
        max_per_target = (
            max(1, int(ctrl.config.dispatch.max_units_per_target))
            if ctrl.config.dispatch.allow_multi_unit_same_target
            else 1
        )
        for _, bid in flat_solo:
            if bid.unit_id in used_units:
                continue
            if bid.fire_cell in claimed_targets or controller_target_claims.get(bid.fire_cell, 0) >= max_per_target:
                continue
            if bid.engagement_cell in reserved_cells and bid.engagement_cell != ctrl.states[bid.unit_id].position:
                continue
            task_obj = task_by_cell[bid.fire_cell]
            tgt = SuppressionTarget(
                target_id=task_obj.task_id,
                fire_row=bid.fire_cell[0],
                fire_col=bid.fire_cell[1],
                engagement_row=bid.engagement_cell[0],
                engagement_col=bid.engagement_cell[1],
                engagement_distance_m=float(
                    math.hypot(
                        bid.fire_cell[0] - bid.engagement_cell[0],
                        bid.fire_cell[1] - bid.engagement_cell[1],
                    )
                    * float(dataset.grid.cell_size_m)
                ),
                assigned_step=step,
                assigned_at_minutes=elapsed_now,
            )
            chosen_decisions.append(
                DispatchDecision(
                    unit_id=bid.unit_id,
                    target=tgt,
                    route=bid.route,
                    objective_value=bid.utility_score,
                    objective_name="hcmapc_contract_net_utility",
                    reason=f"HC_MAPC_{bid.tactic.value}",
                )
            )
            chosen_bids[bid.unit_id] = bid
            used_units.add(bid.unit_id)
            claimed_targets.setdefault(bid.fire_cell, []).append(bid.unit_id)
            reserved_cells.add(bid.engagement_cell)

        # Pass 2: Cooperative Coalition Assembly (resolving sub-threshold 13+3 / slow-crew burnout rescue)
        if self.hc_config.allow_cooperative_coalitions and len(used_units) < len(deployable_units):
            remaining_tasks = [t for t in tasks if t.fire_cell not in claimed_targets]
            for task_obj in remaining_tasks:
                fc = task_obj.fire_cell
                cand_bids = [
                    b
                    for uid, b_list in all_bids.items()
                    if uid not in used_units
                    for b in b_list
                    if b.fire_cell == fc
                    and (b.engagement_cell not in reserved_cells or b.engagement_cell == ctrl.states[uid].position)
                ]
                if not cand_bids:
                    continue
                cand_bids.sort(key=lambda b: (-round(b.effective_rate_units_per_min, 4), b.eta_minutes, b.unit_id))
                # Greedily assemble up to max_units_per_coalition distinct units without double-counting
                allowed_add = max(0, max_per_target - controller_target_claims.get(fc, 0))
                if allowed_add <= 0:
                    continue
                team: list[ContractNetBid] = []
                team_eng: set[tuple[int, int]] = set()
                for b in cand_bids:
                    if b.engagement_cell in team_eng and b.engagement_cell != ctrl.states[b.unit_id].position:
                        continue
                    team.append(b)
                    team_eng.add(b.engagement_cell)
                    if len(team) >= min(self.hc_config.max_units_per_coalition, allowed_add):
                        break
                if not team:
                    continue

                contribs = [CoalitionContributor.from_agent_state(ctrl.states[b.unit_id]) for b in team]
                max_eta = max(b.eta_minutes for b in team)
                window_min = (
                    max(0.0, task_obj.burnout_elapsed_min - (elapsed_now + max_eta))
                    if task_obj.burnout_elapsed_min is not None
                    else 60.0
                )
                try:
                    coal_out = aggregate_coalition_suppression_rate(
                        contribs,
                        required_effort_units=task_obj.required_effort_units,
                        current_cell_effort_units=float(ctrl.suppression_effort[fc[0], fc[1]]),
                        time_window_minutes=window_min,
                    )
                except ValueError:
                    continue

                # Commit coalition if it can complete the cell (or rescue before burnout)
                if coal_out.coalition_can_complete_cell and (
                    task_obj.burnout_elapsed_min is None or coal_out.completes_within_window
                ):
                    for b in team:
                        tgt = SuppressionTarget(
                            target_id=task_obj.task_id,
                            fire_row=fc[0],
                            fire_col=fc[1],
                            engagement_row=b.engagement_cell[0],
                            engagement_col=b.engagement_cell[1],
                            engagement_distance_m=float(
                                math.hypot(fc[0] - b.engagement_cell[0], fc[1] - b.engagement_cell[1])
                                * float(dataset.grid.cell_size_m)
                            ),
                            assigned_step=step,
                            assigned_at_minutes=elapsed_now,
                        )
                        chosen_decisions.append(
                            DispatchDecision(
                                unit_id=b.unit_id,
                                target=tgt,
                                route=b.route,
                                objective_value=b.utility_score,
                                objective_name="hcmapc_cooperative_coalition",
                                reason=f"HC_MAPC_COALITION_{b.tactic.value}",
                            )
                        )
                        chosen_bids[b.unit_id] = b
                        used_units.add(b.unit_id)
                        claimed_targets.setdefault(fc, []).append(b.unit_id)
                        reserved_cells.add(b.engagement_cell)
                    if len(team) >= 2:
                        coalition_cells.add(fc)

        dispatch_plan = DispatchPlan(decisions=tuple(chosen_decisions))

        # Evaluate unmet demand & online progressive reserve mobilisation trigger
        unclaimed_tasks = [t for t in tasks if t.fire_cell not in claimed_targets]
        in_transit_count = (
            sum(
                1
                for rec in log_mgr.records.values()
                if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT
            )
            if log_mgr is not None
            else 0
        )
        staged_avail_count = (
            sum(
                1
                for rec in log_mgr.records.values()
                if rec.location_kind == ResourceLocationKind.STAGING_DEPOT
                and rec.lifecycle_state == ResourceLifecycleState.AVAILABLE
                and rec.package.capabilities.suppression_rate_units_per_min is not None
                and float(rec.package.capabilities.suppression_rate_units_per_min) > 0.0
            )
            if log_mgr is not None
            else 0
        )

        # Compute water/capacity shortfall across active & predicted perimeter
        # Account for already-mobilised in-transit and active pipeline units so we do
        # not blindly auto-deploy all reserves when sufficient help is already inbound.
        pipeline_on_scene = sum(
            1
            for u in ctrl.states.values()
            if u.status == UnitStatus.COOLDOWN
            or u.lifecycle_state in (ResourceLifecycleState.REFILLING, ResourceLifecycleState.RECOVERING)
        )
        pred_30 = forecast.horizon_forecasts.get(min(forecast.horizon_forecasts)) if forecast.horizon_forecasts else None
        pred_burning_soon = len(pred_30.predicted_burning_cells) if (pred_30 and pred_30.available) else len(tasks)
        inbound_and_active = len(claimed_targets) + in_transit_count + pipeline_on_scene
        expected_suppression_relief = in_transit_count + len(claimed_targets) + pipeline_on_scene
        adj_pred_burning = max(len(tasks), pred_burning_soon - expected_suppression_relief)
        deficit_now = max(0, len(unclaimed_tasks) - in_transit_count)
        deficit_pred = max(0, adj_pred_burning - inbound_and_active)
        deficit_units = max(deficit_now, deficit_pred)

        mob_request_cnt = 0
        if (
            self.hc_config.enable_progressive_reserve_mobilisation
            and staged_avail_count > 0
            and deficit_units > 0
        ):
            mob_request_cnt = min(
                int(self.hc_config.max_reserve_mobilisations_per_step),
                int(math.ceil(deficit_units * self.hc_config.mobilisation_demand_multiplier)),
                staged_avail_count,
            )
            if self.hc_config.max_total_reserve_mobilisations is not None:
                rem_budget = max(
                    0,
                    int(self.hc_config.max_total_reserve_mobilisations)
                    - int(self.state["total_reserves_mobilised"]),
                )
                mob_request_cnt = min(mob_request_cnt, rem_budget)

        logistics_plan, rest_ids, log_summary = self.logistics_agent.decision_policy(
            decision_ckpt,
            dataset,
            tasks,
            logistics_manager=log_mgr,
            fatigue_fractions=fatigue_fractions,
            traversability_policy=traversability_policy,
            dijkstra_cache=self.dijkstra_cache,
            mobilise_count=mob_request_cnt,
            last_mobilise_step=self.state["last_mobilise_step"],
            committed_unit_ids=used_units,
            fire_arrival_min_grid=forecast.fire_arrival_time_minutes,
            step=step,
            elapsed_minutes=elapsed_now,
        )
        if logistics_plan is not None and logistics_plan.mobilisations:
            self.state["last_mobilise_step"] = step
            self.state["total_reserves_mobilised"] = int(self.state["total_reserves_mobilised"]) + len(
                logistics_plan.mobilisations
            )

        # Build per-agent trace allocation records
        agent_records: list[AgentTaskAllocationRecord] = []
        for uid in sorted(ctrl.states):
            u = ctrl.states[uid]
            fat_f = float(fatigue_fractions.get(uid, 0.0))
            bid = chosen_bids.get(uid)
            if uid in retreat_units:
                tactic = OperationalTactic.RETREAT
                t_id = u.assigned_target.target_id if u.assigned_target else None
                fc_a = u.assigned_target.fire_cell if u.assigned_target else None
                ec_a = u.assigned_target.engagement_cell if u.assigned_target else None
                wps = u.planned_route.waypoints if u.planned_route else ()
                rat = "SAFETY_AGENT_RETREAT_ORDER"
                is_coal = False
            elif bid is not None:
                tactic = bid.tactic
                t_id = bid.task_id
                fc_a = bid.fire_cell
                ec_a = bid.engagement_cell
                wps = bid.route.waypoints
                is_coal = bid.fire_cell in coalition_cells
                rat = f"CONTRACT_NET_WON(util={bid.utility_score:.2f})"
            elif u.assigned_target is not None and u.status in (
                UnitStatus.DISPATCHED,
                UnitStatus.MOVING,
                UnitStatus.SUPPRESSING,
            ):
                fc_a = u.assigned_target.fire_cell
                t_cur = task_by_cell.get(fc_a)
                tactic = t_cur.tactic if t_cur is not None else OperationalTactic.DIRECT_ATTACK
                t_id = u.assigned_target.target_id
                ec_a = u.assigned_target.engagement_cell
                wps = u.planned_route.waypoints if u.planned_route else ()
                is_coal = len(claimed_targets.get(fc_a, [])) >= 2
                rat = f"TASK_CONTINUITY({u.status.value})"
            elif logistics_plan is not None and any(r.resource_id == uid for r in logistics_plan.refills):
                tactic = OperationalTactic.REFILL
                t_id, fc_a, ec_a, wps = None, None, None, ()
                is_coal = False
                rat = "LOGISTICS_WATER_REFILL"
            elif uid in rest_needed or u.lifecycle_state == ResourceLifecycleState.RECOVERING:
                tactic = OperationalTactic.REST
                t_id, fc_a, ec_a, wps = None, None, None, ()
                is_coal = False
                rat = "NWCG_2_TO_1_FATIGUE_REST"
            elif u.status == UnitStatus.COOLDOWN:
                tactic = OperationalTactic.REST
                t_id, fc_a, ec_a, wps = None, None, None, ()
                is_coal = False
                rat = f"COOLDOWN({u.remaining_cooldown_minutes:.1f}m)"
            else:
                tactic = OperationalTactic.PATROL if decision_ckpt.current_state.burning_count == 0 else OperationalTactic.REPOSITION
                t_id, fc_a, ec_a, wps = None, None, None, ()
                is_coal = False
                rat = "IDLE_OR_STANDBY"

            agent_records.append(
                AgentTaskAllocationRecord(
                    unit_id=uid,
                    category=u.spec.resource_category.value,
                    status=u.status.value,
                    tactic=tactic,
                    task_id=t_id,
                    fire_cell=fc_a,
                    engagement_cell=ec_a,
                    route_waypoints=wps,
                    remaining_capacity_units=float(u.remaining_capacity_units),
                    remaining_water_litres=u.remaining_water_litres,
                    fatigue_fraction=fat_f,
                    is_coalition_member=is_coal,
                    rationale=rat,
                )
            )

        # Classify 11-state verified status
        v_status, can_term = _classify_verified_extinction_status(
            decision_ckpt,
            dataset,
            tasks=tasks,
            claimed_targets=claimed_targets,
            logistics_manager=log_mgr,
            retreat_units=retreat_units,
            newly_assigned=len(chosen_decisions),
        )

        if should_replan:
            self.state["last_replan_step"] = step
            self.state["replan_count"] = int(self.state["replan_count"]) + 1
        if ws_resolved is not None:
            self.state["last_weather"] = (
                float(ws_resolved.wind_direction_from_deg),
                float(ws_resolved.wind_speed_m_s),
            )
        self.state["last_burning_count"] = int(decision_ckpt.current_state.burning_count)
        self.state["last_deployable_ids"] = tuple(u.unit_id for u in deployable_units)

        all_messages = (
            tuple(self.intelligence_agent.communication)
            + tuple(self.sector_agent.communication)
            + tuple(self.safety_agent.communication)
            + tuple(self.logistics_agent.communication)
            + tuple(self.communication)
        )

        return {
            "dispatch_plan": dispatch_plan,
            "logistics_plan": logistics_plan,
            "forecast": forecast,
            "interception": interception,
            "clusters": clusters,
            "tasks": tuple(tasks),
            "retired_task_ids": retired_ids,
            "agent_records": tuple(agent_records),
            "unclaimed_tasks_count": len(unclaimed_tasks),
            "coalition_cells": tuple(sorted(coalition_cells)),
            "trigger_reasons": trigger_reasons,
            "should_replan": should_replan,
            "verified_status": v_status,
            "terminal_status": can_term,
            "messages": all_messages,
            "logistics_summary": log_summary,
        }


def _classify_verified_extinction_status(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    tasks: Sequence[HcmapcTask] = (),
    claimed_targets: Mapping[tuple[int, int], Sequence[str]] | None = None,
    logistics_manager: LogisticsRuntimeManager | None = None,
    retreat_units: set[str] | None = None,
    newly_assigned: int = 0,
) -> tuple[VerifiedExtinctionStatus, IncidentTerminalStatus]:
    """Classify 11-state VerifiedExtinctionStatus alongside canonical IncidentTerminalStatus."""
    can_status, _, _ = classify_incident_terminal_status(
        checkpoint,
        dataset,
        logistics_manager=logistics_manager,
    )
    sim_state = checkpoint.current_state
    burning_cnt = int(sim_state.burning_count)
    model = checkpoint.spread_model_snapshot
    has_persisting = (
        bool(model.has_active_fronts(sim_state)) if hasattr(model, "has_active_fronts") else False
    )
    has_future_ign = any(
        s >= int(checkpoint.next_step_index) for s in checkpoint.pending_ignitions_dict()
    )

    if can_status == IncidentTerminalStatus.WEATHER_INPUT_EXHAUSTED:
        return VerifiedExtinctionStatus.WEATHER_INPUT_EXHAUSTED, can_status
    if can_status == IncidentTerminalStatus.EXTINGUISHED or (
        burning_cnt == 0 and not has_persisting and not has_future_ign
    ):
        return VerifiedExtinctionStatus.VERIFIED_EXTINCTION, IncidentTerminalStatus.EXTINGUISHED
    if can_status == IncidentTerminalStatus.CONTAINED:
        return VerifiedExtinctionStatus.CONTAINED, can_status
    if can_status == IncidentTerminalStatus.HORIZON_REACHED:
        return VerifiedExtinctionStatus.HORIZON_REACHED, can_status

    if burning_cnt > 0 and tasks and all(t.unburned_neighbors == 0 for t in tasks):
        if newly_assigned > 0 or (claimed_targets and len(claimed_targets) > 0):
            return VerifiedExtinctionStatus.MOP_UP, IncidentTerminalStatus.ACTIVE
        return VerifiedExtinctionStatus.RESIDUAL_BURNING, IncidentTerminalStatus.ACTIVE

    if retreat_units and len(retreat_units) > 0 and newly_assigned == 0:
        return VerifiedExtinctionStatus.UNSAFE_TO_ATTACK, IncidentTerminalStatus.UNSAFE_TO_ATTACK

    if can_status in (
        IncidentTerminalStatus.RESOURCE_LIMITED,
        IncidentTerminalStatus.UNREACHABLE,
        IncidentTerminalStatus.UNSAFE_TO_ATTACK,
    ):
        # Check if any unit is actively moving, suppressing, refilling, or mobilising
        ctrl = checkpoint.controller_snapshot
        has_pipeline = False
        if ctrl is not None:
            has_pipeline = any(
                u.status in (UnitStatus.DISPATCHED, UnitStatus.MOVING, UnitStatus.SUPPRESSING, UnitStatus.COOLDOWN)
                or u.lifecycle_state in (ResourceLifecycleState.REFILLING, ResourceLifecycleState.MOBILISING)
                for u in ctrl.states.values()
            )
        if not has_pipeline and logistics_manager is not None:
            has_pipeline = any(
                rec.location_kind in (
                    ResourceLocationKind.IN_TRANSIT_TO_INCIDENT,
                    ResourceLocationKind.IN_TRANSIT_TO_WATER,
                )
                or rec.lifecycle_state in (
                    ResourceLifecycleState.MOBILISING,
                    ResourceLifecycleState.REFILLING,
                )
                for rec in logistics_manager.records.values()
            )
        if not has_pipeline and newly_assigned == 0:
            v_map = {
                IncidentTerminalStatus.RESOURCE_LIMITED: VerifiedExtinctionStatus.RESOURCE_LIMITED,
                IncidentTerminalStatus.UNREACHABLE: VerifiedExtinctionStatus.UNREACHABLE,
                IncidentTerminalStatus.UNSAFE_TO_ATTACK: VerifiedExtinctionStatus.UNSAFE_TO_ATTACK,
            }
            return v_map[can_status], can_status

    return VerifiedExtinctionStatus.ACTIVE, IncidentTerminalStatus.ACTIVE


# ---------------------------------------------------------------------------
# JSON-Serializable Traces & Operational Resource Costs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HcmapcOperationalCosts:
    """Explicit operational resource cost accounting for HC-MAPC runs."""

    personnel_hours: float
    apparatus_hours: float
    water_consumed_litres: float
    water_replenished_litres: float
    mobilisation_cost: float
    travel_distance_m: float
    idle_steps: int
    total_capacity_consumed_units: float
    overdeployment_waste_units: float
    total_estimated_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "personnel_hours": round(float(self.personnel_hours), 3),
            "apparatus_hours": round(float(self.apparatus_hours), 3),
            "water_consumed_litres": round(float(self.water_consumed_litres), 1),
            "water_replenished_litres": round(float(self.water_replenished_litres), 1),
            "mobilisation_cost": round(float(self.mobilisation_cost), 2),
            "travel_distance_m": round(float(self.travel_distance_m), 1),
            "idle_steps": int(self.idle_steps),
            "total_capacity_consumed_units": round(float(self.total_capacity_consumed_units), 3),
            "overdeployment_waste_units": round(float(self.overdeployment_waste_units), 3),
            "total_estimated_cost": round(float(self.total_estimated_cost), 2),
        }


@dataclass(frozen=True)
class HcmapcStepTrace:
    """JSON-serializable per-step trace emitted by ``run_hcmapc_horizon``."""

    step: int
    elapsed_minutes: float
    replan_triggered: bool
    trigger_reasons: tuple[str, ...]
    verified_status: VerifiedExtinctionStatus
    terminal_status: IncidentTerminalStatus
    burning_cells: int
    burned_cells: int
    suppressed_cells: int
    affected_cells: int
    active_fleet_count: int
    ledger: FleetInventoryLedger
    clusters: tuple[DynamicSectorCluster, ...]
    tasks: tuple[HcmapcTask, ...]
    retired_task_ids: tuple[str, ...]
    agent_allocations: tuple[AgentTaskAllocationRecord, ...]
    coalition_cells: tuple[tuple[int, int], ...]
    unmet_demand_tasks: int
    predicted_fronts_by_horizon: Mapping[int, dict[str, Any]]
    safe_interception_cells: tuple[tuple[int, int], ...]
    mobilisations_requested: tuple[dict[str, Any], ...]
    refills_requested: tuple[dict[str, Any], ...]
    messages: tuple[AgentMessage, ...]
    step_wall_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "elapsed_minutes": round(float(self.elapsed_minutes), 2),
            "replan_triggered": bool(self.replan_triggered),
            "trigger_reasons": list(self.trigger_reasons),
            "verified_status": self.verified_status.value,
            "terminal_status": self.terminal_status.value,
            "burning_cells": int(self.burning_cells),
            "burned_cells": int(self.burned_cells),
            "suppressed_cells": int(self.suppressed_cells),
            "affected_cells": int(self.affected_cells),
            "active_fleet_count": int(self.active_fleet_count),
            "ledger": self.ledger.to_dict(),
            "clusters": [c.to_dict() for c in self.clusters],
            "tasks": [t.to_dict() for t in self.tasks],
            "retired_task_ids": list(self.retired_task_ids),
            "agent_allocations": [a.to_dict() for a in self.agent_allocations],
            "coalition_cells": [[int(r), int(c)] for r, c in self.coalition_cells],
            "unmet_demand_tasks": int(self.unmet_demand_tasks),
            "predicted_fronts_by_horizon": {
                str(k): v for k, v in sorted(self.predicted_fronts_by_horizon.items())
            },
            "safe_interception_cells": [[int(r), int(c)] for r, c in self.safe_interception_cells],
            "mobilisations_requested": list(self.mobilisations_requested),
            "refills_requested": list(self.refills_requested),
            "messages": [m.to_dict() for m in self.messages],
            "step_wall_time_ms": round(float(self.step_wall_time_ms), 2),
        }


@dataclass(frozen=True)
class HcmapcResult:
    """Complete closed-loop HC-MAPC execution bundle with verified extinction & costs."""

    simulation_result: SimulationResult
    final_checkpoint: SimulationCheckpoint
    verified_status: VerifiedExtinctionStatus
    terminal_status: IncidentTerminalStatus
    extinction_verified: bool
    extinction_step: int | None
    extinction_elapsed_minutes: float | None
    burning_cells_final: int
    burned_cells_final: int
    suppressed_cells_final: int
    affected_area_ha_final: float
    pending_ignitions_remaining: int
    operational_costs: HcmapcOperationalCosts
    final_ledger: FleetInventoryLedger
    deployment_timelines: Mapping[str, dict[str, Any]]
    step_traces: tuple[HcmapcStepTrace, ...]
    total_wall_time_ms: float
    calibration_status: str = "UNCALIBRATED"
    limitations: tuple[str, ...] = (
        "UNCALIBRATED_REDUCED_ORDER_PHYSICS_AND_RESOURCES: parameters are NOT field-calibrated to Ooty/Nilgiris wildfires.",
        "CAUSAL_ONLY_DECISION_MAKING: each step plans strictly from CausalMode.CAUSAL_ONLY checkpoints.",
    )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "verified_status": self.verified_status.value,
            "terminal_status": self.terminal_status.value,
            "extinction_verified": bool(self.extinction_verified),
            "extinction_step": self.extinction_step,
            "extinction_elapsed_minutes": (
                round(float(self.extinction_elapsed_minutes), 2)
                if self.extinction_elapsed_minutes is not None
                else None
            ),
            "burning_cells_final": int(self.burning_cells_final),
            "burned_cells_final": int(self.burned_cells_final),
            "suppressed_cells_final": int(self.suppressed_cells_final),
            "affected_area_ha_final": round(float(self.affected_area_ha_final), 3),
            "pending_ignitions_remaining": int(self.pending_ignitions_remaining),
            "operational_costs": self.operational_costs.to_dict(),
            "final_ledger": self.final_ledger.to_dict(),
            "deployment_timelines": dict(self.deployment_timelines),
            "steps_executed": len(self.step_traces),
            "total_wall_time_ms": round(float(self.total_wall_time_ms), 2),
            "calibration_status": self.calibration_status,
            "limitations": list(self.limitations),
        }


def _resolve_hcmapc_traversability_policy(
    dataset: FirelineDataset,
    base_policy: TraversabilityPolicy,
    hc_config: HcmapcConfig,
) -> TraversabilityPolicy:
    has_road_layer = bool(
        dataset.logistics is not None
        and dataset.logistics.road_layer_name is not None
        and dataset.get_layer(dataset.logistics.road_layer_name) is not None
    )
    use_p10_terrain = (
        bool(hc_config.phase10_terrain_physics)
        if hc_config.phase10_terrain_physics is not None
        else (has_road_layer or bool(base_policy.phase10_terrain_physics))
    )
    return replace(
        base_policy,
        enable_terrain_cost_multipliers=(
            bool(hc_config.enable_terrain_cost_multipliers)
            or bool(base_policy.enable_terrain_cost_multipliers)
        ),
        phase10_terrain_physics=use_p10_terrain,
        road_layer_name=(
            dataset.logistics.road_layer_name
            if (dataset.logistics is not None and dataset.logistics.road_layer_name is not None)
            else base_policy.road_layer_name
        ),
    )


def run_hcmapc_horizon(
    dataset: FirelineDataset,
    *,
    config: SimulationConfig | None = None,
    spread_model: SpreadModel | None = None,
    scenario: str | None = None,
    ignitions: Sequence[IgnitionEvent] | None = None,
    units: Sequence[UnitSpec | Any] | None = None,
    agent_config: AgentSystemConfig | None = None,
    hc_config: HcmapcConfig | None = None,
    initial_checkpoint: SimulationCheckpoint | None = None,
    weather_timeline: WeatherTimeline | None = None,
) -> HcmapcResult:
    """Execute closed-loop Hierarchical Cooperative Multi-Agent Predictive Control (HC-MAPC)."""
    t_run_0 = time.perf_counter()
    hcfg = hc_config or HcmapcConfig()
    eff_trav = _resolve_hcmapc_traversability_policy(
        dataset,
        (agent_config.traversability if agent_config is not None else TraversabilityPolicy()),
        hcfg,
    )
    eff_agent_cfg = replace(
        agent_config or AgentSystemConfig(),
        traversability=eff_trav,
        dispatch=replace(
            (agent_config.dispatch if agent_config is not None else DispatchConfig()),
            allow_multi_unit_same_target=bool(hcfg.allow_cooperative_coalitions),
            max_units_per_target=max(
                (agent_config.dispatch.max_units_per_target if agent_config is not None else 1),
                int(hcfg.max_units_per_coalition) if hcfg.allow_cooperative_coalitions else 1,
            ),
        ),
        phase10_enabled=True,
        enable_fatigue_tracking=True,
    )

    if initial_checkpoint is not None:
        factual_ckpt = initial_checkpoint
    else:
        sim_cfg = config or SimulationConfig(enable_agents=True)
        if not sim_cfg.enable_agents:
            sim_cfg = replace(sim_cfg, enable_agents=True)
        factual_ckpt = capture_simulation_checkpoint(
            dataset,
            at_step=0,
            config=sim_cfg,
            spread_model=spread_model,
            scenario=scenario,
            ignitions=ignitions,
            units=units,
            agent_config=eff_agent_cfg,
            dispatch_policy=HoldIdleDispatchPolicy(),
            weather_timeline=weather_timeline,
        )

    # Ensure Phase 10 cooperative & fatigue flags are enabled on cloned controller
    if factual_ckpt.controller_snapshot is not None:
        ctrl_mut = factual_ckpt.controller_snapshot.clone(retain_history=True, freeze_buffers=False)
        ctrl_mut.config = replace(
            ctrl_mut.config,
            traversability=eff_trav,
            dispatch=eff_agent_cfg.dispatch,
            phase10_enabled=True,
            enable_fatigue_tracking=True,
        )
        factual_ckpt = replace(factual_ckpt, controller_snapshot=ctrl_mut)

    fleet_ignitions = list(ignitions or ())
    if not fleet_ignitions and scenario is not None and scenario in dataset.scenarios:
        fleet_ignitions = [
            IgnitionEvent(
                event_id=f"{scenario}_{idx}",
                row=int(ig.row),
                col=int(ig.col),
                step=int(ig.step),
                intensity=float(ig.intensity),
            )
            for idx, ig in enumerate(dataset.scenarios[scenario].ignitions)
        ]
    commander = IncidentCommanderAgent(hcfg)
    fleet_mgr = DynamicFleetManager(
        dataset,
        ignitions=fleet_ignitions,
        detection_config=DetectionConfig(detection_delay_steps=hcfg.detection_delay_steps, causal_only=True),
        traversability_policy=eff_trav,
        incident_states=(
            dict(factual_ckpt.controller_snapshot.states)
            if factual_ckpt.controller_snapshot is not None
            else {}
        ),
        logistics_manager=(
            factual_ckpt.controller_snapshot.logistics_manager.clone(retain_history=True)
            if (
                factual_ckpt.controller_snapshot is not None
                and factual_ckpt.controller_snapshot.logistics_manager is not None
            )
            else None
        ),
    )

    traces: list[HcmapcStepTrace] = []
    personnel_hours = 0.0
    apparatus_hours = 0.0
    idle_steps = 0
    mobilisation_events_seen: set[str] = set()
    eta_by_unit: dict[str, int | None] = {}
    dispatch_step_by_unit: dict[str, int | None] = {}
    actual_arrival_by_unit: dict[str, int | None] = {}
    prev_step: int | None = None
    step_hours = float(factual_ckpt.config.step_minutes) / 60.0

    while (
        not factual_ckpt.completed
        and factual_ckpt.next_step_index < factual_ckpt.original_horizon_steps
    ):
        t_step_0 = time.perf_counter()
        step_k = int(factual_ckpt.next_step_index)
        elapsed_k = float(step_k * factual_ckpt.config.step_minutes)
        ctrl_now = factual_ckpt.controller_snapshot
        assert ctrl_now is not None

        # Hold idle prior to configured checkpoint_step
        if step_k < hcfg.checkpoint_step:
            stage1 = prepare_stage1_checkpoint(factual_ckpt, dataset)
            factual_ckpt = advance_checkpoint_one_step(
                stage1,
                dataset,
                override_dispatch_policy=HoldIdleDispatchPolicy(),
                weather_timeline=weather_timeline,
            )
            prev_step = step_k
            continue

        stage1 = prepare_stage1_checkpoint(factual_ckpt, dataset)
        decision_ckpt = project_causal_decision_checkpoint(stage1)

        # Synchronize fleet manager with live incident & logistics state for accurate 10-bucket ledger
        ctrl_stage1 = stage1.controller_snapshot
        assert ctrl_stage1 is not None
        fleet_mgr.sync_incident_states(ctrl_stage1.states)
        if ctrl_stage1.logistics_manager is not None:
            fleet_mgr.logistics_manager = ctrl_stage1.logistics_manager.clone(
                retain_history=True, freeze_buffers=False
            )
        ledger_now = fleet_mgr.get_ledger()

        dec_out = commander.decision_policy(
            decision_ckpt,
            dataset,
            weather_timeline=weather_timeline,
            fatigue_fractions=ctrl_stage1.fatigue_fractions,
            prev_step=prev_step,
            traversability_policy=eff_trav,
        )

        dispatch_plan: DispatchPlan = dec_out["dispatch_plan"]
        logistics_plan: LogisticsSchedulePlan | None = dec_out["logistics_plan"]
        forecast: PredictiveFireForecast = dec_out["forecast"]
        interception: InterceptionEvaluationResult = dec_out["interception"]

        for d in dispatch_plan.decisions:
            dispatch_step_by_unit.setdefault(d.unit_id, step_k)
            eta_steps = int(math.ceil(max(0.0, d.route.estimated_travel_minutes) / float(factual_ckpt.config.step_minutes)))
            eta_by_unit.setdefault(d.unit_id, step_k + eta_steps)

        if logistics_plan is not None:
            for mob in logistics_plan.mobilisations:
                mobilisation_events_seen.add(mob.resource_id)
                dispatch_step_by_unit.setdefault(mob.resource_id, step_k)
                eta_steps = int(math.ceil(max(0.0, mob.total_eta_minutes) / float(factual_ckpt.config.step_minutes)))
                eta_by_unit.setdefault(mob.resource_id, step_k + eta_steps)

        next_factual = advance_checkpoint_one_step(
            stage1,
            dataset,
            forced_dispatch_plan=dispatch_plan,
            forced_logistics_plan=logistics_plan,
            weather_timeline=weather_timeline,
        )

        # Accumulate personnel/apparatus hours & idle steps from post-step unit states
        next_ctrl = next_factual.controller_snapshot
        assert next_ctrl is not None
        for uid, u_post in next_ctrl.states.items():
            prof = getattr(u_post.spec, "resource_profile", None)
            hc = int(prof.capabilities.crew_size or 1) if prof is not None else 1
            is_active = u_post.status in (
                UnitStatus.DISPATCHED,
                UnitStatus.MOVING,
                UnitStatus.SUPPRESSING,
            ) or u_post.lifecycle_state in (
                ResourceLifecycleState.REFILLING,
                ResourceLifecycleState.MOBILISING,
            )
            if is_active:
                personnel_hours += float(hc) * step_hours
                if u_post.spec.resource_category in (
                    ResourceCategory.FIRE_ENGINE,
                    ResourceCategory.WATER_TENDER,
                ):
                    apparatus_hours += step_hours
            elif u_post.status == UnitStatus.AVAILABLE and next_factual.current_state.burning_count > 0:
                idle_steps += 1
            if uid not in actual_arrival_by_unit and u_post.status == UnitStatus.SUPPRESSING:
                actual_arrival_by_unit[uid] = step_k + 1

        if next_ctrl.logistics_manager is not None:
            for rid, rec in next_ctrl.logistics_manager.records.items():
                if rec.location_kind == ResourceLocationKind.IN_TRANSIT_TO_INCIDENT:
                    apparatus_hours += (
                        step_hours
                        if rec.package.category in (ResourceCategory.FIRE_ENGINE, ResourceCategory.WATER_TENDER)
                        else 0.0
                    )
                    personnel_hours += float(rec.package.capabilities.crew_size or 1) * step_hours
                if rid not in actual_arrival_by_unit and rec.location_kind == ResourceLocationKind.AT_INCIDENT and rec.arrival_step is not None:
                    actual_arrival_by_unit[rid] = int(rec.arrival_step)

        st_post = next_factual.current_state
        pred_fronts_dict = {
            h_min: {
                "available": snap.available,
                "perimeter_count": len(snap.predicted_perimeter_cells),
                "predicted_affected_area_ha": round(float(snap.predicted_affected_area_ha), 3),
                "head_count": len(snap.head_fire_cells),
                "flank_count": len(snap.flank_fire_cells),
                "rear_count": len(snap.rear_fire_cells),
                "spot_risk_count": len(snap.spot_fire_risk_cells),
            }
            for h_min, snap in sorted(forecast.horizon_forecasts.items())
        }
        traces.append(
            HcmapcStepTrace(
                step=step_k,
                elapsed_minutes=elapsed_k,
                replan_triggered=bool(dec_out["should_replan"]),
                trigger_reasons=tuple(dec_out["trigger_reasons"]),
                verified_status=dec_out["verified_status"],
                terminal_status=dec_out["terminal_status"],
                burning_cells=int(st_post.burning_count),
                burned_cells=int(st_post.burned_count),
                suppressed_cells=int(st_post.suppressed_count),
                affected_cells=int(st_post.burning_count + st_post.burned_count + st_post.suppressed_count),
                active_fleet_count=len(next_ctrl.states),
                ledger=ledger_now,
                clusters=dec_out["clusters"],
                tasks=dec_out["tasks"],
                retired_task_ids=dec_out["retired_task_ids"],
                agent_allocations=dec_out["agent_records"],
                coalition_cells=dec_out["coalition_cells"],
                unmet_demand_tasks=int(dec_out["unclaimed_tasks_count"]),
                predicted_fronts_by_horizon=pred_fronts_dict,
                safe_interception_cells=tuple(
                    sorted({o.target_cell for o in interception.safe_opportunities})
                ),
                mobilisations_requested=tuple(dec_out["logistics_summary"].get("mobilisations", [])),
                refills_requested=tuple(dec_out["logistics_summary"].get("refills", [])),
                messages=dec_out["messages"],
                step_wall_time_ms=(time.perf_counter() - t_step_0) * 1000.0,
            )
        )
        factual_ckpt = next_factual
        prev_step = step_k

    # Final verification & cost aggregation
    final_ctrl = factual_ckpt.controller_snapshot
    assert final_ctrl is not None
    fleet_mgr.sync_incident_states(final_ctrl.states)
    if final_ctrl.logistics_manager is not None:
        fleet_mgr.logistics_manager = final_ctrl.logistics_manager.clone(
            retain_history=True, freeze_buffers=False
        )
    final_ledger = fleet_mgr.get_ledger()

    water_consumed = 0.0
    travel_m = 0.0
    wasted_cap = 0.0
    final_cs = factual_ckpt.current_state.cell_state
    for u in final_ctrl.states.values():
        travel_m += float(u.accumulated_travel_distance_m)
        prof = getattr(u.spec, "resource_profile", None)
        lpu = prof.capabilities.litres_per_suppression_unit if prof is not None else None
        for rec in u.resource_consumption_history:
            if lpu is not None:
                water_consumed += float(rec.capacity_consumed_units) * float(lpu)
            if int(final_cs[int(rec.target_row), int(rec.target_col)]) == int(CellState.BURNED):
                wasted_cap += float(rec.capacity_consumed_units)

    water_replenished = 0.0
    if final_ctrl.logistics_manager is not None:
        water_replenished = sum(
            float(ws.total_extracted_litres)
            for ws in final_ctrl.logistics_manager.water_sources.values()
        )

    mob_cost = float(len(mobilisation_events_seen)) * float(hcfg.mobilisation_base_cost_per_unit)
    tot_cost = (
        personnel_hours * float(hcfg.personnel_cost_per_hour)
        + apparatus_hours * float(hcfg.apparatus_cost_per_hour)
        + mob_cost
    )
    costs = HcmapcOperationalCosts(
        personnel_hours=personnel_hours,
        apparatus_hours=apparatus_hours,
        water_consumed_litres=water_consumed,
        water_replenished_litres=water_replenished,
        mobilisation_cost=mob_cost,
        travel_distance_m=travel_m,
        idle_steps=idle_steps,
        total_capacity_consumed_units=float(final_ctrl.total_capacity_consumed),
        overdeployment_waste_units=wasted_cap,
        total_estimated_cost=tot_cost,
    )

    pending_rem = sum(
        len(evs)
        for s_idx, evs in factual_ckpt.pending_ignitions_dict().items()
        if int(s_idx) >= int(factual_ckpt.next_step_index)
    )
    final_v_status, final_can_status = _classify_verified_extinction_status(
        factual_ckpt,
        dataset,
        logistics_manager=final_ctrl.logistics_manager,
    )
    ext_verified = (
        factual_ckpt.current_state.burning_count == 0
        and pending_rem == 0
        and final_can_status == IncidentTerminalStatus.EXTINGUISHED
    )
    ext_step = int(factual_ckpt.next_step_index) if ext_verified else None
    ext_elapsed = (
        float(ext_step * factual_ckpt.config.step_minutes) if ext_step is not None else None
    )

    timelines_dict = {
        uid: {
            "dispatch_step": dispatch_step_by_unit.get(uid),
            "eta_step": eta_by_unit.get(uid),
            "actual_arrival_step": actual_arrival_by_unit.get(uid),
        }
        for uid in sorted(set(dispatch_step_by_unit) | set(actual_arrival_by_unit))
    }

    model_snap = factual_ckpt.spread_model_snapshot
    sim_res = SimulationResult(
        simulation_id=factual_ckpt.simulation_id,
        dataset_name=factual_ckpt.dataset_name,
        scenario_id=factual_ckpt.scenario_id,
        seed=int(factual_ckpt.seed),
        config=factual_ckpt.config,
        spread_model_name=model_snap.model_name,
        spread_model_kind=type(model_snap).__name__,
        fuel_provenance=factual_ckpt.fuel_provenance,
        initial_state=factual_ckpt.initial_state,
        final_state=factual_ckpt.current_state,
        snapshots=factual_ckpt.snapshots,
        events=factual_ckpt.simulation_events,
        ignition_records=factual_ckpt.resolved_ignition_records,
        metrics=_compute_metrics_from_checkpoint(factual_ckpt, dataset),
        cell_area_m2=float(dataset.grid.cell_area_m2),
        agents_enabled=True,
        agent_events=factual_ckpt.agent_events,
        final_agent_states=dict(final_ctrl.states),
        agent_summary=final_ctrl.summary(),
        weather_missing_report=factual_ckpt.weather_missing_report,
    )

    st_end = factual_ckpt.current_state
    affected_ha = float(
        (st_end.burning_count + st_end.burned_count + st_end.suppressed_count)
        * float(dataset.grid.cell_area_ha)
    )
    return HcmapcResult(
        simulation_result=sim_res,
        final_checkpoint=factual_ckpt,
        verified_status=final_v_status,
        terminal_status=final_can_status,
        extinction_verified=ext_verified,
        extinction_step=ext_step,
        extinction_elapsed_minutes=ext_elapsed,
        burning_cells_final=int(st_end.burning_count),
        burned_cells_final=int(st_end.burned_count),
        suppressed_cells_final=int(st_end.suppressed_count),
        affected_area_ha_final=affected_ha,
        pending_ignitions_remaining=pending_rem,
        operational_costs=costs,
        final_ledger=final_ledger,
        deployment_timelines=timelines_dict,
        step_traces=tuple(traces),
        total_wall_time_ms=(time.perf_counter() - t_run_0) * 1000.0,
    )


def _compute_metrics_from_checkpoint(
    ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
) -> Any:
    from fireline.simulation.metrics import compute_simulation_metrics

    ctrl = ckpt.controller_snapshot
    return compute_simulation_metrics(
        ckpt.initial_state,
        ckpt.current_state,
        dataset.grid,
        ckpt.resolved_ignition_records,
        steps_executed=ckpt.steps_executed,
        completion_reason=ckpt.completion_reason,
        model_label=ckpt.spread_model_snapshot.model_name,
        suppression_capacity_consumed_units=(
            float(ctrl.total_capacity_consumed) if ctrl is not None else 0.0
        ),
        targets_suppressed_count=(
            int(ctrl.targets_suppressed_count) if ctrl is not None else 0
        ),
        successful_spot_ignitions=sum(
            1 for ev in ckpt.simulation_events if ev.event_type == SimulationEventType.SPOT_IGNITION
        ),
    )


__all__ = [
    "AgentMessage",
    "AgentTaskAllocationRecord",
    "ContractNetBid",
    "DynamicSectorAgent",
    "DynamicSectorCluster",
    "DynamicSectorType",
    "EngineAgent",
    "FireBehaviourIntelligenceAgent",
    "GroundCrewAgent",
    "HcmapcAgent",
    "HcmapcConfig",
    "HcmapcOperationalCosts",
    "HcmapcResult",
    "HcmapcStepTrace",
    "HcmapcTask",
    "IncidentCommanderAgent",
    "LogisticsAndRecoveryAgent",
    "OperationalTactic",
    "SafetyAgent",
    "SafetyGateVerdict",
    "VerifiedExtinctionStatus",
    "WaterTenderAgent",
    "map_verified_to_terminal_status",
    "run_hcmapc_horizon",
]

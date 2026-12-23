"""Hierarchical strategic containment planning layer for FIRELINE Phase 7.3.

Projects unmitigated wildfire propagation over a longer, bounded CAUSAL_ONLY horizon
using the authoritative simulation engine to identify:
  - Future fire-front arrival times and propagation direction vector.
  - Current front cells feeding the largest downstream spread corridors (DAG attribution).
  - Terrain chokepoints bordering non-burnable barriers (water / built-up / burned).
  - Optional protected-asset or heuristic vulnerability-layer exposure.
  - Explicit uncertainty metadata (deterministic projection vs bounded stochastic samples).
  - Wind-shift strategic invalidation diagnostics when weather changes.

Strictly advisory & non-mutating: produces immutable strategic priority maps for
the tactical candidate generator and rolling-horizon selector. Never teleports units,
creates unrealistic firebreaks, or bypasses burnout/capacity/traversability invariants.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from fireline.agents.dispatch import HoldIdleDispatchPolicy
from fireline.contracts.dataset import FirelineDataset
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import CausalMode, CheckpointBoundary, SimulationCheckpoint
from fireline.simulation.engine import advance_checkpoint_one_step
from fireline.simulation.spread_baseline import StochasticNeighborBaselineSpread
from fireline.simulation.state import CellState

_MOORE8_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)


@dataclass(frozen=True)
class StrategicPlanConfig:
    """Configuration for the bounded CAUSAL_ONLY strategic containment projection."""

    strategic_horizon_steps: int = 18
    stochastic_sample_count: int = 3
    chokepoint_max_burnable_neighbors: int = 5
    chokepoint_min_downstream_cells: float = 1.5
    top_corridors_limit: int = 12
    forbid_synthetic_assets: bool = False

    def __post_init__(self) -> None:
        if self.strategic_horizon_steps < 1:
            raise ValueError(
                f"strategic_horizon_steps must be >= 1, got {self.strategic_horizon_steps}"
            )
        if self.stochastic_sample_count < 1:
            raise ValueError(
                f"stochastic_sample_count must be >= 1, got {self.stochastic_sample_count}"
            )


@dataclass(frozen=True)
class StrategicTargetCorridor:
    """Single currently-burning front cell annotated with longer-horizon strategic value."""

    cell: tuple[int, int]
    downstream_projected_spread_cells: float
    downstream_vulnerability_score: float
    burnable_neighbor_count: int
    is_chokepoint: bool
    strategic_priority: float


@dataclass(frozen=True)
class StrategicContainmentAssessment:
    """Immutable strategic projection output derived strictly from a CAUSAL_ONLY view."""

    step: int
    strategic_horizon_steps: int
    effective_horizon_steps: int
    confidence_mode: str
    samples_executed: int
    projected_new_ignited_cells_mean: float
    projected_new_ignited_cells_std: float
    projected_front_vector_drow_dcol: tuple[float, float]
    vulnerability_source: str
    projected_vulnerability_exposure: float
    top_corridors: tuple[StrategicTargetCorridor, ...]
    chokepoint_cells: tuple[tuple[int, int], ...]
    priority_by_cell: Mapping[tuple[int, int], float]
    downstream_spread_by_cell: Mapping[tuple[int, int], float]
    wall_time_ms: float
    limitations: tuple[str, ...] = (
        "CAUSAL_PROJECTION_ONLY: unrevealed future external ignitions are excluded.",
        "HOLD_IDLE_UPPER_ESTIMATE: downstream DAG attribution is a heuristic flow share, NOT an exact suppression counter-factual.",
        "NOT_CALIBRATED_REAL_WORLD_PROBABILITY: synthetic/estimated physics parameters only.",
    )

    def to_trace_summary(self, *, max_corridors: int = 5) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "effective_horizon_steps": int(self.effective_horizon_steps),
            "confidence_mode": self.confidence_mode,
            "samples_executed": int(self.samples_executed),
            "projected_new_ignited_cells_mean": round(self.projected_new_ignited_cells_mean, 2),
            "projected_new_ignited_cells_std": round(self.projected_new_ignited_cells_std, 2),
            "projected_front_vector": [
                round(self.projected_front_vector_drow_dcol[0], 3),
                round(self.projected_front_vector_drow_dcol[1], 3),
            ],
            "vulnerability_source": self.vulnerability_source,
            "projected_vulnerability_exposure": round(self.projected_vulnerability_exposure, 3),
            "chokepoint_count": len(self.chokepoint_cells),
            "chokepoint_cells": [list(c) for c in self.chokepoint_cells[:max_corridors]],
            "top_corridors": [
                {
                    "cell": list(tc.cell),
                    "downstream_cells": round(tc.downstream_projected_spread_cells, 2),
                    "is_chokepoint": tc.is_chokepoint,
                    "priority": round(tc.strategic_priority, 3),
                }
                for tc in self.top_corridors[:max_corridors]
            ],
            "wall_time_ms": round(self.wall_time_ms, 1),
        }


@dataclass(frozen=True)
class WindShiftStrategicImpact:
    """Quantifies whether a weather shift invalidated the previous strategic corridor plan."""

    corridor_direction_shift_deg: float | None
    corridor_jaccard_overlap: float
    stale_assigned_targets: tuple[tuple[int, int], ...]
    strategic_plan_invalidated: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_direction_shift_deg": (
                round(self.corridor_direction_shift_deg, 1)
                if self.corridor_direction_shift_deg is not None
                else None
            ),
            "corridor_jaccard_overlap": round(self.corridor_jaccard_overlap, 3),
            "stale_assigned_targets": [list(c) for c in self.stale_assigned_targets],
            "strategic_plan_invalidated": bool(self.strategic_plan_invalidated),
            "reason": self.reason,
        }


def _compute_downstream_dag_attribution(
    arrival_step: np.ndarray,
    max_t: int,
    vuln_grid: np.ndarray | None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Attribute each newly ignited cell backward across upstream Moore-8 parents."""
    rows, cols = arrival_step.shape
    cell_weight = np.zeros((rows, cols), dtype=np.float64)
    vuln_weight = np.zeros((rows, cols), dtype=np.float64)

    for t in range(max_t, 0, -1):
        rs, cs = np.nonzero(arrival_step == t)
        for r_i, c_i in zip(rs, cs):
            r, c = int(r_i), int(c_i)
            parents: list[tuple[int, int]] = []
            for dr, dc in _MOORE8_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    pt = int(arrival_step[nr, nc])
                    if 0 <= pt < t:
                        parents.append((nr, nc))
            if not parents:
                continue
            total_c = 1.0 + float(cell_weight[r, c])
            own_v = float(vuln_grid[r, c]) if vuln_grid is not None else 0.0
            total_v = own_v + float(vuln_weight[r, c])
            share_c = total_c / len(parents)
            share_v = total_v / len(parents)
            for pr, pc in parents:
                cell_weight[pr, pc] += share_c
                vuln_weight[pr, pc] += share_v

    src_r, src_c = np.nonzero(arrival_step == 0)
    down_cells: dict[tuple[int, int], float] = {}
    down_vuln: dict[tuple[int, int], float] = {}
    for r_i, c_i in zip(src_r, src_c):
        fc = (int(r_i), int(c_i))
        down_cells[fc] = float(cell_weight[fc])
        down_vuln[fc] = float(vuln_weight[fc])
    return down_cells, down_vuln


def _project_one_hold_trajectory(
    causal_ckpt: SimulationCheckpoint,
    dataset: FirelineDataset,
    eff_horizon: int,
) -> tuple[np.ndarray, int]:
    """Run one non-mutating HoldIdle projection and return (arrival_step_grid, new_ignited_count)."""
    rows, cols = causal_ckpt.current_state.shape
    arrival = np.full((rows, cols), -1, dtype=np.int32)
    init_burning = causal_ckpt.current_state.cell_state == int(CellState.BURNING)
    arrival[init_burning] = 0
    already_ever = (
        (causal_ckpt.current_state.cell_state == int(CellState.BURNING))
        | (causal_ckpt.current_state.cell_state == int(CellState.BURNED))
        | (causal_ckpt.current_state.cell_state == int(CellState.SUPPRESSED))
    )
    new_cnt = 0
    cur = causal_ckpt
    for dt in range(1, eff_horizon + 1):
        if cur.completed:
            break
        cur = advance_checkpoint_one_step(
            cur,
            dataset,
            override_dispatch_policy=HoldIdleDispatchPolicy(),
        )
        cs = cur.current_state.cell_state
        now_ever = (
            (cs == int(CellState.BURNING))
            | (cs == int(CellState.BURNED))
            | (cs == int(CellState.SUPPRESSED))
        )
        newly = now_ever & (~already_ever)
        if newly.any():
            arrival[newly] = dt
            new_cnt += int(newly.sum())
            already_ever |= newly
    return arrival, new_cnt


def assess_strategic_containment(
    decision_checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    assets: AssetDataset | None = None,
    config: StrategicPlanConfig | None = None,
) -> StrategicContainmentAssessment:
    """Compute an immutable longer-horizon strategic containment assessment."""
    t0 = time.perf_counter()
    cfg = config or StrategicPlanConfig()
    if decision_checkpoint.causal_mode != CausalMode.CAUSAL_ONLY:
        raise ValueError(
            "assess_strategic_containment strictly requires a CAUSAL_ONLY decision checkpoint "
            f"(got {decision_checkpoint.causal_mode.value})."
        )
    if decision_checkpoint.boundary != CheckpointBoundary.STAGE1_PRE_DISPATCH:
        raise ValueError(
            "assess_strategic_containment requires STAGE1_PRE_DISPATCH boundary "
            f"(got {decision_checkpoint.boundary.value})."
        )

    step_k = int(decision_checkpoint.next_step_index)
    remaining = max(0, int(decision_checkpoint.original_horizon_steps) - step_k)
    eff_horizon = min(cfg.strategic_horizon_steps, remaining)
    rows, cols = decision_checkpoint.current_state.shape
    bm = dataset.burnable_mask.data != 0

    vuln_grid: np.ndarray | None = None
    vuln_source = "UNAVAILABLE"
    if assets is not None:
        rast = rasterize_assets_to_grid(
            assets, dataset.grid, forbid_synthetic=cfg.forbid_synthetic_assets
        )
        vuln_grid = np.asarray(rast.buffered_criticality_map, dtype=np.float64)
        vuln_source = "ASSET_DATASET_BUFFERED_CRITICALITY"
    elif "vulnerability" in dataset.layers:
        v_raw = np.asarray(dataset.layers["vulnerability"].data, dtype=np.float64)
        vuln_grid = np.where(np.isfinite(v_raw), np.maximum(0.0, v_raw), 0.0)
        vuln_source = "HEURISTIC_VULNERABILITY_LAYER"

    is_stochastic = (
        type(decision_checkpoint.spread_model_snapshot) is StochasticNeighborBaselineSpread
    )
    if eff_horizon == 0 or decision_checkpoint.current_state.burning_count == 0:
        return StrategicContainmentAssessment(
            step=step_k,
            strategic_horizon_steps=cfg.strategic_horizon_steps,
            effective_horizon_steps=eff_horizon,
            confidence_mode="NO_ACTIVE_FIRE_OR_HORIZON_END",
            samples_executed=0,
            projected_new_ignited_cells_mean=0.0,
            projected_new_ignited_cells_std=0.0,
            projected_front_vector_drow_dcol=(0.0, 0.0),
            vulnerability_source=vuln_source,
            projected_vulnerability_exposure=0.0,
            top_corridors=(),
            chokepoint_cells=(),
            priority_by_cell=MappingProxyType({}),
            downstream_spread_by_cell=MappingProxyType({}),
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    n_samples = cfg.stochastic_sample_count if is_stochastic else 1
    conf_mode = (
        "STOCHASTIC_SAMPLE_PROJECTION" if is_stochastic else "DETERMINISTIC_PHYSICS_PROJECTION"
    )

    sample_new_counts: list[float] = []
    agg_down_cells: dict[tuple[int, int], float] = {}
    agg_down_vuln: dict[tuple[int, int], float] = {}
    agg_vuln_exp = 0.0
    vec_dr = 0.0
    vec_dc = 0.0
    vec_cnt = 0

    init_r, init_c = np.nonzero(decision_checkpoint.current_state.cell_state == int(CellState.BURNING))
    centroid_r = float(init_r.mean())
    centroid_c = float(init_c.mean())

    # Deterministic models need only one rollout; stochastic runs bounded independent seeds.
    base_seed = int(decision_checkpoint.seed)
    for s_idx in range(n_samples):
        if s_idx == 0:
            ckpt_s = decision_checkpoint
        else:
            from dataclasses import replace as _dc_replace

            rng_seed = base_seed + 1009 * s_idx
            ckpt_s = _dc_replace(
                decision_checkpoint,
                seed=rng_seed,
                rng_state=np.random.default_rng(rng_seed).bit_generator.state,
            )
        arrival, new_cnt = _project_one_hold_trajectory(ckpt_s, dataset, eff_horizon)
        sample_new_counts.append(float(new_cnt))
        dc_map, dv_map = _compute_downstream_dag_attribution(arrival, eff_horizon, vuln_grid)
        for fc, val in dc_map.items():
            agg_down_cells[fc] = agg_down_cells.get(fc, 0.0) + val
            agg_down_vuln[fc] = agg_down_vuln.get(fc, 0.0) + dv_map.get(fc, 0.0)
        new_mask = arrival > 0
        if vuln_grid is not None and new_mask.any():
            agg_vuln_exp += float(vuln_grid[new_mask].sum())
        if new_mask.any():
            nr, nc = np.nonzero(new_mask)
            vec_dr += float(nr.mean()) - centroid_r
            vec_dc += float(nc.mean()) - centroid_c
            vec_cnt += 1

    mean_new = float(np.mean(sample_new_counts))
    std_new = float(np.std(sample_new_counts)) if len(sample_new_counts) > 1 else 0.0
    front_vec = (vec_dr / vec_cnt, vec_dc / vec_cnt) if vec_cnt > 0 else (0.0, 0.0)
    mean_vuln_exp = agg_vuln_exp / n_samples

    corridors: list[StrategicTargetCorridor] = []
    chokepoints: list[tuple[int, int]] = []
    prio_map: dict[tuple[int, int], float] = {}
    down_map: dict[tuple[int, int], float] = {}

    for fc in sorted(agg_down_cells):
        fr, fcol = fc
        mean_down = agg_down_cells[fc] / n_samples
        mean_dv = agg_down_vuln.get(fc, 0.0) / n_samples
        burnable_nbrs = 0
        for dr, dc in _MOORE8_OFFSETS:
            nr, nc = fr + dr, fcol + dc
            if 0 <= nr < rows and 0 <= nc < cols and bm[nr, nc]:
                burnable_nbrs += 1
        is_choke = (
            burnable_nbrs <= cfg.chokepoint_max_burnable_neighbors
            and mean_down >= cfg.chokepoint_min_downstream_cells
        )
        # Priority equals downstream projected spread cells + vulnerability exposure (no magic hacks).
        prio = mean_down + mean_dv
        down_map[fc] = mean_down
        prio_map[fc] = prio
        if is_choke:
            chokepoints.append(fc)
        corridors.append(
            StrategicTargetCorridor(
                cell=fc,
                downstream_projected_spread_cells=mean_down,
                downstream_vulnerability_score=mean_dv,
                burnable_neighbor_count=burnable_nbrs,
                is_chokepoint=is_choke,
                strategic_priority=prio,
            )
        )

    corridors.sort(
        key=lambda tc: (
            -round(tc.strategic_priority, 6),
            0 if tc.is_chokepoint else 1,
            tc.cell[0],
            tc.cell[1],
        )
    )
    return StrategicContainmentAssessment(
        step=step_k,
        strategic_horizon_steps=cfg.strategic_horizon_steps,
        effective_horizon_steps=eff_horizon,
        confidence_mode=conf_mode,
        samples_executed=n_samples,
        projected_new_ignited_cells_mean=mean_new,
        projected_new_ignited_cells_std=std_new,
        projected_front_vector_drow_dcol=front_vec,
        vulnerability_source=vuln_source,
        projected_vulnerability_exposure=mean_vuln_exp,
        top_corridors=tuple(corridors[: cfg.top_corridors_limit]),
        chokepoint_cells=tuple(chokepoints),
        priority_by_cell=MappingProxyType(prio_map),
        downstream_spread_by_cell=MappingProxyType(down_map),
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


def evaluate_wind_shift_strategic_impact(
    previous: StrategicContainmentAssessment,
    current: StrategicContainmentAssessment,
    *,
    active_assigned_targets: tuple[tuple[int, int], ...] = (),
    direction_shift_threshold_deg: float = 30.0,
    min_corridor_jaccard: float = 0.5,
) -> WindShiftStrategicImpact:
    """Compare previous vs post-shift strategic assessments to detect invalidation."""
    pv = previous.projected_front_vector_drow_dcol
    cv = current.projected_front_vector_drow_dcol
    p_norm = math.hypot(pv[0], pv[1])
    c_norm = math.hypot(cv[0], cv[1])
    dir_shift: float | None = None
    if p_norm > 1e-6 and c_norm > 1e-6:
        cos_a = max(-1.0, min(1.0, (pv[0] * cv[0] + pv[1] * cv[1]) / (p_norm * c_norm)))
        dir_shift = math.degrees(math.acos(cos_a))

    prev_top = {tc.cell for tc in previous.top_corridors}
    curr_top = {tc.cell for tc in current.top_corridors}
    union = prev_top | curr_top
    jaccard = (len(prev_top & curr_top) / len(union)) if union else 1.0

    stale = tuple(sorted(fc for fc in active_assigned_targets if fc not in curr_top))
    reasons: list[str] = []
    if dir_shift is not None and dir_shift >= direction_shift_threshold_deg:
        reasons.append(f"FRONT_DIRECTION_SHIFT_{dir_shift:.1f}DEG")
    if jaccard < min_corridor_jaccard:
        reasons.append(f"CORRIDOR_OVERLAP_LOW_{jaccard:.2f}")
    if stale:
        reasons.append(f"STALE_ACTIVE_TARGETS_{len(stale)}")
    invalidated = bool(reasons)
    return WindShiftStrategicImpact(
        corridor_direction_shift_deg=dir_shift,
        corridor_jaccard_overlap=jaccard,
        stale_assigned_targets=stale,
        strategic_plan_invalidated=invalidated,
        reason=",".join(reasons) if reasons else "CORRIDOR_REMAINS_VALID",
    )

"""Dynamic fire-front analysis, sector partitioning, and operational task generation (Phase 7).

Reuses Phase 4 ``ResourceDemandAssessment.tasks`` and Phase 7.3
``StrategicContainmentAssessment`` without re-running demand estimation or
rolling-horizon loops. Produces frozen contracts from
``fireline.optimization.extinction_contracts``:
  - ``FireSectorSummary`` (dynamically partitioned by front geometry & propagation vector)
  - ``OperationalTaskDescriptor`` (roles, spread/crew/spotting separation, feasibility)
  - ``OperationalTaskPlan``

Complexity (grid R x C, active burning cells B, probing cap P):
  - Time:  O(R*C + B log B + P)
  - Space: O(R*C)
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.ndimage import label as _ndimage_label

from fireline.agents.dispatch import DispatchConfig, compute_target_spread_risk
from fireline.agents.suppression import SuppressionConfig
from fireline.agents.targets import find_engagement_cells
from fireline.agents.traversability import (
    TraversabilityPolicy,
    build_traversability_grid,
    get_static_traversability_components,
)
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import is_diagonal_corner_clear
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.contracts.weather import WeatherStep, wind_from_deg_to_grid_vector
from fireline.optimization.extinction_contracts import (
    ExtendedTaskRole,
    FireSectorSummary,
    OperationalTaskDescriptor,
    OperationalTaskPlan,
)
from fireline.optimization.resource_demand import (
    OperationalTaskCategory,
    OperationalTaskSpec,
    ResourceDemandAssessment,
    estimate_incident_resource_demand,
)
from fireline.optimization.strategic import StrategicContainmentAssessment
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import SimulationCheckpoint
from fireline.simulation.physics_params import PhysicsSpreadParameters
from fireline.simulation.spotting import (
    SpottingParameters,
    compute_max_spotting_distance_m,
    evaluate_explicit_spotting_candidate,
    resolve_source_vegetation_lofting,
)
from fireline.simulation.state import CellState

_EPS = 1e-9
_MOORE8: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)
_VON_NEUMANN4_STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)


@dataclass(frozen=True)
class OperationalTaskConfig:
    """Configuration for dynamic fire-front analysis, sectoring, and task classification."""

    min_sector_azimuth_span_deg: float = 45.0
    max_sectors_per_front: int = 8
    min_cells_for_angular_partition: int = 4
    spot_recency_steps: int = 3
    enable_spotting_reachability_probe: bool = True
    respect_model_enable_spotting: bool = True
    max_spotting_probe_sources: int = 24
    max_spotting_probe_targets_per_source: int = 8
    chokepoint_max_burnable_neighbors: int = 5
    chokepoint_min_downstream_cells: float = 1.5
    residual_fire_max_unburned_neighbors: int = 0
    head_fire_alignment_cos_threshold: float = 0.50
    rear_fire_alignment_cos_threshold: float = -0.35
    deduplicate_by_fire_cell: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_sector_azimuth_span_deg) or not (
            0.0 < self.min_sector_azimuth_span_deg <= 360.0
        ):
            raise ValueError(
                f"min_sector_azimuth_span_deg must be in (0, 360], got {self.min_sector_azimuth_span_deg}"
            )
        if self.max_sectors_per_front < 1:
            raise ValueError(
                f"max_sectors_per_front must be >= 1, got {self.max_sectors_per_front}"
            )
        if self.min_cells_for_angular_partition < 1:
            raise ValueError(
                f"min_cells_for_angular_partition must be >= 1, got {self.min_cells_for_angular_partition}"
            )
        if self.spot_recency_steps < 0:
            raise ValueError(f"spot_recency_steps must be >= 0, got {self.spot_recency_steps}")
        if self.max_spotting_probe_sources < 1:
            raise ValueError(
                f"max_spotting_probe_sources must be >= 1, got {self.max_spotting_probe_sources}"
            )
        if self.max_spotting_probe_targets_per_source < 1:
            raise ValueError(
                "max_spotting_probe_targets_per_source must be >= 1, "
                f"got {self.max_spotting_probe_targets_per_source}"
            )
        if not (-1.0 < self.head_fire_alignment_cos_threshold <= 1.0):
            raise ValueError(
                "head_fire_alignment_cos_threshold must be in (-1, 1], "
                f"got {self.head_fire_alignment_cos_threshold}"
            )
        if not (-1.0 <= self.rear_fire_alignment_cos_threshold < self.head_fire_alignment_cos_threshold):
            raise ValueError(
                "rear_fire_alignment_cos_threshold must be in [-1, head_fire_alignment_cos_threshold), "
                f"got {self.rear_fire_alignment_cos_threshold}"
            )


def _grid_vector_to_azimuth_deg(drow: float, dcol: float) -> float:
    """Convert north-up grid vector (drow, dcol) to bearing degrees CW from North [0, 360)."""
    if abs(drow) <= _EPS and abs(dcol) <= _EPS:
        return 0.0
    return float(math.degrees(math.atan2(dcol, -drow)) % 360.0)


def _azimuth_deg_to_grid_vector(az_deg: float) -> tuple[float, float]:
    """Convert bearing degrees CW from North to unit north-up grid vector (drow, dcol)."""
    rad = math.radians(az_deg)
    return (-math.cos(rad), math.sin(rad))


def _resolve_causal_wind(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    step: int,
    weather_timeline: Any | None = None,
) -> tuple[float | None, float | None, tuple[float, float] | None, WeatherStep | None]:
    """Return (wind_speed_m_s, wind_from_deg, wind_to_grid_vec, weather_step) causally at `step`."""
    tl = weather_timeline if weather_timeline is not None else dataset.weather_timeline
    if tl is not None:
        from fireline.data.weather_continuity import resolve_weather_for_step

        res = resolve_weather_for_step(
            tl,
            step,
            decision_step=int(checkpoint.next_step_index),
            causal_only=True,
        )
        if res.is_available and res.weather_step is not None:
            ws = res.weather_step
            return (
                float(ws.wind_speed_m_s),
                float(ws.wind_direction_from_deg),
                ws.wind_grid_vector,
                ws,
            )
    elif dataset.weather is not None and step in dataset.weather.records["step"].values:
        ws = dataset.weather.get_step(step)
        return (
            float(ws.wind_speed_m_s),
            float(ws.wind_direction_from_deg),
            ws.wind_grid_vector,
            ws,
        )
    snap = checkpoint.spread_model_snapshot
    est_prof = getattr(snap, "estimated_profile", None)
    if (
        est_prof is not None
        and est_prof.wind_speed_m_s is not None
        and est_prof.wind_direction_from_deg is not None
    ):
        spd = float(est_prof.wind_speed_m_s)
        deg = float(est_prof.wind_direction_from_deg)
        return spd, deg, wind_from_deg_to_grid_vector(deg), None
    return None, None, None, None


def _compute_surface_passable_mask(
    cell_state: np.ndarray,
    dataset: FirelineDataset,
) -> np.ndarray:
    """Return boolean surface spread passability mask excluding water & non-burnable cells."""
    passable = cell_state != int(CellState.NON_BURNABLE)
    if dataset.burnable_mask is not None and dataset.burnable_mask.shape == cell_state.shape:
        passable = passable & (dataset.burnable_mask.data != 0)
    lc_lyr = dataset.landcover_code
    if lc_lyr is not None and lc_lyr.shape == cell_state.shape:
        passable = passable & (lc_lyr.data != WATER_LANDCOVER_CODE)
    return passable


def _find_surface_fire_fronts(
    burning_mask: np.ndarray,
    surface_passable: np.ndarray,
) -> tuple[dict[tuple[int, int], int], list[list[tuple[int, int]]]]:
    """Group BURNING cells into corner-safe Moore-8 surface fire fronts."""
    rows, cols = burning_mask.shape
    front_by_cell: dict[tuple[int, int], int] = {}
    fronts: list[list[tuple[int, int]]] = []
    rs, cs = np.nonzero(burning_mask)
    for r_i, c_i in zip(rs.tolist(), cs.tolist()):
        start = (int(r_i), int(c_i))
        if start in front_by_cell:
            continue
        fid = len(fronts)
        cells: list[tuple[int, int]] = []
        q = deque([start])
        front_by_cell[start] = fid
        while q:
            cr, cc = q.popleft()
            cells.append((cr, cc))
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
        cells.sort()
        fronts.append(cells)
    return front_by_cell, fronts


def _count_water_separated_fronts(
    fronts: list[list[tuple[int, int]]],
    surface_passable: np.ndarray,
) -> int:
    """Count active fronts separated from at least one other front by water/non-burnable barriers."""
    if len(fronts) <= 1:
        return 0
    # 4-connectivity on surface_passable is mathematically identical to Moore-8 with
    # is_diagonal_corner_clear(surface_passable, ..., require_both_orthogonal=True).
    landmass_labels, _ = _ndimage_label(surface_passable, structure=_VON_NEUMANN4_STRUCT)
    front_landmasses: list[set[int]] = []
    all_landmasses: set[int] = set()
    for cells in fronts:
        lms = {int(landmass_labels[r, c]) for r, c in cells if int(landmass_labels[r, c]) > 0}
        front_landmasses.append(lms)
        all_landmasses.update(lms)

    if len(all_landmasses) > 1:
        return len(fronts)

    # Even on one landmass, check if two fronts touch diagonally across a blocked water corner.
    rows, cols = surface_passable.shape
    front_by_cell = {cell: fid for fid, cells in enumerate(fronts) for cell in cells}
    pinched_fronts: set[int] = set()
    for fid, cells in enumerate(fronts):
        for r, c in cells:
            for dr in (-1, 1):
                for dc in (-1, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        other_fid = front_by_cell.get((nr, nc))
                        if other_fid is not None and other_fid != fid:
                            if not is_diagonal_corner_clear(
                                surface_passable, r, c, nr, nc, require_both_orthogonal=True
                            ):
                                pinched_fronts.add(fid)
                                pinched_fronts.add(other_fid)
    return len(pinched_fronts)


def _compute_front_propagation_vector(
    front_cells: list[tuple[int, int]],
    *,
    cell_state: np.ndarray,
    surface_passable: np.ndarray,
    wind_speed_m_s: float | None,
    wind_vec_drow_dcol: tuple[float, float] | None,
    strategic_front_vec: tuple[float, float] | None,
) -> tuple[float, float]:
    """Resolve unit propagation vector (drow, dcol) for a fire front without fixed headings."""
    rows, cols = cell_state.shape
    out_dr = 0.0
    out_dc = 0.0
    for r, c in front_cells:
        for dr, dc in _MOORE8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                surface_passable, r, c, nr, nc, require_both_orthogonal=True
            ):
                continue
            if int(cell_state[nr, nc]) == int(CellState.UNBURNED) and surface_passable[nr, nc]:
                inv_len = 1.0 / math.hypot(dr, dc)
                out_dr += dr * inv_len
                out_dc += dc * inv_len

    out_norm = math.hypot(out_dr, out_dc)
    comb_dr = (out_dr / out_norm) if out_norm > _EPS else 0.0
    comb_dc = (out_dc / out_norm) if out_norm > _EPS else 0.0

    if wind_vec_drow_dcol is not None and (wind_speed_m_s is None or wind_speed_m_s > 0.25):
        w_weight = 2.0 + (float(wind_speed_m_s) * 0.5 if wind_speed_m_s is not None else 0.0)
        comb_dr += w_weight * wind_vec_drow_dcol[0]
        comb_dc += w_weight * wind_vec_drow_dcol[1]

    if strategic_front_vec is not None:
        s_norm = math.hypot(strategic_front_vec[0], strategic_front_vec[1])
        if s_norm > _EPS:
            comb_dr += 1.5 * (strategic_front_vec[0] / s_norm)
            comb_dc += 1.5 * (strategic_front_vec[1] / s_norm)

    c_norm = math.hypot(comb_dr, comb_dc)
    if c_norm > _EPS:
        return (comb_dr / c_norm, comb_dc / c_norm)
    return (-1.0, 0.0)


def _partition_front_into_sectors(
    fid: int,
    front_cells: list[tuple[int, int]],
    *,
    prop_vec: tuple[float, float],
    cfg: OperationalTaskConfig,
) -> list[tuple[str, float, list[tuple[int, int]]]]:
    """Dynamically partition a connected fire front into non-empty angular sectors.

    Returns list of (sector_id, sector_azimuth_deg, cells). Never hard-codes
    WEST/EAST labels or fixed sector counts.
    """
    prop_az = _grid_vector_to_azimuth_deg(prop_vec[0], prop_vec[1])
    if len(front_cells) < cfg.min_cells_for_angular_partition:
        return [(f"front_{fid}_sector_0", prop_az, list(front_cells))]

    cent_r = sum(r for r, _ in front_cells) / float(len(front_cells))
    cent_c = sum(c for _, c in front_cells) / float(len(front_cells))

    # Compute relative angle in [-180, 180) centered on propagation azimuth (0 = head).
    rel_angles: list[tuple[float, tuple[int, int]]] = []
    for r, c in front_cells:
        dr = float(r) - cent_r
        dc = float(c) - cent_c
        if math.hypot(dr, dc) <= _EPS:
            rel_deg = 0.0
        else:
            cell_az = _grid_vector_to_azimuth_deg(dr, dc)
            rel_deg = ((cell_az - prop_az + 180.0) % 360.0) - 180.0
        rel_angles.append((rel_deg, (r, c)))

    sorted_angles = sorted(a for a, _ in rel_angles)
    max_gap = 0.0
    for idx in range(len(sorted_angles)):
        a0 = sorted_angles[idx]
        a1 = sorted_angles[(idx + 1) % len(sorted_angles)]
        gap = (a1 - a0) % 360.0
        if gap > max_gap:
            max_gap = gap
    angular_span = max(0.0, 360.0 - max_gap)

    if angular_span < cfg.min_sector_azimuth_span_deg * 1.5:
        return [(f"front_{fid}_sector_0", prop_az, list(front_cells))]

    # Adapt number of bins to front cell count and angular span, bounded by config.
    if len(front_cells) < 8:
        target_bins = 2 if angular_span >= 120.0 else 1
    else:
        raw_bins = max(2, min(cfg.max_sectors_per_front, int(round(math.sqrt(len(front_cells))))))
        if angular_span >= 180.0 and cfg.max_sectors_per_front >= 4:
            raw_bins = max(4, raw_bins)
        max_by_span = max(1, int(math.floor(360.0 / cfg.min_sector_azimuth_span_deg)))
        target_bins = min(cfg.max_sectors_per_front, max_by_span, raw_bins)

    if target_bins <= 1:
        return [(f"front_{fid}_sector_0", prop_az, list(front_cells))]

    bin_width = 360.0 / float(target_bins)
    half_bin = 0.5 * bin_width
    bins: dict[int, list[tuple[int, int]]] = {}
    for rel_deg, cell in rel_angles:
        # Shift so bin 0 is centered at rel_deg == 0 (head direction).
        shifted = (rel_deg + half_bin) % 360.0
        b_idx = int(shifted // bin_width) % target_bins
        bins.setdefault(b_idx, []).append(cell)

    result: list[tuple[str, float, list[tuple[int, int]]]] = []
    for s_num, b_idx in enumerate(sorted(bins)):
        b_cells = sorted(bins[b_idx])
        # Compute mean circular azimuth of cells in this sector.
        sin_sum = 0.0
        cos_sum = 0.0
        for r, c in b_cells:
            dr = float(r) - cent_r
            dc = float(c) - cent_c
            norm = math.hypot(dr, dc)
            if norm > _EPS:
                az_rad = math.radians(_grid_vector_to_azimuth_deg(dr, dc))
                sin_sum += math.sin(az_rad)
                cos_sum += math.cos(az_rad)
        if math.hypot(sin_sum, cos_sum) > _EPS:
            mean_az = float(math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0)
        else:
            mean_az = float((prop_az + b_idx * bin_width) % 360.0)
        result.append((f"front_{fid}_sector_{s_num}", mean_az, b_cells))
    return result


def _estimate_spotting_risk_for_cells(
    cells_to_probe: list[tuple[int, int]],
    *,
    task_by_cell: Mapping[tuple[int, int], OperationalTaskSpec],
    cell_state: np.ndarray,
    fuel_remaining: np.ndarray,
    dataset: FirelineDataset,
    snap_model: object,
    wind_spd: float | None,
    wind_deg: float | None,
    wind_vec: tuple[float, float] | None,
    weather_step: WeatherStep | None,
    step: int,
    elapsed_min: float,
    cfg: OperationalTaskConfig,
) -> dict[tuple[int, int], float]:
    """Deterministically probe downwind spotting reachability using simulation/spotting.py."""
    risks: dict[tuple[int, int], float] = {fc: 0.0 for fc in cells_to_probe}
    if not cfg.enable_spotting_reachability_probe or not cells_to_probe:
        return risks

    p_spread = getattr(snap_model, "params", None)
    if isinstance(p_spread, PhysicsSpreadParameters):
        if cfg.respect_model_enable_spotting and not p_spread.enable_spotting:
            return risks
        spot_params = p_spread.spotting_params
    else:
        if cfg.respect_model_enable_spotting:
            return risks
        spot_params = SpottingParameters()

    if wind_spd is None or wind_deg is None or wind_vec is None or float(wind_spd) <= 0.0:
        return risks

    unburned_mask = (cell_state == int(CellState.UNBURNED)) & (fuel_remaining > 0.0)
    if dataset.landcover_code is not None:
        unburned_mask = unburned_mask & (dataset.landcover_code.data != WATER_LANDCOVER_CODE)
    if not unburned_mask.any():
        return risks

    lc_arr = dataset.landcover_code.data if dataset.landcover_code is not None else None
    canopy_lyr = dataset.get_layer("canopy_cover_fraction")
    canopy_arr = canopy_lyr.data if canopy_lyr is not None else None

    est_prof = getattr(snap_model, "estimated_profile", None)
    if dataset.fuel_moisture_pct is not None:
        moist_arr = np.asarray(dataset.fuel_moisture_pct.data, dtype=np.float64)
    elif est_prof is not None and est_prof.fuel_moisture_pct is not None:
        moist_arr = np.full(cell_state.shape, float(est_prof.fuel_moisture_pct), dtype=np.float64)
    else:
        return risks

    if dataset.elevation_m is not None:
        elev_arr = np.asarray(dataset.elevation_m.data, dtype=np.float64)
        elev_valid = (
            dataset.elevation_m.valid_mask
            if dataset.elevation_m.valid_mask is not None
            else np.isfinite(elev_arr)
        )
    else:
        elev_arr = np.zeros(cell_state.shape, dtype=np.float64)
        elev_valid = np.ones(cell_state.shape, dtype=bool)

    ub_r, ub_c = np.nonzero(unburned_mask)
    cell_m = float(dataset.grid.cell_size_m)
    w_dr, w_dc = float(wind_vec[0]), float(wind_vec[1])

    # Probe highest-intensity burning cells first, bounded by max_spotting_probe_sources.
    ranked_sources = sorted(
        cells_to_probe,
        key=lambda fc: (
            -float(task_by_cell[fc].fireline_intensity_kw_per_m) if fc in task_by_cell else 0.0,
            fc[0],
            fc[1],
        ),
    )[: cfg.max_spotting_probe_sources]

    for sr, sc in ranked_sources:
        fc = (sr, sc)
        fuel_val = float(fuel_remaining[sr, sc])
        if fuel_val <= 0.0:
            continue
        t_spec = task_by_cell.get(fc)
        intensity = float(t_spec.fireline_intensity_kw_per_m) if t_spec is not None else 0.0
        if intensity < spot_params.min_spotting_intensity_kw_per_m:
            continue
        veg_factor, _, veg_reject = resolve_source_vegetation_lofting(
            sr, sc, landcover_arr=lc_arr, canopy_arr=canopy_arr, params=spot_params
        )
        if veg_reject is not None or veg_factor <= 0.0:
            continue
        max_dist_m = compute_max_spotting_distance_m(intensity, float(wind_spd), veg_factor, spot_params)
        if max_dist_m <= cell_m * 0.5:
            continue

        # Vectorized downwind cone filter over unburned cells.
        dr_arr = (ub_r - sr).astype(np.float64)
        dc_arr = (ub_c - sc).astype(np.float64)
        dist_m_arr = cell_m * np.hypot(dr_arr, dc_arr)
        in_range = (dist_m_arr >= max(cell_m * 0.5, spot_params.min_transport_distance_m * 0.5)) & (
            dist_m_arr <= max_dist_m
        )
        if not in_range.any():
            continue
        dr_f = dr_arr[in_range]
        dc_f = dc_arr[in_range]
        dm_f = dist_m_arr[in_range]
        ur_f = ub_r[in_range]
        uc_f = ub_c[in_range]
        cos_arr = (dr_f * w_dr + dc_f * w_dc) / np.maximum(dm_f / cell_m, _EPS)
        aligned = cos_arr >= 0.45
        if not aligned.any():
            continue
        cand_indices = np.nonzero(aligned)[0]
        # Score candidates by wind alignment and proximity to median landing range.
        target_range = max_dist_m * spot_params.landing_distance_lognormal_median_frac
        scores = cos_arr[cand_indices] / (
            1.0 + np.abs(dm_f[cand_indices] - target_range) / max(cell_m, 1.0)
        )
        top_order = np.argsort(-scores)[: cfg.max_spotting_probe_targets_per_source]

        w_eff = min(fuel_val, 4.0)
        head_ros_est = (intensity * 60.0) / max(_EPS, spot_params.heat_of_combustion_kj_per_kg * w_eff)
        best_risk = 0.0
        for oi in top_order:
            idx = int(cand_indices[int(oi)])
            tc = (int(ur_f[idx]), int(uc_f[idx]))
            rec = evaluate_explicit_spotting_candidate(
                source_cell=fc,
                target_cell=tc,
                grid=dataset.grid,
                cell_state=cell_state,
                fuel_remaining=fuel_remaining,
                moisture_arr=moist_arr,
                elev_arr=elev_arr,
                elev_valid=elev_valid,
                landcover_arr=lc_arr,
                canopy_arr=canopy_arr,
                head_ros_m_per_min=head_ros_est,
                wind_speed_m_s=float(wind_spd),
                wind_direction_from_deg=float(wind_deg),
                weather_step=weather_step,
                params=spot_params,
                step=step,
                elapsed_start_min=elapsed_min,
            )
            if rec.rejection_reason is None:
                risk = min(1.0, max(0.0, rec.estimated_transport_likelihood * rec.ignition_probability))
                if risk > best_risk:
                    best_risk = risk
        risks[fc] = best_risk
    return risks


def _classify_task_role(
    fc: tuple[int, int],
    *,
    base_task: OperationalTaskSpec,
    front_centroid: tuple[float, float],
    prop_vec: tuple[float, float],
    fid: int,
    primary_front_id: int,
    front_size: int,
    cell_state: np.ndarray,
    surface_passable: np.ndarray,
    asset_crit: float,
    is_recent_spot: bool,
    chokepoint_set: set[tuple[int, int]],
    top_corridor_set: set[tuple[int, int]],
    cfg: OperationalTaskConfig,
) -> ExtendedTaskRole:
    """Classify a single active burning cell into an ExtendedTaskRole."""
    if (
        base_task.unburned_neighbor_count <= cfg.residual_fire_max_unburned_neighbors
        and asset_crit <= _EPS
        and base_task.projected_downstream_spread_cells <= 0.05
    ):
        return ExtendedTaskRole.RESIDUAL_FIRE

    if asset_crit > _EPS or base_task.category == OperationalTaskCategory.VULNERABLE_ASSET_PROTECTION:
        return ExtendedTaskRole.VULNERABLE_ASSET_PROTECTION

    if is_recent_spot or (
        base_task.category == OperationalTaskCategory.ISOLATED_SPOT_FIRE_SUPPRESSION and front_size <= 3
    ):
        return ExtendedTaskRole.ISOLATED_SPOT_FIRE

    if fc in chokepoint_set or base_task.category == OperationalTaskCategory.STRATEGIC_CHOKEPOINT_DEFENSE:
        return ExtendedTaskRole.CHOKEPOINT_PROTECTION

    # Compute unit directional vector from front centroid (or local outward spread if at centroid).
    dr = float(fc[0]) - front_centroid[0]
    dc = float(fc[1]) - front_centroid[1]
    norm = math.hypot(dr, dc)
    if norm <= _EPS:
        rows, cols = cell_state.shape
        out_dr = 0.0
        out_dc = 0.0
        for d_r, d_c in _MOORE8:
            nr, nc = fc[0] + d_r, fc[1] + d_c
            if 0 <= nr < rows and 0 <= nc < cols and int(cell_state[nr, nc]) == int(CellState.UNBURNED):
                if abs(d_r) == 1 and abs(d_c) == 1 and not is_diagonal_corner_clear(
                    surface_passable, fc[0], fc[1], nr, nc, require_both_orthogonal=True
                ):
                    continue
                out_dr += float(d_r)
                out_dc += float(d_c)
        o_norm = math.hypot(out_dr, out_dc)
        if o_norm > _EPS:
            u_dr, u_dc = out_dr / o_norm, out_dc / o_norm
        else:
            u_dr, u_dc = prop_vec
    else:
        u_dr, u_dc = dr / norm, dc / norm

    forward_cos = u_dr * prop_vec[0] + u_dc * prop_vec[1]
    # North-up 2D determinant: positive on RIGHT side of heading vector, negative on LEFT.
    side_det = u_dr * prop_vec[1] - u_dc * prop_vec[0]

    if fid != primary_front_id and (
        front_size < cfg.min_cells_for_angular_partition
        or forward_cos < cfg.head_fire_alignment_cos_threshold
    ):
        return ExtendedTaskRole.SEPARATE_FRONT

    if forward_cos >= cfg.head_fire_alignment_cos_threshold or (
        norm <= _EPS and base_task.category == OperationalTaskCategory.HEAD_FIRE_INTERCEPTION
    ):
        return ExtendedTaskRole.HEAD_FIRE

    if fid != primary_front_id:
        return ExtendedTaskRole.SEPARATE_FRONT

    if (
        fc in top_corridor_set
        and base_task.projected_downstream_spread_cells >= cfg.chokepoint_min_downstream_cells
    ):
        return ExtendedTaskRole.STRATEGIC_CORRIDOR

    if forward_cos <= cfg.rear_fire_alignment_cos_threshold:
        return ExtendedTaskRole.REAR_FIRE

    if side_det > 0.0:
        return ExtendedTaskRole.RIGHT_FLANK

    return ExtendedTaskRole.LEFT_FLANK


def build_operational_task_plan(
    checkpoint: SimulationCheckpoint,
    dataset: FirelineDataset,
    *,
    demand_assessment: ResourceDemandAssessment | None = None,
    strategic_assessment: StrategicContainmentAssessment | None = None,
    assets: AssetDataset | None = None,
    config: OperationalTaskConfig | None = None,
    weather_timeline: Any | None = None,
) -> OperationalTaskPlan:
    """Build dynamic fire-front sectors and operational tasks from checkpoint & demand assessment.

    Strictly reuses ``demand_assessment.tasks`` and ``strategic_assessment`` when
    provided without re-running demand estimation or rolling-horizon loops. Never
    assigns water, non-burnable, already-burned, or already-suppressed cells.
    """
    t0 = time.perf_counter()
    cfg = config or OperationalTaskConfig()
    if demand_assessment is None:
        demand_assessment = estimate_incident_resource_demand(
            checkpoint,
            dataset,
            assets=assets,
            strategic_assessment=strategic_assessment,
        )
    sim_state = checkpoint.current_state
    step = int(checkpoint.next_step_index)
    elapsed_min = float(sim_state.elapsed_minutes)
    cell_state = sim_state.cell_state
    rows, cols = dataset.grid.shape

    ctrl = checkpoint.controller_snapshot
    trav_pol = ctrl.config.traversability if ctrl is not None else TraversabilityPolicy()
    dcfg = ctrl.config.dispatch if ctrl is not None else DispatchConfig()
    eng_r = max(0, int(dcfg.engagement_range_cells))
    allow_direct = eng_r == 0 or bool(dcfg.allow_direct_target_cell_fallback)

    lc_arr = dataset.landcover_code.data if dataset.landcover_code is not None else None
    bm_arr = dataset.burnable_mask.data if dataset.burnable_mask is not None else None
    surface_passable = _compute_surface_passable_mask(cell_state, dataset)
    burning_mask = cell_state == int(CellState.BURNING)

    # 1. Active fire-front Moore-8 connectivity respecting diagonal water corners.
    front_by_cell, fronts = _find_surface_fire_fronts(burning_mask, surface_passable)
    water_separated_cnt = _count_water_separated_fronts(fronts, surface_passable)

    # 2. Corner-safe crew traversability components (4-connected == corner-clear Moore-8).
    base_trav, _ = get_static_traversability_components(dataset, policy=trav_pol)
    crew_comp_labels, _ = _ndimage_label(base_trav, structure=_VON_NEUMANN4_STRUCT)
    trav_grid = build_traversability_grid(
        dataset,
        policy=trav_pol,
        active_fire_mask=burning_mask,
    )

    # 3. Causal weather & optional asset criticality.
    wind_spd, wind_deg, wind_vec, weather_step = _resolve_causal_wind(
        checkpoint, dataset, step=step, weather_timeline=weather_timeline
    )
    asset_crit_map: np.ndarray | None = None
    if assets is not None and len(assets.records) > 0:
        rast = rasterize_assets_to_grid(assets, dataset.grid)
        asset_crit_map = np.maximum(rast.direct_criticality_map, rast.buffered_criticality_map)

    # 4. Recent spot ignition cells from checkpoint events.
    recent_spot_cells: set[tuple[int, int]] = set()
    for ev in checkpoint.simulation_events:
        if (
            ev.event_type.value == "SPOT_IGNITION"
            and ev.row is not None
            and ev.col is not None
            and (step - int(ev.step)) <= cfg.spot_recency_steps
        ):
            recent_spot_cells.add((int(ev.row), int(ev.col)))

    # 5. Validate, filter, and deduplicate demand_assessment.tasks (never assign water/burned/suppressed).
    committed_targets: set[tuple[int, int]] = set()
    if ctrl is not None:
        for u in ctrl.states.values():
            if u.assigned_target is not None:
                committed_targets.add(tuple(u.assigned_target.fire_cell))

    rejected_targets: list[tuple[tuple[int, int], str]] = []
    valid_spec_by_cell: dict[tuple[int, int], OperationalTaskSpec] = {}
    for spec in demand_assessment.tasks:
        r, c = int(spec.fire_cell[0]), int(spec.fire_cell[1])
        fc = (r, c)
        if not dataset.grid.in_bounds(r, c):
            rejected_targets.append((fc, "TARGET_OUT_OF_BOUNDS"))
            continue
        if lc_arr is not None and int(lc_arr[r, c]) == WATER_LANDCOVER_CODE:
            rejected_targets.append((fc, "NON_FLAMMABLE_WATER_CELL"))
            continue
        if bm_arr is not None and int(bm_arr[r, c]) == 0:
            rejected_targets.append((fc, "NON_BURNABLE_CELL"))
            continue
        cstate = int(cell_state[r, c])
        if cstate == int(CellState.NON_BURNABLE):
            rejected_targets.append((fc, "NON_BURNABLE_CELL"))
            continue
        if cstate == int(CellState.BURNED):
            rejected_targets.append((fc, "ALREADY_BURNED_CELL"))
            continue
        if cstate == int(CellState.SUPPRESSED):
            rejected_targets.append((fc, "ALREADY_SUPPRESSED_CELL"))
            continue
        if cstate != int(CellState.BURNING):
            rejected_targets.append((fc, "CELL_NOT_CURRENTLY_BURNING"))
            continue
        if fc in committed_targets:
            rejected_targets.append((fc, "ALREADY_COMMITTED_TARGET"))
            continue
        if fc in valid_spec_by_cell:
            if cfg.deduplicate_by_fire_cell:
                existing = valid_spec_by_cell[fc]
                if spec.priority_score > existing.priority_score:
                    rejected_targets.append((fc, "DUPLICATE_FIRE_CELL_DEDUPLICATED"))
                    valid_spec_by_cell[fc] = spec
                else:
                    rejected_targets.append((fc, "DUPLICATE_FIRE_CELL_DEDUPLICATED"))
                continue
        valid_spec_by_cell[fc] = spec

    # If demand_assessment came from an earlier hysteresis step, wrap any newly
    # ignited uncommitted burning cells without re-running full demand estimation.
    synthesized_stale_cells: set[tuple[int, int]] = set()
    if int(demand_assessment.decision_step) != step:
        sup_cfg = ctrl.config.suppression if ctrl is not None else SuppressionConfig()
        eff_grid = (
            ctrl.suppression_effort
            if ctrl is not None
            else (
                sim_state.suppression_effort
                if sim_state.suppression_effort is not None
                else np.zeros(dataset.grid.shape, dtype=np.float64)
            )
        )
        fuel_rate = float(checkpoint.config.fuel_consumption_rate_kg_m2_per_min)
        wind_spd_tmp, _, wind_vec_tmp, _ = _resolve_causal_wind(checkpoint, dataset, step=step)
        w_spd_eff = float(wind_spd_tmp) if wind_spd_tmp is not None else 0.0
        for fc in (cell for cells in fronts for cell in cells):
            if fc in valid_spec_by_cell or fc in committed_targets or not surface_passable[fc[0], fc[1]]:
                continue
            r, c = fc
            unb_cnt = 0
            for dr, dc in _MOORE8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and surface_passable[nr, nc]:
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, r, c, nr, nc, require_both_orthogonal=True
                    ):
                        continue
                    if int(cell_state[nr, nc]) == int(CellState.UNBURNED) and float(sim_state.fuel_remaining[nr, nc]) > 0.0:
                        unb_cnt += 1
            fuel_rem = float(sim_state.fuel_remaining[r, c])
            rem_eff = max(0.0, sup_cfg.required_effort_units(fuel_rem) - float(eff_grid[r, c]))
            t_burn = (fuel_rem / fuel_rate) if fuel_rate > 0.0 else None
            burn_el = (elapsed_min + t_burn) if (t_burn is not None and math.isfinite(t_burn)) else None
            sp_risk = compute_target_spread_risk(fc, sim_state, dataset, wind_vec_tmp, w_spd_eff)
            cat = (
                OperationalTaskCategory.ISOLATED_SPOT_FIRE_SUPPRESSION
                if fc in recent_spot_cells
                else (
                    OperationalTaskCategory.ACTIVE_FRONT_SUPPRESSION
                    if unb_cnt > 0
                    else OperationalTaskCategory.SELF_EXTINGUISHING_LOW_PRIORITY
                )
            )
            valid_spec_by_cell[fc] = OperationalTaskSpec(
                task_id=f"task_r{r}_c{c}",
                category=cat,
                fire_cell=fc,
                front_id=front_by_cell[fc],
                traversability_component=0,
                operationally_necessary=unb_cnt > 0,
                required_effort_units=rem_eff,
                fireline_intensity_kw_per_m=0.0,
                unburned_neighbor_count=unb_cnt,
                spread_risk_score=sp_risk,
                projected_downstream_spread_cells=float(unb_cnt) * (1.0 + 0.15 * w_spd_eff),
                asset_criticality=0.0,
                fuel_remaining_kg_m2=fuel_rem,
                burnout_elapsed_minutes=burn_el,
                time_to_burnout_minutes=t_burn if (t_burn is not None and math.isfinite(t_burn)) else None,
                operational_deadline_minutes=t_burn if (t_burn is not None and math.isfinite(t_burn)) else 20.0,
                reachable_by_configured_unit_ids=(),
                min_configured_eta_minutes=None,
                expected_spread_prevented_cells=float(unb_cnt) * (1.0 + 0.15 * w_spd_eff),
                intervention_success_probability=0.5,
                priority_score=float(unb_cnt) + sp_risk,
                is_spot_ignition_front=fc in recent_spot_cells,
            )
            synthesized_stale_cells.add(fc)

    # 6. Precompute per-cell engagement crew access components & spotting reachability risk.
    crew_access_by_cell: dict[tuple[int, int], tuple[int, ...]] = {}
    all_burning_cells = [cell for cells in fronts for cell in cells]
    for fc in all_burning_cells:
        engs = find_engagement_cells(
            fc,
            trav_grid,
            dataset.grid,
            engagement_range_cells=eng_r,
            allow_direct_target_cell_fallback=allow_direct,
        )
        comp_ids = sorted(
            {int(crew_comp_labels[ec[0], ec[1]]) for ec, _ in engs if int(crew_comp_labels[ec[0], ec[1]]) > 0}
        )
        if not comp_ids and allow_direct and int(crew_comp_labels[fc[0], fc[1]]) > 0:
            comp_ids = [int(crew_comp_labels[fc[0], fc[1]])]
        crew_access_by_cell[fc] = tuple(comp_ids)

    spotting_risk_by_cell = _estimate_spotting_risk_for_cells(
        all_burning_cells,
        task_by_cell=valid_spec_by_cell,
        cell_state=cell_state,
        fuel_remaining=sim_state.fuel_remaining,
        dataset=dataset,
        snap_model=checkpoint.spread_model_snapshot,
        wind_spd=wind_spd,
        wind_deg=wind_deg,
        wind_vec=wind_vec,
        weather_step=weather_step,
        step=step,
        elapsed_min=elapsed_min,
        cfg=cfg,
    )

    # 7. Strategic corridors & chokepoints (reused directly from strategic_assessment).
    chokepoint_set: set[tuple[int, int]] = set()
    top_corridor_set: set[tuple[int, int]] = set()
    strategic_vec: tuple[float, float] | None = None
    if strategic_assessment is not None:
        chokepoint_set = {
            (int(c[0]), int(c[1]))
            for c in strategic_assessment.chokepoint_cells
            if dataset.grid.in_bounds(int(c[0]), int(c[1]))
            and int(cell_state[int(c[0]), int(c[1])]) == int(CellState.BURNING)
        }
        top_corridor_set = {
            (int(tc.cell[0]), int(tc.cell[1])) for tc in strategic_assessment.top_corridors
        }
        strategic_vec = strategic_assessment.projected_front_vector_drow_dcol
    else:
        for fc, spec in valid_spec_by_cell.items():
            if spec.category == OperationalTaskCategory.STRATEGIC_CHOKEPOINT_DEFENSE:
                chokepoint_set.add(fc)

    # Determine primary front (largest downstream threat / cell count).
    primary_front_id = 0
    if fronts:
        def _front_rank(fid: int) -> tuple[float, int]:
            down_sum = sum(
                float(valid_spec_by_cell[c].projected_downstream_spread_cells)
                for c in fronts[fid]
                if c in valid_spec_by_cell
            )
            return (down_sum, len(fronts[fid]))

        primary_front_id = max(range(len(fronts)), key=_front_rank)

    # 8. Partition each active front dynamically into FireSectorSummary sectors.
    sectors: list[FireSectorSummary] = []
    sector_id_by_cell: dict[tuple[int, int], str] = {}
    front_centroid_by_fid: dict[int, tuple[float, float]] = {}
    front_prop_vec_by_fid: dict[int, tuple[float, float]] = {}
    spotting_front_count = 0

    for fid, fcells in enumerate(fronts):
        cent_r = sum(r for r, _ in fcells) / float(len(fcells))
        cent_c = sum(c for _, c in fcells) / float(len(fcells))
        front_centroid_by_fid[fid] = (cent_r, cent_c)
        prop_vec = _compute_front_propagation_vector(
            fcells,
            cell_state=cell_state,
            surface_passable=surface_passable,
            wind_speed_m_s=wind_spd,
            wind_vec_drow_dcol=wind_vec,
            strategic_front_vec=strategic_vec,
        )
        front_prop_vec_by_fid[fid] = prop_vec
        if any(c in recent_spot_cells for c in fcells) or any(
            valid_spec_by_cell[c].is_spot_ignition_front
            for c in fcells
            if c in valid_spec_by_cell
        ):
            spotting_front_count += 1

        raw_sectors = _partition_front_into_sectors(fid, fcells, prop_vec=prop_vec, cfg=cfg)
        for sec_id, sec_az, s_cells in raw_sectors:
            s_cent_r = sum(r for r, _ in s_cells) / float(len(s_cells))
            s_cent_c = sum(c for _, c in s_cells) / float(len(s_cells))
            adj_unburned: set[tuple[int, int]] = set()
            trav_comps: set[int] = set()
            has_spot = False
            spot_exposed = False
            max_int = 0.0
            down_sum = 0.0

            for cell in s_cells:
                sector_id_by_cell[cell] = sec_id
                cr, cc = cell
                for dr, dc in _MOORE8:
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    if abs(dr) == 1 and abs(dc) == 1 and not is_diagonal_corner_clear(
                        surface_passable, cr, cc, nr, nc, require_both_orthogonal=True
                    ):
                        continue
                    if (
                        int(cell_state[nr, nc]) == int(CellState.UNBURNED)
                        and surface_passable[nr, nc]
                        and float(sim_state.fuel_remaining[nr, nc]) > 0.0
                    ):
                        adj_unburned.add((nr, nc))

                trav_comps.update(crew_access_by_cell.get(cell, ()))
                if cell in recent_spot_cells:
                    has_spot = True
                if spotting_risk_by_cell.get(cell, 0.0) > 0.0:
                    spot_exposed = True
                spec = valid_spec_by_cell.get(cell)
                if spec is not None:
                    if spec.is_spot_ignition_front:
                        has_spot = True
                    max_int = max(max_int, float(spec.fireline_intensity_kw_per_m))
                    down_sum += float(spec.projected_downstream_spread_cells)

            sectors.append(
                FireSectorSummary(
                    sector_id=sec_id,
                    front_id=fid,
                    centroid_row_col=(s_cent_r, s_cent_c),
                    azimuth_deg=sec_az,
                    fire_cells=tuple(sorted(s_cells)),
                    unburned_adjacent_cells=len(adj_unburned),
                    traversability_components=tuple(sorted(trav_comps)),
                    has_spot_ignition=has_spot,
                    spot_reachability_exposed=spot_exposed,
                    dominant_intensity_kw_per_m=max_int,
                    projected_downstream_spread_cells=down_sum,
                )
            )

    # 9. Build OperationalTaskDescriptor for every validated operational task.
    ref_prof = demand_assessment.reference_unit_profile
    eff_ref_rate = float(ref_prof.suppression_rate_units_per_min) * float(
        ref_prof.suppression_effectiveness
    )
    strat_mode = (
        strategic_assessment.confidence_mode
        if strategic_assessment is not None
        else "NO_STRATEGIC_ASSESSMENT"
    )
    base_unc_note = f"{demand_assessment.confidence_status};{strat_mode}"

    descriptors: list[OperationalTaskDescriptor] = []
    for fc in sorted(
        valid_spec_by_cell,
        key=lambda cell: (-float(valid_spec_by_cell[cell].priority_score), cell[0], cell[1]),
    ):
        spec = valid_spec_by_cell[fc]
        fid = front_by_cell[fc]
        crew_comps = crew_access_by_cell.get(fc, ())
        spot_risk = float(spotting_risk_by_cell.get(fc, 0.0))
        asset_crit = max(
            float(spec.asset_criticality),
            float(asset_crit_map[fc[0], fc[1]]) if asset_crit_map is not None else 0.0,
        )
        is_spot = bool(fc in recent_spot_cells or spec.is_spot_ignition_front)
        role = _classify_task_role(
            fc,
            base_task=spec,
            front_centroid=front_centroid_by_fid[fid],
            prop_vec=front_prop_vec_by_fid[fid],
            fid=fid,
            primary_front_id=primary_front_id,
            front_size=len(fronts[fid]),
            cell_state=cell_state,
            surface_passable=surface_passable,
            asset_crit=asset_crit,
            is_recent_spot=is_spot,
            chokepoint_set=chokepoint_set,
            top_corridor_set=top_corridor_set,
            cfg=cfg,
        )

        req_cap = max(0.0, float(spec.required_effort_units))
        if req_cap <= _EPS:
            est_dur: float | None = 0.0
        elif eff_ref_rate > _EPS:
            est_dur = req_cap / eff_ref_rate
        else:
            est_dur = None

        feasible = True
        rej_reason: str | None = None
        if not crew_comps:
            feasible = False
            rej_reason = "NO_TRAVERSABLE_ENGAGEMENT_CELL"
        elif req_cap <= _EPS:
            feasible = False
            rej_reason = "ZERO_REMAINING_SUPPRESSION_EFFORT"

        notes: list[str] = [base_unc_note]
        if fc in synthesized_stale_cells:
            notes.append("SYNTHESIZED_FROM_STALE_DEMAND_HYSTERESIS")
        if spot_risk > 0.0:
            notes.append(f"SPOTTING_REACHABLE_RISK={spot_risk:.3f}")
        if not crew_comps:
            notes.append("CREW_ACCESS_BLOCKED_BY_WATER_OR_TERRAIN")

        descriptors.append(
            OperationalTaskDescriptor(
                base_task=spec,
                incident_id=checkpoint.simulation_id,
                checkpoint_step=step,
                role=role,
                sector_id=sector_id_by_cell[fc],
                target_cells=(fc,),
                surface_spread_component_id=fid,
                crew_access_component_ids=crew_comps,
                spotting_reachable_risk=spot_risk,
                required_capabilities=(spec.category.value,),
                required_capacity_units=req_cap,
                estimated_duration_minutes=est_dur,
                uncertainty_note=";".join(notes),
                feasible=feasible,
                rejection_reason=rej_reason,
            )
        )

    return OperationalTaskPlan(
        incident_id=checkpoint.simulation_id,
        step=step,
        elapsed_minutes=elapsed_min,
        sectors=tuple(sectors),
        tasks=tuple(descriptors),
        rejected_targets=tuple(rejected_targets),
        water_separated_front_count=water_separated_cnt,
        spotting_front_count=spotting_front_count,
        chokepoint_cells=tuple(sorted(chokepoint_set)),
        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


__all__ = [
    "OperationalTaskConfig",
    "build_operational_task_plan",
]

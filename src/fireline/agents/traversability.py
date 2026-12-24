"""Agent traversability policy decoupled from fire burnable_mask."""
from __future__ import annotations

import hashlib
import heapq
import math
import weakref
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy.ndimage import label as _ndimage_label

from fireline.agents.contracts import MovementConstraints, PlannedRoute
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.grid import GridSpec, is_diagonal_corner_clear
from fireline.contracts.layers import ESA_WORLDCOVER_2021_LABELS, WATER_LANDCOVER_CODE
from fireline.contracts.units import ResourceCategory
from fireline.data.terrain import derive_slope_and_aspect


class CornerCuttingRule(str, Enum):
    """Rule governing diagonal transitions past blocked orthogonal neighbours."""

    REQUIRE_BOTH_ORTHOGONAL_CLEAR = "require_both_orthogonal_clear"
    BLOCK_PINCHED_DIAGONAL_ONLY = "block_pinched_diagonal_only"


class MobilityMode(str, Enum):
    """Physical mobility regime separating foot crews from road-bound/off-road vehicles."""

    LEGACY = "LEGACY"
    FOOT = "FOOT"
    ROAD_ONLY_VEHICLE = "ROAD_ONLY_VEHICLE"
    LIGHT_4X4_VEHICLE = "LIGHT_4X4_VEHICLE"
    HEAVY_DOZER = "HEAVY_DOZER"


# Estimated software terrain-cost multipliers (higher = slower traversal).
# Built-up (50) is navigable at 1.0 even though burnable_mask == 0.
DEFAULT_LANDCOVER_COST_MULTIPLIERS: dict[int, float] = {
    10: 1.25,   # Tree cover
    20: 1.15,   # Shrubland
    30: 1.00,   # Grassland
    40: 1.00,   # Cropland
    50: 1.00,   # Built-up / urban roads (non-burnable yet traversable)
    60: 1.00,   # Bare / sparse vegetation
    90: 1.50,   # Herbaceous wetland
    100: 1.50,  # Moss and lichen
}

# Literature-grounded Phase 10 foot landcover impedance multipliers (UNCALIBRATED).
# Reflects Tobler (1993) off-path impedance (~1.5x-1.67x) & Campbell et al. (2017) roughness.
PHASE10_FOOT_LANDCOVER_MULTIPLIERS: dict[int, float] = {
    10: 1.50,   # Dense timber / tree cover
    20: 1.35,   # Shrubland / brush
    30: 1.05,   # Grassland
    40: 1.05,   # Cropland
    50: 1.00,   # Built-up / paved road / trail
    60: 1.05,   # Bare / sparse vegetation
    90: 2.00,   # Herbaceous wetland
    100: 1.75,  # Moss and lichen
}

# Off-road impedance for light 4x4 / dozer (heavy road-only vehicles require road access).
PHASE10_VEHICLE_OFFROAD_LANDCOVER_MULTIPLIERS: dict[int, float] = {
    10: 4.00,   # Dense timber (slow crawler/4x4)
    20: 3.00,   # Shrubland
    30: 2.25,   # Open grassland
    40: 2.25,   # Cropland
    50: 1.00,   # Built-up / road
    60: 2.00,   # Bare / sparse
    100: 3.50,  # Moss / lichen
}

PHASE10_DEFAULT_FOOT_MAX_SLOPE_DEG: float = 40.0
PHASE10_DEFAULT_ENGINE_MAX_SLOPE_DEG: float = 18.0
PHASE10_DEFAULT_LIGHT_4X4_MAX_SLOPE_DEG: float = 22.0
PHASE10_DEFAULT_TENDER_MAX_SLOPE_DEG: float = 14.0
PHASE10_DEFAULT_DOZER_MAX_SLOPE_DEG: float = 20.0

DEFAULT_BLOCKED_LANDCOVER_CODES: frozenset[int] = frozenset({70, WATER_LANDCOVER_CODE, 95})


def compute_tobler_campbell_foot_slope_multiplier(slope_deg: float) -> float:
    """Return >= 1.0 isotropic slope impedance from Tobler (1993) / Campbell et al. (2017).

    Evaluated as ``exp(3.5 * tan(theta))`` so flat terrain (0 deg) gives 1.0,
    10 deg gives ~1.853 (0.75 m/s vs 1.40 m/s), 20 deg gives ~3.575, and 30 deg
    gives ~7.545, matching published hiking/loaded firefighter slope attenuation.
    """
    deg = max(0.0, min(85.0, float(slope_deg)))
    if deg <= 0.0:
        return 1.0
    return float(math.exp(3.5 * math.tan(math.radians(deg))))


def compute_vehicle_slope_multiplier(
    slope_deg: float,
    *,
    grade_penalty_per_deg: float = 0.035,
) -> float:
    """Return >= 1.0 gentle road/grade speed attenuation for wheeled apparatus."""
    deg = max(0.0, float(slope_deg))
    return 1.0 + deg * float(grade_penalty_per_deg)


def resolve_mobility_mode(
    agent_category: ResourceCategory | str | None = None,
    *,
    require_road_access: bool = False,
    apparatus_type: str | None = None,
    phase10_terrain_physics: bool = False,
) -> MobilityMode:
    """Map resource category / apparatus type to a physical mobility regime."""
    if require_road_access:
        return MobilityMode.ROAD_ONLY_VEHICLE
    if not phase10_terrain_physics:
        return MobilityMode.LEGACY
    if agent_category is None:
        return MobilityMode.FOOT

    cat_val = (
        agent_category.value
        if isinstance(agent_category, ResourceCategory)
        else str(agent_category).strip().upper()
    )
    app_u = (apparatus_type or "").strip().upper()
    if cat_val == ResourceCategory.GROUND_CREW.value:
        return MobilityMode.FOOT
    if cat_val == ResourceCategory.WATER_TENDER.value:
        return MobilityMode.ROAD_ONLY_VEHICLE
    if cat_val == ResourceCategory.FIRE_ENGINE.value:
        if "TYPE_6" in app_u or "BRUSH" in app_u or "UTV" in app_u:
            return MobilityMode.LIGHT_4X4_VEHICLE
        return MobilityMode.ROAD_ONLY_VEHICLE
    if cat_val == ResourceCategory.SPECIALIST_SUPPRESSION_TEAM.value:
        if "DOZER" in app_u:
            return MobilityMode.HEAVY_DOZER
        return MobilityMode.FOOT
    return MobilityMode.FOOT


def resolve_road_access_mask(
    dataset: FirelineDataset,
    *,
    road_layer_name: str | None = None,
    allow_builtup_fallback: bool = True,
) -> np.ndarray:
    """Resolve boolean road/trail access mask without fabricating missing road layers."""
    shape = dataset.grid.shape
    if road_layer_name is not None:
        lyr = dataset.get_layer(road_layer_name)
        if lyr is None or lyr.shape != shape:
            raise ValueError(
                f"Configured road_layer_name={road_layer_name!r} is missing or mismatched "
                "from dataset layers (no silent road fabrication)."
            )
        mask = lyr.data != 0
        if lyr.valid_mask is not None:
            mask = mask & lyr.valid_mask
        return np.asarray(mask, dtype=bool)

    if allow_builtup_fallback and dataset.landcover_code is not None and dataset.landcover_code.shape == shape:
        lc = dataset.landcover_code.data
        mask = lc == 50
        if dataset.landcover_code.valid_mask is not None:
            mask = mask & dataset.landcover_code.valid_mask
        return np.asarray(mask, dtype=bool)

    return np.zeros(shape, dtype=bool)


@dataclass(frozen=True)
class TraversabilityPolicy:
    """Explicit movement-policy parameters independent of fire burnability."""

    blocked_landcover_codes: frozenset[int] = DEFAULT_BLOCKED_LANDCOVER_CODES
    block_unknown_landcover: bool = True
    enable_terrain_cost_multipliers: bool = False
    landcover_cost_multipliers: dict[int, float] = field(
        default_factory=lambda: dict(DEFAULT_LANDCOVER_COST_MULTIPLIERS)
    )
    slope_penalty_per_deg: float = 0.02
    corner_cutting_rule: CornerCuttingRule = CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR
    provenance_note: str = "ESTIMATED_SOFTWARE_TRAVERSABILITY_POLICY"
    # Phase 10 additive physics options (disabled by default to preserve Phases 1-9 exactness).
    phase10_terrain_physics: bool = False
    road_layer_name: str | None = None
    allow_builtup_as_road_fallback: bool = True
    vehicle_grade_penalty_per_deg: float = 0.035
    foot_landcover_multipliers: dict[int, float] = field(
        default_factory=lambda: dict(PHASE10_FOOT_LANDCOVER_MULTIPLIERS)
    )
    road_cost_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.slope_penalty_per_deg) or self.slope_penalty_per_deg < 0.0:
            raise ValueError(
                f"slope_penalty_per_deg must be finite and >= 0, got {self.slope_penalty_per_deg}"
            )
        if not math.isfinite(self.vehicle_grade_penalty_per_deg) or self.vehicle_grade_penalty_per_deg < 0.0:
            raise ValueError(
                "vehicle_grade_penalty_per_deg must be finite and >= 0, "
                f"got {self.vehicle_grade_penalty_per_deg}"
            )
        if not math.isfinite(self.road_cost_multiplier) or self.road_cost_multiplier < 1.0:
            raise ValueError(
                f"road_cost_multiplier must be finite and >= 1.0, got {self.road_cost_multiplier}"
            )
        clean_mult: dict[int, float] = {}
        for k, v in self.landcover_cost_multipliers.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 1.0:
                raise ValueError(
                    f"landcover_cost_multipliers[{k}] must be finite and >= 1.0, got {v}"
                )
            clean_mult[int(k)] = fv
        clean_foot_mult: dict[int, float] = {}
        for k, v in self.foot_landcover_multipliers.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 1.0:
                raise ValueError(
                    f"foot_landcover_multipliers[{k}] must be finite and >= 1.0, got {v}"
                )
            clean_foot_mult[int(k)] = fv
        object.__setattr__(self, "blocked_landcover_codes", frozenset(int(c) for c in self.blocked_landcover_codes))
        object.__setattr__(self, "landcover_cost_multipliers", clean_mult)
        object.__setattr__(self, "foot_landcover_multipliers", clean_foot_mult)
        if not isinstance(self.corner_cutting_rule, CornerCuttingRule):
            object.__setattr__(
                self, "corner_cutting_rule", CornerCuttingRule(self.corner_cutting_rule)
            )


@dataclass(frozen=True)
class TraversabilityGrid:
    """Immutable 2D agent traversability mask, cost multipliers, and block codes."""

    traversable_mask: np.ndarray
    cell_cost_multiplier: np.ndarray
    block_reason_code: np.ndarray
    corner_cutting_rule: CornerCuttingRule
    provenance_note: str

    def __post_init__(self) -> None:
        tm = np.array(self.traversable_mask, dtype=bool, copy=True)
        cm = np.array(self.cell_cost_multiplier, dtype=np.float64, copy=True)
        br = np.array(self.block_reason_code, dtype=np.uint8, copy=True)
        tm.setflags(write=False)
        cm.setflags(write=False)
        br.setflags(write=False)
        object.__setattr__(self, "traversable_mask", tm)
        object.__setattr__(self, "cell_cost_multiplier", cm)
        object.__setattr__(self, "block_reason_code", br)

    def is_traversable(self, row: int, col: int) -> bool:
        return bool(self.traversable_mask[row, col])

    def can_step_diagonal(self, r0: int, c0: int, r1: int, c1: int) -> bool:
        """Return True if diagonal step (r0,c0) -> (r1,c1) satisfies corner_cutting_rule."""
        return is_diagonal_corner_clear(
            self.traversable_mask,
            r0,
            c0,
            r1,
            c1,
            require_both_orthogonal=(
                self.corner_cutting_rule == CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR
            ),
        )

    @classmethod
    def _from_owned_arrays(
        cls,
        *,
        traversable_mask: np.ndarray,
        cell_cost_multiplier: np.ndarray,
        block_reason_code: np.ndarray,
        corner_cutting_rule: CornerCuttingRule,
        provenance_note: str,
    ) -> TraversabilityGrid:
        obj = object.__new__(cls)
        traversable_mask.setflags(write=False)
        cell_cost_multiplier.setflags(write=False)
        block_reason_code.setflags(write=False)
        object.__setattr__(obj, "traversable_mask", traversable_mask)
        object.__setattr__(obj, "cell_cost_multiplier", cell_cost_multiplier)
        object.__setattr__(obj, "block_reason_code", block_reason_code)
        object.__setattr__(obj, "corner_cutting_rule", corner_cutting_rule)
        object.__setattr__(obj, "provenance_note", provenance_note)
        return obj


_STATIC_TRAV_CACHE: dict[
    int,
    tuple[weakref.ref[FirelineDataset], dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
] = {}
_MOORE8_STRUCT = np.ones((3, 3), dtype=np.int32)

# Compact integer block reason codes stored in TraversabilityGrid.block_reason_code.
BLOCK_NONE = 0
BLOCK_EXPLICIT_MASK = 1
BLOCK_WATER = 2
BLOCK_LANDCOVER = 3
BLOCK_UNKNOWN_LANDCOVER = 4
BLOCK_SLOPE = 5
BLOCK_NODATA = 6
BLOCK_ACTIVE_FIRE = 7
BLOCK_OCCUPIED = 8
BLOCK_ROAD_REQUIRED = 9


def _effective_slope_limit_deg(
    cons: MovementConstraints,
    pol: TraversabilityPolicy,
    eff_mode: MobilityMode,
    agent_category: ResourceCategory | str | None,
    apparatus_type: str | None,
) -> float:
    base_limit = float(cons.max_traversable_slope_deg)
    if not pol.phase10_terrain_physics and eff_mode == MobilityMode.LEGACY:
        return base_limit
    if eff_mode == MobilityMode.FOOT:
        return min(base_limit, PHASE10_DEFAULT_FOOT_MAX_SLOPE_DEG)
    if eff_mode == MobilityMode.ROAD_ONLY_VEHICLE:
        cat_txt = f"{agent_category or ''} {apparatus_type or ''}".upper()
        if "TENDER" in cat_txt or "TYPE_1" in cat_txt:
            return min(base_limit, PHASE10_DEFAULT_TENDER_MAX_SLOPE_DEG)
        return min(base_limit, PHASE10_DEFAULT_ENGINE_MAX_SLOPE_DEG)
    if eff_mode == MobilityMode.LIGHT_4X4_VEHICLE:
        return min(base_limit, PHASE10_DEFAULT_LIGHT_4X4_MAX_SLOPE_DEG)
    if eff_mode == MobilityMode.HEAVY_DOZER:
        return min(base_limit, PHASE10_DEFAULT_DOZER_MAX_SLOPE_DEG)
    return base_limit


def _get_static_traversability_base(
    dataset: FirelineDataset,
    cons: MovementConstraints,
    pol: TraversabilityPolicy,
    *,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    road_layer_name: str | None = None,
    mobility_mode: MobilityMode | str | None = None,
    apparatus_type: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build or return cached static traversability arrays and 8-connected components."""
    eff_road_layer = road_layer_name if road_layer_name is not None else pol.road_layer_name
    if mobility_mode is not None:
        eff_mode = (
            mobility_mode
            if isinstance(mobility_mode, MobilityMode)
            else MobilityMode(str(mobility_mode))
        )
    elif pol.phase10_terrain_physics or require_road_access or agent_category is not None:
        eff_mode = resolve_mobility_mode(
            agent_category,
            require_road_access=require_road_access,
            apparatus_type=apparatus_type,
            phase10_terrain_physics=pol.phase10_terrain_physics,
        )
    else:
        eff_mode = MobilityMode.LEGACY

    eff_slope_limit = _effective_slope_limit_deg(
        cons, pol, eff_mode, agent_category, apparatus_type
    )
    eff_require_road = bool(require_road_access or eff_mode == MobilityMode.ROAD_ONLY_VEHICLE)
    cat_key = (
        agent_category.value
        if isinstance(agent_category, ResourceCategory)
        else (str(agent_category) if agent_category is not None else "")
    )
    cache_key = (
        bool(cons.allow_water_traversal),
        eff_slope_limit,
        tuple(sorted(pol.blocked_landcover_codes)),
        bool(pol.block_unknown_landcover),
        bool(pol.enable_terrain_cost_multipliers),
        tuple(sorted((int(k), float(v)) for k, v in pol.landcover_cost_multipliers.items())),
        float(pol.slope_penalty_per_deg),
        bool(pol.phase10_terrain_physics),
        eff_mode.value,
        eff_require_road,
        eff_road_layer or "",
        bool(pol.allow_builtup_as_road_fallback),
        float(pol.vehicle_grade_penalty_per_deg),
        float(pol.road_cost_multiplier),
        tuple(sorted((int(k), float(v)) for k, v in pol.foot_landcover_multipliers.items())),
        cat_key,
    )
    ds_id = id(dataset)
    slot = _STATIC_TRAV_CACHE.get(ds_id)
    ds_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
    if slot is not None:
        ds_ref, existing_cache = slot
        if ds_ref() is dataset:
            ds_cache = existing_cache
            cached = ds_cache.get(cache_key)
            if cached is not None:
                return cached
        else:
            _STATIC_TRAV_CACHE.pop(ds_id, None)

    shape = dataset.grid.shape
    trav = np.ones(shape, dtype=bool)
    mult = np.ones(shape, dtype=np.float64)
    reason = np.full(shape, BLOCK_NONE, dtype=np.uint8)

    explicit_mask = dataset.get_layer("traversable_mask")
    if explicit_mask is not None and explicit_mask.shape == shape:
        exp_ok = explicit_mask.data != 0
        if explicit_mask.valid_mask is not None:
            exp_ok = exp_ok & explicit_mask.valid_mask
        blocked = ~exp_ok
        trav[blocked] = False
        reason[blocked & (reason == BLOCK_NONE)] = BLOCK_EXPLICIT_MASK

    road_mask: np.ndarray | None = None
    if eff_require_road or eff_road_layer is not None or (
        pol.phase10_terrain_physics and eff_mode != MobilityMode.LEGACY
    ):
        road_mask = resolve_road_access_mask(
            dataset,
            road_layer_name=eff_road_layer,
            allow_builtup_fallback=pol.allow_builtup_as_road_fallback,
        )

    lc_lyr = dataset.landcover_code
    lc_data: np.ndarray | None = None
    if lc_lyr is not None and lc_lyr.shape == shape:
        lc_data = lc_lyr.data.astype(np.int64, copy=False)
        if lc_lyr.valid_mask is not None:
            nodata = ~lc_lyr.valid_mask
            trav[nodata] = False
            reason[nodata & (reason == BLOCK_NONE)] = BLOCK_NODATA

        if not cons.allow_water_traversal and WATER_LANDCOVER_CODE in pol.blocked_landcover_codes:
            water = lc_data == WATER_LANDCOVER_CODE
            trav[water] = False
            reason[water & (reason == BLOCK_NONE)] = BLOCK_WATER

        for code in sorted(pol.blocked_landcover_codes):
            if code == WATER_LANDCOVER_CODE:
                continue
            bad = lc_data == int(code)
            trav[bad] = False
            reason[bad & (reason == BLOCK_NONE)] = BLOCK_LANDCOVER

        if pol.block_unknown_landcover:
            known_mask = np.isin(lc_data, list(ESA_WORLDCOVER_2021_LABELS.keys()))
            unk = ~known_mask
            if lc_lyr.valid_mask is not None:
                unk = unk & lc_lyr.valid_mask
            trav[unk] = False
            reason[unk & (reason == BLOCK_NONE)] = BLOCK_UNKNOWN_LANDCOVER

        if pol.phase10_terrain_physics and eff_mode in (
            MobilityMode.LIGHT_4X4_VEHICLE,
            MobilityMode.HEAVY_DOZER,
        ):
            wetland = lc_data == 90
            if road_mask is not None:
                wetland = wetland & (~road_mask)
            trav[wetland] = False
            reason[wetland & (reason == BLOCK_NONE)] = BLOCK_LANDCOVER

        if pol.enable_terrain_cost_multipliers:
            if pol.phase10_terrain_physics and eff_mode == MobilityMode.FOOT:
                for code, mval in pol.foot_landcover_multipliers.items():
                    match = lc_data == int(code)
                    mult[match] = np.maximum(mult[match], float(mval))
                if road_mask is not None:
                    mult = np.where(road_mask, float(pol.road_cost_multiplier), mult)
            elif pol.phase10_terrain_physics and eff_mode == MobilityMode.ROAD_ONLY_VEHICLE:
                mult.fill(float(pol.road_cost_multiplier))
            elif pol.phase10_terrain_physics and eff_mode in (
                MobilityMode.LIGHT_4X4_VEHICLE,
                MobilityMode.HEAVY_DOZER,
            ):
                for code, mval in PHASE10_VEHICLE_OFFROAD_LANDCOVER_MULTIPLIERS.items():
                    match = lc_data == int(code)
                    mult[match] = np.maximum(mult[match], float(mval))
                if road_mask is not None:
                    mult = np.where(road_mask, float(pol.road_cost_multiplier), mult)
            else:
                for code, mval in pol.landcover_cost_multipliers.items():
                    match = lc_data == int(code)
                    mult[match] = np.maximum(mult[match], float(mval))

    if eff_require_road:
        assert road_mask is not None
        off_road = ~road_mask
        trav[off_road] = False
        reason[off_road & (reason == BLOCK_NONE)] = BLOCK_ROAD_REQUIRED

    slope_arr: np.ndarray | None = None
    slope_valid: np.ndarray | None = None
    if dataset.slope_deg is not None and dataset.slope_deg.shape == shape:
        slope_arr = dataset.slope_deg.data.astype(np.float64, copy=False)
        slope_valid = (
            dataset.slope_deg.valid_mask
            if dataset.slope_deg.valid_mask is not None
            else np.isfinite(slope_arr)
        )
    elif dataset.elevation_m is not None and dataset.elevation_m.shape == shape:
        derived_slope, _, _ = derive_slope_and_aspect(dataset.elevation_m, dataset.grid)
        slope_arr = derived_slope.data.astype(np.float64, copy=False)
        slope_valid = (
            derived_slope.valid_mask
            if derived_slope.valid_mask is not None
            else np.isfinite(slope_arr)
        )

    if slope_arr is not None and slope_valid is not None:
        bad_nodata = ~slope_valid
        if dataset.slope_deg is not None:
            trav[bad_nodata] = False
            reason[bad_nodata & (reason == BLOCK_NONE)] = BLOCK_NODATA
        steep = slope_valid & (slope_arr > eff_slope_limit)
        trav[steep] = False
        reason[steep & (reason == BLOCK_NONE)] = BLOCK_SLOPE
        if pol.enable_terrain_cost_multipliers:
            if pol.phase10_terrain_physics and eff_mode == MobilityMode.FOOT:
                clipped_deg = np.clip(slope_arr, 0.0, 85.0)
                slope_mult = np.exp(3.5 * np.tan(np.radians(clipped_deg)))
                mult = np.where(slope_valid, mult * slope_mult, mult)
            elif pol.phase10_terrain_physics and eff_mode in (
                MobilityMode.ROAD_ONLY_VEHICLE,
                MobilityMode.LIGHT_4X4_VEHICLE,
                MobilityMode.HEAVY_DOZER,
            ):
                if pol.vehicle_grade_penalty_per_deg > 0.0:
                    grade_mult = 1.0 + np.maximum(0.0, slope_arr) * float(pol.vehicle_grade_penalty_per_deg)
                    mult = np.where(slope_valid, mult * grade_mult, mult)
            elif pol.slope_penalty_per_deg > 0.0:
                mult = np.where(
                    slope_valid,
                    mult + np.maximum(0.0, slope_arr) * float(pol.slope_penalty_per_deg),
                    mult,
                )

    comp_labels, _ = _ndimage_label(trav, structure=_MOORE8_STRUCT)
    trav.setflags(write=False)
    mult.setflags(write=False)
    reason.setflags(write=False)
    comp_labels.setflags(write=False)
    entry = (trav, mult, reason, comp_labels)
    if ds_cache is None:
        ds_cache = {}
        # Prune dead weakrefs and keep cache bounded.
        for k_old in list(_STATIC_TRAV_CACHE):
            if _STATIC_TRAV_CACHE[k_old][0]() is None:
                _STATIC_TRAV_CACHE.pop(k_old, None)
        if len(_STATIC_TRAV_CACHE) >= 16:
            _STATIC_TRAV_CACHE.pop(next(iter(_STATIC_TRAV_CACHE)), None)
        _STATIC_TRAV_CACHE[ds_id] = (weakref.ref(dataset), ds_cache)
    if len(ds_cache) < 32:
        ds_cache[cache_key] = entry
    return entry


def get_static_traversability_components(
    dataset: FirelineDataset,
    *,
    unit_constraints: MovementConstraints | None = None,
    policy: TraversabilityPolicy | None = None,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    road_layer_name: str | None = None,
    mobility_mode: MobilityMode | str | None = None,
    apparatus_type: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only (static_traversable_mask, 8_connected_component_labels)."""
    cons = unit_constraints or MovementConstraints()
    pol = policy or TraversabilityPolicy()
    base_trav, _, _, comp_labels = _get_static_traversability_base(
        dataset,
        cons,
        pol,
        agent_category=agent_category,
        require_road_access=require_road_access,
        road_layer_name=road_layer_name,
        mobility_mode=mobility_mode,
        apparatus_type=apparatus_type,
    )
    return base_trav, comp_labels


def build_traversability_grid(
    dataset: FirelineDataset,
    *,
    unit_constraints: MovementConstraints | None = None,
    policy: TraversabilityPolicy | None = None,
    active_fire_mask: np.ndarray | None = None,
    occupied_cells: Iterable[tuple[int, int]] = (),
    allowed_goal_cells: Iterable[tuple[int, int]] = (),
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    road_layer_name: str | None = None,
    mobility_mode: MobilityMode | str | None = None,
    apparatus_type: str | None = None,
) -> TraversabilityGrid:
    """Build an explicit agent traversability grid strictly decoupled from burnable_mask."""
    pol = policy or TraversabilityPolicy()
    cons = unit_constraints or MovementConstraints()
    shape = dataset.grid.shape

    base_trav, base_mult, base_reason, _ = _get_static_traversability_base(
        dataset,
        cons,
        pol,
        agent_category=agent_category,
        require_road_access=require_road_access,
        road_layer_name=road_layer_name,
        mobility_mode=mobility_mode,
        apparatus_type=apparatus_type,
    )
    trav = base_trav.copy()
    mult = base_mult.copy()
    reason = base_reason.copy()

    # 4. Active fire avoidance (unless unit explicitly allows active-fire traversal).
    if active_fire_mask is not None and not cons.allow_active_fire_traversal:
        if active_fire_mask.shape != shape:
            raise ValueError(
                f"active_fire_mask shape {active_fire_mask.shape} != grid {shape}"
            )
        fire_b = np.asarray(active_fire_mask, dtype=bool)
        if allowed_goal_cells:
            fire_b = fire_b.copy()
            for gr, gc in allowed_goal_cells:
                if dataset.grid.in_bounds(gr, gc):
                    fire_b[gr, gc] = False
        trav[fire_b] = False
        reason[fire_b & (reason == BLOCK_NONE)] = BLOCK_ACTIVE_FIRE

    # 5. Dynamic unit occupancy blocking.
    for orow, ocol in occupied_cells:
        if dataset.grid.in_bounds(orow, ocol):
            trav[orow, ocol] = False
            reason[orow, ocol] = BLOCK_OCCUPIED

    np.maximum(1.0, mult, out=mult)
    mult[~trav] = np.inf
    return TraversabilityGrid._from_owned_arrays(
        traversable_mask=trav,
        cell_cost_multiplier=mult,
        block_reason_code=reason,
        corner_cutting_rule=pol.corner_cutting_rule,
        provenance_note=pol.provenance_note,
    )


# ---------------------------------------------------------------------------
# Deterministic Static Single-Source Dijkstra Cache & Dismount Handoff
# ---------------------------------------------------------------------------

_DIRECTIONS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def compute_traversability_digest(
    traversability: TraversabilityGrid,
    *,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
) -> str:
    """Return a deterministic content digest of traversability mask, costs & category constraints."""
    h = hashlib.blake2b(digest_size=16)
    mask_bytes = np.ascontiguousarray(traversability.traversable_mask, dtype=np.uint8).tobytes()
    mult_bytes = np.ascontiguousarray(traversability.cell_cost_multiplier, dtype=np.float64).tobytes()
    cat_str = (
        agent_category.value
        if isinstance(agent_category, ResourceCategory)
        else (str(agent_category) if agent_category is not None else "NONE")
    )
    meta = f"{traversability.corner_cutting_rule.value}|{cat_str}|{int(bool(require_road_access))}"
    h.update(meta.encode("utf-8"))
    h.update(mask_bytes)
    h.update(mult_bytes)
    return h.hexdigest()


@dataclass(frozen=True)
class StaticDijkstraDistanceMap:
    """Immutable single-source shortest-path map keyed by traversability digest."""

    source: tuple[int, int]
    grid_shape: tuple[int, int]
    cell_steps: tuple[float, float, float]
    traversability_digest: str
    agent_category: str
    require_road_access: bool
    distance_m: np.ndarray
    weighted_cost_m: np.ndarray
    parent_row: np.ndarray
    parent_col: np.ndarray
    path_len: np.ndarray

    def __post_init__(self) -> None:
        for arr in (
            self.distance_m,
            self.weighted_cost_m,
            self.parent_row,
            self.parent_col,
            self.path_len,
        ):
            arr.setflags(write=False)

    def is_reachable(self, goal: tuple[int, int]) -> bool:
        gr, gc = int(goal[0]), int(goal[1])
        rows, cols = self.grid_shape
        if not (0 <= gr < rows and 0 <= gc < cols):
            return False
        return bool(math.isfinite(float(self.weighted_cost_m[gr, gc])))

    def get_weighted_cost_m(self, goal: tuple[int, int]) -> float:
        gr, gc = int(goal[0]), int(goal[1])
        rows, cols = self.grid_shape
        if not (0 <= gr < rows and 0 <= gc < cols):
            return math.inf
        return float(self.weighted_cost_m[gr, gc])

    def get_distance_m(self, goal: tuple[int, int]) -> float:
        gr, gc = int(goal[0]), int(goal[1])
        rows, cols = self.grid_shape
        if not (0 <= gr < rows and 0 <= gc < cols):
            return math.inf
        return float(self.distance_m[gr, gc])

    def get_eta_minutes(self, goal: tuple[int, int], travel_speed_m_s: float) -> float:
        if not math.isfinite(travel_speed_m_s) or travel_speed_m_s <= 0.0:
            raise ValueError(f"travel_speed_m_s must be > 0, got {travel_speed_m_s}")
        w = self.get_weighted_cost_m(goal)
        if not math.isfinite(w):
            return math.inf
        return w / (float(travel_speed_m_s) * 60.0)

    def reconstruct_route(
        self,
        goal: tuple[int, int],
        traversability: TraversabilityGrid,
        grid: GridSpec,
        travel_speed_m_s: float,
    ) -> PlannedRoute | None:
        if not math.isfinite(travel_speed_m_s) or travel_speed_m_s <= 0.0:
            raise ValueError(f"travel_speed_m_s must be > 0, got {travel_speed_m_s}")
        gr, gc = int(goal[0]), int(goal[1])
        rows, cols = self.grid_shape
        if not (0 <= gr < rows and 0 <= gc < cols):
            return None
        if not math.isfinite(float(self.weighted_cost_m[gr, gc])):
            return None

        pts: list[tuple[int, int]] = []
        cr, cc = gr, gc
        pr_arr = self.parent_row
        pc_arr = self.parent_col
        while cr >= 0 and cc >= 0:
            pts.append((cr, cc))
            if (cr, cc) == self.source:
                break
            nr = int(pr_arr[cr, cc])
            nc = int(pc_arr[cr, cc])
            cr, cc = nr, nc
        pts.reverse()
        if not pts or pts[0] != self.source:
            return None

        dx, dy, diag = self.cell_steps
        speed_m_per_min = float(travel_speed_m_s) * 60.0
        mult_grid = traversability.cell_cost_multiplier
        leg_dists: list[float] = []
        leg_mults: list[float] = []
        leg_weighted: list[float] = []
        leg_times: list[float] = []

        for i in range(len(pts) - 1):
            r0, c0 = pts[i]
            r1, c1 = pts[i + 1]
            dr = abs(r1 - r0)
            dc = abs(c1 - c0)
            d_m = diag if (dr == 1 and dc == 1) else (dy if dr == 1 else dx)
            m_leg = 0.5 * (float(mult_grid[r0, c0]) + float(mult_grid[r1, c1]))
            if not math.isfinite(m_leg) or m_leg < 1.0:
                m_leg = 1.0
            w_m = d_m * m_leg
            leg_dists.append(d_m)
            leg_mults.append(m_leg)
            leg_weighted.append(w_m)
            leg_times.append(w_m / speed_m_per_min)

        return PlannedRoute(
            waypoints=tuple(pts),
            leg_distances_m=tuple(leg_dists),
            leg_cost_multipliers=tuple(leg_mults),
            leg_travel_times_min=tuple(leg_times),
            total_distance_m=math.fsum(sorted(leg_dists)) if leg_dists else 0.0,
            total_weighted_cost_m=math.fsum(sorted(leg_weighted)) if leg_weighted else 0.0,
            estimated_travel_minutes=math.fsum(sorted(leg_times)) if leg_times else 0.0,
        )


def _is_sid_path_better(
    parent_sid: int,
    new_len: int,
    nr: int,
    nc: int,
    prev_sid: int,
    prev_len: int,
    node_r: list[int],
    node_c: list[int],
    node_parent: list[int],
) -> bool:
    if new_len != prev_len:
        return new_len < prev_len
    diff_a = (nr, nc)
    diff_b = (node_r[prev_sid], node_c[prev_sid])
    sa = parent_sid
    sb = node_parent[prev_sid]
    while sa != sb:
        diff_a = (node_r[sa], node_c[sa])
        diff_b = (node_r[sb], node_c[sb])
        sa = node_parent[sa]
        sb = node_parent[sb]
    return diff_a < diff_b


def _compute_static_dijkstra_map(
    start: tuple[int, int],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    traversability_digest: str,
    agent_category: str,
    require_road_access: bool,
    allow_start_blocked: bool = True,
) -> StaticDijkstraDistanceMap:
    rows, cols = grid.rows, grid.cols
    dx = abs(float(grid.transform[0]))
    dy = abs(float(grid.transform[4]))
    diag = math.hypot(dx, dy)
    sr, sc = int(start[0]), int(start[1])

    dist_arr = np.full((rows, cols), math.inf, dtype=np.float64)
    wcost_arr = np.full((rows, cols), math.inf, dtype=np.float64)
    prow_arr = np.full((rows, cols), -1, dtype=np.int32)
    pcol_arr = np.full((rows, cols), -1, dtype=np.int32)
    plen_arr = np.zeros((rows, cols), dtype=np.int32)

    trav_mask = traversability.traversable_mask
    if not (0 <= sr < rows and 0 <= sc < cols):
        return StaticDijkstraDistanceMap(
            source=(sr, sc),
            grid_shape=(rows, cols),
            cell_steps=(dx, dy, diag),
            traversability_digest=traversability_digest,
            agent_category=agent_category,
            require_road_access=require_road_access,
            distance_m=dist_arr,
            weighted_cost_m=wcost_arr,
            parent_row=prow_arr,
            parent_col=pcol_arr,
            path_len=plen_arr,
        )
    if not allow_start_blocked and not bool(trav_mask[sr, sc]):
        return StaticDijkstraDistanceMap(
            source=(sr, sc),
            grid_shape=(rows, cols),
            cell_steps=(dx, dy, diag),
            traversability_digest=traversability_digest,
            agent_category=agent_category,
            require_road_access=require_road_access,
            distance_m=dist_arr,
            weighted_cost_m=wcost_arr,
            parent_row=prow_arr,
            parent_col=pcol_arr,
            path_len=plen_arr,
        )

    mult_grid = traversability.cell_cost_multiplier
    trav_rows = trav_mask.tolist()
    mult_rows = mult_grid.tolist()
    require_both = traversability.corner_cutting_rule == CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR
    start_mult = mult_rows[sr][sc]
    is_uniform = (
        not bool((trav_mask & (mult_grid != 1.0)).any())
        and (start_mult == 1.0 or not math.isfinite(start_mult))
    )

    step_specs: list[tuple[int, int, bool, float, int, int, int]] = []
    for dr, dc in _DIRECTIONS_8:
        is_diag = dr != 0 and dc != 0
        if is_diag:
            step_specs.append((dr, dc, True, diag, 0, 0, 1))
        elif dr != 0:
            step_specs.append((dr, dc, False, dy, 0, 1, 0))
        else:
            step_specs.append((dr, dc, False, dx, 1, 0, 0))

    n_cells = rows * cols
    best_g = [math.inf] * n_cells
    best_d = [math.inf] * n_cells
    best_len = [0] * n_cells
    best_sid = [-1] * n_cells
    node_r: list[int] = [sr]
    node_c: list[int] = [sc]
    node_parent: list[int] = [-1]

    s_idx = sr * cols + sc
    best_g[s_idx] = 0.0
    best_d[s_idx] = 0.0
    best_len[s_idx] = 1
    best_sid[s_idx] = 0
    dist_arr[sr, sc] = 0.0
    wcost_arr[sr, sc] = 0.0
    plen_arr[sr, sc] = 1

    heappush = heapq.heappush
    heappop = heapq.heappop
    fsum = math.fsum

    if is_uniform:
        cost_cache: dict[tuple[int, int, int], float] = {(0, 0, 0): 0.0}
        heap_u: list[tuple[float, int, int, int, int, int, int, int]] = [
            (0.0, 1, 0, sr, sc, 0, 0, 0)
        ]
        while heap_u:
            g_exact, path_len, sid, r, c, nx, ny, nd = heappop(heap_u)
            c_idx = r * cols + c
            if best_sid[c_idx] != sid:
                continue
            n_len = path_len + 1
            for dr, dc, is_diag, _step_d, ix, iy, idg in step_specs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                    continue
                if is_diag:
                    if require_both:
                        if not (trav_rows[nr][c] and trav_rows[r][nc]):
                            continue
                    elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                        continue
                nnx, nny, nnd = nx + ix, ny + iy, nd + idg
                ckey = (nnx, nny, nnd)
                g_new = cost_cache.get(ckey)
                if g_new is None:
                    legs_u: list[float] = []
                    if nnx:
                        legs_u.extend((dx,) * nnx)
                    if nny:
                        legs_u.extend((dy,) * nny)
                    if nnd:
                        legs_u.extend((diag,) * nnd)
                    legs_u.sort()
                    g_new = fsum(legs_u)
                    cost_cache[ckey] = g_new
                n_idx = nr * cols + nc
                prev_g = best_g[n_idx]
                if g_new > prev_g:
                    continue
                if g_new == prev_g and not _is_sid_path_better(
                    sid, n_len, nr, nc, best_sid[n_idx], best_len[n_idx], node_r, node_c, node_parent
                ):
                    continue
                new_sid = len(node_r)
                node_r.append(nr)
                node_c.append(nc)
                node_parent.append(sid)
                best_g[n_idx] = g_new
                best_d[n_idx] = g_new
                best_len[n_idx] = n_len
                best_sid[n_idx] = new_sid
                dist_arr[nr, nc] = g_new
                wcost_arr[nr, nc] = g_new
                prow_arr[nr, nc] = r
                pcol_arr[nr, nc] = c
                plen_arr[nr, nc] = n_len
                heappush(heap_u, (g_new, n_len, new_sid, nr, nc, nnx, nny, nnd))
    else:
        heap_g: list[tuple[float, int, int, int, int, tuple[float, ...], float]] = [
            (0.0, 1, 0, sr, sc, (), 0.0)
        ]
        while heap_g:
            g_exact, path_len, sid, r, c, legs, raw_d = heappop(heap_g)
            c_idx = r * cols + c
            if best_sid[c_idx] != sid:
                continue
            m_raw = mult_rows[r][c]
            m_cur = m_raw if math.isfinite(m_raw) else 1.0
            n_len = path_len + 1
            for dr, dc, is_diag, step_d, _ix, _iy, _idg in step_specs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not trav_rows[nr][nc]:
                    continue
                if is_diag:
                    if require_both:
                        if not (trav_rows[nr][c] and trav_rows[r][nc]):
                            continue
                    elif not (trav_rows[nr][c] or trav_rows[r][nc]):
                        continue
                leg_cost = step_d * (0.5 * (m_cur + mult_rows[nr][nc]))
                n_legs = legs + (leg_cost,)
                g_new = fsum(sorted(n_legs))
                d_new = raw_d + step_d
                n_idx = nr * cols + nc
                prev_g = best_g[n_idx]
                if g_new > prev_g:
                    continue
                if g_new == prev_g and not _is_sid_path_better(
                    sid, n_len, nr, nc, best_sid[n_idx], best_len[n_idx], node_r, node_c, node_parent
                ):
                    continue
                new_sid = len(node_r)
                node_r.append(nr)
                node_c.append(nc)
                node_parent.append(sid)
                best_g[n_idx] = g_new
                best_d[n_idx] = d_new
                best_len[n_idx] = n_len
                best_sid[n_idx] = new_sid
                dist_arr[nr, nc] = d_new
                wcost_arr[nr, nc] = g_new
                prow_arr[nr, nc] = r
                pcol_arr[nr, nc] = c
                plen_arr[nr, nc] = n_len
                heappush(heap_g, (g_new, n_len, new_sid, nr, nc, n_legs, d_new))

    return StaticDijkstraDistanceMap(
        source=(sr, sc),
        grid_shape=(rows, cols),
        cell_steps=(dx, dy, diag),
        traversability_digest=traversability_digest,
        agent_category=agent_category,
        require_road_access=require_road_access,
        distance_m=dist_arr,
        weighted_cost_m=wcost_arr,
        parent_row=prow_arr,
        parent_col=pcol_arr,
        path_len=plen_arr,
    )


class StaticDijkstraCache:
    """Bounded deterministic LRU cache for static single-source Dijkstra distance maps."""

    def __init__(self, *, max_entries: int = 256) -> None:
        self.max_entries = max(16, int(max_entries))
        self._cache: OrderedDict[tuple[Any, ...], StaticDijkstraDistanceMap] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    def get_or_compute(
        self,
        start: tuple[int, int],
        traversability: TraversabilityGrid,
        grid: GridSpec,
        *,
        agent_category: ResourceCategory | str | None = None,
        require_road_access: bool = False,
        allow_start_blocked: bool = True,
    ) -> StaticDijkstraDistanceMap:
        cat_str = (
            agent_category.value
            if isinstance(agent_category, ResourceCategory)
            else (str(agent_category) if agent_category is not None else "NONE")
        )
        digest = compute_traversability_digest(
            traversability,
            agent_category=cat_str,
            require_road_access=require_road_access,
        )
        dx = abs(float(grid.transform[0]))
        dy = abs(float(grid.transform[4]))
        diag = math.hypot(dx, dy)
        key = (
            digest,
            cat_str,
            bool(require_road_access),
            grid.shape,
            (dx, dy, diag),
            (int(start[0]), int(start[1])),
            bool(allow_start_blocked),
        )
        hit = self._cache.get(key)
        if hit is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return hit

        self.misses += 1
        dmap = _compute_static_dijkstra_map(
            start,
            traversability,
            grid,
            traversability_digest=digest,
            agent_category=cat_str,
            require_road_access=bool(require_road_access),
            allow_start_blocked=allow_start_blocked,
        )
        self._cache[key] = dmap
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
            self.evictions += 1
        return dmap

    def query_routes(
        self,
        start: tuple[int, int],
        goals: Iterable[tuple[int, int]],
        traversability: TraversabilityGrid,
        grid: GridSpec,
        *,
        travel_speed_m_s: float,
        agent_category: ResourceCategory | str | None = None,
        require_road_access: bool = False,
        allow_start_blocked: bool = True,
    ) -> dict[tuple[int, int], PlannedRoute]:
        dmap = self.get_or_compute(
            start,
            traversability,
            grid,
            agent_category=agent_category,
            require_road_access=require_road_access,
            allow_start_blocked=allow_start_blocked,
        )
        routes: dict[tuple[int, int], PlannedRoute] = {}
        trav_mask = traversability.traversable_mask
        rows, cols = grid.rows, grid.cols
        unique_goals = sorted(
            {
                (int(r), int(c))
                for r, c in goals
                if 0 <= int(r) < rows and 0 <= int(c) < cols and bool(trav_mask[int(r), int(c)])
            }
        )
        for goal in unique_goals:
            rt = dmap.reconstruct_route(goal, traversability, grid, travel_speed_m_s)
            if rt is not None:
                routes[goal] = rt
        return routes

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "entries": len(self._cache),
            "max_entries": self.max_entries,
        }


_DEFAULT_STATIC_DIJKSTRA_CACHE = StaticDijkstraCache(max_entries=256)


def get_cached_static_dijkstra_map(
    start: tuple[int, int],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    allow_start_blocked: bool = True,
    cache: StaticDijkstraCache | None = None,
) -> StaticDijkstraDistanceMap:
    """Return cached deterministic single-source Dijkstra distance map."""
    target_cache = cache if cache is not None else _DEFAULT_STATIC_DIJKSTRA_CACHE
    return target_cache.get_or_compute(
        start,
        traversability,
        grid,
        agent_category=agent_category,
        require_road_access=require_road_access,
        allow_start_blocked=allow_start_blocked,
    )


def query_cached_static_routes(
    start: tuple[int, int],
    goals: Iterable[tuple[int, int]],
    traversability: TraversabilityGrid,
    grid: GridSpec,
    *,
    travel_speed_m_s: float,
    agent_category: ResourceCategory | str | None = None,
    require_road_access: bool = False,
    allow_start_blocked: bool = True,
    cache: StaticDijkstraCache | None = None,
) -> dict[tuple[int, int], PlannedRoute]:
    """Resolve multiple target routes from one static Dijkstra distance map cache entry."""
    target_cache = cache if cache is not None else _DEFAULT_STATIC_DIJKSTRA_CACHE
    return target_cache.query_routes(
        start,
        goals,
        traversability,
        grid,
        travel_speed_m_s=travel_speed_m_s,
        agent_category=agent_category,
        require_road_access=require_road_access,
        allow_start_blocked=allow_start_blocked,
    )


def get_static_dijkstra_cache_stats(cache: StaticDijkstraCache | None = None) -> dict[str, int]:
    target_cache = cache if cache is not None else _DEFAULT_STATIC_DIJKSTRA_CACHE
    return target_cache.stats()


def clear_static_dijkstra_cache(cache: StaticDijkstraCache | None = None) -> None:
    target_cache = cache if cache is not None else _DEFAULT_STATIC_DIJKSTRA_CACHE
    target_cache.clear()


@dataclass(frozen=True)
class DismountHandoffPlan:
    """Optimal vehicle-to-foot / hose-lay dismount boundary plan for road-bound units."""

    dismount_cell: tuple[int, int]
    vehicle_route: PlannedRoute
    foot_route: PlannedRoute
    vehicle_time_min: float
    dismount_overhead_min: float
    foot_time_min: float
    total_time_min: float
    chebyshev_distance_cells: int
    within_hose_lay_range: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dismount_cell": list(self.dismount_cell),
            "vehicle_distance_m": round(self.vehicle_route.total_distance_m, 2),
            "foot_distance_m": round(self.foot_route.total_distance_m, 2),
            "vehicle_time_min": round(self.vehicle_time_min, 3),
            "dismount_overhead_min": round(self.dismount_overhead_min, 3),
            "foot_time_min": round(self.foot_time_min, 3),
            "total_time_min": round(self.total_time_min, 3),
            "chebyshev_distance_cells": self.chebyshev_distance_cells,
            "within_hose_lay_range": self.within_hose_lay_range,
        }


def plan_vehicle_dismount_handoff(
    start: tuple[int, int],
    goal: tuple[int, int],
    dataset: FirelineDataset,
    *,
    vehicle_speed_m_s: float,
    foot_speed_m_s: float = 1.20,
    vehicle_constraints: MovementConstraints | None = None,
    foot_constraints: MovementConstraints | None = None,
    policy: TraversabilityPolicy | None = None,
    road_layer_name: str | None = None,
    active_fire_mask: np.ndarray | None = None,
    dismount_overhead_min: float = 2.0,
    max_hose_range_cells: int | None = None,
    cache: StaticDijkstraCache | None = None,
) -> DismountHandoffPlan | None:
    """Plan road-bound vehicle transit + dismount-to-foot (or hose-lay) boundary to off-road goal."""
    if not math.isfinite(vehicle_speed_m_s) or vehicle_speed_m_s <= 0.0:
        raise ValueError(f"vehicle_speed_m_s must be > 0, got {vehicle_speed_m_s}")
    if not math.isfinite(foot_speed_m_s) or foot_speed_m_s <= 0.0:
        raise ValueError(f"foot_speed_m_s must be > 0, got {foot_speed_m_s}")
    if not math.isfinite(dismount_overhead_min) or dismount_overhead_min < 0.0:
        raise ValueError(f"dismount_overhead_min must be >= 0, got {dismount_overhead_min}")

    base_pol = policy or TraversabilityPolicy(
        enable_terrain_cost_multipliers=True,
        phase10_terrain_physics=True,
    )
    veh_cons = vehicle_constraints or MovementConstraints(max_traversable_slope_deg=18.0)
    ft_cons = foot_constraints or MovementConstraints(max_traversable_slope_deg=40.0)

    veh_trav = build_traversability_grid(
        dataset,
        unit_constraints=veh_cons,
        policy=base_pol,
        active_fire_mask=active_fire_mask,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
        road_layer_name=road_layer_name,
        mobility_mode=MobilityMode.ROAD_ONLY_VEHICLE,
    )
    foot_trav = build_traversability_grid(
        dataset,
        unit_constraints=ft_cons,
        policy=base_pol,
        active_fire_mask=active_fire_mask,
        allowed_goal_cells=(goal,),
        agent_category=ResourceCategory.GROUND_CREW,
        require_road_access=False,
        road_layer_name=road_layer_name,
        mobility_mode=MobilityMode.FOOT,
    )

    veh_map = get_cached_static_dijkstra_map(
        start,
        veh_trav,
        dataset.grid,
        agent_category=ResourceCategory.FIRE_ENGINE,
        require_road_access=True,
        cache=cache,
    )
    # Edge costs are symmetric, so Dijkstra from goal on foot_trav yields optimal foot leg to goal.
    foot_map = get_cached_static_dijkstra_map(
        goal,
        foot_trav,
        dataset.grid,
        agent_category=ResourceCategory.GROUND_CREW,
        require_road_access=False,
        cache=cache,
    )

    veh_mask = np.isfinite(veh_map.weighted_cost_m) & np.isfinite(foot_map.weighted_cost_m)
    cand_rows, cand_cols = np.nonzero(veh_mask)
    if cand_rows.size == 0:
        return None

    best_key: tuple[float, float, int, int] | None = None
    best_cell: tuple[int, int] | None = None
    best_v_min = 0.0
    best_f_min = 0.0
    best_overhead = 0.0

    for idx in range(cand_rows.size):
        r = int(cand_rows[idx])
        c = int(cand_cols[idx])
        v_min = veh_map.get_eta_minutes((r, c), vehicle_speed_m_s)
        f_min = foot_map.get_eta_minutes((r, c), foot_speed_m_s)
        cheb = max(abs(r - int(goal[0])), abs(c - int(goal[1])))
        if max_hose_range_cells is not None and cheb > int(max_hose_range_cells):
            continue
        overhead = 0.0 if (r, c) == goal else float(dismount_overhead_min)
        tot_min = v_min + overhead + f_min
        cand_key = (tot_min, v_min, r, c)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_cell = (r, c)
            best_v_min = v_min
            best_f_min = f_min
            best_overhead = overhead

    if best_cell is None:
        return None

    veh_route = veh_map.reconstruct_route(best_cell, veh_trav, dataset.grid, vehicle_speed_m_s)
    foot_rev = foot_map.reconstruct_route(best_cell, foot_trav, dataset.grid, foot_speed_m_s)
    if veh_route is None or foot_rev is None:
        return None

    # Reverse foot_rev (goal -> dismount_cell) into dismount_cell -> goal preserving exact costs.
    rev_wps = tuple(reversed(foot_rev.waypoints))
    foot_route = PlannedRoute(
        waypoints=rev_wps,
        leg_distances_m=tuple(reversed(foot_rev.leg_distances_m)),
        leg_cost_multipliers=tuple(reversed(foot_rev.leg_cost_multipliers)),
        leg_travel_times_min=tuple(reversed(foot_rev.leg_travel_times_min)),
        total_distance_m=foot_rev.total_distance_m,
        total_weighted_cost_m=foot_rev.total_weighted_cost_m,
        estimated_travel_minutes=foot_rev.estimated_travel_minutes,
    )
    cheb_best = max(abs(best_cell[0] - int(goal[0])), abs(best_cell[1] - int(goal[1])))
    within_hose = (
        cheb_best <= int(max_hose_range_cells)
        if max_hose_range_cells is not None
        else cheb_best <= 2
    )
    return DismountHandoffPlan(
        dismount_cell=best_cell,
        vehicle_route=veh_route,
        foot_route=foot_route,
        vehicle_time_min=best_v_min,
        dismount_overhead_min=best_overhead,
        foot_time_min=best_f_min,
        total_time_min=best_v_min + best_overhead + best_f_min,
        chebyshev_distance_cells=cheb_best,
        within_hose_lay_range=within_hose,
    )

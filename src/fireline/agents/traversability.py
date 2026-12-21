"""Agent traversability policy decoupled from fire burnable_mask."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from fireline.agents.contracts import MovementConstraints
from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.layers import ESA_WORLDCOVER_2021_LABELS, WATER_LANDCOVER_CODE
from fireline.data.terrain import derive_slope_and_aspect


class CornerCuttingRule(str, Enum):
    """Rule governing diagonal transitions past blocked orthogonal neighbours."""

    REQUIRE_BOTH_ORTHOGONAL_CLEAR = "require_both_orthogonal_clear"
    BLOCK_PINCHED_DIAGONAL_ONLY = "block_pinched_diagonal_only"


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

DEFAULT_BLOCKED_LANDCOVER_CODES: frozenset[int] = frozenset({70, WATER_LANDCOVER_CODE, 95})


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

    def __post_init__(self) -> None:
        if not math.isfinite(self.slope_penalty_per_deg) or self.slope_penalty_per_deg < 0.0:
            raise ValueError(
                f"slope_penalty_per_deg must be finite and >= 0, got {self.slope_penalty_per_deg}"
            )
        clean_mult: dict[int, float] = {}
        for k, v in self.landcover_cost_multipliers.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 1.0:
                raise ValueError(
                    f"landcover_cost_multipliers[{k}] must be finite and >= 1.0, got {v}"
                )
            clean_mult[int(k)] = fv
        object.__setattr__(self, "blocked_landcover_codes", frozenset(int(c) for c in self.blocked_landcover_codes))
        object.__setattr__(self, "landcover_cost_multipliers", clean_mult)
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
        if abs(r1 - r0) != 1 or abs(c1 - c0) != 1:
            return True
        orth_a = bool(self.traversable_mask[r1, c0])
        orth_b = bool(self.traversable_mask[r0, c1])
        if self.corner_cutting_rule == CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR:
            return orth_a and orth_b
        return orth_a or orth_b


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


def build_traversability_grid(
    dataset: FirelineDataset,
    *,
    unit_constraints: MovementConstraints | None = None,
    policy: TraversabilityPolicy | None = None,
    active_fire_mask: np.ndarray | None = None,
    occupied_cells: Iterable[tuple[int, int]] = (),
    allowed_goal_cells: Iterable[tuple[int, int]] = (),
) -> TraversabilityGrid:
    """Build an explicit agent traversability grid strictly decoupled from burnable_mask."""
    pol = policy or TraversabilityPolicy()
    cons = unit_constraints or MovementConstraints()
    shape = dataset.grid.shape

    trav = np.ones(shape, dtype=bool)
    mult = np.ones(shape, dtype=np.float64)
    reason = np.full(shape, BLOCK_NONE, dtype=np.uint8)

    # 1. Optional explicit traversable_mask layer overrides base passability (never burnable_mask!).
    explicit_mask = dataset.get_layer("traversable_mask")
    if explicit_mask is not None and explicit_mask.shape == shape:
        exp_ok = explicit_mask.data != 0
        if explicit_mask.valid_mask is not None:
            exp_ok = exp_ok & explicit_mask.valid_mask
        blocked = ~exp_ok
        trav[blocked] = False
        reason[blocked & (reason == BLOCK_NONE)] = BLOCK_EXPLICIT_MASK

    # 2. Land-cover policy (built-up=50 remains traversable even though burnable_mask==0).
    lc_lyr = dataset.landcover_code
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

        if pol.enable_terrain_cost_multipliers:
            for code, mval in pol.landcover_cost_multipliers.items():
                match = lc_data == int(code)
                mult[match] = np.maximum(mult[match], float(mval))

    # 3. Slope threshold & optional slope cost penalty (never mutates raw layers).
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
        # Only block invalid slope on interior/non-water cells when explicit slope_deg had nodata.
        if dataset.slope_deg is not None:
            trav[bad_nodata] = False
            reason[bad_nodata & (reason == BLOCK_NONE)] = BLOCK_NODATA
        steep = slope_valid & (slope_arr > float(cons.max_traversable_slope_deg))
        trav[steep] = False
        reason[steep & (reason == BLOCK_NONE)] = BLOCK_SLOPE
        if pol.enable_terrain_cost_multipliers and pol.slope_penalty_per_deg > 0.0:
            mult = np.where(
                slope_valid,
                mult + np.maximum(0.0, slope_arr) * float(pol.slope_penalty_per_deg),
                mult,
            )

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

    mult = np.where(trav, np.maximum(1.0, mult), np.inf)
    return TraversabilityGrid(
        traversable_mask=trav,
        cell_cost_multiplier=mult,
        block_reason_code=reason,
        corner_cutting_rule=pol.corner_cutting_rule,
        provenance_note=pol.provenance_note,
    )

"""Stochastic 8-neighbour baseline spread model (NOT validated fire physics).

Software baseline formulation:
    Let B_t(r, c) = 1 if current_state.cell_state[r, c] == CellState.BURNING else 0.
    For each grid cell (r, c), let k(r, c) be the count of reachable burning cells
    among its 8 Moore neighbours (constant-zero boundary padding outside the grid),
    with diagonal (r +/- 1, c +/- 1) neighbours blocked whenever either intervening
    orthogonal cell is CellState.NON_BURNABLE (preventing diagonal bypass across
    water or other non-burnable barriers).

    With configured per-neighbour, per-step transmission probability p in [0, 1]:
        P(propose ignition at (r, c)) = 1 - (1 - p)^k(r, c)   if eligible else 0

    where a cell is eligible iff:
        current_state.cell_state[r, c] == CellState.UNBURNED
        and current_state.fuel_remaining[r, c] > 0.0

Assumptions & explicit limitations:
    - Isotropic, homogeneous 8-neighbour software baseline.
    - Does NOT model wind, slope, aspect, fuel moisture, spotting, or Rothermel physics.
    - spread_probability_per_step is a software-test parameter, NOT a physical rate.
    - Uses a single vectorized rng.random(shape) draw per step for strict
      order-independence and fixed-seed reproducibility.
"""
from __future__ import annotations

import math

import numpy as np

from fireline.contracts.grid import diagonal_corner_clearance_slice
from fireline.simulation.spread_base import SpreadEnvironment, SpreadProposal
from fireline.simulation.state import CellState, SimulationState

_MOORE_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


class StochasticNeighborBaselineSpread:
    """Replaceable 8-neighbour stochastic software baseline spread model."""

    model_name: str = "stochastic_8_neighbor_baseline"
    model_kind: str = "SOFTWARE_BASELINE_NOT_VALIDATED_PHYSICS"

    _CONFIG_ATTRS: frozenset[str] = frozenset({"spread_probability_per_step"})
    _STATIC_CACHE_ATTRS: frozenset[str] = frozenset()
    _DYNAMIC_MUTABLE_ATTRS: frozenset[str] = frozenset()

    def __init__(self, spread_probability_per_step: float = 0.25) -> None:
        if (
            not math.isfinite(spread_probability_per_step)
            or not (0.0 <= spread_probability_per_step <= 1.0)
        ):
            raise ValueError(
                "spread_probability_per_step must be finite and in [0.0, 1.0], "
                f"got {spread_probability_per_step}"
            )
        self.spread_probability_per_step = float(spread_probability_per_step)

    def clone_runtime(
        self,
        *,
        retain_history: bool = True,
        freeze_dynamic: bool = False,
    ) -> StochasticNeighborBaselineSpread:
        """Return an independent clone (stateless baseline has zero mutable buffers)."""
        del retain_history, freeze_dynamic
        return StochasticNeighborBaselineSpread(self.spread_probability_per_step)

    def propose_spread(
        self,
        current_state: SimulationState,
        environment: SpreadEnvironment,
        rng: np.random.Generator,
    ) -> SpreadProposal:
        burning_bool = current_state.cell_state == int(CellState.BURNING)
        eligible = (
            (current_state.cell_state == int(CellState.UNBURNED))
            & (current_state.fuel_remaining > np.float32(0.0))
        )

        if not burning_bool.any() or self.spread_probability_per_step == 0.0:
            proposed = np.zeros(current_state.shape, dtype=bool)
            return SpreadProposal(
                proposed_ignitions=proposed,
                model_name=self.model_name,
                model_kind=self.model_kind,
                metadata={
                    "spread_probability_per_step": self.spread_probability_per_step,
                    "candidate_cells": 0,
                    "proposed_cells": 0,
                },
            )

        rows, cols = current_state.shape
        surface_passable = current_state.cell_state != int(CellState.NON_BURNABLE)
        cutoff_map = environment.suppression_cutoff_minutes
        if cutoff_map is None:
            src_weights = burning_bool
            eff_counts = np.zeros((rows, cols), dtype=np.float64)
        else:
            dt = float(environment.grid.step_minutes)
            t_start = float(environment.elapsed_minutes)
            src_weights = np.where(
                burning_bool,
                np.clip((cutoff_map - t_start) / dt, 0.0, 1.0),
                0.0,
            )
            eff_counts = np.zeros((rows, cols), dtype=np.float64)

        for dr, dc in _MOORE_OFFSETS:
            r_src_s = max(0, -dr)
            r_src_e = rows - max(0, dr)
            c_src_s = max(0, -dc)
            c_src_e = cols - max(0, dc)
            r_dst_s = max(0, dr)
            r_dst_e = rows - max(0, -dr)
            c_dst_s = max(0, dc)
            c_dst_e = cols - max(0, -dc)

            src_slice = src_weights[r_src_s:r_src_e, c_src_s:c_src_e]
            corner_ok = diagonal_corner_clearance_slice(
                surface_passable, dr, dc, require_both_orthogonal=True
            )
            if corner_ok is None:
                eff_counts[r_dst_s:r_dst_e, c_dst_s:c_dst_e] += src_slice
            else:
                eff_counts[r_dst_s:r_dst_e, c_dst_s:c_dst_e] += np.where(corner_ok, src_slice, 0.0)

        candidates = eligible & (eff_counts > (0.0 if cutoff_map is None else 1e-12))

        p = self.spread_probability_per_step
        if p == 1.0:
            proposed = candidates.copy()
        else:
            ignite_prob = np.where(
                candidates,
                1.0 - np.power(1.0 - p, eff_counts),
                0.0,
            )
            draws = rng.random(current_state.shape)
            proposed = candidates & (draws < ignite_prob)

        return SpreadProposal(
            proposed_ignitions=proposed,
            model_name=self.model_name,
            model_kind=self.model_kind,
            metadata={
                "spread_probability_per_step": p,
                "candidate_cells": int(candidates.sum()),
                "proposed_cells": int(proposed.sum()),
                "formula": "P(ignite) = 1 - (1 - p)^k_burning_moore8",
                "disclaimer": "Software baseline only; not physically calibrated wildfire spread.",
            },
        )

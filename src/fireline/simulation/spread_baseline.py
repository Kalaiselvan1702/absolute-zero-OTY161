"""Stochastic 8-neighbour baseline spread model (NOT validated fire physics).

Software baseline formulation:
    Let B_t(r, c) = 1 if current_state.cell_state[r, c] == CellState.BURNING else 0.
    For each grid cell (r, c), let k(r, c) be the count of burning cells among its
    8 Moore neighbours (constant-zero boundary padding outside the grid).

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
from scipy.ndimage import convolve

from fireline.simulation.spread_base import SpreadEnvironment, SpreadProposal
from fireline.simulation.state import CellState, SimulationState

_MOORE_KERNEL = np.array(
    [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ],
    dtype=np.uint8,
)


class StochasticNeighborBaselineSpread:
    """Replaceable 8-neighbour stochastic software baseline spread model."""

    model_name: str = "stochastic_8_neighbor_baseline"
    model_kind: str = "SOFTWARE_BASELINE_NOT_VALIDATED_PHYSICS"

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

    def propose_spread(
        self,
        current_state: SimulationState,
        environment: SpreadEnvironment,
        rng: np.random.Generator,
    ) -> SpreadProposal:
        burning = (current_state.cell_state == int(CellState.BURNING)).astype(np.uint8)
        eligible = (
            (current_state.cell_state == int(CellState.UNBURNED))
            & (current_state.fuel_remaining > np.float32(0.0))
        )

        # Always draw once per step? Wait: draw only when at least one burning cell exists
        # so zero-fire steps don't alter RNG state unnecessarily; still deterministic.
        if not burning.any() or self.spread_probability_per_step == 0.0:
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

        neighbor_counts = convolve(burning, _MOORE_KERNEL, mode="constant", cval=0)
        candidates = eligible & (neighbor_counts > 0)

        p = self.spread_probability_per_step
        if p == 1.0:
            proposed = candidates.copy()
        else:
            ignite_prob = np.where(
                candidates,
                1.0 - np.power(1.0 - p, neighbor_counts.astype(np.float64)),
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

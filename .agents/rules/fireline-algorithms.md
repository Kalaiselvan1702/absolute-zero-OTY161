---
trigger: glob
description: Mathematical correctness, physical constraints, complexity analysis, and comparative validation for FIRELINE spread, prediction, agent, and optimization modules.
globs:
  - "src/fireline/simulation/**/*.py"
  - "src/fireline/prediction/**/*.py"
  - "src/fireline/agents/**/*.py"
  - "src/fireline/optimization/**/*.py"
---

# FIRELINE Algorithm Rules

## Scope & Reuse
- Reuse existing `SpreadModel`, `SimulationCheckpoint`, `MultiAgentController`, `DispatchPolicy`, Phase 7.2 (`candidate_gen`, `evaluator`, `ranking`), Phase 7.3 (`rolling_horizon`), and `strategic` interfaces.
- Keep `HoldIdleDispatchPolicy` and `NearestFeasibleDispatchPolicy` intact as fair reference anchors. Do not alter legacy 7-arg `DispatchPolicy` compatibility in `controller.py` without explicit justification.

## Mathematical & Physical Correctness
- Preserve monotonic legal `CellState` transitions (`NON_BURNABLE` immutable; `BURNED` and `SUPPRESSED` terminal, zero re-ignition).
- Fuel consumption must integrate `t_stop = min(t_end, t_sup, t_burnout)` with natural burnout precedence and maintain fuel mass conservation tolerances.
- Use meteorological wind `FROM` convention (`wind_from_deg_to_enu_vector` / `wind_from_deg_to_grid_vector` in `src/fireline/contracts/weather.py`). Never confuse `FROM` and `TO` bearings.
- Strategic corridor attribution must operate strictly on `CausalMode.CAUSAL_ONLY` `STAGE1_PRE_DISPATCH` checkpoints and leave the caller's checkpoint digest unchanged.
- In cooperative multi-unit mode (`allow_multi_unit_same_target=True` and `max_units_per_target >= 2`), never apply solo-only burnout rejection to eliminate feasible multi-unit coalitions.

## Anchor Separation & Containment Objective
- Keep mandatory baseline comparison anchors (`no_new_dispatch`, `nearest_feasible`) in Phase 7.2 ranking outputs for fair reporting.
- Exclude burnout-infeasible anchors from operational selection in Phase 7.3 (`select_containment_candidate`).
- Rank and justify operational changes by marginal reduction in fire impact (new ignited area, burned area, residual active fire, exposed assets when available), not raw suppression count or capacity utilization.
- Do not add arbitrary magic weights solely to force a strategy to win a benchmark fixture.

## Complexity & Validation
- State time and space complexity (in terms of rows `R`, cols `C`, burning targets `T`, units `U`, candidates `K`, lookahead `H`, replications `N`) for non-trivial changes.
- Verify deterministic split-run equivalence, RNG preservation, parent/sibling checkpoint immutability, and water-barrier respect.
- Validate on multiple scenarios and paired seeds (including wind-shift cases with `PhysicsInformedSpreadModel`, never using isotropic `StochasticNeighborBaselineSpread` as proof of wind adaptation).

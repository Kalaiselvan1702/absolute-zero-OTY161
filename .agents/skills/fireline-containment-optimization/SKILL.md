---
name: fireline-containment-optimization
description: >-
  Structured 14-step workflow for auditing, designing, verifying, and validating
  changes to FIRELINE's wildfire containment algorithms (strategic projection,
  tactical rolling horizon, burnout filtering, cooperative suppression, wind
  adaptation, candidate generation, and ranking). Use whenever asked to improve
  wildfire containment, reduce burned/affected area, fix wasted suppression
  capacity, or tune dispatch/replanning policies.
---

# FIRELINE Containment Optimization

Use this workflow when improving actual wildfire containment outcomes in `E:\Ooty Hacks 2026\absolute_zero_fireline_package`. Never optimize suppression count or capacity utilization in isolation — optimize marginal reduction in wildfire impact under real physical constraints.

## Mandatory 14-Step Workflow

1. **Inspect relevant modules** (read only what applies; check [docs/ARCHITECTURE_INDEX.md](../../../docs/ARCHITECTURE_INDEX.md)):
   - Spread/fuel: `spread_physics.py`, `fuel.py`, `suppression.py`.
   - Agents: `controller.py`, `dispatch.py`, `traversability.py`, `pathfinding.py`.
   - Optimization: `strategic.py`, `candidate_gen.py`, `evaluator.py`, `ranking.py`, `rolling_horizon.py`.
   - Live API: `src/fireline/api/sessions.py`.
2. **Reconstruct the actual execution path** end-to-end:
   `API/session -> prepare_stage1_checkpoint -> project_causal_decision_checkpoint -> strategic assessment -> candidate generation -> counterfactual evaluation -> ranking / anchor separation -> forced/override dispatch -> movement -> suppression -> spread -> next checkpoint`.
   Verify whether the live path actually invokes the changed code.
3. **Define the containment objective explicitly** (new ignited area, burned area, residual active fire, exposed assets when available, containment/extinction time, plus operational cost tie-breakers).
4. **Establish baselines** from identical starting checkpoints:
   - `HoldIdleDispatchPolicy` (no intervention).
   - `NearestFeasibleDispatchPolicy` (ETA-only static baseline).
   - `RiskAwareDispatchPolicy` (static burnout/wind/anti-clustering baseline).
   - Current Phase 7.3 `rolling_horizon` (before edit).
5. **Reproduce current results** and record per-scenario metrics, decision traces, and `containment_diagnostics` (effective vs wasted capacity, travel, replans, wind-shift triggers).
6. **Identify one concrete mathematical or computational weakness** (e.g., short lookahead myopia, missed chokepoint, unfinishable target leakage, wrong wind vector, travel/opportunity-cost imbalance, coalition rejection).
7. **Formulate a minimal alternative** with clear time/space complexity and zero magic weights added solely to force a win.
8. **Verify physical and operational feasibility**:
   - No suppression before arrival; no teleportation; no water crossing (`code == 80`).
   - Respect capacity, cooldown, occupancy, and slope constraints.
   - Apply shared `is_solo_action_burnout_feasible` consistently in single-unit mode; use coalition `resolve_cell_suppression_interval` in multi-unit cooperative mode.
   - Respect `CAUSAL_ONLY` isolation and checkpoint immutability.
9. **Run candidate evaluation** keeping mandatory comparison anchors (`no_new_dispatch`, `nearest_feasible`) in reporting while separating infeasible anchors from operational dispatch selection (`select_containment_candidate`).
10. **Compare counterfactual outcomes** against the same checkpoint's `HoldIdle` anchor (`marginal_spread_saved_ha`).
11. **Evaluate multiple paired seeds** with `step_indexed_crn=True` where stochastic, plus a physically wind-sensitive `PhysicsInformedSpreadModel` test (do **not** use isotropic `StochasticNeighborBaselineSpread` as proof of wind-driven spread adaptation).
12. **Measure actual improvement and trade-offs** (affected/burned cells, active fire, wasted capacity, travel distance, replans, runtime). Report regressions honestly.
13. **Add targeted regression tests** in `tests/test_firefighting_containment.py`, `tests/test_strategic_containment.py`, or the relevant Phase 7.2/7.3 suite. Run targeted tests, then the full offline suite when core paths change.
14. **Verify live execution parity** via `SimulationSessionManager` / HTTP `POST /api/simulations/{id}/execute` confirming `decision_trace` shows strategic assessment → selected candidate → committed dispatch → post-step transition, matching `scenario_bundle['rolling_horizon']`.

## Technical Checklist

- **Strategic vs. tactical separation**: Strategic layer (`strategic.py`, longer `CAUSAL_ONLY` horizon, reverse Moore-8 DAG attribution + barrier chokepoints) recommends *where* containment matters; tactical layer (`rolling_horizon.py`, `dispatch.py`) determines what crews can finish *now*.
- **Wind-shift adaptation**: Use `evaluate_wind_shift_strategic_impact` to check whether direction shift, corridor Jaccard overlap, or stale targets actually invalidate the active plan before changing assignments.
- **Adaptive horizon & clamping**: Always clamp both strategic and tactical lookahead to `remaining_horizon_steps`.
- **Forbidden claims**: Never claim more suppression actions automatically mean better containment, never claim global optimality from bounded search, and never claim real-world Ooty calibration from synthetic/estimated runs.

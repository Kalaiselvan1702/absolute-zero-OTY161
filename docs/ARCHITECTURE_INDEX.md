# FIRELINE Architecture & Module Index

Navigation aid for `E:\Ooty Hacks 2026\absolute_zero_fireline_package`. Always inspect the source files directly before editing. For governance and procedures, see [AGENTS.md](../AGENTS.md), `.agents/rules/`, and `.agents/skills/`.

## Core Simulation Engine (`src/fireline/simulation/`)
- Engine & checkpoint stepping: [engine.py](../src/fireline/simulation/engine.py), [checkpoint.py](../src/fireline/simulation/checkpoint.py), [horizon.py](../src/fireline/simulation/horizon.py)
- State, events, metrics & fuel: [state.py](../src/fireline/simulation/state.py), [events.py](../src/fireline/simulation/events.py), [metrics.py](../src/fireline/simulation/metrics.py), [fuel.py](../src/fireline/simulation/fuel.py), [ignitions.py](../src/fireline/simulation/ignitions.py)
- Spread models & parameters: [spread_base.py](../src/fireline/simulation/spread_base.py), [spread_baseline.py](../src/fireline/simulation/spread_baseline.py), [spread_physics.py](../src/fireline/simulation/spread_physics.py), [physics_params.py](../src/fireline/simulation/physics_params.py)

## Firefighting Agents (`src/fireline/agents/`)
- Contracts & events: [contracts.py](../src/fireline/agents/contracts.py), [events.py](../src/fireline/agents/events.py)
- Controller & dispatch: [controller.py](../src/fireline/agents/controller.py), [dispatch.py](../src/fireline/agents/dispatch.py) (`HoldIdleDispatchPolicy`, `NearestFeasibleDispatchPolicy`, `RiskAwareDispatchPolicy`, shared burnout & spread-risk helpers)
- Routing, movement & suppression: [traversability.py](../src/fireline/agents/traversability.py), [pathfinding.py](../src/fireline/agents/pathfinding.py), [targets.py](../src/fireline/agents/targets.py), [movement.py](../src/fireline/agents/movement.py), [suppression.py](../src/fireline/agents/suppression.py)

## Optimization — Phase 7.2, Phase 7.3 & Strategic (`src/fireline/optimization/`)
- Phase 7.2 contracts & objectives: [contracts.py](../src/fireline/optimization/contracts.py), [objectives.py](../src/fireline/optimization/objectives.py), [_identity.py](../src/fireline/optimization/_identity.py)
- Phase 7.2 generation, evaluation & ranking: [candidate_gen.py](../src/fireline/optimization/candidate_gen.py), [evaluator.py](../src/fireline/optimization/evaluator.py), [ranking.py](../src/fireline/optimization/ranking.py)
- Phase 7.3 rolling horizon: [rolling_horizon.py](../src/fireline/optimization/rolling_horizon.py)
- Strategic containment layer: [strategic.py](../src/fireline/optimization/strategic.py)
- BLACKOUT non-mutating advisory: [belief_aware.py](../src/fireline/optimization/belief_aware.py)

## Live API & Optional OPS Analyst
- Authoritative HTTP server & sessions: [server.py](../src/fireline/api/server.py), [sessions.py](../src/fireline/api/sessions.py), [catalogue.py](../src/fireline/api/catalogue.py), [blackout_service.py](../src/fireline/api/blackout_service.py)
- Optional Adaption OPS Analyst (read-only): [service.py](../src/fireline/analyst/service.py), [context_builder.py](../src/fireline/analyst/context_builder.py), [client.py](../src/fireline/analyst/client.py), [config.py](../src/fireline/analyst/config.py)

## BLACKOUT Replay, Fusion & Forecasting
- Causal replay & feature engineering: [blackout_replay.py](../src/fireline/data/blackout_replay.py), [blackout_features.py](../src/fireline/data/blackout_features.py)
- State reconstruction & forecasting: [blackout_state.py](../src/fireline/prediction/blackout_state.py), [blackout_forecast.py](../src/fireline/prediction/blackout_forecast.py)
- End-to-end delivery script: [run_blackout_e2e_delivery.py](../scripts/run_blackout_e2e_delivery.py)

## Frontend Integration (`frontend/src/`)
- Typed API client & truth-leak guard: [client.ts](../frontend/src/api/client.ts)
- Adapters: [FirelineDataAdapter.ts](../frontend/src/adapters/FirelineDataAdapter.ts), [HttpFirelineAdapter.ts](../frontend/src/adapters/HttpFirelineAdapter.ts), [StaticFixtureAdapter.ts](../frontend/src/adapters/StaticFixtureAdapter.ts)
- State & primary views: [CommandContext.tsx](../frontend/src/state/CommandContext.tsx), [CommandOverviewView.tsx](../frontend/src/views/CommandOverviewView.tsx), [ContainmentView.tsx](../frontend/src/views/ContainmentView.tsx), [BlackoutView.tsx](../frontend/src/views/BlackoutView.tsx)

## Experiments & Benchmarks (`benchmarks/`)
- Phase 7.2.4 pipeline benchmark: [runner.py](../benchmarks/phase_7_2_4/runner.py), [scenarios.py](../benchmarks/phase_7_2_4/scenarios.py)
- Containment overview: [run_containment_experiments.py](../benchmarks/containment_experiments/run_containment_experiments.py)
- 2×2 policy × wind-shift factorial: [run_phase73_2x2_comparison.py](../benchmarks/containment_experiments/run_phase73_2x2_comparison.py)
- 5-strategy strategic comparison: [run_strategic_containment_experiments.py](../benchmarks/containment_experiments/run_strategic_containment_experiments.py)

## Key Regression Tests (`tests/`)
- Containment, strategic & rolling horizon: [test_firefighting_containment.py](../tests/test_firefighting_containment.py), [test_strategic_containment.py](../tests/test_strategic_containment.py), [test_phase7_3_rolling_horizon.py](../tests/test_phase7_3_rolling_horizon.py)
- Phase 7.1–7.2: [test_phase7_1_checkpoints_and_counterfactuals.py](../tests/test_phase7_1_checkpoints_and_counterfactuals.py), [test_phase7_2_1_optimization_objectives.py](../tests/test_phase7_2_1_optimization_objectives.py), [test_phase7_2_2_candidate_generation.py](../tests/test_phase7_2_2_candidate_generation.py), [test_phase7_2_3_1_evaluator.py](../tests/test_phase7_2_3_1_evaluator.py), [test_phase7_2_3_2_ranking.py](../tests/test_phase7_2_3_2_ranking.py), [test_phase7_2_4_benchmarks.py](../tests/test_phase7_2_4_benchmarks.py)
- API, startup & adversarial hardening: [test_fullstack_api.py](../tests/test_fullstack_api.py), [test_startup_performance.py](../tests/test_startup_performance.py), [test_release_hardening.py](../tests/test_release_hardening.py), [test_adversarial_hardening.py](../tests/test_adversarial_hardening.py)
- BLACKOUT & analyst: [test_blackout_cal01_replay.py](../tests/test_blackout_cal01_replay.py), [test_blackout_state_reconstruction.py](../tests/test_blackout_state_reconstruction.py), [test_blackout_forecast.py](../tests/test_blackout_forecast.py), [test_blackout_belief_aware_opt.py](../tests/test_blackout_belief_aware_opt.py), [test_adaption_ops_analyst.py](../tests/test_adaption_ops_analyst.py)

- BLACKOUT, Phase 8 horizon/weather & OPS Analyst docs: see [OPERATIONAL_HORIZON_AND_WEATHER_CONTINUATION.md](OPERATIONAL_HORIZON_AND_WEATHER_CONTINUATION.md)
- Phase 8 verification: [test_weather_continuity.py](../tests/test_weather_continuity.py), [test_operational_horizon.py](../tests/test_operational_horizon.py), [test_phase8_operational_horizon.py](../tests/test_phase8_operational_horizon.py), [run_phase8_benchmarks.py](../benchmarks/operational_horizon_experiments/run_phase8_benchmarks.py)
- Phase 9 validation, UI/UX design & benchmarks: [PHASE9_FINAL_INTEGRATED_VALIDATION.md](PHASE9_FINAL_INTEGRATED_VALIDATION.md), [PHASE9_RELEASE_DISCLOSURE_AUDIT.md](PHASE9_RELEASE_DISCLOSURE_AUDIT.md), [PHASE9_UI_UX_AUDIT_AND_DESIGN.md](PHASE9_UI_UX_AUDIT_AND_DESIGN.md), [MASTER.md](../design-system/fireline-digital-twin/MASTER.md), [release-disclosures.md](../design-system/fireline-digital-twin/pages/release-disclosures.md), [run_phase9_stats.py](../benchmarks/phase9_experiments/run_phase9_stats.py), [profile_h144.py](../benchmarks/phase9_experiments/perf/profile_h144.py)
- Phase 9 regression & E2E suites: [test_phase9_invariants.py](../tests/test_phase9_invariants.py), [test_phase9_performance.py](../tests/test_phase9_performance.py), [test_phase9_e2e_api.py](../tests/test_phase9_e2e_api.py), [test_phase9_api_hardening.py](../tests/test_phase9_api_hardening.py), [test_phase9_disclosure_contracts.py](../tests/test_phase9_disclosure_contracts.py)
- Phase 9 UI additions: [WeatherUpdateModal.tsx](../frontend/src/components/layout/WeatherUpdateModal.tsx), [TerminalStatusBadge.tsx](../frontend/src/components/shared/TerminalStatusBadge.tsx), [ScientificDisclosure.tsx](../frontend/src/components/shared/ScientificDisclosure.tsx)
- Phase 10 Core Engines (`src/fireline/`): [predictive_fire.py](../src/fireline/optimization/predictive_fire.py), [hcmapc.py](../src/fireline/optimization/hcmapc.py), [resource_minimal_extinction.py](../src/fireline/optimization/resource_minimal_extinction.py), [resource_physics.py](../src/fireline/agents/resource_physics.py), [dynamic_fleet.py](../src/fireline/agents/dynamic_fleet.py)
- Phase 10 Technical & Validation Docs (`docs/`): [PHASE10_FAILURE_ROOT_CAUSE_AUDIT.md](PHASE10_FAILURE_ROOT_CAUSE_AUDIT.md), [PHASE10_RESOURCE_MODEL_AND_CALIBRATION.md](PHASE10_RESOURCE_MODEL_AND_CALIBRATION.md), [PHASE10_MOVEMENT_AND_DEPLOYMENT_VALIDATION.md](PHASE10_MOVEMENT_AND_DEPLOYMENT_VALIDATION.md), [PHASE10_MULTI_AGENT_ALGORITHM_DESIGN.md](PHASE10_MULTI_AGENT_ALGORITHM_DESIGN.md), [PHASE10_RESOURCE_MINIMAL_EXTINCTION_OPTIMIZATION.md](PHASE10_RESOURCE_MINIMAL_EXTINCTION_OPTIMIZATION.md), [PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md](PHASE10_BENCHMARK_AND_STATISTICAL_VALIDATION.md), [PHASE10_GLOBAL_DISCLOSURE_UI_REFINEMENT.md](PHASE10_GLOBAL_DISCLOSURE_UI_REFINEMENT.md), [PHASE10_FINAL_INTEGRATED_VALIDATION.md](PHASE10_FINAL_INTEGRATED_VALIDATION.md), [global-disclosure-cleanup.md](../design-system/fireline-digital-twin/pages/global-disclosure-cleanup.md)
- Phase 10 Tests & Benchmarks: [test_phase10_prediction.py](../tests/test_phase10_prediction.py), [test_phase10_resource_physics.py](../tests/test_phase10_resource_physics.py), [test_phase10_fleet_and_movement.py](../tests/test_phase10_fleet_and_movement.py), [test_phase10_hcmapc_and_extinction.py](../tests/test_phase10_hcmapc_and_extinction.py), [test_phase10_api_integration.py](../tests/test_phase10_api_integration.py), [run_phase10_benchmarks.py](../benchmarks/phase10_dynamic_multiagent_extinction/run_phase10_benchmarks.py)
- Phase 10 Part C UI Panels: [HcmapcOperationalPanels.tsx](../frontend/src/components/shared/HcmapcOperationalPanels.tsx)

## Related Data Docs
- [DATA_DICTIONARY.md](DATA_DICTIONARY.md), [DATA_INVENTORY_AND_CLEANUP.md](DATA_INVENTORY_AND_CLEANUP.md), [REAL_DATA_ACQUISITION.md](REAL_DATA_ACQUISITION.md)

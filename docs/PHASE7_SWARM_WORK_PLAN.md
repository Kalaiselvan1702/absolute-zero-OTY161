# FIRELINE Phase 7: Swarm-Coordinated Adaptive Multi-Agent Extinction Optimiser — Work Plan

## 1. Mission & Governance Baseline
- **Baseline:** `473 passed, 2 warnings` (Phase 1–6 backend) + clean `frontend` production build.
- **Model Constraint:** Jio Google AI Pro entitlement only (no `/boost`, no Carbon/Claude, no paid APIs, no Adaption credits).
- **Governance:** `AGENTS.md`, `.agents/rules/fireline-*.md`, `/fireline-containment-optimization`, `/fireline-experiment-validation`, `/fireline-benchmark-profile`.

## 2. Frozen Shared Contracts
All workers build strictly against `src/fireline/optimization/extinction_contracts.py` plus existing Phase 4–6 contracts (`OperationalTaskSpec`, `ResourceDemandAssessment`, `OperationalResourcePackage`, `LogisticsSchedulePlan`, `DispatchPlan`, `SimulationCheckpoint` in `CausalMode.CAUSAL_ONLY`):
- `IncidentTerminalStatus` (`EXTINGUISHED`, `CONTAINED`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `ACTIVE`)
- `ExtendedTaskRole`, `FireSectorSummary`, `OperationalTaskDescriptor`, `OperationalTaskPlan`
- `ResourceAssignmentDecision`, `UnassignedResourceExplanation`, `MultiAgentAssignmentPlan`
- `ReplanTriggerEvent`, `UnifiedExtinctionDecision`

## 3. Swarm Roster & Exclusive File Ownership

| Worker Name | Role | Owned Files (Exclusive Write) | Strictly Forbidden to Modify |
| --- | --- | --- | --- |
| `coordinator` (Lead) | Architecture, shared contracts, rolling-horizon & API/frontend wiring, final integration | `src/fireline/optimization/extinction_contracts.py`, `src/fireline/optimization/__init__.py`, `src/fireline/optimization/rolling_horizon.py`, `src/fireline/api/sessions.py`, `src/fireline/api/server.py`, `frontend/src/types/fireline.ts`, `frontend/src/api/client.ts`, `docs/PHASE7_SWARM_WORK_PLAN.md`, `docs/ADAPTIVE_MULTI_AGENT_EXTINCTION_VALIDATION.md` | Parallel worker modules until integration review |
| `task-analyst` (Agent 1) | Operational task generation, fire-front & dynamic sector analysis | `src/fireline/optimization/operational_tasks.py`, `tests/test_operational_tasks.py` | `rolling_horizon.py`, `controller.py`, `resource_demand.py`, `resource_assignment.py`, `extinction_contracts.py` |
| `assigner` (Agent 2) | Multi-agent resource assignment, cooperative suppression & diminishing returns | `src/fireline/optimization/resource_assignment.py`, `tests/test_resource_assignment.py` | `operational_tasks.py`, `rolling_horizon.py`, `controller.py`, `logistics_scheduler.py`, `extinction_contracts.py` |
| `integrator` (Agent 3) | Phase A: Read-only audit of demand/logistics/strategic/rolling_horizon integration; Phase B (after Lead approval): unified decision coordinator | Phase A: read-only report on board. Phase B: `src/fireline/optimization/extinction_coordinator.py` | `operational_tasks.py`, `resource_assignment.py`, `rolling_horizon.py`, `controller.py`, `extinction_contracts.py` |
| `validator` (Agent 4) | Independent adversarial verification, Scenarios A–Z, paired multi-seed benchmarks & profiling | `tests/test_phase7_adaptive_extinction.py`, `benchmarks/adaptive_extinction_experiments/run_phase7_benchmarks.py` | Any file under `src/` or `frontend/` or any pre-existing `tests/` |
| `monitor` | Swarm stall monitor (`swarm_monitor` skill) | None (monitoring only) | All repository files |

## 4. Dependency Graph & Integration Order
1. **Stage 0 (Lead — COMPLETE):** Freeze `extinction_contracts.py` & `PHASE7_SWARM_WORK_PLAN.md`; initialize swarm board.
2. **Stage 1 (Parallel Fan-Out):**
   - `task-analyst` implements `operational_tasks.py` + `tests/test_operational_tasks.py`.
   - `integrator` executes read-only integration audit across `resource_demand.py`, `logistics_scheduler.py`, `agents/logistics.py`, `pathfinding.py`, `controller.py`, `strategic.py`, `rolling_horizon.py` and posts conflict/caching/interface recommendations.
   - `validator` designs the independent A–Z test matrix & benchmark harness against `extinction_contracts.py` (waiting on coordinator exports to execute integrated runs).
3. **Stage 2 (Hand-off & Parallel Completion):**
   - Once `task-analyst` finishes (or stabilizes its public builder signature `build_operational_task_plan(...)`), `assigner` implements `resource_assignment.py` + `tests/test_resource_assignment.py`.
   - Lead reviews `integrator`'s audit and authorizes `integrator` to write `src/fireline/optimization/extinction_coordinator.py` integrating `operational_tasks`, `resource_assignment`, `resource_demand`, `logistics_scheduler`, adaptive replanning triggers, and terminal extinction verification.
4. **Stage 3 (Lead Wiring):**
   - Lead exports Phase 7 modules in `optimization/__init__.py` & `__init__.py`, wires `rolling_horizon.py` adaptive multi-agent mode, and updates `sessions.py` / `server.py` / `frontend/src/types/fireline.ts` + `client.ts` to expose live tasks/sectors/assignments/shortfall/terminal status.
5. **Stage 4 (Independent Swarm Verification & Benchmarking):**
   - `validator` runs `tests/test_phase7_adaptive_extinction.py` (Scenarios A–Z + §21 invariants), paired multi-seed benchmark suite (`>= 5` seeds per core scenario, `>= 20` seeds on key stochastic/physics comparisons), and `cProfile`/`tracemalloc` profiling, challenging any fixture artefacts.
   - Complete offline `pytest` (`.\\.venv\\Scripts\\python.exe -m pytest -q`) + `frontend` production build (`npm run build`).
   - Lead writes and verifies `docs/ADAPTIVE_MULTI_AGENT_EXTINCTION_VALIDATION.md`.

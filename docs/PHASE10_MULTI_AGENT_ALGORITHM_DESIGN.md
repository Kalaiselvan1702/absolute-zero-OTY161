# Phase 10 — Hierarchical Cooperative Multi-Agent Predictive Control (`HC-MAPC`) Design

**Workstream:** Phase 10 Workstream F (`src/fireline/optimization/hcmapc.py`)  
**Calibration Status:** `UNCALIBRATED` *(literature-grounded reduced-order resource/physics presets; not field-calibrated to Ooty/Nilgiris wildfires)*  
**Causality Mode:** Strictly `CausalMode.CAUSAL_ONLY` on `STAGE1_PRE_DISPATCH` checkpoints (never inspects `pending_ignitions_by_step`, future weather observations, or future-issued forecasts; never mutates factual checkpoints).

---

## 1. Architectural Overview

`HC-MAPC` decomposes wildfire containment and extinction into eight explicit, typed cooperating agents communicating over a deterministic step-indexed `AgentMessage` bus. Every agent exposes typed `state`, `observations`, `actions`, `decision_policy`, `utility`, `constraints`, and `communication`:

| Agent Class | Role & Responsibilities | Inputs / Observations | Outputs / Actions | Key Constraints |
|---|---|---|---|---|
| `IncidentCommanderAgent` | Top-level coordinator: event triggers, Contract-Net auction, coalition assembly, reserve escalation, 11-state extinction verification | `DecisionCheckpoint`, fleet ledger, fatigue, messages | `DispatchPlan`, `LogisticsSchedulePlan`, `VerifiedExtinctionStatus` | `CausalMode.CAUSAL_ONLY`, zero duplicate targets |
| `FireBehaviourIntelligenceAgent` | Wraps `predict_fire_evolution` & `evaluate_interception_opportunities` at `+30/+60/+90 min` | `STAGE1_PRE_DISPATCH` causal checkpoint & causal weather | `PredictiveFireForecast`, `InterceptionEvaluationResult` | Never reads future ignitions/weather |
| `DynamicSectorAgent` | Clusters active/predicted fronts dynamically via causal wind TO vector & corner-safe Moore-8 geometry (`HEAD`, `FLANK`, `REAR`, `SPOT`, `TERRAIN_CONSTRAINED`, `INDEPENDENT_FRONT`); manages task creation, splitting, merging, and retirement | `PredictiveFireForecast`, `SimulationState`, effort grid | `DynamicSectorCluster[]`, `HcmapcTask[]`, retired IDs | Zero static West/East quadrants |
| `GroundCrewAgent` | Contract-Net bidder for `GROUND_CREW`, `SPECIALIST_SUPPRESSION_TEAM`, and legacy/custom foot units | Active tasks, terrain/slope traversability, fatigue | Ranked `ContractNetBid[]` | `<= 346 kW/m` direct attack, foot slope curve |
| `EngineAgent` | Contract-Net bidder for Type 1/3/4/5/6 wildland/structural fire engines | Active tasks, road/4x4 mobility, water tank & `lpu` | Ranked `ContractNetBid[]` | `<= 1,730 kW/m`, hose range, tank limit |
| `WaterTenderAgent` | Contract-Net bidder for tactical & support water tenders | Active tasks, road access, tank volume | Ranked `ContractNetBid[]` | `<= 1,730 kW/m`, road/slope limits |
| `LogisticsAndRecoveryAgent` | Schedules water refills, finite depot mobilisations (onto safe pre-arrival staging rings), and NWCG 2:1 fatigue rest | `LogisticsRuntimeManager`, `fatigue_fractions`, fire arrival grid | `LogisticsSchedulePlan`, rest unit IDs | Finite stock, bay caps, water conservation |
| `SafetyAgent` | Gates every bid and monitors committed units for burnover risk, intensity limits (`346` / `1730 kW/m`), and escape route clearance | `PredictiveFireForecast`, `SimulationState`, route ETA | `SafetyGateVerdict` (`permitted`, `requires_retreat`) | Hard safety veto & retreat advisory |

---

## 2. Algorithmic Mechanics & Invariants

### 2.1 Dynamic Sector Clustering & Task Lifecycle
1. **Connected Front Discovery:** Active `CellState.BURNING` cells are grouped into corner-safe Moore-8 fronts (`is_diagonal_corner_clear(..., require_both_orthogonal=True)`).
2. **Wind-Aligned Dynamic Partitioning:** Using the causal `wind_grid_vector` (wind TO direction) and outward unburned fuel gradient, each front cell is dynamically classified into `SPOT`, `TERRAIN_CONSTRAINED`, `INDEPENDENT_FRONT`, `HEAD`, `REAR`, or `FLANK`—completely eliminating hardcoded spatial quadrants.
3. **Task Continuity, Splitting, Merging & Retirement:**
   - **Retirement:** Tasks whose cells transition to `BURNED` or `SUPPRESSED` are retired immediately (`retired_task_ids`).
   - **Task Continuity:** Committed units retain valid assignments (`TASK_CONTINUITY`) unless invalidated by target burnout/suppression, route blockage, or a `SafetyAgent` retreat order.
   - **Splitting & Merging:** Sectors exceeding 6 cells are flagged as split candidates; when active tasks exceed `max_candidate_tasks`, trailing low-risk residual/rear tasks are merged cleanly without losing spatial tracking (`merged_cells`).

### 2.2 Contract-Net Coordination & Cooperative Coalitions
1. **Solo-First Matching:** Bidders submit utility-scored `ContractNetBid` proposals accounting for physical Dijkstra ETA (`StaticDijkstraCache`), remaining effort, tank water, fatigue productivity multiplier, and tactical role alignment (`HEAD_INTERCEPTION`, `ANCHOR_ESTABLISHMENT`, `FLANK_ATTACK`, `SPOT_INTERVENTION`, `WATER_APPLICATION`, `MOP_UP`).
2. **Cooperative Coalition Assembly (Sub-Threshold `13+3` & Burnout Rescue):** Unclaimed tasks with remaining deployable units enter Pass 2, where up to `max_units_per_coalition` distinct units (enforcing unique `unit_id`, `crew_id`, `apparatus_id`, `personnel_id` via `aggregate_coalition_suppression_rate`) form a cooperative team when their combined capacity and rate complete the cell before natural burnout (`controller.py` `phase10_enabled=True`).
3. **Distant Unit Repositioning:** Units too far to reach current burning cells before burnout may execute `OperationalTactic.REPOSITION` along validated paths toward active fronts—enforcing zero suppression prior to arrival and zero capacity waste if the initial reference cell burns out en route.

### 2.3 Operational Tactics & Physical Enforcement
`OperationalTactic` covers 14 operational modes: `DIRECT_ATTACK`, `FLANK_ATTACK`, `HEAD_INTERCEPTION`, `ANCHOR_ESTABLISHMENT`, `CONTAINMENT_LINE`, `INDIRECT_SUPPRESSION`, `SPOT_INTERVENTION`, `WATER_APPLICATION`, `MOP_UP`, `PATROL`, `REFILL`, `REST`, `RETREAT`, and `REPOSITION`.  
In `src/fireline/agents/controller.py` (`phase10_enabled=True`):
- Water-compatible units (`refill_compatible=True`) that empty their tanks with operational water access points transition to `AVAILABLE` (`WATER_TANK_EMPTY_REQUIRES_REFILL`) rather than permanently `UNAVAILABLE`, allowing `LogisticsAndRecoveryAgent` to dispatch them to `REFILL` and return them to service.
- Continuous NWCG 2:1 fatigue (`fatigue_fractions`, `cumulative_work_minutes`, `cumulative_rest_minutes`) scales suppression productivity and enforces mandatory `REST` above `fatigue_rest_threshold_fraction`.
- Dynamic fleet additions (`add_dynamic_unit`) and cooperative multi-unit targeting work seamlessly without altering any Phases 1–9 default (`phase10_enabled=False`) outputs.

### 2.4 Event-Triggered Replanning & 11-State Verified Extinction
`IncidentCommanderAgent._should_replan` triggers replanning on: `INITIAL_HC_MAPC_PLAN`, `FIRE_EXTINGUISHED`, `NEW_IGNITION_DETECTED`, `SPOT_IGNITION`, `TASK_OR_ROUTE_FAILURE`, `WIND_SHIFT`, `RAPID_FIRE_GROWTH`, `FLEET_AVAILABILITY_OR_ARRIVAL_CHANGED`, `FATIGUE_THRESHOLD`, `WATER_DEPLETION`, and `PERIODIC_HORIZON_STRIDE`.

`VerifiedExtinctionStatus` classifies every step across 11 states (`ACTIVE`, `SUPPRESSED`, `CONTAINED`, `RESIDUAL_BURNING`, `MOP_UP`, `VERIFIED_EXTINCTION`, `RESOURCE_LIMITED`, `UNREACHABLE`, `UNSAFE_TO_ATTACK`, `HORIZON_REACHED`, `WEATHER_INPUT_EXHAUSTED`) paired with canonical `IncidentTerminalStatus`.  
**Strict Extinction Verification:** `extinction_verified=True` requires `burning_cells == 0`, `pending_ignitions_remaining == 0`, zero persisting spread fronts, and `terminal_status == IncidentTerminalStatus.EXTINGUISHED`.

---

## 3. Complexity Analysis

For grid $R \times C$, horizon $H_{\text{pred}}$, active burning cells $B$, candidate tasks $T \le 24$, and active units $U$:
- **Fire Behaviour Prediction:** $O(H_{\text{pred}} \cdot R \cdot C)$ worst case, amortized via `predict_fire_evolution` LRU memoization.
- **Dynamic Sectoring & Task Lifecycle:** $O(R \cdot C + B \log B)$.
- **Contract-Net Routing & Bidding:** $O(U \cdot R \cdot C \log(R \cdot C))$ cold / $O(U \cdot T \cdot L)$ warm via `StaticDijkstraCache`, plus $O(U \cdot T)$ safety & utility evaluation.
- **Coalition Assembly:** $O(T \cdot U)$ calls to `aggregate_coalition_suppression_rate`.
- **Space Complexity:** $O(R \cdot C + U \cdot T)$ per step.

---

## 4. Bug Fix in `extinction_coordinator.py`

In `classify_incident_terminal_status` (`src/fireline/optimization/extinction_coordinator.py`), the `UNREACHABLE` check previously evaluated `usable_or_pipeline > 0` across *all* units, so when `U01`/`U03` were water-isolated on West Component 1 while reachable East Component 2 units `U02`/`U04` were in `COOLDOWN` or capacity-exhausted (`Step 30–33` in `WOODLAND_BASELINE`), `UNREACHABLE` shadowed `RESOURCE_LIMITED`.  
The fix inspects reachability per unit (`unreach_unit_ids` vs reachable pipeline/capacity) and ensures `UNREACHABLE` is returned only when **all** necessary tasks lack reachable units/access or zero reachable units are blocked by cooldown/capacity deficits—restoring accurate `RESOURCE_LIMITED` classification on `WOODLAND_BASELINE` Steps `30–33` while preserving `UNREACHABLE` when all units are water/terrain-blocked (`test_scenario_q_to_u_terminal_status_taxonomy`).

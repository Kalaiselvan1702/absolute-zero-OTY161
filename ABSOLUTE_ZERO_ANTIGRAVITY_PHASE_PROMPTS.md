# Team Absolute Zero — Antigravity Phase-by-Phase Development Prompts

**Product:** FIRELINE — Offline-first, geospatial wildfire digital-twin prototype with predictive containment and autonomous resource coordination.  
**Competition:** Ooty Hacks 2026 — Mission 01: The Fireline, plus the midnight add-on dataset/problem.

## Model setup in Antigravity

For Google AI Pro, configure **Settings → Models → Orchestrator Settings**:

- **Planner:** Gemini Neon — High
- **Executor:** Gemini Helium — High
- Use **Helium Medium** for routine docs, boilerplate, formatting and simple UI changes.
- Use **Gemini Carbon — High** as planner for the most difficult architecture/physics/optimisation reviews, then hand implementation to Helium High.
- Optional independent review: Claude Opus 5.5 (Thinking). Use it to critique a completed design or implementation, not as a second parallel author changing the same files.

Antigravity's official model documentation describes Orchestrator as a planner/executor workflow. Planner options include Gemini Neon, Gemini Carbon and Claude Opus 5.5; executor options include Gemini Helium, Gemini Hydrogen, Gemini Neon and Claude Sonnet 5.5. Helium is described as suited to focused execution and parallel subagent tasks. Model availability and quota depend on the account's current plan and usage limits.

## Rules to preserve in every phase

1. Do not generate the whole application in one step. Implement one verified vertical slice at a time.
2. Inspect the existing repository before changing it. Preserve working code.
3. Fixed competition grid: 64 × 64 cells, 100 m per cell, 10-minute simulation interval.
4. The core product must run offline. Internet may be used only for optional data acquisition or optional cloud AI features.
5. Keep data ingestion, physics, prediction, agent logic, optimisation, evaluation and UI separate.
6. Synthetic values must always be labelled synthetic. Never present them as measured Nilgiris data or model validation evidence.
7. Do not invent fuel properties, weather measurements, ignition labels, fire perimeters or performance results.
8. Use the provided dataset package's metadata and schema. The default development NPZ is synthetic; real Copernicus/WorldCover layers can replace applicable fields after the acquisition script runs.
9. All important decisions must have tests. Run tests after each phase and fix failures before proceeding.
10. Keep one source of truth for simulation state and configuration. Avoid duplicated formulas and hardcoded paths.
11. Never let an LLM invent numerical simulation values or directly dispatch firefighting units. Numerical engine and optimisation constraints remain authoritative.
12. At midnight, The Fog Descends is an add-on to The Fireline, supplied with an additional dataset. Extend the same product and preserve original Fireline functionality; do not create an unrelated second application.

---

# Phase 0 — Repository reconnaissance and engineering plan

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium Medium executor.  
**Mode:** Planning first. Do not implement features yet.

### Prompt

You are the lead software architect for Team Absolute Zero. We are building FIRELINE, an offline-first wildfire simulation and containment-intelligence platform for a hackathon.

First inspect the entire current workspace, including the supplied `absolute_zero_fireline_package` if it is present. Identify the operating system, Python versions, existing files, installed dependencies, dataset files and any existing implementation. Do not assume the repository is empty.

The required system must cover:
- data preprocessing and spatial-temporal integration;
- ignition-probability estimation and vulnerable-region identification;
- physics-informed wildfire propagation;
- multiple firefighting agents with movement constraints, capacity and cooldown;
- risk-aware resource allocation;
- an interactive simulation and resource-management interface;
- reproducible baseline-versus-optimised evaluation.

Fixed constraints: 64 × 64 grid, 100 m cells, 10-minute steps, software-only, offline-capable core.

The development package currently contains explicitly synthetic terrain, land-cover-like codes, fuel proxies, weather scenarios and test-unit records. Do not call these real observations. Read `data/metadata.json` before using them.

Produce:
1. repository inventory;
2. recommended module architecture;
3. data contracts and units;
4. dependency/environment recommendation for Windows;
5. phase-by-phase implementation plan;
6. critical technical risks and validation tests.

Do not write application code in this phase. Ask for approval only after providing the plan.

---

# Phase 1 — Environment, dataset inspection and reproducibility

**Model:** Gemini Helium Medium.  
**Escalate to:** Neon High if dependency or schema decisions are unclear.

### Prompt

Inspect the development dataset and scripts in `absolute_zero_fireline_package`.

1. Run `scripts/validate_dataset.py`.
2. Load `data/fireline_dev_64x64.npz`, `weather_timeseries.csv`, `firefighting_units.csv`, `scenarios.json` and `metadata.json`.
3. Produce a data dictionary, shape/dtype report, missing/non-finite-value report, class counts and range checks.
4. Verify that 64 × 64, 100 m, 10-minute and 72-step (12-hour) assumptions are represented consistently.
5. Verify that the land-cover codes follow the ESA WorldCover code vocabulary but are explicitly documented as synthetic.
6. Check that all synthetic weather, fuel-load, fuel-moisture, terrain and unit-capability values remain labelled synthetic.
7. Create a deterministic loader that returns a typed/canonical `FirelineDataset` object. Keep raw-file reading outside simulation modules.
8. Add unit tests for shape, dtype, units, nodata, coordinate bounds and invalid input rejection.

Do not train a model yet. Do not infer that synthetic fuel values are scientifically calibrated. Provide a concise report and run all tests.

---

# Phase 2 — Canonical data model and replaceable real-data adapters

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium High executor.  
**Scientific review:** Gemini Carbon High planner if raster alignment or CRS logic is complex.

### Prompt

Implement the canonical geospatial data contract and adapters for FIRELINE.

Requirements:
- Define a canonical 64 × 64 grid specification with CRS, affine transform, cell size, nodata policy and units.
- Create a `FirelineDataset` / `FirelineState` data model with explicit fields for elevation, slope, aspect, land-cover class, burnable mask, fuel-load estimate, fuel-moisture estimate, weather time series, ignitions and firefighting units.
- Separate measured/source-derived fields from estimated proxies and synthetic fields. Each layer must carry provenance, source date, units, resolution, resampling method and uncertainty/quality notes.
- Never silently substitute missing source data with synthetic values. Make fallback policies explicit and configurable.
- Add an adapter registry so future organiser data can be mapped into the canonical contract without editing the physics engine.
- Preserve original datasets and write processed copies to a separate directory.
- Support CSV, NPZ, GeoTIFF and JSON inputs where relevant.
- Validate CRS, bounds, dimensions, timestamps, units, nodata and categorical versus continuous resampling.

Use the bundled `scripts/download_public_layers.py` for Copernicus DEM and ESA WorldCover only after checking its configuration and source identifiers. It may require internet access and GDAL `/vsis3` support. If it fails, report the exact error; do not fabricate real layers.

Acceptance tests:
- synthetic package loads;
- invalid shape is rejected;
- missing or unknown units are flagged;
- categorical land cover uses nearest/mode resampling, not bilinear;
- continuous elevation uses bilinear/cubic resampling as appropriate;
- source provenance survives processing.

---

# Phase 3 — Fire-state model and baseline simulation kernel

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium High executor.

### Prompt

Build the first end-to-end wildfire simulation kernel for FIRELINE.

Implement:
- grid-cell states: NON_BURNABLE, UNBURNED, BURNING, BURNED;
- ignition-event processing with row, column, step and intensity;
- fuel availability and fuel consumption state;
- a deterministic 10-minute update loop;
- immutable/current-state and next-state separation so updates do not depend on row traversal order;
- simulation snapshots and event logs;
- configurable seed, simulation horizon and environmental forcing.

For this phase, implement a simple documented baseline propagation mechanism that is clearly labelled as a software baseline, not validated physical fire behaviour. Make the spread calculation replaceable by the physics model in Phase 4.

Do not implement UI yet. Include tests for ignition, non-burnable cells, state transitions, timestep behaviour, determinism and boundary conditions. Provide a tiny sample run with numeric outputs and explain each assumption.

---

# Phase 4 — Terrain- and weather-aware fire propagation

**Model:** Orchestrator — Gemini Carbon High planner + Gemini Helium High executor.  
**Optional independent critique:** Claude Opus 5.5 Thinking after implementation.

### Prompt

Implement the physics-informed wildfire propagation model for FIRELINE. First state which model formulation is supportable by the actual available input layers. Do not claim a full Rothermel implementation unless all required fuel-bed and environmental inputs are available and correctly represented.

Requirements:
- directional spread to eight neighbouring cells;
- cardinal distance 100 m and diagonal distance sqrt(2) × 100 m;
- wind speed and direction influence;
- slope/aspect influence;
- vegetation/fuel class, estimated fuel load and fuel moisture influence;
- non-burnable barriers;
- time-to-arrival / fire-front travel-time logic rather than a fixed one-cell-per-step rule;
- 10-minute discrete output snapshots with event-time handling;
- deterministic updates for a fixed seed and input state;
- configurable coefficients and documented units;
- sensitivity analysis over uncertain fuel and spread parameters.

If real fuel-bed parameters are unavailable, implement a reduced-order physics-informed model with explicit assumptions and parameter ranges. Separate physical inputs from tuned coefficients. Do not invent measured fuel data. Create tests for wind rotation, slope direction, moisture response, fuel absence, diagonal distance, time-step consistency and numerical stability.

Compare propagation under at least three controlled scenarios. Record burned area and arrival-time maps. Do not claim real-world accuracy from synthetic scenarios.

---

# Phase 5 — Ignition-risk prediction and vulnerable-region mapping

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium High executor.

### Prompt

Implement the predictive-intelligence component without conflating ignition probability with fire-spread simulation.

First inspect whether a valid labelled ignition dataset exists. The bundled development package does not contain historical real ignition labels. Do not train a classifier on invented labels and claim predictive accuracy.

Implement two modes:
1. `risk_baseline`: transparent risk score derived from available environmental features, clearly labelled heuristic;
2. `trained_model`: optional scikit-learn/XGBoost classifier enabled only when real, suitable ignition labels are supplied.

For a trained model:
- split by event/time/location to avoid leakage;
- handle class imbalance;
- report precision, recall, F1, PR-AUC, calibration and confusion matrix;
- persist feature names, training period, data provenance and model version;
- guard against feature-schema mismatch.

Vulnerability mapping should combine current fire state, projected arrival/exposure, fuel characteristics and available assets or protected zones. Keep the score definition transparent. Add tests for no-label mode, schema mismatch, spatial outputs and leakage-safe split strategy.

---

# Phase 6 — Firefighting agents, movement and suppression

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium High executor.  
**Escalate to Carbon High** for nontrivial multi-agent conflict or scheduling design.

### Prompt

Implement firefighting units as autonomous stateful agents in the existing FIRELINE simulator.

Each unit must contain:
- stable ID and grid position;
- movement speed and movement constraints;
- capacity and remaining capacity;
- suppression rate/effectiveness;
- cooldown duration and remaining cooldown;
- status: AVAILABLE, DISPATCHED, MOVING, SUPPRESSING, COOLDOWN, UNAVAILABLE;
- assigned target and route.

Requirements:
- grid pathfinding with 8-neighbour movement and diagonal costs;
- terrain/blocked-cell movement costs configurable separately from fire spread;
- no teleportation;
- capacity is consumed during suppression;
- suppression affects fire state through a documented numerical rule;
- cooldown and availability are enforced;
- agents must not duplicate assignments unless the policy explicitly allows coordinated support;
- all unit state changes are logged.

Implement a simple nearest-feasible-unit baseline policy first. Add tests for routing, obstacles, travel time, capacity exhaustion, cooldown, multiple targets, collision/conflict and deterministic replay.

---

# Phase 7 — Risk-aware resource optimisation and uncertainty scenarios

**Model:** Orchestrator — Gemini Carbon High planner + Gemini Helium High executor.

### Prompt

Implement a measurable resource-optimisation policy on top of the working simulator and agents.

First preserve the nearest-feasible-unit baseline. Then implement a rolling-horizon risk-aware dispatch policy that considers:
- predicted fire arrival time;
- vulnerability/priority of threatened cells or zones;
- expected avoidable burned area;
- travel time and path feasibility;
- unit capacity, suppression rate and cooldown;
- opportunity cost of assigning a unit to one target instead of another.

Use a transparent heuristic or constrained assignment/OR-Tools model. Do not introduce reinforcement learning unless there is a defensible training environment, enough time and a measurable benefit.

Add optional scenario-ensemble forecasts using controlled changes in wind, moisture and ignition. Call the result an empirical scenario-frequency or uncertainty map, not calibrated probability unless calibration has been performed.

Run baseline and optimised strategies with identical initial conditions, environment, random seed and horizon. Report burned area (ha), containment time (min), resource consumption and total distance (m). Define containment precisely and report non-containment within horizon rather than inventing a time. Add regression tests and ablation comparisons.

---

# Phase 8 — Digital-twin visualisation and application

**Model:** Gemini Helium Medium executor; use Orchestrator Neon Medium planner for a multi-file UI task.

### Prompt

Build the FIRELINE interactive digital-twin interface around the existing tested simulation engine. Do not put simulation logic inside UI callbacks.

The interface should provide:
1. geospatial forest grid with terrain/land-cover layers;
2. fire-state and fire-propagation timeline;
3. ignition-risk and vulnerability overlays;
4. multiple scenario controls;
5. firefighting unit positions, routes and state indicators;
6. baseline versus optimised comparison;
7. key metrics: burned hectares, containment minutes, resources consumed and travel distance;
8. decision explanation showing why a unit/zone was prioritised;
9. provenance and data-quality panel identifying synthetic, measured, derived and estimated values;
10. export of results and a reproducibility/configuration record.

Use Streamlit and Plotly unless the repository already has a sound alternative. Keep it offline-capable. Provide sensible empty/error states. Make every chart reflect actual engine outputs; do not hardcode demo metrics. Ensure a judge can replay the same scenario and obtain the same results.

---

# Phase 9 — Adaption AI integration (optional scoring opportunity)

**Model:** Orchestrator — Gemini Neon High planner + Gemini Helium Medium executor.  
**Do not run expensive jobs until the SDK, credit allocation and supported training task are verified.**

### Prompt

Inspect the current official Adaption SDK and the event's exact AI-credit instructions before implementation. Do not assume the service can fine-tune the numerical wildfire physics model.

Propose and, if feasible, implement a clearly bounded Fireline Tactical Intelligence Assistant that explains structured outputs from the deterministic simulation/optimisation engine.

Rules:
- The numerical simulation and dispatch optimiser remain authoritative.
- The language model receives compact structured state summaries, not uncontrolled raw raster dumps.
- Outputs use a validated JSON schema and cite the input fields used.
- The assistant may explain priorities, trade-offs, uncertainties and operational conflicts.
- It must not invent measurements or directly command/dispatch units.
- Core simulation must work offline if Adaption is unavailable.
- Record model/version, prompt, dataset provenance, evaluation examples and credit usage.

Before training, estimate job usage, verify whether the dataset meets documented minimums, and create a held-out evaluation set. If the remaining time/credits do not support a meaningful adaptation experiment, implement a deterministic explanation baseline and document the optional integration rather than wasting credits.

---

# Phase 10 — Evaluation, hardening and reproducible submission

**Model:** Orchestrator — Gemini Carbon High planner + Gemini Helium High executor.  
**Independent review:** Claude Opus 5.5 Thinking may audit the completed design without editing files.

### Prompt

Perform a competition-readiness audit of FIRELINE against the official Mission 01 problem statement.

Create a traceability matrix mapping every PS requirement to:
- implementation module;
- test case;
- evidence/output;
- known limitation.

Verify:
- 64 × 64 grid, 100 m cell, 10-minute interval;
- preprocessing and provenance;
- predictive ignition/vulnerability capability or documented data limitation;
- terrain/weather/fuel-aware propagation;
- agent movement, capacity and cooldown;
- resource optimisation;
- interactive visualisation;
- baseline versus optimised comparison with identical conditions;
- offline core operation;
- reproducible source code and documentation.

Run unit, integration, scenario and regression tests. Profile runtime. Test corrupted/missing/unknown data fields. Verify no synthetic values are reported as real observations. Verify dashboard metrics are computed, not hardcoded. Verify fixed-seed repeatability.

Produce a concise judge-facing technical report with architecture, methods, assumptions, validation results, measured results, limitations and exact run instructions. Do not exaggerate performance.

---

# Phase 11 — Midnight add-on integration

**Model:** Orchestrator — Gemini Carbon High planner + Gemini Helium High executor.  
**Use Claude Opus 5.5 Thinking for a second opinion only if time permits.**

### Prompt

The organisers have now released The Fog Descends add-on problem and its associated dataset. This is an ADD-ON to the original Fireline mission, not an unrelated second application and not merely a training/validation dataset for the original model.

First read the complete add-on statement and inspect every supplied file. Do not guess what the add-on requires.

Produce a delta analysis:
1. What new outcome/functionality is required?
2. What new data fields, schemas, units, spatial/temporal scales and constraints exist?
3. Which existing FIRELINE modules can be reused unchanged?
4. Which adapters, features, simulation events, model components, objectives or metrics must be extended?
5. What tests prove the new requirement?

Implement the smallest complete extension inside the existing product. Preserve all original Fireline requirements and regression tests. Add new data adapters and modules instead of hardcoding one-off file paths into core logic. Keep provenance and distinguish new measured data from derived/synthetic fields.

Run both:
- original Fireline end-to-end workflow;
- integrated Fireline + Fog Descends add-on workflow.

Report exactly which new requirements are satisfied, which remain incomplete, and measured evidence. Do not claim completion until tests pass.

---

## One-line operating rule

**Build the Fireline core first, make every boundary modular, and implement the midnight add-on as a verified extension of the same product.**

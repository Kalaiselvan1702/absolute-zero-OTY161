---
trigger: glob
description: Profiling, runtime/memory hygiene, caching, rollout efficiency, and serialization rules for FIRELINE backend simulation, optimization, API session, and benchmark code.
globs:
  - "src/fireline/api/sessions.py"
  - "src/fireline/api/server.py"
  - "src/fireline/optimization/evaluator.py"
  - "src/fireline/optimization/rolling_horizon.py"
  - "src/fireline/optimization/strategic.py"
  - "benchmarks/**/*.py"
---

# FIRELINE Performance & Resource Hygiene Rules

## Profile Before Optimizing
- Measure first using stdlib `cProfile`, `pstats`, and `tracemalloc` (see `.agents/skills/fireline-benchmark-profile/SKILL.md`).
- Separate cold startup, warm execution, and per-step costs; separate warm-up from measured repetitions in benchmarks.
- Report timing as descriptive evidence (median, min, max, sample count). Never add brittle machine-specific latency assertions to ordinary unit tests.

## Session, Boot & Serialization Efficiency
- Initial session creation (`POST /api/simulations`) must remain fast and deferred at Step 0 (`READY`). Never run full-horizon execution or multi-strategy comparison bundles synchronously during app boot or scenario switches.
- Advance frame serialization incrementally (`O(H)` total, not `O(H^2)` re-encoding of `0..k` every step).
- Reuse already-completed live `rolling_horizon` runs inside `_compute_comparison_bundle` only when `fallback_steps_count == 0`, deep-copying mutable containers (`frames`, `decision_trace`, `routes`, `agent_events`) so live session state and cached bundles never alias.
- Never run redundant counterfactual rollouts when a step short-circuits (e.g., zero burning fire or trivial single candidate).

## Memory & Cache Safety
- Bound every in-memory cache (`OrderedDict` LRU): `MAX_SESSIONS`, `MAX_COMPARISON_CACHE`, and `OpsAnalystService._cache`.
- Never evict a currently `RUNNING` session; fail cleanly if all slots are active.
- Clear session-scoped `comparison_cache` and strategic state on `reset_session()`.
- Return defensive copies from cached read endpoints so callers cannot mutate shared cache entries.

## Dependencies & Hardware Discipline
- Stay on CPU with existing repository dependencies (NumPy, SciPy, Pandas, stdlib).
- Do not introduce CUDA, PyTorch, Triton, mixed precision, Ray/Dask, or external web frameworks unless measured profiling demonstrates an actual blocker and the user approves.
- Never force vectorization of small arrays when it reduces readability or clarity without measured benefit.

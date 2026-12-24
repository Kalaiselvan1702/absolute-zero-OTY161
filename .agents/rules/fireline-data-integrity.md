---
trigger: glob
description: Provenance, causal replay, truth isolation, schema validation, and data-quality constraints for FIRELINE ingestion, terrain, weather, BLACKOUT, and analyst context modules.
globs:
  - "src/fireline/data/**/*.py"
  - "src/fireline/contracts/**/*.py"
  - "src/fireline/api/catalogue.py"
  - "src/fireline/api/blackout_service.py"
  - "src/fireline/analyst/**/*.py"
  - "src/fireline/prediction/blackout_*.py"
---

# FIRELINE Data Integrity & Causality Rules

## Provenance & Missing Values
- Preserve layer provenance (`SYNTHETIC`, `REAL_PUBLIC`, `ESTIMATED`, `UNKNOWN`) end-to-end. Never relabel synthetic or estimated fuel/weather inputs as real observations.
- Never silently replace missing values, NaN/Inf, or `-999` sentinels with zero or clip invalid sensor readings; report data-quality findings explicitly.
- Permanent water (`landcover_code == 80`) and explicit non-burnable masks must never become burnable (`burnable_mask == 0`).

## BLACKOUT Strict Causality
- Every thermal and weather packet used at checkpoint `t` must satisfy `0 <= event_step <= available_step <= t`.
- Preserve packet ID validation, exact duplicate handling, conflicting-payload rejection, deterministic ordering, and reproducible snapshot hashes.
- Do not mix `weather.csv` (unaligned) or `historical_transitions.csv` (model development) into strict causal checkpoint replay.
- `max_packet_available_step` must be computed from actual eligible packets, not hardcoded to `checkpoint_step`.

## Truth & Secret Isolation
- `calibration_truth.csv` and blind scenario labels are strictly evaluation-only. Never retain them on live service state, expose them via HTTP endpoints/query params/errors/exports, or ship them in `frontend/`.
- Validate forbidden truth keys recursively across nested dicts and lists (cycle-safe) before returning BLACKOUT snapshots or building `OpsAnalyst` contexts.
- Validate `scenario_id`, `checkpoint_step`, `question`, and `selected_cell` before invoking `snapshot_provider` in `OpsAnalystService.analyze`.
- Sanitize all API errors, health payloads, and logs so local Windows/POSIX filesystem paths, API keys, and bearer tokens never leak.

## API Hygiene
- Reject non-RFC-8259 JSON constants (`NaN`, `Infinity`, `-Infinity`), non-boolean flags passed as strings (e.g., `"false"`), and `bool` values passed as integer parameters.
- Enforce `Host`-header allowlisting and origin-gated CORS headers on local HTTP endpoints.

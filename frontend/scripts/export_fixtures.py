"""Offline read-only exporter: runs the existing Python FIRELINE engine and writes
compact JSON simulation snapshots, terrain layers, agent routes, Phase 7.2
candidate rankings, prediction proxies, and provenance/anomaly metadata into
frontend/public/fixtures/.

This script MUST NOT modify any file outside frontend/.
All underlying dev dataset inputs are synthetic and are explicitly tagged as such.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label

import fireline
from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    MovementConstraints,
    NearestFeasibleDispatchPolicy,
    PhysicsInformedSpreadModel,
    SimulationConfig,
    build_traversability_grid,
    capture_simulation_checkpoint,
    compute_heuristic_ignition_risk,
    compute_vulnerability,
    continue_simulation_from_checkpoint,
    find_shortest_path,
    load_dev_dataset,
    run_simulation,
    validate_dataset,
)
from fireline.agents import DispatchDecision, DispatchPlan
from fireline.optimization import (
    CandidateGenConfig,
    EvaluationConfig,
    evaluate_candidates,
    generate_candidate_plans,
    rank_evaluated_candidates,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "public" / "fixtures"
SCENARIOS_DIR = OUT_DIR / "scenarios"

EXPORT_SCENARIOS = [
    {
        "scenario_id": "S01_SINGLE_IGNITION",
        "display_name": "S01 · Single Central Ignition",
        "short_name": "S01 Central",
        "description": "Single central ignition under evolving regional weather.",
        "fuel_moisture_multiplier": 1.0,
        "checkpoint_step": 12,
        "is_demo_variant": False,
        "raw_anomaly": None,
    },
    {
        "scenario_id": "S02_WIND_SHIFT",
        "display_name": "S02 · Wind Shift (Step 24)",
        "short_name": "S02 Wind Shift",
        "description": "Single ignition with regional wind direction shifting sharply after step 24.",
        "fuel_moisture_multiplier": 1.0,
        "checkpoint_step": 12,
        "is_demo_variant": False,
        "raw_anomaly": None,
    },
    {
        "scenario_id": "S03_DRY_FUEL",
        "display_name": "S03 · Dry Fuel Sensitivity (×0.70)",
        "short_name": "S03 Dry Fuel",
        "description": "Drier-fuel sensitivity case with configured moisture multiplier 0.70. In the raw synthetic dev grid, ignition (40,20) burns out before propagating.",
        "fuel_moisture_multiplier": 0.7,
        "checkpoint_step": 0,
        "is_demo_variant": False,
        "raw_anomaly": None,
    },
    {
        "scenario_id": "S04_MULTI_IGNITION_CORRECTED_DEMO",
        "display_name": "S04 · Multi-Ignition (Corrected Demo)",
        "short_name": "S04 Multi-Ign",
        "description": "Two staggered ignitions exercising multi-agent coordination across the water corridor. Uses the repository's documented corrected demo variant.",
        "fuel_moisture_multiplier": 1.0,
        "checkpoint_step": 12,
        "is_demo_variant": True,
        "raw_anomaly": {
            "raw_scenario_id": "S04_MULTI_IGNITION",
            "finding_code": "SCENARIO_IGNITION_NON_BURNABLE",
            "raw_cell": [20, 18],
            "landcover_code": 80,
            "policy": "STRICT_REJECT",
            "note": "Raw S04_MULTI_IGNITION ignition[0] at (20, 18) lies on permanent water (code=80). Under default IgnitionPolicy.STRICT_REJECT it is rejected; this demo uses the backend's separate S04_MULTI_IGNITION_CORRECTED_DEMO variant without altering data/scenarios.json.",
        },
    },
]


def _round_num(val: Any, digits: int = 3) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def _rle_encode_u8(arr: np.ndarray) -> list[int]:
    """Run-length encode a flattened 2D uint8/int8 array as [value, count, ...]."""
    flat = np.asarray(arr).reshape(-1).astype(int)
    if flat.size == 0:
        return []
    out: list[int] = []
    cur = int(flat[0])
    cnt = 1
    for v in flat[1:]:
        iv = int(v)
        if iv == cur:
            cnt += 1
        else:
            out.append(cur)
            out.append(cnt)
            cur = iv
            cnt = 1
    out.append(cur)
    out.append(cnt)
    return out


def _flatten_grid_rounded(arr: np.ndarray, digits: int = 2) -> list[float | None]:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    out: list[float | None] = []
    for v in flat:
        out.append(round(float(v), digits) if math.isfinite(v) else None)
    return out


def _serialize_unit_snapshot(u: dict[str, Any]) -> dict[str, Any]:
    target = u.get("assigned_target")
    return {
        "unit_id": u["unit_id"],
        "row": int(u["row"]),
        "col": int(u["col"]),
        "status": u["status"],
        "remaining_capacity_units": round(float(u["remaining_capacity_units"]), 2),
        "total_capacity_units": round(float(u["total_capacity_units"]), 2),
        "remaining_cooldown_minutes": round(float(u["remaining_cooldown_minutes"]), 2),
        "fire_cell": target["fire_cell"] if target else None,
        "engagement_cell": target["engagement_cell"] if target else None,
        "accumulated_travel_distance_m": round(float(u["accumulated_travel_distance_m"]), 1),
        "accumulated_suppression_effort_units": round(float(u["accumulated_suppression_effort_units"]), 2),
        "targets_suppressed_count": int(u["targets_suppressed_count"]),
    }


def _compute_route_waypoints(
    dataset: Any,
    trav: Any,
    start: tuple[int, int],
    goal: tuple[int, int],
    speed_m_s: float,
) -> list[list[int]]:
    if start == goal:
        return [[start[0], start[1]]]
    try:
        route = find_shortest_path(
            start, goal, trav, dataset.grid, travel_speed_m_s=speed_m_s
        )
        if route is None or not route.waypoints:
            return []
        return [[int(r), int(c)] for r, c in route.waypoints]
    except Exception:
        return []


def _extract_routes_for_run(
    dataset: Any,
    res: Any,
    unit_speeds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Build per-unit route overlays from genuine engine ROUTE_CALCULATED / ASSIGNMENT_CREATED events."""
    # Map step -> routes active for each unit using real traversability pathfinding
    last_calc: dict[str, dict[str, Any]] = {}
    routes_by_unit: dict[str, dict[str, Any]] = {}
    trav = build_traversability_grid(dataset, unit_constraints=MovementConstraints())
    for ev in res.agent_events:
        if ev.event_type.value == "ROUTE_CALCULATED":
            pos = tuple(int(x) for x in ev.position)
            eng = tuple(int(x) for x in ev.engagement_cell) if ev.engagement_cell else None
            fc = tuple(int(x) for x in ev.target_cell) if ev.target_cell else None
            if eng is None:
                continue
            wps = _compute_route_waypoints(
                dataset, trav, pos, eng, unit_speeds.get(ev.unit_id, 3.5)
            )
            last_calc[ev.unit_id] = {
                "unit_id": ev.unit_id,
                "start_step": int(ev.step),
                "from_cell": [pos[0], pos[1]],
                "engagement_cell": [eng[0], eng[1]],
                "fire_cell": [fc[0], fc[1]] if fc else None,
                "total_distance_m": round(float(ev.metadata.get("total_distance_m", 0.0)), 1),
                "estimated_travel_minutes": round(
                    float(ev.metadata.get("estimated_travel_minutes", 0.0)), 1
                ),
                "waypoints": wps,
            }
            # Store the first (or latest) route keyed by unit + step
            key = f"{ev.unit_id}@{int(ev.step)}"
            routes_by_unit[key] = last_calc[ev.unit_id]
    return routes_by_unit


def _serialize_frames(
    snapshots: list[Any],
    *,
    cell_area_ha: float = 1.0,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for snap in snapshots:
        frames.append(
            {
                "step": int(snap.step),
                "elapsed_minutes": int(snap.elapsed_minutes),
                "cell_state_rle": _rle_encode_u8(snap.cell_state),
                "burning_cells": int(snap.burning_count),
                "burned_cells": int(snap.burned_count),
                "suppressed_cells": int(snap.suppressed_count),
                "unburned_cells": int(snap.unburned_count),
                "non_burnable_cells": int(snap.non_burnable_count),
                "affected_area_ha": round(
                    float(snap.burning_count + snap.burned_count + snap.suppressed_count)
                    * cell_area_ha,
                    2,
                ),
                "burned_area_ha": round(float(snap.simulated_burned_area_ha), 2),
                "suppressed_area_ha": round(float(snap.simulated_suppressed_area_ha), 2),
                "fuel_consumed_kg": round(float(snap.fuel_consumed_mass_kg), 1),
                "fuel_remaining_kg": round(float(snap.fuel_remaining_mass_kg), 1),
                "units": [_serialize_unit_snapshot(u) for u in (snap.unit_snapshots or ())],
            }
        )
    return frames


def _serialize_run(
    run_id: str,
    label_text: str,
    policy_name: str,
    res: Any,
    dataset: Any,
    unit_speeds: dict[str, float],
    *,
    description: str = "",
) -> dict[str, Any]:
    frames = _serialize_frames(res.snapshots, cell_area_ha=dataset.grid.cell_area_ha)
    key_events: list[dict[str, Any]] = []
    for ev in res.agent_events:
        if ev.event_type.value in (
            "ASSIGNMENT_CREATED",
            "AGENT_ARRIVED",
            "SUPPRESSION_STARTED",
            "TARGET_SUPPRESSED",
            "COOLDOWN_STARTED",
        ):
            key_events.append(
                {
                    "step": int(ev.step),
                    "elapsed_minutes": round(float(ev.elapsed_minutes), 1),
                    "type": ev.event_type.value,
                    "unit_id": ev.unit_id,
                    "position": [int(x) for x in ev.position] if ev.position else None,
                    "target_cell": [int(x) for x in ev.target_cell] if ev.target_cell else None,
                    "engagement_cell": [int(x) for x in ev.engagement_cell]
                    if ev.engagement_cell
                    else None,
                    "reason": ev.reason or "",
                }
            )
    routes = _extract_routes_for_run(dataset, res, unit_speeds)
    return {
        "run_id": run_id,
        "label": label_text,
        "policy_name": policy_name,
        "description": description,
        "simulation_id": res.simulation_id,
        "spread_model_name": res.spread_model_name,
        "agents_enabled": bool(res.agents_enabled),
        "source": "PYTHON_ENGINE_EXPORT",
        "completion_reason": res.metrics.completion_reason.value,
        "steps_executed": int(res.metrics.steps_executed),
        "final_metrics": {
            "burning_cells": int(res.metrics.burning_cells),
            "burned_cells": int(res.metrics.burned_cells),
            "suppressed_cells": int(res.metrics.suppressed_cells),
            "total_affected_cells": int(res.metrics.total_affected_cells),
            "burned_area_ha": round(float(res.metrics.simulated_burned_area_ha), 2),
            "suppressed_area_ha": round(float(res.metrics.simulated_suppressed_area_ha), 2),
            "suppression_capacity_consumed_units": round(
                float(res.metrics.suppression_capacity_consumed_units), 2
            ),
            "targets_suppressed_count": int(res.metrics.targets_suppressed_count),
            "fuel_consumed_mass_kg_informational": round(
                float(res.metrics.fuel_consumed_mass_kg), 1
            ),
            "fuel_mass_within_tolerance": bool(res.metrics.fuel_mass_within_tolerance),
            "fuel_mass_conservation_error_kg": round(
                float(res.metrics.fuel_mass_conservation_error_kg), 6
            ),
        },
        "routes": routes,
        "agent_events": key_events[:120],
        "frames": frames,
    }


def _export_terrain_and_meta(dataset: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    g = dataset.grid
    lc = dataset.layers["landcover_code"].data
    non_water = lc != 80
    comp_labels, n_comp = label(non_water, structure=np.ones((3, 3), dtype=int))
    # Map components to West (1) / East (2) based on mean col
    comp_means: list[tuple[float, int]] = []
    for cid in range(1, n_comp + 1):
        cols = np.nonzero(comp_labels == cid)[1]
        comp_means.append((float(cols.mean()), cid))
    comp_means.sort()
    partition_grid = np.zeros_like(comp_labels, dtype=np.uint8)
    partition_stats: dict[str, Any] = {}
    names = ["WEST", "EAST"]
    for idx, (_, cid) in enumerate(comp_means):
        code = idx + 1
        mask = comp_labels == cid
        partition_grid[mask] = code
        name = names[idx] if idx < len(names) else f"COMP_{code}"
        partition_stats[name] = {
            "code": code,
            "cell_count": int(mask.sum()),
            "units": [
                u.unit_id
                for u in dataset.units
                if int(partition_grid[u.row, u.col]) == code
            ],
        }

    # Real Python prediction layers (heuristic ignition risk & environmental vulnerability proxy)
    risk0 = compute_heuristic_ignition_risk(dataset, step=0)
    # Run S01 hold to compute scenario-conditional vulnerability proxy layer
    s01_hold = run_simulation(
        dataset,
        scenario="S01_SINGLE_IGNITION",
        config=SimulationConfig(
            horizon_steps=72, snapshot_interval=1, allow_demonstration_scenarios=True, enable_agents=False
        ),
        spread_model=PhysicsInformedSpreadModel(),
    )
    vuln_s01 = compute_vulnerability(dataset, s01_hold)

    # Layer provenance table
    layer_provenance: list[dict[str, Any]] = []
    for lname in [
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "landcover_code",
        "fuel_load_kg_m2",
        "fuel_moisture_pct",
        "canopy_cover_fraction",
        "burnable_mask",
    ]:
        lyr = dataset.layers[lname]
        p = lyr.provenance
        layer_provenance.append(
            {
                "name": lname,
                "kind": p.kind.value,
                "source_name": p.source_name,
                "units": p.units,
                "native_resolution": p.native_resolution or "100 m (synthetic grid)",
                "nodata_pct": _round_num(p.nodata_pct, 2),
                "coverage_pct": _round_num(p.coverage_pct, 2),
                "limitations": p.limitations or "Synthetic development layer — not real Ooty/Nilgiris observation.",
            }
        )

    # Add prediction & weather/unit/asset provenance rows honestly
    layer_provenance.extend(
        [
            {
                "name": "weather_timeseries (72 steps)",
                "kind": "SYNTHETIC",
                "source_name": "weather_timeseries.csv",
                "units": "°C, %, m/s, deg FROM, mm/10min",
                "native_resolution": "Domain-uniform (10 min interval)",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Deterministic synthetic regional weather series; not ERA5-Land or local station data.",
            },
            {
                "name": "firefighting_units (U01–U04)",
                "kind": "SYNTHETIC",
                "source_name": "firefighting_units.csv",
                "units": "m/s, capacity units, min",
                "native_resolution": "Point locations on 64×64 grid",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Fictional test-unit capabilities; not real fleet specifications.",
            },
            {
                "name": "ignition_risk_score (baseline)",
                "kind": "DERIVED",
                "source_name": "compute_heuristic_ignition_risk",
                "units": "Index 0–100 (NOT probability)",
                "native_resolution": "100 m grid",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": risk0.output_semantics,
            },
            {
                "name": "protected_assets_catalogue",
                "kind": "UNKNOWN",
                "source_name": "UNAVAILABLE",
                "units": "N/A",
                "native_resolution": "Unavailable",
                "nodata_pct": 100.0,
                "coverage_pct": 0.0,
                "limitations": "ASSET_EXPOSURE_DATA_UNAVAILABLE — Tier 1 asset exposure is honestly disabled in ranking; never fabricated as zero.",
            },
            {
                "name": "real_world_dem_worldcover_window",
                "kind": "MEASURED",
                "source_name": "Copernicus DEM GLO-30 + ESA WorldCover 2021 (staged in data/raw/real/)",
                "units": "m / ESA class code",
                "native_resolution": "30 m / 10 m aligned to 100 m",
                "nodata_pct": None,
                "coverage_pct": None,
                "limitations": "Staged offline in repository data/processed/real/; not yet paired with real fuel, moisture, weather, or fire-perimeter truth. Active dev simulation runs on synthetic dev dataset.",
            },
        ]
    )

    findings = [
        {
            "code": f.code,
            "severity": f.severity.value,
            "component": f.component,
            "message": f.message,
        }
        for f in validate_dataset(dataset)
    ]

    weather_steps = [
        {
            "step": int(w.step),
            "elapsed_minutes": int(w.elapsed_minutes),
            "temperature_c": round(float(w.temperature_c), 2),
            "relative_humidity_pct": round(float(w.relative_humidity_pct), 2),
            "wind_speed_m_s": round(float(w.wind_speed_m_s), 2),
            "wind_direction_from_deg": round(float(w.wind_direction_from_deg), 1),
            "wind_direction_to_deg": round(float(w.wind_direction_to_deg), 1),
            "wind_drow": round(float(w.wind_grid_vector[0]), 4),
            "wind_dcol": round(float(w.wind_grid_vector[1]), 4),
            "precipitation_mm_per_10min": round(float(w.precipitation_mm_per_10min), 2),
        }
        for w in (dataset.weather.get_step(i) for i in range(int(dataset.grid.horizon_steps)))
    ]

    units = [
        {
            "unit_id": u.unit_id,
            "row": int(u.row),
            "col": int(u.col),
            "travel_speed_m_s": float(u.travel_speed_m_s),
            "suppression_capacity_units": float(u.suppression_capacity_units),
            "suppression_rate_units_per_min": float(u.suppression_rate_units_per_min),
            "cooldown_minutes": float(u.cooldown_minutes),
            "initial_status": u.initial_status.value,
            "partition": "WEST" if int(partition_grid[u.row, u.col]) == 1 else "EAST",
            "starts_on_non_burnable": bool(dataset.burnable_mask.data[u.row, u.col] == 0),
            "landcover_code": int(lc[u.row, u.col]),
            "operating_profile_provenance": u.operating_profile_provenance,
        }
        for u in dataset.units
    ]

    eff_fuel = dataset.effective_fuel_load()
    terrain_payload = {
        "source": "PYTHON_ENGINE_EXPORT",
        "dataset_name": dataset.dataset_name,
        "dataset_status": dataset.dataset_status,
        "provenance_kind": "SYNTHETIC",
        "grid": {
            "rows": int(g.rows),
            "cols": int(g.cols),
            "cell_size_m": float(g.cell_size_m),
            "cell_area_ha": float(g.cell_area_ha),
            "step_minutes": int(g.step_minutes),
            "horizon_steps": int(g.horizon_steps),
            "crs": g.crs,
            "anchor_lat": 11.41,
            "anchor_lon": 76.695,
            "extent_lonlat": {
                "west": 76.66551067655911,
                "south": 11.381240130321867,
                "east": 76.72449525494487,
                "north": 11.438756003262062,
            },
        },
        "layers": {
            "elevation_m": _flatten_grid_rounded(dataset.layers["elevation_m"].data, 1),
            "slope_deg": _flatten_grid_rounded(dataset.layers["slope_deg"].data, 1),
            "landcover_code": _rle_encode_u8(lc),
            "burnable_mask": _rle_encode_u8(dataset.burnable_mask.data),
            "partition_mask": _rle_encode_u8(partition_grid),
            "effective_fuel_load_kg_m2": _flatten_grid_rounded(eff_fuel, 2),
            "fuel_moisture_pct": _flatten_grid_rounded(dataset.layers["fuel_moisture_pct"].data, 1),
            "heuristic_ignition_risk_score": _flatten_grid_rounded(risk0.ignition_risk_score, 1),
            "risk_category": _rle_encode_u8(risk0.risk_category + 1),  # shifted +1 so >=0 for RLE
            "vulnerability_score_s01_proxy": _flatten_grid_rounded(vuln_s01.vulnerability_score, 3),
        },
        "landcover_labels": {
            "10": "Tree cover",
            "20": "Shrubland",
            "30": "Grassland",
            "40": "Cropland",
            "50": "Built-up",
            "60": "Bare / sparse",
            "80": "Permanent water",
        },
        "partition_stats": partition_stats,
        "risk_semantics": risk0.output_semantics,
        "risk_active_weights": {k: round(float(v), 4) for k, v in risk0.active_weights.items()},
        "risk_missing_features": dict(risk0.capability_report.missing_features),
        "vulnerability_semantics": vuln_s01.output_semantics,
        "weather": weather_steps,
        "units": units,
        "layer_provenance": layer_provenance,
        "validation_findings": findings,
    }

    meta_summary = {
        "fireline_version": fireline.__version__,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "frontend/scripts/export_fixtures.py (read-only Python invocation)",
        "dataset_status": dataset.dataset_status,
        "grid_shape": [int(g.rows), int(g.cols)],
        "cell_size_m": float(g.cell_size_m),
        "horizon_steps": int(g.horizon_steps),
        "step_minutes": int(g.step_minutes),
        "total_area_ha": float(g.rows * g.cols * g.cell_area_ha),
        "non_claims": [
            "No calibrated Ooty/Nilgiris wildfire accuracy claim.",
            "No operational field-readiness or certification claim (operational_certification = False).",
            "No global multi-step optimality claim (Phase 7.2 evaluates bounded first-step candidates).",
            "Phase 7.3 rolling-horizon optimization is NOT implemented.",
            "Heuristic ignition risk (0–100) is NOT a calibrated probability.",
            "Asset exposure is honestly UNAVAILABLE (never zeroed); fuel mass is informational only.",
            "No lives-saved or monetary damage-prevented claims.",
        ],
    }
    return terrain_payload, meta_summary


def _export_scenario(dataset: Any, spec: dict[str, Any], unit_speeds: dict[str, float]) -> dict[str, Any]:
    sid = spec["scenario_id"]
    mult = float(spec["fuel_moisture_multiplier"])
    cp_step = int(spec["checkpoint_step"])
    scen_obj = (
        dataset.demonstration_scenarios[sid]
        if spec["is_demo_variant"]
        else dataset.scenarios[sid]
    )
    ignitions_meta = [
        {
            "row": int(ig.row),
            "col": int(ig.col),
            "step": int(ig.step),
            "intensity": float(ig.intensity),
        }
        for ig in scen_obj.ignitions
    ]

    # 1. Baseline full run: HoldIdleDispatchPolicy (no new dispatch)
    res_hold = run_simulation(
        dataset,
        scenario=sid,
        config=SimulationConfig(
            horizon_steps=72,
            snapshot_interval=1,
            allow_demonstration_scenarios=True,
            enable_agents=True,
        ),
        spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=mult),
        dispatch_policy=HoldIdleDispatchPolicy(),
    )

    # 2. Immediate NearestFeasibleDispatchPolicy baseline
    res_nearest = run_simulation(
        dataset,
        scenario=sid,
        config=SimulationConfig(
            horizon_steps=72,
            snapshot_interval=1,
            allow_demonstration_scenarios=True,
            enable_agents=True,
        ),
        spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=mult),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )

    runs = [
        _serialize_run(
            "no_new_dispatch",
            "No New Dispatch (Baseline Hold)",
            "HoldIdleDispatchPolicy",
            res_hold,
            dataset,
            unit_speeds,
            description="All units remain held idle at base to establish unmitigated spread.",
        ),
        _serialize_run(
            "nearest_feasible",
            "Immediate Nearest Feasible",
            "NearestFeasibleDispatchPolicy",
            res_nearest,
            dataset,
            unit_speeds,
            description="Dispatches nearest reachable unit at step 0 using min-ETA routing.",
        ),
    ]

    # 3. Genuine Phase 7.2 candidate generation -> evaluation -> ranking at checkpoint
    opt_payload: dict[str, Any] | None = None
    if cp_step > 0:
        try:
            cp = capture_simulation_checkpoint(
                dataset,
                at_step=cp_step,
                boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
                scenario=sid,
                config=SimulationConfig(
                    horizon_steps=72,
                    snapshot_interval=1,
                    allow_demonstration_scenarios=True,
                    enable_agents=True,
                ),
                spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=mult),
                dispatch_policy=HoldIdleDispatchPolicy(),
                enable_agents=True,
            )
            cgen = generate_candidate_plans(cp, dataset, config=CandidateGenConfig(max_candidates=6))
            ev = evaluate_candidates(cp, dataset, cgen, config=EvaluationConfig(rollout_horizon_steps=12))
            rk = rank_evaluated_candidates(ev)

            cand_by_id = {c.candidate_id: c for c in cgen.candidates}
            trav = build_traversability_grid(dataset, unit_constraints=MovementConstraints())
            unit_pos_at_cp = {
                uid: (int(st.row), int(st.col)) for uid, st in cp.agent_states.items()
            } if hasattr(cp, "agent_states") and cp.agent_states else {
                u.unit_id: (int(u.row), int(u.col)) for u in dataset.units
            }

            ranked_out: list[dict[str, Any]] = []
            for rc in rk.ranked_candidates:
                c = cand_by_id[rc.candidate_id]
                ss = rc.statistical_summary
                bc = rc.baseline_comparison
                assignments_out: list[dict[str, Any]] = []
                for dec in c.dispatch_plan.decisions:
                    start = unit_pos_at_cp.get(dec.unit_id, (0, 0))
                    tgt = getattr(dec, "target", None)
                    eng = (
                        (int(tgt.engagement_row), int(tgt.engagement_col))
                        if tgt is not None
                        else None
                    )
                    fc = (
                        (int(tgt.fire_row), int(tgt.fire_col))
                        if tgt is not None
                        else None
                    )
                    rt = getattr(dec, "route", None)
                    if rt is not None and getattr(rt, "waypoints", None):
                        wps = [[int(r), int(c)] for r, c in rt.waypoints]
                    elif eng is not None:
                        wps = _compute_route_waypoints(
                            dataset, trav, start, eng, unit_speeds.get(dec.unit_id, 3.5)
                        )
                    else:
                        wps = []
                    assignments_out.append(
                        {
                            "unit_id": dec.unit_id,
                            "from_cell": [start[0], start[1]],
                            "fire_cell": [fc[0], fc[1]] if fc else None,
                            "engagement_cell": [eng[0], eng[1]] if eng else None,
                            "reason": getattr(dec, "reason", ""),
                            "waypoints": wps,
                        }
                    )
                # Build readable label
                roles = list(rc.mandatory_anchor_roles)
                if "no_new_dispatch" in roles:
                    label_text = "Hold Idle (Anchor)"
                elif "nearest_feasible" in roles:
                    label_text = "Nearest Feasible (Anchor)"
                else:
                    label_text = f"{rc.category.value.replace('_', ' ').title()} #{rc.objective_rank}"

                ranked_out.append(
                    {
                        "candidate_id": rc.candidate_id,
                        "label": label_text,
                        "category": rc.category.value,
                        "secondary_categories": [sc.value for sc in rc.secondary_categories],
                        "is_mandatory_anchor": bool(rc.is_mandatory_anchor),
                        "mandatory_anchor_roles": roles,
                        "objective_rank": int(rc.objective_rank),
                        "dense_objective_rank": int(rc.dense_objective_rank),
                        "is_official_winner": rc.candidate_id == rk.official_winner_candidate_id,
                        "tied_with_candidate_ids": list(rc.tied_with_candidate_ids),
                        "deciding_tier_name": bc.empirical_deciding_tier_name if bc else None,
                        "deciding_metric_name": bc.empirical_deciding_metric_name if bc else None,
                        "empirical_relation": bc.empirical_relation.value if bc else None,
                        "metrics": {
                            "new_exposed_criticality_sum": _round_num(
                                ss.new_exposed_criticality_sum.mean if ss.new_exposed_criticality_sum else None, 3
                            ),
                            "new_exposed_assets_count": _round_num(
                                ss.new_exposed_assets_count.mean if ss.new_exposed_assets_count else None, 3
                            ),
                            "new_ignited_area_ha": _round_num(ss.new_ignited_area_ha.mean, 2),
                            "non_containment_rate": _round_num(ss.containment.non_containment_rate, 3),
                            "containment_rate": _round_num(ss.containment.containment_rate, 3),
                            "containment_time_minutes": _round_num(
                                ss.containment.unconditional_containment_time_mean_minutes, 1
                            ),
                            "final_active_burning_area_ha": _round_num(ss.final_active_burning_area_ha.mean, 2),
                            "capacity_consumed_units": _round_num(
                                ss.capacity_consumed_units.mean if ss.capacity_consumed_units else None, 2
                            ),
                            "travel_distance_m": _round_num(
                                ss.travel_distance_m.mean if ss.travel_distance_m else None, 1
                            ),
                            "fuel_consumed_mass_kg_informational": _round_num(
                                ss.informational_fuel_consumed_mass_kg.mean
                                if ss.informational_fuel_consumed_mass_kg
                                else None,
                                1,
                            ),
                        },
                        "assignments": assignments_out,
                    }
                )

            # Also produce a playable counterfactual rollout continuing from step cp_step with active dispatch!
            try:
                cp_post = capture_simulation_checkpoint(
                    dataset,
                    at_step=cp_step,
                    boundary=CheckpointBoundary.POST_STEP,
                    scenario=sid,
                    config=SimulationConfig(
                        horizon_steps=72,
                        snapshot_interval=1,
                        allow_demonstration_scenarios=True,
                        enable_agents=True,
                    ),
                    spread_model=PhysicsInformedSpreadModel(fuel_moisture_multiplier=mult),
                    dispatch_policy=HoldIdleDispatchPolicy(),
                    enable_agents=True,
                )
                cont_res = continue_simulation_from_checkpoint(
                    cp_post,
                    dataset,
                    override_dispatch_policy=NearestFeasibleDispatchPolicy(),
                )
                if getattr(cont_res, "snapshots", None):
                    prefix_frames = _serialize_frames(
                        res_hold.snapshots[:cp_step], cell_area_ha=dataset.grid.cell_area_ha
                    )
                    cont_frames = _serialize_frames(
                        cont_res.snapshots, cell_area_ha=dataset.grid.cell_area_ha
                    )
                    stitched = prefix_frames + [
                        f for f in cont_frames if f["step"] >= cp_step
                    ]
                    last_f = stitched[-1]
                    cont_routes = _extract_routes_for_run(dataset, cont_res, unit_speeds)
                    cont_events = [
                        {
                            "step": int(ev.step),
                            "elapsed_minutes": round(float(ev.elapsed_minutes), 1),
                            "type": ev.event_type.value,
                            "unit_id": ev.unit_id,
                            "position": [int(x) for x in ev.position] if ev.position else None,
                            "target_cell": [int(x) for x in ev.target_cell] if ev.target_cell else None,
                            "engagement_cell": [int(x) for x in ev.engagement_cell]
                            if ev.engagement_cell
                            else None,
                            "reason": ev.reason or "",
                        }
                        for ev in cont_res.agent_events
                        if ev.event_type.value in (
                            "ASSIGNMENT_CREATED",
                            "AGENT_ARRIVED",
                            "SUPPRESSION_STARTED",
                            "TARGET_SUPPRESSED",
                            "COOLDOWN_STARTED",
                        )
                    ][:120]
                    runs.append(
                        {
                            "run_id": "dispatch_from_checkpoint",
                            "label": f"Delayed Dispatch @ Step {cp_step} (Active Suppression)",
                            "policy_name": f"HoldIdle[0..{cp_step-1}] -> NearestFeasibleDispatchPolicy[{cp_step}..]",
                            "description": f"Fire spreads uncontrolled until step {cp_step} (120 min), then firefighting units deploy across the terrain, route around the water corridor, and actively suppress the fire front.",
                            "simulation_id": cont_res.simulation_id,
                            "spread_model_name": res_hold.spread_model_name,
                            "agents_enabled": True,
                            "source": "PYTHON_ENGINE_EXPORT",
                            "completion_reason": cont_res.metrics.completion_reason.value,
                            "steps_executed": int(last_f["step"]),
                            "dispatch_checkpoint_step": cp_step,
                            "final_metrics": {
                                "burning_cells": int(last_f["burning_cells"]),
                                "burned_cells": int(last_f["burned_cells"]),
                                "suppressed_cells": int(last_f["suppressed_cells"]),
                                "total_affected_cells": int(
                                    last_f["burning_cells"]
                                    + last_f["burned_cells"]
                                    + last_f["suppressed_cells"]
                                ),
                                "burned_area_ha": float(last_f["burned_area_ha"]),
                                "suppressed_area_ha": float(last_f["suppressed_area_ha"]),
                                "suppression_capacity_consumed_units": round(
                                    sum(
                                        u["total_capacity_units"] - u["remaining_capacity_units"]
                                        for u in last_f["units"]
                                    ),
                                    2,
                                ),
                                "targets_suppressed_count": sum(
                                    u["targets_suppressed_count"] for u in last_f["units"]
                                ),
                                "fuel_consumed_mass_kg_informational": float(
                                    last_f["fuel_consumed_kg"]
                                ),
                                "fuel_mass_within_tolerance": bool(
                                    cont_res.metrics.fuel_mass_within_tolerance
                                ),
                                "fuel_mass_conservation_error_kg": round(
                                    float(cont_res.metrics.fuel_mass_conservation_error_kg), 6
                                ),
                            },
                            "routes": cont_routes,
                            "agent_events": cont_events,
                            "frames": stitched,
                        }
                    )
            except Exception as exc:
                print(f"  [note] {sid} checkpoint continuation skipped: {exc}")

            opt_payload = {
                "checkpoint_step": cp_step,
                "checkpoint_elapsed_minutes": cp_step * 10,
                "rollout_horizon_steps": 12,
                "search_mode": cgen.search_mode.value,
                "official_winner_candidate_id": rk.official_winner_candidate_id,
                "official_ranking_eligible": bool(rk.official_ranking_eligible),
                "batch_completeness": rk.batch_completeness.value,
                "inference_applicability": rk.inference_applicability.value,
                "confirmatory_inference": rk.confirmatory_inference.value,
                "confirmatory_suppression_reasons": [
                    r.value for r in rk.confirmatory_suppression_reasons
                ],
                "operational_certification": bool(rk.operational_certification),
                "effective_asset_tier_enabled": bool(rk.effective_asset_tier_enabled),
                "effective_cost_tier_enabled": bool(rk.effective_cost_tier_enabled),
                "spread_model_crn_mode": rk.spread_model_crn_mode,
                "follow_on_policy_name": rk.follow_on_policy_name,
                "limitations": list(rk.limitations[:4]),
                "warnings": list(rk.warnings[:4]),
                "ranked_candidates": ranked_out,
            }
        except Exception as exc:
            print(f"  [warn] {sid} optimization export failed: {exc}")
            opt_payload = None

    return {
        "scenario_id": sid,
        "display_name": spec["display_name"],
        "short_name": spec["short_name"],
        "description": spec["description"],
        "is_demo_variant": spec["is_demo_variant"],
        "raw_anomaly": spec["raw_anomaly"],
        "fuel_moisture_multiplier": mult,
        "ignitions": ignitions_meta,
        "wind_shift_step": 24 if sid == "S02_WIND_SHIFT" else None,
        "source": "PYTHON_ENGINE_EXPORT",
        "runs": runs,
        "optimization": opt_payload,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dev_dataset()
    unit_speeds = {u.unit_id: float(u.travel_speed_m_s) for u in dataset.units}

    terrain, meta = _export_terrain_and_meta(dataset)
    (OUT_DIR / "terrain.json").write_text(json.dumps(terrain, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote terrain.json ({(OUT_DIR / 'terrain.json').stat().st_size // 1024} KB)")

    manifest_scenarios: list[dict[str, Any]] = []
    for spec in EXPORT_SCENARIOS:
        sid = spec["scenario_id"]
        payload = _export_scenario(dataset, spec, unit_speeds)
        out_path = SCENARIOS_DIR / f"{sid}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        print(
            f"Wrote scenarios/{sid}.json ({out_path.stat().st_size // 1024} KB) "
            f"— runs={[r['run_id'] + ':' + str(len(r['frames'])) for r in payload['runs']]} "
            f"opt_cands={len(payload['optimization']['ranked_candidates']) if payload['optimization'] else 0}"
        )
        manifest_scenarios.append(
            {
                "scenario_id": sid,
                "display_name": spec["display_name"],
                "short_name": spec["short_name"],
                "description": spec["description"],
                "is_demo_variant": spec["is_demo_variant"],
                "has_raw_anomaly": spec["raw_anomaly"] is not None,
                "has_optimization": payload["optimization"] is not None,
                "run_count": len(payload["runs"]),
                "max_steps": max(r["steps_executed"] for r in payload["runs"]),
                "ignition_count": len(payload["ignitions"]),
                "file": f"fixtures/scenarios/{sid}.json",
            }
        )

    manifest = {
        **meta,
        "terrain_file": "fixtures/terrain.json",
        "scenarios": manifest_scenarios,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest.json ({(OUT_DIR / 'manifest.json').stat().st_size} B)")


if __name__ == "__main__":
    main()

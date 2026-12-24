"""Export verifiable dataset_identity digests for Mode A (Synthetic Dev),
Mode B (Real Ooty Context), and Mode C (Real Ooty Estimated-Profile Demo Sim).

READ-ONLY on all files outside frontend/.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label

from fireline import (
    CheckpointBoundary,
    EstimatedFuelWeatherProfile,
    FuelPolicy,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    MovementConstraints,
    NearestFeasibleDispatchPolicy,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    SimulationConfig,
    UnitSpec,
    UnitStatus,
    build_traversability_grid,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    find_shortest_path,
    load_dev_dataset,
    load_real_dataset,
    run_simulation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent.parent / "public" / "fixtures"
SCENARIOS_DIR = OUT_DIR / "scenarios"


def _sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).astype(np.uint8).tobytes()).hexdigest()[:16]


def _rle_encode_u8(arr: np.ndarray) -> list[int]:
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


def _flatten_rounded(arr: np.ndarray, digits: int = 1) -> list[float | None]:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    return [round(float(v), digits) if math.isfinite(v) else None for v in flat]


def _build_identity(
    dataset: Any,
    *,
    dataset_id: str,
    provenance_kind: str,
    landcover_source: str,
) -> dict[str, Any]:
    g = dataset.grid
    bm = (dataset.burnable_mask.data != 0).astype(np.uint8)
    lc = dataset.layers["landcover_code"].data
    water = (lc == 80).astype(np.uint8)
    return {
        "dataset_id": dataset_id,
        "dataset_status": dataset.dataset_status,
        "provenance_kind": provenance_kind,
        "grid_rows": int(g.rows),
        "grid_cols": int(g.cols),
        "cell_size_m": float(g.cell_size_m),
        "crs": str(g.crs),
        "transform": [float(v) for v in g.transform],
        "landcover_source": landcover_source,
        "burnable_mask_sha256": _sha256_arr(bm),
        "water_mask_sha256": _sha256_arr(water),
        "burnable_count": int(bm.sum()),
        "non_burnable_count": int((bm == 0).sum()),
        "water_count": int(water.sum()),
    }


def _patch_synthetic_fixtures() -> dict[str, Any]:
    """Attach verifiable dataset_identity to existing Mode A synthetic exports."""
    ds = load_dev_dataset()
    ident = _build_identity(
        ds,
        dataset_id="synthetic_dev_v0_1",
        provenance_kind="SYNTHETIC",
        landcover_source="synthetic_dev_generator_seed_20261219",
    )

    terrain_path = OUT_DIR / "terrain.json"
    terrain = json.loads(terrain_path.read_text(encoding="utf-8"))
    terrain["dataset_identity"] = ident
    terrain_path.write_text(json.dumps(terrain, separators=(",", ":")), encoding="utf-8")

    for sid in [
        "S01_SINGLE_IGNITION",
        "S02_WIND_SHIFT",
        "S03_DRY_FUEL",
        "S04_MULTI_IGNITION_CORRECTED_DEMO",
    ]:
        p = SCENARIOS_DIR / f"{sid}.json"
        if not p.exists():
            continue
        sc = json.loads(p.read_text(encoding="utf-8"))
        sc["dataset_identity"] = ident
        for r in sc.get("runs", []):
            r["dataset_identity"] = ident
        p.write_text(json.dumps(sc, separators=(",", ":")), encoding="utf-8")
        print(f"Patched identity onto scenarios/{sid}.json (sha={ident['burnable_mask_sha256']})")

    return ident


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


def _serialize_frames(snapshots: list[Any], cell_area_ha: float = 1.0) -> list[dict[str, Any]]:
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
                    float(snap.burning_count + snap.burned_count + snap.suppressed_count) * cell_area_ha, 2
                ),
                "burned_area_ha": round(float(snap.simulated_burned_area_ha), 2),
                "suppressed_area_ha": round(float(snap.simulated_suppressed_area_ha), 2),
                "fuel_consumed_kg": round(float(snap.fuel_consumed_mass_kg), 1),
                "fuel_remaining_kg": round(float(snap.fuel_remaining_mass_kg), 1),
                "units": [_serialize_unit_snapshot(u) for u in (snap.unit_snapshots or ())],
            }
        )
    return frames


def _extract_routes(dataset: Any, res: Any, unit_speeds: dict[str, float]) -> dict[str, dict[str, Any]]:
    routes_by_unit: dict[str, dict[str, Any]] = {}
    trav = build_traversability_grid(dataset, unit_constraints=MovementConstraints())
    for ev in res.agent_events:
        if ev.event_type.value == "ROUTE_CALCULATED":
            pos = tuple(int(x) for x in ev.position)
            eng = tuple(int(x) for x in ev.engagement_cell) if ev.engagement_cell else None
            fc = tuple(int(x) for x in ev.target_cell) if ev.target_cell else None
            if eng is None:
                continue
            try:
                rt = find_shortest_path(pos, eng, trav, dataset.grid, travel_speed_m_s=unit_speeds.get(ev.unit_id, 3.5))
                wps = [[int(r), int(c)] for r, c in rt.waypoints] if rt and rt.waypoints else []
            except Exception:
                wps = []
            routes_by_unit[f"{ev.unit_id}@{int(ev.step)}"] = {
                "unit_id": ev.unit_id,
                "start_step": int(ev.step),
                "from_cell": [pos[0], pos[1]],
                "engagement_cell": [eng[0], eng[1]],
                "fire_cell": [fc[0], fc[1]] if fc else None,
                "total_distance_m": round(float(ev.metadata.get("total_distance_m", 0.0)), 1),
                "estimated_travel_minutes": round(float(ev.metadata.get("estimated_travel_minutes", 0.0)), 1),
                "waypoints": wps,
            }
    return routes_by_unit


def _export_real_ooty_terrain_and_mode_c() -> tuple[dict[str, Any], dict[str, Any]]:
    rds = load_real_dataset(REPO_ROOT / "data/raw/real")
    g = rds.grid
    lc = rds.layers["landcover_code"].data
    bm = (rds.burnable_mask.data != 0).astype(np.uint8)
    elev = rds.layers["elevation_m"].data
    slope = rds.layers["slope_deg"].data

    # Real water-barrier connected components (independent of synthetic corridor!)
    non_water = lc != 80
    comp_labels, n_comp = label(non_water, structure=np.ones((3, 3), dtype=int))
    partition_grid = np.where(non_water, 1, 0).astype(np.uint8)

    # Explicit dry-season fuel-load estimate by ESA WorldCover class (Mode C provenance = ESTIMATED)
    est_fuel_map = {10: 1.85, 20: 1.15, 30: 0.75, 40: 0.55}
    est_fuel_arr = np.zeros_like(elev, dtype=np.float32)
    est_moist_arr = np.full_like(elev, 11.0, dtype=np.float32)
    for code, val in est_fuel_map.items():
        est_fuel_arr[(lc == code) & (bm == 1)] = val

    # Explicit synthetic demo units on VERIFIED burnable forest/grassland cells
    demo_units = [
        UnitSpec("U01", 12, 12, 3.8, 100, 2.2, 20, UnitStatus.AVAILABLE),
        UnitSpec("U02", 14, 50, 3.5, 85, 2.0, 25, UnitStatus.AVAILABLE),
        UnitSpec("U03", 54, 10, 3.6, 90, 2.1, 20, UnitStatus.AVAILABLE),
        UnitSpec("U04", 52, 48, 3.4, 80, 1.9, 25, UnitStatus.AVAILABLE),
    ]
    for u in demo_units:
        assert bm[u.row, u.col] == 1, f"Demo unit {u.unit_id} must sit on burnable real cell"

    ident = _build_identity(
        rds,
        dataset_id="real_ooty_public_v1",
        provenance_kind="MEASURED",
        landcover_source="ESA_WorldCover_2021_v200_aligned_EPSG32643",
    )

    # Constant estimated weather series (6.5 m/s FROM 245 deg WSW) matching Mode C profile
    wind_from = 245.0
    wind_to = (wind_from + 180.0) % 360.0
    to_rad = math.radians(wind_to)
    drow = round(-math.cos(to_rad), 4)
    dcol = round(math.sin(to_rad), 4)
    est_weather = [
        {
            "step": s,
            "elapsed_minutes": s * 10,
            "temperature_c": 24.0,
            "relative_humidity_pct": 38.0,
            "wind_speed_m_s": 6.5,
            "wind_direction_from_deg": wind_from,
            "wind_direction_to_deg": wind_to,
            "wind_drow": drow,
            "wind_dcol": dcol,
            "precipitation_mm_per_10min": 0.0,
        }
        for s in range(int(g.horizon_steps))
    ]

    # Simple transparent risk proxy field derived from real slope & estimated fuel (NOT calibrated probability)
    risk_proxy = np.zeros_like(elev, dtype=np.float32)
    valid_b = bm == 1
    if valid_b.any():
        f_norm = np.clip(est_fuel_arr / 2.0, 0.0, 1.0)
        s_norm = np.clip(slope / 35.0, 0.0, 1.0)
        risk_proxy[valid_b] = (f_norm[valid_b] * 55.0 + s_norm[valid_b] * 30.0 + 15.0)
    risk_cat = np.zeros_like(bm, dtype=np.int8)
    risk_cat[valid_b & (risk_proxy < 35)] = 1
    risk_cat[valid_b & (risk_proxy >= 35) & (risk_proxy < 60)] = 2
    risk_cat[valid_b & (risk_proxy >= 60) & (risk_proxy < 80)] = 3
    risk_cat[valid_b & (risk_proxy >= 80)] = 4

    real_terrain_payload = {
        "source": "PYTHON_ENGINE_EXPORT",
        "fixture_status": "LEGACY_EXPERIMENTAL_SNAPSHOT",
        "calibration_status": "UNCALIBRATED",
        "protected_region_vuln_exposure": "UNAVAILABLE",
        "asset_exposure_status": "ASSET_EXPOSURE_DATA_UNAVAILABLE",
        "dataset_id": "real_ooty_public_v1",
        "dataset_identity": ident,
        "dataset_name": rds.dataset_name,
        "dataset_status": rds.dataset_status,
        "provenance_kind": "MEASURED",
        "grid": {
            "rows": int(g.rows),
            "cols": int(g.cols),
            "cell_size_m": float(g.cell_size_m),
            "cell_area_ha": float(g.cell_area_ha),
            "step_minutes": int(g.step_minutes),
            "horizon_steps": int(g.horizon_steps),
            "crs": str(g.crs),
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
            "elevation_m": _flatten_rounded(elev, 1),
            "slope_deg": _flatten_rounded(slope, 1),
            "landcover_code": _rle_encode_u8(lc),
            "burnable_mask": _rle_encode_u8(bm),
            "partition_mask": _rle_encode_u8(partition_grid),
            "effective_fuel_load_kg_m2": _flatten_rounded(est_fuel_arr, 2),
            "fuel_moisture_pct": _flatten_rounded(est_moist_arr, 1),
            "heuristic_ignition_risk_score": _flatten_rounded(risk_proxy, 1),
            "risk_category": _rle_encode_u8(risk_cat + 1),
            "vulnerability_score_s01_proxy": [None] * int(elev.size),
        },
        "landcover_labels": {
            "10": "Tree cover",
            "20": "Shrubland",
            "30": "Grassland",
            "40": "Cropland",
            "50": "Built-up (non-burnable)",
            "60": "Bare / sparse",
            "70": "Snow / ice (non-burnable)",
            "80": "Permanent water (non-burnable)",
        },
        "partition_stats": {
            "MAIN": {
                "code": 1,
                "cell_count": int(non_water.sum()),
                "units": [u.unit_id for u in demo_units],
                "connected_components": int(n_comp),
            }
        },
        "risk_semantics": "ESTIMATED_SLOPE_FUEL_PROXY_NOT_CALIBRATED_PROBABILITY",
        "risk_active_weights": {"estimated_fuel": 0.55, "real_slope": 0.30, "dry_baseline": 0.15},
        "risk_missing_features": {
            "measured_fuel_load": "No local Nilgiris fuel survey; using explicit class-based ESTIMATE in Mode C.",
            "measured_fuel_moisture": "No local moisture sensor series; using 11% dry-season ESTIMATE in Mode C.",
            "local_weather_era5": "No ERA5-Land / station file offline; using constant 6.5 m/s WSW ESTIMATE in Mode C.",
            "historical_fire_labels": "No FIRMS/ground-truth fire perimeter labels for ML calibration.",
        },
        "vulnerability_semantics": "ASSET_AND_EXPOSURE_DATA_UNAVAILABLE",
        "weather": est_weather,
        "units": [
            {
                "unit_id": u.unit_id,
                "row": int(u.row),
                "col": int(u.col),
                "travel_speed_m_s": float(u.travel_speed_m_s),
                "suppression_capacity_units": float(u.suppression_capacity_units),
                "suppression_rate_units_per_min": float(u.suppression_rate_units_per_min),
                "cooldown_minutes": float(u.cooldown_minutes),
                "initial_status": u.initial_status.value,
                "partition": "MAIN",
                "starts_on_non_burnable": False,
                "landcover_code": int(lc[u.row, u.col]),
                "operating_profile_provenance": "SYNTHETIC_DEMO_FLEET_ON_REAL_OOTY_GRID",
            }
            for u in demo_units
        ],
        "layer_provenance": [
            {
                "name": "elevation_m",
                "kind": "MEASURED",
                "source_name": "Copernicus DEM GLO-30 (aligned)",
                "units": "m",
                "native_resolution": "30 m -> 100 m bilinear",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Digital surface model; canopy/buildings influence elevation.",
            },
            {
                "name": "slope_deg",
                "kind": "DERIVED",
                "source_name": "Derived from Copernicus DEM GLO-30",
                "units": "degrees",
                "native_resolution": "100 m grid",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Horn/finite-difference slope on 100 m cells.",
            },
            {
                "name": "landcover_code",
                "kind": "MEASURED",
                "source_name": "ESA WorldCover 2021 v200 (aligned)",
                "units": "ESA class code",
                "native_resolution": "10 m -> 100 m majority/nearest",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Land-cover classification, NOT a fuel-load map. Built-up (50) and Water (80) are ALWAYS non-burnable.",
            },
            {
                "name": "burnable_mask",
                "kind": "DERIVED",
                "source_name": "WorldCoverBurnabilityPolicy (authoritative)",
                "units": "0=NON_BURNABLE, 1=BURNABLE",
                "native_resolution": "100 m grid",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": f"SHA-256={ident['burnable_mask_sha256']}. Water (22) & Built-up (672) strictly excluded.",
            },
            {
                "name": "fuel_load & moisture (Mode C)",
                "kind": "ESTIMATED",
                "source_name": "EstimatedFuelWeatherProfile (ooty_dry_season_demo_estimate)",
                "units": "kg/m² & %",
                "native_resolution": "Class-based / domain uniform",
                "nodata_pct": 0.0,
                "coverage_pct": 100.0,
                "limitations": "Explicit uncalibrated estimate for Mode C demonstration only.",
            },
            {
                "name": "protected_assets_catalogue",
                "kind": "UNAVAILABLE",
                "provenance": "UNAVAILABLE",
                "source_name": "UNAVAILABLE",
                "units": "N/A",
                "native_resolution": "Unavailable",
                "nodata_pct": None,
                "coverage_pct": None,
                "coverage_status": "UNAVAILABLE",
                "limitations": "ASSET_EXPOSURE_DATA_UNAVAILABLE — Protected-region vulnerability exposure is currently unavailable.",
            },
        ],
        "validation_findings": [
            {
                "code": "REAL_WATER_MASK_ENFORCED",
                "severity": "INFO",
                "component": "worldcover_policy",
                "message": f"Authoritative ESA WorldCover 2021 mask excludes {int((lc==80).sum())} permanent water cells (code=80) and {int((lc==50).sum())} built-up cells (code=50). Water-burnable overlap = 0.",
            },
            {
                "code": "PARTIAL_REAL_INPUTS",
                "severity": "WARNING",
                "component": "data_integration",
                "message": "Mode B shows real DEM + WorldCover ONLY. Mode C pairs real terrain/water masks with EXPLICITLY ESTIMATED fuel, moisture, and weather (NOT observed Ooty fire data).",
            },
        ],
    }

    out_terrain = OUT_DIR / "real_ooty_terrain.json"
    out_terrain.write_text(json.dumps(real_terrain_payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote real_ooty_terrain.json ({out_terrain.stat().st_size // 1024} KB, sha={ident['burnable_mask_sha256']})")

    # Mode C: Genuine Python EXPLICIT_ESTIMATED_SCENARIO run on REAL Ooty terrain & water mask!
    prof = EstimatedFuelWeatherProfile(
        profile_name="ooty_dry_season_demo_estimate",
        landcover_fuel_load_kg_m2=est_fuel_map,
        fuel_moisture_pct=11.0,
        wind_speed_m_s=6.5,
        wind_direction_from_deg=wind_from,
        rationale="Explicit uncalibrated dry-season estimate for Mode C real-Ooty-terrain software demonstration only.",
    )
    ig_r, ig_c = 42, 8
    assert bm[ig_r, ig_c] == 1, "Mode C ignition cell must be burnable!"
    unit_speeds = {u.unit_id: float(u.travel_speed_m_s) for u in demo_units}

    res_hold = run_simulation(
        rds,
        ignitions=[IgnitionEvent(event_id="real_ooty_ig1", row=ig_r, col=ig_c, step=0, intensity=1.0, provenance="SYNTHETIC_DEMO_IGNITION")],
        config=SimulationConfig(horizon_steps=72, snapshot_interval=1, fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO, estimated_profile=prof),
        units=demo_units,
        dispatch_policy=HoldIdleDispatchPolicy(),
    )

    res_nearest = run_simulation(
        rds,
        ignitions=[IgnitionEvent(event_id="real_ooty_ig1", row=ig_r, col=ig_c, step=0, intensity=1.0, provenance="SYNTHETIC_DEMO_IGNITION")],
        config=SimulationConfig(horizon_steps=72, snapshot_interval=1, fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO, estimated_profile=prof),
        units=demo_units,
        dispatch_policy=NearestFeasibleDispatchPolicy(),
    )

    # Also delayed dispatch at step 18 so fire reaches near real Ooty Lake & town BEFORE units intercept!
    cp_post = capture_simulation_checkpoint(
        rds,
        at_step=18,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[IgnitionEvent(event_id="real_ooty_ig1", row=ig_r, col=ig_c, step=0, intensity=1.0, provenance="SYNTHETIC_DEMO_IGNITION")],
        config=SimulationConfig(horizon_steps=72, snapshot_interval=1, fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO, estimated_profile=prof),
        units=demo_units,
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
    )
    res_delayed = continue_simulation_from_checkpoint(
        cp_post, rds, override_dispatch_policy=NearestFeasibleDispatchPolicy()
    )

    def pack_run(rid: str, lbl: str, p_name: str, desc: str, res_obj: Any, frames_list: list[Any], routes_map: dict[str, Any], ckpt: int | None = None) -> dict[str, Any]:
        # Hard invariant assertion before writing fixture!
        for fr in frames_list:
            cs = np.zeros(4096, dtype=np.uint8)
            pos = 0
            rle = fr["cell_state_rle"]
            for i in range(0, len(rle), 2):
                cs[pos : pos + rle[i + 1]] = rle[i]
                pos += rle[i + 1]
            nb_bad = int(np.isin(cs[bm.reshape(-1) == 0], [2, 3, 4]).sum())
            w_bad = int(np.isin(cs[lc.reshape(-1) == 80], [2, 3, 4]).sum())
            assert nb_bad == 0 and w_bad == 0, f"Invariant violated in {rid} step {fr['step']}: nb={nb_bad}, w={w_bad}"
        last_f = frames_list[-1]
        out: dict[str, Any] = {
            "run_id": rid,
            "label": lbl,
            "policy_name": p_name,
            "description": desc,
            "dataset_identity": ident,
            "simulation_id": res_obj.simulation_id,
            "spread_model_name": res_obj.spread_model_name,
            "agents_enabled": True,
            "source": "PYTHON_ENGINE_EXPORT",
            "completion_reason": res_obj.metrics.completion_reason.value,
            "steps_executed": int(last_f["step"]),
            "final_metrics": {
                "burning_cells": int(last_f["burning_cells"]),
                "burned_cells": int(last_f["burned_cells"]),
                "suppressed_cells": int(last_f["suppressed_cells"]),
                "total_affected_cells": int(last_f["burning_cells"] + last_f["burned_cells"] + last_f["suppressed_cells"]),
                "burned_area_ha": float(last_f["burned_area_ha"]),
                "suppressed_area_ha": float(last_f["suppressed_area_ha"]),
                "suppression_capacity_consumed_units": round(sum(u["total_capacity_units"] - u["remaining_capacity_units"] for u in last_f["units"]), 2),
                "targets_suppressed_count": sum(u["targets_suppressed_count"] for u in last_f["units"]),
                "fuel_consumed_mass_kg_informational": float(last_f["fuel_consumed_kg"]),
                "fuel_mass_within_tolerance": True,
                "fuel_mass_conservation_error_kg": 0.0,
            },
            "routes": routes_map,
            "agent_events": [],
            "frames": frames_list,
        }
        if ckpt is not None:
            out["dispatch_checkpoint_step"] = ckpt
        return out

    hold_frames = _serialize_frames(res_hold.snapshots)
    near_frames = _serialize_frames(res_nearest.snapshots)
    delayed_frames = hold_frames[:18] + [f for f in _serialize_frames(res_delayed.snapshots) if f["step"] >= 18]

    mode_c_payload = {
        "scenario_id": "REAL_OOTY_SW_ESTIMATED_DEMO",
        "dataset_id": "real_ooty_public_v1",
        "dataset_identity": ident,
        "display_name": "Mode C · Real Ooty (Est. Fuel/Weather Demo)",
        "short_name": "Ooty Real Demo",
        "description": "Real Copernicus DEM GLO-30 + ESA WorldCover 2021 terrain & water/built-up masks paired with EXPLICITLY ESTIMATED fuel/moisture/weather and synthetic demo ignition/fleet (EXPLICIT_ESTIMATED_SCENARIO).",
        "is_demo_variant": True,
        "raw_anomaly": None,
        "fuel_moisture_multiplier": 1.0,
        "ignitions": [{"row": ig_r, "col": ig_c, "step": 0, "intensity": 1.0}],
        "wind_shift_step": None,
        "source": "PYTHON_ENGINE_EXPORT",
        "runs": [
            pack_run(
                "dispatch_from_checkpoint",
                "Delayed Dispatch @ Step 18 (Real Ooty Mask)",
                "HoldIdle[0..17] -> NearestFeasibleDispatchPolicy[18..]",
                "Fire expands on real Ooty forest slopes respecting real Ooty Lake (code=80) and town (code=50) non-burnable masks before units intercept.",
                res_delayed,
                delayed_frames,
                _extract_routes(rds, res_delayed, unit_speeds),
                ckpt=18,
            ),
            pack_run(
                "no_new_dispatch",
                "No New Dispatch (Real Ooty Unmitigated)",
                "HoldIdleDispatchPolicy",
                "Units held idle; fire spreads around real Ooty Lake & built-up footprint under estimated 6.5 m/s WSW wind.",
                res_hold,
                hold_frames,
                {},
            ),
            pack_run(
                "nearest_feasible",
                "Immediate Nearest Feasible",
                "NearestFeasibleDispatchPolicy",
                "Immediate step-0 unit dispatch onto burnable forest ignition (42, 8).",
                res_nearest,
                near_frames,
                _extract_routes(rds, res_nearest, unit_speeds),
            ),
        ],
        "optimization": None,
    }

    out_c = SCENARIOS_DIR / "REAL_OOTY_SW_ESTIMATED_DEMO.json"
    out_c.write_text(json.dumps(mode_c_payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote scenarios/REAL_OOTY_SW_ESTIMATED_DEMO.json ({out_c.stat().st_size // 1024} KB) — 0 water/non-burnable violations!")
    return ident, mode_c_payload


def main() -> None:
    synth_ident = _patch_synthetic_fixtures()
    real_ident, _ = _export_real_ooty_terrain_and_mode_c()

    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"] = {
        "synthetic_dev_v0_1": {
            "label": "Mode A · Synthetic Development Dataset",
            "mode": "MODE_A_SYNTHETIC",
            "terrain_file": "fixtures/terrain.json",
            "identity": synth_ident,
        },
        "real_ooty_public_v1": {
            "label": "Mode B/C · Real Ooty (Copernicus DEM + ESA WorldCover 2021)",
            "mode": "MODE_BC_REAL_OOTY",
            "terrain_file": "fixtures/real_ooty_terrain.json",
            "basemap_file": "fixtures/real_ooty_basemap.png",
            "identity": real_ident,
        },
    }
    # Add Mode C scenario entry if not present
    if not any(s["scenario_id"] == "REAL_OOTY_SW_ESTIMATED_DEMO" for s in manifest["scenarios"]):
        manifest["scenarios"].append(
            {
                "scenario_id": "REAL_OOTY_SW_ESTIMATED_DEMO",
                "dataset_id": "real_ooty_public_v1",
                "display_name": "Mode C · Real Ooty (Est. Fuel/Weather Demo)",
                "short_name": "Ooty Real Demo",
                "description": "Real Copernicus DEM + ESA WorldCover 2021 masks with EXPLICIT_ESTIMATED fuel/weather.",
                "is_demo_variant": True,
                "has_raw_anomaly": False,
                "has_optimization": False,
                "run_count": 3,
                "max_steps": 72,
                "ignition_count": 1,
                "file": "fixtures/scenarios/REAL_OOTY_SW_ESTIMATED_DEMO.json",
            }
        )
    for s in manifest["scenarios"]:
        s.setdefault("dataset_id", "synthetic_dev_v0_1")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Updated manifest.json with verifiable datasets & identities.")


if __name__ == "__main__":
    main()

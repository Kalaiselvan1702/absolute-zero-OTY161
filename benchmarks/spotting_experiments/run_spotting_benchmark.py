"""Reproducible paired benchmark & parameter sensitivity suite for Phase 3 spotting."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from fireline import (
    CellState,
    CheckpointBoundary,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    SimulationEventType,
    SpottingParameters,
    WeatherSeries,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.contracts.layers import ESA_WORLDCOVER_2021_LABELS, WATER_LANDCOVER_CODE

PAIRED_SEEDS: tuple[int, ...] = (20261219, 101, 202)
OUTPUT_JSON = Path(__file__).resolve().parent / "results.json"


def _build_mixed_fuel_river_dataset() -> FirelineDataset:
    """Create a 32x32 mixed-WorldCover river-crossing scenario for category ignition stats."""
    rows, cols = 32, 32
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=10,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows) * 100.0),
    )
    prov_syn = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="spot_bench", units="class")
    prov_est = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="spot_bench", units="est")

    lc = np.full((rows, cols), 10, dtype=np.int32)
    lc[:, 12:14] = WATER_LANDCOVER_CODE  # 200 m river
    lc[0:8, 14:] = 10   # Tree cover East bank
    lc[8:16, 14:] = 20  # Shrubland East bank
    lc[16:24, 14:] = 30  # Grassland East bank
    lc[24:28, 14:] = 40  # Cropland East bank
    lc[28:32, 14:] = 50  # Built-up (non-burnable) East bank
    bm = np.where((lc == WATER_LANDCOVER_CODE) | (lc == 50), 0, 1).astype(np.uint8)
    fuel = np.where(bm == 1, 2.6, 0.0).astype(np.float32)
    moist = np.full((rows, cols), 8.0, dtype=np.float32)
    cov = np.where(lc == 10, 0.85, np.where(lc == 20, 0.45, 0.15)).astype(np.float32)

    df = pd.DataFrame(
        [
            {
                "step": s,
                "elapsed_minutes": s * 10,
                "temperature_c": 31.0,
                "relative_humidity_pct": 24.0,
                "wind_speed_m_s": 14.0,
                "wind_direction_from_deg": 270.0,
                "precipitation_mm_per_10min": 0.0,
                "provenance": "SPOT_BENCH",
            }
            for s in range(11)
        ]
    )
    return FirelineDataset(
        dataset_name="synthetic_mixed_fuel_river_bench",
        dataset_status="BENCHMARK_SYNTHETIC",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", np.full((rows, cols), 1800.0, dtype=np.float32), "m", prov_est),
            "landcover_code": Layer2D("landcover_code", lc, "code", prov_syn, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", bm, "bool", prov_syn, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", prov_est),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", prov_est),
            "canopy_cover_fraction": Layer2D("canopy_cover_fraction", cov, "frac", prov_est),
        },
        weather=WeatherSeries(records=df, step_minutes=10, provenance=prov_est),
    )


def _replace_spotting_params(base_model: PhysicsInformedSpreadModel, *, enable_spotting: bool, spotting_params: SpottingParameters) -> PhysicsInformedSpreadModel:
    from dataclasses import replace as dc_replace

    new_params = dc_replace(
        base_model.params,
        enable_spotting=enable_spotting,
        spotting_params=spotting_params,
    )
    return PhysicsInformedSpreadModel(
        params=new_params,
        input_mode=base_model.input_mode,
        estimated_profile=base_model.estimated_profile,
        fuel_moisture_multiplier=base_model.fuel_moisture_multiplier,
    )


def _run_paired_curated_arm(
    cat: AuthoritativeCatalogue,
    scenario_id: str,
    *,
    seed: int,
    enable_spotting: bool,
    spotting_params: SpottingParameters,
) -> dict[str, Any]:
    spec = cat.get_scenario_spec(scenario_id)
    ds = cat.get_dataset(spec.dataset_id)
    base_model = spec.make_spread_model()
    model = _replace_spotting_params(
        base_model, enable_spotting=enable_spotting, spotting_params=spotting_params
    )
    cfg = spec.make_sim_config(seed=seed, horizon_steps=spec.horizon_steps)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=model,
        enable_agents=False,
        step_indexed_crn=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    t0 = time.perf_counter()
    res = continue_simulation_from_checkpoint(ckpt, ds, step_indexed_crn=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m = res.metrics
    return {
        "seed": seed,
        "enable_spotting": enable_spotting,
        "runtime_ms": round(dt_ms, 2),
        "total_affected_cells": m.total_affected_cells,
        "burned_cells": m.burned_cells,
        "burning_cells": m.burning_cells,
        "potential_firebrand_events": m.potential_firebrand_events,
        "successful_landings": m.successful_landings,
        "successful_spot_ignitions": m.successful_spot_ignitions,
        "failed_ignition_attempts": m.failed_ignition_attempts,
        "spot_fires_across_water": m.spot_fires_across_water,
        "spot_fires_across_non_burnable": m.spot_fires_across_non_burnable,
        "fuel_mass_within_tolerance": m.fuel_mass_within_tolerance,
    }


def _runtime_and_memory_profile(cat: AuthoritativeCatalogue) -> dict[str, Any]:
    spec = cat.get_scenario_spec("HIGH_WIND_SPREAD")
    ds = cat.get_dataset(spec.dataset_id)
    base_model = spec.make_spread_model()
    out: dict[str, Any] = {}
    for flag, label in ((False, "spotting_disabled"), (True, "spotting_enabled")):
        # Warm-up run
        _ = _run_paired_curated_arm(
            cat,
            "HIGH_WIND_SPREAD",
            seed=20261219,
            enable_spotting=flag,
            spotting_params=SpottingParameters(),
        )
        times_ms: list[float] = []
        peak_bytes = 0
        for s in (20261219, 101, 202, 303, 404):
            cfg = spec.make_sim_config(seed=s, horizon_steps=spec.horizon_steps)
            # Clean wall-clock timing without tracemalloc instrumentation
            model_t = _replace_spotting_params(
                base_model, enable_spotting=flag, spotting_params=SpottingParameters()
            )
            ckpt_t = capture_simulation_checkpoint(
                ds,
                at_step=0,
                boundary=CheckpointBoundary.POST_STEP,
                config=cfg,
                spread_model=model_t,
                enable_agents=False,
                step_indexed_crn=True,
                retain_history=True,
                **spec.engine_kwargs(),
            )
            t0 = time.perf_counter()
            _ = continue_simulation_from_checkpoint(ckpt_t, ds, step_indexed_crn=True)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            # Separate memory measurement pass
            if s == 20261219:
                model_m = _replace_spotting_params(
                    base_model, enable_spotting=flag, spotting_params=SpottingParameters()
                )
                ckpt_m = capture_simulation_checkpoint(
                    ds,
                    at_step=0,
                    boundary=CheckpointBoundary.POST_STEP,
                    config=cfg,
                    spread_model=model_m,
                    enable_agents=False,
                    step_indexed_crn=True,
                    retain_history=True,
                    **spec.engine_kwargs(),
                )
                tracemalloc.start()
                _ = continue_simulation_from_checkpoint(ckpt_m, ds, step_indexed_crn=True)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
        out[label] = {
            "samples": len(times_ms),
            "median_ms": round(statistics.median(times_ms), 2),
            "min_ms": round(min(times_ms), 2),
            "max_ms": round(max(times_ms), 2),
            "peak_traced_kib": round(peak_bytes / 1024.0, 2),
        }
    dis_med = out["spotting_disabled"]["median_ms"]
    en_med = out["spotting_enabled"]["median_ms"]
    out["overhead_pct"] = round(100.0 * (en_med - dis_med) / max(dis_med, 1e-6), 2)
    return out


def main() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()

    curated_comparisons: dict[str, Any] = {}
    for sc_id in ("WOODLAND_BASELINE", "HIGH_WIND_SPREAD", "TERRAIN_BOUNDARIES", "RESOURCE_CONTAINMENT"):
        rows = []
        for s in PAIRED_SEEDS:
            r_off = _run_paired_curated_arm(
                cat, sc_id, seed=s, enable_spotting=False, spotting_params=SpottingParameters()
            )
            r_on = _run_paired_curated_arm(
                cat, sc_id, seed=s, enable_spotting=True, spotting_params=SpottingParameters()
            )
            rows.append({"off": r_off, "on": r_on})
        curated_comparisons[sc_id] = {
            "per_seed": rows,
            "summary": {
                "mean_affected_off": round(statistics.mean(r["off"]["total_affected_cells"] for r in rows), 2),
                "mean_affected_on": round(statistics.mean(r["on"]["total_affected_cells"] for r in rows), 2),
                "mean_burned_off": round(statistics.mean(r["off"]["burned_cells"] for r in rows), 2),
                "mean_burned_on": round(statistics.mean(r["on"]["burned_cells"] for r in rows), 2),
                "mean_active_off": round(statistics.mean(r["off"]["burning_cells"] for r in rows), 2),
                "mean_active_on": round(statistics.mean(r["on"]["burning_cells"] for r in rows), 2),
                "mean_spot_ignitions": round(statistics.mean(r["on"]["successful_spot_ignitions"] for r in rows), 2),
                "mean_cross_water_spots": round(statistics.mean(r["on"]["spot_fires_across_water"] for r in rows), 2),
                "mean_potential_events": round(statistics.mean(r["on"]["potential_firebrand_events"] for r in rows), 2),
            },
        }

    # Mixed-fuel river crossing: target-category ignition rates across paired seeds
    ds_mix = _build_mixed_fuel_river_dataset()
    lc_mix = ds_mix.landcover_code.data
    igns_mix = [IgnitionEvent(f"m{r}", r, 10, 0) for r in (4, 12, 20, 25)]
    cat_stats: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"landings_in_bounds": 0, "ignitions": 0, "p_ig_sum": 0.0}
    )
    mix_runs = []
    for s in PAIRED_SEEDS:
        cfg_mix = SimulationConfig(horizon_steps=10, step_minutes=10, seed=s, enable_agents=False)
        for flag in (False, True):
            ckpt_mix = capture_simulation_checkpoint(
                ds_mix,
                at_step=0,
                boundary=CheckpointBoundary.POST_STEP,
                ignitions=igns_mix,
                config=cfg_mix,
                spread_model=PhysicsInformedSpreadModel(
                    params=PhysicsSpreadParameters(enable_spotting=flag),
                    input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
                ),
                enable_agents=False,
                step_indexed_crn=True,
                retain_history=True,
            )
            res_mix = continue_simulation_from_checkpoint(ckpt_mix, ds_mix, step_indexed_crn=True)
            if flag:
                for ev in res_mix.events:
                    if ev.event_type in {SimulationEventType.SPOT_IGNITION, SimulationEventType.FIREBRAND_EVENT}:
                        if ev.metadata.get("landing_outcome") == "LANDED_IN_BOUNDS_VIABLE" and ev.row is not None and ev.col is not None:
                            code = int(lc_mix[ev.row, ev.col])
                            cat_stats[code]["landings_in_bounds"] += 1
                            cat_stats[code]["p_ig_sum"] += float(ev.metadata.get("ignition_probability", 0.0))
                            if ev.event_type == SimulationEventType.SPOT_IGNITION:
                                cat_stats[code]["ignitions"] += 1
            mix_runs.append(
                {
                    "seed": s,
                    "enable_spotting": flag,
                    "affected": res_mix.metrics.total_affected_cells,
                    "spot_ignitions": res_mix.metrics.successful_spot_ignitions,
                    "cross_water": res_mix.metrics.spot_fires_across_water,
                }
            )

    category_summary = {}
    for code, vals in sorted(cat_stats.items()):
        n = vals["landings_in_bounds"]
        category_summary[str(code)] = {
            "label": ESA_WORLDCOVER_2021_LABELS.get(code, f"Class {code}"),
            "landings_in_bounds": n,
            "spot_ignitions": vals["ignitions"],
            "realized_ignition_rate": round(vals["ignitions"] / n, 4) if n > 0 else 0.0,
            "mean_modeled_p_ig": round(vals["p_ig_sum"] / n, 4) if n > 0 else 0.0,
        }

    # Sensitivity analysis over SpottingParameters uncertainty_ranges() on HIGH_WIND_SPREAD (paired seeds)
    sensitivity_results: dict[str, list[dict[str, Any]]] = {}
    ranges = SpottingParameters.uncertainty_ranges()
    nom = SpottingParameters()
    for pname, (lo, hi) in ranges.items():
        mid = getattr(nom, pname)
        param_rows = []
        for level_name, val in (("low", lo), ("nominal", mid), ("high", hi)):
            sp = SpottingParameters(**{pname: val})
            seed_rows = [
                _run_paired_curated_arm(
                    cat, "HIGH_WIND_SPREAD", seed=s, enable_spotting=True, spotting_params=sp
                )
                for s in PAIRED_SEEDS
            ]
            param_rows.append(
                {
                    "level": level_name,
                    "value": val,
                    "mean_affected": round(statistics.mean(r["total_affected_cells"] for r in seed_rows), 2),
                    "mean_spot_ignitions": round(statistics.mean(r["successful_spot_ignitions"] for r in seed_rows), 2),
                    "mean_cross_water": round(statistics.mean(r["spot_fires_across_water"] for r in seed_rows), 2),
                    "mean_potential_events": round(statistics.mean(r["potential_firebrand_events"] for r in seed_rows), 2),
                }
            )
        sensitivity_results[pname] = param_rows

    # Also test water_crossing_cooling_rate_per_km specifically on TERRAIN_BOUNDARIES (where water crossings occur)
    tb_cooling_rows = []
    lo_c, hi_c = ranges["water_crossing_cooling_rate_per_km"]
    for level_name, val in (("low", lo_c), ("nominal", nom.water_crossing_cooling_rate_per_km), ("high", hi_c)):
        sp = SpottingParameters(water_crossing_cooling_rate_per_km=val)
        seed_rows = [
            _run_paired_curated_arm(
                cat, "TERRAIN_BOUNDARIES", seed=s, enable_spotting=True, spotting_params=sp
            )
            for s in PAIRED_SEEDS
        ]
        tb_cooling_rows.append(
            {
                "level": level_name,
                "value": val,
                "mean_affected": round(statistics.mean(r["total_affected_cells"] for r in seed_rows), 2),
                "mean_spot_ignitions": round(statistics.mean(r["successful_spot_ignitions"] for r in seed_rows), 2),
                "mean_cross_water": round(statistics.mean(r["spot_fires_across_water"] for r in seed_rows), 2),
            }
        )
    sensitivity_results["water_crossing_cooling_rate_per_km_on_terrain_boundaries"] = tb_cooling_rows

    profile_summary = _runtime_and_memory_profile(cat)

    payload = {
        "paired_seeds": list(PAIRED_SEEDS),
        "curated_scenarios": curated_comparisons,
        "mixed_fuel_river_runs": mix_runs,
        "target_category_ignition_rates": category_summary,
        "sensitivity_high_wind_spread": sensitivity_results,
        "runtime_and_memory_profile_high_wind": profile_summary,
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE:", OUTPUT_JSON)
    print("Curated summary:")
    for sc_id, entry in curated_comparisons.items():
        s = entry["summary"]
        print(
            f"  {sc_id:22s} | aff off/on={s['mean_affected_off']}/{s['mean_affected_on']} "
            f"| spots={s['mean_spot_ignitions']} cross_w={s['mean_cross_water_spots']}"
        )
    print("Profile HIGH_WIND_SPREAD:", profile_summary)


if __name__ == "__main__":
    main()

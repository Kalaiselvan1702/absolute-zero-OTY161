"""Build a locally stored, georeferenced natural-colour terrain basemap PNG from
the repository's real offline Copernicus DEM GLO-30 (30 m) and ESA WorldCover 2021
(10 m) GeoTIFF windows — strictly aligned to the canonical EPSG:32643 64x64 grid
transform — plus an evidence-backed Mission 01 metadata JSON.

READ-ONLY on all files outside frontend/.
"""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent.parent / "public" / "fixtures"

# Canonical grid contract from data/metadata.json (immutable)
DST_CRS = "EPSG:32643"
DST_X0 = 681732.7343681813
DST_Y0 = 1265055.212027999
CELL_SIZE_M = 100.0
GRID_ROWS = 64
GRID_COLS = 64
DISPLAY_SCALE = 10  # 640x640 display texture matching exact 6400m x 6400m extent
OUT_H = GRID_ROWS * DISPLAY_SCALE
OUT_W = GRID_COLS * DISPLAY_SCALE
OUT_RES_M = CELL_SIZE_M / DISPLAY_SCALE  # 10 m display pixel (simulation remains 100 m/cell!)
DST_TRANSFORM = Affine(OUT_RES_M, 0.0, DST_X0, 0.0, -OUT_RES_M, DST_Y0)

# Natural-colour palette mapped from ESA WorldCover 2021 class codes (satellite-like muted Nilgiris tones)
WORLDCOVER_NATURAL_RGB: dict[int, tuple[int, int, int]] = {
    10: (40, 68, 43),    # Tree cover (shola / eucalyptus / dense evergreen)
    20: (78, 92, 54),    # Shrubland
    30: (106, 114, 68),  # Grassland (montane downs)
    40: (126, 116, 74),  # Cropland / tea-terrace agriculture
    50: (122, 116, 112), # Built-up (Ooty town footprint)
    60: (128, 118, 102), # Bare / sparse vegetation
    70: (185, 192, 198), # Snow / ice
    80: (28, 72, 106),   # Permanent water
    90: (66, 94, 72),    # Herbaceous wetland
    95: (48, 74, 52),    # Mangroves
    100: (96, 104, 80),  # Moss / lichen
}


def write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 numpy array to a lossless PNG using stdlib only."""
    h, w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows, level=9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dem_path = REPO_ROOT / "data/raw/real/copernicus/copernicus_dem_N11E076_window.tif"
    wc_path = REPO_ROOT / "data/raw/real/worldcover/esa_worldcover_2021_N09E075_window.tif"
    acq_path = REPO_ROOT / "data/raw/real/acquisition_manifest.json"
    bench_path = REPO_ROOT / "benchmarks/phase_7_2_4/results/benchmark_results.json"

    dem_dst = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    wc_dst = np.zeros((OUT_H, OUT_W), dtype=np.uint8)

    with rasterio.open(dem_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dem_dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=DST_TRANSFORM,
            dst_crs=DST_CRS,
            resampling=Resampling.bilinear,
        )

    with rasterio.open(wc_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=wc_dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=DST_TRANSFORM,
            dst_crs=DST_CRS,
            resampling=Resampling.nearest,
        )

    # Multi-directional hillshade from real Copernicus DEM GLO-30 (30 m)
    dzdy, dzdx = np.gradient(dem_dst, OUT_RES_M)
    slope = np.arctan(np.sqrt(dzdx * dzdx + dzdy * dzdy) * 1.9)
    aspect = np.arctan2(dzdy, -dzdx)

    def shade(az_deg: float, alt_deg: float) -> np.ndarray:
        az = np.deg2rad(az_deg)
        zen = np.deg2rad(90.0 - alt_deg)
        return np.clip(
            np.cos(zen) * np.cos(slope)
            + np.sin(zen) * np.sin(slope) * np.cos(az - aspect),
            0.0,
            1.0,
        )

    hs = 0.65 * shade(315.0, 38.0) + 0.35 * shade(45.0, 52.0)
    hs_gain = 0.56 + 0.72 * hs

    # Natural colour base from ESA WorldCover 2021 (10 m)
    rgb = np.zeros((OUT_H, OUT_W, 3), dtype=np.float32)
    rgb[:, :] = np.array([70, 82, 62], dtype=np.float32)
    for code, col in WORLDCOVER_NATURAL_RGB.items():
        mask = wc_dst == code
        if mask.any():
            rgb[mask] = np.array(col, dtype=np.float32)

    # Subtle micro-relief variation from real elevation so ridges & valleys read naturally
    e_min = float(np.nanmin(dem_dst))
    e_max = float(np.nanmax(dem_dst))
    e_norm = (dem_dst - e_min) / max(1.0, e_max - e_min)
    elev_tint = 0.90 + 0.20 * e_norm[:, :, None]

    # Subtle darker tactical contrast grade (preserves natural colour legibility beneath bright fire)
    rgb = rgb * hs_gain[:, :, None] * elev_tint * 0.92
    # Crisp slight ambient blue on deep water bodies
    water_mask = wc_dst == 80
    if water_mask.any():
        rgb[water_mask] = np.array([22, 64, 102], dtype=np.float32)

    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    out_png = OUT_DIR / "real_ooty_basemap.png"
    write_rgb_png(out_png, rgb_u8)

    # WorldCover class composition inside the canonical 6.4x6.4 km Ooty window
    unique, counts = np.unique(wc_dst, return_counts=True)
    wc_fracs = {
        str(int(u)): round(float(c) / float(OUT_H * OUT_W) * 100.0, 2)
        for u, c in zip(unique, counts)
        if int(u) != 0
    }

    acq = json.loads(acq_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    ss = bench.get("replication_and_seed_sensitivity", {})
    repro = bench.get("reproducibility_and_invariance", {})
    gates = bench.get("fail_closed_gate_checks", {})

    evidence_payload: dict[str, Any] = {
        "canonical_grid_contract": {
            "rows": GRID_ROWS,
            "cols": GRID_COLS,
            "cell_size_m": CELL_SIZE_M,
            "cell_area_ha": 1.0,
            "total_area_ha": 4096.0,
            "simulation_interval_minutes": 10,
            "standard_horizon_steps": 72,
            "standard_horizon_minutes": 720,
            "crs": DST_CRS,
            "transform": [100.0, 0.0, DST_X0, 0.0, -100.0, DST_Y0],
            "anchor_name": "Approximate Ooty / Nilgiris AOI",
            "anchor_lat": 11.41,
            "anchor_lon": 76.695,
        },
        "real_imagery_layer": {
            "file": "fixtures/real_ooty_basemap.png",
            "width_px": OUT_W,
            "height_px": OUT_H,
            "display_pixel_size_m": OUT_RES_M,
            "simulation_resolution_m": CELL_SIZE_M,
            "crs": DST_CRS,
            "acquired_at_utc": acq.get("acquired_at_utc"),
            "elevation_range_m": [round(e_min, 1), round(e_max, 1)],
            "worldcover_percent_by_code": wc_fracs,
            "sources": [
                {
                    "name": "Copernicus DEM GLO-30",
                    "native_resolution": "30 m (1 arc-sec)",
                    "crs": "EPSG:4326 -> EPSG:32643 (bilinear)",
                    "attribution": "© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the EU and ESA.",
                },
                {
                    "name": "ESA WorldCover 2021 v200",
                    "native_resolution": "10 m",
                    "crs": "EPSG:4326 -> EPSG:32643 (nearest)",
                    "attribution": "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.",
                },
            ],
            "scope_warning": "SUPPLEMENTARY GEOSPATIAL CONTEXT ONLY — Real DEM GLO-30 and ESA WorldCover 2021 layers are locally aligned to EPSG:32643 for visual context. They do NOT increase simulation resolution beyond 100 m/cell, and the active development simulation still runs on synthetic fuel, moisture, weather, and scenario fixtures.",
        },
        "benchmark_phase_7_2_4": {
            "suite_version": bench.get("benchmark_suite_version"),
            "timestamp_utc": bench.get("environment", {}).get("timestamp_utc"),
            "python_version": bench.get("environment", {}).get("python_version", "").split()[0],
            "deterministic_repeat_identical": repro.get("deterministic_repeat_identical"),
            "stochastic_crn_repeat_identical": repro.get("stochastic_crn_repeat_identical"),
            "input_order_invariant": repro.get("input_order_invariant"),
            "budget_truncated_rejected_default": gates.get("budget_truncated_rejected_default"),
            "zero_fire_rejected_default": gates.get("zero_fire_rejected_default"),
            "disjoint_r4_seed_sets_agree": ss.get("disjoint_r4_seed_sets_agree"),
            "distinct_winners_across_sweeps": ss.get("distinct_winners_across_sweeps", []),
            "seed_sweeps": [
                {
                    "name": sw.get("sweep_id") or sw.get("name"),
                    "replications": sw.get("replications") or sw.get("r"),
                    "seeds": sw.get("seeds"),
                    "winner": sw.get("official_winner_candidate_id") or sw.get("winner"),
                    "confirmatory": sw.get("confirmatory_inference") or sw.get("confirmatory"),
                    "holm_rejections": sw.get("holm_rejected_count"),
                }
                for sw in ss.get("sweeps", [])[:6]
            ],
            "note": "Offline benchmark evidence from benchmarks/phase_7_2_4/results/benchmark_results.json (read-only). Measures software correctness, runtime, and synthetic seed sensitivity — NOT real-world wildfire accuracy.",
        },
        "mission01_compliance_matrix": [
            {
                "id": "M01-1",
                "requirement": "Data preprocessing & multi-source integration",
                "status": "PARTIALLY IMPLEMENTED",
                "evidence": "Canonical 64×64 contract, real Copernicus DEM GLO-30 + ESA WorldCover 2021 ingestion (data/raw/real/, data/processed/real/), validation diagnostics (8 findings), provenance tags. Real fuel, moisture, local weather (ERA5-Land), and FIRMS observations remain unpopulated offline.",
            },
            {
                "id": "M01-2",
                "requirement": "Predictive intelligence (ignition risk & vulnerable regions)",
                "status": "PARTIALLY IMPLEMENTED",
                "evidence": "Heuristic ignition-risk index (0–100, NOT calibrated probability) and scenario-conditional vulnerability proxy exported from src/fireline/prediction/. Supervised ML calibration pipeline exists in code, but labelled historical fire events & protected-asset catalogues are UNAVAILABLE.",
            },
            {
                "id": "M01-3",
                "requirement": "Physics-based wildfire simulation",
                "status": "IMPLEMENTED",
                "evidence": "Reduced-order PhysicsInformedSpreadModel (wind, slope, fuel load, moisture, mass conservation) run on exact 64×64 / 100 m / 10 min / 72-step grid. Uncalibrated synthetic parameters; NOT validated against observed Ooty wildfires.",
            },
            {
                "id": "M01-4",
                "requirement": "Multi-agent firefighting coordination",
                "status": "IMPLEMENTED",
                "evidence": "MultiAgentController exports stable units (U01–U04), water-barrier traversability partitioning (WEST/EAST), A* shortest-path waypoints, capacity consumption, suppression events, and cooldown lifecycles.",
            },
            {
                "id": "M01-5",
                "requirement": "Resource optimisation (allocation & ranking)",
                "status": "PARTIALLY IMPLEMENTED",
                "evidence": "Phase 7.2 bounded first-step candidate generation, counterfactual evaluation, and weight-free 5-tier lexicographic ranking with mandatory anchors (no_new_dispatch, nearest_feasible). Phase 7.3 rolling-horizon optimisation is NOT implemented; no global optimality claimed.",
            },
            {
                "id": "M01-6",
                "requirement": "Interactive geospatial digital-twin visualisation",
                "status": "IMPLEMENTED",
                "evidence": "Offline Canvas 2D + SVG twin with real local Ooty DEM+WorldCover context toggle, exact 64×64 cell inspector, smooth display-only fire contours over exact categorical masks, wind vectors, unit routes, scale bar, CRS transform, and 72-step playback.",
            },
            {
                "id": "M01-7",
                "requirement": "Quantitative performance evaluation & fair comparison",
                "status": "IMPLEMENTED",
                "evidence": "Same-checkpoint / same-scenario / same-horizon counterfactual comparisons, unavailable values preserved as null/UNAVAILABLE, explicit confirmatory inference suppression, and Phase 7.2.4 CRN + seed-sensitivity benchmark evidence.",
            },
            {
                "id": "M01-8",
                "requirement": "Real-world Ooty/Nilgiris wildfire validation",
                "status": "NOT AVAILABLE / BLOCKED",
                "evidence": "No measured local fuel maps, real-time/historical 10-min fire perimeters, or NASA FIRMS MAP_KEY / ERA5-Land CDS credentials in offline workspace. Explicitly disclosed as unperformed.",
            },
            {
                "id": "M01-9",
                "requirement": "Phase 7.3 rolling-horizon adaptive re-planning",
                "status": "NOT IMPLEMENTED",
                "evidence": "Explicitly out of scope for this frontend MVP and current backend milestone.",
            },
            {
                "id": "M01-10",
                "requirement": "Live HTTP backend API / streaming telemetry",
                "status": "NOT AVAILABLE / BLOCKED",
                "evidence": "No HTTP API server exists in src/fireline/. Frontend uses StaticFixtureAdapter over offline Python JSON exports and keeps HttpFirelineAdapter as an honest unimplemented stub.",
            },
        ],
    }

    out_json = OUT_DIR / "mission01_evidence.json"
    out_json.write_text(json.dumps(evidence_payload, indent=2), encoding="utf-8")
    print(f"Wrote real_ooty_basemap.png ({out_png.stat().st_size // 1024} KB), elev=[{e_min:.1f}, {e_max:.1f}] m")
    print(f"Wrote mission01_evidence.json ({out_json.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

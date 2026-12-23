"""Focused 10-point geospatial alignment & water-mask regression test suite.

Run:
    .\\.venv\\Scripts\\python.exe frontend\\scripts\\verify_geospatial_invariants.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from fireline import (
    EstimatedFuelWeatherProfile,
    FuelPolicy,
    IgnitionEvent,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    SimulationConfig,
    load_dev_dataset,
    load_real_dataset,
    run_simulation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES = Path(__file__).resolve().parent.parent / "public" / "fixtures"


def _decode_rle(rle: list[int], total: int = 4096) -> np.ndarray:
    out = np.zeros(total, dtype=np.uint8)
    pos = 0
    for i in range(0, len(rle), 2):
        val, cnt = rle[i], rle[i + 1]
        out[pos : min(pos + cnt, total)] = val
        pos += cnt
    return out


def _sha256_mask(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).astype(np.uint8).tobytes()).hexdigest()[:16]


def _check_compat(a: dict, b: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for k in ("dataset_id", "grid_rows", "grid_cols", "crs", "burnable_mask_sha256", "water_mask_sha256"):
        if a.get(k) != b.get(k):
            reasons.append(f"{k} mismatch: {a.get(k)} != {b.get(k)}")
    if abs(a.get("cell_size_m", -1) - b.get("cell_size_m", -2)) > 1e-6:
        reasons.append("cell_size_m mismatch")
    if any(abs(x - y) > 1e-6 for x, y in zip(a.get("transform", []), b.get("transform", []))):
        reasons.append("transform mismatch")
    return len(reasons) == 0, reasons


def main() -> None:
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    synth_t = json.loads((FIXTURES / "terrain.json").read_text(encoding="utf-8"))
    real_t = json.loads((FIXTURES / "real_ooty_terrain.json").read_text(encoding="utf-8"))

    # TEST 1: Water cells are NON_BURNABLE in EVERY exported terrain & frame across Mode A and Mode C
    for label, terr, scen_files in [
        (
            "Mode A (Synthetic)",
            synth_t,
            [
                "S01_SINGLE_IGNITION.json",
                "S02_WIND_SHIFT.json",
                "S03_DRY_FUEL.json",
                "S04_MULTI_IGNITION_CORRECTED_DEMO.json",
            ],
        ),
        ("Mode C (Real Ooty)", real_t, ["REAL_OOTY_SW_ESTIMATED_DEMO.json"]),
    ]:
        bm = _decode_rle(terr["layers"]["burnable_mask"])
        lc = _decode_rle(terr["layers"]["landcover_code"])
        water = lc == 80
        assert int((bm[water] != 0).sum()) == 0, f"{label}: water cell marked burnable!"
        assert _sha256_mask(bm) == terr["dataset_identity"]["burnable_mask_sha256"], f"{label}: burnable SHA mismatch!"
        assert _sha256_mask(water.astype(np.uint8)) == terr["dataset_identity"]["water_mask_sha256"], f"{label}: water SHA mismatch!"

        for sf in scen_files:
            sc = json.loads((FIXTURES / "scenarios" / sf).read_text(encoding="utf-8"))
            ok, reasons = _check_compat(terr["dataset_identity"], sc["dataset_identity"])
            assert ok, f"{label} {sf}: identity mismatch {reasons}"
            for run in sc["runs"]:
                ok_r, r_reasons = _check_compat(terr["dataset_identity"], run["dataset_identity"])
                assert ok_r, f"{label} {sf}/{run['run_id']}: run identity mismatch {r_reasons}"
                prev_cs = None
                for f in run["frames"]:
                    cs = _decode_rle(f["cell_state_rle"])
                    # No active/burned/suppressed on ANY non-burnable cell (water or built-up)
                    nb_bad = int(np.isin(cs[bm == 0], [2, 3, 4]).sum())
                    w_bad = int(np.isin(cs[water], [2, 3, 4]).sum())
                    assert nb_bad == 0, f"{sf}/{run['run_id']} step {f['step']}: {nb_bad} non-burnable violations!"
                    assert w_bad == 0, f"{sf}/{run['run_id']} step {f['step']}: {w_bad} water violations!"
                    # TEST 3: No spread transition enters a non-burnable cell
                    if prev_cs is not None:
                        entered_nb = int(((prev_cs == 0) & (cs != 0)).sum())
                        assert entered_nb == 0, f"{sf}/{run['run_id']} step {f['step']}: spread entered non-burnable!"
                    prev_cs = cs
    print("[PASS] 1 & 3: Water & non-burnable invariant holds across ALL exported Mode A & Mode C frames (0 violations).")

    # TEST 2: Real Python engine strictly rejects ignitions on water / non-burnable cells
    rds = load_real_dataset(REPO_ROOT / "data/raw/real")
    rlc = rds.layers["landcover_code"].data
    wr, wc = np.nonzero(rlc == 80)
    br, bc = np.nonzero(rlc == 50)
    prof = EstimatedFuelWeatherProfile(
        profile_name="test_est",
        landcover_fuel_load_kg_m2={10: 1.5, 30: 0.7},
        fuel_moisture_pct=12.0,
        wind_speed_m_s=5.0,
        wind_direction_from_deg=245.0,
    )
    for tag, (r, c) in [("water", (int(wr[0]), int(wc[0]))), ("built_up", (int(br[0]), int(bc[0])))]:
        res_bad = run_simulation(
            rds,
            ignitions=[IgnitionEvent(event_id=f"bad_{tag}", row=r, col=c, step=0)],
            config=SimulationConfig(horizon_steps=2, fuel_policy=FuelPolicy.ABSTRACT_DEMO_FUEL),
            spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO, estimated_profile=prof),
        )
        assert res_bad.ignition_records[0].status.value == "REJECTED", f"Real {tag} ignition was NOT rejected!"
    print("[PASS] 2: Python engine strictly rejects ignitions on real Ooty water (code=80) and built-up (code=50).")

    # TEST 4: Fire contours/glow clipping code guard in DigitalTwinMap.tsx
    map_src = (Path(__file__).resolve().parent.parent / "src/components/map/DigitalTwinMap.tsx").read_text(encoding="utf-8")
    assert "ctx.clip()" in map_src and "burnable_mask[r * cols + c] === 1" in map_src, "Missing Canvas burnable_mask clip!"
    print("[PASS] 4: DigitalTwinMap.tsx enforces Canvas ctx.clip() to authoritative burnable_mask === 1.")

    # TEST 5 & 6: Cross-dataset compatibility check MUST FAIL CLOSED between synthetic & real Ooty!
    cross_ok, cross_reasons = _check_compat(synth_t["dataset_identity"], real_t["dataset_identity"])
    assert not cross_ok, "Cross-dataset compatibility MUST fail closed!"
    assert any("dataset_id" in x for x in cross_reasons) and any("burnable_mask_sha256" in x for x in cross_reasons)
    print(f"[PASS] 5 & 6: Cross-dataset mixing fails closed with {len(cross_reasons)} detected mismatches: {cross_reasons[:2]}")

    # TEST 7: Synthetic Mode A manifest & all 4 scenarios registered
    mode_a_scens = [s for s in manifest["scenarios"] if s.get("dataset_id") == "synthetic_dev_v0_1"]
    assert len(mode_a_scens) == 4, f"Expected 4 synthetic scenarios, got {len(mode_a_scens)}"
    print("[PASS] 7: Mode A (Synthetic Development) retains all 4 scenarios with matching dataset_id.")

    # TEST 8: Real Ooty Mode B terrain & Mode C run registered separately with real basemap
    assert "real_ooty_public_v1" in manifest["datasets"]
    assert (FIXTURES / "real_ooty_basemap.png").exists()
    assert (FIXTURES / "real_ooty_terrain.json").exists()
    assert "MODE_B_REAL_CONTEXT" in (Path(__file__).resolve().parent.parent / "src/state/CommandContext.tsx").read_text(encoding="utf-8")
    print("[PASS] 8: Mode B (Real Ooty Context-Only) & Mode C (Real Ooty Demo Sim) properly registered and separated.")

    # TEST 9: Unit route waypoints never cross water cells (code=80) in Mode A or Mode C!
    for terr, scen_files in [
        (synth_t, ["S01_SINGLE_IGNITION.json", "S02_WIND_SHIFT.json", "S04_MULTI_IGNITION_CORRECTED_DEMO.json"]),
        (real_t, ["REAL_OOTY_SW_ESTIMATED_DEMO.json"]),
    ]:
        lc = _decode_rle(terr["layers"]["landcover_code"])
        for sf in scen_files:
            sc = json.loads((FIXTURES / "scenarios" / sf).read_text(encoding="utf-8"))
            for run in sc["runs"]:
                for rk, rt in run.get("routes", {}).items():
                    for r, c in rt.get("waypoints", []):
                        assert lc[r * 64 + c] != 80, f"{sf}/{run['run_id']}/{rk}: route crosses water at ({r},{c})!"
    print("[PASS] 9: Every exported unit route waypoint strictly avoids water barriers (code=80).")

    # TEST 10: Exact CellInspector indexing parity against Python authoritative arrays
    ds = load_dev_dataset()
    synth_lc_json = _decode_rle(synth_t["layers"]["landcover_code"]).reshape(64, 64)
    real_lc_json = _decode_rle(real_t["layers"]["landcover_code"]).reshape(64, 64)
    assert np.array_equal(synth_lc_json, ds.layers["landcover_code"].data), "Synthetic landcover index mismatch!"
    assert np.array_equal(real_lc_json, rds.layers["landcover_code"].data), "Real Ooty landcover index mismatch!"
    print("[PASS] 10: Exported raster arrays match authoritative Python 64×64 arrays cell-for-cell (exact index parity).")
    print("\nALL 10/10 GEOSPATIAL ALIGNMENT & WATER-MASK REGRESSION CHECKS PASSED.")


if __name__ == "__main__":
    main()

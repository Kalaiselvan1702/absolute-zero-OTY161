"""Regression tests for Phase 9 scientific disclosure & unavailable-exposure contracts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fireline.analyst.config import AdaptionSettings
from fireline.analyst.service import OpsAnalystService
from fireline.api.blackout_service import _extract_terrain_elevation_slope
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.api.server import FirelineAppState, create_api_server

REPO_ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_DISCLOSURE = (
    "FIRELINE uses physics-informed wildfire simulation models, but the model parameters "
    "have not yet been sufficiently calibrated against real-world wildfire observations. "
    "Simulation outputs should therefore be interpreted as experimental estimates, "
    "not validated real-world predictions."
)
PROTECTED_REGION_DISCLOSURE = (
    "Protected-region vulnerability exposure is currently unavailable. "
    "FIRELINE does not yet provide a validated quantitative assessment of exposure or risk "
    "to protected regions."
)


def _http_json(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture(scope="module")
def disclosure_api_server():
    analyst = OpsAnalystService(AdaptionSettings(enabled=False))
    state = FirelineAppState(analyst=analyst)
    server = create_api_server("127.0.0.1", 0, app_state=state)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_ooty_terrain_never_substitutes_zero_for_unavailable_vulnerability() -> None:
    cat = AuthoritativeCatalogue()
    payload = cat.get_terrain_payload("real_ooty_public_v1")

    assert payload["calibration_status"] == "UNCALIBRATED"
    assert payload["protected_region_vuln_exposure"] == "UNAVAILABLE"
    assert payload["vulnerability_semantics"] == "ASSET_AND_EXPOSURE_DATA_UNAVAILABLE"
    vuln_arr = payload["layers"]["vulnerability_score_s01_proxy"]
    assert len(vuln_arr) == 4096
    assert sum(1 for v in vuln_arr if v is None) == 4096
    assert sum(1 for v in vuln_arr if v == 0.0) == 0
    assert all(v is None for v in vuln_arr), (
        "Real Ooty vulnerability_score_s01_proxy must serialize None/null rather than 0.0."
    )

    prov_by_name = {row["name"]: row for row in payload["layer_provenance"]}
    assert "protected_assets_catalogue" in prov_by_name
    pac = prov_by_name["protected_assets_catalogue"]
    assert pac["kind"] == "UNAVAILABLE"
    assert pac["provenance"] == "UNAVAILABLE"
    assert pac["source_name"] == "UNAVAILABLE"
    assert pac["coverage_pct"] is None
    assert pac["nodata_pct"] is None
    assert pac["coverage_status"] == "UNAVAILABLE"


def test_synthetic_terrain_reports_unavailable_protected_assets_provenance() -> None:
    cat = AuthoritativeCatalogue()
    payload = cat.get_terrain_payload("synthetic_dev_v0_1")

    assert payload["calibration_status"] == "UNCALIBRATED"
    assert payload["protected_region_vuln_exposure"] == "UNAVAILABLE"

    # Legitimate measured 0.0 values on unreached/non-burnable cells must be preserved unchanged.
    vuln_arr = payload["layers"]["vulnerability_score_s01_proxy"]
    assert len(vuln_arr) == 4096
    assert any(v == 0.0 for v in vuln_arr)
    assert any(isinstance(v, float) and v > 0.0 for v in vuln_arr)

    prov_by_name = {row["name"]: row for row in payload["layer_provenance"]}
    assert "protected_assets_catalogue" in prov_by_name
    pac = prov_by_name["protected_assets_catalogue"]
    assert pac["kind"] == "UNAVAILABLE"
    assert pac["provenance"] == "UNAVAILABLE"
    assert pac["source_name"] == "UNAVAILABLE"
    assert pac["coverage_pct"] is None
    assert pac["nodata_pct"] is None
    assert pac["coverage_status"] == "UNAVAILABLE"


def test_blackout_extract_terrain_elevation_slope_masks_missing_elevation() -> None:
    coords = []
    terrain_rows = []
    for r in range(64):
        for c in range(64):
            cid = r * 64 + c
            coords.append({"cell_id": cid, "row": r, "col": c})
            # Leave row 0..3 missing (NaN / sentinel) and populate the rest with a planar slope
            if r < 2:
                elev = np.nan
            elif r < 4:
                elev = -999.0
            else:
                elev = 1800.0 + 10.0 * r + 5.0 * c
            terrain_rows.append({"cell_id": cid, "elevation": elev, "elevation_unit": "m"})

    cell_coords_df = pd.DataFrame(coords)
    terrain_df = pd.DataFrame(terrain_rows)
    elev_out, slope_out = _extract_terrain_elevation_slope(terrain_df, cell_coords_df)

    assert len(elev_out) == 4096
    assert len(slope_out) == 4096
    for idx, (e_val, s_val) in enumerate(zip(elev_out, slope_out)):
        r = idx // 64
        if r < 4:
            assert e_val is None
            assert s_val is None, f"Expected None slope when raw elevation is missing at row {r}"
        else:
            assert e_val is not None
            assert s_val is not None and s_val > 0.0


@pytest.mark.parametrize("scenario_id", ["WOODLAND_BASELINE", "TERRAIN_BOUNDARIES"])
def test_session_and_bundle_payloads_expose_explicit_uncalibrated_and_unavailable_disclosures(
    disclosure_api_server: str,
    scenario_id: str,
) -> None:
    code, created = _http_json(
        disclosure_api_server,
        "POST",
        "/api/simulations",
        {"scenario_id": scenario_id, "horizon_steps": 16, "policy_mode": "no_new_dispatch"},
    )
    assert code == 201
    assert created["calibration_status"] == "UNCALIBRATED"
    assert created["asset_exposure_status"] == "ASSET_EXPOSURE_DATA_UNAVAILABLE"
    assert created["protected_region_vuln_exposure"] == "UNAVAILABLE"
    assert created["live_run"]["calibration_status"] == "UNCALIBRATED"
    assert created["live_run"]["asset_exposure_status"] == "ASSET_EXPOSURE_DATA_UNAVAILABLE"
    assert created["live_run"]["protected_region_vuln_exposure"] == "UNAVAILABLE"

    sid = created["session_id"]
    code_ex, executed = _http_json(
        disclosure_api_server,
        "POST",
        f"/api/simulations/{sid}/execute",
        {"include_comparison": True},
    )
    assert code_ex == 200
    assert executed["calibration_status"] == "UNCALIBRATED"
    assert executed["protected_region_vuln_exposure"] == "UNAVAILABLE"

    bundle = executed["scenario_bundle"]
    assert bundle["calibration_status"] == "UNCALIBRATED"
    assert bundle["asset_exposure_status"] == "ASSET_EXPOSURE_DATA_UNAVAILABLE"
    assert bundle["protected_region_vuln_exposure"] == "UNAVAILABLE"
    for run in bundle["runs"]:
        assert run["calibration_status"] == "UNCALIBRATED"
        assert run["asset_exposure_status"] == "ASSET_EXPOSURE_DATA_UNAVAILABLE"
        assert run["protected_region_vuln_exposure"] == "UNAVAILABLE"

    opt = bundle["optimization"]
    if opt is not None:
        assert opt["calibration_status"] == "UNCALIBRATED"
        assert opt["effective_asset_tier_enabled"] is False
        assert opt["protected_region_vuln_exposure"] == "UNAVAILABLE"


def test_documentation_contains_verbatim_scientific_disclosures() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert CALIBRATION_DISCLOSURE in readme
    assert PROTECTED_REGION_DISCLOSURE in readme

    val_doc = (REPO_ROOT / "docs" / "PHASE9_FINAL_INTEGRATED_VALIDATION.md").read_text(
        encoding="utf-8"
    )
    assert CALIBRATION_DISCLOSURE in val_doc
    assert PROTECTED_REGION_DISCLOSURE in val_doc
    assert "**Decision:** **CONDITIONAL GO**" in val_doc

    arch_idx = (REPO_ROOT / "docs" / "ARCHITECTURE_INDEX.md").read_text(encoding="utf-8")
    assert "-BLACKOUT" not in arch_idx
    assert "- BLACKOUT" in arch_idx


def _find_esbuild_bin() -> Path | None:
    bin_dir = REPO_ROOT / "frontend" / "node_modules" / ".bin"
    candidates = [bin_dir / "esbuild.cmd", bin_dir / "esbuild"] if os.name == "nt" else [bin_dir / "esbuild"]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def test_frontend_typed_array_null_to_nan_and_fixture_guards(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    esbuild_bin = _find_esbuild_bin()
    if node_bin is None or esbuild_bin is None:
        pytest.skip("Node.js or frontend/node_modules/.bin/esbuild not available")

    format_ts = (REPO_ROOT / "frontend" / "src" / "utils" / "format.ts").as_posix()
    color_scales_ts = (REPO_ROOT / "frontend" / "src" / "utils" / "colorScales.ts").as_posix()
    adapter_ts = (REPO_ROOT / "frontend" / "src" / "adapters" / "StaticFixtureAdapter.ts").as_posix()
    fixtures_dir = (REPO_ROOT / "frontend" / "public" / "fixtures").as_posix()

    entry_ts = tmp_path / "verify_frontend_guards.ts"
    bundle_mjs = tmp_path / "verify_frontend_guards.mjs"
    entry_ts.write_text(
        f"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {{ finiteRange, hasFiniteValues, toFloat32 }} from '{format_ts}';
import {{ sampleRamp, UNAVAILABLE_CELL_RGB, VULNERABILITY_RAMP }} from '{color_scales_ts}';
import {{ StaticFixtureAdapter }} from '{adapter_ts}';

// 1. Raw Float32Array([null])[0] === 0 vs toFloat32 preserving 0 and mapping null/undefined/NaN -> NaN
const rawNullArr = new Float32Array([null as unknown as number]);
assert.equal(rawNullArr[0], 0);

const converted = toFloat32([null, undefined as unknown as number, Number.NaN, 0, 12.5]);
assert.equal(converted.length, 5);
assert.ok(Number.isNaN(converted[0]));
assert.ok(Number.isNaN(converted[1]));
assert.ok(Number.isNaN(converted[2]));
assert.equal(converted[3], 0);
assert.equal(converted[4], 12.5);

// 2. hasFiniteValues & finiteRange on all-NaN buffers
const allNaN = toFloat32(new Array(4096).fill(null));
assert.equal(hasFiniteValues(allNaN), false);
const range = finiteRange(allNaN);
assert.equal(range.length, 2);
assert.ok(Number.isNaN(range[0]) && Number.isNaN(range[1]));

// 3. sampleRamp(VULNERABILITY_RAMP, NaN) returns UNAVAILABLE_CELL_RGB [32, 38, 46]
const nanRgb = sampleRamp(VULNERABILITY_RAMP, Number.NaN);
assert.deepEqual(nanRgb, UNAVAILABLE_CELL_RGB);
assert.deepEqual(nanRgb, [32, 38, 46]);
assert.notDeepEqual(nanRgb, VULNERABILITY_RAMP[0][1]);
assert.notDeepEqual(nanRgb, VULNERABILITY_RAMP[VULNERABILITY_RAMP.length - 1][1]);

// 4. StaticFixtureAdapter.loadTerrain('real_ooty_public_v1') on real fixture AND simulated legacy 0.0 data
const fixturesRoot = '{fixtures_dir}';
const manifestJson = JSON.parse(fs.readFileSync(path.join(fixturesRoot, 'manifest.json'), 'utf8'));
const realOotyJson = JSON.parse(fs.readFileSync(path.join(fixturesRoot, 'real_ooty_terrain.json'), 'utf8'));

function makeFetchMock(terrainPayload: unknown) {{
  return async (input: string | URL) => {{
    const url = String(input);
    if (url.endsWith('fixtures/manifest.json')) {{
      return new Response(JSON.stringify(manifestJson), {{ status: 200 }});
    }}
    if (url.endsWith('real_ooty_terrain.json')) {{
      return new Response(JSON.stringify(terrainPayload), {{ status: 200 }});
    }}
    return new Response('Not found', {{ status: 404 }});
  }};
}}

async function verifyAdapterPayload(terrainPayload: unknown) {{
  (globalThis as Record<string, unknown>).fetch = makeFetchMock(terrainPayload);
  const adapter = new StaticFixtureAdapter();
  const decoded = await adapter.loadTerrain('real_ooty_public_v1');
  const vuln = decoded.layers.vulnerability_score_s01_proxy;
  assert.equal(vuln.length, 4096);
  let nanCount = 0;
  let zeroCount = 0;
  for (let i = 0; i < vuln.length; i++) {{
    if (Number.isNaN(vuln[i])) nanCount++;
    if (vuln[i] === 0) zeroCount++;
  }}
  assert.equal(nanCount, 4096);
  assert.equal(zeroCount, 0);
  assert.equal(hasFiniteValues(vuln), false);
  const pac = decoded.layer_provenance.find((r) => r.name === 'protected_assets_catalogue');
  assert.ok(pac);
  assert.equal(pac.kind, 'UNAVAILABLE');
  assert.equal(pac.coverage_pct, null);
  assert.equal(pac.nodata_pct, null);
}}

await verifyAdapterPayload(realOotyJson);

const legacyZeroPayload = {{
  ...realOotyJson,
  layers: {{
    ...realOotyJson.layers,
    vulnerability_score_s01_proxy: new Array(4096).fill(0.0),
  }},
  layer_provenance: (realOotyJson.layer_provenance as Array<Record<string, unknown>>).filter(
    (r) => r.name !== 'protected_assets_catalogue',
  ),
}};
await verifyAdapterPayload(legacyZeroPayload);
console.log('FRONTEND_GUARDS_OK');
""",
        encoding="utf-8",
    )

    build_res = subprocess.run(
        [
            str(esbuild_bin),
            str(entry_ts),
            "--bundle",
            "--platform=node",
            "--format=esm",
            '--define:import.meta.env={"BASE_URL":"/"}',
            f"--outfile={bundle_mjs}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_res.returncode == 0, f"esbuild failed:\n{build_res.stderr}\n{build_res.stdout}"

    node_res = subprocess.run(
        [node_bin, str(bundle_mjs)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert node_res.returncode == 0, f"node failed:\n{node_res.stderr}\n{node_res.stdout}"
    assert "FRONTEND_GUARDS_OK" in node_res.stdout


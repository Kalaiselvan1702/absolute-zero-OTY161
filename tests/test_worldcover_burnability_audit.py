"""Phase 2.1 scientific audit tests covering all 11 ESA WorldCover 2021 classes."""
from __future__ import annotations

import numpy as np

from fireline import (
    ESA_WORLDCOVER_2021_LABELS,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    WorldCoverBurnabilityPolicy,
    derive_burnable_mask_from_worldcover,
)


def _all_classes_layer() -> Layer2D:
    codes = sorted(ESA_WORLDCOVER_2021_LABELS.keys()) + [0, 111, 255]
    arr = np.full((16, 16), 10, dtype=np.uint16)
    for idx, code in enumerate(codes):
        arr[0, idx] = code
    prov = LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name="fixture_all_worldcover_classes",
        units="ESA WorldCover class code",
    )
    return Layer2D(
        name="landcover_code",
        data=arr,
        units="ESA WorldCover class code",
        provenance=prov,
        is_categorical=True,
    )


def test_all_11_worldcover_classes_default_conservative_policy() -> None:
    layer = _all_classes_layer()
    bm, findings = derive_burnable_mask_from_worldcover(layer)
    codes = sorted(ESA_WORLDCOVER_2021_LABELS.keys()) + [0, 111, 255]

    expected_default = {
        10: 1,   # Tree cover
        20: 1,   # Shrubland
        30: 1,   # Grassland
        40: 1,   # Cropland
        50: 0,   # Built-up (always excluded)
        60: 0,   # Bare/sparse (conservative default: excluded)
        70: 0,   # Snow/ice (always excluded)
        80: 0,   # Permanent water (always excluded)
        90: 0,   # Herbaceous wetland (conservative default: excluded)
        95: 0,   # Mangroves (conservative default: excluded)
        100: 0,  # Moss/lichen (conservative default: excluded)
        0: 0,    # Unknown
        111: 0,  # Unknown
        255: 0,  # Unknown
    }
    for idx, code in enumerate(codes):
        assert int(bm.data[0, idx]) == expected_default[code], f"Mismatch for class {code}"

    # Verify heuristic labelling & audit diagnostic
    assert "heuristic" in bm.provenance.source_name.lower()
    assert "does not measure fuel load" in bm.provenance.limitations.lower()
    policy_findings = [f for f in findings if f.code == "WORLDCOVER_BURNABILITY_POLICY_APPLIED"]
    assert len(policy_findings) == 1
    assert policy_findings[0].details["present_class_counts"]["95"] == 1
    assert any(f.code == "WORLDCOVER_UNKNOWN_CLASS_CODES" for f in findings)
    assert any(f.code == "BURNABLE_MASK_UNKNOWN_CLASS_EXCLUDED" for f in findings)


def test_explicit_worldcover_policy_opt_ins_never_unlock_water_builtup_snow_unknown() -> None:
    layer = _all_classes_layer()
    pol = WorldCoverBurnabilityPolicy(
        bare_sparse_burnable=True,
        wetland_burnable=True,
        mangroves_burnable=True,
        moss_lichen_burnable=True,
    )
    bm, _ = derive_burnable_mask_from_worldcover(layer, policy=pol)
    codes = sorted(ESA_WORLDCOVER_2021_LABELS.keys()) + [0, 111, 255]
    for idx, code in enumerate(codes):
        if code in (50, 70, 80, 0, 111, 255):
            assert int(bm.data[0, idx]) == 0, f"Class {code} must stay non-burnable"
        else:
            assert int(bm.data[0, idx]) == 1, f"Opted-in class {code} should be 1"

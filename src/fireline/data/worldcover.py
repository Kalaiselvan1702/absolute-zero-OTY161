"""ESA WorldCover 2021 vocabulary validation and explicit candidate burnability policy.

Important scientific distinction:
    A WorldCover-derived mask is a *land-cover-based candidate burnability heuristic*.
    It does NOT measure fuel load (kg/m^2), fuel moisture (%), canopy bulk density,
    or actual combustion potential.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fireline.contracts.layers import ESA_WORLDCOVER_2021_LABELS, Layer2D
from fireline.contracts.provenance import LayerProvenance, ProvenanceKind
from fireline.contracts.validation import FindingSeverity, ValidationFinding

WORLDCOVER_2021_CODES: frozenset[int] = frozenset(ESA_WORLDCOVER_2021_LABELS.keys())
WORLDCOVER_ALWAYS_NON_BURNABLE_CODES: frozenset[int] = frozenset({50, 70, 80})
WORLDCOVER_CORE_VEGETATION_CODES: frozenset[int] = frozenset({10, 20, 30, 40})
WORLDCOVER_POLICY_CONTROLLED_CODES: frozenset[int] = frozenset({60, 90, 95, 100})

# Backward-compatible constant aliases for default conservative policy.
WORLDCOVER_NON_BURNABLE_CODES: frozenset[int] = frozenset({50, 60, 70, 80, 90, 95, 100})
WORLDCOVER_BURNABLE_CODES: frozenset[int] = WORLDCOVER_CORE_VEGETATION_CODES


@dataclass(frozen=True)
class WorldCoverBurnabilityPolicy:
    """Explicit policy mapping ESA WorldCover 2021 classes to candidate burnability.

    Scientific defaults are conservative:
        - Water (80), Built-up (50), Snow/ice (70): ALWAYS non-burnable (0).
        - Tree cover (10), Shrubland (20), Grassland (30), Cropland (40):
          candidate vegetation fuel (1).
        - Bare/sparse (60), Herbaceous wetland (90), Mangroves (95), Moss/lichen (100):
          default EXCLUDED (0) until explicitly opted in, because they should not be
          silently treated as physically verified upland fuel.
        - Unknown class codes outside the 11 official codes: ALWAYS excluded (0)
          with warning diagnostics.
    """

    bare_sparse_burnable: bool = False
    wetland_burnable: bool = False
    mangroves_burnable: bool = False
    moss_lichen_burnable: bool = False

    def class_mapping(self) -> dict[int, int]:
        """Return explicit mapping for every official ESA WorldCover 2021 class code."""
        return {
            10: 1,                                         # Tree cover
            20: 1,                                         # Shrubland
            30: 1,                                         # Grassland
            40: 1,                                         # Cropland
            50: 0,                                         # Built-up (always non-burnable)
            60: 1 if self.bare_sparse_burnable else 0,     # Bare / sparse vegetation
            70: 0,                                         # Snow and ice (always non-burnable)
            80: 0,                                         # Permanent water (always non-burnable)
            90: 1 if self.wetland_burnable else 0,         # Herbaceous wetland
            95: 1 if self.mangroves_burnable else 0,       # Mangroves
            100: 1 if self.moss_lichen_burnable else 0,    # Moss and lichen
        }

    def to_dict(self) -> dict[str, Any]:
        """Return serializable audit description of the active policy."""
        mapping = self.class_mapping()
        return {
            "policy_name": "WorldCoverBurnabilityPolicy",
            "nature": "land-cover-based candidate burnability heuristic (NOT measured fuel)",
            "bare_sparse_burnable": self.bare_sparse_burnable,
            "wetland_burnable": self.wetland_burnable,
            "mangroves_burnable": self.mangroves_burnable,
            "moss_lichen_burnable": self.moss_lichen_burnable,
            "class_policy": {
                str(code): {
                    "label": ESA_WORLDCOVER_2021_LABELS[code],
                    "candidate_burnable": mapping[code],
                }
                for code in sorted(mapping)
            },
            "unknown_class_policy": "always excluded (0) with WARNING diagnostic",
        }


def validate_worldcover_layer(layer: Layer2D) -> list[ValidationFinding]:
    """Validate ESA WorldCover class codes without remapping unknown codes."""
    findings: list[ValidationFinding] = []
    valid = layer.data[layer.valid_mask] if layer.valid_mask is not None else layer.data
    if valid.size == 0:
        return findings

    codes, counts = np.unique(valid, return_counts=True)
    unknown_counts: dict[str, int] = {}
    for code, count in zip(codes, counts):
        code_int = int(code)
        if code_int not in WORLDCOVER_2021_CODES:
            unknown_counts[str(code_int)] = int(count)

    if unknown_counts:
        findings.append(
            ValidationFinding(
                code="WORLDCOVER_UNKNOWN_CLASS_CODES",
                severity=FindingSeverity.WARNING,
                component="worldcover",
                message=(
                    f"Land-cover layer {layer.name!r} contains class codes outside the "
                    f"ESA WorldCover 2021 vocabulary: {unknown_counts}. "
                    "Codes preserved verbatim without silent remapping."
                ),
                details={"layer": layer.name, "unknown_code_counts": unknown_counts},
            )
        )
    return findings


def derive_burnable_mask_from_worldcover(
    landcover: Layer2D,
    *,
    policy: WorldCoverBurnabilityPolicy | None = None,
) -> tuple[Layer2D, list[ValidationFinding]]:
    """Derive a conservative candidate burnability heuristic mask from ESA WorldCover.

    Does NOT measure fuel load, fuel moisture, or actual combustion potential.
    """
    pol = policy or WorldCoverBurnabilityPolicy()
    mapping = pol.class_mapping()
    burnable_codes = sorted(code for code, flag in mapping.items() if flag == 1)

    findings = validate_worldcover_layer(landcover)
    arr = landcover.data
    valid_mask = (
        landcover.valid_mask.copy()
        if landcover.valid_mask is not None
        else np.ones(arr.shape, dtype=bool)
    )

    burnable_arr = np.zeros(arr.shape, dtype=np.uint8)
    burnable_arr[np.isin(arr, burnable_codes) & valid_mask] = 1

    # Record per-class counts and exact applied policy for reproducibility audits.
    present_vals = arr[valid_mask]
    present_counts: dict[str, int] = {}
    if present_vals.size > 0:
        uniq_c, cnts = np.unique(present_vals, return_counts=True)
        present_counts = {str(int(c)): int(n) for c, n in zip(uniq_c, cnts)}

    findings.append(
        ValidationFinding(
            code="WORLDCOVER_BURNABILITY_POLICY_APPLIED",
            severity=FindingSeverity.INFO,
            component="worldcover",
            message=(
                "Derived land-cover-based candidate burnability heuristic mask using "
                f"WorldCoverBurnabilityPolicy (candidate_burnable_codes={burnable_codes}). "
                "Does NOT measure fuel load, fuel moisture, or combustion potential."
            ),
            details={
                "policy": pol.to_dict(),
                "source_layer": landcover.name,
                "present_class_counts": present_counts,
                "candidate_burnable_cells": int(burnable_arr[valid_mask].sum()) if valid_mask.any() else 0,
                "excluded_cells": int((burnable_arr[valid_mask] == 0).sum()) if valid_mask.any() else 0,
            },
        )
    )

    unknown_mask = valid_mask & (~np.isin(arr, list(WORLDCOVER_2021_CODES)))
    if unknown_mask.any():
        unknown_codes = sorted(int(c) for c in np.unique(arr[unknown_mask]))
        findings.append(
            ValidationFinding(
                code="BURNABLE_MASK_UNKNOWN_CLASS_EXCLUDED",
                severity=FindingSeverity.WARNING,
                component="worldcover",
                message=(
                    f"{int(unknown_mask.sum())} cell(s) with unknown WorldCover codes "
                    f"{unknown_codes} were conservatively marked non-burnable (0)."
                ),
                details={
                    "unknown_codes": unknown_codes,
                    "excluded_cells": int(unknown_mask.sum()),
                },
            )
        )

    coverage_pct = round(100.0 * float(valid_mask.mean()), 4)
    nodata_pct = round(max(0.0, 100.0 - coverage_pct), 4)
    src_prov = landcover.provenance
    prov = LayerProvenance(
        kind=ProvenanceKind.DERIVED,
        source_name=f"Candidate burnability heuristic derived from {src_prov.source_name}",
        source_identifier=src_prov.source_identifier,
        source_date=src_prov.source_date,
        access_date=src_prov.access_date,
        acquisition_timestamp=src_prov.acquisition_timestamp,
        processing_timestamp=src_prov.processing_timestamp,
        units="binary {0,1} (candidate heuristic)",
        native_crs=src_prov.native_crs,
        native_resolution=src_prov.native_resolution,
        target_crs=src_prov.target_crs,
        target_resolution=src_prov.target_resolution,
        resampling_method=src_prov.resampling_method,
        nodata_policy="nodata propagated from landcover valid_mask; unknown codes always 0",
        processing_steps=(
            *src_prov.processing_steps,
            (
                "derive_burnable_mask_from_worldcover("
                f"burnable_codes={burnable_codes}, "
                f"bare_sparse={pol.bare_sparse_burnable}, "
                f"wetland={pol.wetland_burnable}, "
                f"mangroves={pol.mangroves_burnable}, "
                f"moss_lichen={pol.moss_lichen_burnable})"
            ),
        ),
        coverage_pct=coverage_pct,
        nodata_pct=nodata_pct,
        limitations=(
            "Land-cover-based candidate burnability heuristic ONLY. Does NOT measure "
            "fuel load, fuel moisture, canopy fuel structure, or actual combustion potential. "
            "Water (80), Built-up (50), Snow/ice (70), and unknown classes are always excluded (0)."
        ),
        uncertainty_note=(
            "Bare/sparse (60), wetland (90), mangroves (95), and moss/lichen (100) are "
            "controlled by explicit policy flags (conservative default: excluded)."
        ),
        attribution=src_prov.attribution,
        license_name=src_prov.license_name,
    )
    mask_layer = Layer2D(
        name="burnable_mask",
        data=burnable_arr,
        units="binary {0,1}",
        provenance=prov,
        is_categorical=True,
        nodata_value=None,
        derived_from=(landcover.name,),
        valid_mask=valid_mask,
    )
    return mask_layer, findings

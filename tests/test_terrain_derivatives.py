"""Mathematical tests for terrain slope and standard downslope aspect derivatives."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    GridSpec,
    Layer2D,
    LayerProvenance,
    ProvenanceKind,
    derive_slope_and_aspect,
)


def _make_grid() -> GridSpec:
    return GridSpec(
        rows=16,
        cols=16,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=72,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1600.0),
    )


def _elev_layer(arr: np.ndarray, valid_mask: np.ndarray | None = None) -> Layer2D:
    prov = LayerProvenance(
        kind=ProvenanceKind.MEASURED,
        source_name="fixture_planar_dem",
        source_identifier="plane_01",
        units="m",
    )
    return Layer2D(
        name="elevation_m",
        data=arr.astype(np.float32),
        units="m",
        provenance=prov,
        valid_mask=valid_mask,
    )


def test_flat_surface_has_zero_slope() -> None:
    grid = _make_grid()
    slope, aspect, findings = derive_slope_and_aspect(
        _elev_layer(np.full(grid.shape, 2000.0)), grid
    )
    assert not findings
    assert np.allclose(slope.data, 0.0, atol=1e-6)
    assert np.allclose(aspect.data, 0.0, atol=1e-6)
    assert slope.provenance.kind == ProvenanceKind.DERIVED
    assert aspect.provenance.kind == ProvenanceKind.DERIVED
    assert slope.derived_from == ("elevation_m",)
    assert aspect.derived_from == ("elevation_m",)
    assert slope.provenance.source_identifier == "plane_01"


@pytest.mark.parametrize(
    ("dz_dx", "dz_dy_north", "expected_aspect_deg"),
    [
        (0.0, -0.2, 0.0),      # Rises South -> descends North (0°)
        (0.2, 0.0, 270.0),     # Rises East  -> descends West  (270°)
        (0.0, 0.2, 180.0),     # Rises North -> descends South (180°)
        (-0.2, 0.0, 90.0),     # Rises West  -> descends East  (90°)
        (-0.2, -0.2, 45.0),    # Descends NE (45°)
        (-0.2, 0.2, 135.0),    # Descends SE (135°)
        (0.2, 0.2, 225.0),     # Descends SW (225°)
        (0.2, -0.2, 315.0),    # Descends NW (315°)
    ],
)
def test_planar_slope_magnitude_and_downslope_aspect(
    dz_dx: float,
    dz_dy_north: float,
    expected_aspect_deg: float,
) -> None:
    grid = _make_grid()
    rows, cols = np.indices(grid.shape)
    x = cols * 100.0
    # North increases as row decreases
    y_north = (grid.rows - 1 - rows) * 100.0
    z = 1500.0 + dz_dx * x + dz_dy_north * y_north

    slope, aspect, _ = derive_slope_and_aspect(_elev_layer(z), grid)
    expected_slope = math.degrees(math.atan(math.hypot(dz_dx, dz_dy_north)))

    # Interior check (and full grid for exact linear plane)
    assert np.allclose(slope.data, expected_slope, atol=1e-3)
    circ_diff = np.abs(((aspect.data - expected_aspect_deg + 180.0) % 360.0) - 180.0)
    assert np.all(circ_diff < 1e-2)


def test_nodata_boundary_propagation() -> None:
    grid = _make_grid()
    z = np.full(grid.shape, 2000.0, dtype=np.float32)
    valid = np.ones(grid.shape, dtype=bool)
    z[8, 8] = np.nan
    valid[8, 8] = False

    slope, aspect, findings = derive_slope_and_aspect(_elev_layer(z, valid_mask=valid), grid)
    assert slope.valid_mask is not None and aspect.valid_mask is not None
    # Central finite-difference stencil spreads NaN to (8,8) and its 4 cardinal neighbors
    for r, c in ((8, 8), (7, 8), (9, 8), (8, 7), (8, 9)):
        assert not slope.valid_mask[r, c]
        assert np.isnan(slope.data[r, c])
        assert np.isnan(aspect.data[r, c])
    # Distant cells remain valid
    assert slope.valid_mask[2, 2]
    assert slope.data[2, 2] == pytest.approx(0.0)
    assert any(f.code == "TERRAIN_NODATA_BOUNDARY_PROPAGATED" for f in findings)

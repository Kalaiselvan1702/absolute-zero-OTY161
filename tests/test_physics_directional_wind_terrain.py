"""Phase 4 tests for 8-neighbour geometry, wind conventions, and terrain slopes."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    DatasetValidationError,
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    WeatherSeries,
    compute_neighbor_geometry,
    compute_slope_factor,
    compute_wind_factor,
    derive_slope_and_aspect,
    evaluate_neighbor_links,
)


def _controlled_dataset(
    *,
    rows: int = 15,
    cols: int = 15,
    cell_size_m: float = 100.0,
    elevation: np.ndarray | None = None,
    elev_valid_mask: np.ndarray | None = None,
    wind_speed_m_s: float | None = 5.0,
    wind_from_deg: float | None = 0.0,
    fuel_kg_m2: float = 1.0,
    moisture_pct: float = 15.0,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        step_minutes=10,
        horizon_steps=12,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, rows * cell_size_m),
    )
    prov_syn = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_fixture", units="m")
    prov_syn_cat = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_fixture", units="binary {0,1}")
    prov_est = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_fixture", units="est")
    el = (
        np.full((rows, cols), 2000.0, dtype=np.float32)
        if elevation is None
        else elevation.astype(np.float32)
    )
    bm = np.ones((rows, cols), dtype=np.uint8)
    fl = np.full((rows, cols), fuel_kg_m2, dtype=np.float32)
    fm = np.full((rows, cols), moisture_pct, dtype=np.float32)

    weather = None
    if wind_speed_m_s is not None and wind_from_deg is not None:
        df = pd.DataFrame(
            {
                "step": np.arange(12, dtype=np.int64),
                "elapsed_minutes": np.arange(12, dtype=np.int64) * 10,
                "temperature_c": 24.0,
                "relative_humidity_pct": 45.0,
                "wind_speed_m_s": float(wind_speed_m_s),
                "wind_direction_from_deg": float(wind_from_deg),
                "precipitation_mm_per_10min": 0.0,
                "provenance": "TEST_FIXTURE",
            }
        )
        weather = WeatherSeries(
            records=df,
            step_minutes=10,
            provenance=prov_est,
            wind_reference_height_m=10.0,
            wind_height_semantics="10m_test_fixture",
        )

    return FirelineDataset(
        dataset_name="controlled_physics_fixture",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D(
                name="elevation_m", data=el, units="m", provenance=prov_syn, valid_mask=elev_valid_mask
            ),
            "burnable_mask": Layer2D(
                name="burnable_mask", data=bm, units="binary {0,1}", provenance=prov_syn_cat, is_categorical=True
            ),
            "fuel_load_kg_m2": Layer2D(
                name="fuel_load_kg_m2", data=fl, units="kg/m^2", provenance=prov_est
            ),
            "fuel_moisture_pct": Layer2D(
                name="fuel_moisture_pct", data=fm, units="percent", provenance=prov_est
            ),
        },
        weather=weather,
    )


def test_neighbor_geometry_distances_and_bearings() -> None:
    grid100 = GridSpec(rows=10, cols=10, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1000.0))
    geom = {g.name: g for g in compute_neighbor_geometry(grid100)}
    assert len(geom) == 8
    for c_dir in ("N", "E", "S", "W"):
        assert math.isclose(geom[c_dir].distance_m, 100.0, abs_tol=1e-9)
    for d_dir in ("NE", "SE", "SW", "NW"):
        assert math.isclose(geom[d_dir].distance_m, 100.0 * math.sqrt(2.0), abs_tol=1e-9)
    assert math.isclose(geom["N"].bearing_deg, 0.0, abs_tol=1e-9)
    assert math.isclose(geom["NE"].bearing_deg, 45.0, abs_tol=1e-9)
    assert math.isclose(geom["E"].bearing_deg, 90.0, abs_tol=1e-9)
    assert math.isclose(geom["S"].bearing_deg, 180.0, abs_tol=1e-9)
    assert math.isclose(geom["W"].bearing_deg, 270.0, abs_tol=1e-9)

    # Non-100m grid scaling derives from GridSpec.transform rather than hardcoded 100 m
    grid50 = GridSpec(rows=10, cols=10, cell_size_m=50.0, transform=(50.0, 0.0, 0.0, 0.0, -50.0, 500.0))
    geom50 = {g.name: g for g in compute_neighbor_geometry(grid50)}
    assert math.isclose(geom50["N"].distance_m, 50.0, abs_tol=1e-9)
    assert math.isclose(geom50["NE"].distance_m, 50.0 * math.sqrt(2.0), abs_tol=1e-9)


def test_flat_zero_wind_is_isotropic() -> None:
    ds = _controlled_dataset(wind_speed_m_s=0.0, wind_from_deg=0.0)
    links = evaluate_neighbor_links(
        ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    rates = {l.direction: l.ros_m_per_min for l in links}
    assert len(set(round(v, 8) for v in rates.values())) == 1
    for l in links:
        assert math.isclose(l.f_wind, 1.0, abs_tol=1e-9)
        assert math.isclose(l.f_slope, 1.0, abs_tol=1e-9)
    by_dir = {l.direction: l for l in links}
    assert math.isclose(
        by_dir["NE"].travel_time_min / by_dir["N"].travel_time_min,
        math.sqrt(2.0),
        rel_tol=1e-7,
    )


@pytest.mark.parametrize(
    ("wind_from_deg", "downwind_dir", "upwind_dir", "cross_dirs"),
    [
        (0.0, "S", "N", ("E", "W")),       # FROM North -> blows South
        (90.0, "W", "E", ("N", "S")),      # FROM East  -> blows West
        (180.0, "N", "S", ("E", "W")),     # FROM South -> blows North
        (270.0, "E", "W", ("N", "S")),     # FROM West  -> blows East
        (45.0, "SW", "NE", ("NW", "SE")),  # FROM NE    -> blows SW
        (135.0, "NW", "SE", ("NE", "SW")), # FROM SE    -> blows NW
        (225.0, "NE", "SW", ("NW", "SE")), # FROM SW    -> blows NE
        (315.0, "SE", "NW", ("NE", "SW")), # FROM NW    -> blows SE
    ],
)
def test_wind_from_to_direction_and_rotation(
    wind_from_deg: float,
    downwind_dir: str,
    upwind_dir: str,
    cross_dirs: tuple[str, str],
) -> None:
    ds = _controlled_dataset(wind_speed_m_s=6.0, wind_from_deg=wind_from_deg)
    links = {
        l.direction: l
        for l in evaluate_neighbor_links(
            ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        )
    }
    assert links[downwind_dir].wind_alignment_cos == pytest.approx(1.0, abs=1e-6)
    assert links[upwind_dir].wind_alignment_cos == pytest.approx(-1.0, abs=1e-6)
    assert links[downwind_dir].ros_m_per_min > links[cross_dirs[0]].ros_m_per_min
    assert links[cross_dirs[0]].ros_m_per_min == pytest.approx(
        links[cross_dirs[1]].ros_m_per_min, rel=1e-7
    )
    assert links[cross_dirs[0]].ros_m_per_min > links[upwind_dir].ros_m_per_min


def test_missing_wind_never_silently_zero() -> None:
    ds = _controlled_dataset(wind_speed_m_s=None, wind_from_deg=None)
    with pytest.raises(DatasetValidationError):
        evaluate_neighbor_links(
            ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        )


@pytest.mark.parametrize(
    ("dz_dx", "dz_dy_north", "expected_aspect", "uphill_dir", "downhill_dir", "cross_dir"),
    [
        (0.0, 0.25, 180.0, "N", "S", "E"),    # South-facing slope (rises North -> uphill is N)
        (0.0, -0.25, 0.0, "S", "N", "E"),     # North-facing slope (rises South -> uphill is S)
        (0.25, 0.0, 270.0, "E", "W", "N"),    # West-facing slope (rises East -> uphill is E)
        (-0.25, 0.0, 90.0, "W", "E", "N"),    # East-facing slope (rises West -> uphill is W)
        (0.20, 0.20, 225.0, "NE", "SW", "NW"),# Diagonal SW-facing slope (uphill NE)
    ],
)
def test_terrain_slope_aspect_consistency(
    dz_dx: float,
    dz_dy_north: float,
    expected_aspect: float,
    uphill_dir: str,
    downhill_dir: str,
    cross_dir: str,
) -> None:
    rows, cols = 15, 15
    r_idx, c_idx = np.indices((rows, cols))
    x = c_idx * 100.0
    y_north = (rows - 1 - r_idx) * 100.0
    elev = 2000.0 + dz_dx * x + dz_dy_north * y_north

    ds = _controlled_dataset(elevation=elev, wind_speed_m_s=0.0, wind_from_deg=0.0)
    assert ds.elevation_m is not None
    _, aspect_layer, _ = derive_slope_and_aspect(ds.elevation_m, ds.grid)
    circ_diff = abs(((float(aspect_layer.data[7, 7]) - expected_aspect + 180.0) % 360.0) - 180.0)
    assert circ_diff < 1e-2

    links = {
        l.direction: l
        for l in evaluate_neighbor_links(
            ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        )
    }
    assert links[uphill_dir].directional_slope is not None and links[uphill_dir].directional_slope > 0.0
    assert links[downhill_dir].directional_slope is not None and links[downhill_dir].directional_slope < 0.0
    assert links[cross_dir].directional_slope == pytest.approx(0.0, abs=1e-6)
    assert links[uphill_dir].ros_m_per_min > links[cross_dir].ros_m_per_min > links[downhill_dir].ros_m_per_min


def test_elevation_nodata_blocks_link() -> None:
    elev = np.full((15, 15), 2000.0, dtype=np.float32)
    valid = np.ones((15, 15), dtype=bool)
    elev[7, 8] = 0.0  # Even if raw value is 0, valid_mask=False must block spread!
    valid[7, 8] = False

    ds = _controlled_dataset(elevation=elev, elev_valid_mask=valid, wind_speed_m_s=0.0)
    links = {
        l.direction: l
        for l in evaluate_neighbor_links(
            ds, 7, 7, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        )
    }
    assert links["E"].blocked_reason == "ELEVATION_NODATA"
    assert links["E"].ros_m_per_min == 0.0
    assert math.isinf(links["E"].travel_time_min)
    assert links["W"].ros_m_per_min > 0.0

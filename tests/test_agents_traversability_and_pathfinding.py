"""Phase 6 tests: Traversability decoupling, water corridor, corner-cutting, and A*/Dijkstra."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    CornerCuttingRule,
    FirelineDataset,
    GridSpec,
    Layer2D,
    LayerProvenance,
    MovementConstraints,
    ProvenanceKind,
    TraversabilityPolicy,
    build_traversability_grid,
    compute_single_source_routes,
    find_shortest_path,
    load_dev_dataset,
)


def _make_grid_ds(lc: np.ndarray, *, slope: np.ndarray | None = None) -> FirelineDataset:
    rows, cols = lc.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="test_trav", units="code")
    bm = np.where((lc == 50) | (lc == 80), 0, 1).astype(np.uint8)
    layers = {
        "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", prov, is_categorical=True),
        "burnable_mask": Layer2D("burnable_mask", bm, "binary {0,1}", prov, is_categorical=True),
    }
    if slope is not None:
        layers["slope_deg"] = Layer2D("slope_deg", slope.astype(np.float32), "degrees", prov)
    return FirelineDataset("trav_test", "TEST", grid, layers=layers)


def test_cardinal_diagonal_distances_determinism_and_terrain_costs() -> None:
    lc = np.full((6, 6), 30, dtype=np.int32)
    ds = _make_grid_ds(lc)
    trav = build_traversability_grid(ds, policy=TraversabilityPolicy(enable_terrain_cost_multipliers=False))

    # Cardinal: 3 steps east = 300 m
    r_card = find_shortest_path((2, 1), (2, 4), trav, ds.grid, travel_speed_m_s=5.0)
    assert r_card is not None
    assert r_card.total_distance_m == pytest.approx(300.0, abs=1e-9)
    assert r_card.estimated_travel_minutes == pytest.approx(1.0, abs=1e-9)

    # Diagonal: 3 steps SE = 3 * sqrt(2) * 100 m
    r_diag = find_shortest_path((1, 1), (4, 4), trav, ds.grid, travel_speed_m_s=5.0)
    assert r_diag is not None
    assert r_diag.total_distance_m == pytest.approx(3.0 * math.sqrt(2.0) * 100.0, abs=1e-9)
    assert r_diag.num_legs == 3

    # Determinism across repeated calls & A* == Dijkstra
    r_diag_2 = find_shortest_path((1, 1), (4, 4), trav, ds.grid, travel_speed_m_s=5.0)
    assert r_diag.waypoints == r_diag_2.waypoints
    dijk = compute_single_source_routes((1, 1), [(2, 4), (4, 4)], trav, ds.grid, travel_speed_m_s=5.0)
    assert dijk[(4, 4)].waypoints == r_diag.waypoints

    # Terrain cost multiplier detours around expensive wetland corridor (mult 1.50 > sqrt(2) detour)
    lc_cost = np.full((5, 5), 30, dtype=np.int32)
    lc_cost[2, 1:4] = 90  # herbaceous wetland (mult 1.50; straight=550 m > detour=482.84 m)
    ds_cost = _make_grid_ds(lc_cost)
    t_weighted = build_traversability_grid(
        ds_cost, policy=TraversabilityPolicy(enable_terrain_cost_multipliers=True)
    )
    r_weighted = find_shortest_path((2, 0), (2, 4), t_weighted, ds_cost.grid, travel_speed_m_s=4.0)
    assert r_weighted is not None
    assert r_weighted.total_weighted_cost_m < 550.0
    assert r_weighted.waypoints[1] != (2, 1)  # detours around costly wetland row


def test_no_diagonal_corner_cutting_and_grid_bounds() -> None:
    lc = np.full((5, 5), 30, dtype=np.int32)
    # Pinched water diagonal wall separating (1,1) from (2,2)
    lc[1, 2] = 80
    lc[2, 1] = 80
    ds = _make_grid_ds(lc)

    # Under default REQUIRE_BOTH_ORTHOGONAL_CLEAR, path must go around or return None if sealed
    trav_strict = build_traversability_grid(
        ds,
        policy=TraversabilityPolicy(corner_cutting_rule=CornerCuttingRule.REQUIRE_BOTH_ORTHOGONAL_CLEAR),
    )
    route = find_shortest_path((1, 1), (2, 2), trav_strict, ds.grid, travel_speed_m_s=4.0)
    assert route is not None
    # Verify NO consecutive leg steps directly (1,1) -> (2,2)
    for i in range(route.num_legs):
        assert not (route.waypoints[i] == (1, 1) and route.waypoints[i + 1] == (2, 2))

    # Seal (1,1) completely on cardinal neighbours -> no diagonal escape allowed
    lc_sealed = np.full((5, 5), 30, dtype=np.int32)
    lc_sealed[0, 1] = 80
    lc_sealed[2, 1] = 80
    lc_sealed[1, 0] = 80
    lc_sealed[1, 2] = 80
    ds_sealed = _make_grid_ds(lc_sealed)
    trav_sealed = build_traversability_grid(ds_sealed)
    assert find_shortest_path((1, 1), (3, 3), trav_sealed, ds_sealed.grid, travel_speed_m_s=4.0) is None

    # Out-of-bounds query returns None
    assert find_shortest_path((1, 1), (5, 2), trav_sealed, ds_sealed.grid, travel_speed_m_s=4.0) is None


def test_dev_dataset_water_corridor_and_u04_builtup_traversability() -> None:
    ds = load_dev_dataset()
    trav = build_traversability_grid(ds, unit_constraints=MovementConstraints(allow_water_traversal=False))

    by_id = {u.unit_id: u for u in ds.units}
    u01, u02, u03, u04 = by_id["U01"], by_id["U02"], by_id["U03"], by_id["U04"]

    # U04 starts on non-burnable built-up (code=50, burnable_mask=0), yet MUST remain traversable!
    assert int(ds.landcover_code.data[u04.row, u04.col]) == 50
    assert int(ds.burnable_mask.data[u04.row, u04.col]) == 0
    assert trav.is_traversable(u04.row, u04.col) is True

    # S01 ignition at (31, 29) is on the eastern side of the water corridor:
    # U01 & U03 (west) CANNOT reach it; U02 & U04 (east) CAN reach it.
    s01 = ds.get_scenario("S01_SINGLE_IGNITION").ignitions[0]
    goal = (s01.row, s01.col + 1)
    assert find_shortest_path((u01.row, u01.col), goal, trav, ds.grid, travel_speed_m_s=u01.travel_speed_m_s) is None
    assert find_shortest_path((u03.row, u03.col), goal, trav, ds.grid, travel_speed_m_s=u03.travel_speed_m_s) is None
    assert find_shortest_path((u02.row, u02.col), goal, trav, ds.grid, travel_speed_m_s=u02.travel_speed_m_s) is not None
    assert find_shortest_path((u04.row, u04.col), goal, trav, ds.grid, travel_speed_m_s=u04.travel_speed_m_s) is not None

    # Every cell in any returned route must stay in-bounds and non-water
    r_u04 = find_shortest_path((u04.row, u04.col), goal, trav, ds.grid, travel_speed_m_s=u04.travel_speed_m_s)
    assert r_u04 is not None
    for rr, cc in r_u04.waypoints:
        assert ds.grid.in_bounds(rr, cc)
        assert int(ds.landcover_code.data[rr, cc]) != 80

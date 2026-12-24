"""Deterministic tests for hydrological water-barrier & diagonal-corner topology (Phase 2).

Covers Cases A-J for both ``PhysicsInformedSpreadModel`` and
``StochasticNeighborBaselineSpread``, plus shared corner-clearance contracts,
WorldCover class separation, ground-unit vs fire-spread connectivity separation,
real Ooty dataset pinch coordinates, and tactical/strategic Moore-8 consumers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CellState,
    CheckpointBoundary,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    WeatherSeries,
    evaluate_neighbor_links,
    run_simulation,
)
from fireline.agents.dispatch import compute_target_spread_risk
from fireline.agents.traversability import TraversabilityPolicy, build_traversability_grid
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.contracts.grid import diagonal_corner_clearance_slice, is_diagonal_corner_clear
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.data.worldcover import WorldCoverBurnabilityPolicy, derive_burnable_mask_from_worldcover
from fireline.optimization.candidate_gen import _count_unburned_moore_neighbors
from fireline.optimization.strategic import assess_strategic_containment
from fireline.simulation.engine import capture_simulation_checkpoint, prepare_stage1_checkpoint
from fireline.simulation.spread_base import SpreadEnvironment
from fireline.simulation.state import initialize_simulation_state


def _build_synthetic_water_dataset(
    landcover: np.ndarray,
    *,
    horizon_steps: int = 12,
    wind_speed_m_s: float = 8.0,
    wind_from_deg: float = 315.0,
    moisture_pct: float = 10.0,
    elev_valid_mask: np.ndarray | None = None,
) -> FirelineDataset:
    """Create a deterministic synthetic dataset from an explicit WorldCover map."""
    rows, cols = landcover.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows) * 100.0),
    )
    prov_syn = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="water_topology_test", units="class")
    prov_est = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="water_topology_test", units="est")
    lc_layer = Layer2D(
        name="landcover_code",
        data=landcover.astype(np.int32),
        units="ESA_WorldCover_code",
        provenance=prov_syn,
        is_categorical=True,
    )
    burn_layer, _ = derive_burnable_mask_from_worldcover(lc_layer, policy=WorldCoverBurnabilityPolicy())
    el = np.full((rows, cols), 2000.0, dtype=np.float32)
    fl = np.where(burn_layer.data == 1, 1.5, 0.0).astype(np.float32)
    fm = np.full((rows, cols), moisture_pct, dtype=np.float32)

    df = pd.DataFrame(
        {
            "step": np.arange(horizon_steps + 1, dtype=np.int64),
            "elapsed_minutes": np.arange(horizon_steps + 1, dtype=np.int64) * 10,
            "temperature_c": 26.0,
            "relative_humidity_pct": 35.0,
            "wind_speed_m_s": float(wind_speed_m_s),
            "wind_direction_from_deg": float(wind_from_deg),
            "precipitation_mm_per_10min": 0.0,
            "provenance": "WATER_TOPOLOGY_TEST",
        }
    )
    weather = WeatherSeries(
        records=df,
        step_minutes=10,
        provenance=prov_est,
        wind_reference_height_m=10.0,
        wind_height_semantics="10m_test",
    )
    return FirelineDataset(
        dataset_name="synthetic_water_topology",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D(
                name="elevation_m",
                data=el,
                units="m",
                provenance=prov_est,
                valid_mask=elev_valid_mask,
            ),
            "landcover_code": lc_layer,
            "burnable_mask": burn_layer,
            "fuel_load_kg_m2": Layer2D(
                name="fuel_load_kg_m2", data=fl, units="kg/m^2", provenance=prov_est
            ),
            "fuel_moisture_pct": Layer2D(
                name="fuel_moisture_pct", data=fm, units="percent", provenance=prov_est
            ),
        },
        weather=weather,
    )


def _both_models(
    dataset: FirelineDataset,
    *,
    ignition: tuple[int, int],
    horizon_steps: int = 12,
    stoch_p: float = 0.75,
    seed: int = 42,
    physics_substep_chaining: bool = True,
):
    ign = [IgnitionEvent(event_id="ign_0", row=ignition[0], col=ignition[1], step=0)]
    cfg = SimulationConfig(
        horizon_steps=horizon_steps,
        step_minutes=10,
        seed=seed,
        enable_agents=False,
    )
    phys_model = PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(
            allow_substep_chaining=physics_substep_chaining,
            base_ros_m_per_min=8.0,
        ),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    stoch_model = StochasticNeighborBaselineSpread(
        spread_probability_per_step=stoch_p,
    )
    out_phys = run_simulation(dataset, ignitions=ign, config=cfg, spread_model=phys_model)
    out_stoch = run_simulation(dataset, ignitions=ign, config=cfg, spread_model=stoch_model)
    return out_phys, out_stoch


def _assert_no_water_ever_burned(outcome, dataset: FirelineDataset) -> None:
    lc = dataset.layers["landcover_code"].data
    water = lc == WATER_LANDCOVER_CODE
    for step_idx, snap in enumerate(outcome.snapshots):
        states = snap.cell_state
        assert not np.any(states[water] == int(CellState.BURNING)), f"Water burning at step {step_idx}"
        assert not np.any(states[water] == int(CellState.BURNED)), f"Water burned at step {step_idx}"
    assert not np.any(outcome.final_state.cell_state[water] == int(CellState.BURNING))
    assert not np.any(outcome.final_state.cell_state[water] == int(CellState.BURNED))


# ---------------------------------------------------------------------------
# Unit tests for shared connectivity helpers
# ---------------------------------------------------------------------------


def test_shared_diagonal_corner_clearance_contract() -> None:
    mask = np.ones((4, 4), dtype=bool)
    mask[1, 2] = False
    mask[2, 1] = False

    # Orthogonal is never gated by corner clearance (1 step only).
    assert is_diagonal_corner_clear(mask, 1, 1, 1, 0, require_both_orthogonal=True)
    # Blocked diagonal when both orthogonal flanks are False.
    assert not is_diagonal_corner_clear(mask, 1, 1, 2, 2, require_both_orthogonal=True)
    assert not is_diagonal_corner_clear(mask, 2, 2, 1, 1, require_both_orthogonal=True)
    # Unblocked diagonal (1,1) -> (0,0).
    assert is_diagonal_corner_clear(mask, 1, 1, 0, 0, require_both_orthogonal=True)

    # Single obstructed flank still blocks under strict require_both_orthogonal=True.
    mask_single = np.ones((4, 4), dtype=bool)
    mask_single[1, 2] = False
    assert not is_diagonal_corner_clear(mask_single, 1, 1, 2, 2, require_both_orthogonal=True)
    # Under permissive mode (require_both_orthogonal=False), one clear flank allows diagonal.
    assert is_diagonal_corner_clear(mask_single, 1, 1, 2, 2, require_both_orthogonal=False)

    # Vectorized slice matches element-wise checks across all 4 diagonal offsets.
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        sl = diagonal_corner_clearance_slice(mask_single, dr, dc, require_both_orthogonal=True)
        assert sl.shape == (3, 3)
        r_start = 1 if dr == -1 else 0
        c_start = 1 if dc == -1 else 0
        for sr_off in range(3):
            for sc_off in range(3):
                sr = r_start + sr_off
                sc = c_start + sc_off
                expected = is_diagonal_corner_clear(
                    mask_single, sr, sc, sr + dr, sc + dc, require_both_orthogonal=True
                )
                assert bool(sl[sr_off, sc_off]) is expected


# ---------------------------------------------------------------------------
# Cases A - J: Surface fire spread and water topology invariants
# ---------------------------------------------------------------------------


def test_case_a_orthogonal_water_wall_blocks_both_models() -> None:
    """Case A: Full-height orthogonal water wall blocks E/W spread cleanly."""
    lc = np.full((7, 7), 10, dtype=np.int32)
    lc[:, 3] = WATER_LANDCOVER_CODE
    ds = _build_synthetic_water_dataset(lc, wind_from_deg=270.0)
    out_phys, out_stoch = _both_models(ds, ignition=(3, 1), horizon_steps=12, stoch_p=0.85)

    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        final_state = out.final_state.cell_state
        # East of col 3 must remain completely UNBURNED.
        assert np.all(final_state[:, 4:] == int(CellState.UNBURNED))
        assert out.metrics.total_affected_cells > 1


def test_case_b_one_cell_water_plus_nonburnable_corner_blocks_diagonal() -> None:
    """Case B: 1-cell water (2,3)=80 + built-up flank (3,2)=50 blocks NW->SE corner hop."""
    lc = np.full((6, 6), 80, dtype=np.int32)
    # Two burnable triangles separated ONLY by a diagonal corner between (2,2) and (3,3)
    # where (2,3)=water(80) and (3,2)=builtup(50) [1-cell water pinch].
    lc[1:3, 1:3] = 10  # NW patch including (2,2)
    lc[3:5, 3:5] = 10  # SE patch including (3,3)
    lc[2, 3] = WATER_LANDCOVER_CODE
    lc[3, 2] = 50  # Built-up (non-burnable, distinct from water)
    ds = _build_synthetic_water_dataset(lc, wind_from_deg=315.0)
    out_phys, out_stoch = _both_models(ds, ignition=(2, 2), horizon_steps=10, stoch_p=0.95)

    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        final_state = out.final_state.cell_state
        assert np.all(final_state[3:5, 3:5] == int(CellState.UNBURNED))


def test_case_c_two_cell_diagonal_water_pinch_blocks_diagonal_hop() -> None:
    """Case C: Two-cell diagonal water pinch ((2,3)=80, (3,2)=80) seals (2,2) from (3,3)."""
    lc = np.full((6, 6), WATER_LANDCOVER_CODE, dtype=np.int32)
    lc[1:3, 1:3] = 10  # NW burnable pocket
    lc[3:5, 3:5] = 10  # SE burnable pocket
    ds = _build_synthetic_water_dataset(lc, wind_from_deg=315.0)
    out_phys, out_stoch = _both_models(ds, ignition=(2, 2), horizon_steps=10, stoch_p=0.95)

    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        final_state = out.final_state.cell_state
        # SE pocket (3:5, 3:5) cannot be reached across (2,3)&(3,2) water pinch.
        assert np.all(final_state[3:5, 3:5] == int(CellState.UNBURNED))


@pytest.mark.parametrize("seed", [1, 7, 42, 2026])
def test_case_d_diagonal_water_line_zero_crossings_across_seeds(seed: int) -> None:
    """Case D: r+c == 5 diagonal water ribbon completely separates NW from SE for all seeds."""
    lc = np.full((8, 8), 10, dtype=np.int32)
    for r in range(8):
        for c in range(8):
            if r + c == 5:
                lc[r, c] = WATER_LANDCOVER_CODE
    ds = _build_synthetic_water_dataset(lc, horizon_steps=16, wind_speed_m_s=10.0, wind_from_deg=315.0)
    out_phys, out_stoch = _both_models(
        ds,
        ignition=(1, 1),
        horizon_steps=16,
        stoch_p=0.80,
        seed=seed,
    )

    se_mask = np.fromfunction(lambda r, c: (r + c) > 5, (8, 8), dtype=int)
    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        final_state = out.final_state.cell_state
        assert np.all(final_state[se_mask] == int(CellState.UNBURNED))


def test_case_d_stochastic_baseline_suppression_cutoff_branch_respects_diagonal_water() -> None:
    """Case D (cutoff branch): StochasticNeighborBaselineSpread with suppression_cutoff_minutes still blocks diagonal water."""
    lc = np.full((8, 8), 10, dtype=np.int32)
    for r in range(8):
        for c in range(8):
            if r + c == 5:
                lc[r, c] = WATER_LANDCOVER_CODE
    ds = _build_synthetic_water_dataset(lc, horizon_steps=4, wind_from_deg=315.0)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=[
            IgnitionEvent(event_id="i0", row=2, col=2, step=0),
            IgnitionEvent(event_id="i1", row=1, col=3, step=0),
            IgnitionEvent(event_id="i2", row=3, col=1, step=0),
        ],
        config=SimulationConfig(horizon_steps=4, step_minutes=10, seed=7, enable_agents=False),
        spread_model=StochasticNeighborBaselineSpread(spread_probability_per_step=1.0),
        enable_agents=False,
        causal_only=True,
    )
    sim_state = ckpt.current_state

    cutoff_map = np.full(sim_state.shape, 5.0, dtype=np.float32)  # partial-step 0.5 weights
    env = SpreadEnvironment(
        dataset=ds,
        grid=ds.grid,
        step=0,
        elapsed_minutes=0,
        weather_step=None,
        suppression_cutoff_minutes=cutoff_map,
    )
    stoch = StochasticNeighborBaselineSpread(spread_probability_per_step=1.0)
    proposal = stoch.propose_spread(sim_state, env, np.random.default_rng(7))
    se_mask = np.fromfunction(lambda r, c: (r + c) > 5, (8, 8), dtype=int)
    assert not np.any(proposal.proposed_ignitions[se_mask])


@pytest.mark.parametrize(
    ("water_a", "water_b", "src", "dst"),
    [
        ((8, 35), (9, 34), (8, 34), (9, 35)),
        ((37, 19), (38, 20), (37, 20), (38, 19)),
    ],
)
def test_case_e_verified_ooty_diagonal_pinch_coordinates(
    water_a: tuple[int, int],
    water_b: tuple[int, int],
    src: tuple[int, int],
    dst: tuple[int, int],
) -> None:
    """Case E: Both verified Ooty pinch geometries block direct diagonal spread cleanly."""
    # 1. Local isolated grid matching exact pinch geometry.
    lc = np.full((64, 64), WATER_LANDCOVER_CODE, dtype=np.int32)
    lc[src[0] - 1 : src[0] + 1, src[1] - 1 : src[1] + 1] = 10
    if dst[0] > src[0] and dst[1] > src[1]:
        lc[dst[0] : dst[0] + 2, dst[1] : dst[1] + 2] = 10
    else:
        # src=(37,20) [NW/NE], dst=(38,19) [SW]: keep (36..37,20..21) and (38..39,18..19)
        lc[src[0] - 1 : src[0] + 1, src[1] : src[1] + 2] = 10
        lc[dst[0] : dst[0] + 2, dst[1] - 1 : dst[1] + 1] = 10
    lc[water_a] = WATER_LANDCOVER_CODE
    lc[water_b] = WATER_LANDCOVER_CODE

    ds = _build_synthetic_water_dataset(lc, horizon_steps=8, wind_from_deg=315.0)
    out_phys, out_stoch = _both_models(ds, ignition=src, horizon_steps=8, stoch_p=0.95)
    assert out_phys.final_state.cell_state[dst] == int(CellState.UNBURNED)
    assert out_stoch.final_state.cell_state[dst] == int(CellState.UNBURNED)

    # 2. Check the real Ooty dataset directly via evaluate_neighbor_links.
    cat = AuthoritativeCatalogue()
    spec_tb = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ooty_ds = cat.get_dataset("real_ooty_public_v1")
    ooty_lc = ooty_ds.layers["landcover_code"].data
    assert int(ooty_lc[water_a]) == WATER_LANDCOVER_CODE
    assert int(ooty_lc[water_b]) == WATER_LANDCOVER_CODE

    links = evaluate_neighbor_links(
        ooty_ds,
        source_row=src[0],
        source_col=src[1],
        input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
        estimated_profile=spec_tb.make_spread_model().estimated_profile,
    )
    target_link = [lk for lk in links if (lk.target_row, lk.target_col) == dst][0]
    assert target_link.blocked_reason in {"DIAGONAL_CORNER_OBSTRUCTED", "NON_BURNABLE_TARGET"}


def test_case_f_unobstructed_diagonal_propagates_in_both_models() -> None:
    """Case F: When both orthogonal flanks are burnable/valid, diagonal spread succeeds."""
    lc = np.full((5, 5), 10, dtype=np.int32)
    ds = _build_synthetic_water_dataset(lc, horizon_steps=1, wind_speed_m_s=10.0, wind_from_deg=315.0)
    links = evaluate_neighbor_links(
        ds, source_row=1, source_col=1, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    se_link = [lk for lk in links if (lk.target_row, lk.target_col) == (2, 2)][0]
    assert se_link.blocked_reason is None
    assert se_link.ros_m_per_min > 0.0

    # With allow_substep_chaining=False and 1 step + high base ROS, diagonal reaches (2,2) in 1 step.
    out_phys, out_stoch = _both_models(
        ds,
        ignition=(1, 1),
        horizon_steps=1,
        stoch_p=1.0,
        physics_substep_chaining=False,
    )
    assert out_phys.final_state.cell_state[2, 2] == int(CellState.BURNING)
    assert out_stoch.final_state.cell_state[2, 2] == int(CellState.BURNING)


def test_case_g_single_obstructed_orthogonal_flank_rejects_direct_diagonal_but_allows_orthogonal_detour() -> None:
    """Case G: If (2,3)=water(80) and (3,2)=shrub(40), direct (2,2)->(3,3) fails, but multi-step via (3,2) succeeds."""
    lc = np.full((6, 6), WATER_LANDCOVER_CODE, dtype=np.int32)
    lc[2, 2] = 10  # source
    lc[3, 2] = 40  # burnable clear orthogonal flank (grass/shrub -> distinct fuel, burnable)
    lc[3, 3] = 10  # diagonal destination
    # (2, 3) stays WATER_LANDCOVER_CODE -> single orthogonal obstruction!
    ds = _build_synthetic_water_dataset(
        lc, horizon_steps=4, wind_speed_m_s=10.0, wind_from_deg=315.0, moisture_pct=8.0
    )

    # 1. Neighbor link report confirms direct diagonal (2,2)->(3,3) is DIAGONAL_CORNER_OBSTRUCTED.
    links = evaluate_neighbor_links(
        ds, source_row=2, source_col=2, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    se_link = [lk for lk in links if (lk.target_row, lk.target_col) == (3, 3)][0]
    assert se_link.blocked_reason == "DIAGONAL_CORNER_OBSTRUCTED"

    # 2. Single-step without substep chaining cannot ignite (3,3) directly on step 1.
    out_phys_1, out_stoch_1 = _both_models(
        ds,
        ignition=(2, 2),
        horizon_steps=1,
        stoch_p=1.0,
        physics_substep_chaining=False,
    )
    assert out_phys_1.final_state.cell_state[3, 3] == int(CellState.UNBURNED)
    assert out_stoch_1.final_state.cell_state[3, 3] == int(CellState.UNBURNED)
    assert out_stoch_1.final_state.cell_state[3, 2] == int(CellState.BURNING)

    # 3. Over 4 steps, (3,3) can still be reached via (3,2) orthogonally (never diagonally)!
    ign = [IgnitionEvent(event_id="ign_g", row=2, col=2, step=0)]
    cfg = SimulationConfig(horizon_steps=4, step_minutes=10, seed=42, enable_agents=False)
    phys_model = PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(allow_substep_chaining=True, base_ros_m_per_min=8.0),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )
    out_phys_4 = run_simulation(ds, ignitions=ign, config=cfg, spread_model=phys_model)
    out_stoch_4 = run_simulation(
        ds, ignitions=ign, config=cfg, spread_model=StochasticNeighborBaselineSpread(1.0)
    )
    assert out_phys_4.final_state.cell_state[3, 3] != int(CellState.UNBURNED)
    assert out_stoch_4.final_state.cell_state[3, 3] != int(CellState.UNBURNED)
    assert (int(phys_model._parent_row[3, 3]), int(phys_model._parent_col[3, 3])) == (3, 2)


def test_case_h_open_water_endpoint_allows_wrap_around() -> None:
    """Case H: Fire wraps legitimately around open fuel past the end of a partial water wall."""
    lc = np.full((7, 7), 10, dtype=np.int32)
    lc[1:6, 3] = WATER_LANDCOVER_CODE  # Rows 0 and 6 open burnable corridors
    ds = _build_synthetic_water_dataset(
        lc, horizon_steps=12, wind_speed_m_s=7.0, wind_from_deg=270.0
    )
    out_phys, out_stoch = _both_models(ds, ignition=(3, 1), horizon_steps=12, stoch_p=0.8)

    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        # Fire must wrap around rows 0 and/or 6 into eastern columns col >= 4.
        assert np.any(out.final_state.cell_state[:, 4:] != int(CellState.UNBURNED))


def test_case_i_water_cells_never_enter_burning_state() -> None:
    """Case I: Water cells remain immutable NON_BURNABLE regardless of wind or ignition adjacency."""
    lc = np.full((7, 7), 10, dtype=np.int32)
    lc[2:5, 2:5] = WATER_LANDCOVER_CODE
    lc[3, 3] = 10  # Single island ignition surrounded on all 8 neighbors by water!
    ds = _build_synthetic_water_dataset(lc, horizon_steps=8, wind_speed_m_s=12.0, wind_from_deg=0.0)
    out_phys, out_stoch = _both_models(ds, ignition=(3, 3), horizon_steps=8, stoch_p=1.0)

    for out in (out_phys, out_stoch):
        _assert_no_water_ever_burned(out, ds)
        # Outer ring must also stay completely unburned.
        assert np.all(out.final_state.cell_state[0, :] == int(CellState.UNBURNED))
        assert np.all(out.final_state.cell_state[6, :] == int(CellState.UNBURNED))


def test_case_j_distinct_nonburnable_landcover_semantics_and_traversability_separation() -> None:
    """Case J: Built-up (50), bare (60), snow (70) stay distinct from water (80) yet block diagonal fire corners."""
    lc = np.array(
        [
            [10, 10, 80, 10],
            [10, 10, 50, 10],  # (1,2)=Built-up(50)
            [80, 60, 10, 70],  # (2,1)=Bare(60), (2,3)=Snow(70)
            [10, 10, 10, 10],
        ],
        dtype=np.int32,
    )
    ds = _build_synthetic_water_dataset(lc, horizon_steps=4)
    lc_arr = ds.layers["landcover_code"].data
    bm_arr = ds.layers["burnable_mask"].data

    # Non-burnable categories preserve their distinct WorldCover codes (not overwritten as 80).
    assert int(lc_arr[1, 2]) == 50
    assert int(lc_arr[2, 1]) == 60
    assert int(lc_arr[2, 3]) == 70
    assert int(lc_arr[0, 2]) == WATER_LANDCOVER_CODE
    for r, c in ((0, 2), (1, 2), (2, 1), (2, 3)):
        assert bm_arr[r, c] == 0

    # Crew traversability stays distinct from fire spread: built-up(50) is crew-traversable while water(80) is blocked!
    trav = build_traversability_grid(ds, policy=TraversabilityPolicy())
    assert trav.is_traversable(1, 2)  # built-up road/urban passable for apparatus
    assert not trav.is_traversable(0, 2)  # permanent water blocked for ground apparatus

    # Diagonal fire spread across (1,1) -> (2,2) has flanks (1,2)=50 (builtup) and (2,1)=60 (bare):
    # non-burnable non-water corners must ALSO block diagonal fire spread shortcuts!
    links = evaluate_neighbor_links(
        ds, source_row=1, source_col=1, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
    )
    se_link = [lk for lk in links if (lk.target_row, lk.target_col) == (2, 2)][0]
    assert se_link.blocked_reason == "DIAGONAL_CORNER_OBSTRUCTED"


# ---------------------------------------------------------------------------
# Consistency checks across Moore-8 downstream optimization & dispatch helpers
# ---------------------------------------------------------------------------


def test_downstream_moore8_consumers_respect_diagonal_water_corners() -> None:
    """Dispatch risk, candidate-gen neighbor counts, and strategic DAG ignore diagonal water shortcuts."""
    lc = np.full((6, 6), WATER_LANDCOVER_CODE, dtype=np.int32)
    lc[2, 2] = 10  # NW burning cell
    lc[3, 3] = 10  # SE unburned cell diagonally pinched by (2,3)=80 and (3,2)=80
    ds = _build_synthetic_water_dataset(lc, horizon_steps=4, wind_from_deg=315.0)

    # Capture genuine immutable checkpoint at step 0 with (2,2) burning.
    ign = [IgnitionEvent(event_id="ign_pinch", row=2, col=2, step=0)]
    cfg = SimulationConfig(horizon_steps=4, step_minutes=10, seed=42, enable_agents=True)
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=ign,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        enable_agents=True,
        units=(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        causal_only=True,
    )
    cell_state = ckpt.current_state.cell_state

    # 1. candidate_gen neighbor count from (2,2) must be 0 (not 1 across water pinch!).
    assert _count_unburned_moore_neighbors(cell_state, 2, 2) == 0

    # 2. dispatch spread risk from (2,2) must be 0.0 (no valid unburned orthogonal or corner-clear diagonal).
    risk = compute_target_spread_risk(
        (2, 2),
        ckpt.current_state,
        ds,
        wind_vec=(1.0, -1.0),
        wind_speed_ms=8.0,
    )
    assert risk == 0.0

    # 3. Strategic containment projection must also treat NW (2,2) as completely contained (no spread across pinch).
    stage1_ckpt = prepare_stage1_checkpoint(ckpt, ds)
    strat = assess_strategic_containment(
        stage1_ckpt,
        ds,
    )
    assert strat.chokepoint_cells == ()
    assert strat.projected_new_ignited_cells_mean == 0.0
    assert (3, 3) not in strat.downstream_spread_by_cell
    for corridor in strat.top_corridors:
        assert corridor.burnable_neighbor_count == 0
        assert corridor.downstream_projected_spread_cells == 0.0
        assert corridor.strategic_priority == 0.0


def test_terrain_boundaries_ooty_curated_scenario_eliminates_pinch_leak() -> None:
    """Real curated TERRAIN_BOUNDARIES scenario stays water-safe and respects (37,19)/(38,20) pinch."""
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds = cat.get_dataset(spec.dataset_id)
    out_phys = run_simulation(
        ds,
        config=spec.make_sim_config(seed=spec.default_seed, horizon_steps=spec.horizon_steps),
        spread_model=spec.make_spread_model(),
        enable_agents=False,
        **spec.engine_kwargs(),
    )
    _assert_no_water_ever_burned(out_phys, ds)
    # Direct link across the (37,19)/(38,20) Ooty pinch from burned SW cell (38,19) -> (37,20) is obstructed.
    sm = spec.make_spread_model()
    links = evaluate_neighbor_links(
        ds,
        source_row=38,
        source_col=19,
        input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
        estimated_profile=sm.estimated_profile,
    )
    ne_link = [lk for lk in links if (lk.target_row, lk.target_col) == (37, 20)][0]
    assert ne_link.blocked_reason == "DIAGONAL_CORNER_OBSTRUCTED"
    assert out_phys.final_state.cell_state[37, 20] == int(CellState.UNBURNED)
    assert out_phys.metrics.total_affected_cells < 600

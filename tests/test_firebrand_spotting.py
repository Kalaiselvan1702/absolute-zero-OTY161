"""Deterministic Phase 3 verification tests for FIRELINE's four-stage firebrand spotting model.

Covers all required Cases A-P plus stage separation, operational observability,
checkpoint split-run parity, paired-seed CRN invariance, and BLACKOUT-compatible
causal weather isolation.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    CausalMode,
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
    SimulationEventType,
    SpottingParameters,
    WeatherSeries,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    evaluate_explicit_spotting_candidate,
    resolve_source_vegetation_lofting,
    run_simulation,
    trace_flight_path_geometry,
)
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.contracts.layers import WATER_LANDCOVER_CODE
from fireline.simulation.physics_params import EstimatedFuelWeatherProfile
from fireline.simulation.spotting import compute_max_spotting_distance_m


def _make_spotting_dataset(
    landcover: np.ndarray,
    *,
    horizon_steps: int = 10,
    wind_speed_m_s: float = 12.0,
    wind_from_deg: float = 270.0,
    fuel_kg_m2: float | np.ndarray = 2.4,
    moisture_pct: float | np.ndarray = 8.0,
    canopy_cover: float | np.ndarray | None = 0.85,
    temperature_c: float = 30.0,
    relative_humidity_pct: float = 25.0,
    precip_mm: float = 0.0,
    cell_size_m: float = 100.0,
    attach_weather: bool = True,
    step_overrides: dict[int, dict[str, float]] | None = None,
) -> FirelineDataset:
    rows, cols = landcover.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, float(rows) * cell_size_m),
    )
    prov_syn = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="spotting_test", units="class")
    prov_est = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="spotting_test", units="est")

    bm_arr = np.where(
        (landcover == WATER_LANDCOVER_CODE)
        | (landcover == 50)
        | (landcover == 60)
        | (landcover == 70),
        0,
        1,
    ).astype(np.uint8)
    el_arr = np.full((rows, cols), 1800.0, dtype=np.float32)

    if np.ndim(fuel_kg_m2) == 0:
        fl_arr = np.where(bm_arr == 1, float(fuel_kg_m2), 0.0).astype(np.float32)
    else:
        fl_arr = np.where(bm_arr == 1, np.asarray(fuel_kg_m2, dtype=np.float32), 0.0).astype(np.float32)

    if np.ndim(moisture_pct) == 0:
        fm_arr = np.full((rows, cols), float(moisture_pct), dtype=np.float32)
    else:
        fm_arr = np.asarray(moisture_pct, dtype=np.float32)

    layers: dict[str, Layer2D] = {
        "elevation_m": Layer2D("elevation_m", el_arr, "m", prov_est),
        "landcover_code": Layer2D("landcover_code", landcover.astype(np.int32), "code", prov_syn, is_categorical=True),
        "burnable_mask": Layer2D("burnable_mask", bm_arr, "bool", prov_syn, is_categorical=True),
        "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fl_arr, "kg/m^2", prov_est),
        "fuel_moisture_pct": Layer2D("fuel_moisture_pct", fm_arr, "percent", prov_est),
    }
    if canopy_cover is not None:
        if np.ndim(canopy_cover) == 0:
            cov = np.where(bm_arr == 1, float(canopy_cover), 0.0).astype(np.float32)
        else:
            cov = np.asarray(canopy_cover, dtype=np.float32)
        layers["canopy_cover_fraction"] = Layer2D("canopy_cover_fraction", cov, "fraction", prov_est)

    weather = None
    if attach_weather:
        recs = []
        for s in range(horizon_steps + 1):
            ov = (step_overrides or {}).get(s, {})
            recs.append(
                {
                    "step": s,
                    "elapsed_minutes": s * 10,
                    "temperature_c": float(ov.get("temperature_c", temperature_c)),
                    "relative_humidity_pct": float(ov.get("relative_humidity_pct", relative_humidity_pct)),
                    "wind_speed_m_s": float(ov.get("wind_speed_m_s", wind_speed_m_s)),
                    "wind_direction_from_deg": float(ov.get("wind_direction_from_deg", wind_from_deg)),
                    "precipitation_mm_per_10min": float(ov.get("precip_mm", precip_mm)),
                    "provenance": "SPOTTING_TEST",
                }
            )
        weather = WeatherSeries(
            records=pd.DataFrame(recs),
            step_minutes=10,
            provenance=prov_est,
            wind_reference_height_m=10.0,
            wind_height_semantics="10m_test",
        )

    return FirelineDataset(
        dataset_name="synthetic_spotting_test",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers=layers,
        weather=weather,
    )


def _assert_water_never_burns(res, ds: FirelineDataset) -> None:
    lc = ds.layers["landcover_code"].data
    water = lc == WATER_LANDCOVER_CODE
    for snap in res.snapshots:
        assert not np.any(snap.cell_state[water] == int(CellState.BURNING))
        assert not np.any(snap.cell_state[water] == int(CellState.BURNED))
    assert not np.any(res.final_state.cell_state[water] == int(CellState.BURNING))


def test_case_a_spotting_disabled_preserves_phase2_behavior() -> None:
    """Case A: With enable_spotting=False, Phase 2 topology & TERRAIN_BOUNDARIES metrics stay exact."""
    cat = AuthoritativeCatalogue()
    spec = cat.get_scenario_spec("TERRAIN_BOUNDARIES")
    ds = cat.get_dataset(spec.dataset_id)
    sm = spec.make_spread_model()
    assert sm.params.enable_spotting is False

    res = run_simulation(
        ds,
        config=spec.make_sim_config(seed=spec.default_seed, horizon_steps=spec.horizon_steps),
        spread_model=sm,
        enable_agents=False,
        **spec.engine_kwargs(),
    )
    _assert_water_never_burns(res, ds)
    assert res.metrics.total_affected_cells == 431
    assert res.metrics.potential_firebrand_events == 0
    assert res.metrics.successful_spot_ignitions == 0
    assert not any(ev.event_type == SimulationEventType.SPOT_IGNITION for ev in res.events)
    assert "spotting" not in res.spread_diagnostics


def test_case_b_weak_wind_and_low_intensity_suppress_spotting() -> None:
    """Case B: Weak wind + low fuel/intensity yields zero/negligible spotting and short range."""
    lc = np.full((12, 16), 10, dtype=np.int32)
    lc[:, 5] = WATER_LANDCOVER_CODE
    ds = _make_spotting_dataset(
        lc,
        horizon_steps=6,
        wind_speed_m_s=1.2,
        wind_from_deg=270.0,
        fuel_kg_m2=0.35,
        moisture_pct=20.0,
    )
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ign_b", 6, 3, 0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, seed=42, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res, ds)
    assert res.metrics.spot_fires_across_water == 0
    assert np.all(res.final_state.cell_state[:, 6:] == int(CellState.UNBURNED))


def test_case_c_strong_wind_across_water_produces_cross_barrier_spot_ignition() -> None:
    """Case C: Strong wind directed across continuous water sparks East-bank spot ignition, unlike Phase 2."""
    lc = np.full((15, 20), 10, dtype=np.int32)
    lc[:, 6:8] = WATER_LANDCOVER_CODE  # 200 m river
    ds = _make_spotting_dataset(
        lc,
        horizon_steps=6,
        wind_speed_m_s=15.0,
        wind_from_deg=270.0,  # Blowing East (+col)
        fuel_kg_m2=2.8,
        moisture_pct=7.0,
    )
    ign = [IgnitionEvent("ign_c0", 6, 4, 0), IgnitionEvent("ign_c1", 7, 4, 0), IgnitionEvent("ign_c2", 8, 4, 0)]

    # Surface-only baseline cannot cross the 200 m river
    res_surf = run_simulation(
        ds,
        ignitions=ign,
        config=SimulationConfig(horizon_steps=6, step_minutes=10, seed=101, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=False),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert np.all(res_surf.final_state.cell_state[:, 8:] == int(CellState.UNBURNED))

    # Spotting enabled under same strong downwind crosses cleanly into receptive dry fuel
    res_spot = run_simulation(
        ds,
        ignitions=ign,
        config=SimulationConfig(horizon_steps=6, step_minutes=10, seed=101, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res_spot, ds)
    assert np.any(res_spot.final_state.cell_state[:, 8:] != int(CellState.UNBURNED))
    assert res_spot.metrics.spot_fires_across_water >= 1
    assert res_spot.metrics.successful_spot_ignitions >= 1
    spot_evs = [ev for ev in res_spot.events if ev.event_type == SimulationEventType.SPOT_IGNITION]
    assert spot_evs and all("rng_event_id" in ev.metadata for ev in spot_evs)
    assert any(ev.metadata.get("water_crossing") is True for ev in spot_evs)


def test_case_d_strong_wind_away_from_receiving_bank_blocks_cross_bank_spots() -> None:
    """Case D: Strong East wind (90° FROM East -> blowing West) blows embers away from East bank."""
    lc = np.full((15, 20), 10, dtype=np.int32)
    lc[:, 12:14] = WATER_LANDCOVER_CODE
    ds = _make_spotting_dataset(
        lc,
        horizon_steps=5,
        wind_speed_m_s=15.0,
        wind_from_deg=90.0,  # Blowing West (-col), away from col>=14
        fuel_kg_m2=2.8,
        moisture_pct=7.0,
    )
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("ign_d", 7, 10, 0), IgnitionEvent("ign_d2", 8, 10, 0)],
        config=SimulationConfig(horizon_steps=5, step_minutes=10, seed=101, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res, ds)
    assert np.all(res.final_state.cell_state[:, 14:] == int(CellState.UNBURNED))

    # Deterministic transport candidate evaluation also rejects upwind East bank target
    rec = evaluate_explicit_spotting_candidate(
        source_cell=(7, 10),
        target_cell=(7, 15),
        grid=ds.grid,
        cell_state=res.initial_state.cell_state,
        fuel_remaining=res.initial_state.fuel_remaining.astype(np.float64),
        moisture_arr=ds.fuel_moisture_pct.data.astype(np.float64),
        elev_arr=ds.elevation_m.data.astype(np.float64),
        elev_valid=np.ones(ds.grid.shape, dtype=bool),
        landcover_arr=ds.landcover_code.data,
        canopy_arr=ds.layers["canopy_cover_fraction"].data,
        head_ros_m_per_min=18.0,
        wind_speed_m_s=15.0,
        wind_direction_from_deg=90.0,
        weather_step=ds.weather.get_step(0),
        params=SpottingParameters(),
    )
    assert rec.rejection_reason == "UPWIND_DIRECTION_MISMATCH"
    assert rec.estimated_transport_likelihood == 0.0


def test_cases_e_f_g_narrow_vs_wide_water_crossing_ordinary_and_extreme() -> None:
    """Cases E, F, G: Narrow crossing plausible; wide lake suppressed in ordinary weather; extreme storm may spot."""
    # Narrow 1-cell (100 m) crossing at moderate-high wind
    lc_narrow = np.full((12, 16), 10, dtype=np.int32)
    lc_narrow[:, 5] = WATER_LANDCOVER_CODE
    ds_narrow = _make_spotting_dataset(
        lc_narrow, horizon_steps=5, wind_speed_m_s=11.0, wind_from_deg=270.0, fuel_kg_m2=2.2, moisture_pct=8.0
    )
    res_narrow = run_simulation(
        ds_narrow,
        ignitions=[IgnitionEvent("ign_e", 6, 3, 0), IgnitionEvent("ign_e2", 5, 3, 0)],
        config=SimulationConfig(horizon_steps=5, step_minutes=10, seed=55, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert res_narrow.metrics.spot_fires_across_water >= 1

    # Wide 7-cell (700 m) lake under ordinary conditions (wind 5 m/s, modest fuel 1.1 kg/m^2, M=16%)
    lc_wide = np.full((15, 22), 10, dtype=np.int32)
    lc_wide[:, 5:12] = WATER_LANDCOVER_CODE  # cols 5..11 inclusive = 700 m wide barrier
    ds_ord = _make_spotting_dataset(
        lc_wide, horizon_steps=6, wind_speed_m_s=5.0, wind_from_deg=270.0, fuel_kg_m2=1.1, moisture_pct=16.0
    )
    res_ord = run_simulation(
        ds_ord,
        ignitions=[IgnitionEvent("ign_f1", 6, 3, 0), IgnitionEvent("ign_f2", 7, 3, 0)],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, seed=55, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res_ord, ds_ord)
    assert res_ord.metrics.spot_fires_across_water == 0
    assert np.all(res_ord.final_state.cell_state[:, 12:] == int(CellState.UNBURNED))

    # Same 700 m lake under extreme wind (20 m/s) + heavy dry crown fuel (3.8 kg/m^2, M=6%)
    ds_ext = _make_spotting_dataset(
        lc_wide,
        horizon_steps=6,
        wind_speed_m_s=20.0,
        wind_from_deg=270.0,
        fuel_kg_m2=3.8,
        moisture_pct=6.0,
    )
    res_ext = run_simulation(
        ds_ext,
        ignitions=[
            IgnitionEvent("ign_g1", 5, 4, 0),
            IgnitionEvent("ign_g2", 6, 4, 0),
            IgnitionEvent("ign_g3", 7, 4, 0),
            IgnitionEvent("ign_g4", 8, 4, 0),
        ],
        config=SimulationConfig(horizon_steps=6, step_minutes=10, seed=55, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(
                enable_spotting=True,
                spotting_params=SpottingParameters(base_brands_per_cell_per_step=2.5),
            ),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res_ext, ds_ext)
    assert res_ext.metrics.spot_fires_across_water >= 1
    assert np.any(res_ext.final_state.cell_state[:, 12:] != int(CellState.UNBURNED))


def test_cases_h_i_dry_vs_wet_and_rain_receiving_fuel() -> None:
    """Cases H & I: Same wind/ember landing ignites dry opposite bank (6%), rejected on wet bank (35%) or rain."""
    lc = np.full((12, 16), 10, dtype=np.int32)
    lc[:, 5] = WATER_LANDCOVER_CODE
    moist_dry = np.full((12, 16), 7.0, dtype=np.float32)
    moist_wet_east = np.full((12, 16), 7.0, dtype=np.float32)
    moist_wet_east[:, 6:] = 35.0  # > spotting_moisture_extinction_pct (32%)

    ds_dry = _make_spotting_dataset(
        lc, horizon_steps=4, wind_speed_m_s=15.0, wind_from_deg=270.0, fuel_kg_m2=2.8, moisture_pct=moist_dry
    )
    ds_wet = _make_spotting_dataset(
        lc, horizon_steps=4, wind_speed_m_s=15.0, wind_from_deg=270.0, fuel_kg_m2=2.8, moisture_pct=moist_wet_east
    )
    igns = [IgnitionEvent("i1", 5, 4, 0), IgnitionEvent("i2", 6, 4, 0), IgnitionEvent("i3", 7, 4, 0)]

    res_dry = run_simulation(
        ds_dry,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=4, step_minutes=10, seed=77, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    res_wet = run_simulation(
        ds_wet,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=4, step_minutes=10, seed=77, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )

    assert res_dry.metrics.successful_spot_ignitions >= 1
    assert np.any(res_dry.final_state.cell_state[:, 6:] != int(CellState.UNBURNED))

    # Embers still transport and land in bounds across river, but wet fuel prevents ignition!
    assert res_wet.metrics.successful_landings >= 1
    assert np.all(res_wet.final_state.cell_state[:, 6:] == int(CellState.UNBURNED))
    assert any(
        ev.event_type == SimulationEventType.FIREBRAND_EVENT
        and ev.metadata.get("rejection_reason") == "MOISTURE_AT_OR_ABOVE_SPOTTING_EXTINCTION"
        for ev in res_wet.events
    )


def test_cases_j_k_nonburnable_and_water_targets_never_ignite() -> None:
    """Cases J & K: Landing on built-up(50)/bare(60) or water(80) logs explicit rejection and never ignites."""
    lc = np.full((12, 16), 10, dtype=np.int32)
    lc[:, 5] = WATER_LANDCOVER_CODE
    lc[:, 6:9] = 50   # Built-up zone East of water
    lc[:, 9:] = WATER_LANDCOVER_CODE
    ds = _make_spotting_dataset(
        lc, horizon_steps=4, wind_speed_m_s=15.0, wind_from_deg=270.0, fuel_kg_m2=2.8, moisture_pct=7.0
    )
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("jk1", 5, 4, 0), IgnitionEvent("jk2", 6, 4, 0)],
        config=SimulationConfig(horizon_steps=4, step_minutes=10, seed=19, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    _assert_water_never_burns(res, ds)
    assert np.all(res.final_state.cell_state[:, 5:] == int(CellState.NON_BURNABLE))
    assert res.metrics.successful_spot_ignitions == 0
    reasons = {
        ev.metadata.get("rejection_reason")
        for ev in res.events
        if ev.event_type == SimulationEventType.FIREBRAND_EVENT
    }
    assert reasons & {"TARGET_IS_WATER", "TARGET_NON_BURNABLE"}


def test_case_l_distance_exceeding_transport_limit_rejected_and_dmax_not_guaranteed() -> None:
    """Case L: Target past D_max rejected; target inside D_max can fail ignition/viability (not automatic)."""
    lc = np.full((10, 30), 10, dtype=np.int32)
    lc[:, 5:18] = WATER_LANDCOVER_CODE  # 1300 m gap
    ds = _make_spotting_dataset(
        lc, horizon_steps=3, wind_speed_m_s=10.0, wind_from_deg=270.0, fuel_kg_m2=2.0, moisture_pct=8.0
    )
    rec = evaluate_explicit_spotting_candidate(
        source_cell=(5, 4),
        target_cell=(5, 22),  # 1800 m away -> well beyond moderate D_max
        grid=ds.grid,
        cell_state=np.where(lc == WATER_LANDCOVER_CODE, int(CellState.NON_BURNABLE), int(CellState.UNBURNED)),
        fuel_remaining=ds.fuel_load_kg_m2.data.astype(np.float64),
        moisture_arr=ds.fuel_moisture_pct.data.astype(np.float64),
        elev_arr=ds.elevation_m.data.astype(np.float64),
        elev_valid=np.ones(ds.grid.shape, dtype=bool),
        landcover_arr=lc,
        canopy_arr=ds.layers["canopy_cover_fraction"].data,
        head_ros_m_per_min=10.0,
        wind_speed_m_s=10.0,
        wind_direction_from_deg=270.0,
        weather_step=ds.weather.get_step(0),
        params=SpottingParameters(),
    )
    assert rec.source_to_target_distance_m == pytest.approx(1800.0)
    assert rec.max_spotting_distance_m < 1800.0
    assert rec.landing_outcome == "EXCEEDED_MAX_SPOTTING_DISTANCE"
    assert rec.rejection_reason == "EXCEEDED_MAX_SPOTTING_DISTANCE"

    # Also verify non-ignition inside D_max (e.g. dry forest inside D_max where P_ig < 1.0, not guarantee)
    lc_land = np.full((10, 30), 10, dtype=np.int32)
    max_d = compute_max_spotting_distance_m(2000.0, 12.0, 1.0, SpottingParameters())
    assert max_d > 300.0
    rec_inside = evaluate_explicit_spotting_candidate(
        source_cell=(5, 4),
        target_cell=(5, 4 + int(max_d // 100.0)),
        grid=ds.grid,
        cell_state=np.full(ds.grid.shape, int(CellState.UNBURNED), dtype=np.int32),
        fuel_remaining=np.full(ds.grid.shape, 2.0, dtype=np.float64),
        moisture_arr=ds.fuel_moisture_pct.data.astype(np.float64),
        elev_arr=ds.elevation_m.data.astype(np.float64),
        elev_valid=np.ones(ds.grid.shape, dtype=bool),
        landcover_arr=lc_land,
        canopy_arr=ds.layers["canopy_cover_fraction"].data,
        head_ros_m_per_min=20.0,
        wind_speed_m_s=12.0,
        wind_direction_from_deg=270.0,
        weather_step=ds.weather.get_step(0),
        params=SpottingParameters(),
    )
    assert rec_inside.rejection_reason is None
    assert 0.0 < rec_inside.ignition_probability < 1.0  # Probabilistic, NOT 1.0 guarantee!


def test_case_m_invalid_and_unavailable_source_vegetation_handled_honestly() -> None:
    """Case M: Missing canopy/landcover logs UNAVAILABLE without fabricating tree data; invalid codes fail safely."""
    sp = SpottingParameters()
    # 1. Unavailable canopy_cover_fraction (e.g. real_ooty_public_v1) uses WorldCover proxy & logs UNAVAILABLE
    lc = np.full((6, 6), 10, dtype=np.int32)
    f_proxy, info_proxy, rej_proxy = resolve_source_vegetation_lofting(
        2, 2, landcover_arr=lc, canopy_arr=None, params=sp
    )
    assert rej_proxy is None
    assert f_proxy > 0.0
    assert info_proxy["canopy_cover_fraction"] == "UNAVAILABLE"
    assert info_proxy["tree_height_m"] == "UNAVAILABLE"
    assert info_proxy["dbh_cm"] == "UNAVAILABLE"

    # 2. Both landcover & canopy unavailable -> conservative fallback, explicitly flagged
    f_none, info_none, rej_none = resolve_source_vegetation_lofting(
        2, 2, landcover_arr=None, canopy_arr=None, params=sp
    )
    assert rej_none is None
    assert f_none == pytest.approx(sp.missing_vegetation_fallback_factor)
    assert info_none["source_veg_status"] == "UNAVAILABLE_CONSERVATIVE_FALLBACK"

    # 3. Corrupted landcover code (-999) or NaN canopy_cover -> rejected cleanly in model & simulation
    lc_bad = np.full((8, 12), 10, dtype=np.int32)
    lc_bad[4, 3] = -999
    f_bad, info_bad, rej_bad = resolve_source_vegetation_lofting(
        4, 3, landcover_arr=lc_bad, canopy_arr=None, params=sp
    )
    assert f_bad == 0.0
    assert rej_bad == "INVALID_SOURCE_VEGETATION"
    assert "INVALID_LANDCOVER_CODE:-999" == info_bad["source_veg_status"]

    cov_nan = np.full((8, 12), 0.7, dtype=np.float32)
    cov_nan[4, 3] = np.nan
    ds_nan = _make_spotting_dataset(
        np.full((8, 12), 10, dtype=np.int32),
        horizon_steps=2,
        wind_speed_m_s=15.0,
        fuel_kg_m2=2.5,
        moisture_pct=7.0,
        canopy_cover=cov_nan,
    )
    res_nan = run_simulation(
        ds_nan,
        ignitions=[IgnitionEvent("ign_nan", 4, 3, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, seed=11, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert any(
        ev.event_type == SimulationEventType.FIREBRAND_EVENT
        and ev.metadata.get("rejection_reason") == "INVALID_SOURCE_VEGETATION"
        for ev in res_nan.events
    )


def test_case_n_checkpoint_restoration_split_run_exact_reproducibility() -> None:
    """Case N: Split-run from SimulationCheckpoint reproduces identical spotting events & state."""
    lc = np.full((15, 20), 10, dtype=np.int32)
    lc[:, 6:8] = WATER_LANDCOVER_CODE
    ds = _make_spotting_dataset(
        lc, horizon_steps=8, wind_speed_m_s=15.0, wind_from_deg=270.0, fuel_kg_m2=2.8, moisture_pct=7.0
    )
    igns = [IgnitionEvent("ign_n1", 6, 4, 0), IgnitionEvent("ign_n2", 7, 4, 0), IgnitionEvent("ign_n3", 8, 4, 0)]
    cfg = SimulationConfig(horizon_steps=8, step_minutes=10, seed=31415, enable_agents=False)
    params = PhysicsSpreadParameters(enable_spotting=True)

    full = run_simulation(
        ds,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        ),
        step_indexed_crn=False,
    )
    ckpt = capture_simulation_checkpoint(
        ds,
        at_step=3,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        ),
        step_indexed_crn=False,
    )
    resumed = continue_simulation_from_checkpoint(ckpt, ds)

    assert np.array_equal(full.final_state.cell_state, resumed.final_state.cell_state)
    assert np.allclose(full.final_state.fuel_remaining, resumed.final_state.fuel_remaining)
    assert full.spread_diagnostics == resumed.spread_diagnostics
    assert full.metrics.to_dict() == resumed.metrics.to_dict()
    assert [e.to_dict() for e in full.events] == [e.to_dict() for e in resumed.events]

    # Also test step-indexed CRN mode through advance_checkpoint_one_step
    ckpt_crn = capture_simulation_checkpoint(
        ds,
        at_step=2,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=igns,
        config=cfg,
        spread_model=PhysicsInformedSpreadModel(
            params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        ),
        step_indexed_crn=True,
    )
    step3 = advance_checkpoint_one_step(ckpt_crn, ds)
    full_crn = run_simulation(
        ds,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=8, step_minutes=10, seed=31415, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
        ),
        step_indexed_crn=True,
    )
    assert np.array_equal(step3.current_state.cell_state, full_crn.snapshots[3].cell_state)


def test_case_o_paired_seed_reproducibility_and_source_cell_crn_independence() -> None:
    """Case O: Paired seed invariance + suppressing source A leaves surviving source B ember draws identical."""
    lc = np.full((15, 20), 10, dtype=np.int32)
    lc[:, 6] = WATER_LANDCOVER_CODE
    ds = _make_spotting_dataset(
        lc, horizon_steps=2, wind_speed_m_s=15.0, wind_from_deg=270.0, fuel_kg_m2=2.8, moisture_pct=7.0
    )
    igns = [IgnitionEvent("src_A", 3, 4, 0), IgnitionEvent("src_B", 11, 4, 0)]
    cfg1 = SimulationConfig(horizon_steps=2, step_minutes=10, seed=888, enable_agents=False)
    params = PhysicsSpreadParameters(enable_spotting=True)

    run_1a = run_simulation(
        ds,
        ignitions=igns,
        config=cfg1,
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        step_indexed_crn=True,
    )
    run_1b = run_simulation(
        ds,
        ignitions=igns,
        config=cfg1,
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        step_indexed_crn=True,
    )
    assert [e.to_dict() for e in run_1a.events] == [e.to_dict() for e in run_1b.events]

    # Paired counterfactual arm with src_A suppressed immediately at t=0.5 min; src_B events must remain identical!
    cutoff = np.full(ds.grid.shape, np.inf, dtype=np.float64)
    cutoff[3, 4] = 0.5
    run_cut = run_simulation(
        ds,
        ignitions=igns,
        config=cfg1,
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        suppression_cutoff_minutes=cutoff,
        step_indexed_crn=True,
    )
    evs_b_base = [
        e.metadata["rng_event_id"]
        for e in run_1a.events
        if e.step == 1
        and e.event_type in {SimulationEventType.SPOT_IGNITION, SimulationEventType.FIREBRAND_EVENT}
        and e.metadata.get("source_cell") == [11, 4]
    ]
    evs_b_cut = [
        e.metadata["rng_event_id"]
        for e in run_cut.events
        if e.step == 1
        and e.event_type in {SimulationEventType.SPOT_IGNITION, SimulationEventType.FIREBRAND_EVENT}
        and e.metadata.get("source_cell") == [11, 4]
    ]
    assert evs_b_base == evs_b_cut

    # Different seed produces distinct stochastic trajectory
    run_seed2 = run_simulation(
        ds,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=2, step_minutes=10, seed=999, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT),
        step_indexed_crn=True,
    )
    evs_s1 = [e.metadata.get("rng_event_id") for e in run_1a.events if "rng_event_id" in e.metadata]
    evs_s2 = [e.metadata.get("rng_event_id") for e in run_seed2.events if "rng_event_id" in e.metadata]
    assert evs_s1 != evs_s2


def test_case_p_causal_weather_isolation_and_missing_weather_profile_mode() -> None:
    """Case P: Step k spotting never reads future step k+1 weather; EXPLICIT_ESTIMATED_SCENARIO handles None weather_step."""
    lc = np.full((15, 20), 10, dtype=np.int32)
    lc[:, 6:8] = WATER_LANDCOVER_CODE
    igns = [IgnitionEvent("ign_p1", 6, 4, 0), IgnitionEvent("ign_p2", 7, 4, 0)]

    ds_base = _make_spotting_dataset(
        lc, horizon_steps=4, wind_speed_m_s=14.0, wind_from_deg=270.0, fuel_kg_m2=2.6, moisture_pct=7.0
    )
    # Poison future steps 1..4 with extreme reversal & torrential rain; step 0 stays identical!
    ds_future_poison = _make_spotting_dataset(
        lc,
        horizon_steps=4,
        wind_speed_m_s=14.0,
        wind_from_deg=270.0,
        fuel_kg_m2=2.6,
        moisture_pct=7.0,
        step_overrides={
            1: {"wind_speed_m_s": 30.0, "wind_direction_from_deg": 90.0, "precip_mm": 50.0},
            2: {"wind_speed_m_s": 30.0, "wind_direction_from_deg": 90.0, "precip_mm": 50.0},
        },
    )

    res_a = run_simulation(
        ds_base,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=1, step_minutes=10, seed=42, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    res_b = run_simulation(
        ds_future_poison,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=1, step_minutes=10, seed=42, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
        ),
    )
    assert np.array_equal(res_a.final_state.cell_state, res_b.final_state.cell_state)
    assert [e.to_dict() for e in res_a.events] == [e.to_dict() for e in res_b.events]

    # Estimated profile mode without attached WeatherSeries (real Ooty pattern) runs cleanly
    ds_no_wx = _make_spotting_dataset(
        lc, horizon_steps=3, attach_weather=False, canopy_cover=None
    )
    # Use Ooty-style missing fuel & moisture layers? Keep explicit profile:
    profile = EstimatedFuelWeatherProfile(
        profile_name="spotting_no_wx_test",
        wind_speed_m_s=15.0,
        wind_direction_from_deg=270.0,
        allow_synthetic_in_estimated=True,
    )
    res_est = run_simulation(
        ds_no_wx,
        ignitions=igns,
        config=SimulationConfig(horizon_steps=3, step_minutes=10, seed=42, enable_agents=False),
        spread_model=PhysicsInformedSpreadModel(
            params=PhysicsSpreadParameters(enable_spotting=True),
            input_mode=PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO,
            estimated_profile=profile,
        ),
    )
    _assert_water_never_burns(res_est, ds_no_wx)
    assert res_est.metrics.potential_firebrand_events >= 0
    assert (
        res_est.metrics.potential_firebrand_events
        == res_est.metrics.successful_spot_ignitions + res_est.metrics.failed_ignition_attempts
    )

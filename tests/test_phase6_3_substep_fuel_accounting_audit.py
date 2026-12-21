"""Phase 6.3 regression tests: sub-step combustion & per-cell fuel accounting."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentEventType,
    AgentSystemConfig,
    CellState,
    FirelineDataset,
    FrontPersistencePolicy,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    ProvenanceKind,
    SimulationConfig,
    SimulationEventType,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    WeatherSeries,
    compute_fuel_mass_kg,
    compute_fuel_mass_tonnes,
    integrate_interval_fuel_consumption,
    run_simulation,
)


def _make_ds(
    burnable_mask: np.ndarray,
    fuel_kg_m2: np.ndarray,
    *,
    cell_size_m: float = 100.0,
    horizon_steps: int = 6,
) -> FirelineDataset:
    rows, cols = burnable_mask.shape
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        step_minutes=10,
        horizon_steps=horizon_steps,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, float(rows * cell_size_m)),
    )
    prov = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="phase6_3_audit", units="mixed")
    elev = np.zeros((rows, cols), dtype=np.float32)
    moist = np.zeros((rows, cols), dtype=np.float32)
    lc = np.where(burnable_mask == 1, 30, 80).astype(np.int32)
    wdf = pd.DataFrame(
        {
            "step": np.arange(horizon_steps, dtype=np.int64),
            "elapsed_minutes": np.arange(horizon_steps, dtype=np.int64) * 10,
            "temperature_c": 20.0,
            "relative_humidity_pct": 50.0,
            "wind_speed_m_s": 0.0,
            "wind_direction_from_deg": 0.0,
            "precipitation_mm_per_10min": 0.0,
            "provenance": "TEST_FIXTURE",
        }
    )
    return FirelineDataset(
        dataset_name="phase6_3_audit",
        dataset_status="TEST_FIXTURE",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", prov),
            "landcover_code": Layer2D("landcover_code", lc, "ESA WorldCover class code", prov, is_categorical=True),
            "burnable_mask": Layer2D("burnable_mask", burnable_mask.astype(np.uint8), "binary {0,1}", prov, is_categorical=True),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel_kg_m2.astype(np.float32), "kg/m^2", prov),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", prov),
        },
        weather=WeatherSeries(records=wdf, step_minutes=10, provenance=prov),
    )


def _chain_ds(
    fuel_a: float = 2.0,
    fuel_b: float = 1.0,
    fuel_c: float = 1.0,
    *,
    cell_size_m: float = 100.0,
) -> FirelineDataset:
    # Strict 1D corridor on row 2: A=(2,1) -> B=(2,2) -> C=(2,3)
    bm = np.zeros((5, 5), dtype=np.uint8)
    bm[2, 1:4] = 1
    fuel = np.zeros((5, 5), dtype=np.float32)
    fuel[2, 1] = fuel_a
    fuel[2, 2] = fuel_b
    fuel[2, 3] = fuel_c
    return _make_ds(bm, fuel, cell_size_m=cell_size_m)


def _ros_model(
    ros_m_per_min: float = 40.0,
    *,
    allow_chaining: bool = True,
    policy: FrontPersistencePolicy = FrontPersistencePolicy.PERSIST_PAST_BOUNDARY,
) -> PhysicsInformedSpreadModel:
    # fuel_load_exponent=0.0 keeps ROS strictly constant regardless of cell fuel load.
    return PhysicsInformedSpreadModel(
        params=PhysicsSpreadParameters(
            base_ros_m_per_min=ros_m_per_min,
            max_ros_m_per_min=100.0,
            fuel_load_exponent=0.0,
            allow_substep_chaining=allow_chaining,
            front_persistence_policy=policy,
        ),
        input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT,
    )


# 1. Controlled A -> B -> C with B remaining active at interval end
def test_chain_a_b_c_analytical_substep_fuel_consumption() -> None:
    ds = _chain_ds(fuel_a=2.0, fuel_b=1.0, fuel_c=1.0)
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
    )
    assert res.arrival_time_minutes is not None
    assert res.arrival_time_minutes[2, 1] == pytest.approx(0.0, abs=1e-9)
    assert res.arrival_time_minutes[2, 2] == pytest.approx(2.5, abs=1e-9)
    assert res.arrival_time_minutes[2, 3] == pytest.approx(5.0, abs=1e-9)

    st = res.final_state
    # Analytical consumed: A = 0.1 * 10 = 1.00, B = 0.1 * (10 - 2.5) = 0.75, C = 0.1 * (10 - 5.0) = 0.50
    assert float(st.fuel_consumed[2, 1]) == pytest.approx(1.00, abs=1e-6)
    assert float(st.fuel_remaining[2, 1]) == pytest.approx(1.00, abs=1e-6)
    assert float(st.fuel_consumed[2, 2]) == pytest.approx(0.75, abs=1e-6)
    assert float(st.fuel_remaining[2, 2]) == pytest.approx(0.25, abs=1e-6)
    assert float(st.fuel_consumed[2, 3]) == pytest.approx(0.50, abs=1e-6)
    assert float(st.fuel_remaining[2, 3]) == pytest.approx(0.50, abs=1e-6)
    assert int(st.cell_state[2, 1]) == int(CellState.BURNING)
    assert int(st.cell_state[2, 2]) == int(CellState.BURNING)
    assert int(st.cell_state[2, 3]) == int(CellState.BURNING)

    # Event metadata exposes exact sub-step ignition_time_minutes
    ign_evs = {
        (ev.row, ev.col): ev.metadata["ignition_time_minutes"]
        for ev in res.events
        if ev.event_type == SimulationEventType.CELL_IGNITED and ev.metadata.get("cause") == "spread_proposal"
    }
    assert ign_evs[(2, 2)] == pytest.approx(2.5, abs=1e-6)
    assert ign_evs[(2, 3)] == pytest.approx(5.0, abs=1e-6)


# 2. B naturally burning out mid-interval and exactly at interval end
def test_secondary_natural_burnout_mid_interval_and_exact_end() -> None:
    # Mid-interval burnout: B ignites at 2.5, fuel=0.50, q=0.1 -> burns out at 7.5 min < 10.0
    ds_mid = _chain_ds(fuel_a=2.0, fuel_b=0.50, fuel_c=1.0)
    r_mid = run_simulation(
        ds_mid,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
    )
    assert int(r_mid.final_state.cell_state[2, 2]) == int(CellState.BURNED)
    assert float(r_mid.final_state.fuel_remaining[2, 2]) == 0.0
    assert float(r_mid.final_state.fuel_consumed[2, 2]) == pytest.approx(0.50, abs=1e-6)

    # Exact interval-end burnout: B ignites at 2.5, fuel=0.75, q=0.1 -> burns out at exact 10.0 min
    ds_end = _chain_ds(fuel_a=2.0, fuel_b=0.75, fuel_c=1.0)
    r_end = run_simulation(
        ds_end,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
    )
    assert int(r_end.final_state.cell_state[2, 2]) == int(CellState.BURNED)
    assert float(r_end.final_state.fuel_remaining[2, 2]) == 0.0
    assert float(r_end.final_state.fuel_consumed[2, 2]) == pytest.approx(0.75, abs=1e-6)
    assert r_end.metrics.burned_cells == 1
    assert r_end.metrics.burning_cells == 2


# 3. B suppressed before natural burnout (direct cutoff + multi-interval MultiAgentController)
def test_secondary_suppression_before_burnout_preserves_residual_fuel() -> None:
    ds = _chain_ds(fuel_a=2.0, fuel_b=1.0, fuel_c=1.0)

    # Case 3a: t_sup(B) = 6.0 (after C ignites at 5.0, before burnout at 12.5)
    # B burns 0.1 * (6.0 - 2.5) = 0.35 kg/m^2, retains 0.65 kg/m^2, state = SUPPRESSED.
    cut_a = np.full(ds.grid.shape, np.inf, dtype=np.float64)
    cut_a[2, 2] = 6.0
    r_a = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
        suppression_cutoff_minutes=cut_a,
    )
    assert int(r_a.final_state.cell_state[2, 2]) == int(CellState.SUPPRESSED)
    assert float(r_a.final_state.fuel_consumed[2, 2]) == pytest.approx(0.35, abs=1e-6)
    assert float(r_a.final_state.fuel_remaining[2, 2]) == pytest.approx(0.65, abs=1e-6)
    assert int(r_a.final_state.cell_state[2, 3]) == int(CellState.BURNING)
    assert r_a.metrics.suppressed_cells == 1
    assert r_a.metrics.targets_suppressed_count == 1
    assert r_a.metrics.burned_cells == 0

    # Case 3b: t_sup(B) = 4.5 (before C arrives at 5.0) -> B burns 0.20, retains 0.80, C blocked!
    cut_b = np.full(ds.grid.shape, np.inf, dtype=np.float64)
    cut_b[2, 2] = 4.5
    r_b = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
        suppression_cutoff_minutes=cut_b,
    )
    assert int(r_b.final_state.cell_state[2, 2]) == int(CellState.SUPPRESSED)
    assert float(r_b.final_state.fuel_consumed[2, 2]) == pytest.approx(0.20, abs=1e-6)
    assert float(r_b.final_state.fuel_remaining[2, 2]) == pytest.approx(0.80, abs=1e-6)
    assert int(r_b.final_state.cell_state[2, 3]) == int(CellState.UNBURNED)
    assert float(r_b.final_state.fuel_consumed[2, 3]) == 0.0

    # Case 3c: Multi-interval MultiAgentController with partial suppression + capacity exhaustion
    # Step 0 [0, 10) with q=0.05 (orthogonal engagement; 100 m @ 4 m/s = 100/240 = 0.416667 min):
    #   U1 walks (1,2) -> (2,2) in 0.416667 min, engages A=(2,1) until t_burnout(A)=8.0 min,
    #   expending 2.0 * (8.0 - 100/240) = 15.166667 units; with cooldown=0.0, returns AVAILABLE at t=10.
    #   B=(2,2) ignites at t=2.5 -> burns 0.05 * 7.5 = 0.375 kg/m^2 in step 0 (rem=0.625, burns out at 22.5).
    # Step 1 [10, 20):
    #   U1 steps (2,2) -> (1,2) (arrives at 10.416667 min) and suppresses B at 19.416667 min (< 22.5)!
    #   Expected B fuel: step0=0.375 + step1=0.05*(9.0 + 100/240) = 0.8458333 consumed, 0.1541667 retained!
    bm_open = np.zeros((5, 5), dtype=np.uint8)
    bm_open[2, 1:4] = 1
    bm_open[1, 2] = 1  # traversable approach for unit
    fuel_open = np.zeros((5, 5), dtype=np.float32)
    fuel_open[2, 1] = 0.40
    fuel_open[2, 2] = 1.00
    fuel_open[2, 3] = 1.00
    fuel_open[1, 2] = 0.00  # non-fuel staging cell
    ds_ag = _make_ds(bm_open, fuel_open)
    travel_min = 100.0 / (4.0 * 60.0)
    cap_on_a = 2.0 * (8.0 - travel_min)
    exp_b_cons = 0.05 * (7.5 + travel_min + 9.0)
    r_ag = run_simulation(
        ds_ag,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=_ros_model(40.0),
        enable_agents=True,
        units=[UnitSpec("U1", 1, 2, 4.0, 50.0, 2.0, 0.0)],
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=18.0)),
    )
    assert int(r_ag.final_state.cell_state[2, 1]) == int(CellState.BURNED)
    assert int(r_ag.final_state.cell_state[2, 2]) == int(CellState.SUPPRESSED)
    assert float(r_ag.final_state.fuel_consumed[2, 2]) == pytest.approx(exp_b_cons, abs=1e-5)
    assert float(r_ag.final_state.fuel_remaining[2, 2]) == pytest.approx(1.0 - exp_b_cons, abs=1e-5)
    assert r_ag.metrics.fuel_mass_within_tolerance is True

    # Partial effort + capacity exhaustion (cap_on_a + 6.0) leaves B BURNING with effort=6.0
    r_exh = run_simulation(
        ds_ag,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.05),
        spread_model=_ros_model(40.0),
        enable_agents=True,
        units=[UnitSpec("U1", 1, 2, 4.0, cap_on_a + 6.0, 2.0, 0.0)],
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=18.0)),
    )
    assert int(r_exh.final_state.cell_state[2, 2]) == int(CellState.BURNING)
    assert float(r_exh.final_state.fuel_consumed[2, 2]) == pytest.approx(0.875, abs=1e-5)
    assert float(r_exh.final_state.fuel_remaining[2, 2]) == pytest.approx(0.125, abs=1e-5)
    assert float(r_exh.final_state.suppression_effort[2, 2]) == pytest.approx(6.0, abs=1e-5)


# 4. B burning out before AND exactly at attempted suppression completion
def test_secondary_burnout_beats_or_ties_suppression() -> None:
    # B ignites at 2.5, fuel=0.40, q=0.1 -> natural burnout at 6.5 min.
    ds = _chain_ds(fuel_a=2.0, fuel_b=0.40, fuel_c=1.0)
    for t_sup in (8.0, 6.5):
        cut = np.full(ds.grid.shape, np.inf, dtype=np.float64)
        cut[2, 2] = t_sup
        res = run_simulation(
            ds,
            ignitions=[IgnitionEvent("a", 2, 1, 0)],
            config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
            spread_model=_ros_model(40.0),
            suppression_cutoff_minutes=cut,
        )
        assert int(res.final_state.cell_state[2, 2]) == int(CellState.BURNED)
        assert float(res.final_state.fuel_remaining[2, 2]) == 0.0
        assert float(res.final_state.fuel_consumed[2, 2]) == pytest.approx(0.40, abs=1e-6)
        assert res.metrics.suppressed_cells == 0

    # Multi-interval controller burnout race caused by sub-step fuel deduction!
    # A has fuel=0.5 (burns out at t=5.0 in step 0). B ignites at 2.5 with fuel=1.0, q=0.1:
    #   Step 0 consumes 0.75 -> B starts step 1 with 0.25 -> burns out at t=12.5 min!
    #   Without sub-step accounting B would falsely start step 1 with 1.0 and be suppressed at 16.0 min!
    bm_open = np.zeros((5, 5), dtype=np.uint8)
    bm_open[2, 1:3] = 1
    bm_open[1, 2] = 1
    fuel_open = np.zeros((5, 5), dtype=np.float32)
    fuel_open[2, 1] = 0.5
    fuel_open[2, 2] = 1.0
    ds_race = _make_ds(bm_open, fuel_open)
    r_race = run_simulation(
        ds_race,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
        enable_agents=True,
        units=[UnitSpec("U1", 1, 2, 4.0, 50.0, 3.0, 10.0)],  # suppresses at t=10 + 18/3 = 16.0 > 12.5
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=18.0)),
    )
    assert int(r_race.final_state.cell_state[2, 2]) == int(CellState.BURNED)
    assert float(r_race.final_state.fuel_remaining[2, 2]) == 0.0
    assert float(r_race.final_state.fuel_consumed[2, 2]) == pytest.approx(1.0, abs=1e-6)
    assert r_race.metrics.suppressed_cells == 0
    assert not any(ev.event_type == AgentEventType.TARGET_SUPPRESSED for ev in r_race.agent_events)


# 5. Multiple secondary cells with distinct ignition times on a 2D grid
def test_multiple_secondary_cells_distinct_ignition_times() -> None:
    bm = np.ones((7, 7), dtype=np.uint8)
    fuel = np.full((7, 7), 2.0, dtype=np.float32)
    ds = _make_ds(bm, fuel)
    q = 0.1
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("o", 3, 3, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=q),
        spread_model=_ros_model(40.0),
    )
    arr = res.arrival_time_minutes
    assert arr is not None
    expected_cells = [
        (3, 3, 0.0),                          # origin
        (3, 4, 2.5),                          # cardinal hop 1
        (4, 4, 2.5 * math.sqrt(2.0)),         # diagonal hop 1
        (3, 5, 5.0),                          # cardinal hop 2
        (3, 6, 7.5),                          # cardinal hop 3
        (0, 0, math.inf),                     # unreached in step 0
    ]
    for r, c, t_exp in expected_cells:
        if math.isinf(t_exp):
            assert math.isinf(float(arr[r, c]))
            assert float(res.final_state.fuel_consumed[r, c]) == 0.0
            assert float(res.final_state.fuel_remaining[r, c]) == pytest.approx(2.0, abs=1e-6)
        else:
            assert float(arr[r, c]) == pytest.approx(t_exp, abs=1e-6)
            exp_cons = q * (10.0 - t_exp)
            assert float(res.final_state.fuel_consumed[r, c]) == pytest.approx(exp_cons, abs=1e-5)
            assert float(res.final_state.fuel_remaining[r, c]) == pytest.approx(2.0 - exp_cons, abs=1e-5)


# 6, 7, 8. Multi-interval continuity, zero duplicate deduction, per-cell & domain mass balance
def test_multi_interval_continuity_no_double_deduction_and_per_cell_balance() -> None:
    ds = _chain_ds(fuel_a=2.5, fuel_b=1.0, fuel_c=1.2)
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=3, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
    )
    # Step 0 [0, 10): A burns 1.00 (rem 1.50), B burns 0.75 (rem 0.25), C burns 0.50 (rem 0.70)
    s1 = res.snapshots[1]
    assert float(s1.fuel_remaining_mass_kg) == pytest.approx((1.50 + 0.25 + 0.70) * 10_000.0, abs=1e-1)
    assert float(s1.fuel_consumed_mass_kg) == pytest.approx((1.00 + 0.75 + 0.50) * 10_000.0, abs=1e-1)

    # Step 1 [10, 20): A burns 1.00 (rem 0.50), B burns 0.25 (BURNED, total=1.00, NEVER 1.75!),
    #                  C burns 0.70 (BURNED, total=1.20)
    s2 = res.snapshots[2]
    assert float(s2.fuel_consumed_mass_kg) == pytest.approx((2.00 + 1.00 + 1.20) * 10_000.0, abs=1e-1)
    assert float(s2.fuel_remaining_mass_kg) == pytest.approx(0.50 * 10_000.0, abs=1e-1)

    # Step 2 [20, 30): A burns final 0.50 (BURNED, total=2.50), B & C remain 0.0 remaining
    st = res.final_state
    assert float(st.fuel_consumed[2, 1]) == pytest.approx(2.50, abs=1e-6)
    assert float(st.fuel_consumed[2, 2]) == pytest.approx(1.00, abs=1e-6)
    assert float(st.fuel_consumed[2, 3]) == pytest.approx(1.20, abs=1e-6)
    assert np.all(st.fuel_remaining == 0.0)
    assert int(st.cell_state[2, 1]) == int(CellState.BURNED)
    assert int(st.cell_state[2, 2]) == int(CellState.BURNED)
    assert int(st.cell_state[2, 3]) == int(CellState.BURNED)

    # Per-cell conservation check across EVERY cell
    init_rem = res.initial_state.fuel_remaining.astype(np.float64)
    per_cell_err = np.abs(
        init_rem - (st.fuel_remaining.astype(np.float64) + st.fuel_consumed.astype(np.float64))
    )
    assert float(per_cell_err.max()) <= 1e-6


# 9. Domain fuel balance across cell sizes & event-sum consistency
@pytest.mark.parametrize("cell_size_m", [50.0, 100.0, 200.0])
def test_domain_fuel_balance_scales_with_cell_area_and_event_totals(cell_size_m: float) -> None:
    ds = _chain_ds(fuel_a=2.0, fuel_b=1.0, fuel_c=1.0, cell_size_m=cell_size_m)
    area = cell_size_m * cell_size_m
    res = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1),
        spread_model=_ros_model(40.0),
    )
    # Total consumed over 20 min: A=2.0, B=1.0, C=1.0 => 4.0 * area kg
    assert res.metrics.initial_fuel_mass_kg == pytest.approx(4.0 * area, rel=1e-7)
    assert res.metrics.fuel_consumed_mass_kg == pytest.approx(4.0 * area, rel=1e-7)
    assert res.metrics.fuel_consumed_mass_tonnes == pytest.approx(
        compute_fuel_mass_tonnes(4.0 * area), rel=1e-7
    )
    assert res.metrics.fuel_mass_conservation_error_kg == pytest.approx(0.0, abs=1e-3)
    assert res.metrics.fuel_mass_within_tolerance is True

    ev_sum_kg = sum(
        float(ev.metadata["step_fuel_consumed_mass_kg"])
        for ev in res.events
        if ev.event_type == SimulationEventType.FUEL_CONSUMED
    )
    assert ev_sum_kg == pytest.approx(compute_fuel_mass_kg(res.final_state.fuel_consumed, ds.grid), rel=1e-6, abs=1.0)


# 10 & 11. Deterministic replay + discrete fallback when allow_substep_chaining=False or baseline model
def test_determinism_and_discrete_non_chaining_consistency() -> None:
    ds = _chain_ds(fuel_a=2.0, fuel_b=1.0, fuel_c=1.0)
    cfg = SimulationConfig(horizon_steps=2, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1, seed=99)

    r1 = run_simulation(ds, ignitions=[IgnitionEvent("a", 2, 1, 0)], config=cfg, spread_model=_ros_model(40.0))
    r2 = run_simulation(ds, ignitions=[IgnitionEvent("a", 2, 1, 0)], config=cfg, spread_model=_ros_model(40.0))
    assert np.array_equal(r1.final_state.cell_state, r2.final_state.cell_state)
    assert np.array_equal(r1.final_state.fuel_consumed, r2.final_state.fuel_consumed)
    assert np.array_equal(r1.final_state.fuel_remaining, r2.final_state.fuel_remaining)
    assert r1.metrics == r2.metrics
    assert r1.events == r2.events

    # allow_substep_chaining=False -> B does NOT chain to C in step 0 AND consumes 0.0 in step 0
    m_noch = _ros_model(40.0, allow_chaining=False)
    r_noch = run_simulation(ds, ignitions=[IgnitionEvent("a", 2, 1, 0)], config=cfg, spread_model=m_noch)
    assert int(r_noch.snapshots[1].cell_state[2, 2]) == int(CellState.BURNING)
    assert int(r_noch.snapshots[1].cell_state[2, 3]) == int(CellState.UNBURNED)
    assert float(r_noch.snapshots[1].fuel_consumed_mass_kg) == pytest.approx(1.0 * 10_000.0, abs=1e-1)
    assert m_noch._edge_progress is not None

    # Baseline stochastic model remains strictly discrete (0 same-interval burn on newly ignited cells)
    r_base = run_simulation(
        ds,
        ignitions=[IgnitionEvent("a", 2, 1, 0)],
        config=SimulationConfig(horizon_steps=1, step_minutes=10, fuel_consumption_rate_kg_m2_per_min=0.1, seed=1),
        spread_model=StochasticNeighborBaselineSpread(1.0),
    )
    assert float(r_base.final_state.fuel_consumed[2, 1]) == pytest.approx(1.0, abs=1e-6)
    assert float(r_base.final_state.fuel_consumed[2, 2]) == 0.0
    assert int(r_base.final_state.cell_state[2, 2]) == int(CellState.BURNING)


# 12. Direct unit check of integrate_interval_fuel_consumption edge validation
def test_integrator_rejects_out_of_bounds_ignition_and_matches_cell_states() -> None:
    cs = np.array([[CellState.BURNING, CellState.UNBURNED, CellState.NON_BURNABLE]], dtype=np.uint8)
    rem = np.array([[1.0, 0.5, 0.0]], dtype=np.float32)
    cons = np.zeros((1, 3), dtype=np.float32)
    ign = np.array([[False, True, False]])
    t_bad = np.array([[np.inf, 12.0, np.inf]])
    with pytest.raises(ValueError, match="out of interval bounds"):
        integrate_interval_fuel_consumption(
            cs,
            rem,
            cons,
            rate_kg_m2_per_min=0.1,
            t_start_minutes=0.0,
            t_end_minutes=10.0,
            spread_ignited_mask=ign,
            ignition_times_minutes=t_bad,
        )

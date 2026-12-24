"""Phase 10 Workstream D tests: Physical resource productivity, water, fatigue, & coalitions."""
from __future__ import annotations

import pytest

from fireline.agents.contracts import (
    AgentRuntimeState,
    MovementConstraints,
    SuppressionTarget,
)
from fireline.agents.resource_physics import (
    CALIBRATION_STATUS,
    CHAIN_TO_METERS,
    HAND_CREW_MAX_INTENSITY_KW_PER_M,
    MECHANIZED_MAX_INTENSITY_KW_PER_M,
    NWCG_WORK_REST_RATIO,
    STANDARD_BASE_EFFORT_UNITS,
    STANDARD_CELL_AREA_HA,
    STANDARD_CELL_AREA_M2,
    STANDARD_CELL_SIZE_M,
    STANDARD_STEP_MINUTES,
    STANDARD_STEP_SECONDS,
    US_GALLON_TO_LITRES,
    CoalitionContributor,
    aggregate_coalition_suppression_rate,
    chains_per_hour_to_m_per_600s,
    check_intensity_safety_gate,
    compute_effective_fireline_intensity_kw_per_m,
    compute_engine_water_application,
    compute_fatigue_productivity_multiplier,
    compute_ground_crew_productivity,
    compute_refill_duration_minutes,
    compute_slope_productivity_factor,
    compute_tobler_foot_speed_m_s,
    gallons_to_litres,
    gpm_to_litres_per_min,
    handline_m_per_600s_to_effort_rate_units_per_min,
    transfer_water_tender_to_engine,
    update_resource_fatigue_and_recovery,
)
from fireline.agents.suppression import (
    DEFAULT_BASE_EFFORT_THRESHOLD_UNITS,
    SuppressionConfig,
    apply_unit_suppression,
    resolve_cell_suppression_interval,
)
from fireline.contracts.resources import (
    ApparatusSpec,
    CapabilityContract,
    CrewSpec,
    OperationalResourcePackage,
    PersonnelSpec,
    ResourceCapabilityProfile,
    ResourceCategory,
    ResourceLifecycleState,
    ResourceSpec,
    build_default_phase10_capability_profiles,
    instantiate_phase10_resource_package,
)
from fireline.contracts.units import UnitSpec, UnitStatus


def _make_runtime_agent(
    unit_id: str,
    *,
    remaining_cap: float = 50.0,
    total_cap: float = 100.0,
    rate: float = 1.5,
    effectiveness: float = 1.0,
    profile: OperationalResourcePackage | None = None,
    water_cap: float | None = None,
    water_rem: float | None = None,
) -> AgentRuntimeState:
    spec = UnitSpec(
        unit_id=unit_id,
        row=5,
        col=5,
        travel_speed_m_s=1.2,
        suppression_capacity_units=total_cap,
        suppression_rate_units_per_min=rate,
        cooldown_minutes=20.0,
        suppression_effectiveness=effectiveness,
        resource_profile=profile,
    )
    return AgentRuntimeState(
        unit_id=unit_id,
        spec=spec,
        row=5,
        col=5,
        travel_speed_m_s=1.2,
        movement_constraints=MovementConstraints(),
        total_capacity_units=total_cap,
        remaining_capacity_units=remaining_cap,
        suppression_rate_units_per_min=rate,
        suppression_effectiveness=effectiveness,
        cooldown_duration_minutes=20.0,
        remaining_cooldown_minutes=0.0,
        status=UnitStatus.SUPPRESSING,
        assigned_target=SuppressionTarget(
            target_id="T1",
            fire_row=5,
            fire_col=6,
            engagement_row=5,
            engagement_col=5,
            engagement_distance_m=100.0,
            assigned_step=0,
            assigned_at_minutes=0.0,
        ),
        water_tank_capacity_litres=water_cap,
        remaining_water_litres=water_rem,
    )


def test_exact_unit_conversions_locked_to_100m_600s_grid() -> None:
    assert STANDARD_CELL_SIZE_M == 100.0
    assert STANDARD_CELL_AREA_M2 == 10_000.0
    assert STANDARD_CELL_AREA_HA == 1.0
    assert STANDARD_STEP_SECONDS == 600.0
    assert STANDARD_STEP_MINUTES == 10.0
    assert CHAIN_TO_METERS == pytest.approx(20.1168)
    assert US_GALLON_TO_LITRES == pytest.approx(3.785411784)

    # 17 ch/h (T1 IHC grass) -> 56.9976 m / 600 s
    assert chains_per_hour_to_m_per_600s(17.0) == pytest.approx(56.9976, rel=1e-6)
    # 10.5 ch/h (T1 IHC timber) -> 35.2044 m / 600 s
    assert chains_per_hour_to_m_per_600s(10.5) == pytest.approx(35.2044, rel=1e-6)
    # 500 gal Type 3 engine -> 1892.705892 L; 150 GPM -> 567.811768 L/min
    assert gallons_to_litres(500.0) == pytest.approx(1892.705892, rel=1e-6)
    assert gpm_to_litres_per_min(150.0) == pytest.approx(567.811768, rel=1e-6)
    # 100 m / 600 s at 18.0 units/cell = 1.8 units/min; 35.2 m / 600 s = 0.6336 units/min
    assert handline_m_per_600s_to_effort_rate_units_per_min(100.0) == pytest.approx(1.8)
    assert handline_m_per_600s_to_effort_rate_units_per_min(35.2) == pytest.approx(0.6336)


def test_default_phase10_presets_all_uncalibrated_with_citations_and_ranges() -> None:
    assert ResourceCapabilityProfile is CapabilityContract
    assert ResourceSpec is OperationalResourcePackage

    profiles = build_default_phase10_capability_profiles()
    expected_keys = {
        "T1_IHC_CREW_20",
        "T2_HAND_CREW_20",
        "TYPE_3_ENGINE",
        "TYPE_6_BRUSH_ENGINE",
        "SUPPORT_TENDER_S2",
        "TACTICAL_TENDER_T1",
        "WFM_SPECIALIST_8",
        "DOZER_TYPE_2",
    }
    assert set(profiles.keys()) == expected_keys

    for key, cap in profiles.items():
        assert cap.calibration_status == "UNCALIBRATED", f"{key} must be UNCALIBRATED"
        assert len(cap.source_citations) >= 2
        assert len(cap.uncertainty_ranges) >= 3
        assert cap.equipment_class == key
        # Must remain hashable despite mapping attributes
        assert isinstance(hash(cap), int)

    assert profiles["T1_IHC_CREW_20"].max_fireline_intensity_kw_per_m == HAND_CREW_MAX_INTENSITY_KW_PER_M
    assert profiles["TYPE_3_ENGINE"].max_fireline_intensity_kw_per_m == MECHANIZED_MAX_INTENSITY_KW_PER_M
    assert profiles["DOZER_TYPE_2"].max_traversable_slope_deg == 20.0
    assert profiles["SUPPORT_TENDER_S2"].suppression_rate_units_per_min is None

    # Instantiate packages and verify UnitSpec bridge for attack units
    ihc_pkg = instantiate_phase10_resource_package("T1_IHC_CREW_20", resource_id="IHC_1", row=2, col=2)
    eng3_pkg = instantiate_phase10_resource_package("TYPE_3_ENGINE", resource_id="ENG_3", row=2, col=3)
    tender_pkg = instantiate_phase10_resource_package("SUPPORT_TENDER_S2", resource_id="WT_S2", row=2, col=4)

    assert ihc_pkg.calibration_status == "UNCALIBRATED"
    assert ihc_pkg.total_personnel_headcount == 20
    assert eng3_pkg.water_tank_capacity_litres == pytest.approx(1892.7)
    assert eng3_pkg.to_unit_spec().unit_id == "ENG_3"
    assert tender_pkg.apparatus is not None and tender_pkg.apparatus.road_only is True
    with pytest.raises(ValueError, match="cannot run in simulation"):
        tender_pkg.to_unit_spec()


def test_ground_crew_vs_dozer_fuel_slope_derating_and_tobler_speed() -> None:
    profiles = build_default_phase10_capability_profiles()
    t1 = profiles["T1_IHC_CREW_20"]
    dozer = profiles["DOZER_TYPE_2"]

    # Fuel scaling: grass > brush > timber > chaparral for T1 IHC
    p_grass = compute_ground_crew_productivity(t1, landcover_code=30, slope_deg=0.0, head_ros_m_per_min=2.0)
    p_brush = compute_ground_crew_productivity(t1, landcover_code=20, slope_deg=0.0, head_ros_m_per_min=2.0)
    p_timber = compute_ground_crew_productivity(t1, landcover_code=10, slope_deg=0.0, head_ros_m_per_min=2.0)
    p_chap = compute_ground_crew_productivity(t1, fuel_class="chaparral", slope_deg=0.0, head_ros_m_per_min=2.0)
    assert p_grass.effective_m_per_600s > p_brush.effective_m_per_600s > p_timber.effective_m_per_600s > p_chap.effective_m_per_600s
    assert p_grass.calibration_status == CALIBRATION_STATUS

    # Slope degradation & strict steep-slope block
    p_steep_ok = compute_ground_crew_productivity(t1, landcover_code=30, slope_deg=25.0, head_ros_m_per_min=2.0)
    p_cliff = compute_ground_crew_productivity(t1, landcover_code=30, slope_deg=45.0, head_ros_m_per_min=2.0)
    assert 0.0 < p_steep_ok.effective_m_per_600s < p_grass.effective_m_per_600s
    assert p_cliff.effective_m_per_600s == 0.0
    assert p_cliff.effective_rate_units_per_min == 0.0

    # Dozer beats crew in grass on gentle slope, but stops above 20 deg
    d_grass = compute_ground_crew_productivity(
        dozer, category=ResourceCategory.SPECIALIST_SUPPRESSION_TEAM, landcover_code=30, slope_deg=5.0, head_ros_m_per_min=3.0
    )
    d_steep = compute_ground_crew_productivity(
        dozer, category=ResourceCategory.SPECIALIST_SUPPRESSION_TEAM, landcover_code=30, slope_deg=22.0, head_ros_m_per_min=3.0
    )
    assert d_grass.effective_m_per_600s > p_grass.effective_m_per_600s
    assert d_steep.effective_m_per_600s == 0.0
    assert compute_slope_productivity_factor(21.0, 20.0) == 0.0

    # Tobler off-path speed slows monotonically uphill
    v0 = compute_tobler_foot_speed_m_s(0.0)
    v20 = compute_tobler_foot_speed_m_s(20.0)
    assert 0.7 < v0 < 1.0
    assert v20 < v0


def test_water_hydraulics_conservation_hose_reach_refill_and_tender_transfer() -> None:
    # Type 3 engine: 1892.7 L tank, 114 L/min sustainable, 50 L/unit -> 1140 L in 600 s
    out1 = compute_engine_water_application(
        tank_capacity_litres=1892.7,
        remaining_water_litres=1892.7,
        sustainable_application_lpm=114.0,
        pump_flow_lpm=567.8,
        litres_per_suppression_unit=50.0,
        elapsed_seconds=600.0,
        target_distance_cells=2,
        effective_range_cells=2,
    )
    assert out1.water_consumed_litres == pytest.approx(1140.0)
    assert out1.remaining_water_litres == pytest.approx(752.7)
    assert out1.effort_units_applied == pytest.approx(22.8)
    assert not out1.water_exhausted

    # Second 600 s exhausts remaining 752.7 L cleanly without going negative or inventing water
    out2 = compute_engine_water_application(
        tank_capacity_litres=1892.7,
        remaining_water_litres=out1.remaining_water_litres,
        sustainable_application_lpm=114.0,
        pump_flow_lpm=567.8,
        litres_per_suppression_unit=50.0,
        elapsed_seconds=600.0,
        target_distance_cells=2,
        effective_range_cells=2,
    )
    assert out2.water_consumed_litres == pytest.approx(752.7)
    assert out2.remaining_water_litres == 0.0
    assert out2.water_exhausted is True
    assert out2.requires_refill is True
    assert out2.active_suppression_seconds == pytest.approx(600.0 * (752.7 / 1140.0))

    # Zero remaining water -> zero effort (no free water!)
    out_empty = compute_engine_water_application(
        tank_capacity_litres=1892.7,
        remaining_water_litres=0.0,
        sustainable_application_lpm=114.0,
        litres_per_suppression_unit=50.0,
        elapsed_seconds=600.0,
    )
    assert out_empty.water_consumed_litres == 0.0
    assert out_empty.effort_units_applied == 0.0
    assert out_empty.requires_refill is True

    # Beyond hose lay effective_range_cells -> blocked
    out_range = compute_engine_water_application(
        tank_capacity_litres=1892.7,
        remaining_water_litres=1892.7,
        sustainable_application_lpm=114.0,
        litres_per_suppression_unit=50.0,
        elapsed_seconds=600.0,
        target_distance_cells=3,
        effective_range_cells=2,
    )
    assert out_range.water_consumed_litres == 0.0
    assert out_range.reason == "OUT_OF_HOSE_LAY_EFFECTIVE_RANGE"

    # Refill is non-instant (hookup + pumping)
    fill_min = compute_refill_duration_minutes(1892.7, 1135.6, refill_hookup_min=3.0)
    assert fill_min == pytest.approx(3.0 + 1892.7 / 1135.6)
    assert compute_refill_duration_minutes(0.0, 1135.6, refill_hookup_min=3.0) == 0.0

    # Tender-to-engine transfer strictly conserves total water mass
    t_before = 9463.5
    e_before = 0.0
    xfer = transfer_water_tender_to_engine(
        tender_remaining_litres=t_before,
        engine_tank_capacity_litres=1892.7,
        engine_remaining_litres=e_before,
        transfer_rate_lpm=946.4,
        hookup_min=2.0,
    )
    assert xfer.transferred_litres == pytest.approx(1892.7)
    assert xfer.engine_remaining_litres == pytest.approx(1892.7)
    assert xfer.tender_remaining_litres + xfer.engine_remaining_litres == pytest.approx(t_before + e_before)
    assert xfer.transfer_duration_minutes == pytest.approx(2.0 + 1892.7 / 946.4)


def test_fatigue_accumulation_degradation_and_nwcg_2_to_1_recovery() -> None:
    # Continuous work degrades productivity monotonically until 0.85 threshold
    m0 = compute_fatigue_productivity_multiplier(0.0)
    m40 = compute_fatigue_productivity_multiplier(0.40)
    m85 = compute_fatigue_productivity_multiplier(0.85)
    assert m0 == 1.0
    assert 0.35 < m40 < 1.0
    assert m85 == 0.0

    # Simulate 2 hours (12 steps * 600s) of active work, then 1 hour (6 steps * 600s) of rest
    f = 0.0
    w_min = 0.0
    r_min = 0.0
    for _ in range(12):
        step_out = update_resource_fatigue_and_recovery(
            activity_kind="SUPPRESSING",
            elapsed_seconds=600.0,
            current_fatigue_fraction=f,
            cumulative_work_minutes=w_min,
            cumulative_rest_minutes=r_min,
            work_rest_ratio=NWCG_WORK_REST_RATIO,
        )
        f = step_out.new_fatigue_fraction
        w_min = step_out.cumulative_work_minutes
        r_min = step_out.cumulative_rest_minutes

    assert w_min == pytest.approx(120.0)
    assert f == pytest.approx(0.24)

    # Under NWCG 2:1 recovery rate (0.04/step), 1 hour (6 steps) rest completely resets 2 hours work!
    for _ in range(6):
        rest_out = update_resource_fatigue_and_recovery(
            activity_kind="RESTING",
            elapsed_seconds=600.0,
            current_fatigue_fraction=f,
            cumulative_work_minutes=w_min,
            cumulative_rest_minutes=r_min,
            work_rest_ratio=NWCG_WORK_REST_RATIO,
        )
        f = rest_out.new_fatigue_fraction
        w_min = rest_out.cumulative_work_minutes
        r_min = rest_out.cumulative_rest_minutes

    assert r_min == pytest.approx(60.0)
    assert f == pytest.approx(0.0)
    assert rest_out.recommended_lifecycle_state == ResourceLifecycleState.AVAILABLE

    # Pushing past 0.85 forces RECOVERING and zero working productivity until cleared <= 0.25
    over = update_resource_fatigue_and_recovery(
        activity_kind="SUPPRESSING",
        elapsed_seconds=600.0,
        current_fatigue_fraction=0.84,
        cumulative_work_minutes=420.0,
        cumulative_rest_minutes=0.0,
    )
    assert over.requires_recovery is True
    assert over.recommended_lifecycle_state == ResourceLifecycleState.RECOVERING
    assert over.productivity_multiplier == 0.0
    assert over.recommended_rest_minutes > 0.0


def test_intensity_safety_gates_distinguish_head_vs_flank_and_crew_vs_engine() -> None:
    # 1.0 kg/m2, 4.0 m/min, 0.30 surface fraction -> head = 18000 * 0.30 * (4/60) = 360 kW/m
    head_i = compute_effective_fireline_intensity_kw_per_m(
        1.0, 4.0, flaming_front_surface_fraction=0.30, attack_mode="HEAD"
    )
    flank_i = compute_effective_fireline_intensity_kw_per_m(
        1.0, 4.0, flaming_front_surface_fraction=0.30, attack_mode="DIRECT_FLANK"
    )
    assert head_i == pytest.approx(360.0)
    assert flank_i == pytest.approx(162.0)

    # Hand crew (346 kW/m) blocked on HEAD but permitted on DIRECT_FLANK
    crew_head = check_intensity_safety_gate(
        max_fireline_intensity_kw_per_m=HAND_CREW_MAX_INTENSITY_KW_PER_M,
        fuel_load_kg_m2=1.0,
        head_ros_m_per_min=4.0,
        attack_mode="HEAD",
    )
    assert crew_head.permitted is False
    assert crew_head.recommended_fallback_mode == "DIRECT_FLANK"

    crew_flank = check_intensity_safety_gate(
        max_fireline_intensity_kw_per_m=HAND_CREW_MAX_INTENSITY_KW_PER_M,
        fuel_load_kg_m2=1.0,
        head_ros_m_per_min=4.0,
        attack_mode="DIRECT_FLANK",
    )
    assert crew_flank.permitted is True

    # Engine (1730 kW/m) permitted on HEAD at 360 kW/m, blocked above 1730 kW/m
    eng_head = check_intensity_safety_gate(
        max_fireline_intensity_kw_per_m=MECHANIZED_MAX_INTENSITY_KW_PER_M,
        fuel_load_kg_m2=1.0,
        head_ros_m_per_min=4.0,
        attack_mode="HEAD",
    )
    assert eng_head.permitted is True

    extreme = check_intensity_safety_gate(
        max_fireline_intensity_kw_per_m=MECHANIZED_MAX_INTENSITY_KW_PER_M,
        fuel_load_kg_m2=3.0,
        head_ros_m_per_min=15.0,
        attack_mode="HEAD",
    )
    assert extreme.permitted is False


def test_cooperative_coalition_allows_sub18_collaboration_and_rejects_double_counting() -> None:
    # Two sub-18 stranded units (13.0 + 5.0 = 18.0) collaborate legally to finish 18.0-unit cell
    u_a = CoalitionContributor(
        unit_id="U02",
        rate_units_per_min=2.0,
        remaining_capacity_units=13.0,
        crew_id="C_A",
        personnel_ids=("P_A1", "P_A2"),
    )
    u_b = CoalitionContributor(
        unit_id="U04",
        rate_units_per_min=1.8,
        remaining_capacity_units=5.0,
        crew_id="C_B",
        personnel_ids=("P_B1",),
    )
    agg = aggregate_coalition_suppression_rate(
        [u_a, u_b],
        required_effort_units=STANDARD_BASE_EFFORT_UNITS,
        time_window_minutes=10.0,
    )
    assert agg.coalition_can_complete_cell is True
    assert agg.completes_within_window is True
    assert agg.total_achievable_effort_units == pytest.approx(18.0)
    assert agg.remaining_deficit_units == pytest.approx(0.0)
    # u_b exhausts 5.0 units at t = 5.0/1.8 = 2.7778 min (u_a applied 5.5556 -> 10.5556 total),
    # then u_a finishes remaining 7.4444 units at 2.0/min -> +3.7222 min = 6.50 min total!
    assert agg.estimated_completion_minutes == pytest.approx(6.5, rel=1e-4)

    # Insufficient coalition (13.0 + 3.0 = 16.0 < 18.0) reports honest 2.0 deficit
    u_short = CoalitionContributor(unit_id="U_SHORT", rate_units_per_min=1.8, remaining_capacity_units=3.0)
    agg_short = aggregate_coalition_suppression_rate([u_a, u_short], required_effort_units=18.0)
    assert agg_short.coalition_can_complete_cell is False
    assert agg_short.remaining_deficit_units == pytest.approx(2.0)

    # Zero double-counting: duplicate crew_id, apparatus_id, or personnel_id rejected
    dup_crew = CoalitionContributor(unit_id="U_DUP", rate_units_per_min=1.0, remaining_capacity_units=10.0, crew_id="C_A")
    with pytest.raises(ValueError, match="Duplicate crew_id"):
        aggregate_coalition_suppression_rate([u_a, dup_crew])

    dup_pers = CoalitionContributor(unit_id="U_DUPP", rate_units_per_min=1.0, remaining_capacity_units=10.0, personnel_ids=("P_A1",))
    with pytest.raises(ValueError, match="Duplicate personnel_id"):
        aggregate_coalition_suppression_rate([u_a, dup_pers])

    eng_1 = CoalitionContributor(unit_id="E1", rate_units_per_min=2.0, remaining_capacity_units=20.0, apparatus_id="APP1")
    eng_2 = CoalitionContributor(unit_id="E2", rate_units_per_min=2.0, remaining_capacity_units=20.0, apparatus_id="APP1")
    with pytest.raises(ValueError, match="Duplicate apparatus_id"):
        aggregate_coalition_suppression_rate([eng_1, eng_2])


def test_suppression_config_backward_compatibility_and_phase10_mode() -> None:
    # Default backward-compatible behavior (Phases 1-9)
    assert DEFAULT_BASE_EFFORT_THRESHOLD_UNITS == 18.0
    default_cfg = SuppressionConfig()
    assert default_cfg.fuel_effort_scale_units_per_kg_m2 == 0.0
    assert default_cfg.phase10_physics_enabled is False
    assert default_cfg.required_effort_units(2.5) == pytest.approx(18.0)

    # Phase 10 fuel + slope + landcover scaling
    p10_cfg = SuppressionConfig(
        fuel_effort_scale_units_per_kg_m2=6.0,
        slope_effort_scale_per_deg=0.02,
        phase10_physics_enabled=True,
        landcover_effort_multipliers={10: 1.25},
    )
    assert p10_cfg.required_effort_units(2.0, slope_deg=10.0, landcover_code=10) == pytest.approx(
        (18.0 + 12.0) * 1.2 * 1.25
    )

    # Intensity safety gate inside resolve_cell_suppression_interval
    ihc_pkg = instantiate_phase10_resource_package("T1_IHC_CREW_20", resource_id="IHC_1", row=5, col=5)
    agent = _make_runtime_agent(
        "IHC_1",
        remaining_cap=50.0,
        total_cap=180.0,
        rate=0.65,
        profile=ihc_pkg,
    )
    # Head fire 360 kW/m > 346 kW/m -> crew blocked under Phase 10 config
    blocked = apply_unit_suppression(
        agent,
        current_cell_effort_units=0.0,
        required_effort_units=18.0,
        step=0,
        active_start_minutes=0.0,
        interval_end_minutes=10.0,
        config=p10_cfg,
        cell_fuel_kg_m2=1.0,
        cell_head_ros_m_per_min=4.0,
        attack_mode="HEAD",
    )
    assert blocked.capacity_consumed_units == 0.0
    assert blocked.effective_effort_units == 0.0

    # Same fire on DIRECT_FLANK -> crew works, and fatigue scales output
    flank_fresh = apply_unit_suppression(
        agent,
        current_cell_effort_units=0.0,
        required_effort_units=18.0,
        step=0,
        active_start_minutes=0.0,
        interval_end_minutes=10.0,
        config=p10_cfg,
        cell_fuel_kg_m2=1.0,
        cell_head_ros_m_per_min=4.0,
        attack_mode="DIRECT_FLANK",
        fatigue_fraction=0.0,
    )
    flank_tired = apply_unit_suppression(
        agent,
        current_cell_effort_units=0.0,
        required_effort_units=18.0,
        step=0,
        active_start_minutes=0.0,
        interval_end_minutes=10.0,
        config=p10_cfg,
        cell_fuel_kg_m2=1.0,
        cell_head_ros_m_per_min=4.0,
        attack_mode="DIRECT_FLANK",
        fatigue_fraction=0.50,
    )
    assert flank_fresh.effective_effort_units == pytest.approx(6.5)
    assert 0.0 < flank_tired.effective_effort_units < flank_fresh.effective_effort_units

    # Water-capped engine inside resolve_cell_suppression_interval
    eng_pkg = instantiate_phase10_resource_package("TYPE_6_BRUSH_ENGINE", resource_id="E6", row=5, col=5)
    eng_agent = _make_runtime_agent(
        "E6",
        remaining_cap=30.0,  # nominal capacity higher than remaining water
        total_cap=30.0,
        rate=2.0,
        profile=eng_pkg,
        water_cap=567.8,
        water_rem=250.0,  # 250 / 50 = 5.0 units max water!
    )
    outcomes, final_e, suppressed, _ = resolve_cell_suppression_interval(
        [(eng_agent, 0.0)],
        current_cell_effort_units=0.0,
        required_effort_units=18.0,
        step=0,
        interval_end_minutes=10.0,
        config=p10_cfg,
    )
    assert outcomes["E6"].capacity_consumed_units == pytest.approx(5.0)
    assert final_e == pytest.approx(5.0)
    assert suppressed is False

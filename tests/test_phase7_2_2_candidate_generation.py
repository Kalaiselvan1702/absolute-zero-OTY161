"""Focused tests for FIRELINE Phase 7.2.2 deterministic candidate generation."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CellState,
    CheckpointBoundary,
    DatasetValidationError,
    DispatchConfig,
    DispatchPlan,
    FirelineDataset,
    GridSpec,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationConfig,
    SuppressionConfig,
    UnitSpec,
    UnitStatus,
    WeatherSeries,
    capture_simulation_checkpoint,
)
from fireline.optimization import (
    ASSET_THREATENED_TARGET_PRUNED_WARNING,
    GENERATION_STATUS_BOUNDED,
    GENERATION_STATUS_EXACT_ON_SELECTED,
    GENERATION_STATUS_TRIVIAL,
    CandidateCategory,
    CandidateGenConfig,
    CandidateGenerationResult,
    CandidateSearchMode,
    generate_candidate_plans,
)


def _prov(name: str, kind: ProvenanceKind = ProvenanceKind.SYNTHETIC) -> LayerProvenance:
    return LayerProvenance(
        kind=kind,
        source_name=name,
        source_identifier=f"test:{name}",
        units="unit",
    )


def _make_dataset(
    rows: int = 10,
    cols: int = 10,
    *,
    cell_size_m: float = 100.0,
    fuel_val: float = 2.0,
    wind_speed: float = 1.0,
    wind_from_deg: float = 270.0,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
    water_cells: set[tuple[int, int]] | None = None,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        crs="EPSG:32643",
        transform=(cell_size_m, 0.0, 0.0, 0.0, -cell_size_m, float(rows * cell_size_m)),
        step_minutes=10,
        horizon_steps=horizon_steps,
    )
    burn = np.ones((rows, cols), dtype=np.uint8)
    lc = np.full((rows, cols), 30, dtype=np.uint8)
    fuel = np.full((rows, cols), fuel_val, dtype=np.float32)
    moist = np.full((rows, cols), 10.0, dtype=np.float32)
    elev = np.full((rows, cols), 1000.0, dtype=np.float32)
    if water_cells:
        for r, c in water_cells:
            burn[r, c] = 0
            lc[r, c] = 80
            fuel[r, c] = 0.0

    wdf = pd.DataFrame(
        {
            "step": list(range(horizon_steps)),
            "elapsed_minutes": [s * 10 for s in range(horizon_steps)],
            "wind_speed_m_s": [wind_speed] * horizon_steps,
            "wind_direction_from_deg": [wind_from_deg] * horizon_steps,
            "temperature_c": [28.0] * horizon_steps,
            "relative_humidity_pct": [35.0] * horizon_steps,
            "precipitation_mm_per_10min": [0.0] * horizon_steps,
            "provenance": ["SYNTHETIC_TEST"] * horizon_steps,
        }
    )
    weather = WeatherSeries(records=wdf, step_minutes=10, provenance=_prov("weather"))
    return FirelineDataset(
        dataset_name="test_phase7_2_2",
        dataset_status="SYNTHETIC_TEST_ONLY",
        grid=grid,
        layers={
            "elevation_m": Layer2D("elevation_m", elev, "m", _prov("elev")),
            "landcover_code": Layer2D("landcover_code", lc, "code", _prov("lc")),
            "burnable_mask": Layer2D("burnable_mask", burn, "bool", _prov("burn")),
            "fuel_load_kg_m2": Layer2D("fuel_load_kg_m2", fuel, "kg/m^2", _prov("fuel")),
            "fuel_moisture_pct": Layer2D("fuel_moisture_pct", moist, "%", _prov("moist")),
        },
        weather=weather,
        units=units,
    )


def _capture_stage1(
    ds: FirelineDataset,
    ignitions: tuple[IgnitionEvent, ...],
    *,
    at_step: int = 0,
    agent_config: AgentSystemConfig | None = None,
    fuel_rate: float = 0.05,
    horizon_steps: int = 10,
    early_stop: bool = True,
    dispatch_policy=None,
):
    return capture_simulation_checkpoint(
        ds,
        at_step=at_step,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ignitions,
        config=SimulationConfig(
            horizon_steps=horizon_steps,
            enable_agents=True,
            fuel_consumption_rate_kg_m2_per_min=fuel_rate,
            early_stop=early_stop,
        ),
        spread_model=PhysicsInformedSpreadModel(),
        agent_config=agent_config or AgentSystemConfig(),
        dispatch_policy=dispatch_policy,
    )


def _snapshot_checkpoint_state(ckpt):
    ctrl = ckpt.controller_snapshot
    return {
        "digest": ckpt.checkpoint_digest,
        "cell_state": np.array(ckpt.current_state.cell_state, copy=True),
        "fuel_remaining": np.array(ckpt.current_state.fuel_remaining, copy=True),
        "rng_state": repr(dict(ckpt.rng_state)),
        "agent_states": {
            uid: (
                st.status,
                st.position,
                st.remaining_capacity_units,
                st.remaining_cooldown_minutes,
                st.assigned_target,
                st.accumulated_travel_distance_m,
            )
            for uid, st in sorted(ctrl.states.items())
        },
        "agent_events_len": len(ctrl.events),
        "supp_effort": np.array(ctrl.suppression_effort, copy=True),
        "spread_runtime": repr(
            {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in sorted(ckpt.spread_model_snapshot.__dict__.items())
                if k.startswith("_")
            }
        ),
    }


def _assert_checkpoint_unchanged(before: dict, ckpt) -> None:
    after = _snapshot_checkpoint_state(ckpt)
    assert after["digest"] == before["digest"]
    np.testing.assert_array_equal(after["cell_state"], before["cell_state"])
    np.testing.assert_array_equal(after["fuel_remaining"], before["fuel_remaining"])
    assert after["rng_state"] == before["rng_state"]
    assert after["agent_states"] == before["agent_states"]
    assert after["agent_events_len"] == before["agent_events_len"]
    np.testing.assert_array_equal(after["supp_effort"], before["supp_effort"])
    assert after["spread_runtime"] == before["spread_runtime"]


def _assert_all_candidates_valid(result: CandidateGenerationResult, ckpt) -> None:
    assert len(result.candidates) <= result.effective_max_candidates
    seen_ids: set[str] = set()
    seen_sigs = set()
    ctrl_clone = ckpt.controller_snapshot.clone(retain_history=False, freeze_buffers=False)
    req_effort = ckpt.prepared_pre_dispatch.req_effort_dict()
    for c in result.candidates:
        assert c.candidate_id not in seen_ids
        assert c.canonical_signature not in seen_sigs
        seen_ids.add(c.candidate_id)
        seen_sigs.add(c.canonical_signature)
        assert c.validation_status == "VALIDATED_BY_CONTROLLER"
        # Independent authoritative controller check on isolated clone.
        ctrl_clone._validate_forced_dispatch_plan(
            c.dispatch_plan,
            ckpt.current_state,
            required_effort_fn=req_effort,
        )
        # Validate route endpoints & waypoints inside grid.
        rows, cols = ckpt.current_state.shape
        for d in c.dispatch_plan.decisions:
            assert d.route.waypoints[0] == ctrl_clone.states[d.unit_id].position
            assert d.route.waypoints[-1] == d.target.engagement_cell
            for r, col in d.route.waypoints:
                assert 0 <= r < rows and 0 <= col < cols
    # Mandatory anchor IDs must always exist in emitted candidates.
    for role, aid in result.mandatory_anchor_ids.items():
        assert aid in seen_ids, f"Missing mandatory anchor {role}={aid}"


# ---------------------------------------------------------------------------
# 1. Config, boundary & immutability validation
# ---------------------------------------------------------------------------


def test_config_rejects_invalid_numeric_and_bool_values() -> None:
    for bad_int in (0, -1, True, False, 2.5, "4"):
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(max_targets=bad_int)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(max_candidates=bad_int)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(beam_width=bad_int)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(exact_enum_cap=bad_int)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(max_coalitions_per_target=bad_int)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(max_variants_per_tactical_assignment=bad_int)  # type: ignore[arg-type]

    for bad_float in (-0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(heuristic_travel_eta_penalty=bad_float)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            CandidateGenConfig(heuristic_asset_threat_bonus=bad_float)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        CandidateGenConfig(enable_cooperative_assignments=1)  # type: ignore[arg-type]


def test_rejects_non_stage1_completed_and_mismatched_inputs() -> None:
    u = UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(units=(u,))
    post_ckpt = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        ignitions=(IgnitionEvent("F1", 5, 5, 0),),
        config=SimulationConfig(horizon_steps=6, enable_agents=True),
        spread_model=PhysicsInformedSpreadModel(),
    )
    with pytest.raises(ValueError, match="STAGE1_PRE_DISPATCH"):
        generate_candidate_plans(post_ckpt, ds)

    import copy

    stage1_ckpt = _capture_stage1(ds, (IgnitionEvent("F1", 5, 5, 0),))
    # SimulationCheckpoint itself rejects completed=True for STAGE1_PRE_DISPATCH,
    # and generate_candidate_plans also guards defensively against bypassed instances.
    with pytest.raises(ValueError, match="cannot represent a completed"):
        replace(stage1_ckpt, completed=True)
    forced_done = copy.copy(stage1_ckpt)
    object.__setattr__(forced_done, "completed", True)
    with pytest.raises(ValueError, match="completed"):
        generate_candidate_plans(forced_done, ds)

    small_ds = _make_dataset(rows=6, cols=6, units=(u,))
    with pytest.raises(ValueError, match="grid shape"):
        generate_candidate_plans(stage1_ckpt, small_ds)

    with pytest.raises(TypeError):
        generate_candidate_plans("not_a_checkpoint", ds)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate_candidate_plans(stage1_ckpt, ds, config="bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Basic generation & trivial/disconnected cases
# ---------------------------------------------------------------------------


def test_empty_targets_no_eligible_units_and_all_disconnected() -> None:
    u1 = UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(units=(u1,))

    # (a) Zero burning targets
    ckpt_empty = _capture_stage1(ds, ignitions=(), early_stop=False)
    res_empty = generate_candidate_plans(ckpt_empty, ds)
    assert res_empty.search_mode == CandidateSearchMode.TRIVIAL_EMPTY_ONLY
    assert res_empty.search_result_label == GENERATION_STATUS_TRIVIAL
    assert res_empty.total_burning_targets == 0
    assert len(res_empty.candidates) == 1
    assert (
        res_empty.mandatory_anchor_ids["no_new_dispatch"]
        == res_empty.mandatory_anchor_ids["nearest_feasible"]
    )
    _assert_all_candidates_valid(res_empty, ckpt_empty)

    # (b) No eligible units (initial UNAVAILABLE)
    u_unavail = UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0, initial_status=UnitStatus.UNAVAILABLE)
    ds_u = _make_dataset(units=(u_unavail,))
    ckpt_u = _capture_stage1(ds_u, (IgnitionEvent("F1", 5, 5, 0),))
    res_u = generate_candidate_plans(ckpt_u, ds_u)
    assert res_u.search_mode == CandidateSearchMode.TRIVIAL_EMPTY_ONLY
    assert res_u.eligible_unit_ids == ()
    assert res_u.ineligible_unit_reasons["U1"] == "STATUS_UNAVAILABLE"
    assert len(res_u.candidates) == 1
    _assert_all_candidates_valid(res_u, ckpt_u)

    # (c) All units disconnected by a full water wall
    wall = {(5, c) for c in range(10)}
    ds_w = _make_dataset(units=(u1,), water_cells=wall)
    ckpt_w = _capture_stage1(ds_w, (IgnitionEvent("F1", 8, 5, 0),))
    res_w = generate_candidate_plans(ckpt_w, ds_w)
    assert res_w.search_mode == CandidateSearchMode.TRIVIAL_EMPTY_ONLY
    assert res_w.reachable_unit_target_pairs == 0
    assert len(res_w.candidates) == 1
    assert (
        res_w.mandatory_anchor_ids["no_new_dispatch"]
        == res_w.mandatory_anchor_ids["nearest_feasible"]
    )
    _assert_all_candidates_valid(res_w, ckpt_w)


def test_single_unit_single_target_exact_and_immutable() -> None:
    u1 = UnitSpec("U1", 2, 2, 5.0, 100.0, 3.0, 10.0)
    ds = _make_dataset(units=(u1,))
    ckpt = _capture_stage1(ds, (IgnitionEvent("F1", 2, 5, 0),))
    before = _snapshot_checkpoint_state(ckpt)

    res = generate_candidate_plans(ckpt, ds)
    _assert_checkpoint_unchanged(before, ckpt)
    _assert_all_candidates_valid(res, ckpt)

    assert res.search_mode == CandidateSearchMode.EXACT_ENUMERATION
    assert res.search_result_label == GENERATION_STATUS_EXACT_ON_SELECTED
    assert res.truncated is False
    assert res.full_checkpoint_state_digest.startswith("ckptfull_")
    assert res.diagnostics["full_checkpoint_state_digest"] == res.full_checkpoint_state_digest
    assert (
        res.mandatory_anchor_ids["no_new_dispatch"]
        != res.mandatory_anchor_ids["nearest_feasible"]
    )
    # 1 unit, 1 target, up to 2 engagement cells -> cartesian = 1 + 2 = 3
    assert res.cartesian_action_space_size == 3
    assert len(res.candidates) == 3

    # Immutability checks across nested mappings and frozen dataclasses.
    assert isinstance(res.mandatory_anchor_ids, MappingProxyType)
    assert isinstance(res.ineligible_unit_reasons, MappingProxyType)
    assert isinstance(res.diagnostics, MappingProxyType)
    assert isinstance(res.candidates[1].route_summaries, MappingProxyType)
    with pytest.raises(FrozenInstanceError):
        res.truncated = True  # type: ignore[misc]
    with pytest.raises(TypeError):
        res.diagnostics["x"] = 1  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        res.candidates[0].validation_status = "BAD"  # type: ignore[misc]
    with pytest.raises(TypeError):
        res.candidates[1].route_summaries["U1"]["waypoint_count"] = 999  # type: ignore[index]


# ---------------------------------------------------------------------------
# 3. Operational constraints (capacity, cooldown, claims, occupancy, assets)
# ---------------------------------------------------------------------------


def test_capacity_and_full_suppression_capacity_constraints() -> None:
    u_low = UnitSpec("U_LOW", 1, 1, 5.0, 5.0, 2.0, 10.0)
    u_mid = UnitSpec("U_MID", 1, 2, 5.0, 15.0, 2.0, 10.0)
    u_big = UnitSpec("U_BIG", 1, 3, 5.0, 40.0, 2.0, 10.0)
    ds = _make_dataset(units=(u_low, u_mid, u_big))
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(
            min_dispatch_capacity_units=10.0,
            require_full_suppression_capacity=True,
        ),
        suppression=SuppressionConfig(base_effort_threshold_units=20.0),
    )
    ckpt = _capture_stage1(ds, (IgnitionEvent("F1", 4, 2, 0),), agent_config=agent_cfg)
    res = generate_candidate_plans(ckpt, ds)
    _assert_all_candidates_valid(res, ckpt)

    assert res.ineligible_unit_reasons["U_LOW"] == "INSUFFICIENT_REMAINING_CAPACITY"
    assert res.eligible_unit_ids == ("U_BIG", "U_MID")
    # U_MID has capacity 15 < required 20, so only U_BIG may be assigned.
    for c in res.candidates:
        for uid, _, _ in c.assignments:
            assert uid == "U_BIG"


def test_cooldown_and_existing_target_claims_respected() -> None:
    # Step 1: U1 already moved onto and suppressed F0 or is still suppressing/cooling down.
    u1 = UnitSpec("U1", 2, 1, 10.0, 50.0, 2.0, 10.0)
    u2 = UnitSpec("U2", 2, 4, 10.0, 50.0, 2.0, 10.0)
    ds = _make_dataset(units=(u1, u2), fuel_val=5.0, wind_speed=0.0)

    # Case A: U1 actively SUPPRESSING F1 at step 1 (rate 1.0, need 25.0 -> still active at t=10).
    u1_slow = UnitSpec("U1", 2, 1, 10.0, 50.0, 1.0, 10.0)
    u2_slow = UnitSpec("U2", 2, 5, 10.0, 50.0, 1.0, 10.0)
    ds_claim = _make_dataset(units=(u1_slow, u2_slow), fuel_val=5.0, wind_speed=0.0)
    cfg_no_multi = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1),
        suppression=SuppressionConfig(base_effort_threshold_units=25.0),
    )
    ckpt_no_multi = _capture_stage1(
        ds_claim, (IgnitionEvent("F1", 2, 2, 0),), at_step=1, agent_config=cfg_no_multi
    )
    assert ckpt_no_multi.controller_snapshot.states["U1"].status == UnitStatus.SUPPRESSING
    res_no_multi = generate_candidate_plans(ckpt_no_multi, ds_claim)
    _assert_all_candidates_valid(res_no_multi, ckpt_no_multi)
    assert res_no_multi.ineligible_unit_reasons["U1"] == "STATUS_SUPPRESSING"
    assert res_no_multi.eligible_unit_ids == ("U2",)
    # F1 already has 1 active claim and max_units_per_target=1 -> no U2 assignment to (2, 2).
    for c in res_no_multi.candidates:
        for uid, fc, _ in c.assignments:
            assert not (uid == "U2" and fc == (2, 2))

    # Case B: Same situation with allow_multi_unit_same_target=True, max_units_per_target=2 -> U2 MAY join U1!
    # Use a step-0 dispatch policy assigning only U1 so U2 remains AVAILABLE at step 1.
    from fireline.agents.dispatch import NearestFeasibleDispatchPolicy

    class _OnlyU1Policy:
        policy_name = "only_u1"

        def plan_dispatch(
            self,
            agents,
            sim_state,
            dataset,
            *,
            step,
            elapsed_minutes,
            traversability_policy,
            required_effort_fn=None,
        ):
            full = NearestFeasibleDispatchPolicy(
                DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1)
            ).plan_dispatch(
                {"U1": agents["U1"]},
                sim_state,
                dataset,
                step=step,
                elapsed_minutes=elapsed_minutes,
                traversability_policy=traversability_policy,
                required_effort_fn=required_effort_fn,
            )
            return full

    cfg_multi = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=25.0),
    )
    ckpt_multi = _capture_stage1(
        ds_claim,
        (IgnitionEvent("F1", 2, 2, 0),),
        at_step=1,
        agent_config=cfg_multi,
        dispatch_policy=_OnlyU1Policy(),
    )
    assert ckpt_multi.controller_snapshot.states["U1"].status == UnitStatus.SUPPRESSING
    assert ckpt_multi.controller_snapshot.states["U2"].status == UnitStatus.AVAILABLE
    res_multi = generate_candidate_plans(ckpt_multi, ds_claim)
    _assert_all_candidates_valid(res_multi, ckpt_multi)
    assert any(
        any(uid == "U2" and fc == (2, 2) for uid, fc, _ in c.assignments)
        for c in res_multi.candidates
    )

    # Case C: U1 finishes fast at step 0 and enters COOLDOWN at step 1 while F2 remains active.
    u1_fast = UnitSpec("U1", 2, 1, 10.0, 50.0, 5.0, 15.0)
    u2_far = UnitSpec("U2", 8, 0, 1.0, 50.0, 2.0, 10.0)
    ds_cd = _make_dataset(units=(u1_fast, u2_far), fuel_val=5.0, wind_speed=0.0)
    cfg_cd = AgentSystemConfig(
        suppression=SuppressionConfig(base_effort_threshold_units=5.0),
    )
    ckpt_cd = _capture_stage1(
        ds_cd, (IgnitionEvent("F1", 2, 2, 0), IgnitionEvent("F2", 8, 8, 0)), at_step=1, agent_config=cfg_cd
    )
    assert ckpt_cd.controller_snapshot.states["U1"].status == UnitStatus.COOLDOWN
    res_cd = generate_candidate_plans(ckpt_cd, ds_cd)
    _assert_all_candidates_valid(res_cd, ckpt_cd)
    assert res_cd.ineligible_unit_reasons["U1"] == "STATUS_COOLDOWN"


def test_occupancy_collision_respects_allow_same_cell_occupancy() -> None:
    # Corridor of width 1 with water walls forces engagement onto a single cell (2, 1).
    water = {(r, c) for r in range(1, 5) for c in range(1, 5)} - {(2, 0), (2, 1), (2, 2), (1, 0), (3, 0)}
    u1 = UnitSpec("U1", 1, 0, 5.0, 100.0, 2.0, 10.0)
    u2 = UnitSpec("U2", 3, 0, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(rows=6, cols=6, units=(u1, u2), water_cells=water, wind_speed=0.0)

    cfg_block = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        allow_same_cell_occupancy=False,
    )
    ckpt_block = _capture_stage1(ds, (IgnitionEvent("F1", 2, 2, 0),), agent_config=cfg_block)
    res_block = generate_candidate_plans(ckpt_block, ds)
    _assert_all_candidates_valid(res_block, ckpt_block)
    # No candidate may place both U1 and U2 on identical engagement cell (2, 1).
    for c in res_block.candidates:
        eng_cells = [ec for _, _, ec in c.assignments]
        assert len(eng_cells) == len(set(eng_cells))

    cfg_share = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        allow_same_cell_occupancy=True,
    )
    ckpt_share = _capture_stage1(ds, (IgnitionEvent("F1", 2, 2, 0),), agent_config=cfg_share)
    res_share = generate_candidate_plans(ckpt_share, ds)
    _assert_all_candidates_valid(res_share, ckpt_share)
    assert any(
        len(c.assignments) == 2 and c.assignments[0][2] == c.assignments[1][2] == (2, 1)
        for c in res_share.candidates
    )


def test_synthetic_asset_policy_rejects_or_warns() -> None:
    u1 = UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(units=(u1,))
    syn_prov = _prov("syn_assets", kind=ProvenanceKind.SYNTHETIC)
    assets = AssetDataset(
        dataset_name="syn_demo_assets",
        records=(
            AssetRecord(
                asset_id="A1",
                asset_type="settlement",
                name="Synthetic Village",
                priority_criticality=0.95,
                source_name="syn",
                provenance=syn_prov,
                row=7,
                col=7,
                buffer_m=100.0,
            ),
        ),
        provenance=syn_prov,
    )
    ckpt = _capture_stage1(ds, (IgnitionEvent("F1", 2, 2, 0), IgnitionEvent("F2", 7, 7, 0)))

    with pytest.raises(DatasetValidationError):
        generate_candidate_plans(
            ckpt, ds, assets=assets, config=CandidateGenConfig(forbid_synthetic_assets=True)
        )

    res = generate_candidate_plans(
        ckpt, ds, assets=assets, config=CandidateGenConfig(forbid_synthetic_assets=False)
    )
    _assert_all_candidates_valid(res, ckpt)
    assert res.asset_provenance_kind == "SYNTHETIC"
    assert res.asset_catalogue_digest is not None
    assert any("SYNTHETIC_ASSETS_USED_FOR_TARGET_PRIORITY" in w for w in res.warnings)
    assert all("SYNTHETIC_ASSET_PRIORITY_USED" in c.warnings for c in res.candidates)


# ---------------------------------------------------------------------------
# 4. Cooperative coalition, diversity, target pruning, anchors & beam search
# ---------------------------------------------------------------------------


def test_cooperative_two_unit_coalition_beats_single_units_on_burnout_heuristic() -> None:
    # Target (5, 5) has fuel 0.6 kg/m2, fuel_rate=0.05 kg/m2/min -> burnout at 12.0 min.
    # Each unit arrives immediately (distance 100 m @ 10 m/s = 1/6 min), rate = 1.0 unit/min.
    # Single unit contributes ~11.83 units < required 18.0 -> FAILS to suppress before burnout.
    # Two-unit coalition contributes ~2 * 11.83 -> REACHES 18.0 before burnout!
    u1 = UnitSpec("U1", 5, 4, 10.0, 50.0, 1.0, 5.0)
    u2 = UnitSpec("U2", 5, 6, 10.0, 50.0, 1.0, 5.0)
    ds = _make_dataset(rows=10, cols=10, fuel_val=0.6, wind_speed=0.0, units=(u1, u2))
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(
            allow_multi_unit_same_target=True,
            max_units_per_target=2,
            require_full_suppression_capacity=False,
        ),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )
    ckpt = _capture_stage1(
        ds, (IgnitionEvent("F1", 5, 5, 0),), agent_config=agent_cfg, fuel_rate=0.05
    )

    res = generate_candidate_plans(ckpt, ds, config=CandidateGenConfig(max_candidates=24))
    _assert_all_candidates_valid(res, ckpt)

    coop_cands = [
        c
        for c in res.candidates
        if len(c.assignments) == 2 and {fc for _, fc, _ in c.assignments} == {(5, 5)}
    ]
    single_cands = [c for c in res.candidates if len(c.assignments) == 1]
    assert coop_cands, "Expected at least one cooperative 2-unit coalition on (5, 5)."
    assert single_cands
    assert any(
        c.category == CandidateCategory.COOPERATIVE_COALITION
        or CandidateCategory.COOPERATIVE_COALITION in c.secondary_categories
        for c in coop_cands
    )
    best_coop_score = max(c.heuristic_score for c in coop_cands if c.heuristic_score is not None)
    best_single_score = max(c.heuristic_score for c in single_cands if c.heuristic_score is not None)
    assert best_coop_score > best_single_score

    # Disabling allow_multi_unit_same_target excludes any 2-unit coalition.
    agent_no_coop = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )
    ckpt_no_coop = _capture_stage1(
        ds, (IgnitionEvent("F1", 5, 5, 0),), agent_config=agent_no_coop, fuel_rate=0.05
    )
    res_no_coop = generate_candidate_plans(ckpt_no_coop, ds)
    _assert_all_candidates_valid(res_no_coop, ckpt_no_coop)
    assert not any(
        len(c.assignments) == 2 and {fc for _, fc, _ in c.assignments} == {(5, 5)}
        for c in res_no_coop.candidates
    )


def test_anchor_cap_overflow_and_mandatory_target_preservation() -> None:
    u1 = UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0)
    u2 = UnitSpec("U2", 8, 8, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(rows=10, cols=10, units=(u1, u2), wind_speed=0.0)
    ckpt = _capture_stage1(
        ds,
        (
            IgnitionEvent("F1", 1, 2, 0),
            IgnitionEvent("F2", 8, 7, 0),
            IgnitionEvent("F3", 4, 4, 0),
        ),
    )

    # max_candidates=1 cannot fit 2 unique anchors without explicit expansion permission.
    with pytest.raises(ValueError, match="mandatory baseline anchors"):
        generate_candidate_plans(
            ckpt, ds, config=CandidateGenConfig(max_candidates=1)
        )

    res_exp = generate_candidate_plans(
        ckpt,
        ds,
        config=CandidateGenConfig(
            max_candidates=1,
            allow_effective_cap_expansion_for_anchors=True,
        ),
    )
    _assert_all_candidates_valid(res_exp, ckpt)
    assert res_exp.effective_max_candidates == 2
    assert len(res_exp.candidates) == 2
    assert any(
        "EFFECTIVE_MAX_CANDIDATES_EXPANDED_FOR_MANDATORY_ANCHORS" in w for w in res_exp.warnings
    )

    # max_targets=1 when NearestFeasible assigns 2 distinct targets preserves BOTH mandatory targets.
    res_pruned = generate_candidate_plans(
        ckpt, ds, config=CandidateGenConfig(max_targets=1, max_candidates=16)
    )
    _assert_all_candidates_valid(res_pruned, ckpt)
    assert (1, 2) in res_pruned.selected_targets and (8, 7) in res_pruned.selected_targets
    assert res_pruned.effective_target_count == 2
    assert res_pruned.target_pruning_applied is True
    assert any(
        "EFFECTIVE_TARGET_COUNT_EXCEEDS_MAX_TARGETS_TO_PRESERVE_ANCHOR" in w
        for w in res_pruned.warnings
    )
    assert any(
        "EXACT_ENUMERATION_ON_PRUNED_TARGETS_NOT_GLOBAL" in w for w in res_pruned.warnings
    )


def test_diversity_reserve_and_alt_engagement_variants_and_beam_mode() -> None:
    u1 = UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 10.0)
    u2 = UnitSpec("U2", 7, 7, 5.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(rows=10, cols=10, units=(u1, u2), wind_speed=0.0)
    ckpt = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 3, 4, 0), IgnitionEvent("F2", 6, 5, 0)),
    )

    # Exact mode with max_engagement_cells_per_pair=2 produces reserve & alt engagement variants.
    res_exact = generate_candidate_plans(
        ckpt,
        ds,
        config=CandidateGenConfig(max_engagement_cells_per_pair=2, max_candidates=16),
    )
    _assert_all_candidates_valid(res_exact, ckpt)
    assert res_exact.search_mode == CandidateSearchMode.EXACT_ENUMERATION
    cats = {c.category for c in res_exact.candidates} | {
        sc for c in res_exact.candidates for sc in c.secondary_categories
    }
    assert CandidateCategory.RESERVE_HOLD_IDLE_VARIANT in cats
    assert CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL in cats

    # Forcing exact_enum_cap=4 triggers bounded heuristic beam mode.
    res_beam = generate_candidate_plans(
        ckpt,
        ds,
        config=CandidateGenConfig(exact_enum_cap=4, beam_width=4, max_candidates=12),
    )
    _assert_all_candidates_valid(res_beam, ckpt)
    assert res_beam.search_mode == CandidateSearchMode.BOUNDED_HEURISTIC_BEAM
    assert res_beam.search_result_label == GENERATION_STATUS_BOUNDED
    assert res_beam.truncated is True
    assert len(res_beam.candidates) <= 12

    # When max_engagement_cells_per_pair=1, no alt engagement variant is emitted.
    res_one_eng = generate_candidate_plans(
        ckpt,
        ds,
        config=CandidateGenConfig(
            max_engagement_cells_per_pair=1,
            enable_alternative_engagement_variants=True,
            max_candidates=24,
        ),
    )
    _assert_all_candidates_valid(res_one_eng, ckpt)
    assert not any(
        c.category == CandidateCategory.ALTERNATIVE_ENGAGEMENT_CELL for c in res_one_eng.candidates
    )


def test_determinism_and_input_order_invariance() -> None:
    units_fwd = (
        UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 10.0),
        UnitSpec("U2", 1, 8, 6.0, 100.0, 2.0, 10.0),
        UnitSpec("U3", 8, 4, 4.5, 100.0, 2.0, 10.0),
    )
    units_rev = tuple(reversed(units_fwd))
    igs_fwd = (
        IgnitionEvent("F1", 3, 2, 0),
        IgnitionEvent("F2", 3, 7, 0),
        IgnitionEvent("F3", 6, 4, 0),
        IgnitionEvent("F4", 5, 5, 0),
    )
    igs_rev = tuple(reversed(igs_fwd))

    ds_fwd = _make_dataset(rows=10, cols=10, units=units_fwd, wind_speed=0.0)
    ds_rev = _make_dataset(rows=10, cols=10, units=units_rev, wind_speed=0.0)
    ckpt_fwd = _capture_stage1(ds_fwd, igs_fwd)
    ckpt_rev = _capture_stage1(ds_rev, igs_rev)

    cfg = CandidateGenConfig(exact_enum_cap=16, beam_width=5, max_candidates=14)
    r1 = generate_candidate_plans(ckpt_fwd, ds_fwd, config=cfg)
    r2 = generate_candidate_plans(ckpt_fwd, ds_fwd, config=cfg)
    r3 = generate_candidate_plans(ckpt_rev, ds_rev, config=cfg)

    for ra, rb in ((r1, r2), (r1, r3)):
        assert [c.candidate_id for c in ra.candidates] == [c.candidate_id for c in rb.candidates]
        assert [c.canonical_signature for c in ra.candidates] == [
            c.canonical_signature for c in rb.candidates
        ]
        assert dict(ra.mandatory_anchor_ids) == dict(rb.mandatory_anchor_ids)
        assert ra.selected_targets == rb.selected_targets
        assert ra.search_mode == rb.search_mode
        assert ra.cartesian_action_space_size == rb.cartesian_action_space_size


# ---------------------------------------------------------------------------
# 5. Scale test (64x64, 8 units, 40 burning targets, multi-component barriers)
# ---------------------------------------------------------------------------


def test_scale_64x64_eight_units_forty_targets_multi_component() -> None:
    """Measure bounded runtime and verify validity/determinism on a disconnected 64x64 stress grid."""
    rows, cols = 64, 64
    # Cross-shaped water walls divide the grid into 4 disconnected quadrants.
    water = {(32, c) for c in range(cols)} | {(r, 32) for r in range(rows)}
    # Also isolate quadrant-0 corner unit U8 on its own small island.
    water |= {(10, c) for c in range(11)} | {(r, 10) for r in range(11)}

    units = (
        UnitSpec("U1", 16, 16, 5.0, 120.0, 2.5, 10.0),
        UnitSpec("U2", 24, 24, 5.5, 120.0, 2.5, 10.0),
        UnitSpec("U3", 16, 48, 5.0, 120.0, 2.5, 10.0),
        UnitSpec("U4", 24, 42, 6.0, 120.0, 2.5, 10.0),
        UnitSpec("U5", 48, 16, 4.5, 120.0, 2.5, 10.0),
        UnitSpec("U6", 42, 24, 5.2, 120.0, 2.5, 10.0),
        UnitSpec("U7", 48, 48, 5.8, 120.0, 2.5, 10.0),
        UnitSpec("U8", 4, 4, 5.0, 120.0, 2.5, 10.0),  # completely isolated island
    )

    # 10 burning targets in each of the 4 quadrants = 40 targets.
    ignitions_list: list[IgnitionEvent] = []
    idx = 0
    for qr, qc in ((12, 12), (12, 36), (36, 12), (36, 36)):
        for dr, dc in (
            (2, 2),
            (2, 7),
            (2, 12),
            (2, 17),
            (7, 2),
            (7, 17),
            (12, 2),
            (12, 17),
            (17, 7),
            (17, 12),
        ):
            r, c = qr + dr, qc + dc
            assert (r, c) not in water
            ignitions_list.append(IgnitionEvent(f"F{idx:02d}", r, c, 0))
            idx += 1
    assert len(ignitions_list) == 40

    ds = _make_dataset(
        rows=rows, cols=cols, water_cells=water, units=units, wind_speed=1.0, horizon_steps=8
    )
    agent_cfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=3),
    )
    ckpt = _capture_stage1(ds, tuple(ignitions_list), agent_config=agent_cfg)
    before = _snapshot_checkpoint_state(ckpt)

    cfg = CandidateGenConfig(
        max_targets=8,
        max_candidates=16,
        beam_width=6,
        exact_enum_cap=256,
        max_engagement_cells_per_pair=2,
        max_coalitions_per_target=4,
        max_variants_per_tactical_assignment=2,
    )
    res = generate_candidate_plans(ckpt, ds, config=cfg)
    res_repeat = generate_candidate_plans(ckpt, ds, config=cfg)

    _assert_checkpoint_unchanged(before, ckpt)
    _assert_all_candidates_valid(res, ckpt)

    assert res.total_burning_targets == 40
    assert res.target_pruning_applied is True
    assert res.search_mode == CandidateSearchMode.BOUNDED_HEURISTIC_BEAM
    assert res.search_result_label == GENERATION_STATUS_BOUNDED
    assert res.truncated is True
    assert len(res.candidates) <= cfg.max_candidates
    # Isolated unit U8 must never be assigned to any mainland target.
    for c in res.candidates:
        for uid, _, _ in c.assignments:
            assert uid != "U8"

    # Verify tactical cap and cooperative claim bounds on stress output.
    tac_counts: dict[tuple, int] = {}
    for c in res.candidates:
        if not c.is_mandatory_anchor:
            tac_counts[c.tactical_signature] = tac_counts.get(c.tactical_signature, 0) + 1
        fc_counts: dict[tuple[int, int], int] = {}
        for _, fc, _ in c.assignments:
            fc_counts[fc] = fc_counts.get(fc, 0) + 1
            assert fc_counts[fc] <= 3
    assert all(v <= cfg.max_variants_per_tactical_assignment for v in tac_counts.values())

    # Deterministic repeat.
    assert [c.candidate_id for c in res.candidates] == [c.candidate_id for c in res_repeat.candidates]
    assert [c.canonical_signature for c in res.candidates] == [
        c.canonical_signature for c in res_repeat.candidates
    ]

    print(
        f"\n[SCALE 64x64 8u x 40t coop<=3] runtime_ms={res.generation_runtime_ms:.2f} "
        f"selected_targets={res.effective_target_count}/{res.total_burning_targets} "
        f"eff_max_cands={res.effective_max_candidates} "
        f"reachable_pairs={res.reachable_unit_target_pairs} "
        f"cartesian={res.cartesian_action_space_size} "
        f"emitted={len(res.candidates)}/{res.effective_max_candidates} "
        f"coal_gen={res.diagnostics['coalition_candidates_generated']} "
        f"coal_ret={res.diagnostics['coalition_candidates_retained']} "
        f"distinct_tac={res.diagnostics['distinct_tactical_signatures']} "
        f"distinct_full={res.diagnostics['distinct_full_plan_signatures']} "
        f"dedup={res.deduplicated_plans_count} rejected={res.rejected_plans_count} "
        f"trav_cache={res.diagnostics['traversability_cache_entries']} "
        f"route_cache={res.diagnostics['route_cache_entries']} "
        f"direct_route_cache={res.diagnostics['direct_route_cache_entries']}"
    )


# ---------------------------------------------------------------------------
# 6. Phase 7.2.2.2 hardening regressions (B1, M1, N3, N4, N2/N5/N6)
# ---------------------------------------------------------------------------


def _make_fuel_map_dataset(
    rows: int,
    cols: int,
    *,
    fuel_map: dict[tuple[int, int], float] | None = None,
    default_fuel: float = 1.0,
    water_cells: set[tuple[int, int]] | None = None,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 12,
    wind_speed: float = 0.0,
) -> FirelineDataset:
    ds = _make_dataset(
        rows=rows,
        cols=cols,
        fuel_val=default_fuel,
        water_cells=water_cells,
        units=units,
        horizon_steps=horizon_steps,
        wind_speed=wind_speed,
    )
    if fuel_map:
        arr = ds.layers["fuel_load_kg_m2"].data.copy()
        for (r, c), v in fuel_map.items():
            arr[r, c] = v
        new_layers = dict(ds.layers)
        new_layers["fuel_load_kg_m2"] = Layer2D(
            "fuel_load_kg_m2", arr, "kg/m^2", ds.layers["fuel_load_kg_m2"].provenance
        )
        return replace(ds, layers=new_layers)
    return ds


def test_b1_direct_target_routing_matches_controller_validation() -> None:
    """B1: direct-target routes must never transit unrelated active fire cells."""
    # Corridor (3,0)-(3,1)-(3,2)[F1]-(3,3)-(3,4)[F2]; F1 has high fuel so U1 skips F1.
    all_cells = {(r, c) for r in range(7) for c in range(7)}
    corridor_no_detour = all_cells - {(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)}
    corridor_with_detour = corridor_no_detour - {(2, 1), (2, 2), (2, 3), (2, 4)}
    u = (UnitSpec("U1", 3, 0, 5.0, 20.0, 2.0, 10.0),)
    sc = SuppressionConfig(base_effort_threshold_units=10.0, fuel_effort_scale_units_per_kg_m2=5.0)

    # (a) engagement_range_cells=0, NO detour -> F2 unreachable without crossing F1; no crash, 0 rejected.
    ds_nd = _make_fuel_map_dataset(
        7, 7, fuel_map={(3, 2): 5.0, (3, 4): 0.5}, water_cells=corridor_no_detour, units=u
    )
    acfg_r0 = AgentSystemConfig(
        dispatch=DispatchConfig(
            engagement_range_cells=0,
            allow_direct_target_cell_fallback=True,
            require_full_suppression_capacity=True,
        ),
        suppression=sc,
    )
    ck_nd = _capture_stage1(ds_nd, (IgnitionEvent("F1", 3, 2, 0), IgnitionEvent("F2", 3, 4, 0)), agent_config=acfg_r0)
    r_nd = generate_candidate_plans(ck_nd, ds_nd)
    _assert_all_candidates_valid(r_nd, ck_nd)
    assert r_nd.rejected_plans_count == 0
    assert r_nd.reachable_unit_target_pairs == 0
    assert len(r_nd.candidates) == 1  # anchors equal (hold)

    # (b) engagement_range_cells=0, WITH detour around F1 -> reaches F2 safely without (3, 2).
    ds_dt = _make_fuel_map_dataset(
        7, 7, fuel_map={(3, 2): 5.0, (3, 4): 0.5}, water_cells=corridor_with_detour, units=u
    )
    ck_dt = _capture_stage1(ds_dt, (IgnitionEvent("F1", 3, 2, 0), IgnitionEvent("F2", 3, 4, 0)), agent_config=acfg_r0)
    r_dt = generate_candidate_plans(ck_dt, ds_dt)
    _assert_all_candidates_valid(r_dt, ck_dt)
    assert r_dt.rejected_plans_count == 0
    f2_cands = [c for c in r_dt.candidates if any(fc == (3, 4) for _, fc, _ in c.assignments)]
    assert f2_cands
    for c in f2_cands:
        for d in c.dispatch_plan.decisions:
            assert (3, 2) not in d.route.waypoints
    assert r_dt.diagnostics["direct_route_cache_entries"] >= 1

    # (c) allow_direct_target_cell_fallback=True with engagement_range_cells=1 and detour.
    # Also add an isolated target F3 surrounded by water (genuinely unreachable).
    water_iso = corridor_with_detour - {(6, 6)}
    ds_fb = _make_fuel_map_dataset(
        7, 7, fuel_map={(3, 2): 5.0, (3, 4): 0.5}, water_cells=water_iso, units=u
    )
    acfg_fb = AgentSystemConfig(
        dispatch=DispatchConfig(
            engagement_range_cells=1,
            allow_direct_target_cell_fallback=True,
            require_full_suppression_capacity=True,
        ),
        suppression=sc,
    )
    ck_fb = _capture_stage1(
        ds_fb,
        (IgnitionEvent("F1", 3, 2, 0), IgnitionEvent("F2", 3, 4, 0), IgnitionEvent("F3", 6, 6, 0)),
        agent_config=acfg_fb,
    )
    r_fb = generate_candidate_plans(ck_fb, ds_fb)
    _assert_all_candidates_valid(r_fb, ck_fb)
    assert r_fb.rejected_plans_count == 0
    assert any(any(fc == (3, 4) for _, fc, _ in c.assignments) for c in r_fb.candidates)
    assert not any(any(fc == (6, 6) for _, fc, _ in c.assignments) for c in r_fb.candidates)


def test_b1_range0_two_fires_non_anchor_route_never_transits_f1() -> None:
    """B1 Probe 1 equivalent: range=0 with full capacity for both F1 and F2 never emits blocked route."""
    all_cells = {(r, c) for r in range(7) for c in range(7)}
    water = all_cells - {(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)}
    ds = _make_dataset(7, 7, water_cells=water, units=(UnitSpec("U1", 3, 0, 5.0, 100.0, 2.0, 10.0),))
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(engagement_range_cells=0, allow_direct_target_cell_fallback=True)
    )
    ck = _capture_stage1(ds, (IgnitionEvent("F1", 3, 2, 0), IgnitionEvent("F2", 3, 4, 0)), agent_config=acfg)
    res = generate_candidate_plans(ck, ds)
    _assert_all_candidates_valid(res, ck)
    assert res.rejected_plans_count == 0
    # F2 is unreachable without stepping through F1 -> only F1 may be assigned.
    for c in res.candidates:
        for _, fc, _ in c.assignments:
            assert fc == (3, 2)


def test_m1_variable_size_three_unit_coalition_and_claim_limits() -> None:
    """M1 Cases B, C, D: 3-unit-required coalition survives beam mode, existing claim counted, max respected."""
    # Case B: Probe 7 exact adversarial scenario.
    # fuel=0.6, rate=0.05 -> burnout=12 min. U1/U2/U3 have rate=0.7 -> 1u ~8.3, 2u ~16.6, 3u ~24.9; req=22.0.
    u_b = (
        UnitSpec("U1", 5, 4, 5.0, 50.0, 0.7, 5.0),
        UnitSpec("U2", 5, 6, 5.0, 50.0, 0.7, 5.0),
        UnitSpec("U3", 4, 5, 5.0, 50.0, 0.7, 5.0),
        UnitSpec("U4", 9, 8, 10.0, 50.0, 1.5, 5.0),
        UnitSpec("U5", 9, 10, 10.0, 50.0, 1.5, 5.0),
    )
    ds_b = _make_dataset(14, 14, fuel_val=0.6, wind_speed=0.0, units=u_b)
    acfg_b = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=3),
        suppression=SuppressionConfig(base_effort_threshold_units=22.0),
    )
    igs_b = (
        IgnitionEvent("FA", 5, 5, 0),
        IgnitionEvent("FB", 9, 9, 0),
        IgnitionEvent("D1", 5, 3, 0),
        IgnitionEvent("D2", 5, 7, 0),
        IgnitionEvent("D3", 3, 5, 0),
        IgnitionEvent("D4", 8, 7, 0),
    )
    ck_b = _capture_stage1(ds_b, igs_b, agent_config=acfg_b, fuel_rate=0.05)
    r_b = generate_candidate_plans(
        ck_b,
        ds_b,
        config=CandidateGenConfig(max_targets=6, max_candidates=12, exact_enum_cap=4, beam_width=4),
    )
    _assert_all_candidates_valid(r_b, ck_b)
    assert any(sum(1 for _, fc, _ in c.assignments if fc == (5, 5)) == 3 for c in r_b.candidates)
    assert any(sum(1 for _, fc, _ in c.assignments if fc == (9, 9)) >= 2 for c in r_b.candidates)
    for c in r_b.candidates:
        fc_counts: dict[tuple[int, int], int] = {}
        for _, fc, _ in c.assignments:
            fc_counts[fc] = fc_counts.get(fc, 0) + 1
            assert fc_counts[fc] <= 3

    # Case C & D: U1 already actively SUPPRESSING (5, 5) at step 1, max_units_per_target=3.
    from fireline.agents.dispatch import NearestFeasibleDispatchPolicy

    class _OnlyU1:
        policy_name = "only_u1"

        def plan_dispatch(
            self,
            agents,
            sim_state,
            dataset,
            *,
            step,
            elapsed_minutes,
            traversability_policy,
            required_effort_fn=None,
        ):
            return NearestFeasibleDispatchPolicy(
                DispatchConfig(allow_multi_unit_same_target=False, max_units_per_target=1)
            ).plan_dispatch(
                {"U1": agents["U1"]},
                sim_state,
                dataset,
                step=step,
                elapsed_minutes=elapsed_minutes,
                traversability_policy=traversability_policy,
                required_effort_fn=required_effort_fn,
            )

    u_c = (
        UnitSpec("U1", 5, 4, 10.0, 50.0, 0.5, 5.0),
        UnitSpec("U2", 5, 6, 10.0, 50.0, 0.5, 5.0),
        UnitSpec("U3", 4, 5, 10.0, 50.0, 0.5, 5.0),
        UnitSpec("U4", 6, 5, 10.0, 50.0, 0.5, 5.0),
    )
    ds_c = _make_dataset(12, 12, fuel_val=3.0, wind_speed=0.0, units=u_c)
    acfg_c = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=3),
        suppression=SuppressionConfig(base_effort_threshold_units=25.0),
    )
    ck_c = _capture_stage1(
        ds_c, (IgnitionEvent("FA", 5, 5, 0),), at_step=1, agent_config=acfg_c, dispatch_policy=_OnlyU1()
    )
    assert ck_c.controller_snapshot.states["U1"].status == UnitStatus.SUPPRESSING
    r_c = generate_candidate_plans(ck_c, ds_c, config=CandidateGenConfig(max_candidates=16))
    _assert_all_candidates_valid(r_c, ck_c)
    # Never adds 3 new units on top of existing U1 claim (total <= 3).
    assert all(sum(1 for _, fc, _ in c.assignments if fc == (5, 5)) <= 2 for c in r_c.candidates)
    assert any(sum(1 for _, fc, _ in c.assignments if fc == (5, 5)) == 2 for c in r_c.candidates)


def test_m1_staggered_arrival_times_engagement_conflicts_and_bounded_8u_coalitions() -> None:
    """M1 Cases E, F, G: staggered ETA suppression scoring, collision-free cells, bounded 8-unit stress."""
    # Case E: burnout = 0.6/0.05 = 12 min; req = 18.0; U1 arrives immediately (~0.17m), rate=1.0 (~11.83u).
    # U2_FAST arrives ~0.33m -> combined suppresses before burnout; U2_LATE arrives ~11.67m -> fails!
    u_fast = (
        UnitSpec("U1", 5, 4, 10.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 5, 6, 5.0, 50.0, 1.0, 5.0),
    )
    u_late = (
        UnitSpec("U1", 5, 4, 10.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 5, 12, 1.0, 50.0, 1.0, 5.0),  # 600 m @ 1 m/s = 10 min ETA -> only 2 min left < 6.17 needed
    )
    acfg_e = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )
    ds_ef = _make_dataset(14, 14, fuel_val=0.6, wind_speed=0.0, units=u_fast)
    ds_el = _make_dataset(14, 14, fuel_val=0.6, wind_speed=0.0, units=u_late)
    ck_ef = _capture_stage1(ds_ef, (IgnitionEvent("F", 5, 5, 0),), agent_config=acfg_e, fuel_rate=0.05)
    ck_el = _capture_stage1(ds_el, (IgnitionEvent("F", 5, 5, 0),), agent_config=acfg_e, fuel_rate=0.05)
    r_ef = generate_candidate_plans(ck_ef, ds_ef)
    r_el = generate_candidate_plans(ck_el, ds_el)
    _assert_all_candidates_valid(r_ef, ck_ef)
    _assert_all_candidates_valid(r_el, ck_el)
    sf = max(c.heuristic_score for c in r_ef.candidates if len(c.assignments) == 2 and c.heuristic_score is not None)
    sl = max(c.heuristic_score for c in r_el.candidates if len(c.assignments) == 2 and c.heuristic_score is not None)
    # Fast coalition earns suppression + cooperative bonuses well above late-arriving coalition.
    assert sf > sl + 5.0

    # Case F: shared occupancy disabled forces distinct engagement cells for 3-unit coalition.
    u_f = (
        UnitSpec("U1", 3, 2, 5.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 3, 8, 5.0, 50.0, 1.0, 5.0),
        UnitSpec("U3", 7, 5, 5.0, 50.0, 1.0, 5.0),
    )
    ds_f = _make_dataset(10, 10, fuel_val=2.0, wind_speed=0.0, units=u_f)
    acfg_f = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=3),
        allow_same_cell_occupancy=False,
    )
    ck_f = _capture_stage1(ds_f, (IgnitionEvent("F", 5, 5, 0),), agent_config=acfg_f)
    r_f = generate_candidate_plans(ck_f, ds_f)
    _assert_all_candidates_valid(r_f, ck_f)
    c3 = [c for c in r_f.candidates if len(c.assignments) == 3]
    assert c3
    for c in c3:
        eng_cells = [ec for _, _, ec in c.assignments]
        assert len(eng_cells) == len(set(eng_cells))

    # Case G: bounded coalition generation with 8 eligible units and max_units_per_target=4.
    u_g = tuple(UnitSpec(f"U{i}", 2, 2 + i, 5.0 + i * 0.2, 80.0, 0.8 + i * 0.1, 5.0) for i in range(8))
    ds_g = _make_dataset(14, 14, fuel_val=1.5, wind_speed=0.0, units=u_g)
    acfg_g = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=4),
        suppression=SuppressionConfig(base_effort_threshold_units=25.0),
    )
    ck_g = _capture_stage1(ds_g, (IgnitionEvent("F1", 6, 5, 0), IgnitionEvent("F2", 6, 9, 0)), agent_config=acfg_g)
    cfg_g = CandidateGenConfig(
        max_candidates=12,
        max_coalitions_per_target=3,
        max_variants_per_tactical_assignment=2,
        beam_width=5,
        exact_enum_cap=64,
    )
    r_g = generate_candidate_plans(ck_g, ds_g, config=cfg_g)
    _assert_all_candidates_valid(r_g, ck_g)
    assert len(r_g.candidates) <= cfg_g.max_candidates
    assert r_g.diagnostics["coalition_candidates_generated"] <= 2 * cfg_g.max_coalitions_per_target * 2 + cfg_g.beam_width
    for c in r_g.candidates:
        fc_counts: dict[tuple[int, int], int] = {}
        for _, fc, _ in c.assignments:
            fc_counts[fc] = fc_counts.get(fc, 0) + 1
            assert fc_counts[fc] <= 4


def test_n3_tactical_diversity_and_dict_order_invariance() -> None:
    """N3: engagement-only variants cannot drown out distinct tactical assignments; dict-order invariant."""
    import copy
    from types import MappingProxyType

    u = (
        UnitSpec("U1", 2, 2, 5.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 2, 3, 5.0, 50.0, 1.0, 5.0),
        UnitSpec("U3", 2, 4, 5.0, 50.0, 1.0, 5.0),
    )
    ds = _make_dataset(16, 16, fuel_val=2.0, wind_speed=0.0, units=u)
    acfg = AgentSystemConfig(
        dispatch=DispatchConfig(allow_multi_unit_same_target=True, max_units_per_target=2),
        suppression=SuppressionConfig(base_effort_threshold_units=18.0),
    )
    igs = (
        IgnitionEvent("N1", 1, 2, 0),
        IgnitionEvent("N2", 1, 3, 0),
        IgnitionEvent("N3", 1, 4, 0),
        IgnitionEvent("N4", 3, 2, 0),
        IgnitionEvent("N5", 3, 3, 0),
        IgnitionEvent("F6", 14, 14, 0),
    )
    ck = _capture_stage1(ds, igs, agent_config=acfg)
    cfg = CandidateGenConfig(
        max_targets=6,
        max_candidates=12,
        exact_enum_cap=4,
        max_variants_per_tactical_assignment=2,
    )
    res = generate_candidate_plans(ck, ds, config=cfg)
    _assert_all_candidates_valid(res, ck)
    # Previously emitted=12 with only 7 distinct tactical families; now tactical diversity is high.
    assert res.diagnostics["distinct_tactical_signatures"] >= 9
    tac_counts: dict[tuple, int] = {}
    for c in res.candidates:
        if not c.is_mandatory_anchor:
            tac_counts[c.tactical_signature] = tac_counts.get(c.tactical_signature, 0) + 1
    assert all(v <= cfg.max_variants_per_tactical_assignment for v in tac_counts.values())
    # Non-admissible heuristic and N5/N6 disclaimers preserved.
    lim_joined = " | ".join(res.limitations)
    assert "UNCALIBRATED_PARTIAL_ASSIGNMENT_HEURISTIC_NOT_ADMISSIBLE_BOUND" in lim_joined
    assert "allow_same_cell_occupancy" in lim_joined
    assert "Conservative transit blocking" in lim_joined

    # Dictionary insertion-order reversal using shallow copy + MappingProxyType (no deepcopy).
    ck_rev = copy.copy(ck)
    ctrl_rev = copy.copy(ck.controller_snapshot)
    object.__setattr__(
        ctrl_rev, "states", MappingProxyType(dict(reversed(list(ck.controller_snapshot.states.items()))))
    )
    prep_rev = copy.copy(ck.prepared_pre_dispatch)
    object.__setattr__(prep_rev, "req_effort_map", tuple(reversed(prep_rev.req_effort_map)))
    object.__setattr__(prep_rev, "burnout_map", tuple(reversed(prep_rev.burnout_map)))
    object.__setattr__(ck_rev, "controller_snapshot", ctrl_rev)
    object.__setattr__(ck_rev, "prepared_pre_dispatch", prep_rev)

    before = _snapshot_checkpoint_state(ck)
    res_rev = generate_candidate_plans(ck_rev, ds, config=cfg)
    _assert_checkpoint_unchanged(before, ck)
    assert [c.candidate_id for c in res.candidates] == [c.candidate_id for c in res_rev.candidates]
    assert [c.canonical_signature for c in res.candidates] == [
        c.canonical_signature for c in res_rev.candidates
    ]
    assert [c.tactical_signature for c in res.candidates] == [
        c.tactical_signature for c in res_rev.candidates
    ]


def test_n4_asset_threatened_target_pruning_diagnostics() -> None:
    """N4: explicit warnings on asset-threatened pruning, zero fabricated warnings when assets absent."""
    u = (
        UnitSpec("U1", 1, 1, 5.0, 50.0, 1.0, 5.0),
        UnitSpec("U2", 1, 5, 5.0, 50.0, 1.0, 5.0),
    )
    ds = _make_dataset(16, 16, fuel_val=1.0, wind_speed=0.0, units=u)
    igs = (IgnitionEvent("N1", 1, 2, 0), IgnitionEvent("N2", 1, 6, 0), IgnitionEvent("FA", 14, 14, 0))
    ck = _capture_stage1(ds, igs)
    syn_prov = _prov("n4_syn", kind=ProvenanceKind.SYNTHETIC)
    assets = AssetDataset(
        dataset_name="n4_assets",
        records=(
            AssetRecord(
                asset_id="HOSP_01",
                asset_type="hospital",
                name="Synth Hospital",
                priority_criticality=0.92,
                source_name="syn",
                provenance=syn_prov,
                row=14,
                col=14,
                buffer_m=100.0,
            ),
        ),
        provenance=syn_prov,
    )

    # (a) Capacity permits -> asset target survives, NO pruning warning.
    r_ok = generate_candidate_plans(ck, ds, assets=assets, config=CandidateGenConfig(max_targets=3))
    _assert_all_candidates_valid(r_ok, ck)
    assert (14, 14) in r_ok.selected_targets
    assert not any(ASSET_THREATENED_TARGET_PRUNED_WARNING in w for w in r_ok.warnings)
    assert any("SYNTHETIC_ASSETS_USED_FOR_TARGET_PRIORITY" in w for w in r_ok.warnings)

    # (b) Mandatory anchors exhaust budget (max_targets=2) -> explicit N4 warning with asset ID & conflict flag.
    r_pruned = generate_candidate_plans(ck, ds, assets=assets, config=CandidateGenConfig(max_targets=2))
    _assert_all_candidates_valid(r_pruned, ck)
    assert (14, 14) not in r_pruned.selected_targets
    n4_warnings = [w for w in r_pruned.warnings if ASSET_THREATENED_TARGET_PRUNED_WARNING in w]
    assert len(n4_warnings) == 1
    wtxt = n4_warnings[0]
    assert "(14, 14)" in wtxt
    assert "HOSP_01" in wtxt
    assert "0.92" in wtxt
    assert "NOT an exposure probability" in wtxt
    assert "mandatory_anchor_budget_conflict=True" in wtxt
    assert any("SYNTHETIC_ASSETS_USED_FOR_TARGET_PRIORITY" in w for w in r_pruned.warnings)
    assert len(r_pruned.diagnostics["pruned_asset_threatened_targets"]) == 1

    # (c) Missing assets -> zero asset-threat or synthetic warnings.
    r_no_assets = generate_candidate_plans(ck, ds, assets=None, config=CandidateGenConfig(max_targets=2))
    assert not any(ASSET_THREATENED_TARGET_PRUNED_WARNING in w for w in r_no_assets.warnings)
    assert not any("SYNTHETIC_ASSETS_USED_FOR_TARGET_PRIORITY" in w for w in r_no_assets.warnings)
    assert r_no_assets.diagnostics["pruned_asset_threatened_targets"] == ()

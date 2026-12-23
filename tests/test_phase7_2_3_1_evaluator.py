"""Focused tests for FIRELINE Phase 7.2.3.1 counterfactual evaluator & reproducibility."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fireline import (
    AgentSystemConfig,
    AssetDataset,
    AssetRecord,
    CausalMode,
    CellState,
    CheckpointBoundary,
    CompletionReason,
    DatasetValidationError,
    DispatchConfig,
    DispatchPlan,
    FirelineDataset,
    GridSpec,
    HoldIdleDispatchPolicy,
    IgnitionEvent,
    Layer2D,
    LayerProvenance,
    PhysicsInformedSpreadModel,
    ProvenanceKind,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    SuppressionConfig,
    UnitSpec,
    WeatherSeries,
    capture_simulation_checkpoint,
    run_simulation_from_checkpoint,
)
from fireline.optimization import (
    AssetExposureEvaluationStatus,
    CandidateEvaluationStatus,
    CandidateGenConfig,
    ContainmentStatus,
    EvaluationConfig,
    MandatoryBaselineEvaluationError,
    build_decision_context_identity,
    compute_dataset_identity,
    compute_full_checkpoint_state_digest,
    evaluate_candidates,
    generate_candidate_plans,
)
from fireline.simulation.engine import _derive_step_rng
from fireline.simulation.spread_base import SpreadProposal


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
    fuel_val: float = 1.5,
    wind_speed: float = 1.0,
    wind_from_deg: float = 270.0,
    units: tuple[UnitSpec, ...] = (),
    horizon_steps: int = 16,
    water_cells: set[tuple[int, int]] | None = None,
) -> FirelineDataset:
    grid = GridSpec(
        rows=rows,
        cols=cols,
        cell_size_m=100.0,
        crs="EPSG:32643",
        transform=(100.0, 0.0, 0.0, 0.0, -100.0, float(rows * 100)),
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
        dataset_name="test_phase7_2_3_1",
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
    model=None,
    at_step: int = 0,
    seed: int = 20261219,
    horizon_steps: int = 16,
    early_stop: bool = True,
    step_indexed_crn: bool = False,
    agent_config: AgentSystemConfig | None = None,
    fuel_rate: float = 0.05,
):
    return capture_simulation_checkpoint(
        ds,
        at_step=at_step,
        boundary=CheckpointBoundary.STAGE1_PRE_DISPATCH,
        ignitions=ignitions,
        config=SimulationConfig(
            horizon_steps=horizon_steps,
            seed=seed,
            enable_agents=True,
            early_stop=early_stop,
            fuel_consumption_rate_kg_m2_per_min=fuel_rate,
        ),
        spread_model=model or PhysicsInformedSpreadModel(),
        step_indexed_crn=step_indexed_crn,
        agent_config=agent_config or AgentSystemConfig(),
    )


def _deep_snapshot_checkpoint(ckpt) -> dict:
    ctrl = ckpt.controller_snapshot
    return {
        "digest": ckpt.checkpoint_digest,
        "full_digest": compute_full_checkpoint_state_digest(ckpt),
        "cell_state": np.array(ckpt.current_state.cell_state, copy=True),
        "fuel_remaining": np.array(ckpt.current_state.fuel_remaining, copy=True),
        "ever_ignited": np.array(ckpt.ever_ignited_mask, copy=True),
        "rng_state": repr(dict(ckpt.rng_state)),
        "seed": ckpt.seed,
        "cfg_seed": ckpt.config.seed,
        "sim_events": repr(ckpt.simulation_events),
        "prep_events": repr(ckpt.prepared_pre_dispatch.pre_dispatch_events),
        "ctrl_states": repr(sorted(ctrl.states.items(), key=lambda kv: kv[0])),
        "ctrl_events_len": len(ctrl.events),
        "ctrl_effort": np.array(ctrl.suppression_effort, copy=True),
        "spread_dyn": repr(
            {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in sorted(ckpt.spread_model_snapshot.__dict__.items())
                if k.startswith("_")
            }
        ),
    }


def _assert_checkpoint_unchanged(before: dict, ckpt) -> None:
    after = _deep_snapshot_checkpoint(ckpt)
    assert after["digest"] == before["digest"]
    assert after["full_digest"] == before["full_digest"]
    np.testing.assert_array_equal(after["cell_state"], before["cell_state"])
    np.testing.assert_array_equal(after["fuel_remaining"], before["fuel_remaining"])
    np.testing.assert_array_equal(after["ever_ignited"], before["ever_ignited"])
    assert after["rng_state"] == before["rng_state"]
    assert after["seed"] == before["seed"]
    assert after["cfg_seed"] == before["cfg_seed"]
    assert after["sim_events"] == before["sim_events"]
    assert after["prep_events"] == before["prep_events"]
    assert after["ctrl_states"] == before["ctrl_states"]
    assert after["ctrl_events_len"] == before["ctrl_events_len"]
    np.testing.assert_array_equal(after["ctrl_effort"], before["ctrl_effort"])
    assert after["spread_dyn"] == before["spread_dyn"]


# ---------------------------------------------------------------------------
# 1. EvaluationConfig validation & contract immutability
# ---------------------------------------------------------------------------


def test_evaluation_config_rejects_invalid_parameters() -> None:
    for bad_h in (0, -3, True, False, 1.5):
        with pytest.raises((ValueError, TypeError)):
            EvaluationConfig(rollout_horizon_steps=bad_h)  # type: ignore[arg-type]
    for bad_calls in (0, -1, True, 2.0):
        with pytest.raises((ValueError, TypeError)):
            EvaluationConfig(max_total_rollout_calls=bad_calls)  # type: ignore[arg-type]
    for bad_wt in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError)):
            EvaluationConfig(max_wall_time_seconds=bad_wt)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        EvaluationConfig(rollout_seeds=())
    with pytest.raises(ValueError, match="Duplicate"):
        EvaluationConfig(rollout_seeds=(7, 7))
    with pytest.raises(ValueError, match=">= 0"):
        EvaluationConfig(rollout_seeds=(-1,))
    with pytest.raises(TypeError, match="bool"):
        EvaluationConfig(rollout_seeds=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CAUSAL_ONLY"):
        EvaluationConfig(causal_mode=CausalMode.ORACLE_HINDSIGHT_BOUND)
    with pytest.raises(ValueError, match="retain_history"):
        EvaluationConfig(retain_history=True, collect_snapshots=False, collect_events=False)
    with pytest.raises(TypeError):
        EvaluationConfig(require_step_indexed_crn=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Robust full decision-boundary identity (detects hidden dynamic mutations)
# ---------------------------------------------------------------------------


def test_full_decision_context_detects_mutations_hidden_from_legacy_digest() -> None:
    """Two checkpoints with identical legacy checkpoint_digest must diverge in full identity."""
    u1 = UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 10.0)
    u2 = UnitSpec("U2", 0, 8, 1.0, 100.0, 2.0, 10.0)
    ds = _make_dataset(units=(u1, u2), fuel_val=3.0)
    ckpt = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0), IgnitionEvent("F2", 8, 8, 0)), at_step=1
    )
    base_dctx = build_decision_context_identity(ckpt, ds, config=EvaluationConfig(rollout_horizon_steps=6))

    # (a) Mutate controller_snapshot unit remaining capacity while keeping legacy checkpoint_digest.
    ckpt_ctrl = copy.copy(ckpt)
    ctrl_mod = ckpt.controller_snapshot.clone(retain_history=False, freeze_buffers=False)
    u1_st = ctrl_mod.states["U1"]
    ctrl_mod.states["U1"] = replace(u1_st, remaining_capacity_units=u1_st.remaining_capacity_units - 10.0)
    object.__setattr__(ckpt_ctrl, "controller_snapshot", ctrl_mod)
    assert ckpt_ctrl.checkpoint_digest == ckpt.checkpoint_digest
    dctx_ctrl = build_decision_context_identity(
        ckpt_ctrl, ds, config=EvaluationConfig(rollout_horizon_steps=6)
    )
    assert dctx_ctrl.legacy_checkpoint_digest == base_dctx.legacy_checkpoint_digest
    assert dctx_ctrl.full_checkpoint_state_digest != base_dctx.full_checkpoint_state_digest
    assert dctx_ctrl.decision_context_id != base_dctx.decision_context_id

    # (b) Mutate spread_model_snapshot._edge_progress while keeping legacy checkpoint_digest.
    ckpt_sm = copy.copy(ckpt)
    sm_mod = ckpt.spread_model_snapshot.clone_runtime(retain_history=True, freeze_dynamic=False)
    ep = np.array(sm_mod._edge_progress, copy=True)
    ep[0, 4, 4] = 0.42
    sm_mod._edge_progress = ep
    object.__setattr__(ckpt_sm, "spread_model_snapshot", sm_mod)
    assert ckpt_sm.checkpoint_digest == ckpt.checkpoint_digest
    dctx_sm = build_decision_context_identity(
        ckpt_sm, ds, config=EvaluationConfig(rollout_horizon_steps=6)
    )
    assert dctx_sm.legacy_checkpoint_digest == base_dctx.legacy_checkpoint_digest
    assert dctx_sm.full_checkpoint_state_digest != base_dctx.full_checkpoint_state_digest
    assert dctx_sm.decision_context_id != base_dctx.decision_context_id

    # (c) Identical checkpoint under different requested horizon diverges in decision_context_id.
    dctx_h8 = build_decision_context_identity(ckpt, ds, config=EvaluationConfig(rollout_horizon_steps=8))
    assert dctx_h8.decision_context_id != base_dctx.decision_context_id


# ---------------------------------------------------------------------------
# 3. rollout_seed engine API backward compatibility & CRN pairing
# ---------------------------------------------------------------------------


def test_rollout_seed_validation_backward_compat_and_crn_pairing() -> None:
    u1 = UnitSpec("U1", 2, 1, 5.0, 100.0, 2.0, 5.0)
    ds = _make_dataset(rows=9, cols=9, fuel_val=1.5, wind_speed=0.0, units=(u1,))
    ckpt = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        model=StochasticNeighborBaselineSpread(0.35),
        seed=42,
        step_indexed_crn=True,
        horizon_steps=12,
    )
    before = _deep_snapshot_checkpoint(ckpt)

    # Reject invalid rollout_seed inputs.
    for bad in (-1, True, False, 1.5, "42"):
        with pytest.raises((ValueError, TypeError)):
            run_simulation_from_checkpoint(ckpt, ds, rollout_steps=4, rollout_seed=bad)  # type: ignore[arg-type]

    # Reject rollout_seed when step_indexed_crn=False.
    ckpt_no_crn = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        model=StochasticNeighborBaselineSpread(0.35),
        seed=42,
        step_indexed_crn=False,
        horizon_steps=12,
    )
    with pytest.raises(ValueError, match="step_indexed_crn=True"):
        run_simulation_from_checkpoint(ckpt_no_crn, ds, rollout_steps=4, rollout_seed=99)

    # rollout_seed=None matches explicit rollout_seed=checkpoint.seed bit-for-bit.
    o_default = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=6, override_dispatch_policy=HoldIdleDispatchPolicy())
    o_same_seed = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=6, override_dispatch_policy=HoldIdleDispatchPolicy(), rollout_seed=42)
    o_repeat = run_simulation_from_checkpoint(ckpt, ds, rollout_steps=6, override_dispatch_policy=HoldIdleDispatchPolicy(), rollout_seed=42)
    assert o_default.simulation_id == o_same_seed.simulation_id
    assert o_default.seed == 42 and o_same_seed.seed == 42
    assert o_default.provenance_summary["rollout_seed_override"] == "false"
    assert o_same_seed.provenance_summary["rollout_seed_override"] == "true"
    assert o_same_seed.provenance_summary["rollout_seed"] == "42"
    np.testing.assert_array_equal(o_default.final_state.cell_state, o_same_seed.final_state.cell_state)
    np.testing.assert_array_equal(o_same_seed.final_state.cell_state, o_repeat.final_state.cell_state)

    # Verify different seeds produce distinct streams and parent checkpoint untouched.
    draws_a = _derive_step_rng(100, 3).random((9, 9))
    draws_b = _derive_step_rng(200, 3).random((9, 9))
    draws_a2 = _derive_step_rng(100, 3).random((9, 9))
    np.testing.assert_array_equal(draws_a, draws_a2)
    assert not np.array_equal(draws_a, draws_b)

    # Check actual spread divergence across different seeds across a multi-seed batch.
    seen_masks = []
    for s in (101, 202, 303, 404, 505):
        out_s = run_simulation_from_checkpoint(
            ckpt, ds, rollout_steps=6, override_dispatch_policy=HoldIdleDispatchPolicy(), rollout_seed=s
        )
        seen_masks.append(out_s.ever_ignited_mask.tobytes())
    assert len(set(seen_masks)) >= 2
    _assert_checkpoint_unchanged(before, ckpt)


def test_crn_early_extinction_in_one_branch_does_not_shift_step_random_field() -> None:
    """Spy on exact RNG draws seen by StochasticNeighborBaselineSpread across two branches."""
    observed_a: dict[int, np.ndarray] = {}
    observed_b: dict[int, np.ndarray] = {}

    class _SpyStochastic(StochasticNeighborBaselineSpread):
        def __init__(self, p: float, sink: dict[int, np.ndarray]) -> None:
            super().__init__(p)
            self._sink = sink

        def clone_runtime(self, *, retain_history: bool = True, freeze_dynamic: bool = False):
            return _SpyStochastic(self.spread_probability_per_step, self._sink)

        def propose_spread(self, current_state, environment, rng):
            # Peek cloned RNG draw without altering proposal draw count.
            bg = type(rng.bit_generator)()
            bg.state = copy.deepcopy(rng.bit_generator.state)
            self._sink[int(environment.step)] = np.random.Generator(bg).random(current_state.shape)
            return super().propose_spread(current_state, environment, rng)

    u = (UnitSpec("U1", 4, 3, 10.0, 100.0, 5.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, fuel_val=1.5, wind_speed=0.0, units=u)
    ck_a = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0),), model=_SpyStochastic(0.3, observed_a), seed=7, step_indexed_crn=True
    )
    ck_b = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0), IgnitionEvent("F2", 1, 1, 2)), model=_SpyStochastic(0.3, observed_b), seed=7, step_indexed_crn=True
    )
    # Use causal_only=False only for this direct engine CRN spy test so F2 activates at step 2 in B while A extinguishes early.
    run_simulation_from_checkpoint(ck_a, ds, rollout_steps=6, causal_only=False, rollout_seed=77)
    run_simulation_from_checkpoint(ck_b, ds, rollout_steps=6, causal_only=False, rollout_seed=77)
    # Even when A extinguishes earlier than B, every shared step sees the EXACT same random field.
    shared_steps = sorted(set(observed_a) & set(observed_b))
    assert shared_steps
    for s in shared_steps:
        np.testing.assert_array_equal(observed_a[s], observed_b[s])


def test_unsupported_custom_spread_model_rejected() -> None:
    class _CustomOpaqueModel:
        model_name = "custom_opaque"
        model_kind = "CUSTOM"

        def clone_runtime(self, *, retain_history: bool = True, freeze_dynamic: bool = False):
            return _CustomOpaqueModel()

        def propose_spread(self, current_state, environment, rng):
            return SpreadProposal(
                proposed_ignitions=np.zeros(current_state.shape, dtype=bool),
                model_name=self.model_name,
                model_kind=self.model_kind,
            )

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(units=u)
    ck = _capture_stage1(ds, (IgnitionEvent("F1", 5, 5, 0),), model=_CustomOpaqueModel())
    cands = generate_candidate_plans(ck, ds)
    with pytest.raises(TypeError, match="Unsupported SpreadModel"):
        evaluate_candidates(ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=4))


# ---------------------------------------------------------------------------
# 4. Parent & sibling isolation, anchors, stochastic multi-seed, failures
# ---------------------------------------------------------------------------


def test_evaluate_candidates_physics_isolation_and_immutability() -> None:
    u = (
        UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 10.0),
        UnitSpec("U2", 7, 7, 5.0, 100.0, 2.0, 10.0),
    )
    ds = _make_dataset(rows=10, cols=10, fuel_val=1.5, wind_speed=1.0, units=u, horizon_steps=16)
    ck = _capture_stage1(
        ds, (IgnitionEvent("F1", 3, 4, 0), IgnitionEvent("F2", 6, 5, 0)), horizon_steps=16
    )
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=6))
    before = _deep_snapshot_checkpoint(ck)

    cfg = EvaluationConfig(rollout_horizon_steps=6, max_total_rollout_calls=20)
    b1 = evaluate_candidates(ck, ds, cands, config=cfg)
    _assert_checkpoint_unchanged(before, ck)
    b2 = evaluate_candidates(ck, ds, cands, config=cfg)
    _assert_checkpoint_unchanged(before, ck)

    assert b1.batch_complete is True
    assert b1.budget_truncated is False
    assert b1.evaluated_candidates_count == len(cands.candidates)
    assert b1.total_rollout_calls_executed == len(cands.candidates)
    assert b1.requested_horizon_steps == 6
    assert b1.mandatory_anchor_status["no_new_dispatch"] == CandidateEvaluationStatus.EVALUATED
    assert b1.mandatory_anchor_status["nearest_feasible"] == CandidateEvaluationStatus.EVALUATED
    # Identical repeat & sibling isolation.
    for r1, r2 in zip(b1.records, b2.records):
        assert r1.candidate_id == r2.candidate_id
        assert r1.status == r2.status
        assert r1.replications[0].metrics.rollout_new_ignited_cells == r2.replications[0].metrics.rollout_new_ignited_cells
        assert r1.replications[0].metrics.rollout_travel_distance_m == pytest.approx(
            r2.replications[0].metrics.rollout_travel_distance_m
        )
        assert r1.replications[0].metrics.evaluation_horizon_steps == 6

    # Reversed candidate order still yields identical metrics per candidate_id (sibling isolation).
    cands_rev = replace(cands, candidates=tuple(reversed(cands.candidates)))
    b_rev = evaluate_candidates(ck, ds, cands_rev, config=cfg)
    m_fwd = {r.candidate_id: r.replications[0].metrics for r in b1.records}
    m_rev = {r.candidate_id: r.replications[0].metrics for r in b_rev.records}
    for cid in m_fwd:
        assert m_fwd[cid].rollout_new_ignited_cells == m_rev[cid].rollout_new_ignited_cells
        assert m_fwd[cid].rollout_capacity_consumed_units == pytest.approx(
            m_rev[cid].rollout_capacity_consumed_units
        )
        assert m_fwd[cid].rollout_travel_distance_m == pytest.approx(
            m_rev[cid].rollout_travel_distance_m
        )

    # Immutability.
    assert isinstance(b1.mandatory_anchor_status, MappingProxyType)
    assert isinstance(b1.diagnostics, MappingProxyType)
    with pytest.raises(FrozenInstanceError):
        b1.batch_complete = False  # type: ignore[misc]
    with pytest.raises(TypeError):
        b1.diagnostics["x"] = 1  # type: ignore[index]


def test_evaluate_candidates_stochastic_multiseed_and_crn_enforcement() -> None:
    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=9, cols=9, fuel_val=1.5, wind_speed=0.0, units=u, horizon_steps=14)
    ck = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0), IgnitionEvent("F2", 7, 7, 0)),
        model=StochasticNeighborBaselineSpread(0.30),
        seed=17,
        step_indexed_crn=True,
        horizon_steps=14,
    )
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=4))

    with pytest.raises(ValueError, match="require_step_indexed_crn=True"):
        evaluate_candidates(
            ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=5, require_step_indexed_crn=False)
        )

    cfg = EvaluationConfig(rollout_horizon_steps=5, rollout_seeds=(11, 22, 33), max_total_rollout_calls=20)
    batch = evaluate_candidates(ck, ds, cands, config=cfg)
    assert batch.batch_complete is True
    assert batch.spread_model_crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN"
    assert batch.total_rollout_calls_executed == len(cands.candidates) * 3
    for rec in batch.records:
        assert rec.rollout_replication_seeds == (11, 22, 33)
        assert len(rec.replications) == 3  # uncollapsed individual replications
        assert [rep.effective_crn_seed for rep in rec.replications] == [11, 22, 33]


def test_duplicate_anchors_executed_once_and_failures_isolated() -> None:
    # (a) Disconnected unit -> anchors are equal and executed only once.
    wall = {(5, c) for c in range(10)}
    u = (UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),)
    ds_w = _make_dataset(rows=10, cols=10, water_cells=wall, units=u, horizon_steps=12)
    ck_w = _capture_stage1(ds_w, (IgnitionEvent("F1", 8, 5, 0),), horizon_steps=12)
    cands_w = generate_candidate_plans(ck_w, ds_w)
    bw = evaluate_candidates(
        ck_w, ds_w, cands_w, config=EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=1)
    )
    assert bw.batch_complete is True
    assert bw.total_rollout_calls_executed == 1
    assert bw.diagnostics["duplicate_anchors_deduplicated"] is True
    assert bw.records[0].mandatory_anchor_roles == ("nearest_feasible", "no_new_dispatch")

    # (b) Tampered non-anchor candidate rejected cleanly without destroying valid siblings.
    ds = _make_dataset(rows=10, cols=10, units=u, horizon_steps=12)
    ck = _capture_stage1(ds, (IgnitionEvent("F1", 3, 4, 0),), horizon_steps=12)
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=4))
    bad_idx = next(i for i, c in enumerate(cands.candidates) if not c.is_mandatory_anchor)
    tampered = replace(cands.candidates[bad_idx], dispatch_plan=DispatchPlan())
    new_tuple = list(cands.candidates)
    new_tuple[bad_idx] = tampered
    cands_bad_non_anchor = replace(cands, candidates=tuple(new_tuple))
    b_partial = evaluate_candidates(
        ck, ds, cands_bad_non_anchor, config=EvaluationConfig(rollout_horizon_steps=4)
    )
    assert b_partial.batch_complete is False
    assert b_partial.rejected_candidates_count == 1
    assert b_partial.evaluated_candidates_count == len(cands.candidates) - 1
    bad_rec = next(r for r in b_partial.records if r.candidate_id == tampered.candidate_id)
    assert bad_rec.status == CandidateEvaluationStatus.REJECTED_INFEASIBLE
    assert bad_rec.replications == ()

    # (c) Tampered mandatory anchor fails loudly with MandatoryBaselineEvaluationError.
    anc_idx = next(
        i for i, c in enumerate(cands.candidates)
        if c.candidate_id == cands.mandatory_anchor_ids["nearest_feasible"]
    )
    bad_anc = replace(cands.candidates[anc_idx], dispatch_plan=DispatchPlan())
    new_anc_tuple = list(cands.candidates)
    new_anc_tuple[anc_idx] = bad_anc
    cands_bad_anc = replace(cands, candidates=tuple(new_anc_tuple))
    with pytest.raises(MandatoryBaselineEvaluationError) as exc_info:
        evaluate_candidates(ck, ds, cands_bad_anc, config=EvaluationConfig(rollout_horizon_steps=4))
    assert exc_info.value.anchor_role == "nearest_feasible"
    assert exc_info.value.partial_batch.batch_complete is False


# ---------------------------------------------------------------------------
# 5. Horizon semantics, early extinction, NOT_DETERMINABLE, budget & assets
# ---------------------------------------------------------------------------


def test_horizon_early_stop_indeterminate_containment_and_budget_truncation() -> None:
    u = (UnitSpec("U1", 4, 3, 10.0, 100.0, 5.0, 5.0),)
    ds = _make_dataset(rows=10, cols=10, fuel_val=2.0, wind_speed=0.0, units=u, horizon_steps=16)

    # (a) Early extinction shortens steps_executed while preserving requested horizon=8.
    ck_es = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        early_stop=True,
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=5.0)),
    )
    cands_es = generate_candidate_plans(ck_es, ds)
    b_es = evaluate_candidates(ck_es, ds, cands_es, config=EvaluationConfig(rollout_horizon_steps=8))
    assert b_es.batch_complete is True
    for r in b_es.records:
        rep = r.replications[0]
        assert rep.metrics.evaluation_horizon_steps == 8
        assert rep.outcome.steps_executed < 8
        assert rep.metrics.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON

    # (b) early_stop=False when fire extinguishes -> NOT_DETERMINABLE -> marked INCOMPLETE.
    ck_noes = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        early_stop=False,
        agent_config=AgentSystemConfig(suppression=SuppressionConfig(base_effort_threshold_units=5.0)),
    )
    cands_noes = generate_candidate_plans(ck_noes, ds)
    b_noes = evaluate_candidates(ck_noes, ds, cands_noes, config=EvaluationConfig(rollout_horizon_steps=6))
    assert b_noes.batch_complete is False
    assert b_noes.incomplete_candidates_count >= 1
    assert any(
        r.status == CandidateEvaluationStatus.INCOMPLETE
        and r.replications[0].metrics.containment_status == ContainmentStatus.NOT_DETERMINABLE
        and any("NON_RANKABLE_CONTAINMENT_STATUS" in w for w in r.warnings)
        for r in b_noes.records
    )

    # (c) Requested horizon exceeding remaining checkpoint steps rejected.
    with pytest.raises(ValueError, match="remaining steps"):
        evaluate_candidates(ck_es, ds, cands_es, config=EvaluationConfig(rollout_horizon_steps=20))

    # (d) Call-cap budget truncation skips non-anchors as NOT_EVALUATED_BUDGET.
    u2 = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0), UnitSpec("U2", 7, 7, 5.0, 100.0, 2.0, 5.0))
    ds_b = _make_dataset(rows=10, cols=10, units=u2, horizon_steps=16)
    ck_b = _capture_stage1(ds_b, (IgnitionEvent("F1", 3, 4, 0), IgnitionEvent("F2", 6, 5, 0)))
    cands_b = generate_candidate_plans(ck_b, ds_b, config=CandidateGenConfig(max_candidates=6))
    b_trunc = evaluate_candidates(
        ck_b, ds_b, cands_b, config=EvaluationConfig(rollout_horizon_steps=4, max_total_rollout_calls=3)
    )
    assert b_trunc.budget_truncated is True
    assert b_trunc.batch_complete is False
    assert b_trunc.total_rollout_calls_executed == 3
    assert b_trunc.skipped_budget_candidates_count == len(cands_b.candidates) - 3
    assert any("EVALUATION_BATCH_BUDGET_TRUNCATED" in w for w in b_trunc.warnings)

    # (e) Wall-clock budget truncation after anchors (mandatory baseline aborts if tiny budget blocks anchor).
    with pytest.raises(MandatoryBaselineEvaluationError):
        evaluate_candidates(
            ck_b, ds_b, cands_b, config=EvaluationConfig(rollout_horizon_steps=4, max_wall_time_seconds=1e-9)
        )


def test_asset_exposure_missing_synthetic_and_rejected_policies() -> None:
    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=10, cols=10, units=u, horizon_steps=12)
    ck = _capture_stage1(ds, (IgnitionEvent("F1", 3, 4, 0),), horizon_steps=12)
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=3))

    # Missing assets -> ASSET_EXPOSURE_DATA_UNAVAILABLE (never 0 exposure).
    b_none = evaluate_candidates(ck, ds, cands, assets=None, config=EvaluationConfig(rollout_horizon_steps=4))
    assert b_none.records[0].replications[0].metrics.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE
    assert b_none.records[0].replications[0].metrics.rollout_new_exposed_assets_count is None

    # Synthetic assets permitted -> ASSET_EXPOSURE_SYNTHETIC + provenance warning.
    syn_prov = _prov("eval_syn", kind=ProvenanceKind.SYNTHETIC)
    assets = AssetDataset(
        dataset_name="eval_syn_assets",
        records=(
            AssetRecord("A1", "settlement", "Synth Town", 0.85, "syn", syn_prov, row=3, col=5, buffer_m=100.0),
        ),
        provenance=syn_prov,
    )
    b_syn = evaluate_candidates(ck, ds, cands, assets=assets, config=EvaluationConfig(rollout_horizon_steps=4))
    assert b_syn.records[0].replications[0].metrics.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
    assert any("SYNTHETIC_ASSETS_USED_IN_EVALUATION" in w for w in b_syn.warnings)

    # Synthetic assets forbidden: raise=True raises DatasetValidationError.
    with pytest.raises(DatasetValidationError):
        evaluate_candidates(
            ck,
            ds,
            cands,
            assets=assets,
            config=EvaluationConfig(
                rollout_horizon_steps=4, forbid_synthetic_assets=True, raise_on_rejected_assets=True
            ),
        )

    # Synthetic assets forbidden: raise=False records ASSET_EXPOSURE_REJECTED with None metrics.
    b_rej = evaluate_candidates(
        ck,
        ds,
        cands,
        assets=assets,
        config=EvaluationConfig(
            rollout_horizon_steps=4, forbid_synthetic_assets=True, raise_on_rejected_assets=False
        ),
    )
    rep_m = b_rej.records[0].replications[0].metrics
    assert rep_m.asset_exposure_status == AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED
    assert rep_m.rollout_new_exposed_assets_count is None
    assert rep_m.asset_tier_enabled is False


# ---------------------------------------------------------------------------
# 6. Phase 7.2.3.1.1 audit defect regressions (D1-D7)
# ---------------------------------------------------------------------------


def test_d1_dataset_identity_includes_extra_layers() -> None:
    ds_base = _make_dataset(rows=8, cols=8, units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),))
    tmask_a = np.ones((8, 8), dtype=np.uint8)
    tmask_b = np.ones((8, 8), dtype=np.uint8)
    tmask_b[3, 3] = 0
    vm_a = np.ones((8, 8), dtype=bool)
    vm_b = np.ones((8, 8), dtype=bool)
    vm_b[2, 2] = False
    other_a = np.zeros((8, 8), dtype=np.float32)
    other_b = np.ones((8, 8), dtype=np.float32)

    ds_empty_1 = replace(ds_base, extra_layers={})
    ds_empty_2 = replace(ds_base, extra_layers={})
    assert compute_dataset_identity(ds_empty_1) == compute_dataset_identity(ds_empty_2)

    ds_a = replace(
        ds_base,
        extra_layers={
            "traversable_mask": Layer2D("traversable_mask", tmask_a, "bool", _prov("tm"), valid_mask=vm_a),
            "fog_density": Layer2D("fog_density", other_a, "idx", _prov("fog")),
        },
    )
    ds_a_rev = replace(
        ds_base,
        extra_layers={
            "fog_density": Layer2D("fog_density", other_a, "idx", _prov("fog")),
            "traversable_mask": Layer2D("traversable_mask", tmask_a, "bool", _prov("tm"), valid_mask=vm_a),
        },
    )
    ds_diff_tm = replace(
        ds_base,
        extra_layers={
            "traversable_mask": Layer2D("traversable_mask", tmask_b, "bool", _prov("tm"), valid_mask=vm_a),
            "fog_density": Layer2D("fog_density", other_a, "idx", _prov("fog")),
        },
    )
    ds_diff_vm = replace(
        ds_base,
        extra_layers={
            "traversable_mask": Layer2D("traversable_mask", tmask_a, "bool", _prov("tm"), valid_mask=vm_b),
            "fog_density": Layer2D("fog_density", other_a, "idx", _prov("fog")),
        },
    )
    ds_diff_other = replace(
        ds_base,
        extra_layers={
            "traversable_mask": Layer2D("traversable_mask", tmask_a, "bool", _prov("tm"), valid_mask=vm_a),
            "fog_density": Layer2D("fog_density", other_b, "idx", _prov("fog")),
        },
    )

    id_a = compute_dataset_identity(ds_a)
    assert id_a == compute_dataset_identity(ds_a_rev)
    assert id_a != compute_dataset_identity(ds_empty_1)
    assert id_a != compute_dataset_identity(ds_diff_tm)
    assert id_a != compute_dataset_identity(ds_diff_vm)
    assert id_a != compute_dataset_identity(ds_diff_other)


def test_d2_crn_allowlist_exact_type_rejects_subclasses() -> None:
    class _RogueStochastic(StochasticNeighborBaselineSpread):
        def clone_runtime(self, *, retain_history: bool = True, freeze_dynamic: bool = False):
            return _RogueStochastic(self.spread_probability_per_step)

        def propose_spread(self, current_state, environment, rng):
            n_burn = int((current_state.cell_state == int(CellState.BURNING)).sum())
            for _ in range(n_burn):
                _ = rng.random()
            return super().propose_spread(current_state, environment, rng)

    class _RoguePhysics(PhysicsInformedSpreadModel):
        def clone_runtime(self, *, retain_history: bool = True, freeze_dynamic: bool = False):
            clone = _RoguePhysics(params=self.params)
            clone._initialized = self._initialized
            return clone

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, units=u)

    # Exact classes accepted.
    ck_phys = _capture_stage1(ds, (IgnitionEvent("F1", 4, 4, 0),), model=PhysicsInformedSpreadModel())
    b_phys = evaluate_candidates(ck_phys, ds, generate_candidate_plans(ck_phys, ds), config=EvaluationConfig(rollout_horizon_steps=3))
    assert b_phys.spread_model_crn_mode == "DETERMINISTIC_PHYSICS_NO_RNG"

    ck_stoch = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0),), model=StochasticNeighborBaselineSpread(0.25), step_indexed_crn=True
    )
    b_stoch = evaluate_candidates(ck_stoch, ds, generate_candidate_plans(ck_stoch, ds), config=EvaluationConfig(rollout_horizon_steps=3))
    assert b_stoch.spread_model_crn_mode == "VERIFIED_CELLWISE_STEP_INDEXED_CRN"

    # Subclasses rejected loudly.
    ck_rs = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0),), model=_RogueStochastic(0.3), step_indexed_crn=True
    )
    with pytest.raises(TypeError, match="exact concrete type"):
        evaluate_candidates(ck_rs, ds, generate_candidate_plans(ck_rs, ds), config=EvaluationConfig(rollout_horizon_steps=3))

    ck_rp = _capture_stage1(ds, (IgnitionEvent("F1", 4, 4, 0),), model=_RoguePhysics())
    with pytest.raises(TypeError, match="exact concrete type"):
        evaluate_candidates(ck_rp, ds, generate_candidate_plans(ck_rp, ds), config=EvaluationConfig(rollout_horizon_steps=3))


def test_d3_and_d5_dataset_identity_weather_provenance_and_metadata() -> None:
    ds_base = _make_dataset(rows=8, cols=8, units=(UnitSpec("U1", 1, 1, 5.0, 100.0, 2.0, 5.0),))
    w = ds_base.weather
    assert w is not None

    ds_none = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, None))
    id_none_1 = compute_dataset_identity(ds_none)
    id_none_2 = compute_dataset_identity(ds_none)
    assert id_none_1 == id_none_2

    ds_p1 = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a", ProvenanceKind.SYNTHETIC)))
    ds_p2 = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_b", ProvenanceKind.MEASURED)))
    assert id_none_1 != compute_dataset_identity(ds_p1)
    assert compute_dataset_identity(ds_p1) != compute_dataset_identity(ds_p2)

    # D5: wind_reference_height_m, wind_height_semantics, convention_note each change identity.
    ds_wh_none = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a"), wind_reference_height_m=None))
    ds_wh_10 = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a"), wind_reference_height_m=10.0))
    ds_wh_2 = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a"), wind_reference_height_m=2.0))
    ds_sem = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a"), wind_reference_height_m=10.0, wind_height_semantics="era5_10m_u10_v10"))
    ds_note = replace(ds_base, weather=WeatherSeries(w.records, w.step_minutes, _prov("wx_a"), wind_reference_height_m=10.0, wind_height_semantics="era5_10m_u10_v10", convention_note="custom_note"))

    ids = [
        compute_dataset_identity(ds_wh_none),
        compute_dataset_identity(ds_wh_10),
        compute_dataset_identity(ds_wh_2),
        compute_dataset_identity(ds_sem),
        compute_dataset_identity(ds_note),
    ]
    assert len(set(ids)) == len(ids)


def test_d4_evaluator_rejects_mismatched_or_missing_full_checkpoint_digest() -> None:
    from unittest.mock import patch

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, units=u, horizon_steps=12)
    ck_a = _capture_stage1(ds, (IgnitionEvent("F1", 4, 4, 0),), horizon_steps=12)
    cands_a = generate_candidate_plans(ck_a, ds, config=CandidateGenConfig(max_candidates=3))
    assert cands_a.full_checkpoint_state_digest == compute_full_checkpoint_state_digest(ck_a)

    # Create checkpoint B with identical legacy checkpoint_digest but altered controller capacity.
    ck_b = copy.copy(ck_a)
    ctrl_b = ck_a.controller_snapshot.clone(retain_history=False, freeze_buffers=False)
    ctrl_b.states["U1"] = replace(ctrl_b.states["U1"], remaining_capacity_units=50.0)
    object.__setattr__(ck_b, "controller_snapshot", ctrl_b)
    assert ck_b.checkpoint_digest == ck_a.checkpoint_digest
    assert compute_full_checkpoint_state_digest(ck_b) != compute_full_checkpoint_state_digest(ck_a)

    # Must reject BEFORE any rollout executes.
    with patch("fireline.optimization.evaluator.run_simulation_from_checkpoint") as mock_run:
        with pytest.raises(ValueError, match="full_checkpoint_state_digest"):
            evaluate_candidates(ck_b, ds, cands_a, config=EvaluationConfig(rollout_horizon_steps=4))
        assert mock_run.call_count == 0

    # Missing full identity fails closed before any rollout executes.
    cands_missing = replace(cands_a, full_checkpoint_state_digest="")
    with patch("fireline.optimization.evaluator.run_simulation_from_checkpoint") as mock_run:
        with pytest.raises(ValueError, match="missing required full_checkpoint_state_digest"):
            evaluate_candidates(ck_a, ds, cands_missing, config=EvaluationConfig(rollout_horizon_steps=4))
        assert mock_run.call_count == 0

    # Evaluating A's candidates against A succeeds with both mandatory anchors.
    batch_ok = evaluate_candidates(ck_a, ds, cands_a, config=EvaluationConfig(rollout_horizon_steps=4))
    assert batch_ok.batch_complete is True
    assert batch_ok.mandatory_anchor_status["no_new_dispatch"] == CandidateEvaluationStatus.EVALUATED
    assert batch_ok.mandatory_anchor_status["nearest_feasible"] == CandidateEvaluationStatus.EVALUATED


def test_d6_failed_candidate_partial_replication_excluded_from_runtime_aggregates() -> None:
    import math
    from unittest.mock import patch

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, units=u, horizon_steps=12)
    ck = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        model=StochasticNeighborBaselineSpread(0.3),
        seed=9,
        step_indexed_crn=True,
        horizon_steps=12,
    )
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=4))
    assert len(cands.candidates) >= 3

    calls = {"n": 0}

    def _flaky(*args, **kwargs):
        calls["n"] += 1
        # Fail on 2nd replication of the 3rd candidate (non-anchor).
        if calls["n"] == 6:
            raise RuntimeError("injected replication failure")
        return run_simulation_from_checkpoint(*args, **kwargs)

    with patch("fireline.optimization.evaluator.run_simulation_from_checkpoint", side_effect=_flaky):
        batch = evaluate_candidates(
            ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1, 2))
        )

    assert batch.batch_complete is False
    assert batch.failed_candidates_count == 1
    assert batch.evaluated_candidates_count >= 2
    assert batch.total_rollout_calls_executed == 5  # 2 + 2 completed + 1 partial before 2nd threw

    d = batch.diagnostics
    committed_reps = [
        rep.wall_time_ms
        for r in batch.records
        if r.status == CandidateEvaluationStatus.EVALUATED
        for rep in r.replications
    ]
    assert d["committed_replication_timings_count"] == len(committed_reps)
    assert d["discarded_partial_replications_count"] == 1
    assert d["discarded_partial_runtime_ms"] > 0.0
    assert d["attempted_rollout_calls_executed"] == 6
    assert d["failed_rollout_calls_count"] == 1
    assert d["discarded_extraction_failed_replications_count"] == 0
    assert d["evaluated_replication_timings_count"] == len(committed_reps)
    assert d["incomplete_replication_timings_count"] == 0
    assert (
        d["attempted_rollout_calls_executed"]
        == batch.total_rollout_calls_executed + d["failed_rollout_calls_count"]
    )
    assert (
        batch.total_rollout_calls_executed
        == d["committed_replication_timings_count"]
        + d["discarded_partial_replications_count"]
        + d["discarded_extraction_failed_replications_count"]
    )
    expected_avg = math.fsum(committed_reps) / len(committed_reps)
    assert d["avg_replication_runtime_ms"] == pytest.approx(round(expected_avg, 4), abs=1e-4)

    err_rec = next(r for r in batch.records if r.status == CandidateEvaluationStatus.EVALUATION_ERROR)
    assert err_rec.replications == ()
    assert err_rec.error_type == "RuntimeError"


def test_low1_extraction_failure_and_tristate_asset_matching() -> None:
    from unittest.mock import patch
    from fireline.optimization import compute_asset_catalogue_digest

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, units=u, horizon_steps=12)
    ck = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        model=StochasticNeighborBaselineSpread(0.3),
        seed=9,
        step_indexed_crn=True,
        horizon_steps=12,
    )
    # Generate with assets=None.
    cands = generate_candidate_plans(ck, ds, assets=None, config=CandidateGenConfig(max_candidates=4))
    assert len(cands.candidates) >= 3

    # (a) Symmetric tri-state asset mismatch: None -> AssetDataset detected!
    syn_prov = _prov("mismatch_syn", kind=ProvenanceKind.SYNTHETIC)
    assets = AssetDataset(
        dataset_name="mismatch_assets",
        records=(
            AssetRecord("A1", "settlement", "Hill Town", 0.9, "syn", syn_prov, row=4, col=5, buffer_m=100.0),
        ),
        provenance=syn_prov,
    )
    b_mis = evaluate_candidates(
        ck, ds, cands, assets=assets, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1,))
    )
    assert b_mis.asset_catalogue_matches_generation is False
    assert b_mis.generation_asset_catalogue_digest is None
    assert b_mis.generation_asset_provenance_kind == "UNAVAILABLE"
    assert b_mis.decision_context.asset_catalogue_digest == compute_asset_catalogue_digest(assets)
    assert any("ASSET_CATALOGUE_DIFFERS_FROM_CANDIDATE_GENERATION" in w for w in b_mis.warnings)

    # require_matching_generation_assets=True fails closed.
    with pytest.raises(ValueError, match="ASSET_CATALOGUE_DIFFERS_FROM_CANDIDATE_GENERATION"):
        evaluate_candidates(
            ck,
            ds,
            cands,
            assets=assets,
            config=EvaluationConfig(
                rollout_horizon_steps=4, rollout_seeds=(1,), require_matching_generation_assets=True
            ),
        )

    # Matching None -> None reports True explicitly.
    b_match = evaluate_candidates(
        ck, ds, cands, assets=None, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1,))
    )
    assert b_match.asset_catalogue_matches_generation is True
    assert b_match.generation_asset_catalogue_digest is None
    assert b_match.generation_asset_provenance_kind == "UNAVAILABLE"

    # (b) Canonical asset digest detects AssetRecord.name, LayerProvenance fields, None vs "", and "|".
    p_none = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="s", units="u", source_url=None)
    p_empty = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="s", units="u", source_url="")
    p_note = LayerProvenance(
        kind=ProvenanceKind.SYNTHETIC, source_name="s", units="u", source_url=None, limitations="changed"
    )
    p_pipe_a = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="a|b", units="c")
    p_pipe_b = LayerProvenance(kind=ProvenanceKind.SYNTHETIC, source_name="a", units="b|c")
    a_base = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name A", 0.5, "src", p_none, row=1, col=1),), p_none
    )
    a_name = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name B", 0.5, "src", p_none, row=1, col=1),), p_none
    )
    a_empty = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name A", 0.5, "src", p_empty, row=1, col=1),), p_empty
    )
    a_note = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name A", 0.5, "src", p_note, row=1, col=1),), p_note
    )
    a_pa = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name A", 0.5, "src", p_pipe_a, row=1, col=1),), p_pipe_a
    )
    a_pb = AssetDataset(
        "cat", (AssetRecord("A1", "settlement", "Name A", 0.5, "src", p_pipe_b, row=1, col=1),), p_pipe_b
    )
    digs = [compute_asset_catalogue_digest(x) for x in (a_base, a_name, a_empty, a_note, a_pa, a_pb)]
    assert len(set(digs)) == len(digs)

    # (c) LOW-1: post-rollout metric extraction failure preserves call conservation.
    from fireline.optimization.objectives import extract_rollout_metrics as _real_extract

    calls = {"e": 0}

    def _flaky_extract(*args, **kwargs):
        calls["e"] += 1
        if calls["e"] == 6:
            raise RuntimeError("injected extraction failure")
        return _real_extract(*args, **kwargs)

    with patch("fireline.optimization.evaluator.extract_rollout_metrics", side_effect=_flaky_extract):
        b_ext = evaluate_candidates(
            ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1, 2))
        )
    d = b_ext.diagnostics
    assert b_ext.total_rollout_calls_executed == 6  # rollout returned before extraction threw
    assert d["attempted_rollout_calls_executed"] == 6
    assert d["failed_rollout_calls_count"] == 0
    assert d["discarded_partial_replications_count"] == 1
    assert d["discarded_extraction_failed_replications_count"] == 1
    assert (
        b_ext.total_rollout_calls_executed
        == d["committed_replication_timings_count"]
        + d["discarded_partial_replications_count"]
        + d["discarded_extraction_failed_replications_count"]
    )
    assert d["failed_replication_runtime_ms"] >= 0.0


def test_low1_record_construction_failure_after_rollout_conserves_runtime_accounting() -> None:
    """Injecting ReplicationEvaluationRecord failure after rollout must not double-count."""
    from unittest.mock import patch
    from fireline.optimization.contracts import ReplicationEvaluationRecord as _RealRepRecord

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0),)
    ds = _make_dataset(rows=8, cols=8, units=u, horizon_steps=12)
    ck = _capture_stage1(
        ds,
        (IgnitionEvent("F1", 4, 4, 0),),
        model=StochasticNeighborBaselineSpread(0.3),
        seed=9,
        step_indexed_crn=True,
        horizon_steps=12,
    )
    cands = generate_candidate_plans(ck, ds, config=CandidateGenConfig(max_candidates=4))
    assert len(cands.candidates) >= 3

    # Deterministic fake clock so exact ms conservation can be asserted without jitter.
    clock_state = {"t": 100.0}

    def _fake_perf_counter() -> float:
        clock_state["t"] += 0.01  # +10 ms per call
        return clock_state["t"]

    calls = {"rec": 0}

    def _flaky_rep_record(*args, **kwargs):
        calls["rec"] += 1
        # Fail on 2nd replication of the 3rd candidate (call #6), after rollout + extraction succeeded.
        if calls["rec"] == 6:
            raise ValueError("injected ReplicationEvaluationRecord construction failure")
        return _RealRepRecord(*args, **kwargs)

    with (
        patch("fireline.optimization.evaluator.time.perf_counter", side_effect=_fake_perf_counter),
        patch("fireline.optimization.evaluator.ReplicationEvaluationRecord", side_effect=_flaky_rep_record),
    ):
        b_rec_fail = evaluate_candidates(
            ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1, 2))
        )

    assert b_rec_fail.batch_complete is False
    assert b_rec_fail.failed_candidates_count == 1
    assert b_rec_fail.evaluated_candidates_count >= 2
    assert b_rec_fail.total_rollout_calls_executed == 6  # all 6 rollouts ran before record failure
    d = b_rec_fail.diagnostics
    assert d["attempted_rollout_calls_executed"] == 6
    assert d["failed_rollout_calls_count"] == 0
    assert d["discarded_extraction_failed_replications_count"] == 1
    assert d["discarded_partial_replications_count"] == 1  # ONLY rep 1 of cand 3, NOT rep 2!
    assert (
        b_rec_fail.total_rollout_calls_executed
        == d["committed_replication_timings_count"]
        + d["discarded_partial_replications_count"]
        + d["discarded_extraction_failed_replications_count"]
    )
    # Exact runtime-ms non-double-counting check with deterministic clock:
    # Succeeded rep 1 had 2 perf_counter calls (rep_t0, rep_ms => 10 ms).
    # Failed rep 2 had 3 perf_counter calls (rep_t0, rep_ms, fail_ms => 20 ms),
    # and is NOT also added to discarded_partial_runtime_ms.
    assert d["discarded_partial_runtime_ms"] == pytest.approx(10.0, abs=1e-9)
    assert d["failed_replication_runtime_ms"] == pytest.approx(20.0, abs=1e-9)
    committed_reps = [
        rep.wall_time_ms
        for r in b_rec_fail.records
        if r.status == CandidateEvaluationStatus.EVALUATED
        for rep in r.replications
    ]
    assert len(committed_reps) == d["committed_replication_timings_count"]
    assert d["incomplete_replication_timings_count"] == 0

    # Also verify failure on 1st replication of 3rd candidate leaves discarded_partial_replications_count == 0.
    calls_first = {"rec": 0}

    def _flaky_first_rep(*args, **kwargs):
        calls_first["rec"] += 1
        if calls_first["rec"] == 5:
            raise ValueError("injected first-replication record failure")
        return _RealRepRecord(*args, **kwargs)

    with (
        patch("fireline.optimization.evaluator.time.perf_counter", side_effect=_fake_perf_counter),
        patch("fireline.optimization.evaluator.ReplicationEvaluationRecord", side_effect=_flaky_first_rep),
    ):
        b_first_fail = evaluate_candidates(
            ck, ds, cands, config=EvaluationConfig(rollout_horizon_steps=4, rollout_seeds=(1, 2))
        )
    d2 = b_first_fail.diagnostics
    assert b_first_fail.total_rollout_calls_executed == 5
    assert d2["discarded_extraction_failed_replications_count"] == 1
    assert d2["discarded_partial_replications_count"] == 0
    assert d2["discarded_partial_runtime_ms"] == 0.0
    assert d2["failed_replication_runtime_ms"] == pytest.approx(20.0, abs=1e-9)
    assert (
        b_first_fail.total_rollout_calls_executed
        == d2["committed_replication_timings_count"]
        + d2["discarded_partial_replications_count"]
        + d2["discarded_extraction_failed_replications_count"]
    )


def test_d7_wind_history_normalization_preserves_global_tuple_list_distinction() -> None:
    import hashlib
    from fireline.optimization._identity import _feed_canonical

    u = (UnitSpec("U1", 2, 2, 5.0, 100.0, 2.0, 5.0), UnitSpec("U2", 0, 7, 1.0, 100.0, 2.0, 5.0))
    ds = _make_dataset(rows=8, cols=8, fuel_val=3.0, units=u, horizon_steps=12)
    ck = _capture_stage1(
        ds, (IgnitionEvent("F1", 4, 4, 0), IgnitionEvent("F2", 7, 7, 0)), at_step=1, horizon_steps=12
    )
    assert isinstance(ck.spread_model_snapshot._wind_history, tuple)
    assert len(ck.spread_model_snapshot._wind_history) >= 1

    ck_unfrozen = copy.copy(ck)
    sm_unfrozen = ck.spread_model_snapshot.clone_runtime(retain_history=True, freeze_dynamic=False)
    assert isinstance(sm_unfrozen._wind_history, list)
    object.__setattr__(ck_unfrozen, "spread_model_snapshot", sm_unfrozen)

    assert compute_full_checkpoint_state_digest(ck) == compute_full_checkpoint_state_digest(ck_unfrozen)

    # Global tuple vs list distinction remains preserved outside _wind_history.
    ht = hashlib.sha256()
    hl = hashlib.sha256()
    _feed_canonical(ht, (1, 2))
    _feed_canonical(hl, [1, 2])
    assert ht.digest() != hl.digest()

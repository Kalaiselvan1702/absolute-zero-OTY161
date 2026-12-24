"""Phase 9 Workstream F regression tests for O(H) incremental checkpoint freezing & parity."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pytest

from fireline import (
    CheckpointBoundary,
    HoldIdleDispatchPolicy,
    NearestFeasibleDispatchPolicy,
    PhysicsInformedSpreadModel,
    SimulationConfig,
    StochasticNeighborBaselineSpread,
    advance_checkpoint_one_step,
    capture_simulation_checkpoint,
    continue_simulation_from_checkpoint,
    run_simulation,
)
from fireline.agents.events import AgentEvent, AgentEventType
from fireline.api.catalogue import AuthoritativeCatalogue
from fireline.contracts.weather import (
    WeatherStep,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)
from fireline.contracts.weather_continuity import (
    ForecastWeatherRecord,
    WeatherContinuationPolicy,
    WeatherTimeline,
)
from fireline.data.weather_continuity import weather_timeline_from_dataset
from fireline.simulation.checkpoint import (
    freeze_event,
    freeze_snapshot,
)
from fireline.simulation.events import (
    SimulationEvent,
    SimulationEventType,
    SimulationSnapshot,
)


def _extended_forecast_timeline(ds, horizon_steps: int) -> WeatherTimeline:
    base_tl = weather_timeline_from_dataset(
        ds, policy=WeatherContinuationPolicy.CONTINUE_FORECAST
    )
    last_obs = base_tl.observed[-1].weather_step
    spd = float(last_obs.wind_speed_m_s)
    wdir = float(last_obs.wind_direction_from_deg)
    fc = [
        ForecastWeatherRecord(
            weather_step=WeatherStep(
                step=s,
                elapsed_minutes=s * 10,
                temperature_c=27.0,
                relative_humidity_pct=34.0,
                wind_speed_m_s=spd,
                wind_direction_from_deg=wdir,
                wind_direction_to_deg=wind_from_deg_to_to_deg(wdir % 360.0),
                wind_grid_vector=wind_from_deg_to_grid_vector(wdir % 360.0),
                precipitation_mm_per_10min=0.0,
                provenance="TEST_FORECAST_FEED",
            ),
            forecast_id=f"test_fc_{s}",
            issue_step=0,
            valid_step=s,
            source="test_forecast",
            uncertainty_note="TEST_FORECAST",
        )
        for s in range(len(base_tl.observed), horizon_steps)
    ]
    return base_tl.with_forecasts(tuple(fc))


def test_freeze_event_and_snapshot_idempotent_for_nested_immutable() -> None:
    arr = np.array([1, 2], dtype=np.uint8)
    arr.setflags(write=False)
    ev = SimulationEvent(
        event_type=SimulationEventType.CELL_IGNITED,
        step=1,
        elapsed_minutes=10,
        row=3,
        col=4,
        event_id="cell:3,4",
        metadata={"nested": {"a": [1, (2, 3)]}, "tags": {"x", "y"}, "arr": arr},
    )
    frozen_1 = freeze_event(ev)
    assert isinstance(frozen_1.metadata, MappingProxyType)
    assert isinstance(frozen_1.metadata["nested"], MappingProxyType)
    assert isinstance(frozen_1.metadata["nested"]["a"], tuple)
    assert isinstance(frozen_1.metadata["tags"], frozenset)

    # Re-freezing an already deeply frozen event must be an O(1) identity no-op.
    frozen_2 = freeze_event(frozen_1)
    assert frozen_2 is frozen_1

    grid = np.zeros((4, 4), dtype=np.uint8)
    grid.setflags(write=False)
    snap = SimulationSnapshot(
        simulation_id="sim_test",
        step=1,
        elapsed_minutes=10,
        cell_state=grid,
        burning_count=0,
        burned_count=0,
        unburned_count=16,
        non_burnable_count=0,
        fuel_consumed_mass_kg=0.0,
        fuel_consumed_mass_tonnes=0.0,
        fuel_remaining_mass_kg=100.0,
        fuel_remaining_mass_tonnes=0.1,
        mean_burnable_fuel_remaining_kg_m2=1.0,
        simulated_burned_area_ha=0.0,
        active_ignition_count=0,
        unit_snapshots=({"unit_id": "U1", "assigned_target": {"fire_cell": (1, 2)}},),
    )
    snap_1 = freeze_snapshot(snap)
    assert isinstance(snap_1.unit_snapshots[0], MappingProxyType)
    assert isinstance(snap_1.unit_snapshots[0]["assigned_target"], MappingProxyType)
    snap_2 = freeze_snapshot(snap_1)
    assert snap_2 is snap_1


def test_direct_replace_checkpoint_still_validates_and_freezes() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds = cat.get_dataset(spec.dataset_id)
    cp0 = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(seed=20261219, horizon_steps=12),
        spread_model=spec.make_spread_model(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )
    mutable_ev = AgentEvent(
        event_type=AgentEventType.ASSIGNMENT_CREATED,
        step=0,
        elapsed_minutes=0.0,
        unit_id="U1",
        metadata={"mutable_nested": {"k": [1, 2]}},
    )
    rebuilt = replace(cp0, agent_events=cp0.agent_events + (mutable_ev,), checkpoint_digest="")
    assert isinstance(rebuilt.agent_events[-1].metadata, MappingProxyType)
    assert isinstance(rebuilt.agent_events[-1].metadata["mutable_nested"], MappingProxyType)
    with pytest.raises(TypeError):
        rebuilt.agent_events[-1].metadata["tamper"] = 1  # type: ignore[index]


def test_incremental_checkpoint_structural_sharing_and_linear_freeze_count() -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds = cat.get_dataset(spec.dataset_id)
    horizon = 36
    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=spec.make_sim_config(seed=20261219, horizon_steps=horizon),
        spread_model=spec.make_spread_model(),
        dispatch_policy=HoldIdleDispatchPolicy(),
        enable_agents=True,
        retain_history=True,
        **spec.engine_kwargs(),
    )

    checkpoints = [cp]
    with patch(
        "fireline.simulation.engine.freeze_event", wraps=freeze_event
    ) as eng_freeze_spy, patch(
        "fireline.simulation.checkpoint.freeze_event", wraps=freeze_event
    ) as ckpt_freeze_spy:
        while not cp.completed and cp.next_step_index < horizon:
            pol = (
                HoldIdleDispatchPolicy()
                if cp.next_step_index < spec.checkpoint_step
                else NearestFeasibleDispatchPolicy()
            )
            cp = advance_checkpoint_one_step(cp, ds, override_dispatch_policy=pol)
            checkpoints.append(cp)

    # Structural sharing: prefixes share exact frozen event & snapshot object identities.
    first_sim_ev = checkpoints[0].simulation_events[0]
    first_snap = checkpoints[0].snapshots[0]
    first_ag_ckpt = next(ck for ck in checkpoints if ck.agent_events)
    first_ag_ev = first_ag_ckpt.agent_events[0]
    for ck in checkpoints[1:]:
        assert ck.simulation_events[0] is first_sim_ev
        assert ck.snapshots[0] is first_snap
        assert isinstance(ck.simulation_events[-1].metadata, MappingProxyType)
        if ck.agent_events:
            assert ck.agent_events[0] is first_ag_ev
            assert isinstance(ck.agent_events[-1].metadata, MappingProxyType)
            assert ck.controller_snapshot is not None
            assert ck.controller_snapshot.events == ck.agent_events

    # O(H) freeze calls: total freeze_event calls must be <= 4x final event count (not O(H^2)).
    total_events = len(cp.simulation_events) + len(cp.agent_events)
    total_freeze_calls = eng_freeze_spy.call_count + ckpt_freeze_spy.call_count
    assert cp.next_step_index == horizon
    assert total_events > 200
    assert total_freeze_calls <= 4 * total_events


@pytest.mark.parametrize("horizon_steps,use_crn", [(72, False), (24, True), (144, False)])
def test_split_run_parity_preserved_for_deterministic_and_crn(
    horizon_steps: int, use_crn: bool
) -> None:
    cat = AuthoritativeCatalogue()
    cat.ensure_loaded()
    spec = cat.get_scenario_spec("RESOURCE_CONTAINMENT")
    ds = cat.get_dataset(spec.dataset_id)
    tl = _extended_forecast_timeline(ds, horizon_steps) if horizon_steps > 72 else None

    spread_factory = (
        (lambda: StochasticNeighborBaselineSpread(spread_probability_per_step=0.2))
        if use_crn
        else spec.make_spread_model
    )
    cfg = replace(
        spec.make_sim_config(seed=20261219, horizon_steps=horizon_steps),
        max_operational_horizon_steps=288,
    )

    direct = run_simulation(
        ds,
        config=cfg,
        spread_model=spread_factory(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        enable_agents=True,
        step_indexed_crn=use_crn,
        weather_timeline=tl,
        **spec.engine_kwargs(),
    )

    cp = capture_simulation_checkpoint(
        ds,
        at_step=0,
        boundary=CheckpointBoundary.POST_STEP,
        config=cfg,
        spread_model=spread_factory(),
        dispatch_policy=NearestFeasibleDispatchPolicy(),
        enable_agents=True,
        step_indexed_crn=use_crn,
        retain_history=True,
        weather_timeline=tl,
        **spec.engine_kwargs(),
    )
    while not cp.completed and cp.next_step_index < horizon_steps:
        cp = advance_checkpoint_one_step(
            cp,
            ds,
            override_dispatch_policy=NearestFeasibleDispatchPolicy(),
            weather_timeline=tl,
        )
    resumed = continue_simulation_from_checkpoint(cp, ds, weather_timeline=tl)

    assert cp.checkpoint_digest != ""
    assert np.array_equal(direct.final_state.cell_state, resumed.final_state.cell_state)
    assert np.allclose(direct.final_state.fuel_consumed, resumed.final_state.fuel_consumed)
    assert len(direct.events) == len(resumed.events)
    assert len(direct.agent_events) == len(resumed.agent_events)
    assert len(direct.snapshots) == len(resumed.snapshots)
    assert [e.to_dict() for e in direct.events] == [e.to_dict() for e in resumed.events]
    assert [e.to_dict() for e in direct.agent_events] == [
        e.to_dict() for e in resumed.agent_events
    ]
    assert isinstance(resumed.events[0].metadata, dict)
    if resumed.agent_events:
        assert isinstance(resumed.agent_events[0].metadata, dict)
    assert isinstance(resumed.snapshots[0].unit_snapshots[0], dict)

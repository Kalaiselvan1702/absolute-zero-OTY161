"""Phase 6 tests: Agent contracts, state machine, and validation guards."""
from __future__ import annotations

import pytest

from fireline import (
    AgentRuntimeState,
    GridSpec,
    InvalidAgentTransitionError,
    LEGAL_AGENT_TRANSITIONS,
    MovementConstraints,
    UnitSpec,
    UnitStatus,
    initialize_agent_states,
    is_legal_agent_transition,
    validate_agent_transition,
)


def _sample_unit(
    unit_id: str = "U_TEST",
    row: int = 2,
    col: int = 3,
    **kwargs,
) -> UnitSpec:
    defaults = dict(
        travel_speed_m_s=3.5,
        suppression_capacity_units=80.0,
        suppression_rate_units_per_min=2.0,
        cooldown_minutes=20.0,
        initial_status=UnitStatus.AVAILABLE,
    )
    defaults.update(kwargs)
    return UnitSpec(unit_id=unit_id, row=row, col=col, **defaults)


def test_agent_state_machine_legal_and_illegal_transitions() -> None:
    expected = {
        UnitStatus.AVAILABLE: {UnitStatus.AVAILABLE, UnitStatus.DISPATCHED, UnitStatus.UNAVAILABLE},
        UnitStatus.DISPATCHED: {
            UnitStatus.DISPATCHED,
            UnitStatus.MOVING,
            UnitStatus.AVAILABLE,
            UnitStatus.UNAVAILABLE,
        },
        UnitStatus.MOVING: {
            UnitStatus.MOVING,
            UnitStatus.SUPPRESSING,
            UnitStatus.AVAILABLE,
            UnitStatus.UNAVAILABLE,
        },
        UnitStatus.SUPPRESSING: {
            UnitStatus.SUPPRESSING,
            UnitStatus.COOLDOWN,
            UnitStatus.AVAILABLE,
            UnitStatus.UNAVAILABLE,
        },
        UnitStatus.COOLDOWN: {UnitStatus.COOLDOWN, UnitStatus.AVAILABLE, UnitStatus.UNAVAILABLE},
        UnitStatus.UNAVAILABLE: {UnitStatus.UNAVAILABLE},
    }
    assert {k: set(v) for k, v in LEGAL_AGENT_TRANSITIONS.items()} == expected

    for src in UnitStatus:
        for dst in UnitStatus:
            assert is_legal_agent_transition(src, dst) == (dst in expected[src])

    # Explicit illegal transitions raise InvalidAgentTransitionError
    illegal_pairs = [
        (UnitStatus.AVAILABLE, UnitStatus.SUPPRESSING),
        (UnitStatus.MOVING, UnitStatus.DISPATCHED),
        (UnitStatus.COOLDOWN, UnitStatus.DISPATCHED),
        (UnitStatus.COOLDOWN, UnitStatus.SUPPRESSING),
        (UnitStatus.UNAVAILABLE, UnitStatus.AVAILABLE),
        (UnitStatus.UNAVAILABLE, UnitStatus.DISPATCHED),
    ]
    for src, dst in illegal_pairs:
        with pytest.raises(InvalidAgentTransitionError):
            validate_agent_transition("U01", src, dst)


def test_unit_spec_and_runtime_state_validations() -> None:
    grid = GridSpec(rows=10, cols=10, cell_size_m=100.0, transform=(100.0, 0.0, 0.0, 0.0, -100.0, 1000.0))

    # Invalid speed, capacity, rate, cooldown, effectiveness, slope
    with pytest.raises(ValueError):
        _sample_unit(travel_speed_m_s=0.0)
    with pytest.raises(ValueError):
        _sample_unit(suppression_capacity_units=-5.0)
    with pytest.raises(ValueError):
        _sample_unit(suppression_rate_units_per_min=0.0)
    with pytest.raises(ValueError):
        _sample_unit(cooldown_minutes=-1.0)
    with pytest.raises(ValueError):
        _sample_unit(suppression_effectiveness=0.0)
    with pytest.raises(ValueError):
        _sample_unit(suppression_effectiveness=2.5)
    with pytest.raises(ValueError):
        _sample_unit(max_traversable_slope_deg=0.0)

    # Duplicate unit IDs rejected
    with pytest.raises(ValueError, match="Duplicate"):
        initialize_agent_states([_sample_unit("U1", 1, 1), _sample_unit("U1", 2, 2)], grid)

    # Out-of-grid position rejected
    with pytest.raises(ValueError, match="outside grid bounds"):
        initialize_agent_states([_sample_unit("U_OOB", 10, 5)], grid)

    # Same initial cell occupancy rejected by default
    with pytest.raises(ValueError, match="same initial cell"):
        initialize_agent_states([_sample_unit("U1", 2, 2), _sample_unit("U2", 2, 2)], grid)

    # Remaining capacity > total capacity & remaining cooldown > cooldown duration rejected
    spec = _sample_unit("U_OK", 2, 2)
    with pytest.raises(ValueError, match="remaining_capacity_units"):
        AgentRuntimeState(
            unit_id=spec.unit_id,
            spec=spec,
            row=2,
            col=2,
            travel_speed_m_s=spec.travel_speed_m_s,
            movement_constraints=MovementConstraints(),
            total_capacity_units=50.0,
            remaining_capacity_units=60.0,
            suppression_rate_units_per_min=2.0,
            suppression_effectiveness=1.0,
            cooldown_duration_minutes=20.0,
            remaining_cooldown_minutes=0.0,
            status=UnitStatus.AVAILABLE,
        )
    with pytest.raises(ValueError, match="remaining_cooldown_minutes"):
        AgentRuntimeState(
            unit_id=spec.unit_id,
            spec=spec,
            row=2,
            col=2,
            travel_speed_m_s=spec.travel_speed_m_s,
            movement_constraints=MovementConstraints(),
            total_capacity_units=50.0,
            remaining_capacity_units=50.0,
            suppression_rate_units_per_min=2.0,
            suppression_effectiveness=1.0,
            cooldown_duration_minutes=20.0,
            remaining_cooldown_minutes=25.0,
            status=UnitStatus.COOLDOWN,
        )
    assert spec.operating_profile_provenance == "SYNTHETIC_DEFAULT_DEMO_PROFILE"

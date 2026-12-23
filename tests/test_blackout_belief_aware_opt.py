"""Offline unit tests for the Phase 3 non-mutating belief-aware advisory adapter."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fireline.optimization.belief_aware import (
    BELIEF_AWARE_ADVISORY_VERSION,
    EXPERIMENTAL_PARTICLE_LABEL,
    BeliefAwareAdvisoryError,
    BeliefAwareDecisionConfig,
    build_belief_input,
    compute_belief_aware_advisory,
    compute_burnable_mask_sha256,
    parse_blackout_units,
)
from fireline.prediction.blackout_forecast import (
    CUMULATIVE_AFFECTED_DERIVATION,
    FUTURE_ACTIVE_BURNING_STATUS,
)


def _make_synthetic_forecast_slice(scenario_id: str = "CAL01", step: int = 18, side: int = 8) -> pd.DataFrame:
    rows = []
    idx = 0
    for r in range(side):
        for c in range(side):
            burnable = 0 if (r == 0 and c < 2) else 1
            p_burn = 0.0 if not burnable else (0.35 if (r == 4 and c == 4) else 0.03)
            p_anb = 0.0 if not burnable else 0.05
            p_aff = p_burn + p_anb
            p_unaff = 1.0 - p_aff
            p30 = 0.0 if not burnable else (0.28 if (r == 4 and c == 5) else 0.02)
            p60 = 0.0 if not burnable else min(1.0, p30 + 0.08)
            rows.append({
                "scenario_id": scenario_id,
                "checkpoint_step": step,
                "cell_id": f"C{idx:04d}",
                "row": r,
                "col": c,
                "burnable": burnable,
                "p_unaffected_now": p_unaff,
                "p_affected_not_burning_now": p_anb,
                "p_burning_now": p_burn,
                "p_affected_now": p_aff,
                "p_new_affected_30m": p30,
                "p_new_affected_60m": p60,
                "p_cumulative_affected_30m": min(1.0, p_aff + p30),
                "p_cumulative_affected_60m": min(1.0, p_aff + p60),
                "cumulative_affected_derivation": CUMULATIVE_AFFECTED_DERIVATION,
                "p_burning_plus_30m": np.nan,
                "p_burning_plus_60m": np.nan,
                "future_active_burning_status": FUTURE_ACTIVE_BURNING_STATUS,
                "predictive_entropy_now": 0.25 if burnable else 0.0,
                "uncertainty_type": "PREDICTIVE_SHANNON_ENTROPY_NATS_NOT_EPISTEMIC",
                "thermal_source_count": 2 if (r == 4 and c in (4, 5)) else 0,
                "thermal_observation_age_steps": 1.0 if (r == 4 and c in (4, 5)) else np.nan,
                "thermal_conflict_score": 0.05 if (r == 4 and c == 4) else np.nan,
                "weather_station_count": 4,
                "weather_observation_age_steps": 0.0,
                "model_version": "blackout_forecast_logreg_v1",
                "calibration_version": "none_raw_proper_score",
                "feature_schema_version": "blackout_current_state_features_v1",
                "replay_provenance_id": "prov-abc",
                "readiness_status": "LOW_CONFIDENCE",
            })
            idx += 1
    return pd.DataFrame(rows)


def test_advisory_non_mutating_constraints_and_determinism():
    df = _make_synthetic_forecast_slice("CAL01", 18, side=8)
    mask_sha = compute_burnable_mask_sha256(df)
    bi = build_belief_input(
        df,
        expected_scenario_id="CAL01",
        expected_checkpoint_step=18,
        expected_grid_rows=8,
        expected_grid_cols=8,
        expected_burnable_mask_sha256=mask_sha,
    )
    units_df = pd.DataFrame([
        {"unit_id": "U1", "start_cell": "C0002", "speed_m_per_min": 80, "capacity_cells": 6, "cooldown_min": 20},
        {"unit_id": "U2", "start_cell": "C0063", "speed_m_per_min": 90, "capacity_cells": 8, "cooldown_min": 30},
    ])
    units = parse_blackout_units(units_df, df[["cell_id", "row", "col"]])
    cfg = BeliefAwareDecisionConfig(max_travel_minutes=20.0, n_experimental_particles=32, seed=7)

    r1 = compute_belief_aware_advisory(bi, units, config=cfg)
    r2 = compute_belief_aware_advisory(bi, units, config=cfg)
    assert r1.schema_version == BELIEF_AWARE_ADVISORY_VERSION
    assert r1.advisory_only is True
    assert r1.mutates_simulation_state is False
    assert r1.mutates_phase7_3_dispatch is False
    assert r1.experimental_particle_summary["label"] == EXPERIMENTAL_PARTICLE_LABEL
    assert r1.comparison == r2.comparison
    assert r1.experimental_particle_summary == r2.experimental_particle_summary
    # Non-burnable cells (C0000, C0001) must never be assigned.
    for a in (*r1.baseline_assignments, *r1.belief_aware_assignments):
        assert a.target_cell not in {"C0000", "C0001"}


def test_advisory_fails_closed_on_mismatches_and_future_forecast():
    df = _make_synthetic_forecast_slice("BLIND01", 30, side=8)
    with pytest.raises(BeliefAwareAdvisoryError, match="Scenario mismatch"):
        build_belief_input(df, expected_scenario_id="CAL01", expected_checkpoint_step=30, expected_grid_rows=8, expected_grid_cols=8)
    with pytest.raises(BeliefAwareAdvisoryError, match="Future forecast rejected"):
        build_belief_input(df, expected_scenario_id="BLIND01", expected_checkpoint_step=30, expected_grid_rows=8, expected_grid_cols=8, max_allowed_checkpoint_step=18)
    with pytest.raises(BeliefAwareAdvisoryError, match="Burnable mask SHA-256 mismatch"):
        build_belief_input(df, expected_scenario_id="BLIND01", expected_checkpoint_step=30, expected_grid_rows=8, expected_grid_cols=8, expected_burnable_mask_sha256="deadbeef")
    leaked = df.copy()
    leaked["burning_now"] = 0
    with pytest.raises(BeliefAwareAdvisoryError, match="Truth columns forbidden"):
        build_belief_input(leaked, expected_scenario_id="BLIND01", expected_checkpoint_step=30, expected_grid_rows=8, expected_grid_cols=8)

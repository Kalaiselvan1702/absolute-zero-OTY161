"""Phase 4.2 audit tests for slope-factor mathematical consistency and parameter provenance."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    DEFAULT_SENSITIVITY_PARAMETERS,
    PARAMETER_PROVENANCE_CATALOG,
    ParameterProvenanceKind,
    PhysicsInputMode,
    PhysicsSpreadParameters,
    build_scenario_c_planar_slope,
    compute_slope_factor,
    evaluate_neighbor_links,
)


def test_noble_transform_identity_vs_reduced_order_tangent_heuristic() -> None:
    """Verify exact discrepancy between Noble et al. (1980) and Option B tangent heuristic."""
    small_angle_noble_coeff = 0.069 * (180.0 / math.pi)
    assert small_angle_noble_coeff == pytest.approx(3.95340878, abs=1e-7)
    assert small_angle_noble_coeff > 3.533

    params = PhysicsSpreadParameters()
    for deg in (0.0, 5.0, 10.0, 15.0, 20.0):
        s = math.tan(math.radians(deg))
        noble_deg = math.exp(0.069 * deg)
        noble_grad = math.exp(0.069 * (180.0 / math.pi) * math.atan(s))
        assert noble_deg == pytest.approx(noble_grad, rel=1e-12)

        f_impl = float(compute_slope_factor(s, params))
        f_option_b = math.exp(3.533 * s)
        assert f_impl == pytest.approx(f_option_b, rel=1e-12)
        if deg > 0.0:
            # Implemented tangent-gradient heuristic is intentionally slightly below Noble at 5..20 deg.
            assert f_impl < noble_deg


@pytest.mark.parametrize("angle_deg", [0.0, 5.0, 10.0, 15.0, 20.0])
def test_directional_slope_factor_angles_and_asymmetry(angle_deg: float) -> None:
    """Verify Option B exact values for positive (uphill) and negative (downhill) slopes."""
    params = PhysicsSpreadParameters()
    s_pos = math.tan(math.radians(angle_deg))
    s_neg = -s_pos

    f_up = float(compute_slope_factor(s_pos, params))
    f_down = float(compute_slope_factor(s_neg, params))

    if angle_deg == 0.0:
        assert f_up == pytest.approx(1.0, abs=1e-12)
        assert f_down == pytest.approx(1.0, abs=1e-12)
    else:
        expected_up = math.exp(3.533 * s_pos)
        expected_down = math.exp(-1.20 * s_pos)
        assert f_up == pytest.approx(expected_up, rel=1e-12)
        assert f_down == pytest.approx(expected_down, rel=1e-12)
        assert f_up > 1.0 > f_down
        # Uphill amplification outweighs downhill attenuation at identical steepness.
        assert (f_up - 1.0) > (1.0 - f_down)


def test_slope_factor_monotonicity_bounds_and_gradient_clip() -> None:
    """Verify zero neutrality, strict monotonicity, factor clamps, and gradient cap."""
    params = PhysicsSpreadParameters()
    angles = np.array([-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0])
    grads = np.tan(np.radians(angles))
    factors = compute_slope_factor(grads, params)

    assert factors[4] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(factors) > 0.0)
    assert np.all(factors >= params.slope_factor_bounds[0])
    assert np.all(factors <= params.slope_factor_bounds[1])

    # Upper clamp = 6.0 triggers above atan(ln(6) / 3.533) ~= 26.893 deg
    steep_up = compute_slope_factor(np.tan(np.radians([30.0, 45.0, 60.0])), params)
    assert np.allclose(steep_up, 6.0, atol=1e-12)

    # Lower clamp = 0.25 triggers below -atan(ln(4) / 1.20) ~= -49.12 deg
    steep_down = compute_slope_factor(np.tan(np.radians([-55.0, -60.0])), params)
    assert np.allclose(steep_down, 0.25, atol=1e-12)

    # Verify max_abs_directional_slope (1.732) clips gradients before exponentiation
    wide_bounds = PhysicsSpreadParameters(slope_factor_bounds=(0.01, 1000.0))
    f_at_cap = float(compute_slope_factor(1.732, wide_bounds))
    f_beyond_cap = float(compute_slope_factor(3.5, wide_bounds))
    assert f_at_cap == pytest.approx(math.exp(3.533 * 1.732), rel=1e-12)
    assert f_beyond_cap == pytest.approx(f_at_cap, rel=1e-12)

    f_neg_cap = float(compute_slope_factor(-1.732, wide_bounds))
    f_neg_beyond = float(compute_slope_factor(-3.5, wide_bounds))
    assert f_neg_cap == pytest.approx(math.exp(-1.20 * 1.732), rel=1e-12)
    assert f_neg_beyond == pytest.approx(f_neg_cap, rel=1e-12)


def test_planar_slope_grid_links_across_0_to_20_degrees() -> None:
    """Confirm South-facing planar slopes yield consistent uphill/cross/downhill grid ROS."""
    params = PhysicsSpreadParameters()
    prev_up_ros = -1.0
    prev_down_ros = float("inf")
    flat_ros_ref: float | None = None

    for deg in (0.0, 5.0, 10.0, 15.0, 20.0):
        ds = build_scenario_c_planar_slope(slope_deg=deg, downslope_aspect_deg=180.0)
        links = {
            l.direction: l
            for l in evaluate_neighbor_links(
                ds, 12, 12, params=params, input_mode=PhysicsInputMode.SYNTHETIC_DEVELOPMENT
            )
        }
        assert links["E"].f_slope == pytest.approx(1.0, abs=1e-6)
        assert links["W"].f_slope == pytest.approx(1.0, abs=1e-6)
        if flat_ros_ref is None:
            flat_ros_ref = links["N"].ros_m_per_min
            assert links["S"].ros_m_per_min == pytest.approx(flat_ros_ref, rel=1e-7)
        else:
            assert links["N"].ros_m_per_min > prev_up_ros
            assert links["S"].ros_m_per_min < prev_down_ros
            assert links["N"].ros_m_per_min > links["E"].ros_m_per_min > links["S"].ros_m_per_min
        assert links["E"].ros_m_per_min == pytest.approx(flat_ros_ref, rel=1e-6)
        prev_up_ros = links["N"].ros_m_per_min
        prev_down_ros = links["S"].ros_m_per_min


def test_slope_parameter_provenance_no_false_literature_derived_claim() -> None:
    """Ensure slope_coeff_uphill provenance & docs agree with Option B."""
    entry = PARAMETER_PROVENANCE_CATALOG["slope_coeff_uphill"]
    assert entry["provenance_category"] == ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value
    assert "3.9534" in entry["source_or_justification"]
    assert "NOT a mathematical transformation" in entry["source_or_justification"]

    # Ensure no default parameter falsely claims LITERATURE_DERIVED.
    assert all(
        row["provenance_category"] != ParameterProvenanceKind.LITERATURE_DERIVED.value
        for row in PhysicsSpreadParameters().parameter_audit_table()
    )

    # Preserve sensitivity sweep configuration for slope_coeff_uphill.
    slope_spec = next(
        s for s in DEFAULT_SENSITIVITY_PARAMETERS if s.parameter_name == "slope_coeff_uphill"
    )
    assert slope_spec.low_value == 2.0
    assert slope_spec.nominal_value == 3.533
    assert slope_spec.high_value == 5.0

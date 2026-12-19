"""Tests for meteorological FROM->TO wind conversion and 720-minute weather horizon."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fireline import (
    load_dev_dataset,
    wind_from_deg_to_enu_vector,
    wind_from_deg_to_grid_vector,
    wind_from_deg_to_to_deg,
)


@pytest.mark.parametrize(
    ("from_deg", "expected_to_deg", "expected_drow", "expected_dcol", "expected_e", "expected_n"),
    [
        (0.0, 180.0, 1.0, 0.0, 0.0, -1.0),     # North wind blows South (+row, -N)
        (90.0, 270.0, 0.0, -1.0, -1.0, 0.0),   # East wind blows West (-col, -E)
        (180.0, 0.0, -1.0, 0.0, 0.0, 1.0),     # South wind blows North (-row, +N)
        (270.0, 90.0, 0.0, 1.0, 1.0, 0.0),     # West wind blows East (+col, +E)
    ],
)
def test_cardinal_wind_from_to_conversion(
    from_deg: float,
    expected_to_deg: float,
    expected_drow: float,
    expected_dcol: float,
    expected_e: float,
    expected_n: float,
) -> None:
    assert math.isclose(wind_from_deg_to_to_deg(from_deg), expected_to_deg, abs_tol=1e-9)
    drow, dcol = wind_from_deg_to_grid_vector(from_deg)
    assert math.isclose(drow, expected_drow, abs_tol=1e-9)
    assert math.isclose(dcol, expected_dcol, abs_tol=1e-9)
    east, north = wind_from_deg_to_enu_vector(from_deg)
    assert math.isclose(east, expected_e, abs_tol=1e-9)
    assert math.isclose(north, expected_n, abs_tol=1e-9)
    assert math.isclose(math.hypot(drow, dcol), 1.0, abs_tol=1e-12)


def test_weather_series_72_steps_and_720_min_horizon() -> None:
    ds = load_dev_dataset()
    assert ds.weather is not None
    w = ds.weather
    assert w.num_steps == 72
    assert w.step_minutes == 10
    assert w.horizon_minutes == 720
    assert w.records["step"].tolist() == list(range(72))
    assert w.records["elapsed_minutes"].tolist() == [i * 10 for i in range(72)]
    assert np.all(np.diff(w.records["elapsed_minutes"].to_numpy()) == 10)

    # Verify step 0 (ENE FROM 66.764 -> WSW TO 246.764) and step 24 shift (WSW FROM 244.447 -> ENE TO 64.447)
    s0 = w.get_step(0)
    assert math.isclose(s0.wind_direction_from_deg, 66.764, abs_tol=1e-3)
    assert math.isclose(s0.wind_direction_to_deg, 246.764, abs_tol=1e-3)
    assert s0.wind_grid_vector[0] > 0  # moving South
    assert s0.wind_grid_vector[1] < 0  # moving West

    s24 = w.get_step(24)
    assert math.isclose(s24.wind_direction_from_deg, 244.447, abs_tol=1e-3)
    assert math.isclose(s24.wind_direction_to_deg, 64.447, abs_tol=1e-3)
    assert s24.wind_grid_vector[0] < 0  # moving North
    assert s24.wind_grid_vector[1] > 0  # moving East

    to_arr = w.wind_direction_to_array()
    assert to_arr.shape == (72,)
    assert np.all((to_arr >= 0.0) & (to_arr < 360.0))

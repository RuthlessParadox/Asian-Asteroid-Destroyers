import numpy as np
import pytest
from hypothesis import given, strategies as st

from asian_asteroid_destroyers.geometry import trim_angle

_finite_angles = st.floats(
    min_value=-1e7,
    max_value=1e7,
    allow_nan=False,
    allow_infinity=False,
)

_subnormal_or_tiny_angles = st.floats(
    min_value=-1e-250,
    max_value=1e-250,
    allow_nan=False,
    allow_infinity=False,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0.0, 0.0),
        (45.0, 45.0),
        (-90.0, -90.0),
        (-180.0, 180.0),
        (180.0, 180.0),
        (270.0, -90.0),
        (360.0, 0.0),
        (540.0, 180.0),
        (-270.0, 90.0),
        (-360.0, 0.0),
        (-540.0, 180.0),
    ],
)
def test_trim_angle_standard_and_wrapped_values(
    raw: float,
    expected: float,
) -> None:
    result = trim_angle(raw)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def test_trim_angle_boundaries_half_open_interval() -> None:
    assert trim_angle(180.0) == 180.0
    assert trim_angle(-180.0) == 180.0
    assert trim_angle(-180.0 + 360.0) == 180.0

    wrapped_just_below = trim_angle(-180.0 - 1e-9)
    assert -180.0 < wrapped_just_below <= 180.0
    assert wrapped_just_below == pytest.approx(180.0)


def test_trim_angle_non_finite_values() -> None:
    assert np.isnan(trim_angle(float("nan")))
    assert np.isnan(trim_angle(float("inf")))
    assert np.isnan(trim_angle(float("-inf")))


@pytest.mark.parametrize(
    ("current_heading", "target_angle", "expected_ccw_delta"),
    [
        (10.0, 40.0, 30.0),
        (40.0, 10.0, -30.0),
        (178.0, -179.0, 3.0),
        (-179.0, 178.0, -3.0),
        (0.0, 180.0, 180.0),
        (-90.0, 90.0, 180.0),
    ],
)
def test_ccw_and_cw_turn_deltas_standard_math(
    current_heading: float,
    target_angle: float,
    expected_ccw_delta: float,
) -> None:
    delta = trim_angle(target_angle - current_heading)
    assert -180.0 < delta <= 180.0
    assert delta == pytest.approx(expected_ccw_delta)


def test_quadrant_rotations_standard_math_degrees() -> None:
    assert trim_angle(0.0 + 90.0) == pytest.approx(90.0)
    assert trim_angle(90.0 + 90.0) == pytest.approx(180.0)
    assert trim_angle(180.0 + 90.0) == pytest.approx(-90.0)
    assert trim_angle(-90.0 + 90.0) == pytest.approx(0.0)


@given(angle=_finite_angles)
def test_trim_angle_periodicity_and_range(angle: float) -> None:
    trimmed = trim_angle(angle)
    assert -180.0 < trimmed <= 180.0
    assert trim_angle(angle + 360.0) == pytest.approx(trimmed, abs=1e-6)


@given(angle=_subnormal_or_tiny_angles)
def test_trim_angle_tiny_and_subnormal_values(angle: float) -> None:
    trimmed = trim_angle(angle)
    assert -180.0 < trimmed <= 180.0
    assert trimmed == pytest.approx(angle, abs=1e-12)

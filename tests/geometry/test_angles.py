import math

import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.geometry import trim_angle


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (45.0, 45.0),
        (-90.0, -90.0),
        (180.0, 180.0),
        (-180.0, 180.0),
        (360.0, 0.0),
        (-360.0, 0.0),
        (540.0, 180.0),
        (-540.0, 180.0),
        (720.0, 0.0),
        (-720.0, 0.0),
    ],
)
def test_trim_angle_exact_boundaries_and_turns(
    angle: float,
    expected: float,
) -> None:
    assert trim_angle(angle) == expected


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (181.0, -179.0),
        (-181.0, 179.0),
        (270.0, -90.0),
        (-270.0, 90.0),
        (1234.5, 154.5),
        (-9876.5, -156.5),
    ],
)
def test_trim_angle_arbitrary_angles(angle: float, expected: float) -> None:
    assert trim_angle(angle) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_trim_angle_just_above_negative_180() -> None:
    just_above_negative_180 = math.nextafter(-180.0, math.inf)
    result = trim_angle(just_above_negative_180)
    assert -180.0 < result <= 180.0
    assert result == pytest.approx(-180.0, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "angle",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_trim_angle_non_finite_returns_nan(angle: float) -> None:
    assert math.isnan(trim_angle(angle))


@settings(max_examples=200)
@given(
    angle=st.floats(
        min_value=-1e6,
        max_value=1e6,
        allow_nan=False,
        allow_infinity=False,
    )
)
def test_trim_angle_range_and_idempotence(angle: float) -> None:
    trimmed = trim_angle(angle)
    assert -180.0 < trimmed <= 180.0
    assert trim_angle(trimmed) == trimmed


@settings(max_examples=150)
@given(
    angle=st.floats(
        min_value=-1e8,
        max_value=1e8,
        allow_nan=False,
        allow_infinity=False,
    )
)
def test_trim_angle_wide_magnitude_invariants(angle: float) -> None:
    trimmed = trim_angle(angle)
    assert -180.0 < trimmed <= 180.0
    assert trim_angle(trimmed) == trimmed

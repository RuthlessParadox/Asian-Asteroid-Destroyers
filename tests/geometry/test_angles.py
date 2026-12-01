import numpy as np
import pytest
from hypothesis import given, strategies as st

from asian_asteroid_destroyers.geometry import trim_angle, trim_angle_array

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


def test_trim_angle_array_shape_dtype_and_values() -> None:
    angles = np.array(
        [-540.0, -180.0, -90.0, 0.0, 180.0, 270.0, 540.0],
        dtype=np.float64,
    )
    expected = np.array(
        [180.0, 180.0, -90.0, 0.0, 180.0, -90.0, 180.0],
        dtype=np.float64,
    )

    result = trim_angle_array(angles)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.shape == angles.shape
    np.testing.assert_allclose(result, expected)
    assert np.all(result > -180.0)
    assert np.all(result <= 180.0)


def test_trim_angle_array_multidimensional_and_empty() -> None:
    grid = np.array([[0.0, 360.0], [-180.0, 190.0]], dtype=np.float64)
    trimmed_grid = trim_angle_array(grid)
    assert trimmed_grid.shape == (2, 2)
    np.testing.assert_allclose(
        trimmed_grid,
        np.array([[0.0, 0.0], [180.0, -170.0]], dtype=np.float64),
    )

    tensor = np.full((2, 3, 4), -180.0, dtype=np.float64)
    trimmed_tensor = trim_angle_array(tensor)
    assert trimmed_tensor.shape == (2, 3, 4)
    assert trimmed_tensor.dtype == np.float64
    np.testing.assert_allclose(
        trimmed_tensor,
        np.full((2, 3, 4), 180.0, dtype=np.float64),
    )

    empty = np.empty((0,), dtype=np.float64)
    trimmed_empty = trim_angle_array(empty)
    assert trimmed_empty.shape == (0,)
    assert trimmed_empty.dtype == np.float64


def test_trim_angle_array_does_not_mutate_input() -> None:
    original = np.array([200.0, -200.0], dtype=np.float64)
    snapshot = original.copy()

    _ = trim_angle_array(original)

    np.testing.assert_array_equal(original, snapshot)


def test_trim_angle_array_non_finite_values() -> None:
    angles = np.array([np.nan, np.inf, -np.inf, 0.0], dtype=np.float64)
    result = trim_angle_array(angles)

    assert result.shape == (4,)
    assert result.dtype == np.float64
    assert np.isnan(result[0])
    assert np.isnan(result[1])
    assert np.isnan(result[2])
    assert result[3] == 0.0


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


def test_vectorized_threat_angles_ccw_sign_and_bounds() -> None:
    ship_heading = 175.0
    threat_angles = np.array(
        [175.0, -175.0, -95.0, -5.0, 85.0],
        dtype=np.float64,
    )
    expected = np.array([0.0, 10.0, 90.0, 180.0, -90.0], dtype=np.float64)

    relative_angles = trim_angle_array(threat_angles - ship_heading)
    assert relative_angles.shape == threat_angles.shape
    assert relative_angles.dtype == np.float64
    assert np.all(relative_angles > -180.0)
    assert np.all(relative_angles <= 180.0)
    np.testing.assert_allclose(relative_angles, expected)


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


@given(
    values=st.lists(_finite_angles, min_size=1, max_size=50),
)
def test_trim_angle_array_range_and_scalar_consistency(
    values: list[float],
) -> None:
    array = np.asarray(values, dtype=np.float64)
    trimmed = trim_angle_array(array)

    assert trimmed.shape == array.shape
    assert trimmed.dtype == np.float64
    assert np.all(trimmed > -180.0)
    assert np.all(trimmed <= 180.0)

    for raw_value, array_value in zip(values, trimmed.tolist(), strict=True):
        assert array_value == pytest.approx(trim_angle(raw_value), abs=1e-9)

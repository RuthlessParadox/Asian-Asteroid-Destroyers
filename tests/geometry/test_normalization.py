import math

import pytest
from hypothesis import given, strategies as st

from asian_asteroid_destroyers.game_settings import KesslerGameSettings
from asian_asteroid_destroyers.geometry import (
    denorm_thrust,
    denorm_turn_rate,
    norm_ammo_ratio,
    norm_angle,
    norm_asteroid_count,
    norm_distance,
    norm_size,
    norm_speed_asteroid,
    norm_speed_ship,
    norm_tti,
    norm_turn_rate_ship,
    norm_wrapped_distance,
)

_TOL = 1e-9

_finite_floats = st.floats(
    min_value=-1e6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)
_positive_floats = st.floats(
    min_value=1e-3,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)
_unit_floats = st.floats(
    min_value=-1.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)


@pytest.fixture
def custom_settings() -> KesslerGameSettings:
    return KesslerGameSettings(
        max_thrust=240.0,
        max_turn_rate=90.0,
        max_ship_speed=120.0,
        max_asteroid_speed=200.0,
        max_tti_seconds=5.0,
        max_asteroid_count=50.0,
        max_ammo_ratio=4.0,
        min_asteroid_size=2,
        max_asteroid_size=5,
    )


def test_norm_angle_default_settings() -> None:
    assert norm_angle(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_angle(180.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_angle(-90.0) == pytest.approx(-0.5, abs=_TOL)
    assert norm_angle(270.0) == pytest.approx(1.5, abs=_TOL)


def test_norm_angle_custom_settings(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_angle(45.0, custom_settings) == pytest.approx(0.5, abs=_TOL)
    assert norm_angle(-90.0, custom_settings) == pytest.approx(-1.0, abs=_TOL)


def test_norm_distance() -> None:
    assert norm_distance(0.0, 500.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_distance(250.0, 500.0) == pytest.approx(0.5, abs=_TOL)
    assert norm_distance(750.0, 500.0) == pytest.approx(1.5, abs=_TOL)


def test_norm_wrapped_distance() -> None:
    width = 300.0
    height = 400.0
    assert norm_wrapped_distance(0.0, width, height) == pytest.approx(
        0.0,
        abs=_TOL,
    )
    assert norm_wrapped_distance(125.0, width, height) == pytest.approx(
        0.5,
        abs=_TOL,
    )
    assert norm_wrapped_distance(250.0, width, height) == pytest.approx(
        1.0,
        abs=_TOL,
    )
    assert norm_wrapped_distance(400.0, width, height) == pytest.approx(
        1.0,
        abs=_TOL,
    )


def test_norm_speed_asteroid_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_speed_asteroid(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_speed_asteroid(400.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_speed_asteroid(100.0) == pytest.approx(0.25, abs=_TOL)
    assert norm_speed_asteroid(100.0, custom_settings) == pytest.approx(
        0.5,
        abs=_TOL,
    )


def test_norm_speed_ship_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_speed_ship(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_speed_ship(240.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_speed_ship(60.0) == pytest.approx(0.25, abs=_TOL)
    assert norm_speed_ship(60.0, custom_settings) == pytest.approx(
        0.5,
        abs=_TOL,
    )


def test_norm_turn_rate_ship_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_turn_rate_ship(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_turn_rate_ship(-180.0) == pytest.approx(-1.0, abs=_TOL)
    assert norm_turn_rate_ship(90.0) == pytest.approx(0.5, abs=_TOL)
    assert norm_turn_rate_ship(45.0, custom_settings) == pytest.approx(
        0.5,
        abs=_TOL,
    )


def test_norm_tti_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_tti(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_tti(10.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_tti(2.5) == pytest.approx(0.25, abs=_TOL)
    assert norm_tti(2.5, custom_settings) == pytest.approx(0.5, abs=_TOL)


def test_norm_size_default_settings() -> None:
    assert norm_size(1) == pytest.approx(-0.5, abs=_TOL)
    assert norm_size(4) == pytest.approx(1.0, abs=_TOL)
    assert norm_size(2.5) == pytest.approx(0.25, abs=_TOL)


def test_norm_size_custom_settings(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_size(2, custom_settings) == pytest.approx(-0.5, abs=_TOL)
    assert norm_size(5, custom_settings) == pytest.approx(1.0, abs=_TOL)
    assert norm_size(3.5, custom_settings) == pytest.approx(0.25, abs=_TOL)


def test_norm_asteroid_count_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_asteroid_count(0) == pytest.approx(0.0, abs=_TOL)
    assert norm_asteroid_count(100) == pytest.approx(1.0, abs=_TOL)
    assert norm_asteroid_count(25) == pytest.approx(0.25, abs=_TOL)
    assert norm_asteroid_count(25, custom_settings) == pytest.approx(
        0.5,
        abs=_TOL,
    )


def test_norm_ammo_ratio_default_and_custom(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_ammo_ratio(0.0) == pytest.approx(0.0, abs=_TOL)
    assert norm_ammo_ratio(1.0) == pytest.approx(0.5, abs=_TOL)
    assert norm_ammo_ratio(2.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_ammo_ratio(5.0) == pytest.approx(1.0, abs=_TOL)
    assert norm_ammo_ratio(2.0, custom_settings) == pytest.approx(
        0.5,
        abs=_TOL,
    )
    assert norm_ammo_ratio(6.0, custom_settings) == pytest.approx(
        1.0,
        abs=_TOL,
    )


@pytest.mark.parametrize("norm_value", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_denorm_thrust_roundtrip(
    norm_value: float,
    custom_settings: KesslerGameSettings,
) -> None:
    default_thrust = denorm_thrust(norm_value)
    assert default_thrust == pytest.approx(norm_value * 480.0, abs=_TOL)
    assert norm_speed_ship(abs(default_thrust)) == pytest.approx(
        abs(norm_value) * (480.0 / 240.0),
        abs=_TOL,
    )

    custom_thrust = denorm_thrust(norm_value, custom_settings)
    assert custom_thrust == pytest.approx(norm_value * 240.0, abs=_TOL)


@pytest.mark.parametrize("norm_value", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_denorm_turn_rate_roundtrip(
    norm_value: float,
    custom_settings: KesslerGameSettings,
) -> None:
    default_rate = denorm_turn_rate(norm_value)
    assert default_rate == pytest.approx(norm_value * 180.0, abs=_TOL)
    assert norm_turn_rate_ship(default_rate) == pytest.approx(
        norm_value,
        abs=_TOL,
    )

    custom_rate = denorm_turn_rate(norm_value, custom_settings)
    assert custom_rate == pytest.approx(norm_value * 90.0, abs=_TOL)
    assert norm_turn_rate_ship(custom_rate, custom_settings) == pytest.approx(
        norm_value,
        abs=_TOL,
    )


def test_negative_inputs_and_clamping(
    custom_settings: KesslerGameSettings,
) -> None:
    assert norm_angle(-180.0) == pytest.approx(-1.0, abs=_TOL)
    assert norm_turn_rate_ship(-90.0, custom_settings) == pytest.approx(
        -1.0,
        abs=_TOL,
    )
    assert denorm_thrust(-0.5, custom_settings) == pytest.approx(
        -120.0,
        abs=_TOL,
    )
    assert denorm_turn_rate(-1.0, custom_settings) == pytest.approx(
        -90.0,
        abs=_TOL,
    )

    assert norm_wrapped_distance(-125.0, 300.0, 400.0) == pytest.approx(
        -0.5,
        abs=_TOL,
    )
    assert norm_wrapped_distance(math.inf, 300.0, 400.0) == pytest.approx(
        1.0,
        abs=_TOL,
    )

    assert norm_ammo_ratio(math.inf) == pytest.approx(1.0, abs=_TOL)
    assert norm_ammo_ratio(-1.0) == pytest.approx(-0.5, abs=_TOL)

    assert norm_size(0) == pytest.approx(-1.0, abs=_TOL)


def test_return_types_are_float() -> None:
    results: list[object] = [
        norm_angle(10.0),
        norm_distance(10.0, 100.0),
        norm_wrapped_distance(10.0, 100.0, 100.0),
        norm_speed_asteroid(10.0),
        norm_speed_ship(10.0),
        norm_turn_rate_ship(10.0),
        norm_tti(10.0),
        norm_size(2),
        norm_asteroid_count(10),
        norm_ammo_ratio(1.0),
        denorm_thrust(0.5),
        denorm_turn_rate(0.5),
    ]
    for value in results:
        assert isinstance(value, float)
        assert not math.isnan(value)


@given(a=_finite_floats, b=_finite_floats)
def test_prop_monotone_linear_functions(a: float, b: float) -> None:
    if a <= b:
        assert norm_angle(a) <= norm_angle(b)
        assert norm_speed_asteroid(a) <= norm_speed_asteroid(b)
        assert norm_speed_ship(a) <= norm_speed_ship(b)
        assert norm_turn_rate_ship(a) <= norm_turn_rate_ship(b)
        assert norm_tti(a) <= norm_tti(b)
        assert norm_size(a) <= norm_size(b)
        assert norm_asteroid_count(a) <= norm_asteroid_count(b)
        assert denorm_thrust(a) <= denorm_thrust(b)
        assert denorm_turn_rate(a) <= denorm_turn_rate(b)


@given(
    distance_1=_finite_floats,
    distance_2=_finite_floats,
    width=_positive_floats,
    height=_positive_floats,
)
def test_prop_norm_wrapped_distance_bounds_and_monotonicity(
    distance_1: float,
    distance_2: float,
    width: float,
    height: float,
) -> None:
    result_1 = norm_wrapped_distance(distance_1, width, height)
    result_2 = norm_wrapped_distance(distance_2, width, height)
    assert result_1 <= 1.0 + _TOL
    assert result_2 <= 1.0 + _TOL
    if distance_1 <= distance_2:
        assert result_1 <= result_2 + _TOL


@given(x=_finite_floats, y=_finite_floats)
def test_prop_norm_ammo_ratio_upper_bound_and_monotonicity(
    x: float,
    y: float,
) -> None:
    result_x = norm_ammo_ratio(x)
    result_y = norm_ammo_ratio(y)
    assert result_x <= 1.0 + _TOL
    assert result_y <= 1.0 + _TOL
    if x <= y:
        assert result_x <= result_y + _TOL


@given(norm_rate=_unit_floats)
def test_prop_turn_rate_roundtrip(norm_rate: float) -> None:
    raw = denorm_turn_rate(norm_rate)
    assert norm_turn_rate_ship(raw) == pytest.approx(
        norm_rate,
        rel=1e-7,
        abs=1e-9,
    )

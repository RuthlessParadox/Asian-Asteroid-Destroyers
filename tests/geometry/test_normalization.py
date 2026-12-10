from __future__ import annotations

import math

import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    KesslerGameSettings,
)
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

_RELATIVE_TOLERANCE = 1e-9

_FINITE_FLOATS = st.floats(
    min_value=-1e6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)

_NON_NEGATIVE_FINITE_FLOATS = st.floats(
    min_value=0.0,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)


def _custom_settings() -> KesslerGameSettings:
    return KesslerGameSettings(
        max_thrust=240.0,
        max_turn_rate=90.0,
        max_ship_speed=120.0,
        max_asteroid_speed=200.0,
        max_tti_seconds=5.0,
        max_asteroid_count=50.0,
        max_ammo_ratio=4.0,
        min_asteroid_size=2,
        max_asteroid_size=6,
    )


@pytest.mark.parametrize(
    ("angle", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (180.0, DEFAULT_GAME_SETTINGS, 1.0),
        (-180.0, DEFAULT_GAME_SETTINGS, -1.0),
        (45.0, DEFAULT_GAME_SETTINGS, 0.25),
        (-90.0, DEFAULT_GAME_SETTINGS, -0.5),
        (360.0, DEFAULT_GAME_SETTINGS, 2.0),
        (45.0, _custom_settings(), 0.5),
    ],
)
def test_norm_angle(
    angle: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_angle(angle, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("distance", "diagonal", "expected"),
    [
        (0.0, 1000.0, 0.0),
        (1000.0, 1000.0, 1.0),
        (250.0, 1000.0, 0.25),
        (1500.0, 1000.0, 1.5),
        (-50.0, 1000.0, -0.05),
    ],
)
def test_norm_distance(
    distance: float,
    diagonal: float,
    expected: float,
) -> None:
    result = norm_distance(distance, diagonal)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("distance", "width", "height", "expected"),
    [
        (0.0, 1000.0, 800.0, 0.0),
        (0.5 * math.hypot(1000.0, 800.0), 1000.0, 800.0, 1.0),
        (5000.0, 1000.0, 800.0, 1.0),
        (0.25 * math.hypot(600.0, 800.0), 600.0, 800.0, 0.5),
        (-10.0, 1000.0, 800.0, -10.0 / (0.5 * math.hypot(1000.0, 800.0))),
    ],
)
def test_norm_wrapped_distance(
    distance: float,
    width: float,
    height: float,
    expected: float,
) -> None:
    result = norm_wrapped_distance(distance, width, height)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


def test_norm_wrapped_distance_caps_at_one_on_inf() -> None:
    result = norm_wrapped_distance(math.inf, 1000.0, 800.0)
    assert isinstance(result, float)
    assert result == 1.0


@pytest.mark.parametrize(
    ("value", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (400.0, DEFAULT_GAME_SETTINGS, 1.0),
        (600.0, DEFAULT_GAME_SETTINGS, 1.5),
        (100.0, _custom_settings(), 0.5),
    ],
)
def test_norm_speed_asteroid(
    value: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_speed_asteroid(value, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("value", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (240.0, DEFAULT_GAME_SETTINGS, 1.0),
        (360.0, DEFAULT_GAME_SETTINGS, 1.5),
        (60.0, _custom_settings(), 0.5),
    ],
)
def test_norm_speed_ship(
    value: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_speed_ship(value, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("value", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (180.0, DEFAULT_GAME_SETTINGS, 1.0),
        (-90.0, DEFAULT_GAME_SETTINGS, -0.5),
        (45.0, _custom_settings(), 0.5),
    ],
)
def test_norm_turn_rate_ship(
    value: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_turn_rate_ship(value, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("tti", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (10.0, DEFAULT_GAME_SETTINGS, 1.0),
        (25.0, DEFAULT_GAME_SETTINGS, 2.5),
        (2.5, _custom_settings(), 0.5),
    ],
)
def test_norm_tti(
    tti: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_tti(tti, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("size", "game_settings", "expected"),
    [
        (1.0, DEFAULT_GAME_SETTINGS, -0.5),
        (4.0, DEFAULT_GAME_SETTINGS, 1.0),
        (2.5, DEFAULT_GAME_SETTINGS, 0.25),
        (2.0, _custom_settings(), -0.5),
        (6.0, _custom_settings(), 1.0),
        (4.0, _custom_settings(), 0.25),
    ],
)
def test_norm_size(
    size: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_size(size, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("count", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (100.0, DEFAULT_GAME_SETTINGS, 1.0),
        (150.0, DEFAULT_GAME_SETTINGS, 1.5),
        (25.0, _custom_settings(), 0.5),
    ],
)
def test_norm_asteroid_count(
    count: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_asteroid_count(count, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("ratio", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (1.0, DEFAULT_GAME_SETTINGS, 0.5),
        (2.0, DEFAULT_GAME_SETTINGS, 1.0),
        (5.0, DEFAULT_GAME_SETTINGS, 1.0),
        (math.inf, DEFAULT_GAME_SETTINGS, 1.0),
        (2.0, _custom_settings(), 0.5),
        (6.0, _custom_settings(), 1.0),
    ],
)
def test_norm_ammo_ratio(
    ratio: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = norm_ammo_ratio(ratio, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("normalized", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (1.0, DEFAULT_GAME_SETTINGS, 480.0),
        (-1.0, DEFAULT_GAME_SETTINGS, -480.0),
        (0.5, DEFAULT_GAME_SETTINGS, 240.0),
        (1.25, DEFAULT_GAME_SETTINGS, 600.0),
        (0.5, _custom_settings(), 120.0),
    ],
)
def test_denorm_thrust(
    normalized: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = denorm_thrust(normalized, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("normalized", "game_settings", "expected"),
    [
        (0.0, DEFAULT_GAME_SETTINGS, 0.0),
        (1.0, DEFAULT_GAME_SETTINGS, 180.0),
        (-1.0, DEFAULT_GAME_SETTINGS, -180.0),
        (-0.25, DEFAULT_GAME_SETTINGS, -45.0),
        (-1.5, DEFAULT_GAME_SETTINGS, -270.0),
        (0.5, _custom_settings(), 45.0),
    ],
)
def test_denorm_turn_rate(
    normalized: float,
    game_settings: KesslerGameSettings,
    expected: float,
) -> None:
    result = denorm_turn_rate(normalized, game_settings)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=_RELATIVE_TOLERANCE)


def test_nan_propagates_as_nan() -> None:
    assert math.isnan(norm_angle(math.nan))
    assert math.isnan(norm_ammo_ratio(math.nan))
    assert math.isnan(denorm_thrust(math.nan))


@given(
    a=_NON_NEGATIVE_FINITE_FLOATS,
    b=_NON_NEGATIVE_FINITE_FLOATS,
)
@settings(max_examples=50)
def test_norm_ammo_ratio_monotonic_and_bounded(a: float, b: float) -> None:
    low, high = (a, b) if a <= b else (b, a)
    low_value = norm_ammo_ratio(low)
    high_value = norm_ammo_ratio(high)
    assert low_value <= high_value
    assert 0.0 <= low_value <= 1.0
    assert 0.0 <= high_value <= 1.0
    if high >= DEFAULT_GAME_SETTINGS.max_ammo_ratio:
        assert high_value == 1.0


@given(
    distance_1=_NON_NEGATIVE_FINITE_FLOATS,
    distance_2=_NON_NEGATIVE_FINITE_FLOATS,
)
@settings(max_examples=50)
def test_norm_wrapped_distance_monotonic_and_capped(
    distance_1: float,
    distance_2: float,
) -> None:
    low, high = (
        (distance_1, distance_2)
        if distance_1 <= distance_2
        else (distance_2, distance_1)
    )
    low_value = norm_wrapped_distance(low, 1000.0, 800.0)
    high_value = norm_wrapped_distance(high, 1000.0, 800.0)
    assert low_value <= high_value
    assert high_value <= 1.0


@given(value=_FINITE_FLOATS)
@settings(max_examples=50)
def test_turn_rate_round_trip(value: float) -> None:
    de_normed = denorm_turn_rate(value, DEFAULT_GAME_SETTINGS)
    re_normed = norm_turn_rate_ship(de_normed, DEFAULT_GAME_SETTINGS)
    assert re_normed == pytest.approx(
        value,
        rel=_RELATIVE_TOLERANCE,
        abs=1e-12,
    )

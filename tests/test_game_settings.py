import re
from dataclasses import FrozenInstanceError

import pytest

from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    MAX_ASTEROID_SIZE,
    MIN_ASTEROID_SIZE,
    KesslerGameSettings,
)

_POSITIVE_FLOAT_FIELDS: tuple[str, ...] = (
    "max_thrust",
    "max_turn_rate",
    "max_ship_speed",
    "bullet_speed",
    "max_asteroid_speed",
    "max_tti_seconds",
    "max_intercept_seconds",
    "max_closest_point_of_approach_miss_distance",
    "max_cluster_neighbors",
    "max_asteroid_count",
    "max_ammo_ratio",
)

_NON_NEGATIVE_FLOAT_FIELDS: tuple[str, ...] = (
    "bullet_cooldown",
    "mine_cooldown",
    "mine_blast_radius",
    "mine_fuse_time",
)

_ALL_FLOAT_FIELDS: tuple[str, ...] = (
    *_POSITIVE_FLOAT_FIELDS,
    *_NON_NEGATIVE_FLOAT_FIELDS,
)

_NON_FINITE_VALUES: tuple[tuple[str, float], ...] = (
    ("nan", float("nan")),
    ("positive_inf", float("inf")),
    ("negative_inf", float("-inf")),
)


def _build_with_float(field_name: str, value: float) -> KesslerGameSettings:
    match field_name:
        case "max_thrust":
            return KesslerGameSettings(max_thrust=value)
        case "max_turn_rate":
            return KesslerGameSettings(max_turn_rate=value)
        case "max_ship_speed":
            return KesslerGameSettings(max_ship_speed=value)
        case "bullet_speed":
            return KesslerGameSettings(bullet_speed=value)
        case "max_asteroid_speed":
            return KesslerGameSettings(max_asteroid_speed=value)
        case "max_tti_seconds":
            return KesslerGameSettings(max_tti_seconds=value)
        case "max_intercept_seconds":
            return KesslerGameSettings(max_intercept_seconds=value)
        case "max_closest_point_of_approach_miss_distance":
            return KesslerGameSettings(
                max_closest_point_of_approach_miss_distance=value
            )
        case "max_cluster_neighbors":
            return KesslerGameSettings(max_cluster_neighbors=value)
        case "max_asteroid_count":
            return KesslerGameSettings(max_asteroid_count=value)
        case "max_ammo_ratio":
            return KesslerGameSettings(max_ammo_ratio=value)
        case "bullet_cooldown":
            return KesslerGameSettings(bullet_cooldown=value)
        case "mine_cooldown":
            return KesslerGameSettings(mine_cooldown=value)
        case "mine_blast_radius":
            return KesslerGameSettings(mine_blast_radius=value)
        case "mine_fuse_time":
            return KesslerGameSettings(mine_fuse_time=value)
        case _:
            raise ValueError(f"Unexpected float field name: {field_name}")


def test_public_constants_and_defaults() -> None:
    assert MIN_ASTEROID_SIZE == 1
    assert MAX_ASTEROID_SIZE == 4
    assert MIN_ASTEROID_SIZE < MAX_ASTEROID_SIZE

    expected = KesslerGameSettings(
        max_thrust=480.0,
        max_turn_rate=180.0,
        max_ship_speed=240.0,
        bullet_speed=800.0,
        bullet_cooldown=0.1,
        mine_cooldown=1.0,
        mine_blast_radius=150.0,
        mine_fuse_time=3.0,
        max_asteroid_speed=400.0,
        max_tti_seconds=10.0,
        max_intercept_seconds=3.0,
        max_closest_point_of_approach_miss_distance=250.0,
        max_cluster_neighbors=10.0,
        max_asteroid_count=100.0,
        max_ammo_ratio=2.0,
        min_asteroid_size=1,
        max_asteroid_size=4,
    )
    assert DEFAULT_GAME_SETTINGS == expected
    assert KesslerGameSettings() == DEFAULT_GAME_SETTINGS


@pytest.mark.parametrize("field_name", _POSITIVE_FLOAT_FIELDS)
def test_positive_float_fields_accept_small_positive_value(
    field_name: str,
) -> None:
    settings = _build_with_float(field_name, 1e-6)
    assert getattr(settings, field_name) == pytest.approx(1e-6)


@pytest.mark.parametrize("field_name", _POSITIVE_FLOAT_FIELDS)
@pytest.mark.parametrize("bad_value", [0.0, -0.0, -1.0])
def test_positive_float_fields_reject_zero_and_negative(
    field_name: str,
    bad_value: float,
) -> None:
    pattern = rf"{re.escape(field_name)}.*> 0\.0"
    with pytest.raises(ValueError, match=pattern):
        _ = _build_with_float(field_name, bad_value)


@pytest.mark.parametrize("field_name", _NON_NEGATIVE_FLOAT_FIELDS)
@pytest.mark.parametrize("valid_value", [0.0, 25.0])
def test_non_negative_float_fields_accept_zero_and_positive(
    field_name: str,
    valid_value: float,
) -> None:
    settings = _build_with_float(field_name, valid_value)
    assert getattr(settings, field_name) == pytest.approx(valid_value)


@pytest.mark.parametrize("field_name", _NON_NEGATIVE_FLOAT_FIELDS)
@pytest.mark.parametrize("bad_value", [-1e-6, -10.0])
def test_non_negative_float_fields_reject_negative(
    field_name: str,
    bad_value: float,
) -> None:
    pattern = rf"{re.escape(field_name)}.*>= 0\.0"
    with pytest.raises(ValueError, match=pattern):
        _ = _build_with_float(field_name, bad_value)


@pytest.mark.parametrize("field_name", _ALL_FLOAT_FIELDS)
@pytest.mark.parametrize(
    ("label", "non_finite_value"),
    _NON_FINITE_VALUES,
    ids=[label for label, _ in _NON_FINITE_VALUES],
)
def test_all_float_fields_reject_non_finite_values(
    field_name: str,
    label: str,
    non_finite_value: float,
) -> None:
    _ = label
    pattern = rf"{re.escape(field_name)}.*finite"
    with pytest.raises(ValueError, match=pattern):
        _ = _build_with_float(field_name, non_finite_value)


@pytest.mark.parametrize(
    ("min_size", "max_size"),
    [
        (1, 2),
        (-2, 5),
    ],
)
def test_asteroid_size_bounds_accept_strictly_increasing_pairs(
    min_size: int,
    max_size: int,
) -> None:
    settings = KesslerGameSettings(
        min_asteroid_size=min_size,
        max_asteroid_size=max_size,
    )
    assert settings.min_asteroid_size == min_size
    assert settings.max_asteroid_size == max_size


@pytest.mark.parametrize(
    ("min_size", "max_size"),
    [
        (1, 1),
        (4, 1),
        (2, -1),
    ],
)
def test_asteroid_size_bounds_reject_equal_or_inverted_pairs(
    min_size: int,
    max_size: int,
) -> None:
    with pytest.raises(
        ValueError, match=r"min_asteroid_size.*< max_asteroid_size"
    ):
        _ = KesslerGameSettings(
            min_asteroid_size=min_size,
            max_asteroid_size=max_size,
        )


def test_frozen_immutability_and_equality() -> None:
    first = KesslerGameSettings(max_thrust=500.0)
    second = KesslerGameSettings(max_thrust=500.0)
    different = KesslerGameSettings(max_thrust=501.0)

    assert first == second
    assert first != different

    with pytest.raises(FrozenInstanceError):
        setattr(first, "max_thrust", 600.0)

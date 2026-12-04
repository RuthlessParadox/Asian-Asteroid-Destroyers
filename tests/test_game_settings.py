from dataclasses import FrozenInstanceError

import pytest

from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    KesslerGameSettings,
)


def test_default_game_settings_values() -> None:
    assert isinstance(DEFAULT_GAME_SETTINGS, KesslerGameSettings)
    assert DEFAULT_GAME_SETTINGS.max_thrust == 480.0
    assert DEFAULT_GAME_SETTINGS.max_turn_rate == 180.0
    assert DEFAULT_GAME_SETTINGS.max_ship_speed == 240.0
    assert DEFAULT_GAME_SETTINGS.bullet_speed == 800.0
    assert DEFAULT_GAME_SETTINGS.bullet_cooldown == 0.1
    assert DEFAULT_GAME_SETTINGS.mine_cooldown == 1.0
    assert DEFAULT_GAME_SETTINGS.mine_blast_radius == 150.0
    assert DEFAULT_GAME_SETTINGS.mine_fuse_time == 3.0
    assert DEFAULT_GAME_SETTINGS.max_asteroid_speed == 400.0
    assert DEFAULT_GAME_SETTINGS.max_tti_seconds == 10.0
    assert DEFAULT_GAME_SETTINGS.max_asteroid_count == 100.0
    assert DEFAULT_GAME_SETTINGS.max_ammo_ratio == 2.0
    assert DEFAULT_GAME_SETTINGS.min_asteroid_size == 1
    assert DEFAULT_GAME_SETTINGS.max_asteroid_size == 4


def test_frozen_immutability() -> None:
    settings = KesslerGameSettings()
    with pytest.raises(FrozenInstanceError):
        # noinspection dataclass
        settings.max_thrust = (  # pyright: ignore[reportAttributeAccessIssue]
            500.0
        )


def test_value_equality() -> None:
    first = KesslerGameSettings(max_thrust=600.0, bullet_cooldown=0.0)
    second = KesslerGameSettings(max_thrust=600.0, bullet_cooldown=0.0)
    different = KesslerGameSettings(max_thrust=600.0, bullet_cooldown=0.2)

    assert first == second
    assert first != different


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_thrust": 0.01},
        {"max_turn_rate": 0.01},
        {"max_ship_speed": 0.01},
        {"bullet_speed": 0.01},
        {"bullet_cooldown": 0.0},
        {"mine_cooldown": 0.0},
        {"mine_blast_radius": 0.0},
        {"mine_fuse_time": 0.0},
        {"max_asteroid_speed": 0.01},
        {"max_tti_seconds": 0.01},
        {"max_asteroid_count": 0.01},
        {"max_ammo_ratio": 0.01},
        {"min_asteroid_size": 2, "max_asteroid_size": 3},
        {"min_asteroid_size": -1, "max_asteroid_size": 0},
    ],
)
def test_valid_boundary_and_custom_values(
    overrides: dict[str, float | int],
) -> None:
    settings = KesslerGameSettings(
        **overrides,  # pyright: ignore[reportArgumentType]
    )
    for field_name, expected_value in overrides.items():
        assert getattr(settings, field_name) == expected_value


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "match_pattern"),
    [
        ("max_thrust", 0.0, r"max_thrust must be > 0\.0"),
        ("max_thrust", -10.0, r"max_thrust must be > 0\.0"),
        ("max_turn_rate", 0.0, r"max_turn_rate must be > 0\.0"),
        ("max_turn_rate", -1.5, r"max_turn_rate must be > 0\.0"),
        ("max_ship_speed", 0.0, r"max_ship_speed must be > 0\.0"),
        ("max_ship_speed", -50.0, r"max_ship_speed must be > 0\.0"),
        ("bullet_speed", 0.0, r"bullet_speed must be > 0\.0"),
        ("bullet_speed", -100.0, r"bullet_speed must be > 0\.0"),
        ("bullet_cooldown", -0.01, r"bullet_cooldown must be >= 0\.0"),
        ("mine_cooldown", -0.5, r"mine_cooldown must be >= 0\.0"),
        ("mine_blast_radius", -1.0, r"mine_blast_radius must be >= 0\.0"),
        ("mine_fuse_time", -0.1, r"mine_fuse_time must be >= 0\.0"),
        ("max_asteroid_speed", 0.0, r"max_asteroid_speed must be > 0\.0"),
        ("max_asteroid_speed", -25.0, r"max_asteroid_speed must be > 0\.0"),
        ("max_tti_seconds", 0.0, r"max_tti_seconds must be > 0\.0"),
        ("max_tti_seconds", -3.0, r"max_tti_seconds must be > 0\.0"),
        ("max_asteroid_count", 0.0, r"max_asteroid_count must be > 0\.0"),
        ("max_asteroid_count", -10.0, r"max_asteroid_count must be > 0\.0"),
        ("max_ammo_ratio", 0.0, r"max_ammo_ratio must be > 0\.0"),
        ("max_ammo_ratio", -0.5, r"max_ammo_ratio must be > 0\.0"),
    ],
)
def test_single_field_validation_errors(
    field_name: str,
    invalid_value: float,
    match_pattern: str,
) -> None:
    with pytest.raises(ValueError, match=match_pattern):
        _ = KesslerGameSettings(
            **{  # pyright: ignore[reportArgumentType]
                field_name: invalid_value
            }
        )


@pytest.mark.parametrize(
    ("min_size", "max_size"),
    [
        (4, 4),
        (5, 4),
        (0, 0),
        (-1, -2),
    ],
)
def test_invalid_asteroid_size_range_raises(
    min_size: int,
    max_size: int,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"min_asteroid_size must be < max_asteroid_size",
    ):
        _ = KesslerGameSettings(
            min_asteroid_size=min_size,
            max_asteroid_size=max_size,
        )

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS

if TYPE_CHECKING:
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings


def norm_angle(
    angle: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Scales an angle in degrees from (-max_turn_rate, max_turn_rate] to (-1.0, 1.0]."""
    return float(angle / settings.max_turn_rate)


def norm_distance(distance: float, map_diagonal_length: float) -> float:
    return float(distance / map_diagonal_length)


def norm_wrapped_distance(
    distance: float,
    map_width: float,
    map_height: float,
) -> float:
    max_wrapped_distance = 0.5 * math.hypot(map_width, map_height)
    return float(min(distance / max_wrapped_distance, 1.0))


def norm_speed_asteroid(
    speed: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes asteroid speed against `settings.max_asteroid_speed`."""
    return float(speed / settings.max_asteroid_speed)


def norm_speed_ship(
    speed: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes ship speed against `settings.max_ship_speed`."""
    return float(speed / settings.max_ship_speed)


def norm_turn_rate_ship(
    turn_rate: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes ship turn rate against `settings.max_turn_rate`."""
    return float(turn_rate / settings.max_turn_rate)


def norm_tti(
    tti: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes time-to-impact against `settings.max_tti_seconds`."""
    return float(tti / settings.max_tti_seconds)


def norm_size(
    size: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Maps discrete asteroid sizes `[min_asteroid_size, max_asteroid_size]`
    onto `[-0.5, 1.0]`.
    """
    span = settings.max_asteroid_size - settings.min_asteroid_size
    return float(-0.5 + 1.5 * ((size - settings.min_asteroid_size) / span))


def norm_asteroid_count(
    num: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes asteroid count against `settings.max_asteroid_count`."""
    return float(num / settings.max_asteroid_count)


def norm_ammo_ratio(
    ratio: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Normalizes bullet-to-asteroid equivalent ratio against `settings.max_ammo_ratio`."""
    capped_ratio = min(ratio, settings.max_ammo_ratio)
    return float(capped_ratio / settings.max_ammo_ratio)


def denorm_thrust(
    normalized_thrust: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Denormalizes normalized thrust onto `[-max_thrust, max_thrust]`."""
    return float(normalized_thrust * settings.max_thrust)


def denorm_turn_rate(
    normalized_turn_rate: float,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> float:
    """Denormalizes normalized turn rate onto `[-max_turn_rate, max_turn_rate]`."""
    return float(normalized_turn_rate * settings.max_turn_rate)

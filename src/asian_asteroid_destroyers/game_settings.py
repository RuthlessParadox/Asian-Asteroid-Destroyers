from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DEFAULT_GAME_SETTINGS",
    "MAX_ASTEROID_SIZE",
    "MIN_ASTEROID_SIZE",
    "SHIP_RADIUS",
    "KesslerGameSettings",
]

SHIP_RADIUS: Final[float] = 20.0
MIN_ASTEROID_SIZE: Final[int] = 1
MAX_ASTEROID_SIZE: Final[int] = 4


def _require_finite_float(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")


@dataclass(frozen=True)
class KesslerGameSettings:
    # Ship & control limits
    max_thrust: float = 480.0
    max_turn_rate: float = 180.0
    max_ship_speed: float = 240.0

    # Projectiles & mines
    bullet_speed: float = 800.0
    bullet_cooldown: float = 0.1
    mine_cooldown: float = 1.0
    mine_blast_radius: float = 150.0
    mine_fuse_time: float = 3.0

    # Tactical & normalization baselines
    max_asteroid_speed: float = 400.0
    max_tti_seconds: float = 10.0
    max_intercept_seconds: float = 3.0
    max_closest_point_of_approach_miss_distance: float = 250.0
    max_cluster_neighbors: float = 10.0
    max_asteroid_count: float = 100.0
    max_ammo_ratio: float = 2.0
    min_asteroid_size: int = MIN_ASTEROID_SIZE
    max_asteroid_size: int = MAX_ASTEROID_SIZE

    def __post_init__(self) -> None:
        positive_fields: tuple[tuple[str, float], ...] = (
            ("max_thrust", self.max_thrust),
            ("max_turn_rate", self.max_turn_rate),
            ("max_ship_speed", self.max_ship_speed),
            ("bullet_speed", self.bullet_speed),
            ("max_asteroid_speed", self.max_asteroid_speed),
            ("max_tti_seconds", self.max_tti_seconds),
            ("max_intercept_seconds", self.max_intercept_seconds),
            (
                "max_closest_point_of_approach_miss_distance",
                self.max_closest_point_of_approach_miss_distance,
            ),
            ("max_cluster_neighbors", self.max_cluster_neighbors),
            ("max_asteroid_count", self.max_asteroid_count),
            ("max_ammo_ratio", self.max_ammo_ratio),
        )
        for name, value in positive_fields:
            _require_finite_float(name, value)
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0.0, got {value}.")

        non_negative_fields: tuple[tuple[str, float], ...] = (
            ("bullet_cooldown", self.bullet_cooldown),
            ("mine_cooldown", self.mine_cooldown),
            ("mine_blast_radius", self.mine_blast_radius),
            ("mine_fuse_time", self.mine_fuse_time),
        )
        for name, value in non_negative_fields:
            _require_finite_float(name, value)
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0.0, got {value}.")

        if self.min_asteroid_size >= self.max_asteroid_size:
            raise ValueError(
                "min_asteroid_size must be < max_asteroid_size, "
                + f"got {self.min_asteroid_size} >= {self.max_asteroid_size}."
            )


DEFAULT_GAME_SETTINGS: Final[KesslerGameSettings] = KesslerGameSettings()

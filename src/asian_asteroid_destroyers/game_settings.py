from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "MIN_ASTEROID_SIZE",
    "MAX_ASTEROID_SIZE",
    "KesslerGameSettings",
    "DEFAULT_GAME_SETTINGS",
]

MIN_ASTEROID_SIZE: Final[int] = 1
MAX_ASTEROID_SIZE: Final[int] = 4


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

    # Asteroid & scenario normalization baselines
    max_asteroid_speed: float = 400.0
    max_tti_seconds: float = 10.0
    max_asteroid_count: float = 100.0
    max_ammo_ratio: float = 2.0
    min_asteroid_size: int = MIN_ASTEROID_SIZE
    max_asteroid_size: int = MAX_ASTEROID_SIZE

    def __post_init__(self) -> None:
        if self.max_thrust <= 0.0:
            raise ValueError(
                f"max_thrust must be > 0.0, got {self.max_thrust}."
            )
        if self.max_turn_rate <= 0.0:
            raise ValueError(
                f"max_turn_rate must be > 0.0, got {self.max_turn_rate}."
            )
        if self.max_ship_speed <= 0.0:
            raise ValueError(
                f"max_ship_speed must be > 0.0, got {self.max_ship_speed}."
            )
        if self.bullet_speed <= 0.0:
            raise ValueError(
                f"bullet_speed must be > 0.0, got {self.bullet_speed}."
            )
        if self.bullet_cooldown < 0.0:
            raise ValueError(
                f"bullet_cooldown must be >= 0.0, got {self.bullet_cooldown}."
            )
        if self.mine_cooldown < 0.0:
            raise ValueError(
                f"mine_cooldown must be >= 0.0, got {self.mine_cooldown}."
            )
        if self.mine_blast_radius < 0.0:
            raise ValueError(
                f"mine_blast_radius must be >= 0.0, got {self.mine_blast_radius}."
            )
        if self.mine_fuse_time < 0.0:
            raise ValueError(
                f"mine_fuse_time must be >= 0.0, got {self.mine_fuse_time}."
            )
        if self.max_asteroid_speed <= 0.0:
            raise ValueError(
                "max_asteroid_speed must be > 0.0, "
                + f"got {self.max_asteroid_speed}."
            )
        if self.max_tti_seconds <= 0.0:
            raise ValueError(
                f"max_tti_seconds must be > 0.0, got {self.max_tti_seconds}."
            )
        if self.max_asteroid_count <= 0.0:
            raise ValueError(
                "max_asteroid_count must be > 0.0, "
                + f"got {self.max_asteroid_count}."
            )
        if self.max_ammo_ratio <= 0.0:
            raise ValueError(
                f"max_ammo_ratio must be > 0.0, got {self.max_ammo_ratio}."
            )
        if self.min_asteroid_size >= self.max_asteroid_size:
            raise ValueError(
                "min_asteroid_size must be < max_asteroid_size, "
                + f"got {self.min_asteroid_size} >= {self.max_asteroid_size}."
            )


DEFAULT_GAME_SETTINGS: Final[KesslerGameSettings] = KesslerGameSettings()

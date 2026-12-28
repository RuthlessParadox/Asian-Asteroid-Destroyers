from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from kesslergame import Scenario

from .schema import load_scenario_suite_schema

if TYPE_CHECKING:
    import os

    from .schema import AsteroidGroupSchema, ScenarioSuiteSchema


@dataclass(frozen=True)
class ScenarioConfig:
    schema: ScenarioSuiteSchema
    seed: int | None = None
    is_deterministic: bool = False


def _build_group_asteroid_states(
    group: AsteroidGroupSchema,
    rng: np.random.Generator,
    *,
    is_deterministic: bool,
) -> list[dict[str, tuple[float, float] | float | int]]:
    count = group["count"]
    size = group["size"]
    speed_low, speed_high = group["speed_range"]
    angle_low, angle_high = group["angle_range"]
    zones = group["pos_zones"]
    zone_count = len(zones)

    states: list[dict[str, tuple[float, float] | float | int]] = []
    if count == 0:
        return states

    if is_deterministic:
        speed = (speed_low + speed_high) / 2.0
        angle = (angle_low + angle_high) / 2.0
        for index in range(count):
            zone = zones[index % zone_count]
            pos_x = (zone["x_range"][0] + zone["x_range"][1]) / 2.0
            pos_y = (zone["y_range"][0] + zone["y_range"][1]) / 2.0
            states.append(
                {
                    "position": (pos_x, pos_y),
                    "speed": speed,
                    "angle": angle,
                    "size": size,
                }
            )
        return states

    speeds = rng.uniform(speed_low, speed_high, size=count)
    angles = rng.uniform(angle_low, angle_high, size=count)
    zone_indices = (
        rng.integers(0, zone_count, size=count) if zone_count > 1 else None
    )

    for index in range(count):
        zone_index = (
            int(zone_indices.item(index)) if zone_indices is not None else 0
        )
        zone = zones[zone_index]
        pos_x = float(rng.uniform(zone["x_range"][0], zone["x_range"][1]))
        pos_y = float(rng.uniform(zone["y_range"][0], zone["y_range"][1]))
        states.append(
            {
                "position": (pos_x, pos_y),
                "speed": float(speeds.item(index)),
                "angle": float(angles.item(index)),
                "size": size,
            }
        )

    return states


def build_scenario_suite(config: ScenarioConfig) -> list[Scenario]:
    schema = config.schema
    rng = np.random.default_rng(config.seed)
    map_size = schema["map_size"]
    ship_spawn = schema["ship_spawn"]
    ship_heading = schema["ship_heading"]
    opponent_spawn = schema["opponent_spawn"]
    opponent_heading = schema["opponent_heading"]

    scenarios: list[Scenario] = []
    for scene_data in schema["scenarios"]:
        asteroid_states: list[
            dict[str, tuple[float, float] | float | int]
        ] = []
        for group in scene_data["asteroid_groups"]:
            asteroid_states.extend(
                _build_group_asteroid_states(
                    group,
                    rng,
                    is_deterministic=config.is_deterministic,
                )
            )

        raw_ammo_multiplier = scene_data.get("ammo_limit_multiplier")
        ammo_limit_multiplier = (
            raw_ammo_multiplier if raw_ammo_multiplier is not None else 0.0
        )

        scenarios.append(
            Scenario(
                name=scene_data["name"],
                asteroid_states=asteroid_states,
                ship_states=[
                    {
                        "position": ship_spawn,
                        "angle": ship_heading,
                        "lives": 3,
                        "team": 0,
                    },
                    {
                        "position": opponent_spawn,
                        "angle": opponent_heading,
                        "lives": 3,
                        "team": 1,
                    },
                ],
                map_size=map_size,
                time_limit=scene_data["time_limit"],
                stop_if_no_ammo=scene_data["stop_if_no_ammo"],
                ammo_limit_multiplier=ammo_limit_multiplier,
            )
        )

    return scenarios


def load_scenario_suite_from_path(
    path: str | os.PathLike[str],
    *,
    seed: int | None = None,
    is_deterministic: bool = False,
) -> list[Scenario]:
    schema = load_scenario_suite_schema(path)
    config = ScenarioConfig(
        schema=schema,
        seed=seed,
        is_deterministic=is_deterministic,
    )
    return build_scenario_suite(config)

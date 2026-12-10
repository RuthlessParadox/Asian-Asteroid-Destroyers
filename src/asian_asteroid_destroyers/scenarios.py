from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from kesslergame import Scenario

if TYPE_CHECKING:
    import os

    from typing_extensions import Required

__all__ = [
    "RootJsonSchema",
    "ScenarioConfig",
    "load_root_json_schema",
    "load_scenario_suite",
    "load_scenario_suite_from_path",
]

_JsonObject = dict[str, object]


class _ZoneDict(TypedDict):
    x_range: list[float]
    y_range: list[float]


class _GroupDict(TypedDict):
    count: int
    size: int
    speed_range: list[float]
    angle_range: list[float]
    pos_zones: list[_ZoneDict]


class _ScenarioJsonDict(TypedDict):
    name: str
    time_limit: float
    stop_if_no_ammo: bool
    ammo_limit_multiplier: float | None
    asteroid_groups: list[_GroupDict]


class RootJsonSchema(TypedDict):
    map_size: list[int]
    ship_spawn: list[float]
    ship_heading: float
    scenarios: list[_ScenarioJsonDict]


class ScenarioConfig(TypedDict, total=False):
    json_data: Required[RootJsonSchema]
    seed: int | None
    is_deterministic: bool


def _expect_object(value: object, context: str) -> _JsonObject:
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object for {context}.")
    return value  # pyright: ignore[reportUnknownVariableType]


def _expect_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"Expected JSON list for {context}.")
    return value  # pyright: ignore[reportUnknownVariableType]


def _expect_str(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string for {context}.")
    return value


def _expect_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean for {context}.")
    return value


def _expect_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {context}.")
    return value


def _expect_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected finite number for {context}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected finite number for {context}.")
    return result


def _expect_optional_float(value: object, context: str) -> float | None:
    if value is None:
        return None
    return _expect_float(value, context)


def _expect_pair_floats(value: object, context: str) -> list[float]:
    items = _expect_list(value, context)
    if len(items) != 2:
        raise ValueError(f"Expected 2-element numeric list for {context}.")
    return [
        _expect_float(items[0], f"{context}[0]"),
        _expect_float(items[1], f"{context}[1]"),
    ]


def _expect_pair_ints(value: object, context: str) -> list[int]:
    items = _expect_list(value, context)
    if len(items) != 2:
        raise ValueError(f"Expected 2-element integer list for {context}.")
    return [
        _expect_int(items[0], f"{context}[0]"),
        _expect_int(items[1], f"{context}[1]"),
    ]


def _parse_zone(raw_zone: object, context: str) -> _ZoneDict:
    zone_object = _expect_object(raw_zone, context)
    if "x_range" not in zone_object or "y_range" not in zone_object:
        raise ValueError(f"Missing x_range or y_range in {context}.")
    return {
        "x_range": _expect_pair_floats(
            zone_object["x_range"], f"{context}.x_range"
        ),
        "y_range": _expect_pair_floats(
            zone_object["y_range"], f"{context}.y_range"
        ),
    }


def _parse_group(raw_group: object, context: str) -> _GroupDict:
    group_object = _expect_object(raw_group, context)
    required_keys = (
        "count",
        "size",
        "speed_range",
        "angle_range",
        "pos_zones",
    )
    for key in required_keys:
        if key not in group_object:
            raise ValueError(f"Missing '{key}' in {context}.")

    count = _expect_int(group_object["count"], f"{context}.count")
    if count < 0:
        raise ValueError(f"Expected non-negative integer for {context}.count.")

    size = _expect_int(group_object["size"], f"{context}.size")
    raw_zones = _expect_list(group_object["pos_zones"], f"{context}.pos_zones")
    if not raw_zones:
        raise ValueError(f"Expected non-empty list for {context}.pos_zones.")

    zones: list[_ZoneDict] = [
        _parse_zone(raw_zone, f"{context}.pos_zones[{index}]")
        for index, raw_zone in enumerate(raw_zones)
    ]

    return {
        "count": count,
        "size": size,
        "speed_range": _expect_pair_floats(
            group_object["speed_range"], f"{context}.speed_range"
        ),
        "angle_range": _expect_pair_floats(
            group_object["angle_range"], f"{context}.angle_range"
        ),
        "pos_zones": zones,
    }


def _parse_scenario(raw_scenario: object, context: str) -> _ScenarioJsonDict:
    scenario_object = _expect_object(raw_scenario, context)
    required_keys = (
        "name",
        "time_limit",
        "stop_if_no_ammo",
        "ammo_limit_multiplier",
        "asteroid_groups",
    )
    for key in required_keys:
        if key not in scenario_object:
            raise ValueError(f"Missing '{key}' in {context}.")

    raw_groups = _expect_list(
        scenario_object["asteroid_groups"],
        f"{context}.asteroid_groups",
    )
    groups: list[_GroupDict] = [
        _parse_group(raw_group, f"{context}.asteroid_groups[{index}]")
        for index, raw_group in enumerate(raw_groups)
    ]

    return {
        "name": _expect_str(scenario_object["name"], f"{context}.name"),
        "time_limit": _expect_float(
            scenario_object["time_limit"],
            f"{context}.time_limit",
        ),
        "stop_if_no_ammo": _expect_bool(
            scenario_object["stop_if_no_ammo"],
            f"{context}.stop_if_no_ammo",
        ),
        "ammo_limit_multiplier": _expect_optional_float(
            scenario_object["ammo_limit_multiplier"],
            f"{context}.ammo_limit_multiplier",
        ),
        "asteroid_groups": groups,
    }


def load_root_json_schema(path: str | os.PathLike[str]) -> RootJsonSchema:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Scenario JSON file not found: {path}")

    with open(path, encoding="utf-8") as file:
        raw_root = cast(object, json.load(file))

    root_object = _expect_object(raw_root, f"root of {path}")
    required_keys = ("map_size", "ship_spawn", "ship_heading", "scenarios")
    for key in required_keys:
        if key not in root_object:
            raise ValueError(f"Missing required key '{key}' in {path}.")

    raw_scenarios = _expect_list(root_object["scenarios"], f"{path}.scenarios")
    scenarios: list[_ScenarioJsonDict] = [
        _parse_scenario(raw_scene, f"{path}.scenarios[{index}]")
        for index, raw_scene in enumerate(raw_scenarios)
    ]

    return {
        "map_size": _expect_pair_ints(
            root_object["map_size"],
            f"{path}.map_size",
        ),
        "ship_spawn": _expect_pair_floats(
            root_object["ship_spawn"],
            f"{path}.ship_spawn",
        ),
        "ship_heading": _expect_float(
            root_object["ship_heading"],
            f"{path}.ship_heading",
        ),
        "scenarios": scenarios,
    }


def load_scenario_suite(config: ScenarioConfig) -> list[Scenario]:
    scenarios: list[Scenario] = []

    data = config["json_data"]

    rng = np.random.default_rng(config.get("seed"))
    is_deterministic = config.get("is_deterministic", False)

    map_size = cast(tuple[int, int], tuple(data["map_size"]))
    ship_spawn = tuple(data["ship_spawn"])
    ship_heading = data["ship_heading"]

    for scene_data in data["scenarios"]:
        asteroid_states: list[
            dict[str, tuple[float, float] | float | int]
        ] = []

        for group in scene_data["asteroid_groups"]:
            count = group["count"]
            size = group["size"]
            speed_range = group["speed_range"]
            angle_range = group["angle_range"]
            zones = group["pos_zones"]

            if is_deterministic:
                speed = (speed_range[0] + speed_range[1]) / 2.0
                angle = (angle_range[0] + angle_range[1]) / 2.0
                zone_count = len(zones)

                for index in range(count):
                    zone = zones[index % zone_count]
                    pos_x = (zone["x_range"][0] + zone["x_range"][1]) / 2.0
                    pos_y = (zone["y_range"][0] + zone["y_range"][1]) / 2.0

                    asteroid_states.append(
                        {
                            "position": (pos_x, pos_y),
                            "speed": speed,
                            "angle": angle,
                            "size": size,
                        }
                    )
            else:
                speeds = rng.uniform(
                    speed_range[0],
                    speed_range[1],
                    size=count,
                )
                angles = rng.uniform(
                    angle_range[0],
                    angle_range[1],
                    size=count,
                )

                zone_count = len(zones)
                zone_indices = (
                    rng.integers(0, zone_count, size=count)
                    if zone_count > 1
                    else None
                )

                for i in range(count):
                    zone_index = (
                        zone_indices[i] if zone_indices is not None else 0
                    )
                    zone = zones[zone_index]

                    x_range = zone["x_range"]
                    y_range = zone["y_range"]

                    pos_x = float(rng.uniform(x_range[0], x_range[1]))
                    pos_y = float(rng.uniform(y_range[0], y_range[1]))

                    asteroid_states.append(
                        {
                            "position": (pos_x, pos_y),
                            "speed": speeds[i],
                            "angle": angles[i],
                            "size": size,
                        }
                    )

        ammo_limit_multiplier = scene_data.get("ammo_limit_multiplier")
        resolved_ammo = (
            float(ammo_limit_multiplier)
            if ammo_limit_multiplier is not None
            else 0.0
        )

        scenarios.append(
            Scenario(
                name=scene_data["name"],
                asteroid_states=asteroid_states,
                ship_states=[
                    {"position": ship_spawn, "angle": ship_heading, "lives": 3}
                ],
                map_size=map_size,
                time_limit=scene_data["time_limit"],
                stop_if_no_ammo=scene_data["stop_if_no_ammo"],
                ammo_limit_multiplier=resolved_ammo,
            )
        )

    return scenarios


def load_scenario_suite_from_path(
    path: str | os.PathLike[str],
    *,
    seed: int | None = None,
    is_deterministic: bool = False,
) -> list[Scenario]:
    schema = load_root_json_schema(path)
    config: ScenarioConfig = {
        "json_data": schema,
        "seed": seed,
        "is_deterministic": is_deterministic,
    }
    return load_scenario_suite(config)

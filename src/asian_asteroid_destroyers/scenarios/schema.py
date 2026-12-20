from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from asian_asteroid_destroyers.game_settings import (
    MAX_ASTEROID_SIZE,
    MIN_ASTEROID_SIZE,
)
from asian_asteroid_destroyers.json_io import (
    expect_bool,
    expect_float,
    expect_int,
    expect_list,
    expect_object,
    expect_optional_float,
    expect_optional_pair_floats,
    expect_pair_floats,
    expect_pair_ints,
    expect_str,
    load_json_file,
)

if TYPE_CHECKING:
    import os

    from typing_extensions import NotRequired

    from asian_asteroid_destroyers.json_io import JsonObject


class ZoneSchema(TypedDict):
    x_range: tuple[float, float]
    y_range: tuple[float, float]


class AsteroidGroupSchema(TypedDict):
    count: int
    size: int
    speed_range: tuple[float, float]
    angle_range: tuple[float, float]
    pos_zones: list[ZoneSchema]


class ScenarioEntrySchema(TypedDict):
    name: str
    time_limit: float
    stop_if_no_ammo: bool
    ammo_limit_multiplier: NotRequired[float | None]
    asteroid_groups: list[AsteroidGroupSchema]


class ScenarioSuiteSchema(TypedDict):
    map_size: tuple[int, int]
    ship_spawn: tuple[float, float]
    ship_heading: float
    opponent_spawn: NotRequired[tuple[float, float] | None]
    opponent_heading: NotRequired[float | None]
    scenarios: list[ScenarioEntrySchema]


def _require_keys(
    json_object: JsonObject,
    keys: tuple[str, ...],
    context: str,
) -> None:
    for key in keys:
        if key not in json_object:
            raise ValueError(f"Missing required key '{key}' in {context}.")


def _validate_ordered_pair(
    bounds: tuple[float, float],
    context: str,
) -> tuple[float, float]:
    low, high = bounds
    if low > high:
        raise ValueError(
            f"Expected min <= max for {context}, got [{low}, {high}]."
        )
    return low, high


def _parse_zone(
    raw_zone: object,
    map_width: float,
    map_height: float,
    context: str,
) -> ZoneSchema:
    zone_json_object = expect_object(raw_zone, context)
    _require_keys(zone_json_object, ("x_range", "y_range"), context)

    x_range = _validate_ordered_pair(
        expect_pair_floats(zone_json_object["x_range"], f"{context}.x_range"),
        f"{context}.x_range",
    )
    y_range = _validate_ordered_pair(
        expect_pair_floats(zone_json_object["y_range"], f"{context}.y_range"),
        f"{context}.y_range",
    )

    if x_range[0] < 0.0 or x_range[1] > map_width:
        raise ValueError(
            f"Expected {context}.x_range within [0.0, {map_width}], "
            + f"got [{x_range[0]}, {x_range[1]}]."
        )
    if y_range[0] < 0.0 or y_range[1] > map_height:
        raise ValueError(
            f"Expected {context}.y_range within [0.0, {map_height}], "
            + f"got [{y_range[0]}, {y_range[1]}]."
        )

    return {
        "x_range": x_range,
        "y_range": y_range,
    }


def _parse_asteroid_group(
    raw_group: object,
    map_width: float,
    map_height: float,
    context: str,
) -> AsteroidGroupSchema:
    group_json_object = expect_object(raw_group, context)
    _require_keys(
        group_json_object,
        ("count", "size", "speed_range", "angle_range", "pos_zones"),
        context,
    )

    count = expect_int(group_json_object["count"], f"{context}.count")
    if count < 0:
        raise ValueError(f"Expected non-negative integer for {context}.count.")

    size = expect_int(group_json_object["size"], f"{context}.size")
    if not (MIN_ASTEROID_SIZE <= size <= MAX_ASTEROID_SIZE):
        raise ValueError(
            f"Expected asteroid size in [{MIN_ASTEROID_SIZE}, "
            + f"{MAX_ASTEROID_SIZE}] for {context}.size, got {size}."
        )

    speed_range = _validate_ordered_pair(
        expect_pair_floats(
            group_json_object["speed_range"],
            f"{context}.speed_range",
        ),
        f"{context}.speed_range",
    )
    angle_range = _validate_ordered_pair(
        expect_pair_floats(
            group_json_object["angle_range"], f"{context}.angle_range"
        ),
        f"{context}.angle_range",
    )

    raw_zones = expect_list(
        group_json_object["pos_zones"],
        f"{context}.pos_zones",
    )
    if not raw_zones:
        raise ValueError(f"Expected non-empty list for {context}.pos_zones.")

    zones: list[ZoneSchema] = [
        _parse_zone(
            raw_zone,
            map_width=map_width,
            map_height=map_height,
            context=f"{context}.pos_zones[{index}]",
        )
        for index, raw_zone in enumerate(raw_zones)
    ]

    return {
        "count": count,
        "size": size,
        "speed_range": speed_range,
        "angle_range": angle_range,
        "pos_zones": zones,
    }


def _parse_scenario_entry(
    raw_scenario: object,
    map_width: float,
    map_height: float,
    context: str,
) -> ScenarioEntrySchema:
    scenario_json_object = expect_object(raw_scenario, context)
    _require_keys(
        scenario_json_object,
        ("name", "time_limit", "stop_if_no_ammo", "asteroid_groups"),
        context,
    )

    name = expect_str(scenario_json_object["name"], f"{context}.name")
    time_limit = expect_float(
        scenario_json_object["time_limit"],
        f"{context}.time_limit",
    )
    if time_limit <= 0.0:
        raise ValueError(
            f"Expected positive time_limit for {context}.time_limit."
        )

    stop_if_no_ammo = expect_bool(
        scenario_json_object["stop_if_no_ammo"],
        f"{context}.stop_if_no_ammo",
    )

    raw_groups = expect_list(
        scenario_json_object["asteroid_groups"],
        f"{context}.asteroid_groups",
    )
    groups: list[AsteroidGroupSchema] = [
        _parse_asteroid_group(
            raw_group,
            map_width=map_width,
            map_height=map_height,
            context=f"{context}.asteroid_groups[{index}]",
        )
        for index, raw_group in enumerate(raw_groups)
    ]

    parsed: ScenarioEntrySchema = {
        "name": name,
        "time_limit": time_limit,
        "stop_if_no_ammo": stop_if_no_ammo,
        "asteroid_groups": groups,
    }

    if "ammo_limit_multiplier" in scenario_json_object:
        ammo_multiplier = expect_optional_float(
            scenario_json_object["ammo_limit_multiplier"],
            f"{context}.ammo_limit_multiplier",
        )
        if ammo_multiplier is not None and ammo_multiplier < 0.0:
            raise ValueError(
                "Expected non-negative ammo_limit_multiplier for "
                + f"{context}.ammo_limit_multiplier, got {ammo_multiplier}."
            )
        parsed["ammo_limit_multiplier"] = ammo_multiplier

    return parsed


def parse_scenario_suite_schema(
    raw_data: object,
    context: str = "scenario suite",
) -> ScenarioSuiteSchema:
    root_json_object = expect_object(raw_data, context)
    _require_keys(
        root_json_object,
        ("map_size", "ship_spawn", "ship_heading", "scenarios"),
        context,
    )

    map_size = expect_pair_ints(
        root_json_object["map_size"],
        f"{context}.map_size",
    )
    if map_size[0] <= 0 or map_size[1] <= 0:
        raise ValueError(
            f"Expected positive map_size dimensions for {context}.map_size, "
            + f"got {map_size}."
        )

    ship_spawn = expect_pair_floats(
        root_json_object["ship_spawn"],
        f"{context}.ship_spawn",
    )
    ship_heading = expect_float(
        root_json_object["ship_heading"],
        f"{context}.ship_heading",
    )
    opponent_spawn = expect_optional_pair_floats(
        root_json_object.get("opponent_spawn"),
        f"{context}.opponent_spawn",
    )
    opponent_heading = expect_optional_float(
        root_json_object.get("opponent_heading"),
        f"{context}.opponent_heading",
    )

    raw_scenarios = expect_list(
        root_json_object["scenarios"],
        f"{context}.scenarios",
    )
    map_width = float(map_size[0])
    map_height = float(map_size[1])

    scenarios: list[ScenarioEntrySchema] = [
        _parse_scenario_entry(
            raw_scene,
            map_width=map_width,
            map_height=map_height,
            context=f"{context}.scenarios[{index}]",
        )
        for index, raw_scene in enumerate(raw_scenarios)
    ]

    result: ScenarioSuiteSchema = {
        "map_size": map_size,
        "ship_spawn": ship_spawn,
        "ship_heading": ship_heading,
        "scenarios": scenarios,
    }
    if opponent_spawn is not None:
        result["opponent_spawn"] = opponent_spawn
    if opponent_heading is not None:
        result["opponent_heading"] = opponent_heading
    return result


def load_scenario_suite_schema(
    path: str | os.PathLike[str],
) -> ScenarioSuiteSchema:
    raw_data = load_json_file(path, context="Scenario JSON file")
    return parse_scenario_suite_schema(raw_data, context=str(path))

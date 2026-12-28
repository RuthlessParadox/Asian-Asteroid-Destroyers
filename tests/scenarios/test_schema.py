from __future__ import annotations

import json
import math
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.game_settings import (
    MAX_ASTEROID_SIZE,
    MIN_ASTEROID_SIZE,
)
from asian_asteroid_destroyers.scenarios import (
    MIN_MIRROR_SPAWN_SEPARATION,
    load_scenario_suite_schema,
    parse_scenario_suite_schema,
)

if TYPE_CHECKING:
    from pathlib import Path


_SuiteMutator = Callable[[dict[str, object]], None]
_NumberMutator = Callable[[dict[str, object], float], None]


def _make_zone(
    x_range: object = None,
    y_range: object = None,
) -> dict[str, object]:
    return {
        "x_range": [10.0, 50.0] if x_range is None else x_range,
        "y_range": [20.0, 60.0] if y_range is None else y_range,
    }


def _make_group(
    *,
    count: object = 5,
    size: object = MIN_ASTEROID_SIZE,
    speed_range: object = None,
    angle_range: object = None,
    position_zones: object = None,
) -> dict[str, object]:
    return {
        "count": count,
        "size": size,
        "speed_range": [10.0, 100.0] if speed_range is None else speed_range,
        "angle_range": [0.0, 360.0] if angle_range is None else angle_range,
        "pos_zones": [_make_zone()]
        if position_zones is None
        else position_zones,
    }


def _make_scenario(
    *,
    name: object = "wave_1",
    time_limit: object = 60.0,
    stop_if_no_ammo: object = True,
    asteroid_groups: object = None,
    include_ammo_multiplier: bool = False,
    ammo_limit_multiplier: object = 1.5,
) -> dict[str, object]:
    groups = [_make_group()] if asteroid_groups is None else asteroid_groups
    entry: dict[str, object] = {
        "name": name,
        "time_limit": time_limit,
        "stop_if_no_ammo": stop_if_no_ammo,
        "asteroid_groups": groups,
    }
    if include_ammo_multiplier:
        entry["ammo_limit_multiplier"] = ammo_limit_multiplier
    return entry


def _make_mirror_spawn() -> dict[str, object]:
    return {"mode": "mirror"}


def _make_manual_spawn(
    *,
    position: object = None,
    heading: object = 270.0,
) -> dict[str, object]:
    return {
        "mode": "manual",
        "position": [100.0, 150.0] if position is None else position,
        "heading": heading,
    }


def _make_suite(
    *,
    map_size: object = None,
    ship_spawn: object = None,
    ship_heading: object = 90.0,
    opponent_spawn: object = None,
    scenarios: object = None,
) -> dict[str, object]:
    return {
        "map_size": [800, 600] if map_size is None else map_size,
        "ship_spawn": [100.0, 100.0] if ship_spawn is None else ship_spawn,
        "ship_heading": ship_heading,
        "opponent_spawn": _make_mirror_spawn()
        if opponent_spawn is None
        else opponent_spawn,
        "scenarios": [_make_scenario()] if scenarios is None else scenarios,
    }


def _first_scenario(suite: dict[str, object]) -> dict[str, object]:
    scenarios = suite["scenarios"]
    assert isinstance(scenarios, list)
    first = scenarios[0]  # pyright: ignore[reportUnknownVariableType]
    assert isinstance(first, dict)
    return first  # pyright: ignore[reportUnknownVariableType]


def _first_group(suite: dict[str, object]) -> dict[str, object]:
    scenario = _first_scenario(suite)
    groups = scenario["asteroid_groups"]
    assert isinstance(groups, list)
    first = groups[0]  # pyright: ignore[reportUnknownVariableType]
    assert isinstance(first, dict)
    return first  # pyright: ignore[reportUnknownVariableType]


def _first_zone(suite: dict[str, object]) -> dict[str, object]:
    group = _first_group(suite)
    zones = group["pos_zones"]
    assert isinstance(zones, list)
    first = zones[0]  # pyright: ignore[reportUnknownVariableType]
    assert isinstance(first, dict)
    return first  # pyright: ignore[reportUnknownVariableType]


def _opponent_spawn_dict(suite: dict[str, object]) -> dict[str, object]:
    spawn = suite["opponent_spawn"]
    assert isinstance(spawn, dict)
    return spawn  # pyright: ignore[reportUnknownVariableType]


def _set_map_size(value: object, raw: dict[str, object]) -> None:
    raw["map_size"] = value


def _set_ship_spawn(value: object, raw: dict[str, object]) -> None:
    raw["ship_spawn"] = value


def _set_ship_heading(value: object, raw: dict[str, object]) -> None:
    raw["ship_heading"] = value


def _set_opponent_spawn(value: object, raw: dict[str, object]) -> None:
    raw["opponent_spawn"] = value


def _set_opponent_mode(value: object, raw: dict[str, object]) -> None:
    _opponent_spawn_dict(raw)["mode"] = value


def _set_opponent_position(value: object, raw: dict[str, object]) -> None:
    _opponent_spawn_dict(raw)["position"] = value


def _set_opponent_heading(value: object, raw: dict[str, object]) -> None:
    _opponent_spawn_dict(raw)["heading"] = value


def _set_scenarios(value: object, raw: dict[str, object]) -> None:
    raw["scenarios"] = value


def _set_scenario_name(value: object, raw: dict[str, object]) -> None:
    _first_scenario(raw)["name"] = value


def _set_time_limit(value: object, raw: dict[str, object]) -> None:
    _first_scenario(raw)["time_limit"] = value


def _set_stop_if_no_ammo(value: object, raw: dict[str, object]) -> None:
    _first_scenario(raw)["stop_if_no_ammo"] = value


def _set_asteroid_groups(value: object, raw: dict[str, object]) -> None:
    _first_scenario(raw)["asteroid_groups"] = value


def _set_ammo_multiplier(value: object, raw: dict[str, object]) -> None:
    _first_scenario(raw)["ammo_limit_multiplier"] = value


def _set_group_count(value: object, raw: dict[str, object]) -> None:
    _first_group(raw)["count"] = value


def _set_group_size(value: object, raw: dict[str, object]) -> None:
    _first_group(raw)["size"] = value


def _set_speed_range(value: object, raw: dict[str, object]) -> None:
    _first_group(raw)["speed_range"] = value


def _set_angle_range(value: object, raw: dict[str, object]) -> None:
    _first_group(raw)["angle_range"] = value


def _set_pos_zones(value: object, raw: dict[str, object]) -> None:
    _first_group(raw)["pos_zones"] = value


def _set_x_range(value: object, raw: dict[str, object]) -> None:
    _first_zone(raw)["x_range"] = value


def _set_y_range(value: object, raw: dict[str, object]) -> None:
    _first_zone(raw)["y_range"] = value


def _set_ship_spawn_first(raw: dict[str, object], value: float) -> None:
    _set_ship_spawn([value, 0.0], raw)


def _set_ship_heading_float(raw: dict[str, object], value: float) -> None:
    _set_ship_heading(value, raw)


def _set_opponent_position_first(raw: dict[str, object], value: float) -> None:
    _set_opponent_position([value, 100.0], raw)


def _set_opponent_heading_float(raw: dict[str, object], value: float) -> None:
    _set_opponent_heading(value, raw)


def _set_time_limit_float(raw: dict[str, object], value: float) -> None:
    _set_time_limit(value, raw)


def _set_ammo_multiplier_float(raw: dict[str, object], value: float) -> None:
    _set_ammo_multiplier(value, raw)


def _set_speed_range_second(raw: dict[str, object], value: float) -> None:
    _set_speed_range([0.0, value], raw)


def _set_x_range_second(raw: dict[str, object], value: float) -> None:
    _set_x_range([0.0, value], raw)


def test_parse_minimal_valid_suite_with_empty_scenarios() -> None:
    raw = _make_suite(scenarios=[])

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["map_size"] == (800, 600)
    assert isinstance(parsed["map_size"], tuple)
    assert parsed["ship_spawn"] == (100.0, 100.0)
    assert isinstance(parsed["ship_spawn"], tuple)
    assert parsed["ship_heading"] == 90.0
    assert parsed["opponent_spawn"] == (700.0, 500.0)
    assert isinstance(parsed["opponent_spawn"], tuple)
    assert parsed["opponent_heading"] == 270.0
    assert parsed["scenarios"] == []


def test_parse_coerces_ints_to_floats_and_lists_to_tuples() -> None:
    raw = _make_suite(
        map_size=[1000, 500],
        ship_spawn=[100, 200],
        ship_heading=45,
        opponent_spawn=_make_manual_spawn(position=[700, 250], heading=180),
        scenarios=[
            _make_scenario(
                time_limit=30,
                asteroid_groups=[
                    _make_group(
                        count=0,
                        size=MAX_ASTEROID_SIZE,
                        speed_range=[0, 250],
                        angle_range=[-90, 90],
                        position_zones=[
                            _make_zone(
                                x_range=[0, 1000],
                                y_range=[0, 500],
                            )
                        ],
                    )
                ],
                include_ammo_multiplier=True,
                ammo_limit_multiplier=2,
            )
        ],
    )

    parsed = parse_scenario_suite_schema(raw)
    scenario = parsed["scenarios"][0]
    group = scenario["asteroid_groups"][0]
    zone = group["pos_zones"][0]

    assert parsed["map_size"] == (1000, 500)
    assert isinstance(parsed["map_size"], tuple)
    assert parsed["ship_spawn"] == (100.0, 200.0)
    assert isinstance(parsed["ship_spawn"], tuple)
    assert isinstance(parsed["ship_heading"], float)
    assert parsed["ship_heading"] == 45.0
    assert parsed["opponent_spawn"] == (700.0, 250.0)
    assert isinstance(parsed["opponent_spawn"], tuple)
    assert isinstance(parsed["opponent_heading"], float)
    assert parsed["opponent_heading"] == 180.0
    assert isinstance(scenario["time_limit"], float)
    assert scenario["time_limit"] == 30.0
    assert group["count"] == 0
    assert group["size"] == MAX_ASTEROID_SIZE
    assert group["speed_range"] == (0.0, 250.0)
    assert group["angle_range"] == (-90.0, 90.0)
    assert zone["x_range"] == (0.0, 1000.0)
    assert zone["y_range"] == (0.0, 500.0)
    assert "ammo_limit_multiplier" in scenario
    assert isinstance(scenario.get("ammo_limit_multiplier"), float)
    assert scenario.get("ammo_limit_multiplier") == 2.0


@pytest.mark.parametrize(
    ("ship_heading", "expected_heading"),
    [(270, 90.0), (360.0, 180.0), (-90.0, 90.0), (180.0, 0.0)],
)
def test_parse_mirror_opponent_spawn_computes_position_and_wrapped_heading(
    ship_heading: float,
    expected_heading: float,
) -> None:
    raw = _make_suite(
        map_size=[1000, 600],
        ship_spawn=[200, 150],
        ship_heading=ship_heading,
        opponent_spawn=_make_mirror_spawn(),
    )

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["opponent_spawn"] == (800.0, 450.0)
    assert parsed["opponent_heading"] == expected_heading


def test_parse_mirror_opponent_spawn_diagonal_separation_boundary() -> None:
    half_component = (
        MIN_MIRROR_SPAWN_SEPARATION / (2.0 * math.sqrt(2.0)) + 1e-6
    )
    width = 1000
    height = 1000
    ship_x = width / 2.0 - half_component
    ship_y = height / 2.0 - half_component
    raw = _make_suite(
        map_size=[width, height],
        ship_spawn=[ship_x, ship_y],
        ship_heading=0.0,
        opponent_spawn=_make_mirror_spawn(),
    )

    parsed = parse_scenario_suite_schema(raw)
    expected_opponent = (width - ship_x, height - ship_y)
    assert parsed["opponent_spawn"] == expected_opponent
    assert (
        math.hypot(
            expected_opponent[0] - ship_x,
            expected_opponent[1] - ship_y,
        )
        >= MIN_MIRROR_SPAWN_SEPARATION
    )


def test_parse_mirror_opponent_spawn_rejects_just_below_separation() -> None:
    half_separation = (MIN_MIRROR_SPAWN_SEPARATION - 1e-3) / 2.0
    width = 1000
    height = 1000
    raw = _make_suite(
        map_size=[width, height],
        ship_spawn=[width / 2.0 - half_separation, height / 2.0],
        ship_heading=0.0,
        opponent_spawn=_make_mirror_spawn(),
    )

    with pytest.raises(ValueError, match=r"too close to ship_spawn"):
        _ = parse_scenario_suite_schema(raw)


def test_parse_manual_opponent_spawn_accepts_boundary_corners_and_negative_heading() -> (
    None
):
    raw = _make_suite(
        map_size=[800, 600],
        opponent_spawn=_make_manual_spawn(
            position=[800.0, 0.0],
            heading=-45.0,
        ),
    )

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["opponent_spawn"] == (800.0, 0.0)
    assert parsed["opponent_heading"] == -45.0


@pytest.mark.parametrize("missing_key", ["position", "heading"])
def test_parse_manual_opponent_spawn_rejects_missing_keys(
    missing_key: str,
) -> None:
    spawn = _make_manual_spawn()
    del spawn[missing_key]
    raw = _make_suite(opponent_spawn=spawn)

    with pytest.raises(ValueError, match=r"ctx\.opponent_spawn"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "spawn_factory",
    [_make_mirror_spawn, _make_manual_spawn],
)
def test_parse_opponent_spawn_rejects_unexpected_keys(
    spawn_factory: Callable[[], dict[str, object]],
) -> None:
    spawn = spawn_factory()
    spawn["extra"] = 1
    raw = _make_suite(opponent_spawn=spawn)

    with pytest.raises(ValueError, match=r"ctx\.opponent_spawn"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (partial(_set_opponent_spawn, None), r"ctx\.opponent_spawn"),
        (partial(_set_opponent_spawn, "mirror"), r"ctx\.opponent_spawn"),
        (partial(_set_opponent_mode, True), r"ctx\.opponent_spawn\.mode"),
        (partial(_set_opponent_mode, 123), r"ctx\.opponent_spawn\.mode"),
        (partial(_set_opponent_mode, "random"), r"ctx\.opponent_spawn\.mode"),
        (partial(_set_opponent_mode, ""), r"ctx\.opponent_spawn\.mode"),
        (
            partial(
                _set_opponent_spawn,
                {"mode": "manual", "position": [True, 1.0], "heading": 0.0},
            ),
            r"ctx\.opponent_spawn\.position",
        ),
        (
            partial(
                _set_opponent_spawn,
                {"mode": "manual", "position": [1.0, 1.0], "heading": True},
            ),
            r"ctx\.opponent_spawn\.heading",
        ),
        (
            partial(
                _set_opponent_spawn,
                {"mode": "manual", "position": [1.0], "heading": 0.0},
            ),
            r"ctx\.opponent_spawn\.position",
        ),
    ],
)
def test_parse_rejects_invalid_opponent_spawn_shapes_and_types(
    mutator: _SuiteMutator,
    expected_context: str,
) -> None:
    raw = _make_suite()
    mutator(raw)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "bad_position",
    [
        [-0.1, 100.0],
        [800.1, 100.0],
        [100.0, -0.1],
        [100.0, 600.1],
    ],
)
def test_parse_rejects_out_of_bounds_manual_opponent_spawn(
    bad_position: list[float],
) -> None:
    raw = _make_suite(
        map_size=[800, 600],
        opponent_spawn=_make_manual_spawn(position=bad_position),
    )

    with pytest.raises(ValueError, match=r"ctx\.opponent_spawn\.position"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "bad_spawn",
    [
        [-0.1, 100.0],
        [800.1, 100.0],
        [100.0, -0.1],
        [100.0, 600.1],
    ],
)
def test_parse_rejects_out_of_bounds_ship_spawn(
    bad_spawn: list[float],
) -> None:
    raw = _make_suite(map_size=[800, 600], ship_spawn=bad_spawn)

    with pytest.raises(ValueError, match=r"ctx\.ship_spawn"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


def test_parse_allows_equal_range_bounds_and_empty_asteroid_groups() -> None:
    raw = _make_suite(
        map_size=[400, 300],
        scenarios=[
            _make_scenario(asteroid_groups=[]),
            _make_scenario(
                name="point_ranges",
                asteroid_groups=[
                    _make_group(
                        speed_range=[25.0, 25.0],
                        angle_range=[180.0, 180.0],
                        position_zones=[
                            _make_zone(
                                x_range=[0.0, 0.0], y_range=[300.0, 300.0]
                            ),
                            _make_zone(
                                x_range=[400.0, 400.0], y_range=[0.0, 0.0]
                            ),
                        ],
                    )
                ],
            ),
        ],
    )

    parsed = parse_scenario_suite_schema(raw)

    assert len(parsed["scenarios"]) == 2
    assert parsed["scenarios"][0]["asteroid_groups"] == []
    group = parsed["scenarios"][1]["asteroid_groups"][0]
    assert group["speed_range"] == (25.0, 25.0)
    assert group["angle_range"] == (180.0, 180.0)
    assert len(group["pos_zones"]) == 2


@pytest.mark.parametrize(
    ("include_key", "raw_value", "expected_present", "expected_value"),
    [
        (False, None, False, None),
        (True, None, True, None),
        (True, 0, True, 0.0),
        (True, 0.0, True, 0.0),
        (True, 3.5, True, 3.5),
    ],
)
def test_parse_ammo_limit_multiplier_optional_variants(
    include_key: bool,
    raw_value: object,
    expected_present: bool,
    expected_value: float | None,
) -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(
                include_ammo_multiplier=include_key,
                ammo_limit_multiplier=raw_value,
            )
        ]
    )

    parsed = parse_scenario_suite_schema(raw)
    scenario = parsed["scenarios"][0]

    assert ("ammo_limit_multiplier" in scenario) is expected_present
    if expected_present:
        assert scenario.get("ammo_limit_multiplier") == expected_value


def test_parse_ignores_extra_unknown_keys() -> None:
    raw = _make_suite(
        scenarios=[
            {
                **_make_scenario(),
                "extra_scenario_meta": {"notes": "ignored"},
            }
        ]
    )
    raw["extra_root_meta"] = 123

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["scenarios"][0]["name"] == "wave_1"


def test_parse_allows_boundary_ship_spawn_and_negative_motion_values() -> None:
    raw = _make_suite(
        map_size=[200, 200],
        ship_spawn=[0.0, 200.0],
        ship_heading=-135.0,
        scenarios=[
            _make_scenario(
                asteroid_groups=[
                    _make_group(
                        speed_range=[-50.0, -10.0],
                        angle_range=[-360.0, -180.0],
                    )
                ]
            )
        ],
    )

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["ship_spawn"] == (0.0, 200.0)
    assert parsed["ship_heading"] == -135.0
    group = parsed["scenarios"][0]["asteroid_groups"][0]
    assert group["speed_range"] == (-50.0, -10.0)
    assert group["angle_range"] == (-360.0, -180.0)


@pytest.mark.parametrize(
    "missing_key",
    [
        "map_size",
        "ship_spawn",
        "ship_heading",
        "opponent_spawn",
        "scenarios",
    ],
)
def test_parse_rejects_missing_root_keys(missing_key: str) -> None:
    raw = _make_suite()
    del raw[missing_key]

    with pytest.raises(ValueError, match=r"custom_suite"):
        _ = parse_scenario_suite_schema(raw, context="custom_suite")


@pytest.mark.parametrize(
    "missing_key",
    ["name", "time_limit", "stop_if_no_ammo", "asteroid_groups"],
)
def test_parse_rejects_missing_scenario_keys(missing_key: str) -> None:
    scenario = _make_scenario()
    del scenario[missing_key]
    raw = _make_suite(scenarios=[_make_scenario(), scenario])

    with pytest.raises(ValueError, match=r"suite\.scenarios\[1\]"):
        _ = parse_scenario_suite_schema(raw, context="suite")


@pytest.mark.parametrize(
    "missing_key",
    ["count", "size", "speed_range", "angle_range", "pos_zones"],
)
def test_parse_rejects_missing_group_keys(missing_key: str) -> None:
    group = _make_group()
    del group[missing_key]
    raw = _make_suite(
        scenarios=[_make_scenario(asteroid_groups=[_make_group(), group])]
    )

    with pytest.raises(
        ValueError,
        match=r"suite\.scenarios\[0\]\.asteroid_groups\[1\]",
    ):
        _ = parse_scenario_suite_schema(raw, context="suite")


@pytest.mark.parametrize("missing_key", ["x_range", "y_range"])
def test_parse_rejects_missing_zone_keys(missing_key: str) -> None:
    zone = _make_zone()
    del zone[missing_key]
    raw = _make_suite(
        scenarios=[
            _make_scenario(
                asteroid_groups=[
                    _make_group(position_zones=[_make_zone(), zone])
                ]
            )
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"suite\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[1\]",
    ):
        _ = parse_scenario_suite_schema(raw, context="suite")


@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (partial(_set_map_size, [True, 600]), r"ctx\.map_size"),
        (partial(_set_map_size, [800, False]), r"ctx\.map_size"),
        (partial(_set_ship_spawn, [True, 1.0]), r"ctx\.ship_spawn"),
        (partial(_set_ship_heading, False), r"ctx\.ship_heading"),
        (partial(_set_time_limit, True), r"ctx\.scenarios\[0\]\.time_limit"),
        (
            partial(_set_ammo_multiplier, True),
            r"ctx\.scenarios\[0\]\.ammo_limit_multiplier",
        ),
        (
            partial(_set_stop_if_no_ammo, 1),
            r"ctx\.scenarios\[0\]\.stop_if_no_ammo",
        ),
        (
            partial(_set_stop_if_no_ammo, 0),
            r"ctx\.scenarios\[0\]\.stop_if_no_ammo",
        ),
        (partial(_set_scenario_name, True), r"ctx\.scenarios\[0\]\.name"),
        (
            partial(_set_group_count, True),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.count",
        ),
        (
            partial(_set_group_size, False),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.size",
        ),
        (
            partial(_set_speed_range, [True, 10.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.speed_range",
        ),
        (
            partial(_set_angle_range, [0.0, False]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.angle_range",
        ),
        (
            partial(_set_x_range, [True, 10.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
        (
            partial(_set_y_range, [0.0, False]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.y_range",
        ),
    ],
)
def test_parse_rejects_bool_int_float_type_confusion(
    mutator: _SuiteMutator,
    expected_context: str,
) -> None:
    raw = _make_suite()
    mutator(raw)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "bad_number",
    [float("inf"), float("-inf"), float("nan")],
)
@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (
            _set_ship_spawn_first,
            r"ctx\.ship_spawn",
        ),
        (
            _set_ship_heading_float,
            r"ctx\.ship_heading",
        ),
        (
            _set_opponent_position_first,
            r"ctx\.opponent_spawn\.position",
        ),
        (
            _set_opponent_heading_float,
            r"ctx\.opponent_spawn\.heading",
        ),
        (
            _set_time_limit_float,
            r"ctx\.scenarios\[0\]\.time_limit",
        ),
        (
            _set_ammo_multiplier_float,
            r"ctx\.scenarios\[0\]\.ammo_limit_multiplier",
        ),
        (
            _set_speed_range_second,
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.speed_range",
        ),
        (
            _set_x_range_second,
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
    ],
)
def test_parse_rejects_non_finite_floats(
    bad_number: float,
    mutator: _NumberMutator,
    expected_context: str,
) -> None:
    raw = _make_suite(opponent_spawn=_make_manual_spawn())
    mutator(raw, bad_number)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (partial(_set_scenarios, None), r"ctx\.scenarios"),
        (partial(_set_scenarios, "not_a_list"), r"ctx\.scenarios"),
        (
            partial(_set_scenarios, ["not_a_scenario_object"]),
            r"ctx\.scenarios\[0\]",
        ),
        (partial(_set_scenario_name, None), r"ctx\.scenarios\[0\]\.name"),
        (partial(_set_scenario_name, 123), r"ctx\.scenarios\[0\]\.name"),
        (
            partial(_set_ammo_multiplier, "1.5"),
            r"ctx\.scenarios\[0\]\.ammo_limit_multiplier",
        ),
        (
            partial(_set_stop_if_no_ammo, "true"),
            r"ctx\.scenarios\[0\]\.stop_if_no_ammo",
        ),
        (
            partial(_set_asteroid_groups, None),
            r"ctx\.scenarios\[0\]\.asteroid_groups",
        ),
        (
            partial(_set_asteroid_groups, "not_a_list"),
            r"ctx\.scenarios\[0\]\.asteroid_groups",
        ),
        (
            partial(_set_group_count, "5"),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.count",
        ),
        (
            partial(_set_group_size, None),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.size",
        ),
        (
            partial(_set_pos_zones, {"not": "a_list"}),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones",
        ),
        (
            partial(_set_pos_zones, [None]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]",
        ),
        (
            partial(_set_x_range, "10..50"),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
        (
            partial(_set_map_size, (800, 600)),
            r"ctx\.map_size",
        ),
    ],
)
def test_parse_rejects_wrong_field_and_container_types(
    mutator: _SuiteMutator,
    expected_context: str,
) -> None:
    raw = _make_suite()
    mutator(raw)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    ("raw_input", "expected_context"),
    [
        (["not", "a", "dict"], r"ctx"),
        ("string_root", r"ctx"),
        (None, r"ctx"),
        ({123: "non_string_key"}, r"ctx"),
    ],
)
def test_parse_rejects_invalid_root_container_or_keys(
    raw_input: object,
    expected_context: str,
) -> None:
    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw_input, context="ctx")


@pytest.mark.parametrize("bad_pair", [[], [1], [1, 2, 3], "not_a_pair"])
def test_parse_rejects_invalid_pair_lengths(bad_pair: object) -> None:
    raw = _make_suite(map_size=bad_pair)

    with pytest.raises(ValueError, match=r"ctx\.map_size"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "bad_map_size",
    [[0, 600], [800, 0], [-1, 600], [800, -10]],
)
def test_parse_rejects_non_positive_map_size(
    bad_map_size: list[int],
) -> None:
    raw = _make_suite(map_size=bad_map_size)

    with pytest.raises(ValueError, match=r"ctx\.map_size"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize("bad_time_limit", [0.0, 0, -0.001, -10.0])
def test_parse_rejects_non_positive_time_limit(bad_time_limit: float) -> None:
    raw = _make_suite(scenarios=[_make_scenario(time_limit=bad_time_limit)])

    with pytest.raises(ValueError, match=r"ctx\.scenarios\[0\]\.time_limit"):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize("bad_multiplier", [-0.001, -1, -10.0])
def test_parse_rejects_negative_ammo_limit_multiplier(
    bad_multiplier: float,
) -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(
                include_ammo_multiplier=True,
                ammo_limit_multiplier=bad_multiplier,
            )
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"ctx\.scenarios\[0\]\.ammo_limit_multiplier",
    ):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize("bad_count", [-1, -100])
def test_parse_rejects_negative_group_count(bad_count: int) -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(asteroid_groups=[_make_group(count=bad_count)])
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.count",
    ):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    "valid_size",
    [MIN_ASTEROID_SIZE, MAX_ASTEROID_SIZE],
)
def test_parse_accepts_asteroid_size_at_exact_bounds(valid_size: int) -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(asteroid_groups=[_make_group(size=valid_size)])
        ]
    )

    parsed = parse_scenario_suite_schema(raw)

    assert parsed["scenarios"][0]["asteroid_groups"][0]["size"] == valid_size


@pytest.mark.parametrize(
    "invalid_size",
    [MIN_ASTEROID_SIZE - 1, MAX_ASTEROID_SIZE + 1],
)
def test_parse_rejects_asteroid_size_outside_bounds(invalid_size: int) -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(asteroid_groups=[_make_group(size=invalid_size)])
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.size",
    ):
        _ = parse_scenario_suite_schema(raw, context="ctx")


def test_parse_rejects_empty_pos_zones_list() -> None:
    raw = _make_suite(
        scenarios=[
            _make_scenario(asteroid_groups=[_make_group(position_zones=[])])
        ]
    )

    with pytest.raises(
        ValueError,
        match=r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones",
    ):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (
            partial(_set_speed_range, [10.1, 10.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.speed_range",
        ),
        (
            partial(_set_angle_range, [45.0, 44.9]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.angle_range",
        ),
        (
            partial(_set_x_range, [20.0, 19.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
        (
            partial(_set_y_range, [30.0, 29.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.y_range",
        ),
    ],
)
def test_parse_rejects_inverted_range_bounds(
    mutator: _SuiteMutator,
    expected_context: str,
) -> None:
    raw = _make_suite()
    mutator(raw)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


@pytest.mark.parametrize(
    ("mutator", "expected_context"),
    [
        (
            partial(_set_x_range, [-0.1, 50.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
        (
            partial(_set_x_range, [10.0, 800.1]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.x_range",
        ),
        (
            partial(_set_y_range, [-0.1, 50.0]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.y_range",
        ),
        (
            partial(_set_y_range, [10.0, 600.1]),
            r"ctx\.scenarios\[0\]\.asteroid_groups\[0\]\.pos_zones\[0\]\.y_range",
        ),
    ],
)
def test_parse_rejects_zones_outside_map_dimensions(
    mutator: _SuiteMutator,
    expected_context: str,
) -> None:
    raw = _make_suite(map_size=[800, 600])
    mutator(raw)

    with pytest.raises(ValueError, match=expected_context):
        _ = parse_scenario_suite_schema(raw, context="ctx")


def test_load_scenario_suite_schema_from_path_and_str(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.json"
    _ = suite_file.write_text(json.dumps(_make_suite()), encoding="utf-8")

    from_path = load_scenario_suite_schema(suite_file)
    from_str = load_scenario_suite_schema(str(suite_file))

    assert from_path == from_str
    assert from_path["map_size"] == (800, 600)


def test_load_scenario_suite_schema_missing_file_raises(
    tmp_path: Path,
) -> None:
    missing_file = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError):
        _ = load_scenario_suite_schema(missing_file)


def test_load_scenario_suite_schema_invalid_json_raises(
    tmp_path: Path,
) -> None:
    bad_json = tmp_path / "corrupt.json"
    _ = bad_json.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        _ = load_scenario_suite_schema(bad_json)


def test_load_scenario_suite_schema_invalid_schema_includes_path(
    tmp_path: Path,
) -> None:
    invalid_suite = tmp_path / "invalid_suite.json"
    bad_data = _make_suite(map_size=[0, 600])
    _ = invalid_suite.write_text(json.dumps(bad_data), encoding="utf-8")

    with pytest.raises(ValueError, match=r"invalid_suite\.json"):
        _ = load_scenario_suite_schema(invalid_suite)

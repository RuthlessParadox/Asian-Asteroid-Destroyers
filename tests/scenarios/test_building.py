from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest
from kesslergame import Scenario

from asian_asteroid_destroyers.game_settings import (
    MAX_ASTEROID_SIZE,
    MIN_ASTEROID_SIZE,
)
from asian_asteroid_destroyers.scenarios import (
    ScenarioConfig,
    build_scenario_suite,
    load_scenario_suite_from_path,
)

if TYPE_CHECKING:
    from pathlib import Path

    from asian_asteroid_destroyers.json_io import JsonObject
    from asian_asteroid_destroyers.scenarios import (
        AsteroidGroupSchema,
        ScenarioEntrySchema,
        ScenarioSuiteSchema,
        ZoneSchema,
    )


def _asteroid_states(scenario: Scenario) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], scenario.asteroid_states)


def _asteroid_position(state: dict[str, object]) -> tuple[float, float]:
    raw_position = state["position"]
    assert (
        isinstance(raw_position, tuple)
        and len(
            raw_position,  # pyright: ignore[reportUnknownArgumentType]
        )
        == 2
    )
    x, y = raw_position  # pyright: ignore[reportUnknownVariableType]
    assert isinstance(x, (int, float)) and not isinstance(x, bool)
    assert isinstance(y, (int, float)) and not isinstance(y, bool)
    return x, y


def _asteroid_float(state: dict[str, object], key: str) -> float:
    raw_value = state[key]
    assert isinstance(raw_value, (int, float)) and not isinstance(
        raw_value,
        bool,
    )
    return raw_value


def _asteroid_int(state: dict[str, object], key: str) -> int:
    raw_value = state[key]
    assert isinstance(raw_value, int) and not isinstance(raw_value, bool)
    return raw_value


def _make_zone(
    *,
    x_range: tuple[float, float] = (100.0, 300.0),
    y_range: tuple[float, float] = (200.0, 400.0),
) -> ZoneSchema:
    return {
        "x_range": x_range,
        "y_range": y_range,
    }


def _make_group(
    *,
    count: int = 3,
    size: int = MIN_ASTEROID_SIZE,
    speed_range: tuple[float, float] = (50.0, 150.0),
    angle_range: tuple[float, float] = (0.0, 90.0),
    position_zones: list[ZoneSchema] | None = None,
) -> AsteroidGroupSchema:
    resolved_zones = (
        [_make_zone()] if position_zones is None else position_zones
    )
    return {
        "count": count,
        "size": size,
        "speed_range": speed_range,
        "angle_range": angle_range,
        "pos_zones": resolved_zones,
    }


def _make_scenario_entry(
    *,
    name: str = "scene_one",
    time_limit: float = 60.0,
    stop_if_no_ammo: bool = False,
    ammo_limit_multiplier: float | None = None,
    include_ammo_multiplier_key: bool = True,
    asteroid_groups: list[AsteroidGroupSchema] | None = None,
) -> ScenarioEntrySchema:
    resolved_groups = (
        [_make_group()] if asteroid_groups is None else asteroid_groups
    )
    entry: ScenarioEntrySchema = {
        "name": name,
        "time_limit": time_limit,
        "stop_if_no_ammo": stop_if_no_ammo,
        "asteroid_groups": resolved_groups,
    }
    if include_ammo_multiplier_key:
        entry["ammo_limit_multiplier"] = ammo_limit_multiplier
    return entry


def _make_schema(
    *,
    map_size: tuple[int, int] = (1000, 800),
    ship_spawn: tuple[float, float] = (500.0, 400.0),
    ship_heading: float = 90.0,
    opponent_spawn: tuple[float, float] = (500.0, 400.0),
    opponent_heading: float = 270.0,
    scenarios: list[ScenarioEntrySchema] | None = None,
) -> ScenarioSuiteSchema:
    resolved_scenarios = (
        [_make_scenario_entry()] if scenarios is None else scenarios
    )
    return {
        "map_size": map_size,
        "ship_spawn": ship_spawn,
        "ship_heading": ship_heading,
        "opponent_spawn": opponent_spawn,
        "opponent_heading": opponent_heading,
        "scenarios": resolved_scenarios,
    }


def _schema_to_json_payload(schema: ScenarioSuiteSchema) -> JsonObject:
    return {
        "map_size": list(schema["map_size"]),
        "ship_spawn": list(schema["ship_spawn"]),
        "ship_heading": schema["ship_heading"],
        "opponent_spawn": {
            "mode": "manual",
            "position": list(schema["opponent_spawn"]),
            "heading": schema["opponent_heading"],
        },
        "scenarios": [
            {
                "name": entry["name"],
                "time_limit": entry["time_limit"],
                "stop_if_no_ammo": entry["stop_if_no_ammo"],
                **(
                    {"ammo_limit_multiplier": entry["ammo_limit_multiplier"]}
                    if "ammo_limit_multiplier" in entry
                    else {}
                ),
                "asteroid_groups": [
                    {
                        "count": group["count"],
                        "size": group["size"],
                        "speed_range": list(group["speed_range"]),
                        "angle_range": list(group["angle_range"]),
                        "pos_zones": [
                            {
                                "x_range": list(zone["x_range"]),
                                "y_range": list(zone["y_range"]),
                            }
                            for zone in group["pos_zones"]
                        ],
                    }
                    for group in entry["asteroid_groups"]
                ],
            }
            for entry in schema["scenarios"]
        ],
    }


def test_build_scenario_suite_maps_metadata_and_ships() -> None:
    schema = _make_schema(
        map_size=(1280, 720),
        ship_spawn=(240.0, 360.0),
        ship_heading=45.0,
        opponent_spawn=(1040.0, 360.0),
        opponent_heading=225.0,
        scenarios=[
            _make_scenario_entry(
                name="first_wave",
                time_limit=30.0,
                stop_if_no_ammo=False,
                include_ammo_multiplier_key=False,
            ),
            _make_scenario_entry(
                name="second_wave",
                time_limit=90.0,
                stop_if_no_ammo=True,
                ammo_limit_multiplier=1.5,
            ),
        ],
    )
    config = ScenarioConfig(
        schema=schema,
        seed=42,
        is_deterministic=True,
    )

    suite = build_scenario_suite(config)

    assert len(suite) == 2
    assert all(isinstance(item, Scenario) for item in suite)

    first = suite[0]
    assert first.name == "first_wave"
    assert first.map_size == (1280, 720)
    assert first.time_limit == 30.0
    assert first.stop_if_no_ammo is False
    assert first.bullet_limit == -1
    assert first.ship_states == [
        {
            "position": (240.0, 360.0),
            "angle": 45.0,
            "lives": 3,
            "team": 0,
        },
        {
            "position": (1040.0, 360.0),
            "angle": 225.0,
            "lives": 3,
            "team": 1,
        },
    ]

    second = suite[1]
    assert second.name == "second_wave"
    assert second.time_limit == 90.0
    assert second.stop_if_no_ammo is True
    assert second.bullet_limit > 0
    assert second.ship_states == first.ship_states


def test_build_scenario_suite_empty_scenarios_returns_empty_list() -> None:
    schema = _make_schema(scenarios=[])

    suite = build_scenario_suite(
        ScenarioConfig(schema=schema, seed=12, is_deterministic=False)
    )

    assert suite == []


def test_opponent_spawn_changes_do_not_affect_asteroid_rng() -> None:
    group = _make_group(
        count=10,
        size=2,
        speed_range=(40.0, 200.0),
        angle_range=(0.0, 360.0),
        position_zones=[
            _make_zone(x_range=(100.0, 400.0), y_range=(100.0, 500.0)),
            _make_zone(x_range=(600.0, 900.0), y_range=(200.0, 700.0)),
        ],
    )
    schema_a = _make_schema(
        ship_spawn=(200.0, 400.0),
        ship_heading=0.0,
        opponent_spawn=(800.0, 400.0),
        opponent_heading=180.0,
        scenarios=[_make_scenario_entry(asteroid_groups=[group])],
    )
    schema_b = _make_schema(
        ship_spawn=(150.0, 250.0),
        ship_heading=90.0,
        opponent_spawn=(950.0, 750.0),
        opponent_heading=-45.0,
        scenarios=[_make_scenario_entry(asteroid_groups=[group])],
    )

    states_a = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema_a, seed=77, is_deterministic=False)
        )[0]
    )
    states_b = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema_b, seed=77, is_deterministic=False)
        )[0]
    )

    assert states_a == states_b


def test_stochastic_rng_advances_sequentially_across_scenarios() -> None:
    group_a = _make_group(
        count=6,
        size=2,
        speed_range=(40.0, 200.0),
        angle_range=(0.0, 360.0),
        position_zones=[
            _make_zone(x_range=(100.0, 400.0), y_range=(100.0, 500.0))
        ],
    )
    group_b = _make_group(
        count=6,
        size=2,
        speed_range=(40.0, 200.0),
        angle_range=(0.0, 360.0),
        position_zones=[
            _make_zone(x_range=(500.0, 900.0), y_range=(200.0, 700.0))
        ],
    )
    suite_schema = _make_schema(
        scenarios=[
            _make_scenario_entry(name="scene_a", asteroid_groups=[group_a]),
            _make_scenario_entry(name="scene_b", asteroid_groups=[group_b]),
        ]
    )
    solo_schema = _make_schema(
        scenarios=[
            _make_scenario_entry(name="scene_b", asteroid_groups=[group_b])
        ]
    )

    suite = build_scenario_suite(
        ScenarioConfig(schema=suite_schema, seed=303, is_deterministic=False)
    )
    solo = build_scenario_suite(
        ScenarioConfig(schema=solo_schema, seed=303, is_deterministic=False)
    )

    assert _asteroid_states(suite[1]) != _asteroid_states(solo[0])


def test_build_scenario_suite_optional_none_ammo_multiplier_defaults_unlimited() -> (
    None
):
    schema = _make_schema(
        scenarios=[
            _make_scenario_entry(
                stop_if_no_ammo=False,
                ammo_limit_multiplier=None,
                include_ammo_multiplier_key=True,
            )
        ]
    )

    suite = build_scenario_suite(
        ScenarioConfig(schema=schema, seed=7, is_deterministic=True)
    )

    assert suite[0].stop_if_no_ammo is False
    assert suite[0].bullet_limit == -1


def test_build_scenario_suite_default_none_seed_produces_valid_scenario() -> (
    None
):
    group = _make_group(
        count=4,
        size=2,
        speed_range=(25.0, 100.0),
        angle_range=(0.0, 180.0),
        position_zones=[
            _make_zone(x_range=(100.0, 300.0), y_range=(100.0, 300.0))
        ],
    )
    schema = _make_schema(
        scenarios=[_make_scenario_entry(asteroid_groups=[group])]
    )

    suite = build_scenario_suite(ScenarioConfig(schema=schema))

    assert len(suite) == 1
    states = _asteroid_states(suite[0])
    assert len(states) == 4
    for state in states:
        position_x, position_y = _asteroid_position(state)
        speed = _asteroid_float(state, "speed")
        angle = _asteroid_float(state, "angle")
        assert 100.0 <= position_x <= 300.0
        assert 100.0 <= position_y <= 300.0
        assert 25.0 <= speed <= 100.0
        assert 0.0 <= angle <= 180.0
        assert _asteroid_int(state, "size") == 2


def test_deterministic_mode_uses_midpoints_and_cycles_zones() -> None:
    zones = [
        _make_zone(x_range=(100.0, 200.0), y_range=(50.0, 150.0)),
        _make_zone(x_range=(500.0, 700.0), y_range=(300.0, 500.0)),
    ]
    group = _make_group(
        count=3,
        size=MAX_ASTEROID_SIZE,
        speed_range=(20.0, 80.0),
        angle_range=(10.0, 50.0),
        position_zones=zones,
    )
    schema = _make_schema(
        scenarios=[_make_scenario_entry(asteroid_groups=[group])]
    )

    suite_a = build_scenario_suite(
        ScenarioConfig(schema=schema, seed=1, is_deterministic=True)
    )
    suite_b = build_scenario_suite(
        ScenarioConfig(schema=schema, seed=999, is_deterministic=True)
    )

    states_a = _asteroid_states(suite_a[0])
    states_b = _asteroid_states(suite_b[0])

    expected_positions = [
        (150.0, 100.0),
        (600.0, 400.0),
        (150.0, 100.0),
    ]
    assert len(states_a) == 3
    assert states_a == states_b

    for state, expected_position in zip(
        states_a,
        expected_positions,
        strict=True,
    ):
        assert _asteroid_position(state) == pytest.approx(expected_position)
        assert _asteroid_float(state, "speed") == pytest.approx(50.0)
        assert _asteroid_float(state, "angle") == pytest.approx(30.0)
        assert _asteroid_int(state, "size") == MAX_ASTEROID_SIZE


def test_stochastic_mode_reproducible_for_same_seed_and_varies_across_seeds() -> (
    None
):
    zones = [
        _make_zone(x_range=(120.0, 240.0), y_range=(180.0, 260.0)),
        _make_zone(x_range=(600.0, 780.0), y_range=(420.0, 560.0)),
    ]
    group = _make_group(
        count=12,
        size=2,
        speed_range=(40.0, 220.0),
        angle_range=(15.0, 345.0),
        position_zones=zones,
    )
    schema = _make_schema(
        scenarios=[_make_scenario_entry(asteroid_groups=[group])]
    )

    first_run = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=123, is_deterministic=False)
        )[0]
    )
    second_run = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=123, is_deterministic=False)
        )[0]
    )
    other_seed_run = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=456, is_deterministic=False)
        )[0]
    )

    assert first_run == second_run
    assert first_run != other_seed_run


def test_stochastic_single_group_with_multiple_zones_selects_across_zones() -> (
    None
):
    left_zone = _make_zone(x_range=(50.0, 150.0), y_range=(100.0, 200.0))
    right_zone = _make_zone(x_range=(750.0, 850.0), y_range=(500.0, 600.0))
    group = _make_group(
        count=30,
        size=2,
        speed_range=(30.0, 120.0),
        angle_range=(0.0, 360.0),
        position_zones=[left_zone, right_zone],
    )
    schema = _make_schema(
        scenarios=[_make_scenario_entry(asteroid_groups=[group])]
    )

    states = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=314, is_deterministic=False)
        )[0]
    )

    assert len(states) == 30

    in_left = 0
    in_right = 0
    for state in states:
        position_x, position_y = _asteroid_position(state)
        on_left = 50.0 <= position_x <= 150.0 and 100.0 <= position_y <= 200.0
        on_right = (
            750.0 <= position_x <= 850.0 and 500.0 <= position_y <= 600.0
        )
        assert on_left or on_right
        if on_left:
            in_left += 1
        if on_right:
            in_right += 1

    assert in_left > 0
    assert in_right > 0


def test_stochastic_outputs_respect_bounds_and_multiple_groups() -> None:
    zone_a = _make_zone(x_range=(50.0, 150.0), y_range=(50.0, 150.0))
    zone_b = _make_zone(x_range=(700.0, 850.0), y_range=(500.0, 650.0))
    group_one = _make_group(
        count=6,
        size=1,
        speed_range=(10.0, 75.0),
        angle_range=(0.0, 180.0),
        position_zones=[zone_a],
    )
    group_two = _make_group(
        count=8,
        size=3,
        speed_range=(100.0, 250.0),
        angle_range=(180.0, 360.0),
        position_zones=[zone_b],
    )
    schema = _make_schema(
        scenarios=[
            _make_scenario_entry(asteroid_groups=[group_one, group_two])
        ]
    )

    states = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=2026, is_deterministic=False)
        )[0]
    )

    assert len(states) == 14

    for state in states[:6]:
        position_x, position_y = _asteroid_position(state)
        speed = _asteroid_float(state, "speed")
        angle = _asteroid_float(state, "angle")
        assert 50.0 <= position_x <= 150.0
        assert 50.0 <= position_y <= 150.0
        assert 10.0 <= speed <= 75.0
        assert 0.0 <= angle <= 180.0
        assert _asteroid_int(state, "size") == 1

    for state in states[6:]:
        position_x, position_y = _asteroid_position(state)
        speed = _asteroid_float(state, "speed")
        angle = _asteroid_float(state, "angle")
        assert 700.0 <= position_x <= 850.0
        assert 500.0 <= position_y <= 650.0
        assert 100.0 <= speed <= 250.0
        assert 180.0 <= angle <= 360.0
        assert _asteroid_int(state, "size") == 3


def test_zero_count_group_contributes_no_states_alongside_active_group() -> (
    None
):
    empty_group = _make_group(
        count=0,
        size=4,
        speed_range=(10.0, 20.0),
        angle_range=(0.0, 10.0),
        position_zones=[
            _make_zone(x_range=(10.0, 20.0), y_range=(10.0, 20.0))
        ],
    )
    active_group = _make_group(
        count=2,
        size=2,
        speed_range=(90.0, 90.0),
        angle_range=(120.0, 120.0),
        position_zones=[
            _make_zone(x_range=(300.0, 300.0), y_range=(250.0, 250.0))
        ],
    )
    schema = _make_schema(
        scenarios=[
            _make_scenario_entry(asteroid_groups=[empty_group, active_group])
        ]
    )

    states = _asteroid_states(
        build_scenario_suite(
            ScenarioConfig(schema=schema, seed=11, is_deterministic=False)
        )[0]
    )

    assert len(states) == 2
    assert all(
        _asteroid_position(state) == pytest.approx((300.0, 250.0))
        and _asteroid_float(state, "speed") == pytest.approx(90.0)
        and _asteroid_float(state, "angle") == pytest.approx(120.0)
        and _asteroid_int(state, "size") == 2
        for state in states
    )


def test_point_ranges_work_in_deterministic_and_stochastic_modes() -> None:
    point_group = _make_group(
        count=4,
        size=2,
        speed_range=(125.0, 125.0),
        angle_range=(270.0, 270.0),
        position_zones=[
            _make_zone(x_range=(400.0, 400.0), y_range=(350.0, 350.0))
        ],
    )
    schema = _make_schema(
        scenarios=[_make_scenario_entry(asteroid_groups=[point_group])]
    )

    for deterministic in (False, True):
        states = _asteroid_states(
            build_scenario_suite(
                ScenarioConfig(
                    schema=schema, seed=55, is_deterministic=deterministic
                )
            )[0]
        )
        assert len(states) == 4
        for state in states:
            assert _asteroid_position(state) == pytest.approx((400.0, 350.0))
            assert _asteroid_float(state, "speed") == pytest.approx(125.0)
            assert _asteroid_float(state, "angle") == pytest.approx(270.0)
            assert _asteroid_int(state, "size") == 2


def test_built_scenarios_instantiate_kessler_asteroids_and_ships() -> None:
    schema = _make_schema(
        map_size=(1000, 800),
        ship_spawn=(200.0, 400.0),
        ship_heading=0.0,
        opponent_spawn=(800.0, 400.0),
        opponent_heading=180.0,
        scenarios=[
            _make_scenario_entry(
                asteroid_groups=[
                    _make_group(
                        count=3,
                        size=2,
                        speed_range=(50.0, 120.0),
                        angle_range=(10.0, 80.0),
                        position_zones=[
                            _make_zone(
                                x_range=(100.0, 400.0),
                                y_range=(100.0, 300.0),
                            )
                        ],
                    )
                ]
            )
        ],
    )

    scenario = build_scenario_suite(
        ScenarioConfig(schema=schema, seed=88, is_deterministic=False)
    )[0]

    asteroids = scenario.asteroids()
    ships = scenario.ships()

    assert len(asteroids) == 3
    assert len(ships) == 2

    player, opponent = ships
    assert player.position == pytest.approx((200.0, 400.0))
    assert player.heading == pytest.approx(0.0)
    assert player.team == 0
    assert player.lives == 3
    assert player.bullets_remaining == -1

    assert opponent.position == pytest.approx((800.0, 400.0))
    assert opponent.heading == pytest.approx(180.0)
    assert opponent.team == 1
    assert opponent.lives == 3
    assert opponent.bullets_remaining == -1


def test_load_scenario_suite_from_path_accepts_path_and_str(
    tmp_path: Path,
) -> None:
    schema = _make_schema(
        ship_spawn=(150.0, 400.0),
        ship_heading=30.0,
        opponent_spawn=(850.0, 400.0),
        opponent_heading=210.0,
        scenarios=[
            _make_scenario_entry(
                name="from_file",
                asteroid_groups=[
                    _make_group(
                        count=2,
                        size=1,
                        speed_range=(60.0, 60.0),
                        angle_range=(30.0, 30.0),
                        position_zones=[
                            _make_zone(
                                x_range=(200.0, 200.0),
                                y_range=(150.0, 150.0),
                            )
                        ],
                    )
                ],
            )
        ],
    )
    json_path = tmp_path / "suite.json"
    _ = json_path.write_text(
        json.dumps(_schema_to_json_payload(schema)),
        encoding="utf-8",
    )

    from_path = load_scenario_suite_from_path(
        json_path,
        seed=10,
        is_deterministic=True,
    )
    from_str = load_scenario_suite_from_path(
        str(json_path),
        seed=10,
        is_deterministic=True,
    )

    states_from_path = _asteroid_states(from_path[0])
    states_from_str = _asteroid_states(from_str[0])

    assert len(from_path) == 1
    assert from_path[0].name == "from_file"
    assert from_path[0].ship_states == from_str[0].ship_states
    assert from_path[0].ship_states == [
        {
            "position": (150.0, 400.0),
            "angle": 30.0,
            "lives": 3,
            "team": 0,
        },
        {
            "position": (850.0, 400.0),
            "angle": 210.0,
            "lives": 3,
            "team": 1,
        },
    ]
    assert states_from_path == states_from_str
    assert _asteroid_position(states_from_path[0]) == pytest.approx(
        (200.0, 150.0)
    )

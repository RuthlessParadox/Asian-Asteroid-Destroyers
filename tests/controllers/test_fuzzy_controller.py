from __future__ import annotations

import math
from typing import TYPE_CHECKING

from hypothesis import given, settings, strategies as st
from kesslergame.ship import Ship
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.chromosomes import (
    get_default_controller_template,
)
from asian_asteroid_destroyers.controllers import FuzzyController
from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    KesslerGameSettings,
)

if TYPE_CHECKING:
    from kesslergame.state_models import AsteroidDataList


def _make_ship_state(
    *,
    ship_id: int = 1,
    position: tuple[float, float] = (500.0, 400.0),
    heading: float = 0.0,
    speed: float = 0.0,
    bullets_remaining: int = -1,
    mines_remaining: int = 5,
) -> ShipState:
    ship = Ship(
        ship_id=ship_id,
        position=position,
        angle=heading,
        bullets_remaining=bullets_remaining,
        mines_remaining=mines_remaining,
    )
    ship.speed = speed
    radians = math.radians(heading)
    ship.vx = math.cos(radians) * speed
    ship.vy = math.sin(radians) * speed
    ship.update_state()
    return ShipState(ship.ownstate)


def _make_asteroid_data(
    *,
    x: float = 650.0,
    y: float = 400.0,
    vx: float = 0.0,
    vy: float = 0.0,
    size: int = 3,
    mass: float = 200.0,
    radius: float = 30.0,
) -> AsteroidDataList:
    return [x, y, vx, vy, size, mass, radius]


def _make_game_state(
    *,
    ship_state: ShipState,
    asteroids: list[AsteroidDataList] | None = None,
    time: float = 10.0,
    frame: int = 300,
    map_size: tuple[int, int] = (1000, 800),
    delta_time: float = 1.0 / 30.0,
) -> GameState:
    return GameState(
        ships=[ship_state.compact[:13]],
        asteroids=asteroids if asteroids is not None else [],
        bullets=[],
        mines=[],
        map_size=map_size,
        time_limit=120.0,
        time=time,
        frame=frame,
        delta_time=delta_time,
        frame_rate=1.0 / delta_time,
        random_asteroid_splits=False,
        competition_safe_mode=True,
    )


def test_controller_properties_and_ship_id_setter() -> None:
    chromosome = get_default_controller_template()
    controller = FuzzyController(chromosome=chromosome)

    assert controller.name == "AsianAsteroidDestroyersFuzzy"
    assert controller.ship_id == 0
    assert controller.settings == DEFAULT_GAME_SETTINGS

    controller.ship_id = 42
    assert controller.ship_id == 42

    custom_settings = KesslerGameSettings(max_thrust=250.0, max_turn_rate=90.0)
    custom_controller = FuzzyController(
        chromosome=chromosome,
        name="IteratingController",
        settings=custom_settings,
    )
    assert custom_controller.name == "IteratingController"
    assert custom_controller.settings == custom_settings


def test_empty_asteroid_field_returns_safe_bounded_actions() -> None:
    controller = FuzzyController(chromosome=get_default_controller_template())
    ship_state = _make_ship_state(bullets_remaining=-1, mines_remaining=3)
    game_state = _make_game_state(ship_state=ship_state, asteroids=[])

    thrust, turn_rate, fire, drop_mine = controller.actions(
        ship_state,
        game_state,
    )

    assert isinstance(thrust, float)
    assert isinstance(turn_rate, float)
    assert isinstance(fire, bool)
    assert isinstance(drop_mine, bool)
    assert math.isfinite(thrust)
    assert math.isfinite(turn_rate)
    assert (
        -controller.settings.max_thrust
        <= thrust
        <= controller.settings.max_thrust
    )
    assert (
        -controller.settings.max_turn_rate
        <= turn_rate
        <= controller.settings.max_turn_rate
    )
    assert fire is False
    assert drop_mine is False


def test_zero_ammo_blocks_firing_and_mining_while_minus_one_allows() -> None:
    chromosome = get_default_controller_template()
    asteroid = _make_asteroid_data(x=560.0, y=400.0, radius=30.0)

    depleted_controller = FuzzyController(chromosome=chromosome)
    depleted_ship = _make_ship_state(
        position=(500.0, 400.0),
        heading=0.0,
        bullets_remaining=0,
        mines_remaining=0,
    )
    _, _, fire_zero, mine_zero = depleted_controller.actions(
        depleted_ship,
        _make_game_state(ship_state=depleted_ship, asteroids=[asteroid]),
    )
    assert fire_zero is False
    assert mine_zero is False

    unlimited_controller = FuzzyController(chromosome=chromosome)
    unlimited_ship = _make_ship_state(
        position=(500.0, 400.0),
        heading=0.0,
        bullets_remaining=-1,
        mines_remaining=-1,
    )
    _, _, fire_inf, mine_inf = unlimited_controller.actions(
        unlimited_ship,
        _make_game_state(ship_state=unlimited_ship, asteroids=[asteroid]),
    )
    assert isinstance(fire_inf, bool)
    assert isinstance(mine_inf, bool)


def test_action_cooldown_blocks_repeat_within_window() -> None:
    game_settings = KesslerGameSettings(
        bullet_cooldown=0.25,
        mine_cooldown=1.0,
    )
    controller = FuzzyController(
        chromosome=get_default_controller_template(),
        settings=game_settings,
    )
    ship_state = _make_ship_state(
        position=(500.0, 400.0),
        heading=0.0,
        bullets_remaining=10,
        mines_remaining=5,
    )
    asteroid = _make_asteroid_data(x=560.0, y=400.0, radius=30.0)

    _, _, fire_initial, mine_initial = controller.actions(
        ship_state,
        _make_game_state(
            ship_state=ship_state,
            asteroids=[asteroid],
            time=2.0,
        ),
    )
    assert isinstance(fire_initial, bool)
    assert isinstance(mine_initial, bool)

    _, _, fire_during_cooldown, mine_during_cooldown = controller.actions(
        ship_state,
        _make_game_state(
            ship_state=ship_state,
            asteroids=[asteroid],
            time=2.1,
        ),
    )
    if fire_initial:
        assert fire_during_cooldown is False
    if mine_initial:
        assert mine_during_cooldown is False


@settings(max_examples=25, deadline=None)
@given(
    ship_x=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False),
    ship_y=st.floats(min_value=0.0, max_value=800.0, allow_nan=False),
    heading=st.floats(min_value=-720.0, max_value=720.0, allow_nan=False),
    speed=st.floats(min_value=0.0, max_value=240.0, allow_nan=False),
    bullets=st.integers(min_value=-1, max_value=50),
    mines=st.integers(min_value=-1, max_value=10),
    sim_time=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False),
    asteroid_specs=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1000.0, allow_nan=False),
            st.floats(min_value=0.0, max_value=800.0, allow_nan=False),
            st.floats(min_value=-400.0, max_value=400.0, allow_nan=False),
            st.floats(min_value=-400.0, max_value=400.0, allow_nan=False),
            st.integers(min_value=1, max_value=4),
            st.floats(min_value=5.0, max_value=50.0, allow_nan=False),
        ),
        min_size=0,
        max_size=6,
    ),
)
def test_actions_invariants_under_arbitrary_inputs(
    ship_x: float,
    ship_y: float,
    heading: float,
    speed: float,
    bullets: int,
    mines: int,
    sim_time: float,
    asteroid_specs: list[tuple[float, float, float, float, int, float]],
) -> None:
    controller = FuzzyController(chromosome=get_default_controller_template())
    ship_state = _make_ship_state(
        position=(ship_x, ship_y),
        heading=heading,
        speed=speed,
        bullets_remaining=bullets,
        mines_remaining=mines,
    )
    asteroids = [
        _make_asteroid_data(
            x=ax,
            y=ay,
            vx=avx,
            vy=avy,
            size=size,
            mass=float(size) * 50.0,
            radius=radius,
        )
        for ax, ay, avx, avy, size, radius in asteroid_specs
    ]
    game_state = _make_game_state(
        ship_state=ship_state,
        asteroids=asteroids,
        time=sim_time,
    )

    thrust, turn_rate, fire, drop_mine = controller.actions(
        ship_state,
        game_state,
    )

    assert isinstance(thrust, float)
    assert isinstance(turn_rate, float)
    assert isinstance(fire, bool)
    assert isinstance(drop_mine, bool)
    assert math.isfinite(thrust)
    assert math.isfinite(turn_rate)
    assert (
        -controller.settings.max_thrust
        <= thrust
        <= controller.settings.max_thrust
    )
    assert (
        -controller.settings.max_turn_rate
        <= turn_rate
        <= controller.settings.max_turn_rate
    )
    if bullets == 0:
        assert fire is False
    if mines == 0:
        assert drop_mine is False
    if not asteroids:
        assert fire is False
        assert drop_mine is False

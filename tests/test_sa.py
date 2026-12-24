from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from kesslergame.state_models import GameState, ShipState, ShipView

from asian_asteroid_destroyers.sa import (
    AgentShip,
    OpponentShipView,
    SituationalAwareness,
)

if TYPE_CHECKING:
    from kesslergame.state_models import (
        AsteroidDataList,
        BulletDataList,
        MineDataList,
        ShipDataList,
    )

_SHOT_WEIGHTS_BY_SIZE: tuple[int, int, int, int] = (1, 4, 13, 40)


def _make_ship_data(
    *,
    position: tuple[float, float] = (0.0, 0.0),
    velocity: tuple[float, float] = (0.0, 0.0),
    speed: float = 0.0,
    heading: float = 0.0,
    mass: float = 100.0,
    radius: float = 20.0,
    ship_id: int = 1,
    team: int = 1,
    is_respawning: bool = False,
    lives_remaining: int = 3,
    deaths: int = 0,
    bullets_remaining: int = 100,
    mines_remaining: int = 3,
    can_fire: bool = True,
    fire_cooldown: float = 0.0,
    fire_rate: float = 5.0,
    can_deploy_mine: bool = True,
    mine_cooldown: float = 0.0,
    mine_deploy_rate: float = 1.0,
    respawn_time_left: float = 0.0,
    respawn_time: float = 3.0,
    thrust_range: tuple[float, float] = (0.0, 200.0),
    turn_rate_range: tuple[float, float] = (-180.0, 180.0),
    max_speed: float = 300.0,
    drag: float = 0.0,
) -> ShipDataList:
    return [
        position[0],
        position[1],
        velocity[0],
        velocity[1],
        speed,
        heading,
        mass,
        radius,
        ship_id,
        team,
        is_respawning,
        lives_remaining,
        deaths,
        bullets_remaining,
        mines_remaining,
        can_fire,
        fire_cooldown,
        fire_rate,
        can_deploy_mine,
        mine_cooldown,
        mine_deploy_rate,
        respawn_time_left,
        respawn_time,
        thrust_range[0],
        thrust_range[1],
        turn_rate_range[0],
        turn_rate_range[1],
        max_speed,
        drag,
    ]


def _make_asteroid_data(
    *,
    position: tuple[float, float] = (100.0, 0.0),
    velocity: tuple[float, float] = (0.0, 0.0),
    size: int = 1,
    mass: float = 25.0,
    radius: float = 12.0,
) -> AsteroidDataList:
    return [
        position[0],
        position[1],
        velocity[0],
        velocity[1],
        size,
        mass,
        radius,
    ]


def _make_bullet_data(
    *,
    position: tuple[float, float] = (50.0, 0.0),
    velocity: tuple[float, float] = (200.0, 0.0),
    tail_delta: tuple[float, float] = (-10.0, 0.0),
    heading: float = 0.0,
    mass: float = 1.0,
    length: float = 10.0,
) -> BulletDataList:
    return [
        position[0],
        position[1],
        velocity[0],
        velocity[1],
        tail_delta[0],
        tail_delta[1],
        heading,
        mass,
        length,
    ]


def _make_mine_data(
    *,
    position: tuple[float, float] = (25.0, 25.0),
    mass: float = 5.0,
    fuse_time: float = 5.0,
    remaining_time: float = 3.5,
) -> MineDataList:
    return [
        position[0],
        position[1],
        mass,
        fuse_time,
        remaining_time,
    ]


def _make_game_state(
    *,
    ships: list[ShipDataList] | None = None,
    asteroids: list[AsteroidDataList] | None = None,
    bullets: list[BulletDataList] | None = None,
    mines: list[MineDataList] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time_limit: float = 180.0,
    time: float = 1.0,
    frame: int = 1,
    delta_time: float = 1.0 / 30.0,
    frame_rate: float = 30.0,
    random_asteroid_splits: bool = False,
    competition_safe_mode: bool = True,
) -> GameState:
    active_ships = [_make_ship_data()] if ships is None else ships
    return GameState(
        ships=active_ships,
        asteroids=[] if asteroids is None else asteroids,
        bullets=[] if bullets is None else bullets,
        mines=[] if mines is None else mines,
        map_size=map_size,
        time_limit=time_limit,
        time=time,
        frame=frame,
        delta_time=delta_time,
        frame_rate=frame_rate,
        random_asteroid_splits=random_asteroid_splits,
        competition_safe_mode=competition_safe_mode,
    )


class TestSituationalAwareness:
    @pytest.mark.parametrize("initial_capacity", [0, -4, 1, 8])
    def test_initial_capacity_and_empty_state(
        self,
        initial_capacity: int,
    ) -> None:
        sa = SituationalAwareness(initial_capacity=initial_capacity)

        assert sa.time == 0.0
        assert sa.generation == 0
        assert sa.map_width == 0.0
        assert sa.map_height == 0.0
        assert sa.map_diagonal_length == 0.0
        assert sa.red_ships == []
        assert sa.active_red_ships == ()
        assert sa.asteroid_count == 0
        assert sa.bullet_count == 0
        assert sa.mine_count == 0
        assert sa.asteroid_positions.shape == (0, 2)
        assert sa.asteroid_velocities.shape == (0, 2)
        assert sa.asteroid_sizes.shape == (0,)
        assert sa.asteroid_radii.shape == (0,)
        assert sa.bullet_positions.shape == (0, 2)
        assert sa.bullet_velocities.shape == (0, 2)
        assert sa.bullet_headings.shape == (0,)
        assert sa.mine_positions.shape == (0, 2)
        assert sa.mine_remaining_times.shape == (0,)
        assert sa.agent_ship.asteroid_count == 0
        assert sa.agent_ship.bullet_count == 0
        assert sa.agent_ship.mine_count == 0

    def test_growth_shrinkage_and_generation_progression(self) -> None:
        sa = SituationalAwareness(initial_capacity=1)
        ship_data = _make_ship_data(ship_id=1)
        ship_state = ShipState(ship_data)

        grown_asteroids = [
            _make_asteroid_data(
                position=(i * 10, i * 5),
                velocity=(i, -i),
                size=(i % 4) + 1,
                radius=10 + i,
            )
            for i in range(1, 7)
        ]
        grown_bullets = [
            _make_bullet_data(
                position=(i, i * 2),
                velocity=(100.0 + i, -i),
                heading=i * 10,
            )
            for i in range(5)
        ]
        grown_mines = [
            _make_mine_data(
                position=(i, i * 3),
                fuse_time=5 + i,
                remaining_time=2 + i,
            )
            for i in range(4)
        ]

        game_state = _make_game_state(
            ships=[ship_data],
            asteroids=grown_asteroids,
            bullets=grown_bullets,
            mines=grown_mines,
            map_size=(600, 800),
            time=0.5,
        )
        sa.update(ship_state, game_state)

        generation_after_first = sa.generation
        assert generation_after_first == 1
        assert sa.time == pytest.approx(0.5)
        assert sa.map_width == pytest.approx(600.0)
        assert sa.map_height == pytest.approx(800.0)
        assert sa.map_diagonal_length == pytest.approx(
            math.hypot(600.0, 800.0)
        )
        assert sa.asteroid_count == 6
        assert sa.bullet_count == 5
        assert sa.mine_count == 4
        assert (
            sa.asteroid_positions[0].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([10.0, 5.0])
        )
        assert (
            sa.asteroid_positions[-1].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([60.0, 30.0])
        )
        assert (
            sa.asteroid_velocities[0].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([1.0, -1.0])
        )
        assert sa.asteroid_radii.tolist() == pytest.approx(
            [11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
        )
        assert (
            sa.bullet_positions[-1].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([4.0, 8.0])
        )
        assert (
            sa.bullet_velocities[-1].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([104.0, -4.0])
        )
        assert sa.bullet_headings.tolist() == pytest.approx(
            [0.0, 10.0, 20.0, 30.0, 40.0]
        )
        assert np.allclose(
            sa.mine_positions,
            [[0.0, 0.0], [1.0, 3.0], [2.0, 6.0], [3.0, 9.0]],
        )
        assert sa.mine_remaining_times.tolist() == pytest.approx(
            [2.0, 3.0, 4.0, 5.0]
        )
        assert sa.agent_ship.asteroid_count == 6
        assert sa.agent_ship.bullet_count == 5
        assert sa.agent_ship.mine_count == 4

        shrunk_game_state = _make_game_state(
            ships=[ship_data],
            asteroids=[
                _make_asteroid_data(
                    position=(123.0, 45.0),
                    velocity=(2.0, -3.0),
                    size=2,
                    radius=18.0,
                )
            ],
            bullets=[],
            mines=[],
            map_size=(1200, 1200),
            time=1.0,
        )
        sa.update(ship_state, shrunk_game_state)

        assert sa.generation == generation_after_first + 1
        assert sa.map_diagonal_length == pytest.approx(
            math.hypot(600.0, 800.0)
        )
        assert np.allclose(sa.map_size, [600.0, 800.0])
        assert np.allclose(sa.half_map_size, [300.0, 400.0])
        assert sa.asteroid_count == 1
        assert sa.bullet_count == 0
        assert sa.mine_count == 0
        assert sa.asteroid_positions.shape == (1, 2)
        assert (
            sa.asteroid_positions[0].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([123.0, 45.0])
        )
        assert sa.asteroid_sizes.tolist() == [2]

    def test_large_scene_growth_and_shrinkage_preserves_data_and_ratio(
        self,
    ) -> None:
        sa = SituationalAwareness(initial_capacity=1)
        bullets_remaining = 5000
        ship_data = _make_ship_data(
            ship_id=1, bullets_remaining=bullets_remaining
        )
        ship_state = ShipState(ship_data)

        asteroid_count = 180
        bullet_count = 160
        asteroids = [
            _make_asteroid_data(
                position=(float(i), float(-i)),
                velocity=(0.5 * i, -0.25 * i),
                size=(i % 4) + 1,
                radius=8.0 + (i % 10),
            )
            for i in range(asteroid_count)
        ]
        bullets = [
            _make_bullet_data(
                position=(10.0 + i, 20.0 + i),
                velocity=(150.0, float(i)),
                heading=float((i * 3) % 360),
            )
            for i in range(bullet_count)
        ]

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=asteroids,
                bullets=bullets,
                time=1.0,
            ),
        )

        assert sa.asteroid_positions.shape == (asteroid_count, 2)
        assert sa.bullet_headings.shape == (bullet_count,)
        assert (
            sa.asteroid_positions[-1].tolist()  # pyright: ignore[reportAny]
            == pytest.approx([179.0, -179.0])
        )
        expected_shots = sum(
            _SHOT_WEIGHTS_BY_SIZE[i % 4] for i in range(asteroid_count)
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            bullets_remaining / expected_shots
        )

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=[_make_asteroid_data(position=(7.0, 9.0), size=1)],
                bullets=[],
                time=2.0,
            ),
        )
        assert sa.asteroid_positions.shape == (1, 2)
        assert sa.bullet_positions.shape == (0, 2)
        assert sa.asteroid_sizes.tolist() == [1]
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            bullets_remaining / _SHOT_WEIGHTS_BY_SIZE[0]
        )

    def test_opponent_ship_view_from_view(self) -> None:
        raw = [
            10.0,
            -20.0,
            3.0,
            -4.0,
            5.0,
            90.0,
            50.0,
            24.0,
            77,
            2,
            False,
            2,
            1,
        ]
        view = OpponentShipView.from_view(ShipView(raw))

        assert view == OpponentShipView(
            position=(10.0, -20.0),
            velocity=(3.0, -4.0),
            radius=24.0,
            lives=2,
            speed=5.0,
            heading=90.0,
            id=77,
        )

    def test_red_ships_filters_own_ship_and_clears_when_alone(self) -> None:
        sa = SituationalAwareness()
        own_ship = _make_ship_data(
            position=(0.0, 0.0),
            ship_id=10,
            team=1,
            lives_remaining=3,
        )
        ally_ship = _make_ship_data(
            position=(100.0, 50.0),
            velocity=(10.0, 0.0),
            speed=10.0,
            heading=0.0,
            radius=22.0,
            ship_id=11,
            team=1,
            lives_remaining=2,
        )
        enemy_ship = _make_ship_data(
            position=(-80.0, 40.0),
            velocity=(0.0, -15.0),
            speed=15.0,
            heading=-90.0,
            radius=24.0,
            ship_id=99,
            team=2,
            lives_remaining=1,
        )
        ship_state = ShipState(own_ship)

        multi_ship_state = _make_game_state(
            ships=[own_ship, ally_ship, enemy_ship],
            time=1.0,
        )
        sa.update(ship_state, multi_ship_state)

        assert len(sa.red_ships) == 2
        assert all(ship.id != 10 for ship in sa.red_ships)
        by_id = {ship.id: ship for ship in sa.red_ships}
        assert by_id[99] == OpponentShipView(
            position=(-80.0, 40.0),
            velocity=(0.0, -15.0),
            radius=24.0,
            lives=1,
            speed=15.0,
            heading=-90.0,
            id=99,
        )

        solo_ship_state = _make_game_state(ships=[own_ship], time=2.0)
        sa.update(ship_state, solo_ship_state)
        assert sa.red_ships == []
        assert sa.active_red_ships == ()

    def test_active_red_ships_filters_zero_lives_and_preserves_order(
        self,
    ) -> None:
        sa = SituationalAwareness()
        own_ship = _make_ship_data(ship_id=1, lives_remaining=3)
        ship_a = _make_ship_data(ship_id=2, lives_remaining=2)
        ship_dead_1 = _make_ship_data(ship_id=3, lives_remaining=0)
        ship_b = _make_ship_data(ship_id=4, lives_remaining=1)
        ship_dead_2 = _make_ship_data(ship_id=5, lives_remaining=0)
        ship_state = ShipState(own_ship)

        sa.update(
            ship_state,
            _make_game_state(
                ships=[own_ship, ship_a, ship_dead_1, ship_b, ship_dead_2],
                time=1.0,
            ),
        )

        active = sa.active_red_ships
        assert isinstance(active, tuple)
        assert [ship.id for ship in active] == [2, 4]

    def test_active_red_ships_updates_across_elimination_and_is_snapshot(
        self,
    ) -> None:
        sa = SituationalAwareness()
        own_ship = _make_ship_data(ship_id=1, lives_remaining=3)
        enemy_a = _make_ship_data(ship_id=2, lives_remaining=1)
        enemy_b = _make_ship_data(ship_id=3, lives_remaining=2)
        ship_state = ShipState(own_ship)

        sa.update(
            ship_state,
            _make_game_state(ships=[own_ship, enemy_a, enemy_b], time=1.0),
        )
        first_snapshot = sa.active_red_ships
        assert [ship.id for ship in first_snapshot] == [2, 3]

        enemy_a_eliminated = _make_ship_data(ship_id=2, lives_remaining=0)
        enemy_b_eliminated = _make_ship_data(ship_id=3, lives_remaining=0)
        sa.update(
            ship_state,
            _make_game_state(
                ships=[own_ship, enemy_a_eliminated, enemy_b_eliminated],
                time=2.0,
            ),
        )

        assert [ship.id for ship in first_snapshot] == [2, 3]
        assert sa.active_red_ships == ()


class TestAgentShip:
    def test_ship_state_fields_and_kinematics_across_frames(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(
            position=(12.0, -34.0),
            velocity=(3.0, 4.0),
            radius=18.0,
            lives_remaining=2,
            heading=170.0,
            speed=10.0,
        )
        ship_state = ShipState(ship_data)

        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], time=0.0),
        )
        assert sa.agent_ship.position == (12.0, -34.0)
        assert sa.agent_ship.velocity == (3.0, 4.0)
        assert sa.agent_ship.radius == pytest.approx(18.0)
        assert sa.agent_ship.lives == 2
        assert sa.agent_ship.speed == pytest.approx(10.0)
        assert sa.agent_ship.heading == pytest.approx(170.0)
        assert sa.agent_ship.turn_rate == pytest.approx(170.0)
        assert sa.agent_ship.acceleration == pytest.approx(10.0)

        ship_data_next = _make_ship_data(heading=-170.0, speed=20.0)
        sa.update(
            ShipState(ship_data_next),
            _make_game_state(ships=[ship_data_next], time=0.5),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(40.0)
        assert sa.agent_ship.acceleration == pytest.approx(20.0)
        assert sa.agent_ship.last_position == (12.0, -34.0)
        assert sa.agent_ship.last_heading == pytest.approx(170.0)
        assert sa.agent_ship.last_speed == pytest.approx(10.0)

        ship_data_wrap_back = _make_ship_data(heading=170.0, speed=10.0)
        sa.update(
            ShipState(ship_data_wrap_back),
            _make_game_state(ships=[ship_data_wrap_back], time=1.0),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(-40.0)
        assert sa.agent_ship.acceleration == pytest.approx(-20.0)
        assert sa.agent_ship.last_heading == pytest.approx(-170.0)
        assert sa.agent_ship.last_speed == pytest.approx(20.0)

        sa.update(
            ShipState(ship_data_wrap_back),
            _make_game_state(ships=[ship_data_wrap_back], time=1.0),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(0.0)
        assert sa.agent_ship.acceleration == pytest.approx(0.0)

    def test_bullet_asteroid_equivalent_ratio_special_cases(self) -> None:
        sa = SituationalAwareness()
        ship_with_20_bullets = _make_ship_data(bullets_remaining=20)
        ship_state = ShipState(ship_with_20_bullets)

        sa.update(
            ship_state,
            _make_game_state(ships=[ship_with_20_bullets], asteroids=[]),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == math.inf

        asteroids = [
            _make_asteroid_data(size=1),
            _make_asteroid_data(size=2),
            _make_asteroid_data(size=3),
            _make_asteroid_data(size=4),
        ]
        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_with_20_bullets],
                asteroids=asteroids,
            ),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            20.0 / sum(_SHOT_WEIGHTS_BY_SIZE)
        )

        ship_no_bullets = _make_ship_data(bullets_remaining=0)
        sa.update(
            ShipState(ship_no_bullets),
            _make_game_state(ships=[ship_no_bullets], asteroids=asteroids),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            0.0
        )

        ship_unlimited_bullets = _make_ship_data(bullets_remaining=-1)
        sa.update(
            ShipState(ship_unlimited_bullets),
            _make_game_state(
                ships=[ship_unlimited_bullets],
                asteroids=asteroids,
            ),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == math.inf

    @pytest.mark.parametrize("asteroid_count", [1, 64])
    def test_bullet_ratio_matches_weighted_sizes_across_scales(
        self,
        asteroid_count: int,
    ) -> None:
        sa = SituationalAwareness()
        bullets_remaining = 1000
        ship_data = _make_ship_data(bullets_remaining=bullets_remaining)
        ship_state = ShipState(ship_data)

        asteroids = [
            _make_asteroid_data(size=(i % 4) + 1)
            for i in range(asteroid_count)
        ]
        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], asteroids=asteroids, time=1.0),
        )

        expected_shots = sum(
            _SHOT_WEIGHTS_BY_SIZE[i % 4] for i in range(asteroid_count)
        )
        assert sa.asteroid_count == asteroid_count
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            bullets_remaining / expected_shots
        )

    def test_bullet_ratio_invalidates_when_sizes_change_at_fixed_count(
        self,
    ) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(bullets_remaining=40)
        ship_state = ShipState(ship_data)

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=[_make_asteroid_data(size=1) for _ in range(4)],
                time=1.0,
            ),
        )
        first_ratio = sa.agent_ship.bullet_asteroid_equivalent_ratio
        generation_after_first = sa.generation

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=[_make_asteroid_data(size=4) for _ in range(4)],
                time=2.0,
            ),
        )
        assert sa.generation > generation_after_first
        assert first_ratio == pytest.approx(40.0 / 4)
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            40.0 / 160
        )

    def test_bullet_ratio_updates_on_bullet_count_change_and_direct_update(
        self,
    ) -> None:
        sa = SituationalAwareness()
        asteroids = [_make_asteroid_data(size=2) for _ in range(2)]
        shots_needed = 2 * _SHOT_WEIGHTS_BY_SIZE[1]

        ship_data_16 = _make_ship_data(bullets_remaining=16)
        sa.update(
            ShipState(ship_data_16),
            _make_game_state(
                ships=[ship_data_16],
                asteroids=asteroids,
                time=1.0,
            ),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            16.0 / shots_needed
        )

        ship_data_24 = _make_ship_data(bullets_remaining=24)
        sa.update(
            ShipState(ship_data_24),
            _make_game_state(
                ships=[ship_data_24],
                asteroids=asteroids,
                time=2.0,
            ),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            24.0 / shots_needed
        )

        standalone_ship = AgentShip()
        ship_data_32 = _make_ship_data(bullets_remaining=32)
        standalone_ship.update(
            _make_game_state(
                ships=[ship_data_32],
                asteroids=asteroids,
                time=1.0,
            ),
            ShipState(ship_data_32),
            sa,
        )
        assert (
            standalone_ship.bullet_asteroid_equivalent_ratio
            == pytest.approx(32.0 / shots_needed)
        )

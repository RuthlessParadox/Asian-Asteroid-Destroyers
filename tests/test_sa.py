from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.sa import (
    OpponentShipView,
    SituationalAwareness,
    SituationalAwarenessMetrics,
)

if TYPE_CHECKING:
    from kesslergame.state_models import (
        AsteroidDataList,
        BulletDataList,
        MineDataList,
        ShipDataList,
    )


_POSITION_COORDINATES = st.floats(
    min_value=-500.0,
    max_value=500.0,
    allow_nan=False,
    allow_infinity=False,
)
_VELOCITY_COORDINATES = st.floats(
    min_value=-100.0,
    max_value=100.0,
    allow_nan=False,
    allow_infinity=False,
)
_RADIUS_VALUE = st.floats(
    min_value=1.0,
    max_value=60.0,
    allow_nan=False,
    allow_infinity=False,
)
_ANGLE_DEGREES = st.floats(
    min_value=-360.0,
    max_value=360.0,
    allow_nan=False,
    allow_infinity=False,
)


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
    mass: float = 10.0,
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
        assert sa.map_width == 0.0
        assert sa.map_height == 0.0
        assert sa.map_diagonal_length == 0.0
        assert sa.size_ratio_threshold == 2.0
        assert sa.red_ships == []
        assert sa.asteroid_positions.shape == (0, 2)
        assert sa.asteroid_velocities.shape == (0, 2)
        assert sa.asteroid_sizes.shape == (0,)
        assert sa.asteroid_radii.shape == (0,)
        assert sa.bullet_positions.shape == (0, 2)
        assert sa.bullet_velocities.shape == (0, 2)
        assert sa.bullet_headings.shape == (0,)
        assert sa.mine_positions.shape == (0, 2)
        assert sa.mine_fuse_times.shape == (0,)
        assert sa.mine_remaining_times.shape == (0,)
        assert len(sa.agent_ship.asteroids) == 0
        assert len(sa.agent_ship.bullets) == 0
        assert len(sa.agent_ship.mines) == 0

    def test_growth_and_shrinkage_avoids_stale_tail_entities(self) -> None:
        sa = SituationalAwareness(initial_capacity=1)
        ship_data = _make_ship_data(ship_id=1)
        ship_state = ShipState(ship_data)

        grown_asteroids = [
            _make_asteroid_data(
                position=(float(i * 10), float(i * 5)),
                velocity=(float(i), -float(i)),
                size=(i % 4) + 1,
                radius=10.0 + float(i),
            )
            for i in range(1, 7)
        ]
        grown_bullets = [
            _make_bullet_data(position=(float(i), 0.0), heading=float(i * 10))
            for i in range(5)
        ]
        grown_mines = [
            _make_mine_data(
                position=(float(i), float(i)),
                fuse_time=5.0 + float(i),
                remaining_time=2.0 + float(i),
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

        assert sa.time == pytest.approx(0.5)
        assert sa.map_width == pytest.approx(600.0)
        assert sa.map_height == pytest.approx(800.0)
        assert sa.map_diagonal_length == pytest.approx(
            math.hypot(600.0, 800.0)
        )
        assert sa.asteroid_positions.shape == (6, 2)
        assert sa.bullet_headings.shape == (5,)
        assert sa.mine_fuse_times.shape == (4,)
        assert len(sa.agent_ship.asteroids) == 6
        assert len(sa.agent_ship.bullets) == 5
        assert len(sa.agent_ship.mines) == 4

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

        assert sa.map_diagonal_length == pytest.approx(
            math.hypot(600.0, 800.0)
        )
        assert sa.asteroid_positions.shape == (1, 2)
        assert sa.asteroid_positions[0, 0] == pytest.approx(123.0)
        assert sa.asteroid_positions[0, 1] == pytest.approx(45.0)
        assert sa.asteroid_sizes.tolist() == [2]
        assert sa.bullet_headings.shape == (0,)
        assert sa.mine_fuse_times.shape == (0,)
        assert len(sa.agent_ship.asteroids) == 1
        assert len(sa.agent_ship.bullets) == 0
        assert len(sa.agent_ship.mines) == 0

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


class TestSituationalAwarenessMetrics:
    def test_initial_and_populated_metrics(self) -> None:
        metrics = SituationalAwarenessMetrics()
        assert metrics.average_asteroid_size == 0.0
        assert metrics.std_asteroid_size == 0.0
        assert metrics.average_asteroid_speed == 0.0
        assert metrics.std_asteroid_speed == 0.0

        sa = SituationalAwareness()
        ship_data = _make_ship_data()
        ship_state = ShipState(ship_data)
        asteroids = [
            _make_asteroid_data(velocity=(3.0, 4.0), size=2),
            _make_asteroid_data(velocity=(0.0, 10.0), size=4),
        ]
        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], asteroids=asteroids),
        )

        assert sa.metrics.average_asteroid_size == pytest.approx(3.0)
        assert sa.metrics.std_asteroid_size == pytest.approx(1.0)
        assert sa.metrics.average_asteroid_speed == pytest.approx(7.5)
        assert sa.metrics.std_asteroid_speed == pytest.approx(2.5)

    def test_empty_asteroid_update_preserves_prior_metrics(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data()
        ship_state = ShipState(ship_data)

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=[_make_asteroid_data(velocity=(6.0, 8.0), size=3)],
                time=1.0,
            ),
        )
        prior_average_size = sa.metrics.average_asteroid_size
        prior_average_speed = sa.metrics.average_asteroid_speed

        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], asteroids=[], time=2.0),
        )
        assert sa.metrics.average_asteroid_size == pytest.approx(
            prior_average_size
        )
        assert sa.metrics.average_asteroid_speed == pytest.approx(
            prior_average_speed
        )


class TestVirtualViewSequenceAndViews:
    def test_sequence_indexing_iteration_and_bounds(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(position=(0.0, 0.0))
        ship_state = ShipState(ship_data)
        asteroids = [
            _make_asteroid_data(
                position=(10.0, 0.0),
                velocity=(0.0, 10.0),
                size=1,
                radius=5.0,
            ),
            _make_asteroid_data(
                position=(0.0, 20.0),
                velocity=(-5.0, 0.0),
                size=3,
                radius=15.0,
            ),
        ]
        bullets = [
            _make_bullet_data(position=(5.0, 0.0), heading=0.0),
        ]
        mines = [
            _make_mine_data(
                position=(0.0, 10.0),
                fuse_time=4.0,
                remaining_time=1.5,
            ),
        ]

        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=asteroids,
                bullets=bullets,
                mines=mines,
            ),
        )

        asteroid_sequence = sa.agent_ship.asteroids
        assert len(asteroid_sequence) == 2
        assert asteroid_sequence[0].index == 0
        assert asteroid_sequence[0].position == pytest.approx((10.0, 0.0))
        assert asteroid_sequence[0].velocity == pytest.approx((0.0, 10.0))
        assert asteroid_sequence[0].size == 1
        assert asteroid_sequence[0].radius == pytest.approx(5.0)
        assert asteroid_sequence[0].distance == pytest.approx(10.0)
        assert asteroid_sequence[0].bearing == pytest.approx(0.0)
        assert asteroid_sequence[0].speed == pytest.approx(10.0)
        assert asteroid_sequence[0].heading == pytest.approx(90.0)

        assert asteroid_sequence[-1].index == 1
        assert asteroid_sequence[-1].position == pytest.approx((0.0, 20.0))
        assert asteroid_sequence[-1].bearing == pytest.approx(90.0)

        iterated = list(asteroid_sequence)
        assert [item.index for item in iterated] == [0, 1]

        with pytest.raises(IndexError):
            _ = asteroid_sequence[2]
        with pytest.raises(IndexError):
            _ = asteroid_sequence[-3]

        bullet_view = sa.agent_ship.bullets[0]
        assert bullet_view.index == 0
        assert bullet_view.position == pytest.approx((5.0, 0.0))
        assert bullet_view.heading == pytest.approx(0.0)
        assert bullet_view.distance == pytest.approx(5.0)
        assert bullet_view.bearing == pytest.approx(0.0)

        mine_view = sa.agent_ship.mines[0]
        assert mine_view.index == 0
        assert mine_view.position == pytest.approx((0.0, 10.0))
        assert mine_view.fuse_time == pytest.approx(4.0)
        assert mine_view.remaining_time == pytest.approx(1.5)
        assert mine_view.distance == pytest.approx(10.0)
        assert mine_view.bearing == pytest.approx(90.0)


class TestAgentShip:
    def test_turn_rate_and_acceleration_across_frames_and_wrap(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(heading=170.0, speed=10.0)
        ship_state = ShipState(ship_data)

        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], time=0.0),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(170.0)
        assert sa.agent_ship.acceleration == pytest.approx(10.0)

        ship_data_next = _make_ship_data(heading=-170.0, speed=20.0)
        sa.update(
            ShipState(ship_data_next),
            _make_game_state(ships=[ship_data_next], time=0.5),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(40.0)
        assert sa.agent_ship.acceleration == pytest.approx(20.0)

        sa.update(
            ShipState(ship_data_next),
            _make_game_state(ships=[ship_data_next], time=0.5),
        )
        assert sa.agent_ship.turn_rate == pytest.approx(0.0)
        assert sa.agent_ship.acceleration == pytest.approx(0.0)

    def test_bullet_asteroid_equivalent_ratio(self) -> None:
        sa = SituationalAwareness()
        ship_with_20_bullets = _make_ship_data(bullets_remaining=20)
        ship_state = ShipState(ship_with_20_bullets)

        sa.update(
            ship_state,
            _make_game_state(ships=[ship_with_20_bullets], asteroids=[]),
        )
        ratio = sa.agent_ship.bullet_asteroid_equivalent_ratio
        assert math.isinf(ratio) and ratio > 0

        asteroids = [
            _make_asteroid_data(size=1),
            _make_asteroid_data(size=2),
            _make_asteroid_data(size=3),
        ]
        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_with_20_bullets],
                asteroids=asteroids,
            ),
        )
        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            20.0 / 18.0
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
        unlimited_ratio = sa.agent_ship.bullet_asteroid_equivalent_ratio
        assert math.isinf(unlimited_ratio) and unlimited_ratio > 0

    def test_within_radius_and_nearest_n_queries(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(position=(0.0, 0.0))
        ship_state = ShipState(ship_data)

        asteroids = [
            _make_asteroid_data(position=(30.0, 0.0), size=1),  # dist 30
            _make_asteroid_data(position=(10.0, 0.0), size=2),  # dist 10
            _make_asteroid_data(position=(0.0, 20.0), size=3),  # dist 20
        ]
        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], asteroids=asteroids),
        )

        within_20 = sa.agent_ship.within_radius(20.0)
        assert [asteroid.distance for asteroid in within_20] == pytest.approx(
            [10.0]
        )

        assert sa.agent_ship.nearest_n_asteroids(0) == []
        assert sa.agent_ship.nearest_n_asteroids(-2) == []

        nearest_two = sa.agent_ship.nearest_n_asteroids(2)
        assert [
            asteroid.distance for asteroid in nearest_two
        ] == pytest.approx([10.0, 20.0])

        nearest_all = sa.agent_ship.nearest_n_asteroids(10)
        assert [
            asteroid.distance for asteroid in nearest_all
        ] == pytest.approx([10.0, 20.0, 30.0])

    def test_toroidal_wrapping_queries(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(position=(20.0, 200.0))
        ship_state = ShipState(ship_data)

        wrapped_asteroid = _make_asteroid_data(
            position=(990.0, 200.0),
            radius=5.0,
        )
        sa.update(
            ship_state,
            _make_game_state(
                ships=[ship_data],
                asteroids=[wrapped_asteroid],
                map_size=(1000, 800),
            ),
        )

        view = sa.agent_ship.asteroids[0]
        assert view.distance == pytest.approx(970.0)
        assert view.position_wrap == pytest.approx((-10.0, 200.0))
        assert view.distance_wrap == pytest.approx(30.0)
        assert view.bearing_wrap == pytest.approx(180.0)
        assert len(sa.agent_ship.within_radius(50.0)) == 0
        assert len(sa.agent_ship.within_radius_wrapper(50.0)) == 1
        assert len(sa.agent_ship.nearest_n_asteroids_wrapped(1)) == 1

    def test_tti_and_soonest_impact_n_asteroids(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(
            position=(0.0, 0.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        )
        ship_state = ShipState(ship_data)

        asteroids = [
            _make_asteroid_data(
                position=(120.0, 0.0),
                velocity=(-30.0, 0.0),
                radius=10.0,
            ),
            _make_asteroid_data(
                position=(15.0, 0.0),
                velocity=(0.0, 0.0),
                radius=10.0,
            ),
            _make_asteroid_data(
                position=(100.0, 0.0),
                velocity=(20.0, 0.0),
                radius=10.0,
            ),
            _make_asteroid_data(
                position=(80.0, 0.0),
                velocity=(-20.0, 0.0),
                radius=10.0,
            ),
        ]
        sa.update(
            ship_state,
            _make_game_state(ships=[ship_data], asteroids=asteroids),
        )

        views = sa.agent_ship.asteroids
        assert views[0].tti == pytest.approx(100.0 / 30.0)
        assert views[1].tti == pytest.approx(0.0)
        assert views[2].tti is None
        assert views[3].tti == pytest.approx(3.0)

        soonest_two = sa.agent_ship.soonest_impact_n_asteroids(2)
        assert [item.tti for item in soonest_two] == pytest.approx([0.0, 3.0])
        assert sa.agent_ship.soonest_impact_n_asteroids(0) == []

    def test_caches_invalidate_on_subsequent_update(self) -> None:
        sa = SituationalAwareness()
        ship_data = _make_ship_data(position=(0.0, 0.0))
        ship_state = ShipState(ship_data)

        first_state = _make_game_state(
            ships=[ship_data],
            asteroids=[
                _make_asteroid_data(
                    position=(100.0, 0.0),
                    velocity=(-10.0, 0.0),
                    radius=5.0,
                )
            ],
            bullets=[_make_bullet_data(position=(10.0, 0.0))],
            mines=[_make_mine_data(position=(20.0, 0.0))],
            time=1.0,
        )
        sa.update(ship_state, first_state)
        assert sa.agent_ship.distances.tolist() == pytest.approx([100.0])
        assert sa.agent_ship.bullet_distances.tolist() == pytest.approx([10.0])
        assert sa.agent_ship.mine_distances.tolist() == pytest.approx([20.0])

        second_state = _make_game_state(
            ships=[ship_data],
            asteroids=[
                _make_asteroid_data(
                    position=(0.0, 50.0),
                    velocity=(0.0, 0.0),
                    radius=5.0,
                )
            ],
            bullets=[_make_bullet_data(position=(0.0, 25.0))],
            mines=[_make_mine_data(position=(0.0, 35.0))],
            time=2.0,
        )
        sa.update(ship_state, second_state)
        assert sa.agent_ship.distances.tolist() == pytest.approx([50.0])
        assert sa.agent_ship.bearings.tolist() == pytest.approx([90.0])
        assert sa.agent_ship.bullet_distances.tolist() == pytest.approx([25.0])
        assert sa.agent_ship.mine_distances.tolist() == pytest.approx([35.0])


@settings(max_examples=35)
@given(
    ship_position=st.tuples(_POSITION_COORDINATES, _POSITION_COORDINATES),
    ship_velocity=st.tuples(_VELOCITY_COORDINATES, _VELOCITY_COORDINATES),
    asteroid_specs=st.lists(
        st.tuples(
            _POSITION_COORDINATES,
            _POSITION_COORDINATES,
            _VELOCITY_COORDINATES,
            _VELOCITY_COORDINATES,
            _RADIUS_VALUE,
        ),
        min_size=0,
        max_size=12,
    ),
    search_radius=st.floats(
        min_value=0.0,
        max_value=500.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    n_limit=st.integers(min_value=-2, max_value=15),
)
def test_spatial_query_invariants(
    ship_position: tuple[float, float],
    ship_velocity: tuple[float, float],
    asteroid_specs: list[tuple[float, float, float, float, float]],
    search_radius: float,
    n_limit: int,
) -> None:
    sa = SituationalAwareness()
    ship_data = _make_ship_data(
        position=ship_position, velocity=ship_velocity, radius=15.0
    )
    ship_state = ShipState(ship_data)
    asteroids = [
        _make_asteroid_data(
            position=(asteroid_x, asteroid_y),
            velocity=(asteroid_vx, asteroid_vy),
            size=1,
            radius=radius,
        )
        for (
            asteroid_x,
            asteroid_y,
            asteroid_vx,
            asteroid_vy,
            radius,
        ) in asteroid_specs
    ]
    sa.update(
        ship_state,
        _make_game_state(
            ships=[ship_data],
            asteroids=asteroids,
            map_size=(1000, 1000),
        ),
    )

    dists = sa.agent_ship.distances
    assert dists.shape == (len(asteroids),)
    assert bool(np.all(dists >= 0.0))

    in_radius = sa.agent_ship.within_radius(search_radius)
    assert all(view.distance < search_radius for view in in_radius)

    nearest = sa.agent_ship.nearest_n_asteroids(n_limit)
    expected_length = 0 if n_limit <= 0 else min(n_limit, len(asteroids))
    assert len(nearest) == expected_length
    nearest_distances = [view.distance for view in nearest]
    assert nearest_distances == sorted(nearest_distances)

    soonest = sa.agent_ship.soonest_impact_n_asteroids(n_limit)
    assert len(soonest) <= max(0, n_limit)
    soonest_ttis: list[float] = []
    for view in soonest:
        tti = view.tti
        assert tti is not None
        assert tti >= 0.0
        soonest_ttis.append(tti)
    assert soonest_ttis == sorted(soonest_ttis)

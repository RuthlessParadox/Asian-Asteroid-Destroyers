from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.sa import (
    AgentShip,
    AsteroidView,
    OpponentShipView,
    SituationalAwareness,
    SituationalAwarenessMetrics,
    VirtualViewSequence,
)

if TYPE_CHECKING:
    import numpy.typing as npt


_ShipList = list[float | int | bool]
_AsteroidList = list[float | int]
_BulletList = list[float]
_MineList = list[float]

_FINITE_POS = st.floats(
    min_value=0.0,
    max_value=2000.0,
    allow_nan=False,
    allow_infinity=False,
)
_FINITE_VEL = st.floats(
    min_value=-300.0,
    max_value=300.0,
    allow_nan=False,
    allow_infinity=False,
)
_POSITIVE_RADIUS = st.floats(
    min_value=1.0,
    max_value=80.0,
    allow_nan=False,
    allow_infinity=False,
)
_ANGLE_DEG = st.floats(
    min_value=-720.0,
    max_value=720.0,
    allow_nan=False,
    allow_infinity=False,
)


def _make_ship_data(
    *,
    x: float = 500.0,
    y: float = 500.0,
    vx: float = 0.0,
    vy: float = 0.0,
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
    mines_remaining: int = 5,
    can_fire: bool = True,
    fire_cooldown: float = 0.0,
    fire_rate: float = 10.0,
    can_deploy_mine: bool = True,
    mine_cooldown: float = 0.0,
    mine_deploy_rate: float = 2.0,
    respawn_time_left: float = 0.0,
    respawn_time: float = 3.0,
    thrust_min: float = -200.0,
    thrust_max: float = 200.0,
    turn_rate_min: float = -180.0,
    turn_rate_max: float = 180.0,
    max_speed: float = 400.0,
    drag: float = 0.1,
) -> _ShipList:
    return [
        x,
        y,
        vx,
        vy,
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
        thrust_min,
        thrust_max,
        turn_rate_min,
        turn_rate_max,
        max_speed,
        drag,
    ]


def _make_asteroid(
    x: float,
    y: float,
    vx: float,
    vy: float,
    size: int,
    radius: float,
    mass: float = 50.0,
) -> _AsteroidList:
    return [x, y, vx, vy, size, mass, radius]


def _make_bullet(
    x: float,
    y: float,
    vx: float,
    vy: float,
    heading: float,
    tail_dx: float = 0.0,
    tail_dy: float = 0.0,
    mass: float = 1.0,
    length: float = 5.0,
) -> _BulletList:
    return [x, y, vx, vy, tail_dx, tail_dy, heading, mass, length]


def _make_mine(
    x: float,
    y: float,
    fuse_time: float,
    remaining_time: float,
    mass: float = 5.0,
) -> _MineList:
    return [x, y, mass, fuse_time, remaining_time]


def _make_game_state(
    *,
    ships: list[_ShipList] | None = None,
    asteroids: list[_AsteroidList] | None = None,
    bullets: list[_BulletList] | None = None,
    mines: list[_MineList] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 0.0,
    frame: int = 0,
    delta_time: float = 1.0 / 30.0,
    frame_rate: float = 30.0,
    time_limit: float = 180.0,
    random_asteroid_splits: bool = False,
    competition_safe_mode: bool = True,
) -> GameState:
    return GameState(
        ships=ships if ships is not None else [],
        asteroids=asteroids if asteroids is not None else [],
        bullets=bullets if bullets is not None else [],
        mines=mines if mines is not None else [],
        map_size=map_size,
        time_limit=time_limit,
        time=time,
        frame=frame,
        delta_time=delta_time,
        frame_rate=frame_rate,
        random_asteroid_splits=random_asteroid_splits,
        competition_safe_mode=competition_safe_mode,
    )


class TestOpponentShipView:
    def test_from_view_maps_all_fields(self) -> None:
        ship_data = _make_ship_data(
            x=120.0,
            y=340.0,
            vx=10.0,
            vy=-20.0,
            speed=22.36,
            heading=45.0,
            radius=18.5,
            ship_id=7,
            lives_remaining=2,
        )
        game_state = _make_game_state(ships=[ship_data])
        ship_view = game_state.ships[0]

        opponent = OpponentShipView.from_view(ship_view)

        assert opponent.position == (120.0, 340.0)
        assert opponent.velocity == (10.0, -20.0)
        assert opponent.radius == pytest.approx(18.5)
        assert opponent.lives == 2
        assert opponent.speed == pytest.approx(22.36)
        assert opponent.heading == pytest.approx(45.0)
        assert opponent.id == 7


class TestSituationalAwarenessMetrics:
    def test_initial_defaults(self) -> None:
        metrics = SituationalAwarenessMetrics()

        assert metrics.average_asteroid_size == 0.0
        assert metrics.std_asteroid_size == 0.0
        assert metrics.average_asteroid_speed == 0.0
        assert metrics.std_asteroid_speed == 0.0

    def test_update_computes_means_and_stds(self) -> None:
        own_ship = _make_ship_data(ship_id=1)
        asteroids = [
            _make_asteroid(100.0, 100.0, 3.0, 4.0, size=2, radius=15.0),
            _make_asteroid(200.0, 200.0, 0.0, 0.0, size=4, radius=30.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        assert sa.metrics.average_asteroid_size == pytest.approx(3.0)
        assert sa.metrics.std_asteroid_size == pytest.approx(1.0)
        assert sa.metrics.average_asteroid_speed == pytest.approx(2.5)
        assert sa.metrics.std_asteroid_speed == pytest.approx(2.5)

    def test_update_with_no_asteroids_preserves_prior_metrics(self) -> None:
        own_ship = _make_ship_data(ship_id=1)
        first_state = _make_game_state(
            ships=[own_ship],
            asteroids=[
                _make_asteroid(100.0, 100.0, 6.0, 8.0, size=3, radius=20.0)
            ],
            time=1.0,
        )
        second_state = _make_game_state(
            ships=[own_ship], asteroids=[], time=2.0
        )

        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), first_state)
        sa.update(ShipState(own_ship), second_state)

        assert sa.metrics.average_asteroid_size == pytest.approx(3.0)
        assert sa.metrics.average_asteroid_speed == pytest.approx(10.0)


class TestVirtualViewSequence:
    def test_empty_sequence_len_and_iteration(self) -> None:
        sequence = VirtualViewSequence(AsteroidView)

        assert len(sequence) == 0
        assert list(sequence) == []
        with pytest.raises(IndexError):
            _ = sequence[0]

    def test_indexing_negative_indexing_bounds_and_iteration(self) -> None:
        own_ship = _make_ship_data(ship_id=1)
        asteroids = [
            _make_asteroid(10.0, 20.0, 1.0, 0.0, size=1, radius=8.0),
            _make_asteroid(30.0, 40.0, 0.0, 2.0, size=2, radius=16.0),
            _make_asteroid(50.0, 60.0, -1.0, 0.0, size=3, radius=24.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            time=0.5,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        views = sa.agent_ship.asteroids
        assert len(views) == 3
        assert views[0].index == 0
        assert views[0].position == (10.0, 20.0)
        assert views[-1].index == 2
        assert views[-1].position == (50.0, 60.0)
        assert [view.index for view in views] == [0, 1, 2]

        with pytest.raises(IndexError):
            _ = views[3]
        with pytest.raises(IndexError):
            _ = views[-4]


class TestEntityViews:
    def test_asteroid_view_properties_and_heading_speed(self) -> None:
        own_ship = _make_ship_data(x=0.0, y=0.0, radius=10.0, ship_id=1)
        asteroids = [
            _make_asteroid(30.0, 40.0, 0.0, 5.0, size=2, radius=15.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            map_size=(1000, 1000),
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        asteroid = sa.agent_ship.asteroids[0]
        assert asteroid.index == 0
        assert asteroid.position == (30.0, 40.0)
        assert asteroid.velocity == (0.0, 5.0)
        assert asteroid.size == 2
        assert asteroid.radius == pytest.approx(15.0)
        assert asteroid.distance == pytest.approx(50.0)
        assert asteroid.bearing == pytest.approx(
            math.degrees(math.atan2(40.0, 30.0))
        )
        assert asteroid.position_wrap == (30.0, 40.0)
        assert asteroid.distance_wrap == pytest.approx(50.0)
        assert asteroid.bearing_wrap == pytest.approx(
            math.degrees(math.atan2(40.0, 30.0))
        )
        assert asteroid.speed == pytest.approx(5.0)
        assert asteroid.heading == pytest.approx(90.0)
        assert asteroid.tti is None

    def test_bullet_and_mine_views(self) -> None:
        own_ship = _make_ship_data(x=100.0, y=100.0, ship_id=1)
        bullets = [_make_bullet(100.0, 110.0, 0.0, 200.0, heading=90.0)]
        mines = [_make_mine(120.0, 100.0, fuse_time=5.0, remaining_time=3.25)]
        state = _make_game_state(
            ships=[own_ship],
            bullets=bullets,
            mines=mines,
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        bullet = sa.agent_ship.bullets[0]
        assert bullet.index == 0
        assert bullet.position == (100.0, 110.0)
        assert bullet.velocity == (0.0, 200.0)
        assert bullet.heading == pytest.approx(90.0)
        assert bullet.distance == pytest.approx(10.0)
        assert bullet.bearing == pytest.approx(90.0)

        mine = sa.agent_ship.mines[0]
        assert mine.index == 0
        assert mine.position == (120.0, 100.0)
        assert mine.fuse_time == pytest.approx(5.0)
        assert mine.remaining_time == pytest.approx(3.25)
        assert mine.distance == pytest.approx(20.0)
        assert mine.bearing == pytest.approx(0.0)


class TestAgentShip:
    def test_default_construction(self) -> None:
        ship = AgentShip()
        assert ship.position == (0.0, 0.0)
        assert ship.velocity == (0.0, 0.0)
        assert ship.speed == 0.0
        assert ship.heading == 0.0
        assert len(ship.asteroids) == 0
        assert len(ship.bullets) == 0
        assert len(ship.mines) == 0

    def test_turn_rate_and_acceleration_across_frames(self) -> None:
        ship_t_0 = _make_ship_data(heading=10.0, speed=100.0, ship_id=1)
        ship_t_1 = _make_ship_data(heading=25.0, speed=130.0, ship_id=1)
        state_t_0 = _make_game_state(ships=[ship_t_0], time=1.0, frame=1)
        state_t_1 = _make_game_state(ships=[ship_t_1], time=1.5, frame=2)

        sa = SituationalAwareness()
        sa.update(ShipState(ship_t_0), state_t_0)
        assert sa.agent_ship.turn_rate == pytest.approx(5.0)
        assert sa.agent_ship.acceleration == pytest.approx(50.0)

        sa.update(ShipState(ship_t_1), state_t_1)
        assert sa.agent_ship.turn_rate == pytest.approx(30.0)
        assert sa.agent_ship.acceleration == pytest.approx(60.0)
        assert sa.agent_ship.last_heading == pytest.approx(10.0)
        assert sa.agent_ship.last_speed == pytest.approx(100.0)

    def test_bullet_asteroid_equivalent_ratio(self) -> None:
        own_ship = _make_ship_data(bullets_remaining=29, ship_id=1)
        asteroids = [
            _make_asteroid(100.0, 100.0, 0.0, 0.0, size=1, radius=10.0),
            _make_asteroid(150.0, 100.0, 0.0, 0.0, size=2, radius=15.0),
            _make_asteroid(200.0, 100.0, 0.0, 0.0, size=3, radius=20.0),
            _make_asteroid(250.0, 100.0, 0.0, 0.0, size=4, radius=25.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        assert sa.agent_ship.bullet_asteroid_equivalent_ratio == pytest.approx(
            0.5
        )

    def test_wrap_queries_within_radius_and_nearest_n(self) -> None:
        own_ship = _make_ship_data(x=980.0, y=400.0, ship_id=1)
        asteroids = [
            _make_asteroid(20.0, 400.0, 0.0, 0.0, size=2, radius=15.0),
            _make_asteroid(800.0, 400.0, 0.0, 0.0, size=2, radius=15.0),
            _make_asteroid(500.0, 400.0, 0.0, 0.0, size=2, radius=15.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            map_size=(1000, 800),
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        direct_near = sa.agent_ship.within_radius(200.0)
        assert [asteroid.index for asteroid in direct_near] == [1]

        wrapped_near = sa.agent_ship.within_radius_wrapper(200.0)
        assert [asteroid.index for asteroid in wrapped_near] == [0, 1]

        nearest_two_wrapped = sa.agent_ship.nearest_n_asteroids_wrapped(2)
        assert [asteroid.index for asteroid in nearest_two_wrapped] == [0, 1]

        nearest_two_direct = sa.agent_ship.nearest_n_asteroids(2)
        assert [asteroid.index for asteroid in nearest_two_direct] == [1, 2]

    def test_soonest_impact_n_asteroids_orders_by_tti(self) -> None:
        own_ship = _make_ship_data(
            x=100.0,
            y=100.0,
            vx=0.0,
            vy=0.0,
            radius=10.0,
            ship_id=1,
        )
        asteroids = [
            _make_asteroid(140.0, 100.0, 10.0, 0.0, size=2, radius=10.0),
            _make_asteroid(200.0, 100.0, -50.0, 0.0, size=2, radius=10.0),
            _make_asteroid(100.0, 500.0, 0.0, 20.0, size=2, radius=10.0),
        ]
        state = _make_game_state(
            ships=[own_ship],
            asteroids=asteroids,
            time=1.0,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        impacts = sa.agent_ship.soonest_impact_n_asteroids(2)
        assert [asteroid.index for asteroid in impacts] == [1]
        assert impacts[0].tti == pytest.approx(1.6)


class TestSituationalAwareness:
    def test_initial_state_and_map_dimensions(self) -> None:
        sa = SituationalAwareness()

        assert sa.time == 0.0
        assert sa.size_ratio_threshold == pytest.approx(2.0)
        assert sa.red_ships == []
        assert sa.map_diagonal_length == 0.0
        assert sa.map_width == 0.0
        assert sa.map_height == 0.0
        assert sa.asteroid_positions.shape == (0, 2)
        assert sa.bullet_positions.shape == (0, 2)
        assert sa.mine_positions.shape == (0, 2)

    def test_update_filters_opponent_ships_and_handles_dynamic_growth(
        self,
    ) -> None:
        own_ship = _make_ship_data(ship_id=1, team=1)
        opponent_ship = _make_ship_data(
            x=600.0,
            y=300.0,
            speed=50.0,
            heading=180.0,
            radius=22.0,
            ship_id=2,
            team=2,
            lives_remaining=1,
        )
        many_asteroids = [
            _make_asteroid(float(i), float(i), 1.0, 0.0, size=1, radius=5.0)
            for i in range(150)
        ]
        state = _make_game_state(
            ships=[own_ship, opponent_ship],
            asteroids=many_asteroids,
            map_size=(600, 800),
            time=2.5,
            frame=75,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state)

        assert sa.time == pytest.approx(2.5)
        assert sa.map_width == pytest.approx(600.0)
        assert sa.map_height == pytest.approx(800.0)
        assert sa.map_diagonal_length == pytest.approx(1000.0)
        assert sa.asteroid_positions.shape == (150, 2)
        assert sa.asteroid_sizes.dtype == np.dtype(np.int8)
        assert len(sa.red_ships) == 1
        assert sa.red_ships[0].id == 2
        assert sa.red_ships[0].lives == 1

    def test_array_views_stay_sliced_to_current_count_after_shrink(
        self,
    ) -> None:
        own_ship = _make_ship_data(ship_id=1)
        state_full = _make_game_state(
            ships=[own_ship],
            asteroids=[
                _make_asteroid(10.0, 10.0, 0.0, 0.0, size=1, radius=5.0),
                _make_asteroid(20.0, 20.0, 0.0, 0.0, size=2, radius=10.0),
            ],
            time=1.0,
        )
        state_shrunk = _make_game_state(
            ships=[own_ship],
            asteroids=[
                _make_asteroid(30.0, 30.0, 0.0, 0.0, size=3, radius=15.0)
            ],
            time=2.0,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(own_ship), state_full)
        sa.update(ShipState(own_ship), state_shrunk)

        positions = sa.asteroid_positions
        assert positions.shape == (1, 2)
        assert len(sa.agent_ship.asteroids) == 1
        assert sa.agent_ship.asteroids[0].position == (30.0, 30.0)


class TestSituationalAwarenessEdgeCases:
    def test_caches_invalidate_across_updates(self) -> None:
        ship_1 = _make_ship_data(x=100.0, y=100.0, vx=0.0, vy=0.0, radius=10.0)
        asteroid_1 = [
            _make_asteroid(200.0, 100.0, -50.0, 0.0, size=2, radius=10.0)
        ]
        bullet_1 = [_make_bullet(120.0, 100.0, 100.0, 0.0, heading=0.0)]
        mine_1 = [_make_mine(100.0, 130.0, fuse_time=5.0, remaining_time=4.0)]
        state_1 = _make_game_state(
            ships=[ship_1],
            asteroids=asteroid_1,
            bullets=bullet_1,
            mines=mine_1,
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship_1), state_1)

        asteroid_0 = sa.agent_ship.asteroids[0]
        assert asteroid_0.distance == pytest.approx(100.0)
        assert asteroid_0.bearing == pytest.approx(0.0)
        assert asteroid_0.position_wrap == (200.0, 100.0)
        assert asteroid_0.distance_wrap == pytest.approx(100.0)
        assert asteroid_0.bearing_wrap == pytest.approx(0.0)
        assert asteroid_0.tti == pytest.approx(1.6)
        assert sa.agent_ship.bullets[0].distance == pytest.approx(20.0)
        assert sa.agent_ship.bullets[0].bearing == pytest.approx(0.0)
        assert sa.agent_ship.mines[0].distance == pytest.approx(30.0)
        assert sa.agent_ship.mines[0].bearing == pytest.approx(90.0)

        ship_2 = _make_ship_data(x=100.0, y=100.0, vx=0.0, vy=0.0, radius=10.0)
        asteroid_2 = [
            _make_asteroid(300.0, 100.0, 20.0, 0.0, size=2, radius=10.0)
        ]
        bullet_2 = [_make_bullet(150.0, 100.0, 100.0, 0.0, heading=0.0)]
        mine_2 = [_make_mine(100.0, 160.0, fuse_time=5.0, remaining_time=2.0)]
        state_2 = _make_game_state(
            ships=[ship_2],
            asteroids=asteroid_2,
            bullets=bullet_2,
            mines=mine_2,
            map_size=(1000, 1000),
            time=2.0,
            frame=2,
        )
        sa.update(ShipState(ship_2), state_2)

        asteroid_0_updated = sa.agent_ship.asteroids[0]
        assert asteroid_0_updated.distance == pytest.approx(200.0)
        assert asteroid_0_updated.tti is None
        assert sa.agent_ship.bullets[0].distance == pytest.approx(50.0)
        assert sa.agent_ship.mines[0].distance == pytest.approx(60.0)

    def test_empty_asteroids_and_zero_n_queries(self) -> None:
        ship = _make_ship_data(x=500.0, y=400.0)
        empty_state = _make_game_state(ships=[ship], asteroids=[], time=1.0)

        sa = SituationalAwareness()
        sa.update(ShipState(ship), empty_state)

        assert sa.agent_ship.within_radius(100.0) == []
        assert sa.agent_ship.within_radius_wrapper(100.0) == []
        assert sa.agent_ship.nearest_n_asteroids(5) == []
        assert sa.agent_ship.nearest_n_asteroids_wrapped(5) == []
        assert sa.agent_ship.soonest_impact_n_asteroids(5) == []

        non_empty_state = _make_game_state(
            ships=[ship],
            asteroids=[
                _make_asteroid(520.0, 400.0, 0.0, 0.0, size=1, radius=5.0)
            ],
            time=2.0,
        )
        sa.update(ShipState(ship), non_empty_state)
        assert sa.agent_ship.nearest_n_asteroids(0) == []
        assert sa.agent_ship.nearest_n_asteroids_wrapped(0) == []
        assert sa.agent_ship.soonest_impact_n_asteroids(0) == []

    def test_zero_or_negative_dt_yields_zero_rates(self) -> None:
        ship_0 = _make_ship_data(heading=45.0, speed=120.0)
        ship_1 = _make_ship_data(heading=135.0, speed=240.0)
        state_0 = _make_game_state(ships=[ship_0], time=5.0, frame=10)
        state_same_time = _make_game_state(ships=[ship_1], time=5.0, frame=10)
        state_earlier_time = _make_game_state(
            ships=[ship_1], time=4.0, frame=9
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship_0), state_0)
        sa.update(ShipState(ship_1), state_same_time)
        assert sa.agent_ship.turn_rate == pytest.approx(0.0)
        assert sa.agent_ship.acceleration == pytest.approx(0.0)

        sa.update(ShipState(ship_1), state_earlier_time)
        assert sa.agent_ship.turn_rate == pytest.approx(0.0)
        assert sa.agent_ship.acceleration == pytest.approx(0.0)

    def test_negative_tti_excluded_and_position_wrap_shifts_across_half_map(
        self,
    ) -> None:
        ship = _make_ship_data(x=900.0, y=400.0, vx=0.0, vy=0.0, radius=10.0)
        asteroids = [
            _make_asteroid(100.0, 400.0, 0.0, 0.0, size=2, radius=10.0),
            _make_asteroid(950.0, 400.0, 20.0, 0.0, size=2, radius=10.0),
        ]
        state = _make_game_state(
            ships=[ship],
            asteroids=asteroids,
            map_size=(1000, 800),
            time=1.0,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        wrapped_asteroid = sa.agent_ship.asteroids[0]
        assert wrapped_asteroid.position_wrap == pytest.approx((1100.0, 400.0))
        assert wrapped_asteroid.distance_wrap == pytest.approx(200.0)

        passed_asteroid = sa.agent_ship.asteroids[1]
        assert passed_asteroid.tti is None

    def test_bullet_and_mine_capacity_growth_above_128(self) -> None:
        ship = _make_ship_data(x=500.0, y=500.0)
        many_bullets = [
            _make_bullet(float(i), 100.0, 10.0, 0.0, heading=0.0)
            for i in range(145)
        ]
        many_mines = [
            _make_mine(100.0, float(i), fuse_time=5.0, remaining_time=4.5)
            for i in range(140)
        ]
        state = _make_game_state(
            ships=[ship],
            bullets=many_bullets,
            mines=many_mines,
            time=1.0,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        assert sa.bullet_positions.shape == (145, 2)
        assert sa.bullet_headings.shape == (145,)
        assert len(sa.agent_ship.bullets) == 145
        assert sa.agent_ship.bullets[144].position == pytest.approx(
            (144.0, 100.0)
        )

        assert sa.mine_positions.shape == (140, 2)
        assert sa.mine_fuse_times.shape == (140,)
        assert len(sa.agent_ship.mines) == 140
        assert sa.agent_ship.mines[139].position == pytest.approx(
            (100.0, 139.0)
        )

    def test_oblique_and_grazing_circle_collisions(self) -> None:
        ship = _make_ship_data(
            x=0.0,
            y=0.0,
            vx=0.0,
            vy=0.0,
            radius=10.0,
            ship_id=1,
        )
        oblique_hit = _make_asteroid(
            28.0,
            12.0,
            -10.0,
            0.0,
            size=2,
            radius=10.0,
        )
        grazing_miss = _make_asteroid(
            40.0,
            25.0,
            -10.0,
            0.0,
            size=2,
            radius=10.0,
        )
        overlapping = _make_asteroid(9.0, 12.0, 5.0, 0.0, size=1, radius=10.0)
        stationary_miss = _make_asteroid(
            30.0,
            0.0,
            0.0,
            0.0,
            size=1,
            radius=10.0,
        )
        state = _make_game_state(
            ships=[ship],
            asteroids=[
                oblique_hit,
                grazing_miss,
                overlapping,
                stationary_miss,
            ],
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        asteroids = sa.agent_ship.asteroids
        assert asteroids[0].tti == pytest.approx(1.2)
        assert asteroids[1].tti is None
        assert asteroids[2].tti == pytest.approx(0.0)
        assert asteroids[3].tti is None

        soonest = sa.agent_ship.soonest_impact_n_asteroids(4)
        assert [asteroid.index for asteroid in soonest] == [2, 0]

    def test_circle_tti_edge_cases_moving_ship_tangent_and_wrap(self) -> None:
        ship_right = _make_ship_data(
            x=100.0,
            y=100.0,
            vx=30.0,
            vy=0.0,
            radius=10.0,
            ship_id=1,
        )
        moving_relative_hit = _make_asteroid(
            220.0,
            100.0,
            10.0,
            0.0,
            size=2,
            radius=10.0,
        )
        tangent_hit = _make_asteroid(
            160.0,
            120.0,
            0.0,
            0.0,
            size=2,
            radius=10.0,
        )
        parallel_miss = _make_asteroid(
            160.0,
            130.0,
            30.0,
            0.0,
            size=1,
            radius=10.0,
        )
        state_right = _make_game_state(
            ships=[ship_right],
            asteroids=[moving_relative_hit, tangent_hit, parallel_miss],
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )

        sa_right = SituationalAwareness()
        sa_right.update(ShipState(ship_right), state_right)

        asteroids_right = sa_right.agent_ship.asteroids
        assert asteroids_right[0].tti == pytest.approx(5.0)
        assert asteroids_right[1].tti == pytest.approx(2.0)
        assert asteroids_right[2].tti is None

        ship_left = _make_ship_data(
            x=100.0,
            y=100.0,
            vx=-30.0,
            vy=0.0,
            radius=10.0,
            ship_id=1,
        )
        wrapped_hit = _make_asteroid(
            960.0,
            100.0,
            10.0,
            0.0,
            size=2,
            radius=10.0,
        )
        state_wrap = _make_game_state(
            ships=[ship_left],
            asteroids=[wrapped_hit],
            map_size=(1000, 1000),
            time=2.0,
            frame=2,
        )

        sa_wrap = SituationalAwareness()
        sa_wrap.update(ShipState(ship_left), state_wrap)

        assert sa_wrap.agent_ship.asteroids[0].tti == pytest.approx(3.0)


class TestSituationalAwarenessProperties:
    @given(
        ship_x=_FINITE_POS,
        ship_y=_FINITE_POS,
        map_width=st.integers(min_value=200, max_value=2000),
        map_height=st.integers(min_value=200, max_value=2000),
        xs=hnp.arrays(
            dtype=np.float64,
            shape=hnp.array_shapes(min_dims=1, max_dims=1, max_side=25),
            elements=_FINITE_POS,
        ),
        ys=hnp.arrays(
            dtype=np.float64,
            shape=hnp.array_shapes(min_dims=1, max_dims=1, max_side=25),
            elements=_FINITE_POS,
        ),
        sizes=st.lists(
            st.integers(min_value=1, max_value=4), min_size=1, max_size=25
        ),
        radii=st.lists(_POSITIVE_RADIUS, min_size=1, max_size=25),
    )
    @settings(max_examples=75)
    def test_wrapped_distance_never_exceeds_direct_distance(
        self,
        ship_x: float,
        ship_y: float,
        map_width: int,
        map_height: int,
        xs: npt.NDArray[np.float64],
        ys: npt.NDArray[np.float64],
        sizes: list[int],
        radii: list[float],
    ) -> None:
        count = min(int(xs.shape[0]), int(ys.shape[0]), len(sizes), len(radii))
        ship = _make_ship_data(x=ship_x % map_width, y=ship_y % map_height)
        asteroids = [
            _make_asteroid(
                float(xs.item(i)) % map_width,
                float(ys.item(i)) % map_height,
                0.0,
                0.0,
                sizes[i],
                radii[i],
            )
            for i in range(count)
        ]
        state = _make_game_state(
            ships=[ship],
            asteroids=asteroids,
            map_size=(map_width, map_height),
            time=1.0,
            frame=1,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        for asteroid in sa.agent_ship.asteroids:
            assert asteroid.distance_wrap <= asteroid.distance + 1e-9

    @given(
        query_radius=st.floats(
            min_value=0.0,
            max_value=1500.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        n_limit=st.integers(min_value=0, max_value=20),
        ship_x=st.floats(
            min_value=0.0,
            max_value=1000.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        ship_y=st.floats(
            min_value=0.0,
            max_value=1000.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        coordinates=st.lists(
            st.tuples(
                st.floats(
                    min_value=0.0,
                    max_value=1000.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                st.floats(
                    min_value=0.0,
                    max_value=1000.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
            ),
            min_size=0,
            max_size=20,
        ),
    )
    @settings(max_examples=75)
    def test_radius_and_nearest_n_invariants(
        self,
        query_radius: float,
        n_limit: int,
        ship_x: float,
        ship_y: float,
        coordinates: list[tuple[float, float]],
    ) -> None:
        ship = _make_ship_data(x=ship_x, y=ship_y)
        asteroids = [
            _make_asteroid(
                asteroid_x,
                asteroid_y,
                0.0,
                0.0,
                size=2,
                radius=10.0,
            )
            for asteroid_x, asteroid_y in coordinates
        ]
        state = _make_game_state(
            ships=[ship],
            asteroids=asteroids,
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        in_direct = sa.agent_ship.within_radius(query_radius)
        assert all(a.distance < query_radius for a in in_direct)

        in_wrapped = sa.agent_ship.within_radius_wrapper(query_radius)
        assert all(a.distance_wrap < query_radius for a in in_wrapped)

        nearest_direct = sa.agent_ship.nearest_n_asteroids(n_limit)
        assert len(nearest_direct) <= min(n_limit, len(asteroids))
        direct_distances = [asteroid.distance for asteroid in nearest_direct]
        assert direct_distances == sorted(direct_distances)

        nearest_wrapped = sa.agent_ship.nearest_n_asteroids_wrapped(n_limit)
        assert len(nearest_wrapped) <= min(n_limit, len(asteroids))
        wrapped_distances = [
            asteroid.distance_wrap for asteroid in nearest_wrapped
        ]
        assert wrapped_distances == sorted(wrapped_distances)

    @given(
        ship_x=st.floats(
            min_value=100.0,
            max_value=900.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        ship_y=st.floats(
            min_value=100.0,
            max_value=900.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        ship_vx=_FINITE_VEL,
        ship_vy=_FINITE_VEL,
        n_limit=st.integers(min_value=1, max_value=15),
        asteroids_spec=st.lists(
            st.tuples(
                st.floats(
                    min_value=100.0,
                    max_value=900.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                st.floats(
                    min_value=100.0,
                    max_value=900.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                _FINITE_VEL,
                _FINITE_VEL,
                st.integers(min_value=1, max_value=4),
                _POSITIVE_RADIUS,
            ),
            min_size=0,
            max_size=15,
        ),
    )
    @settings(max_examples=75)
    def test_soonest_impact_tti_ordering_and_non_negativity(
        self,
        ship_x: float,
        ship_y: float,
        ship_vx: float,
        ship_vy: float,
        n_limit: int,
        asteroids_spec: list[tuple[float, float, float, float, int, float]],
    ) -> None:
        ship = _make_ship_data(
            x=ship_x,
            y=ship_y,
            vx=ship_vx,
            vy=ship_vy,
            radius=15.0,
        )
        asteroids = [
            _make_asteroid(
                asteroid_x,
                asteroid_y,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            )
            for (
                asteroid_x,
                asteroid_y,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            ) in asteroids_spec
        ]
        state = _make_game_state(
            ships=[ship],
            asteroids=asteroids,
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        impacts = sa.agent_ship.soonest_impact_n_asteroids(n_limit)
        assert len(impacts) <= min(n_limit, len(asteroids))

        ttis: list[float] = []
        for asteroid in impacts:
            asteroid_tti = asteroid.tti
            assert asteroid_tti is not None
            assert not math.isnan(asteroid_tti)
            assert asteroid_tti >= 0.0
            ttis.append(asteroid_tti)

        assert ttis == sorted(ttis)

    @given(
        heading_0=_ANGLE_DEG,
        heading_1=_ANGLE_DEG,
        dt=st.floats(
            min_value=1e-3,
            max_value=5.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
    @settings(max_examples=75)
    def test_turn_rate_bounded_by_max_angular_step(
        self,
        heading_0: float,
        heading_1: float,
        dt: float,
    ) -> None:
        ship_0 = _make_ship_data(heading=heading_0)
        ship_1 = _make_ship_data(heading=heading_1)
        state_0 = _make_game_state(
            ships=[ship_0],
            asteroids=[],
            map_size=(1000, 1000),
            time=10.0,
            frame=1,
        )
        state_1 = _make_game_state(
            ships=[ship_1],
            asteroids=[],
            map_size=(1000, 1000),
            time=10.0 + dt,
            frame=2,
        )

        sa = SituationalAwareness()
        sa.update(ShipState(ship_0), state_0)
        sa.update(ShipState(ship_1), state_1)

        max_abs_rate = 180.0 / dt
        assert abs(sa.agent_ship.turn_rate) <= max_abs_rate + 1e-6

    @given(
        bullets=st.integers(min_value=0, max_value=500),
        sizes=st.lists(
            st.integers(min_value=1, max_value=4),
            min_size=0,
            max_size=30,
        ),
    )
    @settings(max_examples=75)
    def test_bullet_ratio_non_negative_and_finite(
        self,
        bullets: int,
        sizes: list[int],
    ) -> None:
        ship = _make_ship_data(bullets_remaining=bullets)
        asteroids = [
            _make_asteroid(100.0 + i, 100.0, 0.0, 0.0, size=size, radius=10.0)
            for i, size in enumerate(sizes)
        ]
        state = _make_game_state(
            ships=[ship],
            asteroids=asteroids,
            map_size=(1000, 1000),
            time=1.0,
            frame=1,
        )
        sa = SituationalAwareness()
        sa.update(ShipState(ship), state)

        ratio = sa.agent_ship.bullet_asteroid_equivalent_ratio
        assert math.isfinite(ratio)
        assert ratio >= 0.0
        if len(sizes) == 0:
            assert ratio == pytest.approx(1.0)

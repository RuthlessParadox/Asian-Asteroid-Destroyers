from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, Generic, NamedTuple, Protocol, TypeVar

import numpy as np

from asian_asteroid_destroyers.geometry import trim_angle

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import numpy.typing as npt
    from kesslergame.state_models import GameState, ShipState, ShipView

__all__ = [
    "OpponentShipView",
    "SituationalAwarenessMetrics",
    "VirtualViewSequence",
    "AsteroidView",
    "BulletView",
    "MineView",
    "AgentShip",
    "SituationalAwareness",
]

_INITIAL_ENTITY_CAPACITY: Final[int] = 128
_MIN_SPEED_SQUARED: Final[float] = 1e-12
_BULLET_SHOT_WEIGHTS: Final[tuple[int, int, int, int, int]] = (0, 1, 4, 13, 40)


class _EntityWithPositionAndVelocity(Protocol):
    @property
    def position(self) -> tuple[float, float]: ...
    @property
    def velocity(self) -> tuple[float, float]: ...


class OpponentShipView(NamedTuple):
    position: tuple[float, float]
    velocity: tuple[float, float]
    radius: float
    lives: int
    speed: float
    heading: float
    id: int

    @classmethod
    def from_view(cls, ship_view: ShipView) -> OpponentShipView:
        return cls(
            position=ship_view.position,
            velocity=ship_view.velocity,
            radius=ship_view.radius,
            lives=ship_view.lives_remaining,
            speed=ship_view.speed,
            heading=ship_view.heading,
            id=ship_view.id,
        )


class SituationalAwarenessMetrics:
    __slots__: tuple[str, ...] = (
        "average_asteroid_size",
        "std_asteroid_size",
        "average_asteroid_speed",
        "std_asteroid_speed",
    )

    average_asteroid_size: float
    std_asteroid_size: float
    average_asteroid_speed: float
    std_asteroid_speed: float

    def __init__(self) -> None:
        self.average_asteroid_size = 0.0
        self.std_asteroid_size = 0.0
        self.average_asteroid_speed = 0.0
        self.std_asteroid_speed = 0.0

    def update(self, sa: SituationalAwareness) -> None:
        sizes = sa.asteroid_sizes
        if sizes.size == 0:
            return

        velocities = sa.asteroid_velocities
        speeds = np.hypot(velocities[:, 0], velocities[:, 1])

        self.average_asteroid_size = float(np.mean(sizes))
        self.std_asteroid_size = float(np.std(sizes))
        self.average_asteroid_speed = float(np.mean(speeds))
        self.std_asteroid_speed = float(np.std(speeds))


T = TypeVar("T", "AsteroidView", "BulletView", "MineView")


class VirtualViewSequence(Generic[T]):
    __slots__: tuple[str, ...] = ("_view_class", "_sa", "_ship", "_size")
    _view_class: Final[type[T]]
    _sa: SituationalAwareness | None
    _ship: AgentShip | None
    _size: int

    def __init__(self, view_class: type[T]) -> None:
        self._view_class = view_class
        self._sa = None
        self._ship = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> T:
        size = self._size
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise IndexError(
                "Virtual sequence index out of tactical range bounds."
            )

        assert self._sa is not None
        assert self._ship is not None
        return self._view_class(self._sa, self._ship, index)

    def __iter__(self) -> Iterator[T]:
        sa = self._sa
        ship = self._ship
        view_class = self._view_class
        if sa is None or ship is None:
            return
        for index in range(self._size):
            yield view_class(sa, ship, index)

    def bind(
        self,
        sa: SituationalAwareness,
        ship: AgentShip,
        size: int,
    ) -> None:
        self._sa = sa
        self._ship = ship
        self._size = size


class AsteroidView:
    __slots__: tuple[str, ...] = ("_sa", "_ship", "_index")
    _sa: Final[SituationalAwareness]
    _ship: Final[AgentShip]
    _index: Final[int]

    def __init__(
        self,
        sa: SituationalAwareness,
        ship: AgentShip,
        index: int,
    ) -> None:
        self._sa = sa
        self._ship = ship
        self._index = index

    @property
    def index(self) -> int:
        return self._index

    @property
    def position(self) -> tuple[float, float]:
        asteroid_position: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.asteroid_positions[self._index]
        return asteroid_position.item(0), asteroid_position.item(1)

    @property
    def velocity(self) -> tuple[float, float]:
        asteroid_velocity: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.asteroid_velocities[self._index]
        return asteroid_velocity.item(0), asteroid_velocity.item(1)

    @property
    def size(self) -> int:
        return self._sa.asteroid_sizes.item(self._index)

    @property
    def radius(self) -> float:
        return self._sa.asteroid_radii.item(self._index)

    @property
    def distance(self) -> float:
        return self._ship.distances.item(self._index)

    @property
    def bearing(self) -> float:
        return self._ship.bearings.item(self._index)

    @property
    def position_wrap(self) -> tuple[float, float]:
        asteroid_position_wrap: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._ship.positions_wrap[self._index]
        return asteroid_position_wrap.item(0), asteroid_position_wrap.item(1)

    @property
    def distance_wrap(self) -> float:
        return self._ship.distances_wrap.item(self._index)

    @property
    def bearing_wrap(self) -> float:
        return self._ship.bearings_wrap.item(self._index)

    @property
    def speed(self) -> float:
        asteroid_velocity: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.asteroid_velocities[self._index]
        return math.hypot(asteroid_velocity.item(0), asteroid_velocity.item(1))

    @property
    def heading(self) -> float:
        asteroid_velocity: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.asteroid_velocities[self._index]
        return math.degrees(
            math.atan2(asteroid_velocity.item(1), asteroid_velocity.item(0))
        )

    @property
    def tti(self) -> float | None:
        asteroid_tti = self._ship.ttis.item(self._index)
        return None if math.isnan(asteroid_tti) else asteroid_tti


class BulletView:
    __slots__: tuple[str, ...] = ("_sa", "_ship", "_index")
    _sa: Final[SituationalAwareness]
    _ship: Final[AgentShip]
    _index: Final[int]

    def __init__(
        self,
        sa: SituationalAwareness,
        ship: AgentShip,
        index: int,
    ) -> None:
        self._sa = sa
        self._ship = ship
        self._index = index

    @property
    def index(self) -> int:
        return self._index

    @property
    def position(self) -> tuple[float, float]:
        bullet_position: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.bullet_positions[self._index]
        return bullet_position.item(0), bullet_position.item(1)

    @property
    def velocity(self) -> tuple[float, float]:
        bullet_velocity: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.bullet_velocities[self._index]
        return bullet_velocity.item(0), bullet_velocity.item(1)

    @property
    def heading(self) -> float:
        return self._sa.bullet_headings.item(self._index)

    @property
    def distance(self) -> float:
        return self._ship.bullet_distances.item(self._index)

    @property
    def bearing(self) -> float:
        return self._ship.bullet_bearings.item(self._index)


class MineView:
    __slots__: tuple[str, ...] = ("_sa", "_ship", "_index")
    _sa: Final[SituationalAwareness]
    _ship: Final[AgentShip]
    _index: Final[int]

    def __init__(
        self,
        sa: SituationalAwareness,
        ship: AgentShip,
        index: int,
    ) -> None:
        self._sa = sa
        self._ship = ship
        self._index = index

    @property
    def index(self) -> int:
        return self._index

    @property
    def position(self) -> tuple[float, float]:
        mine_position: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = self._sa.mine_positions[self._index]
        return mine_position.item(0), mine_position.item(1)

    @property
    def fuse_time(self) -> float:
        return self._sa.mine_fuse_times.item(self._index)

    @property
    def remaining_time(self) -> float:
        return self._sa.mine_remaining_times.item(self._index)

    @property
    def distance(self) -> float:
        return self._ship.mine_distances.item(self._index)

    @property
    def bearing(self) -> float:
        return self._ship.mine_bearings.item(self._index)


class AgentShip:
    __slots__: tuple[str, ...] = (
        "_time",
        "position",
        "velocity",
        "radius",
        "lives",
        "speed",
        "heading",
        "turn_rate",
        "acceleration",
        "bullets_remaining",
        "bullet_asteroid_equivalent_ratio",
        "asteroids",
        "bullets",
        "mines",
        "_sa",
        "_last_time",
        "last_position",
        "last_heading",
        "last_speed",
        "_ship_position_vector",
        "_ship_velocity_vector",
        "_tti_scratch_a",
        "_tti_scratch_b",
        "_tti_scratch_c",
        "_tti_scratch_d",
        "_cache_distance",
        "_cache_bearing",
        "_cache_position_wrap",
        "_cache_distance_wrap",
        "_cache_bearing_wrap",
        "_cache_tti",
        "_cache_bullet_distance",
        "_cache_bullet_bearing",
        "_cache_mine_distance",
        "_cache_mine_bearing",
    )

    _time: float
    position: tuple[float, float]
    velocity: tuple[float, float]
    radius: float
    lives: int
    speed: float
    heading: float
    turn_rate: float
    acceleration: float
    bullets_remaining: int
    bullet_asteroid_equivalent_ratio: float
    asteroids: VirtualViewSequence[AsteroidView]
    bullets: VirtualViewSequence[BulletView]
    mines: VirtualViewSequence[MineView]
    _sa: SituationalAwareness | None
    _last_time: float
    last_position: tuple[float, float]
    last_heading: float
    last_speed: float

    _ship_position_vector: npt.NDArray[np.float64]
    _ship_velocity_vector: npt.NDArray[np.float64]

    _tti_scratch_a: npt.NDArray[np.float64]
    _tti_scratch_b: npt.NDArray[np.float64]
    _tti_scratch_c: npt.NDArray[np.float64]
    _tti_scratch_d: npt.NDArray[np.float64]

    _cache_distance: npt.NDArray[np.float64] | None
    _cache_bearing: npt.NDArray[np.float64] | None
    _cache_position_wrap: npt.NDArray[np.float64] | None
    _cache_distance_wrap: npt.NDArray[np.float64] | None
    _cache_bearing_wrap: npt.NDArray[np.float64] | None
    _cache_tti: npt.NDArray[np.float64] | None
    _cache_bullet_distance: npt.NDArray[np.float64] | None
    _cache_bullet_bearing: npt.NDArray[np.float64] | None
    _cache_mine_distance: npt.NDArray[np.float64] | None
    _cache_mine_bearing: npt.NDArray[np.float64] | None

    def __init__(self) -> None:
        self._time = -1.0
        self.position = (0.0, 0.0)
        self.velocity = (0.0, 0.0)
        self.radius = 0.0
        self.lives = 0
        self.speed = 0.0
        self.heading = 0.0
        self.turn_rate = 0.0
        self.acceleration = 0.0

        self.bullets_remaining = 0
        self.bullet_asteroid_equivalent_ratio = 0.0

        self.asteroids = VirtualViewSequence(AsteroidView)
        self.bullets = VirtualViewSequence(BulletView)
        self.mines = VirtualViewSequence(MineView)
        self._sa = None

        self._last_time = -1.0
        self.last_position = (0.0, 0.0)
        self.last_heading = 0.0
        self.last_speed = 0.0

        self._ship_position_vector = np.zeros(2, dtype=np.float64)
        self._ship_velocity_vector = np.zeros(2, dtype=np.float64)

        self._tti_scratch_a = np.empty(0, dtype=np.float64)
        self._tti_scratch_b = np.empty(0, dtype=np.float64)
        self._tti_scratch_c = np.empty(0, dtype=np.float64)
        self._tti_scratch_d = np.empty(0, dtype=np.float64)

        self._invalidate_caches()

    @property
    def distances(self) -> npt.NDArray[np.float64]:
        cache_distance = self._cache_distance
        if cache_distance is None:
            sa = self._sa
            assert sa is not None
            cache_distance = self._compute_distances(sa.asteroid_positions)
            self._cache_distance = cache_distance
        return cache_distance

    @property
    def bearings(self) -> npt.NDArray[np.float64]:
        cache_bearing = self._cache_bearing
        if cache_bearing is None:
            sa = self._sa
            assert sa is not None
            cache_bearing = self._compute_bearings(sa.asteroid_positions)
            self._cache_bearing = cache_bearing
        return cache_bearing

    @property
    def positions_wrap(self) -> npt.NDArray[np.float64]:
        cache_position_wrap = self._cache_position_wrap
        if cache_position_wrap is None:
            sa = self._sa
            assert sa is not None
            positions = sa.asteroid_positions
            if positions.shape[0] == 0:
                cache_position_wrap = np.empty((0, 2), dtype=np.float64)
            else:
                map_size = sa.map_size
                half_map_size = sa.half_map_size
                delta = positions - self._ship_position_vector
                cache_position_wrap = np.where(
                    np.abs(delta) > half_map_size,
                    positions - np.sign(delta) * map_size,
                    positions,
                )
            self._cache_position_wrap = cache_position_wrap
        return cache_position_wrap

    @property
    def distances_wrap(self) -> npt.NDArray[np.float64]:
        cache_distance_wrap = self._cache_distance_wrap
        if cache_distance_wrap is None:
            cache_distance_wrap = self._compute_distances(self.positions_wrap)
            self._cache_distance_wrap = cache_distance_wrap
        return cache_distance_wrap

    @property
    def bearings_wrap(self) -> npt.NDArray[np.float64]:
        cache_bearing_wrap = self._cache_bearing_wrap
        if cache_bearing_wrap is None:
            cache_bearing_wrap = self._compute_bearings(self.positions_wrap)
            self._cache_bearing_wrap = cache_bearing_wrap
        return cache_bearing_wrap

    @property
    def ttis(self) -> npt.NDArray[np.float64]:
        cache_tti = self._cache_tti
        if cache_tti is None:
            cache_tti = self._compute_ttis()
            self._cache_tti = cache_tti
        return cache_tti

    @property
    def bullet_distances(self) -> npt.NDArray[np.float64]:
        cache_bullet_distance = self._cache_bullet_distance
        if cache_bullet_distance is None:
            sa = self._sa
            assert sa is not None
            cache_bullet_distance = self._compute_distances(
                sa.bullet_positions
            )
            self._cache_bullet_distance = cache_bullet_distance
        return cache_bullet_distance

    @property
    def bullet_bearings(self) -> npt.NDArray[np.float64]:
        cache_bullet_bearing = self._cache_bullet_bearing
        if cache_bullet_bearing is None:
            sa = self._sa
            assert sa is not None
            cache_bullet_bearing = self._compute_bearings(sa.bullet_positions)
            self._cache_bullet_bearing = cache_bullet_bearing
        return cache_bullet_bearing

    @property
    def mine_distances(self) -> npt.NDArray[np.float64]:
        cache_mine_distance = self._cache_mine_distance
        if cache_mine_distance is None:
            sa = self._sa
            assert sa is not None
            cache_mine_distance = self._compute_distances(sa.mine_positions)
            self._cache_mine_distance = cache_mine_distance
        return cache_mine_distance

    @property
    def mine_bearings(self) -> npt.NDArray[np.float64]:
        cache_mine_bearing = self._cache_mine_bearing
        if cache_mine_bearing is None:
            sa = self._sa
            assert sa is not None
            cache_mine_bearing = self._compute_bearings(sa.mine_positions)
            self._cache_mine_bearing = cache_mine_bearing
        return cache_mine_bearing

    def update(
        self,
        game_state: GameState,
        ship_state: ShipState,
        sa: SituationalAwareness,
    ) -> None:
        self._sa = sa
        self._last_time = self._time
        self.last_position = self.position
        self.last_heading = self.heading
        self.last_speed = self.speed

        self._invalidate_caches()

        ship_position = ship_state.position
        ship_velocity = ship_state.velocity
        self._time = game_state.time
        self.position = ship_position
        self.velocity = ship_velocity
        self._ship_position_vector[0] = ship_position[0]
        self._ship_position_vector[1] = ship_position[1]
        self._ship_velocity_vector[0] = ship_velocity[0]
        self._ship_velocity_vector[1] = ship_velocity[1]

        self.radius = ship_state.radius
        self.lives = ship_state.lives_remaining
        self.speed = ship_state.speed
        self.heading = ship_state.heading
        self.bullets_remaining = ship_state.bullets_remaining

        dt = self._time - self._last_time
        if dt > 0.0:
            self.turn_rate = trim_angle(self.heading - self.last_heading) / dt
            self.acceleration = (self.speed - self.last_speed) / dt
        else:
            self.turn_rate = 0.0
            self.acceleration = 0.0

        self.bullet_asteroid_equivalent_ratio = self._compute_bullet_ratio()

        self.asteroids.bind(sa, self, sa.asteroid_sizes.size)
        self.bullets.bind(sa, self, sa.bullet_headings.size)
        self.mines.bind(sa, self, sa.mine_fuse_times.size)

    def within_radius(self, radius: float) -> list[AsteroidView]:
        asteroid_distances = self.distances
        if asteroid_distances.size == 0:
            return []
        matching_indices = np.flatnonzero(asteroid_distances < radius)
        asteroids = self.asteroids
        return [
            asteroids[index]
            for index in matching_indices.tolist()  # pyright: ignore[reportAny]
        ]

    def within_radius_wrapper(self, radius: float) -> list[AsteroidView]:
        asteroid_distances_wrapped = self.distances_wrap
        if asteroid_distances_wrapped.size == 0:
            return []
        matching_indices = np.flatnonzero(asteroid_distances_wrapped < radius)
        asteroids = self.asteroids
        return [
            asteroids[index]
            for index in matching_indices.tolist()  # pyright: ignore[reportAny]
        ]

    def nearest_n_asteroids(self, n_asteroids: int) -> list[AsteroidView]:
        distances = self.distances
        size = distances.size
        if n_asteroids <= 0 or size == 0:
            return []
        if n_asteroids >= size:
            order = np.argsort(distances)
        else:
            k = n_asteroids - 1
            partition = np.argpartition(distances, k)[:n_asteroids]
            order = partition[np.argsort(distances[partition])]
        return [
            self.asteroids[index]
            for index in order.tolist()  # pyright: ignore[reportAny]
        ]

    def nearest_n_asteroids_wrapped(
        self,
        n_asteroids: int,
    ) -> list[AsteroidView]:
        distances_wrap = self.distances_wrap
        size = distances_wrap.size
        if n_asteroids <= 0 or size == 0:
            return []
        if n_asteroids >= size:
            order = np.argsort(distances_wrap)
        else:
            k = n_asteroids - 1
            partition = np.argpartition(distances_wrap, k)[:n_asteroids]
            order = partition[np.argsort(distances_wrap[partition])]
        return [
            self.asteroids[index]
            for index in order.tolist()  # pyright: ignore[reportAny]
        ]

    def soonest_impact_n_asteroids(
        self,
        n_asteroids: int,
    ) -> list[AsteroidView]:
        if n_asteroids <= 0:
            return []
        ttis = self.ttis
        if ttis.size == 0:
            return []
        valid_mask = ~np.isnan(ttis)
        if not np.any(valid_mask):
            return []

        valid_indices = np.flatnonzero(valid_mask)
        valid_ttis = ttis[valid_indices]
        valid_count = valid_ttis.size
        if n_asteroids >= valid_count:
            sorted_indices = valid_indices[np.argsort(valid_ttis)]
        else:
            k = n_asteroids - 1
            partition = np.argpartition(valid_ttis, k)[:n_asteroids]
            sorted_indices = valid_indices[
                partition[np.argsort(valid_ttis[partition])]
            ]
        return [
            self.asteroids[index]
            for index in sorted_indices.tolist()  # pyright: ignore[reportAny]
        ]

    def _invalidate_caches(self) -> None:
        self._cache_distance = None
        self._cache_bearing = None
        self._cache_position_wrap = None
        self._cache_distance_wrap = None
        self._cache_bearing_wrap = None
        self._cache_tti = None
        self._cache_bullet_distance = None
        self._cache_bullet_bearing = None
        self._cache_mine_distance = None
        self._cache_mine_bearing = None

    def _compute_distances(
        self,
        positions: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        if positions.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        delta = positions - self._ship_position_vector
        return np.hypot(delta[:, 0], delta[:, 1])

    def _compute_bearings(
        self,
        positions: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        if positions.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        delta = positions - self._ship_position_vector
        return np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))

    def _compute_ttis(self) -> npt.NDArray[np.float64]:
        assert self._sa is not None
        asteroid_count = self._sa.asteroid_sizes.size
        if asteroid_count == 0:
            return np.empty(0, dtype=np.float64)

        relative_positions = self.positions_wrap - self._ship_position_vector
        relative_velocities = (
            self._sa.asteroid_velocities - self._ship_velocity_vector
        )

        relative_positions_x = relative_positions[:, 0]
        relative_positions_y = relative_positions[:, 1]
        relative_velocities_x = relative_velocities[:, 0]
        relative_velocities_y = relative_velocities[:, 1]

        radii_sums = self._sa.asteroid_radii + self.radius

        quadratic_a = (
            relative_velocities_x * relative_velocities_x
            + relative_velocities_y * relative_velocities_y
        )
        quadratic_b = 2.0 * (
            relative_positions_x * relative_velocities_x
            + relative_positions_y * relative_velocities_y
        )
        quadratic_c = (
            relative_positions_x * relative_positions_x
            + relative_positions_y * relative_positions_y
        ) - radii_sums * radii_sums

        already_colliding = quadratic_c <= 0.0
        discriminant = (
            quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c
        )
        valid_quad = (
            (~already_colliding)
            & (quadratic_a > _MIN_SPEED_SQUARED)
            & (discriminant >= 0.0)
        )

        discriminant_square_root, inverse_2a, t_1_buffer, t_2_buffer = (
            self._ensure_tti_scratch(asteroid_count)
        )
        discriminant_square_root.fill(0.0)
        inverse_2a.fill(0.0)
        t_1_buffer.fill(np.inf)
        t_2_buffer.fill(np.inf)

        _ = np.sqrt(
            discriminant,
            out=discriminant_square_root,
            where=valid_quad,
        )
        _ = np.divide(0.5, quadratic_a, out=inverse_2a, where=valid_quad)

        _ = np.negative(quadratic_b, out=t_1_buffer)
        t_1_buffer -= discriminant_square_root
        t_1_buffer *= inverse_2a

        _ = np.negative(quadratic_b, out=t_2_buffer)
        t_2_buffer += discriminant_square_root
        t_2_buffer *= inverse_2a

        valid_non_negative_1 = valid_quad & (t_1_buffer >= 0.0)
        t_1_position = np.where(valid_non_negative_1, t_1_buffer, np.inf)

        valid_non_negative_2 = valid_quad & (t_2_buffer >= 0.0)
        t_2_position = np.where(valid_non_negative_2, t_2_buffer, np.inf)

        earliest = np.minimum(t_1_position, t_2_position)

        return np.where(
            already_colliding,
            0.0,
            np.where(np.isfinite(earliest), earliest, np.nan),
        )

    def _ensure_tti_scratch(
        self,
        count: int,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        buffer_a = self._grow_scratch_1d(count, self._tti_scratch_a)
        buffer_b = self._grow_scratch_1d(count, self._tti_scratch_b)
        buffer_c = self._grow_scratch_1d(count, self._tti_scratch_c)
        buffer_d = self._grow_scratch_1d(count, self._tti_scratch_d)

        self._tti_scratch_a = buffer_a
        self._tti_scratch_b = buffer_b
        self._tti_scratch_c = buffer_c
        self._tti_scratch_d = buffer_d

        return (
            buffer_a[:count],
            buffer_b[:count],
            buffer_c[:count],
            buffer_d[:count],
        )

    def _compute_bullet_ratio(self) -> float:
        bullets_remaining = self.bullets_remaining
        if bullets_remaining == -1:
            return math.inf

        assert self._sa is not None
        sizes = self._sa.asteroid_sizes
        if sizes.size == 0:
            return math.inf

        counts = np.bincount(sizes, minlength=5)
        shots_needed = (
            counts.item(1) * _BULLET_SHOT_WEIGHTS[1]
            + counts.item(2) * _BULLET_SHOT_WEIGHTS[2]
            + counts.item(3) * _BULLET_SHOT_WEIGHTS[3]
            + counts.item(4) * _BULLET_SHOT_WEIGHTS[4]
        )
        return (
            bullets_remaining / shots_needed if shots_needed > 0 else math.inf
        )

    @staticmethod
    def _grow_scratch_1d(
        required_capacity: int,
        buffer: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        current = buffer.shape[0]
        if required_capacity <= current:
            return buffer
        new_capacity = max(current * 2, required_capacity)
        return np.empty(new_capacity, dtype=np.float64)


class SituationalAwareness:
    __slots__: tuple[str, ...] = (
        "time",
        "agent_ship",
        "metrics",
        "size_ratio_threshold",
        "red_ships",
        "map_diagonal_length",
        "_asteroid_count",
        "_bullet_count",
        "_mine_count",
        "_map_size",
        "_half_map_size",
        "_asteroid_positions",
        "_asteroid_velocities",
        "_asteroid_sizes",
        "_asteroid_radii",
        "_bullet_positions",
        "_bullet_velocities",
        "_bullet_headings",
        "_mine_positions",
        "_mine_fuse_times",
        "_mine_remaining_times",
    )

    time: float
    agent_ship: AgentShip
    metrics: SituationalAwarenessMetrics
    size_ratio_threshold: Final[float]
    red_ships: list[OpponentShipView]
    map_diagonal_length: float

    _asteroid_count: int
    _bullet_count: int
    _mine_count: int

    _map_size: npt.NDArray[np.float64]
    _half_map_size: npt.NDArray[np.float64]

    _asteroid_positions: npt.NDArray[np.float64]
    _asteroid_velocities: npt.NDArray[np.float64]
    _asteroid_sizes: npt.NDArray[np.int8]
    _asteroid_radii: npt.NDArray[np.float64]

    _bullet_positions: npt.NDArray[np.float64]
    _bullet_velocities: npt.NDArray[np.float64]
    _bullet_headings: npt.NDArray[np.float64]

    _mine_positions: npt.NDArray[np.float64]
    _mine_fuse_times: npt.NDArray[np.float64]
    _mine_remaining_times: npt.NDArray[np.float64]

    def __init__(
        self,
        initial_capacity: int = _INITIAL_ENTITY_CAPACITY,
    ) -> None:
        cap = max(1, initial_capacity)
        self.time = 0.0
        self.agent_ship = AgentShip()
        self.metrics = SituationalAwarenessMetrics()
        self.size_ratio_threshold = 2.0
        self.red_ships = []
        self.map_diagonal_length = 0.0

        self._asteroid_count = 0
        self._bullet_count = 0
        self._mine_count = 0

        self._map_size = np.zeros(2, dtype=np.float64)
        self._half_map_size = np.zeros(2, dtype=np.float64)

        self._asteroid_positions = np.empty((cap, 2), dtype=np.float64)
        self._asteroid_velocities = np.empty((cap, 2), dtype=np.float64)
        self._asteroid_sizes = np.empty(cap, dtype=np.int8)
        self._asteroid_radii = np.empty(cap, dtype=np.float64)

        self._bullet_positions = np.empty((cap, 2), dtype=np.float64)
        self._bullet_velocities = np.empty((cap, 2), dtype=np.float64)
        self._bullet_headings = np.empty(cap, dtype=np.float64)

        self._mine_positions = np.empty((cap, 2), dtype=np.float64)
        self._mine_fuse_times = np.empty(cap, dtype=np.float64)
        self._mine_remaining_times = np.empty(cap, dtype=np.float64)

    @property
    def map_size(self) -> npt.NDArray[np.float64]:
        return self._map_size

    @property
    def half_map_size(self) -> npt.NDArray[np.float64]:
        return self._half_map_size

    @property
    def map_width(self) -> float:
        return self._map_size.item(0)

    @property
    def map_height(self) -> float:
        return self._map_size.item(1)

    @property
    def asteroid_positions(self) -> npt.NDArray[np.float64]:
        return self._asteroid_positions[: self._asteroid_count]

    @property
    def asteroid_velocities(self) -> npt.NDArray[np.float64]:
        return self._asteroid_velocities[: self._asteroid_count]

    @property
    def asteroid_sizes(self) -> npt.NDArray[np.int8]:
        return self._asteroid_sizes[: self._asteroid_count]

    @property
    def asteroid_radii(self) -> npt.NDArray[np.float64]:
        return self._asteroid_radii[: self._asteroid_count]

    @property
    def bullet_positions(self) -> npt.NDArray[np.float64]:
        return self._bullet_positions[: self._bullet_count]

    @property
    def bullet_velocities(self) -> npt.NDArray[np.float64]:
        return self._bullet_velocities[: self._bullet_count]

    @property
    def bullet_headings(self) -> npt.NDArray[np.float64]:
        return self._bullet_headings[: self._bullet_count]

    @property
    def mine_positions(self) -> npt.NDArray[np.float64]:
        return self._mine_positions[: self._mine_count]

    @property
    def mine_fuse_times(self) -> npt.NDArray[np.float64]:
        return self._mine_fuse_times[: self._mine_count]

    @property
    def mine_remaining_times(self) -> npt.NDArray[np.float64]:
        return self._mine_remaining_times[: self._mine_count]

    def update(self, ship_state: ShipState, game_state: GameState) -> None:
        self.time = game_state.time

        if self.map_diagonal_length == 0.0:
            map_x, map_y = game_state.map_size
            self._map_size[0] = map_x
            self._map_size[1] = map_y
            self._half_map_size[0] = 0.5 * map_x
            self._half_map_size[1] = 0.5 * map_y
            self.map_diagonal_length = math.hypot(map_x, map_y)

        asteroids_view = game_state.asteroids
        asteroid_count = len(asteroids_view)
        self._asteroid_count = asteroid_count
        self._ensure_asteroid_capacity(asteroid_count)
        self._populate_positions_and_velocities(
            asteroids_view,
            self._asteroid_positions,
            self._asteroid_velocities,
        )
        asteroid_sizes = self._asteroid_sizes
        asteroid_radii = self._asteroid_radii
        for index, asteroid in enumerate(asteroids_view):
            asteroid_sizes[index] = asteroid.size
            asteroid_radii[index] = asteroid.radius

        bullets_view = game_state.bullets
        bullet_count = len(bullets_view)
        self._bullet_count = bullet_count
        self._ensure_bullet_capacity(bullet_count)
        self._populate_positions_and_velocities(
            bullets_view,
            self._bullet_positions,
            self._bullet_velocities,
        )
        bullet_headings = self._bullet_headings
        for index, bullet in enumerate(bullets_view):
            bullet_headings[index] = bullet.heading

        mines_view = game_state.mines
        mine_count = len(mines_view)
        self._mine_count = mine_count
        self._ensure_mine_capacity(mine_count)
        mine_positions = self._mine_positions
        mine_fuse_times = self._mine_fuse_times
        mine_remaining_times = self._mine_remaining_times
        for index, mine in enumerate(mines_view):
            mine_position = mine.position
            mine_positions[index, 0] = mine_position[0]
            mine_positions[index, 1] = mine_position[1]
            mine_fuse_times[index] = mine.fuse_time
            mine_remaining_times[index] = mine.remaining_time

        self.agent_ship.update(game_state, ship_state, self)

        ships = game_state.ships
        if len(ships) <= 1:
            self.red_ships.clear()
        else:
            self.red_ships = [
                OpponentShipView.from_view(ship)
                for ship in ships
                if ship.id != ship_state.id
            ]

        self.metrics.update(self)

    def _ensure_asteroid_capacity(self, required_capacity: int) -> None:
        self._asteroid_positions = self._grow_2d_float(
            required_capacity,
            self._asteroid_positions,
        )
        self._asteroid_velocities = self._grow_2d_float(
            required_capacity,
            self._asteroid_velocities,
        )
        self._asteroid_sizes = self._grow_1d_int8(
            required_capacity,
            self._asteroid_sizes,
        )
        self._asteroid_radii = self._grow_1d_float(
            required_capacity,
            self._asteroid_radii,
        )

    def _ensure_bullet_capacity(self, required_capacity: int) -> None:
        self._bullet_positions = self._grow_2d_float(
            required_capacity,
            self._bullet_positions,
        )
        self._bullet_velocities = self._grow_2d_float(
            required_capacity,
            self._bullet_velocities,
        )
        self._bullet_headings = self._grow_1d_float(
            required_capacity,
            self._bullet_headings,
        )

    def _ensure_mine_capacity(self, required_capacity: int) -> None:
        self._mine_positions = self._grow_2d_float(
            required_capacity,
            self._mine_positions,
        )
        self._mine_fuse_times = self._grow_1d_float(
            required_capacity,
            self._mine_fuse_times,
        )
        self._mine_remaining_times = self._grow_1d_float(
            required_capacity,
            self._mine_remaining_times,
        )

    @staticmethod
    def _grow_2d_float(
        required_capacity: int,
        array: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        current = array.shape[0]
        if required_capacity <= current:
            return array
        new_cap = max(current * 2, required_capacity)
        return np.empty((new_cap, 2), dtype=np.float64)

    @staticmethod
    def _grow_1d_float(
        required_capacity: int,
        array: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        current = array.shape[0]
        if required_capacity <= current:
            return array
        new_cap = max(current * 2, required_capacity)
        return np.empty(new_cap, dtype=np.float64)

    @staticmethod
    def _grow_1d_int8(
        required_capacity: int,
        array: npt.NDArray[np.int8],
    ) -> npt.NDArray[np.int8]:
        current = array.shape[0]
        if required_capacity <= current:
            return array
        new_cap = max(current * 2, required_capacity)
        return np.empty(new_cap, dtype=np.int8)

    @staticmethod
    def _populate_positions_and_velocities(
        entities: Sequence[_EntityWithPositionAndVelocity],
        positions: npt.NDArray[np.float64],
        velocities: npt.NDArray[np.float64],
    ) -> None:
        for index, entity in enumerate(entities):
            position = entity.position
            velocity = entity.velocity
            positions[index, 0] = position[0]
            positions[index, 1] = position[1]
            velocities[index, 0] = velocity[0]
            velocities[index, 1] = velocity[1]

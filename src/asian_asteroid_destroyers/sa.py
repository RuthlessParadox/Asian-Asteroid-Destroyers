from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.geometry import trim_angle

if TYPE_CHECKING:
    import numpy.typing as npt
    from kesslergame.state_models import GameState, ShipState, ShipView

__all__ = [
    "AgentShip",
    "OpponentShipView",
    "SituationalAwareness",
]

_INITIAL_ENTITY_CAPACITY: Final[int] = 128
_BINCOUNT_ASTEROID_THRESHOLD: Final[int] = 18
_ARRAY_INGEST_ASTEROID_THRESHOLD: Final[int] = 256
_ARRAY_INGEST_BULLET_THRESHOLD: Final[int] = 256
_ARRAY_INGEST_MINE_THRESHOLD: Final[int] = 256
_BULLET_SHOT_WEIGHTS: Final[tuple[int, int, int, int, int]] = (0, 1, 4, 13, 40)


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


def _alloc_2d_float(
    required_capacity: int,
    array: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty((new_capacity, 2), dtype=np.float64)


def _alloc_1d_float(
    required_capacity: int,
    array: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty(new_capacity, dtype=np.float64)


def _alloc_1d_int8(
    required_capacity: int,
    array: npt.NDArray[np.int8],
) -> npt.NDArray[np.int8]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty(new_capacity, dtype=np.int8)


def _require_raw_list(game_state: object, attribute_name: str) -> list[object]:
    raw = getattr(game_state, attribute_name, None)
    if not isinstance(raw, list):
        raise TypeError(
            f"Expected GameState.{attribute_name} to be a raw list buffer."
        )
    return raw  # pyright: ignore[reportUnknownVariableType]


def _ingest_asteroid_rows_loop(
    raw_asteroids: list[object],
    count: int,
    positions: npt.NDArray[np.float64],
    velocities: npt.NDArray[np.float64],
    sizes: npt.NDArray[np.int8],
    radii: npt.NDArray[np.float64],
) -> None:
    for i in range(count):
        row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
            raw_asteroids[i]
        )
        positions[i, 0] = row[0]
        positions[i, 1] = row[1]
        velocities[i, 0] = row[2]
        velocities[i, 1] = row[3]
        sizes[i] = row[4]
        radii[i] = row[6]


def _ingest_bullet_rows_loop(
    raw_bullets: list[object],
    count: int,
    positions: npt.NDArray[np.float64],
    velocities: npt.NDArray[np.float64],
    headings: npt.NDArray[np.float64],
) -> None:
    for i in range(count):
        row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
            raw_bullets[i]
        )
        positions[i, 0] = row[0]
        positions[i, 1] = row[1]
        velocities[i, 0] = row[2]
        velocities[i, 1] = row[3]
        headings[i] = row[6]


def _ingest_mine_rows_loop(
    raw_mines: list[object],
    count: int,
    positions: npt.NDArray[np.float64],
    fuse_times: npt.NDArray[np.float64],
    remaining_times: npt.NDArray[np.float64],
) -> None:
    for i in range(count):
        row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
            raw_mines[i]
        )
        positions[i, 0] = row[0]
        positions[i, 1] = row[1]
        fuse_times[i] = row[3]
        remaining_times[i] = row[4]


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
        "asteroid_count",
        "bullet_count",
        "mine_count",
        "_sa",
        "_last_time",
        "last_position",
        "last_heading",
        "last_speed",
        "_cached_bullet_ratio",
        "_bullet_ratio_dirty",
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
    asteroid_count: int
    bullet_count: int
    mine_count: int
    _sa: SituationalAwareness | None
    _last_time: float
    last_position: tuple[float, float]
    last_heading: float
    last_speed: float
    _cached_bullet_ratio: float
    _bullet_ratio_dirty: bool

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
        self.asteroid_count = 0
        self.bullet_count = 0
        self.mine_count = 0

        self._sa = None
        self._last_time = -1.0
        self.last_position = (0.0, 0.0)
        self.last_heading = 0.0
        self.last_speed = 0.0
        self._cached_bullet_ratio = math.inf
        self._bullet_ratio_dirty = True

    @property
    def bullet_asteroid_equivalent_ratio(self) -> float:
        if self._bullet_ratio_dirty:
            self._cached_bullet_ratio = self._compute_bullet_ratio()
            self._bullet_ratio_dirty = False
        return self._cached_bullet_ratio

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

        ship_position = ship_state.position
        ship_velocity = ship_state.velocity
        self._time = game_state.time
        self.position = ship_position
        self.velocity = ship_velocity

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

        self.asteroid_count = sa.asteroid_count
        self.bullet_count = sa.bullet_count
        self.mine_count = sa.mine_count
        self._bullet_ratio_dirty = True

    def _compute_bullet_ratio(self) -> float:
        bullets_remaining = self.bullets_remaining
        if bullets_remaining == -1:
            return math.inf
        if bullets_remaining == 0:
            return 0.0
        asteroid_count = self.asteroid_count
        if asteroid_count == 0:
            return math.inf

        sa = self._sa
        assert sa is not None
        sizes = sa.asteroid_sizes

        if asteroid_count < _BINCOUNT_ASTEROID_THRESHOLD:
            count_1 = count_2 = count_3 = count_4 = 0
            for size in sizes.tolist():  # pyright: ignore[reportAny]
                size: int
                if size == 1:
                    count_1 += 1
                elif size == 2:
                    count_2 += 1
                elif size == 3:
                    count_3 += 1
                elif size == 4:
                    count_4 += 1
            shots_needed = (
                count_1 * _BULLET_SHOT_WEIGHTS[1]
                + count_2 * _BULLET_SHOT_WEIGHTS[2]
                + count_3 * _BULLET_SHOT_WEIGHTS[3]
                + count_4 * _BULLET_SHOT_WEIGHTS[4]
            )
        else:
            counts = np.bincount(sizes, minlength=5)
            shots_needed = (
                counts.item(1) * _BULLET_SHOT_WEIGHTS[1]
                + counts.item(2) * _BULLET_SHOT_WEIGHTS[2]
                + counts.item(3) * _BULLET_SHOT_WEIGHTS[3]
                + counts.item(4) * _BULLET_SHOT_WEIGHTS[4]
            )

        return bullets_remaining / shots_needed


class SituationalAwareness:
    __slots__: tuple[str, ...] = (
        "time",
        "agent_ship",
        "red_ships",
        "map_diagonal_length",
        "asteroid_count",
        "bullet_count",
        "mine_count",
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
    red_ships: list[OpponentShipView]
    map_diagonal_length: float

    asteroid_count: int
    bullet_count: int
    mine_count: int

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
        self.red_ships = []
        self.map_diagonal_length = 0.0

        self.asteroid_count = 0
        self.bullet_count = 0
        self.mine_count = 0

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
        return self._asteroid_positions[: self.asteroid_count]

    @property
    def asteroid_velocities(self) -> npt.NDArray[np.float64]:
        return self._asteroid_velocities[: self.asteroid_count]

    @property
    def asteroid_sizes(self) -> npt.NDArray[np.int8]:
        return self._asteroid_sizes[: self.asteroid_count]

    @property
    def asteroid_radii(self) -> npt.NDArray[np.float64]:
        return self._asteroid_radii[: self.asteroid_count]

    @property
    def bullet_positions(self) -> npt.NDArray[np.float64]:
        return self._bullet_positions[: self.bullet_count]

    @property
    def bullet_velocities(self) -> npt.NDArray[np.float64]:
        return self._bullet_velocities[: self.bullet_count]

    @property
    def bullet_headings(self) -> npt.NDArray[np.float64]:
        return self._bullet_headings[: self.bullet_count]

    @property
    def mine_positions(self) -> npt.NDArray[np.float64]:
        return self._mine_positions[: self.mine_count]

    @property
    def mine_fuse_times(self) -> npt.NDArray[np.float64]:
        return self._mine_fuse_times[: self.mine_count]

    @property
    def mine_remaining_times(self) -> npt.NDArray[np.float64]:
        return self._mine_remaining_times[: self.mine_count]

    def update(self, ship_state: ShipState, game_state: GameState) -> None:
        self.time = game_state.time

        if self.map_diagonal_length == 0.0:
            map_x, map_y = game_state.map_size
            self._map_size[0] = map_x
            self._map_size[1] = map_y
            self._half_map_size[0] = 0.5 * map_x
            self._half_map_size[1] = 0.5 * map_y
            self.map_diagonal_length = math.hypot(map_x, map_y)

        self._ingest_raw_asteroids(
            _require_raw_list(game_state, "_asteroid_data")
        )
        self._ingest_raw_bullets(_require_raw_list(game_state, "_bullet_data"))
        self._ingest_raw_mines(_require_raw_list(game_state, "_mine_data"))

        self.agent_ship.update(game_state, ship_state, self)

        self._ingest_raw_ships(
            _require_raw_list(game_state, "_ship_data"),
            ship_state.id,
        )

    def _ensure_asteroid_capacity(self, required_capacity: int) -> None:
        self._asteroid_positions = _alloc_2d_float(
            required_capacity,
            self._asteroid_positions,
        )
        self._asteroid_velocities = _alloc_2d_float(
            required_capacity,
            self._asteroid_velocities,
        )
        self._asteroid_sizes = _alloc_1d_int8(
            required_capacity,
            self._asteroid_sizes,
        )
        self._asteroid_radii = _alloc_1d_float(
            required_capacity,
            self._asteroid_radii,
        )

    def _ensure_bullet_capacity(self, required_capacity: int) -> None:
        self._bullet_positions = _alloc_2d_float(
            required_capacity,
            self._bullet_positions,
        )
        self._bullet_velocities = _alloc_2d_float(
            required_capacity,
            self._bullet_velocities,
        )
        self._bullet_headings = _alloc_1d_float(
            required_capacity,
            self._bullet_headings,
        )

    def _ensure_mine_capacity(self, required_capacity: int) -> None:
        self._mine_positions = _alloc_2d_float(
            required_capacity,
            self._mine_positions,
        )
        self._mine_fuse_times = _alloc_1d_float(
            required_capacity,
            self._mine_fuse_times,
        )
        self._mine_remaining_times = _alloc_1d_float(
            required_capacity,
            self._mine_remaining_times,
        )

    def _ingest_raw_asteroids(self, raw_asteroids: list[object]) -> None:
        count = len(raw_asteroids)
        self.asteroid_count = count
        if count == 0:
            return
        self._ensure_asteroid_capacity(count)

        positions = self._asteroid_positions
        velocities = self._asteroid_velocities
        sizes = self._asteroid_sizes
        radii = self._asteroid_radii

        if count >= _ARRAY_INGEST_ASTEROID_THRESHOLD:
            raw_array = np.asarray(raw_asteroids, dtype=np.float64)
            positions[:count, 0] = raw_array[:, 0]
            positions[:count, 1] = raw_array[:, 1]
            velocities[:count, 0] = raw_array[:, 2]
            velocities[:count, 1] = raw_array[:, 3]
            sizes[:count] = raw_array[:, 4].astype(np.int8, copy=False)
            radii[:count] = raw_array[:, 6]
            return

        _ingest_asteroid_rows_loop(
            raw_asteroids,
            count,
            positions,
            velocities,
            sizes,
            radii,
        )

    def _ingest_raw_bullets(self, raw_bullets: list[object]) -> None:
        count = len(raw_bullets)
        self.bullet_count = count
        if count == 0:
            return
        self._ensure_bullet_capacity(count)

        positions = self._bullet_positions
        velocities = self._bullet_velocities
        headings = self._bullet_headings

        if count >= _ARRAY_INGEST_BULLET_THRESHOLD:
            raw_array = np.asarray(raw_bullets, dtype=np.float64)
            positions[:count, 0] = raw_array[:, 0]
            positions[:count, 1] = raw_array[:, 1]
            velocities[:count, 0] = raw_array[:, 2]
            velocities[:count, 1] = raw_array[:, 3]
            headings[:count] = raw_array[:, 6]
            return

        _ingest_bullet_rows_loop(
            raw_bullets,
            count,
            positions,
            velocities,
            headings,
        )

    def _ingest_raw_mines(self, raw_mines: list[object]) -> None:
        count = len(raw_mines)
        self.mine_count = count
        if count == 0:
            return
        self._ensure_mine_capacity(count)

        positions = self._mine_positions
        fuse_times = self._mine_fuse_times
        remaining_times = self._mine_remaining_times

        if count >= _ARRAY_INGEST_MINE_THRESHOLD:
            raw_array = np.asarray(raw_mines, dtype=np.float64)
            positions[:count, 0] = raw_array[:, 0]
            positions[:count, 1] = raw_array[:, 1]
            fuse_times[:count] = raw_array[:, 3]
            remaining_times[:count] = raw_array[:, 4]
            return

        _ingest_mine_rows_loop(
            raw_mines,
            count,
            positions,
            fuse_times,
            remaining_times,
        )

    def _ingest_raw_ships(
        self,
        raw_ships: list[object],
        ship_id: int,
    ) -> None:
        red = self.red_ships
        red.clear()
        if len(raw_ships) <= 1:
            return
        for row in raw_ships:  # pyright: ignore[reportAssignmentType]
            row: list[float | bool]
            other_id: int = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
                row[8]
            )
            if other_id == ship_id:
                continue
            red.append(
                OpponentShipView(
                    position=(row[0], row[1]),
                    velocity=(row[2], row[3]),
                    radius=row[7],
                    lives=(  # type: ignore[bad-argument-type]  # pyright: ignore[reportArgumentType]
                        row[11]
                    ),
                    speed=row[4],
                    heading=row[5],
                    id=other_id,
                )
            )

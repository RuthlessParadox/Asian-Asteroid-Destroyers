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
_MIN_SPEED_SQUARED: Final[float] = 1e-12
_BULLET_SHOT_WEIGHTS: Final[tuple[int, int, int, int, int]] = (0, 1, 4, 13, 40)
_RAD_TO_DEG: Final[float] = 180.0 / math.pi
_EMPTY_F64: Final[npt.NDArray[np.float64]] = np.empty(0, dtype=np.float64)
_EMPTY_2D_F64: Final[npt.NDArray[np.float64]] = np.empty(
    (0, 2),
    dtype=np.float64,
)
_EMPTY_INDEX: Final[npt.NDArray[np.intp]] = np.empty(0, dtype=np.intp)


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


def _grow_2d_float(
    required_capacity: int,
    array: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty((new_capacity, 2), dtype=np.float64)


def _grow_1d_float(
    required_capacity: int,
    array: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty(new_capacity, dtype=np.float64)


def _grow_1d_int8(
    required_capacity: int,
    array: npt.NDArray[np.int8],
) -> npt.NDArray[np.int8]:
    current = array.shape[0]
    if required_capacity <= current:
        return array
    new_capacity = max(current * 2, required_capacity)
    return np.empty(new_capacity, dtype=np.int8)


def _top_k_indices(
    values: npt.NDArray[np.float64],
    k: int,
    out: npt.NDArray[np.intp],
) -> npt.NDArray[np.intp]:
    size = values.size
    if k <= 0 or size == 0:
        return _EMPTY_INDEX
    if k >= size:
        return np.argsort(values, kind="mergesort")
    kth = k - 1
    partition = np.argpartition(values, kth)[:k]
    order = np.argsort(values[partition], kind="mergesort")
    selected = out[:k]
    _ = np.take(partition, order, out=selected)
    return selected


def _require_raw_list(game_state: object, attribute_name: str) -> list[object]:
    raw = getattr(game_state, attribute_name, None)
    if not isinstance(raw, list):
        raise TypeError(
            f"Expected GameState.{attribute_name} to be a raw list buffer."
        )
    return raw  # pyright: ignore[reportUnknownVariableType]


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
        "asteroid_count",
        "bullet_count",
        "mine_count",
        "_sa",
        "_last_time",
        "last_position",
        "last_heading",
        "last_speed",
        "_ship_position_vector",
        "_ship_velocity_vector",
        "_delta_scratch",
        "_wrap_positions_scratch",
        "_wrap_delta_scratch",
        "_wrap_abs_scratch",
        "_wrap_greater_than_mask",
        "_wrap_positive_mask",
        "_wrap_negative_mask",
        "_tti_scratch_a",
        "_tti_scratch_b",
        "_tti_scratch_c",
        "_tti_scratch_d",
        "_tti_scratch_e",
        "_tti_scratch_f",
        "_tti_scratch_g",
        "_tti_scratch_h",
        "_tti_bool_a",
        "_tti_bool_b",
        "_tti_bool_c",
        "_tti_out_scratch",
        "_top_k_index_scratch",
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
    asteroid_count: int
    bullet_count: int
    mine_count: int
    _sa: SituationalAwareness | None
    _last_time: float
    last_position: tuple[float, float]
    last_heading: float
    last_speed: float

    _ship_position_vector: npt.NDArray[np.float64]
    _ship_velocity_vector: npt.NDArray[np.float64]

    _delta_scratch: npt.NDArray[np.float64]
    _wrap_positions_scratch: npt.NDArray[np.float64]
    _wrap_delta_scratch: npt.NDArray[np.float64]
    _wrap_abs_scratch: npt.NDArray[np.float64]
    _wrap_greater_than_mask: npt.NDArray[np.bool]
    _wrap_positive_mask: npt.NDArray[np.bool]
    _wrap_negative_mask: npt.NDArray[np.bool]

    _tti_scratch_a: npt.NDArray[np.float64]
    _tti_scratch_b: npt.NDArray[np.float64]
    _tti_scratch_c: npt.NDArray[np.float64]
    _tti_scratch_d: npt.NDArray[np.float64]
    _tti_scratch_e: npt.NDArray[np.float64]
    _tti_scratch_f: npt.NDArray[np.float64]
    _tti_scratch_g: npt.NDArray[np.float64]
    _tti_scratch_h: npt.NDArray[np.float64]
    _tti_bool_a: npt.NDArray[np.bool]
    _tti_bool_b: npt.NDArray[np.bool]
    _tti_bool_c: npt.NDArray[np.bool]
    _tti_out_scratch: npt.NDArray[np.float64]
    _top_k_index_scratch: npt.NDArray[np.intp]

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
        self.asteroid_count = 0
        self.bullet_count = 0
        self.mine_count = 0

        self._sa = None
        self._last_time = -1.0
        self.last_position = (0.0, 0.0)
        self.last_heading = 0.0
        self.last_speed = 0.0

        self._ship_position_vector = np.zeros(2, dtype=np.float64)
        self._ship_velocity_vector = np.zeros(2, dtype=np.float64)

        self._delta_scratch = _EMPTY_2D_F64
        self._wrap_positions_scratch = _EMPTY_2D_F64
        self._wrap_delta_scratch = _EMPTY_2D_F64
        self._wrap_abs_scratch = _EMPTY_2D_F64
        self._wrap_greater_than_mask = np.empty((0, 2), dtype=bool)
        self._wrap_positive_mask = np.empty((0, 2), dtype=bool)
        self._wrap_negative_mask = np.empty((0, 2), dtype=bool)

        self._tti_scratch_a = _EMPTY_F64
        self._tti_scratch_b = _EMPTY_F64
        self._tti_scratch_c = _EMPTY_F64
        self._tti_scratch_d = _EMPTY_F64
        self._tti_scratch_e = _EMPTY_F64
        self._tti_scratch_f = _EMPTY_F64
        self._tti_scratch_g = _EMPTY_F64
        self._tti_scratch_h = _EMPTY_F64
        self._tti_bool_a = np.empty(0, dtype=bool)
        self._tti_bool_b = np.empty(0, dtype=bool)
        self._tti_bool_c = np.empty(0, dtype=bool)
        self._tti_out_scratch = _EMPTY_F64
        self._top_k_index_scratch = _EMPTY_INDEX

        self._invalidate_caches()

    @property
    def distances(self) -> npt.NDArray[np.float64]:
        cached = self._cache_distance
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_distances(sa.asteroid_positions)
            self._cache_distance = cached
        return cached

    @property
    def bearings(self) -> npt.NDArray[np.float64]:
        cached = self._cache_bearing
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_bearings(sa.asteroid_positions)
            self._cache_bearing = cached
        return cached

    @property
    def positions_wrap(self) -> npt.NDArray[np.float64]:
        cached = self._cache_position_wrap
        if cached is None:
            sa = self._sa
            assert sa is not None
            positions = sa.asteroid_positions
            count = positions.shape[0]
            if count == 0:
                cached = _EMPTY_2D_F64
            else:
                cached = self._compute_wrapped_positions(
                    positions=positions,
                    map_size=sa.map_size,
                    half_map_size=sa.half_map_size,
                )
            self._cache_position_wrap = cached
        return cached

    @property
    def distances_wrap(self) -> npt.NDArray[np.float64]:
        cached = self._cache_distance_wrap
        if cached is None:
            cached = self._compute_distances(self.positions_wrap)
            self._cache_distance_wrap = cached
        return cached

    @property
    def bearings_wrap(self) -> npt.NDArray[np.float64]:
        cached = self._cache_bearing_wrap
        if cached is None:
            cached = self._compute_bearings(self.positions_wrap)
            self._cache_bearing_wrap = cached
        return cached

    @property
    def ttis(self) -> npt.NDArray[np.float64]:
        cached = self._cache_tti
        if cached is None:
            cached = self._compute_ttis()
            self._cache_tti = cached
        return cached

    @property
    def bullet_distances(self) -> npt.NDArray[np.float64]:
        cached = self._cache_bullet_distance
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_distances(sa.bullet_positions)
            self._cache_bullet_distance = cached
        return cached

    @property
    def bullet_bearings(self) -> npt.NDArray[np.float64]:
        cached = self._cache_bullet_bearing
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_bearings(sa.bullet_positions)
            self._cache_bullet_bearing = cached
        return cached

    @property
    def mine_distances(self) -> npt.NDArray[np.float64]:
        cached = self._cache_mine_distance
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_distances(sa.mine_positions)
            self._cache_mine_distance = cached
        return cached

    @property
    def mine_bearings(self) -> npt.NDArray[np.float64]:
        cached = self._cache_mine_bearing
        if cached is None:
            sa = self._sa
            assert sa is not None
            cached = self._compute_bearings(sa.mine_positions)
            self._cache_mine_bearing = cached
        return cached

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

        self.asteroid_count = sa.asteroid_count
        self.bullet_count = sa.bullet_count
        self.mine_count = sa.mine_count
        self.bullet_asteroid_equivalent_ratio = self._compute_bullet_ratio()

    def within_radius_indices(self, radius: float) -> npt.NDArray[np.intp]:
        asteroid_distances = self.distances
        if asteroid_distances.size == 0:
            return _EMPTY_INDEX
        return np.flatnonzero(asteroid_distances < radius)

    def within_radius_wrapped_indices(
        self,
        radius: float,
    ) -> npt.NDArray[np.intp]:
        asteroid_distances_wrapped = self.distances_wrap
        if asteroid_distances_wrapped.size == 0:
            return _EMPTY_INDEX
        return np.flatnonzero(asteroid_distances_wrapped < radius)

    def nearest_n_asteroid_indices(
        self,
        n_asteroids: int,
    ) -> npt.NDArray[np.intp]:
        distances = self.distances
        size = distances.size
        if n_asteroids <= 0 or size == 0:
            return _EMPTY_INDEX
        if n_asteroids >= size:
            return np.argsort(distances, kind="mergesort")
        self._ensure_top_k_scratch(n_asteroids)
        return _top_k_indices(
            distances,
            n_asteroids,
            self._top_k_index_scratch,
        )

    def nearest_n_asteroid_wrapped_indices(
        self,
        n_asteroids: int,
    ) -> npt.NDArray[np.intp]:
        distances_wrap = self.distances_wrap
        size = distances_wrap.size
        if n_asteroids <= 0 or size == 0:
            return _EMPTY_INDEX
        if n_asteroids >= size:
            return np.argsort(distances_wrap, kind="mergesort")
        self._ensure_top_k_scratch(n_asteroids)
        return _top_k_indices(
            distances_wrap,
            n_asteroids,
            self._top_k_index_scratch,
        )

    def soonest_impact_n_asteroid_indices(
        self,
        n_asteroids: int,
    ) -> npt.NDArray[np.intp]:
        if n_asteroids <= 0:
            return _EMPTY_INDEX
        ttis = self.ttis
        if ttis.size == 0:
            return _EMPTY_INDEX
        valid_indices = np.flatnonzero(np.isfinite(ttis))
        valid_count = valid_indices.size
        if valid_count == 0:
            return _EMPTY_INDEX
        valid_ttis = ttis[valid_indices]
        if n_asteroids >= valid_count:
            order = np.argsort(valid_ttis, kind="mergesort")
            return valid_indices[order]
        self._ensure_top_k_scratch(n_asteroids)
        order = _top_k_indices(
            valid_ttis,
            n_asteroids,
            self._top_k_index_scratch,
        )
        return valid_indices[order]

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

    def _ensure_top_k_scratch(self, count: int) -> None:
        if self._top_k_index_scratch.shape[0] < count:
            new_cap = max(self._top_k_index_scratch.shape[0] * 2, count)
            self._top_k_index_scratch = np.empty(new_cap, dtype=np.intp)

    def _ensure_delta_scratch(self, count: int) -> npt.NDArray[np.float64]:
        if self._delta_scratch.shape[0] < count:
            new_cap = max(self._delta_scratch.shape[0] * 2, count)
            self._delta_scratch = np.empty((new_cap, 2), dtype=np.float64)
        return self._delta_scratch[:count]

    def _compute_wrapped_positions(
        self,
        positions: npt.NDArray[np.float64],
        map_size: npt.NDArray[np.float64],
        half_map_size: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        count = positions.shape[0]
        if self._wrap_positions_scratch.shape[0] < count:
            new_cap = max(self._wrap_positions_scratch.shape[0] * 2, count)
            self._wrap_positions_scratch = np.empty(
                (new_cap, 2),
                dtype=np.float64,
            )
            self._wrap_delta_scratch = np.empty((new_cap, 2), dtype=np.float64)
            self._wrap_abs_scratch = np.empty((new_cap, 2), dtype=np.float64)
            self._wrap_greater_than_mask = np.empty((new_cap, 2), dtype=bool)
            self._wrap_positive_mask = np.empty((new_cap, 2), dtype=bool)
            self._wrap_negative_mask = np.empty((new_cap, 2), dtype=bool)

        out = self._wrap_positions_scratch[:count]
        delta = self._wrap_delta_scratch[:count]
        abs_delta = self._wrap_abs_scratch[:count]
        greater_than_mask = self._wrap_greater_than_mask[:count]
        positive_mask = self._wrap_positive_mask[:count]
        negative_mask = self._wrap_negative_mask[:count]

        np.copyto(out, positions)
        _ = np.subtract(positions, self._ship_position_vector, out=delta)
        _ = np.abs(delta, out=abs_delta)
        _ = np.greater(abs_delta, half_map_size, out=greater_than_mask)

        if not np.any(greater_than_mask):
            return out

        _ = np.greater(delta, 0.0, out=positive_mask)
        _ = np.logical_and(greater_than_mask, positive_mask, out=positive_mask)
        _ = np.less(delta, 0.0, out=negative_mask)
        _ = np.logical_and(greater_than_mask, negative_mask, out=negative_mask)

        _ = np.subtract(out, map_size, out=out, where=positive_mask)
        _ = np.add(out, map_size, out=out, where=negative_mask)
        return out

    def _compute_distances(
        self,
        positions: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        count = positions.shape[0]
        if count == 0:
            return _EMPTY_F64
        delta = self._ensure_delta_scratch(count)
        _ = np.subtract(positions, self._ship_position_vector, out=delta)
        return np.hypot(delta[:, 0], delta[:, 1])

    def _compute_bearings(
        self,
        positions: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        count = positions.shape[0]
        if count == 0:
            return _EMPTY_F64
        delta = self._ensure_delta_scratch(count)
        _ = np.subtract(positions, self._ship_position_vector, out=delta)
        angles = np.arctan2(delta[:, 1], delta[:, 0])
        angles *= _RAD_TO_DEG
        return angles

    def _compute_ttis(self) -> npt.NDArray[np.float64]:
        sa = self._sa
        assert sa is not None
        asteroid_count = sa.asteroid_count
        if asteroid_count == 0:
            return _EMPTY_F64

        if self._tti_scratch_a.shape[0] < asteroid_count:
            new_cap = max(self._tti_scratch_a.shape[0] * 2, asteroid_count)
            self._tti_scratch_a = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_b = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_c = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_d = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_e = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_f = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_g = np.empty(new_cap, dtype=np.float64)
            self._tti_scratch_h = np.empty(new_cap, dtype=np.float64)
            self._tti_bool_a = np.empty(new_cap, dtype=bool)
            self._tti_bool_b = np.empty(new_cap, dtype=bool)
            self._tti_bool_c = np.empty(new_cap, dtype=bool)
            self._tti_out_scratch = np.empty(new_cap, dtype=np.float64)

        relative_x = self._tti_scratch_a[:asteroid_count]
        relative_y = self._tti_scratch_b[:asteroid_count]
        quadratic_a = self._tti_scratch_c[:asteroid_count]
        quadratic_b = self._tti_scratch_d[:asteroid_count]
        quadratic_c = self._tti_scratch_e[:asteroid_count]
        discriminant = self._tti_scratch_f[:asteroid_count]
        sqrt_discriminant = self._tti_scratch_g[:asteroid_count]
        inverse_2a = self._tti_scratch_h[:asteroid_count]
        mask_a = self._tti_bool_a[:asteroid_count]
        mask_b = self._tti_bool_b[:asteroid_count]
        valid_quad = self._tti_bool_c[:asteroid_count]
        out = self._tti_out_scratch[:asteroid_count]

        positions_wrap = self.positions_wrap
        velocities = sa.asteroid_velocities
        ship_x = self.position[0]
        ship_y = self.position[1]
        ship_vx = self.velocity[0]
        ship_vy = self.velocity[1]

        _ = np.subtract(positions_wrap[:, 0], ship_x, out=relative_x)
        _ = np.subtract(positions_wrap[:, 1], ship_y, out=relative_y)

        relative_vx = velocities[:, 0] - ship_vx
        relative_vy = velocities[:, 1] - ship_vy

        radius_sums = sa.asteroid_radii + self.radius
        _ = np.multiply(relative_vx, relative_vx, out=quadratic_a)
        quadratic_a += relative_vy * relative_vy

        _ = np.multiply(relative_x, relative_vx, out=quadratic_b)
        quadratic_b += relative_y * relative_vy
        quadratic_b *= 2.0

        _ = np.multiply(relative_x, relative_x, out=quadratic_c)
        quadratic_c += relative_y * relative_y
        quadratic_c -= radius_sums * radius_sums

        _ = np.less_equal(quadratic_c, 0.0, out=mask_a)

        _ = np.multiply(quadratic_b, quadratic_b, out=discriminant)
        discriminant -= 4.0 * quadratic_a * quadratic_c

        _ = np.greater(quadratic_a, _MIN_SPEED_SQUARED, out=mask_b)
        _ = np.greater_equal(discriminant, 0.0, out=valid_quad)
        valid_quad &= ~mask_a
        valid_quad &= mask_b

        sqrt_discriminant.fill(0.0)
        inverse_2a.fill(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            _ = np.sqrt(discriminant, out=sqrt_discriminant, where=valid_quad)
            _ = np.divide(0.5, quadratic_a, out=inverse_2a, where=valid_quad)

        t_1 = relative_x
        t_2 = relative_y
        quadratic_b = np.negative(quadratic_b, out=quadratic_b)
        _ = np.subtract(quadratic_b, sqrt_discriminant, out=t_1)
        t_1 *= inverse_2a
        _ = np.add(quadratic_b, sqrt_discriminant, out=t_2)
        t_2 *= inverse_2a

        out.fill(np.nan)
        out[mask_a] = 0.0

        t1_ok = valid_quad & (t_1 >= 0.0)
        t2_ok = valid_quad & (t_2 >= 0.0)
        both_ok = t1_ok & t2_ok

        _ = np.minimum(t_1, t_2, out=out, where=both_ok)
        _ = np.copyto(out, t_1, where=t1_ok & ~both_ok)
        _ = np.copyto(out, t_2, where=t2_ok & ~both_ok)
        return out

    def _compute_bullet_ratio(self) -> float:
        bullets_remaining = self.bullets_remaining
        if bullets_remaining == -1:
            return math.inf
        if bullets_remaining == 0:
            return 0.0
        if self.asteroid_count == 0:
            return math.inf

        sa = self._sa
        assert sa is not None
        sizes = sa.asteroid_sizes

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
        "_mine_masses",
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
    _mine_masses: npt.NDArray[np.float64]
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
        self._mine_masses = np.empty(cap, dtype=np.float64)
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
    def mine_masses(self) -> npt.NDArray[np.float64]:
        return self._mine_masses[: self.mine_count]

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
        self._asteroid_positions = _grow_2d_float(
            required_capacity,
            self._asteroid_positions,
        )
        self._asteroid_velocities = _grow_2d_float(
            required_capacity,
            self._asteroid_velocities,
        )
        self._asteroid_sizes = _grow_1d_int8(
            required_capacity,
            self._asteroid_sizes,
        )
        self._asteroid_radii = _grow_1d_float(
            required_capacity,
            self._asteroid_radii,
        )

    def _ensure_bullet_capacity(self, required_capacity: int) -> None:
        self._bullet_positions = _grow_2d_float(
            required_capacity,
            self._bullet_positions,
        )
        self._bullet_velocities = _grow_2d_float(
            required_capacity,
            self._bullet_velocities,
        )
        self._bullet_headings = _grow_1d_float(
            required_capacity,
            self._bullet_headings,
        )

    def _ensure_mine_capacity(self, required_capacity: int) -> None:
        self._mine_positions = _grow_2d_float(
            required_capacity,
            self._mine_positions,
        )
        self._mine_masses = _grow_1d_float(
            required_capacity,
            self._mine_masses,
        )
        self._mine_fuse_times = _grow_1d_float(
            required_capacity,
            self._mine_fuse_times,
        )
        self._mine_remaining_times = _grow_1d_float(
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

    def _ingest_raw_bullets(self, raw_bullets: list[object]) -> None:
        count = len(raw_bullets)
        self.bullet_count = count
        if count == 0:
            return
        self._ensure_bullet_capacity(count)
        positions = self._bullet_positions
        velocities = self._bullet_velocities
        headings = self._bullet_headings
        for i in range(count):
            row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
                raw_bullets[i]
            )
            positions[i, 0] = row[0]
            positions[i, 1] = row[1]
            velocities[i, 0] = row[2]
            velocities[i, 1] = row[3]
            headings[i] = row[6]

    def _ingest_raw_mines(self, raw_mines: list[object]) -> None:
        count = len(raw_mines)
        self.mine_count = count
        if count == 0:
            return
        self._ensure_mine_capacity(count)
        positions = self._mine_positions
        masses = self._mine_masses
        fuse_times = self._mine_fuse_times
        remaining_times = self._mine_remaining_times
        for i in range(count):
            row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
                raw_mines[i]
            )
            positions[i, 0] = row[0]
            positions[i, 1] = row[1]
            masses[i] = row[2]
            fuse_times[i] = row[3]
            remaining_times[i] = row[4]

    def _ingest_raw_ships(
        self,
        raw_ships: list[object],
        ship_id: int,
    ) -> None:
        if len(raw_ships) <= 1:
            self.red_ships.clear()
            return
        red: list[OpponentShipView] = []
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
        self.red_ships = red

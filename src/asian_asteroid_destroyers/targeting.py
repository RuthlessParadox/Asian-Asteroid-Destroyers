from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.geometry import trim_angle

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.sa import SituationalAwareness

__all__ = [
    "AsteroidKinematicsBatch",
    "OpponentSummary",
    "PrimaryTargetSummary",
    "PrimaryThreatSummary",
    "ShipContextSnapshot",
    "TargetingEngine",
]

_RAD_TO_DEG: Final[float] = 180.0 / math.pi
_DEG_TO_RAD: Final[float] = math.pi / 180.0
_INVERSE_180: Final[float] = 1.0 / 180.0
_EPSILON_DISTANCE: Final[float] = 1e-9
_EPSILON_SPEED_2: Final[float] = 1e-9
_EPSILON_QUADRATIC_A: Final[float] = 1e-9
_EPSILON_QUADRATIC_B: Final[float] = 1e-9
_MIN_HIT_TIME: Final[float] = 1e-6
_NON_COLLISION_ETA_OFFSET: Final[float] = 1.5
_EVADE_HEAD_ON_DEADBAND_DEGREES: Final[float] = 15.0
_EVADE_LATERAL_TURN_DEGREES: Final[float] = 90.0
_TOP_THREAT_K: Final[int] = 5


def _clamp_float(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _wrap_signed_degrees_in_place(
    angles: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    angles += 180.0
    _ = np.remainder(angles, 360.0, out=angles)
    angles -= 180.0
    angles[angles <= -180.0] += 360.0
    return angles


def _wrap_axis_delta_in_place(
    delta: npt.NDArray[np.float64],
    abs_delta: npt.NDArray[np.float64],
    wrap_mask: npt.NDArray[np.bool],
    positive_mask: npt.NDArray[np.bool],
    negative_mask: npt.NDArray[np.bool],
    span: float,
    half_span: float,
) -> None:
    _ = np.abs(delta, out=abs_delta)
    _ = np.greater(abs_delta, half_span, out=wrap_mask)

    _ = np.greater(delta, 0.0, out=positive_mask)
    _ = np.logical_and(wrap_mask, positive_mask, out=positive_mask)

    _ = np.less(delta, 0.0, out=negative_mask)
    _ = np.logical_and(wrap_mask, negative_mask, out=negative_mask)

    _ = np.subtract(delta, span, out=delta, where=positive_mask)
    _ = np.add(delta, span, out=delta, where=negative_mask)


class AsteroidKinematicsBatch(NamedTuple):
    wrapped_distances: npt.NDArray[np.float64]
    wrapped_bearings_degrees: npt.NDArray[np.float64]
    closing_speeds: npt.NDArray[np.float64]
    times_closest_point_of_approach: npt.NDArray[np.float64]
    closest_point_of_approach_miss_distances: npt.NDArray[np.float64]
    collision_eta: npt.NDArray[np.float64]
    path_align_scores: npt.NDArray[np.float64]
    lead_bearings_degrees: npt.NDArray[np.float64]
    intercept_eta: npt.NDArray[np.float64]
    signed_lead_errors_degrees: npt.NDArray[np.float64]
    aim_error_norm: npt.NDArray[np.float64]
    cluster_neighbor_counts: npt.NDArray[np.float64]


class ShipContextSnapshot(NamedTuple):
    ship_speed_norm: float
    ship_turn_rate_norm: float
    ammo_ratio_norm: float
    asteroid_count_norm: float


class PrimaryThreatSummary(NamedTuple):
    has_threat: bool
    threat_index: int
    max_threat: float
    field_threat_norm: float
    threat_bearing_signed: float
    threat_danger_time_norm: float
    threat_evade_turn_signed: float


class PrimaryTargetSummary(NamedTuple):
    has_target: bool
    target_index: int
    best_target_score: float
    target_aim_error_norm: float
    target_aim_align_unit: float
    target_lead_error_signed: float
    target_range_norm: float
    target_in_bounds_intercept_feasibility_norm: float


class OpponentSummary(NamedTuple):
    has_opponent: bool
    opponent_threat_norm: float
    opponent_bearing_signed: float
    opponent_evade_turn_signed: float
    opponent_mine_hazard_norm: float


class _KinematicsViews(NamedTuple):
    dx: npt.NDArray[np.float64]
    dy: npt.NDArray[np.float64]
    relative_vx: npt.NDArray[np.float64]
    relative_vy: npt.NDArray[np.float64]
    lines_of_sight_x: npt.NDArray[np.float64]
    lines_of_sight_y: npt.NDArray[np.float64]
    distances: npt.NDArray[np.float64]
    bearings_degrees: npt.NDArray[np.float64]
    closing_speeds: npt.NDArray[np.float64]
    times_closest_point_of_approach: npt.NDArray[np.float64]
    closest_point_of_approach_miss_distances: npt.NDArray[np.float64]
    collision_eta: npt.NDArray[np.float64]
    path_align: npt.NDArray[np.float64]
    lead_bearings_degrees: npt.NDArray[np.float64]
    intercept_eta: npt.NDArray[np.float64]
    signed_lead_errors_degrees: npt.NDArray[np.float64]
    aim_error_norm: npt.NDArray[np.float64]
    cluster_neighbor_counts: npt.NDArray[np.float64]
    scratch_a: npt.NDArray[np.float64]
    scratch_b: npt.NDArray[np.float64]
    scratch_c: npt.NDArray[np.float64]
    scratch_d: npt.NDArray[np.float64]
    scratch_e: npt.NDArray[np.float64]
    scratch_f: npt.NDArray[np.float64]
    scratch_g: npt.NDArray[np.float64]
    scratch_h: npt.NDArray[np.float64]
    bool_scratch_a: npt.NDArray[np.bool]
    bool_scratch_b: npt.NDArray[np.bool]
    bool_scratch_c: npt.NDArray[np.bool]


class _PairViews(NamedTuple):
    pair_dx: npt.NDArray[np.float64]
    pair_dy: npt.NDArray[np.float64]
    pair_abs: npt.NDArray[np.float64]
    pair_mask: npt.NDArray[np.bool]
    pair_position_mask: npt.NDArray[np.bool]
    pair_negative_mask: npt.NDArray[np.bool]


class _FeatureViews(NamedTuple):
    effective_time: npt.NDArray[np.float64]
    danger_time_norm: npt.NDArray[np.float64]
    closing_speed_norm: npt.NDArray[np.float64]
    size_norm: npt.NDArray[np.float64]
    range_norm: npt.NDArray[np.float64]
    path_align_norm: npt.NDArray[np.float64]
    closest_point_of_approach_proximity_norm: npt.NDArray[np.float64]
    in_bounds_intercept_feasibility_norm: npt.NDArray[np.float64]
    cluster_density_norm: npt.NDArray[np.float64]
    bool_scratch_a: npt.NDArray[np.bool]
    feature_map: dict[str, npt.NDArray[np.float64]]


class _TargetingWorkspace:
    __slots__: tuple[str, ...] = (
        "_capacity",
        "_pair_capacity",
        "_dx",
        "_dy",
        "_relative_vx",
        "_relative_vy",
        "_lines_of_sight_x",
        "_lines_of_sight_y",
        "_distances",
        "_bearings_degrees",
        "_closing_speeds",
        "_times_closest_point_of_approach",
        "_closest_point_of_approach_miss_distances",
        "_collision_eta",
        "_path_align",
        "_lead_bearings_degrees",
        "_intercept_eta",
        "_signed_lead_errors_degrees",
        "_aim_error_norm",
        "_cluster_neighbor_counts",
        "_scratch_a",
        "_scratch_b",
        "_scratch_c",
        "_scratch_d",
        "_scratch_e",
        "_scratch_f",
        "_scratch_g",
        "_scratch_h",
        "_bool_scratch_a",
        "_bool_scratch_b",
        "_bool_scratch_c",
        "_pair_scratch_a",
        "_pair_scratch_b",
        "_pair_scratch_c",
        "_pair_bool_scratch_a",
        "_pair_bool_scratch_b",
        "_pair_bool_scratch_c",
        "_effective_time",
        "_closest_point_of_approach_proximity_norm",
        "_in_bounds_intercept_feasibility_norm",
        "_cluster_density_norm",
        "_feature_map",
        "_ship_features",
    )

    _capacity: int
    _pair_capacity: int

    _dx: npt.NDArray[np.float64]
    _dy: npt.NDArray[np.float64]
    _relative_vx: npt.NDArray[np.float64]
    _relative_vy: npt.NDArray[np.float64]
    _lines_of_sight_x: npt.NDArray[np.float64]
    _lines_of_sight_y: npt.NDArray[np.float64]

    _distances: npt.NDArray[np.float64]
    _bearings_degrees: npt.NDArray[np.float64]
    _closing_speeds: npt.NDArray[np.float64]
    _times_closest_point_of_approach: npt.NDArray[np.float64]
    _closest_point_of_approach_miss_distances: npt.NDArray[np.float64]
    _collision_eta: npt.NDArray[np.float64]
    _path_align: npt.NDArray[np.float64]
    _lead_bearings_degrees: npt.NDArray[np.float64]
    _intercept_eta: npt.NDArray[np.float64]
    _signed_lead_errors_degrees: npt.NDArray[np.float64]
    _aim_error_norm: npt.NDArray[np.float64]
    _cluster_neighbor_counts: npt.NDArray[np.float64]

    _scratch_a: npt.NDArray[np.float64]
    _scratch_b: npt.NDArray[np.float64]
    _scratch_c: npt.NDArray[np.float64]
    _scratch_d: npt.NDArray[np.float64]
    _scratch_e: npt.NDArray[np.float64]
    _scratch_f: npt.NDArray[np.float64]
    _scratch_g: npt.NDArray[np.float64]
    _scratch_h: npt.NDArray[np.float64]

    _bool_scratch_a: npt.NDArray[np.bool]
    _bool_scratch_b: npt.NDArray[np.bool]
    _bool_scratch_c: npt.NDArray[np.bool]

    _pair_scratch_a: npt.NDArray[np.float64]
    _pair_scratch_b: npt.NDArray[np.float64]
    _pair_scratch_c: npt.NDArray[np.float64]
    _pair_bool_scratch_a: npt.NDArray[np.bool]
    _pair_bool_scratch_b: npt.NDArray[np.bool]
    _pair_bool_scratch_c: npt.NDArray[np.bool]

    _effective_time: npt.NDArray[np.float64]
    _closest_point_of_approach_proximity_norm: npt.NDArray[np.float64]
    _in_bounds_intercept_feasibility_norm: npt.NDArray[np.float64]
    _cluster_density_norm: npt.NDArray[np.float64]
    _feature_map: dict[str, npt.NDArray[np.float64]]
    _ship_features: dict[str, float]

    def __init__(self, initial_capacity: int = 128) -> None:
        cap = max(1, initial_capacity)
        self._capacity = cap
        self._pair_capacity = cap

        self._dx = np.empty(cap, dtype=np.float64)
        self._dy = np.empty(cap, dtype=np.float64)
        self._relative_vx = np.empty(cap, dtype=np.float64)
        self._relative_vy = np.empty(cap, dtype=np.float64)
        self._lines_of_sight_x = np.empty(cap, dtype=np.float64)
        self._lines_of_sight_y = np.empty(cap, dtype=np.float64)

        self._distances = np.empty(cap, dtype=np.float64)
        self._bearings_degrees = np.empty(cap, dtype=np.float64)
        self._closing_speeds = np.empty(cap, dtype=np.float64)
        self._times_closest_point_of_approach = np.empty(cap, dtype=np.float64)
        self._closest_point_of_approach_miss_distances = np.empty(
            cap,
            dtype=np.float64,
        )
        self._collision_eta = np.empty(cap, dtype=np.float64)
        self._path_align = np.empty(cap, dtype=np.float64)
        self._lead_bearings_degrees = np.empty(cap, dtype=np.float64)
        self._intercept_eta = np.empty(cap, dtype=np.float64)
        self._signed_lead_errors_degrees = np.empty(cap, dtype=np.float64)
        self._aim_error_norm = np.empty(cap, dtype=np.float64)
        self._cluster_neighbor_counts = np.empty(cap, dtype=np.float64)

        self._scratch_a = np.empty(cap, dtype=np.float64)
        self._scratch_b = np.empty(cap, dtype=np.float64)
        self._scratch_c = np.empty(cap, dtype=np.float64)
        self._scratch_d = np.empty(cap, dtype=np.float64)
        self._scratch_e = np.empty(cap, dtype=np.float64)
        self._scratch_f = np.empty(cap, dtype=np.float64)
        self._scratch_g = np.empty(cap, dtype=np.float64)
        self._scratch_h = np.empty(cap, dtype=np.float64)

        self._bool_scratch_a = np.empty(cap, dtype=bool)
        self._bool_scratch_b = np.empty(cap, dtype=bool)
        self._bool_scratch_c = np.empty(cap, dtype=bool)

        self._pair_scratch_a = np.empty((cap, cap), dtype=np.float64)
        self._pair_scratch_b = np.empty((cap, cap), dtype=np.float64)
        self._pair_scratch_c = np.empty((cap, cap), dtype=np.float64)
        self._pair_bool_scratch_a = np.empty((cap, cap), dtype=bool)
        self._pair_bool_scratch_b = np.empty((cap, cap), dtype=bool)
        self._pair_bool_scratch_c = np.empty((cap, cap), dtype=bool)

        self._effective_time = np.empty(cap, dtype=np.float64)
        self._closest_point_of_approach_proximity_norm = np.empty(
            cap,
            dtype=np.float64,
        )
        self._in_bounds_intercept_feasibility_norm = np.empty(
            cap,
            dtype=np.float64,
        )
        self._cluster_density_norm = np.empty(cap, dtype=np.float64)

        empty_1d = np.empty(0, dtype=np.float64)
        self._feature_map = {
            "asteroid_danger_time_norm": empty_1d,
            "asteroid_closing_speed_norm": empty_1d,
            "asteroid_size_norm": empty_1d,
            "asteroid_path_align_norm": empty_1d,
            "asteroid_aim_error_norm": empty_1d,
            "asteroid_range_norm": empty_1d,
            "asteroid_closest_point_of_approach_proximity_norm": empty_1d,
            "asteroid_in_bounds_intercept_feasibility_norm": empty_1d,
            "asteroid_cluster_density_norm": empty_1d,
        }
        self._ship_features = {
            "max_threat": 0.0,
            "field_threat_norm": 0.0,
            "ship_speed_norm": 0.0,
            "ship_turn_rate_norm": 0.0,
            "ammo_ratio_norm": 0.0,
            "asteroid_count_norm": 0.0,
            "threat_bearing_signed": 0.0,
            "threat_danger_time_norm": 0.0,
            "threat_evade_turn_signed": 0.0,
            "best_target_score": 0.0,
            "target_aim_error_norm": 1.0,
            "target_aim_error_signed": 0.0,
            "target_aim_align_unit": 0.0,
            "target_lead_error_signed": 0.0,
            "target_range_norm": 1.0,
            "target_in_bounds_intercept_feasibility_norm": 0.0,
        }

    def ensure_capacity(self, count: int) -> None:
        if count <= self._capacity:
            return
        new_cap = max(self._capacity * 2, count)
        self._capacity = new_cap

        self._dx = np.empty(new_cap, dtype=np.float64)
        self._dy = np.empty(new_cap, dtype=np.float64)
        self._relative_vx = np.empty(new_cap, dtype=np.float64)
        self._relative_vy = np.empty(new_cap, dtype=np.float64)
        self._lines_of_sight_x = np.empty(new_cap, dtype=np.float64)
        self._lines_of_sight_y = np.empty(new_cap, dtype=np.float64)

        self._distances = np.empty(new_cap, dtype=np.float64)
        self._bearings_degrees = np.empty(new_cap, dtype=np.float64)
        self._closing_speeds = np.empty(new_cap, dtype=np.float64)
        self._times_closest_point_of_approach = np.empty(
            new_cap,
            dtype=np.float64,
        )
        self._closest_point_of_approach_miss_distances = np.empty(
            new_cap,
            dtype=np.float64,
        )
        self._collision_eta = np.empty(new_cap, dtype=np.float64)
        self._path_align = np.empty(new_cap, dtype=np.float64)
        self._lead_bearings_degrees = np.empty(new_cap, dtype=np.float64)
        self._intercept_eta = np.empty(new_cap, dtype=np.float64)
        self._signed_lead_errors_degrees = np.empty(new_cap, dtype=np.float64)
        self._aim_error_norm = np.empty(new_cap, dtype=np.float64)
        self._cluster_neighbor_counts = np.empty(new_cap, dtype=np.float64)

        self._scratch_a = np.empty(new_cap, dtype=np.float64)
        self._scratch_b = np.empty(new_cap, dtype=np.float64)
        self._scratch_c = np.empty(new_cap, dtype=np.float64)
        self._scratch_d = np.empty(new_cap, dtype=np.float64)
        self._scratch_e = np.empty(new_cap, dtype=np.float64)
        self._scratch_f = np.empty(new_cap, dtype=np.float64)
        self._scratch_g = np.empty(new_cap, dtype=np.float64)
        self._scratch_h = np.empty(new_cap, dtype=np.float64)

        self._bool_scratch_a = np.empty(new_cap, dtype=bool)
        self._bool_scratch_b = np.empty(new_cap, dtype=bool)
        self._bool_scratch_c = np.empty(new_cap, dtype=bool)

        self._effective_time = np.empty(new_cap, dtype=np.float64)
        self._closest_point_of_approach_proximity_norm = np.empty(
            new_cap,
            dtype=np.float64,
        )
        self._in_bounds_intercept_feasibility_norm = np.empty(
            new_cap,
            dtype=np.float64,
        )
        self._cluster_density_norm = np.empty(new_cap, dtype=np.float64)

    def ensure_pair_capacity(self, count: int) -> None:
        if count <= self._pair_capacity:
            return
        new_cap = max(self._pair_capacity * 2, count)
        self._pair_capacity = new_cap
        self._pair_scratch_a = np.empty((new_cap, new_cap), dtype=np.float64)
        self._pair_scratch_b = np.empty((new_cap, new_cap), dtype=np.float64)
        self._pair_scratch_c = np.empty((new_cap, new_cap), dtype=np.float64)
        self._pair_bool_scratch_a = np.empty((new_cap, new_cap), dtype=bool)
        self._pair_bool_scratch_b = np.empty((new_cap, new_cap), dtype=bool)
        self._pair_bool_scratch_c = np.empty((new_cap, new_cap), dtype=bool)

    def kinematics_views(self, count: int) -> _KinematicsViews:
        self.ensure_capacity(count)
        return _KinematicsViews(
            dx=self._dx[:count],
            dy=self._dy[:count],
            relative_vx=self._relative_vx[:count],
            relative_vy=self._relative_vy[:count],
            lines_of_sight_x=self._lines_of_sight_x[:count],
            lines_of_sight_y=self._lines_of_sight_y[:count],
            distances=self._distances[:count],
            bearings_degrees=self._bearings_degrees[:count],
            closing_speeds=self._closing_speeds[:count],
            times_closest_point_of_approach=(
                self._times_closest_point_of_approach[:count]
            ),
            closest_point_of_approach_miss_distances=(
                self._closest_point_of_approach_miss_distances[:count]
            ),
            collision_eta=self._collision_eta[:count],
            path_align=self._path_align[:count],
            lead_bearings_degrees=self._lead_bearings_degrees[:count],
            intercept_eta=self._intercept_eta[:count],
            signed_lead_errors_degrees=self._signed_lead_errors_degrees[
                :count
            ],
            aim_error_norm=self._aim_error_norm[:count],
            cluster_neighbor_counts=self._cluster_neighbor_counts[:count],
            scratch_a=self._scratch_a[:count],
            scratch_b=self._scratch_b[:count],
            scratch_c=self._scratch_c[:count],
            scratch_d=self._scratch_d[:count],
            scratch_e=self._scratch_e[:count],
            scratch_f=self._scratch_f[:count],
            scratch_g=self._scratch_g[:count],
            scratch_h=self._scratch_h[:count],
            bool_scratch_a=self._bool_scratch_a[:count],
            bool_scratch_b=self._bool_scratch_b[:count],
            bool_scratch_c=self._bool_scratch_c[:count],
        )

    def pair_views(self, count: int) -> _PairViews:
        self.ensure_pair_capacity(count)
        return _PairViews(
            pair_dx=self._pair_scratch_a[:count, :count],
            pair_dy=self._pair_scratch_b[:count, :count],
            pair_abs=self._pair_scratch_c[:count, :count],
            pair_mask=self._pair_bool_scratch_a[:count, :count],
            pair_position_mask=self._pair_bool_scratch_b[:count, :count],
            pair_negative_mask=self._pair_bool_scratch_c[:count, :count],
        )

    def feature_views(self, count: int) -> _FeatureViews:
        self.ensure_capacity(count)
        return _FeatureViews(
            effective_time=self._effective_time[:count],
            danger_time_norm=self._scratch_a[:count],
            closing_speed_norm=self._scratch_b[:count],
            size_norm=self._scratch_c[:count],
            range_norm=self._scratch_d[:count],
            path_align_norm=self._scratch_e[:count],
            closest_point_of_approach_proximity_norm=(
                self._closest_point_of_approach_proximity_norm[:count]
            ),
            in_bounds_intercept_feasibility_norm=(
                self._in_bounds_intercept_feasibility_norm[:count]
            ),
            cluster_density_norm=self._cluster_density_norm[:count],
            bool_scratch_a=self._bool_scratch_a[:count],
            feature_map=self._feature_map,
        )

    def top_threat_scratch(self, count: int) -> npt.NDArray[np.float64]:
        self.ensure_capacity(count)
        return self._scratch_a[:count]

    def write_ship_features(
        self,
        *,
        max_threat: float,
        field_threat_norm: float,
        target_aim_error_signed: float,
        ship_context: ShipContextSnapshot,
        threat_summary: PrimaryThreatSummary,
        target_summary: PrimaryTargetSummary,
    ) -> dict[str, float]:
        features = self._ship_features
        features["max_threat"] = max_threat
        features["field_threat_norm"] = field_threat_norm
        features["ship_speed_norm"] = ship_context.ship_speed_norm
        features["ship_turn_rate_norm"] = ship_context.ship_turn_rate_norm
        features["ammo_ratio_norm"] = ship_context.ammo_ratio_norm
        features["asteroid_count_norm"] = ship_context.asteroid_count_norm
        features["threat_bearing_signed"] = (
            threat_summary.threat_bearing_signed
        )
        features["threat_danger_time_norm"] = (
            threat_summary.threat_danger_time_norm
        )
        features["threat_evade_turn_signed"] = (
            threat_summary.threat_evade_turn_signed
        )
        features["best_target_score"] = target_summary.best_target_score
        features["target_aim_error_norm"] = (
            target_summary.target_aim_error_norm
        )
        features["target_aim_error_signed"] = target_aim_error_signed
        features["target_aim_align_unit"] = (
            target_summary.target_aim_align_unit
        )
        features["target_lead_error_signed"] = (
            target_summary.target_lead_error_signed
        )
        features["target_range_norm"] = target_summary.target_range_norm
        features["target_in_bounds_intercept_feasibility_norm"] = (
            target_summary.target_in_bounds_intercept_feasibility_norm
        )
        return features


def _empty_kinematics_batch() -> AsteroidKinematicsBatch:
    empty = np.empty(0, dtype=np.float64)
    return AsteroidKinematicsBatch(
        wrapped_distances=empty,
        wrapped_bearings_degrees=empty,
        closing_speeds=empty,
        times_closest_point_of_approach=empty,
        closest_point_of_approach_miss_distances=empty,
        collision_eta=empty,
        path_align_scores=empty,
        lead_bearings_degrees=empty,
        intercept_eta=empty,
        signed_lead_errors_degrees=empty,
        aim_error_norm=empty,
        cluster_neighbor_counts=empty,
    )


def _empty_feature_map(
    extra_per_asteroid_signals: dict[str, npt.NDArray[np.float64]]
    | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    empty = np.empty(0, dtype=np.float64)
    features: dict[str, npt.NDArray[np.float64]] = {
        "asteroid_danger_time_norm": empty,
        "asteroid_closing_speed_norm": empty,
        "asteroid_size_norm": empty,
        "asteroid_path_align_norm": empty,
        "asteroid_aim_error_norm": empty,
        "asteroid_range_norm": empty,
        "asteroid_closest_point_of_approach_proximity_norm": empty,
        "asteroid_in_bounds_intercept_feasibility_norm": empty,
        "asteroid_cluster_density_norm": empty,
    }
    if extra_per_asteroid_signals:
        features.update(extra_per_asteroid_signals)
    return features


def _empty_summaries(
    ship_context: ShipContextSnapshot,
    opponent_summary: OpponentSummary,
) -> tuple[
    PrimaryThreatSummary,
    PrimaryTargetSummary,
    OpponentSummary,
    dict[str, float],
]:
    threat_summary = PrimaryThreatSummary(
        has_threat=False,
        threat_index=-1,
        max_threat=0.0,
        field_threat_norm=0.0,
        threat_bearing_signed=0.0,
        threat_danger_time_norm=0.0,
        threat_evade_turn_signed=0.0,
    )
    target_summary = PrimaryTargetSummary(
        has_target=False,
        target_index=-1,
        best_target_score=0.0,
        target_aim_error_norm=1.0,
        target_aim_align_unit=0.0,
        target_lead_error_signed=0.0,
        target_range_norm=1.0,
        target_in_bounds_intercept_feasibility_norm=0.0,
    )
    ship_features = {
        "max_threat": 0.0,
        "field_threat_norm": 0.0,
        "ship_speed_norm": ship_context.ship_speed_norm,
        "ship_turn_rate_norm": ship_context.ship_turn_rate_norm,
        "ammo_ratio_norm": ship_context.ammo_ratio_norm,
        "asteroid_count_norm": ship_context.asteroid_count_norm,
        "threat_bearing_signed": 0.0,
        "threat_danger_time_norm": 0.0,
        "threat_evade_turn_signed": 0.0,
        "best_target_score": 0.0,
        "target_aim_error_norm": 1.0,
        "target_aim_error_signed": 0.0,
        "target_aim_align_unit": 0.0,
        "target_lead_error_signed": 0.0,
        "target_range_norm": 1.0,
        "target_in_bounds_intercept_feasibility_norm": 0.0,
    }
    return threat_summary, target_summary, opponent_summary, ship_features


class TargetingEngine:
    __slots__: tuple[str, ...] = (
        "_settings",
        "_workspace",
        "_inverse_bullet_speed",
        "_bullet_speed_squared",
        "_inverse_danger_horizon",
        "_non_collision_danger_time_offset",
        "_inverse_max_intercept_seconds",
        "_inverse_max_closest_point_of_approach_miss_distance",
        "_inverse_max_cluster_neighbors",
        "_inverse_max_asteroid_speed",
        "_inverse_max_ship_speed",
        "_inverse_max_turn_rate",
        "_evade_turn_90_signed",
        "_evade_turn_negative_90_signed",
        "_inverse_max_asteroid_count",
        "_inverse_max_ammo_ratio",
        "_cluster_radius_squared",
        "_min_asteroid_size_float",
        "_size_scale",
        "_cached_map_width",
        "_cached_map_height",
        "_cached_half_width",
        "_cached_half_height",
        "_cached_max_wrapped_distance",
        "_cached_inverse_max_wrapped_distance",
    )

    _settings: Final[KesslerGameSettings]
    _workspace: Final[_TargetingWorkspace]

    _inverse_bullet_speed: Final[float]
    _bullet_speed_squared: Final[float]
    _inverse_danger_horizon: Final[float]
    _non_collision_danger_time_offset: Final[float]
    _inverse_max_intercept_seconds: Final[float]
    _inverse_max_closest_point_of_approach_miss_distance: Final[float]
    _inverse_max_cluster_neighbors: Final[float]
    _inverse_max_asteroid_speed: Final[float]
    _inverse_max_ship_speed: Final[float]
    _inverse_max_turn_rate: Final[float]
    _evade_turn_90_signed: Final[float]
    _evade_turn_negative_90_signed: Final[float]
    _inverse_max_asteroid_count: Final[float]
    _inverse_max_ammo_ratio: Final[float]
    _cluster_radius_squared: Final[float]
    _min_asteroid_size_float: Final[float]
    _size_scale: Final[float]

    _cached_map_width: float
    _cached_map_height: float
    _cached_half_width: float
    _cached_half_height: float
    _cached_max_wrapped_distance: float
    _cached_inverse_max_wrapped_distance: float

    def __init__(
        self,
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
        initial_capacity: int = 128,
    ) -> None:
        self._settings = settings
        self._workspace = _TargetingWorkspace(
            initial_capacity=initial_capacity,
        )

        bullet_speed = max(settings.bullet_speed, _MIN_HIT_TIME)
        self._inverse_bullet_speed = 1.0 / bullet_speed
        self._bullet_speed_squared = bullet_speed * bullet_speed

        inverse_danger_horizon = 1.0 / max(
            0.6 * settings.max_tti_seconds,
            _MIN_HIT_TIME,
        )
        self._inverse_danger_horizon = inverse_danger_horizon
        self._non_collision_danger_time_offset = (
            _NON_COLLISION_ETA_OFFSET * inverse_danger_horizon
        )

        self._inverse_max_intercept_seconds = 1.0 / max(
            settings.max_intercept_seconds,
            _MIN_HIT_TIME,
        )
        self._inverse_max_closest_point_of_approach_miss_distance = 1.0 / max(
            settings.max_closest_point_of_approach_miss_distance,
            _MIN_HIT_TIME,
        )
        self._inverse_max_cluster_neighbors = 1.0 / max(
            settings.max_cluster_neighbors,
            1.0,
        )
        self._inverse_max_asteroid_speed = 1.0 / settings.max_asteroid_speed
        self._inverse_max_ship_speed = 1.0 / settings.max_ship_speed

        inverse_max_turn_rate = 1.0 / settings.max_turn_rate
        self._inverse_max_turn_rate = inverse_max_turn_rate
        self._evade_turn_90_signed = _clamp_float(
            _EVADE_LATERAL_TURN_DEGREES * inverse_max_turn_rate,
            -1.0,
            1.0,
        )
        self._evade_turn_negative_90_signed = _clamp_float(
            -_EVADE_LATERAL_TURN_DEGREES * inverse_max_turn_rate,
            -1.0,
            1.0,
        )

        self._inverse_max_asteroid_count = 1.0 / settings.max_asteroid_count
        self._inverse_max_ammo_ratio = 1.0 / settings.max_ammo_ratio

        cluster_radius = max(settings.mine_blast_radius, 1.0)
        self._cluster_radius_squared = cluster_radius * cluster_radius

        min_size = settings.min_asteroid_size
        size_span = settings.max_asteroid_size - min_size
        self._min_asteroid_size_float = float(min_size)
        self._size_scale = 1.5 / size_span

        self._cached_map_width = -1.0
        self._cached_map_height = -1.0
        self._cached_half_width = 0.0
        self._cached_half_height = 0.0
        self._cached_max_wrapped_distance = 0.0
        self._cached_inverse_max_wrapped_distance = 0.0

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    def compute_kinematics(
        self,
        sa: SituationalAwareness,
    ) -> AsteroidKinematicsBatch:
        asteroid_count = sa.asteroid_count
        if asteroid_count == 0:
            return _empty_kinematics_batch()

        views = self._workspace.kinematics_views(asteroid_count)
        dx = views.dx
        dy = views.dy
        relative_vx = views.relative_vx
        relative_vy = views.relative_vy
        lines_of_sight_x = views.lines_of_sight_x
        lines_of_sight_y = views.lines_of_sight_y

        distances = views.distances
        bearings_degrees = views.bearings_degrees
        closing_speeds = views.closing_speeds
        times_closest_point_of_approach = views.times_closest_point_of_approach
        closest_point_of_approach_miss_distances = (
            views.closest_point_of_approach_miss_distances
        )
        collision_eta = views.collision_eta
        path_align = views.path_align
        lead_bearings_degrees = views.lead_bearings_degrees
        intercept_eta = views.intercept_eta
        signed_lead_errors_degrees = views.signed_lead_errors_degrees
        aim_error_norm = views.aim_error_norm
        cluster_neighbor_counts = views.cluster_neighbor_counts

        scratch_a = views.scratch_a
        scratch_b = views.scratch_b
        scratch_c = views.scratch_c
        scratch_d = views.scratch_d
        scratch_e = views.scratch_e
        scratch_f = views.scratch_f
        scratch_g = views.scratch_g
        scratch_h = views.scratch_h
        bool_scratch_a = views.bool_scratch_a
        bool_scratch_b = views.bool_scratch_b
        bool_scratch_c = views.bool_scratch_c

        ship = sa.agent_ship
        ship_heading = ship.heading
        ship_x, ship_y = ship.position
        ship_vx, ship_vy = ship.velocity

        asteroid_positions = sa.asteroid_positions
        asteroid_velocities = sa.asteroid_velocities
        asteroids_x = asteroid_positions[:, 0]
        asteroids_y = asteroid_positions[:, 1]
        asteroids_vx = asteroid_velocities[:, 0]
        asteroids_vy = asteroid_velocities[:, 1]
        asteroid_radii = sa.asteroid_radii

        map_width, map_height, half_width, half_height, _, _ = (
            self._update_map_cache(sa.map_width, sa.map_height)
        )

        # 1. Toroidal relative coordinates, distance, LOS, and bearing
        _ = np.subtract(asteroids_x, ship_x, out=dx)
        _ = np.subtract(asteroids_y, ship_y, out=dy)

        _wrap_axis_delta_in_place(
            dx,
            scratch_a,
            bool_scratch_a,
            bool_scratch_b,
            bool_scratch_c,
            map_width,
            half_width,
        )
        _wrap_axis_delta_in_place(
            dy,
            scratch_a,
            bool_scratch_a,
            bool_scratch_b,
            bool_scratch_c,
            map_height,
            half_height,
        )

        _ = np.hypot(dx, dy, out=distances)
        _ = np.maximum(distances, _EPSILON_DISTANCE, out=scratch_a)
        _ = np.divide(1.0, scratch_a, out=scratch_a)

        _ = np.multiply(dx, scratch_a, out=lines_of_sight_x)
        _ = np.multiply(dy, scratch_a, out=lines_of_sight_y)
        _ = np.arctan2(dy, dx, out=bearings_degrees)
        bearings_degrees *= _RAD_TO_DEG

        # 2. Relative velocity & closing speed (positive = approaching)
        _ = np.subtract(asteroids_vx, ship_vx, out=relative_vx)
        _ = np.subtract(asteroids_vy, ship_vy, out=relative_vy)

        _ = np.multiply(relative_vx, lines_of_sight_x, out=closing_speeds)
        _ = np.multiply(relative_vy, lines_of_sight_y, out=scratch_d)
        closing_speeds += scratch_d
        _ = np.negative(closing_speeds, out=closing_speeds)

        # 3. CPA time, CPA miss distance, and collision ETA
        _ = np.multiply(dx, relative_vx, out=scratch_c)
        _ = np.multiply(dy, relative_vy, out=scratch_d)
        scratch_c += scratch_d
        _ = np.negative(scratch_c, out=scratch_c)

        _ = np.multiply(relative_vx, relative_vx, out=scratch_d)
        _ = np.multiply(relative_vy, relative_vy, out=scratch_e)
        scratch_d += scratch_e

        has_relative_speed = np.greater(
            scratch_d,
            _EPSILON_SPEED_2,
            out=bool_scratch_a,
        )
        scratch_b.fill(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            _ = np.divide(
                1.0,
                scratch_d,
                out=scratch_b,
                where=has_relative_speed,
            )

        _ = np.multiply(
            scratch_c,
            scratch_b,
            out=times_closest_point_of_approach,
        )
        _ = np.maximum(
            times_closest_point_of_approach,
            0.0,
            out=times_closest_point_of_approach,
        )

        _ = np.multiply(
            relative_vx,
            times_closest_point_of_approach,
            out=scratch_a,
        )
        scratch_a += dx
        _ = np.multiply(scratch_a, scratch_a, out=scratch_a)

        _ = np.multiply(
            relative_vy,
            times_closest_point_of_approach,
            out=scratch_e,
        )
        scratch_e += dy
        _ = np.multiply(scratch_e, scratch_e, out=scratch_e)
        scratch_a += scratch_e
        _ = np.maximum(scratch_a, 0.0, out=scratch_a)
        _ = np.sqrt(
            scratch_a,
            out=closest_point_of_approach_miss_distances,
        )

        _ = np.add(asteroid_radii, ship.radius, out=scratch_a)
        will_collide = np.less_equal(
            closest_point_of_approach_miss_distances,
            scratch_a,
            out=bool_scratch_a,
        )
        collision_eta.fill(np.inf)
        np.copyto(
            collision_eta,
            times_closest_point_of_approach,
            where=will_collide,
        )

        # 4. Path alignment danger score in [0, 1]
        asteroid_speeds_squared = scratch_h
        _ = np.multiply(
            asteroids_vx,
            asteroids_vx,
            out=asteroid_speeds_squared,
        )
        _ = np.multiply(asteroids_vy, asteroids_vy, out=scratch_e)
        asteroid_speeds_squared += scratch_e

        asteroids_have_speed = np.greater(
            asteroid_speeds_squared,
            _EPSILON_SPEED_2,
            out=bool_scratch_a,
        )
        scratch_d.fill(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            _ = np.sqrt(
                asteroid_speeds_squared,
                out=scratch_e,
                where=asteroids_have_speed,
            )
            _ = np.divide(
                1.0,
                scratch_e,
                out=scratch_d,
                where=asteroids_have_speed,
            )

        _ = np.multiply(asteroids_vx, scratch_d, out=scratch_a)
        scratch_a *= lines_of_sight_x
        _ = np.multiply(asteroids_vy, scratch_d, out=scratch_e)
        scratch_e *= lines_of_sight_y
        scratch_e += scratch_a
        _ = np.negative(scratch_e, out=scratch_e)
        _ = np.clip(scratch_e, 0.0, 1.0, out=scratch_e)

        asteroid_aim_dangers = scratch_c
        asteroid_aim_dangers.fill(0.5)
        np.copyto(
            asteroid_aim_dangers,
            scratch_e,
            where=asteroids_have_speed,
        )

        nose_radians = ship_heading * _DEG_TO_RAD
        nose_x = math.cos(nose_radians)
        nose_y = math.sin(nose_radians)

        _ = np.multiply(lines_of_sight_x, nose_x, out=scratch_a)
        _ = np.multiply(lines_of_sight_y, nose_y, out=scratch_d)
        scratch_d += scratch_a
        _ = np.clip(scratch_d, 0.0, 1.0, out=scratch_d)

        _ = np.multiply(0.6, asteroid_aim_dangers, out=path_align)
        scratch_d *= 0.4
        path_align += scratch_d
        _ = np.clip(path_align, 0.0, 1.0, out=path_align)

        # 5. Non-wrapping ballistic intercept time & in-bounds lead angle
        unwrapped_dx = scratch_a
        unwrapped_dy = scratch_b
        _ = np.subtract(asteroids_x, ship_x, out=unwrapped_dx)
        _ = np.subtract(asteroids_y, ship_y, out=unwrapped_dy)

        quadratic_c = scratch_c
        _ = np.multiply(unwrapped_dx, unwrapped_dx, out=quadratic_c)
        _ = np.multiply(unwrapped_dy, unwrapped_dy, out=scratch_f)
        quadratic_c += scratch_f

        quadratic_a = scratch_d
        _ = np.subtract(
            asteroid_speeds_squared,
            self._bullet_speed_squared,
            out=quadratic_a,
        )

        quadratic_b = scratch_e
        _ = np.multiply(unwrapped_dx, asteroids_vx, out=quadratic_b)
        _ = np.multiply(unwrapped_dy, asteroids_vy, out=scratch_f)
        quadratic_b += scratch_f
        quadratic_b *= 2.0

        discriminant = scratch_f
        _ = np.multiply(quadratic_b, quadratic_b, out=discriminant)
        _ = np.multiply(quadratic_a, quadratic_c, out=scratch_g)
        scratch_g *= 4.0
        discriminant -= scratch_g

        abs_a = scratch_g
        _ = np.abs(quadratic_a, out=abs_a)
        _ = np.greater(abs_a, _EPSILON_QUADRATIC_A, out=bool_scratch_a)
        _ = np.greater_equal(discriminant, 0.0, out=bool_scratch_c)
        non_linear_mask = np.logical_and(
            bool_scratch_a,
            bool_scratch_c,
            out=bool_scratch_a,
        )

        intercept_eta.fill(np.inf)

        half_sqrt_discriminant = scratch_h
        _ = np.maximum(discriminant, 0.0, out=half_sqrt_discriminant)
        _ = np.sqrt(
            half_sqrt_discriminant,
            out=half_sqrt_discriminant,
            where=non_linear_mask,
        )
        half_sqrt_discriminant *= 0.5

        half_negative_b = discriminant
        _ = np.multiply(-0.5, quadratic_b, out=half_negative_b)

        root_a = scratch_g
        _ = np.subtract(
            half_negative_b,
            half_sqrt_discriminant,
            out=root_a,
        )

        root_b = scratch_h
        _ = np.add(
            half_negative_b,
            half_sqrt_discriminant,
            out=root_b,
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            _ = np.divide(
                root_a,
                quadratic_a,
                out=root_a,
                where=non_linear_mask,
            )
            _ = np.divide(
                root_b,
                quadratic_a,
                out=root_b,
                where=non_linear_mask,
            )

        _ = np.greater(root_a, _MIN_HIT_TIME, out=bool_scratch_b)
        t_1_valid = np.logical_and(
            non_linear_mask,
            bool_scratch_b,
            out=bool_scratch_b,
        )
        np.copyto(intercept_eta, root_a, where=t_1_valid)

        _ = np.greater(root_b, _MIN_HIT_TIME, out=bool_scratch_c)
        t_2_valid = np.logical_and(
            non_linear_mask,
            bool_scratch_c,
            out=bool_scratch_c,
        )
        _ = np.minimum(
            intercept_eta,
            root_b,
            out=intercept_eta,
            where=t_2_valid,
        )

        _ = np.less_equal(abs_a, _EPSILON_QUADRATIC_A, out=bool_scratch_a)
        _ = np.abs(quadratic_b, out=scratch_h)
        _ = np.greater(scratch_h, _EPSILON_QUADRATIC_B, out=bool_scratch_c)
        near_linear_mask = np.logical_and(
            bool_scratch_a,
            bool_scratch_c,
            out=bool_scratch_a,
        )

        _ = np.negative(quadratic_c, out=scratch_g)
        with np.errstate(divide="ignore", invalid="ignore"):
            _ = np.divide(
                scratch_g,
                quadratic_b,
                out=scratch_g,
                where=near_linear_mask,
            )
        _ = np.greater(scratch_g, _MIN_HIT_TIME, out=bool_scratch_c)
        linear_valid = np.logical_and(
            near_linear_mask,
            bool_scratch_c,
            out=bool_scratch_b,
        )
        np.copyto(intercept_eta, scratch_g, where=linear_valid)

        finite_mask = np.isfinite(intercept_eta, out=bool_scratch_a)
        hit_x = scratch_g
        hit_y = scratch_h
        _ = np.multiply(
            asteroids_vx,
            intercept_eta,
            out=hit_x,
            where=finite_mask,
        )
        _ = np.add(
            asteroids_x,
            hit_x,
            out=hit_x,
            where=finite_mask,
        )
        _ = np.multiply(
            asteroids_vy,
            intercept_eta,
            out=hit_y,
            where=finite_mask,
        )
        _ = np.add(
            asteroids_y,
            hit_y,
            out=hit_y,
            where=finite_mask,
        )

        _ = np.greater_equal(hit_x, 0.0, out=bool_scratch_b)
        _ = np.less_equal(hit_x, map_width, out=bool_scratch_c)
        in_bounds = np.logical_and(
            bool_scratch_b,
            bool_scratch_c,
            out=bool_scratch_b,
        )
        _ = np.greater_equal(hit_y, 0.0, out=bool_scratch_c)
        _ = np.logical_and(
            in_bounds,
            bool_scratch_c,
            out=bool_scratch_b,
        )
        _ = np.less_equal(hit_y, map_height, out=bool_scratch_c)
        _ = np.logical_and(
            in_bounds,
            bool_scratch_c,
            out=bool_scratch_b,
        )

        _ = np.logical_not(in_bounds, out=bool_scratch_c)
        out_of_bounds = np.logical_and(
            finite_mask,
            bool_scratch_c,
            out=bool_scratch_c,
        )
        intercept_eta[out_of_bounds] = np.inf

        aim_dx = scratch_c
        aim_dy = scratch_d
        np.copyto(aim_dx, unwrapped_dx)
        np.copyto(aim_dy, unwrapped_dy)

        valid_intercept_mask = np.isfinite(intercept_eta, out=bool_scratch_a)
        _ = np.multiply(
            asteroids_vx,
            intercept_eta,
            out=scratch_g,
            where=valid_intercept_mask,
        )
        _ = np.add(
            aim_dx,
            scratch_g,
            out=aim_dx,
            where=valid_intercept_mask,
        )
        _ = np.multiply(
            asteroids_vy,
            intercept_eta,
            out=scratch_h,
            where=valid_intercept_mask,
        )
        _ = np.add(
            aim_dy,
            scratch_h,
            out=aim_dy,
            where=valid_intercept_mask,
        )

        _ = np.arctan2(aim_dy, aim_dx, out=lead_bearings_degrees)
        lead_bearings_degrees *= _RAD_TO_DEG

        _ = np.subtract(
            lead_bearings_degrees,
            ship_heading,
            out=signed_lead_errors_degrees,
        )
        _ = _wrap_signed_degrees_in_place(signed_lead_errors_degrees)

        _ = np.abs(signed_lead_errors_degrees, out=aim_error_norm)
        aim_error_norm *= _INVERSE_180
        _ = np.clip(aim_error_norm, 0.0, 1.0, out=aim_error_norm)

        # 6. Cluster neighbor count
        if asteroid_count == 1:
            cluster_neighbor_counts[0] = 0.0
        else:
            pair_views = self._workspace.pair_views(asteroid_count)
            pair_dx = pair_views.pair_dx
            pair_dy = pair_views.pair_dy
            pair_abs = pair_views.pair_abs
            pair_mask = pair_views.pair_mask
            pair_position_mask = pair_views.pair_position_mask
            pair_negative_mask = pair_views.pair_negative_mask

            _ = np.subtract.outer(asteroids_x, asteroids_x, out=pair_dx)
            _ = np.subtract.outer(asteroids_y, asteroids_y, out=pair_dy)
            _wrap_axis_delta_in_place(
                pair_dx,
                pair_abs,
                pair_mask,
                pair_position_mask,
                pair_negative_mask,
                map_width,
                half_width,
            )
            _wrap_axis_delta_in_place(
                pair_dy,
                pair_abs,
                pair_mask,
                pair_position_mask,
                pair_negative_mask,
                map_height,
                half_height,
            )
            _ = np.multiply(pair_dx, pair_dx, out=pair_dx)
            _ = np.multiply(pair_dy, pair_dy, out=pair_dy)
            pair_dx += pair_dy
            _ = np.less_equal(
                pair_dx,
                self._cluster_radius_squared,
                out=pair_mask,
            )
            raw_neighbors: npt.NDArray[  # pyright: ignore[reportAny]
                np.intp
            ] = np.count_nonzero(pair_mask, axis=1) - 1
            _ = np.maximum(raw_neighbors, 0, out=scratch_a)
            np.copyto(cluster_neighbor_counts, scratch_a)

        return AsteroidKinematicsBatch(
            wrapped_distances=distances,
            wrapped_bearings_degrees=bearings_degrees,
            closing_speeds=closing_speeds,
            times_closest_point_of_approach=times_closest_point_of_approach,
            closest_point_of_approach_miss_distances=(
                closest_point_of_approach_miss_distances
            ),
            collision_eta=collision_eta,
            path_align_scores=path_align,
            lead_bearings_degrees=lead_bearings_degrees,
            intercept_eta=intercept_eta,
            signed_lead_errors_degrees=signed_lead_errors_degrees,
            aim_error_norm=aim_error_norm,
            cluster_neighbor_counts=cluster_neighbor_counts,
        )

    def build_feature_map(
        self,
        sa: SituationalAwareness,
        kinematics: AsteroidKinematicsBatch,
        extra_per_asteroid_signals: dict[str, npt.NDArray[np.float64]]
        | None = None,
    ) -> dict[str, npt.NDArray[np.float64]]:
        asteroid_count = sa.asteroid_count
        if asteroid_count == 0:
            return _empty_feature_map(extra_per_asteroid_signals)

        _, _, _, _, _, inverse_max_wrapped_distance = self._update_map_cache(
            sa.map_width,
            sa.map_height,
        )
        views = self._workspace.feature_views(asteroid_count)

        collision_eta = kinematics.collision_eta
        effective_time = views.effective_time
        _ = np.add(
            kinematics.times_closest_point_of_approach,
            _NON_COLLISION_ETA_OFFSET,
            out=effective_time,
        )
        finite_eta_mask = np.isfinite(collision_eta, out=views.bool_scratch_a)
        np.copyto(
            effective_time,
            collision_eta,
            where=finite_eta_mask,
        )

        danger_time_norm = views.danger_time_norm
        _ = np.multiply(
            effective_time,
            self._inverse_danger_horizon,
            out=danger_time_norm,
        )
        _ = np.clip(danger_time_norm, 0.0, 1.0, out=danger_time_norm)
        _ = np.subtract(1.0, danger_time_norm, out=danger_time_norm)

        closing_speed_norm = views.closing_speed_norm
        _ = np.multiply(
            kinematics.closing_speeds,
            self._inverse_max_asteroid_speed,
            out=closing_speed_norm,
        )
        _ = np.clip(closing_speed_norm, -1.0, 1.0, out=closing_speed_norm)

        size_norm = views.size_norm
        _ = np.subtract(
            sa.asteroid_sizes,
            self._min_asteroid_size_float,
            out=size_norm,
            casting="unsafe",
        )
        size_norm *= self._size_scale
        size_norm -= 0.5
        _ = np.clip(size_norm, 0.0, 1.0, out=size_norm)

        range_norm = views.range_norm
        _ = np.multiply(
            kinematics.wrapped_distances,
            inverse_max_wrapped_distance,
            out=range_norm,
        )
        _ = np.clip(range_norm, 0.0, 1.0, out=range_norm)

        path_align_norm = views.path_align_norm
        _ = np.clip(
            kinematics.path_align_scores,
            0.0,
            1.0,
            out=path_align_norm,
        )

        closest_point_of_approach_proximity_norm = (
            views.closest_point_of_approach_proximity_norm
        )
        _ = np.multiply(
            kinematics.closest_point_of_approach_miss_distances,
            self._inverse_max_closest_point_of_approach_miss_distance,
            out=closest_point_of_approach_proximity_norm,
        )
        _ = np.clip(
            closest_point_of_approach_proximity_norm,
            0.0,
            1.0,
            out=closest_point_of_approach_proximity_norm,
        )
        _ = np.subtract(
            1.0,
            closest_point_of_approach_proximity_norm,
            out=closest_point_of_approach_proximity_norm,
        )

        in_bounds_intercept_feasibility_norm = (
            views.in_bounds_intercept_feasibility_norm
        )
        intercept_eta = kinematics.intercept_eta
        valid_eta = np.isfinite(intercept_eta, out=views.bool_scratch_a)
        in_bounds_intercept_feasibility_norm.fill(0.0)
        _ = np.multiply(
            intercept_eta,
            self._inverse_max_intercept_seconds,
            out=in_bounds_intercept_feasibility_norm,
            where=valid_eta,
        )
        _ = np.clip(
            in_bounds_intercept_feasibility_norm,
            0.0,
            1.0,
            out=in_bounds_intercept_feasibility_norm,
            where=valid_eta,
        )
        _ = np.subtract(
            1.0,
            in_bounds_intercept_feasibility_norm,
            out=in_bounds_intercept_feasibility_norm,
            where=valid_eta,
        )

        cluster_density_norm = views.cluster_density_norm
        _ = np.multiply(
            kinematics.cluster_neighbor_counts,
            self._inverse_max_cluster_neighbors,
            out=cluster_density_norm,
        )
        _ = np.clip(cluster_density_norm, 0.0, 1.0, out=cluster_density_norm)

        feature_map = views.feature_map
        feature_map["asteroid_danger_time_norm"] = danger_time_norm
        feature_map["asteroid_closing_speed_norm"] = closing_speed_norm
        feature_map["asteroid_size_norm"] = size_norm
        feature_map["asteroid_path_align_norm"] = path_align_norm
        feature_map["asteroid_aim_error_norm"] = kinematics.aim_error_norm
        feature_map["asteroid_range_norm"] = range_norm
        feature_map["asteroid_closest_point_of_approach_proximity_norm"] = (
            closest_point_of_approach_proximity_norm
        )
        feature_map["asteroid_in_bounds_intercept_feasibility_norm"] = (
            in_bounds_intercept_feasibility_norm
        )
        feature_map["asteroid_cluster_density_norm"] = cluster_density_norm

        if extra_per_asteroid_signals:
            feature_map.update(extra_per_asteroid_signals)

        return feature_map

    def build_ship_context(
        self,
        sa: SituationalAwareness,
    ) -> ShipContextSnapshot:
        ship = sa.agent_ship
        capped_ammo = min(
            ship.bullet_asteroid_equivalent_ratio,
            self._settings.max_ammo_ratio,
        )
        return ShipContextSnapshot(
            ship_speed_norm=_clamp_float(
                ship.speed * self._inverse_max_ship_speed,
                -1.0,
                1.0,
            ),
            ship_turn_rate_norm=_clamp_float(
                ship.turn_rate * self._inverse_max_turn_rate,
                -1.0,
                1.0,
            ),
            ammo_ratio_norm=_clamp_float(
                capped_ammo * self._inverse_max_ammo_ratio,
                0.0,
                1.0,
            ),
            asteroid_count_norm=_clamp_float(
                sa.asteroid_count * self._inverse_max_asteroid_count,
                0.0,
                1.0,
            ),
        )

    def summarize(
        self,
        sa: SituationalAwareness,
        kinematics: AsteroidKinematicsBatch,
        threat_scores: npt.NDArray[np.float64],
        target_scores: npt.NDArray[np.float64],
        ship_context: ShipContextSnapshot,
    ) -> tuple[
        PrimaryThreatSummary,
        PrimaryTargetSummary,
        OpponentSummary,
        dict[str, float],
    ]:
        (
            map_width,
            map_height,
            half_width,
            half_height,
            _,
            (inverse_max_wrapped_distance),
        ) = self._update_map_cache(
            sa.map_width,
            sa.map_height,
        )

        opponents = sa.active_red_ships
        if not opponents:
            opponent_summary = OpponentSummary(
                has_opponent=False,
                opponent_threat_norm=0.0,
                opponent_bearing_signed=0.0,
                opponent_evade_turn_signed=0.0,
                opponent_mine_hazard_norm=0.0,
            )
        else:
            ship = sa.agent_ship
            ship_x, ship_y = ship.position
            ship_vx, ship_vy = ship.velocity
            ship_heading = ship.heading
            blast_radius = self._settings.mine_blast_radius

            best_threat = 0.0
            best_bearing_signed = 0.0
            best_evade_turn = 0.0
            max_mine_hazard = 0.0

            for opponent in opponents:
                opponent_x, opponent_y = opponent.position
                opponent_vx, opponent_vy = opponent.velocity

                dx = opponent_x - ship_x
                if abs(dx) > half_width:
                    dx -= map_width if dx > 0.0 else -map_width
                dy = opponent_y - ship_y
                if abs(dy) > half_height:
                    dy -= map_height if dy > 0.0 else -map_height

                distance = math.hypot(dx, dy)
                inverse_distance = 1.0 / max(distance, _EPSILON_DISTANCE)
                line_of_sight_x = dx * inverse_distance
                line_of_sight_y = dy * inverse_distance

                relative_vx = opponent_vx - ship_vx
                relative_vy = opponent_vy - ship_vy
                closing = -(
                    relative_vx * line_of_sight_x
                    + relative_vy * line_of_sight_y
                )
                relative_speed_squared = (
                    relative_vx * relative_vx + relative_vy * relative_vy
                )

                if relative_speed_squared > _EPSILON_SPEED_2:
                    time_closest_point_of_approach = max(
                        0.0,
                        -(dx * relative_vx + dy * relative_vy)
                        / relative_speed_squared,
                    )
                else:
                    time_closest_point_of_approach = 0.0

                closest_point_of_approach_x = (
                    dx + relative_vx * time_closest_point_of_approach
                )
                closest_point_of_approach_y = (
                    dy + relative_vy * time_closest_point_of_approach
                )
                closest_point_of_approach_miss = math.hypot(
                    closest_point_of_approach_x,
                    closest_point_of_approach_y,
                )
                collision_radius = ship.radius + opponent.radius
                will_collide = (
                    closest_point_of_approach_miss <= collision_radius
                )

                effective_time = (
                    time_closest_point_of_approach
                    if will_collide
                    else (
                        time_closest_point_of_approach
                        + _NON_COLLISION_ETA_OFFSET
                    )
                )
                time_urgency = _clamp_float(
                    1.0 - effective_time * self._inverse_danger_horizon,
                    0.0,
                    1.0,
                )
                closest_point_of_approach_proximity = _clamp_float(
                    1.0
                    - closest_point_of_approach_miss
                    * self._inverse_max_closest_point_of_approach_miss_distance,
                    0.0,
                    1.0,
                )
                closing_norm = _clamp_float(
                    closing * self._inverse_max_asteroid_speed,
                    0.0,
                    1.0,
                )
                threat = _clamp_float(
                    0.45 * time_urgency
                    + 0.35 * closest_point_of_approach_proximity
                    + 0.20 * closing_norm,
                    0.0,
                    1.0,
                )

                relative_bearing = trim_angle(
                    math.degrees(math.atan2(dy, dx)) - ship_heading
                )
                if abs(relative_bearing) <= _EVADE_HEAD_ON_DEADBAND_DEGREES:
                    evade_turn = (
                        self._evade_turn_negative_90_signed
                        if relative_bearing >= 0.0
                        else self._evade_turn_90_signed
                    )
                else:
                    evade_turn = _clamp_float(
                        trim_angle(relative_bearing + 180.0)
                        * self._inverse_max_turn_rate,
                        -1.0,
                        1.0,
                    )

                if threat >= best_threat:
                    best_threat = threat
                    best_bearing_signed = _clamp_float(
                        relative_bearing * self._inverse_max_turn_rate,
                        -1.0,
                        1.0,
                    )
                    best_evade_turn = evade_turn

                hazard_range = max(
                    blast_radius + opponent.radius,
                    _EPSILON_DISTANCE,
                )
                if distance <= hazard_range:
                    hazard = _clamp_float(
                        1.0 - (distance / hazard_range),
                        0.0,
                        1.0,
                    )
                    if hazard > max_mine_hazard:
                        max_mine_hazard = hazard

            opponent_summary = OpponentSummary(
                has_opponent=True,
                opponent_threat_norm=best_threat,
                opponent_bearing_signed=best_bearing_signed,
                opponent_evade_turn_signed=best_evade_turn,
                opponent_mine_hazard_norm=max_mine_hazard,
            )

        asteroid_count = sa.asteroid_count
        if asteroid_count == 0:
            return _empty_summaries(ship_context, opponent_summary)

        workspace = self._workspace
        ship_heading = sa.agent_ship.heading
        inverse_max_turn_rate = self._inverse_max_turn_rate

        threat_index = int(np.argmax(threat_scores))
        max_threat = _clamp_float(threat_scores.item(threat_index), 0.0, 1.0)

        if asteroid_count > _TOP_THREAT_K:
            top_buffer = workspace.top_threat_scratch(asteroid_count)
            np.copyto(top_buffer, threat_scores)
            top_threats = np.partition(
                top_buffer, asteroid_count - _TOP_THREAT_K
            )[asteroid_count - _TOP_THREAT_K :]
            field_threat_norm = _clamp_float(
                float(np.mean(top_threats, dtype=np.float64)),
                0.0,
                1.0,
            )
        else:
            field_threat_norm = _clamp_float(
                float(np.mean(threat_scores, dtype=np.float64)),
                0.0,
                1.0,
            )

        threat_relative_bearing = trim_angle(
            kinematics.wrapped_bearings_degrees.item(threat_index)
            - ship_heading
        )
        threat_bearing_signed = _clamp_float(
            threat_relative_bearing * inverse_max_turn_rate,
            -1.0,
            1.0,
        )
        if abs(threat_relative_bearing) <= _EVADE_HEAD_ON_DEADBAND_DEGREES:
            threat_evade_turn_signed = (
                self._evade_turn_negative_90_signed
                if threat_relative_bearing >= 0.0
                else self._evade_turn_90_signed
            )
        else:
            evade_degrees = trim_angle(threat_relative_bearing + 180.0)
            threat_evade_turn_signed = _clamp_float(
                evade_degrees * inverse_max_turn_rate,
                -1.0,
                1.0,
            )

        threat_eta = kinematics.collision_eta.item(threat_index)
        if math.isfinite(threat_eta):
            threat_danger_time_norm = _clamp_float(
                1.0 - (threat_eta * self._inverse_danger_horizon),
                0.0,
                1.0,
            )
        else:
            closest_point_of_approach_time = (
                kinematics.times_closest_point_of_approach.item(threat_index)
            )

            threat_danger_time_norm = _clamp_float(
                1.0
                - (
                    closest_point_of_approach_time
                    * self._inverse_danger_horizon
                    + self._non_collision_danger_time_offset
                ),
                0.0,
                1.0,
            )

        threat_summary = PrimaryThreatSummary(
            has_threat=True,
            threat_index=threat_index,
            max_threat=max_threat,
            field_threat_norm=field_threat_norm,
            threat_bearing_signed=threat_bearing_signed,
            threat_danger_time_norm=threat_danger_time_norm,
            threat_evade_turn_signed=threat_evade_turn_signed,
        )

        target_index = int(np.argmax(target_scores))
        best_target_score = _clamp_float(
            target_scores.item(target_index),
            0.0,
            1.0,
        )
        target_aim_error_norm = _clamp_float(
            kinematics.aim_error_norm.item(target_index),
            0.0,
            1.0,
        )
        target_bearing_error_degrees = trim_angle(
            kinematics.wrapped_bearings_degrees.item(target_index)
            - ship_heading
        )
        target_aim_error_signed = _clamp_float(
            target_bearing_error_degrees * inverse_max_turn_rate,
            -1.0,
            1.0,
        )
        target_aim_align_unit = _clamp_float(
            1.0 - target_aim_error_norm,
            0.0,
            1.0,
        )
        target_lead_error_signed = _clamp_float(
            kinematics.signed_lead_errors_degrees.item(target_index)
            * inverse_max_turn_rate,
            -1.0,
            1.0,
        )

        raw_target_distance = kinematics.wrapped_distances.item(target_index)
        target_range_norm = _clamp_float(
            raw_target_distance * inverse_max_wrapped_distance,
            0.0,
            1.0,
        )

        target_eta = kinematics.intercept_eta.item(target_index)
        if math.isfinite(target_eta):
            target_in_bounds_intercept_feasibility_norm = _clamp_float(
                1.0 - (target_eta * self._inverse_max_intercept_seconds),
                0.0,
                1.0,
            )
        else:
            target_in_bounds_intercept_feasibility_norm = 0.0

        target_summary = PrimaryTargetSummary(
            has_target=True,
            target_index=target_index,
            best_target_score=best_target_score,
            target_aim_error_norm=target_aim_error_norm,
            target_aim_align_unit=target_aim_align_unit,
            target_lead_error_signed=target_lead_error_signed,
            target_range_norm=target_range_norm,
            target_in_bounds_intercept_feasibility_norm=(
                target_in_bounds_intercept_feasibility_norm
            ),
        )

        ship_features = workspace.write_ship_features(
            max_threat=max_threat,
            field_threat_norm=field_threat_norm,
            target_aim_error_signed=target_aim_error_signed,
            ship_context=ship_context,
            threat_summary=threat_summary,
            target_summary=target_summary,
        )

        return threat_summary, target_summary, opponent_summary, ship_features

    def _update_map_cache(
        self,
        map_width: float,
        map_height: float,
    ) -> tuple[float, float, float, float, float, float]:
        if (
            map_width != self._cached_map_width
            or map_height != self._cached_map_height
        ):
            max_distance = 0.5 * math.hypot(map_width, map_height)
            self._cached_map_width = map_width
            self._cached_map_height = map_height
            self._cached_half_width = 0.5 * map_width
            self._cached_half_height = 0.5 * map_height
            self._cached_max_wrapped_distance = max_distance
            self._cached_inverse_max_wrapped_distance = (
                1.0 / max_distance if max_distance > 0.0 else 0.0
            )
        return (
            self._cached_map_width,
            self._cached_map_height,
            self._cached_half_width,
            self._cached_half_height,
            self._cached_max_wrapped_distance,
            self._cached_inverse_max_wrapped_distance,
        )

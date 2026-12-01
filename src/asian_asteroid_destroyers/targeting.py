from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.geometry import (
    norm_ammo_ratio,
    norm_asteroid_count,
    norm_speed_ship,
    norm_turn_rate_ship,
    norm_wrapped_distance,
    trim_angle,
    trim_angle_array,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.sa import SituationalAwareness

__all__ = [
    "AsteroidKinematicsBatch",
    "ShipContextSnapshot",
    "PrimaryThreatSummary",
    "PrimaryTargetSummary",
    "compute_asteroid_kinematics",
    "build_per_asteroid_feature_map",
    "build_ship_context_snapshot",
    "summarize_threat_and_target",
]

_RAD_TO_DEG: float = 180.0 / math.pi
_DEG_TO_RAD: float = math.pi / 180.0


def _clamp_float(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


class AsteroidKinematicsBatch(NamedTuple):
    """Vectorized per-asteroid kinematic and intercept metrics relative to ship.

    All arrays have length `N = asteroid_count` unless `N == 0` (empty typed arrays).
    """

    wrapped_positions: npt.NDArray[np.float64]  # (N, 2)
    wrapped_distances: npt.NDArray[np.float64]  # (N,)
    wrapped_bearings_degrees: npt.NDArray[np.float64]  # (N,)
    closing_speeds: npt.NDArray[np.float64]  # (N,) positive = approaching
    times_closest_point_of_approach: npt.NDArray[
        np.float64
    ]  # (N,) seconds to closest approach (>= 0)
    miss_distances_closest_point_of_approach: npt.NDArray[
        np.float64
    ]  # (N,) distance at CPA
    collision_eta: npt.NDArray[np.float64]  # (N,) inf if no predicted hit
    path_align_scores: npt.NDArray[np.float64]  # (N,) [0, 1] danger alignment
    lead_bearings_degrees: npt.NDArray[
        np.float64
    ]  # (N,) intercept heading (deg)
    signed_lead_errors_degrees: npt.NDArray[np.float64]  # (N,) (-180, 180]
    aim_error_norm: npt.NDArray[np.float64]  # (N,) [0, 1]


class ShipContextSnapshot(NamedTuple):
    """Normalized ship and environment scalars available to downstream nodes."""

    ship_speed_norm: float
    ship_turn_rate_norm: float
    ammo_ratio_norm: float
    asteroid_count_norm: float


class PrimaryThreatSummary(NamedTuple):
    """Aggregated threat signals derived from per-asteroid threat scores."""

    has_threat: bool
    threat_index: int
    max_threat: float
    field_threat_norm: float
    threat_bearing_signed: float
    threat_danger_time_norm: float


class PrimaryTargetSummary(NamedTuple):
    """Aggregated offensive target signals derived from per-asteroid target scores."""

    has_target: bool
    target_index: int
    best_target_score: float
    target_aim_error_norm: float
    target_aim_align_unit: float
    target_lead_error_signed: float
    target_range_norm: float


def _empty_kinematics_batch() -> AsteroidKinematicsBatch:
    empty_1d = np.empty(0, dtype=np.float64)
    empty_2d = np.empty((0, 2), dtype=np.float64)
    return AsteroidKinematicsBatch(
        wrapped_positions=empty_2d,
        wrapped_distances=empty_1d,
        wrapped_bearings_degrees=empty_1d,
        closing_speeds=empty_1d,
        times_closest_point_of_approach=empty_1d,
        miss_distances_closest_point_of_approach=empty_1d,
        collision_eta=empty_1d,
        path_align_scores=empty_1d,
        lead_bearings_degrees=empty_1d,
        signed_lead_errors_degrees=empty_1d,
        aim_error_norm=empty_1d,
    )


def compute_asteroid_kinematics(
    sa: SituationalAwareness,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> AsteroidKinematicsBatch:
    """Computes wrapped relative kinematics, CPA timing, and ballistic lead angles
    for all active asteroids in `sa` using vectorized NumPy operations.
    """
    asteroid_positions = sa.asteroid_positions
    asteroid_count = asteroid_positions.shape[0]
    if asteroid_count == 0:
        return _empty_kinematics_batch()

    ship = sa.agent_ship
    ship_heading = ship.heading

    ship_position_array = np.array(ship.position, dtype=np.float64)
    ship_velocity_array = np.array(ship.velocity, dtype=np.float64)

    asteroid_velocities = sa.asteroid_velocities
    asteroid_radii = sa.asteroid_radii

    # 1. Toroidal / wrapped asteroid coordinates relative to ship
    map_size = sa.map_size
    half_map = 0.5 * map_size
    raw_delta = asteroid_positions - ship_position_array
    wrapped_positions = np.where(
        np.abs(raw_delta) > half_map,
        asteroid_positions - np.sign(raw_delta) * map_size,
        asteroid_positions,
    )

    relative_positions = wrapped_positions - ship_position_array
    relative_positions_x = relative_positions[:, 0]
    relative_positions_y = relative_positions[:, 1]
    distances_squared = (
        relative_positions_x * relative_positions_x
        + relative_positions_y * relative_positions_y
    )
    distances = np.sqrt(distances_squared)
    safe_distances = np.maximum(distances, 1e-9)
    inverse_safe_distances = 1.0 / safe_distances

    lines_of_sight_x = relative_positions_x * inverse_safe_distances
    lines_of_sight_y = relative_positions_y * inverse_safe_distances

    bearings_degrees = (
        np.arctan2(relative_positions_y, relative_positions_x) * _RAD_TO_DEG
    )

    # 2. Relative velocity & closing speed (positive = approaching)
    relative_velocities = asteroid_velocities - ship_velocity_array
    relative_velocities_x = relative_velocities[:, 0]
    relative_velocities_y = relative_velocities[:, 1]
    closing_speeds = -(
        relative_velocities_x * lines_of_sight_x
        + relative_velocities_y * lines_of_sight_y
    )

    # 3. Closest Point of Approach (CPA)
    negative_dot_products_position_velocity = -(
        relative_positions_x * relative_velocities_x
        + relative_positions_y * relative_velocities_y
    )
    relative_speeds_squared = (
        relative_velocities_x * relative_velocities_x
        + relative_velocities_y * relative_velocities_y
    )

    has_relative_speed = relative_speeds_squared > 1e-9
    safe_relative_speeds_squared = np.where(
        has_relative_speed,
        relative_speeds_squared,
        1.0,
    )
    times_closest_point_of_approach_raw = np.where(
        has_relative_speed,
        negative_dot_products_position_velocity / safe_relative_speeds_squared,
        0.0,
    )
    times_closest_point_of_approach = np.maximum(
        times_closest_point_of_approach_raw,
        0.0,
    )

    closest_point_of_approach_dx = (
        relative_positions_x
        + relative_velocities_x * times_closest_point_of_approach
    )
    closest_point_of_approach_dy = (
        relative_positions_y
        + relative_velocities_y * times_closest_point_of_approach
    )
    miss_distances_closest_point_of_approach = np.sqrt(
        closest_point_of_approach_dx * closest_point_of_approach_dx
        + closest_point_of_approach_dy * closest_point_of_approach_dy
    )

    combined_radii = asteroid_radii + ship.radius
    will_collide = miss_distances_closest_point_of_approach <= combined_radii
    collision_eta = np.where(
        will_collide,
        times_closest_point_of_approach,
        np.inf,
    )

    # 4. Path alignment danger score in [0, 1]
    asteroid_velocities_x = asteroid_velocities[:, 0]
    asteroid_velocities_y = asteroid_velocities[:, 1]
    asteroid_speeds_squared = (
        asteroid_velocities_x * asteroid_velocities_x
        + asteroid_velocities_y * asteroid_velocities_y
    )
    asteroids_have_speed = asteroid_speeds_squared > 1e-9
    safe_asteroid_speeds = np.where(
        asteroids_have_speed,
        np.sqrt(asteroid_speeds_squared),
        1.0,
    )
    inverse_asteroid_speeds = 1.0 / safe_asteroid_speeds

    toward_ship_dot = -(
        asteroid_velocities_x * inverse_asteroid_speeds * lines_of_sight_x
        + asteroid_velocities_y * inverse_asteroid_speeds * lines_of_sight_y
    )
    clamped_toward_ship = np.clip(toward_ship_dot, 0.0, 1.0)
    asteroid_aim_dangers = np.where(
        asteroids_have_speed,
        clamped_toward_ship,
        0.5,
    )

    nose_radians = ship_heading * _DEG_TO_RAD
    nose_x = math.cos(nose_radians)
    nose_y = math.sin(nose_radians)
    ship_nose_align = np.clip(
        lines_of_sight_x * nose_x + lines_of_sight_y * nose_y,
        0.0,
        1.0,
    )

    path_align_scores = np.clip(
        0.6 * asteroid_aim_dangers + 0.4 * ship_nose_align,
        0.0,
        1.0,
    )

    # 5. Quadratic ballistic intercept / lead angle
    bullet_speed = max(settings.bullet_speed, 1e-6)
    inverse_bullet_speed = 1.0 / bullet_speed
    bullet_speed_squared = bullet_speed * bullet_speed

    quadratic_a = asteroid_speeds_squared - bullet_speed_squared
    quadratic_b = 2.0 * (
        relative_positions_x * asteroid_velocities_x
        + relative_positions_y * asteroid_velocities_y
    )
    quadratic_c = distances_squared

    hit_t = distances * inverse_bullet_speed
    discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c

    abs_quadratic_a = np.abs(quadratic_a)
    non_linear_mask = (abs_quadratic_a > 1e-9) & (discriminant >= 0.0)
    if np.any(non_linear_mask):
        discriminant_square_root = np.sqrt(np.maximum(discriminant, 0.0))
        safe_quadratic_a = np.where(abs_quadratic_a > 1e-9, quadratic_a, 1.0)
        inverse_2a = 0.5 / safe_quadratic_a
        t_1 = (-quadratic_b - discriminant_square_root) * inverse_2a
        t_2 = (-quadratic_b + discriminant_square_root) * inverse_2a

        position_t_1 = np.where(t_1 > 1e-6, t_1, np.inf)
        position_t_2 = np.where(t_2 > 1e-6, t_2, np.inf)
        best_position_t = np.minimum(position_t_1, position_t_2)

        hit_t = np.where(
            non_linear_mask & np.isfinite(best_position_t),
            best_position_t,
            hit_t,
        )

    abs_quadratic_b = np.abs(quadratic_b)
    near_linear_mask = (abs_quadratic_a <= 1e-9) & (abs_quadratic_b > 1e-9)
    if np.any(near_linear_mask):
        safe_quadratic_b = np.where(abs_quadratic_b > 1e-9, quadratic_b, -1.0)
        t_linear = -quadratic_c / safe_quadratic_b
        hit_t = np.where(
            near_linear_mask & (t_linear > 1e-6),
            t_linear,
            hit_t,
        )

    aim_dx = relative_positions_x + asteroid_velocities_x * hit_t
    aim_dy = relative_positions_y + asteroid_velocities_y * hit_t
    lead_bearings_degrees = np.arctan2(aim_dy, aim_dx) * _RAD_TO_DEG

    signed_lead_errors_degrees = trim_angle_array(
        lead_bearings_degrees - ship_heading
    )
    aim_error_norm = np.clip(
        np.abs(signed_lead_errors_degrees) / 180.0,
        0.0,
        1.0,
    )

    return AsteroidKinematicsBatch(
        wrapped_positions=wrapped_positions,
        wrapped_distances=distances,
        wrapped_bearings_degrees=bearings_degrees,
        closing_speeds=closing_speeds,
        times_closest_point_of_approach=times_closest_point_of_approach,
        miss_distances_closest_point_of_approach=(
            miss_distances_closest_point_of_approach
        ),
        collision_eta=collision_eta,
        path_align_scores=path_align_scores,
        lead_bearings_degrees=lead_bearings_degrees,
        signed_lead_errors_degrees=signed_lead_errors_degrees,
        aim_error_norm=aim_error_norm,
    )


def build_per_asteroid_feature_map(
    sa: SituationalAwareness,
    kinematics: AsteroidKinematicsBatch,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    extra_per_asteroid_signals: dict[str, npt.NDArray[np.float64]]
    | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Builds a feature dictionary of `(N,)` arrays for per-asteroid DAG nodes."""
    asteroid_count = sa.asteroid_sizes.size
    if asteroid_count == 0:
        empty = np.empty(0, dtype=np.float64)
        features: dict[str, npt.NDArray[np.float64]] = {
            "asteroid_danger_time_norm": empty,
            "asteroid_closing_speed_norm": empty,
            "asteroid_size_norm": empty,
            "asteroid_path_align_norm": empty,
            "asteroid_aim_error_norm": empty,
            "asteroid_range_norm": empty,
        }
        if extra_per_asteroid_signals:
            features.update(extra_per_asteroid_signals)
        return features

    danger_horizon = max(0.6 * settings.max_tti_seconds, 1e-6)
    inverse_danger_horizon = 1.0 / danger_horizon

    has_eta = np.isfinite(kinematics.collision_eta)
    effective_time = np.where(
        has_eta,
        kinematics.collision_eta,
        kinematics.times_closest_point_of_approach + 1.5,
    )
    danger_time_norm = np.clip(
        1.0 - (effective_time * inverse_danger_horizon),
        0.0,
        1.0,
    )

    inverse_max_asteroid_speed = 1.0 / settings.max_asteroid_speed
    closing_speed_norm = np.clip(
        kinematics.closing_speeds * inverse_max_asteroid_speed,
        -1.0,
        1.0,
    )

    size_span = settings.max_asteroid_size - settings.min_asteroid_size
    size_scale = 1.5 / size_span
    size_norm = np.clip(
        -0.5
        + size_scale
        * (
            sa.asteroid_sizes.astype(np.float64)
            - float(settings.min_asteroid_size)
        ),
        0.0,
        1.0,
    )

    max_wrapped_distance = 0.5 * math.hypot(sa.map_width, sa.map_height)
    if max_wrapped_distance > 0.0:
        range_norm = np.clip(
            kinematics.wrapped_distances * (1.0 / max_wrapped_distance),
            0.0,
            1.0,
        )
    else:
        range_norm = np.ones(asteroid_count, dtype=np.float64)

    features: dict[str, npt.NDArray[np.float64]] = {
        "asteroid_danger_time_norm": danger_time_norm,
        "asteroid_closing_speed_norm": closing_speed_norm,
        "asteroid_size_norm": size_norm,
        "asteroid_path_align_norm": np.clip(
            kinematics.path_align_scores,
            0.0,
            1.0,
        ),
        "asteroid_aim_error_norm": np.clip(
            kinematics.aim_error_norm,
            0.0,
            1.0,
        ),
        "asteroid_range_norm": range_norm,
    }

    if extra_per_asteroid_signals:
        features.update(extra_per_asteroid_signals)

    return features


def build_ship_context_snapshot(
    sa: SituationalAwareness,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> ShipContextSnapshot:
    """Extracts normalized ship and environment context features."""
    ship = sa.agent_ship
    return ShipContextSnapshot(
        ship_speed_norm=_clamp_float(
            norm_speed_ship(ship.speed, settings),
            -1.0,
            1.0,
        ),
        ship_turn_rate_norm=_clamp_float(
            norm_turn_rate_ship(ship.turn_rate, settings),
            -1.0,
            1.0,
        ),
        ammo_ratio_norm=_clamp_float(
            norm_ammo_ratio(
                ship.bullet_asteroid_equivalent_ratio,
                settings,
            ),
            0.0,
            1.0,
        ),
        asteroid_count_norm=_clamp_float(
            norm_asteroid_count(sa.asteroid_sizes.size, settings),
            0.0,
            1.0,
        ),
    )


def summarize_threat_and_target(
    sa: SituationalAwareness,
    kinematics: AsteroidKinematicsBatch,
    threat_scores: npt.NDArray[np.float64],
    target_scores: npt.NDArray[np.float64],
    ship_context: ShipContextSnapshot,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> tuple[PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]]:
    """Aggregates per-asteroid threat and target scores into primary candidates
    and a flat dictionary of ship-level scalar features for downstream DAG nodes.
    """
    asteroid_count = sa.asteroid_sizes.size
    if asteroid_count == 0:
        threat_summary = PrimaryThreatSummary(
            has_threat=False,
            threat_index=-1,
            max_threat=0.0,
            field_threat_norm=0.0,
            threat_bearing_signed=0.0,
            threat_danger_time_norm=0.0,
        )
        target_summary = PrimaryTargetSummary(
            has_target=False,
            target_index=-1,
            best_target_score=0.0,
            target_aim_error_norm=1.0,
            target_aim_align_unit=0.0,
            target_lead_error_signed=0.0,
            target_range_norm=1.0,
        )
        ship_features: dict[str, float] = {
            "max_threat": 0.0,
            "field_threat_norm": 0.0,
            "ship_speed_norm": ship_context.ship_speed_norm,
            "ship_turn_rate_norm": ship_context.ship_turn_rate_norm,
            "ammo_ratio_norm": ship_context.ammo_ratio_norm,
            "asteroid_count_norm": ship_context.asteroid_count_norm,
            "threat_bearing_signed": 0.0,
            "threat_danger_time_norm": 0.0,
            "best_target_score": 0.0,
            "target_aim_error_norm": 1.0,
            "target_aim_error_signed": 0.0,
            "target_aim_align_unit": 0.0,
            "target_lead_error_signed": 0.0,
            "target_range_norm": 1.0,
        }
        return threat_summary, target_summary, ship_features

    ship_heading = sa.agent_ship.heading
    map_width = sa.map_width
    map_height = sa.map_height
    danger_horizon = max(0.6 * settings.max_tti_seconds, 1e-6)
    inverse_danger_horizon = 1.0 / danger_horizon
    inverse_max_turn_rate = 1.0 / settings.max_turn_rate

    threat_index = int(np.argmax(threat_scores))
    max_threat = _clamp_float(
        float(threat_scores.item(threat_index)),
        0.0,
        1.0,
    )

    top_k = min(5, asteroid_count)
    top_threats = np.partition(threat_scores, asteroid_count - top_k)[-top_k:]
    field_threat_norm = _clamp_float(float(np.mean(top_threats)), 0.0, 1.0)

    threat_relative_bearing = trim_angle(
        float(kinematics.wrapped_bearings_degrees.item(threat_index))
        - ship_heading
    )
    threat_bearing_signed = _clamp_float(
        threat_relative_bearing * inverse_max_turn_rate,
        -1.0,
        1.0,
    )

    threat_eta = float(kinematics.collision_eta.item(threat_index))
    threat_effective_time = (
        threat_eta
        if math.isfinite(threat_eta)
        else float(
            kinematics.times_closest_point_of_approach.item(threat_index)
        )
        + 1.5
    )
    threat_danger_time_norm = _clamp_float(
        1.0 - (threat_effective_time * inverse_danger_horizon),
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
    )

    target_index = int(np.argmax(target_scores))
    best_target_score = _clamp_float(
        float(target_scores.item(target_index)),
        0.0,
        1.0,
    )
    target_aim_error_norm = _clamp_float(
        float(kinematics.aim_error_norm.item(target_index)),
        0.0,
        1.0,
    )
    target_bearing_error_degrees = trim_angle(
        float(kinematics.wrapped_bearings_degrees.item(target_index))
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
        float(kinematics.signed_lead_errors_degrees.item(target_index))
        * inverse_max_turn_rate,
        -1.0,
        1.0,
    )
    target_range_norm = _clamp_float(
        norm_wrapped_distance(
            float(kinematics.wrapped_distances.item(target_index)),
            map_width,
            map_height,
        ),
        0.0,
        1.0,
    )

    target_summary = PrimaryTargetSummary(
        has_target=True,
        target_index=target_index,
        best_target_score=best_target_score,
        target_aim_error_norm=target_aim_error_norm,
        target_aim_align_unit=target_aim_align_unit,
        target_lead_error_signed=target_lead_error_signed,
        target_range_norm=target_range_norm,
    )

    ship_features = {
        "max_threat": max_threat,
        "field_threat_norm": field_threat_norm,
        "ship_speed_norm": ship_context.ship_speed_norm,
        "ship_turn_rate_norm": ship_context.ship_turn_rate_norm,
        "ammo_ratio_norm": ship_context.ammo_ratio_norm,
        "asteroid_count_norm": ship_context.asteroid_count_norm,
        "threat_bearing_signed": threat_bearing_signed,
        "threat_danger_time_norm": threat_danger_time_norm,
        "best_target_score": best_target_score,
        "target_aim_error_norm": target_aim_error_norm,
        "target_aim_error_signed": target_aim_error_signed,
        "target_aim_align_unit": target_aim_align_unit,
        "target_lead_error_signed": target_lead_error_signed,
        "target_range_norm": target_range_norm,
    }

    return threat_summary, target_summary, ship_features

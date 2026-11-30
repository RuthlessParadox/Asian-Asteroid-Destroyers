from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.geometry import (
    norm_ammo_ratio,
    norm_asteroid_count,
    norm_size,
    norm_speed_asteroid,
    norm_speed_ship,
    norm_turn_rate_ship,
    norm_wrapped_distance,
    trim_angle,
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
    ship = sa.agent_ship
    asteroid_count = sa.asteroid_sizes.size
    if asteroid_count == 0:
        return _empty_kinematics_batch()

    ship_position = np.asarray(ship.position, dtype=np.float64)
    ship_velocity = np.asarray(ship.velocity, dtype=np.float64)
    ship_heading = ship.heading

    asteroid_positions = sa.asteroid_positions
    asteroid_velocities = sa.asteroid_velocities
    asteroid_radii = sa.asteroid_radii

    # 1. Toroidal / wrapped asteroid coordinates relative to ship
    map_size = sa.map_size
    raw_delta = asteroid_positions - ship_position[np.newaxis, :]
    wrapped_positions = np.where(
        np.abs(raw_delta) > (0.5 * map_size[np.newaxis, :]),
        asteroid_positions - np.sign(raw_delta) * map_size[np.newaxis, :],
        asteroid_positions,
    )

    relative_positions = (
        wrapped_positions - ship_position[np.newaxis, :]
    )  # ship -> asteroid (N, 2)
    distances = np.linalg.norm(relative_positions, axis=1)  # (N,)
    safe_distances = np.maximum(distances, 1e-9)

    # Unit line-of-sight vector from ship to asteroid: (N, 2)
    loss_of_sight_unit = relative_positions / safe_distances[:, np.newaxis]

    # Bearings from ship to wrapped asteroid in degrees
    bearings_degree = np.degrees(
        np.arctan2(relative_positions[:, 1], relative_positions[:, 0])
    )

    # 2. Relative velocity & closing speed
    asteroid_velocity_relative_to_ship = (
        asteroid_velocities - ship_velocity[np.newaxis, :]
    )  # (N, 2)
    # Positive when asteroid is moving toward the ship
    closing_speeds = -np.sum(
        asteroid_velocity_relative_to_ship * loss_of_sight_unit,
        axis=1,
    )

    # 3. Closest Point of Approach (CPA)
    p_relative = -relative_positions
    relative_speed_squared = np.sum(
        asteroid_velocity_relative_to_ship
        * asteroid_velocity_relative_to_ship,
        axis=1,
    )
    times_closest_point_of_approach_raw = np.where(
        relative_speed_squared > 1e-9,
        -np.sum(p_relative * asteroid_velocity_relative_to_ship, axis=1)
        / np.maximum(relative_speed_squared, 1e-9),
        0.0,
    )
    times_closest_point_of_approach = np.maximum(
        times_closest_point_of_approach_raw, 0.0
    )

    closest_point_of_approach_offset = (
        p_relative
        + asteroid_velocity_relative_to_ship
        * times_closest_point_of_approach[:, np.newaxis]
    )
    miss_distances_closest_point_of_approach = np.linalg.norm(
        closest_point_of_approach_offset,
        axis=1,
    )

    combined_radii = asteroid_radii + ship.radius
    will_collide = miss_distances_closest_point_of_approach <= combined_radii
    collision_eta = np.where(
        will_collide,
        times_closest_point_of_approach,
        np.inf,
    )

    # 4. Path alignment danger score in [0, 1]
    # Combines how directly the asteroid's velocity points toward the ship
    # and how aligned the asteroid is with the ship's current nose heading.
    asteroid_speeds = np.linalg.norm(asteroid_velocities, axis=1)
    to_ship_vectors = -relative_positions
    to_ship_unit_vectors = to_ship_vectors / safe_distances[:, np.newaxis]
    asteroid_velocities_unit = np.where(
        (asteroid_speeds > 1e-9)[:, np.newaxis],
        asteroid_velocities / np.maximum(asteroid_speeds[:, np.newaxis], 1e-9),
        0.0,
    )
    asteroid_headings_toward_ship = np.clip(
        np.sum(asteroid_velocities_unit * to_ship_unit_vectors, axis=1),
        0.0,
        1.0,
    )
    # If asteroid is stationary, treat proximity alignment neutrally (0.5)
    asteroid_aim_dangers = np.where(
        asteroid_speeds > 1e-9,
        asteroid_headings_toward_ship,
        0.5,
    )

    nose_radians = math.radians(ship_heading)
    nose_vector = np.array(
        [math.cos(nose_radians), math.sin(nose_radians)],
        dtype=np.float64,
    )
    ship_nose_align = np.clip(
        np.sum(loss_of_sight_unit * nose_vector[np.newaxis, :], axis=1),
        0.0,
        1.0,
    )
    path_align_scores: npt.NDArray[np.float64] = np.clip(
        0.6 * asteroid_aim_dangers + 0.4 * ship_nose_align,
        0.0,
        1.0,
    )

    # 5. Quadratic ballistic intercept / lead angle
    bullet_speed = max(settings.bullet_speed, 1e-6)
    bullet_speed_squared = bullet_speed * bullet_speed
    asteroid_speeds_squared = np.sum(
        asteroid_velocities * asteroid_velocities,
        axis=1,
    )

    quadratic_formula_a = asteroid_speeds_squared - bullet_speed_squared
    quadratic_formula_b = 2.0 * np.sum(
        relative_positions * asteroid_velocities,
        axis=1,
    )
    quadratic_formula_c = distances * distances

    fallback_hit_t = distances / bullet_speed
    discriminant = (
        quadratic_formula_b * quadratic_formula_b
        - 4.0 * quadratic_formula_a * quadratic_formula_c
    )

    hit_t = fallback_hit_t.copy()

    # Case A: |quadratic_formula_a| > 1e-9 and discriminant >= 0
    non_linear_mask = (np.abs(quadratic_formula_a) > 1e-9) & (
        discriminant >= 0.0
    )
    if np.any(non_linear_mask):
        discriminant_square_root = np.sqrt(np.maximum(discriminant, 0.0))
        safe_a = np.where(
            np.abs(quadratic_formula_a) > 1e-9,
            quadratic_formula_a,
            1.0,
        )
        t_1 = (-quadratic_formula_b - discriminant_square_root) / (
            2.0 * safe_a
        )
        t_2 = (-quadratic_formula_b + discriminant_square_root) / (
            2.0 * safe_a
        )

        position_t_1 = np.where(t_1 > 1e-6, t_1, np.inf)
        position_t_2 = np.where(t_2 > 1e-6, t_2, np.inf)
        best_position_t = np.minimum(position_t_1, position_t_2)

        valid_root = np.isfinite(best_position_t)
        hit_t = np.where(non_linear_mask & valid_root, best_position_t, hit_t)

    # Case B: |quadratic_formula_a| <= 1e-9 (asteroid speed ≈ bullet speed), linear root -c / b
    near_linear_mask = (np.abs(quadratic_formula_a) <= 1e-9) & (
        np.abs(quadratic_formula_b) > 1e-9
    )
    if np.any(near_linear_mask):
        safe_b = np.where(
            np.abs(quadratic_formula_b) > 1e-9, quadratic_formula_b, -1.0
        )
        t_linear = -quadratic_formula_c / safe_b
        hit_t = np.where(near_linear_mask & (t_linear > 1e-6), t_linear, hit_t)

    aim_positions = (
        wrapped_positions + asteroid_velocities * hit_t[:, np.newaxis]
    )
    aim_delta = aim_positions - ship_position[np.newaxis, :]
    lead_bearings_degrees = np.degrees(
        np.arctan2(aim_delta[:, 1], aim_delta[:, 0])
    )

    signed_lead_errors_degrees = np.array(
        [
            trim_angle(float(angle - ship_heading))
            for angle in lead_bearings_degrees
        ],
        dtype=np.float64,
    )
    aim_error_norm = np.clip(
        np.abs(signed_lead_errors_degrees) / 180.0,
        0.0,
        1.0,
    )

    return AsteroidKinematicsBatch(
        wrapped_positions=wrapped_positions,
        wrapped_distances=distances,
        wrapped_bearings_degrees=bearings_degree,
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
            for key, array in extra_per_asteroid_signals.items():
                features[key] = array
        return features

    map_width = sa.map_width
    map_height = sa.map_height
    danger_horizon = max(0.6 * settings.max_tti_seconds, 1e-6)

    # Convert collision ETA or CPA time into a bounded [0, 1] danger signal
    # (1.0 = imminent collision / 0s, decaying smoothly over ~6 seconds)
    effective_time = np.where(
        np.isfinite(kinematics.collision_eta),
        kinematics.collision_eta,
        kinematics.times_closest_point_of_approach + 1.5,
    )
    danger_time_norm = np.clip(
        1.0 - (effective_time / danger_horizon),
        0.0,
        1.0,
    )

    closing_speed_norm = np.clip(
        np.array(
            [
                norm_speed_asteroid(speed, settings)
                for speed in kinematics.closing_speeds
            ],
            dtype=np.float64,
        ),
        -1.0,
        1.0,
    )

    size_norm = np.clip(
        np.array(
            [norm_size(size, settings) for size in sa.asteroid_sizes],
            dtype=np.float64,
        ),
        0.0,
        1.0,
    )

    range_norm = np.clip(
        np.array(
            [
                norm_wrapped_distance(distance, map_width, map_height)
                for distance in kinematics.wrapped_distances
            ],
            dtype=np.float64,
        ),
        0.0,
        1.0,
    )

    features = {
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
        for key, array in extra_per_asteroid_signals.items():
            features[key] = array

    return features


def build_ship_context_snapshot(
    sa: SituationalAwareness,
    settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> ShipContextSnapshot:
    """Extracts normalized ship and environment context features."""
    ship = sa.agent_ship
    return ShipContextSnapshot(
        ship_speed_norm=max(
            -1.0,
            min(1.0, norm_speed_ship(ship.speed, settings)),
        ),
        ship_turn_rate_norm=max(
            -1.0,
            min(1.0, norm_turn_rate_ship(ship.turn_rate, settings)),
        ),
        ammo_ratio_norm=max(
            0.0,
            min(
                1.0,
                norm_ammo_ratio(
                    ship.bullet_asteroid_equivalent_ratio,
                    settings,
                ),
            ),
        ),
        asteroid_count_norm=max(
            0.0,
            min(1.0, norm_asteroid_count(sa.asteroid_sizes.size, settings)),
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

    # Primary Threat
    threat_index = int(np.argmax(threat_scores))
    max_threat = float(max(0.0, min(1.0, threat_scores[threat_index])))

    # Top-5 mean avoids diluting localized clusters when 100 asteroids exist
    top_k = min(5, asteroid_count)
    sorted_threats = np.sort(threat_scores)[::-1]
    field_threat_norm = float(
        max(0.0, min(1.0, np.mean(sorted_threats[:top_k])))
    )

    relative_bearing_degrees = trim_angle(
        kinematics.wrapped_bearings_degrees[threat_index] - ship_heading
    )
    threat_bearing_signed = float(
        max(-1.0, min(1.0, relative_bearing_degrees / settings.max_turn_rate))
    )

    threat_effective_time = (
        float(kinematics.collision_eta[threat_index])
        if math.isfinite(kinematics.collision_eta[threat_index])
        else float(kinematics.times_closest_point_of_approach[threat_index])
        + 1.5
    )
    threat_danger_time_norm = max(
        0.0,
        min(1.0, 1.0 - (threat_effective_time / danger_horizon)),
    )

    threat_summary = PrimaryThreatSummary(
        has_threat=True,
        threat_index=threat_index,
        max_threat=max_threat,
        field_threat_norm=field_threat_norm,
        threat_bearing_signed=threat_bearing_signed,
        threat_danger_time_norm=threat_danger_time_norm,
    )

    # Primary Target
    target_index = int(np.argmax(target_scores))
    best_target_score = float(max(0.0, min(1.0, target_scores[target_index])))
    target_aim_error_norm = float(
        max(0.0, min(1.0, kinematics.aim_error_norm[target_index]))
    )
    target_bearing_error_degrees = trim_angle(
        kinematics.wrapped_bearings_degrees[target_index] - ship_heading
    )
    target_aim_error_signed = max(
        -1.0,
        min(1.0, target_bearing_error_degrees / settings.max_turn_rate),
    )
    target_aim_align_unit = max(0.0, min(1.0, 1.0 - target_aim_error_norm))
    target_lead_error_signed = float(
        max(
            -1.0,
            min(
                1.0,
                kinematics.signed_lead_errors_degrees[target_index]
                / settings.max_turn_rate,
            ),
        )
    )
    target_range_norm = max(
        0.0,
        min(
            1.0,
            norm_wrapped_distance(
                kinematics.wrapped_distances[target_index],
                map_width,
                map_height,
            ),
        ),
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

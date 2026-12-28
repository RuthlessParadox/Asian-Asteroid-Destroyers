from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    KesslerGameSettings,
)
from asian_asteroid_destroyers.sa import SituationalAwareness
from asian_asteroid_destroyers.targeting import (
    AsteroidKinematicsBatch,
    OpponentSummary,
    PrimaryTargetSummary,
    PrimaryThreatSummary,
    ShipContextSnapshot,
    TargetingEngine,
)

if TYPE_CHECKING:
    from kesslergame.state_models import (
        AsteroidDataList,
        BulletDataList,
        MineDataList,
        ShipDataList,
    )


def _make_ship_state(
    *,
    position: tuple[float, float] = (500.0, 400.0),
    velocity: tuple[float, float] = (0.0, 0.0),
    speed: float = 0.0,
    heading: float = 0.0,
    mass: float = 200.0,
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
    fire_rate: float = 10.0,
    can_deploy_mine: bool = True,
    mine_cooldown: float = 0.0,
    mine_deploy_rate: float = 1.0,
    respawn_time_left: float = 0.0,
    respawn_time: float = 3.0,
    thrust_range: tuple[float, float] = (0.0, 480.0),
    turn_rate_range: tuple[float, float] = (-180.0, 180.0),
    max_speed: float = 240.0,
    drag: float = 0.0,
) -> ShipState:
    raw: ShipDataList = [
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
    return ShipState(raw)


def _make_asteroid_entry(
    *,
    position: tuple[float, float],
    velocity: tuple[float, float] = (0.0, 0.0),
    size: int = 2,
    mass: float = 10.0,
    radius: float = 15.0,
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


def _make_game_state(
    ship_state: ShipState,
    asteroids: list[AsteroidDataList] | None = None,
    extra_ships: list[ShipState] | None = None,
    *,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
    frame: int = 60,
    delta_time: float = 1.0 / 60.0,
) -> GameState:
    bullets: list[BulletDataList] = []
    mines: list[MineDataList] = []
    ships = [ship_state.compact]
    if extra_ships:
        ships.extend(other.compact for other in extra_ships)
    return GameState(
        ships=ships,
        asteroids=asteroids if asteroids is not None else [],
        bullets=bullets,
        mines=mines,
        map_size=map_size,
        time_limit=60.0,
        time=time,
        frame=frame,
        delta_time=delta_time,
        frame_rate=60.0,
        random_asteroid_splits=False,
        competition_safe_mode=True,
    )


def _update_sa(
    sa: SituationalAwareness,
    ship_state: ShipState,
    asteroids: list[AsteroidDataList] | None = None,
    extra_ships: list[ShipState] | None = None,
    *,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
    frame: int = 60,
) -> SituationalAwareness:
    game_state = _make_game_state(
        ship_state,
        asteroids,
        extra_ships,
        map_size=map_size,
        time=time,
        frame=frame,
    )
    sa.update(ship_state, game_state)
    return sa


def _assert_opponent_summary_bounded(summary: OpponentSummary) -> None:
    assert isinstance(summary, OpponentSummary)
    assert math.isfinite(summary.opponent_threat_norm)
    assert 0.0 <= summary.opponent_threat_norm <= 1.0
    assert math.isfinite(summary.opponent_bearing_signed)
    assert -1.0 <= summary.opponent_bearing_signed <= 1.0
    assert math.isfinite(summary.opponent_evade_turn_signed)
    assert -1.0 <= summary.opponent_evade_turn_signed <= 1.0
    assert math.isfinite(summary.opponent_mine_hazard_norm)
    assert 0.0 <= summary.opponent_mine_hazard_norm <= 1.0


def test_empty_asteroids_outputs() -> None:
    engine = TargetingEngine(DEFAULT_GAME_SETTINGS)
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(250.0, 250.0),
        speed=120.0,
        heading=45.0,
        bullets_remaining=50,
    )
    _ = _update_sa(sa, ship, asteroids=[])

    kinematics = engine.compute_kinematics(sa)
    assert isinstance(kinematics, AsteroidKinematicsBatch)
    for field in kinematics:
        assert field.shape == (0,)
        assert field.dtype == np.float64

    feature_map = engine.build_feature_map(sa, kinematics)
    expected_keys = {
        "asteroid_danger_time_norm",
        "asteroid_closing_speed_norm",
        "asteroid_size_norm",
        "asteroid_path_align_norm",
        "asteroid_aim_error_norm",
        "asteroid_range_norm",
        "asteroid_closest_point_of_approach_proximity_norm",
        "asteroid_in_bounds_intercept_feasibility_norm",
        "asteroid_cluster_density_norm",
    }
    assert set(feature_map.keys()) == expected_keys
    for array in feature_map.values():
        assert array.shape == (0,)
        assert array.dtype == np.float64

    ship_context = engine.build_ship_context(sa)
    assert isinstance(ship_context, ShipContextSnapshot)
    assert ship_context.ship_speed_norm == pytest.approx(0.5)
    assert ship_context.asteroid_count_norm == pytest.approx(0.0)

    threat_summary, target_summary, opponent_summary, ship_features = (
        engine.summarize(
            sa,
            kinematics,
            threat_scores=np.empty(0, dtype=np.float64),
            target_scores=np.empty(0, dtype=np.float64),
            ship_context=ship_context,
        )
    )
    assert threat_summary == PrimaryThreatSummary(
        has_threat=False,
        threat_index=-1,
        max_threat=0.0,
        field_threat_norm=0.0,
        threat_bearing_signed=0.0,
        threat_danger_time_norm=0.0,
        threat_evade_turn_signed=0.0,
    )
    assert target_summary == PrimaryTargetSummary(
        has_target=False,
        target_index=-1,
        best_target_score=0.0,
        target_aim_error_norm=1.0,
        target_aim_align_unit=0.0,
        target_lead_error_signed=0.0,
        target_range_norm=1.0,
        target_in_bounds_intercept_feasibility_norm=0.0,
    )
    assert opponent_summary == OpponentSummary(
        has_opponent=False,
        opponent_threat_norm=0.0,
        opponent_bearing_signed=0.0,
        opponent_evade_turn_signed=0.0,
        opponent_mine_hazard_norm=0.0,
    )
    assert ship_features["ship_speed_norm"] == pytest.approx(0.5)
    assert ship_features["target_aim_error_norm"] == pytest.approx(1.0)
    assert ship_features["target_range_norm"] == pytest.approx(1.0)
    assert ship_features[
        "target_in_bounds_intercept_feasibility_norm"
    ] == pytest.approx(0.0)


def test_coincident_asteroid_position_no_nan() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(300.0, 200.0), heading=0.0, radius=10.0)
    asteroid = _make_asteroid_entry(
        position=(300.0, 200.0),
        velocity=(0.0, 0.0),
        size=1,
        radius=10.0,
    )
    _ = _update_sa(sa, ship, asteroids=[asteroid])

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.wrapped_distances.item(0) == pytest.approx(0.0)
    assert math.isfinite(kinematics.wrapped_bearings_degrees.item(0))
    assert kinematics.collision_eta.item(0) == pytest.approx(0.0)
    assert kinematics.intercept_eta.item(0) == math.inf
    assert np.all(np.isfinite(kinematics.lead_bearings_degrees))
    assert np.all(np.isfinite(kinematics.signed_lead_errors_degrees))
    assert np.all(np.isfinite(kinematics.aim_error_norm))
    assert np.all(np.isfinite(kinematics.cluster_neighbor_counts))

    features = engine.build_feature_map(sa, kinematics)
    assert features["asteroid_danger_time_norm"].item(0) == pytest.approx(1.0)
    assert features["asteroid_closest_point_of_approach_proximity_norm"].item(
        0
    ) == pytest.approx(1.0)
    assert features["asteroid_in_bounds_intercept_feasibility_norm"].item(
        0
    ) == pytest.approx(0.0)
    assert features["asteroid_cluster_density_norm"].item(0) == pytest.approx(
        0.0
    )


def test_zero_dimension_map_range_norm_wrapping_and_bounds() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(10.0, 10.0), heading=0.0)
    asteroid = _make_asteroid_entry(position=(90.0, 10.0), radius=5.0)
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(0, 0))

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.wrapped_distances.item(0) == pytest.approx(80.0)
    assert kinematics.intercept_eta.item(0) == math.inf

    features = engine.build_feature_map(sa, kinematics)
    asteroid_range_norm = features["asteroid_range_norm"].item(0)
    assert math.isfinite(asteroid_range_norm)
    assert 0.0 <= asteroid_range_norm <= 1.0
    assert features["asteroid_in_bounds_intercept_feasibility_norm"].item(
        0
    ) == pytest.approx(0.0)

    ship_context = engine.build_ship_context(sa)
    _, target_summary, _, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.2], dtype=np.float64),
        target_scores=np.array([0.8], dtype=np.float64),
        ship_context=ship_context,
    )
    assert math.isfinite(target_summary.target_range_norm)
    assert 0.0 <= target_summary.target_range_norm <= 1.0
    assert target_summary.target_in_bounds_intercept_feasibility_norm == (
        pytest.approx(0.0)
    )


def test_toroidal_wrap_across_half_map() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(50.0, 400.0), heading=0.0)
    asteroid = _make_asteroid_entry(position=(950.0, 400.0), radius=10.0)
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(1000, 800))

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.wrapped_distances.item(0) == pytest.approx(100.0)
    assert kinematics.wrapped_bearings_degrees.item(0) == pytest.approx(180.0)


def test_closing_speed_cpa_and_collision_eta() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(0.0, 0.0),
        velocity=(0.0, 0.0),
        heading=0.0,
        radius=15.0,
    )
    approaching_hit = _make_asteroid_entry(
        position=(200.0, 0.0),
        velocity=(-50.0, 0.0),
        size=2,
        radius=15.0,
    )
    passing_miss = _make_asteroid_entry(
        position=(200.0, 100.0),
        velocity=(-50.0, 0.0),
        size=2,
        radius=10.0,
    )
    receding = _make_asteroid_entry(
        position=(100.0, 0.0),
        velocity=(40.0, 0.0),
        size=2,
        radius=10.0,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[approaching_hit, passing_miss, receding],
        map_size=(2000, 2000),
    )

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.closing_speeds.item(0) == pytest.approx(50.0)
    assert kinematics.closing_speeds.item(1) == pytest.approx(
        20.0 * math.sqrt(5.0)
    )
    assert kinematics.closing_speeds.item(2) == pytest.approx(-40.0)

    assert kinematics.times_closest_point_of_approach.item(0) == pytest.approx(
        4.0
    )
    assert kinematics.closest_point_of_approach_miss_distances.item(
        0
    ) == pytest.approx(0.0)
    assert kinematics.collision_eta.item(0) == pytest.approx(4.0)

    assert kinematics.times_closest_point_of_approach.item(1) == pytest.approx(
        4.0
    )
    assert kinematics.closest_point_of_approach_miss_distances.item(
        1
    ) == pytest.approx(100.0)
    assert math.isinf(kinematics.collision_eta.item(1))

    assert kinematics.times_closest_point_of_approach.item(2) == pytest.approx(
        0.0
    )
    assert kinematics.closest_point_of_approach_miss_distances.item(
        2
    ) == pytest.approx(100.0)
    assert math.isinf(kinematics.collision_eta.item(2))


def test_cpa_tangential_contact_and_ship_relative_velocity() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(0.0, 0.0),
        velocity=(30.0, 0.0),
        heading=0.0,
        radius=10.0,
    )
    grazing_asteroid = _make_asteroid_entry(
        position=(200.0, 20.0),
        velocity=(-20.0, 0.0),
        size=2,
        radius=10.0,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[grazing_asteroid],
        map_size=(2000, 2000),
    )

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.closing_speeds.item(0) == pytest.approx(
        500.0 / math.sqrt(101.0)
    )
    assert kinematics.times_closest_point_of_approach.item(0) == pytest.approx(
        4.0
    )
    assert kinematics.closest_point_of_approach_miss_distances.item(
        0
    ) == pytest.approx(20.0)
    assert kinematics.collision_eta.item(0) == pytest.approx(4.0)


def test_cluster_neighbor_counts_within_blast_radius() -> None:
    settings_custom = KesslerGameSettings(
        mine_blast_radius=100.0,
        max_cluster_neighbors=4.0,
    )
    engine = TargetingEngine(settings_custom)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(0.0, 0.0), heading=0.0)

    asteroid_0 = _make_asteroid_entry(position=(200.0, 200.0))
    asteroid_1 = _make_asteroid_entry(position=(250.0, 200.0))
    asteroid_2 = _make_asteroid_entry(position=(200.0, 260.0))
    isolated = _make_asteroid_entry(position=(700.0, 700.0))

    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid_0, asteroid_1, asteroid_2, isolated],
        map_size=(2000, 2000),
    )

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.cluster_neighbor_counts.item(0) == pytest.approx(2.0)
    assert kinematics.cluster_neighbor_counts.item(1) == pytest.approx(2.0)
    assert kinematics.cluster_neighbor_counts.item(2) == pytest.approx(2.0)
    assert kinematics.cluster_neighbor_counts.item(3) == pytest.approx(0.0)

    features = engine.build_feature_map(sa, kinematics)
    assert features["asteroid_cluster_density_norm"].item(0) == pytest.approx(
        0.5
    )
    assert features["asteroid_cluster_density_norm"].item(3) == pytest.approx(
        0.0
    )


def test_cluster_neighbor_wraps_across_map_edge_and_enforces_radius_floor() -> (
    None
):
    settings_tiny_blast = KesslerGameSettings(
        mine_blast_radius=0.25,
        max_cluster_neighbors=2.0,
    )
    engine = TargetingEngine(settings_tiny_blast)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(500.0, 400.0), heading=0.0)
    asteroid_left_edge = _make_asteroid_entry(position=(0.5, 400.0))
    asteroid_right_edge = _make_asteroid_entry(position=(999.5, 400.0))

    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid_left_edge, asteroid_right_edge],
        map_size=(1000, 800),
    )

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.cluster_neighbor_counts.item(0) == pytest.approx(1.0)
    assert kinematics.cluster_neighbor_counts.item(1) == pytest.approx(1.0)

    features = engine.build_feature_map(sa, kinematics)
    assert features["asteroid_cluster_density_norm"].item(0) == pytest.approx(
        0.5
    )


def test_stationary_asteroid_path_alignment_uses_half_aim_danger() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(0.0, 0.0), heading=0.0)
    asteroid = _make_asteroid_entry(position=(100.0, 0.0), velocity=(0.0, 0.0))
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(2000, 2000))

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.path_align_scores.item(0) == pytest.approx(0.7)


def test_wrapped_threat_and_cluster_vs_non_wrapping_bullet_intercept() -> None:
    settings_custom = KesslerGameSettings(
        bullet_speed=200.0,
        mine_blast_radius=120.0,
        max_cluster_neighbors=4.0,
    )
    engine = TargetingEngine(settings_custom)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(950.0, 400.0), heading=0.0, radius=10.0)
    near_wrapped_asteroid = _make_asteroid_entry(
        position=(50.0, 400.0),
        velocity=(0.0, 0.0),
        size=2,
        radius=10.0,
    )
    cluster_neighbor = _make_asteroid_entry(
        position=(120.0, 400.0),
        velocity=(0.0, 0.0),
        size=2,
        radius=10.0,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[near_wrapped_asteroid, cluster_neighbor],
        map_size=(1000, 800),
    )

    kinematics = engine.compute_kinematics(sa)
    assert kinematics.wrapped_distances.item(0) == pytest.approx(100.0)
    assert kinematics.wrapped_bearings_degrees.item(0) == pytest.approx(0.0)
    assert kinematics.cluster_neighbor_counts.item(0) == pytest.approx(1.0)
    assert kinematics.intercept_eta.item(0) == pytest.approx(4.5)
    assert kinematics.lead_bearings_degrees.item(0) == pytest.approx(180.0)


def test_intercept_inclusive_map_boundaries_and_one_sided_zero_dim() -> None:
    settings_custom = KesslerGameSettings(bullet_speed=120.0)
    engine = TargetingEngine(settings_custom)

    sa_exact = SituationalAwareness()
    ship_exact = _make_ship_state(position=(100.0, 100.0), heading=0.0)
    asteroid_exact = _make_asteroid_entry(
        position=(200.0, 100.0),
        velocity=(0.0, 0.0),
    )
    _ = _update_sa(
        sa_exact,
        ship_exact,
        asteroids=[asteroid_exact],
        map_size=(200, 200),
    )
    kinematics_exact = engine.compute_kinematics(sa_exact)
    expected_eta = 100.0 / 120.0
    assert kinematics_exact.intercept_eta.item(0) == pytest.approx(
        expected_eta
    )

    sa_zero_y = SituationalAwareness()
    _ = _update_sa(
        sa_zero_y,
        ship_exact,
        asteroids=[asteroid_exact],
        map_size=(200, 0),
    )
    kinematics_zero_y = engine.compute_kinematics(sa_zero_y)
    assert kinematics_zero_y.intercept_eta.item(0) == math.inf


def test_ballistic_lead_angle_for_moving_target() -> None:
    settings_custom = KesslerGameSettings(bullet_speed=100.0)
    engine = TargetingEngine(settings_custom)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(100.0, 100.0), heading=0.0)
    asteroid = _make_asteroid_entry(
        position=(200.0, 100.0),
        velocity=(0.0, 60.0),
    )
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(2000, 2000))

    kinematics = engine.compute_kinematics(sa)
    expected_bearing = math.degrees(math.atan2(75.0, 100.0))
    assert kinematics.intercept_eta.item(0) == pytest.approx(1.25)
    assert kinematics.lead_bearings_degrees.item(0) == pytest.approx(
        expected_bearing
    )
    assert kinematics.signed_lead_errors_degrees.item(0) == pytest.approx(
        expected_bearing
    )
    assert kinematics.aim_error_norm.item(0) == pytest.approx(
        abs(expected_bearing) / 180.0
    )


def test_ballistic_lead_rejects_out_of_bounds_intercept() -> None:
    settings_custom = KesslerGameSettings(bullet_speed=100.0)
    engine = TargetingEngine(settings_custom)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(200.0, 200.0), heading=0.0)
    asteroid = _make_asteroid_entry(
        position=(300.0, 200.0),
        velocity=(0.0, 60.0),
    )
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(250, 250))

    kinematics = engine.compute_kinematics(sa)
    assert math.isinf(kinematics.intercept_eta.item(0))
    assert kinematics.lead_bearings_degrees.item(0) == pytest.approx(0.0)

    features = engine.build_feature_map(sa, kinematics)
    assert features["asteroid_in_bounds_intercept_feasibility_norm"].item(
        0
    ) == pytest.approx(0.0)


def test_ballistic_lead_picks_earlier_of_two_positive_roots() -> None:
    settings_custom = KesslerGameSettings(bullet_speed=100.0)
    engine = TargetingEngine(settings_custom)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(200.0, 200.0), heading=0.0)
    asteroid = _make_asteroid_entry(
        position=(360.0, 320.0),
        velocity=(-40.0, -30.0),
    )
    _ = _update_sa(sa, ship, asteroids=[asteroid], map_size=(2000, 2000))

    kinematics = engine.compute_kinematics(sa)
    t_hit = 4.0 / 3.0
    expected_bearing = math.degrees(
        math.atan2(120.0 - 30.0 * t_hit, 160.0 - 40.0 * t_hit)
    )
    assert kinematics.lead_bearings_degrees.item(0) == pytest.approx(
        expected_bearing
    )


def test_feature_map_effective_time_size_feasibility_and_extra_signals() -> (
    None
):
    custom_settings = KesslerGameSettings(
        bullet_speed=100.0,
        max_intercept_seconds=2.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(100.0, 100.0), heading=0.0, radius=10.0)
    colliding = _make_asteroid_entry(
        position=(200.0, 100.0),
        velocity=(-80.0, 0.0),
        size=1,
        radius=10.0,
    )
    non_colliding = _make_asteroid_entry(
        position=(600.0, 100.0),
        velocity=(0.0, 0.0),
        size=4,
        radius=10.0,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[colliding, non_colliding],
        map_size=(1000, 800),
    )

    kinematics = engine.compute_kinematics(sa)
    extra = {"custom_signal": np.array([0.25, 0.75], dtype=np.float64)}
    features = engine.build_feature_map(
        sa,
        kinematics,
        extra_per_asteroid_signals=extra,
    )

    assert features["asteroid_danger_time_norm"].item(0) == pytest.approx(
        1.0 - (1.25 / 6.0)
    )
    assert features["asteroid_danger_time_norm"].item(1) == pytest.approx(0.75)
    assert features["asteroid_size_norm"].item(0) == pytest.approx(0.0)
    assert features["asteroid_size_norm"].item(1) == pytest.approx(1.0)
    assert features["asteroid_in_bounds_intercept_feasibility_norm"].item(
        0
    ) == pytest.approx(1.0 - ((100.0 / 180.0) / 2.0))
    assert features["asteroid_in_bounds_intercept_feasibility_norm"].item(
        1
    ) == pytest.approx(0.0)
    assert np.allclose(features["custom_signal"], extra["custom_signal"])


def test_ship_context_clamping_negative_values_and_zero_ammo() -> None:
    custom_settings = KesslerGameSettings(
        max_ship_speed=100.0,
        max_turn_rate=90.0,
        max_ammo_ratio=1.5,
        max_asteroid_count=10.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    asteroids = [
        _make_asteroid_entry(position=(300.0 + i * 20.0, 300.0), size=2)
        for i in range(5)
    ]

    ship_t_0 = _make_ship_state(
        position=(100.0, 100.0),
        speed=250.0,
        heading=0.0,
        bullets_remaining=0,
    )
    ship_t_1 = _make_ship_state(
        position=(100.0, 100.0),
        speed=-250.0,
        heading=-90.0,
        bullets_remaining=100,
    )

    _ = _update_sa(sa, ship_t_0, asteroids=asteroids, time=0.0, frame=0)
    context_t_0 = engine.build_ship_context(sa)
    assert context_t_0.ship_speed_norm == pytest.approx(1.0)
    assert context_t_0.ammo_ratio_norm == pytest.approx(0.0)

    _ = _update_sa(sa, ship_t_1, asteroids=asteroids, time=0.5, frame=30)
    context_t_1 = engine.build_ship_context(sa)
    assert context_t_1.ship_speed_norm == pytest.approx(-1.0)
    assert context_t_1.ship_turn_rate_norm == pytest.approx(-1.0)
    assert context_t_1.ammo_ratio_norm == pytest.approx(1.0)
    assert context_t_1.asteroid_count_norm == pytest.approx(0.5)


def test_summarize_top_k_field_threat_argmax_and_angle_wrap() -> None:
    custom_settings = KesslerGameSettings(
        max_turn_rate=180.0,
        max_tti_seconds=10.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(500.0, 500.0),
        heading=179.0,
        radius=10.0,
    )
    asteroids = [
        _make_asteroid_entry(
            position=(600.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(
                500.0 + 100.0 * math.cos(math.radians(-179.0)),
                500.0 + 100.0 * math.sin(math.radians(-179.0)),
            ),
            velocity=(
                -80.0 * math.cos(math.radians(-179.0)),
                -80.0 * math.sin(math.radians(-179.0)),
            ),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(500.0, 600.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(750.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(800.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(850.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
        _make_asteroid_entry(
            position=(900.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        ),
    ]
    _ = _update_sa(sa, ship, asteroids=asteroids, map_size=(2000, 2000))

    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)
    threat_scores = np.array(
        [0.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.2],
        dtype=np.float64,
    )
    target_scores = np.array(
        [0.05, 0.2, 0.95, 0.4, 0.3, 0.1, 0.6],
        dtype=np.float64,
    )

    threat_summary, target_summary, _, ship_features = engine.summarize(
        sa,
        kinematics,
        threat_scores=threat_scores,
        target_scores=target_scores,
        ship_context=ship_context,
    )
    assert threat_summary.has_threat is True
    assert threat_summary.threat_index == 1
    assert threat_summary.max_threat == pytest.approx(0.9)
    assert threat_summary.field_threat_norm == pytest.approx(0.7)
    assert threat_summary.threat_bearing_signed == pytest.approx(2.0 / 180.0)
    assert threat_summary.threat_danger_time_norm == pytest.approx(
        1.0 - (1.25 / 6.0)
    )
    assert -1.0 <= threat_summary.threat_evade_turn_signed <= 1.0

    assert target_summary.has_target is True
    assert target_summary.target_index == 2
    assert target_summary.best_target_score == pytest.approx(0.95)
    assert target_summary.target_aim_align_unit == pytest.approx(
        1.0 - target_summary.target_aim_error_norm
    )
    assert -1.0 <= target_summary.target_lead_error_signed <= 1.0
    assert 0.0 <= target_summary.target_range_norm <= 1.0
    assert (
        0.0
        <= target_summary.target_in_bounds_intercept_feasibility_norm
        <= 1.0
    )

    expected_ship_feature_keys = {
        "max_threat",
        "field_threat_norm",
        "ship_speed_norm",
        "ship_turn_rate_norm",
        "ammo_ratio_norm",
        "asteroid_count_norm",
        "threat_bearing_signed",
        "threat_danger_time_norm",
        "threat_evade_turn_signed",
        "best_target_score",
        "target_aim_error_norm",
        "target_aim_error_signed",
        "target_aim_align_unit",
        "target_lead_error_signed",
        "target_range_norm",
        "target_in_bounds_intercept_feasibility_norm",
    }
    assert set(ship_features.keys()) == expected_ship_feature_keys
    assert ship_features["max_threat"] == pytest.approx(0.9)
    assert ship_features["best_target_score"] == pytest.approx(0.95)
    assert ship_features["target_aim_error_signed"] == pytest.approx(
        -89.0 / 180.0
    )


def test_summarize_exact_top_k_boundary_and_clamping() -> None:
    custom_settings = KesslerGameSettings(
        max_turn_rate=30.0,
        max_tti_seconds=1.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(100.0, 100.0), heading=0.0, radius=10.0)
    asteroids = [
        _make_asteroid_entry(
            position=(500.0 + i * 50.0, 500.0),
            velocity=(0.0, 0.0),
            radius=10.0,
        )
        for i in range(5)
    ]
    _ = _update_sa(sa, ship, asteroids=asteroids, map_size=(1000, 1000))

    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)
    threat_scores = np.array(
        [0.2, 0.4, 0.6, 0.8, 1.0],
        dtype=np.float64,
    )
    target_scores = np.array(
        [0.1, 0.9, 0.3, 0.2, 0.0],
        dtype=np.float64,
    )

    threat_summary, target_summary, _, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=threat_scores,
        target_scores=target_scores,
        ship_context=ship_context,
    )
    assert threat_summary.threat_index == 4
    assert threat_summary.field_threat_norm == pytest.approx(0.6)
    assert threat_summary.threat_danger_time_norm == pytest.approx(0.0)
    assert target_summary.target_index == 1
    assert target_summary.target_lead_error_signed == pytest.approx(1.0)


def test_engine_workspace_grows_shrinks_and_updates_map_cache() -> None:
    engine = TargetingEngine(DEFAULT_GAME_SETTINGS, initial_capacity=2)
    sa = SituationalAwareness(initial_capacity=2)
    ship = _make_ship_state(position=(100.0, 100.0), heading=0.0)

    many_asteroids = [
        _make_asteroid_entry(position=(200.0 + index * 10.0, 100.0), size=2)
        for index in range(8)
    ]
    _ = _update_sa(sa, ship, asteroids=many_asteroids, map_size=(1000, 1000))
    kinematics_large = engine.compute_kinematics(sa)
    assert kinematics_large.wrapped_distances.shape == (8,)

    one_asteroid = [_make_asteroid_entry(position=(200.0, 100.0), size=2)]
    _ = _update_sa(sa, ship, asteroids=one_asteroid, map_size=(500, 500))
    kinematics_shrunk = engine.compute_kinematics(sa)
    assert kinematics_shrunk.wrapped_distances.shape == (1,)
    assert kinematics_shrunk.wrapped_distances.item(0) == pytest.approx(100.0)

    features_shrunk = engine.build_feature_map(sa, kinematics_shrunk)
    latched_range_norm = 100.0 / (0.5 * math.hypot(1000.0, 1000.0))
    assert features_shrunk["asteroid_range_norm"].item(0) == pytest.approx(
        latched_range_norm
    )

    fresh_sa = SituationalAwareness(initial_capacity=2)
    _ = _update_sa(fresh_sa, ship, asteroids=one_asteroid, map_size=(500, 500))
    kinematics_new_map = engine.compute_kinematics(fresh_sa)
    features_new_map = engine.build_feature_map(fresh_sa, kinematics_new_map)
    new_map_range_norm = 100.0 / (0.5 * math.hypot(500.0, 500.0))
    assert features_new_map["asteroid_range_norm"].item(0) == pytest.approx(
        new_map_range_norm
    )


def test_workspace_buffer_reuse_copy_isolation_across_calls() -> None:
    engine = TargetingEngine(DEFAULT_GAME_SETTINGS)
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(100.0, 100.0), heading=0.0)

    asteroids_1 = [
        _make_asteroid_entry(position=(200.0, 100.0), size=2, radius=10.0),
        _make_asteroid_entry(position=(100.0, 250.0), size=3, radius=12.0),
    ]
    _ = _update_sa(sa, ship, asteroids=asteroids_1, map_size=(2000, 2000))
    kinematics_1 = engine.compute_kinematics(sa)
    features_1 = engine.build_feature_map(sa, kinematics_1)
    copied_distance_0 = float(kinematics_1.wrapped_distances.copy().item(0))
    copied_range_0 = float(features_1["asteroid_range_norm"].copy().item(0))
    assert copied_distance_0 == pytest.approx(100.0)
    assert copied_range_0 == pytest.approx(
        100.0 / (0.5 * math.hypot(2000.0, 2000.0))
    )

    asteroids_2 = [
        _make_asteroid_entry(position=(500.0, 100.0), size=4, radius=15.0),
    ]
    _ = _update_sa(sa, ship, asteroids=asteroids_2, map_size=(2000, 2000))
    kinematics_2 = engine.compute_kinematics(sa)
    features_2 = engine.build_feature_map(sa, kinematics_2)

    assert kinematics_2.wrapped_distances.item(0) == pytest.approx(400.0)
    assert features_2["asteroid_range_norm"].item(0) == pytest.approx(
        400.0 / (0.5 * math.hypot(2000.0, 2000.0))
    )
    assert copied_distance_0 == pytest.approx(100.0)
    assert copied_range_0 == pytest.approx(
        100.0 / (0.5 * math.hypot(2000.0, 2000.0))
    )


def test_summarize_evade_turn_head_on_and_off_axis() -> None:
    engine = TargetingEngine(KesslerGameSettings(max_turn_rate=180.0))
    sa = SituationalAwareness()

    ship_head_on = _make_ship_state(position=(500.0, 500.0), heading=10.0)
    asteroid_ahead = _make_asteroid_entry(
        position=(
            500.0 + 100.0 * math.cos(math.radians(10.0)),
            500.0 + 100.0 * math.sin(math.radians(10.0)),
        )
    )
    _ = _update_sa(
        sa,
        ship_head_on,
        asteroids=[asteroid_ahead],
        map_size=(2000, 2000),
    )
    kinematics_head_on = engine.compute_kinematics(sa)
    context_head_on = engine.build_ship_context(sa)
    threat_head_on, _, _, _ = engine.summarize(
        sa,
        kinematics_head_on,
        threat_scores=np.array([0.9], dtype=np.float64),
        target_scores=np.array([0.1], dtype=np.float64),
        ship_context=context_head_on,
    )
    assert threat_head_on.threat_evade_turn_signed == pytest.approx(
        -90.0 / 180.0
    )

    ship_off_axis = _make_ship_state(position=(500.0, 500.0), heading=0.0)
    asteroid_side = _make_asteroid_entry(position=(500.0, 600.0))
    _ = _update_sa(
        sa,
        ship_off_axis,
        asteroids=[asteroid_side],
        map_size=(2000, 2000),
    )
    kinematics_off_axis = engine.compute_kinematics(sa)
    context_off_axis = engine.build_ship_context(sa)
    threat_off_axis, _, _, _ = engine.summarize(
        sa,
        kinematics_off_axis,
        threat_scores=np.array([0.9], dtype=np.float64),
        target_scores=np.array([0.1], dtype=np.float64),
        ship_context=context_off_axis,
    )
    assert threat_off_axis.threat_evade_turn_signed == pytest.approx(
        -90.0 / 180.0
    )


def test_opponent_summary_with_zero_asteroids() -> None:
    engine = TargetingEngine(KesslerGameSettings(max_turn_rate=180.0))
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(500.0, 500.0),
        heading=0.0,
        radius=20.0,
        ship_id=1,
        team=1,
    )
    opponent = _make_ship_state(
        position=(600.0, 500.0),
        velocity=(-50.0, 0.0),
        radius=20.0,
        ship_id=2,
        team=2,
        lives_remaining=2,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[],
        extra_ships=[opponent],
        map_size=(1000, 1000),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    threat_summary, target_summary, opponent_summary, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.empty(0, dtype=np.float64),
        target_scores=np.empty(0, dtype=np.float64),
        ship_context=ship_context,
    )
    assert threat_summary.has_threat is False
    assert target_summary.has_target is False
    assert opponent_summary.has_opponent is True
    assert opponent_summary.opponent_bearing_signed == pytest.approx(0.0)
    _assert_opponent_summary_bounded(opponent_summary)


def test_opponent_dead_ships_filtered_out() -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(position=(500.0, 500.0), ship_id=1, team=1)
    dead_opponent = _make_ship_state(
        position=(550.0, 500.0),
        ship_id=2,
        team=2,
        lives_remaining=0,
    )
    asteroid = _make_asteroid_entry(position=(700.0, 500.0))
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[dead_opponent],
        map_size=(2000, 2000),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    _, _, opponent_summary, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.5], dtype=np.float64),
        target_scores=np.array([0.5], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_summary == OpponentSummary(
        has_opponent=False,
        opponent_threat_norm=0.0,
        opponent_bearing_signed=0.0,
        opponent_evade_turn_signed=0.0,
        opponent_mine_hazard_norm=0.0,
    )


def test_opponent_wrapping_coincident_and_relative_velocity_monotonicity() -> (
    None
):
    engine = TargetingEngine(KesslerGameSettings(max_turn_rate=180.0))
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(50.0, 400.0),
        velocity=(0.0, 0.0),
        heading=0.0,
        radius=15.0,
        ship_id=1,
        team=1,
    )
    wrapped_approaching = _make_ship_state(
        position=(950.0, 400.0),
        velocity=(80.0, 0.0),
        radius=15.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    asteroid = _make_asteroid_entry(position=(500.0, 400.0))
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[wrapped_approaching],
        map_size=(1000, 800),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    _, _, opponent_approaching, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.4], dtype=np.float64),
        target_scores=np.array([0.6], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_approaching.has_opponent is True
    assert opponent_approaching.opponent_bearing_signed == pytest.approx(1.0)
    _assert_opponent_summary_bounded(opponent_approaching)

    wrapped_receding = _make_ship_state(
        position=(950.0, 400.0),
        velocity=(-80.0, 0.0),
        radius=15.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[wrapped_receding],
        map_size=(1000, 800),
    )
    _, _, opponent_receding, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.4], dtype=np.float64),
        target_scores=np.array([0.6], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_approaching.opponent_threat_norm > (
        opponent_receding.opponent_threat_norm
    )

    coincident = _make_ship_state(
        position=(50.0, 400.0),
        velocity=(0.0, 0.0),
        radius=15.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[coincident],
        map_size=(1000, 800),
    )
    _, _, opponent_coincident, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.4], dtype=np.float64),
        target_scores=np.array([0.6], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_coincident.opponent_mine_hazard_norm == pytest.approx(1.0)
    _assert_opponent_summary_bounded(opponent_coincident)


@pytest.mark.parametrize(
    ("ship_heading", "opp_pos", "expected_sign"),
    [
        (0.0, (600.0, 405.0), -1.0),
        (0.0, (600.0, 395.0), 1.0),
        (
            0.0,
            (500.0, 500.0),
            -1.0,
        ),
    ],
)
def test_opponent_evade_turn_deadband_and_off_axis(
    ship_heading: float,
    opp_pos: tuple[float, float],
    expected_sign: float,
) -> None:
    engine = TargetingEngine(KesslerGameSettings(max_turn_rate=180.0))
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(500.0, 400.0),
        heading=ship_heading,
        ship_id=1,
        team=1,
    )
    opponent = _make_ship_state(
        position=opp_pos,
        ship_id=2,
        team=2,
        lives_remaining=2,
    )
    asteroid = _make_asteroid_entry(position=(700.0, 700.0))
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[opponent],
        map_size=(2000, 2000),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    _, _, opponent_summary, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.5], dtype=np.float64),
        target_scores=np.array([0.5], dtype=np.float64),
        ship_context=ship_context,
    )
    assert math.copysign(1.0, opponent_summary.opponent_evade_turn_signed) == (
        expected_sign
    )
    _assert_opponent_summary_bounded(opponent_summary)


def test_opponent_tie_breaking_and_mine_hazard_boundaries() -> None:
    custom_settings = KesslerGameSettings(
        mine_blast_radius=100.0,
        max_turn_rate=180.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(500.0, 500.0),
        heading=0.0,
        radius=10.0,
        ship_id=1,
        team=1,
    )
    opponent_first = _make_ship_state(
        position=(400.0, 500.0),
        radius=10.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    opponent_second = _make_ship_state(
        position=(500.0, 600.0),
        radius=10.0,
        ship_id=3,
        team=2,
        lives_remaining=3,
    )
    asteroid = _make_asteroid_entry(position=(900.0, 900.0))
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[opponent_first, opponent_second],
        map_size=(2000, 2000),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    _, _, opponent_summary, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.2], dtype=np.float64),
        target_scores=np.array([0.8], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_summary.opponent_bearing_signed == pytest.approx(0.5)
    assert 0.0 < opponent_summary.opponent_mine_hazard_norm < 1.0

    opponent_outside = _make_ship_state(
        position=(620.0, 500.0),
        radius=10.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[opponent_outside],
        map_size=(2000, 2000),
    )
    _, _, opponent_outside_summary, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.2], dtype=np.float64),
        target_scores=np.array([0.8], dtype=np.float64),
        ship_context=ship_context,
    )
    assert opponent_outside_summary.opponent_mine_hazard_norm == pytest.approx(
        0.0
    )


def test_opponent_max_mine_hazard_independent_of_primary_threat() -> None:
    custom_settings = KesslerGameSettings(
        mine_blast_radius=120.0,
        max_turn_rate=180.0,
    )
    engine = TargetingEngine(custom_settings)
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(500.0, 500.0),
        velocity=(0.0, 0.0),
        heading=0.0,
        radius=10.0,
        ship_id=1,
        team=1,
    )
    higher_threat_opponent = _make_ship_state(
        position=(500.0, 590.0),
        velocity=(0.0, -120.0),
        radius=10.0,
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    closer_mine_opponent = _make_ship_state(
        position=(500.0, 460.0),
        velocity=(0.0, 0.0),
        radius=10.0,
        ship_id=3,
        team=2,
        lives_remaining=3,
    )
    asteroid = _make_asteroid_entry(position=(900.0, 900.0))
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[higher_threat_opponent, closer_mine_opponent],
        map_size=(2000, 2000),
    )
    kinematics = engine.compute_kinematics(sa)
    ship_context = engine.build_ship_context(sa)

    _, _, opponent_both, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.2], dtype=np.float64),
        target_scores=np.array([0.8], dtype=np.float64),
        ship_context=ship_context,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        extra_ships=[higher_threat_opponent],
        map_size=(2000, 2000),
    )
    _, _, opponent_higher_only, _ = engine.summarize(
        sa,
        kinematics,
        threat_scores=np.array([0.2], dtype=np.float64),
        target_scores=np.array([0.8], dtype=np.float64),
        ship_context=ship_context,
    )

    assert opponent_both.opponent_bearing_signed == pytest.approx(0.5)
    assert opponent_both.opponent_mine_hazard_norm > (
        opponent_higher_only.opponent_mine_hazard_norm
    )
    _assert_opponent_summary_bounded(opponent_both)


_coordinates_strategy = st.floats(
    min_value=-2000.0,
    max_value=2000.0,
    allow_nan=False,
    allow_infinity=False,
)
_velocity_strategy = st.floats(
    min_value=-500.0,
    max_value=500.0,
    allow_nan=False,
    allow_infinity=False,
)
_angle_strategy = st.floats(
    min_value=-720.0,
    max_value=720.0,
    allow_nan=False,
    allow_infinity=False,
)
_meaningful_offset_strategy = st.one_of(
    st.floats(
        min_value=-400.0,
        max_value=-1e-5,
        allow_nan=False,
        allow_infinity=False,
    ),
    st.floats(
        min_value=1e-5,
        max_value=400.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
_shift_strategy = st.floats(
    min_value=-500.0,
    max_value=500.0,
    allow_nan=False,
    allow_infinity=False,
)


@given(
    ship_x=_coordinates_strategy,
    ship_y=_coordinates_strategy,
    ship_heading=_angle_strategy,
    asteroid_x=_coordinates_strategy,
    asteroid_y=_coordinates_strategy,
    asteroid_vx=_velocity_strategy,
    asteroid_vy=_velocity_strategy,
    map_width=st.integers(min_value=100, max_value=3000),
    map_height=st.integers(min_value=100, max_value=3000),
)
@settings(max_examples=50, deadline=None)
def test_property_angles_wrapped_distance_and_feature_bounds(
    ship_x: float,
    ship_y: float,
    ship_heading: float,
    asteroid_x: float,
    asteroid_y: float,
    asteroid_vx: float,
    asteroid_vy: float,
    map_width: int,
    map_height: int,
) -> None:
    engine = TargetingEngine()
    sa = SituationalAwareness()
    ship = _make_ship_state(
        position=(ship_x, ship_y),
        heading=ship_heading,
        ship_id=1,
        team=1,
    )
    asteroid = _make_asteroid_entry(
        position=(asteroid_x, asteroid_y),
        velocity=(asteroid_vx, asteroid_vy),
        size=2,
        radius=15.0,
    )
    _ = _update_sa(
        sa,
        ship,
        asteroids=[asteroid],
        map_size=(map_width, map_height),
    )

    kinematics = engine.compute_kinematics(sa)
    wrapped_distance = kinematics.wrapped_distances.item(0)
    unwrapped_distance = math.hypot(asteroid_x - ship_x, asteroid_y - ship_y)

    assert math.isfinite(wrapped_distance)
    assert 0.0 <= wrapped_distance <= unwrapped_distance + 1e-6

    bearing_degrees = kinematics.wrapped_bearings_degrees.item(0)
    lead_error_degrees = kinematics.signed_lead_errors_degrees.item(0)
    assert -180.0 <= bearing_degrees <= 180.0
    assert -180.0 < lead_error_degrees <= 180.0

    aim_error_norm = kinematics.aim_error_norm.item(0)
    path_align = kinematics.path_align_scores.item(0)
    assert 0.0 <= aim_error_norm <= 1.0
    assert 0.0 <= path_align <= 1.0
    assert kinematics.cluster_neighbor_counts.item(0) == pytest.approx(0.0)

    features = engine.build_feature_map(sa, kinematics)
    assert 0.0 <= features["asteroid_danger_time_norm"].item(0) <= 1.0
    assert -1.0 <= features["asteroid_closing_speed_norm"].item(0) <= 1.0
    assert 0.0 <= features["asteroid_size_norm"].item(0) <= 1.0
    assert 0.0 <= features["asteroid_path_align_norm"].item(0) <= 1.0
    assert 0.0 <= features["asteroid_aim_error_norm"].item(0) <= 1.0
    assert 0.0 <= features["asteroid_range_norm"].item(0) <= 1.0
    assert (
        0.0
        <= features["asteroid_closest_point_of_approach_proximity_norm"].item(
            0
        )
        <= 1.0
    )
    assert (
        0.0
        <= features["asteroid_in_bounds_intercept_feasibility_norm"].item(0)
        <= 1.0
    )
    assert 0.0 <= features["asteroid_cluster_density_norm"].item(0) <= 1.0


@given(
    relative_dx=_meaningful_offset_strategy,
    relative_dy=_meaningful_offset_strategy,
    shift_x=_shift_strategy,
    shift_y=_shift_strategy,
)
@settings(max_examples=50, deadline=None)
def test_property_wrapped_translation_invariance(
    relative_dx: float,
    relative_dy: float,
    shift_x: float,
    shift_y: float,
) -> None:
    engine = TargetingEngine()
    sa_a = SituationalAwareness()
    sa_b = SituationalAwareness()

    ship_a = _make_ship_state(position=(1000.0, 1000.0), heading=30.0)
    asteroid_a = _make_asteroid_entry(
        position=(1000.0 + relative_dx, 1000.0 + relative_dy),
        velocity=(-25.0, 40.0),
        size=3,
        radius=15.0,
    )
    _ = _update_sa(sa_a, ship_a, asteroids=[asteroid_a], map_size=(4000, 4000))
    kinematics_a = engine.compute_kinematics(sa_a)
    distance_a = kinematics_a.wrapped_distances.item(0)
    bearing_a = kinematics_a.wrapped_bearings_degrees.item(0)
    closing_a = kinematics_a.closing_speeds.item(0)

    ship_b = _make_ship_state(
        position=(1000.0 + shift_x, 1000.0 + shift_y),
        heading=30.0,
    )
    asteroid_b = _make_asteroid_entry(
        position=(
            1000.0 + shift_x + relative_dx,
            1000.0 + shift_y + relative_dy,
        ),
        velocity=(-25.0, 40.0),
        size=3,
        radius=15.0,
    )
    _ = _update_sa(sa_b, ship_b, asteroids=[asteroid_b], map_size=(4000, 4000))
    kinematics_b = engine.compute_kinematics(sa_b)

    assert kinematics_b.wrapped_distances.item(0) == pytest.approx(
        distance_a,
        abs=1e-6,
    )
    assert kinematics_b.wrapped_bearings_degrees.item(0) == pytest.approx(
        bearing_a,
        abs=1e-6,
    )
    assert kinematics_b.closing_speeds.item(0) == pytest.approx(
        closing_a,
        abs=1e-6,
    )

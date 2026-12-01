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
    PrimaryTargetSummary,
    PrimaryThreatSummary,
    ShipContextSnapshot,
    build_per_asteroid_feature_map,
    build_ship_context_snapshot,
    compute_asteroid_kinematics,
    summarize_threat_and_target,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    from kesslergame.state_models import (
        AsteroidDataList,
        BulletDataList,
        MineDataList,
        ShipDataList,
    )


def _make_ship_data(
    *,
    x: float = 500.0,
    y: float = 400.0,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    heading: float = 0.0,
    radius: float = 20.0,
    ship_id: int = 1,
    team: int = 1,
    bullets_remaining: int = 100,
) -> ShipDataList:
    return [
        x,
        y,
        vx,
        vy,
        speed,
        heading,
        100.0,
        radius,
        ship_id,
        team,
        False,
        3,
        0,
        bullets_remaining,
        3,
        True,
        0.0,
        10.0,
        True,
        0.0,
        1.0,
        0.0,
        3.0,
        -480.0,
        480.0,
        -180.0,
        180.0,
        240.0,
        0.0,
    ]


def _make_asteroid_data(
    *,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    size: int = 2,
    radius: float = 16.0,
) -> AsteroidDataList:
    return [x, y, vx, vy, size, 50.0, radius]


def _build_sa(
    *,
    ship_data: ShipDataList | None = None,
    asteroids: Sequence[AsteroidDataList] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
) -> SituationalAwareness:
    active_ship = ship_data if ship_data is not None else _make_ship_data()
    ship_state = ShipState(active_ship)
    bullets: list[BulletDataList] = []
    mines: list[MineDataList] = []
    game_state = GameState(
        ships=[active_ship[:13]],
        asteroids=list(asteroids) if asteroids is not None else [],
        bullets=bullets,
        mines=mines,
        map_size=map_size,
        time_limit=90.0,
        time=time,
        frame=60,
        delta_time=1.0 / 60.0,
        frame_rate=60.0,
        random_asteroid_splits=False,
        competition_safe_mode=False,
    )
    sa = SituationalAwareness()
    sa.update(ship_state, game_state)
    return sa


def _finite_coordinates(
    min_value: float,
    max_value: float,
) -> st.SearchStrategy[float]:
    return st.floats(
        min_value=min_value,
        max_value=max_value,
        allow_nan=False,
        allow_infinity=False,
    )


def _valid_settings() -> st.SearchStrategy[KesslerGameSettings]:
    return st.builds(
        KesslerGameSettings,
        max_thrust=_finite_coordinates(50.0, 1000.0),
        max_turn_rate=_finite_coordinates(30.0, 360.0),
        max_ship_speed=_finite_coordinates(50.0, 600.0),
        bullet_speed=_finite_coordinates(200.0, 1500.0),
        bullet_cooldown=_finite_coordinates(0.0, 1.0),
        mine_cooldown=_finite_coordinates(0.0, 5.0),
        mine_blast_radius=_finite_coordinates(10.0, 400.0),
        mine_fuse_time=_finite_coordinates(0.5, 10.0),
        max_asteroid_speed=_finite_coordinates(50.0, 1000.0),
        max_tti_seconds=_finite_coordinates(1.0, 30.0),
        max_asteroid_count=st.just(100.0),
        max_ammo_ratio=_finite_coordinates(0.5, 5.0),
        min_asteroid_size=st.just(1),
        max_asteroid_size=st.just(4),
    )


@st.composite
def _scenarios(
    draw: st.DrawFn,
    *,
    min_asteroids: int = 0,
    max_asteroids: int = 25,
) -> tuple[SituationalAwareness, KesslerGameSettings]:
    game_settings = draw(_valid_settings())
    map_width = draw(st.integers(min_value=400, max_value=2400))
    map_height = draw(st.integers(min_value=400, max_value=2400))

    ship_x = draw(_finite_coordinates(0.0, float(map_width)))
    ship_y = draw(_finite_coordinates(0.0, float(map_height)))
    ship_vx = draw(_finite_coordinates(-300.0, 300.0))
    ship_vy = draw(_finite_coordinates(-300.0, 300.0))
    ship_speed = draw(_finite_coordinates(0.0, 600.0))
    ship_heading = draw(_finite_coordinates(-360.0, 360.0))
    ship_radius = draw(_finite_coordinates(5.0, 40.0))
    bullets_remaining = draw(st.integers(min_value=0, max_value=500))

    ship_data = _make_ship_data(
        x=ship_x,
        y=ship_y,
        vx=ship_vx,
        vy=ship_vy,
        speed=ship_speed,
        heading=ship_heading,
        radius=ship_radius,
        bullets_remaining=bullets_remaining,
    )

    count = draw(st.integers(min_value=min_asteroids, max_value=max_asteroids))
    asteroids: list[AsteroidDataList] = []
    for _ in range(count):
        asteroid_x = draw(_finite_coordinates(0.0, float(map_width)))
        asteroid_y = draw(_finite_coordinates(0.0, float(map_height)))
        asteroid_vx = draw(_finite_coordinates(-800.0, 800.0))
        asteroid_vy = draw(_finite_coordinates(-800.0, 800.0))
        asteroid_size = draw(st.integers(min_value=1, max_value=4))
        asteroid_radius = draw(_finite_coordinates(5.0, 60.0))
        asteroids.append(
            _make_asteroid_data(
                x=asteroid_x,
                y=asteroid_y,
                vx=asteroid_vx,
                vy=asteroid_vy,
                size=asteroid_size,
                radius=asteroid_radius,
            )
        )

    sa = _build_sa(
        ship_data=ship_data,
        asteroids=asteroids,
        map_size=(map_width, map_height),
    )
    return sa, game_settings


@st.composite
def _stationary_or_zero_relative_speed_scenarios(
    draw: st.DrawFn,
) -> tuple[SituationalAwareness, KesslerGameSettings]:
    game_settings = draw(_valid_settings())
    map_width = draw(st.integers(min_value=400, max_value=2400))
    map_height = draw(st.integers(min_value=400, max_value=2400))

    ship_x = draw(_finite_coordinates(0.0, float(map_width)))
    ship_y = draw(_finite_coordinates(0.0, float(map_height)))
    ship_vx = draw(_finite_coordinates(-200.0, 200.0))
    ship_vy = draw(_finite_coordinates(-200.0, 200.0))
    ship_heading = draw(_finite_coordinates(-360.0, 360.0))
    ship_radius = draw(_finite_coordinates(5.0, 40.0))

    ship_data = _make_ship_data(
        x=ship_x,
        y=ship_y,
        vx=ship_vx,
        vy=ship_vy,
        speed=math.hypot(ship_vx, ship_vy),
        heading=ship_heading,
        radius=ship_radius,
    )

    mode = draw(st.integers(min_value=0, max_value=2))
    count = draw(st.integers(min_value=1, max_value=15))
    asteroids: list[AsteroidDataList] = []
    for _ in range(count):
        asteroid_x = draw(_finite_coordinates(0.0, float(map_width)))
        asteroid_y = draw(_finite_coordinates(0.0, float(map_height)))
        if mode == 0:
            asteroid_vx, asteroid_vy = 0.0, 0.0
        elif mode == 1:
            asteroid_vx, asteroid_vy = ship_vx, ship_vy
        else:
            asteroid_vx = draw(_finite_coordinates(-1e-11, 1e-11))
            asteroid_vy = draw(_finite_coordinates(-1e-11, 1e-11))

        asteroids.append(
            _make_asteroid_data(
                x=asteroid_x,
                y=asteroid_y,
                vx=asteroid_vx,
                vy=asteroid_vy,
                size=draw(st.integers(min_value=1, max_value=4)),
                radius=draw(_finite_coordinates(5.0, 50.0)),
            )
        )

    sa = _build_sa(
        ship_data=ship_data,
        asteroids=asteroids,
        map_size=(map_width, map_height),
    )
    return sa, game_settings


def test_compute_asteroid_kinematics_empty() -> None:
    sa = _build_sa(asteroids=[])

    batch = compute_asteroid_kinematics(sa)

    assert isinstance(batch, AsteroidKinematicsBatch)
    assert batch.wrapped_positions.shape == (0, 2)
    assert batch.wrapped_positions.dtype == np.float64
    for field_name in (
        "wrapped_distances",
        "wrapped_bearings_degrees",
        "closing_speeds",
        "times_closest_point_of_approach",
        "miss_distances_closest_point_of_approach",
        "collision_eta",
        "path_align_scores",
        "lead_bearings_degrees",
        "signed_lead_errors_degrees",
        "aim_error_norm",
    ):
        array = getattr(batch, field_name)
        assert array.shape == (0,)
        assert array.dtype == np.float64


def test_compute_asteroid_kinematics_toroidal_wrap_and_collision_eta() -> None:
    ship_data = _make_ship_data(x=950.0, y=400.0, heading=180.0, radius=15.0)
    asteroid = _make_asteroid_data(
        x=70.0,
        y=400.0,
        vx=-30.0,
        vy=0.0,
        size=3,
        radius=20.0,
    )
    sa = _build_sa(
        ship_data=ship_data,
        asteroids=[asteroid],
        map_size=(1000, 800),
    )

    batch = compute_asteroid_kinematics(sa)

    assert batch.wrapped_positions.shape == (1, 2)
    assert math.isclose(
        float(batch.wrapped_positions[0, 0]),
        1070.0,
        rel_tol=1e-9,
    )
    assert math.isclose(
        float(batch.wrapped_positions[0, 1]),
        400.0,
        rel_tol=1e-9,
    )
    assert math.isclose(float(batch.wrapped_distances[0]), 120.0, rel_tol=1e-9)
    assert math.isclose(
        float(batch.wrapped_bearings_degrees[0]),
        0.0,
        rel_tol=1e-9,
    )
    assert math.isclose(float(batch.closing_speeds[0]), 30.0, rel_tol=1e-9)
    assert math.isclose(
        float(batch.miss_distances_closest_point_of_approach[0]),
        0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        float(batch.times_closest_point_of_approach[0]),
        4.0,
        rel_tol=1e-9,
    )
    assert math.isclose(float(batch.collision_eta[0]), 4.0, rel_tol=1e-9)
    assert math.isclose(float(batch.path_align_scores[0]), 0.6, rel_tol=1e-9)


def test_compute_asteroid_kinematics_non_colliding_sets_infinite_eta() -> None:
    ship_data = _make_ship_data(x=500.0, y=400.0, heading=0.0, radius=10.0)
    asteroid = _make_asteroid_data(
        x=600.0,
        y=500.0,
        vx=-50.0,
        vy=0.0,
        size=2,
        radius=15.0,
    )
    sa = _build_sa(ship_data=ship_data, asteroids=[asteroid])

    batch = compute_asteroid_kinematics(sa)

    assert math.isclose(
        float(batch.miss_distances_closest_point_of_approach[0]),
        100.0,
        rel_tol=1e-9,
    )
    assert math.isinf(float(batch.collision_eta[0]))


def test_compute_asteroid_kinematics_ballistic_lead_angle() -> None:
    game_settings = KesslerGameSettings(bullet_speed=200.0)
    ship_data = _make_ship_data(x=0.0, y=0.0, heading=0.0)
    asteroid = _make_asteroid_data(x=200.0, y=0.0, vx=0.0, vy=100.0)
    sa = _build_sa(ship_data=ship_data, asteroids=[asteroid])

    batch = compute_asteroid_kinematics(sa, settings=game_settings)

    expected_t = 2.0 / math.sqrt(3.0)
    expected_bearing = math.degrees(math.atan2(100.0 * expected_t, 200.0))
    assert math.isclose(
        float(batch.lead_bearings_degrees[0]),
        expected_bearing,
        rel_tol=1e-6,
    )
    assert math.isclose(
        float(batch.signed_lead_errors_degrees[0]),
        expected_bearing,
        rel_tol=1e-6,
    )
    assert math.isclose(
        float(batch.aim_error_norm[0]),
        expected_bearing / 180.0,
        rel_tol=1e-6,
    )


def test_ballistic_intercept_picks_sooner_root_and_handles_fallback() -> None:
    game_settings = KesslerGameSettings(bullet_speed=200.0)
    ship_data = _make_ship_data(x=0.0, y=0.0, heading=0.0)
    receding_asteroid = _make_asteroid_data(x=100.0, y=0.0, vx=50.0, vy=0.0)
    unreachable_lead_asteroid = _make_asteroid_data(
        x=0.0,
        y=100.0,
        vx=0.0,
        vy=300.0,
    )
    sa = _build_sa(
        ship_data=ship_data,
        asteroids=[receding_asteroid, unreachable_lead_asteroid],
    )

    batch = compute_asteroid_kinematics(sa, settings=game_settings)

    assert math.isclose(
        float(batch.lead_bearings_degrees[0]),
        0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        float(batch.signed_lead_errors_degrees[0]),
        0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        float(batch.lead_bearings_degrees[1]),
        90.0,
        rel_tol=1e-9,
    )
    assert math.isclose(
        float(batch.signed_lead_errors_degrees[1]),
        90.0,
        rel_tol=1e-9,
    )


def test_angle_wrap_boundary_and_custom_turn_rate_scaling() -> None:
    game_settings = KesslerGameSettings(
        max_turn_rate=90.0,
        bullet_speed=10000.0,
    )
    ship_data = _make_ship_data(x=500.0, y=400.0, heading=-170.0, radius=10.0)
    radians = math.radians(175.0)
    asteroid = _make_asteroid_data(
        x=500.0 + 100.0 * math.cos(radians),
        y=400.0 + 100.0 * math.sin(radians),
        vx=0.0,
        vy=0.0,
        radius=1.0,
    )
    sa = _build_sa(ship_data=ship_data, asteroids=[asteroid])
    batch = compute_asteroid_kinematics(sa, settings=game_settings)
    ship_context = build_ship_context_snapshot(sa, settings=game_settings)

    assert math.isclose(
        float(batch.signed_lead_errors_degrees[0]),
        -15.0,
        rel_tol=1e-7,
    )

    threat_scores = np.array([0.7], dtype=np.float64)
    target_scores = np.array([0.6], dtype=np.float64)
    threat_summary, target_summary, _ = summarize_threat_and_target(
        sa,
        batch,
        threat_scores,
        target_scores,
        ship_context,
        settings=game_settings,
    )

    assert math.isclose(
        threat_summary.threat_bearing_signed,
        -15.0 / 90.0,
        rel_tol=1e-7,
    )
    assert math.isclose(
        target_summary.target_lead_error_signed,
        -15.0 / 90.0,
        rel_tol=1e-7,
    )


def test_danger_time_colliding_vs_cpa_offset_and_extra_signal_override() -> (
    None
):
    ship_data = _make_ship_data(x=500.0, y=400.0, heading=0.0, radius=15.0)
    colliding = _make_asteroid_data(
        x=600.0,
        y=400.0,
        vx=-50.0,
        vy=0.0,
        radius=15.0,
    )
    non_colliding = _make_asteroid_data(
        x=550.0,
        y=500.0,
        vx=0.0,
        vy=-50.0,
        radius=15.0,
    )
    sa = _build_sa(ship_data=ship_data, asteroids=[colliding, non_colliding])
    batch = compute_asteroid_kinematics(sa)

    override_values = np.array([0.25, 0.75], dtype=np.float64)
    extra_values = np.array([0.1, 0.9], dtype=np.float64)
    features = build_per_asteroid_feature_map(
        sa,
        batch,
        extra_per_asteroid_signals={
            "asteroid_size_norm": override_values,
            "extra_threat_hint": extra_values,
        },
    )

    horizon = 0.6 * DEFAULT_GAME_SETTINGS.max_tti_seconds
    expected_danger_0 = 1.0 - (2.0 / horizon)
    expected_danger_1 = 1.0 - (3.5 / horizon)

    assert math.isclose(
        float(features["asteroid_danger_time_norm"][0]),
        expected_danger_0,
        rel_tol=1e-9,
    )
    assert math.isclose(
        float(features["asteroid_danger_time_norm"][1]),
        expected_danger_1,
        rel_tol=1e-9,
    )
    assert np.allclose(features["asteroid_size_norm"], override_values)
    assert np.allclose(features["extra_threat_hint"], extra_values)


def test_build_per_asteroid_feature_map_empty_and_extra_signals() -> None:
    sa = _build_sa(asteroids=[])
    batch = compute_asteroid_kinematics(sa)
    extra: dict[str, npt.NDArray[np.float64]] = {
        "custom_signal": np.empty(0, dtype=np.float64),
    }

    features = build_per_asteroid_feature_map(
        sa,
        batch,
        extra_per_asteroid_signals=extra,
    )

    expected_keys = {
        "asteroid_danger_time_norm",
        "asteroid_closing_speed_norm",
        "asteroid_size_norm",
        "asteroid_path_align_norm",
        "asteroid_aim_error_norm",
        "asteroid_range_norm",
        "custom_signal",
    }
    assert set(features.keys()) == expected_keys
    for array in features.values():
        assert array.shape == (0,)
        assert array.dtype == np.float64


def test_build_per_asteroid_feature_map_bounds_and_values() -> None:
    ship_data = _make_ship_data(x=500.0, y=400.0, heading=0.0, radius=10.0)
    asteroids = [
        _make_asteroid_data(
            x=550.0, y=400.0, vx=-100.0, vy=0.0, size=4, radius=15.0
        ),
        _make_asteroid_data(
            x=900.0, y=700.0, vx=600.0, vy=0.0, size=1, radius=10.0
        ),
    ]
    sa = _build_sa(ship_data=ship_data, asteroids=asteroids)
    batch = compute_asteroid_kinematics(sa)

    features = build_per_asteroid_feature_map(sa, batch)

    for name, array in features.items():
        assert array.shape == (2,)
        assert array.dtype == np.float64
        if name == "asteroid_closing_speed_norm":
            assert np.all((array >= -1.0) & (array <= 1.0))
        else:
            assert np.all((array >= 0.0) & (array <= 1.0))

    assert (
        features["asteroid_danger_time_norm"][0]
        > features["asteroid_danger_time_norm"][1]
    )
    assert math.isclose(
        float(features["asteroid_size_norm"][0]),
        1.0,
        rel_tol=1e-9,
    )
    assert math.isclose(
        float(features["asteroid_size_norm"][1]),
        0.0,
        rel_tol=1e-9,
    )


def test_build_ship_context_snapshot_clamping() -> None:
    ship_data = _make_ship_data(
        speed=500.0,
        bullets_remaining=9999,
    )
    asteroid = _make_asteroid_data(x=700.0, y=400.0, size=1)
    sa = _build_sa(ship_data=ship_data, asteroids=[asteroid])

    snapshot = build_ship_context_snapshot(sa, DEFAULT_GAME_SETTINGS)

    assert isinstance(snapshot, ShipContextSnapshot)
    assert snapshot.ship_speed_norm == 1.0
    assert -1.0 <= snapshot.ship_turn_rate_norm <= 1.0
    assert snapshot.ammo_ratio_norm == 1.0
    assert 0.0 <= snapshot.asteroid_count_norm <= 1.0


def test_summarize_threat_and_target_empty() -> None:
    sa = _build_sa(asteroids=[])
    batch = compute_asteroid_kinematics(sa)
    ship_context = build_ship_context_snapshot(sa)
    empty_scores = np.empty(0, dtype=np.float64)

    threat_summary, target_summary, ship_features = (
        summarize_threat_and_target(
            sa,
            batch,
            empty_scores,
            empty_scores,
            ship_context,
        )
    )

    assert isinstance(threat_summary, PrimaryThreatSummary)
    assert threat_summary.has_threat is False
    assert threat_summary.threat_index == -1
    assert threat_summary.max_threat == 0.0

    assert isinstance(target_summary, PrimaryTargetSummary)
    assert target_summary.has_target is False
    assert target_summary.target_index == -1
    assert target_summary.target_aim_error_norm == 1.0
    assert target_summary.target_range_norm == 1.0

    assert ship_features["max_threat"] == 0.0
    assert ship_features["best_target_score"] == 0.0


def test_summarize_threat_and_target_aggregation() -> None:
    ship_data = _make_ship_data(x=500.0, y=400.0, heading=0.0, radius=15.0)
    asteroids = [
        _make_asteroid_data(
            x=600.0, y=400.0, vx=-50.0, vy=0.0, size=2, radius=15.0
        ),
        _make_asteroid_data(
            x=500.0, y=500.0, vx=0.0, vy=-40.0, size=3, radius=20.0
        ),
        _make_asteroid_data(
            x=700.0, y=400.0, vx=0.0, vy=0.0, size=1, radius=10.0
        ),
    ]
    sa = _build_sa(ship_data=ship_data, asteroids=asteroids)
    batch = compute_asteroid_kinematics(sa)
    ship_context = build_ship_context_snapshot(sa)

    threat_scores = np.array([0.8, 0.4, 0.2], dtype=np.float64)
    target_scores = np.array([0.1, 0.3, 0.9], dtype=np.float64)

    threat_summary, target_summary, ship_features = (
        summarize_threat_and_target(
            sa,
            batch,
            threat_scores,
            target_scores,
            ship_context,
        )
    )

    assert threat_summary.has_threat is True
    assert threat_summary.threat_index == 0
    assert math.isclose(threat_summary.max_threat, 0.8, rel_tol=1e-9)
    assert math.isclose(
        threat_summary.field_threat_norm,
        (0.8 + 0.4 + 0.2) / 3.0,
        rel_tol=1e-9,
    )

    assert target_summary.has_target is True
    assert target_summary.target_index == 2
    assert math.isclose(target_summary.best_target_score, 0.9, rel_tol=1e-9)
    assert ship_features["best_target_score"] == pytest.approx(0.9)
    assert ship_features["max_threat"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("raw_threats", "expected_field_threat"),
    [
        ([0.3, 0.9, 0.6], 0.6),
        ([0.2, 0.8, 0.4, 1.0, 0.6], 0.6),
        ([0.05, 0.75, 0.95, 0.02, 0.55, 0.85, 0.01, 0.65], 0.75),
        ([-0.5, 1.5, 0.0, 1.0, 0.5, -1.0], 0.5),
    ],
)
def test_field_threat_norm_top5_vs_all_asteroid_mean(
    raw_threats: list[float],
    expected_field_threat: float,
) -> None:
    threat_count = len(raw_threats)
    asteroids = [
        _make_asteroid_data(
            x=600.0 + float(index) * 20.0,
            y=400.0,
            vx=0.0,
            vy=0.0,
            size=2,
            radius=15.0,
        )
        for index in range(threat_count)
    ]
    sa = _build_sa(asteroids=asteroids)
    batch = compute_asteroid_kinematics(sa)
    ship_context = build_ship_context_snapshot(sa)

    threat_scores = np.asarray(raw_threats, dtype=np.float64)
    target_scores = np.zeros(threat_count, dtype=np.float64)

    threat_summary, _, ship_features = summarize_threat_and_target(
        sa,
        batch,
        threat_scores,
        target_scores,
        ship_context,
    )

    assert math.isclose(
        threat_summary.field_threat_norm,
        expected_field_threat,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        ship_features["field_threat_norm"],
        expected_field_threat,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


@given(scenario=_scenarios())
@settings(max_examples=75, deadline=None)
def test_prop_kinematics_invariants(
    scenario: tuple[SituationalAwareness, KesslerGameSettings],
) -> None:
    sa, game_settings = scenario
    asteroid_count = sa.asteroid_sizes.size

    batch = compute_asteroid_kinematics(sa, settings=game_settings)

    assert batch.wrapped_positions.shape == (asteroid_count, 2)
    for array in (
        batch.wrapped_distances,
        batch.wrapped_bearings_degrees,
        batch.closing_speeds,
        batch.times_closest_point_of_approach,
        batch.miss_distances_closest_point_of_approach,
        batch.collision_eta,
        batch.path_align_scores,
        batch.lead_bearings_degrees,
        batch.signed_lead_errors_degrees,
        batch.aim_error_norm,
    ):
        assert array.shape == (asteroid_count,)
        assert array.dtype == np.float64

    assert np.all(np.isfinite(batch.wrapped_positions))
    assert np.all(np.isfinite(batch.wrapped_distances))
    assert np.all(batch.wrapped_distances >= 0.0)
    assert np.all(np.isfinite(batch.wrapped_bearings_degrees))
    assert np.all(np.isfinite(batch.closing_speeds))
    assert np.all(batch.times_closest_point_of_approach >= 0.0)
    assert np.all(batch.miss_distances_closest_point_of_approach >= 0.0)

    combined_radii = sa.asteroid_radii + sa.agent_ship.radius
    colliding = (
        batch.miss_distances_closest_point_of_approach <= combined_radii
    )
    assert np.all(np.isfinite(batch.collision_eta[colliding]))
    assert np.allclose(
        batch.collision_eta[colliding],
        batch.times_closest_point_of_approach[colliding],
        atol=1e-9,
        rtol=1e-9,
    )
    assert np.all(np.isinf(batch.collision_eta[~colliding]))

    assert np.all(
        (batch.path_align_scores >= 0.0) & (batch.path_align_scores <= 1.0)
    )
    assert np.all(
        (batch.signed_lead_errors_degrees > -180.0)
        & (batch.signed_lead_errors_degrees <= 180.0)
    )
    assert np.all(
        (batch.aim_error_norm >= 0.0) & (batch.aim_error_norm <= 1.0)
    )


@given(scenario=_scenarios())
@settings(max_examples=75, deadline=None)
def test_prop_feature_map_and_ship_context_bounds(
    scenario: tuple[SituationalAwareness, KesslerGameSettings],
) -> None:
    sa, game_settings = scenario
    asteroid_count = sa.asteroid_sizes.size

    batch = compute_asteroid_kinematics(sa, settings=game_settings)
    features = build_per_asteroid_feature_map(
        sa,
        batch,
        settings=game_settings,
    )
    context = build_ship_context_snapshot(sa, settings=game_settings)

    assert -1.0 <= context.ship_speed_norm <= 1.0
    assert -1.0 <= context.ship_turn_rate_norm <= 1.0
    assert 0.0 <= context.ammo_ratio_norm <= 1.0
    assert 0.0 <= context.asteroid_count_norm <= 1.0

    for name, array in features.items():
        assert array.shape == (asteroid_count,)
        assert array.dtype == np.float64
        assert np.all(np.isfinite(array))
        if name == "asteroid_closing_speed_norm":
            assert np.all((array >= -1.0) & (array <= 1.0))
        else:
            assert np.all((array >= 0.0) & (array <= 1.0))


@given(scenario=_scenarios(min_asteroids=1, max_asteroids=25), data=st.data())
@settings(max_examples=75, deadline=None)
def test_prop_summarize_threat_and_target_invariants(
    scenario: tuple[SituationalAwareness, KesslerGameSettings],
    data: st.DataObject,
) -> None:
    sa, game_settings = scenario
    asteroid_count = sa.asteroid_sizes.size

    batch = compute_asteroid_kinematics(sa, settings=game_settings)
    context = build_ship_context_snapshot(sa, settings=game_settings)

    scores_strategy = st.lists(
        _finite_coordinates(-1.5, 2.5),
        min_size=asteroid_count,
        max_size=asteroid_count,
    ).map(lambda values: np.asarray(values, dtype=np.float64))

    threat_scores = data.draw(scores_strategy)
    target_scores = data.draw(scores_strategy)

    threat_summary, target_summary, ship_features = (
        summarize_threat_and_target(
            sa,
            batch,
            threat_scores,
            target_scores,
            context,
            settings=game_settings,
        )
    )

    assert threat_summary.has_threat is True
    assert 0 <= threat_summary.threat_index < asteroid_count
    assert 0.0 <= threat_summary.max_threat <= 1.0
    assert 0.0 <= threat_summary.field_threat_norm <= 1.0
    assert -1.0 <= threat_summary.threat_bearing_signed <= 1.0
    assert 0.0 <= threat_summary.threat_danger_time_norm <= 1.0

    assert target_summary.has_target is True
    assert 0 <= target_summary.target_index < asteroid_count
    assert 0.0 <= target_summary.best_target_score <= 1.0
    assert 0.0 <= target_summary.target_aim_error_norm <= 1.0
    assert 0.0 <= target_summary.target_aim_align_unit <= 1.0
    assert -1.0 <= target_summary.target_lead_error_signed <= 1.0
    assert 0.0 <= target_summary.target_range_norm <= 1.0

    assert math.isclose(
        target_summary.target_aim_align_unit,
        max(0.0, min(1.0, 1.0 - target_summary.target_aim_error_norm)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    for key, value in ship_features.items():
        assert math.isfinite(value), (
            f"Non-finite ship feature {key!r}: {value}"
        )


@given(scenario=_stationary_or_zero_relative_speed_scenarios())
@settings(max_examples=75, deadline=None)
def test_prop_stationary_and_zero_rel_velocity_stability(
    scenario: tuple[SituationalAwareness, KesslerGameSettings],
) -> None:
    sa, game_settings = scenario
    asteroid_count = sa.asteroid_sizes.size

    batch = compute_asteroid_kinematics(sa, settings=game_settings)
    features = build_per_asteroid_feature_map(
        sa,
        batch,
        settings=game_settings,
    )

    assert np.all(np.isfinite(batch.wrapped_positions))
    assert np.all(np.isfinite(batch.wrapped_distances))
    assert np.all(np.isfinite(batch.wrapped_bearings_degrees))
    assert np.all(np.isfinite(batch.closing_speeds))
    assert np.all(np.isfinite(batch.times_closest_point_of_approach))
    assert np.all(batch.times_closest_point_of_approach >= 0.0)
    assert np.all(np.isfinite(batch.miss_distances_closest_point_of_approach))
    assert np.all(batch.miss_distances_closest_point_of_approach >= 0.0)
    assert np.all(np.isfinite(batch.path_align_scores))
    assert np.all(
        (batch.path_align_scores >= 0.0) & (batch.path_align_scores <= 1.0)
    )
    assert np.all(np.isfinite(batch.lead_bearings_degrees))
    assert np.all(
        (batch.signed_lead_errors_degrees > -180.0)
        & (batch.signed_lead_errors_degrees <= 180.0)
    )
    assert np.all(
        (batch.aim_error_norm >= 0.0) & (batch.aim_error_norm <= 1.0)
    )

    for name, array in features.items():
        assert array.shape == (asteroid_count,)
        assert array.dtype == np.float64
        assert np.all(np.isfinite(array))


@given(scenario=_scenarios(min_asteroids=2, max_asteroids=20), data=st.data())
@settings(max_examples=75, deadline=None)
def test_prop_duplicate_max_scores_tie_break_determinism(
    scenario: tuple[SituationalAwareness, KesslerGameSettings],
    data: st.DataObject,
) -> None:
    sa, game_settings = scenario
    asteroid_count = sa.asteroid_sizes.size
    batch = compute_asteroid_kinematics(sa, settings=game_settings)
    context = build_ship_context_snapshot(sa, settings=game_settings)

    tied_threat_value = data.draw(_finite_coordinates(-0.5, 1.5))
    tied_target_value = data.draw(_finite_coordinates(-0.5, 1.5))

    k_ties = data.draw(st.integers(min_value=2, max_value=asteroid_count))
    tie_indices = data.draw(
        st.lists(
            st.integers(min_value=0, max_value=asteroid_count - 1),
            min_size=k_ties,
            max_size=k_ties,
            unique=True,
        )
    )
    expected_first_index = min(tie_indices)

    base_threats = data.draw(
        st.lists(
            st.floats(
                min_value=-1.0,
                max_value=tied_threat_value - 1e-3,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=asteroid_count,
            max_size=asteroid_count,
        )
    )
    base_targets = data.draw(
        st.lists(
            st.floats(
                min_value=-1.0,
                max_value=tied_target_value - 1e-3,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=asteroid_count,
            max_size=asteroid_count,
        )
    )

    threat_array = np.asarray(base_threats, dtype=np.float64)
    target_array = np.asarray(base_targets, dtype=np.float64)
    for index in tie_indices:
        threat_array[index] = tied_threat_value
        target_array[index] = tied_target_value

    threat_summary, target_summary, _ = summarize_threat_and_target(
        sa,
        batch,
        threat_array,
        target_array,
        context,
        settings=game_settings,
    )

    assert threat_summary.threat_index == expected_first_index
    assert target_summary.target_index == expected_first_index
    assert math.isclose(
        threat_summary.max_threat,
        max(0.0, min(1.0, tied_threat_value)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        target_summary.best_target_score,
        max(0.0, min(1.0, tied_target_value)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

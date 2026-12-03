from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings as hypothesis_settings, strategies as st
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.game_settings import KesslerGameSettings
from asian_asteroid_destroyers.sa import SituationalAwareness
from asian_asteroid_destroyers.targeting import (
    PrimaryTargetSummary,
    PrimaryThreatSummary,
    TargetingEngine,
)

if TYPE_CHECKING:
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
        1,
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
        0.0,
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


def _make_game_state(
    *,
    ship_data: ShipDataList,
    asteroids: list[AsteroidDataList] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
) -> GameState:
    ships: list[ShipDataList] = [ship_data]
    asteroid_list: list[AsteroidDataList] = (
        list(asteroids) if asteroids is not None else []
    )
    bullets: list[BulletDataList] = []
    mines: list[MineDataList] = []
    return GameState(
        ships=ships,
        asteroids=asteroid_list,
        bullets=bullets,
        mines=mines,
        map_size=map_size,
        time_limit=180.0,
        time=time,
        frame=1,
        delta_time=0.05,
        frame_rate=20.0,
        random_asteroid_splits=False,
        competition_safe_mode=True,
    )


def _build_sa(
    *,
    ship_data: ShipDataList,
    asteroids: list[AsteroidDataList] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
) -> SituationalAwareness:
    game_state = _make_game_state(
        ship_data=ship_data,
        asteroids=asteroids,
        map_size=map_size,
        time=time,
    )
    ship_state = ShipState(ship_data)
    sa = SituationalAwareness()
    sa.update(ship_state, game_state)
    return sa


@pytest.fixture
def settings() -> KesslerGameSettings:
    return KesslerGameSettings(
        bullet_speed=800.0,
        max_asteroid_speed=400.0,
        max_ship_speed=240.0,
        max_turn_rate=180.0,
        max_tti_seconds=10.0,
        max_asteroid_count=10.0,
        max_ammo_ratio=2.0,
        min_asteroid_size=1,
        max_asteroid_size=4,
    )


@pytest.fixture
def engine(settings: KesslerGameSettings) -> TargetingEngine:
    return TargetingEngine(settings=settings, initial_capacity=8)


def test_settings_property(
    engine: TargetingEngine,
    settings: KesslerGameSettings,
) -> None:
    assert engine.settings is settings


def test_empty_asteroids_outputs(engine: TargetingEngine) -> None:
    ship = _make_ship_data(
        x=250.0,
        y=250.0,
        heading=45.0,
        bullets_remaining=50,
    )
    sa = _build_sa(ship_data=ship, asteroids=[])

    batch = engine.compute_kinematics(sa)
    assert batch.wrapped_distances.shape == (0,)
    assert batch.wrapped_bearings_degrees.shape == (0,)
    assert batch.closing_speeds.shape == (0,)
    assert batch.times_closest_point_of_approach.shape == (0,)
    assert batch.collision_eta.shape == (0,)
    assert batch.path_align_scores.shape == (0,)
    assert batch.lead_bearings_degrees.shape == (0,)
    assert batch.signed_lead_errors_degrees.shape == (0,)
    assert batch.aim_error_norm.shape == (0,)

    extra: dict[str, npt.NDArray[np.float64]] = {
        "custom_signal": np.empty(0, dtype=np.float64)
    }
    feature_map = engine.build_feature_map(
        sa,
        batch,
        extra_per_asteroid_signals=extra,
    )
    assert set(feature_map.keys()) == {
        "asteroid_danger_time_norm",
        "asteroid_closing_speed_norm",
        "asteroid_size_norm",
        "asteroid_path_align_norm",
        "asteroid_aim_error_norm",
        "asteroid_range_norm",
        "custom_signal",
    }
    for array in feature_map.values():
        assert array.shape == (0,)

    ship_context = engine.build_ship_context(sa)
    assert ship_context.asteroid_count_norm == pytest.approx(0.0)
    assert ship_context.ammo_ratio_norm == pytest.approx(0.5)

    threat_summary, target_summary, ship_features = engine.summarize(
        sa=sa,
        kinematics=batch,
        threat_scores=np.empty(0, dtype=np.float64),
        target_scores=np.empty(0, dtype=np.float64),
        ship_context=ship_context,
    )
    assert threat_summary == PrimaryThreatSummary(
        has_threat=False,
        threat_index=-1,
        max_threat=0.0,
        field_threat_norm=0.0,
        threat_bearing_signed=0.0,
        threat_danger_time_norm=0.0,
    )
    assert target_summary == PrimaryTargetSummary(
        has_target=False,
        target_index=-1,
        best_target_score=0.0,
        target_aim_error_norm=1.0,
        target_aim_align_unit=0.0,
        target_lead_error_signed=0.0,
        target_range_norm=1.0,
    )
    assert ship_features["max_threat"] == pytest.approx(0.0)
    assert ship_features["target_aim_error_norm"] == pytest.approx(1.0)
    assert ship_features["target_range_norm"] == pytest.approx(1.0)


def test_toroidal_wrapping_distance_and_bearing(
    engine: TargetingEngine,
) -> None:
    ship = _make_ship_data(x=50.0, y=400.0, heading=0.0)
    asteroid = _make_asteroid_data(x=950.0, y=400.0, vx=0.0, vy=0.0)
    sa = _build_sa(ship_data=ship, asteroids=[asteroid], map_size=(1000, 800))

    batch = engine.compute_kinematics(sa)
    assert batch.wrapped_distances.item(0) == pytest.approx(100.0)
    assert abs(batch.wrapped_bearings_degrees.item(0)) == pytest.approx(180.0)


def test_closing_speed_cpa_and_collision_eta(engine: TargetingEngine) -> None:
    ship = _make_ship_data(x=0.0, y=0.0, vx=0.0, vy=0.0, radius=10.0)
    approaching = _make_asteroid_data(
        x=200.0,
        y=0.0,
        vx=-100.0,
        vy=0.0,
        radius=10.0,
    )
    receding = _make_asteroid_data(
        x=0.0,
        y=100.0,
        vx=0.0,
        vy=50.0,
        radius=10.0,
    )

    sa = _build_sa(
        ship_data=ship,
        asteroids=[approaching, receding],
        map_size=(2000, 2000),
    )
    batch = engine.compute_kinematics(sa)

    assert batch.closing_speeds.item(0) == pytest.approx(100.0)
    assert batch.times_closest_point_of_approach.item(0) == pytest.approx(2.0)
    assert batch.collision_eta.item(0) == pytest.approx(2.0)

    assert batch.closing_speeds.item(1) == pytest.approx(-50.0)
    assert batch.times_closest_point_of_approach.item(1) == pytest.approx(0.0)
    assert math.isinf(batch.collision_eta.item(1))


def test_lead_bearing_and_signed_lead_error(engine: TargetingEngine) -> None:
    ship = _make_ship_data(x=0.0, y=0.0, vx=0.0, vy=0.0, heading=0.0)
    asteroid = _make_asteroid_data(x=400.0, y=0.0, vx=0.0, vy=300.0)
    sa = _build_sa(ship_data=ship, asteroids=[asteroid], map_size=(2000, 2000))

    batch = engine.compute_kinematics(sa)
    hit_time = math.sqrt(160_000.0 / 550_000.0)
    expected_lead_degrees = math.degrees(math.atan2(300.0 * hit_time, 400.0))

    assert batch.lead_bearings_degrees.item(0) == pytest.approx(
        expected_lead_degrees
    )
    assert batch.signed_lead_errors_degrees.item(0) == pytest.approx(
        expected_lead_degrees
    )
    assert batch.aim_error_norm.item(0) == pytest.approx(
        abs(expected_lead_degrees) / 180.0
    )


def test_build_feature_map_and_extra_signals(engine: TargetingEngine) -> None:
    ship = _make_ship_data(x=0.0, y=0.0, heading=0.0, radius=10.0)
    asteroid = _make_asteroid_data(
        x=200.0,
        y=0.0,
        vx=-100.0,
        vy=0.0,
        size=4,
        radius=10.0,
    )
    sa = _build_sa(ship_data=ship, asteroids=[asteroid], map_size=(1000, 0))
    batch = engine.compute_kinematics(sa)

    extra = {"custom_weight": np.array([0.85], dtype=np.float64)}
    features = engine.build_feature_map(
        sa,
        batch,
        extra_per_asteroid_signals=extra,
    )

    assert features["asteroid_danger_time_norm"].item(0) == pytest.approx(
        1.0 - (2.0 / 6.0)
    )
    assert features["asteroid_closing_speed_norm"].item(0) == pytest.approx(
        100.0 / 400.0
    )
    assert features["asteroid_size_norm"].item(0) == pytest.approx(1.0)
    assert features["asteroid_range_norm"].item(0) == pytest.approx(0.4)
    assert features["custom_weight"].item(0) == pytest.approx(0.85)


def test_build_ship_context_clamping_and_ammo_cap(
    engine: TargetingEngine,
) -> None:
    ship = _make_ship_data(
        x=500.0,
        y=500.0,
        speed=300.0,
        heading=0.0,
        bullets_remaining=1000,
    )
    asteroids = [
        _make_asteroid_data(x=100.0 + index * 10.0, y=100.0, size=4)
        for index in range(10)
    ]
    sa = _build_sa(ship_data=ship, asteroids=asteroids, map_size=(1000, 1000))

    context = engine.build_ship_context(sa)
    assert context.ship_speed_norm == pytest.approx(1.0)
    assert context.ship_turn_rate_norm == pytest.approx(0.0)
    assert context.ammo_ratio_norm == pytest.approx(1.0)
    assert context.asteroid_count_norm == pytest.approx(1.0)


def test_summarize_top_k_and_primary_summaries(
    engine: TargetingEngine,
) -> None:
    ship = _make_ship_data(x=0.0, y=0.0, heading=0.0, radius=10.0)
    asteroids = [
        _make_asteroid_data(x=300.0, y=0.0, vx=-100.0, vy=0.0, radius=10.0),
        _make_asteroid_data(x=0.0, y=300.0, vx=0.0, vy=-100.0, radius=10.0),
        _make_asteroid_data(x=-300.0, y=0.0, vx=100.0, vy=0.0, radius=10.0),
        _make_asteroid_data(x=0.0, y=-300.0, vx=0.0, vy=100.0, radius=10.0),
        _make_asteroid_data(x=400.0, y=400.0, vx=-50.0, vy=-50.0, radius=10.0),
        _make_asteroid_data(x=-400.0, y=-400.0, vx=50.0, vy=50.0, radius=10.0),
    ]
    sa = _build_sa(ship_data=ship, asteroids=asteroids, map_size=(1000, 1000))
    batch = engine.compute_kinematics(sa)
    context = engine.build_ship_context(sa)

    threat_scores = np.array(
        [0.9, 0.2, 0.8, 0.7, 0.6, 0.1],
        dtype=np.float64,
    )
    target_scores = np.array(
        [0.3, 0.95, 0.4, 0.5, 0.2, 0.1],
        dtype=np.float64,
    )

    threat_summary, target_summary, ship_features = engine.summarize(
        sa=sa,
        kinematics=batch,
        threat_scores=threat_scores,
        target_scores=target_scores,
        ship_context=context,
    )

    assert threat_summary.has_threat is True
    assert threat_summary.threat_index == 0
    assert threat_summary.max_threat == pytest.approx(0.9)
    assert threat_summary.field_threat_norm == pytest.approx(0.64)
    assert threat_summary.threat_bearing_signed == pytest.approx(0.0)

    assert target_summary.has_target is True
    assert target_summary.target_index == 1
    assert target_summary.best_target_score == pytest.approx(0.95)
    assert target_summary.target_aim_error_norm == pytest.approx(0.5)
    assert target_summary.target_aim_align_unit == pytest.approx(0.5)
    assert ship_features["target_aim_error_signed"] == pytest.approx(
        90.0 / 180.0
    )
    assert ship_features["max_threat"] == pytest.approx(0.9)
    assert ship_features["best_target_score"] == pytest.approx(0.95)


def test_workspace_capacity_growth_and_repeated_calls(
    engine: TargetingEngine,
) -> None:
    ship = _make_ship_data(x=500.0, y=500.0, heading=0.0, radius=10.0)
    asteroids = [
        _make_asteroid_data(
            x=100.0 + idx * 50.0,
            y=200.0,
            vx=-20.0 * (idx % 3),
            vy=10.0 * ((idx % 5) - 2),
            size=(idx % 4) + 1,
            radius=12.0,
        )
        for idx in range(12)
    ]
    sa_large = _build_sa(
        ship_data=ship,
        asteroids=asteroids,
        map_size=(1000, 1000),
    )
    batch_large = engine.compute_kinematics(sa_large)
    assert batch_large.wrapped_distances.shape == (12,)
    assert batch_large.aim_error_norm.shape == (12,)

    sa_small = _build_sa(
        ship_data=ship,
        asteroids=asteroids[:3],
        map_size=(1000, 1000),
    )
    batch_small = engine.compute_kinematics(sa_small)
    features_small = engine.build_feature_map(sa_small, batch_small)
    assert batch_small.wrapped_distances.shape == (3,)
    for array in features_small.values():
        assert array.shape == (3,)


def test_turn_rate_and_signed_bearing_errors_across_ticks(
    engine: TargetingEngine,
) -> None:
    sa = SituationalAwareness()
    ship_data_t_0 = _make_ship_data(x=0.0, y=0.0, heading=0.0)
    game_state_t_0 = _make_game_state(
        ship_data=ship_data_t_0,
        asteroids=[],
        map_size=(1000, 1000),
        time=1.0,
    )
    sa.update(ShipState(ship_data_t_0), game_state_t_0)
    assert engine.build_ship_context(sa).ship_turn_rate_norm == pytest.approx(
        0.0
    )

    ship_data_t_1 = _make_ship_data(x=0.0, y=0.0, heading=45.0)
    asteroid = _make_asteroid_data(x=0.0, y=200.0, vx=0.0, vy=0.0, radius=10.0)
    game_state_t_1 = _make_game_state(
        ship_data=ship_data_t_1,
        asteroids=[asteroid],
        map_size=(1000, 1000),
        time=1.5,
    )
    sa.update(ShipState(ship_data_t_1), game_state_t_1)

    context = engine.build_ship_context(sa)
    assert context.ship_turn_rate_norm == pytest.approx(0.5)

    batch = engine.compute_kinematics(sa)
    scores = np.array([0.8], dtype=np.float64)
    threat_summary, target_summary, ship_features = engine.summarize(
        sa=sa,
        kinematics=batch,
        threat_scores=scores,
        target_scores=scores,
        ship_context=context,
    )
    assert threat_summary.threat_bearing_signed == pytest.approx(0.25)
    assert target_summary.target_aim_error_norm == pytest.approx(45.0 / 180.0)
    assert ship_features["target_aim_error_signed"] == pytest.approx(0.25)


def test_stationary_lead_and_path_alignment_scores(
    engine: TargetingEngine,
) -> None:
    ship = _make_ship_data(
        x=0.0,
        y=0.0,
        vx=0.0,
        vy=0.0,
        heading=0.0,
        radius=10.0,
    )
    stationary = _make_asteroid_data(
        x=400.0,
        y=0.0,
        vx=0.0,
        vy=0.0,
        radius=10.0,
    )
    fleeing = _make_asteroid_data(
        x=200.0,
        y=0.0,
        vx=100.0,
        vy=0.0,
        radius=10.0,
    )

    sa = _build_sa(
        ship_data=ship,
        asteroids=[stationary, fleeing],
        map_size=(2000, 2000),
    )
    batch = engine.compute_kinematics(sa)

    assert batch.lead_bearings_degrees.item(0) == pytest.approx(0.0)
    assert batch.signed_lead_errors_degrees.item(0) == pytest.approx(0.0)
    assert batch.aim_error_norm.item(0) == pytest.approx(0.0)
    assert batch.path_align_scores.item(0) == pytest.approx(0.7)
    assert batch.path_align_scores.item(1) == pytest.approx(0.4)


def test_zero_map_size_and_score_clamping(engine: TargetingEngine) -> None:
    ship = _make_ship_data(x=0.0, y=0.0, heading=0.0, radius=10.0)
    asteroids = [
        _make_asteroid_data(x=100.0, y=0.0, vx=-50.0, vy=0.0, radius=10.0),
        _make_asteroid_data(x=0.0, y=150.0, vx=0.0, vy=-50.0, radius=10.0),
    ]
    sa = _build_sa(ship_data=ship, asteroids=asteroids, map_size=(0, 0))
    batch = engine.compute_kinematics(sa)
    features = engine.build_feature_map(sa, batch)
    context = engine.build_ship_context(sa)

    assert np.allclose(features["asteroid_range_norm"], [1.0, 1.0])

    threat_scores = np.array([1.75, -0.5], dtype=np.float64)
    target_scores = np.array([-0.25, 2.5], dtype=np.float64)

    threat_summary, target_summary, _ = engine.summarize(
        sa=sa,
        kinematics=batch,
        threat_scores=threat_scores,
        target_scores=target_scores,
        ship_context=context,
    )
    assert threat_summary.max_threat == pytest.approx(1.0)
    assert threat_summary.field_threat_norm == pytest.approx(0.625)
    assert target_summary.best_target_score == pytest.approx(1.0)
    assert target_summary.target_range_norm == pytest.approx(1.0)


@hypothesis_settings(max_examples=50)
@given(
    asteroid_count=st.integers(min_value=0, max_value=25),
    map_width=st.integers(min_value=100, max_value=3000),
    map_height=st.integers(min_value=100, max_value=3000),
    ship_x=st.floats(
        min_value=0.0,
        max_value=3000.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    ship_y=st.floats(
        min_value=0.0,
        max_value=3000.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    ship_vx=st.floats(
        min_value=-240.0,
        max_value=240.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    ship_vy=st.floats(
        min_value=-240.0,
        max_value=240.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    ship_heading=st.floats(
        min_value=-360.0,
        max_value=360.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    data=st.data(),
)
def test_property_kinematics_features_and_summaries_invariants(
    asteroid_count: int,
    map_width: int,
    map_height: int,
    ship_x: float,
    ship_y: float,
    ship_vx: float,
    ship_vy: float,
    ship_heading: float,
    data: st.DataObject,
) -> None:
    prop_settings = KesslerGameSettings(
        bullet_speed=800.0,
        max_asteroid_speed=400.0,
        max_ship_speed=240.0,
        max_turn_rate=180.0,
        max_tti_seconds=10.0,
        max_asteroid_count=10.0,
        max_ammo_ratio=2.0,
        min_asteroid_size=1,
        max_asteroid_size=4,
    )
    prop_engine = TargetingEngine(settings=prop_settings, initial_capacity=8)

    ship_speed = math.hypot(ship_vx, ship_vy)
    ship_data = _make_ship_data(
        x=ship_x % map_width,
        y=ship_y % map_height,
        vx=ship_vx,
        vy=ship_vy,
        speed=ship_speed,
        heading=ship_heading,
        radius=15.0,
        bullets_remaining=120,
    )

    position_x_strat = st.floats(
        min_value=0.0,
        max_value=float(map_width),
        allow_nan=False,
        allow_infinity=False,
    )
    position_y_strat = st.floats(
        min_value=0.0,
        max_value=float(map_height),
        allow_nan=False,
        allow_infinity=False,
    )
    velocity_strat = st.floats(
        min_value=-400.0,
        max_value=400.0,
        allow_nan=False,
        allow_infinity=False,
    )
    size_strat = st.integers(min_value=1, max_value=4)
    radius_strat = st.floats(
        min_value=5.0,
        max_value=60.0,
        allow_nan=False,
        allow_infinity=False,
    )

    asteroids = [
        _make_asteroid_data(
            x=data.draw(position_x_strat),
            y=data.draw(position_y_strat),
            vx=data.draw(velocity_strat),
            vy=data.draw(velocity_strat),
            size=data.draw(size_strat),
            radius=data.draw(radius_strat),
        )
        for _ in range(asteroid_count)
    ]

    sa = _build_sa(
        ship_data=ship_data,
        asteroids=asteroids,
        map_size=(map_width, map_height),
    )

    batch = prop_engine.compute_kinematics(sa)
    assert batch.wrapped_distances.shape == (asteroid_count,)
    assert np.all(np.isfinite(batch.wrapped_distances))
    assert np.all(batch.wrapped_distances >= 0.0)
    assert np.all(np.isfinite(batch.wrapped_bearings_degrees))
    assert np.all(np.isfinite(batch.closing_speeds))
    assert np.all(np.isfinite(batch.times_closest_point_of_approach))
    assert np.all(batch.times_closest_point_of_approach >= 0.0)
    assert np.all(
        np.isfinite(batch.collision_eta) | np.isposinf(batch.collision_eta)
    )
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

    features = prop_engine.build_feature_map(sa, batch)
    unit_keys = (
        "asteroid_danger_time_norm",
        "asteroid_size_norm",
        "asteroid_path_align_norm",
        "asteroid_aim_error_norm",
        "asteroid_range_norm",
    )
    for key in unit_keys:
        array = features[key]
        assert array.shape == (asteroid_count,)
        assert np.all(np.isfinite(array))
        assert np.all((array >= 0.0) & (array <= 1.0))

    closing_array = features["asteroid_closing_speed_norm"]
    assert closing_array.shape == (asteroid_count,)
    assert np.all(np.isfinite(closing_array))
    assert np.all((closing_array >= -1.0) & (closing_array <= 1.0))

    ship_context = prop_engine.build_ship_context(sa)
    assert -1.0 <= ship_context.ship_speed_norm <= 1.0
    assert -1.0 <= ship_context.ship_turn_rate_norm <= 1.0
    assert 0.0 <= ship_context.ammo_ratio_norm <= 1.0
    assert 0.0 <= ship_context.asteroid_count_norm <= 1.0

    score_strat = st.floats(
        min_value=-2.0,
        max_value=2.0,
        allow_nan=False,
        allow_infinity=False,
    )
    threat_scores = np.array(
        [data.draw(score_strat) for _ in range(asteroid_count)],
        dtype=np.float64,
    )
    target_scores = np.array(
        [data.draw(score_strat) for _ in range(asteroid_count)],
        dtype=np.float64,
    )

    threat_summary, target_summary, ship_features = prop_engine.summarize(
        sa=sa,
        kinematics=batch,
        threat_scores=threat_scores,
        target_scores=target_scores,
        ship_context=ship_context,
    )

    assert 0.0 <= threat_summary.max_threat <= 1.0
    assert 0.0 <= threat_summary.field_threat_norm <= 1.0
    assert -1.0 <= threat_summary.threat_bearing_signed <= 1.0
    assert 0.0 <= threat_summary.threat_danger_time_norm <= 1.0

    assert 0.0 <= target_summary.best_target_score <= 1.0
    assert 0.0 <= target_summary.target_aim_error_norm <= 1.0
    assert 0.0 <= target_summary.target_aim_align_unit <= 1.0
    assert -1.0 <= target_summary.target_lead_error_signed <= 1.0
    assert 0.0 <= target_summary.target_range_norm <= 1.0

    for value in ship_features.values():
        assert math.isfinite(value)

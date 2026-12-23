from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
)
from asian_asteroid_destroyers.dag_execution import (
    DagExecutionResult,
    FuzzyDagExecutor,
)
from asian_asteroid_destroyers.game_settings import KesslerGameSettings
from asian_asteroid_destroyers.sa import SituationalAwareness

if TYPE_CHECKING:
    import numpy.typing as npt
    from kesslergame.state_models import AsteroidDataList

    from asian_asteroid_destroyers.chromosomes import MFParam


def _make_ship_state(
    *,
    position: tuple[float, float] = (500.0, 400.0),
    velocity: tuple[float, float] = (0.0, 0.0),
    speed: float = 0.0,
    heading: float = 0.0,
    mass: float = 100.0,
    radius: float = 20.0,
    ship_id: int = 1,
    team: int = 1,
    is_respawning: bool = False,
    lives_remaining: int = 3,
    deaths: int = 0,
    bullets_remaining: int = 50,
    mines_remaining: int = 3,
    can_fire: bool = True,
    fire_cooldown: float = 0.0,
    fire_rate: float = 10.0,
    can_deploy_mine: bool = True,
    mine_cooldown: float = 0.0,
    mine_deploy_rate: float = 1.0,
    respawn_time_left: float = 0.0,
    respawn_time: float = 3.0,
    thrust_range: tuple[float, float] = (-480.0, 480.0),
    turn_rate_range: tuple[float, float] = (-180.0, 180.0),
    max_speed: float = 240.0,
    drag: float = 0.0,
) -> ShipState:
    return ShipState(
        [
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
    )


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


def _make_sa(
    *,
    asteroids: list[AsteroidDataList] | None = None,
    ship_state: ShipState | None = None,
    opponent_ships: list[ShipState] | None = None,
    map_size: tuple[int, int] = (1000, 800),
    time: float = 1.0,
    frame: int = 60,
    delta_time: float = 1.0 / 60.0,
) -> SituationalAwareness:
    active_ship = ship_state if ship_state is not None else _make_ship_state()
    ships = [active_ship.compact]
    if opponent_ships is not None:
        ships.extend(opponent.compact for opponent in opponent_ships)
    game_state = GameState(
        ships=ships,
        asteroids=list(asteroids) if asteroids is not None else [],
        bullets=[],
        mines=[],
        map_size=map_size,
        time_limit=120.0,
        time=time,
        frame=frame,
        delta_time=delta_time,
        frame_rate=60.0,
        random_asteroid_splits=False,
        competition_safe_mode=True,
    )
    sa = SituationalAwareness()
    sa.update(active_ship, game_state)
    return sa


def _always_firing_subsystem(
    *,
    inputs_count: int,
    coefficients: list[float],
    offset: float,
) -> SubsystemChromosome:
    pool: list[MFParam] = [
        MFParamTrapezoidal(
            left_base=-1000.0,
            left_peak=-900.0,
            right_peak=900.0,
            right_base=1000.0,
        )
    ]
    antecedents = [(index, 0) for index in range(inputs_count)]
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=pool,
        rules=[
            RuleGene(
                antecedents=antecedents,
                consequent_coefficients=coefficients,
                consequent_offset=offset,
                activation_gate=1.0,
            )
        ],
    )


def _narrow_window_subsystem(
    *,
    left: float,
    center: float,
    right: float,
    offset: float,
) -> SubsystemChromosome:
    pool: list[MFParam] = [
        MFParamTriangular(left=left, center=center, right=right)
    ]
    return SubsystemChromosome(
        inputs_count=1,
        membership_function_pool=pool,
        rules=[
            RuleGene(
                antecedents=[(0, 0)],
                consequent_coefficients=[0.0],
                consequent_offset=offset,
                activation_gate=1.0,
            )
        ],
    )


def _assert_finite_1d_f64(
    array: npt.NDArray[np.float64],
    expected_length: int,
) -> None:
    assert array.dtype == np.float64
    assert array.shape == (expected_length,)
    assert bool(np.all(np.isfinite(array)))


def test_executor_settings_and_empty_dag() -> None:
    settings = KesslerGameSettings(max_asteroid_count=50.0, max_ammo_ratio=4.0)
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=()),
        settings=settings,
    )
    assert executor.settings == settings

    sa = _make_sa(
        asteroids=[_make_asteroid_entry(position=(650.0, 400.0))],
        ship_state=_make_ship_state(
            position=(500.0, 400.0),
            bullets_remaining=100,
        ),
    )
    result = executor.execute(sa)

    assert isinstance(result, DagExecutionResult)
    assert result.ship_outputs == {}
    assert result.role_ship_outputs == {}
    assert result.per_asteroid_outputs == {}
    assert result.threat_summary.has_threat is True
    assert result.target_summary.has_target is True
    assert result.opponent_summary.has_opponent is False
    assert result.opponent_summary.opponent_threat_norm == 0.0
    assert result.opponent_summary.opponent_bearing_signed == 0.0
    assert result.opponent_summary.opponent_evade_turn_signed == 0.0
    assert result.opponent_summary.opponent_mine_hazard_norm == 0.0
    assert math.isclose(result.kinematics.wrapped_distances.item(0), 150.0)


def test_empty_asteroids_produces_empty_arrays_and_fallback_aggregations() -> (
    None
):
    per_asteroid_node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.8,
        ),
        fallback_default=0.25,
        role="threat",
    )
    ship_node = SubsystemNode(
        name="evolved_thrust_name",
        scope="ship",
        input_keys=("max_threat", "ammo_ratio_norm", "asteroid_threat__max"),
        subsystem=_always_firing_subsystem(
            inputs_count=3,
            coefficients=[0.5, 0.25, 1.0],
            offset=0.1,
        ),
        fallback_default=-0.4,
        role="thrust",
    )
    chromosome = ControllerChromosome(nodes=(per_asteroid_node, ship_node))
    executor = FuzzyDagExecutor(chromosome)

    result = executor.execute(_make_sa(asteroids=[]))

    assert result.threat_summary.has_threat is False
    assert result.threat_summary.threat_index == -1
    assert result.threat_summary.max_threat == 0.0
    assert result.target_summary.has_target is False
    assert result.target_summary.target_index == -1
    assert result.opponent_summary.has_opponent is False

    _assert_finite_1d_f64(result.per_asteroid_outputs["asteroid_threat"], 0)
    _assert_finite_1d_f64(result.kinematics.wrapped_distances, 0)

    expected_thrust = 0.1 + 0.5 * 0.0 + 0.25 * 1.0 + 1.0 * (-0.4)
    assert math.isclose(
        result.ship_outputs["evolved_thrust_name"],
        expected_thrust,
    )
    assert math.isclose(
        result.role_ship_outputs["thrust"],
        expected_thrust,
    )


def test_empty_asteroids_with_active_opponent_and_aggregation_fallbacks() -> (
    None
):
    threat_node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.8,
        ),
        fallback_default=0.25,
        role="threat",
    )
    ship_node = SubsystemNode(
        name="aggregation_fallback_ship",
        scope="ship",
        input_keys=(
            "opponent_threat_norm",
            "asteroid_threat__mean",
            "asteroid_threat__target",
            "asteroid_threat__threat",
        ),
        subsystem=_always_firing_subsystem(
            inputs_count=4,
            coefficients=[1.0, 2.0, 3.0, 4.0],
            offset=0.0,
        ),
        fallback_default=-0.5,
        role="thrust",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(threat_node, ship_node))
    )
    active_opponent = _make_ship_state(
        position=(550.0, 400.0),
        velocity=(-30.0, 0.0),
        ship_id=2,
        team=2,
        lives_remaining=2,
    )
    result = executor.execute(
        _make_sa(asteroids=[], opponent_ships=[active_opponent])
    )

    assert result.opponent_summary.has_opponent is True
    expected = 1.0 * result.opponent_summary.opponent_threat_norm + (
        2.0 + 3.0 + 4.0
    ) * (-0.5)
    assert math.isclose(
        result.ship_outputs["aggregation_fallback_ship"],
        expected,
    )
    assert math.isclose(result.role_ship_outputs["thrust"], expected)


def test_opponent_summary_defaults_when_absent_or_inactive() -> None:
    executor = FuzzyDagExecutor(ControllerChromosome(nodes=()))

    result_none = executor.execute(_make_sa(asteroids=[]))
    assert result_none.opponent_summary.has_opponent is False
    assert result_none.opponent_summary.opponent_threat_norm == 0.0
    assert result_none.opponent_summary.opponent_bearing_signed == 0.0
    assert result_none.opponent_summary.opponent_evade_turn_signed == 0.0
    assert result_none.opponent_summary.opponent_mine_hazard_norm == 0.0

    dead_opponent = _make_ship_state(
        position=(600.0, 400.0),
        ship_id=2,
        team=2,
        lives_remaining=0,
    )
    result_dead = executor.execute(
        _make_sa(asteroids=[], opponent_ships=[dead_opponent])
    )
    assert result_dead.opponent_summary.has_opponent is False
    assert result_dead.opponent_summary.opponent_threat_norm == 0.0
    assert result_dead.opponent_summary.opponent_bearing_signed == 0.0
    assert result_dead.opponent_summary.opponent_evade_turn_signed == 0.0
    assert result_dead.opponent_summary.opponent_mine_hazard_norm == 0.0


def test_ship_node_consumes_all_opponent_keys() -> None:
    opponent_ship_node = SubsystemNode(
        name="opponent_blender",
        scope="ship",
        input_keys=(
            "opponent_threat_norm",
            "opponent_bearing_signed",
            "opponent_evade_turn_signed",
            "opponent_mine_hazard_norm",
        ),
        subsystem=_always_firing_subsystem(
            inputs_count=4,
            coefficients=[1.0, 2.0, 3.0, 4.0],
            offset=0.5,
        ),
        role="turn_rate",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(opponent_ship_node,))
    )

    active_opponent = _make_ship_state(
        position=(580.0, 440.0),
        velocity=(-50.0, -25.0),
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    result = executor.execute(
        _make_sa(asteroids=[], opponent_ships=[active_opponent])
    )

    opponent = result.opponent_summary
    assert opponent.has_opponent is True
    expected = (
        0.5
        + 1.0 * opponent.opponent_threat_norm
        + 2.0 * opponent.opponent_bearing_signed
        + 3.0 * opponent.opponent_evade_turn_signed
        + 4.0 * opponent.opponent_mine_hazard_norm
    )
    assert math.isclose(result.ship_outputs["opponent_blender"], expected)
    assert math.isclose(result.role_ship_outputs["turn_rate"], expected)


def test_per_asteroid_node_consumes_opponent_keys_before_role_nodes() -> None:
    opponent_aware_asteroid = SubsystemNode(
        name="opponent_scaled_asteroid",
        scope="per_asteroid",
        input_keys=(
            "opponent_threat_norm",
            "opponent_bearing_signed",
            "opponent_evade_turn_signed",
            "opponent_mine_hazard_norm",
        ),
        subsystem=_always_firing_subsystem(
            inputs_count=4,
            coefficients=[1.0, 2.0, 3.0, 4.0],
            offset=0.25,
        ),
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(opponent_aware_asteroid,))
    )

    active_opponent = _make_ship_state(
        position=(550.0, 400.0),
        velocity=(-40.0, 0.0),
        ship_id=2,
        team=2,
        lives_remaining=2,
    )
    sa = _make_sa(
        asteroids=[
            _make_asteroid_entry(position=(650.0, 400.0)),
            _make_asteroid_entry(position=(750.0, 400.0)),
        ],
        opponent_ships=[active_opponent],
    )
    result = executor.execute(sa)

    opponent = result.opponent_summary
    assert opponent.has_opponent is True
    expected = (
        0.25
        + 1.0 * opponent.opponent_threat_norm
        + 2.0 * opponent.opponent_bearing_signed
        + 3.0 * opponent.opponent_evade_turn_signed
        + 4.0 * opponent.opponent_mine_hazard_norm
    )
    _assert_finite_1d_f64(
        result.per_asteroid_outputs["opponent_scaled_asteroid"],
        2,
    )
    assert np.allclose(
        result.per_asteroid_outputs["opponent_scaled_asteroid"],
        expected,
    )
    assert result.threat_summary.has_threat is True
    assert result.threat_summary.max_threat == 0.0
    assert result.target_summary.has_target is True
    assert result.target_summary.best_target_score == 0.0


def test_opponent_key_after_threat_role_node_preserves_role_scores() -> None:
    threat_node = SubsystemNode(
        name="raw_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.7,
        ),
        role="threat",
    )
    opponent_ship_node = SubsystemNode(
        name="opponent_reactor",
        scope="ship",
        input_keys=("opponent_threat_norm", "max_threat"),
        subsystem=_always_firing_subsystem(
            inputs_count=2,
            coefficients=[0.5, 1.0],
            offset=0.0,
        ),
        role="thrust",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(threat_node, opponent_ship_node))
    )

    active_opponent = _make_ship_state(
        position=(560.0, 400.0),
        velocity=(-20.0, 0.0),
        ship_id=2,
        team=2,
        lives_remaining=1,
    )
    sa = _make_sa(
        asteroids=[_make_asteroid_entry(position=(650.0, 400.0))],
        opponent_ships=[active_opponent],
    )
    result = executor.execute(sa)

    assert math.isclose(result.threat_summary.max_threat, 0.7)
    assert result.opponent_summary.has_opponent is True
    expected = 0.5 * result.opponent_summary.opponent_threat_norm + 1.0 * 0.7
    assert math.isclose(result.ship_outputs["opponent_reactor"], expected)
    assert math.isclose(result.role_ship_outputs["thrust"], expected)


def test_opponent_lifecycle_across_ticks_no_stale_values() -> None:
    opponent_ship_node = SubsystemNode(
        name="opponent_threat_reader",
        scope="ship",
        input_keys=("opponent_threat_norm", "opponent_mine_hazard_norm"),
        subsystem=_always_firing_subsystem(
            inputs_count=2,
            coefficients=[1.0, 1.0],
            offset=0.0,
        ),
        role="mine",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(opponent_ship_node,))
    )

    result_1 = executor.execute(_make_sa(asteroids=[], time=1.0, frame=60))
    assert result_1.opponent_summary.has_opponent is False
    assert math.isclose(result_1.ship_outputs["opponent_threat_reader"], 0.0)

    active_opponent = _make_ship_state(
        position=(540.0, 400.0),
        velocity=(-50.0, 0.0),
        ship_id=2,
        team=2,
        lives_remaining=3,
    )
    result_2 = executor.execute(
        _make_sa(
            asteroids=[],
            opponent_ships=[active_opponent],
            time=2.0,
            frame=120,
        )
    )
    assert result_2.opponent_summary.has_opponent is True
    assert result_2.opponent_summary.opponent_threat_norm > 0.0
    assert result_2.opponent_summary.opponent_mine_hazard_norm > 0.0
    assert result_2.ship_outputs["opponent_threat_reader"] > 0.0

    dead_opponent = _make_ship_state(
        position=(540.0, 400.0),
        velocity=(-50.0, 0.0),
        ship_id=2,
        team=2,
        lives_remaining=0,
    )
    result_3 = executor.execute(
        _make_sa(
            asteroids=[],
            opponent_ships=[dead_opponent],
            time=3.0,
            frame=180,
        )
    )
    assert result_3.opponent_summary.has_opponent is False
    assert result_3.opponent_summary.opponent_threat_norm == 0.0
    assert result_3.opponent_summary.opponent_mine_hazard_norm == 0.0
    assert math.isclose(result_3.ship_outputs["opponent_threat_reader"], 0.0)

    assert result_2.ship_outputs is result_1.ship_outputs
    assert result_3.ship_outputs is result_1.ship_outputs
    assert result_3.role_ship_outputs is result_1.role_ship_outputs


def test_fallback_default_used_when_no_rules_fire() -> None:
    per_asteroid_node = SubsystemNode(
        name="asteroid_target",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_narrow_window_subsystem(
            left=0.90,
            center=0.95,
            right=0.99,
            offset=1.0,
        ),
        fallback_default=0.125,
        role="target",
    )
    ship_node = SubsystemNode(
        name="turn_command",
        scope="ship",
        input_keys=("best_target_score",),
        subsystem=_narrow_window_subsystem(
            left=0.80,
            center=0.85,
            right=0.90,
            offset=1.0,
        ),
        fallback_default=-0.25,
        role="turn_rate",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(per_asteroid_node, ship_node))
    )

    sa = _make_sa(
        asteroids=[_make_asteroid_entry(position=(505.0, 400.0))],
        ship_state=_make_ship_state(position=(500.0, 400.0)),
    )
    result = executor.execute(sa)

    _assert_finite_1d_f64(result.per_asteroid_outputs["asteroid_target"], 1)
    assert math.isclose(
        result.per_asteroid_outputs["asteroid_target"].item(0),
        0.125,
    )
    assert math.isclose(result.ship_outputs["turn_command"], -0.25)
    assert math.isclose(result.role_ship_outputs["turn_rate"], -0.25)


def test_zero_input_nodes_in_both_scopes() -> None:
    zero_input_asteroid = SubsystemNode(
        name="constant_asteroid_score",
        scope="per_asteroid",
        input_keys=(),
        subsystem=_always_firing_subsystem(
            inputs_count=0,
            coefficients=[],
            offset=0.6,
        ),
        role="threat",
    )
    zero_input_ship = SubsystemNode(
        name="constant_fire_node",
        scope="ship",
        input_keys=(),
        subsystem=_always_firing_subsystem(
            inputs_count=0,
            coefficients=[],
            offset=0.85,
        ),
        role="fire",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(zero_input_asteroid, zero_input_ship))
    )
    sa = _make_sa(
        asteroids=[
            _make_asteroid_entry(position=(600.0, 400.0)),
            _make_asteroid_entry(position=(700.0, 400.0)),
        ]
    )
    result = executor.execute(sa)

    _assert_finite_1d_f64(
        result.per_asteroid_outputs["constant_asteroid_score"],
        2,
    )
    assert np.allclose(
        result.per_asteroid_outputs["constant_asteroid_score"],
        0.6,
    )
    assert math.isclose(result.ship_outputs["constant_fire_node"], 0.85)
    assert math.isclose(result.role_ship_outputs["fire"], 0.85)


def test_dag_chaining_roles_aggregations_and_cross_scope_inputs() -> None:
    threat_node = SubsystemNode(
        name="threat_score",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.9,
        ),
        role="threat",
    )
    combined_asteroid_node = SubsystemNode(
        name="adjusted_score",
        scope="per_asteroid",
        input_keys=("threat_score", "ammo_ratio_norm"),
        subsystem=_always_firing_subsystem(
            inputs_count=2,
            coefficients=[1.0, 0.2],
            offset=0.0,
        ),
        role="target",
    )
    base_ship_node = SubsystemNode(
        name="base_urgency",
        scope="ship",
        input_keys=("max_threat", "threat_score__mean"),
        subsystem=_always_firing_subsystem(
            inputs_count=2,
            coefficients=[0.5, 0.0],
            offset=0.05,
        ),
    )
    mine_ship_node = SubsystemNode(
        name="custom_mine_node",
        scope="ship",
        input_keys=(
            "base_urgency",
            "best_target_score",
            "adjusted_score__target",
            "threat_score__threat",
        ),
        subsystem=_always_firing_subsystem(
            inputs_count=4,
            coefficients=[1.0, 0.1, 0.0, 0.0],
            offset=0.0,
        ),
        role="mine",
    )

    chromosome = ControllerChromosome(
        nodes=(
            threat_node,
            combined_asteroid_node,
            base_ship_node,
            mine_ship_node,
        )
    )
    executor = FuzzyDagExecutor(chromosome)

    sa = _make_sa(
        asteroids=[
            _make_asteroid_entry(position=(600.0, 400.0)),
            _make_asteroid_entry(position=(700.0, 400.0)),
        ],
        ship_state=_make_ship_state(bullets_remaining=50),
    )
    result = executor.execute(sa)

    _assert_finite_1d_f64(result.per_asteroid_outputs["threat_score"], 2)
    _assert_finite_1d_f64(result.per_asteroid_outputs["adjusted_score"], 2)
    assert np.allclose(result.per_asteroid_outputs["threat_score"], 0.9)
    assert np.allclose(result.per_asteroid_outputs["adjusted_score"], 1.1)

    assert math.isclose(result.ship_outputs["base_urgency"], 0.50)
    assert math.isclose(result.ship_outputs["custom_mine_node"], 0.60)
    assert math.isclose(result.role_ship_outputs["mine"], 0.60)


def test_ship_node_bare_per_asteroid_key_defaults_to_max_aggregation() -> None:
    asteroid_scores = SubsystemNode(
        name="asteroid_value",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=SubsystemChromosome(
            inputs_count=1,
            membership_function_pool=[
                MFParamTrapezoidal(
                    left_base=-1000.0,
                    left_peak=-900.0,
                    right_peak=900.0,
                    right_base=1000.0,
                )
            ],
            rules=[
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[1.0],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                )
            ],
        ),
    )
    ship_node = SubsystemNode(
        name="max_value_reader",
        scope="ship",
        input_keys=("asteroid_value",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[1.0],
            offset=0.0,
        ),
    )

    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(asteroid_scores, ship_node))
    )
    sa = _make_sa(
        asteroids=[
            _make_asteroid_entry(position=(600.0, 400.0)),
            _make_asteroid_entry(position=(950.0, 400.0)),
        ],
        ship_state=_make_ship_state(position=(500.0, 400.0)),
        map_size=(1000, 800),
    )
    result = executor.execute(sa)

    expected_max = float(np.max(result.per_asteroid_outputs["asteroid_value"]))
    assert math.isclose(result.ship_outputs["max_value_reader"], expected_max)


def test_later_role_node_overwrites_active_threat_and_target_scores() -> None:
    first_threat = SubsystemNode(
        name="threat_initial",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.2,
        ),
        role="threat",
    )
    second_threat = SubsystemNode(
        name="threat_refined",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.75,
        ),
        role="threat",
    )
    first_target = SubsystemNode(
        name="target_initial",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.1,
        ),
        role="target",
    )
    second_target = SubsystemNode(
        name="target_refined",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.65,
        ),
        role="target",
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(
            nodes=(first_threat, second_threat, first_target, second_target)
        )
    )
    sa = _make_sa(asteroids=[_make_asteroid_entry(position=(650.0, 400.0))])
    result = executor.execute(sa)

    assert math.isclose(result.threat_summary.max_threat, 0.75)
    assert math.isclose(result.target_summary.best_target_score, 0.65)


def test_per_asteroid_node_can_consume_summary_and_ship_node_outputs() -> None:
    initial_threat = SubsystemNode(
        name="raw_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.4,
        ),
        role="threat",
    )
    summary_aware_asteroid = SubsystemNode(
        name="threat_scaled_by_summary",
        scope="per_asteroid",
        input_keys=("max_threat",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.5],
            offset=0.1,
        ),
    )
    speed_ship_node = SubsystemNode(
        name="speed_factor",
        scope="ship",
        input_keys=("ship_speed_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.4],
            offset=0.0,
        ),
    )
    ship_fed_asteroid = SubsystemNode(
        name="asteroid_with_ship_signal",
        scope="per_asteroid",
        input_keys=("speed_factor",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[2.0],
            offset=0.05,
        ),
    )

    executor = FuzzyDagExecutor(
        ControllerChromosome(
            nodes=(
                initial_threat,
                summary_aware_asteroid,
                speed_ship_node,
                ship_fed_asteroid,
            )
        )
    )
    sa = _make_sa(
        asteroids=[_make_asteroid_entry(position=(650.0, 400.0))],
        ship_state=_make_ship_state(speed=120.0),
    )
    result = executor.execute(sa)

    assert np.allclose(
        result.per_asteroid_outputs["threat_scaled_by_summary"],
        0.3,
    )
    assert math.isclose(result.ship_outputs["speed_factor"], 0.2)
    assert np.allclose(
        result.per_asteroid_outputs["asteroid_with_ship_signal"],
        0.45,
    )


@pytest.mark.parametrize(
    "bad_input_keys",
    [
        ("asteroid_range_norm",),
        ("nonexistent_key",),
        ("opponent_threat",),
    ],
)
def test_ship_node_rejects_per_asteroid_or_unknown_input_keys(
    bad_input_keys: tuple[str, ...],
) -> None:
    bad_ship_node = SubsystemNode(
        name="invalid_ship_node",
        scope="ship",
        input_keys=bad_input_keys,
        subsystem=_always_firing_subsystem(
            inputs_count=len(bad_input_keys),
            coefficients=[0.0] * len(bad_input_keys),
            offset=0.0,
        ),
    )

    with pytest.raises(KeyError):
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(bad_ship_node,))
        )
        sa = _make_sa(
            asteroids=[_make_asteroid_entry(position=(600.0, 400.0))]
        )
        _ = executor.execute(sa)


def test_ship_node_rejects_unsupported_aggregation_suffix() -> None:
    asteroid_node = SubsystemNode(
        name="threat_score",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.5,
        ),
        role="threat",
    )
    bad_ship_node = SubsystemNode(
        name="bad_aggregation_ship_node",
        scope="ship",
        input_keys=("threat_score__median",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.0,
        ),
    )
    sa = _make_sa(asteroids=[_make_asteroid_entry(position=(600.0, 400.0))])

    with pytest.raises(KeyError):
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(asteroid_node, bad_ship_node))
        )
        _ = executor.execute(sa)


@pytest.mark.parametrize(
    "bad_key",
    ["unknown_feature_key", "unknown_summary_key", "opponent_threat"],
)
def test_per_asteroid_node_rejects_unknown_input_key(bad_key: str) -> None:
    bad_asteroid_node = SubsystemNode(
        name="invalid_asteroid_node",
        scope="per_asteroid",
        input_keys=(bad_key,),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.0,
        ),
    )
    executor = FuzzyDagExecutor(
        ControllerChromosome(nodes=(bad_asteroid_node,))
    )
    sa = _make_sa(asteroids=[_make_asteroid_entry(position=(600.0, 400.0))])

    with pytest.raises(KeyError):
        _ = executor.execute(sa)


def test_output_containers_are_reused_across_executions() -> None:
    node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.0],
            offset=0.5,
        ),
        role="threat",
    )
    ship_node = SubsystemNode(
        name="thrust_command",
        scope="ship",
        input_keys=("max_threat",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[1.0],
            offset=0.0,
        ),
        role="thrust",
    )
    executor = FuzzyDagExecutor(ControllerChromosome(nodes=(node, ship_node)))

    sa_empty = _make_sa(asteroids=[])
    result_empty = executor.execute(sa_empty)
    assert set(result_empty.per_asteroid_outputs) == {"asteroid_threat"}
    _assert_finite_1d_f64(
        result_empty.per_asteroid_outputs["asteroid_threat"],
        0,
    )

    sa_1 = _make_sa(asteroids=[_make_asteroid_entry(position=(600.0, 400.0))])
    result_1 = executor.execute(sa_1)
    assert result_1.per_asteroid_outputs is result_empty.per_asteroid_outputs
    assert result_1.ship_outputs is result_empty.ship_outputs
    assert result_1.role_ship_outputs is result_empty.role_ship_outputs
    _assert_finite_1d_f64(result_1.per_asteroid_outputs["asteroid_threat"], 1)
    assert np.allclose(result_1.per_asteroid_outputs["asteroid_threat"], 0.5)

    sa_empty_2 = _make_sa(asteroids=[])
    result_empty_2 = executor.execute(sa_empty_2)
    assert result_empty_2.per_asteroid_outputs is result_1.per_asteroid_outputs
    assert result_empty_2.ship_outputs is result_1.ship_outputs
    assert result_empty_2.role_ship_outputs is result_1.role_ship_outputs
    assert set(result_empty_2.per_asteroid_outputs) == {"asteroid_threat"}
    _assert_finite_1d_f64(
        result_empty_2.per_asteroid_outputs["asteroid_threat"],
        0,
    )


@pytest.mark.parametrize("asteroid_counts", [[0, 1, 8, 2, 0, 12]])
def test_buffer_growth_shrink_and_empty_cycles_across_ticks(
    asteroid_counts: list[int],
) -> None:
    node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=("asteroid_range_norm",),
        subsystem=_always_firing_subsystem(
            inputs_count=1,
            coefficients=[0.25],
            offset=0.2,
        ),
        role="threat",
    )
    executor = FuzzyDagExecutor(ControllerChromosome(nodes=(node,)))

    for tick_index, count in enumerate(asteroid_counts):
        asteroids = [
            _make_asteroid_entry(
                position=(100.0 + index * 35.0, 150.0 + index * 20.0),
                velocity=(10.0, -5.0),
                size=(index % 4) + 1,
            )
            for index in range(count)
        ]
        sa = _make_sa(
            asteroids=asteroids,
            time=float(tick_index) * 0.5,
            frame=tick_index * 30,
        )
        result = executor.execute(sa)

        _assert_finite_1d_f64(
            result.per_asteroid_outputs["asteroid_threat"],
            count,
        )

        if count == 0:
            assert result.threat_summary.has_threat is False
            assert result.target_summary.has_target is False
        else:
            assert result.threat_summary.has_threat is True
            assert result.target_summary.has_target is True
            assert 0 <= result.threat_summary.threat_index < count
            assert 0 <= result.target_summary.target_index < count

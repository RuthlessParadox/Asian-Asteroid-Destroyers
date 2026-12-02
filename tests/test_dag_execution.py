from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from kesslergame.state_models import GameState, ShipState

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    get_default_controller_template,
)
from asian_asteroid_destroyers.dag_execution import (
    CompiledDagNode,
    DagExecutionResult,
    FuzzyDagExecutor,
)
from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine
from asian_asteroid_destroyers.game_settings import (
    DEFAULT_GAME_SETTINGS,
    KesslerGameSettings,
)
from asian_asteroid_destroyers.sa import SituationalAwareness

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.chromosomes import NodeRole


_ShipList = list[float | int | bool]
_AsteroidList = list[float | int]

_COORDINATE = st.floats(
    min_value=0.0,
    max_value=2000.0,
    allow_nan=False,
    allow_infinity=False,
)
_VELOCITY = st.floats(
    min_value=-350.0,
    max_value=350.0,
    allow_nan=False,
    allow_infinity=False,
)
_HEADING = st.floats(
    min_value=-360.0,
    max_value=360.0,
    allow_nan=False,
    allow_infinity=False,
)
_RADIUS = st.floats(
    min_value=1.0,
    max_value=75.0,
    allow_nan=False,
    allow_infinity=False,
)
_ASTEROID_SIZE = st.integers(min_value=1, max_value=4)


def _make_ship_data(
    *,
    x: float = 500.0,
    y: float = 500.0,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    heading: float = 0.0,
    mass: float = 100.0,
    radius: float = 20.0,
    ship_id: int = 1,
    team: int = 1,
    is_respawning: bool = False,
    lives_remaining: int = 3,
    deaths: int = 0,
    bullets_remaining: int = 100,
    mines_remaining: int = 5,
    can_fire: bool = True,
    fire_cooldown: float = 0.0,
    fire_rate: float = 10.0,
    can_deploy_mine: bool = True,
    mine_cooldown: float = 0.0,
    mine_deploy_rate: float = 2.0,
    respawn_time_left: float = 0.0,
    respawn_time: float = 3.0,
    thrust_min: float = -200.0,
    thrust_max: float = 200.0,
    turn_rate_min: float = -180.0,
    turn_rate_max: float = 180.0,
    max_speed: float = 400.0,
    drag: float = 0.1,
) -> _ShipList:
    return [
        x,
        y,
        vx,
        vy,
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
        thrust_min,
        thrust_max,
        turn_rate_min,
        turn_rate_max,
        max_speed,
        drag,
    ]


def _make_asteroid_data(
    x: float,
    y: float,
    vx: float,
    vy: float,
    size: int,
    radius: float,
    mass: float = 50.0,
) -> _AsteroidList:
    return [x, y, vx, vy, size, mass, radius]


def _build_sa(
    *,
    ship_data: _ShipList | None = None,
    asteroids_data: list[_AsteroidList] | None = None,
    map_size: tuple[int, int] = (1000, 1000),
    time: float = 1.0,
    frame: int = 30,
) -> SituationalAwareness:
    active_ship = (
        ship_data if ship_data is not None else _make_ship_data(ship_id=1)
    )
    game_state = GameState(
        ships=[active_ship],
        asteroids=asteroids_data if asteroids_data is not None else [],
        bullets=[],
        mines=[],
        map_size=map_size,
        time_limit=180.0,
        time=time,
        frame=frame,
        delta_time=1.0 / 30.0,
        frame_rate=30.0,
        random_asteroid_splits=False,
        competition_safe_mode=True,
    )
    sa = SituationalAwareness()
    sa.update(ShipState(active_ship), game_state)
    return sa


def _make_wide_pool_subsystem(
    *,
    inputs_count: int,
    coefficients: list[float],
    offset: float,
    gate: float = 1.0,
) -> SubsystemChromosome:
    assert len(coefficients) == inputs_count
    antecedents: Sequence[tuple[int, int]] = [
        (index, 0) for index in range(inputs_count)
    ]
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=[
            MFParamTrapezoidal(-100.0, -50.0, 50.0, 100.0),
        ],
        rules=[
            RuleGene(
                antecedents=list(antecedents),
                consequent_coefficients=coefficients,
                consequent_offset=offset,
                activation_gate=gate,
            )
        ],
    )


def _make_per_asteroid_node(
    name: str,
    input_keys: tuple[str, ...],
    coefficients: list[float],
    offset: float,
    *,
    fallback_default: float = 0.0,
    role: NodeRole | None = None,
) -> SubsystemNode:
    return SubsystemNode(
        name=name,
        scope="per_asteroid",
        input_keys=input_keys,
        subsystem=_make_wide_pool_subsystem(
            inputs_count=len(input_keys),
            coefficients=coefficients,
            offset=offset,
        ),
        fallback_default=fallback_default,
        role=role,
    )


def _make_ship_node(
    name: str,
    input_keys: tuple[str, ...],
    coefficients: list[float],
    offset: float,
    *,
    fallback_default: float = 0.0,
    role: NodeRole | None = None,
) -> SubsystemNode:
    return SubsystemNode(
        name=name,
        scope="ship",
        input_keys=input_keys,
        subsystem=_make_wide_pool_subsystem(
            inputs_count=len(input_keys),
            coefficients=coefficients,
            offset=offset,
        ),
        fallback_default=fallback_default,
        role=role,
    )


@pytest.fixture
def empty_sa() -> SituationalAwareness:
    return _build_sa(asteroids_data=[])


@pytest.fixture
def three_asteroid_sa() -> SituationalAwareness:
    ship = _make_ship_data(
        x=500.0,
        y=500.0,
        vx=0.0,
        vy=0.0,
        speed=0.0,
        heading=0.0,
        radius=15.0,
        ship_id=1,
    )
    asteroids = [
        _make_asteroid_data(600.0, 500.0, 0.0, 0.0, size=1, radius=10.0),
        _make_asteroid_data(500.0, 620.0, 0.0, -60.0, size=3, radius=20.0),
        _make_asteroid_data(950.0, 500.0, 0.0, 0.0, size=2, radius=15.0),
    ]
    return _build_sa(
        ship_data=ship,
        asteroids_data=asteroids,
        map_size=(1000, 1000),
    )


class TestFuzzyDagExecutorConstruction:
    def test_default_and_custom_settings(self) -> None:
        chromosome = get_default_controller_template()
        default_executor = FuzzyDagExecutor(chromosome)
        assert default_executor.settings is DEFAULT_GAME_SETTINGS

        custom = KesslerGameSettings(
            max_thrust=500.0,
            max_turn_rate=120.0,
            max_tti_seconds=8.0,
        )
        custom_executor = FuzzyDagExecutor(chromosome, settings=custom)
        assert custom_executor.settings == custom
        assert custom_executor.settings.max_thrust == pytest.approx(500.0)

    def test_compiled_dag_node_named_tuple_contract(self) -> None:
        chromosome = get_default_controller_template()
        first_node = chromosome.nodes[0]
        engine = TSKInferenceEngine(
            rules_count=0,
            inputs_count=0,
            antecedent_map=np.empty((0, 0), dtype=np.intp),
            membership_function_types=np.empty(0, dtype=np.int8),
            membership_function_params=np.empty((0, 4), dtype=np.float64),
            coefficients=np.empty((0, 0), dtype=np.float64),
            offsets=np.empty(0, dtype=np.float64),
            activation_masks=np.empty(0, dtype=np.float64),
        )
        compiled = CompiledDagNode(node=first_node, engine=engine)
        assert compiled.node == first_node
        assert compiled.engine is engine


class TestFuzzyDagExecutorEmptyAsteroids:
    def test_empty_sa_returns_empty_arrays_and_default_summaries(
        self,
        empty_sa: SituationalAwareness,
    ) -> None:
        threat_node = _make_per_asteroid_node(
            name="asteroid_threat",
            input_keys=("asteroid_size_norm",),
            coefficients=[0.5],
            offset=0.2,
            fallback_default=-1.0,
        )
        ship_node = _make_ship_node(
            name="fire_desirability",
            input_keys=("max_threat", "target_range_norm"),
            coefficients=[0.2, 0.3],
            offset=0.1,
        )
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(threat_node, ship_node)),
        )

        result = executor.execute(empty_sa)
        assert isinstance(result, DagExecutionResult)
        assert result.kinematics.wrapped_distances.shape == (0,)

        scores = result.per_asteroid_outputs["asteroid_threat"]
        assert scores.shape == (0,)
        assert scores.dtype == np.float64

        assert result.threat_summary.has_threat is False
        assert result.threat_summary.threat_index == -1
        assert result.threat_summary.max_threat == pytest.approx(0.0)
        assert result.target_summary.has_target is False
        assert result.target_summary.target_index == -1
        assert result.target_summary.target_range_norm == pytest.approx(1.0)

        assert result.ship_outputs["fire_desirability"] == pytest.approx(0.4)


class TestFuzzyDagExecutorMultiAsteroid:
    def test_per_asteroid_batch_evaluation_and_threat_target_aggregation(
        self,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        threat_node = _make_per_asteroid_node(
            name="asteroid_threat",
            input_keys=("asteroid_size_norm",),
            coefficients=[1.0],
            offset=0.5,
            role="threat",
        )
        max_wrapped = 0.5 * math.hypot(1000.0, 1000.0)
        expected_ranges = [
            min(100.0 / max_wrapped, 1.0),
            min(120.0 / max_wrapped, 1.0),
            min(450.0 / max_wrapped, 1.0),
        ]
        target_node = _make_per_asteroid_node(
            name="asteroid_target",
            input_keys=("asteroid_range_norm",),
            coefficients=[-1.0],
            offset=1.0,
            role="target",
        )
        ship_summary_node = _make_ship_node(
            name="summary_probe",
            input_keys=("max_threat", "best_target_score"),
            coefficients=[0.5, 0.5],
            offset=0.0,
        )

        executor = FuzzyDagExecutor(
            ControllerChromosome(
                nodes=(threat_node, target_node, ship_summary_node),
            )
        )
        result = executor.execute(three_asteroid_sa)

        threat_array = result.per_asteroid_outputs["asteroid_threat"]
        target_array = result.per_asteroid_outputs["asteroid_target"]
        assert threat_array.shape == (3,)
        assert target_array.shape == (3,)

        assert threat_array == pytest.approx([0.5, 1.0, 0.5])
        expected_targets = [
            1.0 - expected_range for expected_range in expected_ranges
        ]
        assert target_array == pytest.approx(expected_targets)

        assert result.threat_summary.has_threat is True
        assert result.threat_summary.threat_index == 1
        assert result.threat_summary.max_threat == pytest.approx(1.0)
        assert result.threat_summary.field_threat_norm == pytest.approx(
            2.0 / 3.0
        )

        assert result.target_summary.has_target is True
        assert result.target_summary.target_index == 0
        assert result.target_summary.best_target_score == pytest.approx(
            expected_targets[0]
        )
        assert result.target_summary.target_range_norm == pytest.approx(
            expected_ranges[0]
        )

        assert result.ship_outputs["summary_probe"] == pytest.approx(
            0.5 * (1.0 + expected_targets[0])
        )

    def test_broadcasts_ship_outputs_and_ship_features_to_per_asteroid_nodes(
        self,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        ship_pre = _make_ship_node(
            name="ship_bias",
            input_keys=("ammo_ratio_norm",),
            coefficients=[0.0],
            offset=0.25,
        )
        downstream_per_asteroid = _make_per_asteroid_node(
            name="combined_asteroid_score",
            input_keys=(
                "asteroid_size_norm",
                "ship_bias",
                "max_threat",
            ),
            coefficients=[0.0, 1.0, 1.0],
            offset=0.0,
        )
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(ship_pre, downstream_per_asteroid)),
        )

        result = executor.execute(three_asteroid_sa)
        combined = result.per_asteroid_outputs["combined_asteroid_score"]
        assert combined.shape == (3,)
        assert combined == pytest.approx([0.25, 0.25, 0.25])

    def test_ship_node_updates_broadcast_cache_when_redefined(
        self,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        ship_v_1 = _make_ship_node(
            name="shared_scalar",
            input_keys=("ammo_ratio_norm",),
            coefficients=[0.0],
            offset=0.2,
        )
        per_asteroid_using_v_1 = _make_per_asteroid_node(
            name="node_from_v_1",
            input_keys=("shared_scalar",),
            coefficients=[1.0],
            offset=0.0,
        )
        ship_v_2 = _make_ship_node(
            name="shared_scalar",
            input_keys=("ammo_ratio_norm",),
            coefficients=[0.0],
            offset=0.8,
        )
        per_asteroid_using_v_2 = _make_per_asteroid_node(
            name="node_from_v_2",
            input_keys=("shared_scalar",),
            coefficients=[1.0],
            offset=0.0,
        )

        executor = FuzzyDagExecutor(
            ControllerChromosome(
                nodes=(
                    ship_v_1,
                    per_asteroid_using_v_1,
                    ship_v_2,
                    per_asteroid_using_v_2,
                )
            )
        )
        result = executor.execute(three_asteroid_sa)

        assert result.ship_outputs["shared_scalar"] == pytest.approx(0.8)
        assert result.per_asteroid_outputs["node_from_v_1"] == pytest.approx(
            [0.2, 0.2, 0.2]
        )
        assert result.per_asteroid_outputs["node_from_v_2"] == pytest.approx(
            [0.8, 0.8, 0.8]
        )

    def test_ship_node_chaining_across_stages(
        self,
        empty_sa: SituationalAwareness,
    ) -> None:
        stage_one = SubsystemNode(
            name="stage_one",
            scope="ship",
            input_keys=("ammo_ratio_norm",),
            subsystem=SubsystemChromosome(
                inputs_count=1,
                membership_function_pool=[
                    MFParamTriangular(-1.0, 0.0, 2.0),
                ],
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[0.0],
                        consequent_offset=0.4,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        stage_two = SubsystemNode(
            name="stage_two",
            scope="ship",
            input_keys=("stage_one",),
            subsystem=SubsystemChromosome(
                inputs_count=1,
                membership_function_pool=[
                    MFParamTriangular(-1.0, 0.4, 2.0),
                ],
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[2.0],
                        consequent_offset=0.1,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(stage_one, stage_two)),
        )

        result = executor.execute(empty_sa)

        assert result.ship_outputs["stage_one"] == pytest.approx(0.4)
        assert result.ship_outputs["stage_two"] == pytest.approx(0.9)


class TestFuzzyDagExecutorErrorsAndTemplate:
    def test_unknown_per_asteroid_input_key_raises_key_error(
        self,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        bad_node = _make_per_asteroid_node(
            name="bad_asteroid_node",
            input_keys=("unknown_per_asteroid_key",),
            coefficients=[1.0],
            offset=0.0,
        )
        executor = FuzzyDagExecutor(ControllerChromosome(nodes=(bad_node,)))

        with pytest.raises(KeyError, match="unknown_per_asteroid_key"):
            executor.execute(three_asteroid_sa)

    def test_unknown_ship_input_key_raises_key_error(
        self,
        empty_sa: SituationalAwareness,
    ) -> None:
        bad_node = _make_ship_node(
            name="bad_ship_node",
            input_keys=("unknown_ship_key",),
            coefficients=[1.0],
            offset=0.0,
        )
        executor = FuzzyDagExecutor(ControllerChromosome(nodes=(bad_node,)))

        with pytest.raises(KeyError, match="unknown_ship_key"):
            executor.execute(empty_sa)

    def test_default_controller_template_executes_on_empty_sa(
        self,
        empty_sa: SituationalAwareness,
    ) -> None:
        executor = FuzzyDagExecutor(get_default_controller_template())
        result = executor.execute(empty_sa)

        expected_ship_keys = {
            "threat_gate",
            "thrust_offensive",
            "thrust_defensive",
            "turn_offensive",
            "turn_defensive",
            "fire_desirability",
            "mine_desirability",
        }
        assert set(result.ship_outputs.keys()) == expected_ship_keys
        for value in result.ship_outputs.values():
            assert math.isfinite(value)

    def test_default_controller_template_executes_with_asteroids(
        self,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        executor = FuzzyDagExecutor(get_default_controller_template())
        result = executor.execute(three_asteroid_sa)

        assert set(result.per_asteroid_outputs.keys()) == {
            "asteroid_threat",
            "asteroid_target",
        }
        assert result.per_asteroid_outputs["asteroid_threat"].shape == (3,)
        assert result.per_asteroid_outputs["asteroid_target"].shape == (3,)

        expected_ship_keys = {
            "threat_gate",
            "thrust_offensive",
            "thrust_defensive",
            "turn_offensive",
            "turn_defensive",
            "fire_desirability",
            "mine_desirability",
        }
        assert set(result.ship_outputs.keys()) == expected_ship_keys
        for value in result.ship_outputs.values():
            assert math.isfinite(value)


class TestFuzzyDagExecutorEdgeCases:
    def test_coincident_ship_and_asteroid_produces_finite_outputs(
        self,
    ) -> None:
        ship = _make_ship_data(
            x=400.0,
            y=400.0,
            vx=0.0,
            vy=0.0,
            speed=0.0,
            heading=45.0,
            radius=15.0,
        )
        coincident_asteroid = _make_asteroid_data(
            400.0,
            400.0,
            0.0,
            0.0,
            size=2,
            radius=15.0,
        )
        sa = _build_sa(
            ship_data=ship,
            asteroids_data=[coincident_asteroid],
            map_size=(1000, 1000),
        )
        executor = FuzzyDagExecutor(get_default_controller_template())
        result = executor.execute(sa)

        assert result.kinematics.wrapped_distances == pytest.approx([0.0])
        for name, array in result.per_asteroid_outputs.items():
            assert array.shape == (1,)
            assert np.all(np.isfinite(array)), f"Non-finite value in {name}"
        for name, scalar in result.ship_outputs.items():
            assert math.isfinite(scalar), f"Non-finite value in {name}"

    def test_gated_off_rules_use_node_fallback_default(
        self,
        empty_sa: SituationalAwareness,
        three_asteroid_sa: SituationalAwareness,
    ) -> None:
        gated_per_asteroid = SubsystemNode(
            name="gated_threat",
            scope="per_asteroid",
            input_keys=("asteroid_size_norm",),
            fallback_default=0.42,
            subsystem=SubsystemChromosome(
                inputs_count=1,
                membership_function_pool=[
                    MFParamTrapezoidal(-100.0, -50.0, 50.0, 100.0),
                ],
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[9.9],
                        consequent_offset=9.9,
                        activation_gate=0.5,  # Must be > 0.5 to activate
                    )
                ],
            ),
        )
        gated_ship = SubsystemNode(
            name="gated_ship_action",
            scope="ship",
            input_keys=("ammo_ratio_norm",),
            fallback_default=-0.75,
            subsystem=SubsystemChromosome(
                inputs_count=1,
                membership_function_pool=[
                    MFParamTriangular(-1.0, 0.0, 2.0),
                ],
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[5.0],
                        consequent_offset=5.0,
                        activation_gate=0.1,
                    )
                ],
            ),
        )
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(gated_per_asteroid, gated_ship)),
        )

        populated_result = executor.execute(three_asteroid_sa)
        assert populated_result.per_asteroid_outputs[
            "gated_threat"
        ] == pytest.approx([0.42, 0.42, 0.42])
        assert populated_result.ship_outputs[
            "gated_ship_action"
        ] == pytest.approx(-0.75)

        empty_result = executor.execute(empty_sa)
        assert empty_result.ship_outputs["gated_ship_action"] == pytest.approx(
            -0.75
        )

    def test_empty_sa_short_circuits_per_asteroid_key_resolution(
        self,
        empty_sa: SituationalAwareness,
    ) -> None:
        per_asteroid_with_missing_key = _make_per_asteroid_node(
            name="asteroid_threat",
            input_keys=("key_only_checked_when_asteroids_exist",),
            coefficients=[1.0],
            offset=0.0,
            fallback_default=0.125,
        )
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(per_asteroid_with_missing_key,)),
        )

        result = executor.execute(empty_sa)
        assert result.per_asteroid_outputs["asteroid_threat"].shape == (0,)


class TestFuzzyDagExecutorProperties:
    @given(
        ship_x=_COORDINATE,
        ship_y=_COORDINATE,
        ship_vx=_VELOCITY,
        ship_vy=_VELOCITY,
        ship_heading=_HEADING,
        map_width=st.integers(min_value=300, max_value=2000),
        map_height=st.integers(min_value=300, max_value=2000),
        asteroids_spec=st.lists(
            st.tuples(
                _COORDINATE,
                _COORDINATE,
                _VELOCITY,
                _VELOCITY,
                _ASTEROID_SIZE,
                _RADIUS,
            ),
            min_size=0,
            max_size=25,
        ),
    )
    @settings(max_examples=60)
    def test_default_template_output_shapes_and_finiteness(
        self,
        ship_x: float,
        ship_y: float,
        ship_vx: float,
        ship_vy: float,
        ship_heading: float,
        map_width: int,
        map_height: int,
        asteroids_spec: list[tuple[float, float, float, float, int, float]],
    ) -> None:
        ship_speed = math.hypot(ship_vx, ship_vy)
        ship = _make_ship_data(
            x=ship_x % map_width,
            y=ship_y % map_height,
            vx=ship_vx,
            vy=ship_vy,
            speed=ship_speed,
            heading=ship_heading,
        )
        asteroids = [
            _make_asteroid_data(
                asteroid_x % map_width,
                asteroid_y % map_height,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            )
            for (
                asteroid_x,
                asteroid_y,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            ) in asteroids_spec
        ]
        sa = _build_sa(
            ship_data=ship,
            asteroids_data=asteroids,
            map_size=(map_width, map_height),
        )
        executor = FuzzyDagExecutor(get_default_controller_template())
        result = executor.execute(sa)

        asteroid_count = len(asteroids)
        for name, array in result.per_asteroid_outputs.items():
            assert array.shape == (asteroid_count,), (
                f"Unexpected shape for {name}"
            )
            assert array.dtype == np.float64
            assert np.all(np.isfinite(array)), f"Non-finite output in {name}"

        for name, scalar in result.ship_outputs.items():
            assert math.isfinite(scalar), f"Non-finite ship output in {name}"

        if asteroid_count == 0:
            assert result.threat_summary.has_threat is False
            assert result.threat_summary.threat_index == -1
            assert result.target_summary.has_target is False
            assert result.target_summary.target_index == -1
        else:
            assert result.threat_summary.has_threat is True
            assert 0 <= result.threat_summary.threat_index < asteroid_count
            assert 0.0 <= result.threat_summary.max_threat <= 1.0
            assert 0.0 <= result.threat_summary.field_threat_norm <= 1.0

            assert result.target_summary.has_target is True
            assert 0 <= result.target_summary.target_index < asteroid_count
            assert 0.0 <= result.target_summary.best_target_score <= 1.0
            assert 0.0 <= result.target_summary.target_range_norm <= 1.0

    @given(
        constant_value=st.floats(
            min_value=-10.0,
            max_value=10.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        asteroids_spec=st.lists(
            st.tuples(
                _COORDINATE,
                _COORDINATE,
                _VELOCITY,
                _VELOCITY,
                _ASTEROID_SIZE,
                _RADIUS,
            ),
            min_size=1,
            max_size=20,
        ),
    )
    @settings(max_examples=50)
    def test_broadcast_ship_output_equals_constant_across_all_asteroids(
        self,
        constant_value: float,
        asteroids_spec: list[tuple[float, float, float, float, int, float]],
    ) -> None:
        ship_producer = _make_ship_node(
            name="broadcast_signal",
            input_keys=("ammo_ratio_norm",),
            coefficients=[0.0],
            offset=constant_value,
        )
        consumer_subsystem = SubsystemChromosome(
            inputs_count=1,
            membership_function_pool=[
                MFParamTrapezoidal(-200.0, -150.0, 150.0, 200.0),
            ],
            rules=[
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[1.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                )
            ],
        )
        per_asteroid_consumer = SubsystemNode(
            name="echo_broadcast",
            scope="per_asteroid",
            input_keys=("broadcast_signal",),
            subsystem=consumer_subsystem,
        )

        asteroids = [
            _make_asteroid_data(
                asteroid_x % 1000.0,
                asteroid_y % 1000.0,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            )
            for (
                asteroid_x,
                asteroid_y,
                asteroid_vx,
                asteroid_vy,
                asteroid_size,
                asteroid_radius,
            ) in asteroids_spec
        ]
        sa = _build_sa(asteroids_data=asteroids, map_size=(1000, 1000))
        executor = FuzzyDagExecutor(
            ControllerChromosome(nodes=(ship_producer, per_asteroid_consumer)),
        )
        result = executor.execute(sa)

        echoed = result.per_asteroid_outputs["echo_broadcast"]
        assert echoed.shape == (len(asteroids),)
        assert echoed == pytest.approx(
            np.full(len(asteroids), constant_value, dtype=np.float64),
            rel=1e-6,
            abs=1e-6,
        )

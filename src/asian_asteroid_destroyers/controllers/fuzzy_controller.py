from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from kesslergame import KesslerController
from typing_extensions import override

from asian_asteroid_destroyers.dag_execution import FuzzyDagExecutor
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.geometry import denorm_thrust, denorm_turn_rate
from asian_asteroid_destroyers.sa import SituationalAwareness

if TYPE_CHECKING:
    from kesslergame.state_models import GameState, ShipState

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome
    from asian_asteroid_destroyers.dag_execution import DagExecutionResult
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings

__all__ = ["FuzzyController"]


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


class FuzzyController(KesslerController):
    """DAG-backed fuzzy controller for Kessler scenarios."""

    __slots__: tuple[str, ...] = (
        "_name",
        "_ship_id",
        "_settings",
        "_sa",
        "_executor",
        "_fire_threshold",
        "_mine_threshold",
        "_mine_trigger_radius",
        "_last_fire_time",
        "_last_mine_time",
        "_last_thrust",
        "_last_turn_rate",
        "_volatility_sum",
        "_step_count",
    )

    _name: Final[str]
    _ship_id: int
    _settings: Final[KesslerGameSettings]

    _sa: Final[SituationalAwareness]
    _executor: Final[FuzzyDagExecutor]

    _fire_threshold: Final[float]
    _mine_threshold: Final[float]
    _mine_trigger_radius: Final[float]

    _last_fire_time: float
    _last_mine_time: float
    _last_thrust: float | None
    _last_turn_rate: float | None

    _volatility_sum: float
    _step_count: int

    def __init__(
        self,
        chromosome: ControllerChromosome,
        name: str = "AsianAsteroidDestroyersFuzzy",
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
        fire_threshold: float = 0.5,
        mine_threshold: float = 0.65,
        mine_trigger_radius: float | None = None,
    ) -> None:
        self._name = name
        self._ship_id = 0
        self._settings = settings

        self._sa = SituationalAwareness()
        self._executor = FuzzyDagExecutor(
            chromosome=chromosome,
            settings=settings,
        )

        self._fire_threshold = float(fire_threshold)
        self._mine_threshold = float(mine_threshold)
        self._mine_trigger_radius = (
            float(mine_trigger_radius)
            if mine_trigger_radius is not None
            else float(settings.mine_blast_radius * 1.4)
        )

        self._last_fire_time = -1e9
        self._last_mine_time = -1e9
        self._last_thrust = None
        self._last_turn_rate = None

        self._volatility_sum = 0.0
        self._step_count = 0

    @property
    @override
    def name(self) -> str:
        return self._name

    @property
    @override
    def ship_id(self) -> int:
        return self._ship_id

    @ship_id.setter
    def ship_id(self, value: int) -> None:
        self._ship_id = value

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    @property
    def mean_volatility(self) -> float:
        if self._step_count == 0:
            return 0.0
        return self._volatility_sum / self._step_count

    @override
    def actions(
        self,
        ship_state: ShipState,
        game_state: GameState,
    ) -> tuple[float, float, bool, bool]:
        self._sa.update(ship_state, game_state)
        result = self._executor.execute(self._sa)
        outputs = result.ship_outputs

        max_thrust = self._settings.max_thrust
        max_turn_rate = self._settings.max_turn_rate

        gate = _clamp(outputs.get("threat_gate", 0.0), 0.0, 1.0)

        thrust_offensive_norm = _clamp(
            outputs.get("thrust_offensive", 0.0),
            -1.0,
            1.0,
        )
        thrust_defensive_norm = _clamp(
            outputs.get("thrust_defensive", 0.0),
            -1.0,
            1.0,
        )
        blended_thrust_norm = (
            1.0 - gate
        ) * thrust_offensive_norm + gate * thrust_defensive_norm
        thrust = _clamp(
            denorm_thrust(blended_thrust_norm, self._settings),
            -max_thrust,
            max_thrust,
        )

        turn_offensive_norm = _clamp(
            outputs.get("turn_offensive", 0.0),
            -1.0,
            1.0,
        )
        turn_defensive_norm = _clamp(
            outputs.get("turn_defensive", 0.0),
            -1.0,
            1.0,
        )
        blended_turn_norm = (
            1.0 - gate
        ) * turn_offensive_norm + gate * turn_defensive_norm
        turn_rate = _clamp(
            denorm_turn_rate(blended_turn_norm, self._settings),
            -max_turn_rate,
            max_turn_rate,
        )

        simulation_time = game_state.time

        fire = self._decide_fire(
            simulation_time=simulation_time,
            bullets_remaining=ship_state.bullets_remaining,
            fire_desirability=outputs.get("fire_desirability", 0.0),
            result=result,
        )

        drop_mine = self._decide_mine(
            simulation_time=simulation_time,
            mines_remaining=ship_state.mines_remaining,
            mine_desirability=outputs.get("mine_desirability", 0.0),
            result=result,
        )

        if fire:
            self._last_fire_time = simulation_time
        if drop_mine:
            self._last_mine_time = simulation_time

        self._record_volatility(thrust, turn_rate)
        return thrust, turn_rate, fire, drop_mine

    def _decide_fire(
        self,
        simulation_time: float,
        bullets_remaining: int,
        fire_desirability: float,
        result: DagExecutionResult,
    ) -> bool:
        if bullets_remaining <= 0:
            return False
        if (
            simulation_time - self._last_fire_time
        ) < self.settings.bullet_cooldown:
            return False
        if fire_desirability < self._fire_threshold:
            return False

        target_summary = result.target_summary
        if not target_summary.has_target or target_summary.target_index < 0:
            return False

        target_index = target_summary.target_index
        lead_error_degrees = abs(
            float(result.kinematics.signed_lead_errors_degrees[target_index])
        )
        target_distance = max(
            float(result.kinematics.wrapped_distances[target_index]),
            1.0,
        )
        target_radius = max(float(self._sa.asteroid_radii[target_index]), 1.0)

        subtended_degrees = math.degrees(
            math.atan2(target_radius, target_distance)
        )
        aim_tolerance_degrees = _clamp(
            subtended_degrees * 1.35 + 2.0,
            2.5,
            18.0,
        )

        return lead_error_degrees <= aim_tolerance_degrees

    def _decide_mine(
        self,
        simulation_time: float,
        mines_remaining: int,
        mine_desirability: float,
        result: DagExecutionResult,
    ) -> bool:
        if mines_remaining <= 0:
            return False
        if (
            simulation_time - self._last_mine_time
        ) < self._settings.mine_cooldown:
            return False
        if mine_desirability < self._mine_threshold:
            return False

        distances = result.kinematics.wrapped_distances
        if distances.size == 0:
            return False

        return bool((distances <= self._mine_trigger_radius).any())

    def _record_volatility(self, thrust: float, turn_rate: float) -> None:
        max_thrust = self._settings.max_thrust
        max_turn_rate = self._settings.max_turn_rate
        if self._last_thrust is not None and self._last_turn_rate is not None:
            delta_thrust = abs(thrust - self._last_thrust) / max_thrust
            delta_turn_rate = (
                abs(turn_rate - self._last_turn_rate) / max_turn_rate
            )
            self._volatility_sum += 0.5 * (delta_thrust + delta_turn_rate)
            self._step_count += 1
        self._last_thrust = thrust
        self._last_turn_rate = turn_rate

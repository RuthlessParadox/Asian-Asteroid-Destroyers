from __future__ import annotations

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
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings

__all__ = ["FuzzyController"]


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


class FuzzyController(KesslerController):
    __slots__: tuple[str, ...] = (
        "_name",
        "_ship_id",
        "_settings",
        "_sa",
        "_executor",
        "_last_fire_time",
        "_last_mine_time",
    )

    _name: Final[str]
    _ship_id: int
    _settings: Final[KesslerGameSettings]

    _sa: Final[SituationalAwareness]
    _executor: Final[FuzzyDagExecutor]

    _last_fire_time: float
    _last_mine_time: float

    def __init__(
        self,
        chromosome: ControllerChromosome,
        name: str = "AsianAsteroidDestroyersFuzzy",
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        self._name = name
        self._ship_id = 0
        self._settings = settings

        self._sa = SituationalAwareness()
        self._executor = FuzzyDagExecutor(
            chromosome=chromosome,
            settings=settings,
        )

        self._last_fire_time = -1e9
        self._last_mine_time = -1e9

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

    @override
    def actions(
        self,
        ship_state: ShipState,
        game_state: GameState,
    ) -> tuple[float, float, bool, bool]:
        self._sa.update(ship_state, game_state)
        result = self._executor.execute(self._sa)
        role_outputs = result.role_ship_outputs
        outputs = result.ship_outputs

        max_thrust = self._settings.max_thrust
        max_turn_rate = self._settings.max_turn_rate

        thrust_raw = role_outputs.get("thrust", outputs.get("thrust", 0.0))
        thrust_norm = _clamp(thrust_raw, -1.0, 1.0)
        thrust = _clamp(
            denorm_thrust(thrust_norm, self._settings),
            -max_thrust,
            max_thrust,
        )

        turn_raw = role_outputs.get(
            "turn_rate",
            outputs.get("turn_rate", 0.0),
        )
        turn_norm = _clamp(turn_raw, -1.0, 1.0)
        turn_rate = _clamp(
            denorm_turn_rate(turn_norm, self._settings),
            -max_turn_rate,
            max_turn_rate,
        )

        simulation_time = game_state.time

        fire_signal = role_outputs.get("fire", outputs.get("fire", 0.0))
        fire = (
            ship_state.bullets_remaining != 0
            and (simulation_time - self._last_fire_time)
            >= self._settings.bullet_cooldown
            and fire_signal > 0.5
        )

        mine_signal = role_outputs.get("mine", outputs.get("mine", 0.0))
        drop_mine = (
            ship_state.mines_remaining != 0
            and (simulation_time - self._last_mine_time)
            >= self._settings.mine_cooldown
            and mine_signal > 0.5
        )

        if fire:
            self._last_fire_time = simulation_time
        if drop_mine:
            self._last_mine_time = simulation_time

        return thrust, turn_rate, fire, drop_mine

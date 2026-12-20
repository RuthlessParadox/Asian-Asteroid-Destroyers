from __future__ import annotations

from typing import TYPE_CHECKING, Final

from kesslergame import KesslerController
from typing_extensions import override

if TYPE_CHECKING:
    from kesslergame.state_models import GameState, ShipState


class AnchorHeuristicController(KesslerController):
    """Lightweight non-evasive baseline for mixed 1v1 training."""

    __slots__: tuple[str, ...] = ("_name", "_ship_id")
    _name: Final[str]
    _ship_id: int

    def __init__(self, name: str = "AnchorHeuristic") -> None:
        self._name = name
        self._ship_id = 0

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

    @override
    def actions(
        self,
        ship_state: ShipState,
        game_state: GameState,
    ) -> tuple[float, float, bool, bool]:
        _ = ship_state
        _ = game_state
        return 0.0, 45.0, True, False

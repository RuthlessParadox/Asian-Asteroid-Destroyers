from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome


class OpponentSpec(NamedTuple):
    kind: Literal["heuristic", "chromosome"]
    chromosome: ControllerChromosome | None = None
    label: str = "opponent"


class OpponentPoolLoader(Protocol):
    def load(self, epoch: int) -> Sequence[OpponentSpec]: ...

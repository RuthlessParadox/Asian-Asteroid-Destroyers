from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ObjectiveLayout:
    hit_fraction_index: int = 0
    deaths_index: int = 3
    asteroid_margin_index: int = 4


@dataclass(frozen=True)
class OpponentPoolPolicy:
    max_snapshots: int = 3
    anchor_label: str = "anchor"
    objective_layout: ObjectiveLayout = ObjectiveLayout()

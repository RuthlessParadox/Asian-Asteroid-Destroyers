from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from .fitness import Fitness

GenomeT = TypeVar("GenomeT")
Gene = float


@dataclass(slots=True, eq=False)
class Individual(Generic[GenomeT]):
    genome: GenomeT
    fitness: Fitness

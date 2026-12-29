from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from .fitness import Fitness


@dataclass(slots=True, eq=False)
class Individual:
    genome: npt.NDArray[np.float64]
    fitness: Fitness

    def copy(self) -> Individual:
        return Individual(
            genome=self.genome.copy(),
            fitness=self.fitness.copy(),
        )

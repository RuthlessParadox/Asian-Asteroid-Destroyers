from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from .individual import Individual

Gene = float
Weights = tuple[float, ...]
GenomeArray = npt.NDArray[np.float64]
FitnessArray = npt.NDArray[np.float64]
ValidityMask = npt.NDArray[np.bool]
IndexArray = npt.NDArray[np.intp]


class SelectionBatch(Protocol):
    @property
    def size(self) -> int: ...

    @property
    def genome_length(self) -> int: ...

    @property
    def objective_count(self) -> int: ...

    @property
    def weights(self) -> Weights: ...

    @property
    def genomes(self) -> GenomeArray: ...

    @property
    def fitness_values(self) -> FitnessArray: ...

    @property
    def fitness_valid(self) -> ValidityMask: ...


class EvaluationTask(Protocol):
    @property
    def genome(self) -> GenomeArray: ...

    @property
    def evaluation_seed(self) -> int | Sequence[int]: ...

    @property
    def pool_epoch(self) -> int: ...


class FitnessEvaluator(Protocol):
    def __call__(self, task: EvaluationTask, /) -> tuple[float, ...]: ...


IndividualGenerator = Callable[[], Individual]
PopulationGenerator = Callable[[int], Sequence[Individual]]
CloneMethod = Callable[[Individual], Individual]
MapMethod = Callable[
    [Callable[[EvaluationTask], tuple[float, ...]], list[EvaluationTask]],
    Iterable[tuple[float, ...]],
]

BatchCrossoverOperator = Callable[[GenomeArray, GenomeArray], None]
BatchMutationOperator = Callable[[GenomeArray], None]
IndexSelectionOperator = Callable[[SelectionBatch, int], IndexArray]

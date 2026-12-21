from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

from .individual import Individual

Population = Sequence[Individual]

IndividualGenerator = Callable[[], Individual]
PopulationGenerator = Callable[[int], Population]
CloneMethod = Callable[[Individual], Individual]
MapMethod = Callable[
    [Callable[[Individual], tuple[float, ...]], list[Individual]],
    Iterable[tuple[float, ...]],
]


class EvaluationTask(Protocol):
    @property
    def individual(self) -> Individual: ...

    @property
    def evaluation_seed(self) -> int | Sequence[int]: ...

    @property
    def pool_epoch(self) -> int: ...


FitnessEvaluator = Callable[[EvaluationTask], tuple[float, ...]]
CrossoverOperator = Callable[
    [Individual, Individual],
    tuple[Individual, Individual],
]
MutationOperator = Callable[[Individual], tuple[Individual]]
SelectionOperator = Callable[[Population, int], Population]

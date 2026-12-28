from collections.abc import Callable, Iterable, Sequence
from typing import Protocol, TypeVar

from .individual import Individual

GenomeT = TypeVar("GenomeT")
IndT_co = TypeVar("IndT_co", covariant=True)

Gene = float

IndividualGenerator = Callable[[], Individual[GenomeT]]
PopulationGenerator = Callable[[int], Sequence[Individual[GenomeT]]]
CloneMethod = Callable[[Individual[GenomeT]], Individual[GenomeT]]
MapMethod = Callable[
    [
        Callable[[Individual[GenomeT]], tuple[float, ...]],
        list[Individual[GenomeT]],
    ],
    Iterable[tuple[float, ...]],
]


class EvaluationTask(Protocol[IndT_co]):
    @property
    def individual(self) -> IndT_co: ...

    @property
    def evaluation_seed(self) -> int | Sequence[int]: ...

    @property
    def pool_epoch(self) -> int: ...


class FitnessEvaluator(Protocol[GenomeT]):
    def __call__(
        self,
        task: EvaluationTask[Individual[GenomeT]],
        /,
    ) -> tuple[float, ...]: ...


CrossoverOperator = Callable[
    [Individual[GenomeT], Individual[GenomeT]],
    tuple[Individual[GenomeT], Individual[GenomeT]],
]
MutationOperator = Callable[
    [Individual[GenomeT]],
    tuple[Individual[GenomeT]],
]
SelectionOperator = Callable[
    [Sequence[Individual[GenomeT]], int],
    Sequence[Individual[GenomeT]],
]

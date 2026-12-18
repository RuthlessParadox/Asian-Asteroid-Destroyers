from collections.abc import Callable, Iterable, Sequence

from .individual import Individual

Population = Sequence[Individual]

IndividualGenerator = Callable[[], Individual]
PopulationGenerator = Callable[[int], Population]
CloneMethod = Callable[[Individual], Individual]
MapMethod = Callable[
    [Callable[[Individual], tuple[float, ...]], list[Individual]],
    Iterable[tuple[float, ...]],
]

FitnessEvaluator = Callable[
    [Individual, int | Sequence[int]],
    tuple[float, ...],
]
CrossoverOperator = Callable[
    [Individual, Individual],
    tuple[Individual, Individual],
]
MutationOperator = Callable[[Individual], tuple[Individual]]
SelectionOperator = Callable[[Population, int], Population]

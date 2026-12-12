from collections.abc import Callable, Iterable, Sequence

from .individual import Gene, Individual

__all__ = [
    "Gene",
    "Individual",
    "Population",
    "IndividualGenerator",
    "PopulationGenerator",
    "CloneMethod",
    "MapMethod",
    "FitnessEvaluator",
    "CrossoverOperator",
    "MutationOperator",
    "SelectionOperator",
]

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

from collections.abc import Callable, Iterable, Sequence
from typing import TypedDict

from .individual import Gene, Individual

__all__ = [
    "Gene",
    "Individual",
    "Population",
    "GenerationStats",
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


class GenerationStats(TypedDict):
    max_fitness: float
    min_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float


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

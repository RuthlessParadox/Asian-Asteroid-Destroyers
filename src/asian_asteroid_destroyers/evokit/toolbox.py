from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NoReturn, cast, overload

import numpy as np

from .fitness import Fitness
from .individual import Individual
from .types import (
    BatchCrossoverOperator,
    BatchMutationOperator,
    CloneMethod,
    FitnessEvaluator,
    IndexSelectionOperator,
    IndividualGenerator,
    MapMethod,
    PopulationGenerator,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .types import Weights

SlotName = Literal[
    "clone",
    "map",
    "individual",
    "population",
    "evaluate",
    "mate_batch",
    "mutate_batch",
    "select_parent_indices",
    "select_survivor_indices",
]


def _unregistered_stub(slot_name: SlotName) -> Callable[..., NoReturn]:
    def _stub(*_args: object, **_kwargs: object) -> NoReturn:
        raise NotImplementedError(
            f"The toolbox operation '{slot_name}' has not been registered yet."
        )

    return _stub


def _clone_individual(individual: Individual) -> Individual:
    return Individual(
        genome=individual.genome.copy(),
        fitness=Fitness(
            weights=individual.fitness.weights,
            values=individual.fitness.values,
        ),
    )


class Toolbox:
    __slots__: tuple[str, ...] = (
        "clone",
        "map",
        "individual",
        "population",
        "evaluate",
        "mate_batch",
        "mutate_batch",
        "select_parent_indices",
        "select_survivor_indices",
    )

    clone: CloneMethod
    map: MapMethod
    individual: IndividualGenerator
    population: PopulationGenerator
    evaluate: FitnessEvaluator
    mate_batch: BatchCrossoverOperator
    mutate_batch: BatchMutationOperator
    select_parent_indices: IndexSelectionOperator
    select_survivor_indices: IndexSelectionOperator

    def __init__(self) -> None:
        self.clone = _clone_individual
        self.map = map  # type: ignore[assignment]
        self.individual = _unregistered_stub("individual")
        self.population = _unregistered_stub("population")
        self.evaluate = _unregistered_stub("evaluate")
        self.mate_batch = _unregistered_stub("mate_batch")
        self.mutate_batch = _unregistered_stub("mutate_batch")
        self.select_parent_indices = _unregistered_stub(
            "select_parent_indices"
        )
        self.select_survivor_indices = _unregistered_stub(
            "select_survivor_indices"
        )

    @overload
    def register(
        self,
        alias: Literal["clone"],
        function: CloneMethod,
    ) -> None: ...

    @overload
    def register(self, alias: Literal["map"], function: MapMethod) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["individual"],
        function: IndividualGenerator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["population"],
        function: PopulationGenerator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["evaluate"],
        function: FitnessEvaluator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["mate_batch"],
        function: BatchCrossoverOperator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["mutate_batch"],
        function: BatchMutationOperator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["select_parent_indices", "select_survivor_indices"],
        function: IndexSelectionOperator,
    ) -> None: ...

    def register(self, alias: SlotName, function: object) -> None:
        match alias:
            case "clone":
                self.clone = cast(CloneMethod, function)
            case "map":
                self.map = cast(MapMethod, function)
            case "individual":
                self.individual = cast(IndividualGenerator, function)
            case "population":
                self.population = cast(PopulationGenerator, function)
            case "evaluate":
                self.evaluate = cast(FitnessEvaluator, function)
            case "mate_batch":
                self.mate_batch = cast(BatchCrossoverOperator, function)
            case "mutate_batch":
                self.mutate_batch = cast(BatchMutationOperator, function)
            case "select_parent_indices":
                self.select_parent_indices = cast(
                    IndexSelectionOperator,
                    function,
                )
            case "select_survivor_indices":
                self.select_survivor_indices = cast(
                    IndexSelectionOperator,
                    function,
                )

    def unregister(self, alias: SlotName) -> None:
        match alias:
            case "clone":
                self.clone = _unregistered_stub("clone")
            case "map":
                self.map = _unregistered_stub("map")
            case "individual":
                self.individual = _unregistered_stub("individual")
            case "population":
                self.population = _unregistered_stub("population")
            case "evaluate":
                self.evaluate = _unregistered_stub("evaluate")
            case "mate_batch":
                self.mate_batch = _unregistered_stub("mate_batch")
            case "mutate_batch":
                self.mutate_batch = _unregistered_stub("mutate_batch")
            case "select_parent_indices":
                self.select_parent_indices = _unregistered_stub(
                    "select_parent_indices"
                )
            case "select_survivor_indices":
                self.select_survivor_indices = _unregistered_stub(
                    "select_survivor_indices"
                )


def _get_default_individual_factory(
    weights: Weights,
    gene_size: int,
    rng: np.random.Generator,
) -> IndividualGenerator:
    if gene_size < 0:
        raise ValueError(f"'gene_size' must be non-negative, got {gene_size}.")

    def default_individual_factory() -> Individual:
        return Individual(
            genome=rng.random(size=gene_size, dtype=np.float64),
            fitness=Fitness(weights=weights),
        )

    return default_individual_factory


def _get_default_population_factory(
    toolbox: Toolbox,
) -> PopulationGenerator:
    def default_population_factory(n: int) -> Sequence[Individual]:
        if n < 0:
            raise ValueError(
                f"Population size 'n' must be non-negative, got {n}."
            )
        return [toolbox.individual() for _ in range(n)]

    return default_population_factory


def build_toolbox(
    evaluation_function: FitnessEvaluator,
    weights: Weights = (1.0,),
    gene_size: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    individual_factory: IndividualGenerator | None = None,
    population_factory: PopulationGenerator | None = None,
    mate_batch_operator: BatchCrossoverOperator | None = None,
    mutate_batch_operator: BatchMutationOperator | None = None,
    select_parent_indices_operator: IndexSelectionOperator | None = None,
    select_survivor_indices_operator: IndexSelectionOperator | None = None,
) -> Toolbox:
    toolbox = Toolbox()
    toolbox.register("evaluate", evaluation_function)

    resolved_rng = rng if rng is not None else np.random.default_rng()
    resolved_individual_factory = individual_factory
    if resolved_individual_factory is None:
        if gene_size is None:
            raise ValueError(
                "Either 'individual_factory' or 'gene_size' must be provided."
            )
        resolved_individual_factory = _get_default_individual_factory(
            weights=weights,
            gene_size=gene_size,
            rng=resolved_rng,
        )

    toolbox.register("individual", resolved_individual_factory)
    toolbox.register(
        "population",
        population_factory or _get_default_population_factory(toolbox),
    )

    if mate_batch_operator is not None:
        toolbox.register("mate_batch", mate_batch_operator)
    if mutate_batch_operator is not None:
        toolbox.register("mutate_batch", mutate_batch_operator)
    if select_parent_indices_operator is not None:
        toolbox.register(
            "select_parent_indices",
            select_parent_indices_operator,
        )
    if select_survivor_indices_operator is not None:
        toolbox.register(
            "select_survivor_indices",
            select_survivor_indices_operator,
        )

    return toolbox

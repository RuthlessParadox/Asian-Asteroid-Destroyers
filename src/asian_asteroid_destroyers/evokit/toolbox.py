from __future__ import annotations

import copy
import random
from typing import TYPE_CHECKING, Literal, NoReturn, cast, overload

from .individual import get_individual_class
from .types import (
    CloneMethod,
    CrossoverOperator,
    FitnessEvaluator,
    IndividualGenerator,
    MapMethod,
    MutationOperator,
    PopulationGenerator,
    SelectionOperator,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .individual import Individual
    from .types import Population

SlotName = Literal[
    "clone",
    "map",
    "individual",
    "population",
    "evaluate",
    "mate",
    "mutate",
    "select",
    "select_parents",
    "select_survivors",
]


def _unregistered_stub(slot_name: SlotName) -> Callable[..., NoReturn]:
    def _stub(*_args: object, **_kwargs: object) -> NoReturn:
        raise NotImplementedError(
            f"The toolbox operation '{slot_name}' has not been registered yet."
        )

    return _stub


class Toolbox:
    __slots__: tuple[str, ...] = (
        "clone",
        "map",
        "individual",
        "population",
        "evaluate",
        "mate",
        "mutate",
        "select",
        "select_parents",
        "select_survivors",
    )

    clone: CloneMethod
    map: MapMethod
    individual: IndividualGenerator
    population: PopulationGenerator
    evaluate: FitnessEvaluator
    mate: CrossoverOperator
    mutate: MutationOperator
    select: SelectionOperator
    select_parents: SelectionOperator
    select_survivors: SelectionOperator

    def __init__(self) -> None:
        self.clone = copy.deepcopy
        self.map = map
        self.individual = _unregistered_stub("individual")
        self.population = _unregistered_stub("population")
        self.evaluate = _unregistered_stub("evaluate")
        self.mate = _unregistered_stub("mate")
        self.mutate = _unregistered_stub("mutate")
        self.select = _unregistered_stub("select")
        self.select_parents = _unregistered_stub("select_parents")
        self.select_survivors = _unregistered_stub("select_survivors")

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
        alias: Literal["mate"],
        function: CrossoverOperator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["mutate"],
        function: MutationOperator,
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["select", "select_parents", "select_survivors"],
        function: SelectionOperator,
    ) -> None: ...

    def register(
        self,
        alias: SlotName,
        function: object,
    ) -> None:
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
            case "mate":
                self.mate = cast(CrossoverOperator, function)
            case "mutate":
                self.mutate = cast(MutationOperator, function)
            case "select":
                self.select = cast(SelectionOperator, function)
            case "select_parents":
                self.select_parents = cast(SelectionOperator, function)
            case "select_survivors":
                self.select_survivors = cast(SelectionOperator, function)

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
            case "mate":
                self.mate = _unregistered_stub("mate")
            case "mutate":
                self.mutate = _unregistered_stub("mutate")
            case "select":
                self.select = _unregistered_stub("select")
            case "select_parents":
                self.select_parents = _unregistered_stub("select_parents")
            case "select_survivors":
                self.select_survivors = _unregistered_stub("select_survivors")


def _get_default_individual_factory(
    individual_class: type[Individual],
    gene_size: int,
) -> IndividualGenerator:
    if gene_size < 0:
        raise ValueError(f"'gene_size' must be non-negative, got {gene_size}.")

    def default_individual_factory() -> Individual:
        return individual_class(random.random() for _ in range(gene_size))

    return default_individual_factory


def _get_default_population_factory(
    toolbox: Toolbox,
) -> PopulationGenerator:
    def default_population_factory(n: int) -> Population:
        if n < 0:
            raise ValueError(
                f"Population size 'n' must be non-negative, got {n}."
            )
        return [toolbox.individual() for _ in range(n)]

    return default_population_factory


def build_toolbox(
    evaluation_function: FitnessEvaluator,
    weights: tuple[float, ...] = (1.0,),
    gene_size: int | None = None,
    individual_factory: IndividualGenerator | None = None,
    population_factory: PopulationGenerator | None = None,
    mate_operator: CrossoverOperator | None = None,
    mutate_operator: MutationOperator | None = None,
    select_operator: SelectionOperator | None = None,
    select_parents_operator: SelectionOperator | None = None,
    select_survivors_operator: SelectionOperator | None = None,
) -> Toolbox:
    toolbox = Toolbox()
    toolbox.register("evaluate", evaluation_function)

    resolved_individual_factory = individual_factory
    if resolved_individual_factory is None:
        if gene_size is None:
            raise ValueError(
                "Either 'individual_factory' or 'gene_size' must be provided."
            )
        if gene_size < 0:
            raise ValueError(
                f"'gene_size' must be non-negative, got {gene_size}."
            )
        individual_class = get_individual_class(weights)
        resolved_individual_factory = _get_default_individual_factory(
            individual_class,
            gene_size,
        )

    toolbox.register("individual", resolved_individual_factory)
    toolbox.register(
        "population",
        population_factory or _get_default_population_factory(toolbox),
    )

    if mate_operator is not None:
        toolbox.register("mate", mate_operator)
    if mutate_operator is not None:
        toolbox.register("mutate", mutate_operator)
    if select_operator is not None:
        toolbox.register("select", select_operator)

    resolved_parents = select_parents_operator or select_operator
    if resolved_parents is not None:
        toolbox.register("select_parents", resolved_parents)

    resolved_survivors = select_survivors_operator or select_operator
    if resolved_survivors is not None:
        toolbox.register("select_survivors", resolved_survivors)

    return toolbox

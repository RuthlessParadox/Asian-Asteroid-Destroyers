from __future__ import annotations

import copy
import random
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    NoReturn,
    TypeVar,
    cast,
    overload,
)

from .fitness import Fitness
from .individual import Individual
from .types import (
    CloneMethod,
    CrossoverOperator,
    FitnessEvaluator,
    Gene,
    IndividualGenerator,
    MapMethod,
    MutationOperator,
    PopulationGenerator,
    SelectionOperator,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

GenomeT = TypeVar("GenomeT")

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


class Toolbox(Generic[GenomeT]):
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

    clone: CloneMethod[GenomeT]
    map: MapMethod[GenomeT]
    individual: IndividualGenerator[GenomeT]
    population: PopulationGenerator[GenomeT]
    evaluate: FitnessEvaluator[GenomeT]
    mate: CrossoverOperator[GenomeT]
    mutate: MutationOperator[GenomeT]
    select: SelectionOperator[GenomeT]
    select_parents: SelectionOperator[GenomeT]
    select_survivors: SelectionOperator[GenomeT]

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
        function: CloneMethod[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["map"],
        function: MapMethod[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["individual"],
        function: IndividualGenerator[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["population"],
        function: PopulationGenerator[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["evaluate"],
        function: FitnessEvaluator[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["mate"],
        function: CrossoverOperator[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["mutate"],
        function: MutationOperator[GenomeT],
    ) -> None: ...

    @overload
    def register(
        self,
        alias: Literal["select", "select_parents", "select_survivors"],
        function: SelectionOperator[GenomeT],
    ) -> None: ...

    def register(
        self,
        alias: SlotName,
        function: object,
    ) -> None:
        match alias:
            case "clone":
                self.clone = cast(CloneMethod[GenomeT], function)
            case "map":
                self.map = cast(MapMethod[GenomeT], function)
            case "individual":
                self.individual = cast(IndividualGenerator[GenomeT], function)
            case "population":
                self.population = cast(PopulationGenerator[GenomeT], function)
            case "evaluate":
                self.evaluate = cast(FitnessEvaluator[GenomeT], function)
            case "mate":
                self.mate = cast(CrossoverOperator[GenomeT], function)
            case "mutate":
                self.mutate = cast(MutationOperator[GenomeT], function)
            case "select":
                self.select = cast(SelectionOperator[GenomeT], function)
            case "select_parents":
                self.select_parents = cast(
                    SelectionOperator[GenomeT],
                    function,
                )
            case "select_survivors":
                self.select_survivors = cast(
                    SelectionOperator[GenomeT],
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
    weights: tuple[float, ...],
    gene_size: int,
) -> IndividualGenerator[list[Gene]]:
    if gene_size < 0:
        raise ValueError(f"'gene_size' must be non-negative, got {gene_size}.")

    def default_individual_factory() -> Individual[list[Gene]]:
        return Individual[list[Gene]](
            genome=[random.random() for _ in range(gene_size)],
            fitness=Fitness(weights=weights),
        )

    return default_individual_factory


def _get_default_population_factory(
    toolbox: Toolbox[GenomeT],
) -> PopulationGenerator[GenomeT]:
    def default_population_factory(n: int) -> Sequence[Individual[GenomeT]]:
        if n < 0:
            raise ValueError(
                f"Population size 'n' must be non-negative, got {n}."
            )
        return [toolbox.individual() for _ in range(n)]

    return default_population_factory


def build_toolbox(
    evaluation_function: FitnessEvaluator[list[Gene]],
    weights: tuple[float, ...] = (1.0,),
    gene_size: int | None = None,
    individual_factory: IndividualGenerator[list[Gene]] | None = None,
    population_factory: PopulationGenerator[list[Gene]] | None = None,
    mate_operator: CrossoverOperator[list[Gene]] | None = None,
    mutate_operator: MutationOperator[list[Gene]] | None = None,
    select_operator: SelectionOperator[list[Gene]] | None = None,
    select_parents_operator: SelectionOperator[list[Gene]] | None = None,
    select_survivors_operator: SelectionOperator[list[Gene]] | None = None,
) -> Toolbox[list[Gene]]:
    toolbox = Toolbox[list[Gene]]()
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
        resolved_individual_factory = _get_default_individual_factory(
            weights=weights,
            gene_size=gene_size,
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

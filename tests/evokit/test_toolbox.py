from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    Toolbox,
    build_toolbox,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from asian_asteroid_destroyers.evokit import EvaluationTask, SlotName

_ALL_SLOTS: tuple[SlotName, ...] = (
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

_UNREGISTERED_BY_DEFAULT_SLOTS: tuple[SlotName, ...] = (
    "individual",
    "population",
    "evaluate",
    "mate",
    "mutate",
    "select",
    "select_parents",
    "select_survivors",
)


class _StubEvaluationTask:
    _individual: Individual[list[Gene]]

    def __init__(self, individual: Individual[list[Gene]]) -> None:
        self._individual = individual

    @property
    def individual(self) -> Individual[list[Gene]]:
        return self._individual

    @property
    def evaluation_seed(self) -> int | Sequence[int]:
        return 0

    @property
    def pool_epoch(self) -> int:
        return 0


def _dummy_evaluate(
    task: EvaluationTask[Individual[list[Gene]]],
) -> tuple[float, ...]:
    return (sum(task.individual.genome),)


def _dummy_individual() -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=[1.0, 2.0],
        fitness=Fitness(weights=(1.0,)),
    )


def _dummy_population(n: int) -> Sequence[Individual[list[Gene]]]:
    return [
        Individual[list[Gene]](
            genome=[float(i)],
            fitness=Fitness(weights=(1.0,)),
        )
        for i in range(n)
    ]


def _dummy_clone(individual: Individual[list[Gene]]) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=individual.genome,
        fitness=individual.fitness,
    )


def _dummy_map(
    function: Callable[[Individual[list[Gene]]], tuple[float, ...]],
    items: list[Individual[list[Gene]]],
) -> list[tuple[float, ...]]:
    _ = function
    results: list[tuple[float, ...]] = []
    for item in items:
        results.append((float(len(item.genome)),))
    return results


def _dummy_mate(
    parent1: Individual[list[Gene]],
    parent2: Individual[list[Gene]],
) -> tuple[Individual[list[Gene]], Individual[list[Gene]]]:
    return (
        Individual[list[Gene]](
            genome=parent1.genome,
            fitness=Fitness(weights=parent1.fitness.weights),
        ),
        Individual[list[Gene]](
            genome=parent2.genome,
            fitness=Fitness(weights=parent2.fitness.weights),
        ),
    )


def _dummy_mutate(
    individual: Individual[list[Gene]],
) -> tuple[Individual[list[Gene]]]:
    return (
        Individual[list[Gene]](
            genome=list(reversed(individual.genome)),
            fitness=Fitness(weights=individual.fitness.weights),
        ),
    )


def _dummy_select(
    population: Sequence[Individual[list[Gene]]],
    k: int,
) -> Sequence[Individual[list[Gene]]]:
    return list(population[:k])


def _register_slot_callable(
    toolbox: Toolbox[list[Gene]],
    slot: SlotName,
) -> None:
    match slot:
        case "clone":
            toolbox.register("clone", _dummy_clone)
        case "map":
            toolbox.register("map", _dummy_map)
        case "individual":
            toolbox.register("individual", _dummy_individual)
        case "population":
            toolbox.register("population", _dummy_population)
        case "evaluate":
            toolbox.register("evaluate", _dummy_evaluate)
        case "mate":
            toolbox.register("mate", _dummy_mate)
        case "mutate":
            toolbox.register("mutate", _dummy_mutate)
        case "select":
            toolbox.register("select", _dummy_select)
        case "select_parents":
            toolbox.register("select_parents", _dummy_select)
        case "select_survivors":
            toolbox.register("select_survivors", _dummy_select)


def _invoke_slot(toolbox: Toolbox[list[Gene]], slot: SlotName) -> object:
    match slot:
        case "clone":
            return toolbox.clone(
                Individual[list[Gene]](
                    genome=[1.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            )
        case "map":
            return list(
                toolbox.map(
                    lambda individual: _dummy_evaluate(
                        _StubEvaluationTask(individual)
                    ),
                    [
                        Individual[list[Gene]](
                            genome=[1.0],
                            fitness=Fitness(weights=(1.0,)),
                        )
                    ],
                )
            )
        case "individual":
            return toolbox.individual()
        case "population":
            return toolbox.population(1)
        case "evaluate":
            return toolbox.evaluate(
                _StubEvaluationTask(
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    )
                )
            )
        case "mate":
            return toolbox.mate(
                Individual[list[Gene]](
                    genome=[1.0],
                    fitness=Fitness(weights=(1.0,)),
                ),
                Individual[list[Gene]](
                    genome=[2.0],
                    fitness=Fitness(weights=(1.0,)),
                ),
            )
        case "mutate":
            return toolbox.mutate(
                Individual[list[Gene]](
                    genome=[1.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            )
        case "select":
            return toolbox.select(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    )
                ],
                1,
            )
        case "select_parents":
            return toolbox.select_parents(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    )
                ],
                1,
            )
        case "select_survivors":
            return toolbox.select_survivors(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    )
                ],
                1,
            )


def test_toolbox_initial_defaults() -> None:
    toolbox = Toolbox[list[Gene]]()
    assert toolbox.clone is copy.deepcopy
    assert toolbox.map is map


def test_default_clone_and_map_with_individuals() -> None:
    toolbox = Toolbox[list[Gene]]()

    original = Individual[list[Gene]](
        genome=[1.5, 2.5],
        fitness=Fitness(weights=(1.0,)),
    )
    cloned = toolbox.clone(original)
    assert cloned.genome == original.genome
    assert cloned is not original
    cloned.genome.append(9.0)
    assert list(original.genome) == [1.5, 2.5]

    individuals = [
        Individual[list[Gene]](
            genome=[1.0, 2.0],
            fitness=Fitness(weights=(1.0,)),
        ),
        Individual[list[Gene]](
            genome=[3.0, 4.0],
            fitness=Fitness(weights=(1.0,)),
        ),
    ]
    mapped = list(
        toolbox.map(
            lambda individual: _dummy_evaluate(
                _StubEvaluationTask(individual)
            ),
            individuals,
        )
    )
    assert mapped == [(3.0,), (7.0,)]


@pytest.mark.parametrize("slot", _UNREGISTERED_BY_DEFAULT_SLOTS)
def test_unregistered_default_slots_raise_not_implemented(
    slot: SlotName,
) -> None:
    toolbox = Toolbox[list[Gene]]()

    with pytest.raises(NotImplementedError, match=slot):
        _ = _invoke_slot(toolbox, slot)


def test_toolbox_slots_disallow_arbitrary_attributes() -> None:
    toolbox = Toolbox[list[Gene]]()

    with pytest.raises(AttributeError):
        _ = getattr(toolbox, "nonexistent_slot")  # pyright: ignore[reportAny]

    with pytest.raises(AttributeError):
        setattr(toolbox, "extra_slot", 123)


@pytest.mark.parametrize("slot", _ALL_SLOTS)
def test_register_and_invoke_each_slot(slot: SlotName) -> None:
    toolbox = Toolbox[list[Gene]]()
    _register_slot_callable(toolbox, slot)

    match slot:
        case "clone":
            original = Individual[list[Gene]](
                genome=[1.5, 2.5],
                fitness=Fitness(weights=(1.0,)),
            )
            cloned = toolbox.clone(original)
            assert cloned.genome == original.genome
            assert cloned is not original
        case "map":
            results = list(
                toolbox.map(
                    lambda individual_: _dummy_evaluate(
                        _StubEvaluationTask(individual_)
                    ),
                    [
                        Individual[list[Gene]](
                            genome=[1.0],
                            fitness=Fitness(weights=(1.0,)),
                        ),
                        Individual[list[Gene]](
                            genome=[2.0, 3.0],
                            fitness=Fitness(weights=(1.0,)),
                        ),
                    ],
                )
            )
            assert results == [(1.0,), (2.0,)]
        case "individual":
            individual = toolbox.individual()
            assert list(individual.genome) == [1.0, 2.0]
        case "population":
            population = toolbox.population(3)
            assert len(population) == 3
            assert [list(individual.genome) for individual in population] == [
                [0.0],
                [1.0],
                [2.0],
            ]
        case "evaluate":
            assert toolbox.evaluate(
                _StubEvaluationTask(
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    )
                )
            ) == (1.0,)
        case "mate":
            crossed_1, crossed_2 = toolbox.mate(
                Individual[list[Gene]](
                    genome=[1.0],
                    fitness=Fitness(weights=(1.0,)),
                ),
                Individual[list[Gene]](
                    genome=[2.0],
                    fitness=Fitness(weights=(1.0,)),
                ),
            )
            assert list(crossed_1.genome) == [1.0]
            assert list(crossed_2.genome) == [2.0]
        case "mutate":
            (mutated,) = toolbox.mutate(
                Individual[list[Gene]](
                    genome=[1.0, 2.0, 3.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            )
            assert list(mutated.genome) == [3.0, 2.0, 1.0]
        case "select":
            selected = toolbox.select(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                    Individual[list[Gene]](
                        genome=[2.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                    Individual[list[Gene]](
                        genome=[3.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                ],
                2,
            )
            assert [list(individual.genome) for individual in selected] == [
                [1.0],
                [2.0],
            ]
        case "select_parents":
            selected = toolbox.select_parents(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                    Individual[list[Gene]](
                        genome=[2.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                ],
                1,
            )
            assert [list(individual.genome) for individual in selected] == [
                [1.0]
            ]
        case "select_survivors":
            selected = toolbox.select_survivors(
                [
                    Individual[list[Gene]](
                        genome=[1.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                    Individual[list[Gene]](
                        genome=[2.0],
                        fitness=Fitness(weights=(1.0,)),
                    ),
                ],
                1,
            )
            assert [list(individual.genome) for individual in selected] == [
                [1.0]
            ]


def test_register_overwrites_existing_function() -> None:
    toolbox = Toolbox[list[Gene]]()
    first = Individual[list[Gene]](
        genome=[1.0],
        fitness=Fitness(weights=(1.0,)),
    )
    second = Individual[list[Gene]](
        genome=[2.0],
        fitness=Fitness(weights=(1.0,)),
    )

    def generate_first() -> Individual[list[Gene]]:
        return first

    def generate_second() -> Individual[list[Gene]]:
        return second

    toolbox.register("individual", generate_first)
    assert toolbox.individual() is first

    toolbox.register("individual", generate_second)
    assert toolbox.individual() is second


@pytest.mark.parametrize("slot", _ALL_SLOTS)
def test_unregister_restores_stub_and_allows_re_registration(
    slot: SlotName,
) -> None:
    toolbox = Toolbox[list[Gene]]()
    _register_slot_callable(toolbox, slot)

    toolbox.unregister(slot)

    with pytest.raises(NotImplementedError, match=slot):
        _ = _invoke_slot(toolbox, slot)

    _register_slot_callable(toolbox, slot)
    _ = _invoke_slot(toolbox, slot)


def test_build_toolbox_requires_individual_factory_or_gene_size() -> None:
    with pytest.raises(
        ValueError,
        match="Either 'individual_factory' or 'gene_size' must be provided.",
    ):
        _ = build_toolbox(_dummy_evaluate)


@pytest.mark.parametrize("bad_gene_size", [-1, -10])
def test_build_toolbox_rejects_negative_gene_size(bad_gene_size: int) -> None:
    with pytest.raises(ValueError, match="gene_size"):
        _ = build_toolbox(_dummy_evaluate, gene_size=bad_gene_size)


@pytest.mark.parametrize("bad_n", [-1, -5])
def test_build_toolbox_default_population_rejects_negative_n(
    bad_n: int,
) -> None:
    toolbox = build_toolbox(_dummy_evaluate, gene_size=3)

    with pytest.raises(ValueError, match="Population size 'n'"):
        _ = toolbox.population(bad_n)


@pytest.mark.parametrize(
    ("gene_size", "weights"),
    [
        (0, (1.0,)),
        (1, (1.0,)),
        (5, (1.0, -1.0)),
        (4, (0.5, -0.25, 2.0)),
    ],
)
def test_build_toolbox_default_individual_and_population(
    gene_size: int,
    weights: tuple[float, ...],
) -> None:
    toolbox = build_toolbox(
        _dummy_evaluate,
        weights=weights,
        gene_size=gene_size,
    )

    individual_a = toolbox.individual()
    individual_b = toolbox.individual()
    assert isinstance(individual_a, Individual)
    assert len(individual_a.genome) == gene_size
    assert all(
        isinstance(gene, float) and 0.0 <= gene < 1.0
        for gene in individual_a.genome
    )
    assert individual_a.fitness.weights == weights
    assert not individual_a.fitness.valid
    assert individual_a is not individual_b

    population = toolbox.population(4)
    assert len(population) == 4
    assert all(
        isinstance(individual, Individual)
        and len(individual.genome) == gene_size
        for individual in population
    )
    assert len({id(individual) for individual in population}) == 4


def test_build_toolbox_zero_population() -> None:
    toolbox = build_toolbox(_dummy_evaluate, gene_size=3)
    assert list(toolbox.population(0)) == []


def test_build_toolbox_custom_factories_without_gene_size() -> None:
    toolbox = build_toolbox(
        _dummy_evaluate,
        individual_factory=_dummy_individual,
        population_factory=_dummy_population,
    )

    assert list(toolbox.individual().genome) == [1.0, 2.0]
    assert [
        list(individual.genome) for individual in toolbox.population(2)
    ] == [
        [0.0],
        [1.0],
    ]


def test_build_toolbox_individual_factory_takes_precedence_over_gene_size() -> (
    None
):
    toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=10,
        individual_factory=_dummy_individual,
    )

    assert list(toolbox.individual().genome) == [1.0, 2.0]


def test_build_toolbox_wires_mate_and_mutate_operators() -> None:
    toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=2,
        mate_operator=_dummy_mate,
        mutate_operator=_dummy_mutate,
    )

    crossed_1, crossed_2 = toolbox.mate(
        Individual[list[Gene]](
            genome=[1.0, 2.0],
            fitness=Fitness(weights=(1.0,)),
        ),
        Individual[list[Gene]](
            genome=[3.0, 4.0],
            fitness=Fitness(weights=(1.0,)),
        ),
    )
    assert list(crossed_1.genome) == [1.0, 2.0]
    assert list(crossed_2.genome) == [3.0, 4.0]

    (mutated,) = toolbox.mutate(
        Individual[list[Gene]](
            genome=[1.0, 2.0],
            fitness=Fitness(weights=(1.0,)),
        )
    )
    assert list(mutated.genome) == [2.0, 1.0]


def test_build_toolbox_unregistered_optional_operators() -> None:
    toolbox = build_toolbox(_dummy_evaluate, gene_size=2)

    with pytest.raises(NotImplementedError, match="mate"):
        _ = toolbox.mate(
            Individual[list[Gene]](
                genome=[1.0, 2.0],
                fitness=Fitness(weights=(1.0,)),
            ),
            Individual[list[Gene]](
                genome=[3.0, 4.0],
                fitness=Fitness(weights=(1.0,)),
            ),
        )

    with pytest.raises(NotImplementedError, match="mutate"):
        _ = toolbox.mutate(
            Individual[list[Gene]](
                genome=[1.0, 2.0],
                fitness=Fitness(weights=(1.0,)),
            )
        )

    with pytest.raises(NotImplementedError, match="select"):
        _ = toolbox.select(
            [
                Individual[list[Gene]](
                    genome=[1.0, 2.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            ],
            1,
        )

    with pytest.raises(NotImplementedError, match="select_parents"):
        _ = toolbox.select_parents(
            [
                Individual[list[Gene]](
                    genome=[1.0, 2.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            ],
            1,
        )

    with pytest.raises(NotImplementedError, match="select_survivors"):
        _ = toolbox.select_survivors(
            [
                Individual[list[Gene]](
                    genome=[1.0, 2.0],
                    fitness=Fitness(weights=(1.0,)),
                )
            ],
            1,
        )


def test_build_toolbox_select_fallback_and_overrides() -> None:
    def select_all(
        population: Sequence[Individual[list[Gene]]],
        k: int,
    ) -> Sequence[Individual[list[Gene]]]:
        return list(population[:k])

    def select_parents_only(
        population: Sequence[Individual[list[Gene]]],
        k: int,
    ) -> Sequence[Individual[list[Gene]]]:
        return list(reversed(population))[:k]

    def select_survivors_only(
        population: Sequence[Individual[list[Gene]]],
        k: int,
    ) -> Sequence[Individual[list[Gene]]]:
        return list(population[-k:])

    sample = [
        Individual[list[Gene]](genome=[1.0], fitness=Fitness(weights=(1.0,))),
        Individual[list[Gene]](genome=[2.0], fitness=Fitness(weights=(1.0,))),
        Individual[list[Gene]](genome=[3.0], fitness=Fitness(weights=(1.0,))),
    ]

    fallback_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_operator=select_all,
    )
    assert [list(i.genome) for i in fallback_toolbox.select(sample, 2)] == [
        [1.0],
        [2.0],
    ]
    assert [
        list(i.genome) for i in fallback_toolbox.select_parents(sample, 2)
    ] == [
        [1.0],
        [2.0],
    ]
    assert [
        list(i.genome) for i in fallback_toolbox.select_survivors(sample, 2)
    ] == [
        [1.0],
        [2.0],
    ]

    parents_only_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_parents_operator=select_parents_only,
    )
    assert [
        list(i.genome) for i in parents_only_toolbox.select_parents(sample, 2)
    ] == [
        [3.0],
        [2.0],
    ]
    with pytest.raises(NotImplementedError, match="select"):
        _ = parents_only_toolbox.select(sample, 2)
    with pytest.raises(NotImplementedError, match="select_survivors"):
        _ = parents_only_toolbox.select_survivors(sample, 2)

    survivors_only_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_survivors_operator=select_survivors_only,
    )
    assert [
        list(i.genome)
        for i in survivors_only_toolbox.select_survivors(sample, 2)
    ] == [
        [2.0],
        [3.0],
    ]
    with pytest.raises(NotImplementedError, match="select"):
        _ = survivors_only_toolbox.select(sample, 2)
    with pytest.raises(NotImplementedError, match="select_parents"):
        _ = survivors_only_toolbox.select_parents(sample, 2)

    override_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_operator=select_all,
        select_parents_operator=select_parents_only,
        select_survivors_operator=select_survivors_only,
    )
    assert [list(i.genome) for i in override_toolbox.select(sample, 2)] == [
        [1.0],
        [2.0],
    ]
    assert [
        list(i.genome) for i in override_toolbox.select_parents(sample, 2)
    ] == [
        [3.0],
        [2.0],
    ]
    assert [
        list(i.genome) for i in override_toolbox.select_survivors(sample, 2)
    ] == [
        [2.0],
        [3.0],
    ]

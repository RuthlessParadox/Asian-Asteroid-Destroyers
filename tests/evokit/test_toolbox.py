from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import Individual, Toolbox, build_toolbox

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from asian_asteroid_destroyers.evokit import Population, SlotName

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


def _dummy_evaluate(
    individual: Individual,
    indices: int | Sequence[int],
) -> tuple[float, ...]:
    _ = indices
    return (float(sum(individual)),)


def _dummy_individual() -> Individual:
    return Individual([1.0, 2.0])


def _dummy_population(n: int) -> Population:
    return [Individual([float(i)]) for i in range(n)]


def _dummy_clone(individual: Individual) -> Individual:
    return Individual(individual)


def _dummy_map(
    function: Callable[[Individual], tuple[float, ...]],
    items: list[Individual],
) -> list[tuple[float, ...]]:
    _ = function
    results: list[tuple[float, ...]] = []
    for item in items:
        results.append((float(len(item)),))
    return results


def _dummy_mate(
    parent1: Individual,
    parent2: Individual,
) -> tuple[Individual, Individual]:
    return Individual(parent1), Individual(parent2)


def _dummy_mutate(individual: Individual) -> tuple[Individual]:
    return (Individual(reversed(individual)),)


def _dummy_select(population: Population, k: int) -> Population:
    return list(population[:k])


def _register_slot_callable(toolbox: Toolbox, slot: SlotName) -> None:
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


def _invoke_slot(toolbox: Toolbox, slot: SlotName) -> object:
    match slot:
        case "clone":
            return toolbox.clone(Individual([1.0]))
        case "map":
            return list(
                toolbox.map(
                    lambda individual: _dummy_evaluate(individual, 0),
                    [Individual([1.0])],
                )
            )
        case "individual":
            return toolbox.individual()
        case "population":
            return toolbox.population(1)
        case "evaluate":
            return toolbox.evaluate(Individual([1.0]), 0)
        case "mate":
            return toolbox.mate(Individual([1.0]), Individual([2.0]))
        case "mutate":
            return toolbox.mutate(Individual([1.0]))
        case "select":
            return toolbox.select([Individual([1.0])], 1)
        case "select_parents":
            return toolbox.select_parents([Individual([1.0])], 1)
        case "select_survivors":
            return toolbox.select_survivors([Individual([1.0])], 1)


def test_toolbox_initial_defaults() -> None:
    toolbox = Toolbox()
    assert toolbox.clone is copy.deepcopy
    assert toolbox.map is map


def test_default_clone_and_map_with_individuals() -> None:
    toolbox = Toolbox()

    original = Individual([1.5, 2.5])
    cloned = toolbox.clone(original)
    assert cloned == original
    assert cloned is not original
    cloned.append(9.0)
    assert list(original) == [1.5, 2.5]

    individuals = [Individual([1.0, 2.0]), Individual([3.0, 4.0])]
    mapped = list(
        toolbox.map(
            lambda individual: _dummy_evaluate(individual, 0),
            individuals,
        )
    )
    assert mapped == [(3.0,), (7.0,)]


@pytest.mark.parametrize("slot", _UNREGISTERED_BY_DEFAULT_SLOTS)
def test_unregistered_default_slots_raise_not_implemented(
    slot: SlotName,
) -> None:
    toolbox = Toolbox()

    with pytest.raises(NotImplementedError, match=slot):
        _ = _invoke_slot(toolbox, slot)


def test_toolbox_slots_disallow_arbitrary_attributes() -> None:
    toolbox = Toolbox()

    with pytest.raises(AttributeError):
        _ = getattr(toolbox, "nonexistent_slot")  # pyright: ignore[reportAny]

    with pytest.raises(AttributeError):
        setattr(toolbox, "extra_slot", 123)


@pytest.mark.parametrize("slot", _ALL_SLOTS)
def test_register_and_invoke_each_slot(slot: SlotName) -> None:
    toolbox = Toolbox()
    _register_slot_callable(toolbox, slot)

    match slot:
        case "clone":
            original = Individual([1.5, 2.5])
            cloned = toolbox.clone(original)
            assert cloned == original
            assert cloned is not original
        case "map":
            results = list(
                toolbox.map(
                    lambda individual_: _dummy_evaluate(individual_, 0),
                    [Individual([1.0]), Individual([2.0, 3.0])],
                )
            )
            assert results == [(1.0,), (2.0,)]
        case "individual":
            individual = toolbox.individual()
            assert list(individual) == [1.0, 2.0]
        case "population":
            population = toolbox.population(3)
            assert len(population) == 3
            assert [list(individual) for individual in population] == [
                [0.0],
                [1.0],
                [2.0],
            ]
        case "evaluate":
            assert toolbox.evaluate(Individual([1.0]), 0) == (1.0,)
        case "mate":
            crossed_1, crossed_2 = toolbox.mate(
                Individual([1.0]),
                Individual([2.0]),
            )
            assert list(crossed_1) == [1.0]
            assert list(crossed_2) == [2.0]
        case "mutate":
            (mutated,) = toolbox.mutate(Individual([1.0, 2.0, 3.0]))
            assert list(mutated) == [3.0, 2.0, 1.0]
        case "select":
            selected = toolbox.select(
                [Individual([1.0]), Individual([2.0]), Individual([3.0])],
                2,
            )
            assert [list(individual) for individual in selected] == [
                [1.0],
                [2.0],
            ]
        case "select_parents":
            selected = toolbox.select_parents(
                [Individual([1.0]), Individual([2.0])],
                1,
            )
            assert [list(individual) for individual in selected] == [[1.0]]
        case "select_survivors":
            selected = toolbox.select_survivors(
                [Individual([1.0]), Individual([2.0])],
                1,
            )
            assert [list(individual) for individual in selected] == [[1.0]]


def test_register_overwrites_existing_function() -> None:
    toolbox = Toolbox()
    first = Individual([1.0])
    second = Individual([2.0])

    def generate_first() -> Individual:
        return first

    def generate_second() -> Individual:
        return second

    toolbox.register("individual", generate_first)
    assert toolbox.individual() is first

    toolbox.register("individual", generate_second)
    assert toolbox.individual() is second


@pytest.mark.parametrize("slot", _ALL_SLOTS)
def test_unregister_restores_stub_and_allows_re_registration(
    slot: SlotName,
) -> None:
    toolbox = Toolbox()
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
    assert len(individual_a) == gene_size
    assert all(
        isinstance(gene, float) and 0.0 <= gene < 1.0 for gene in individual_a
    )
    assert individual_a.fitness.weights == weights
    assert not individual_a.fitness.valid
    assert individual_a is not individual_b

    population = toolbox.population(4)
    assert len(population) == 4
    assert all(
        isinstance(individual, Individual) and len(individual) == gene_size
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

    assert list(toolbox.individual()) == [1.0, 2.0]
    assert [list(individual) for individual in toolbox.population(2)] == [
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

    assert list(toolbox.individual()) == [1.0, 2.0]


def test_build_toolbox_wires_mate_and_mutate_operators() -> None:
    toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=2,
        mate_operator=_dummy_mate,
        mutate_operator=_dummy_mutate,
    )

    crossed_1, crossed_2 = toolbox.mate(
        Individual([1.0, 2.0]),
        Individual([3.0, 4.0]),
    )
    assert list(crossed_1) == [1.0, 2.0]
    assert list(crossed_2) == [3.0, 4.0]

    (mutated,) = toolbox.mutate(Individual([1.0, 2.0]))
    assert list(mutated) == [2.0, 1.0]


def test_build_toolbox_unregistered_optional_operators() -> None:
    toolbox = build_toolbox(_dummy_evaluate, gene_size=2)

    with pytest.raises(NotImplementedError, match="mate"):
        _ = toolbox.mate(Individual([1.0, 2.0]), Individual([3.0, 4.0]))

    with pytest.raises(NotImplementedError, match="mutate"):
        _ = toolbox.mutate(Individual([1.0, 2.0]))

    with pytest.raises(NotImplementedError, match="select"):
        _ = toolbox.select([Individual([1.0, 2.0])], 1)

    with pytest.raises(NotImplementedError, match="select_parents"):
        _ = toolbox.select_parents([Individual([1.0, 2.0])], 1)

    with pytest.raises(NotImplementedError, match="select_survivors"):
        _ = toolbox.select_survivors([Individual([1.0, 2.0])], 1)


def test_build_toolbox_select_fallback_and_overrides() -> None:
    def select_all(population: Population, k: int) -> Population:
        return list(population[:k])

    def select_parents_only(population: Population, k: int) -> Population:
        return list(reversed(population))[:k]

    def select_survivors_only(population: Population, k: int) -> Population:
        return list(population[-k:])

    sample = [Individual([1.0]), Individual([2.0]), Individual([3.0])]

    fallback_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_operator=select_all,
    )
    assert [list(i) for i in fallback_toolbox.select(sample, 2)] == [
        [1.0],
        [2.0],
    ]
    assert [list(i) for i in fallback_toolbox.select_parents(sample, 2)] == [
        [1.0],
        [2.0],
    ]
    assert [list(i) for i in fallback_toolbox.select_survivors(sample, 2)] == [
        [1.0],
        [2.0],
    ]

    parents_only_toolbox = build_toolbox(
        _dummy_evaluate,
        gene_size=1,
        select_parents_operator=select_parents_only,
    )
    assert [
        list(i) for i in parents_only_toolbox.select_parents(sample, 2)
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
        list(i) for i in survivors_only_toolbox.select_survivors(sample, 2)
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
    assert [list(i) for i in override_toolbox.select(sample, 2)] == [
        [1.0],
        [2.0],
    ]
    assert [list(i) for i in override_toolbox.select_parents(sample, 2)] == [
        [3.0],
        [2.0],
    ]
    assert [list(i) for i in override_toolbox.select_survivors(sample, 2)] == [
        [2.0],
        [3.0],
    ]

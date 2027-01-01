from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Individual,
    Toolbox,
    build_toolbox,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from asian_asteroid_destroyers.evokit import (
        EvaluationTask,
        GenomeArray,
        IndexArray,
        SelectionBatch,
    )


@dataclass(frozen=True)
class _DummyTask:
    genome: npt.NDArray[np.float64]
    evaluation_seed: int | Sequence[int] = 0
    pool_epoch: int = 0


def _make_individual(
    genome_values: Sequence[float],
    weights: tuple[float, ...] = (1.0,),
    fitness_values: tuple[float, ...] | None = None,
) -> Individual:
    return Individual(
        genome=np.asarray(genome_values, dtype=np.float64),
        fitness=Fitness(weights=weights, values=fitness_values),
    )


def _make_selection_batch(
    genomes: npt.NDArray[np.float64],
    fitness_values: npt.NDArray[np.float64],
    weights: tuple[float, ...] = (1.0,),
) -> SelectionBatch:
    size, genome_length = genomes.shape
    objective_count = len(weights)
    validity = np.ones(size, dtype=np.bool)

    class _Batch:
        @property
        def size(self) -> int:
            return size

        @property
        def genome_length(self) -> int:
            return genome_length

        @property
        def objective_count(self) -> int:
            return objective_count

        @property
        def weights(self) -> tuple[float, ...]:
            return weights

        @property
        def genomes(self) -> npt.NDArray[np.float64]:
            return genomes

        @property
        def fitness_values(self) -> npt.NDArray[np.float64]:
            return fitness_values

        @property
        def fitness_valid(self) -> npt.NDArray[np.bool]:
            return validity

    return _Batch()


@dataclass(frozen=True)
class _DummyInputs:
    genome: npt.NDArray[np.float64]
    task: EvaluationTask
    batch: SelectionBatch
    individual: Individual


def _make_dummy_inputs() -> _DummyInputs:
    genome = np.array([0.5], dtype=np.float64)
    return _DummyInputs(
        genome=genome,
        task=_DummyTask(genome=genome),
        batch=_make_selection_batch(
            genomes=np.array([[0.5]], dtype=np.float64),
            fitness_values=np.array([[1.0]], dtype=np.float64),
        ),
        individual=_make_individual([0.5]),
    )


def test_toolbox_unregistered_slots_raise_not_implemented_with_slot_name() -> (
    None
):
    toolbox = Toolbox()
    dummy = _make_dummy_inputs()

    invocations = [
        ("individual", lambda: toolbox.individual()),
        ("population", lambda: toolbox.population(1)),
        ("evaluate", lambda: toolbox.evaluate(dummy.task)),
        ("mate_batch", lambda: toolbox.mate_batch(dummy.genome, dummy.genome)),
        ("mutate_batch", lambda: toolbox.mutate_batch(dummy.genome)),
        (
            "select_parent_indices",
            lambda: toolbox.select_parent_indices(dummy.batch, 1),
        ),
        (
            "select_survivor_indices",
            lambda: toolbox.select_survivor_indices(dummy.batch, 1),
        ),
    ]

    for slot_name, call in invocations:
        with pytest.raises(NotImplementedError, match=slot_name):
            _ = call()

    toolbox.unregister("clone")
    with pytest.raises(NotImplementedError, match="clone"):
        _ = toolbox.clone(dummy.individual)

    toolbox.unregister("map")
    with pytest.raises(NotImplementedError, match="map"):
        _ = list(toolbox.map(lambda _task: (0.0,), []))


def test_toolbox_default_map_behaves_like_builtin_map() -> None:
    toolbox = Toolbox()
    tasks: list[EvaluationTask] = [
        _DummyTask(genome=np.array([1.0], dtype=np.float64)),
        _DummyTask(genome=np.array([2.5], dtype=np.float64)),
    ]

    results = list(
        toolbox.map(
            lambda task: (task.genome.item(0) * 2.0,),
            tasks,
        )
    )

    assert results == [(2.0,), (5.0,)]


def test_toolbox_default_clone_copies_genome_and_isolates_fitness() -> None:
    toolbox = Toolbox()
    original = _make_individual(
        genome_values=[1.0, 2.0],
        weights=(1.0, -1.0),
        fitness_values=(3.0, -4.0),
    )

    cloned = toolbox.clone(original)

    assert cloned is not original
    assert cloned.genome is not original.genome
    np.testing.assert_array_equal(cloned.genome, original.genome)

    cloned.genome[0] = 99.0
    assert original.genome.item(0) == 1.0

    cloned.fitness.invalidate()
    assert original.fitness.values == (3.0, -4.0)

    cloned.fitness.values = (10.0, -20.0)
    assert original.fitness.values == (3.0, -4.0)

    unevaluated = _make_individual([1.0, 2.0], weights=(1.0, -1.0))
    cloned_unevaluated = toolbox.clone(unevaluated)
    assert cloned_unevaluated is not unevaluated
    assert cloned_unevaluated.fitness.weights == (1.0, -1.0)
    assert cloned_unevaluated.fitness.values is None


def test_toolbox_register_replaces_and_isolates_instances() -> None:
    first = Toolbox()
    second = Toolbox()

    def evaluator_first(task_: EvaluationTask) -> tuple[float, ...]:
        return (float(task_.genome.sum()),)  # pyright: ignore[reportAny]

    def evaluator_second(task_: EvaluationTask) -> tuple[float, ...]:
        return (-float(task_.genome.sum()),)  # pyright: ignore[reportAny]

    first.register("evaluate", evaluator_first)
    second.register("evaluate", evaluator_second)

    task = _DummyTask(genome=np.array([1.0, 2.0], dtype=np.float64))
    assert first.evaluate(task) == (3.0,)
    assert second.evaluate(task) == (-3.0,)

    def _dummy_evaluate(task_: EvaluationTask) -> tuple[float, ...]:
        return (float(task_.genome.sum()) * 10,)  # pyright: ignore[reportAny]

    first.register("evaluate", _dummy_evaluate)
    assert first.evaluate(task) == (30.0,)
    assert second.evaluate(task) == (-3.0,)


def test_toolbox_register_all_slots() -> None:
    toolbox = Toolbox()
    calls: set[str] = set()

    def generate_individual() -> Individual:
        calls.add("individual")
        return _make_individual([1.0])

    def generate_population(n: int) -> Sequence[Individual]:
        calls.add("population")
        return [_make_individual([1.0]) for _ in range(n)]

    def evaluate(task: EvaluationTask) -> tuple[float, ...]:
        calls.add("evaluate")
        return (task.genome.item(0),)

    def mate_batch(
        genomes_a: npt.NDArray[np.float64],
        genomes_b: npt.NDArray[np.float64],
    ) -> None:
        calls.add("mate_batch")
        del genomes_a, genomes_b

    def mutate_batch(genomes: npt.NDArray[np.float64]) -> None:
        calls.add("mutate_batch")
        del genomes

    def select_indices(batch: SelectionBatch, k: int) -> npt.NDArray[np.intp]:
        calls.add(
            "select_parent_indices"
            if batch.size == 1
            else "select_survivor_indices"
        )
        return np.zeros(k, dtype=np.intp)

    def clone_custom(individual_: Individual) -> Individual:
        calls.add("clone")
        return individual_

    def map_custom(
        function: Callable[[EvaluationTask], tuple[float, ...]],
        tasks: list[EvaluationTask],
    ) -> list[tuple[float, ...]]:
        calls.add("map")
        return [function(task) for task in tasks]

    toolbox.register("individual", generate_individual)
    toolbox.register("population", generate_population)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate_batch", mate_batch)
    toolbox.register("mutate_batch", mutate_batch)
    toolbox.register("select_parent_indices", select_indices)
    toolbox.register("select_survivor_indices", select_indices)
    toolbox.register("clone", clone_custom)
    toolbox.register("map", map_custom)

    dummy_inputs = _make_dummy_inputs()
    individual = toolbox.individual()
    _ = toolbox.population(2)
    _ = toolbox.evaluate(dummy_inputs.task)
    toolbox.mate_batch(dummy_inputs.genome, dummy_inputs.genome)
    toolbox.mutate_batch(dummy_inputs.genome)
    _ = toolbox.select_parent_indices(dummy_inputs.batch, 1)
    two_row_batch = _make_selection_batch(
        genomes=np.array([[0.5], [0.5]], dtype=np.float64),
        fitness_values=np.array([[1.0], [1.0]], dtype=np.float64),
    )
    _ = toolbox.select_survivor_indices(two_row_batch, 1)
    _ = toolbox.clone(individual)
    _ = list(toolbox.map(evaluate, [dummy_inputs.task]))

    assert calls == {
        "individual",
        "population",
        "evaluate",
        "mate_batch",
        "mutate_batch",
        "select_parent_indices",
        "select_survivor_indices",
        "clone",
        "map",
    }


def test_toolbox_unregister_restores_stubs_for_all_slots() -> None:
    def _dummy_population(n: int) -> Sequence[Individual]:
        return [_make_individual([1.0]) for _ in range(n)]

    def _dummy_evaluate(_task: EvaluationTask) -> tuple[float, ...]:
        return (0.0,)

    def _dummy_mate_batch(
        _genomes_a: GenomeArray,
        _genomes_b: GenomeArray,
    ) -> None:
        pass

    def _dummy_mutate_batch(_genomes: GenomeArray) -> None:
        pass

    def _dummy_select_indices(_batch: SelectionBatch, k: int) -> IndexArray:
        return np.zeros(k, dtype=np.intp)

    def _dummy_clone(individual: Individual) -> Individual:
        return individual.copy()

    def _dummy_map(
        function: Callable[[EvaluationTask], tuple[float, ...]],
        tasks: list[EvaluationTask],
    ) -> list[tuple[float, ...]]:
        return [function(task) for task in tasks]

    toolbox = Toolbox()
    toolbox.register("individual", lambda: _make_individual([1.0]))
    toolbox.register("population", _dummy_population)
    toolbox.register("evaluate", _dummy_evaluate)
    toolbox.register("mate_batch", _dummy_mate_batch)
    toolbox.register("mutate_batch", _dummy_mutate_batch)
    toolbox.register("select_parent_indices", _dummy_select_indices)
    toolbox.register("select_survivor_indices", _dummy_select_indices)
    toolbox.register("clone", _dummy_clone)
    toolbox.register("map", _dummy_map)

    for slot in (
        "individual",
        "population",
        "evaluate",
        "mate_batch",
        "mutate_batch",
        "select_parent_indices",
        "select_survivor_indices",
        "clone",
        "map",
    ):
        toolbox.unregister(slot)

    dummy = _make_dummy_inputs()
    with pytest.raises(NotImplementedError, match="evaluate"):
        _ = toolbox.evaluate(dummy.task)
    with pytest.raises(NotImplementedError, match="clone"):
        _ = toolbox.clone(dummy.individual)
    with pytest.raises(NotImplementedError, match="map"):
        _ = list(toolbox.map(lambda _task: (0.0,), []))


def test_build_toolbox_requires_individual_factory_or_gene_size() -> None:
    with pytest.raises(
        ValueError,
        match="'individual_factory' or 'gene_size'",
    ):
        _ = build_toolbox(evaluation_function=lambda _task: (0.0,))


def test_build_toolbox_rejects_negative_gene_size() -> None:
    with pytest.raises(ValueError, match="'gene_size' must be non-negative"):
        _ = build_toolbox(
            evaluation_function=lambda _t: (0.0,),
            gene_size=-1,
        )


def test_build_toolbox_zero_gene_size_and_zero_population() -> None:
    toolbox = build_toolbox(
        evaluation_function=lambda _task: (0.0,),
        gene_size=0,
        rng=np.random.default_rng(42),
    )

    individual = toolbox.individual()
    assert individual.genome.shape == (0,)
    assert individual.genome.dtype == np.float64

    pop = toolbox.population(0)
    assert list(pop) == []


def test_build_toolbox_default_population_delegates_and_creates_distinct() -> (
    None
):
    counter = count(1)

    def individual_factory() -> Individual:
        return _make_individual([next(counter)])

    toolbox = build_toolbox(
        evaluation_function=lambda _task: (0.0,),
        individual_factory=individual_factory,
    )

    population = list(toolbox.population(3))

    assert next(counter) == 4
    assert len(population) == 3
    assert len({id(individual) for individual in population}) == 3
    assert [float(individual.genome.item(0)) for individual in population] == [
        1.0,
        2.0,
        3.0,
    ]


def test_build_toolbox_default_population_rejects_negative_size() -> None:
    toolbox = build_toolbox(
        evaluation_function=lambda _task: (0.0,),
        gene_size=2,
        rng=np.random.default_rng(0),
    )

    with pytest.raises(
        ValueError,
        match="Population size 'n' must be non-negative",
    ):
        _ = toolbox.population(-3)


def test_build_toolbox_works_without_explicit_rng() -> None:
    toolbox = build_toolbox(
        evaluation_function=lambda _t: (0.0,),
        gene_size=3,
    )

    individual = toolbox.individual()
    assert individual.genome.shape == (3,)
    assert np.issubdtype(individual.genome.dtype, np.floating)


def test_build_toolbox_rng_determinism_and_weights() -> None:
    weights = (1.0, -1.0)
    toolbox_a = build_toolbox(
        evaluation_function=lambda _task: (0.0, 0.0),
        weights=weights,
        gene_size=4,
        rng=np.random.default_rng(12345),
    )
    toolbox_b = build_toolbox(
        evaluation_function=lambda _task: (0.0, 0.0),
        weights=weights,
        gene_size=4,
        rng=np.random.default_rng(12345),
    )

    individual_a = toolbox_a.individual()
    individual_b = toolbox_b.individual()

    assert individual_a.fitness.weights == weights
    np.testing.assert_array_equal(individual_a.genome, individual_b.genome)


def test_build_toolbox_explicit_factories_and_optional_operators() -> None:
    custom_individual = _make_individual([7.0, 8.0])
    custom_population = [_make_individual([9.0])]
    observed: list[str] = []

    def individual_factory() -> Individual:
        observed.append("individual_factory")
        return custom_individual

    def population_factory(n: int) -> Sequence[Individual]:
        observed.append(f"population_factory:{n}")
        return custom_population

    def mate_batch(genomes_a: GenomeArray, genomes_b: GenomeArray) -> None:
        observed.append("mate_batch")
        del genomes_a, genomes_b

    def mutate_batch(genomes: GenomeArray) -> None:
        observed.append("mutate_batch")
        del genomes

    def select_parents(_batch: SelectionBatch, k: int) -> IndexArray:
        observed.append(f"select_parents:{k}")
        return np.zeros(k, dtype=np.intp)

    def select_survivors(_batch: SelectionBatch, k: int) -> IndexArray:
        observed.append(f"select_survivors:{k}")
        return np.zeros(k, dtype=np.intp)

    toolbox = build_toolbox(
        evaluation_function=lambda task: (task.genome.item(0),),
        gene_size=99,
        individual_factory=individual_factory,
        population_factory=population_factory,
        mate_batch_operator=mate_batch,
        mutate_batch_operator=mutate_batch,
        select_parent_indices_operator=select_parents,
        select_survivor_indices_operator=select_survivors,
    )

    dummy = _make_dummy_inputs()
    assert toolbox.individual() is custom_individual
    assert toolbox.population(1) is custom_population

    toolbox.mate_batch(dummy.genome, dummy.genome)
    toolbox.mutate_batch(dummy.genome)
    np.testing.assert_array_equal(
        toolbox.select_parent_indices(dummy.batch, 1),
        np.array([0], dtype=np.intp),
    )
    np.testing.assert_array_equal(
        toolbox.select_survivor_indices(dummy.batch, 1),
        np.array([0], dtype=np.intp),
    )

    assert observed == [
        "individual_factory",
        "population_factory:1",
        "mate_batch",
        "mutate_batch",
        "select_parents:1",
        "select_survivors:1",
    ]


def test_build_toolbox_optional_operators_remain_unregistered_when_omitted() -> (
    None
):
    toolbox = build_toolbox(
        evaluation_function=lambda _task: (0.0,),
        gene_size=2,
        rng=np.random.default_rng(0),
    )
    dummy = _make_dummy_inputs()

    with pytest.raises(NotImplementedError, match="mate_batch"):
        toolbox.mate_batch(dummy.genome, dummy.genome)
    with pytest.raises(NotImplementedError, match="mutate_batch"):
        toolbox.mutate_batch(dummy.genome)
    with pytest.raises(NotImplementedError, match="select_parent_indices"):
        _ = toolbox.select_parent_indices(dummy.batch, 1)
    with pytest.raises(NotImplementedError, match="select_survivor_indices"):
        _ = toolbox.select_survivor_indices(dummy.batch, 1)

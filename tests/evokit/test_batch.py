from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Individual,
    PopulationBatch,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.evokit import GenomeArray, Weights


def _make_individual(
    genome: list[float] | GenomeArray,
    weights: Weights = (1.0, -1.0),
    values: tuple[float, ...] | None = None,
) -> Individual:
    return Individual(
        genome=np.asarray(genome, dtype=np.float64),
        fitness=Fitness(weights=weights, values=values),
    )


def test_post_init_normalizes_strided_views() -> None:
    base_genomes = np.arange(12, dtype=np.float64).reshape(6, 2)
    base_fitness = np.arange(12, dtype=np.float64).reshape(6, 2) * 0.5

    strided_genomes = base_genomes[::2]
    strided_fitness = base_fitness[::2]
    assert not strided_genomes.flags["C_CONTIGUOUS"]
    assert not strided_fitness.flags["C_CONTIGUOUS"]

    fitness_valid = np.asarray([True, False, True], dtype=bool)

    batch = PopulationBatch(
        genomes=strided_genomes,
        fitness_values=strided_fitness,
        fitness_valid=fitness_valid,
        weights=(1.0, -1.0),
    )

    assert batch.genomes.flags["C_CONTIGUOUS"]
    assert batch.fitness_values.flags["C_CONTIGUOUS"]
    assert batch.fitness_valid.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(batch.genomes, base_genomes[::2])
    np.testing.assert_allclose(batch.fitness_values, base_fitness[::2])
    assert batch.fitness_valid.tolist() == [True, False, True]


@pytest.mark.parametrize(
    ("genome_shape", "fitness_shape", "valid_shape"),
    [
        ((), (1, 2), (1,)),
        ((3,), (3, 2), (3,)),
        ((2, 3, 1), (2, 2), (2,)),
        ((2, 3), (2,), (2,)),
        ((3, 3), (2, 2), (3,)),
        ((2, 3), (2, 1), (2,)),
        ((2, 3), (2, 2), (2, 1)),
        ((2, 3), (2, 2), (3,)),
    ],
)
def test_post_init_rejects_invalid_shapes(
    genome_shape: tuple[int, ...],
    fitness_shape: tuple[int, ...],
    valid_shape: tuple[int, ...],
) -> None:
    genomes = np.zeros(genome_shape, dtype=np.float64)
    fitness_values = np.zeros(fitness_shape, dtype=np.float64)
    fitness_valid = np.zeros(valid_shape, dtype=bool)

    with pytest.raises(ValueError):
        _ = PopulationBatch(
            genomes=genomes,
            fitness_values=fitness_values,
            fitness_valid=fitness_valid,
            weights=(1.0, -1.0),
        )


def test_post_init_rejects_invalid_weights() -> None:
    genomes = np.zeros((1, 2), dtype=np.float64)
    fitness_values = np.zeros((1, 1), dtype=np.float64)
    fitness_valid = np.asarray([False], dtype=bool)

    with pytest.raises(ValueError):
        _ = PopulationBatch(
            genomes=genomes,
            fitness_values=fitness_values,
            fitness_valid=fitness_valid,
            weights=(),
        )


def test_empty_and_properties() -> None:
    batch = PopulationBatch.empty(genome_length=4, weights=(1.0, -2.0))

    assert batch.size == 0
    assert batch.genome_length == 4
    assert batch.objective_count == 2
    assert batch.genomes.shape == (0, 4)
    assert batch.fitness_values.shape == (0, 2)
    assert batch.fitness_valid.shape == (0,)
    assert batch.weights == (1.0, -2.0)


def test_from_individuals_empty_cases() -> None:
    with pytest.raises(ValueError):
        _ = PopulationBatch.from_individuals([])

    batch = PopulationBatch.from_individuals([], weights=(1.0,))
    assert batch.size == 0
    assert batch.genome_length == 0
    assert batch.objective_count == 1
    assert batch.weights == (1.0,)


def test_from_individuals_infers_and_preserves_validity() -> None:
    weights = (1.0, -1.0)
    individuals = [
        _make_individual([1.0, 2.0], weights=weights, values=(10.0, -5.0)),
        _make_individual([3.0, 4.0], weights=weights, values=None),
        _make_individual([5.0, 6.0], weights=weights, values=(2.0, -1.0)),
    ]

    batch = PopulationBatch.from_individuals(individuals)

    assert batch.size == 3
    assert batch.genome_length == 2
    assert batch.objective_count == 2
    assert batch.weights == weights
    assert batch.fitness_valid.tolist() == [True, False, True]
    np.testing.assert_allclose(
        batch.genomes[1],  # pyright: ignore[reportAny]
        [3.0, 4.0],
    )
    np.testing.assert_allclose(
        batch.fitness_values[0],  # pyright: ignore[reportAny]
        [10.0, -5.0],
    )
    np.testing.assert_allclose(
        batch.fitness_values[2],  # pyright: ignore[reportAny]
        [2.0, -1.0],
    )


def test_from_individuals_infers_weights_when_first_invalid() -> None:
    weights = (1.0, -2.0)
    individuals = [
        _make_individual([1.0, 2.0], weights=weights, values=None),
        _make_individual([3.0, 4.0], weights=weights, values=(5.0, -6.0)),
    ]

    batch = PopulationBatch.from_individuals(individuals)

    assert batch.weights == weights
    assert batch.fitness_valid.tolist() == [False, True]
    np.testing.assert_allclose(
        batch.fitness_values[0],  # pyright: ignore[reportAny]
        [0.0, 0.0],
    )
    np.testing.assert_allclose(
        batch.fitness_values[1],  # pyright: ignore[reportAny]
        [5.0, -6.0],
    )


def test_from_individuals_explicit_matching_weights() -> None:
    weights = (2.0,)
    individuals = [_make_individual([1.0], weights=weights, values=(3.0,))]

    batch = PopulationBatch.from_individuals(individuals, weights=weights)
    assert batch.weights == weights
    assert batch.fitness_valid.tolist() == [True]


def test_from_individuals_rejects_mismatches_and_0d_genome() -> None:
    weights = (1.0, -1.0)

    zero_dimensions = Individual(
        genome=np.asarray(1.0, dtype=np.float64),
        fitness=Fitness(weights=weights),
    )
    with pytest.raises(ValueError):
        _ = PopulationBatch.from_individuals([zero_dimensions])

    bad_length = [
        _make_individual([1.0, 2.0], weights=weights),
        _make_individual([3.0], weights=weights),
    ]
    with pytest.raises(ValueError):
        _ = PopulationBatch.from_individuals(bad_length)

    bad_weights = [
        _make_individual([1.0, 2.0], weights=(1.0, -1.0)),
        _make_individual([3.0, 4.0], weights=(1.0,)),
    ]
    with pytest.raises(ValueError):
        _ = PopulationBatch.from_individuals(bad_weights)

    explicit_conflict = [
        _make_individual([1.0, 2.0], weights=(1.0, -1.0)),
    ]
    with pytest.raises(ValueError):
        _ = PopulationBatch.from_individuals(explicit_conflict, weights=(1.0,))


def test_to_individuals_round_trip_and_isolation() -> None:
    weights = (1.0, -1.0)
    batch = PopulationBatch.from_individuals(
        [
            _make_individual([1.0, 2.0], weights=weights, values=(5.0, -2.0)),
            _make_individual([3.0, 4.0], weights=weights, values=None),
        ]
    )

    individuals = batch.to_individuals()
    assert len(individuals) == 2
    assert individuals[0].fitness.valid
    assert individuals[0].fitness.values == (5.0, -2.0)
    assert not individuals[1].fitness.valid
    assert individuals[1].fitness.values is None

    individuals[0].genome[0] = 999.0
    individuals[0].fitness.invalidate()

    assert batch.genomes[0, 0] == 1.0
    assert batch.fitness_valid.item(0)
    assert batch.fitness_values[0, 0] == 5.0


def test_concatenate_success_and_empty_batches() -> None:
    weights = (1.0,)
    batch_1 = PopulationBatch.from_individuals(
        [_make_individual([1.0, 2.0], weights=weights, values=(1.0,))]
    )
    empty_same_width = PopulationBatch.empty(genome_length=2, weights=weights)
    batch_2 = PopulationBatch.from_individuals(
        [_make_individual([3.0, 4.0], weights=weights, values=(2.0,))]
    )

    merged = PopulationBatch.concatenate([batch_1, empty_same_width, batch_2])
    assert merged.size == 2
    assert merged.genome_length == 2
    np.testing.assert_allclose(merged.genomes, [[1.0, 2.0], [3.0, 4.0]])
    assert merged.fitness_valid.tolist() == [True, True]
    assert merged.genomes.flags["C_CONTIGUOUS"]


def test_concatenate_rejects_empty_and_mismatched_batches() -> None:
    with pytest.raises(ValueError):
        _ = PopulationBatch.concatenate([])

    batch_1 = PopulationBatch.from_individuals(
        [_make_individual([1.0, 2.0], weights=(1.0,))]
    )
    different_weights = PopulationBatch.from_individuals(
        [_make_individual([3.0, 4.0], weights=(-1.0,))]
    )
    different_genome_lengths = PopulationBatch.from_individuals(
        [_make_individual([3.0], weights=(1.0,))]
    )

    with pytest.raises(ValueError):
        _ = PopulationBatch.concatenate([batch_1, different_weights])
    with pytest.raises(ValueError):
        _ = PopulationBatch.concatenate([batch_1, different_genome_lengths])


def test_clone_rows_indexing_and_isolation() -> None:
    weights = (1.0,)
    batch = PopulationBatch.from_individuals(
        [
            _make_individual([1.0], weights=weights, values=(10.0,)),
            _make_individual([2.0], weights=weights, values=(20.0,)),
            _make_individual([3.0], weights=weights, values=(30.0,)),
        ]
    )

    empty_clone = batch.clone_rows(np.empty(0, dtype=np.intp))
    assert empty_clone.size == 0
    assert empty_clone.genome_length == 1

    indices = np.asarray([2, 0, 2, -1], dtype=np.intp)
    cloned = batch.clone_rows(indices)
    assert cloned.size == 4
    assert cloned.weights == weights
    np.testing.assert_allclose(cloned.genomes, [[3.0], [1.0], [3.0], [3.0]])

    cloned.genomes[0, 0] = -999.0
    cloned.fitness_values[0, 0] = -999.0
    cloned.fitness_valid[0] = False
    assert batch.genomes[2, 0] == 3.0
    assert batch.fitness_values[2, 0] == 30.0
    assert batch.fitness_valid.item(2)

    with pytest.raises(IndexError):
        _ = batch.clone_rows(np.asarray([3], dtype=np.intp))


def test_invalidate_and_invalid_indices() -> None:
    weights = (1.0,)
    batch = PopulationBatch.from_individuals(
        [
            _make_individual([1.0], weights=weights, values=(1.0,)),
            _make_individual([2.0], weights=weights, values=(2.0,)),
            _make_individual([3.0], weights=weights, values=(3.0,)),
            _make_individual([4.0], weights=weights, values=(4.0,)),
        ]
    )

    assert batch.invalid_indices().tolist() == []

    batch.invalidate(np.asarray([False, False, False, False], dtype=np.bool_))
    assert batch.invalid_indices().tolist() == []

    batch.invalidate(np.empty(0, dtype=np.intp))
    assert batch.invalid_indices().tolist() == []

    mask = np.asarray([False, True, False, True], dtype=bool)
    batch.invalidate(mask)
    assert batch.invalid_indices().tolist() == [1, 3]

    batch.invalidate(np.asarray([0], dtype=np.intp))
    assert batch.invalid_indices().tolist() == [0, 1, 3]

    with pytest.raises(IndexError):
        batch.invalidate(np.asarray([99], dtype=np.intp))

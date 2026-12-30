from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from asian_asteroid_destroyers.evokit import Fitness, Individual

if TYPE_CHECKING:
    import numpy.typing as npt


def _make_individual(
    genome: npt.NDArray[np.float64] | None = None,
    weights: tuple[float, ...] = (1.0, -1.0),
    values: tuple[float, ...] | None = (0.5, -0.25),
) -> Individual:
    resolved_genome = (
        np.array([1.0, 2.0, 3.0], dtype=np.float64)
        if genome is None
        else genome
    )
    return Individual(
        genome=resolved_genome,
        fitness=Fitness(weights=weights, values=values),
    )


def test_copy_clones_genome_and_valid_fitness() -> None:
    original = _make_individual(weights=(1.0, -2.0), values=(10.0, -4.0))

    cloned = original.copy()

    assert cloned is not original
    assert cloned != original
    np.testing.assert_array_equal(cloned.genome, original.genome)
    assert cloned.fitness.weights == original.fitness.weights
    assert cloned.fitness.values == original.fitness.values
    assert cloned.fitness.valid is True

    original.genome[0] = 99.0
    original.fitness.invalidate()
    assert cloned.genome[0] == 1.0
    assert cloned.fitness.valid is True
    assert cloned.fitness.values == (10.0, -4.0)


def test_copy_clones_unevaluated_fitness() -> None:
    original = _make_individual(weights=(1.0,), values=None)

    cloned = original.copy()

    assert cloned is not original
    assert cloned.fitness.weights == (1.0,)
    assert cloned.fitness.values is None
    assert cloned.fitness.valid is False

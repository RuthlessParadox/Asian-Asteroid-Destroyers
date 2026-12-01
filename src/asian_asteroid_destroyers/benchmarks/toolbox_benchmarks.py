from __future__ import annotations

import pytest

from asian_asteroid_destroyers.evokit.toolbox import (
    Toolbox,
    build_toolbox,
)


def evaluate(individual, seed: int) -> tuple[float, ...]:
    _ = seed
    return (sum(gene * gene for gene in individual),)


@pytest.mark.benchmark(group="toolbox")
def test_build_toolbox(benchmark) -> None:
    result = benchmark(
        build_toolbox,
        evaluation_function=evaluate,
        gene_size=123,
    )
    assert isinstance(result, Toolbox)


@pytest.mark.benchmark(group="toolbox")
def test_create_individual(benchmark, toolbox) -> None:
    result = benchmark(toolbox.individual)
    assert len(result) == 123


@pytest.mark.benchmark(group="toolbox")
def test_clone_individual(benchmark, toolbox) -> None:
    individual = toolbox.individual()
    result = benchmark(toolbox.clone, individual)
    assert result == individual
    assert result is not individual


@pytest.mark.benchmark(group="toolbox")
@pytest.mark.parametrize("population_size", [50, 100, 250, 500, 1000])
def test_create_population(
    benchmark,
    toolbox,
    population_size: int,
) -> None:
    result = benchmark(toolbox.population, population_size)
    assert len(result) == population_size

from __future__ import annotations

import pytest

from asian_asteroid_destroyers.evokit.toolbox import Toolbox


@pytest.mark.benchmark(group="variation")
def test_crossover(benchmark, toolbox: Toolbox) -> None:
    first = toolbox.individual()
    second = toolbox.individual()

    def setup():
        return toolbox.clone(first)

    def run_mutation(individual):
        return toolbox.mutate(individual)

    result = benchmark.pedantic(
        run_mutation,
        setup=setup,
        rounds=20,
        iterations=1,
    )
    assert len(result[0]) == 1

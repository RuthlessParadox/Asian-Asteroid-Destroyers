from __future__ import annotations

import pytest

from asian_asteroid_destroyers.evokit.algorithms import (
    run_simple_evolution,
)
from asian_asteroid_destroyers.evokit.toolbox import Toolbox


@pytest.mark.benchmark(group="evolution")
@pytest.mark.parametrize(
    ("population_size", "evolution_size"),
    [(50, 10), (100, 10), (250, 10), (500, 10), (100, 50)],
)
def test_simple_evolution(
    benchmark,
    toolbox: Toolbox,
    population_size: int,
    generations: int,
) -> None:
    result = benchmark(
        run_simple_evolution,
        toolbox,
        0.65,
        0.4,
        generations,
        population_size,
        seed=42,
    )
    assert len(result.final_population) == population_size

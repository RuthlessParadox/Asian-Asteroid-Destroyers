from __future__ import annotations

import pytest

from asian_asteroid_destroyers.evokit.toolbox import Toolbox


@pytest.mark.benchmark(group="selection")
@pytest.mark.parametrize("population_size", [50, 100, 250, 500, 1000])
def test_tournament_selection(
    benchmark,
    toolbox: Toolbox,
    evaluated_population,
    population_size: int,
) -> None:
    population = evaluated_population[:population_size]
    result = benchmark(
        toolbox.select,
        population,
        population_size,
    )
    assert len(result) == population_size

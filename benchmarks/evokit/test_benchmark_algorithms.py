from __future__ import annotations

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from asian_asteroid_destroyers.evokit import (
    Toolbox,
    TrainingResult,
    run_nsga_evolution,
)


@pytest.mark.benchmark(group="evolution")
@pytest.mark.parametrize(
    ("population_size", "generations"),
    [(10, 1)],
)
def test_nsga_evolution(
    benchmark: BenchmarkFixture,
    dummy_toolbox: Toolbox,
    population_size: int,
    generations: int,
) -> None:
    _: TrainingResult = (  # pyright: ignore[reportUnknownVariableType]
        benchmark(
            run_nsga_evolution,
            dummy_toolbox,
            0.65,
            0.4,
            generations,
            population_size,
            seed=42,
        )
    )

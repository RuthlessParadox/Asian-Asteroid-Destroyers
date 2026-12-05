from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import run_nsga_evolution

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

    from asian_asteroid_destroyers.evokit import Toolbox


@pytest.mark.benchmark(group="evolution-algorithm")
@pytest.mark.parametrize(
    ("generations", "population_size"),
    [
        (1, 10),
        (5, 10),
        (10, 10),
        (5, 25),
        (5, 50),
    ],
)
def test_run_nsga_evolution(
    benchmark: BenchmarkFixture,
    dummy_toolbox: Toolbox,
    generations: int,
    population_size: int,
) -> None:
    _ = (  # pyright: ignore[reportUnknownVariableType]
        benchmark(
            run_nsga_evolution,
            toolbox=dummy_toolbox,
            cx_pb=0.65,
            mut_pb=0.4,
            generations=generations,
            population_size=population_size,
            seed=42,
            workers=1,
        )
    )

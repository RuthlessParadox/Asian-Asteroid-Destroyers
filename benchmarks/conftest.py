from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit.crossover import cx_two_point
from asian_asteroid_destroyers.evokit.mutation import mut_gaussian
from asian_asteroid_destroyers.evokit.selection import sel_tournament
from asian_asteroid_destroyers.evokit.toolbox import build_toolbox

if TYPE_CHECKING:
    from asian_asteroid_destroyers.evokit.individual import Individual
    from asian_asteroid_destroyers.evokit.toolbox import Toolbox


def evaluate(individual: Individual, seed: int) -> tuple[float, ...]:
    _ = seed
    return (sum(gene * gene for gene in individual),)


@pytest.fixture
def toolbox() -> Toolbox:
    return build_toolbox(
        evaluation_function=evaluate,
        gene_size=123,
        mate_operator=cx_two_point(),
        mutate_operator=mut_gaussian(0.0, 0.1, 0.2),
        select_parents_operator=sel_tournament(3),
        select_survivors_operator=sel_tournament(3),
    )


@pytest.fixture
def evaluated_population(toolbox: Toolbox):
    population = toolbox.population(250)
    for individual in population:
        individual.fitness.values = toolbox.evaluate(individual, 0)
    return population

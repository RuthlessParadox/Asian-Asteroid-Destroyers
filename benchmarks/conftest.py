import pytest

from asian_asteroid_destroyers.evokit.individual import Individual
from asian_asteroid_destroyers.evokit.toolbox import Toolbox, build_toolbox


def evaluate(individual: Individual, seed: int) -> tuple[float, ...]:
    _ = seed
    return (sum(gene * gene for gene in individual),)


@pytest.fixture
def toolbox() -> Toolbox:
    return build_toolbox(evaluation_function=evaluate, gene_size=123)


@pytest.fixture
def evaluated_population(toolbox: Toolbox):
    population = toolbox.population(250)
    for individual in population:
        individual.fitness.values = toolbox.evaluate(individual, 0)
    return population

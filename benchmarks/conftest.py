from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import (
    build_toolbox,
    get_individual_class,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.evokit import (
        CrossoverOperator,
        FitnessEvaluator,
        IndividualGenerator,
        MutationOperator,
        Population,
        SelectionOperator,
    )
    from asian_asteroid_destroyers.evokit.individual import Individual
    from asian_asteroid_destroyers.evokit.toolbox import Toolbox


@pytest.fixture
def dummy_cx() -> CrossoverOperator:
    def dummy_closure(
        individual_1: Individual,
        individual_2: Individual,
    ) -> tuple[Individual, Individual]:
        return individual_1, individual_2

    return dummy_closure


@pytest.fixture
def dummy_mut() -> MutationOperator:
    def dummy_closure(individual_1: Individual) -> tuple[Individual]:
        return (individual_1,)

    return dummy_closure


@pytest.fixture
def dummy_sel() -> SelectionOperator:
    def dummy_closure(population: Population, _k: int) -> Population:
        return population

    return dummy_closure


@pytest.fixture
def dummy_evaluator() -> FitnessEvaluator:
    def dummy_closure(
        _individual_1: Individual,
        _seed: int | Sequence[int],
    ) -> tuple[float, ...]:
        return (0.0,)

    return dummy_closure


@pytest.fixture
def dummy_individual_generator() -> IndividualGenerator:
    individual_class = get_individual_class((1.0,))

    def dummy_closure() -> Individual:
        return individual_class([0.0])

    return dummy_closure


@pytest.fixture
def dummy_toolbox(
    dummy_cx: CrossoverOperator,
    dummy_mut: MutationOperator,
    dummy_sel: SelectionOperator,
    dummy_individual_generator: IndividualGenerator,
    dummy_evaluator: FitnessEvaluator,
) -> Toolbox:
    return build_toolbox(
        evaluation_function=dummy_evaluator,
        gene_size=0,
        mate_operator=dummy_cx,
        mutate_operator=dummy_mut,
        select_parents_operator=dummy_sel,
        select_survivors_operator=dummy_sel,
        select_operator=dummy_sel,
        individual_factory=dummy_individual_generator,
    )

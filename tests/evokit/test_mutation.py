from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    flatten_chromosome,
)
from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    mut_fuzzy_gaussian,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.chromosomes import MFParam

_INDIVIDUAL_WEIGHTS = (1.0,)
_PARAM_MIN = -1.5
_PARAM_MAX = 1.5
_MIN_MF_WIDTH = 0.05


def _make_individual(genes: list[float]) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=list(genes),
        fitness=Fitness(weights=_INDIVIDUAL_WEIGHTS),
    )


def _make_rule(
    *,
    coefficient_count: int = 2,
    gate: float = 0.25,
    offset: float = 0.1,
) -> RuleGene:
    return RuleGene(
        antecedents=[(0, 0)],
        consequent_coefficients=[
            0.2 * (index + 1) for index in range(coefficient_count)
        ],
        consequent_offset=offset,
        activation_gate=gate,
    )


def _make_subsystem(
    *,
    include_triangular: bool = True,
    include_trapezoidal: bool = True,
    rules: list[RuleGene] | None = None,
    inputs_count: int = 2,
) -> SubsystemChromosome:
    membership_function_pool: list[MFParam] = []
    if include_triangular:
        membership_function_pool.append(
            MFParamTriangular(left=-0.5, center=0.0, right=0.5)
        )
    if include_trapezoidal:
        membership_function_pool.append(
            MFParamTrapezoidal(
                left_base=-0.8,
                left_peak=-0.3,
                right_peak=0.3,
                right_base=0.8,
            )
        )
    resolved_rules = [_make_rule()] if rules is None else rules
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=membership_function_pool,
        rules=resolved_rules,
    )


def _make_chromosome(nodes: tuple[SubsystemNode, ...]) -> ControllerChromosome:
    return ControllerChromosome(nodes=nodes)


def _default_chromosome() -> ControllerChromosome:
    node_a = SubsystemNode(
        name="node_a",
        scope="ship",
        input_keys=("x", "y"),
        subsystem=_make_subsystem(
            include_triangular=True,
            include_trapezoidal=True,
            rules=[_make_rule(coefficient_count=2, gate=0.2)],
        ),
    )
    node_b = SubsystemNode(
        name="node_b",
        scope="per_asteroid",
        input_keys=("dx", "dy", "distance"),
        subsystem=_make_subsystem(
            include_triangular=True,
            include_trapezoidal=False,
            rules=[
                _make_rule(coefficient_count=3, gate=0.8),
                _make_rule(coefficient_count=1, gate=0.5),
            ],
            inputs_count=3,
        ),
        role="threat",
    )
    return _make_chromosome((node_a, node_b))


def _gate_positions(chromosome: ControllerChromosome) -> list[int]:
    positions: list[int] = []
    index = 0
    for node in chromosome.nodes:
        subsystem = node.subsystem
        for membership_function in subsystem.membership_function_pool:
            index += membership_function.gene_count
        for rule in subsystem.rules:
            index += len(rule.consequent_coefficients) + 1
            positions.append(index)
            index += 1
    return positions


def test_mutates_in_place_and_returns_same_individual_tuple() -> None:
    chromosome = _default_chromosome()
    base_genes = flatten_chromosome(chromosome)
    individual = _make_individual(base_genes)

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(42),
        independent_probability=0.5,
        gate_flip_probability=0.5,
    )
    result = mutator(individual)

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert result[0] is individual
    assert len(individual.genome) == len(base_genes)
    assert all(
        isinstance(gene, float) and math.isfinite(gene)
        for gene in individual.genome
    )


def test_same_seed_is_deterministic_and_different_seeds_can_differ() -> None:
    chromosome = _default_chromosome()
    seed_genes = flatten_chromosome(chromosome)

    individual_a_1 = _make_individual(list(seed_genes))
    individual_a_2 = _make_individual(list(seed_genes))
    individual_b = _make_individual(list(seed_genes))

    mutator_a_1 = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(12345),
        independent_probability=0.5,
        gate_flip_probability=0.5,
    )
    mutator_a_2 = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(12345),
        independent_probability=0.5,
        gate_flip_probability=0.5,
    )
    mutator_b = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(99999),
        independent_probability=0.5,
        gate_flip_probability=0.5,
    )

    _ = mutator_a_1(individual_a_1)
    _ = mutator_a_2(individual_a_2)
    _ = mutator_b(individual_b)

    assert individual_a_1.genome == individual_a_2.genome
    assert individual_a_1.genome != individual_b.genome


def test_zero_probabilities_skip_random_changes_but_still_repair_genome() -> (
    None
):
    chromosome = _default_chromosome()
    gate_positions = set(_gate_positions(chromosome))

    genes = flatten_chromosome(chromosome)
    for i in range(len(genes)):
        if i not in gate_positions:
            genes[i] = 5.0 if i % 2 == 0 else -5.0
    genes[0], genes[1], genes[2] = 0.4, 0.41, 0.42

    individual = _make_individual(genes)
    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(7),
        mu=0.5,
        sigma=1.0,
        independent_probability=0.0,
        gate_flip_probability=0.0,
    )
    _ = mutator(individual)

    for i, value in enumerate(individual.genome):
        if i in gate_positions:
            assert 0.0 <= value <= 1.0
        elif i >= 11:
            if i in (14, 15, 16, 17):
                assert _PARAM_MIN <= value <= _PARAM_MAX

    assert individual.genome[1] >= individual.genome[0] + _MIN_MF_WIDTH - 1e-12
    assert individual.genome[2] >= individual.genome[1] + _MIN_MF_WIDTH - 1e-12


def test_gate_flip_probability_one_flips_gates_without_gaussian_noise() -> (
    None
):
    chromosome = _default_chromosome()
    gate_positions = _gate_positions(chromosome)
    gate_set = set(gate_positions)

    initial_genes = flatten_chromosome(chromosome)
    for position in gate_positions:
        initial_genes[position] = 0.25

    individual = _make_individual(list(initial_genes))
    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(21),
        mu=0.5,
        sigma=0.2,
        independent_probability=0.0,
        gate_flip_probability=1.0,
    )
    _ = mutator(individual)

    for position in gate_positions:
        assert individual.genome[position] == pytest.approx(0.75)

    non_gate_indices = [
        i for i in range(len(initial_genes)) if i not in gate_set
    ]
    for i in non_gate_indices:
        assert individual.genome[i] == pytest.approx(initial_genes[i])


def test_out_of_range_gate_flip_is_clamped_to_unit_interval() -> None:
    chromosome = _make_chromosome(
        (
            SubsystemNode(
                name="gate_clamp",
                scope="ship",
                input_keys=("x",),
                subsystem=_make_subsystem(
                    include_triangular=False,
                    include_trapezoidal=False,
                    rules=[
                        _make_rule(coefficient_count=1, gate=-0.2),
                        _make_rule(coefficient_count=1, gate=1.3),
                    ],
                ),
            ),
        )
    )
    individual = _make_individual([0.1, 0.0, -0.2, 0.1, 0.0, 1.3])

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(55),
        independent_probability=0.0,
        gate_flip_probability=1.0,
    )
    _ = mutator(individual)

    assert individual.genome[2] == pytest.approx(1.0)
    assert individual.genome[5] == pytest.approx(0.0)


def test_independent_probability_one_perturbs_non_gates_and_respects_mu() -> (
    None
):
    chromosome = _make_chromosome(
        (
            SubsystemNode(
                name="mu_check",
                scope="ship",
                input_keys=("x",),
                subsystem=_make_subsystem(
                    include_triangular=False,
                    include_trapezoidal=False,
                    rules=[
                        _make_rule(coefficient_count=2, gate=0.4, offset=0.0)
                    ],
                ),
            ),
        )
    )
    base_genes = [0.0, 0.0, 0.0, 0.4]
    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(314),
        mu=0.3,
        sigma=0.02,
        independent_probability=1.0,
        gate_flip_probability=0.0,
    )

    non_gate_deltas: list[float] = []
    for _ in range(25):
        individual = _make_individual(list(base_genes))
        _ = mutator(individual)
        assert individual.genome[3] == pytest.approx(0.4)
        for index in (0, 1, 2):
            assert _PARAM_MIN <= individual.genome[index] <= _PARAM_MAX
            non_gate_deltas.append(
                individual.genome[index] - base_genes[index]
            )

    assert sum(non_gate_deltas) / len(non_gate_deltas) > 0.2


def test_exact_index_alignment_across_multi_node_chromosome() -> None:
    chromosome = _default_chromosome()
    gate_positions = _gate_positions(chromosome)
    gate_set = set(gate_positions)

    assert gate_positions == [10, 18, 21]

    initial_genes = flatten_chromosome(chromosome)
    individual = _make_individual(list(initial_genes))

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(77),
        independent_probability=0.0,
        gate_flip_probability=1.0,
    )
    _ = mutator(individual)

    for index, value in enumerate(individual.genome):
        if index in gate_set:
            assert value == pytest.approx(1.0 - initial_genes[index])
        else:
            assert value == pytest.approx(initial_genes[index])


def test_repeated_calls_on_same_mutator_advance_rng_state() -> None:
    chromosome = _default_chromosome()
    genes = flatten_chromosome(chromosome)

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(2026),
        independent_probability=0.5,
        gate_flip_probability=0.5,
    )

    first = _make_individual(list(genes))
    second = _make_individual(list(genes))

    _ = mutator(first)
    _ = mutator(second)

    assert first.genome != second.genome


def test_empty_chromosome_handles_empty_individual() -> None:
    empty_chromosome = _make_chromosome(())
    assert flatten_chromosome(empty_chromosome) == []

    individual = _make_individual([])
    mutator = mut_fuzzy_gaussian(
        empty_chromosome,
        np.random.default_rng(1),
        independent_probability=1.0,
        gate_flip_probability=1.0,
    )
    (returned,) = mutator(individual)

    assert returned is individual
    assert individual.genome == []


def test_subsystem_with_zero_rules_has_no_gates() -> None:
    chromosome = _make_chromosome(
        (
            SubsystemNode(
                name="no_rules",
                scope="ship",
                input_keys=("x",),
                subsystem=_make_subsystem(
                    include_triangular=True,
                    include_trapezoidal=False,
                    rules=[],
                ),
            ),
        )
    )
    genes = flatten_chromosome(chromosome)
    individual = _make_individual(list(genes))

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(8),
        independent_probability=0.5,
        gate_flip_probability=1.0,
    )
    _ = mutator(individual)

    assert len(individual.genome) == len(genes)
    assert all(
        _PARAM_MIN <= value <= _PARAM_MAX for value in individual.genome
    )


def test_subsystem_with_zero_mfs_still_flips_gates() -> None:
    chromosome = _make_chromosome(
        (
            SubsystemNode(
                name="no_mfs",
                scope="ship",
                input_keys=("x",),
                subsystem=_make_subsystem(
                    include_triangular=False,
                    include_trapezoidal=False,
                    rules=[_make_rule(coefficient_count=1, gate=0.3)],
                ),
            ),
        )
    )
    individual = _make_individual([0.2, 0.1, 0.3])

    mutator = mut_fuzzy_gaussian(
        chromosome,
        np.random.default_rng(9),
        independent_probability=0.0,
        gate_flip_probability=1.0,
    )
    _ = mutator(individual)

    assert individual.genome[0] == pytest.approx(0.2)
    assert individual.genome[1] == pytest.approx(0.1)
    assert individual.genome[2] == pytest.approx(0.7)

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
)
from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    cx_fuzzy_blend,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.chromosomes import MFParam

_DEFAULT_WEIGHTS: tuple[float, ...] = (1.0, -1.0)
_PARAM_MIN: float = -1.5
_PARAM_MAX: float = 1.5
_MIN_MF_WIDTH: float = 0.05


def _make_individual(genes: Sequence[float]) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=list(genes),
        fitness=Fitness(weights=_DEFAULT_WEIGHTS),
    )


def _make_triangular(left: float, center: float, right: float) -> MFParam:
    return MFParamTriangular(left=left, center=center, right=right)


def _make_trapezoidal(
    left_base: float,
    left_peak: float,
    right_peak: float,
    right_base: float,
) -> MFParam:
    return MFParamTrapezoidal(
        left_base=left_base,
        left_peak=left_peak,
        right_peak=right_peak,
        right_base=right_base,
    )


def _sample_rule(
    *,
    coefficient_count: int = 2,
    offset: float = 0.1,
    gate: float = 0.75,
) -> RuleGene:
    return RuleGene(
        antecedents=[(0, 0)],
        consequent_coefficients=[
            0.2 * (i + 1) for i in range(coefficient_count)
        ],
        consequent_offset=offset,
        activation_gate=gate,
    )


def _sample_node(
    name: str,
    *,
    membership_function_pool: list[MFParam] | None = None,
    rules: list[RuleGene] | None = None,
) -> SubsystemNode:
    resolved_membership_functions: list[MFParam] = (
        list(membership_function_pool)
        if membership_function_pool is not None
        else [
            _make_triangular(-0.8, 0.0, 0.8),
            _make_trapezoidal(-1.0, -0.5, 0.5, 1.0),
        ]
    )
    resolved_rules: list[RuleGene] = (
        list(rules)
        if rules is not None
        else [_sample_rule(coefficient_count=2, offset=0.1, gate=0.8)]
    )
    return SubsystemNode(
        name=name,
        scope="ship",
        input_keys=("x",),
        subsystem=SubsystemChromosome(
            inputs_count=1,
            membership_function_pool=resolved_membership_functions,
            rules=resolved_rules,
        ),
    )


@pytest.fixture
def standard_chromosome() -> ControllerChromosome:
    return ControllerChromosome(
        nodes=(
            _sample_node(
                "node_0",
                membership_function_pool=[
                    _make_triangular(-0.9, 0.0, 0.9),
                    _make_trapezoidal(-1.0, -0.4, 0.4, 1.0),
                ],
                rules=[
                    _sample_rule(coefficient_count=2, offset=0.0, gate=0.9)
                ],
            ),
            _sample_node(
                "node_1",
                membership_function_pool=[_make_triangular(-0.6, 0.1, 0.7)],
                rules=[
                    _sample_rule(coefficient_count=1, offset=-0.2, gate=0.2)
                ],
            ),
        )
    )


def _assert_valid_genes(
    genes: Sequence[float],
    expected_length: int,
    *,
    membership_function_slices_and_widths: Sequence[tuple[int, int]] = (),
    gate_indices: Sequence[int] = (),
) -> None:
    assert len(genes) == expected_length
    for value in genes:
        assert isinstance(value, float)
        assert math.isfinite(value)

    membership_function_indices: set[int] = set()
    for start, stop in membership_function_slices_and_widths:
        block = genes[start:stop]
        max_repaired_value = _PARAM_MAX + _MIN_MF_WIDTH * max(
            len(block) - 1,
            0,
        )
        for offset, gene_value in enumerate(block):
            membership_function_indices.add(start + offset)
            assert (
                _PARAM_MIN - 1e-12 <= gene_value <= max_repaired_value + 1e-12
            )
        for index in range(len(block) - 1):
            assert block[index + 1] >= block[index] + _MIN_MF_WIDTH - 1e-12

    for index, value in enumerate(genes):
        if index not in membership_function_indices:
            assert _PARAM_MIN <= value <= _PARAM_MAX

    for gate_index in gate_indices:
        assert 0.0 <= genes[gate_index] <= 1.0


def test_mutates_in_place_returns_same_individuals_without_aliasing(
    standard_chromosome: ControllerChromosome,
) -> None:
    crossover = cx_fuzzy_blend(standard_chromosome, np.random.default_rng(123))
    parent_1 = _make_individual([float(i) * 0.05 - 0.4 for i in range(17)])
    parent_2 = _make_individual([0.4 - float(i) * 0.05 for i in range(17)])

    output_1, output_2 = crossover(parent_1, parent_2)

    assert output_1 is parent_1
    assert output_2 is parent_2
    assert output_1 is not output_2

    _assert_valid_genes(
        output_1.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )
    _assert_valid_genes(
        output_2.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )

    original_second_gene = output_2.genome[1]
    output_1.genome[1] = 0.123456
    assert output_2.genome[1] == original_second_gene


def test_deterministic_with_identical_seeds(
    standard_chromosome: ControllerChromosome,
) -> None:
    base_1 = [0.1 * ((i % 7) - 3) for i in range(17)]
    base_2 = [-0.1 * ((i % 5) - 2) for i in range(17)]

    cx_a = cx_fuzzy_blend(standard_chromosome, np.random.default_rng(2026))
    cx_b = cx_fuzzy_blend(standard_chromosome, np.random.default_rng(2026))

    a_1, a_2 = cx_a(_make_individual(base_1), _make_individual(base_2))
    b_1, b_2 = cx_b(_make_individual(base_1), _make_individual(base_2))

    assert a_1.genome == b_1.genome
    assert a_2.genome == b_2.genome


def test_clamps_out_of_bounds_genes_and_gates(
    standard_chromosome: ControllerChromosome,
) -> None:
    crossover = cx_fuzzy_blend(standard_chromosome, np.random.default_rng(7))
    parent_1 = _make_individual([-10.0] * 17)
    parent_2 = _make_individual([10.0] * 17)

    output_1, output_2 = crossover(parent_1, parent_2)

    _assert_valid_genes(
        output_1.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )
    _assert_valid_genes(
        output_2.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )


def test_repairs_inverted_triangular_and_trapezoidal_vertices() -> None:
    chromosome = ControllerChromosome(
        nodes=(
            _sample_node(
                "geometry_node",
                membership_function_pool=[
                    MFParamTriangular(0.8, 0.2, -0.5),
                    MFParamTrapezoidal(0.9, 0.5, 0.1, -0.8),
                ],
                rules=[],
            ),
        )
    )
    crossover = cx_fuzzy_blend(
        chromosome,
        np.random.default_rng(99),
        alpha=0.0,
    )
    parent_1 = _make_individual([0.5, 0.1, -0.4, 0.6, 0.2, -0.1, -0.7])
    parent_2 = _make_individual([0.5, 0.1, -0.4, 0.6, 0.2, -0.1, -0.7])

    output_1, output_2 = crossover(parent_1, parent_2)

    _assert_valid_genes(
        output_1.genome,
        7,
        membership_function_slices_and_widths=[(0, 3), (3, 7)],
    )
    _assert_valid_genes(
        output_2.genome,
        7,
        membership_function_slices_and_widths=[(0, 3), (3, 7)],
    )


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.75])
def test_alpha_parameter_produces_valid_offspring(
    standard_chromosome: ControllerChromosome,
    alpha: float,
) -> None:
    crossover = cx_fuzzy_blend(
        standard_chromosome,
        np.random.default_rng(55),
        alpha=alpha,
    )
    parent_1 = _make_individual([-0.7 + 0.05 * i for i in range(17)])
    parent_2 = _make_individual([0.7 - 0.05 * i for i in range(17)])

    output_1, output_2 = crossover(parent_1, parent_2)

    _assert_valid_genes(
        output_1.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )
    _assert_valid_genes(
        output_2.genome,
        17,
        membership_function_slices_and_widths=[(0, 3), (3, 7), (11, 14)],
        gate_indices=[10, 16],
    )


def test_alpha_zero_blends_within_parent_bounds_without_repair_distortion() -> (
    None
):
    chromosome = ControllerChromosome(
        nodes=(
            _sample_node(
                "blend_bounds_node",
                membership_function_pool=[MFParamTriangular(-0.6, 0.0, 0.6)],
                rules=[],
            ),
        )
    )
    parent_1_genes = [-0.8, -0.1, 0.5]
    parent_2_genes = [-0.4, 0.2, 0.9]

    saw_blend = False
    for seed in range(50):
        crossover = cx_fuzzy_blend(
            chromosome,
            np.random.default_rng(seed),
            alpha=0.0,
        )
        output_1, output_2 = crossover(
            _make_individual(parent_1_genes),
            _make_individual(parent_2_genes),
        )
        _assert_valid_genes(
            output_1.genome,
            3,
            membership_function_slices_and_widths=[(0, 3)],
        )
        _assert_valid_genes(
            output_2.genome,
            3,
            membership_function_slices_and_widths=[(0, 3)],
        )

        if output_1.genome == output_2.genome:
            saw_blend = True
            for index in range(3):
                low = min(parent_1_genes[index], parent_2_genes[index])
                high = max(parent_1_genes[index], parent_2_genes[index])
                assert low - 1e-12 <= output_1.genome[index] <= high + 1e-12
            break

    assert saw_blend, (
        "Expected at least one seed in 0..49 to trigger MF blending"
    )


def test_mf_block_blends_and_swaps_as_whole_block() -> None:
    chromosome = ControllerChromosome(
        nodes=(
            _sample_node(
                "membership_function_block_node",
                membership_function_pool=[_make_triangular(-0.8, 0.0, 0.8)],
                rules=[],
            ),
        )
    )
    parent_1_genes = [-0.8, -0.1, 0.6]
    parent_2_genes = [-0.5, 0.1, 0.9]

    saw_blended = False
    saw_swapped = False

    for seed in range(60):
        crossover = cx_fuzzy_blend(
            chromosome,
            np.random.default_rng(seed),
            alpha=0.0,
        )
        output_1, output_2 = crossover(
            _make_individual(parent_1_genes),
            _make_individual(parent_2_genes),
        )

        if output_1.genome == output_2.genome:
            saw_blended = True
        elif (
            output_1.genome[:3] == parent_2_genes
            and output_2.genome[:3] == parent_1_genes
        ):
            saw_swapped = True

        if saw_blended and saw_swapped:
            break

    assert saw_blended, (
        "Expected at least one seed in 0..59 to blend the MF block"
    )
    assert saw_swapped, (
        "Expected at least one seed in 0..59 to swap the MF block whole"
    )


def test_rule_block_swaps_coherently_without_splitting_rule() -> None:
    chromosome = ControllerChromosome(
        nodes=(
            _sample_node(
                "rule_only_rules_node",
                membership_function_pool=[_make_triangular(-0.5, 0.0, 0.5)],
                rules=[
                    _sample_rule(coefficient_count=0, offset=0.2, gate=0.3),
                    _sample_rule(coefficient_count=0, offset=-0.4, gate=0.7),
                ],
            ),
        )
    )
    for seed in range(50):
        rng = np.random.default_rng(seed)
        crossover = cx_fuzzy_blend(chromosome, rng, alpha=0.0)
        parent_1_genes = [-0.4, 0.0, 0.4, 0.2, 0.2, -0.4, 0.8]
        parent_2_genes = [-0.4, 0.0, 0.4, -0.3, 0.9, 0.5, 0.1]
        output_1, output_2 = crossover(
            _make_individual(parent_1_genes),
            _make_individual(parent_2_genes),
        )

        if (
            output_1.genome[3:5] == parent_2_genes[3:5]
            and output_2.genome[3:5] == parent_1_genes[3:5]
        ):
            _assert_valid_genes(
                output_1.genome,
                7,
                membership_function_slices_and_widths=[(0, 3)],
                gate_indices=[4, 6],
            )
            _assert_valid_genes(
                output_2.genome,
                7,
                membership_function_slices_and_widths=[(0, 3)],
                gate_indices=[4, 6],
            )
            return

    pytest.fail(
        "Expected at least one seed in 0..49 to trigger a rule-block swap"
    )


def test_mf_only_and_rule_only_subsystems() -> None:
    membership_function_only = ControllerChromosome(
        nodes=(
            _sample_node(
                "membership_function_only",
                membership_function_pool=[_make_triangular(-0.6, 0.0, 0.6)],
                rules=[],
            ),
        )
    )
    cx_membership_function = cx_fuzzy_blend(
        membership_function_only,
        np.random.default_rng(11),
    )
    membership_function_1, membership_function_2 = cx_membership_function(
        _make_individual([-0.5, 0.0, 0.5]),
        _make_individual([-0.4, 0.1, 0.7]),
    )
    _assert_valid_genes(
        membership_function_1.genome,
        3,
        membership_function_slices_and_widths=[(0, 3)],
    )
    _assert_valid_genes(
        membership_function_2.genome,
        3,
        membership_function_slices_and_widths=[(0, 3)],
    )

    rule_only = ControllerChromosome(
        nodes=(
            _sample_node(
                "rule_only",
                membership_function_pool=[],
                rules=[
                    _sample_rule(coefficient_count=1, offset=0.1, gate=0.6)
                ],
            ),
        )
    )
    cx_rules = cx_fuzzy_blend(rule_only, np.random.default_rng(12))
    rules_1, rules_2 = cx_rules(
        _make_individual([0.3, -0.2, 0.4]),
        _make_individual([-0.5, 0.4, 0.8]),
    )
    _assert_valid_genes(rules_1.genome, 3, gate_indices=[2])
    _assert_valid_genes(rules_2.genome, 3, gate_indices=[2])


def test_empty_and_degenerate_chromosomes() -> None:
    empty_chromosome = ControllerChromosome(nodes=())
    crossover_empty = cx_fuzzy_blend(
        empty_chromosome,
        np.random.default_rng(1),
    )
    empty_1, empty_2 = crossover_empty(
        _make_individual([]),
        _make_individual([]),
    )
    assert empty_1.genome == []
    assert empty_2.genome == []

    no_gene_node_chromosome = ControllerChromosome(
        nodes=(
            _sample_node(
                "empty_subsystem",
                membership_function_pool=[],
                rules=[],
            ),
        )
    )
    crossover_no_genes = cx_fuzzy_blend(
        no_gene_node_chromosome,
        np.random.default_rng(2),
    )
    no_genes_1, no_genes_2 = crossover_no_genes(
        _make_individual([]),
        _make_individual([]),
    )
    assert no_genes_1.genome == []
    assert no_genes_2.genome == []

from __future__ import annotations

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
from asian_asteroid_destroyers.evokit import mut_fuzzy_gaussian_batch

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import MFParam


def _make_rule(
    *,
    coefficients: list[float],
    offset: float,
    gate: float,
) -> RuleGene:
    return RuleGene(
        antecedents=[(0, 0)],
        consequent_coefficients=list(coefficients),
        consequent_offset=offset,
        activation_gate=gate,
    )


def _make_subsystem(
    *,
    membership_function_pool: list[MFParam],
    rules: list[RuleGene],
    inputs_count: int = 1,
) -> SubsystemChromosome:
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=list(membership_function_pool),
        rules=list(rules),
    )


def _make_controller(*nodes: SubsystemNode) -> ControllerChromosome:
    return ControllerChromosome(nodes=nodes)


def _default_controller() -> ControllerChromosome:
    node_a = SubsystemNode(
        name="node_a",
        scope="ship",
        input_keys=("x",),
        subsystem=_make_subsystem(
            membership_function_pool=[
                MFParamTriangular(left=-0.6, center=-0.2, right=0.2),
                MFParamTrapezoidal(
                    left_base=-0.8,
                    left_peak=-0.4,
                    right_peak=0.4,
                    right_base=0.8,
                ),
            ],
            rules=[
                _make_rule(coefficients=[0.1, -0.1], offset=0.0, gate=0.0),
                _make_rule(coefficients=[0.2], offset=0.1, gate=1.0),
            ],
        ),
        role="thrust",
    )
    node_b = SubsystemNode(
        name="node_b",
        scope="per_asteroid",
        input_keys=("d",),
        subsystem=_make_subsystem(
            membership_function_pool=[
                MFParamTriangular(left=-0.5, center=0.0, right=0.5)
            ],
            rules=[_make_rule(coefficients=[], offset=0.0, gate=0.25)],
        ),
        role="threat",
    )
    return _make_controller(node_a, node_b)


def _gate_positions(template: ControllerChromosome) -> list[int]:
    positions: list[int] = []
    offset = 0
    for node in template.nodes:
        subsystem = node.subsystem
        for membership_function in subsystem.membership_function_pool:
            offset += membership_function.gene_count
        for rule in subsystem.rules:
            offset += len(rule.consequent_coefficients) + 1
            positions.append(offset)
            offset += 1
    return positions


def _assert_all_close_f64(
    actual: npt.NDArray[np.float64],
    expected: npt.NDArray[np.float64],
    *,
    atol: float = 1e-12,
) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == np.float64
    assert np.allclose(actual, expected, rtol=0.0, atol=atol)


@pytest.mark.parametrize("population_size", [1, 2])
def test_mutates_in_place_and_returns_none(population_size: int) -> None:
    template = _default_controller()
    base = flatten_chromosome(template)
    genomes = np.tile(base, (population_size, 1))
    snapshot = genomes.copy()

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(123),
        mu=0.0,
        sigma=0.05,
        independent_probability=1.0,
        gate_flip_probability=0.0,
    )

    result = mut(genomes)

    assert result is None
    assert genomes.shape == snapshot.shape
    assert genomes.dtype == np.float64
    assert not np.array_equal(genomes, snapshot)


def test_empty_population_is_noop() -> None:
    template = _default_controller()
    genome_length = flatten_chromosome(template).size
    genomes = np.empty((0, genome_length), dtype=np.float64)

    mut = mut_fuzzy_gaussian_batch(template, np.random.default_rng(7))
    mut(genomes)

    assert genomes.shape == (0, genome_length)
    assert genomes.dtype == np.float64


@pytest.mark.parametrize("bad_length_delta", [-1, 1])
def test_mismatched_genome_length_raises(bad_length_delta: int) -> None:
    template = _default_controller()
    genome_length = flatten_chromosome(template).size
    genomes = np.zeros((2, genome_length + bad_length_delta), dtype=np.float64)

    mut = mut_fuzzy_gaussian_batch(template, np.random.default_rng(7))

    with pytest.raises(ValueError, match="Expected genome length"):
        mut(genomes)


def test_zero_probabilities_preserve_valid_genomes() -> None:
    template = _default_controller()
    base = flatten_chromosome(template)
    genomes = np.vstack([base, base.copy()])
    expected = genomes.copy()

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(99),
        mu=0.5,
        sigma=0.5,
        independent_probability=0.0,
        gate_flip_probability=0.0,
    )
    mut(genomes)

    _assert_all_close_f64(genomes, expected)


def test_shift_only_non_gates_preserves_gate_positions() -> None:
    template = _default_controller()
    base = flatten_chromosome(template)
    genomes = np.vstack([base, base.copy()])
    gate_columns = _gate_positions(template)

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(42),
        mu=0.05,
        sigma=0.0,
        independent_probability=1.0,
        gate_flip_probability=0.0,
    )
    mut(genomes)

    expected = base.copy()
    non_gate_mask = np.ones(base.size, dtype=bool)
    non_gate_mask[gate_columns] = False
    expected[non_gate_mask] += 0.05

    for row in range(genomes.shape[0]):
        _assert_all_close_f64(genomes[row, gate_columns], base[gate_columns])
        _assert_all_close_f64(
            genomes[row, non_gate_mask],  # pyright: ignore[reportAny]
            expected[non_gate_mask],
        )


def test_gate_flip_only_handles_boundaries_and_interior_without_touching_non_gates() -> (
    None
):
    template = _default_controller()
    base = flatten_chromosome(template)
    genomes = np.vstack([base, base.copy()])
    gate_columns = _gate_positions(template)

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(42),
        independent_probability=0.0,
        gate_flip_probability=1.0,
    )
    mut(genomes)

    non_gate_mask = np.ones(base.size, dtype=bool)
    non_gate_mask[gate_columns] = False
    expected_gates = 1.0 - base[gate_columns]

    for row in range(genomes.shape[0]):
        _assert_all_close_f64(
            genomes[row, non_gate_mask],  # pyright: ignore[reportAny]
            base[non_gate_mask],
        )
        _assert_all_close_f64(genomes[row, gate_columns], expected_gates)


def test_out_of_range_and_unrepaired_inputs_are_repaired_post_mutation() -> (
    None
):
    template = _default_controller()
    base = flatten_chromosome(template)
    gate_columns = _gate_positions(template)

    corrupted = base.copy()
    corrupted[0] = 5.0
    corrupted[1] = -9.0
    corrupted[gate_columns[0]] = -0.5
    corrupted[gate_columns[1]] = 2.5

    genomes = np.vstack([corrupted, corrupted.copy()])

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(88),
        independent_probability=0.0,
        gate_flip_probability=0.0,
    )
    mut(genomes)

    assert np.all(np.isfinite(genomes))
    assert not np.array_equal(
        genomes,
        np.vstack([corrupted, corrupted.copy()]),
    )
    gates_after = genomes[:, gate_columns]
    assert np.all((gates_after >= 0.0) & (gates_after <= 1.0))


def test_template_with_no_gates_runs_cleanly() -> None:
    template = _make_controller(
        SubsystemNode(
            name="gate_free",
            scope="ship",
            input_keys=("x",),
            subsystem=_make_subsystem(
                membership_function_pool=[
                    MFParamTriangular(left=-0.4, center=0.0, right=0.4)
                ],
                rules=[],
            ),
        )
    )
    base = flatten_chromosome(template)
    genomes = np.array([base], dtype=np.float64)

    mut = mut_fuzzy_gaussian_batch(
        template,
        np.random.default_rng(11),
        mu=0.02,
        sigma=0.0,
        independent_probability=1.0,
        gate_flip_probability=1.0,
    )
    mut(genomes)

    _assert_all_close_f64(
        genomes[0],  # pyright: ignore[reportAny]
        base + 0.02,
    )


def test_determinism_and_rng_advancement() -> None:
    template = _default_controller()
    base = flatten_chromosome(template)

    genomes_a = np.tile(base, (4, 1))
    genomes_b = np.tile(base, (4, 1))

    mut_a = mut_fuzzy_gaussian_batch(template, np.random.default_rng(2026))
    mut_b = mut_fuzzy_gaussian_batch(template, np.random.default_rng(2026))

    mut_a(genomes_a)
    mut_b(genomes_b)
    _assert_all_close_f64(genomes_a, genomes_b)
    assert np.unique(genomes_a, axis=0).shape[0] > 1

    previous = genomes_a.copy()
    mut_a(genomes_a)
    assert not np.array_equal(genomes_a, previous)

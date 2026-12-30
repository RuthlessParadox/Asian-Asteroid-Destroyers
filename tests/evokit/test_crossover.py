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
)
from asian_asteroid_destroyers.evokit import cx_fuzzy_blend_batch

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import MFParam


def _make_rule(
    *,
    consequent_coefficients: list[float] | None = None,
    consequent_offset: float = 0.0,
    activation_gate: float = 0.5,
) -> RuleGene:
    coefficients = (
        [0.1, -0.2]
        if consequent_coefficients is None
        else consequent_coefficients
    )
    return RuleGene(
        antecedents=[(0, 0)],
        consequent_coefficients=coefficients,
        consequent_offset=consequent_offset,
        activation_gate=activation_gate,
    )


def _make_node(
    name: str,
    *,
    membership_function_pool: list[MFParam] | None = None,
    rules: list[RuleGene] | None = None,
) -> SubsystemNode:
    subsystem = SubsystemChromosome(
        inputs_count=1,
        membership_function_pool=(
            []
            if membership_function_pool is None
            else membership_function_pool
        ),
        rules=[] if rules is None else rules,
    )
    return SubsystemNode(
        name=name,
        scope="ship",
        input_keys=("x",),
        subsystem=subsystem,
    )


def _make_template(*nodes: SubsystemNode) -> ControllerChromosome:
    return ControllerChromosome(nodes=nodes)


def _genome_length(template: ControllerChromosome) -> int:
    total = 0
    for node in template.nodes:
        subsystem = node.subsystem
        total += sum(
            param.gene_count for param in subsystem.membership_function_pool
        )
        total += sum(
            len(rule.consequent_coefficients) + 2 for rule in subsystem.rules
        )
    return total


def _make_genomes(
    pair_count: int,
    genome_length: int,
    *,
    seed: int = 123,
    scale: float = 0.5,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    genome_1 = rng.uniform(
        -scale,
        scale,
        size=(pair_count, genome_length),
    ).astype(np.float64)
    genome_2 = rng.uniform(
        -scale,
        scale,
        size=(pair_count, genome_length),
    ).astype(np.float64)
    return genome_1, genome_2


class TestValidationAndNoOp:
    @pytest.mark.parametrize(
        ("shape_1", "shape_2"),
        [
            ((2, 5), (3, 5)),
            ((2, 5), (2, 6)),
            ((4,), (1, 4)),
        ],
    )
    def test_mismatched_shapes_raise_value_error(
        self,
        shape_1: tuple[int, ...],
        shape_2: tuple[int, ...],
    ) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.5, 0.0, 0.5)],
                rules=[_make_rule()],
            )
        )
        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(0))

        genome_1 = np.zeros(shape_1, dtype=np.float64)
        genome_2 = np.zeros(shape_2, dtype=np.float64)

        with pytest.raises(ValueError, match="shapes must match"):
            cx(genome_1, genome_2)

    def test_empty_batch_is_noop_and_does_not_advance_rng(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.5, 0.0, 0.5)],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)

        rng_with_noop = np.random.default_rng(42)
        cx_noop = cx_fuzzy_blend_batch(template, rng_with_noop)

        empty_1 = np.empty((0, length), dtype=np.float64)
        empty_2 = np.empty((0, length), dtype=np.float64)
        result = cx_noop(empty_1, empty_2)

        assert result is None
        assert empty_1.shape == (0, length)
        assert empty_2.shape == (0, length)

        genome_1_a, genome_2_a = _make_genomes(3, length, seed=99)
        genome_1_b, genome_2_b = genome_1_a.copy(), genome_2_a.copy()

        rng_reference = np.random.default_rng(42)
        cx_reference = cx_fuzzy_blend_batch(template, rng_reference)

        cx_noop(genome_1_a, genome_2_a)
        cx_reference(genome_1_b, genome_2_b)

        np.testing.assert_array_equal(genome_1_a, genome_1_b)
        np.testing.assert_array_equal(genome_2_a, genome_2_b)


class TestCrossoverMechanics:
    def test_mutates_in_place_and_returns_none(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.6, 0.0, 0.6)],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)
        genome_1, genome_2 = _make_genomes(4, length, seed=7)
        id_1, id_2 = id(genome_1), id(genome_2)

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(7))
        result = cx(genome_1, genome_2)

        assert result is None
        assert id(genome_1) == id_1
        assert id(genome_2) == id_2
        assert genome_1.shape == (4, length)
        assert genome_2.shape == (4, length)
        assert genome_1.dtype == np.float64
        assert genome_2.dtype == np.float64
        assert np.all(np.isfinite(genome_1))
        assert np.all(np.isfinite(genome_2))

    def test_rules_only_swaps_intact_rule_blocks(self) -> None:
        rule_a = _make_rule(
            consequent_coefficients=[0.1, 0.2],
            consequent_offset=0.3,
            activation_gate=0.4,
        )
        rule_b = _make_rule(
            consequent_coefficients=[],
            consequent_offset=-0.2,
            activation_gate=0.8,
        )
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[],
                rules=[rule_a, rule_b],
            )
        )
        length = _genome_length(template)
        assert length == 6

        genome_1 = np.array([[0.5, 0.6, 0.7, 0.2, 0.8, 0.3]], dtype=np.float64)
        genome_2 = np.array(
            [[-0.5, -0.6, -0.7, 0.9, -0.8, 0.7]],
            dtype=np.float64,
        )
        union_rows = np.vstack([genome_1, genome_2])

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(11))
        cx(genome_1, genome_2)

        block_0_after = {tuple(genome_1[0, :4]), tuple(genome_2[0, :4])}
        block_1_after = {tuple(genome_1[0, 4:]), tuple(genome_2[0, 4:])}
        block_0_before = {tuple(union_rows[0, :4]), tuple(union_rows[1, :4])}
        block_1_before = {tuple(union_rows[0, 4:]), tuple(union_rows[1, 4:])}

        assert block_0_after == block_0_before
        assert block_1_after == block_1_before

    def test_alpha_changes_blend_output_distribution(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[
                    MFParamTriangular(-0.4, 0.0, 0.4),
                    MFParamTrapezoidal(-0.6, -0.2, 0.2, 0.6),
                ],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)

        genome_1_zero, genome_2_zero = _make_genomes(
            24,
            length,
            seed=55,
            scale=0.4,
        )
        genome_1_wide, genome_2_wide = (
            genome_1_zero.copy(),
            genome_2_zero.copy(),
        )

        cx_zero = cx_fuzzy_blend_batch(
            template,
            np.random.default_rng(55),
            alpha=0.0,
        )
        cx_wide = cx_fuzzy_blend_batch(
            template,
            np.random.default_rng(55),
            alpha=1.0,
        )

        cx_zero(genome_1_zero, genome_2_zero)
        cx_wide(genome_1_wide, genome_2_wide)

        assert not np.array_equal(
            genome_1_zero, genome_1_wide
        ) or not np.array_equal(genome_2_zero, genome_2_wide)

    def test_repair_smoke_on_out_of_range_inputs(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.5, 0.0, 0.5)],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)

        genome_1 = np.full((2, length), 100.0, dtype=np.float64)
        genome_2 = np.full((2, length), -100.0, dtype=np.float64)

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(5))
        cx(genome_1, genome_2)

        assert np.all(np.isfinite(genome_1))
        assert np.all(np.isfinite(genome_2))

    def test_aliased_same_array_smoke(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.5, 0.0, 0.5)],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)
        shared, _ = _make_genomes(3, length, seed=13)

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(13))
        result = cx(shared, shared)

        assert result is None
        assert shared.shape == (3, length)
        assert np.all(np.isfinite(shared))


class TestTemplateEdgeCasesAndDeterminism:
    def test_multi_node_dag_and_empty_sub_blocks(self) -> None:
        template = _make_template(
            _make_node("empty_node", membership_function_pool=[], rules=[]),
            _make_node(
                "membership_function_only",
                membership_function_pool=[MFParamTriangular(-0.3, 0.0, 0.3)],
                rules=[],
            ),
            _make_node(
                "rules_only",
                membership_function_pool=[],
                rules=[_make_rule(consequent_coefficients=[])],
            ),
            _make_node(
                "full_node",
                membership_function_pool=[
                    MFParamTrapezoidal(-0.5, -0.1, 0.1, 0.5)
                ],
                rules=[_make_rule()],
            ),
        )
        length = _genome_length(template)
        genome_1, genome_2 = _make_genomes(6, length, seed=77)

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(77))
        cx(genome_1, genome_2)

        assert np.all(np.isfinite(genome_1))
        assert np.all(np.isfinite(genome_2))

    def test_zero_length_template_and_genomes(self) -> None:
        template = _make_template()
        assert _genome_length(template) == 0

        genome_1 = np.empty((2, 0), dtype=np.float64)
        genome_2 = np.empty((2, 0), dtype=np.float64)

        cx = cx_fuzzy_blend_batch(template, np.random.default_rng(1))
        result = cx(genome_1, genome_2)

        assert result is None
        assert genome_1.shape == (2, 0)
        assert genome_2.shape == (2, 0)

    def test_determinism_and_seed_sensitivity(self) -> None:
        template = _make_template(
            _make_node(
                "node_0",
                membership_function_pool=[MFParamTriangular(-0.5, 0.0, 0.5)],
                rules=[_make_rule()],
            )
        )
        length = _genome_length(template)

        genome_1_a, genome_2_a = _make_genomes(8, length, seed=303)
        genome_1_b, genome_2_b = genome_1_a.copy(), genome_2_a.copy()
        genome_1_c, genome_2_c = genome_1_a.copy(), genome_2_a.copy()

        cx_a = cx_fuzzy_blend_batch(template, np.random.default_rng(303))
        cx_b = cx_fuzzy_blend_batch(template, np.random.default_rng(303))
        cx_c = cx_fuzzy_blend_batch(template, np.random.default_rng(909))

        cx_a(genome_1_a, genome_2_a)
        cx_b(genome_1_b, genome_2_b)
        cx_c(genome_1_c, genome_2_c)

        np.testing.assert_array_equal(genome_1_a, genome_1_b)
        np.testing.assert_array_equal(genome_2_a, genome_2_b)
        assert not np.array_equal(
            genome_1_a,
            genome_1_c,
        ) or not np.array_equal(genome_2_a, genome_2_c)

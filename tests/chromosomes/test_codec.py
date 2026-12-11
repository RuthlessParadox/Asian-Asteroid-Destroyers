import math

import pytest

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    flatten_chromosome,
    hydrate_chromosome_blueprint,
)


class _UnsupportedMFParam:
    @property
    def gene_count(self) -> int:
        return 1


def _make_sample_chromosome() -> ControllerChromosome:
    threat_subsystem = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=[
            MFParamTriangular(left=0.0, center=5.0, right=10.0),
            MFParamTrapezoidal(
                left_base=1.0,
                left_peak=2.0,
                right_peak=8.0,
                right_base=9.0,
            ),
        ],
        rules=[
            RuleGene(
                antecedents=[(0, 0), (1, 1)],
                consequent_coefficients=[0.25, -0.5],
                consequent_offset=1.5,
                activation_gate=0.75,
            ),
            RuleGene(
                antecedents=[(0, 1)],
                consequent_coefficients=[],
                consequent_offset=-2.0,
                activation_gate=0.25,
            ),
        ],
    )

    target_subsystem = SubsystemChromosome(
        inputs_count=1,
        membership_function_pool=[
            MFParamTriangular(left=-1.0, center=0.0, right=1.0),
        ],
        rules=[
            RuleGene(
                antecedents=[(0, 0)],
                consequent_coefficients=[3.0],
                consequent_offset=0.0,
                activation_gate=1.0,
            ),
        ],
    )

    return ControllerChromosome(
        nodes=(
            SubsystemNode(
                name="threat_evaluator",
                scope="per_asteroid",
                input_keys=("distance", "relative_velocity"),
                subsystem=threat_subsystem,
                fallback_default=0.1,
                role="threat",
            ),
            SubsystemNode(
                name="target_aim",
                scope="ship",
                input_keys=("best_target_angle",),
                subsystem=target_subsystem,
                fallback_default=0.0,
                role="target",
            ),
        )
    )


def test_flatten_exact_gene_order() -> None:
    chromosome = _make_sample_chromosome()

    genes = flatten_chromosome(chromosome)

    assert genes == [
        0.0,
        5.0,
        10.0,
        1.0,
        2.0,
        8.0,
        9.0,
        0.25,
        -0.5,
        1.5,
        0.75,
        -2.0,
        0.25,
        -1.0,
        0.0,
        1.0,
        3.0,
        0.0,
        1.0,
    ]


def test_round_trip_preserves_chromosome_structure_and_metadata() -> None:
    original = _make_sample_chromosome()

    flat = flatten_chromosome(original)
    hydrated = hydrate_chromosome_blueprint(flat, original)

    assert hydrated == original
    assert hydrated.nodes[0].name == "threat_evaluator"
    assert hydrated.nodes[0].scope == "per_asteroid"
    assert hydrated.nodes[0].input_keys == ("distance", "relative_velocity")
    assert hydrated.nodes[0].fallback_default == 0.1
    assert hydrated.nodes[0].role == "threat"

    assert hydrated.nodes[1].name == "target_aim"
    assert hydrated.nodes[1].scope == "ship"
    assert hydrated.nodes[1].input_keys == ("best_target_angle",)
    assert hydrated.nodes[1].fallback_default == 0.0
    assert hydrated.nodes[1].role == "target"


def test_hydrate_accepts_non_list_float_sequence() -> None:
    template = _make_sample_chromosome()
    flat_tuple = tuple(flatten_chromosome(template))

    hydrated = hydrate_chromosome_blueprint(flat_tuple, template)

    assert hydrated == template


def test_hydrated_rule_lists_are_copied_independently() -> None:
    template = _make_sample_chromosome()
    flat = flatten_chromosome(template)

    hydrated = hydrate_chromosome_blueprint(flat, template)
    hydrated.nodes[0].subsystem.rules[0].antecedents.append((99, 99))
    hydrated.nodes[0].subsystem.rules[0].consequent_coefficients.append(999.0)

    assert template.nodes[0].subsystem.rules[0].antecedents == [(0, 0), (1, 1)]
    assert template.nodes[0].subsystem.rules[0].consequent_coefficients == [
        0.25,
        -0.5,
    ]


def test_codec_does_not_clamp_or_reject_unclamped_floats() -> None:
    template = ControllerChromosome(
        nodes=(
            SubsystemNode(
                name="raw_floats",
                scope="ship",
                input_keys=("x",),
                subsystem=SubsystemChromosome(
                    inputs_count=1,
                    membership_function_pool=[
                        MFParamTriangular(left=10.0, center=5.0, right=-10.0),
                    ],
                    rules=[
                        RuleGene(
                            antecedents=[],
                            consequent_coefficients=[-math.inf],
                            consequent_offset=math.inf,
                            activation_gate=-1.5,
                        ),
                    ],
                ),
                role=None,
            ),
        )
    )

    flat = flatten_chromosome(template)
    assert flat == [10.0, 5.0, -10.0, -math.inf, math.inf, -1.5]

    hydrated = hydrate_chromosome_blueprint(flat, template)
    assert hydrated == template


@pytest.mark.parametrize(
    ("chromosome", "expected_genes"),
    [
        (ControllerChromosome(nodes=()), []),
        (
            ControllerChromosome(
                nodes=(
                    SubsystemNode(
                        name="empty_pool_and_rules",
                        scope="ship",
                        input_keys=(),
                        subsystem=SubsystemChromosome(
                            inputs_count=0,
                            membership_function_pool=[],
                            rules=[],
                        ),
                    ),
                )
            ),
            [],
        ),
        (
            ControllerChromosome(
                nodes=(
                    SubsystemNode(
                        name="only_membership_functions",
                        scope="per_asteroid",
                        input_keys=("a",),
                        subsystem=SubsystemChromosome(
                            inputs_count=1,
                            membership_function_pool=[
                                MFParamTriangular(
                                    left=1.0, center=2.0, right=3.0
                                ),
                            ],
                            rules=[],
                        ),
                    ),
                )
            ),
            [1.0, 2.0, 3.0],
        ),
        (
            ControllerChromosome(
                nodes=(
                    SubsystemNode(
                        name="only_rules",
                        scope="ship",
                        input_keys=(),
                        subsystem=SubsystemChromosome(
                            inputs_count=0,
                            membership_function_pool=[],
                            rules=[
                                RuleGene(
                                    antecedents=[],
                                    consequent_coefficients=[],
                                    consequent_offset=4.5,
                                    activation_gate=0.5,
                                ),
                            ],
                        ),
                    ),
                )
            ),
            [4.5, 0.5],
        ),
    ],
)
def test_empty_and_degenerate_structures(
    chromosome: ControllerChromosome,
    expected_genes: list[float],
) -> None:
    flat = flatten_chromosome(chromosome)
    assert flat == expected_genes
    assert hydrate_chromosome_blueprint(flat, chromosome) == chromosome


@pytest.mark.parametrize("delta", [-100, -1, 1, 2])
def test_hydrate_raises_on_gene_count_mismatch(delta: int) -> None:
    template = _make_sample_chromosome()
    valid_genes = flatten_chromosome(template)
    target_length = max(0, len(valid_genes) + delta)
    mismatched_genes = [0.5] * target_length

    with pytest.raises(ValueError, match="Chromosome gene count mismatch"):
        _ = hydrate_chromosome_blueprint(mismatched_genes, template)


def test_flatten_raises_on_unsupported_mf_param() -> None:
    bad_membership_function_param = _UnsupportedMFParam()
    chromosome = ControllerChromosome(
        nodes=(
            SubsystemNode(
                name="bad_node",
                scope="ship",
                input_keys=("x",),
                subsystem=SubsystemChromosome(
                    inputs_count=1,
                    membership_function_pool=[bad_membership_function_param],
                    rules=[],
                ),
            ),
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported membership function parameter type: "
            + "_UnsupportedMFParam"
        ),
    ):
        _ = flatten_chromosome(chromosome)


def test_hydrate_raises_on_unsupported_mf_param() -> None:
    bad_membership_function_param = _UnsupportedMFParam()
    template = ControllerChromosome(
        nodes=(
            SubsystemNode(
                name="bad_node",
                scope="ship",
                input_keys=("x",),
                subsystem=SubsystemChromosome(
                    inputs_count=1,
                    membership_function_pool=[bad_membership_function_param],
                    rules=[],
                ),
            ),
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported membership function parameter type: "
            + "_UnsupportedMFParam"
        ),
    ):
        _ = hydrate_chromosome_blueprint([0.0], template)

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    clamp_gate_array_in_place,
    clamp_gate_genes,
    compile_subsystem,
    create_gate_indices,
    create_geometry_repair_maps,
    flatten_chromosome,
    get_default_controller_template,
    hydrate_chromosome_blueprint,
    repair_geometry_array_in_place,
    repair_geometry_invariants,
    validate_dag_topology,
)
from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import (
        FlatGenome,
        MFParam,
        NodeRole,
        NodeScope,
    )


@pytest.fixture
def default_controller_template() -> ControllerChromosome:
    return get_default_controller_template()


@pytest.fixture
def default_flat_genome(
    default_controller_template: ControllerChromosome,
) -> FlatGenome:
    return flatten_chromosome(default_controller_template)


@pytest.fixture
def default_gate_indices(
    default_controller_template: ControllerChromosome,
) -> npt.NDArray[np.intp]:
    return create_gate_indices(default_controller_template)


@pytest.fixture
def default_geometry_maps(
    default_controller_template: ControllerChromosome,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    return create_geometry_repair_maps(default_controller_template)


class _UnknownMFParam:
    @property
    def gene_count(self) -> int:
        return 2


def _make_subsystem(
    *,
    inputs_count: int = 2,
    pool: Sequence[MFParam] | None = None,
    rules: Sequence[RuleGene] | None = None,
) -> SubsystemChromosome:
    resolved_pool: list[MFParam]
    if pool is not None:
        resolved_pool = list(pool)
    else:
        resolved_pool = [
            MFParamTriangular(left=0.0, center=0.5, right=1.0),
            MFParamTrapezoidal(
                left_base=0.0,
                left_peak=0.25,
                right_peak=0.75,
                right_base=1.0,
            ),
        ]
    resolved_rules: list[RuleGene] = (
        list(rules)
        if rules is not None
        else [
            RuleGene(
                antecedents=[(0, 0), (1, 1)],
                consequent_coefficients=[0.2, -0.4],
                consequent_offset=0.1,
                activation_gate=0.8,
            )
        ]
    )
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=resolved_pool,
        rules=resolved_rules,
    )


def _make_controller(
    nodes: Sequence[SubsystemNode] | None = None,
) -> ControllerChromosome:
    if nodes is not None:
        return ControllerChromosome(nodes=tuple(nodes))

    node_a = SubsystemNode(
        name="node_a",
        scope="per_asteroid",
        input_keys=("in_x", "in_y"),
        subsystem=_make_subsystem(inputs_count=2),
        fallback_default=0.25,
        role="threat",
    )
    node_b = SubsystemNode(
        name="node_b",
        scope="ship",
        input_keys=("node_a",),
        subsystem=_make_subsystem(
            inputs_count=1,
            pool=[MFParamTriangular(left=-1.0, center=0.0, right=1.0)],
            rules=[
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[1.5],
                    consequent_offset=-0.2,
                    activation_gate=0.2,
                )
            ],
        ),
        fallback_default=-0.5,
    )
    return ControllerChromosome(nodes=(node_a, node_b))


class TestMFParamTypes:
    def test_triangular_gene_count_and_fields(self) -> None:
        param = MFParamTriangular(left=0.1, center=0.5, right=0.9)
        assert param.gene_count == 3
        assert (param.left, param.center, param.right) == (0.1, 0.5, 0.9)

    def test_trapezoidal_gene_count_and_fields(self) -> None:
        param = MFParamTrapezoidal(
            left_base=0.0,
            left_peak=0.2,
            right_peak=0.6,
            right_base=1.0,
        )
        assert param.gene_count == 4
        assert (
            param.left_base,
            param.left_peak,
            param.right_peak,
            param.right_base,
        ) == (0.0, 0.2, 0.6, 1.0)


class TestValidateDagTopology:
    def test_valid_controller_passes(self) -> None:
        controller = _make_controller()
        validate_dag_topology(controller)

    @pytest.mark.parametrize("role", ["threat", "target"])
    def test_duplicate_role_raises(self, role: NodeRole) -> None:
        node_1 = SubsystemNode(
            name="first_role_node",
            scope="per_asteroid",
            input_keys=("x",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
            role=role,
        )
        node_2 = SubsystemNode(
            name="second_role_node",
            scope="per_asteroid",
            input_keys=("y",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
            role=role,
        )
        with pytest.raises(
            ValueError,
            match=f"Duplicate SubsystemNode role '{role}'",
        ):
            validate_dag_topology(ControllerChromosome(nodes=(node_1, node_2)))

    @pytest.mark.parametrize("role", ["threat", "target"])
    def test_role_with_ship_scope_raises(self, role: NodeRole) -> None:
        bad_node = SubsystemNode(
            name="ship_scoped_role",
            scope="ship",
            input_keys=("x",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
            role=role,
        )
        with pytest.raises(
            ValueError,
            match=f"role '{role}' must have scope='per_asteroid'",
        ):
            validate_dag_topology(ControllerChromosome(nodes=(bad_node,)))

    def test_empty_node_name_raises(self) -> None:
        bad_node = SubsystemNode(
            name="",
            scope="ship",
            input_keys=("x",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(ValueError, match="non-empty string"):
            validate_dag_topology(ControllerChromosome(nodes=(bad_node,)))

    def test_duplicate_node_name_raises(self) -> None:
        node_1 = SubsystemNode(
            name="duplicate",
            scope="ship",
            input_keys=("x",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        node_2 = SubsystemNode(
            name="duplicate",
            scope="ship",
            input_keys=("y",),
            subsystem=_make_subsystem(
                inputs_count=1,
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(
            ValueError,
            match="Duplicate SubsystemNode name 'duplicate'",
        ):
            validate_dag_topology(ControllerChromosome(nodes=(node_1, node_2)))

    @pytest.mark.parametrize("bad_inputs_count", [0, -1, -5])
    def test_non_positive_inputs_count_raises(
        self,
        bad_inputs_count: int,
    ) -> None:
        node = SubsystemNode(
            name="bad_inputs",
            scope="ship",
            input_keys=(),
            subsystem=SubsystemChromosome(
                inputs_count=bad_inputs_count,
                membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
                rules=[
                    RuleGene(
                        antecedents=[],
                        consequent_coefficients=[],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(ValueError, match="must have inputs_count > 0"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))

    def test_mismatched_input_keys_length_raises(self) -> None:
        node = SubsystemNode(
            name="key_mismatch",
            scope="ship",
            input_keys=("only_one",),
            subsystem=_make_subsystem(inputs_count=2),
        )
        with pytest.raises(ValueError, match="has 1 input_keys"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))

    def test_empty_rules_raises(self) -> None:
        node = SubsystemNode(
            name="no_rules",
            scope="ship",
            input_keys=("a", "b"),
            subsystem=SubsystemChromosome(
                inputs_count=2,
                membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
                rules=[],
            ),
        )
        with pytest.raises(ValueError, match="at least one RuleGene"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))

    def test_mismatched_consequent_coefficients_length_raises(self) -> None:
        node = SubsystemNode(
            name="bad_coefficients",
            scope="ship",
            input_keys=("a", "b"),
            subsystem=SubsystemChromosome(
                inputs_count=2,
                membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
                rules=[
                    RuleGene(
                        antecedents=[(0, 0)],
                        consequent_coefficients=[1.0],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(ValueError, match="consequent_coefficients"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))

    @pytest.mark.parametrize("bad_input_index", [-1, 2, 5])
    def test_out_of_range_antecedent_input_index_raises(
        self,
        bad_input_index: int,
    ) -> None:
        node = SubsystemNode(
            name="bad_antecedent_input",
            scope="ship",
            input_keys=("a", "b"),
            subsystem=SubsystemChromosome(
                inputs_count=2,
                membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
                rules=[
                    RuleGene(
                        antecedents=[(bad_input_index, 0)],
                        consequent_coefficients=[1.0, 0.5],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(ValueError, match="out-of-range input_index"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))

    @pytest.mark.parametrize("bad_membership_function_index", [-1, 1, 4])
    def test_out_of_range_antecedent_mf_index_raises(
        self,
        bad_membership_function_index: int,
    ) -> None:
        node = SubsystemNode(
            name="bad_antecedent_membership_function",
            scope="ship",
            input_keys=("a", "b"),
            subsystem=SubsystemChromosome(
                inputs_count=2,
                membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
                rules=[
                    RuleGene(
                        antecedents=[(0, bad_membership_function_index)],
                        consequent_coefficients=[1.0, 0.5],
                        consequent_offset=0.0,
                        activation_gate=1.0,
                    )
                ],
            ),
        )
        with pytest.raises(ValueError, match="out-of-range mf_index"):
            validate_dag_topology(ControllerChromosome(nodes=(node,)))


class TestCompileSubsystem:
    def test_compiles_engine_dimensions_and_inference(self) -> None:
        subsystem = SubsystemChromosome(
            inputs_count=2,
            membership_function_pool=[
                MFParamTriangular(left=0.0, center=0.5, right=1.0),
                MFParamTrapezoidal(
                    left_base=0.0,
                    left_peak=0.2,
                    right_peak=0.8,
                    right_base=1.0,
                ),
            ],
            rules=[
                RuleGene(
                    antecedents=[(0, 0), (1, 1)],
                    consequent_coefficients=[1.0, 0.0],
                    consequent_offset=0.5,
                    activation_gate=0.9,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[10.0, 10.0],
                    consequent_offset=99.0,
                    activation_gate=0.5,
                ),
            ],
        )

        engine = compile_subsystem(subsystem)
        assert isinstance(engine, TSKInferenceEngine)
        assert engine.rules_count == 2
        assert engine.inputs_count == 2
        assert engine.infer([0.5, 0.5]) == pytest.approx(1.0)

    def test_unknown_mf_param_raises(self) -> None:
        unknown_membership_function = _UnknownMFParam()
        subsystem = SubsystemChromosome(
            inputs_count=1,
            membership_function_pool=[unknown_membership_function],
            rules=[
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[1.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                )
            ],
        )
        with pytest.raises(
            ValueError,
            match="unknown membership function type",
        ):
            _ = compile_subsystem(subsystem)

    def test_inactive_antecedent_slots_do_not_zero_rule_firing(self) -> None:
        subsystem = SubsystemChromosome(
            inputs_count=2,
            membership_function_pool=[
                MFParamTriangular(left=0.0, center=0.0, right=0.4),
                MFParamTrapezoidal(
                    left_base=0.0,
                    left_peak=0.2,
                    right_peak=0.8,
                    right_base=1.0,
                ),
            ],
            rules=[
                RuleGene(
                    antecedents=[(1, 1)],
                    consequent_coefficients=[0.0, 0.0],
                    consequent_offset=0.75,
                    activation_gate=1.0,
                ),
            ],
        )

        engine = compile_subsystem(subsystem)
        assert engine.infer([0.8, 0.5]) == pytest.approx(0.75)

    def test_activation_gate_threshold_disables_rule(self) -> None:
        subsystem = SubsystemChromosome(
            inputs_count=1,
            membership_function_pool=[
                MFParamTriangular(left=0.0, center=0.5, right=1.0),
            ],
            rules=[
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.0],
                    consequent_offset=0.9,
                    activation_gate=0.5,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.0],
                    consequent_offset=0.25,
                    activation_gate=0.51,
                ),
            ],
        )

        engine = compile_subsystem(subsystem)
        assert engine.infer([0.5]) == pytest.approx(0.25)


class TestFlattenAndHydrate:
    def test_round_trip_preserves_structure_and_values(self) -> None:
        original = _make_controller()
        flat_genes = flatten_chromosome(original)
        assert len(flat_genes) == 17

        rebuilt = hydrate_chromosome_blueprint(flat_genes, original)
        assert len(rebuilt.nodes) == len(original.nodes)

        for original_node, rebuilt_node in zip(
            original.nodes,
            rebuilt.nodes,
            strict=True,
        ):
            assert rebuilt_node.name == original_node.name
            assert rebuilt_node.scope == original_node.scope
            assert rebuilt_node.role == original_node.role
            assert rebuilt_node.input_keys == original_node.input_keys
            assert (
                rebuilt_node.fallback_default == original_node.fallback_default
            )
            assert (
                rebuilt_node.subsystem.inputs_count
                == original_node.subsystem.inputs_count
            )
            assert rebuilt_node.subsystem.membership_function_pool == (
                original_node.subsystem.membership_function_pool
            )
            assert (
                rebuilt_node.subsystem.rules == original_node.subsystem.rules
            )

        rebuilt.nodes[0].subsystem.rules[0].antecedents.append((0, 0))
        assert original.nodes[0].subsystem.rules[0].antecedents == [
            (0, 0),
            (1, 1),
        ]

    def test_hydrate_length_mismatch_raises(self) -> None:
        template = _make_controller()
        flat_genes = flatten_chromosome(template)

        with pytest.raises((ValueError, IndexError)):
            _ = hydrate_chromosome_blueprint(flat_genes[:-1], template)

        with pytest.raises(ValueError, match="Chromosome gene count mismatch"):
            _ = hydrate_chromosome_blueprint([*flat_genes, 0.0], template)

    def test_flatten_unknown_mf_param_raises(self) -> None:
        unknown_membership_function = _UnknownMFParam()
        controller = ControllerChromosome(
            nodes=(
                SubsystemNode(
                    name="bad",
                    scope="ship",
                    input_keys=("x",),
                    subsystem=SubsystemChromosome(
                        inputs_count=1,
                        membership_function_pool=[unknown_membership_function],
                        rules=[
                            RuleGene(
                                antecedents=[(0, 0)],
                                consequent_coefficients=[1.0],
                                consequent_offset=0.0,
                                activation_gate=1.0,
                            )
                        ],
                    ),
                ),
            )
        )
        with pytest.raises(
            ValueError,
            match="unknown membership function type",
        ):
            _ = flatten_chromosome(controller)

    def test_hydrate_unknown_mf_param_raises(self) -> None:
        unknown_membership_function = _UnknownMFParam()
        template = ControllerChromosome(
            nodes=(
                SubsystemNode(
                    name="bad",
                    scope="ship",
                    input_keys=("x",),
                    subsystem=SubsystemChromosome(
                        inputs_count=1,
                        membership_function_pool=[unknown_membership_function],
                        rules=[
                            RuleGene(
                                antecedents=[(0, 0)],
                                consequent_coefficients=[1.0],
                                consequent_offset=0.0,
                                activation_gate=1.0,
                            )
                        ],
                    ),
                ),
            )
        )
        with pytest.raises(
            ValueError,
            match="unknown membership function type",
        ):
            _ = hydrate_chromosome_blueprint(
                [0.0, 0.0, 1.0, 0.0, 1.0],
                template,
            )


class TestGateClamping:
    def test_create_gate_indices_and_clamp_genes(self) -> None:
        controller = _make_controller()
        flat_genes = flatten_chromosome(controller)
        gate_indices = create_gate_indices(controller)

        assert gate_indices.dtype == np.intp
        assert gate_indices.tolist() == [10, 16]

        mutated = flat_genes.copy()
        mutated[10] = -2.5
        mutated[16] = 3.75

        clamped = clamp_gate_genes(mutated, gate_indices)
        assert clamped[10] == pytest.approx(0.0)
        assert clamped[16] == pytest.approx(1.0)
        assert mutated[10] == pytest.approx(-2.5)
        assert mutated[16] == pytest.approx(3.75)

    def test_clamp_gate_array_in_place_and_empty_indices(self) -> None:
        genes = np.array([-0.5, 0.25, 1.5], dtype=np.float64)
        indices = np.array([0, 2], dtype=np.intp)
        clamp_gate_array_in_place(genes, indices)
        np.testing.assert_allclose(genes, np.array([0.0, 0.25, 1.0]))

        empty_indices = np.empty(0, dtype=np.intp)
        clamp_gate_array_in_place(genes, empty_indices)
        np.testing.assert_allclose(genes, np.array([0.0, 0.25, 1.0]))


class TestGeometryRepair:
    def test_create_geometry_repair_maps_and_repair_invariants(self) -> None:
        controller = _make_controller()
        triangular_map, trapezoidal_map = create_geometry_repair_maps(
            controller,
        )

        assert triangular_map.shape == (2, 3)
        assert trapezoidal_map.shape == (1, 4)
        assert triangular_map.tolist() == [[0, 1, 2], [11, 12, 13]]
        assert trapezoidal_map.tolist() == [[3, 4, 5, 6]]

        raw_genes = flatten_chromosome(controller)
        raw_genes[0] = 0.8
        raw_genes[1] = 0.7
        raw_genes[2] = 0.6
        raw_genes[3] = 0.9
        raw_genes[4] = 0.85
        raw_genes[5] = 0.8
        raw_genes[6] = 0.7

        min_width: Final[float] = 0.1
        repaired = repair_geometry_invariants(
            raw_genes,
            triangular_map,
            trapezoidal_map,
            min_width=min_width,
        )

        assert repaired[0] == pytest.approx(0.8)
        assert repaired[1] >= repaired[0] + min_width - 1e-12
        assert repaired[2] >= repaired[1] + min_width - 1e-12
        assert repaired[3] == pytest.approx(0.9)
        assert repaired[4] >= repaired[3] + min_width - 1e-12
        assert repaired[5] >= repaired[4] + min_width - 1e-12
        assert repaired[6] >= repaired[5] + min_width - 1e-12
        assert raw_genes[1] == pytest.approx(0.7)

    def test_repair_geometry_maps_when_one_mf_kind_absent(self) -> None:
        triangular_only = ControllerChromosome(
            nodes=(
                SubsystemNode(
                    name="triangular_only",
                    scope="ship",
                    input_keys=("x",),
                    subsystem=SubsystemChromosome(
                        inputs_count=1,
                        membership_function_pool=[
                            MFParamTriangular(0.0, 0.5, 1.0)
                        ],
                        rules=[
                            RuleGene(
                                antecedents=[(0, 0)],
                                consequent_coefficients=[1.0],
                                consequent_offset=0.0,
                                activation_gate=1.0,
                            )
                        ],
                    ),
                ),
            )
        )
        triangular_map, trapezoidal_map = create_geometry_repair_maps(
            triangular_only,
        )
        assert triangular_map.shape == (1, 3)
        assert trapezoidal_map.shape == (0, 4)

        genes = np.array([0.5, 0.2, 0.1, 1.0, 0.0, 1.0], dtype=np.float64)
        repair_geometry_array_in_place(
            genes,
            triangular_map,
            trapezoidal_map,
            min_width=0.05,
        )
        assert genes[1] >= genes[0] + 0.05 - 1e-12
        assert genes[2] >= genes[1] + 0.05 - 1e-12

    def test_create_geometry_repair_maps_unknown_mf_raises(self) -> None:
        unknown_membership_function = _UnknownMFParam()
        controller = ControllerChromosome(
            nodes=(
                SubsystemNode(
                    name="bad",
                    scope="ship",
                    input_keys=("x",),
                    subsystem=SubsystemChromosome(
                        inputs_count=1,
                        membership_function_pool=[unknown_membership_function],
                        rules=[
                            RuleGene(
                                antecedents=[(0, 0)],
                                consequent_coefficients=[1.0],
                                consequent_offset=0.0,
                                activation_gate=1.0,
                            )
                        ],
                    ),
                ),
            )
        )
        with pytest.raises(
            ValueError,
            match="unknown membership function type",
        ):
            _ = create_geometry_repair_maps(controller)


class TestDefaultControllerTemplate:
    def test_default_template_is_valid_and_round_trippable(
        self,
        default_controller_template: ControllerChromosome,
        default_flat_genome: FlatGenome,
        default_gate_indices: npt.NDArray[np.intp],
        default_geometry_maps: tuple[
            npt.NDArray[np.intp], npt.NDArray[np.intp]
        ],
    ) -> None:
        validate_dag_topology(default_controller_template)

        assert len(default_controller_template.nodes) == 9
        roles_by_name = {
            node.name: node.role for node in default_controller_template.nodes
        }
        assert roles_by_name["asteroid_threat"] == "threat"
        assert roles_by_name["asteroid_target"] == "target"

        rebuilt = hydrate_chromosome_blueprint(
            default_flat_genome,
            default_controller_template,
        )
        assert flatten_chromosome(rebuilt) == pytest.approx(
            default_flat_genome
        )
        assert [node.role for node in rebuilt.nodes] == [
            n.role for n in default_controller_template.nodes
        ]

        expected_rules = sum(
            len(node.subsystem.rules)
            for node in default_controller_template.nodes
        )
        assert default_gate_indices.size == expected_rules

        triangular_map, trapezoidal_map = default_geometry_maps
        assert triangular_map.ndim == 2 and triangular_map.shape[1] == 3
        assert trapezoidal_map.ndim == 2 and trapezoidal_map.shape[1] == 4

        for node in rebuilt.nodes:
            engine = compile_subsystem(node.subsystem)
            assert engine.inputs_count == node.subsystem.inputs_count
            assert engine.rules_count == len(node.subsystem.rules)


_FINITE_FLOATS = st.floats(
    min_value=-10.0,
    max_value=10.0,
    allow_nan=False,
    allow_infinity=False,
)

_GATE_FLOATS = st.floats(
    min_value=-5.0,
    max_value=5.0,
    allow_nan=False,
    allow_infinity=False,
)

_SCOPES: st.SearchStrategy[NodeScope] = st.sampled_from(
    ["per_asteroid", "ship"]
)


@st.composite
def _mf_params(draw: st.DrawFn) -> MFParam:
    if draw(st.booleans()):
        values = sorted(draw(st.lists(_FINITE_FLOATS, min_size=3, max_size=3)))
        return MFParamTriangular(
            left=values[0],
            center=values[1],
            right=values[2],
        )
    values = sorted(draw(st.lists(_FINITE_FLOATS, min_size=4, max_size=4)))
    return MFParamTrapezoidal(
        left_base=values[0],
        left_peak=values[1],
        right_peak=values[2],
        right_base=values[3],
    )


@st.composite
def _valid_subsystems(draw: st.DrawFn) -> SubsystemChromosome:
    inputs_count = draw(st.integers(min_value=1, max_value=4))
    pool = draw(st.lists(_mf_params(), min_size=1, max_size=4))
    pool_size = len(pool)

    antecedent_item = st.tuples(
        st.integers(min_value=0, max_value=inputs_count - 1),
        st.integers(min_value=0, max_value=pool_size - 1),
    )

    rule_strategy = st.builds(
        RuleGene,
        antecedents=st.lists(antecedent_item, min_size=0, max_size=4),
        consequent_coefficients=st.lists(
            _FINITE_FLOATS,
            min_size=inputs_count,
            max_size=inputs_count,
        ),
        consequent_offset=_FINITE_FLOATS,
        activation_gate=_GATE_FLOATS,
    )

    rules = draw(st.lists(rule_strategy, min_size=1, max_size=4))
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=pool,
        rules=rules,
    )


@st.composite
def _valid_controllers(draw: st.DrawFn) -> ControllerChromosome:
    node_count = draw(st.integers(min_value=1, max_value=4))
    available_roles: list[NodeRole] = []
    if draw(st.booleans()):
        available_roles.append("threat")
        available_roles.append("target")
    else:
        available_roles.append("target")
        available_roles.append("threat")

    nodes: list[SubsystemNode] = []
    for index in range(node_count):
        subsystem = draw(_valid_subsystems())
        role = (
            available_roles.pop()
            if available_roles and draw(st.booleans())
            else None
        )
        scope: NodeScope = (
            "per_asteroid" if role in ("threat", "target") else draw(_SCOPES)
        )
        input_keys = tuple(
            f"in_{index}_{k}" for k in range(subsystem.inputs_count)
        )
        fallback = draw(_FINITE_FLOATS)
        nodes.append(
            SubsystemNode(
                name=f"node_{index}",
                scope=scope,
                input_keys=input_keys,
                subsystem=subsystem,
                fallback_default=fallback,
                role=role,
            )
        )
    return ControllerChromosome(nodes=tuple(nodes))


@given(controller=_valid_controllers())
@settings(max_examples=75)
def test_generated_controller_passes_topology_validation(
    controller: ControllerChromosome,
) -> None:
    validate_dag_topology(controller)


@given(controller=_valid_controllers())
@settings(max_examples=75)
def test_flatten_hydrate_round_trip_and_genome_length(
    controller: ControllerChromosome,
) -> None:
    flat_genes = flatten_chromosome(controller)

    total_genes = 0
    for node in controller.nodes:
        subsystem = node.subsystem
        for param in subsystem.membership_function_pool:
            total_genes += param.gene_count
        for rule in subsystem.rules:
            total_genes += len(rule.consequent_coefficients) + 2

    assert len(flat_genes) == total_genes

    hydrated = hydrate_chromosome_blueprint(flat_genes, controller)
    assert flatten_chromosome(hydrated) == flat_genes
    assert len(hydrated.nodes) == len(controller.nodes)

    for original, rebuilt in zip(
        controller.nodes,
        hydrated.nodes,
        strict=True,
    ):
        assert rebuilt.name == original.name
        assert rebuilt.scope == original.scope
        assert rebuilt.role == original.role
        assert rebuilt.input_keys == original.input_keys
        assert rebuilt.fallback_default == original.fallback_default
        assert (
            rebuilt.subsystem.inputs_count == original.subsystem.inputs_count
        )
        assert rebuilt.subsystem.rules == original.subsystem.rules


@given(controller=_valid_controllers(), data=st.data())
@settings(max_examples=50)
def test_hydrate_arbitrary_finite_genes_matches_template_shape(
    controller: ControllerChromosome,
    data: st.DataObject,
) -> None:
    template_flat = flatten_chromosome(controller)
    arbitrary_genes = data.draw(
        st.lists(
            _FINITE_FLOATS,
            min_size=len(template_flat),
            max_size=len(template_flat),
        )
    )
    rebuilt = hydrate_chromosome_blueprint(arbitrary_genes, controller)
    assert flatten_chromosome(rebuilt) == arbitrary_genes


@given(controller=_valid_controllers(), data=st.data())
@settings(max_examples=50)
def test_clamp_gate_genes_bounds_and_idempotence(
    controller: ControllerChromosome,
    data: st.DataObject,
) -> None:
    gate_indices: npt.NDArray[np.intp] = create_gate_indices(controller)
    base_flat = flatten_chromosome(controller)
    perturbed = data.draw(
        st.lists(
            _GATE_FLOATS,
            min_size=len(base_flat),
            max_size=len(base_flat),
        )
    )

    clamped_once = clamp_gate_genes(perturbed, gate_indices)
    for index in gate_indices.tolist():  # pyright: ignore[reportAny]
        index: int
        assert 0.0 <= clamped_once[index] <= 1.0

    gate_set: set[int] = set(gate_indices.tolist())  # pyright: ignore[reportAny]
    for position, (before_value, after_value) in enumerate(
        zip(perturbed, clamped_once, strict=True)
    ):
        if position not in gate_set:
            assert before_value == after_value

    clamped_twice = clamp_gate_genes(clamped_once, gate_indices)
    assert clamped_twice == clamped_once

    perturbed_array = np.array(perturbed, dtype=np.float64)
    clamp_gate_array_in_place(perturbed_array, gate_indices)
    assert perturbed_array.tolist() == clamped_once


@given(
    controller=_valid_controllers(),
    min_width=st.floats(
        min_value=0.0,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
    ),
    data=st.data(),
)
@settings(max_examples=60)
def test_repair_geometry_invariants_ordering_and_idempotence(
    controller: ControllerChromosome,
    min_width: float,
    data: st.DataObject,
) -> None:
    triangular_map, trapezoidal_map = create_geometry_repair_maps(controller)
    base_flat = flatten_chromosome(controller)
    raw_genes = data.draw(
        st.lists(
            _FINITE_FLOATS,
            min_size=len(base_flat),
            max_size=len(base_flat),
        )
    )

    repaired = repair_geometry_invariants(
        raw_genes,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )

    for repair_map in (triangular_map, trapezoidal_map):
        for row in repair_map.tolist():  # pyright: ignore[reportAny]
            row: list[int]
            for left_position, right_position in zip(
                row[:-1],
                row[1:],
                strict=True,
            ):
                left_position: int
                right_position: int
                left_value = repaired[left_position]
                right_value = repaired[right_position]
                _ = assume(
                    math.isfinite(left_value) and math.isfinite(right_value)
                )
                assert right_value >= left_value + min_width - 1e-12

    repaired_again = repair_geometry_invariants(
        repaired,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )
    assert repaired_again == pytest.approx(repaired)

    genes = np.array(raw_genes, dtype=np.float64)
    repair_geometry_array_in_place(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )
    assert genes.tolist() == repaired


@given(controller=_valid_controllers(), data=st.data())
@settings(max_examples=40)
def test_compiled_subsystems_produce_finite_outputs_on_valid_inputs(
    controller: ControllerChromosome,
    data: st.DataObject,
) -> None:
    for node in controller.nodes:
        engine = compile_subsystem(node.subsystem)
        inputs = data.draw(
            st.lists(
                st.floats(
                    min_value=-2.0,
                    max_value=2.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=node.subsystem.inputs_count,
                max_size=node.subsystem.inputs_count,
            )
        )
        output = engine.infer(inputs, fallback_default=node.fallback_default)
        assert math.isfinite(output)


def test_default_template_fixtures_invariants(
    default_controller_template: ControllerChromosome,
    default_flat_genome: FlatGenome,
    default_gate_indices: npt.NDArray[np.intp],
    default_geometry_maps: tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]],
) -> None:
    validate_dag_topology(default_controller_template)
    assert len(default_flat_genome) > 0

    clamped = clamp_gate_genes(default_flat_genome, default_gate_indices)
    assert clamped == pytest.approx(default_flat_genome)

    triangular_map, trapezoidal_map = default_geometry_maps
    min_width = 0.05
    repaired = repair_geometry_invariants(
        default_flat_genome,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )

    for repair_map in (triangular_map, trapezoidal_map):
        for row in repair_map.tolist():  # pyright: ignore[reportAny]
            row: list[int]
            for left_position, right_position in zip(
                row[:-1],
                row[1:],
                strict=True,
            ):
                left_position: int
                right_position: int
                assert (
                    repaired[right_position]
                    >= repaired[left_position] + min_width - 1e-12
                )

    repaired_twice = repair_geometry_invariants(
        repaired,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )
    assert repaired_twice == pytest.approx(repaired)

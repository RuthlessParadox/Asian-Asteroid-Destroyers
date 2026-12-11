from __future__ import annotations

from typing import TYPE_CHECKING

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    clamp_and_repair_genome,
    clamp_gate_genes,
    create_gate_indices,
    create_geometry_repair_maps,
    repair_geometric_invariants,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes.types import (
        MFParam,
        NodeRole,
        NodeScope,
    )


class _UnsupportedMFParam:
    @property
    def gene_count(self) -> int:
        return 2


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


def _make_rule(
    *,
    coefficient_count: int = 2,
    offset: float = 0.0,
    gate: float = 0.75,
) -> RuleGene:
    return RuleGene(
        antecedents=[(0, 0)],
        consequent_coefficients=[0.1 * i for i in range(coefficient_count)],
        consequent_offset=offset,
        activation_gate=gate,
    )


def _make_node(
    name: str,
    *,
    membership_function_params: list[MFParam] | None = None,
    rules: list[RuleGene] | None = None,
    scope: NodeScope = "ship",
    input_keys: tuple[str, ...] = ("x", "y"),
    inputs_count: int = 2,
    fallback_default: float = 0.0,
    role: NodeRole | None = None,
) -> SubsystemNode:
    membership_function_pool = (
        list(membership_function_params)
        if membership_function_params is not None
        else []
    )
    rule_list = list(rules) if rules is not None else []
    return SubsystemNode(
        name=name,
        scope=scope,
        input_keys=input_keys,
        subsystem=SubsystemChromosome(
            inputs_count=inputs_count,
            membership_function_pool=membership_function_pool,
            rules=rule_list,
        ),
        fallback_default=fallback_default,
        role=role,
    )


def test_create_geometry_repair_maps_empty_chromosome() -> None:
    chromosome = ControllerChromosome(nodes=())

    triangular_map, trapezoidal_map = create_geometry_repair_maps(chromosome)

    assert triangular_map.shape == (0, 3)
    assert trapezoidal_map.shape == (0, 4)
    assert triangular_map.dtype == np.intp
    assert trapezoidal_map.dtype == np.intp


def test_create_geometry_repair_maps_node_without_mfs_but_with_rules() -> None:
    node = _make_node(
        "rule_only",
        membership_function_params=[],
        rules=[
            _make_rule(coefficient_count=3),
            _make_rule(coefficient_count=1),
        ],
    )
    chromosome = ControllerChromosome(nodes=(node,))

    triangular_map, trapezoidal_map = create_geometry_repair_maps(chromosome)

    assert triangular_map.shape == (0, 3)
    assert trapezoidal_map.shape == (0, 4)
    assert triangular_map.dtype == np.intp
    assert trapezoidal_map.dtype == np.intp


def test_create_geometry_repair_maps_mixed_mfs_and_multiple_nodes() -> None:
    node_0 = _make_node(
        "node_0",
        membership_function_params=[
            _make_triangular(-1.0, 0.0, 1.0),
            _make_trapezoidal(-1.0, -0.5, 0.5, 1.0),
        ],
        rules=[_make_rule(coefficient_count=2)],
    )
    node_1 = _make_node(
        "node_1",
        membership_function_params=[
            _make_trapezoidal(-0.8, -0.2, 0.2, 0.8),
            _make_triangular(-0.5, 0.0, 0.5),
        ],
        rules=[_make_rule(coefficient_count=1)],
    )
    chromosome = ControllerChromosome(nodes=(node_0, node_1))

    triangular_map, trapezoidal_map = create_geometry_repair_maps(chromosome)

    np.testing.assert_array_equal(
        triangular_map,
        np.array([[0, 1, 2], [15, 16, 17]], dtype=np.intp),
    )
    np.testing.assert_array_equal(
        trapezoidal_map,
        np.array([[3, 4, 5, 6], [11, 12, 13, 14]], dtype=np.intp),
    )
    assert triangular_map.dtype == np.intp
    assert trapezoidal_map.dtype == np.intp


def test_create_geometry_repair_maps_unsupported_mf_raises_value_error() -> (
    None
):
    unsupported = _UnsupportedMFParam()
    node = _make_node(
        "bad_membership_function",
        membership_function_params=[unsupported],
    )
    chromosome = ControllerChromosome(nodes=(node,))

    with pytest.raises(
        ValueError,
        match="Unsupported membership function parameter type",
    ):
        _ = create_geometry_repair_maps(chromosome)


@pytest.mark.parametrize(
    "chromosome",
    [
        ControllerChromosome(nodes=()),
        ControllerChromosome(
            nodes=(
                _make_node(
                    "no_rules",
                    membership_function_params=[
                        _make_triangular(0.0, 0.5, 1.0),
                        _make_trapezoidal(-1.0, -0.5, 0.5, 1.0),
                    ],
                    rules=[],
                ),
            )
        ),
    ],
)
def test_create_gate_indices_empty_when_no_rules(
    chromosome: ControllerChromosome,
) -> None:
    gates = create_gate_indices(chromosome)

    assert gates.shape == (0,)
    assert gates.dtype == np.intp


def test_create_gate_indices_tracks_offsets_across_mfs_and_rules() -> None:
    node_0 = _make_node(
        "node_0",
        membership_function_params=[_make_triangular(-1.0, 0.0, 1.0)],
        rules=[
            _make_rule(coefficient_count=2),
            _make_rule(coefficient_count=0),
        ],
    )
    node_1 = _make_node(
        "n1",
        membership_function_params=[_make_trapezoidal(-1.0, -0.4, 0.4, 1.0)],
        rules=[_make_rule(coefficient_count=3)],
    )
    chromosome = ControllerChromosome(nodes=(node_0, node_1))

    gates = create_gate_indices(chromosome)

    np.testing.assert_array_equal(gates, np.array([6, 8, 17], dtype=np.intp))
    assert gates.dtype == np.intp


def test_clamp_gate_genes_clamps_in_place_and_preserves_other_genes() -> None:
    genes = np.array([-2.5, 0.0, 0.4, 1.0, 3.7, -9.0], dtype=np.float64)
    gate_indices = np.array([0, 2, 4], dtype=np.intp)

    clamp_gate_genes(genes, gate_indices)

    np.testing.assert_allclose(
        genes,
        np.array([0.0, 0.0, 0.4, 1.0, 1.0, -9.0], dtype=np.float64),
    )


def test_clamp_gate_genes_empty_inputs_are_noops() -> None:
    genes = np.array([-1.0, 2.0], dtype=np.float64)
    clamp_gate_genes(genes, np.empty((0,), dtype=np.intp))
    np.testing.assert_allclose(genes, np.array([-1.0, 2.0], dtype=np.float64))

    empty_genes = np.empty((0,), dtype=np.float64)
    clamp_gate_genes(empty_genes, np.empty((0,), dtype=np.intp))
    assert empty_genes.size == 0


def test_repair_geometric_invariants_default_min_width() -> None:
    genes = np.array([0.1, 0.12, 0.05], dtype=np.float64)
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)

    repair_geometric_invariants(genes, triangular_map, trapezoidal_map)

    np.testing.assert_allclose(
        genes,
        np.array([0.1, 0.15, 0.2], dtype=np.float64),
    )


def test_repair_geometric_invariants_valid_genes_unchanged() -> None:
    genes = np.array([-1.0, -0.5, 0.2, 0.8, 99.0], dtype=np.float64)
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.array([[1, 2, 3, 4]], dtype=np.intp)

    repair_geometric_invariants(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=0.05,
    )

    np.testing.assert_allclose(
        genes,
        np.array([-1.0, -0.5, 0.2, 0.8, 99.0], dtype=np.float64),
    )


def test_repair_geometric_invariants_repairs_inverted_and_equal_vertices() -> (
    None
):
    genes = np.array(
        [0.5, 0.5, 0.1, 0.2, 0.1, 0.1, 0.0, -42.0],
        dtype=np.float64,
    )
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.array([[3, 4, 5, 6]], dtype=np.intp)

    repair_geometric_invariants(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=0.1,
    )

    np.testing.assert_allclose(
        genes,
        np.array([0.5, 0.6, 0.7, 0.2, 0.3, 0.4, 0.5, -42.0], dtype=np.float64),
    )


def test_repair_geometric_invariants_non_contiguous_indices() -> None:
    genes = np.array(
        [9.0, -0.5, -0.1, 0.0, 0.0, -0.2, 0.3, 0.1],
        dtype=np.float64,
    )
    triangular_map = np.array([[6, 2, 4]], dtype=np.intp)
    trapezoidal_map = np.array([[7, 3, 5, 1]], dtype=np.intp)

    repair_geometric_invariants(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=0.05,
    )

    np.testing.assert_allclose(
        genes,
        np.array(
            [9.0, 0.25, 0.35, 0.15, 0.4, 0.2, 0.3, 0.1],
            dtype=np.float64,
        ),
    )


def test_repair_geometric_invariants_zero_min_width_enforces_non_decreasing() -> (
    None
):
    genes = np.array([0.4, 0.1, 0.0], dtype=np.float64)
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)

    repair_geometric_invariants(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=0.0,
    )

    np.testing.assert_allclose(
        genes,
        np.array([0.4, 0.4, 0.4], dtype=np.float64),
    )


def test_repair_geometric_invariants_empty_maps_and_empty_genes() -> None:
    genes = np.array([0.5, -0.5], dtype=np.float64)
    repair_geometric_invariants(
        genes,
        np.empty((0, 3), dtype=np.intp),
        np.empty((0, 4), dtype=np.intp),
        min_width=0.05,
    )
    np.testing.assert_allclose(genes, np.array([0.5, -0.5], dtype=np.float64))

    empty_genes = np.empty((0,), dtype=np.float64)
    repair_geometric_invariants(
        empty_genes,
        np.empty((0, 3), dtype=np.intp),
        np.empty((0, 4), dtype=np.intp),
    )
    assert empty_genes.size == 0


def test_clamp_and_repair_genome_default_bounds_and_width() -> None:
    genes = np.array([-3.0, 2.0, 0.0, 0.01, -2.0, 2.5], dtype=np.float64)
    triangular_map = np.array([[2, 3, 4]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)
    gate_indices = np.array([0, 1, 5], dtype=np.intp)

    clamp_and_repair_genome(
        genes,
        gate_indices,
        triangular_map,
        trapezoidal_map,
    )

    np.testing.assert_allclose(
        genes,
        np.array([0.0, 1.0, 0.0, 0.05, 0.1, 1.0], dtype=np.float64),
    )


def test_clamp_and_repair_genome_order_and_bounds() -> None:
    genes = np.array(
        [1.8, 0.2, -0.8, 0.5, -0.5, 0.25, 2.0, -5.0],
        dtype=np.float64,
    )
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)
    gate_indices = np.array([6], dtype=np.intp)

    clamp_and_repair_genome(
        genes,
        gate_indices,
        triangular_map,
        trapezoidal_map,
        param_min=-1.5,
        param_max=1.5,
        min_width=0.1,
    )

    np.testing.assert_allclose(
        genes,
        np.array(
            [1.5, 1.6, 1.7, 0.5, -0.5, 0.25, 1.0, -1.5],
            dtype=np.float64,
        ),
    )


def test_clamp_and_repair_genome_gate_clamp_runs_last() -> None:
    genes = np.array([-2.0, -1.95, 5.0], dtype=np.float64)
    triangular_map = np.array([[0, 1, 2]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)
    gate_indices = np.array([2], dtype=np.intp)

    clamp_and_repair_genome(
        genes,
        gate_indices,
        triangular_map,
        trapezoidal_map,
        param_min=-2.0,
        param_max=10.0,
        min_width=0.05,
    )

    np.testing.assert_allclose(
        genes,
        np.array([-2.0, -1.95, 1.0], dtype=np.float64),
    )


def test_non_finite_floats_behavior() -> None:
    genes = np.array(
        [np.inf, -np.inf, np.nan, 0.2, 2.0, -2.0],
        dtype=np.float64,
    )
    triangular_map = np.array([[3, 4, 5]], dtype=np.intp)
    trapezoidal_map = np.empty((0, 4), dtype=np.intp)
    gate_indices = np.array([0, 1, 2], dtype=np.intp)

    clamp_and_repair_genome(
        genes,
        gate_indices,
        triangular_map,
        trapezoidal_map,
    )

    assert genes.item(0) == 1.0
    assert genes.item(1) == 0.0
    assert np.isnan(genes.item(2))
    assert genes.item(3) == 0.2
    assert genes.item(4) == 1.5
    assert genes.item(5) == 1.55


def _build_index_arrays(
    gene_length: int,
    triangular_count: int,
    trapezoidal_count: int,
    gate_count: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    triangular_rows: list[list[int]] = []
    trapezoidal_rows: list[list[int]] = []
    cursor = 0

    for _ in range(triangular_count):
        if cursor + 3 <= gene_length:
            triangular_rows.append([cursor, cursor + 1, cursor + 2])
            cursor += 3

    for _ in range(trapezoidal_count):
        if cursor + 4 <= gene_length:
            trapezoidal_rows.append(
                [cursor, cursor + 1, cursor + 2, cursor + 3]
            )
            cursor += 4

    gates = [
        index for index in range(cursor, min(cursor + gate_count, gene_length))
    ]

    triangular_array = (
        np.array(triangular_rows, dtype=np.intp)
        if triangular_rows
        else np.empty((0, 3), dtype=np.intp)
    )
    trapezoidal_array = (
        np.array(trapezoidal_rows, dtype=np.intp)
        if trapezoidal_rows
        else np.empty((0, 4), dtype=np.intp)
    )
    gate_array = np.array(gates, dtype=np.intp)
    return triangular_array, trapezoidal_array, gate_array


@given(
    values=st.lists(
        st.floats(
            min_value=-100.0,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=0,
        max_size=40,
    ),
    triangular_count=st.integers(min_value=0, max_value=5),
    trapezoidal_count=st.integers(min_value=0, max_value=5),
    min_width=st.floats(
        min_value=0.0,
        max_value=2.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=50)
def test_prop_repair_geometric_invariants(
    values: list[float],
    triangular_count: int,
    trapezoidal_count: int,
    min_width: float,
) -> None:
    genes = np.array(values, dtype=np.float64)
    triangular_map, trapezoidal_map, _ = _build_index_arrays(
        len(values),
        triangular_count,
        trapezoidal_count,
        gate_count=0,
    )

    repair_geometric_invariants(
        genes,
        triangular_map,
        trapezoidal_map,
        min_width=min_width,
    )

    for repair_map in (triangular_map, trapezoidal_map):
        for row in repair_map:  # pyright: ignore[reportAny]
            row: npt.NDArray[np.intp]
            for column in range(len(row) - 1):
                left_value = genes.item(row.item(column))
                right_value = genes.item(row.item(column + 1))
                assert right_value >= left_value + min_width - 1e-9


@given(
    values=st.lists(
        st.floats(
            min_value=-100.0,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=0,
        max_size=40,
    ),
    gate_count=st.integers(min_value=0, max_value=15),
)
@settings(max_examples=50)
def test_prop_clamp_gate_genes_within_unit_interval(
    values: list[float],
    gate_count: int,
) -> None:
    genes = np.array(values, dtype=np.float64)
    _, _, gate_indices = _build_index_arrays(
        len(values),
        triangular_count=0,
        trapezoidal_count=0,
        gate_count=gate_count,
    )

    clamp_gate_genes(genes, gate_indices)

    if gate_indices.size > 0:
        assert np.all(genes[gate_indices] >= 0.0)
        assert np.all(genes[gate_indices] <= 1.0)


@given(
    values=st.lists(
        st.floats(
            min_value=-100.0,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=0,
        max_size=40,
    ),
    triangular_count=st.integers(min_value=0, max_value=4),
    trapezoidal_count=st.integers(min_value=0, max_value=4),
    gate_count=st.integers(min_value=0, max_value=8),
    param_min=st.floats(
        min_value=-10.0,
        max_value=0.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    param_max=st.floats(
        min_value=0.5,
        max_value=10.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    min_width=st.floats(
        min_value=0.0,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=50)
def test_prop_clamp_and_repair_genome_invariants(
    values: list[float],
    triangular_count: int,
    trapezoidal_count: int,
    gate_count: int,
    param_min: float,
    param_max: float,
    min_width: float,
) -> None:
    genes = np.array(values, dtype=np.float64)
    triangular_map, trapezoidal_map, gate_indices = _build_index_arrays(
        len(values),
        triangular_count=triangular_count,
        trapezoidal_count=trapezoidal_count,
        gate_count=gate_count,
    )

    clamp_and_repair_genome(
        genes,
        gate_indices,
        triangular_map,
        trapezoidal_map,
        param_min=param_min,
        param_max=param_max,
        min_width=min_width,
    )

    if genes.size > 0:
        assert np.all(genes >= param_min)

    for repair_map in (triangular_map, trapezoidal_map):
        for row in repair_map:  # pyright: ignore[reportAny]
            row: npt.NDArray[np.intp]
            for column in range(len(row) - 1):
                left_value = genes.item(row.item(column))
                right_value = genes.item(row.item(column + 1))
                assert right_value >= left_value + min_width - 1e-9

    if gate_indices.size > 0:
        assert np.all(genes[gate_indices] >= 0.0)
        assert np.all(genes[gate_indices] <= 1.0)

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, get_args

import pytest

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    NodeScope,
    get_default_controller_template,
    validate_dag_topology,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.chromosomes import MFParam, SubsystemNode

_VALID_SCOPES: Final[tuple[str, ...]] = get_args(NodeScope)
_MF_MIN_BOUND: Final[float] = -1.0
_MF_MAX_BOUND: Final[float] = 1.0

_EXPECTED_ROLES: Final[frozenset[str]] = frozenset(
    {"threat", "target", "thrust", "turn_rate", "fire", "mine"}
)


def _iterable_nodes() -> tuple[SubsystemNode, ...]:
    return get_default_controller_template().nodes


def _node_id(node: SubsystemNode) -> str:
    return node.name or "<unnamed>"


def _assert_real_number(value: object, context: str) -> float:
    assert isinstance(value, (int, float)) and not isinstance(value, bool), (
        f"Expected real number (not bool), got {type(value).__name__} in "
        + f"{context}"
    )
    number = float(value)
    assert math.isfinite(number), f"Non-finite value {number} in {context}"
    return number


def _assert_strict_int(value: object, context: str) -> int:
    assert isinstance(value, int) and not isinstance(value, bool), (
        f"Expected int (not bool), got {type(value).__name__} in {context}"
    )
    return value


def test_default_template_returns_valid_controller_chromosome() -> None:
    chromosome = get_default_controller_template()

    assert isinstance(chromosome, ControllerChromosome)
    validate_dag_topology(chromosome)

    present_roles = {
        node.role for node in chromosome.nodes if node.role is not None
    }
    assert present_roles == _EXPECTED_ROLES


@pytest.mark.parametrize("node", _iterable_nodes(), ids=_node_id)
def test_node_structural_invariants(node: SubsystemNode) -> None:
    assert isinstance(node.name, str)
    assert node.name != ""
    assert node.scope in _VALID_SCOPES
    _ = _assert_real_number(
        node.fallback_default,
        f"{node.name}.fallback_default",
    )

    subsystem = node.subsystem
    inputs_count = _assert_strict_int(
        subsystem.inputs_count,
        f"{node.name}.subsystem.inputs_count",
    )
    assert inputs_count > 0
    assert len(node.input_keys) == inputs_count
    assert len(subsystem.membership_function_pool) > 0
    assert len(subsystem.rules) > 0


@pytest.mark.parametrize("node", _iterable_nodes(), ids=_node_id)
def test_rules_dimensions_and_bounds(node: SubsystemNode) -> None:
    subsystem = node.subsystem
    pool_size = len(subsystem.membership_function_pool)
    inputs_count = _assert_strict_int(
        subsystem.inputs_count,
        f"{node.name}.subsystem.inputs_count",
    )

    for rule_index, rule in enumerate(subsystem.rules):
        rule_context = f"{node.name} rule {rule_index}"
        _ = _assert_real_number(
            rule.consequent_offset,
            f"{rule_context}.consequent_offset",
        )
        gate = _assert_real_number(
            rule.activation_gate,
            f"{rule_context}.activation_gate",
        )
        assert 0.0 <= gate <= 1.0, (
            f"Out-of-range activation_gate {gate} in {rule_context}"
        )

        assert len(rule.consequent_coefficients) == inputs_count, (
            f"Coefficient count mismatch in {rule_context}"
        )
        for coefficient_index, coefficient in enumerate(
            rule.consequent_coefficients
        ):
            _ = _assert_real_number(
                coefficient,
                f"{rule_context} coefficient[{coefficient_index}]",
            )

        seen_input_indices: set[int] = set()
        for antecedent_index, antecedent in enumerate(rule.antecedents):
            raw_input_index, raw_membership_function_index = antecedent
            input_index = _assert_strict_int(
                raw_input_index,
                f"{rule_context} antecedent[{antecedent_index}].input_index",
            )
            membership_function_index = _assert_strict_int(
                raw_membership_function_index,
                f"{rule_context} antecedent[{antecedent_index}]"
                + ".membership_function_index",
            )
            assert input_index not in seen_input_indices, (
                f"Duplicate input_index {input_index} in {rule_context}"
            )
            seen_input_indices.add(input_index)

            assert 0 <= input_index < inputs_count, (
                f"Out-of-range input_index {input_index} in {rule_context}"
            )
            assert 0 <= membership_function_index < pool_size, (
                "Out-of-range membership_function_index "
                + f"{membership_function_index} in {rule_context}"
            )


def _assert_bounded_membership_function_value(
    value: object,
    context: str,
) -> float:
    bounded = _assert_real_number(value, context)
    assert _MF_MIN_BOUND <= bounded <= _MF_MAX_BOUND, (
        f"MF value {bounded} outside [{_MF_MIN_BOUND}, "
        + f"{_MF_MAX_BOUND}] in {context}"
    )
    return bounded


def _assert_valid_membership_function_param(
    membership_function: MFParam,
    context: str,
) -> None:
    gene_count = _assert_strict_int(
        membership_function.gene_count,
        f"{context}.gene_count",
    )
    assert gene_count > 0, (
        f"Invalid gene_count for {membership_function} in {context}"
    )

    if isinstance(membership_function, MFParamTriangular):
        assert gene_count == 3
        left = _assert_bounded_membership_function_value(
            membership_function.left,
            f"{context}.left",
        )
        center = _assert_bounded_membership_function_value(
            membership_function.center,
            f"{context}.center",
        )
        right = _assert_bounded_membership_function_value(
            membership_function.right,
            f"{context}.right",
        )
        assert left <= center <= right, (
            f"Unsorted triangular MF {membership_function} in {context}"
        )
    elif isinstance(membership_function, MFParamTrapezoidal):
        assert gene_count == 4
        left_base = _assert_bounded_membership_function_value(
            membership_function.left_base,
            f"{context}.left_base",
        )
        left_peak = _assert_bounded_membership_function_value(
            membership_function.left_peak,
            f"{context}.left_peak",
        )
        right_peak = _assert_bounded_membership_function_value(
            membership_function.right_peak,
            f"{context}.right_peak",
        )
        right_base = _assert_bounded_membership_function_value(
            membership_function.right_base,
            f"{context}.right_base",
        )
        assert left_base <= left_peak <= right_peak <= right_base, (
            f"Unsorted trapezoidal MF {membership_function} in {context}"
        )
    else:
        pytest.fail(
            f"Unexpected MFParam type {type(membership_function).__name__} "
            + f"in {context}"
        )


@pytest.mark.parametrize("node", _iterable_nodes(), ids=_node_id)
def test_membership_functions_are_bounded_and_ordered(
    node: SubsystemNode,
) -> None:
    for membership_function_index, membership_function in enumerate(
        node.subsystem.membership_function_pool
    ):
        _assert_valid_membership_function_param(
            membership_function,
            f"{node.name} membership_function[{membership_function_index}]",
        )


def test_template_calls_are_deterministic_and_independent() -> None:
    first = get_default_controller_template()
    second = get_default_controller_template()

    assert first == second
    assert first is not second

    first_node = first.nodes[0]
    second_node = second.nodes[0]

    assert first_node.subsystem is not second_node.subsystem
    assert (
        first_node.subsystem.membership_function_pool
        is not second_node.subsystem.membership_function_pool
    )
    assert first_node.subsystem.rules is not second_node.subsystem.rules
    assert (
        first_node.subsystem.rules[0].antecedents
        is not second_node.subsystem.rules[0].antecedents
    )
    assert (
        first_node.subsystem.rules[0].consequent_coefficients
        is not second_node.subsystem.rules[0].consequent_coefficients
    )

    first_node.subsystem.membership_function_pool.clear()
    first_node.subsystem.rules[0].antecedents.clear()
    first_node.subsystem.rules[0].consequent_coefficients.clear()
    first_node.subsystem.rules.clear()

    assert len(second_node.subsystem.membership_function_pool) > 0
    assert len(second_node.subsystem.rules) > 0
    assert len(second_node.subsystem.rules[0].antecedents) > 0
    assert len(second_node.subsystem.rules[0].consequent_coefficients) > 0
    validate_dag_topology(second)

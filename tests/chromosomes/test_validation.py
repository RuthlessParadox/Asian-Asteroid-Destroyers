from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.chromosomes import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
    validate_dag_topology,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.chromosomes import (
        MFParam,
        NodeRole,
        NodeScope,
    )

_PER_ASTEROID_ROLES: tuple[NodeRole, ...] = ("threat", "target")
_SHIP_CONTROL_ROLES: tuple[NodeRole, ...] = (
    "thrust",
    "turn_rate",
    "fire",
    "mine",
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


def _make_rule(
    *,
    inputs_count: int = 2,
    antecedents: list[tuple[int, int]] | None = None,
    consequent_coefficients: list[float] | None = None,
    consequent_offset: float = 0.0,
    activation_gate: float = 1.0,
) -> RuleGene:
    return RuleGene(
        antecedents=([(0, 0)] if antecedents is None else antecedents),
        consequent_coefficients=(
            [0.5] * inputs_count
            if consequent_coefficients is None
            else consequent_coefficients
        ),
        consequent_offset=consequent_offset,
        activation_gate=activation_gate,
    )


def _make_subsystem(
    *,
    inputs_count: int = 2,
    pool: list[MFParam] | None = None,
    rules: list[RuleGene] | None = None,
) -> SubsystemChromosome:
    resolved_pool = (
        [
            _make_triangular(0.0, 0.5, 1.0),
            _make_trapezoidal(0.0, 0.25, 0.75, 1.0),
        ]
        if pool is None
        else pool
    )
    resolved_rules = (
        [_make_rule(inputs_count=inputs_count)] if rules is None else rules
    )
    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=resolved_pool,
        rules=resolved_rules,
    )


def _make_node(
    *,
    name: str = "node_a",
    scope: NodeScope = "ship",
    input_keys: tuple[str, ...] = ("feature_0", "feature_1"),
    subsystem: SubsystemChromosome | None = None,
    fallback_default: float = 0.0,
    role: NodeRole | None = None,
) -> SubsystemNode:
    inputs_count = len(input_keys)
    resolved_subsystem = (
        _make_subsystem(inputs_count=inputs_count)
        if subsystem is None
        else subsystem
    )
    return SubsystemNode(
        name=name,
        scope=scope,
        input_keys=input_keys,
        subsystem=resolved_subsystem,
        fallback_default=fallback_default,
        role=role,
    )


def test_empty_chromosome_is_valid() -> None:
    validate_dag_topology(ControllerChromosome(nodes=()))


def test_valid_dag_with_roles_multiple_no_role_nodes_and_upstream_refs() -> (
    None
):
    threat = _make_node(
        name="threat_score",
        scope="per_asteroid",
        input_keys=("danger_time", "closing_speed"),
        role="threat",
    )
    target = _make_node(
        name="target_score",
        scope="per_asteroid",
        input_keys=("aim_error", "threat_score"),
        role="target",
    )
    mine_value = _make_node(
        name="mine_value_score",
        scope="per_asteroid",
        input_keys=("cluster_density", "threat_score"),
        role=None,
    )
    ship_urgency = _make_node(
        name="urgency_state",
        scope="ship",
        input_keys=("max_threat", "threat_score__threat"),
        role=None,
    )
    ship_actuation = _make_node(
        name="thrust_command",
        scope="ship",
        input_keys=(
            "urgency_state",
            "target_score__target",
            "ship_speed_norm",
        ),
        role="thrust",
    )
    secondary_ship_node = _make_node(
        name="turn_command",
        scope="ship",
        input_keys=("urgency_state", "ship_turn_rate_norm"),
        role="turn_rate",
    )
    fire_node = _make_node(
        name="fire_command",
        scope="ship",
        input_keys=("urgency_state", "ammo_ratio_norm"),
        role="fire",
    )
    mine_node = _make_node(
        name="mine_command",
        scope="ship",
        input_keys=("mine_value_score__max", "mine_value_score__mean"),
        role="mine",
    )

    chromosome = ControllerChromosome(
        nodes=(
            threat,
            target,
            mine_value,
            ship_urgency,
            ship_actuation,
            secondary_ship_node,
            fire_node,
            mine_node,
        )
    )
    validate_dag_topology(chromosome)


def test_ship_node_referencing_earlier_per_asteroid_node_is_valid() -> None:
    per_asteroid_node = _make_node(
        name="asteroid_score",
        scope="per_asteroid",
        input_keys=("danger_time",),
    )
    ship_node = _make_node(
        name="ship_decision",
        scope="ship",
        input_keys=("asteroid_score", "ship_speed_norm"),
    )
    validate_dag_topology(
        ControllerChromosome(nodes=(per_asteroid_node, ship_node))
    )


def test_rule_with_empty_antecedents_and_empty_pool_is_valid() -> None:
    rule = _make_rule(
        inputs_count=2,
        antecedents=[],
        consequent_coefficients=[0.1, 0.2],
    )
    node = _make_node(
        name="constant_like_node",
        input_keys=("key_0", "key_1"),
        subsystem=_make_subsystem(inputs_count=2, pool=[], rules=[rule]),
    )
    validate_dag_topology(ControllerChromosome(nodes=(node,)))


@pytest.mark.parametrize(
    ("input_index", "membership_function_index"),
    [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    ],
)
def test_boundary_antecedent_indices_are_valid(
    input_index: int,
    membership_function_index: int,
) -> None:
    pool = [
        _make_triangular(0.0, 0.5, 1.0),
        _make_trapezoidal(0.0, 0.2, 0.8, 1.0),
    ]
    rule = _make_rule(
        inputs_count=2,
        antecedents=[(input_index, membership_function_index)],
        consequent_coefficients=[0.25, 0.75],
    )
    node = _make_node(
        name="boundary_node",
        input_keys=("a", "b"),
        subsystem=_make_subsystem(inputs_count=2, pool=pool, rules=[rule]),
    )
    validate_dag_topology(ControllerChromosome(nodes=(node,)))


def test_empty_node_name_raises() -> None:
    node = _make_node(name="")
    with pytest.raises(ValueError, match="non-empty"):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


def test_duplicate_node_name_raises() -> None:
    node_1 = _make_node(name="duplicate_node", input_keys=("x",))
    node_2 = _make_node(name="duplicate_node", input_keys=("y",))
    with pytest.raises(
        ValueError,
        match=f"Duplicate.*{re.escape('duplicate_node')}",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node_1, node_2)))


@pytest.mark.parametrize("role", _PER_ASTEROID_ROLES)
def test_duplicate_per_asteroid_role_raises(role: NodeRole) -> None:
    node_1 = _make_node(
        name=f"first_{role}",
        scope="per_asteroid",
        input_keys=("feature_0",),
        role=role,
    )
    node_2 = _make_node(
        name=f"second_{role}",
        scope="per_asteroid",
        input_keys=("feature_1",),
        role=role,
    )
    with pytest.raises(ValueError, match=f"Duplicate.*{re.escape(role)}"):
        validate_dag_topology(ControllerChromosome(nodes=(node_1, node_2)))


@pytest.mark.parametrize("role", _SHIP_CONTROL_ROLES)
def test_duplicate_ship_control_role_raises(role: NodeRole) -> None:
    node_1 = _make_node(
        name=f"first_{role}",
        scope="ship",
        input_keys=("feature_0",),
        role=role,
    )
    node_2 = _make_node(
        name=f"second_{role}",
        scope="ship",
        input_keys=("feature_1",),
        role=role,
    )
    with pytest.raises(ValueError, match=f"Duplicate.*{re.escape(role)}"):
        validate_dag_topology(ControllerChromosome(nodes=(node_1, node_2)))


@pytest.mark.parametrize("role", _PER_ASTEROID_ROLES)
def test_per_asteroid_role_requires_per_asteroid_scope(role: NodeRole) -> None:
    bad_node = _make_node(
        name=f"bad_{role}",
        scope="ship",
        input_keys=("feature_0",),
        role=role,
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape(f'bad_{role}')}.*per_asteroid",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(bad_node,)))


@pytest.mark.parametrize("role", _SHIP_CONTROL_ROLES)
def test_ship_control_role_requires_ship_scope(role: NodeRole) -> None:
    bad_node = _make_node(
        name=f"bad_{role}",
        scope="per_asteroid",
        input_keys=("feature_0",),
        role=role,
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape(f'bad_{role}')}.*ship",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(bad_node,)))


def test_self_reference_in_input_keys_raises() -> None:
    self_referencing_node = SubsystemNode(
        name="loop_node",
        scope="ship",
        input_keys=("loop_node", "other_key"),
        subsystem=_make_subsystem(inputs_count=2),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('loop_node')}.*itself",
    ):
        validate_dag_topology(
            ControllerChromosome(nodes=(self_referencing_node,))
        )


def test_forward_reference_without_cycle_raises() -> None:
    node_a = _make_node(
        name="node_a",
        input_keys=("node_b",),
    )
    node_b = _make_node(
        name="node_b",
        input_keys=("external_key",),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('node_a')}.*{re.escape('node_b')}",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node_a, node_b)))


def test_forward_aggregated_reference_raises() -> None:
    ship_node = _make_node(
        name="early_ship",
        scope="ship",
        input_keys=("asteroid_score__max",),
    )
    asteroid_node = _make_node(
        name="asteroid_score",
        scope="per_asteroid",
        input_keys=("danger_time",),
    )
    with pytest.raises(
        ValueError,
        match=(
            f"{re.escape('early_ship')}.*"
            + f"{re.escape('asteroid_score__max')}"
        ),
    ):
        validate_dag_topology(
            ControllerChromosome(nodes=(ship_node, asteroid_node))
        )


def test_cycle_between_nodes_raises() -> None:
    node_a = _make_node(
        name="node_a",
        input_keys=("node_b",),
    )
    node_b = _make_node(
        name="node_b",
        input_keys=("node_a",),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('node_a')}.*{re.escape('node_b')}",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node_a, node_b)))


@pytest.mark.parametrize("inputs_count", [0, -1, -5])
def test_non_positive_inputs_count_raises(inputs_count: int) -> None:
    subsystem = SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=[MFParamTriangular(0.0, 0.5, 1.0)],
        rules=[_make_rule(inputs_count=1)],
    )
    node = SubsystemNode(
        name="bad_inputs_count",
        scope="ship",
        input_keys=(),
        subsystem=subsystem,
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('bad_inputs_count')}.*inputs_count",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


@pytest.mark.parametrize("key_count", [1, 3])
def test_input_keys_length_mismatch_raises(key_count: int) -> None:
    node = _make_node(
        name="mismatched_keys",
        input_keys=tuple(f"k{i}" for i in range(key_count)),
        subsystem=_make_subsystem(inputs_count=2),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('mismatched_keys')}.*input_keys",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


def test_empty_rules_raises() -> None:
    node = _make_node(
        name="no_rules_node",
        input_keys=("a", "b"),
        subsystem=_make_subsystem(inputs_count=2, rules=[]),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('no_rules_node')}.*RuleGene",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


@pytest.mark.parametrize("coefficient_count", [1, 3])
def test_consequent_coefficients_length_mismatch_raises(
    coefficient_count: int,
) -> None:
    bad_rule = _make_rule(
        inputs_count=2,
        consequent_coefficients=[0.1] * coefficient_count,
    )
    node = _make_node(
        name="bad_coefficients_node",
        input_keys=("a", "b"),
        subsystem=_make_subsystem(inputs_count=2, rules=[bad_rule]),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('bad_coefficients_node')}.*consequent_coefficients",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


@pytest.mark.parametrize("bad_input_index", [-1, 2])
def test_out_of_range_antecedent_input_index_raises(
    bad_input_index: int,
) -> None:
    valid_rule = _make_rule(inputs_count=2, antecedents=[(0, 0)])
    bad_rule = _make_rule(
        inputs_count=2,
        antecedents=[(0, 1), (bad_input_index, 0)],
    )
    node = _make_node(
        name="bad_input_index_node",
        input_keys=("a", "b"),
        subsystem=_make_subsystem(
            inputs_count=2,
            rules=[valid_rule, bad_rule],
        ),
    )
    with pytest.raises(
        ValueError,
        match=f"{re.escape('bad_input_index_node')}.*rule 1.*input_index",
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))


@pytest.mark.parametrize("bad_membership_function_index", [-1, 2])
def test_out_of_range_antecedent_mf_index_raises(
    bad_membership_function_index: int,
) -> None:
    bad_rule = _make_rule(
        inputs_count=2,
        antecedents=[(0, 0), (1, bad_membership_function_index)],
    )
    node = _make_node(
        name="bad_membership_function_index_node",
        input_keys=("a", "b"),
        subsystem=_make_subsystem(inputs_count=2, rules=[bad_rule]),
    )
    with pytest.raises(
        ValueError,
        match=(
            f"{re.escape('bad_membership_function_index_node')}"
            + ".*rule 0.*membership_function_index"
        ),
    ):
        validate_dag_topology(ControllerChromosome(nodes=(node,)))

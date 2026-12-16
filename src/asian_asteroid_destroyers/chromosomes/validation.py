from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .types import ControllerChromosome, NodeRole

_PER_ASTEROID_ROLES: Final[frozenset[NodeRole]] = frozenset(
    {"threat", "target"}
)
_SHIP_CONTROL_ROLES: Final[frozenset[NodeRole]] = frozenset(
    {"thrust", "turn_rate", "fire", "mine"}
)


def validate_dag_topology(chromosome: ControllerChromosome) -> None:
    """Validates node uniqueness, role scopes, rule dimensions, and ordering."""
    all_node_names: set[str] = {
        node.name for node in chromosome.nodes if node.name
    }
    seen_nodes: set[str] = set()
    seen_roles: set[NodeRole] = set()

    for node in chromosome.nodes:
        if not node.name:
            raise ValueError("SubsystemNode.name must be a non-empty string.")
        if node.name in seen_nodes:
            raise ValueError(f"Duplicate SubsystemNode name '{node.name}'.")

        role = node.role
        if role is not None:
            if role in seen_roles:
                raise ValueError(
                    f"Duplicate SubsystemNode role '{role}' on node "
                    + f"'{node.name}'."
                )
            if role in _PER_ASTEROID_ROLES and node.scope != "per_asteroid":
                raise ValueError(
                    f"Node '{node.name}' with role '{role}' must have "
                    + f"scope='per_asteroid', got scope='{node.scope}'."
                )
            if role in _SHIP_CONTROL_ROLES and node.scope != "ship":
                raise ValueError(
                    f"Node '{node.name}' with role '{role}' must have "
                    + f"scope='ship', got scope='{node.scope}'."
                )

        if node.name in node.input_keys:
            raise ValueError(
                f"Node '{node.name}' cannot reference itself in input_keys."
            )

        for input_key in node.input_keys:
            base_key = input_key.split("__", 1)[0]
            if base_key in all_node_names and base_key not in seen_nodes:
                raise ValueError(
                    f"Node '{node.name}' references later or unvisited node "
                    + f"'{input_key}' in input_keys; nodes must be "
                    + "topologically ordered."
                )

        subsystem = node.subsystem
        if subsystem.inputs_count <= 0:
            raise ValueError(
                f"Node '{node.name}' must have inputs_count > 0, "
                + f"got {subsystem.inputs_count}."
            )
        if len(node.input_keys) != subsystem.inputs_count:
            raise ValueError(
                f"Node '{node.name}' has {len(node.input_keys)} input_keys "
                + f"but subsystem.inputs_count is {subsystem.inputs_count}."
            )
        if not subsystem.rules:
            raise ValueError(
                f"Node '{node.name}' must define at least one RuleGene."
            )

        pool_size = len(subsystem.membership_function_pool)
        for rule_index, rule in enumerate(subsystem.rules):
            if len(rule.consequent_coefficients) != subsystem.inputs_count:
                raise ValueError(
                    f"Node '{node.name}' rule {rule_index} has "
                    + f"{len(rule.consequent_coefficients)} "
                    + "consequent_coefficients but expected "
                    + f"{subsystem.inputs_count}."
                )
            for input_index, membership_function_index in rule.antecedents:
                if not (0 <= input_index < subsystem.inputs_count):
                    raise ValueError(
                        f"Node '{node.name}' rule {rule_index} references "
                        + f"out-of-range input_index {input_index} for "
                        + f"inputs_count={subsystem.inputs_count}."
                    )
                if not (0 <= membership_function_index < pool_size):
                    raise ValueError(
                        f"Node '{node.name}' rule {rule_index} references "
                        + "out-of-range membership_function_index "
                        + f"{membership_function_index} "
                        + f"for pool_size={pool_size}."
                    )

        seen_nodes.add(node.name)
        if role is not None:
            seen_roles.add(role)

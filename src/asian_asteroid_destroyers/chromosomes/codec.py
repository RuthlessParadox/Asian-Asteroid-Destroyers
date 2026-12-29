from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .types import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from .types import FlatGenome, MFParam


def _membership_function_iterator(param: MFParam) -> Iterator[float]:
    """Yields ordered scalar parameter values for a supported MF gene."""
    if isinstance(param, MFParamTriangular):
        yield param.left
        yield param.center
        yield param.right
        return
    if isinstance(param, MFParamTrapezoidal):
        yield param.left_base
        yield param.left_peak
        yield param.right_peak
        yield param.right_base
        return
    raise ValueError(
        "Unsupported membership function parameter type: "
        + f"{type(param).__name__}"
    )


def _flatten_subsystem(
    blueprint: SubsystemChromosome,
    target: list[float],
) -> None:
    for param in blueprint.membership_function_pool:
        target.extend(_membership_function_iterator(param))

    for rule in blueprint.rules:
        target.extend(rule.consequent_coefficients)
        target.append(rule.consequent_offset)
        target.append(rule.activation_gate)


def flatten_chromosome(chromosome: ControllerChromosome) -> FlatGenome:
    flat_genes: list[float] = []
    for node in chromosome.nodes:
        _flatten_subsystem(node.subsystem, flat_genes)
    return np.asarray(flat_genes, dtype=np.float64)


def _ensure_available_genes(
    flat_genes: Sequence[float],
    start_index: int,
    needed_count: int,
) -> None:
    if start_index + needed_count > len(flat_genes):
        raise ValueError(
            "Chromosome gene count mismatch. Expected at least "
            + f"{start_index + needed_count} genes while hydrating, "
            + f"but sequence has length {len(flat_genes)}."
        )


def _hydrate_subsystem(
    flat_genes: Sequence[float],
    start_index: int,
    template: SubsystemChromosome,
) -> tuple[SubsystemChromosome, int]:
    """Decodes a single subsystem chunk from a sequential float sequence."""
    index = start_index
    hydrated_membership_functions: list[MFParam] = []

    for membership_function_template in template.membership_function_pool:
        if isinstance(membership_function_template, MFParamTriangular):
            _ensure_available_genes(flat_genes, index, 3)
            hydrated_membership_functions.append(
                MFParamTriangular(
                    left=flat_genes[index],
                    center=flat_genes[index + 1],
                    right=flat_genes[index + 2],
                )
            )
            index += 3
        elif isinstance(membership_function_template, MFParamTrapezoidal):
            _ensure_available_genes(flat_genes, index, 4)
            hydrated_membership_functions.append(
                MFParamTrapezoidal(
                    left_base=flat_genes[index],
                    left_peak=flat_genes[index + 1],
                    right_peak=flat_genes[index + 2],
                    right_base=flat_genes[index + 3],
                )
            )
            index += 4
        else:
            raise ValueError(
                "Unsupported membership function parameter type: "
                + f"{type(membership_function_template).__name__}"
            )

    hydrated_rules: list[RuleGene] = []
    for rule_template in template.rules:
        coefficient_count = len(rule_template.consequent_coefficients)
        _ensure_available_genes(flat_genes, index, coefficient_count + 2)

        coefficients = [
            flat_genes[index + coefficient_index]
            for coefficient_index in range(coefficient_count)
        ]
        index += coefficient_count

        offset = flat_genes[index]
        index += 1

        gate = flat_genes[index]
        index += 1

        hydrated_rules.append(
            RuleGene(
                antecedents=rule_template.antecedents.copy(),
                consequent_coefficients=coefficients,
                consequent_offset=offset,
                activation_gate=gate,
            )
        )

    return (
        SubsystemChromosome(
            inputs_count=template.inputs_count,
            membership_function_pool=hydrated_membership_functions,
            rules=hydrated_rules,
        ),
        index,
    )


def hydrate_chromosome_blueprint(
    flat_genes: FlatGenome,
    template: ControllerChromosome,
) -> ControllerChromosome:
    if flat_genes.ndim != 1:
        raise ValueError(
            f"'flat_genes' must be 1D, got shape {flat_genes.shape}."
        )
    values: list[float] = (  # pyright: ignore[reportAny]
        flat_genes.tolist()
    )
    hydrated_nodes: list[SubsystemNode] = []
    current_index = 0

    for node_template in template.nodes:
        hydrated_subsystem, current_index = _hydrate_subsystem(
            values,
            current_index,
            node_template.subsystem,
        )
        hydrated_nodes.append(
            SubsystemNode(
                name=node_template.name,
                scope=node_template.scope,
                input_keys=node_template.input_keys,
                subsystem=hydrated_subsystem,
                fallback_default=node_template.fallback_default,
                role=node_template.role,
            )
        )

    if current_index != len(flat_genes):
        raise ValueError(
            "Chromosome gene count mismatch. Expected index pointer to finish "
            + f"at array boundary {len(flat_genes)}, "
            + f"but terminated at {current_index}."
        )

    return ControllerChromosome(nodes=tuple(hydrated_nodes))

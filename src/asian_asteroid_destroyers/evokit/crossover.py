from __future__ import annotations

from typing import TYPE_CHECKING, Callable, cast

import numpy as np
from deap import tools

from asian_asteroid_destroyers.chromosomes import (
    clamp_gate_array_in_place,
    create_gate_indices,
    create_geometry_repair_maps,
    repair_geometry_array_in_place,
)

from .individual import Individual

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome

    from .types import CrossoverOperator


def cx_fuzzy_blend(
    template: ControllerChromosome,
    rng: np.random.Generator,
    alpha: float = 0.25,
) -> CrossoverOperator:
    triangular_array, trapezoidal_array = create_geometry_repair_maps(template)
    gate_indices = create_gate_indices(template)

    membership_function_arrays: list[npt.NDArray[np.intp]] = []
    membership_function_block_ids: list[npt.NDArray[np.intp]] = []
    rule_arrays: list[npt.NDArray[np.intp]] = []
    rule_block_ids: list[npt.NDArray[np.intp]] = []

    current_index = 0
    membership_function_block_count = 0
    rule_block_count = 0

    for node in template.nodes:
        blueprint = node.subsystem
        membership_function_pool_start = current_index
        for param in blueprint.membership_function_pool:
            current_index += param.gene_count
        if current_index > membership_function_pool_start:
            block = np.arange(
                membership_function_pool_start,
                current_index,
                dtype=np.intp,
            )
            membership_function_arrays.append(block)
            membership_function_block_ids.append(
                np.full(
                    block.size,
                    membership_function_block_count,
                    dtype=np.intp,
                )
            )
            membership_function_block_count += 1

        for rule in blueprint.rules:
            rule_start = current_index
            current_index += len(rule.consequent_coefficients) + 2
            if current_index > rule_start:
                block = np.arange(rule_start, current_index, dtype=np.intp)
                rule_arrays.append(block)
                rule_block_ids.append(
                    np.full(block.size, rule_block_count, dtype=np.intp)
                )
                rule_block_count += 1

    membership_function_flat_indices = (
        np.concatenate(membership_function_arrays)
        if membership_function_arrays
        else np.empty(0, dtype=np.intp)
    )
    membership_function_gene_block_ids = (
        np.concatenate(membership_function_block_ids)
        if membership_function_block_ids
        else np.empty(0, dtype=np.intp)
    )

    rule_flat_indices = (
        np.concatenate(rule_arrays)
        if rule_arrays
        else np.empty(0, dtype=np.intp)
    )
    rule_gene_block_ids = (
        np.concatenate(rule_block_ids)
        if rule_block_ids
        else np.empty(0, dtype=np.intp)
    )

    def cx_fuzzy_blend_wrapper(
        individual_1: Individual,
        individual_2: Individual,
    ) -> tuple[Individual, Individual]:
        array_1 = np.array(individual_1, dtype=np.float64)
        array_2 = np.array(individual_2, dtype=np.float64)

        output_1 = array_1.copy()
        output_2 = array_2.copy()

        if (
            membership_function_block_count > 0
            and membership_function_flat_indices.size > 0
        ):
            membership_function_decisions = (
                rng.random(size=membership_function_block_count) < 0.7
            )
            gene_should_blend = membership_function_decisions[
                membership_function_gene_block_ids
            ]

            blend_indices = membership_function_flat_indices[gene_should_blend]
            if blend_indices.size > 0:
                min_values = np.minimum(
                    array_1[blend_indices],
                    array_2[blend_indices],
                )
                max_values = np.maximum(
                    array_1[blend_indices],
                    array_2[blend_indices],
                )
                differences = max_values - min_values

                lows = min_values - alpha * differences
                highs = max_values + alpha * differences

                blended = rng.uniform(lows, highs)
                output_1[blend_indices] = blended
                output_2[blend_indices] = blended

            swap_indices = membership_function_flat_indices[~gene_should_blend]
            if swap_indices.size > 0:
                output_1[swap_indices] = array_2[swap_indices]
                output_2[swap_indices] = array_1[swap_indices]

        if rule_block_count > 0 and rule_flat_indices.size > 0:
            rule_decisions = rng.random(size=rule_block_count) < 0.5
            gene_should_swap = rule_decisions[rule_gene_block_ids]
            rule_swap_indices = rule_flat_indices[gene_should_swap]

            if rule_swap_indices.size > 0:
                output_1[rule_swap_indices] = array_2[rule_swap_indices]
                output_2[rule_swap_indices] = array_1[rule_swap_indices]

        for output_array in (output_1, output_2):
            clamp_gate_array_in_place(output_array, gate_indices)
            repair_geometry_array_in_place(
                output_array,
                triangular_array,
                trapezoidal_array,
            )

        individual_1[:] = output_1.tolist()
        individual_2[:] = output_2.tolist()

        return individual_1, individual_2

    return cx_fuzzy_blend_wrapper


def cx_two_point() -> CrossoverOperator:
    typed_cx_two_point = cast(
        Callable[[Individual, Individual], tuple[Individual, Individual]],
        tools.cxTwoPoint,
    )

    def cx_two_point_wrapper(
        individual_1: Individual,
        individual_2: Individual,
    ) -> tuple[Individual, Individual]:
        return typed_cx_two_point(individual_1, individual_2)

    return cx_two_point_wrapper

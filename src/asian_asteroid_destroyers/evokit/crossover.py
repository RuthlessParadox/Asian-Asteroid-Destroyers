from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from asian_asteroid_destroyers.chromosomes import (
    clamp_and_repair_genome,
    create_gate_indices,
    create_geometry_repair_maps,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome

    from .types import BatchCrossoverOperator, GenomeArray


def cx_fuzzy_blend_batch(
    template: ControllerChromosome,
    rng: np.random.Generator,
    alpha: float = 0.25,
) -> BatchCrossoverOperator:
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

    def cx_fuzzy_blend_batch_wrapper(
        genomes_1: GenomeArray,
        genomes_2: GenomeArray,
    ) -> None:
        if genomes_1.shape != genomes_2.shape:
            raise ValueError(
                f"Crossover genome shapes must match: {genomes_1.shape} "
                + f"vs {genomes_2.shape}."
            )
        pair_count = genomes_1.shape[0]
        if pair_count == 0:
            return

        if (
            membership_function_block_count > 0
            and membership_function_flat_indices.size > 0
        ):
            membership_function_decisions = (
                rng.random(size=(pair_count, membership_function_block_count))
                < 0.7
            )
            gene_should_blend = membership_function_decisions[
                :, membership_function_gene_block_ids
            ]

            blend_rows, blend_columns = np.nonzero(gene_should_blend)
            if blend_rows.size > 0:
                columns = membership_function_flat_indices[blend_columns]
                a = genomes_1[blend_rows, columns]
                b = genomes_2[blend_rows, columns]
                mins = np.minimum(a, b)
                maxs = np.maximum(a, b)
                differences = maxs - mins
                blended = rng.uniform(
                    mins - alpha * differences,
                    maxs + alpha * differences,
                )
                genomes_1[blend_rows, columns] = blended
                genomes_2[blend_rows, columns] = blended

            swap_rows, swap_columns = np.nonzero(~gene_should_blend)
            if swap_rows.size > 0:
                columns = membership_function_flat_indices[swap_columns]
                temp = genomes_1[swap_rows, columns].copy()
                genomes_1[swap_rows, columns] = genomes_2[swap_rows, columns]
                genomes_2[swap_rows, columns] = temp

        if rule_block_count > 0 and rule_flat_indices.size > 0:
            rule_decisions = (
                rng.random(size=(pair_count, rule_block_count)) < 0.5
            )
            swap_rows, swap_columns = np.nonzero(
                rule_decisions[:, rule_gene_block_ids]
            )
            if swap_rows.size > 0:
                columns = rule_flat_indices[swap_columns]
                temp = genomes_1[swap_rows, columns].copy()
                genomes_1[swap_rows, columns] = genomes_2[swap_rows, columns]
                genomes_2[swap_rows, columns] = temp

        for row_index in range(pair_count):
            clamp_and_repair_genome(
                genomes_1[row_index],  # pyright: ignore[reportAny]
                gate_indices,
                triangular_array,
                trapezoidal_array,
            )
            clamp_and_repair_genome(
                genomes_2[row_index],  # pyright: ignore[reportAny]
                gate_indices,
                triangular_array,
                trapezoidal_array,
            )

    return cx_fuzzy_blend_batch_wrapper

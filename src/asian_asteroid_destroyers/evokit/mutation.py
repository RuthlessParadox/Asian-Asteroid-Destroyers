from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from asian_asteroid_destroyers.chromosomes import (
    clamp_and_repair_genome,
    create_gate_indices,
    create_geometry_repair_maps,
    flatten_chromosome,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.chromosomes import ControllerChromosome

    from .types import BatchMutationOperator, GenomeArray


def mut_fuzzy_gaussian_batch(
    template: ControllerChromosome,
    rng: np.random.Generator,
    mu: float = 0.0,
    sigma: float = 0.05,
    independent_probability: float = 0.05,
    gate_flip_probability: float = 0.04,
) -> BatchMutationOperator:
    triangular_array, trapezoidal_array = create_geometry_repair_maps(template)
    gate_indices = create_gate_indices(template)
    genome_length = flatten_chromosome(template).size

    non_gate_mask = np.ones(genome_length, dtype=bool)
    if gate_indices.size > 0:
        non_gate_mask[gate_indices] = False

    def mut_fuzzy_gaussian_batch_wrapper(genomes: GenomeArray) -> None:
        population_size, gene_length = genomes.shape
        if population_size == 0:
            return
        if gene_length != genome_length:
            raise ValueError(
                f"Expected genome length {genome_length}, got {gene_length}."
            )

        mutation_draws = (
            rng.random(size=(population_size, gene_length))
            < independent_probability
        )
        param_mask = mutation_draws & non_gate_mask[None, :]
        active_count = np.count_nonzero(param_mask)
        if active_count > 0:
            genomes[param_mask] += rng.normal(mu, sigma, size=active_count)

        if gate_indices.size > 0:
            flip_mask = (
                rng.random(size=(population_size, gate_indices.size))
                < gate_flip_probability
            )
            flip_rows, flip_slots = np.nonzero(flip_mask)
            if flip_rows.size > 0:
                columns = gate_indices[flip_slots]
                genomes[flip_rows, columns] = 1.0 - genomes[flip_rows, columns]

        for row_index in range(population_size):
            clamp_and_repair_genome(
                genomes[row_index],  # pyright: ignore[reportAny]
                gate_indices,
                triangular_array,
                trapezoidal_array,
            )

    return mut_fuzzy_gaussian_batch_wrapper

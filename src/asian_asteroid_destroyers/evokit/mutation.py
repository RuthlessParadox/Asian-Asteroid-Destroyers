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

    from .individual import Gene, Individual
    from .types import MutationOperator


def mut_fuzzy_gaussian(
    template: ControllerChromosome,
    rng: np.random.Generator,
    mu: float = 0.0,
    sigma: float = 0.05,
    independent_probability: float = 0.05,
    gate_flip_probability: float = 0.04,
) -> MutationOperator[list[Gene]]:
    triangular_array, trapezoidal_array = create_geometry_repair_maps(template)
    gate_indices = create_gate_indices(template)
    genome_length = len(flatten_chromosome(template))

    non_gate_mask = np.ones(genome_length, dtype=bool)
    if gate_indices.size > 0:
        non_gate_mask[gate_indices] = False

    def mut_fuzzy_gaussian_wrapper(
        individual: Individual[list[Gene]],
    ) -> tuple[Individual[list[Gene]]]:
        genes = np.asarray(individual.genome, dtype=np.float64)
        mutation_draws = rng.random(size=genes.size) < independent_probability
        param_mask = mutation_draws & non_gate_mask

        active_count = np.count_nonzero(param_mask)
        if active_count > 0:
            genes[param_mask] += rng.normal(mu, sigma, size=active_count)

        if gate_indices.size > 0:
            flip_mask = (
                rng.random(size=gate_indices.size) < gate_flip_probability
            )
            if np.any(flip_mask):
                flipped_indices = gate_indices[flip_mask]
                genes[flipped_indices] = 1.0 - genes[flipped_indices]

        clamp_and_repair_genome(
            genes,
            gate_indices,
            triangular_array,
            trapezoidal_array,
        )

        individual.genome = genes.tolist()

        return (individual,)

    return mut_fuzzy_gaussian_wrapper

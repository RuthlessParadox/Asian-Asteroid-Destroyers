from __future__ import annotations

from collections.abc import Sequence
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
    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
        FlatGenome,
    )

    from .types import MutationOperator


def mut_fuzzy_gaussian(
    template: ControllerChromosome,
    rng: np.random.Generator,
    mu: float = 0.0,
    sigma: float = 0.05,
    independent_probability: float = 0.05,
    gate_flip_probability: float = 0.1,
) -> MutationOperator:
    triangular_array, trapezoidal_array = create_geometry_repair_maps(template)
    gate_indices = create_gate_indices(template)

    def mut_fuzzy_gaussian_wrapper(
        individual: Individual,
    ) -> tuple[Individual]:
        genes = np.array(individual, dtype=np.float64)
        param_mask = rng.random(size=genes.size) < independent_probability
        if gate_indices.size > 0:
            param_mask[gate_indices] = False

        if np.any(param_mask):
            noise = rng.normal(mu, sigma, size=genes.size)
            genes[param_mask] += noise[param_mask]

        if gate_indices.size > 0:
            flip_mask = (
                rng.random(size=gate_indices.size) < gate_flip_probability
            )
            if np.any(flip_mask):
                flipped_indices = gate_indices[flip_mask]
                genes[flipped_indices] = 1.0 - genes[flipped_indices]

        clamp_gate_array_in_place(genes, gate_indices)
        repair_geometry_array_in_place(
            genes,
            triangular_array,
            trapezoidal_array,
        )

        genes_flat: FlatGenome = genes.tolist()
        individual[:] = genes_flat

        return (individual,)

    return mut_fuzzy_gaussian_wrapper


def mut_gaussian(
    mu: float | Sequence[float],
    sigma: float | Sequence[float],
    independent_probability: float,
) -> MutationOperator:
    typed_mut_gaussian = cast(
        Callable[
            [
                Individual,
                float | Sequence[float],
                float | Sequence[float],
                float,
            ],
            tuple[Individual],
        ],
        tools.mutGaussian,
    )

    def mut_gaussian_wrapper(individual: Individual) -> tuple[Individual]:
        return typed_mut_gaussian(
            individual,
            mu,
            sigma,
            independent_probability,
        )

    return mut_gaussian_wrapper

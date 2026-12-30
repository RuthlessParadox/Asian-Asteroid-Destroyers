from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .fitness import Fitness
from .individual import Individual
from .weights import validate_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .types import (
        FitnessArray,
        GenomeArray,
        IndexArray,
        ValidityMask,
        Weights,
    )


@dataclass(slots=True)
class PopulationBatch:
    genomes: GenomeArray
    fitness_values: FitnessArray
    fitness_valid: ValidityMask
    weights: Weights

    def __post_init__(self) -> None:
        self.weights = validate_weights(self.weights)
        objective_count = len(self.weights)

        genomes = np.ascontiguousarray(self.genomes, dtype=np.float64)
        if genomes.ndim != 2:
            raise ValueError(
                f"'genomes' must be 2D, got shape {genomes.shape}."
            )

        population_size = genomes.shape[0]
        fitness_values = np.ascontiguousarray(
            self.fitness_values,
            dtype=np.float64,
        )
        if fitness_values.ndim != 2 or fitness_values.shape != (
            population_size,
            objective_count,
        ):
            raise ValueError(
                "'fitness_values' must have shape "
                + f"({population_size}, {objective_count}), "
                + f"got {fitness_values.shape}."
            )

        fitness_valid = np.ascontiguousarray(self.fitness_valid, dtype=bool)
        if fitness_valid.ndim != 1 or fitness_valid.shape != (
            population_size,
        ):
            raise ValueError(
                f"'fitness_valid' must have shape ({population_size},), "
                + f"got {fitness_valid.shape}."
            )

        self.genomes = genomes
        self.fitness_values = fitness_values
        self.fitness_valid = fitness_valid

    @classmethod
    def empty(
        cls,
        genome_length: int,
        weights: Weights,
    ) -> PopulationBatch:
        return cls(
            genomes=np.empty((0, genome_length), dtype=np.float64),
            fitness_values=np.empty((0, len(weights)), dtype=np.float64),
            fitness_valid=np.empty((0,), dtype=bool),
            weights=weights,
        )

    @classmethod
    def from_individuals(
        cls,
        individuals: Sequence[Individual],
        weights: Weights | None = None,
    ) -> PopulationBatch:
        if not individuals:
            if weights is None:
                raise ValueError(
                    "Cannot infer weights from an empty population."
                )
            return cls.empty(genome_length=0, weights=weights)

        resolved_weights = (
            weights if weights is not None else individuals[0].fitness.weights
        )
        objective_count = len(resolved_weights)
        population_size = len(individuals)

        first_genome = np.asarray(individuals[0].genome, dtype=np.float64)
        if first_genome.ndim != 1:
            raise ValueError(
                f"Individual 0 genome shape {first_genome.shape} != 1D."
            )
        genome_length = first_genome.shape[0]

        genomes = np.empty((population_size, genome_length), dtype=np.float64)
        fitness_values = np.zeros(
            (population_size, objective_count),
            dtype=np.float64,
        )
        fitness_valid = np.zeros((population_size,), dtype=bool)

        for i, individual in enumerate(individuals):
            row = np.asarray(individual.genome, dtype=np.float64)
            if row.ndim != 1 or row.shape[0] != genome_length:
                raise ValueError(
                    f"Individual {i} genome shape "
                    + f"{row.shape} != ({genome_length},)."
                )
            genomes[i] = row

            individual_fitness = individual.fitness
            if individual_fitness.weights != resolved_weights:
                raise ValueError(
                    f"Individual {i} weights "
                    + f"{individual_fitness.weights} != {resolved_weights}."
                )
            if (
                individual_fitness.valid
                and individual_fitness.values is not None
            ):
                fitness_values[i] = individual_fitness.values
                fitness_valid[i] = True

        return cls(
            genomes=genomes,
            fitness_values=fitness_values,
            fitness_valid=fitness_valid,
            weights=resolved_weights,
        )

    @classmethod
    def concatenate(
        cls,
        batches: Sequence[PopulationBatch],
    ) -> PopulationBatch:
        if not batches:
            raise ValueError(
                "Cannot concatenate an empty sequence of batches."
            )
        first = batches[0]
        first_weights = first.weights
        first_genome_length = first.genome_length
        for batch in batches[1:]:
            if batch.weights != first_weights:
                raise ValueError(
                    "All batches must share identical fitness weights."
                )
            if batch.genome_length != first_genome_length:
                raise ValueError(
                    "All batches must share identical genome_length."
                )

        return cls(
            genomes=np.concatenate(
                [batch.genomes for batch in batches],
                axis=0,
            ),
            fitness_values=np.concatenate(
                [batch.fitness_values for batch in batches],
                axis=0,
            ),
            fitness_valid=np.concatenate(
                [batch.fitness_valid for batch in batches],
                axis=0,
            ),
            weights=first_weights,
        )

    @property
    def size(self) -> int:
        return int(self.genomes.shape[0])

    @property
    def genome_length(self) -> int:
        return int(self.genomes.shape[1])

    @property
    def objective_count(self) -> int:
        return len(self.weights)

    def to_individuals(self) -> list[Individual]:
        result: list[Individual] = []
        for i in range(self.size):
            is_valid = self.fitness_valid.item(i)
            values: tuple[float, ...] | None = None
            if is_valid:
                values = tuple(
                    self.fitness_values[  # pyright: ignore[reportAny]
                        i
                    ].tolist()
                )
            result.append(
                Individual(
                    genome=(
                        self.genomes[i].copy()  # pyright: ignore[reportAny]
                    ),
                    fitness=Fitness(weights=self.weights, values=values),
                )
            )
        return result

    def clone_rows(self, indices: IndexArray) -> PopulationBatch:
        return PopulationBatch(
            genomes=self.genomes[indices].copy(),
            fitness_values=self.fitness_values[indices].copy(),
            fitness_valid=self.fitness_valid[indices].copy(),
            weights=self.weights,
        )

    def invalidate(self, mask: ValidityMask | IndexArray) -> None:
        self.fitness_valid[mask] = False

    def invalid_indices(self) -> IndexArray:
        return np.flatnonzero(~self.fitness_valid)

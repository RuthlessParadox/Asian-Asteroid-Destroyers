from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypeVar

import numpy as np

from asian_asteroid_destroyers.chromosomes import hydrate_chromosome_blueprint

from .types import ObjectiveLayout, OpponentPoolPolicy, OpponentSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome
    from asian_asteroid_destroyers.evokit import Gene, HallOfFame, Individual

GenomeT = TypeVar("GenomeT")

_NORM_EPSILON: Final[float] = 1e-12


def _validate_layout_indices(
    layout: ObjectiveLayout,
    objective_count: int,
) -> None:
    indices = (
        layout.hit_fraction_index,
        layout.deaths_index,
        layout.asteroid_margin_index,
    )
    for index in indices:
        if index < 0 or index >= objective_count:
            raise IndexError(
                f"Objective layout index {index} is out of bounds for "
                + f"{objective_count} objectives."
            )


def _objective_minimization_vector(
    individual: Individual[GenomeT],
    weights: tuple[float, ...],
) -> npt.NDArray[np.float64]:
    fitness = individual.fitness
    values = fitness.values
    if not fitness.valid or values is None or len(values) != len(weights):
        raise ValueError(
            "HallOfFame contains an individual without valid fitness values "
            + "matching the configured objective weights."
        )
    signs = np.asarray(
        [-1.0 if weight > 0.0 else 1.0 for weight in weights],
        dtype=np.float64,
    )
    return np.asarray(values, dtype=np.float64) * signs


def _normalize_objective_matrix(
    matrix: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    mins: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
        np.min(matrix, axis=0)
    )
    maxs: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
        np.max(matrix, axis=0)
    )
    spans = np.where((maxs - mins) > _NORM_EPSILON, maxs - mins, 1.0)
    return (matrix - mins) / spans


def _farthest_point_index(
    normalized: npt.NDArray[np.float64],
    selected: Sequence[int],
    remaining: Sequence[int],
) -> int:
    chosen = normalized[list(selected)]
    best_index = remaining[0]
    best_distance = -1.0

    for candidate in remaining:
        row: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
            normalized[candidate]
        )
        differences = chosen - row
        squared_distances: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(differences * differences, axis=1)
        min_squared_distance = float(np.min(squared_distances))
        if min_squared_distance > best_distance:
            best_distance = min_squared_distance
            best_index = candidate

    return best_index


def select_hall_of_fame_indices(
    items: Sequence[Individual[GenomeT]],
    weights: tuple[float, ...],
    max_snapshots: int,
    layout: ObjectiveLayout | None,
) -> list[int]:
    if max_snapshots <= 0 or not items:
        return []

    if layout is None:
        layout = ObjectiveLayout()
    _validate_layout_indices(layout, len(weights))

    count = len(items)
    if count <= max_snapshots:
        return list(range(count))

    matrix = np.vstack(
        [
            _objective_minimization_vector(individual, weights)
            for individual in items
        ]
    )
    normalized = _normalize_objective_matrix(matrix)

    selected = [int(np.argmin(matrix[:, layout.asteroid_margin_index]))]

    if max_snapshots >= 2:
        hit_column = layout.hit_fraction_index
        deaths_column = layout.deaths_index
        remaining_for_hit = [i for i in range(count) if i not in selected]
        best_hit_index = min(
            remaining_for_hit,
            key=lambda i: (
                float(matrix[i, hit_column]),  # pyright: ignore[reportAny]
                float(matrix[i, deaths_column]),  # pyright: ignore[reportAny]
            ),
        )
        selected.append(best_hit_index)

    while len(selected) < max_snapshots:
        remaining = [i for i in range(count) if i not in selected]
        if not remaining:
            break
        selected.append(_farthest_point_index(normalized, selected, remaining))

    return selected


def build_opponent_pool(
    hall_of_fame: HallOfFame[list[Gene]] | None,
    template: ControllerChromosome,
    weights: tuple[float, ...],
    generation: int,
    policy: OpponentPoolPolicy | None,
) -> tuple[OpponentSpec, ...]:
    if policy is None:
        policy = OpponentPoolPolicy()

    anchor = OpponentSpec(kind="heuristic", label=policy.anchor_label)
    if hall_of_fame is None:
        return (anchor,)

    items = hall_of_fame.items
    indices = select_hall_of_fame_indices(
        items=items,
        weights=weights,
        max_snapshots=policy.max_snapshots,
        layout=policy.objective_layout,
    )

    pool = [anchor]
    for slot, index in enumerate(indices):
        individual = items[index]
        chromosome = hydrate_chromosome_blueprint(
            individual.genome,
            template,
        )
        pool.append(
            OpponentSpec(
                kind="chromosome",
                chromosome=chromosome,
                label=f"hof_gen{generation}_slot{slot}_index{index}",
            )
        )
    return tuple(pool)

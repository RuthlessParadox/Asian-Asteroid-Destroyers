from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Protocol

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy.typing as npt

    from .individual import Individual
    from .types import Population

_CROWDING_EPSILON = 1e-12
_TIE_EPSILON = 1e-15


class IndividualSimilarityChecker(Protocol):
    def __call__(
        self,
        individual_1: Individual,
        individual_2: Individual,
        /,
    ) -> bool: ...


class HallOfFame(Protocol):
    @property
    def max_size(self) -> int | None: ...

    @property
    def items(self) -> Population: ...

    def update(self, population: Population) -> None: ...

    def insert(self, individual: Individual) -> None: ...

    def remove(self, index: int) -> None: ...

    def clear(self) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Individual: ...

    def __iter__(self) -> Iterator[Individual]: ...


def _validate_individual_fitness(individual: Individual) -> tuple[float, ...]:
    fitness = individual.fitness
    values = fitness.values
    if not fitness.valid or values is None:
        raise ValueError(
            "HallOfFame requires individuals with valid fitness values."
        )
    weights = fitness.weights
    if not weights or len(weights) != len(values):
        raise ValueError(
            "Individual fitness weights must be non-empty and match the "
            + f"number of fitness values ({len(weights)} vs {len(values)})."
        )
    if any(weight == 0.0 for weight in weights):
        raise ValueError("Fitness weights must be non-zero.")
    return values


def _extract_minimization_matrix(
    individuals: Iterable[Individual],
) -> tuple[npt.NDArray[np.float64], tuple[float, ...]]:
    rows: list[tuple[float, ...]] = []
    expected_weights: tuple[float, ...] | None = None
    min_signs: list[float] = []

    for individual in individuals:
        values = _validate_individual_fitness(individual)
        weights = individual.fitness.weights

        if expected_weights is None:
            expected_weights = weights
            min_signs = [-1.0 if weight > 0.0 else 1.0 for weight in weights]
        elif weights != expected_weights:
            raise ValueError(
                "All individuals in HallOfFame must share identical "
                + "fitness weights."
            )

        minimized_row = tuple(
            value * sign for value, sign in zip(values, min_signs)
        )
        rows.append(minimized_row)

    if expected_weights is None or not rows:
        return np.empty((0, 0), dtype=np.float64), ()

    return np.asarray(rows, dtype=np.float64), expected_weights


def _dominates(
    candidate: npt.NDArray[np.float64],
    other: npt.NDArray[np.float64],
) -> bool:
    differences = candidate - other
    return bool(np.all(differences <= 0.0) and np.any(differences < 0.0))


class ParetoFront:
    __slots__: tuple[str, ...] = (
        "_items",
        "_max_size",
        "_similar",
        "_rng",
    )

    _items: list[Individual]
    _max_size: int | None
    _similar: IndividualSimilarityChecker | None
    _rng: np.random.Generator

    def __init__(
        self,
        max_size: int | None = None,
        similar: IndividualSimilarityChecker | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        if max_size is not None and max_size <= 0:
            raise ValueError(
                "'max_size' must be a positive integer or None. "
                + f"Got: {max_size}"
            )
        self._items = []
        self._max_size = max_size
        self._similar = similar
        self._rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )

    @property
    def max_size(self) -> int | None:
        return self._max_size

    @property
    def items(self) -> Population:
        return tuple(self._items)

    def update(self, population: Population) -> None:
        for individual in population:
            self.insert(individual)

    def insert(self, individual: Individual) -> None:
        candidate_values = _validate_individual_fitness(individual)
        candidate_weights = individual.fitness.weights
        candidate_min = np.asarray(
            [
                value * (-1.0 if weight > 0.0 else 1.0)
                for value, weight in zip(candidate_values, candidate_weights)
            ],
            dtype=np.float64,
        )

        if self._items:
            current_matrix, current_weights = _extract_minimization_matrix(
                self._items,
            )
            if current_weights != candidate_weights:
                raise ValueError(
                    "All individuals in HallOfFame must share identical "
                    + "fitness weights."
                )

            for row_index in range(current_matrix.shape[0]):
                if _dominates(
                    current_matrix[row_index],  # pyright: ignore[reportAny]
                    candidate_min,
                ):
                    return

            if self._similar is not None:
                for existing in self._items:
                    if self._similar(existing, individual):
                        return

            surviving_items: list[Individual] = [
                existing
                for row_index, existing in enumerate(self._items)
                if not _dominates(
                    candidate_min,
                    current_matrix[row_index],  # pyright: ignore[reportAny]
                )
            ]
            self._items = surviving_items

        self._items.append(copy.deepcopy(individual))

        if self._max_size is not None and len(self._items) > self._max_size:
            self._prune_to_max_size()

    def _prune_to_max_size(self) -> None:
        assert self._max_size is not None
        while len(self._items) > self._max_size:
            drop_index = self._select_most_crowded_index()
            _ = self._items.pop(drop_index)

    def _select_most_crowded_index(self) -> int:
        matrix, _ = _extract_minimization_matrix(self._items)
        count = matrix.shape[0]
        if count <= 2:
            return int(self._rng.integers(0, count))

        mins: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
            np.min(matrix, axis=0)
        )
        maxs: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
            np.max(matrix, axis=0)
        )
        spans = np.where(
            (maxs - mins) > _CROWDING_EPSILON,
            maxs - mins,
            1.0,
        )
        normalized = (matrix - mins) / spans

        differences = normalized[:, None, :] - normalized[None, :, :]
        distances_squared: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(differences * differences, axis=2)
        np.fill_diagonal(distances_squared, np.inf)

        nearest_distances_squared: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.min(distances_squared, axis=1)
        min_distance = float(np.min(nearest_distances_squared))

        tied_indices = [
            index
            for index in range(count)
            if abs(nearest_distances_squared.item(index) - min_distance)
            <= _TIE_EPSILON
        ]
        if len(tied_indices) == 1:
            return tied_indices[0]

        return tied_indices[int(self._rng.integers(0, len(tied_indices)))]

    def remove(self, index: int) -> None:
        _ = self._items.pop(index)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Individual:
        return self._items[index]

    def __iter__(self) -> Iterator[Individual]:
        return iter(self._items)

    @override
    def __str__(self) -> str:
        return (
            f"ParetoFront(size={len(self._items)}, max_size={self._max_size})"
        )

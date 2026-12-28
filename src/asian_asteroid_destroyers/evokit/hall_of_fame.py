from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import numpy.typing as npt

    from .individual import Individual

GenomeT = TypeVar("GenomeT")

_CROWDING_EPSILON = 1e-12
_TIE_EPSILON = 1e-15


class IndividualSimilarityChecker(Protocol[GenomeT]):
    def __call__(
        self,
        individual_1: Individual[GenomeT],
        individual_2: Individual[GenomeT],
        /,
    ) -> bool: ...


class HallOfFame(Protocol[GenomeT]):
    @property
    def max_size(self) -> int | None: ...

    @property
    def items(self) -> Sequence[Individual[GenomeT]]: ...

    def update(self, population: Sequence[Individual[GenomeT]]) -> None: ...

    def insert(self, individual: Individual[GenomeT]) -> None: ...

    def remove(self, index: int) -> None: ...

    def clear(self) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Individual[GenomeT]: ...

    def __iter__(self) -> Iterator[Individual[GenomeT]]: ...


def _validate_individual_fitness(
    individual: Individual[GenomeT],
) -> tuple[float, ...]:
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


def _build_min_signs(weights: tuple[float, ...]) -> npt.NDArray[np.float64]:
    return np.asarray(
        [-1.0 if weight > 0.0 else 1.0 for weight in weights],
        dtype=np.float64,
    )


def _extract_minimization_rows(
    individuals: Iterable[Individual[GenomeT]],
    expected_weights: tuple[float, ...] | None = None,
    min_signs: npt.NDArray[np.float64] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    tuple[float, ...],
    npt.NDArray[np.float64],
]:
    raw_rows: list[tuple[float, ...]] = []
    resolved_weights = expected_weights

    for individual in individuals:
        values = _validate_individual_fitness(individual)
        weights = individual.fitness.weights

        if resolved_weights is None:
            resolved_weights = weights
        elif weights != resolved_weights:
            raise ValueError(
                "All individuals in HallOfFame must share identical "
                + "fitness weights."
            )

        raw_rows.append(values)

    if resolved_weights is None or not raw_rows:
        empty = np.empty((0, 0), dtype=np.float64)
        signs = (
            min_signs
            if min_signs is not None
            else np.empty((0,), dtype=np.float64)
        )
        return (
            empty,
            resolved_weights if resolved_weights is not None else (),
            signs,
        )

    resolved_signs = (
        min_signs
        if min_signs is not None
        and min_signs.shape[0] == len(resolved_weights)
        else _build_min_signs(resolved_weights)
    )
    raw_matrix = np.asarray(raw_rows, dtype=np.float64)
    minimized = raw_matrix * resolved_signs
    return minimized, resolved_weights, resolved_signs


def _rows_dominating_point(
    front_matrix: npt.NDArray[np.float64],
    candidate_min: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool]:
    differences = front_matrix - candidate_min
    return (  # pyright: ignore[reportAny]
        np.all(differences <= 0.0, axis=1) & np.any(differences < 0.0, axis=1)
    )


def _rows_dominated_by_point(
    front_matrix: npt.NDArray[np.float64],
    candidate_min: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool]:
    differences = candidate_min - front_matrix
    return (  # pyright: ignore[reportAny]
        np.all(differences <= 0.0, axis=1) & np.any(differences < 0.0, axis=1)
    )


class ParetoFront(Generic[GenomeT]):
    __slots__: tuple[str, ...] = (
        "_items",
        "_max_size",
        "_similar",
        "_rng",
        "_min_matrix",
        "_weights",
        "_min_signs",
    )

    _items: list[Individual[GenomeT]]
    _max_size: int | None
    _similar: IndividualSimilarityChecker[GenomeT] | None
    _rng: np.random.Generator
    _min_matrix: npt.NDArray[np.float64]
    _weights: tuple[float, ...] | None
    _min_signs: npt.NDArray[np.float64]

    def __init__(
        self,
        max_size: int | None = None,
        similar: IndividualSimilarityChecker[GenomeT] | None = None,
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
        self._min_matrix = np.empty((0, 0), dtype=np.float64)
        self._weights = None
        self._min_signs = np.empty((0,), dtype=np.float64)

    @property
    def max_size(self) -> int | None:
        return self._max_size

    @property
    def items(self) -> Sequence[Individual[GenomeT]]:
        return tuple(self._items)

    def _ensure_weight_state(self, weights: tuple[float, ...]) -> None:
        if self._weights is None:
            self._weights = weights
            self._min_signs = _build_min_signs(weights)
        elif weights != self._weights:
            raise ValueError(
                "All individuals in HallOfFame must share identical "
                + "fitness weights."
            )

    def _to_min_vector(
        self,
        values: tuple[float, ...],
        weights: tuple[float, ...],
    ) -> npt.NDArray[np.float64]:
        self._ensure_weight_state(weights)
        return np.asarray(values, dtype=np.float64) * self._min_signs

    def _apply_candidate_to_front(
        self,
        individual: Individual[GenomeT],
        candidate_min: npt.NDArray[np.float64],
    ) -> bool:
        if self._items:
            dominating = _rows_dominating_point(
                self._min_matrix, candidate_min
            )
            if np.any(dominating):
                return False

            if self._similar is not None:
                for existing in self._items:
                    if self._similar(existing, individual):
                        return False

            dominated = _rows_dominated_by_point(
                self._min_matrix, candidate_min
            )
            if np.any(dominated):
                keep_mask = ~dominated
                keep_indices = np.flatnonzero(keep_mask)
                self._items = [
                    self._items[index]
                    for index in keep_indices.tolist()  # pyright: ignore[reportAny]
                ]
                self._min_matrix = self._min_matrix[keep_mask]

        self._items.append(copy.deepcopy(individual))
        candidate_row = candidate_min.reshape(1, -1)
        if self._min_matrix.size == 0:
            self._min_matrix = candidate_row
        else:
            self._min_matrix = np.vstack([self._min_matrix, candidate_row])
        return True

    def update(self, population: Sequence[Individual[GenomeT]]) -> None:
        if not population:
            return

        candidate_rows, batch_weights, _ = _extract_minimization_rows(
            population,
            expected_weights=self._weights,
            min_signs=self._min_signs if self._weights is not None else None,
        )
        self._ensure_weight_state(batch_weights)

        any_added = False
        for index, individual in enumerate(population):
            candidate_row: npt.NDArray[  # pyright: ignore[reportAny]
                np.float64
            ] = candidate_rows[index]
            if self._apply_candidate_to_front(individual, candidate_row):
                any_added = True

        if any_added and self._max_size is not None:
            self._prune_to_max_size()

    def insert(self, individual: Individual[GenomeT]) -> None:
        candidate_values = _validate_individual_fitness(individual)
        candidate_min = self._to_min_vector(
            candidate_values,
            individual.fitness.weights,
        )
        added = self._apply_candidate_to_front(individual, candidate_min)
        if added and self._max_size is not None:
            self._prune_to_max_size()

    def _prune_to_max_size(self) -> None:
        assert self._max_size is not None
        total = len(self._items)
        if total <= self._max_size:
            return

        drop_count = total - self._max_size
        active_indices = list(range(total))
        matrix = self._min_matrix.copy()

        for _ in range(drop_count):
            count = len(active_indices)
            if count <= 2:
                drop_position = int(self._rng.integers(0, count))
            else:
                mins: npt.NDArray[  # pyright: ignore[reportAny]
                    np.float64
                ] = np.min(matrix, axis=0)
                maxs: npt.NDArray[  # pyright: ignore[reportAny]
                    np.float64
                ] = np.max(matrix, axis=0)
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

                nearest_distances_squared: (  # pyright: ignore[reportAny]
                    npt.NDArray[np.float64]
                ) = np.min(distances_squared, axis=1)
                min_distance = float(np.min(nearest_distances_squared))

                tied_positions = [
                    position
                    for position in range(count)
                    if abs(
                        nearest_distances_squared.item(position) - min_distance
                    )
                    <= _TIE_EPSILON
                ]
                if len(tied_positions) == 1:
                    drop_position = tied_positions[0]
                else:
                    choice = int(self._rng.integers(0, len(tied_positions)))
                    drop_position = tied_positions[choice]

            _ = active_indices.pop(drop_position)
            matrix = np.delete(matrix, drop_position, axis=0)

        self._items = [self._items[index] for index in active_indices]
        self._min_matrix = self._min_matrix[active_indices]

    def remove(self, index: int) -> None:
        _ = self._items.pop(index)
        if self._min_matrix.size > 0:
            self._min_matrix = np.delete(self._min_matrix, index, axis=0)
        if not self._items:
            self._weights = None
            self._min_matrix = np.empty((0, 0), dtype=np.float64)
            self._min_signs = np.empty((0,), dtype=np.float64)

    def clear(self) -> None:
        self._items.clear()
        self._weights = None
        self._min_matrix = np.empty((0, 0), dtype=np.float64)
        self._min_signs = np.empty((0,), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Individual[GenomeT]:
        return self._items[index]

    def __iter__(self) -> Iterator[Individual[GenomeT]]:
        return iter(self._items)

    @override
    def __str__(self) -> str:
        return (
            f"ParetoFront(size={len(self._items)}, max_size={self._max_size})"
        )

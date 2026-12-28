from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

import numpy as np
import polars as pl

from .individual import Individual

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt


GenomeT = TypeVar("GenomeT")
StatReducerName = Literal["mean", "median", "min", "max", "std"]
StatScalar = float | int | bool
PopulationMetric = Callable[[Sequence[Individual[GenomeT]]], StatScalar]
StatRow = dict[str, StatScalar]

_DEFAULT_REDUCERS: tuple[StatReducerName, ...] = (
    "mean",
    "median",
    "min",
    "max",
    "std",
)


def _reduce_column(
    column: npt.NDArray[np.float64],
    reducer: StatReducerName,
) -> float:
    match reducer:
        case "mean":
            return float(np.mean(column))
        case "median":
            return float(np.median(column))
        case "min":
            return float(np.min(column))
        case "max":
            return float(np.max(column))
        case "std":
            return float(np.std(column))


class Statistics(Generic[GenomeT]):
    __slots__: tuple[str, ...] = (
        "_objective_indices",
        "_objective_names",
        "_reducers",
        "_weight_aligned",
        "_extra_metrics",
        "_schema",
    )

    _objective_indices: tuple[int, ...]
    _objective_names: tuple[str, ...]
    _reducers: tuple[StatReducerName, ...]
    _weight_aligned: bool
    _extra_metrics: dict[
        str,
        Callable[[Sequence[Individual[GenomeT]]], StatScalar],
    ]
    _schema: dict[str, pl.DataType]

    def __init__(
        self,
        *,
        objective_names: Sequence[str] | None = None,
        objective_indices: Sequence[int] | None = None,
        reducers: Sequence[StatReducerName] = _DEFAULT_REDUCERS,
        weight_aligned: bool = False,
        extra_metrics: Mapping[
            str,
            Callable[[Sequence[Individual[GenomeT]]], StatScalar],
        ]
        | None = None,
    ) -> None:
        if objective_indices is None and objective_names is None:
            resolved_indices = (0,)
            resolved_names = ("objective_0",)
        elif objective_indices is not None and objective_names is None:
            resolved_indices = tuple(objective_indices)
            resolved_names = tuple(
                f"objective_{index}" for index in resolved_indices
            )
        elif objective_indices is None and objective_names is not None:
            resolved_names = tuple(objective_names)
            resolved_indices = tuple(range(len(resolved_names)))
        else:
            assert (
                objective_indices is not None and objective_names is not None
            )
            resolved_indices = tuple(objective_indices)
            resolved_names = tuple(objective_names)
            if len(resolved_indices) != len(resolved_names):
                raise ValueError(
                    "'objective_indices' and 'objective_names' must have the "
                    + f"same length ({len(resolved_indices)} vs "
                    + f"{len(resolved_names)})."
                )

        if not resolved_indices:
            raise ValueError("At least one objective must be specified.")
        if any(idx < 0 for idx in resolved_indices):
            raise ValueError(
                "Objective indices must be non-negative integers."
            )
        if len(set(resolved_names)) != len(resolved_names):
            raise ValueError("Objective names must be unique.")

        resolved_reducers = tuple(reducers)
        for reducer in resolved_reducers:
            _ = _reduce_column(np.zeros(1, dtype=np.float64), reducer)

        resolved_extra: dict[
            str,
            Callable[[Sequence[Individual[GenomeT]]], StatScalar],
        ] = dict(extra_metrics) if extra_metrics is not None else {}

        schema: dict[str, pl.DataType] = {}
        for name in resolved_names:
            for reducer in resolved_reducers:
                column_name = f"{name}_{reducer}"
                if column_name in schema:
                    raise ValueError(
                        f"Duplicate statistic column '{column_name}'."
                    )
                schema[column_name] = pl.Float64()

        for extra_name in resolved_extra:
            if extra_name in schema:
                raise ValueError(
                    f"Duplicate metric column '{extra_name}' conflicts with "
                    + "an objective statistic column."
                )
            schema[extra_name] = pl.Float64()

        self._objective_indices = resolved_indices
        self._objective_names = resolved_names
        self._reducers = resolved_reducers
        self._weight_aligned = weight_aligned
        self._extra_metrics = resolved_extra
        self._schema = schema

    def polars_schema(self) -> dict[str, pl.DataType]:
        return {"generation": pl.Int64(), **self._schema}

    def _extract_objective_matrix(
        self,
        population: Sequence[Individual[GenomeT]],
    ) -> npt.NDArray[np.float64]:
        population_size = len(population)
        objective_count = len(self._objective_indices)
        matrix = np.empty((population_size, objective_count), dtype=np.float64)

        for row_index, individual in enumerate(population):
            values = individual.fitness.values
            if not individual.fitness.valid or values is None:
                raise ValueError(
                    "Cannot compile statistics from an individual without "
                    + "valid fitness values."
                )

            signs: tuple[float, ...] | None = None
            if self._weight_aligned:
                weights = individual.fitness.weights
                if not weights:
                    raise ValueError(
                        "Weight-aligned statistics require non-empty fitness "
                        + "weights."
                    )
                if any(weight == 0.0 for weight in weights):
                    raise ValueError(
                        "Weight-aligned statistics require non-zero fitness "
                        + "weights."
                    )
                signs = tuple(
                    1.0 if weight > 0.0 else -1.0 for weight in weights
                )

            for column_index, objective_index in enumerate(
                self._objective_indices
            ):
                try:
                    raw_value = values[objective_index]
                except IndexError as error:
                    raise IndexError(
                        f"Objective index {objective_index} is out of bounds "
                        + f"for fitness with {len(values)} values."
                    ) from error

                matrix[row_index, column_index] = (
                    raw_value * signs[objective_index]
                    if signs is not None
                    else raw_value
                )

        return matrix

    def compile(self, population: Sequence[Individual[GenomeT]]) -> StatRow:
        if not population:
            raise ValueError(
                "Cannot compile statistics from an empty population."
            )

        matrix = self._extract_objective_matrix(population)
        row: StatRow = {}

        for column_index, name in enumerate(self._objective_names):
            column = matrix[:, column_index]
            for reducer in self._reducers:
                row[f"{name}_{reducer}"] = _reduce_column(column, reducer)

        for metric_name, metric_function in self._extra_metrics.items():
            value = metric_function(population)
            row[metric_name] = value

        return row

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import polars as pl

if TYPE_CHECKING:
    import os

    import numpy as np
    import numpy.typing as npt


@dataclass(frozen=True)
class NumericSeries:
    steps: npt.NDArray[np.int64]
    values: npt.NDArray[np.float64]


@dataclass(frozen=True)
class SeriesColumnSpec:
    step_column: str
    value_column: str

    def required_columns(self) -> tuple[str, str]:
        return self.step_column, self.value_column


class LazySeriesReader(Protocol):
    @staticmethod
    def scan_series(
        source: str | os.PathLike[str],
        spec: SeriesColumnSpec,
    ) -> pl.LazyFrame: ...

    @staticmethod
    def load_series(
        source: str | os.PathLike[str],
        spec: SeriesColumnSpec,
    ) -> NumericSeries: ...


class ParquetLazySeriesReader:
    @staticmethod
    def scan_series(
        source: str | os.PathLike[str],
        spec: SeriesColumnSpec,
    ) -> pl.LazyFrame:
        resolved_path = Path(source)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {resolved_path}")

        lazy_frame = pl.scan_parquet(
            resolved_path,  # type: ignore[bad-argument-type]
        )
        schema = lazy_frame.collect_schema()
        available_columns = set(schema.names())
        missing = [
            column
            for column in spec.required_columns()
            if column not in available_columns
        ]
        if missing:
            raise ValueError(
                f"Parquet file '{resolved_path}' is missing required columns: "
                + f"{missing}. Available columns: {list(schema.names())}"
            )

        step_expression = pl.col(spec.step_column).cast(pl.Int64).alias("step")
        value_expression = (
            pl.col(spec.value_column).cast(pl.Float64).alias("value")
        )

        return (
            lazy_frame.select(step_expression, value_expression)
            .filter(
                pl.col("step").is_not_null()
                & pl.col("value").is_not_null()
                & pl.col("value").is_finite()
            )
            .sort("step")
        )

    @staticmethod
    def load_series(
        source: str | os.PathLike[str],
        spec: SeriesColumnSpec,
    ) -> NumericSeries:
        lazy_plan = ParquetLazySeriesReader.scan_series(source, spec)
        collected = lazy_plan.collect()  # type: ignore[PyTypeChecker]

        if collected.is_empty():
            raise ValueError(
                f"Parquet file '{Path(source)}' produced no valid non-null, "
                + "finite rows for columns "
                + f"({spec.step_column!r}, {spec.value_column!r})."
            )

        steps: npt.NDArray[np.int64] = collected["step"].to_numpy()
        values: npt.NDArray[np.float64] = collected["value"].to_numpy()
        return NumericSeries(steps=steps, values=values)

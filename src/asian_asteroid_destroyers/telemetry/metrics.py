from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import polars as pl

if TYPE_CHECKING:
    import numpy.typing as npt

    from .readers import NumericSeries


@dataclass(frozen=True)
class SeriesSummary:
    count: int
    mean: float
    min_value: float
    max_value: float
    std_value: float


@dataclass(frozen=True)
class IndexedSeriesSummary:
    series: NumericSeries
    summary: SeriesSummary


class LazySummaryExtractor(Protocol):
    @staticmethod
    def extract_lazy(lazy_series: pl.LazyFrame) -> pl.LazyFrame: ...

    @staticmethod
    def extract_from_series(series: NumericSeries) -> SeriesSummary: ...


class PolarsSummaryExtractor:
    @staticmethod
    def extract_lazy(lazy_series: pl.LazyFrame) -> pl.LazyFrame:
        return lazy_series.select(
            pl.len().cast(pl.Int64).alias("count"),
            pl.col("value").mean().cast(pl.Float64).alias("mean"),
            pl.col("value").min().cast(pl.Float64).alias("min_value"),
            pl.col("value").max().cast(pl.Float64).alias("max_value"),
            pl.col("value").std().cast(pl.Float64).alias("std_value"),
        )

    @staticmethod
    def extract_from_series(series: NumericSeries) -> SeriesSummary:
        if series.values.size == 0:
            raise ValueError("Cannot compute summary for an empty series.")

        values: npt.NDArray[np.float64] = series.values
        std_val = 0.0 if values.size < 2 else float(np.std(values, ddof=1))

        return SeriesSummary(
            count=int(values.size),
            mean=float(np.mean(values)),
            min_value=float(np.min(values)),
            max_value=float(np.max(values)),
            std_value=std_val,
        )

    @staticmethod
    def collect_summary(lazy_series: pl.LazyFrame) -> SeriesSummary:
        collected: pl.DataFrame = PolarsSummaryExtractor.extract_lazy(  # type: ignore[PyTypeChecker]
            lazy_series,
        ).collect()
        if collected.is_empty():
            raise ValueError(
                "Lazy series produced no rows for summary extraction."
            )

        count = int(collected["count"][0])  # pyright: ignore[reportAny]
        if count <= 0:
            raise ValueError(
                "Cannot compute summary for an empty lazy series."
            )

        mean_raw = collected["mean"][0]  # pyright: ignore[reportAny]
        min_raw = collected["min_value"][0]  # pyright: ignore[reportAny]
        max_raw = collected["max_value"][0]  # pyright: ignore[reportAny]
        std_raw = collected["std_value"][0]  # pyright: ignore[reportAny]

        if mean_raw is None or min_raw is None or max_raw is None:
            raise ValueError("Lazy series summary contained null values.")

        std_value = (
            0.0
            if std_raw is None
            else float(
                std_raw,  # pyright: ignore[reportAny]
            )
        )

        return SeriesSummary(
            count=count,
            mean=float(mean_raw),  # pyright: ignore[reportAny]
            min_value=float(min_raw),  # pyright: ignore[reportAny]
            max_value=float(max_raw),  # pyright: ignore[reportAny]
            std_value=std_value,
        )

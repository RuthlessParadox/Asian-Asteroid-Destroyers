from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl
from typing_extensions import override

from .types import GenerationStats

if TYPE_CHECKING:
    import os

_LogValue = int | float
_LogRow = Mapping[str, _LogValue]

_TYPE_MAPPING: dict[type, pl.DataType] = {
    int: pl.Int64(),
    float: pl.Float64(),
    str: pl.String(),
    bool: pl.Boolean(),
}


class Logbook:
    __slots__: tuple[str, ...] = ("_buffer", "_dataframes", "_flush_interval")
    _buffer: list[_LogRow]
    _dataframes: list[pl.DataFrame]
    _flush_interval: int

    def __init__(self, flush_interval: int = 100) -> None:
        if flush_interval <= 0:
            raise ValueError(
                "'flush_interval' must be a positive integer. "
                + f"Got: {flush_interval}"
            )
        self._buffer = []
        self._dataframes = []
        self._flush_interval = flush_interval

    @property
    def dataframe(self) -> pl.DataFrame:
        self._compile()

        if not self._dataframes:
            return pl.DataFrame(schema=self._get_expected_schema())

        return pl.concat(self._dataframes, how="vertical")

    def record(self, generation: int, stats: GenerationStats) -> None:
        stats_map = cast(Mapping[str, _LogValue], stats)
        self._buffer.append(
            {
                "generation": generation,
                **stats_map,
            }
        )

        if len(self._buffer) >= self._flush_interval:
            self._compile()

    def save_parquet(self, file_path: str | os.PathLike[str]) -> None:
        self.dataframe.write_parquet(  # type: ignore[PyTypeChecker]
            Path(file_path),
            compression="zstd",
            compression_level=3,
        )

    def hydrate(self, dataframe: pl.DataFrame) -> None:
        self._compile()
        self._dataframes = [dataframe]

    @staticmethod
    def _get_expected_schema() -> dict[str, pl.DataType]:
        schema: dict[str, pl.DataType] = {"generation": pl.Int64()}

        generation_stats_annotations: dict[str, type] = (
            GenerationStats.__annotations__
        )
        for field_name, python_type in generation_stats_annotations.items():
            polars_type = _TYPE_MAPPING.get(python_type)
            if polars_type is None:
                raise TypeError(
                    f"Unsupported type '{python_type.__name__}' detected on "
                    + f"GenerationStats field '{field_name}'."
                )
            schema[field_name] = polars_type

        return schema

    def _compile(self) -> None:
        if not self._buffer:
            return

        new_chunk = pl.DataFrame(
            self._buffer,
            schema=self._get_expected_schema(),
        )

        self._dataframes.append(new_chunk)
        self._buffer.clear()

    @override
    def __str__(self) -> str:
        return str(self.dataframe)

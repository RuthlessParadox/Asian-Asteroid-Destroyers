from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar

import polars as pl
from typing_extensions import override

if TYPE_CHECKING:
    import os

InputT = TypeVar("InputT")
RowT = TypeVar("RowT", bound=Mapping[str, object])


class Recorder(ABC, Generic[InputT, RowT]):
    __slots__: tuple[str, ...] = ("_buffer", "_dataframes", "_flush_interval")

    _buffer: list[RowT]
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

    def _active_schema(self) -> dict[str, pl.DataType]:
        return self._expected_schema()

    @property
    def dataframe(self) -> pl.DataFrame:
        self._compile()

        if not self._dataframes:
            return pl.DataFrame(schema=self._active_schema())

        return pl.concat(self._dataframes, how="vertical")

    @abstractmethod
    def record(self, generation: int, source: InputT) -> None: ...

    @classmethod
    @abstractmethod
    def _expected_schema(cls) -> dict[str, pl.DataType]: ...

    def _append_row(self, row: RowT) -> None:
        self._buffer.append(row)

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

    def _compile(self) -> None:
        if not self._buffer:
            return

        new_chunk = pl.DataFrame(
            self._buffer,
            schema=self._active_schema(),
        )

        self._dataframes.append(new_chunk)
        self._buffer.clear()

    @override
    def __str__(self) -> str:
        return str(self.dataframe)

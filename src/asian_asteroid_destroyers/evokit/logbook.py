from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from typing_extensions import override

from .recorder import Recorder
from .statistics import StatRow, StatScalar

if TYPE_CHECKING:
    from collections.abc import Mapping

_DEFAULT_LOGBOOK_SCHEMA: dict[str, pl.DataType] = {
    "generation": pl.Int64(),
    "objective_0_mean": pl.Float64(),
    "objective_0_median": pl.Float64(),
    "objective_0_min": pl.Float64(),
    "objective_0_max": pl.Float64(),
    "objective_0_std": pl.Float64(),
}


class Logbook(Recorder[StatRow, dict[str, int | StatScalar]]):
    __slots__: tuple[str, ...] = ("_schema",)

    _schema: dict[str, pl.DataType] | None

    def __init__(
        self,
        schema: Mapping[str, pl.DataType] | None = None,
        *,
        flush_interval: int = 100,
    ) -> None:
        super().__init__(flush_interval=flush_interval)
        if schema is not None:
            resolved = dict(schema)
            if "generation" not in resolved:
                resolved = {"generation": pl.Int64(), **resolved}
            self._schema = resolved
        else:
            self._schema = None

    @override
    def _active_schema(self) -> dict[str, pl.DataType]:
        if self._schema is not None:
            return self._schema
        return self._expected_schema()

    @override
    def record(self, generation: int, source: StatRow) -> None:
        expected_columns = [
            column
            for column in self._active_schema()
            if column != "generation"
        ]
        source_keys = set(source.keys())
        expected_set = set(expected_columns)

        if source_keys != expected_set:
            missing = sorted(expected_set - source_keys)
            extra = sorted(source_keys - expected_set)
            raise KeyError(
                "Logbook record keys do not match schema. "
                + f"Missing: {missing}, Extra: {extra}"
            )

        row: dict[str, int | StatScalar] = {"generation": generation}
        for column in expected_columns:
            row[column] = source[column]
        self._append_row(row)

    @override
    def hydrate(self, dataframe: pl.DataFrame) -> None:
        if "generation" not in dataframe.columns:
            raise ValueError(
                "Hydrated Logbook DataFrame must contain a 'generation' "
                + "column."
            )
        if self._schema is None:
            self._schema = dict(dataframe.schema)
        super().hydrate(dataframe)

    @classmethod
    @override
    def _expected_schema(cls) -> dict[str, pl.DataType]:
        return dict(_DEFAULT_LOGBOOK_SCHEMA)

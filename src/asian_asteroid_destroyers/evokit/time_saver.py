from typing import TypedDict

import polars as pl
from typing_extensions import override

from .recorder import Recorder


class _TimeRow(TypedDict):
    generation: int
    training_time: float


class TimeSaver(Recorder[float, _TimeRow]):
    __slots__: tuple[str, ...] = ()

    @override
    def record(self, generation: int, source: float) -> None:
        self._append_row({"generation": generation, "training_time": source})

    @classmethod
    @override
    def _expected_schema(cls) -> dict[str, pl.DataType]:
        return {"generation": pl.Int64(), "training_time": pl.Float64()}

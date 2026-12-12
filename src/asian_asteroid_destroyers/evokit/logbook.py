from typing import TypedDict, get_type_hints

import polars as pl
from typing_extensions import override

from .recorder import Recorder
from .types import GenerationStats


class _LogRow(TypedDict):
    generation: int
    max_fitness: float
    min_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float


_TYPE_MAPPING: dict[type, pl.DataType] = {
    int: pl.Int64(),
    float: pl.Float64(),
    str: pl.String(),
    bool: pl.Boolean(),
}


class Logbook(Recorder[GenerationStats, _LogRow]):
    __slots__: tuple[str, ...] = ()

    @override
    def record(self, generation: int, source: GenerationStats) -> None:
        self._append_row(
            {
                "generation": generation,
                "max_fitness": source["max_fitness"],
                "min_fitness": source["min_fitness"],
                "mean_fitness": source["mean_fitness"],
                "median_fitness": source["median_fitness"],
                "std_fitness": source["std_fitness"],
            }
        )

    @classmethod
    @override
    def _expected_schema(cls) -> dict[str, pl.DataType]:
        schema: dict[str, pl.DataType] = {"generation": pl.Int64()}

        type_hints = get_type_hints(GenerationStats)
        for (
            field_name,
            resolved_type,  # pyright: ignore[reportAny]
        ) in type_hints.items():
            if not isinstance(resolved_type, type):
                raise TypeError(
                    f"Unsupported annotation '{resolved_type!r}' detected on "
                    + f"GenerationStats field '{field_name}'."
                )
            polars_type = _TYPE_MAPPING.get(resolved_type)
            if polars_type is None:
                raise TypeError(
                    f"Unsupported type '{resolved_type.__name__}' detected on "
                    + f"GenerationStats field '{field_name}'."
                )
            schema[field_name] = polars_type

        return schema

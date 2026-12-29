from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from typing_extensions import TypedDict, override

from .hall_of_fame import HallOfFame
from .recorder import Recorder

if TYPE_CHECKING:
    from collections.abc import Sequence


class _IndividualSnapshot(TypedDict):
    rank: int
    fitness: Sequence[float]
    genome: list[float]


class _HistoryRow(TypedDict):
    generation: int
    hall_of_fame: list[_IndividualSnapshot]


class HistoryLogger(Recorder[HallOfFame, _HistoryRow]):
    __slots__: tuple[str, ...] = ()

    @override
    def record(
        self,
        generation: int,
        source: HallOfFame,
    ) -> None:
        hall_of_fame_records: list[_IndividualSnapshot] = []

        for rank, individual in enumerate(source, start=1):
            values = individual.fitness.values
            fitness_values: Sequence[float] = (
                values
                if individual.fitness.valid and values is not None
                else ()
            )
            genome_list: list[float] = (  # pyright: ignore[reportAny]
                individual.genome.tolist()
            )
            hall_of_fame_records.append(
                {
                    "rank": rank,
                    "fitness": fitness_values,
                    "genome": genome_list,
                }
            )

        self._append_row(
            {
                "generation": generation,
                "hall_of_fame": hall_of_fame_records,
            }
        )

    @classmethod
    @override
    def _expected_schema(cls) -> dict[str, pl.DataType]:
        return {
            "generation": pl.Int64(),
            "hall_of_fame": pl.List(
                pl.Struct(
                    [
                        pl.Field("rank", pl.Int64()),
                        pl.Field("fitness", pl.List(pl.Float64())),
                        pl.Field("genome", pl.List(pl.Float64())),
                    ]
                )
            ),
        }

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Generic, TypeVar

import polars as pl
from typing_extensions import TypedDict, override

from .hall_of_fame import HallOfFame
from .recorder import Recorder

if TYPE_CHECKING:
    from collections.abc import Sequence

GenomeT = TypeVar("GenomeT")


class _IndividualSnapshot(TypedDict, Generic[GenomeT]):
    rank: int
    fitness: Sequence[float]
    genome: GenomeT


class _HistoryRow(TypedDict, Generic[GenomeT]):
    generation: int
    hall_of_fame: list[_IndividualSnapshot[GenomeT]]


class HistoryLogger(
    Recorder[HallOfFame[GenomeT], _HistoryRow[GenomeT]],
    Generic[GenomeT],
):
    __slots__: tuple[str, ...] = ()

    @override
    def record(
        self,
        generation: int,
        source: HallOfFame[GenomeT],
    ) -> None:
        hall_of_fame_records: list[_IndividualSnapshot[GenomeT]] = []

        for rank, individual in enumerate(source, start=1):
            values = individual.fitness.values
            fitness_values: Sequence[float] = (
                values
                if individual.fitness.valid and values is not None
                else ()
            )
            hall_of_fame_records.append(
                {
                    "rank": rank,
                    "fitness": fitness_values,
                    "genome": copy.deepcopy(individual.genome),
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

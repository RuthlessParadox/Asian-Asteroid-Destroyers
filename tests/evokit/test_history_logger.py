from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import polars as pl

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    HistoryLogger,
    Individual,
    ParetoFront,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


class _SnapshotDict(TypedDict):
    rank: int
    fitness: list[float]
    genome: list[float]


class _StubHallOfFame:
    def __init__(
        self,
        items: Sequence[Individual[list[Gene]]] = (),
        max_size: int | None = None,
    ) -> None:
        self._items: list[Individual[list[Gene]]] = list(items)
        self._max_size: int | None = max_size

    @property
    def max_size(self) -> int | None:
        return self._max_size

    @property
    def items(self) -> Sequence[Individual[list[Gene]]]:
        return tuple(self._items)

    def update(self, population: Sequence[Individual[list[Gene]]]) -> None:
        self._items.extend(population)

    def insert(self, individual: Individual[list[Gene]]) -> None:
        self._items.append(individual)

    def remove(self, index: int) -> None:
        del self._items[index]

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Individual[list[Gene]]:
        return self._items[index]

    def __iter__(self) -> Iterator[Individual[list[Gene]]]:
        return iter(self._items)


def _make_individual(
    genes: Sequence[Gene],
    weights: tuple[float, ...],
    fitness_values: tuple[float, ...] | None,
) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=list(genes),
        fitness=Fitness(weights=weights, values=fitness_values),
    )


def _expected_schema() -> pl.Schema:
    return pl.Schema(
        {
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
    )


def _extract_hof_rows(df: pl.DataFrame) -> list[list[_SnapshotDict]]:
    raw_series = df.get_column("hall_of_fame").to_list()
    rows: list[list[_SnapshotDict]] = []
    for entry in raw_series:  # pyright: ignore[reportAny]
        assert isinstance(entry, list)
        row_snapshots: list[_SnapshotDict] = []
        for item in entry:  # pyright: ignore[reportUnknownVariableType]
            assert isinstance(item, dict)
            rank = item["rank"]  # pyright: ignore[reportUnknownVariableType]
            fitness = (  # pyright: ignore[reportUnknownVariableType]
                item["fitness"]
            )
            genome = (  # pyright: ignore[reportUnknownVariableType]
                item["genome"]
            )
            assert isinstance(rank, int)
            assert isinstance(fitness, list)
            assert isinstance(genome, list)
            row_snapshots.append(
                {
                    "rank": rank,
                    "fitness": [
                        float(value)  # pyright: ignore[reportUnknownArgumentType]
                        for value in fitness  # pyright: ignore[reportUnknownVariableType]
                    ],
                    "genome": [
                        float(gene)  # pyright: ignore[reportUnknownArgumentType]
                        for gene in genome  # pyright: ignore[reportUnknownVariableType]
                    ],
                }
            )
        rows.append(row_snapshots)
    return rows


def test_empty_logger_dataframe_has_expected_schema() -> None:
    logger = HistoryLogger[list[Gene]]()

    df = logger.dataframe

    assert df.is_empty()
    assert df.schema == _expected_schema()


def test_str_representation_for_empty_and_populated_logger() -> None:
    weights = (1.0,)
    front = ParetoFront[list[Gene]]()
    front.insert(_make_individual([1.5, 2.5], weights, (4.0,)))

    logger = HistoryLogger[list[Gene]]()
    empty_text = str(logger)
    assert isinstance(empty_text, str)
    assert "generation" in empty_text
    assert "hall_of_fame" in empty_text

    logger.record(generation=1, source=front)
    populated_text = str(logger)
    assert isinstance(populated_text, str)
    assert "1" in populated_text
    assert "4.0" in populated_text


def test_record_single_generation_captures_ranks_fitness_and_genomes() -> None:
    weights = (1.0, -1.0)
    individual_a = _make_individual([0.1, 0.2, 0.3], weights, (10.0, 2.0))
    individual_b = _make_individual([0.4, 0.5, 0.6], weights, (8.0, 1.0))

    front = ParetoFront[list[Gene]]()
    front.update([individual_a, individual_b])

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=0, source=front)

    df = logger.dataframe
    assert df.schema == _expected_schema()
    assert df.get_column("generation").to_list() == [0]
    assert _extract_hof_rows(df) == [
        [
            {
                "rank": 1,
                "fitness": [10.0, 2.0],
                "genome": [0.1, 0.2, 0.3],
            },
            {
                "rank": 2,
                "fitness": [8.0, 1.0],
                "genome": [0.4, 0.5, 0.6],
            },
        ]
    ]


def test_record_multiple_generations_preserves_order_and_generation_numbers() -> (
    None
):
    weights = (1.0,)
    front = ParetoFront[list[Gene]]()
    logger = HistoryLogger[list[Gene]]()

    front.insert(_make_individual([1.0, 2.0], weights, (3.5,)))
    logger.record(generation=0, source=front)

    front.insert(_make_individual([3.0, 4.0], weights, (7.25,)))
    logger.record(generation=5, source=front)

    front.insert(_make_individual([5.0, 6.0], weights, (9.0,)))
    logger.record(generation=12, source=front)

    df = logger.dataframe
    assert df.schema == _expected_schema()
    assert df.get_column("generation").to_list() == [0, 5, 12]
    assert _extract_hof_rows(df) == [
        [{"rank": 1, "fitness": [3.5], "genome": [1.0, 2.0]}],
        [{"rank": 1, "fitness": [7.25], "genome": [3.0, 4.0]}],
        [{"rank": 1, "fitness": [9.0], "genome": [5.0, 6.0]}],
    ]


def test_record_duplicate_and_out_of_order_generations_appends_in_call_order() -> (
    None
):
    weights = (1.0,)
    individual_first = _make_individual([1.0], weights, (2.0,))
    individual_second = _make_individual([2.0], weights, (4.0,))
    stub_hall_of_fame = _StubHallOfFame([individual_first])

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=10, source=stub_hall_of_fame)

    stub_hall_of_fame.insert(individual_second)
    logger.record(generation=3, source=stub_hall_of_fame)
    logger.record(generation=3, source=stub_hall_of_fame)

    df = logger.dataframe
    assert df.get_column("generation").to_list() == [10, 3, 3]
    assert _extract_hof_rows(df) == [
        [{"rank": 1, "fitness": [2.0], "genome": [1.0]}],
        [
            {"rank": 1, "fitness": [2.0], "genome": [1.0]},
            {"rank": 2, "fitness": [4.0], "genome": [2.0]},
        ],
        [
            {"rank": 1, "fitness": [2.0], "genome": [1.0]},
            {"rank": 2, "fitness": [4.0], "genome": [2.0]},
        ],
    ]


def test_record_empty_hall_of_fame_logs_empty_list() -> None:
    front = ParetoFront[list[Gene]]()
    logger = HistoryLogger[list[Gene]]()

    logger.record(generation=1, source=front)

    df = logger.dataframe
    assert df.schema == _expected_schema()
    assert df.get_column("generation").to_list() == [1]
    assert _extract_hof_rows(df) == [[]]


def test_record_negative_and_zero_generations() -> None:
    weights = (1.0,)
    front = ParetoFront[list[Gene]]()
    front.insert(_make_individual([2.5], weights, (1.0,)))

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=-3, source=front)
    logger.record(generation=0, source=front)

    df = logger.dataframe
    assert df.get_column("generation").to_list() == [-3, 0]
    assert len(_extract_hof_rows(df)) == 2


def test_record_individual_with_empty_genome() -> None:
    weights = (1.0,)
    front = ParetoFront[list[Gene]]()
    front.insert(_make_individual([], weights, (4.0,)))

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=0, source=front)

    df = logger.dataframe
    assert df.schema == _expected_schema()
    assert _extract_hof_rows(df) == [
        [{"rank": 1, "fitness": [4.0], "genome": []}]
    ]


def test_record_individual_with_invalid_fitness_falls_back_to_empty_list() -> (
    None
):
    weights = (1.0, 1.0)
    unassessed = _make_individual([1.0, 2.0], weights, None)
    invalidated = _make_individual([3.0, 4.0], weights, (5.0, 6.0))
    invalidated.fitness.invalidate()
    valid = _make_individual([7.0, 8.0], weights, (9.0, 10.0))

    stub_hall_of_fame = _StubHallOfFame([unassessed, invalidated, valid])

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=2, source=stub_hall_of_fame)

    df = logger.dataframe
    assert df.schema == _expected_schema()
    assert _extract_hof_rows(df) == [
        [
            {"rank": 1, "fitness": [], "genome": [1.0, 2.0]},
            {"rank": 2, "fitness": [], "genome": [3.0, 4.0]},
            {"rank": 3, "fitness": [9.0, 10.0], "genome": [7.0, 8.0]},
        ]
    ]


def test_record_isolates_history_from_subsequent_mutations() -> None:
    weights = (1.0,)
    original_individual = _make_individual([1.0, 2.0, 3.0], weights, (5.0,))
    stub_hall_of_fame = _StubHallOfFame([original_individual])

    logger = HistoryLogger[list[Gene]]()
    logger.record(generation=0, source=stub_hall_of_fame)

    original_individual.genome[0] = 999.0
    original_individual.genome.append(888.0)
    original_individual.fitness.invalidate()
    stub_hall_of_fame.clear()

    df = logger.dataframe
    assert _extract_hof_rows(df) == [
        [{"rank": 1, "fitness": [5.0], "genome": [1.0, 2.0, 3.0]}]
    ]

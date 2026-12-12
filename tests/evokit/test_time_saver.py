from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
import pytest

from asian_asteroid_destroyers.evokit import TimeSaver

if TYPE_CHECKING:
    from pathlib import Path

_EXPECTED_SCHEMA: dict[str, pl.DataType] = {
    "generation": pl.Int64(),
    "training_time": pl.Float64(),
}


def _assert_expected_schema(df: pl.DataFrame) -> None:
    assert df.schema == _EXPECTED_SCHEMA


def test_empty_saver_has_expected_schema_and_str() -> None:
    saver = TimeSaver()
    df = saver.dataframe

    assert df.is_empty()
    assert df.height == 0
    _assert_expected_schema(df)
    assert isinstance(str(saver), str)
    assert len(str(saver)) > 0


@pytest.mark.parametrize(
    ("generation", "source"),
    [
        (0, 0.0),
        (1, 12.5),
        (42, 0.000125),
        (-3, 4.25),
        (10_000_000, 3600.75),
        (7, 5),
    ],
)
def test_record_single_entry_preserves_values_and_schema(
    generation: int,
    source: float,
) -> None:
    saver = TimeSaver()
    saver.record(generation, source)

    df = saver.dataframe
    _assert_expected_schema(df)
    assert df.height == 1
    assert df["generation"].to_list() == [generation]
    assert df["training_time"].to_list() == [pytest.approx(float(source))]


def test_record_preserves_insertion_order_and_flushes_buffered_rows() -> None:
    saver = TimeSaver(flush_interval=2)
    entries = [
        (0, 1.1),
        (1, 2.2),
        (2, 0.5),
    ]

    for generation, training_time in entries:
        saver.record(generation, training_time)

    df = saver.dataframe
    _assert_expected_schema(df)
    assert df.height == 3
    assert df["generation"].to_list() == [0, 1, 2]
    assert df["training_time"].to_list() == pytest.approx([1.1, 2.2, 0.5])


def test_record_handles_non_finite_and_negative_zero_floats() -> None:
    saver = TimeSaver()
    saver.record(0, -0.0)
    saver.record(1, float("inf"))
    saver.record(2, float("-inf"))
    saver.record(3, float("nan"))

    df = saver.dataframe
    _assert_expected_schema(df)
    assert df.height == 4
    assert df["generation"].to_list() == [0, 1, 2, 3]

    times: list[float] = df["training_time"].to_list()
    assert times[0] == 0.0
    assert math.copysign(1.0, times[0]) == -1.0
    assert math.isinf(times[1]) and times[1] > 0
    assert math.isinf(times[2]) and times[2] < 0
    assert math.isnan(times[3])


def test_hydrate_replaces_prior_records_and_allows_subsequent_recording() -> (
    None
):
    saver = TimeSaver()
    saver.record(0, 99.0)

    hydrated_df = pl.DataFrame(
        {
            "generation": pl.Series([10, 11], dtype=pl.Int64),
            "training_time": pl.Series([1.5, 2.5], dtype=pl.Float64),
        }
    )
    saver.hydrate(hydrated_df)
    saver.record(12, 3.5)

    result = saver.dataframe
    _assert_expected_schema(result)
    assert result.height == 3
    assert result["generation"].to_list() == [10, 11, 12]
    assert result["training_time"].to_list() == pytest.approx([1.5, 2.5, 3.5])


def test_save_parquet_round_trip(tmp_path: Path) -> None:
    saver = TimeSaver()
    saver.record(0, 0.25)
    saver.record(1, 1.75)

    target_path = tmp_path / "training_times.parquet"
    saver.save_parquet(str(target_path))

    assert target_path.exists()
    reloaded = pl.read_parquet(
        target_path,  # type: ignore[bad-argument-type]
    )
    _assert_expected_schema(reloaded)
    assert reloaded.height == 2
    assert reloaded["generation"].to_list() == [0, 1]
    assert reloaded["training_time"].to_list() == pytest.approx([0.25, 1.75])

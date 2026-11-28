from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest
from polars.exceptions import ComputeError, SchemaError, ShapeError
from polars.testing import assert_frame_equal

from asian_asteroid_destroyers.evokit import TimeSaver

if TYPE_CHECKING:
    from pathlib import Path


def test_empty_instance_has_expected_schema_and_zero_rows() -> None:
    saver = TimeSaver()
    df = saver.dataframe

    assert df.height == 0
    assert df.schema == {"generation": pl.Int64, "training_time": pl.Float64}


def test_record_and_dataframe_preserves_values_and_order() -> None:
    saver = TimeSaver(flush_interval=10)
    saver.record(0, 1.25)
    saver.record(1, 2.5)
    saver.record(2, 3.75)

    expected = pl.DataFrame(
        {
            "generation": pl.Series([0, 1, 2], dtype=pl.Int64),
            "training_time": pl.Series([1.25, 2.5, 3.75], dtype=pl.Float64),
        }
    )
    assert_frame_equal(saver.dataframe, expected)  # type: ignore[arg-type]


def test_int_training_time_coerces_to_float64() -> None:
    saver = TimeSaver()
    saver.record(1, 5)

    df = saver.dataframe
    assert df.schema == {"generation": pl.Int64, "training_time": pl.Float64}
    assert df["training_time"].to_list() == [5.0]


def test_flush_interval_of_one() -> None:
    saver = TimeSaver(flush_interval=1)
    saver.record(0, 1.0)
    saver.record(1, 2.0)

    expected = pl.DataFrame(
        {
            "generation": pl.Series([0, 1], dtype=pl.Int64),
            "training_time": pl.Series([1.0, 2.0], dtype=pl.Float64),
        }
    )
    assert_frame_equal(saver.dataframe, expected)  # type: ignore[arg-type]


def test_recording_across_multiple_flush_intervals() -> None:
    saver = TimeSaver(flush_interval=3)

    for step in range(8):
        saver.record(step, float(step) * 0.5)

    df = saver.dataframe
    assert df.height == 8
    assert df["generation"].to_list() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert df["training_time"].to_list() == [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        3.5,
    ]


@pytest.mark.parametrize("flush_interval", [0, -1, -10])
def test_non_positive_flush_interval_records_and_reads_cleanly(
    flush_interval: int,
) -> None:
    saver = TimeSaver(flush_interval=flush_interval)
    saver.record(0, 1.5)
    saver.record(1, 2.5)
    saver.record(2, 3.5)

    expected = pl.DataFrame(
        {
            "generation": pl.Series([0, 1, 2], dtype=pl.Int64),
            "training_time": pl.Series([1.5, 2.5, 3.5], dtype=pl.Float64),
        }
    )
    assert_frame_equal(saver.dataframe, expected)  # type: ignore[arg-type]


def test_save_parquet_with_path_and_str(tmp_path: Path) -> None:
    saver = TimeSaver(flush_interval=2)
    saver.record(10, 4.2)
    saver.record(11, 5.1)
    saver.record(12, 6.0)

    path_target = tmp_path / "metrics_path.parquet"
    saver.save_parquet(path_target)
    assert path_target.is_file()
    assert_frame_equal(
        pl.read_parquet(path_target),  # type: ignore[arg-type]
        saver.dataframe,  # type: ignore[arg-type]
    )

    str_target = tmp_path / "metrics_str.parquet"
    saver.save_parquet(str(str_target))
    assert str_target.is_file()
    assert_frame_equal(
        pl.read_parquet(str_target),  # type: ignore[arg-type]
        saver.dataframe,  # type: ignore[arg-type]
    )


def test_save_parquet_missing_parent_directory_raises(tmp_path: Path) -> None:
    saver = TimeSaver()
    saver.record(0, 1.0)

    missing_target = tmp_path / "nonexistent_dir" / "metrics.parquet"
    with pytest.raises(FileNotFoundError):
        saver.save_parquet(missing_target)


def test_hydrate_replaces_existing_data_and_allows_further_recording() -> None:
    saver = TimeSaver(flush_interval=5)
    saver.record(0, 9.9)
    saver.record(1, 8.8)

    hydrated_df = pl.DataFrame(
        {
            "generation": pl.Series([10, 11], dtype=pl.Int64),
            "training_time": pl.Series([1.0, 2.0], dtype=pl.Float64),
        }
    )
    saver.hydrate(hydrated_df)
    saver.record(12, 3.0)

    expected = pl.DataFrame(
        {
            "generation": pl.Series([10, 11, 12], dtype=pl.Int64),
            "training_time": pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
        }
    )
    assert_frame_equal(saver.dataframe, expected)  # type: ignore[arg-type]


def test_hydrate_with_empty_dataframe() -> None:
    saver = TimeSaver(flush_interval=2)
    saver.record(0, 1.5)
    saver.record(1, 2.5)

    empty_df = pl.DataFrame(
        schema={"generation": pl.Int64(), "training_time": pl.Float64()}
    )
    saver.hydrate(empty_df)

    df = saver.dataframe
    assert df.height == 0
    assert df.schema == {"generation": pl.Int64, "training_time": pl.Float64}


def test_hydrate_then_save_parquet(tmp_path: Path) -> None:
    saver = TimeSaver()
    hydrated_df = pl.DataFrame(
        {
            "generation": pl.Series([3, 4], dtype=pl.Int64),
            "training_time": pl.Series([7.5, 8.5], dtype=pl.Float64),
        }
    )
    saver.hydrate(hydrated_df)
    saver.record(5, 9.5)

    target = tmp_path / "hydrated.parquet"
    saver.save_parquet(target)

    assert_frame_equal(
        pl.read_parquet(target),  # type: ignore[arg-type]
        saver.dataframe,  # type: ignore[arg-type]
    )


def test_hydrate_mismatched_schema_raises_on_dataframe_access() -> None:
    saver = TimeSaver()
    mismatched_df = pl.DataFrame(
        {
            "generation": pl.Series(["0", "1"], dtype=pl.String),
            "training_time": pl.Series(["fast", "slow"], dtype=pl.String),
        }
    )
    saver.hydrate(mismatched_df)
    saver.record(2, 1.5)

    with pytest.raises((ComputeError, SchemaError)):
        _ = saver.dataframe


def test_hydrate_missing_column_raises_on_dataframe_access() -> None:
    saver = TimeSaver()
    incomplete_df = pl.DataFrame(
        {"generation": pl.Series([0, 1], dtype=pl.Int64)}
    )
    saver.hydrate(incomplete_df)
    saver.record(2, 1.5)

    with pytest.raises(ShapeError):
        _ = saver.dataframe


def test_hydrate_mismatched_schema_and_record_raises_on_dataframe_access() -> (
    None
):
    saver = TimeSaver()
    mismatched_df = pl.DataFrame(
        {
            "generation": pl.Series([0], dtype=pl.Int64),
            "training_time": pl.Series(["1.5"], dtype=pl.String),
        }
    )
    saver.hydrate(mismatched_df)
    saver.record(1, 2.5)

    with pytest.raises((ComputeError, SchemaError)):
        _ = saver.dataframe


def test_str_reflects_recorded_data() -> None:
    saver = TimeSaver()
    saver.record(42, 12.34)

    output = str(saver)
    assert "42" in output
    assert "12.34" in output

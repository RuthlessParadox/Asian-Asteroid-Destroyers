from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from typing_extensions import override

from asian_asteroid_destroyers.evokit import Recorder

if TYPE_CHECKING:
    from pathlib import Path


class _SampleRow(TypedDict):
    generation: int
    metric: float
    label: str | None


class _DummyRecorder(Recorder[tuple[float, str | None], _SampleRow]):
    @override
    def record(
        self,
        generation: int,
        source: tuple[float, str | None],
    ) -> None:
        metric, label = source
        self._append_row(
            {
                "generation": generation,
                "metric": metric,
                "label": label,
            }
        )

    @classmethod
    @override
    def _expected_schema(cls) -> dict[str, pl.DataType]:
        return {
            "generation": pl.Int64(),
            "metric": pl.Float64(),
            "label": pl.String(),
        }


def _expected_schema_obj() -> pl.Schema:
    return pl.Schema(
        {
            "generation": pl.Int64(),
            "metric": pl.Float64(),
            "label": pl.String(),
        }
    )


def test_init_accepts_default_and_positive_flush_intervals() -> None:
    default_recorder = _DummyRecorder()
    single_step_recorder = _DummyRecorder(flush_interval=1)
    custom_recorder = _DummyRecorder(flush_interval=25)

    assert default_recorder.dataframe.is_empty()
    assert single_step_recorder.dataframe.is_empty()
    assert custom_recorder.dataframe.is_empty()


@pytest.mark.parametrize("invalid_interval", [0, -1, -100])
def test_init_rejects_non_positive_flush_interval(
    invalid_interval: int,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"'flush_interval' must be a positive integer",
    ):
        _ = _DummyRecorder(flush_interval=invalid_interval)


def test_empty_dataframe_has_expected_schema() -> None:
    recorder = _DummyRecorder()

    df = recorder.dataframe

    assert df.is_empty()
    assert df.schema == _expected_schema_obj()


@pytest.mark.parametrize(
    ("flush_interval", "num_records"),
    [
        (1, 1),
        (1, 5),
        (5, 1),
        (5, 4),
        (5, 5),
        (5, 6),
        (3, 10),
    ],
)
def test_record_and_dataframe_across_flush_boundaries(
    flush_interval: int,
    num_records: int,
) -> None:
    recorder = _DummyRecorder(flush_interval=flush_interval)

    for generation in range(num_records):
        label = f"generation-{generation}" if generation % 2 == 0 else None
        recorder.record(generation, (float(generation) * 0.5, label))

    expected = pl.DataFrame(
        {
            "generation": list(range(num_records)),
            "metric": [float(gen) * 0.5 for gen in range(num_records)],
            "label": [
                f"generation-{generation}" if generation % 2 == 0 else None
                for generation in range(num_records)
            ],
        },
        schema=_expected_schema_obj(),
    )

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )
    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )


def test_empty_string_and_none_preserved_across_record_and_parquet(
    tmp_path: Path,
) -> None:
    recorder = _DummyRecorder(flush_interval=2)
    recorder.record(0, (1.0, ""))
    recorder.record(1, (2.0, None))
    recorder.record(2, (3.0, "non-empty"))

    expected = pl.DataFrame(
        {
            "generation": [0, 1, 2],
            "metric": [1.0, 2.0, 3.0],
            "label": ["", None, "non-empty"],
        },
        schema=_expected_schema_obj(),
    )

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )

    parquet_path = tmp_path / "strings_and_nulls.parquet"
    recorder.save_parquet(parquet_path)
    assert_frame_equal(
        pl.read_parquet(parquet_path),  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )


def test_save_parquet_round_trip_with_path_and_str(tmp_path: Path) -> None:
    recorder = _DummyRecorder(flush_interval=2)
    recorder.record(0, (1.25, "alpha"))
    recorder.record(1, (2.5, None))
    recorder.record(2, (3.75, "gamma"))

    path_target = tmp_path / "via_path.parquet"
    str_target = str(tmp_path / "via_str.parquet")

    recorder.save_parquet(path_target)
    recorder.save_parquet(str_target)

    expected = recorder.dataframe
    assert_frame_equal(
        pl.read_parquet(path_target),  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )
    assert_frame_equal(
        pl.read_parquet(str_target),  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )


def test_save_parquet_when_empty_preserves_schema(tmp_path: Path) -> None:
    recorder = _DummyRecorder()
    output_path = tmp_path / "empty.parquet"

    recorder.save_parquet(output_path)

    loaded = pl.read_parquet(output_path)  # type: ignore[bad-argument-type]
    assert loaded.is_empty()
    assert loaded.schema == _expected_schema_obj()


def test_hydrate_replaces_existing_and_unflushed_data() -> None:
    recorder = _DummyRecorder(flush_interval=2)
    recorder.record(0, (10.0, "old-0"))
    recorder.record(1, (20.0, "old-1"))
    recorder.record(2, (30.0, "old-unflushed"))

    hydrated = pl.DataFrame(
        {
            "generation": [5, 6],
            "metric": [0.1, 0.2],
            "label": ["hydrated-5", None],
        },
        schema=_expected_schema_obj(),
    )

    recorder.hydrate(hydrated)

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        hydrated,  # type: ignore[bad-argument-type]
    )


def test_hydrate_with_empty_dataframe_clears_recorded_data() -> None:
    recorder = _DummyRecorder(flush_interval=2)
    recorder.record(0, (1.0, "a"))
    recorder.record(1, (2.0, "b"))
    recorder.record(2, (3.0, "c"))

    empty_hydrated = pl.DataFrame(schema=_expected_schema_obj())
    recorder.hydrate(empty_hydrated)

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        empty_hydrated,  # type: ignore[bad-argument-type]
    )


def test_record_after_hydrate_appends_to_hydrated_rows() -> None:
    recorder = _DummyRecorder(flush_interval=2)
    hydrated = pl.DataFrame(
        {
            "generation": [0, 1],
            "metric": [1.0, 2.0],
            "label": ["init-0", "init-1"],
        },
        schema=_expected_schema_obj(),
    )

    recorder.hydrate(hydrated)
    recorder.record(2, (3.0, "post-2"))
    recorder.record(3, (4.0, None))
    recorder.record(4, (5.0, "post-4"))

    expected = pl.DataFrame(
        {
            "generation": [0, 1, 2, 3, 4],
            "metric": [1.0, 2.0, 3.0, 4.0, 5.0],
            "label": ["init-0", "init-1", "post-2", None, "post-4"],
        },
        schema=_expected_schema_obj(),
    )

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )


def test_repeated_hydrate_and_record_cycles_reset_state_cleanly() -> None:
    recorder = _DummyRecorder(flush_interval=2)

    first_hydrate = pl.DataFrame(
        {
            "generation": [10],
            "metric": [1.5],
            "label": ["first-10"],
        },
        schema=_expected_schema_obj(),
    )
    recorder.hydrate(first_hydrate)
    recorder.record(11, (2.5, "after-first-11"))
    recorder.record(12, (3.5, "after-first-12"))

    second_hydrate = pl.DataFrame(
        {
            "generation": [20, 21],
            "metric": [4.5, 5.5],
            "label": ["second-20", None],
        },
        schema=_expected_schema_obj(),
    )
    recorder.hydrate(second_hydrate)
    recorder.record(22, (6.5, "after-second-22"))

    expected = pl.DataFrame(
        {
            "generation": [20, 21, 22],
            "metric": [4.5, 5.5, 6.5],
            "label": ["second-20", None, "after-second-22"],
        },
        schema=_expected_schema_obj(),
    )

    assert_frame_equal(
        recorder.dataframe,  # type: ignore[bad-argument-type]
        expected,  # type: ignore[bad-argument-type]
    )


def test_str_matches_dataframe_string_representation() -> None:
    recorder = _DummyRecorder(flush_interval=2)
    assert str(recorder) == str(recorder.dataframe)

    recorder.record(0, (1.5, "first"))
    assert str(recorder) == str(recorder.dataframe)

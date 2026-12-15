from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from asian_asteroid_destroyers.telemetry import (
    NumericSeries,
    ParquetLazySeriesReader,
    SeriesColumnSpec,
)

if TYPE_CHECKING:
    from pathlib import Path

    from asian_asteroid_destroyers.telemetry import LazySeriesReader

_READER: LazySeriesReader = ParquetLazySeriesReader()


class _CustomPath:
    __slots__: tuple[str, ...] = ("_target",)
    _target: Path

    def __init__(self, target: Path) -> None:
        self._target = target

    def __fspath__(self) -> str:
        return os.fspath(self._target)


def _write_parquet(
    path: Path,
    columns: dict[str, pl.Series | list[object]],
) -> Path:
    frame = pl.DataFrame(columns)
    frame.write_parquet(path)  # type: ignore[PyTypeChecker]
    return path


def test_series_column_spec_required_columns_returns_step_then_value() -> None:
    spec = SeriesColumnSpec(
        step_column="generation",
        value_column="best_fitness",
    )

    assert spec.required_columns() == ("generation", "best_fitness")


def test_scan_series_returns_uncollected_lazy_frame_with_expected_schema(
    tmp_path: Path,
) -> None:
    parquet_path = _write_parquet(
        tmp_path / "metrics.parquet",
        {
            "generation": pl.Series("generation", [2, 0, 1], dtype=pl.Int32),
            "best_fitness": pl.Series(
                "best_fitness", [15.5, 5.0, 10.25], dtype=pl.Float32
            ),
            "ignored": ["a", "b", "c"],
        },
    )
    spec = SeriesColumnSpec(
        step_column="generation",
        value_column="best_fitness",
    )

    lazy_frame = _READER.scan_series(parquet_path, spec)

    assert isinstance(lazy_frame, pl.LazyFrame)
    assert lazy_frame.collect_schema() == pl.Schema(
        {"step": pl.Int64, "value": pl.Float64}
    )

    collected = lazy_frame.collect()  # type: ignore[PyTypeChecker]
    assert collected["step"].to_list() == [0, 1, 2]
    assert collected["value"].to_list() == pytest.approx([5.0, 10.25, 15.5])


@pytest.mark.parametrize(
    "source_kind",
    ["path", "str", "custom_pathlike"],
)
def test_load_series_supports_pathlike_and_string_sources(
    tmp_path: Path,
    source_kind: str,
) -> None:
    parquet_path = _write_parquet(
        tmp_path / "telemetry.parquet",
        {
            "step_index": [3, 1, 2],
            "score": [30.0, 10.0, 20.0],
        },
    )
    spec = SeriesColumnSpec(step_column="step_index", value_column="score")

    source: str | os.PathLike[str]
    if source_kind == "path":
        source = parquet_path
    elif source_kind == "str":
        source = str(parquet_path)
    else:
        source = _CustomPath(parquet_path)

    series = _READER.load_series(source, spec)

    assert isinstance(series, NumericSeries)
    assert series.steps.dtype == np.int64
    assert series.values.dtype == np.float64
    np.testing.assert_array_equal(
        series.steps,
        np.array([1, 2, 3], dtype=np.int64),
    )
    np.testing.assert_allclose(
        series.values,
        np.array([10.0, 20.0, 30.0], dtype=np.float64),
    )


def test_load_series_casts_compatible_numeric_dtypes(tmp_path: Path) -> None:
    parquet_path = _write_parquet(
        tmp_path / "dtypes.parquet",
        {
            "generation": pl.Series("generation", [10, 20], dtype=pl.UInt16),
            "count": pl.Series("count", [4, 9], dtype=pl.Int32),
        },
    )
    spec = SeriesColumnSpec(step_column="generation", value_column="count")

    series = _READER.load_series(parquet_path, spec)

    assert series.steps.dtype == np.int64
    assert series.values.dtype == np.float64
    np.testing.assert_array_equal(
        series.steps,
        np.array([10, 20], dtype=np.int64),
    )
    np.testing.assert_allclose(
        series.values,
        np.array([4.0, 9.0], dtype=np.float64),
    )


def test_load_series_filters_nulls_and_non_finite_values(
    tmp_path: Path,
) -> None:
    parquet_path = _write_parquet(
        tmp_path / "dirty.parquet",
        {
            "step": pl.Series(
                "step",
                [None, 1, 2, 3, 4, 5, 6],
                dtype=pl.Int64,
            ),
            "value": pl.Series(
                "value",
                [
                    1.0,
                    None,
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    -2.5,
                    0.0,
                ],
                dtype=pl.Float64,
            ),
        },
    )
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    series = _READER.load_series(parquet_path, spec)

    np.testing.assert_array_equal(
        series.steps,
        np.array([5, 6], dtype=np.int64),
    )
    np.testing.assert_allclose(
        series.values,
        np.array([-2.5, 0.0], dtype=np.float64),
    )


def test_load_series_preserves_boundary_values_and_duplicate_steps(
    tmp_path: Path,
) -> None:
    min_int64 = -(2**63)
    max_int64 = 2**63 - 1
    parquet_path = _write_parquet(
        tmp_path / "boundaries.parquet",
        {
            "step": pl.Series(
                "step",
                [max_int64, 5, min_int64, 5, -1, 0],
                dtype=pl.Int64,
            ),
            "value": pl.Series(
                "value",
                [1e308, 20.0, -1e308, 10.0, -0.0, 0.0],
                dtype=pl.Float64,
            ),
        },
    )
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    series = _READER.load_series(parquet_path, spec)

    np.testing.assert_array_equal(
        series.steps,
        np.array([min_int64, -1, 0, 5, 5, max_int64], dtype=np.int64),
    )
    assert series.values[0] == -1e308
    assert series.values[1] == 0.0
    assert series.values[2] == 0.0
    assert sorted(
        series.values[3:5].tolist()  # pyright: ignore[reportAny]
    ) == [10.0, 20.0]
    assert series.values[5] == 1e308


def test_missing_file_raises_file_not_found_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.parquet"
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        _ = _READER.scan_series(missing_path, spec)

    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        _ = _READER.load_series(str(missing_path), spec)


def test_directory_path_raises_file_not_found_error(tmp_path: Path) -> None:
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        _ = _READER.scan_series(tmp_path, spec)

    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        _ = _READER.load_series(tmp_path, spec)


def test_corrupt_or_non_parquet_file_raises_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.parquet"
    _ = corrupt_path.write_bytes(b"not a valid parquet file")
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    with pytest.raises(Exception):
        _ = _READER.scan_series(corrupt_path, spec)

    with pytest.raises(Exception):
        _ = _READER.load_series(corrupt_path, spec)


@pytest.mark.parametrize(
    ("spec", "expected_missing"),
    [
        (
            SeriesColumnSpec(step_column="missing_step", value_column="value"),
            "missing_step",
        ),
        (
            SeriesColumnSpec(step_column="step", value_column="missing_value"),
            "missing_value",
        ),
        (
            SeriesColumnSpec(step_column="bad_step", value_column="bad_value"),
            "bad_step",
        ),
    ],
)
def test_missing_required_columns_raises_value_error(
    tmp_path: Path,
    spec: SeriesColumnSpec,
    expected_missing: str,
) -> None:
    parquet_path = _write_parquet(
        tmp_path / "partial_schema.parquet",
        {
            "step": [1, 2],
            "value": [3.0, 4.0],
        },
    )

    with pytest.raises(ValueError, match=expected_missing):
        _ = _READER.scan_series(parquet_path, spec)

    with pytest.raises(ValueError, match=expected_missing):
        _ = _READER.load_series(parquet_path, spec)


def test_empty_parquet_file_raises_value_error_on_load(tmp_path: Path) -> None:
    parquet_path = _write_parquet(
        tmp_path / "empty.parquet",
        {
            "step": pl.Series("step", [], dtype=pl.Int64),
            "value": pl.Series("value", [], dtype=pl.Float64),
        },
    )
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    scanned = _READER.scan_series(  # type: ignore[PyTypeChecker]
        parquet_path,
        spec,
    ).collect()
    assert scanned.is_empty()

    with pytest.raises(
        ValueError,
        match="produced no valid non-null, finite rows",
    ):
        _ = _READER.load_series(parquet_path, spec)


def test_all_filtered_rows_raises_value_error_on_load(tmp_path: Path) -> None:
    parquet_path = _write_parquet(
        tmp_path / "all_invalid.parquet",
        {
            "step": pl.Series("step", [None, 1, 2, 3], dtype=pl.Int64),
            "value": pl.Series(
                "value",
                [1.0, None, float("nan"), float("inf")],
                dtype=pl.Float64,
            ),
        },
    )
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    scanned = _READER.scan_series(  # type: ignore[PyTypeChecker]
        parquet_path,
        spec,
    ).collect()
    assert scanned.is_empty()

    with pytest.raises(
        ValueError,
        match="produced no valid non-null, finite rows",
    ):
        _ = _READER.load_series(parquet_path, spec)


@pytest.mark.parametrize(
    ("step_values", "value_values"),
    [
        (["not_an_int", "also_bad"], [1.0, 2.0]),
        ([1, 2], ["not_a_float", "also_bad"]),
    ],
)
def test_non_castable_column_values_fail_on_collection(
    tmp_path: Path,
    step_values: list[object],
    value_values: list[object],
) -> None:
    parquet_path = _write_parquet(
        tmp_path / "invalid_types.parquet",
        {
            "step": step_values,
            "value": value_values,
        },
    )
    spec = SeriesColumnSpec(step_column="step", value_column="value")

    with pytest.raises(Exception):
        _ = _READER.load_series(parquet_path, spec)

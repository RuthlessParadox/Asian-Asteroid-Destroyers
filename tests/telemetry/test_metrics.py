import math

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.telemetry import (
    NumericSeries,
    PolarsSummaryExtractor,
    SeriesSummary,
)


def _make_series(
    values: list[float],
    steps: list[int] | None = None,
) -> NumericSeries:
    value_array = np.asarray(values, dtype=np.float64)
    if steps is None:
        step_array = np.arange(
            value_array.size,
            dtype=np.int64,
        )
    else:
        step_array = np.asarray(steps, dtype=np.int64)
    return NumericSeries(steps=step_array, values=value_array)


def _make_lazy_values(values: list[float | None]) -> pl.LazyFrame:
    return pl.LazyFrame({"value": pl.Series(values, dtype=pl.Float64)})


def test_extract_from_series_known_values() -> None:
    series = _make_series([2.0, -4.0, 6.0, 8.0])

    summary = PolarsSummaryExtractor.extract_from_series(series)

    assert isinstance(summary, SeriesSummary)
    assert type(summary.count) is int
    assert type(summary.mean) is float
    assert type(summary.min_value) is float
    assert type(summary.max_value) is float
    assert type(summary.std_value) is float

    assert summary.count == 4
    assert summary.mean == pytest.approx(3.0)
    assert summary.min_value == pytest.approx(-4.0)
    assert summary.max_value == pytest.approx(8.0)
    assert summary.std_value == pytest.approx(math.sqrt(28.0))


def test_extract_lazy_schema_and_types() -> None:
    lazy_in = _make_lazy_values([1.0, 2.0, 3.0])

    lazy_out = PolarsSummaryExtractor.extract_lazy(lazy_in)

    assert isinstance(lazy_out, pl.LazyFrame)
    schema = lazy_out.collect_schema()
    assert schema.names() == [
        "count",
        "mean",
        "min_value",
        "max_value",
        "std_value",
    ]
    assert schema["count"] == pl.Int64
    assert schema["mean"] == pl.Float64
    assert schema["min_value"] == pl.Float64
    assert schema["max_value"] == pl.Float64
    assert schema["std_value"] == pl.Float64


def test_collect_summary_matches_extract_from_series() -> None:
    raw_values = [10.5, 20.0, 15.25, 19.75]
    series = _make_series(raw_values)
    lazy_in = _make_lazy_values(list(raw_values))

    from_series = PolarsSummaryExtractor.extract_from_series(series)
    from_lazy = PolarsSummaryExtractor.collect_summary(lazy_in)

    assert from_lazy.count == from_series.count
    assert from_lazy.mean == pytest.approx(from_series.mean)
    assert from_lazy.min_value == pytest.approx(from_series.min_value)
    assert from_lazy.max_value == pytest.approx(from_series.max_value)
    assert from_lazy.std_value == pytest.approx(from_series.std_value)


def test_single_element_series_has_zero_std() -> None:
    series = _make_series([42.5], steps=[7])
    lazy_in = _make_lazy_values([42.5])

    series_summary = PolarsSummaryExtractor.extract_from_series(series)
    lazy_summary = PolarsSummaryExtractor.collect_summary(lazy_in)

    for summary in (series_summary, lazy_summary):
        assert summary.count == 1
        assert summary.mean == pytest.approx(42.5)
        assert summary.min_value == pytest.approx(42.5)
        assert summary.max_value == pytest.approx(42.5)
        assert summary.std_value == 0.0


def test_constant_series_has_zero_std() -> None:
    series = _make_series([3.14, 3.14, 3.14, 3.14])
    lazy_in = _make_lazy_values([3.14, 3.14, 3.14, 3.14])

    series_summary = PolarsSummaryExtractor.extract_from_series(series)
    lazy_summary = PolarsSummaryExtractor.collect_summary(lazy_in)

    for summary in (series_summary, lazy_summary):
        assert summary.count == 4
        assert summary.mean == pytest.approx(3.14)
        assert summary.min_value == pytest.approx(3.14)
        assert summary.max_value == pytest.approx(3.14)
        assert summary.std_value == pytest.approx(0.0, abs=1e-15)


def test_empty_series_raises_value_error() -> None:
    empty_series = _make_series([], steps=[])
    empty_lazy = _make_lazy_values([])

    with pytest.raises(ValueError, match="empty series"):
        _ = PolarsSummaryExtractor.extract_from_series(empty_series)

    with pytest.raises(ValueError, match="empty lazy series"):
        _ = PolarsSummaryExtractor.collect_summary(empty_lazy)


def test_all_null_lazy_series_raises_value_error() -> None:
    all_null_lazy = _make_lazy_values([None, None, None])

    with pytest.raises(ValueError, match="null values"):
        _ = PolarsSummaryExtractor.collect_summary(all_null_lazy)


def test_unsorted_steps_do_not_affect_summary() -> None:
    ordered = _make_series([1.0, 3.0, 5.0, 7.0], steps=[0, 1, 2, 3])
    shuffled = _make_series([1.0, 3.0, 5.0, 7.0], steps=[30, 5, 100, 1])

    ordered_summary = PolarsSummaryExtractor.extract_from_series(ordered)
    shuffled_summary = PolarsSummaryExtractor.extract_from_series(shuffled)

    assert shuffled_summary == ordered_summary


def test_nan_passes_through_without_filtering() -> None:
    series = _make_series([1.0, math.nan, 3.0])
    lazy_in = _make_lazy_values([1.0, math.nan, 3.0])

    series_summary = PolarsSummaryExtractor.extract_from_series(series)
    lazy_summary = PolarsSummaryExtractor.collect_summary(lazy_in)

    assert series_summary.count == 3
    assert math.isnan(series_summary.mean)
    assert math.isnan(series_summary.min_value)
    assert math.isnan(series_summary.max_value)
    assert math.isnan(series_summary.std_value)

    assert lazy_summary.count == 3
    assert math.isnan(lazy_summary.mean)
    assert lazy_summary.min_value == pytest.approx(1.0)
    assert lazy_summary.max_value == pytest.approx(3.0)
    assert math.isnan(lazy_summary.std_value)


@pytest.mark.parametrize(
    ("values", "expected_min", "expected_max"),
    [
        ([1.0, math.inf], 1.0, math.inf),
        ([1.0, -math.inf], -math.inf, 1.0),
    ],
)
def test_inf_passes_through_without_filtering(
    values: list[float],
    expected_min: float,
    expected_max: float,
) -> None:
    series = _make_series(values)
    lazy_in = _make_lazy_values(list(values))

    with pytest.warns(
        RuntimeWarning,
        match="invalid value encountered in subtract",
    ):
        series_summary = PolarsSummaryExtractor.extract_from_series(series)
    lazy_summary = PolarsSummaryExtractor.collect_summary(lazy_in)

    assert series_summary.min_value == expected_min
    assert series_summary.max_value == expected_max
    assert lazy_summary.min_value == expected_min
    assert lazy_summary.max_value == expected_max


@given(
    st.lists(
        st.floats(
            min_value=-1e6,
            max_value=1e6,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=50,
    )
)
@settings(max_examples=50)
def test_extractor_parity_across_finite_series(values: list[float]) -> None:
    series = _make_series(values)
    lazy_in = _make_lazy_values(list(values))

    from_series = PolarsSummaryExtractor.extract_from_series(series)
    from_lazy = PolarsSummaryExtractor.collect_summary(lazy_in)

    assert from_lazy.count == from_series.count
    assert from_lazy.mean == pytest.approx(
        from_series.mean, rel=1e-6, abs=1e-9
    )
    assert from_lazy.min_value == pytest.approx(
        from_series.min_value,
        rel=1e-6,
        abs=1e-9,
    )
    assert from_lazy.max_value == pytest.approx(
        from_series.max_value,
        rel=1e-6,
        abs=1e-9,
    )
    assert from_lazy.std_value == pytest.approx(
        from_series.std_value,
        rel=1e-6,
        abs=1e-9,
    )

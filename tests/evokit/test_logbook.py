from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
import pytest

from asian_asteroid_destroyers.evokit import Logbook

if TYPE_CHECKING:
    from asian_asteroid_destroyers.evokit import StatRow

_DEFAULT_STAT_KEYS = (
    "objective_0_mean",
    "objective_0_median",
    "objective_0_min",
    "objective_0_max",
    "objective_0_std",
)


def _make_default_row(base: float = 1.0) -> StatRow:
    return {
        "objective_0_mean": base,
        "objective_0_median": base + 0.5,
        "objective_0_min": base - 1.0,
        "objective_0_max": base + 2.0,
        "objective_0_std": 0.25,
    }


def test_init_default_schema() -> None:
    logbook = Logbook()
    df = logbook.dataframe

    assert df.height == 0
    assert df.schema == {
        "generation": pl.Int64(),
        "objective_0_mean": pl.Float64(),
        "objective_0_median": pl.Float64(),
        "objective_0_min": pl.Float64(),
        "objective_0_max": pl.Float64(),
        "objective_0_std": pl.Float64(),
    }


def test_init_custom_schema_prepends_generation_when_omitted() -> None:
    logbook = Logbook(
        schema={
            "best_fitness": pl.Float64(),
            "feasible": pl.Boolean(),
        }
    )
    df = logbook.dataframe

    assert df.height == 0
    assert df.columns == ["generation", "best_fitness", "feasible"]
    assert df.schema == {
        "generation": pl.Int64(),
        "best_fitness": pl.Float64(),
        "feasible": pl.Boolean(),
    }


def test_init_custom_schema_preserves_explicit_generation_dtype_and_order() -> (
    None
):
    logbook = Logbook(
        schema={
            "score": pl.Float64(),
            "generation": pl.Int32(),
        }
    )
    df = logbook.dataframe

    assert df.columns == ["score", "generation"]
    assert df.schema["generation"] == pl.Int32()
    assert df.schema["score"] == pl.Float64()


def test_init_empty_custom_schema_keeps_generation_column() -> None:
    logbook = Logbook(schema={})
    df = logbook.dataframe

    assert df.height == 0
    assert df.schema == {"generation": pl.Int64()}


def test_record_default_schema_and_order_preservation() -> None:
    logbook = Logbook()
    logbook.record(5, _make_default_row(5.0))
    logbook.record(1, _make_default_row(1.0))
    logbook.record(5, _make_default_row(9.0))

    df = logbook.dataframe
    assert df.height == 3
    assert df["generation"].to_list() == [5, 1, 5]
    assert df["objective_0_mean"].to_list() == [5.0, 1.0, 9.0]


def test_record_custom_schema_and_stat_scalar_types() -> None:
    logbook = Logbook(
        schema={
            "generation": pl.Int64(),
            "evaluations": pl.Int64(),
            "best": pl.Float64(),
            "converged": pl.Boolean(),
        }
    )
    row = {
        "evaluations": 250,
        "best": -3.5,
        "converged": True,
    }
    logbook.record(0, row)

    df = logbook.dataframe
    assert df.to_dicts() == [
        {
            "generation": 0,
            "evaluations": 250,
            "best": -3.5,
            "converged": True,
        }
    ]


def test_record_generation_only_schema_accepts_empty_source() -> None:
    logbook = Logbook(schema={})
    logbook.record(0, {})
    logbook.record(1, {})

    df = logbook.dataframe
    assert df.columns == ["generation"]
    assert df["generation"].to_list() == [0, 1]


def test_record_non_finite_float_values_in_float64_column() -> None:
    logbook = Logbook(schema={"metric": pl.Float64()})
    logbook.record(0, {"metric": float("nan")})
    logbook.record(1, {"metric": float("inf")})
    logbook.record(2, {"metric": float("-inf")})

    values: list[float] = logbook.dataframe["metric"].to_list()
    assert len(values) == 3
    assert math.isnan(values[0])
    assert values[1] == float("inf")
    assert values[2] == float("-inf")


def test_record_mutating_caller_source_does_not_affect_recorded_row() -> None:
    logbook = Logbook(schema={"metric": pl.Float64()})
    row = {"metric": 12.5}
    logbook.record(0, row)

    row["metric"] = -999.0
    assert logbook.dataframe["metric"].to_list() == [12.5]


@pytest.mark.parametrize(
    ("omit_key", "expected_missing_fragment"),
    [
        ("objective_0_mean", "['objective_0_mean']"),
        ("objective_0_std", "['objective_0_std']"),
    ],
)
def test_record_missing_key_raises_key_error(
    omit_key: str,
    expected_missing_fragment: str,
) -> None:
    logbook = Logbook()
    row = _make_default_row()
    del row[omit_key]

    with pytest.raises(KeyError, match=expected_missing_fragment):
        logbook.record(0, row)


@pytest.mark.parametrize(
    ("extra_entries", "expected_extra_fragment"),
    [
        ({"extra_stat": 1.0}, "['extra_stat']"),
        ({"z_extra": 2.0, "a_extra": 3.0}, "['a_extra', 'z_extra']"),
        ({"generation": 99}, "['generation']"),
    ],
)
def test_record_extra_keys_raise_key_error(
    extra_entries: dict[str, float | int | bool],
    expected_extra_fragment: str,
) -> None:
    logbook = Logbook()
    row = {**_make_default_row(), **extra_entries}

    with pytest.raises(KeyError, match=expected_extra_fragment):
        logbook.record(0, row)


def test_record_missing_and_extra_keys_reports_both_sorted() -> None:
    logbook = Logbook()
    row = _make_default_row()
    del row["objective_0_max"]
    del row["objective_0_min"]
    row["extra_b"] = 1.0
    row["extra_a"] = 2.0

    with pytest.raises(KeyError) as exception_info:
        logbook.record(0, row)

    message = str(exception_info.value)
    assert "['objective_0_max', 'objective_0_min']" in message
    assert "['extra_a', 'extra_b']" in message


def test_hydrate_infers_schema_for_subsequent_records() -> None:
    initial_df = pl.DataFrame(
        {
            "generation": pl.Series([0, 1], dtype=pl.Int64()),
            "custom_metric": pl.Series([10.0, 20.0], dtype=pl.Float64()),
        }
    )

    logbook = Logbook()
    logbook.hydrate(initial_df)
    logbook.record(2, {"custom_metric": 30.0})

    df = logbook.dataframe
    assert df.schema == initial_df.schema
    assert df["generation"].to_list() == [0, 1, 2]
    assert df["custom_metric"].to_list() == [10.0, 20.0, 30.0]

    with pytest.raises(KeyError, match="['custom_metric']"):
        logbook.record(3, {})


def test_hydrate_replaces_previously_recorded_rows() -> None:
    logbook = Logbook(schema={"metric": pl.Float64()})
    logbook.record(0, {"metric": 1.0})
    logbook.record(1, {"metric": 2.0})

    replacement_df = pl.DataFrame(
        {
            "generation": pl.Series([10], dtype=pl.Int64()),
            "metric": pl.Series([99.0], dtype=pl.Float64()),
        }
    )
    logbook.hydrate(replacement_df)
    logbook.record(11, {"metric": 100.0})

    df = logbook.dataframe
    assert df.to_dicts() == [
        {"generation": 10, "metric": 99.0},
        {"generation": 11, "metric": 100.0},
    ]


def test_hydrate_preserves_existing_custom_schema() -> None:
    logbook = Logbook(schema={"expected_column": pl.Float64()})
    initial_df = pl.DataFrame(
        {
            "generation": pl.Series([0], dtype=pl.Int64()),
            "expected_column": pl.Series([5.0], dtype=pl.Float64()),
        }
    )
    logbook.hydrate(initial_df)

    with pytest.raises(KeyError, match="Missing: \\['expected_column'\\]"):
        logbook.record(1, {"other_column": 6.0})

    logbook.record(1, {"expected_column": 7.0})
    assert logbook.dataframe["expected_column"].to_list() == [5.0, 7.0]


def test_hydrate_without_generation_raises_value_error_and_preserves_state() -> (
    None
):
    logbook = Logbook()
    logbook.record(0, _make_default_row(1.0))

    invalid_df = pl.DataFrame({"objective_0_mean": [2.0]})
    with pytest.raises(ValueError, match="generation"):
        logbook.hydrate(invalid_df)

    df = logbook.dataframe
    assert df.height == 1
    assert df["generation"].to_list() == [0]
    assert set(_DEFAULT_STAT_KEYS).issubset(df.columns)


def test_hydrate_empty_dataframe_with_generation() -> None:
    empty_df = pl.DataFrame(
        schema={
            "generation": pl.Int64(),
            "metric": pl.Float64(),
        }
    )

    logbook = Logbook()
    logbook.hydrate(empty_df)
    logbook.record(0, {"metric": 4.5})

    df = logbook.dataframe
    assert df.height == 1
    assert df.to_dicts() == [{"generation": 0, "metric": 4.5}]

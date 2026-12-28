from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    Statistics,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from asian_asteroid_destroyers.evokit import (
        PopulationMetric,
        StatReducerName,
        StatScalar,
    )


def _make_individual(
    weights: tuple[float, ...],
    values: tuple[float, ...] | None,
) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=[],
        fitness=Fitness(weights=weights, values=values),
    )


def _build_statistics(
    *,
    objective_names: Sequence[str] | None = None,
    objective_indices: Sequence[int] | None = None,
    reducers: Sequence[StatReducerName] | None = None,
    weight_aligned: bool = False,
    extra_metrics: Mapping[str, PopulationMetric[list[Gene]]] | None = None,
) -> Statistics[list[Gene]]:
    if reducers is None:
        return Statistics[list[Gene]](
            objective_names=objective_names,
            objective_indices=objective_indices,
            weight_aligned=weight_aligned,
            extra_metrics=extra_metrics,
        )
    return Statistics[list[Gene]](
        objective_names=objective_names,
        objective_indices=objective_indices,
        reducers=reducers,
        weight_aligned=weight_aligned,
        extra_metrics=extra_metrics,
    )


def test_init_defaults() -> None:
    stats = Statistics[list[Gene]]()

    assert stats.polars_schema() == {
        "generation": pl.Int64(),
        "objective_0_mean": pl.Float64(),
        "objective_0_median": pl.Float64(),
        "objective_0_min": pl.Float64(),
        "objective_0_max": pl.Float64(),
        "objective_0_std": pl.Float64(),
    }


def test_init_objective_indices_only_generates_default_names() -> None:
    stats = Statistics[list[Gene]](
        objective_indices=(2, 0),
        reducers=("mean", "max"),
    )

    assert stats.polars_schema() == {
        "generation": pl.Int64(),
        "objective_2_mean": pl.Float64(),
        "objective_2_max": pl.Float64(),
        "objective_0_mean": pl.Float64(),
        "objective_0_max": pl.Float64(),
    }


def test_init_objective_names_only_uses_positional_indices() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("accuracy", "parsimony"),
        reducers=("min",),
    )
    population = (
        _make_individual((1.0, -1.0), (0.8, 12.0)),
        _make_individual((1.0, -1.0), (0.9, 6.0)),
    )

    compiled = stats.compile(population)

    assert compiled == {
        "accuracy_min": pytest.approx(0.8),
        "parsimony_min": pytest.approx(6.0),
    }


def test_init_matching_indices_and_names() -> None:
    stats = Statistics[list[Gene]](
        objective_indices=(1, 0),
        objective_names=("second", "first"),
        reducers=("mean",),
    )
    population = (
        _make_individual((1.0, 1.0), (10.0, 30.0)),
        _make_individual((1.0, 1.0), (20.0, 50.0)),
    )

    compiled = stats.compile(population)

    assert compiled == {
        "second_mean": pytest.approx(40.0),
        "first_mean": pytest.approx(15.0),
    }


def test_schema_with_empty_reducers_and_extra_metrics() -> None:
    def population_size(population_: Sequence[Individual[list[Gene]]]) -> int:
        return len(population_)

    def has_elite(population_: Sequence[Individual[list[Gene]]]) -> bool:
        for individual in population_:
            values = individual.fitness.values
            if values is not None and values[0] > 9.0:
                return True
        return False

    stats = Statistics[list[Gene]](
        objective_names=("score",),
        reducers=(),
        extra_metrics={
            "population_size": population_size,
            "has_elite": has_elite,
        },
    )

    assert stats.polars_schema() == {
        "generation": pl.Int64(),
        "population_size": pl.Float64(),
        "has_elite": pl.Float64(),
    }

    population = (
        _make_individual((1.0,), (5.0,)),
        _make_individual((1.0,), (10.0,)),
    )
    compiled = stats.compile(population)

    assert compiled == {
        "population_size": 2,
        "has_elite": True,
    }


def test_polars_schema_aligns_with_compiled_dataframe() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("score",),
        reducers=("mean", "max"),
        extra_metrics={"count": lambda pop: len(pop)},
    )
    population = (
        _make_individual((1.0,), (2.0,)),
        _make_individual((1.0,), (6.0,)),
    )

    row = stats.compile(population)
    df = pl.DataFrame(
        [{"generation": 3, **row}],
        schema=stats.polars_schema(),
    )

    assert df.schema == pl.Schema(stats.polars_schema())
    assert df["generation"].to_list() == [3]
    assert df["score_mean"].to_list() == [pytest.approx(4.0)]
    assert df["score_max"].to_list() == [pytest.approx(6.0)]
    assert df["count"].to_list() == [pytest.approx(2.0)]


@pytest.mark.parametrize(
    ("builder", "expected_error", "expected_message"),
    [
        (
            lambda: _build_statistics(objective_names=()),
            ValueError,
            "At least one objective must be specified.",
        ),
        (
            lambda: _build_statistics(objective_indices=()),
            ValueError,
            "At least one objective must be specified.",
        ),
        (
            lambda: _build_statistics(objective_indices=(-1,)),
            ValueError,
            "Objective indices must be non-negative integers.",
        ),
        (
            lambda: _build_statistics(
                objective_indices=(0, 1),
                objective_names=("only_one",),
            ),
            ValueError,
            "must have the same length",
        ),
        (
            lambda: _build_statistics(objective_names=("dup", "dup")),
            ValueError,
            "Objective names must be unique.",
        ),
        (
            lambda: _build_statistics(
                objective_names=("score",),
                reducers=("mean", "mean"),
            ),
            ValueError,
            "Duplicate statistic column 'score_mean'.",
        ),
        (
            lambda: _build_statistics(
                objective_names=("score",),
                reducers=("mean",),
                extra_metrics={"score_mean": lambda _pop: 1.0},
            ),
            ValueError,
            "conflicts with an objective statistic column",
        ),
    ],
)
def test_init_validation_errors(
    builder: Callable[[], Statistics[list[Gene]]],
    expected_error: type[Exception],
    expected_message: str,
) -> None:
    with pytest.raises(expected_error, match=expected_message):
        _ = builder()


def test_compile_all_default_reducers_odd_and_even_populations() -> None:
    stats = Statistics[list[Gene]](objective_names=("fitness",))

    odd_population = (
        _make_individual((1.0,), (2.0,)),
        _make_individual((1.0,), (10.0,)),
        _make_individual((1.0,), (6.0,)),
    )
    odd_row = stats.compile(odd_population)
    assert odd_row["fitness_mean"] == pytest.approx(6.0)
    assert odd_row["fitness_median"] == pytest.approx(6.0)
    assert odd_row["fitness_min"] == pytest.approx(2.0)
    assert odd_row["fitness_max"] == pytest.approx(10.0)
    assert odd_row["fitness_std"] == pytest.approx(3.265986323710904)

    even_population = (
        _make_individual((1.0,), (2.0,)),
        _make_individual((1.0,), (4.0,)),
        _make_individual((1.0,), (6.0,)),
        _make_individual((1.0,), (8.0,)),
    )
    even_row = stats.compile(even_population)
    assert even_row["fitness_mean"] == pytest.approx(5.0)
    assert even_row["fitness_median"] == pytest.approx(5.0)
    assert even_row["fitness_min"] == pytest.approx(2.0)
    assert even_row["fitness_max"] == pytest.approx(8.0)
    assert even_row["fitness_std"] == pytest.approx(2.23606797749979)


def test_compile_single_individual_has_zero_std() -> None:
    stats = Statistics[list[Gene]](objective_names=("objective",))
    population = (_make_individual((1.0,), (-3.5,)),)

    row = stats.compile(population)

    assert row == {
        "objective_mean": pytest.approx(-3.5),
        "objective_median": pytest.approx(-3.5),
        "objective_min": pytest.approx(-3.5),
        "objective_max": pytest.approx(-3.5),
        "objective_std": pytest.approx(0.0),
    }


def test_compile_weight_aligned_flips_negative_weights_without_scaling() -> (
    None
):
    stats = Statistics[list[Gene]](
        objective_names=("maximize_me", "minimize_me", "scaled_position"),
        reducers=("min", "max", "mean"),
        weight_aligned=True,
    )
    weights = (1.0, -1.0, 5.0)
    population = (
        _make_individual(weights, (10.0, 2.0, 3.0)),
        _make_individual(weights, (20.0, 8.0, 7.0)),
    )

    row = stats.compile(population)

    assert row["maximize_me_min"] == pytest.approx(10.0)
    assert row["maximize_me_max"] == pytest.approx(20.0)
    assert row["maximize_me_mean"] == pytest.approx(15.0)

    assert row["minimize_me_min"] == pytest.approx(-8.0)
    assert row["minimize_me_max"] == pytest.approx(-2.0)
    assert row["minimize_me_mean"] == pytest.approx(-5.0)

    assert row["scaled_position_min"] == pytest.approx(3.0)
    assert row["scaled_position_max"] == pytest.approx(7.0)
    assert row["scaled_position_mean"] == pytest.approx(5.0)


def test_compile_weight_aligned_with_reordered_and_subset_indices() -> None:
    stats = Statistics[list[Gene]](
        objective_indices=(1, 0),
        objective_names=("minimized_slot", "maximized_slot"),
        reducers=("min", "max"),
        weight_aligned=True,
    )
    weights = (1.0, -1.0)
    population = (
        _make_individual(weights, (10.0, 2.0)),
        _make_individual(weights, (30.0, 6.0)),
    )

    row = stats.compile(population)

    assert row["minimized_slot_min"] == pytest.approx(-6.0)
    assert row["minimized_slot_max"] == pytest.approx(-2.0)
    assert row["maximized_slot_min"] == pytest.approx(10.0)
    assert row["maximized_slot_max"] == pytest.approx(30.0)


def test_compile_unaligned_preserves_raw_signs() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("raw_objective",),
        reducers=("min", "max"),
        weight_aligned=False,
    )
    population = (
        _make_individual((-1.0,), (2.0,)),
        _make_individual((-1.0,), (8.0,)),
    )

    row = stats.compile(population)

    assert row["raw_objective_min"] == pytest.approx(2.0)
    assert row["raw_objective_max"] == pytest.approx(8.0)


def test_compile_does_not_mutate_population_or_fitness() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("a", "b"),
        weight_aligned=True,
    )
    individual_0 = _make_individual((1.0, -1.0), (4.0, 2.0))
    individual_1 = _make_individual((1.0, -1.0), (8.0, 6.0))
    population = (individual_0, individual_1)

    _ = stats.compile(population)

    assert population == (individual_0, individual_1)
    assert individual_0.fitness.values == (4.0, 2.0)
    assert individual_0.fitness.weights == (1.0, -1.0)
    assert individual_1.fitness.values == (8.0, 6.0)
    assert individual_1.fitness.weights == (1.0, -1.0)


def test_compile_extra_metrics_scalar_types() -> None:
    def count_label(
        population_: Sequence[Individual[list[Gene]]],
    ) -> StatScalar:
        return len(population_) * 10

    stats = Statistics[list[Gene]](
        objective_names=("objective",),
        reducers=("mean",),
        extra_metrics={"scaled_count": count_label},
    )
    population = (
        _make_individual((1.0,), (1.0,)),
        _make_individual((1.0,), (3.0,)),
    )

    row = stats.compile(population)

    assert row["objective_mean"] == pytest.approx(2.0)
    assert row["scaled_count"] == 20


def test_compile_empty_population_raises() -> None:
    stats = Statistics[list[Gene]]()

    with pytest.raises(
        ValueError,
        match="Cannot compile statistics from an empty population.",
    ):
        _ = stats.compile(())


def test_compile_uninitialized_or_invalidated_fitness_raises() -> None:
    stats = Statistics[list[Gene]]()

    uninitialized = _make_individual((1.0,), None)
    with pytest.raises(ValueError, match="without valid fitness values"):
        _ = stats.compile((uninitialized,))

    valid_then_invalidated = _make_individual((1.0,), (4.0,))
    valid_then_invalidated.fitness.invalidate()
    with pytest.raises(ValueError, match="without valid fitness values"):
        _ = stats.compile((valid_then_invalidated,))


def test_compile_objective_index_out_of_bounds_raises() -> None:
    stats = Statistics[list[Gene]](objective_indices=(2,))
    population = (_make_individual((1.0, 1.0), (1.0, 2.0)),)

    with pytest.raises(IndexError, match="Objective index 2 is out of bounds"):
        _ = stats.compile(population)


def test_compile_weight_aligned_zero_weight_raises() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("obj",),
        weight_aligned=True,
    )
    individual = Individual[list[Gene]](
        genome=[],
        fitness=Fitness(weights=(0.0, 1.0), values=(5.0, 2.0)),
    )

    with pytest.raises(ValueError, match="non-zero fitness weights"):
        _ = stats.compile((individual,))

import copy
import math
from collections.abc import Sequence

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    ParetoFront,
)


def _make_individual(
    values: tuple[float, ...] | None,
    weights: tuple[float, ...] = (1.0, 1.0),
    genes: list[float] | None = None,
) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=list(genes if genes is not None else [0.0]),
        fitness=Fitness(weights=weights, values=values),
    )


def _dominates(
    a: tuple[float, ...],
    b: tuple[float, ...],
    weights: tuple[float, ...],
) -> bool:
    min_a = [
        value * (-1.0 if weight > 0.0 else 1.0)
        for value, weight in zip(a, weights, strict=True)
    ]
    min_b = [
        value * (-1.0 if weight > 0.0 else 1.0)
        for value, weight in zip(b, weights, strict=True)
    ]
    all_less_than_or_equal = all(
        x <= y for x, y in zip(min_a, min_b, strict=True)
    )
    any_less_than = any(x < y for x, y in zip(min_a, min_b, strict=True))
    return all_less_than_or_equal and any_less_than


def test_default_initialization_and_empty_state() -> None:
    front = ParetoFront[list[Gene]]()
    assert front.max_size is None
    assert front.items == ()
    assert len(front) == 0
    assert list(front) == []
    assert "max_size=None" in str(front)


@pytest.mark.parametrize("invalid_max_size", [0, -1, -100])
def test_invalid_max_size_raises_value_error(invalid_max_size: int) -> None:
    with pytest.raises(ValueError, match="max_size"):
        _ = ParetoFront[list[Gene]](max_size=invalid_max_size)


def test_sequence_indexing_iteration_and_snapshot() -> None:
    front = ParetoFront[list[Gene]]()
    individual_a = _make_individual(
        (10.0, 2.0),
        weights=(1.0, 1.0),
        genes=[1.0],
    )
    individual_b = _make_individual(
        (4.0, 8.0),
        weights=(1.0, 1.0),
        genes=[2.0],
    )

    front.update([individual_a, individual_b])

    assert len(front) == 2
    assert front[0].fitness.values == (10.0, 2.0)
    assert front[-1].fitness.values == (4.0, 8.0)
    assert [item.fitness.values for item in front] == [
        (10.0, 2.0),
        (4.0, 8.0),
    ]

    with pytest.raises(IndexError):
        _ = front[5]

    snapshot = front.items
    assert isinstance(snapshot, Sequence)
    assert len(snapshot) == 2

    front.clear()
    assert len(snapshot) == 2
    assert [item.fitness.values for item in snapshot] == [
        (10.0, 2.0),
        (4.0, 8.0),
    ]

    front.insert(_make_individual((7.0, 7.0), weights=(1.0, 1.0), genes=[3.0]))
    assert len(snapshot) == 2
    assert len(front) == 1


def test_maximization_dominance_and_eviction() -> None:
    front = ParetoFront[list[Gene]]()
    weights = (1.0, 1.0)

    low_1 = _make_individual((1.0, 5.0), weights=weights)
    low_2 = _make_individual((3.0, 2.0), weights=weights)
    non_dominated = _make_individual((6.0, 1.0), weights=weights)
    dominator = _make_individual((5.0, 6.0), weights=weights)

    front.update([low_1, low_2, non_dominated])
    assert {item.fitness.values for item in front} == {
        (1.0, 5.0),
        (3.0, 2.0),
        (6.0, 1.0),
    }

    front.insert(dominator)
    assert {item.fitness.values for item in front} == {
        (5.0, 6.0),
        (6.0, 1.0),
    }


def test_minimization_and_mixed_weights() -> None:
    weights = (-1.0, 1.0)
    front = ParetoFront[list[Gene]]()

    best_both = _make_individual((1.0, 10.0), weights=weights)
    worse_on_both = _make_individual((5.0, 2.0), weights=weights)
    trade_off = _make_individual((0.5, 4.0), weights=weights)

    front.insert(best_both)
    front.insert(worse_on_both)
    assert len(front) == 1
    assert front[0].fitness.values == (1.0, 10.0)

    front.insert(trade_off)
    assert len(front) == 2


def test_non_unit_weight_magnitudes_and_signs() -> None:
    weights = (2.5, -0.5)
    front = ParetoFront[list[Gene]]()

    individual_1 = _make_individual((10.0, 1.0), weights=weights)
    individual_2 = _make_individual((6.0, 0.5), weights=weights)
    dominated_by_individual_1 = _make_individual((7.0, 2.0), weights=weights)

    front.update([individual_1, individual_2, dominated_by_individual_1])
    assert {item.fitness.values for item in front} == {
        (10.0, 1.0),
        (6.0, 0.5),
    }


def test_batch_update_internal_dominance_and_order() -> None:
    weights = (1.0, 1.0)
    front = ParetoFront[list[Gene]]()

    early_dominated = _make_individual((2.0, 2.0), weights=weights)
    mid_front_a = _make_individual((10.0, 1.0), weights=weights)
    later_dominator = _make_individual((5.0, 5.0), weights=weights)
    late_dominated = _make_individual((3.0, 3.0), weights=weights)

    front.update(
        [early_dominated, mid_front_a, later_dominator, late_dominated]
    )
    assert {item.fitness.values for item in front} == {
        (10.0, 1.0),
        (5.0, 5.0),
    }


def test_insert_rejects_strictly_and_weakly_dominated_candidates() -> None:
    front = ParetoFront[list[Gene]]()
    weights = (1.0, 1.0)
    front.insert(_make_individual((5.0, 5.0), weights=weights))

    front.insert(_make_individual((4.0, 4.0), weights=weights))
    front.insert(_make_individual((5.0, 3.0), weights=weights))

    assert len(front) == 1
    assert front[0].fitness.values == (5.0, 5.0)


def test_insert_keeps_equal_fitness_candidate_without_similarity_filter() -> (
    None
):
    front = ParetoFront[list[Gene]]()
    weights = (1.0, 1.0)
    front.insert(_make_individual((5.0, 5.0), weights=weights))
    front.insert(_make_individual((5.0, 5.0), weights=weights))

    assert len(front) == 2
    assert [item.fitness.values for item in front] == [
        (5.0, 5.0),
        (5.0, 5.0),
    ]


def test_update_empty_population_is_noop() -> None:
    front = ParetoFront[list[Gene]]()
    front.update([])
    assert len(front) == 0
    assert front.items == ()


def test_mutation_isolation_on_insert_and_retrieval() -> None:
    front = ParetoFront[list[Gene]]()
    weights = (1.0, 1.0)
    original = _make_individual((10.0, 2.0), weights=weights, genes=[1.0, 2.0])

    front.insert(original)

    original.genome[0] = 999.0
    original.fitness.values = (100.0, 100.0)

    assert front[0].genome[0] == 1.0
    assert front[0].fitness.values == (10.0, 2.0)

    retrieved = copy.deepcopy(front[0])
    retrieved.genome[0] = -50.0
    assert front[0].genome[0] == 1.0


def test_similar_checker_rejects_similar_non_dominated_individual() -> None:
    seen_pairs: list[tuple[float, float]] = []

    def too_close_gene(
        existing: Individual[list[Gene]],
        candidate: Individual[list[Gene]],
    ) -> bool:
        seen_pairs.append((existing.genome[0], candidate.genome[0]))
        return abs(existing.genome[0] - candidate.genome[0]) < 0.5

    front = ParetoFront[list[Gene]](similar=too_close_gene)
    weights = (1.0, 1.0)

    first = _make_individual((10.0, 2.0), weights=weights, genes=[1.0])
    similar_non_dominated = _make_individual(
        (2.0, 10.0),
        weights=weights,
        genes=[1.2],
    )
    distinct_non_dominated = _make_individual(
        (6.0, 6.0),
        weights=weights,
        genes=[5.0],
    )

    front.insert(first)
    front.insert(similar_non_dominated)
    assert len(front) == 1
    assert len(seen_pairs) == 1

    front.insert(distinct_non_dominated)
    assert len(front) == 2


def test_similar_checker_rejects_candidate_even_when_dominating() -> None:
    calls: list[tuple[float, float]] = []

    def always_similar(
        existing: Individual[list[Gene]],
        candidate: Individual[list[Gene]],
    ) -> bool:
        calls.append((existing.genome[0], candidate.genome[0]))
        return True

    front = ParetoFront[list[Gene]](similar=always_similar)
    weights = (1.0, 1.0)

    weak = _make_individual((2.0, 2.0), weights=weights, genes=[1.0])
    strong = _make_individual((5.0, 5.0), weights=weights, genes=[1.0])

    front.insert(weak)
    front.insert(strong)

    assert len(front) == 1
    assert front[0].fitness.values == (2.0, 2.0)
    assert calls == [(1.0, 1.0)]


def test_crowding_pruning_prefers_crowded_middle_over_extremes() -> None:
    weights = (1.0, 1.0)
    front = ParetoFront[list[Gene]](max_size=3, seed=7)

    extreme_1 = _make_individual((10.0, 0.0), weights=weights, genes=[0.0])
    cluster_1 = _make_individual((5.1, 4.9), weights=weights, genes=[1.0])
    cluster_2 = _make_individual((5.0, 5.0), weights=weights, genes=[2.0])
    extreme_2 = _make_individual((0.0, 10.0), weights=weights, genes=[3.0])

    for individual in (extreme_1, cluster_1, cluster_2, extreme_2):
        front.insert(individual)

    assert len(front) == 3
    assert {item.fitness.values for item in front} == {
        (10.0, 0.0),
        (5.1, 4.9),
        (0.0, 10.0),
    }


def test_pruning_when_count_is_two_uses_rng() -> None:
    weights = (1.0, 1.0)
    front = ParetoFront[list[Gene]](max_size=1, seed=123)
    front.update(
        [
            _make_individual((10.0, 0.0), weights=weights, genes=[1.0]),
            _make_individual((0.0, 10.0), weights=weights, genes=[2.0]),
        ]
    )
    assert len(front) == 1
    assert front[0].fitness.values in {(10.0, 0.0), (0.0, 10.0)}


def test_tied_nearest_neighbor_distances_are_reproducible_with_seed() -> None:
    weights = (1.0, 1.0)
    points = [
        _make_individual((4.0, 0.0), weights=weights, genes=[0.0]),
        _make_individual((3.0, 1.0), weights=weights, genes=[1.0]),
        _make_individual((2.0, 2.0), weights=weights, genes=[2.0]),
        _make_individual((1.0, 3.0), weights=weights, genes=[3.0]),
        _make_individual((0.0, 4.0), weights=weights, genes=[4.0]),
    ]

    front_a = ParetoFront[list[Gene]](max_size=3, seed=99)
    front_b = ParetoFront[list[Gene]](max_size=3, seed=99)
    front_a.update(points)
    front_b.update(points)

    assert len(front_a) == 3
    assert [item.fitness.values for item in front_a] == [
        item.fitness.values for item in front_b
    ]


def test_max_size_prunes_to_bound_and_seed_is_reproducible() -> None:
    weights = (1.0, 1.0)
    candidates = [
        _make_individual(
            (float(10 - i), float(i)), weights=weights, genes=[float(i)]
        )
        for i in range(9)
    ]

    front_1 = ParetoFront[list[Gene]](max_size=4, seed=42)
    front_2 = ParetoFront[list[Gene]](max_size=4, seed=42)

    front_1.update(candidates)
    front_2.update(candidates)

    assert len(front_1) == 4
    assert [item.fitness.values for item in front_1] == [
        item.fitness.values for item in front_2
    ]


def test_pruning_with_generator_and_degenerate_zero_span() -> None:
    weights = (1.0, 1.0)
    rng = np.random.default_rng(123)
    front = ParetoFront[list[Gene]](max_size=3, seed=rng)

    population = [
        _make_individual((10.0, 1.0), weights=weights),
        _make_individual((8.0, 3.0), weights=weights),
        _make_individual((6.0, 5.0), weights=weights),
        _make_individual((4.0, 7.0), weights=weights),
        _make_individual((2.0, 9.0), weights=weights),
    ]
    front.update(population)
    assert len(front) == 3
    for item in front:
        values = item.fitness.values
        assert values is not None
        assert all(math.isfinite(value) for value in values)


def test_remove_middle_keeps_weight_lock_and_matrix_aligned() -> None:
    weights = (1.0, 1.0)
    front = ParetoFront[list[Gene]]()
    front.update(
        [
            _make_individual((10.0, 1.0), weights=weights, genes=[1.0]),
            _make_individual((6.0, 4.0), weights=weights, genes=[2.0]),
            _make_individual((1.0, 10.0), weights=weights, genes=[3.0]),
        ]
    )

    front.remove(1)
    assert len(front) == 2
    assert [item.genome[0] for item in front] == [1.0, 3.0]

    with pytest.raises(ValueError, match="identical fitness weights"):
        front.insert(_make_individual((5.0, 5.0), weights=(-1.0, 1.0)))

    front.insert(_make_individual((12.0, 2.0), weights=weights, genes=[4.0]))
    assert {item.genome[0] for item in front} == {3.0, 4.0}


def test_remove_empty_or_out_of_bounds_raises_index_error() -> None:
    front = ParetoFront[list[Gene]]()
    with pytest.raises(IndexError):
        front.remove(0)

    front.insert(_make_individual((1.0, 2.0), weights=(1.0, 1.0)))
    with pytest.raises(IndexError):
        front.remove(5)


def test_remove_and_clear_reset_weight_lock() -> None:
    front = ParetoFront[list[Gene]]()
    individual_1 = _make_individual((1.0, 2.0), weights=(1.0, 1.0))
    front.insert(individual_1)

    front.remove(0)
    assert len(front) == 0
    assert front.items == ()

    individual_2 = _make_individual((3.0, 4.0), weights=(-1.0, 2.0))
    front.insert(individual_2)
    assert len(front) == 1

    front.clear()
    assert len(front) == 0
    assert front.items == ()

    individual_3 = _make_individual((5.0, 6.0), weights=(2.0, -1.0))
    front.insert(individual_3)
    assert len(front) == 1


def test_mismatched_weights_raise_value_error_without_corrupting_front() -> (
    None
):
    front = ParetoFront[list[Gene]]()
    initial = _make_individual((1.0, 2.0), weights=(1.0, 1.0), genes=[7.0])
    front.insert(initial)

    with pytest.raises(ValueError, match="identical fitness weights"):
        front.insert(_make_individual((1.0, 2.0), weights=(-1.0, 1.0)))

    with pytest.raises(ValueError, match="identical fitness weights"):
        front.update(
            [
                _make_individual((9.0, 9.0), weights=(1.0, 1.0)),
                _make_individual((1.0, 2.0), weights=(-1.0, 1.0)),
            ]
        )

    assert len(front) == 1
    assert front[0].fitness.values == (1.0, 2.0)
    assert front[0].genome[0] == 7.0


def test_batch_update_with_invalid_later_item_raises_before_mutating() -> None:
    front = ParetoFront[list[Gene]]()
    weights = (1.0, 1.0)
    existing = _make_individual((2.0, 2.0), weights=weights, genes=[1.0])
    front.insert(existing)

    valid_later_dominator = _make_individual(
        (20.0, 20.0),
        weights=weights,
        genes=[2.0],
    )
    invalid_at_end = _make_individual(None, weights=weights, genes=[3.0])

    with pytest.raises(ValueError, match="valid fitness values"):
        front.update([valid_later_dominator, invalid_at_end])

    assert len(front) == 1
    assert front[0].fitness.values == (2.0, 2.0)
    assert front[0].genome[0] == 1.0


def test_invalid_fitness_values_and_zero_weights_raise_value_error() -> None:
    front = ParetoFront[list[Gene]]()

    invalid_individual = Individual[list[Gene]](
        genome=[1.0],
        fitness=Fitness(weights=(1.0, 1.0)),
    )
    with pytest.raises(ValueError, match="valid fitness values"):
        front.insert(invalid_individual)

    zero_weight_individual = Individual[list[Gene]](
        genome=[1.0],
        fitness=Fitness(weights=(1.0, 0.0), values=(1.0, 2.0)),
    )
    with pytest.raises(ValueError, match="non-zero"):
        front.insert(zero_weight_individual)


@st.composite
def _population_strategy(
    draw: st.DrawFn,
    weights: tuple[float, ...] = (1.0, -1.0),
    max_population_size: int = 10,
) -> list[Individual[list[Gene]]]:
    coordinates = st.floats(
        min_value=-50.0,
        max_value=50.0,
        allow_nan=False,
        allow_infinity=False,
    )
    vector = st.tuples(*(coordinates for _ in weights))
    population_tuples = draw(
        st.lists(vector, min_size=0, max_size=max_population_size)
    )
    return [
        _make_individual(values, weights=weights)
        for values in population_tuples
    ]


@given(
    population=_population_strategy(weights=(1.0, -1.0)),
    max_size=st.one_of(st.none(), st.integers(min_value=1, max_value=6)),
)
@settings(max_examples=25, deadline=None)
def test_property_front_is_mutually_non_dominated_and_respects_max_size(
    population: list[Individual[list[Gene]]],
    max_size: int | None,
) -> None:
    weights = (1.0, -1.0)
    front = ParetoFront[list[Gene]](max_size=max_size, seed=0)
    front.update(population)

    if max_size is not None:
        assert len(front) <= max_size

    items = front.items
    for i, individual_i in enumerate(items):
        values_i = individual_i.fitness.values
        assert values_i is not None
        for j, individual_j in enumerate(items):
            if i == j:
                continue
            values_j = individual_j.fitness.values
            assert values_j is not None
            assert not _dominates(values_i, values_j, weights)


@given(
    base_population=_population_strategy(
        weights=(1.0, 1.0),
        max_population_size=8,
    ),
)
@settings(max_examples=25, deadline=None)
def test_property_inserting_strictly_dominated_candidate_leaves_front_unchanged(
    base_population: list[Individual[list[Gene]]],
) -> None:
    weights = (1.0, 1.0)
    front = ParetoFront[list[Gene]](seed=11)
    front.update(base_population)
    before = [item.fitness.values for item in front]

    if not before:
        return

    anchor = before[0]
    assert anchor is not None
    dominated_values = tuple(value - 1.0 for value in anchor)
    front.insert(_make_individual(dominated_values, weights=weights))

    assert [item.fitness.values for item in front] == before

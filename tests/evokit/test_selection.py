from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    Individual,
    sel_nsga_3,
    sel_random,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.evokit import SelectionOperator


def _make_population(
    weights: tuple[float, ...],
    fitness_values: Sequence[tuple[float, ...]],
) -> list[Individual[list[Gene]]]:
    return [
        Individual[list[Gene]](
            genome=[float(index)],
            fitness=Fitness(weights=weights, values=values),
        )
        for index, values in enumerate(fitness_values)
    ]


def _make_unvalidated_individual(
    weights: tuple[float, ...],
) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=[0.0],
        fitness=Fitness(weights=weights),
    )


@pytest.mark.parametrize(
    ("population_size", "k", "replace"),
    [
        (0, 1, True),
        (0, 1, False),
        (3, 0, True),
        (3, -2, False),
        (3, 4, False),
    ],
)
def test_sel_random_invalid_arguments_raise_value_error(
    population_size: int,
    k: int,
    replace: bool,
) -> None:
    population = _make_population(
        (1.0, 1.0),
        [(float(i), float(i)) for i in range(population_size)],
    )
    selector = sel_random(seed=42, replace=replace)

    with pytest.raises(ValueError):
        _ = selector(population, k)


def test_sel_random_reproducible_with_seed_and_generator() -> None:
    population = _make_population(
        (1.0, 1.0),
        [(float(i), float(10 - i)) for i in range(10)],
    )

    selector_a = sel_random(seed=123, replace=True)
    selector_b = sel_random(seed=123, replace=True)
    result_a = selector_a(population, 6)
    result_b = selector_b(population, 6)

    assert [id(individual) for individual in result_a] == [
        id(individual) for individual in result_b
    ]

    generator_a = np.random.default_rng(999)
    generator_b = np.random.default_rng(999)
    generator_result_a = sel_random(seed=generator_a, replace=False)(
        population,
        5,
    )
    generator_result_b = sel_random(seed=generator_b, replace=False)(
        population,
        5,
    )

    assert [id(individual) for individual in generator_result_a] == [
        id(individual) for individual in generator_result_b
    ]


def test_sel_random_repeated_calls_advance_rng_state_deterministically() -> (
    None
):
    population = _make_population(
        (1.0, 1.0),
        [(float(i), float(i)) for i in range(12)],
    )

    first_selector = sel_random(seed=314, replace=True)
    second_selector = sel_random(seed=314, replace=True)

    first_call_1 = [
        id(individual) for individual in first_selector(population, 5)
    ]
    first_call_2 = [
        id(individual) for individual in first_selector(population, 5)
    ]

    second_call_1 = [
        id(individual) for individual in second_selector(population, 5)
    ]
    second_call_2 = [
        id(individual) for individual in second_selector(population, 5)
    ]

    assert first_call_1 != first_call_2
    assert first_call_1 == second_call_1
    assert first_call_2 == second_call_2


def test_sel_random_without_replacement_has_no_duplicates_and_accepts_tuple() -> (
    None
):
    population_tuple = tuple(
        _make_population(
            (1.0, -1.0),
            [(float(i), float(i * 2)) for i in range(6)],
        )
    )
    selector = sel_random(seed=7, replace=False)

    full_pick = selector(population_tuple, len(population_tuple))
    assert len(full_pick) == len(population_tuple)
    assert {id(individual) for individual in full_pick} == {
        id(individual) for individual in population_tuple
    }

    partial_pick = selector(population_tuple, 3)
    assert len(partial_pick) == 3
    assert len({id(individual) for individual in partial_pick}) == 3


def test_sel_random_with_replacement_allows_k_greater_than_population_and_non_mutation() -> (
    None
):
    population = _make_population(
        (1.0, 1.0),
        [(1.0, 2.0), (3.0, 4.0)],
    )
    snapshot_ids = [id(individual) for individual in population]
    snapshot_length = len(population)

    selector = sel_random(seed=2026, replace=True)
    selected = selector(population, 12)

    assert len(selected) == 12
    assert all(id(individual) in set(snapshot_ids) for individual in selected)
    assert len(population) == snapshot_length
    assert [id(individual) for individual in population] == snapshot_ids


@pytest.mark.parametrize(
    ("objective_count", "subdivisions", "inner_subdivisions", "inner_scale"),
    [
        (1, 2, None, 0.5),
        (0, 2, None, 0.5),
        (2, 0, None, 0.5),
        (2, -1, None, 0.5),
        (2, 2, 0, 0.5),
        (2, 2, -2, 0.5),
        (2, 2, None, 0.0),
        (2, 2, None, 1.0),
        (2, 2, None, -0.25),
        (2, 2, None, 1.5),
    ],
)
def test_sel_nsga_3_invalid_constructor_args_raise_value_error(
    objective_count: int,
    subdivisions: int,
    inner_subdivisions: int | None,
    inner_scale: float,
) -> None:
    with pytest.raises(ValueError):
        _ = sel_nsga_3(
            objective_count=objective_count,
            subdivisions=subdivisions,
            inner_subdivisions=inner_subdivisions,
            inner_scale=inner_scale,
        )


def test_sel_nsga_3_population_and_k_validation() -> None:
    selector: SelectionOperator[list[Gene]] = sel_nsga_3(
        objective_count=2,
        subdivisions=3,
        seed=1,
    )
    population = _make_population((1.0, 1.0), [(1.0, 2.0), (2.0, 1.0)])

    with pytest.raises(ValueError):
        _ = selector([], 1)

    with pytest.raises(ValueError):
        _ = selector(population, 0)

    with pytest.raises(ValueError):
        _ = selector(population, -1)

    with pytest.raises(ValueError):
        _ = selector(population, 3)


def test_sel_nsga_3_fitness_validation_errors() -> None:
    selector = sel_nsga_3(objective_count=2, subdivisions=3, seed=1)

    unfitted_population = [
        _make_unvalidated_individual((1.0, 1.0)),
        _make_population((1.0, 1.0), [(1.0, 1.0)])[0],
    ]
    with pytest.raises(ValueError):
        _ = selector(unfitted_population, 1)

    invalidated_population = _make_population(
        (1.0, 1.0),
        [(1.0, 2.0), (2.0, 1.0)],
    )
    invalidated_population[1].fitness.invalidate()
    with pytest.raises(ValueError):
        _ = selector(invalidated_population, 1)

    mismatched_dimensions_population = _make_population(
        (1.0, 1.0, 1.0),
        [(1.0, 2.0, 3.0), (2.0, 1.0, 0.5)],
    )
    with pytest.raises(ValueError):
        _ = selector(mismatched_dimensions_population, 1)

    zero_weight_population = _make_population(
        (1.0, 0.0),
        [(1.0, 2.0), (2.0, 1.0)],
    )
    with pytest.raises(ValueError):
        _ = selector(zero_weight_population, 1)


def test_sel_nsga_3_mixed_weights_in_single_population_raises_value_error() -> (
    None
):
    selector = sel_nsga_3(objective_count=2, subdivisions=3, seed=1)
    individual_positive = _make_population((1.0, 1.0), [(1.0, 2.0)])[0]
    individual_negative = _make_population((-1.0, 1.0), [(1.0, 2.0)])[0]

    with pytest.raises(ValueError):
        _ = selector([individual_positive, individual_negative], 1)


def test_sel_nsga_3_respects_positive_and_negative_fitness_weights() -> None:
    population = _make_population(
        (-1.0, 1.0),
        [(5.0, 10.0), (1.0, 2.0), (1.0, 10.0)],
    )
    expected_best_id = id(population[2])

    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=42)
    selected = selector(population, 1)

    assert len(selected) == 1
    assert id(selected[0]) == expected_best_id


def test_sel_nsga_3_exact_front_boundary_selection() -> None:
    population = _make_population(
        (1.0, 1.0),
        [(5.0, 1.0), (8.0, 2.0), (1.0, 1.0), (2.0, 8.0), (1.0, 5.0)],
    )
    front_zero_ids = {id(population[1]), id(population[3])}

    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=10)
    selected = selector(population, 2)

    assert {id(individual) for individual in selected} == front_zero_ids


def test_sel_nsga_3_three_fronts_with_mid_critical_front_cutoff() -> None:
    front_0 = (10.0, 10.0)
    front_1 = (8.0, 8.0)
    front_2_a = (6.0, 2.0)
    front_2_b = (4.0, 4.0)
    front_2_c = (2.0, 6.0)

    population = _make_population(
        (1.0, 1.0),
        [front_2_b, front_0, front_2_c, front_1, front_2_a],
    )
    id_front_0 = id(population[1])
    id_front_1 = id(population[3])
    front_two_ids = {id(population[0]), id(population[2]), id(population[4])}

    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=19)
    selected = selector(population, 3)

    selected_ids = {id(individual) for individual in selected}
    assert len(selected) == 3
    assert id_front_0 in selected_ids
    assert id_front_1 in selected_ids
    assert len(selected_ids & front_two_ids) == 1


def test_sel_nsga_3_niching_prefers_under_represented_reference_direction() -> (
    None
):
    population = _make_population(
        (1.0, 1.0),
        [(0.0, 10.0), (10.0, 0.0), (0.2, 9.8)],
    )

    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=7)
    selected = selector(population, 2)

    selected_ids = {id(individual) for individual in selected}
    assert id(population[0]) in selected_ids
    assert id(population[1]) in selected_ids


def test_sel_nsga_3_crowded_niche_rho_greater_than_zero_selection() -> None:
    population = _make_population(
        (1.0, 1.0),
        [
            (0.0, 10.0),
            (10.0, 0.0),
            (1.0, 12.0),
            (12.0, 1.0),
            (5.0, 5.0),
        ],
    )
    selector = sel_nsga_3(objective_count=2, subdivisions=2, seed=33)
    selected = selector(population, 4)

    assert len(selected) == 4
    assert len({id(individual) for individual in selected}) == 4


def test_sel_nsga_3_flat_single_objective_axis_partial_degeneracy() -> None:
    population = _make_population(
        (1.0, 1.0, 1.0),
        [
            (1.0, 5.0, 9.0),
            (2.0, 5.0, 7.0),
            (4.0, 5.0, 6.0),
            (6.0, 5.0, 3.0),
            (8.0, 5.0, 1.0),
        ],
    )
    selector = sel_nsga_3(objective_count=3, subdivisions=3, seed=14)
    selected = selector(population, 3)

    assert len(selected) == 3
    assert len({id(individual) for individual in selected}) == 3


def test_sel_nsga_3_degenerate_identical_objectives_does_not_fail() -> None:
    population = _make_population(
        (1.0, 1.0, 1.0),
        [(2.0, 2.0, 2.0) for _ in range(6)],
    )
    selector = sel_nsga_3(
        objective_count=3,
        subdivisions=3,
        inner_subdivisions=2,
        inner_scale=0.5,
        seed=5,
    )

    selected = selector(population, 3)
    assert len(selected) == 3
    assert len({id(individual) for individual in selected}) == 3


def test_sel_nsga_3_two_layer_reference_points_selection() -> None:
    values = [
        (0.1, 0.8, 0.3),
        (0.8, 0.1, 0.4),
        (0.3, 0.4, 0.8),
        (0.5, 0.5, 0.5),
        (0.6, 0.2, 0.6),
        (0.2, 0.7, 0.5),
        (0.9, 0.4, 0.2),
        (0.4, 0.9, 0.3),
    ]
    population = _make_population((1.0, 1.0, 1.0), values)
    selector = sel_nsga_3(
        objective_count=3,
        subdivisions=3,
        inner_subdivisions=2,
        inner_scale=0.5,
        seed=64,
    )

    selected = selector(population, 5)
    assert len(selected) == 5
    assert len({id(individual) for individual in selected}) == 5


def test_sel_nsga_3_chunk_boundary_population_over_64() -> None:
    population_size = 75
    values = [
        (float(i), float(population_size - i), float((i % 7) * 0.5))
        for i in range(population_size)
    ]
    population = _make_population((1.0, 1.0, 1.0), values)

    selector = sel_nsga_3(objective_count=3, subdivisions=3, seed=101)
    selected = selector(population, 20)

    assert len(selected) == 20
    assert len({id(individual) for individual in selected}) == 20


def test_sel_nsga_3_reusing_operator_with_same_weights_and_non_mutation() -> (
    None
):
    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=21)

    population_first = _make_population(
        (1.0, 1.0),
        [(5.0, 1.0), (8.0, 2.0), (1.0, 1.0), (2.0, 8.0), (1.0, 5.0)],
    )
    snapshot_first = [id(ind) for ind in population_first]
    result_first = selector(population_first, 2)
    assert len(result_first) == 2
    assert [
        id(individual) for individual in population_first
    ] == snapshot_first

    population_second = _make_population(
        (1.0, 1.0),
        [(9.0, 9.0), (2.0, 7.0), (7.0, 2.0), (1.0, 1.0)],
    )
    result_second = selector(population_second, 2)
    assert len(result_second) == 2


def test_sel_nsga_3_reusing_with_different_weights_raises_value_error() -> (
    None
):
    selector = sel_nsga_3(objective_count=2, subdivisions=4, seed=21)

    population_a = _make_population((1.0, 1.0), [(1.0, 2.0), (2.0, 1.0)])
    population_b = _make_population((-1.0, -1.0), [(1.0, 2.0), (2.0, 1.0)])

    _ = selector(population_a, 1)
    with pytest.raises(ValueError):
        _ = selector(population_b, 1)


def test_sel_nsga_3_reproducible_with_same_seed() -> None:
    values = [
        (0.1, 0.9, 0.4),
        (0.8, 0.2, 0.5),
        (0.4, 0.5, 0.3),
        (0.7, 0.7, 0.2),
        (0.2, 0.3, 0.8),
        (0.9, 0.1, 0.7),
    ]
    population_1 = _make_population((1.0, 1.0, 1.0), values)
    population_2 = _make_population((1.0, 1.0, 1.0), values)

    first = sel_nsga_3(objective_count=3, subdivisions=3, seed=88)(
        population_1,
        3,
    )
    second = sel_nsga_3(objective_count=3, subdivisions=3, seed=88)(
        population_2,
        3,
    )

    assert [float(individual.genome[0]) for individual in first] == [
        float(individual.genome[0]) for individual in second
    ]


@given(
    population_size=st.integers(min_value=1, max_value=15),
    replace=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
    data=st.data(),
)
@settings(max_examples=30, deadline=None)
def test_sel_random_invariants(
    population_size: int,
    replace: bool,
    seed: int,
    data: st.DataObject,
) -> None:
    max_k = population_size * 2 if replace else population_size
    k = data.draw(st.integers(min_value=1, max_value=max_k))
    population = _make_population(
        (1.0, -1.0),
        [(float(i), float(-i)) for i in range(population_size)],
    )
    allowed_ids = {id(individual) for individual in population}

    selected = sel_random(seed=seed, replace=replace)(population, k)

    assert len(selected) == k
    assert all(id(individual) in allowed_ids for individual in selected)
    if not replace:
        assert len({id(individual) for individual in selected}) == k


@given(
    objective_count=st.integers(min_value=2, max_value=4),
    subdivisions=st.integers(min_value=1, max_value=3),
    use_inner=st.booleans(),
    population_size=st.integers(min_value=2, max_value=16),
    seed=st.integers(min_value=0, max_value=10_000),
    data=st.data(),
)
@settings(max_examples=25, deadline=None)
def test_sel_nsga_3_invariants(
    objective_count: int,
    subdivisions: int,
    use_inner: bool,
    population_size: int,
    seed: int,
    data: st.DataObject,
) -> None:
    k = data.draw(st.integers(min_value=1, max_value=population_size))
    weights = tuple(
        1.0 if sign else -1.0
        for sign in data.draw(
            st.lists(
                st.booleans(),
                min_size=objective_count,
                max_size=objective_count,
            )
        )
    )
    inner_subdivisions = 1 if use_inner else None
    coordinates = data.draw(
        st.lists(
            st.tuples(
                *(
                    st.floats(
                        min_value=-100.0,
                        max_value=100.0,
                        allow_nan=False,
                        allow_infinity=False,
                    )
                    for _ in range(objective_count)
                )
            ),
            min_size=population_size,
            max_size=population_size,
        )
    )

    population = _make_population(weights, coordinates)
    allowed_ids = {id(individual) for individual in population}

    selected = sel_nsga_3(
        objective_count=objective_count,
        subdivisions=subdivisions,
        inner_subdivisions=inner_subdivisions,
        inner_scale=0.5,
        seed=seed,
    )(population, k)

    assert len(selected) == k
    assert all(id(individual) in allowed_ids for individual in selected)
    assert len({id(individual) for individual in selected}) == k

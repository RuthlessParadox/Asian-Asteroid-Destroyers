from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    PopulationBatch,
    sel_nsga_3,
    sel_random,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.evokit import IndexArray, Weights


def _make_batch(
    fitness_values: list[list[float]],
    weights: Weights,
    *,
    fitness_valid: list[bool] | None = None,
    genome_length: int = 2,
) -> PopulationBatch:
    objective_count = len(weights)
    if not fitness_values:
        return PopulationBatch.empty(
            genome_length=genome_length,
            weights=weights,
        )
    values = np.asarray(fitness_values, dtype=np.float64).reshape(
        -1,
        objective_count,
    )
    size = values.shape[0]
    genomes = np.arange(size * genome_length, dtype=np.float64).reshape(
        size,
        genome_length,
    )
    if fitness_valid is None:
        valid_mask = np.ones(size, dtype=bool)
    else:
        valid_mask = np.asarray(fitness_valid, dtype=bool)
    return PopulationBatch(
        genomes=genomes,
        fitness_values=values,
        fitness_valid=valid_mask,
        weights=weights,
    )


def _assert_index_contract(
    indices: IndexArray,
    *,
    size: int,
    k: int,
    unique: bool = False,
) -> None:
    assert indices.dtype == np.intp
    assert indices.shape == (k,)
    assert np.all((indices >= 0) & (indices < size))
    if unique:
        assert len(set(indices.tolist())) == k  # pyright: ignore[reportAny]


@pytest.mark.parametrize(
    ("size", "k", "replace"),
    [
        (0, 1, True),
        (5, 0, True),
        (5, -2, False),
        (3, 4, False),
    ],
)
def test_sel_random_invalid_inputs_raise(
    size: int,
    k: int,
    replace: bool,
) -> None:
    sel = sel_random(seed=42, replace=replace)
    batch = _make_batch(
        fitness_values=[[i, 0.0] for i in range(size)],
        weights=(1.0, -1.0),
    )

    with pytest.raises(ValueError):
        _ = sel(batch, k)


@pytest.mark.parametrize(
    ("size", "k", "replace"),
    [
        (1, 1, True),
        (1, 1, False),
        (5, 3, False),
        (5, 5, False),
        (4, 12, True),
    ],
)
def test_sel_random_output_contract(
    size: int,
    k: int,
    replace: bool,
) -> None:
    sel = sel_random(seed=123, replace=replace)
    batch = _make_batch(
        fitness_values=[[i, -i] for i in range(size)],
        weights=(1.0, 1.0),
    )

    indices = sel(batch, k)
    _assert_index_contract(indices, size=size, k=k, unique=not replace)


def test_sel_random_seed_reproducibility_and_generator_advancement() -> None:
    batch = _make_batch(
        fitness_values=[[i, 0.0] for i in range(10)],
        weights=(1.0, -1.0),
    )

    first = sel_random(seed=99, replace=True)(batch, 8)
    second = sel_random(seed=99, replace=True)(batch, 8)
    assert np.array_equal(first, second)

    shared_rng = np.random.default_rng(99)
    sel = sel_random(seed=shared_rng, replace=False)
    draw_a = sel(batch, 4)
    draw_b = sel(batch, 4)
    assert not np.array_equal(draw_a, draw_b)


@pytest.mark.parametrize(
    ("objective_count", "subdivisions", "inner_subdivisions", "inner_scale"),
    [
        (1, 4, None, 0.5),
        (3, 0, None, 0.5),
        (3, 4, 0, 0.5),
        (3, 4, None, 0.0),
        (3, 4, None, 1.0),
        (3, 4, None, -0.2),
    ],
)
def test_sel_nsga_3_invalid_constructor_args_raise(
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


def test_sel_nsga_3_rejects_empty_and_out_of_range_k() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=3, seed=7)
    empty = PopulationBatch.empty(genome_length=2, weights=(1.0, -1.0))

    with pytest.raises(ValueError):
        _ = sel(empty, 1)

    batch = _make_batch(
        fitness_values=[[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]],
        weights=(1.0, -1.0),
    )
    for invalid_k in (0, -1, 4):
        with pytest.raises(ValueError):
            _ = sel(batch, invalid_k)


def test_sel_nsga_3_rejects_invalid_fitness_and_mismatched_objectives() -> (
    None
):
    sel = sel_nsga_3(objective_count=2, subdivisions=3, seed=7)

    invalid_batch = _make_batch(
        fitness_values=[[1.0, 2.0], [2.0, 1.0]],
        weights=(1.0, -1.0),
        fitness_valid=[True, False],
    )
    with pytest.raises(ValueError):
        _ = sel(invalid_batch, 1)

    wrong_dimensions_batch = _make_batch(
        fitness_values=[[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]],
        weights=(1.0, -1.0, 1.0),
    )
    with pytest.raises(ValueError):
        _ = sel(wrong_dimensions_batch, 1)


def test_sel_nsga_3_single_individual_and_full_batch() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=3, seed=3)

    single = _make_batch(fitness_values=[[4.0, 2.0]], weights=(-1.0, 1.0))
    single_pick = sel(single, 1)
    _assert_index_contract(single_pick, size=1, k=1, unique=True)
    assert single_pick.item(0) == 0

    batch = _make_batch(
        fitness_values=[[1.0, 5.0], [5.0, 1.0], [3.0, 3.0], [6.0, 6.0]],
        weights=(-1.0, -1.0),
    )
    full_pick = sel(batch, 4)
    _assert_index_contract(full_pick, size=4, k=4, unique=True)
    assert (
        set(full_pick.tolist())  # pyright: ignore[reportAny]
        == {0, 1, 2, 3}
    )


def test_sel_nsga_3_prefers_earlier_fronts_and_unique_indices() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=4, seed=11)
    batch = _make_batch(
        fitness_values=[
            [1.0, 5.0],
            [5.0, 1.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [6.0, 6.0],
        ],
        weights=(-1.0, -1.0),
    )

    chosen = sel(batch, 3)
    _assert_index_contract(chosen, size=5, k=3, unique=True)
    assert set(chosen.tolist()) == {0, 1, 2}  # pyright: ignore[reportAny]


def test_sel_nsga_3_critical_front_niching_spreads_across_regions() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=4, seed=17)
    batch = _make_batch(
        fitness_values=[
            [0.0, 10.0],
            [0.2, 9.8],
            [9.8, 0.2],
            [10.0, 0.0],
            [12.0, 12.0],
        ],
        weights=(-1.0, -1.0),
    )

    chosen = set(sel(batch, 2).tolist())  # pyright: ignore[reportAny]
    assert len(chosen) == 2
    assert chosen & {0, 1}
    assert chosen & {2, 3}


def test_sel_nsga_3_niching_balances_against_already_selected_front() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=4, seed=19)
    batch = _make_batch(
        fitness_values=[
            [0.0, 10.0],
            [0.1, 9.9],
            [0.2, 9.8],
            [10.0, 0.0],
            [20.0, 20.0],
        ],
        weights=(-1.0, -1.0),
    )

    chosen = set(sel(batch, 3).tolist())  # pyright: ignore[reportAny]
    assert {0, 3}.issubset(chosen)
    assert len(chosen) == 3


def test_sel_nsga_3_respects_weight_signs_and_cache_invalidation() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=3, seed=23)

    max_fitness_0_batch = _make_batch(
        fitness_values=[[10.0, 0.0], [0.0, 10.0], [1.0, 9.0]],
        weights=(1.0, -1.0),
    )
    assert sel(max_fitness_0_batch, 1).item(0) == 0

    max_fitness_1_batch = _make_batch(
        fitness_values=[[10.0, 0.0], [0.0, 10.0], [9.0, 1.0]],
        weights=(-1.0, 1.0),
    )
    assert sel(max_fitness_1_batch, 1).item(0) == 1


def test_sel_nsga_3_two_layer_mixed_signs_cache_invalidation() -> None:
    sel = sel_nsga_3(
        objective_count=3,
        subdivisions=2,
        inner_subdivisions=2,
        inner_scale=0.5,
        seed=777,
    )

    candidates: list[list[float]] = [
        [10.0, 0.0, 10.0],
        [0.0, 10.0, 0.0],
        [1.0, 9.0, 1.0],
        [9.0, 1.0, 9.0],
    ]
    pick_a = sel(_make_batch(candidates, weights=(1.0, -1.0, 1.0)), 1)
    pick_b = sel(_make_batch(candidates, weights=(-1.0, 1.0, -1.0)), 1)

    assert pick_a.item(0) == 0
    assert pick_b.item(0) == 1


def test_sel_nsga_3_generator_seed_and_int_determinism() -> None:
    shared_rng = np.random.default_rng(303)
    sel_generator = sel_nsga_3(
        objective_count=2,
        subdivisions=2,
        seed=shared_rng,
    )

    tied_front_batch = _make_batch(
        fitness_values=[[i, 10 - i] for i in range(10)],
        weights=(-1.0, -1.0),
    )
    generator_draw_a = sel_generator(tied_front_batch, 4)
    generator_draw_b = sel_generator(tied_front_batch, 4)
    _assert_index_contract(generator_draw_a, size=10, k=4, unique=True)
    _assert_index_contract(generator_draw_b, size=10, k=4, unique=True)
    assert not np.array_equal(generator_draw_a, generator_draw_b)

    generator_match_a = sel_nsga_3(
        objective_count=2,
        subdivisions=2,
        seed=np.random.default_rng(303),
    )(tied_front_batch, 4)
    generator_match_b = sel_nsga_3(
        objective_count=2,
        subdivisions=2,
        seed=np.random.default_rng(303),
    )(tied_front_batch, 4)
    assert np.array_equal(generator_match_a, generator_match_b)

    sel_int_a = sel_nsga_3(
        objective_count=3,
        subdivisions=2,
        inner_subdivisions=2,
        inner_scale=0.5,
        seed=303,
    )
    sel_int_b = sel_nsga_3(
        objective_count=3,
        subdivisions=2,
        inner_subdivisions=2,
        inner_scale=0.5,
        seed=303,
    )

    fitness_values: list[list[float]] = (  # pyright: ignore[reportAny]
        np.random.default_rng(5).uniform(0.0, 10.0, size=(18, 3)).tolist()
    )
    batch = _make_batch(
        fitness_values=fitness_values,
        weights=(-1.0, 1.0, -1.0),
    )

    int_picks_a = sel_int_a(batch, 7)
    int_picks_b = sel_int_b(batch, 7)
    assert np.array_equal(int_picks_a, int_picks_b)


def test_sel_nsga_3_degenerate_and_singular_front_stability() -> None:
    sel = sel_nsga_3(objective_count=3, subdivisions=3, seed=41)

    coplanar = _make_batch(
        fitness_values=[
            [0.0, 3.0, 0.0],
            [0.5, 2.5, 0.0],
            [1.0, 2.0, 0.0],
            [1.5, 1.5, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        weights=(-1.0, -1.0, -1.0),
    )
    picks_coplanar = sel(coplanar, 3)
    _assert_index_contract(picks_coplanar, size=6, k=3, unique=True)


def test_sel_nsga_3_multi_chunk_cross_front_dominance() -> None:
    sel = sel_nsga_3(objective_count=2, subdivisions=4, seed=55)
    size = 140
    fitness_values: list[list[float]] = [[i, 10 - i] for i in range(10)]
    fitness_values.extend([100.0 + i, 100.0] for i in range(10, size))
    batch = _make_batch(fitness_values=fitness_values, weights=(-1.0, -1.0))

    picks = sel(batch, 10)
    _assert_index_contract(picks, size=size, k=10, unique=True)
    assert set(picks.tolist()) == set(range(10))  # pyright: ignore[reportAny]

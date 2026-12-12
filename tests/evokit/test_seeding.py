import pytest

from asian_asteroid_destroyers.evokit import derive_generation_seed

_MAX_UINT32 = (1 << 32) - 1


def _assert_valid_seed(seed: int) -> None:
    assert type(seed) is int
    assert 1 <= seed <= _MAX_UINT32


@pytest.mark.parametrize(
    ("master_seed", "generation", "expected_field"),
    [
        (-1, 0, "master_seed"),
        (-42, 10, "master_seed"),
        (0, -1, "generation"),
        (10, -99, "generation"),
        (-1, -1, "master_seed"),
    ],
)
def test_negative_inputs_raise_value_error(
    master_seed: int,
    generation: int,
    expected_field: str,
) -> None:
    with pytest.raises(ValueError, match=expected_field):
        _ = derive_generation_seed(master_seed, generation)


@pytest.mark.parametrize(
    ("master_seed", "generation"),
    [
        (0, 0),
        (0, 1),
        (1, 0),
        (12345, 678),
        (1 << 31, 1),
        (1 << 32, 2),
        ((1 << 63) - 1, 10),
        (1 << 64, 1 << 32),
        (1 << 128, (1 << 64) + 7),
    ],
)
def test_seed_type_bounds_and_determinism(
    master_seed: int,
    generation: int,
) -> None:
    first = derive_generation_seed(master_seed, generation)
    second = derive_generation_seed(master_seed, generation)

    _assert_valid_seed(first)
    assert first == second


def test_generations_across_training_run_produce_distinct_seeds() -> None:
    master_seed = 2026
    seeds = [
        derive_generation_seed(master_seed, generation)
        for generation in range(1001)
    ]

    for seed in seeds:
        _assert_valid_seed(seed)

    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize("generation", [0, 1, 50, 500])
def test_different_master_seeds_produce_distinct_seeds(
    generation: int,
) -> None:
    master_seeds = [0, 1, 2, 7, 42, 1000, 1 << 32, 1 << 64]
    seeds = [
        derive_generation_seed(master_seed, generation)
        for master_seed in master_seeds
    ]

    for seed in seeds:
        _assert_valid_seed(seed)

    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize(
    ("first_arg", "second_arg"),
    [
        (0, 1),
        (1, 2),
        (10, 20),
        (123, 456),
        (1 << 32, 1),
    ],
)
def test_swapping_master_seed_and_generation_changes_seed(
    first_arg: int,
    second_arg: int,
) -> None:
    forward = derive_generation_seed(first_arg, second_arg)
    swapped = derive_generation_seed(second_arg, first_arg)

    _assert_valid_seed(forward)
    _assert_valid_seed(swapped)
    assert forward != swapped

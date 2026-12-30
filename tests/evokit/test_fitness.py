import math

import pytest

from asian_asteroid_destroyers.evokit import Fitness


def test_init_without_values_or_explicit_none_is_invalid() -> None:
    omitted = Fitness(weights=(1.0, -1.0))
    explicit_none = Fitness(weights=(1.0, -1.0), values=None)

    for fitness in (omitted, explicit_none):
        assert fitness.weights == (1.0, -1.0)
        assert fitness.values is None
        assert fitness.valid is False


@pytest.mark.parametrize(
    ("weights", "values"),
    [
        ((1.0,), (0.5,)),
        ((1.0, -1.0, 2.0), (1.0, -2.5, 0.0)),
        ((1.0, -1.0), (-0.0, 0.0)),
    ],
)
def test_init_with_matching_values_is_valid(
    weights: tuple[float, ...],
    values: tuple[float, ...],
) -> None:
    fitness = Fitness(weights=weights, values=values)

    assert fitness.weights == weights
    assert fitness.values == values
    assert fitness.valid is True


def test_init_delegates_validation_to_values_setter() -> None:
    with pytest.raises(ValueError, match=r"Mismatched dimensions"):
        _ = Fitness(weights=(1.0, -1.0), values=(1.0,))

    with pytest.raises(ValueError, match=r"finite"):
        _ = Fitness(weights=(1.0,), values=(math.nan,))


def test_values_setter_updates_overwrites_and_clears() -> None:
    fitness = Fitness(weights=(1.0, -1.0), values=(1.0, 2.0))

    fitness.values = (3.0, -4.0)
    assert fitness.values == (3.0, -4.0)
    assert fitness.valid is True

    fitness.values = None
    assert fitness.values is None
    assert fitness.valid is False


@pytest.mark.parametrize(
    "invalid_values",
    [
        (),
        (1.0,),
        (1.0, 2.0, 3.0),
    ],
)
def test_values_setter_rejects_mismatched_dimensions_atomically(
    invalid_values: tuple[float, ...],
) -> None:
    fitness = Fitness(weights=(1.0, -1.0), values=(2.0, -3.0))

    with pytest.raises(ValueError, match=r"Mismatched dimensions"):
        fitness.values = invalid_values

    assert fitness.values == (2.0, -3.0)
    assert fitness.valid is True


@pytest.mark.parametrize(
    "invalid_values",
    [
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-math.inf, 0.0),
    ],
)
def test_values_setter_rejects_non_finite_values_atomically(
    invalid_values: tuple[float, ...],
) -> None:
    fitness = Fitness(weights=(1.0, -1.0), values=(2.0, -3.0))

    with pytest.raises(ValueError, match=r"finite"):
        fitness.values = invalid_values

    assert fitness.values == (2.0, -3.0)
    assert fitness.valid is True


def test_invalidate_clears_values_and_is_idempotent() -> None:
    fitness = Fitness(weights=(1.0, -1.0), values=(1.0, 2.0))

    fitness.invalidate()
    assert fitness.values is None
    assert fitness.valid is False

    fitness.invalidate()
    assert fitness.values is None
    assert fitness.valid is False


def test_copy_valid_fitness_is_independent() -> None:
    original = Fitness(weights=(1.0, -1.0), values=(1.5, -2.5))
    copied = original.copy()

    assert copied is not original
    assert copied.weights == original.weights
    assert copied.values == original.values
    assert copied.valid is True

    copied.values = (9.0, 9.0)
    assert original.values == (1.5, -2.5)

    original.invalidate()
    assert original.valid is False
    assert copied.valid is True


def test_copy_invalid_fitness_preserves_none_values() -> None:
    original = Fitness(weights=(1.0, -1.0))
    copied = original.copy()

    assert copied is not original
    assert copied.weights == original.weights
    assert copied.values is None
    assert copied.valid is False


def test_repr_includes_class_weights_and_values() -> None:
    uninitialized = repr(Fitness(weights=(1.0, -1.0)))
    assert "Fitness(" in uninitialized
    assert "weights=(1.0, -1.0)" in uninitialized
    assert "values=None" in uninitialized

    populated = repr(Fitness(weights=(1.0, -1.0), values=(2.0, 3.0)))
    assert "Fitness(" in populated
    assert "values=(2.0, 3.0)" in populated

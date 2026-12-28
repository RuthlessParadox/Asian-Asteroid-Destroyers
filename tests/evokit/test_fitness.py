import math

import pytest

from asian_asteroid_destroyers.evokit import Fitness


def test_init_single_objective_defaults_to_invalid() -> None:
    for fitness in (Fitness((1.0,)), Fitness((1.0,), values=None)):
        assert fitness.weights == (1.0,)
        assert fitness.values is None
        assert fitness.valid is False


def test_init_multi_objective_with_initial_values() -> None:
    fitness = Fitness((1.0, -1.0, 0.0), values=(2.5, -3.0, 0.0))

    assert fitness.weights == (1.0, -1.0, 0.0)
    assert fitness.values == (2.5, -3.0, 0.0)
    assert fitness.valid is True


@pytest.mark.parametrize(
    "weights,match",
    [
        ((), "non-empty"),
        ((math.inf,), "finite"),
        ((-math.inf,), "finite"),
        ((1.0, math.nan), "finite"),
    ],
)
def test_init_rejects_invalid_weights(
    weights: tuple[float, ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = Fitness(weights)


@pytest.mark.parametrize(
    "values,match",
    [
        ((1.0,), "Mismatched dimensions"),
        ((math.inf, 1.0), "finite"),
        ((1.0, math.nan), "finite"),
    ],
)
def test_init_rejects_invalid_values_without_leaking_state(
    values: tuple[float, ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = Fitness((1.0, -1.0), values=values)


def test_values_setter_updates_and_clears_validity() -> None:
    fitness = Fitness((1.0, -1.0))

    fitness.values = (10.0, 5.0)
    assert fitness.values == (10.0, 5.0)
    assert fitness.valid is True

    fitness.values = (12.0, 4.0)
    assert fitness.values == (12.0, 4.0)
    assert fitness.valid is True

    fitness.values = None
    assert fitness.values is None
    assert fitness.valid is False


@pytest.mark.parametrize(
    "bad_values,match",
    [
        ((), "Mismatched dimensions"),
        ((1.0,), "Mismatched dimensions"),
        ((1.0, 2.0, 3.0), "Mismatched dimensions"),
        ((math.inf, 0.0), "finite"),
        ((-math.inf, 0.0), "finite"),
        ((math.nan, 0.0), "finite"),
        ((0.0, math.nan), "finite"),
    ],
)
def test_values_setter_rejects_invalid_values_and_preserves_state(
    bad_values: tuple[float, ...],
    match: str,
) -> None:
    fitness = Fitness((1.0, -1.0), values=(3.0, -2.0))

    with pytest.raises(ValueError, match=match):
        fitness.values = bad_values

    assert fitness.values == (3.0, -2.0)
    assert fitness.valid is True


def test_invalidate_resets_values_and_is_idempotent() -> None:
    fitness = Fitness((1.0, 1.0), values=(1.0, 2.0))

    fitness.invalidate()
    assert fitness.values is None
    assert fitness.valid is False

    fitness.invalidate()
    assert fitness.values is None
    assert fitness.valid is False


def test_repr_includes_class_weights_and_values() -> None:
    fitness = Fitness((1.0, -1.0))
    invalid_repr = repr(fitness)
    assert "Fitness" in invalid_repr
    assert "weights=(1.0, -1.0)" in invalid_repr
    assert "values=None" in invalid_repr

    fitness.values = (4.0, 2.0)
    valid_repr = repr(fitness)
    assert "Fitness" in valid_repr
    assert "weights=(1.0, -1.0)" in valid_repr
    assert "values=(4.0, 2.0)" in valid_repr

    fitness.invalidate()
    reset_repr = repr(fitness)
    assert "Fitness" in reset_repr
    assert "weights=(1.0, -1.0)" in reset_repr
    assert "values=None" in reset_repr

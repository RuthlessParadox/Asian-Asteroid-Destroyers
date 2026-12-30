from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from asian_asteroid_destroyers.evokit.weights import validate_weights

if TYPE_CHECKING:
    from collections.abc import Iterator


class _CustomIterable(Iterable[float]):
    _values: tuple[float, ...]

    def __init__(self, values: tuple[float, ...]) -> None:
        self._values = values

    @override
    def __iter__(self) -> Iterator[float]:
        return iter(self._values)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ((1.0,), (1.0,)),
        ((-1.0,), (-1.0,)),
        ((1.0, 1.0), (1.0, 1.0)),
        ((1.0, -2.5, 3.0), (1.0, -2.5, 3.0)),
        ([0.5, -0.25], (0.5, -0.25)),
        ([1, -2, 3], (1, -2, 3)),
        (
            (sys.float_info.max, -sys.float_info.max),
            (sys.float_info.max, -sys.float_info.max),
        ),
        (
            (sys.float_info.min, -sys.float_info.min),
            (sys.float_info.min, -sys.float_info.min),
        ),
        (_CustomIterable((2.0, -4.0)), (2.0, -4.0)),
    ],
)
def test_validate_weights_accepts_valid_inputs(
    weights: Iterable[float],
    expected: tuple[float, ...],
) -> None:
    result = validate_weights(weights)

    assert isinstance(result, tuple)
    assert result == expected


@pytest.mark.parametrize(
    "weights",
    [
        (),
        [],
        (x for x in ()),
        _CustomIterable(()),
    ],
)
def test_validate_weights_rejects_empty_inputs(
    weights: Iterable[float],
) -> None:
    with pytest.raises(
        ValueError,
        match=r"^Fitness weights must be non-empty",
    ):
        _ = validate_weights(weights)


@pytest.mark.parametrize(
    "weights",
    [
        (math.inf,),
        (-math.inf,),
        (math.nan,),
        (1.0, math.inf, -1.0),
        (math.inf, 0.0),
    ],
)
def test_validate_weights_rejects_non_finite_values(
    weights: Iterable[float],
) -> None:
    with pytest.raises(
        ValueError,
        match=r"^Fitness weights must be finite numbers",
    ):
        _ = validate_weights(weights)


@pytest.mark.parametrize(
    "weights",
    [
        (0.0,),
        (-0.0,),
        (0,),
        (1.0, 0.0, -1.0),
    ],
)
def test_validate_weights_rejects_zero_values(
    weights: Iterable[float],
) -> None:
    with pytest.raises(ValueError, match=r"^Fitness weights must be non-zero"):
        _ = validate_weights(weights)


def test_validate_weights_consumes_generator_once() -> None:
    def gen() -> Iterator[float]:
        yield 1.5
        yield -0.5

    stream = gen()
    result = validate_weights(stream)

    assert result == (1.5, -0.5)
    with pytest.raises(
        ValueError,
        match=r"^Fitness weights must be non-empty",
    ):
        _ = validate_weights(stream)


def test_validate_weights_propagates_iterator_errors() -> None:
    def failing_stream() -> Iterator[float]:
        yield 1.0
        message = "boom"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match=r"^boom$"):
        _ = validate_weights(failing_stream())

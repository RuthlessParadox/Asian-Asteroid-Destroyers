import math

import pytest

from asian_asteroid_destroyers.evokit import (
    get_clean_weight_string,
    reconstruct_weights,
)


def _assert_weights_match(
    actual: tuple[float, ...],
    expected: tuple[float, ...],
) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        if math.isnan(want):
            assert math.isnan(got)
        else:
            assert got == want
            assert math.copysign(1.0, got) == math.copysign(1.0, want)


def test_empty_weights_round_trip() -> None:
    encoded = get_clean_weight_string(())
    assert encoded == ""
    assert reconstruct_weights(encoded) == ()


@pytest.mark.parametrize(
    "weights",
    [
        (0.0,),
        (-0.0,),
        (1.0,),
        (-1.0,),
        (0.1, -0.25, 3.5),
        (1e-308, -1e-308, 1.7976931348623157e308),
        (5e-324, -5e-324),
        (1.0 / 3.0, -2.0 / 7.0, 0.12345678901234568),
    ],
)
def test_finite_weights_round_trip(weights: tuple[float, ...]) -> None:
    encoded = get_clean_weight_string(weights)
    assert isinstance(encoded, str)
    decoded = reconstruct_weights(encoded)
    _assert_weights_match(decoded, weights)


@pytest.mark.parametrize(
    "weights",
    [
        (math.inf,),
        (-math.inf,),
        (math.nan,),
        (-math.nan,),
        (math.inf, -0.5, math.nan, -math.inf, 2.25),
    ],
)
def test_special_floats_round_trip(weights: tuple[float, ...]) -> None:
    encoded = get_clean_weight_string(weights)
    decoded = reconstruct_weights(encoded)
    _assert_weights_match(decoded, weights)


@pytest.mark.parametrize(
    ("weights", "prefix"),
    [
        ((), "genome_"),
        ((0.25, -1.5), "genome_"),
        ((0.25, -1.5), "prefix__with__sep_"),
        ((0.25, -1.5), ""),
    ],
)
def test_prefix_round_trip(weights: tuple[float, ...], prefix: str) -> None:
    encoded = get_clean_weight_string(weights)
    prefixed_name = f"{prefix}{encoded}"
    decoded = reconstruct_weights(prefixed_name, prefix=prefix)
    _assert_weights_match(decoded, weights)


@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        ("other_1p0x0p0", "genome_"),
        ("other", "genome_"),
        ("genome___1p0x0p0", "genome_"),
    ],
)
def test_reconstruct_weights_rejects_bad_prefix_or_remainder(
    name: str, prefix: str
) -> None:
    with pytest.raises(ValueError):
        _ = reconstruct_weights(name, prefix=prefix)


@pytest.mark.parametrize(
    "invalid_weights",
    [
        (1,),
        (0,),
        (True,),
        (False,),
        (1.0, 2),
        ("0.5",),
        (None,),
    ],
)
def test_get_clean_weight_string_rejects_non_float(
    invalid_weights: tuple[object, ...],
) -> None:
    with pytest.raises(TypeError):
        _ = get_clean_weight_string(
            invalid_weights,  # type: ignore[bad-argument-type]  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parametrize(
    "malformed_name",
    [
        "__",
        "_",
        "__1p0x0p0",
        "1p0x0p0__",
        "1p0x0p0____n1p0x0p0",
        "no_separator_here",
        "1p0_missing_x",
        "1g0xp0",
        "1p0xz0",
        "1p0xq0",
        "1p0xpabc",  # type: ignore[SpellCheckingInspection]
        "1p0xm12a",
    ],
)
def test_reconstruct_weights_rejects_malformed_input(
    malformed_name: str,
) -> None:
    with pytest.raises(ValueError):
        _ = reconstruct_weights(malformed_name)

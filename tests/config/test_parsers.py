from __future__ import annotations

import argparse
import math
from pathlib import Path

import pytest

from asian_asteroid_destroyers.config import (
    parse_bool,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_path,
    parse_positive_float,
    parse_positive_int,
    parse_probability,
    parse_seaborn_context,
    parse_seaborn_palette,
    parse_seaborn_style,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.5", 1.5),
        ("0.001", 0.001),
        (" 3.25\n", 3.25),
        ("1e-5", 1e-5),
        ("2.5e2", 250.0),
        ("1_000.5", 1000.5),
        ("5e-324", 5e-324),
    ],
)
def test_parse_positive_float_valid(raw: str, expected: float) -> None:
    result = parse_positive_float(raw)
    assert result == pytest.approx(expected)
    assert type(result) is float


def test_parse_positive_float_allows_inf_and_nan() -> None:
    inf_result = parse_positive_float("inf")
    assert math.isinf(inf_result) and inf_result > 0
    assert type(inf_result) is float

    nan_result = parse_positive_float("nan")
    assert math.isnan(nan_result)
    assert type(nan_result) is float


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("0", r"positive float"),
        ("0.0", r"positive float"),
        ("+0.0", r"positive float"),
        ("-0.0", r"positive float"),
        ("-0.0001", r"positive float"),
        ("-1.0", r"positive float"),
        ("-1e-5", r"positive float"),
        ("-inf", r"positive float"),
        ("1e-324", r"positive float"),
        ("abc", r"invalid float value"),
        ("", r"invalid float value"),
        ("   ", r"invalid float value"),
        ("1,234.5", r"invalid float value"),
    ],
)
def test_parse_positive_float_invalid(raw: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        _ = parse_positive_float(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1),
        ("42", 42),
        (" 10 ", 10),
        ("1_000", 1000),
    ],
)
def test_parse_positive_int_valid(raw: str, expected: int) -> None:
    result = parse_positive_int(raw)
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("0", r"positive integer"),
        ("-1", r"positive integer"),
        ("-100", r"positive integer"),
        ("abc", r"invalid int value"),
        ("", r"invalid int value"),
        ("   ", r"invalid int value"),
        ("1.0", r"invalid int value"),
        ("1.5", r"invalid int value"),
    ],
)
def test_parse_positive_int_invalid(raw: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        _ = parse_positive_int(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0),
        ("+0", 0),
        ("-0", 0),
        ("1", 1),
        (" 25 ", 25),
        ("1_000", 1000),
    ],
)
def test_parse_non_negative_int_valid(raw: str, expected: int) -> None:
    result = parse_non_negative_int(raw)
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("-1", r"non-negative integer"),
        ("-42", r"non-negative integer"),
        ("abc", r"invalid int value"),
        ("", r"invalid int value"),
        ("0.0", r"invalid int value"),
    ],
)
def test_parse_non_negative_int_invalid(raw: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        _ = parse_non_negative_int(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0.0),
        ("0.0", 0.0),
        ("-0.0", 0.0),
        ("1.5", 1.5),
        (" 3.25\n", 3.25),
        ("1e-5", 1e-5),
        ("1_000.5", 1000.5),
    ],
)
def test_parse_non_negative_float_valid(raw: str, expected: float) -> None:
    result = parse_non_negative_float(raw)
    assert result == pytest.approx(expected)
    assert type(result) is float


def test_parse_non_negative_float_allows_inf_and_nan() -> None:
    inf_result = parse_non_negative_float("inf")
    assert math.isinf(inf_result) and inf_result > 0

    nan_result = parse_non_negative_float("nan")
    assert math.isnan(nan_result)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("-0.0001", r"non-negative float"),
        ("-1.0", r"non-negative float"),
        ("-1e-5", r"non-negative float"),
        ("-inf", r"non-negative float"),
        ("abc", r"invalid float value"),
        ("", r"invalid float value"),
        ("   ", r"invalid float value"),
    ],
)
def test_parse_non_negative_float_invalid(raw: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        _ = parse_non_negative_float(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0.0),
        ("0.0", 0.0),
        ("-0.0", 0.0),
        ("1", 1.0),
        ("1.0", 1.0),
        ("0.5", 0.5),
        (" 0.25 ", 0.25),
        ("5e-1", 0.5),
        ("0.000001", 1e-6),
        ("0.999999", 0.999999),
        ("1e-324", 0.0),
    ],
)
def test_parse_probability_valid(raw: str, expected: float) -> None:
    result = parse_probability(raw)
    assert result == pytest.approx(expected, abs=1e-12)
    assert type(result) is float


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("-0.001", r"\[0\.0, 1\.0\]|between 0\.0 and 1\.0"),
        ("1.001", r"\[0\.0, 1\.0\]|between 0\.0 and 1\.0"),
        ("-1e-9", r"\[0\.0, 1\.0\]|between 0\.0 and 1\.0"),
        ("1.0000001", r"\[0\.0, 1\.0\]|between 0\.0 and 1\.0"),
        ("abc", r"Expected a probability"),
        ("", r"Expected a probability"),
    ],
)
def test_parse_probability_invalid(raw: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        _ = parse_probability(raw)


@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "NaN"])
def test_parse_probability_rejects_non_finite(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"between 0\.0 and 1\.0",
    ):
        _ = parse_probability(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("true", True),
        ("yes", True),
        ("on", True),
        ("TRUE", True),
        ("  YeS\t", True),
        ("\u00a0true\u00a0", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
        ("False", False),
        ("\n no ", False),
        ("\u2003false\u2003", False),
    ],
)
def test_parse_bool_valid(raw: str, expected: bool) -> None:
    result = parse_bool(raw)
    assert result is expected
    assert type(result) is bool


@pytest.mark.parametrize(
    "raw",
    ["2", "-1", "t", "f", "y", "n", "trueish", "", "   "],
)
def test_parse_bool_invalid(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"Expected a boolean value",
    ):
        _ = parse_bool(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "output.parquet",
        "artifacts/checkpoints/gen_10.json",
        ".env",
        " leading/space",
        " ./dir/file.txt ",
    ],
)
def test_parse_path_valid(raw: str) -> None:
    result = parse_path(raw)
    assert result == Path(raw)
    assert isinstance(result, Path)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        " ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        "\u00a0",
        "\u2003",
    ],
)
def test_parse_path_invalid(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"non-empty path",
    ):
        _ = parse_path(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("white", "white"),
        ("dark", "dark"),
        ("whitegrid", "whitegrid"),
        ("darkgrid", "darkgrid"),
        ("ticks", "ticks"),
        ("  WhiteGrid  ", "whitegrid"),
        ("TICKS", "ticks"),
        ("\u00a0dark\u00a0", "dark"),
    ],
)
def test_parse_seaborn_style_valid(raw: str, expected: str) -> None:
    assert parse_seaborn_style(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["paper", "notebook", "deep", "invalid", "", "   "],
)
def test_parse_seaborn_style_invalid(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"Expected a seaborn style",
    ):
        _ = parse_seaborn_style(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("paper", "paper"),
        ("notebook", "notebook"),
        ("talk", "talk"),
        ("poster", "poster"),
        ("  TALK ", "talk"),
        ("Poster", "poster"),
        ("\u2003paper\u2003", "paper"),
    ],
)
def test_parse_seaborn_context_valid(raw: str, expected: str) -> None:
    assert parse_seaborn_context(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["white", "dark", "ticks", "deep", "invalid", "", "   "],
)
def test_parse_seaborn_context_invalid(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"Expected a seaborn context",
    ):
        _ = parse_seaborn_context(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("deep", "deep"),
        ("deep6", "deep6"),
        ("muted", "muted"),
        ("muted6", "muted6"),
        ("pastel", "pastel"),
        ("pastel6", "pastel6"),
        ("bright", "bright"),
        ("bright6", "bright6"),
        ("dark", "dark"),
        ("dark6", "dark6"),
        ("colorblind", "colorblind"),
        ("colorblind6", "colorblind6"),
        ("  ColorBlind6  ", "colorblind6"),
        ("MUTED", "muted"),
        ("\u00a0colorblind\u00a0", "colorblind"),
    ],
)
def test_parse_seaborn_palette_valid(raw: str, expected: str) -> None:
    assert parse_seaborn_palette(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["paper", "ticks", "deep7", "viridis", "invalid", "", "   "],
)
def test_parse_seaborn_palette_invalid(raw: str) -> None:
    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"Expected a seaborn palette",
    ):
        _ = parse_seaborn_palette(raw)

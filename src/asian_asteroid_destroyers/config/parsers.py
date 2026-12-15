from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING

from asian_asteroid_destroyers.plotting import (
    is_seaborn_context,
    is_seaborn_palette,
    is_seaborn_style,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.plotting import (
        SeabornContext,
        SeabornPalette,
        SeabornStyle,
    )


def parse_positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: '{value}'")

    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            f"Value must be positive integer (got {parsed})."
        )
    return parsed


def parse_non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: '{value}'")

    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"Value must be non-negative integer (got {parsed})."
        )
    return parsed


def parse_positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: '{value}'")

    if parsed <= 0.0:
        raise argparse.ArgumentTypeError(
            f"Value must be a positive float (got {parsed})."
        )
    return parsed


def parse_non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: '{value}'")

    if parsed < 0.0:
        raise argparse.ArgumentTypeError(
            f"Value must be a non-negative float (got {parsed})."
        )
    return parsed


def parse_probability(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Expected a probability in [0.0, 1.0], got: '{value}'"
        )

    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise argparse.ArgumentTypeError(
            f"Probability must be between 0.0 and 1.0 inclusive (got {value})."
        )

    return parsed


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Expected a boolean value (true/false), got: '{value}'"
    )


def parse_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError(
            "Expected a non-empty path, got empty value."
        )
    return Path(value)


def parse_seaborn_style(value: str) -> SeabornStyle:
    normalized = value.strip().lower()
    if not is_seaborn_style(normalized):
        raise argparse.ArgumentTypeError(
            f"Expected a seaborn style, got: '{value}'"
        )
    return normalized


def parse_seaborn_context(value: str) -> SeabornContext:
    normalized = value.strip().lower()
    if not is_seaborn_context(normalized):
        raise argparse.ArgumentTypeError(
            f"Expected a seaborn context, got: '{value}'"
        )
    return normalized


def parse_seaborn_palette(value: str) -> SeabornPalette:
    normalized = value.strip().lower()
    if not is_seaborn_palette(normalized):
        raise argparse.ArgumentTypeError(
            f"Expected a seaborn palette, got: '{value}'"
        )
    return normalized

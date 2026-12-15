from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

CANONICAL_NON_NEGATIVE_INT_PATTERN = r"0|[1-9]\d*"

DEFAULT_GENERATION_PATTERN: re.Pattern[str] = re.compile(
    rf"\A.+_gen_(?P<generation>{CANONICAL_NON_NEGATIVE_INT_PATTERN})"
    + r"(?:\.[^.]+)+\Z"
)


def extract_generation_number(
    path: str | os.PathLike[str],
    *,
    pattern: re.Pattern[str] = DEFAULT_GENERATION_PATTERN,
    expected_format: str | None = None,
) -> int:
    path = Path(path)
    match = pattern.fullmatch(path.name)
    if match is None:
        hint = (
            f" Ensure file follows the '{expected_format}' convention."
            if expected_format is not None
            else ""
        )
        raise ValueError(
            "Malformed or corrupted checkpoint filename encountered: "
            + f"'{path.name}'.{hint}"
        )

    try:
        raw_generation = match.group("generation")
    except IndexError as error:
        raise ValueError(
            f"Custom pattern for filename '{path.name}' is missing "
            + "required group 'generation'."
        ) from error

    try:
        return int(raw_generation)
    except ValueError as error:
        raise ValueError(
            f"Invalid generation token '{raw_generation}' in filename "
            + f"'{path.name}'."
        ) from error

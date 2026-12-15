from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from .parsing import (
    CANONICAL_NON_NEGATIVE_INT_PATTERN,
    extract_generation_number,
)

if TYPE_CHECKING:
    import os

EMERGENCY_RUNTIME_FILENAME = "emergency_runtime.pkl.gz"
PERIODIC_RUNTIME_PREFIX = "runtime_gen_"
PERIODIC_RUNTIME_SUFFIX = ".pkl.gz"
PERIODIC_RUNTIME_PATTERN = (
    f"{PERIODIC_RUNTIME_PREFIX}*{PERIODIC_RUNTIME_SUFFIX}"
)
PERIODIC_RUNTIME_FILENAME_TEMPLATE = (
    f"{PERIODIC_RUNTIME_PREFIX}<integer>{PERIODIC_RUNTIME_SUFFIX}"
)
PERIODIC_RUNTIME_REGEX: re.Pattern[str] = re.compile(
    rf"\A{re.escape(PERIODIC_RUNTIME_PREFIX)}"
    + rf"(?P<generation>{CANONICAL_NON_NEGATIVE_INT_PATTERN})"
    + rf"{re.escape(PERIODIC_RUNTIME_SUFFIX)}\Z"
)


def iter_periodic_runtime_files(
    directory: str | os.PathLike[str],
) -> list[Path]:
    root = Path(directory)
    return [
        candidate
        for candidate in root.glob(PERIODIC_RUNTIME_PATTERN)
        if candidate.is_file()
        and PERIODIC_RUNTIME_REGEX.fullmatch(candidate.name) is not None
    ]


def get_periodic_runtime_filename(generation: int) -> str:
    if isinstance(generation, bool):
        raise TypeError(
            f"'generation' must be an int, got {type(generation).__name__}."
        )
    if generation < 0:
        raise ValueError(
            f"'generation' must be non-negative (>= 0), got {generation}."
        )
    return f"{PERIODIC_RUNTIME_PREFIX}{generation}{PERIODIC_RUNTIME_SUFFIX}"


def parse_periodic_runtime_generation(path: str | os.PathLike[str]) -> int:
    return extract_generation_number(
        path,
        pattern=PERIODIC_RUNTIME_REGEX,
        expected_format=PERIODIC_RUNTIME_FILENAME_TEMPLATE,
    )

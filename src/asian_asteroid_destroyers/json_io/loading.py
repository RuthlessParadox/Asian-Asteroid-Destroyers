from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

JsonObject = dict[str, object]


def load_json_file(
    path: str | os.PathLike[str],
    context: str = "JSON file",
) -> object:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"{context} not found: {file_path}")

    with file_path.open(encoding="utf-8") as file:
        return json.load(file)  # pyright: ignore[reportAny]


def expect_object(value: object, context: str) -> JsonObject:
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object for {context}.")
    result: JsonObject = {}
    for (
        raw_key,  # pyright: ignore[reportUnknownVariableType]
        raw_item,  # pyright: ignore[reportUnknownVariableType]
    ) in value.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"Expected string object keys for {context}.")
        result[raw_key] = raw_item
    return result


def expect_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"Expected JSON list for {context}.")
    return value  # pyright: ignore[reportUnknownVariableType]


def expect_str(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string for {context}.")
    return value


def expect_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean for {context}.")
    return value


def expect_int(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {context}.")
    return value


def expect_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected finite number for {context}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected finite number for {context}.")
    return result


def expect_optional_float(value: object, context: str) -> float | None:
    if value is None:
        return None
    return expect_float(value, context)


def expect_pair_floats(value: object, context: str) -> tuple[float, float]:
    items = expect_list(value, context)
    if len(items) != 2:
        raise ValueError(f"Expected 2-element numeric list for {context}.")
    return (
        expect_float(items[0], f"{context}[0]"),
        expect_float(items[1], f"{context}[1]"),
    )


def expect_pair_ints(value: object, context: str) -> tuple[int, int]:
    items = expect_list(value, context)
    if len(items) != 2:
        raise ValueError(f"Expected 2-element integer list for {context}.")
    return (
        expect_int(items[0], f"{context}[0]"),
        expect_int(items[1], f"{context}[1]"),
    )

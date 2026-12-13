from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import tomli

if TYPE_CHECKING:
    import os


def load_tool_table(
    config_path: str | os.PathLike[str],
    section_path: tuple[str, ...],
) -> dict[str, object]:
    if not section_path:
        raise ValueError("section_path cannot be empty.")

    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Required configuration file missing: {resolved_path}"
        )

    with open(resolved_path, "rb") as file:
        toml_data = tomli.load(file)

    raw_tool = toml_data.get("tool", {})  # pyright: ignore[reportAny]
    if not isinstance(raw_tool, dict):
        table_label = ".".join(["tool", section_path[0]])
        raise KeyError(
            f"Missing required [{table_label}] table in {resolved_path}"
        )
    current: dict[  # pyright: ignore[reportUnknownVariableType]
        str, object
    ] = raw_tool
    traversed: list[str] = ["tool"]

    for part in section_path:
        traversed.append(part)
        next_object = current.get(part)
        if not isinstance(next_object, dict):
            table_label = ".".join(traversed)
            raise KeyError(
                f"Missing required [{table_label}] table in {resolved_path}"
            )
        current = next_object  # pyright: ignore[reportUnknownVariableType]

    return current

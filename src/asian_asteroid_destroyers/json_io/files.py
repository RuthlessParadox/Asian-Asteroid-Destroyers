from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os


def load_json_file(
    path: str | os.PathLike[str],
    context: str = "JSON file",
) -> object:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"{context} not found: {file_path}")

    with file_path.open(encoding="utf-8") as file:
        return json.load(file)  # pyright: ignore[reportAny]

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
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{context} not found: {path}")

    with path.open(encoding="utf-8") as file:
        return json.load(file)  # pyright: ignore[reportAny]

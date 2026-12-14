from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os


def extract_generation_number(path: str | os.PathLike[str]) -> int:
    path = Path(path)
    try:
        raw_generation = path.stem.split("_gen_")[1].split(".")[0]
        return int(raw_generation)
    except (IndexError, ValueError) as error:
        raise ValueError(
            "Malformed or corrupted checkpoint filename encountered: "
            + f"'{path.name}'. Ensure file follows the "
            + "'runtime_gen_<integer>.pkl.gz' convention."
        ) from error

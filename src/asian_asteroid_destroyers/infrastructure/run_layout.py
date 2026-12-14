from __future__ import annotations

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

POINTER_FILENAME = "active_checkpoint.txt"


def create_experiment_directory(
    base_directory: str | os.PathLike[str] = "./data",
) -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_directory = Path(base_directory) / f"run_{timestamp}"
    run_directory.mkdir(parents=True, exist_ok=True)
    return run_directory


def update_active_pointer(
    directory: str | os.PathLike[str],
    current_checkpoint_name: str,
) -> None:
    directory = Path(directory)
    pointer_path = directory / POINTER_FILENAME
    temp_pointer = pointer_path.with_suffix(".tmp")
    _ = temp_pointer.write_text(current_checkpoint_name, encoding="utf-8")
    _ = temp_pointer.replace(pointer_path)

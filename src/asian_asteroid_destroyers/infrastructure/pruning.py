from __future__ import annotations

from typing import TYPE_CHECKING

from .recorder_artifacts import RECORDER_ARTIFACTS
from .runtime_checkpoints import (
    get_periodic_runtime_filename,
    iter_periodic_runtime_files,
    parse_periodic_runtime_generation,
)

if TYPE_CHECKING:
    import os
    from pathlib import Path


def _delete_generation_files(directory: Path, generation: int) -> None:
    targets = [
        directory / get_periodic_runtime_filename(generation),
        *(
            spec.path(directory, "periodic", generation=generation)
            for spec in RECORDER_ARTIFACTS
        ),
    ]
    for target in targets:
        try:
            target.unlink(missing_ok=True)
        except OSError as error:
            print(
                f"Warning: Could not prune intermediate asset {target.name}: "
                + f"{error}"
            )


def prune_periodic_checkpoints(
    directory: str | os.PathLike[str],
    *,
    current_generation: int,
    save_interval: int,
    milestone_interval: int,
) -> None:
    for file_path in iter_periodic_runtime_files(directory):
        try:
            past_generation = parse_periodic_runtime_generation(file_path)
        except ValueError as error:
            print(
                "Warning: Skipping checkpoint file "
                + f"'{file_path.name}' during pruning: {error}"
            )
            continue

        if past_generation % milestone_interval == 0:
            continue
        if past_generation == current_generation:
            continue
        if past_generation == current_generation - save_interval:
            continue

        _delete_generation_files(file_path.parent, past_generation)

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


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(
            f"'{name}' must be an int, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"'{name}' must be non-negative (>= 0), got {value}.")


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool):
        raise TypeError(
            f"'{name}' must be an int, got {type(value).__name__}."
        )
    if value <= 0:
        raise ValueError(f"'{name}' must be positive (> 0), got {value}.")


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
    _validate_non_negative_int(current_generation, "current_generation")
    _validate_positive_int(save_interval, "save_interval")
    _validate_positive_int(milestone_interval, "milestone_interval")

    for file_path in iter_periodic_runtime_files(directory):
        past_generation = parse_periodic_runtime_generation(file_path)

        if past_generation % milestone_interval == 0:
            continue
        if past_generation == current_generation:
            continue
        if past_generation == current_generation - save_interval:
            continue

        _delete_generation_files(file_path.parent, past_generation)

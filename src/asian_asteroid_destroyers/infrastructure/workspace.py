from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from asian_asteroid_destroyers.evokit import HistoryLogger, Logbook, TimeSaver

from .parsing import (
    CANONICAL_NON_NEGATIVE_INT_PATTERN,
    extract_generation_number,
)

if TYPE_CHECKING:
    import os

    from asian_asteroid_destroyers.evokit import TrainingResult

POINTER_FILENAME = "active_checkpoint.txt"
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

ArtifactMode = Literal["periodic", "emergency", "final"]
RecorderSlot = Literal["logbook", "history_logger", "time_saver"]
PersistableRecorder = Logbook | HistoryLogger | TimeSaver


@dataclass(frozen=True)
class RecorderArtifactSpec:
    slot: RecorderSlot
    stem: str
    label: str

    def filename(
        self,
        mode: ArtifactMode,
        generation: int | None = None,
    ) -> str:
        match mode:
            case "periodic":
                if generation is None:
                    raise ValueError(
                        "Periodic artifact filename requires 'generation'."
                    )
                return f"{self.stem}_gen_{generation}.parquet"
            case "emergency":
                return f"emergency_{self.stem}.parquet"
            case "final":
                return f"final_{self.stem}.parquet"

    def path(
        self,
        directory: Path,
        mode: ArtifactMode,
        generation: int | None = None,
    ) -> Path:
        return directory / self.filename(mode, generation=generation)


RECORDER_ARTIFACTS: tuple[RecorderArtifactSpec, ...] = (
    RecorderArtifactSpec(
        slot="logbook",
        stem="logbook",
        label="Metrics logbook",
    ),
    RecorderArtifactSpec(
        slot="history_logger",
        stem="history",
        label="Hall of fame history",
    ),
    RecorderArtifactSpec(
        slot="time_saver",
        stem="times",
        label="Training times",
    ),
)


def _get_recorder_from_result(
    result: TrainingResult,
    slot: RecorderSlot,
) -> PersistableRecorder | None:
    match slot:
        case "logbook":
            return result.logbook
        case "history_logger":
            return result.history_logger
        case "time_saver":
            return result.time_saver


def iter_active_recorders(
    result: TrainingResult,
) -> list[tuple[RecorderArtifactSpec, PersistableRecorder]]:
    active: list[tuple[RecorderArtifactSpec, PersistableRecorder]] = []
    for spec in RECORDER_ARTIFACTS:
        recorder = _get_recorder_from_result(result, spec.slot)
        if recorder is not None:
            active.append((spec, recorder))
    return active


def iter_periodic_runtime_files(
    directory: str | os.PathLike[str],
) -> list[Path]:
    directory = Path(directory)
    return [
        candidate
        for candidate in directory.glob(PERIODIC_RUNTIME_PATTERN)
        if candidate.is_file()
    ]


def create_experiment_directory(base_directory: str | Path = "./data") -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_directory = Path(base_directory) / f"run_{timestamp}"
    run_directory.mkdir(parents=True, exist_ok=True)
    return run_directory


def update_active_pointer(
    directory: Path,
    current_checkpoint_name: str,
) -> None:
    pointer_path = directory / POINTER_FILENAME
    try:
        temp_pointer = pointer_path.with_suffix(".tmp")
        _ = temp_pointer.write_text(current_checkpoint_name, encoding="utf-8")
        _ = temp_pointer.replace(pointer_path)
    except OSError as error:
        print(f"Warning: Could not rotate active checkpoint pointer: {error}")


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

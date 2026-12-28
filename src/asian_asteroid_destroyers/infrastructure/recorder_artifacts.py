from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar

from asian_asteroid_destroyers.evokit import HistoryLogger, Logbook, TimeSaver

if TYPE_CHECKING:
    from pathlib import Path

    from asian_asteroid_destroyers.evokit import TrainingResult

GenomeT = TypeVar("GenomeT")

ArtifactMode = Literal["periodic", "emergency", "final"]
RecorderSlot = Literal["logbook", "history_logger", "time_saver"]
PersistableRecorder = Logbook | HistoryLogger[GenomeT] | TimeSaver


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
    result: TrainingResult[GenomeT],
    slot: RecorderSlot,
) -> Logbook | HistoryLogger[GenomeT] | TimeSaver | None:
    match slot:
        case "logbook":
            return result.logbook
        case "history_logger":
            return result.history_logger
        case "time_saver":
            return result.time_saver


def iter_active_recorders(
    result: TrainingResult[GenomeT],
) -> list[tuple[RecorderArtifactSpec, PersistableRecorder[GenomeT]]]:
    active: list[
        tuple[RecorderArtifactSpec, PersistableRecorder[GenomeT]]
    ] = []
    for spec in RECORDER_ARTIFACTS:
        recorder = _get_recorder_from_result(result, spec.slot)
        if recorder is not None:
            active.append((spec, recorder))
    return active

from __future__ import annotations

import gzip
import importlib
import pickle
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Generic, TypeGuard, TypeVar

import numpy as np
import polars as pl

from asian_asteroid_destroyers.evokit import (
    Gene,
    HistoryLogger,
    Logbook,
    TimeSaver,
    TrainingResult,
)

from .opponent_pools import POOL_DIRECTORY_NAME, require_opponent_pool_epoch
from .recorder_artifacts import RECORDER_ARTIFACTS
from .run_layout import POINTER_FILENAME
from .runtime_checkpoints import (
    EMERGENCY_RUNTIME_FILENAME,
    iter_periodic_runtime_files,
    parse_periodic_runtime_generation,
)

if TYPE_CHECKING:
    from pathlib import Path

    from asian_asteroid_destroyers.evokit import EvolutionAlgorithm

    from .checkpointing import CheckpointPayload
    from .recorder_artifacts import (
        ArtifactMode,
        PersistableRecorder,
        RecorderSlot,
    )

GenomeT = TypeVar("GenomeT")


@dataclass(frozen=True, slots=True)
class ResumptionWorkspace(Generic[GenomeT]):
    algorithm: EvolutionAlgorithm[GenomeT]
    last_generation: int
    pool_epoch: int
    saved_state: TrainingResult[GenomeT]
    rng: np.random.Generator
    master_seed: int


_RECORDER_FACTORIES: dict[
    RecorderSlot,
    Callable[[], PersistableRecorder[list[Gene]]],
] = {
    "logbook": Logbook,
    "history_logger": HistoryLogger[list[Gene]],
    "time_saver": TimeSaver,
}


def _is_logbook(
    recorder: PersistableRecorder[GenomeT] | None,
) -> TypeGuard[Logbook | None]:
    return recorder is None or isinstance(recorder, Logbook)


def _is_history_logger(
    recorder: PersistableRecorder[GenomeT] | None,
) -> TypeGuard[HistoryLogger[GenomeT] | None]:
    return recorder is None or isinstance(recorder, HistoryLogger)


def _is_time_saver(
    recorder: PersistableRecorder[GenomeT] | None,
) -> TypeGuard[TimeSaver | None]:
    return recorder is None or isinstance(recorder, TimeSaver)


def _load_algorithm(path_str: str) -> EvolutionAlgorithm[GenomeT]:
    try:
        module_path, function_name = path_str.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, function_name)  # pyright: ignore[reportAny]
    except (ValueError, AttributeError, ModuleNotFoundError) as error:
        raise ImportError(
            "Failed to dynamically import the target evolution module "
            + f"from checkpoint: {path_str}"
        ) from error


def _resolve_checkpoint_path(experiment_directory: Path) -> Path:
    pointer_path = experiment_directory / POINTER_FILENAME
    if pointer_path.exists():
        checkpoint_name = pointer_path.read_text(encoding="utf-8").strip()
        return experiment_directory / checkpoint_name

    pkl_files = iter_periodic_runtime_files(experiment_directory)
    emergency_file = experiment_directory / EMERGENCY_RUNTIME_FILENAME

    if not pkl_files and not emergency_file.exists():
        raise FileNotFoundError(
            f"No valid state snapshots detected in {experiment_directory}"
        )

    if emergency_file.exists():
        return emergency_file

    return max(pkl_files, key=parse_periodic_runtime_generation)


def _hydrate_single_recorder(
    artifact_path: Path,
    factory: Callable[[], PersistableRecorder[GenomeT]],
) -> PersistableRecorder[GenomeT] | None:
    if not artifact_path.exists():
        return None

    recorder = factory()
    dataframe = pl.read_parquet(
        artifact_path,  # type: ignore[arg-type]
        memory_map=True,  # type: ignore[arg-type]
        low_memory=True,  # type: ignore[arg-type]
    )
    recorder.hydrate(dataframe)
    return recorder


def _hydrate_recorders(
    experiment_directory: Path,
    mode: ArtifactMode,
    generation: int | None,
) -> tuple[
    Logbook | None,
    HistoryLogger[list[Gene]] | None,
    TimeSaver | None,
]:
    hydrated: dict[RecorderSlot, PersistableRecorder[list[Gene]] | None] = {}
    for spec in RECORDER_ARTIFACTS:
        artifact_path = spec.path(
            experiment_directory,
            mode,
            generation=generation,
        )
        hydrated[spec.slot] = _hydrate_single_recorder(
            artifact_path,
            _RECORDER_FACTORIES[spec.slot],
        )

    logbook = hydrated.get("logbook")
    history_logger = hydrated.get("history_logger")
    time_saver = hydrated.get("time_saver")

    if not _is_logbook(logbook):
        raise TypeError("Hydrated 'logbook' has an unexpected type.")
    if not _is_history_logger(history_logger):
        raise TypeError("Hydrated 'history_logger' has an unexpected type.")
    if not _is_time_saver(time_saver):
        raise TypeError("Hydrated 'time_saver' has an unexpected type.")

    return logbook, history_logger, time_saver


def load_resumption_workspace(
    experiment_directory: Path,
) -> ResumptionWorkspace[list[Gene]]:
    target_checkpoint = _resolve_checkpoint_path(experiment_directory)

    print(f"Reading simulation workspace metadata: {target_checkpoint.name}")
    with gzip.open(target_checkpoint, "rb") as file:
        payload: CheckpointPayload[list[Gene]] = (  # pyright: ignore[reportAny]
            pickle.load(file)
        )

    algorithm: EvolutionAlgorithm[list[Gene]] = _load_algorithm(
        payload["algorithm_path"]
    )
    last_generation = payload["generation"]
    pool_epoch = payload["pool_epoch"]

    _ = require_opponent_pool_epoch(
        experiment_directory / POOL_DIRECTORY_NAME,
        pool_epoch,
    )

    mode: ArtifactMode = (
        "emergency"
        if target_checkpoint.name == EMERGENCY_RUNTIME_FILENAME
        else "periodic"
    )
    generation_arg = last_generation if mode == "periodic" else None

    rebuilt_logbook, rebuilt_history, rebuilt_times = _hydrate_recorders(
        experiment_directory,
        mode=mode,
        generation=generation_arg,
    )

    hydrated_state: TrainingResult[list[Gene]] = TrainingResult(
        final_population=payload["final_population"],
        logbook=rebuilt_logbook,
        history_logger=rebuilt_history,
        time_saver=rebuilt_times,
        hall_of_fame=payload["hall_of_fame"],
    )

    bit_generator = np.random.PCG64()
    bit_generator.state = (
        payload["rng_state"]  # pyright: ignore[reportAttributeAccessIssue]
    )
    rng = np.random.Generator(bit_generator)

    return ResumptionWorkspace(
        algorithm=algorithm,
        last_generation=last_generation,
        pool_epoch=pool_epoch,
        saved_state=hydrated_state,
        rng=rng,
        master_seed=payload["master_seed"],
    )

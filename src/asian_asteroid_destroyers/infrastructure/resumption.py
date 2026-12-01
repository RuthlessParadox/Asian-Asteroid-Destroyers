from __future__ import annotations

import gzip
import importlib
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl

from asian_asteroid_destroyers.evokit import (
    HistoryLogger,
    Logbook,
    TimeSaver,
    TrainingResult,
)

from .checkpointing import (
    EMERGENCY_HISTORY_FILENAME,
    EMERGENCY_LOGBOOK_FILENAME,
    EMERGENCY_TIMES_FILENAME,
    CheckpointPayload,
    get_periodic_history_filename,
    get_periodic_logbook_filename,
    get_periodic_times_filename,
)
from .parsing import extract_generation_number
from .unpickling import MainHydratingUnpickler
from .workspace import (
    EMERGENCY_RUNTIME_FILENAME,
    PERIODIC_RUNTIME_PATTERN,
    POINTER_FILENAME,
)

if TYPE_CHECKING:
    from pathlib import Path

    from asian_asteroid_destroyers.evokit import EvolutionAlgorithm

    from .checkpointing import CheckpointPayload


class ResumptionWorkspace(NamedTuple):
    algorithm: EvolutionAlgorithm[TrainingResult]
    last_generation: int
    saved_state: TrainingResult
    rng: np.random.Generator
    time_saver: TimeSaver
    master_seed: int


def _load_algorithm(path_str: str) -> EvolutionAlgorithm[TrainingResult]:
    try:
        module_path, function_name = path_str.rsplit(".", 1)
        module = importlib.import_module(module_path)
        return getattr(module, function_name)  # pyright: ignore[reportAny]
    except (ValueError, AttributeError, ModuleNotFoundError) as error:
        raise ImportError(
            "Failed to dynamically import the target evolution module "
            + f"from checkpoint: {path_str}"
        ) from error


def load_resumption_workspace(
    experiment_directory: Path,
) -> ResumptionWorkspace:
    pointer_path = experiment_directory / POINTER_FILENAME

    if pointer_path.exists():
        checkpoint_name = pointer_path.read_text(encoding="utf-8").strip()
        target_checkpoint = experiment_directory / checkpoint_name
    else:
        pkl_files = list(experiment_directory.glob(PERIODIC_RUNTIME_PATTERN))
        emergency_file = experiment_directory / EMERGENCY_RUNTIME_FILENAME

        if not pkl_files and not emergency_file.exists():
            raise FileNotFoundError(
                f"No valid state snapshots detected in {experiment_directory}"
            )

        target_checkpoint = (
            emergency_file
            if emergency_file.exists()
            else max(pkl_files, key=extract_generation_number)
        )

    print(f"Reading simulation workspace metadata: {target_checkpoint.name}")
    with gzip.open(target_checkpoint, "rb") as file:
        payload: CheckpointPayload = (  # pyright: ignore[reportAny]
            MainHydratingUnpickler(file).load()
        )

    algorithm = _load_algorithm(payload["algorithm_path"])
    last_generation = payload["generation"]

    if target_checkpoint.name == EMERGENCY_RUNTIME_FILENAME:
        logbook_path = experiment_directory / EMERGENCY_LOGBOOK_FILENAME
        history_path = experiment_directory / EMERGENCY_HISTORY_FILENAME
        times_path = experiment_directory / EMERGENCY_TIMES_FILENAME
    else:
        logbook_path = experiment_directory / get_periodic_logbook_filename(
            last_generation,
        )
        history_path = experiment_directory / get_periodic_history_filename(
            last_generation,
        )
        times_path = experiment_directory / get_periodic_times_filename(
            last_generation
        )

    time_saver = TimeSaver()
    workspace = load_resumption_workspace(experiment_directory)

    if times_path.exists():
        time_saver.hydrate(
            pl.read_parquet(
                times_path,
                memory_map=True,
                low_memory=True,
            )
        )

    rebuilt_logbook = None
    if logbook_path.exists():
        rebuilt_logbook = Logbook()
        rebuilt_logbook.hydrate(
            pl.read_parquet(
                logbook_path,  # type: ignore[arg-type]
                memory_map=True,  # type: ignore[arg-type]
                low_memory=True,  # type: ignore[arg-type]
            )
        )

    rebuilt_history = None
    if history_path.exists():
        rebuilt_history = HistoryLogger()
        rebuilt_history.hydrate(
            pl.read_parquet(
                history_path,  # type: ignore[arg-type]
                memory_map=True,  # type: ignore[arg-type]
                low_memory=True,  # type: ignore[arg-type]
            )
        )

    rebuilt_times = None
    if times_path.exists():
        rebuilt_times = TimeSaver()
        rebuilt_times.hydrate(
            pl.read_parquet(
                times_path,  # type: ignore[arg-type]
                memory_map=True,  # type: ignore[arg-type]
                low_memory=True,  # type: ignore[arg-type]
            )
        )

    hydrated_state = TrainingResult(
        final_population=payload["final_population"],
        logbook=rebuilt_logbook,
        history_logger=rebuilt_history,
        hall_of_fame=payload["hall_of_fame"],
    )

    bit_generator = np.random.PCG64()
    setattr(bit_generator, "state", payload["rng_state"])
    rng = np.random.Generator(bit_generator)

    return ResumptionWorkspace(
        algorithm=algorithm,
        last_generation=last_generation,
        saved_state=hydrated_state,
        rng=rng,
        master_seed=payload["master_seed"],
        time_saver=time_saver,
    )

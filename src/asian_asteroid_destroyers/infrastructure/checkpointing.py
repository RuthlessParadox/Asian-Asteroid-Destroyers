from __future__ import annotations

import gzip
import pickle
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, TypedDict

from .recorder_artifacts import RECORDER_ARTIFACTS, iter_active_recorders
from .run_layout import update_active_pointer
from .runtime_checkpoints import (
    EMERGENCY_RUNTIME_FILENAME,
    get_periodic_runtime_filename,
    iter_periodic_runtime_files,
    parse_periodic_runtime_generation,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping
    from types import FrameType

    import numpy as np

    from asian_asteroid_destroyers.evokit import (
        EvolutionAlgorithm,
        HallOfFame,
        Population,
        TrainingResult,
    )

    from .recorder_artifacts import ArtifactMode


class CheckpointPayload(TypedDict):
    algorithm_path: str
    generation: int
    final_population: Population
    hall_of_fame: HallOfFame | None
    rng_state: Mapping[str, object]
    master_seed: int


def _save_recorders_to_directory(
    directory: Path,
    state: TrainingResult,
    mode: ArtifactMode,
    generation: int | None = None,
    *,
    verbose: bool = False,
) -> None:
    for spec, recorder in iter_active_recorders(state):
        target_path = spec.path(directory, mode, generation=generation)
        recorder.save_parquet(target_path)
        if verbose:
            print(f"   -> {spec.label} saved to: {target_path}")


class EmergencySaver:
    __slots__: tuple[str, ...] = (
        "output_directory",
        "_last_known_state",
        "_last_known_generation",
        "_rng",
        "_algorithm_path",
        "_master_seed",
    )

    output_directory: Path
    _last_known_state: TrainingResult | None
    _last_known_generation: int
    _rng: np.random.Generator
    _algorithm_path: str
    _master_seed: int

    def __init__(
        self,
        output_directory: str | os.PathLike[str],
        rng: np.random.Generator,
        algorithm: EvolutionAlgorithm[TrainingResult],
        master_seed: int,
    ) -> None:
        self.output_directory = Path(output_directory)
        self._last_known_state = None
        self._last_known_generation = 0
        self._rng = rng
        self._algorithm_path = f"{algorithm.__module__}.{algorithm.__name__}"
        self._master_seed = master_seed

    def update_state(self, generation: int, state: TrainingResult) -> None:
        self._last_known_generation = generation
        self._last_known_state = state

    def handle_interrupt(self, signum: int, _frame: FrameType | None) -> None:
        print(
            f"\nSignal {signum} (Ctrl+C) captured. "
            + "Executing emergency save sequence..."
        )

        if self._last_known_state is None:
            print("No generation checkpoints available yet. Exiting.")
            sys.exit(1)

        self.output_directory.mkdir(parents=True, exist_ok=True)
        print(
            f"Securing data from generation {self._last_known_generation}..."
        )

        _save_recorders_to_directory(
            directory=self.output_directory,
            state=self._last_known_state,
            mode="emergency",
            verbose=True,
        )

        runtime_path = self.output_directory / EMERGENCY_RUNTIME_FILENAME
        payload_data: CheckpointPayload = {
            "algorithm_path": self._algorithm_path,
            "generation": self._last_known_generation,
            "final_population": self._last_known_state.final_population,
            "hall_of_fame": self._last_known_state.hall_of_fame,
            "rng_state": self._rng.bit_generator.state,
            "master_seed": self._master_seed,
        }
        with gzip.open(runtime_path, "wb") as file:
            pickle.dump(payload_data, file)
        print(
            "   -> Compressed complete runtime state secured to: "
            + f"{runtime_path}"
        )

        try:
            update_active_pointer(
                self.output_directory,
                EMERGENCY_RUNTIME_FILENAME,
            )
        except OSError as error:
            print(
                "Error: Could not rotate active checkpoint pointer: "
                + f"{error}"
            )
            sys.exit(1)

        print("Emergency checkpoint sequence completed. Exiting.")
        sys.exit(0)


def make_checkpoint_saver(
    output_directory: str | os.PathLike[str],
    rng: np.random.Generator,
    algorithm: EvolutionAlgorithm[TrainingResult],
    master_seed: int,
    save_interval: int = 10,
) -> Callable[[int, TrainingResult], None]:
    path = Path(output_directory)
    path.mkdir(parents=True, exist_ok=True)
    algorithm_path = f"{algorithm.__module__}.{algorithm.__name__}"
    milestone_interval = save_interval * 10

    def saver_callback(generation: int, current_state: TrainingResult) -> None:
        if generation % save_interval == 0:
            print(f"Saving periodic checkpoint for generation {generation}...")

            _save_recorders_to_directory(
                directory=path,
                state=current_state,
                mode="periodic",
                generation=generation,
                verbose=False,
            )

            runtime_name = get_periodic_runtime_filename(generation)
            runtime_path = path / runtime_name
            payload_data: CheckpointPayload = {
                "algorithm_path": algorithm_path,
                "generation": generation,
                "final_population": current_state.final_population,
                "hall_of_fame": current_state.hall_of_fame,
                "rng_state": rng.bit_generator.state,
                "master_seed": master_seed,
            }
            with gzip.open(runtime_path, "wb") as file:
                pickle.dump(payload_data, file)

            update_active_pointer(path, runtime_name)

            current_runtime_files = iter_periodic_runtime_files(path)
            for file_path in current_runtime_files:
                try:
                    past_generation = parse_periodic_runtime_generation(
                        file_path
                    )
                except ValueError as error:
                    print(
                        "Warning: Skipping checkpoint file "
                        + f"'{file_path.name}' during pruning: {error}"
                    )
                    continue

                if past_generation % milestone_interval == 0:
                    continue
                if past_generation == generation:
                    continue
                if past_generation == generation - save_interval:
                    continue

                _safely_delete_generation_files(path, past_generation)

    return saver_callback


def _safely_delete_generation_files(directory: Path, generation: int) -> None:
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

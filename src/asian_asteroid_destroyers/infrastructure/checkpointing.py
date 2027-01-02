from __future__ import annotations

import gzip
import pickle
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from typing_extensions import TypedDict

from .pruning import prune_periodic_checkpoints
from .recorder_artifacts import iter_active_recorders
from .run_layout import update_active_pointer
from .runtime_checkpoints import (
    EMERGENCY_RUNTIME_FILENAME,
    get_periodic_runtime_filename,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping
    from types import FrameType

    import numpy as np

    from asian_asteroid_destroyers.evokit import (
        EvolutionAlgorithm,
        HallOfFame,
        PopulationBatch,
        TrainingResult,
    )

    from .recorder_artifacts import ArtifactMode


class CheckpointPayload(TypedDict):
    algorithm_path: str
    generation: int
    pool_epoch: int
    final_population: PopulationBatch
    hall_of_fame: HallOfFame | None
    rng_state: Mapping[str, object]
    master_seed: int


def _validate_pool_epoch(pool_epoch: int) -> int:
    if isinstance(pool_epoch, bool) or pool_epoch < 0:
        raise ValueError(
            f"'pool_epoch' must be a non-negative int, got {pool_epoch!r}."
        )
    return pool_epoch


def _validate_save_interval(save_interval: int) -> int:
    if isinstance(save_interval, bool) or save_interval <= 0:
        raise ValueError(
            f"'save_interval' must be a positive int, got {save_interval!r}."
        )
    return save_interval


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


def _write_runtime_payload(
    target_path: Path,
    *,
    algorithm_path: str,
    generation: int,
    pool_epoch: int,
    state: TrainingResult,
    rng: np.random.Generator,
    master_seed: int,
) -> None:
    validated_epoch = _validate_pool_epoch(pool_epoch)
    payload_data: CheckpointPayload = {
        "algorithm_path": algorithm_path,
        "generation": generation,
        "pool_epoch": validated_epoch,
        "final_population": state.final_population,
        "hall_of_fame": state.hall_of_fame,
        "rng_state": rng.bit_generator.state,
        "master_seed": master_seed,
    }
    with gzip.open(target_path, "wb") as file:
        pickle.dump(payload_data, file)


class EmergencySaver:
    __slots__: tuple[str, ...] = (
        "output_directory",
        "_last_known_state",
        "_last_known_generation",
        "_last_known_pool_epoch",
        "_rng",
        "_algorithm_path",
        "_master_seed",
    )

    output_directory: Path
    _last_known_state: TrainingResult | None
    _last_known_generation: int
    _last_known_pool_epoch: int
    _rng: np.random.Generator
    _algorithm_path: str
    _master_seed: int

    def __init__(
        self,
        output_directory: str | os.PathLike[str],
        rng: np.random.Generator,
        algorithm: EvolutionAlgorithm,
        master_seed: int,
    ) -> None:
        self.output_directory = Path(output_directory)
        self._last_known_state = None
        self._last_known_generation = 0
        self._last_known_pool_epoch = 0
        self._rng = rng
        self._algorithm_path = f"{algorithm.__module__}.{algorithm.__name__}"
        self._master_seed = master_seed

    def update_state(
        self,
        generation: int,
        state: TrainingResult,
        pool_epoch: int,
    ) -> None:
        _ = _validate_pool_epoch(pool_epoch)
        self._last_known_generation = generation
        self._last_known_state = state
        self._last_known_pool_epoch = pool_epoch

    def handle_interrupt(self, signum: int, _frame: FrameType | None) -> None:
        print(
            f"\nSignal {signum} (Ctrl+C) captured. "
            + "Executing emergency save sequence..."
        )

        try:
            saved = self.save_emergency_snapshot()
        except OSError as error:
            print(
                "Error: Could not rotate active checkpoint pointer: "
                + f"{error}"
            )
            sys.exit(1)

        if not saved:
            sys.exit(1)

        print("Emergency checkpoint sequence completed. Exiting.")
        sys.exit(0)

    def save_emergency_snapshot(self) -> bool:
        if self._last_known_state is None:
            print("No generation checkpoints available yet. Exiting.")
            return False

        self.output_directory.mkdir(parents=True, exist_ok=True)
        print(
            f"Securing data from generation {self._last_known_generation} "
            + f"(pool_epoch={self._last_known_pool_epoch})..."
        )

        _save_recorders_to_directory(
            directory=self.output_directory,
            state=self._last_known_state,
            mode="emergency",
            verbose=True,
        )

        runtime_path = self.output_directory / EMERGENCY_RUNTIME_FILENAME
        _write_runtime_payload(
            runtime_path,
            algorithm_path=self._algorithm_path,
            generation=self._last_known_generation,
            pool_epoch=self._last_known_pool_epoch,
            state=self._last_known_state,
            rng=self._rng,
            master_seed=self._master_seed,
        )
        print(
            "   -> Compressed complete runtime state secured to: "
            + f"{runtime_path}"
        )

        update_active_pointer(
            self.output_directory,
            EMERGENCY_RUNTIME_FILENAME,
        )
        return True


def make_checkpoint_saver(
    output_directory: str | os.PathLike[str],
    rng: np.random.Generator,
    algorithm: EvolutionAlgorithm,
    master_seed: int,
    save_interval: int = 10,
) -> Callable[[int, TrainingResult, int], None]:
    validated_interval = _validate_save_interval(save_interval)
    path = Path(output_directory)
    path.mkdir(parents=True, exist_ok=True)
    algorithm_path = f"{algorithm.__module__}.{algorithm.__name__}"
    milestone_interval = validated_interval * 10

    def saver_callback(
        generation: int,
        current_state: TrainingResult,
        pool_epoch: int,
    ) -> None:
        if generation % validated_interval == 0:
            validated_epoch = _validate_pool_epoch(pool_epoch)
            print(
                f"Saving periodic checkpoint for generation {generation} "
                + f"(pool_epoch={validated_epoch})..."
            )

            _save_recorders_to_directory(
                directory=path,
                state=current_state,
                mode="periodic",
                generation=generation,
                verbose=False,
            )

            runtime_name = get_periodic_runtime_filename(generation)
            runtime_path = path / runtime_name
            _write_runtime_payload(
                runtime_path,
                algorithm_path=algorithm_path,
                generation=generation,
                pool_epoch=validated_epoch,
                state=current_state,
                rng=rng,
                master_seed=master_seed,
            )

            update_active_pointer(path, runtime_name)

            prune_periodic_checkpoints(
                path,
                current_generation=generation,
                save_interval=validated_interval,
                milestone_interval=milestone_interval,
            )

    return saver_callback

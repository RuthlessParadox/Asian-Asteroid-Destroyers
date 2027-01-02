from __future__ import annotations

import gzip
import pickle
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from asian_asteroid_destroyers.evaluation import OpponentSpec
from asian_asteroid_destroyers.evokit import (
    Fitness,
    HistoryLogger,
    Individual,
    Logbook,
    ParetoFront,
    PopulationBatch,
    TimeSaver,
    TrainingResult,
)
from asian_asteroid_destroyers.infrastructure import (
    EMERGENCY_RUNTIME_FILENAME,
    POINTER_FILENAME,
    POOL_DIRECTORY_NAME,
    RECORDER_ARTIFACTS,
    EmergencySaver,
    ResumptionWorkspace,
    get_periodic_runtime_filename,
    load_resumption_workspace,
    make_checkpoint_saver,
    update_active_pointer,
    write_opponent_pool_epoch,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from asian_asteroid_destroyers.evokit import (
        CheckpointCallback,
        HallOfFame,
        PoolFactory,
        PoolRefreshHook,
        Statistics,
        Timer,
        Toolbox,
    )
    from asian_asteroid_destroyers.infrastructure import ArtifactMode

_DEFAULT_WEIGHTS: tuple[float, float] = (1.0, -1.0)


def _make_individual(
    genes: Sequence[float] | None = None,
    *,
    fitness_values: tuple[float, float] | None = None,
) -> Individual:
    return Individual(
        genome=np.asarray(
            list(genes) if genes is not None else [],
            dtype=np.float64,
        ),
        fitness=Fitness(weights=_DEFAULT_WEIGHTS, values=fitness_values),
    )


def _make_population_batch(
    individuals: Sequence[Individual] | None = None,
    *,
    genome_length: int = 2,
) -> PopulationBatch:
    if not individuals:
        return PopulationBatch.empty(
            genome_length=genome_length,
            weights=_DEFAULT_WEIGHTS,
        )
    return PopulationBatch.from_individuals(
        individuals,
        weights=_DEFAULT_WEIGHTS,
    )


def _sample_algorithm(
    toolbox: Toolbox,
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    *,
    seed: int | np.random.Generator | None = None,
    master_seed: int | None = None,
    workers: int | None = None,
    pool_factory: PoolFactory | None = None,
    re_evaluate_interval: int | None = None,
    initial_pool_epoch: int = 0,
    refresh_pool_epoch: PoolRefreshHook | None = None,
    hall_of_fame: HallOfFame | None = None,
    statistics: Statistics | None = None,
    training_timer: Timer | None = None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger | None = None,
    time_saver: TimeSaver | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
    initial_population: PopulationBatch | None = None,
    start_generation: int = 1,
) -> TrainingResult:
    _ = (
        toolbox,
        cx_pb,
        mut_pb,
        generations,
        population_size,
        seed,
        master_seed,
        workers,
        pool_factory,
        re_evaluate_interval,
        initial_pool_epoch,
        refresh_pool_epoch,
        statistics,
        training_timer,
        checkpoint_callback,
        start_generation,
    )
    population = (
        initial_population
        if initial_population is not None
        else _make_population_batch([_make_individual([0.1, 0.2])])
    )
    return TrainingResult(
        final_population=population,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        hall_of_fame=hall_of_fame,
    )


def _make_sample_recorders(
    generations: Sequence[int],
    hall_of_fame: HallOfFame | None = None,
) -> tuple[Logbook, HistoryLogger, TimeSaver]:
    logbook = Logbook()
    history_logger = HistoryLogger()
    time_saver = TimeSaver()

    for generation in generations:
        logbook.record(
            generation,
            {
                "objective_0_mean": float(generation) + 0.5,
                "objective_0_median": float(generation) + 0.4,
                "objective_0_min": float(generation) + 0.1,
                "objective_0_max": float(generation) + 0.9,
                "objective_0_std": 0.25,
            },
        )
        history_logger.record(
            generation,
            hall_of_fame if hall_of_fame is not None else ParetoFront(),
        )
        time_saver.record(generation, float(generation) * 1.5)

    return logbook, history_logger, time_saver


def _write_pool_epoch(
    experiment_directory: Path,
    epoch: int,
    *,
    label: str = "baseline",
) -> Path:
    spec = OpponentSpec(
        kind="heuristic",
        chromosome=None,
        label=f"{label}_epoch_{epoch}",
    )
    return write_opponent_pool_epoch(
        experiment_directory / POOL_DIRECTORY_NAME,
        epoch,
        (spec,),
    )


def _write_raw_payload(
    target_path: Path,
    *,
    algorithm_path: str,
    generation: int,
    pool_epoch: int | None,
    final_population: PopulationBatch,
    hall_of_fame: HallOfFame | None,
    rng: np.random.Generator,
    master_seed: int,
) -> None:
    payload: dict[str, object] = {
        "algorithm_path": algorithm_path,
        "generation": generation,
        "final_population": final_population,
        "hall_of_fame": hall_of_fame,
        "rng_state": rng.bit_generator.state,
        "master_seed": master_seed,
    }
    if pool_epoch is not None:
        payload["pool_epoch"] = pool_epoch
    with gzip.open(target_path, "wb") as handle:
        pickle.dump(payload, handle)


def _stage_periodic_checkpoint(
    experiment_directory: Path,
    *,
    generation: int,
    pool_epoch: int | None,
    master_seed: int,
    seed: int,
    algorithm_path: str | None = None,
    final_population: PopulationBatch | None = None,
) -> Path:
    resolved_algorithm_path = (
        algorithm_path
        if algorithm_path is not None
        else f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    target_path = experiment_directory / get_periodic_runtime_filename(
        generation
    )
    _write_raw_payload(
        target_path,
        algorithm_path=resolved_algorithm_path,
        generation=generation,
        pool_epoch=pool_epoch,
        final_population=(
            final_population
            if final_population is not None
            else _make_population_batch()
        ),
        hall_of_fame=None,
        rng=np.random.Generator(np.random.PCG64(seed)),
        master_seed=master_seed,
    )
    return target_path


def _write_recorders(
    directory: Path,
    *,
    mode: ArtifactMode,
    generation: int | None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger | None = None,
    time_saver: TimeSaver | None = None,
) -> None:
    recorders_by_slot: dict[
        str, Logbook | HistoryLogger | TimeSaver | None
    ] = {
        "logbook": logbook,
        "history_logger": history_logger,
        "time_saver": time_saver,
    }
    for spec in RECORDER_ARTIFACTS:
        recorder = recorders_by_slot.get(spec.slot)
        if recorder is not None:
            recorder.save_parquet(
                spec.path(directory, mode, generation=generation)
            )


def _advance_rng(seed: int, draws: int) -> np.random.Generator:
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(draws):
        _ = rng.random()
    return rng


def test_load_resumption_workspace_periodic_round_trip(
    tmp_path: Path,
) -> None:
    master_seed = 4242
    pool_epoch = 3
    rng = _advance_rng(seed=99, draws=7)

    hall_of_fame = ParetoFront(max_size=4, seed=11)
    individual_a = _make_individual([1.5, -2.5], fitness_values=(3.0, -1.0))
    individual_b = _make_individual([0.5, -4.0], fitness_values=(2.0, -2.5))
    hall_of_fame.update([individual_a, individual_b])

    final_population = _make_population_batch([individual_a, individual_b])
    logbook, history_logger, time_saver = _make_sample_recorders(
        [1, 2],
        hall_of_fame=hall_of_fame,
    )
    state = TrainingResult(
        final_population=final_population,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        hall_of_fame=hall_of_fame,
    )

    _ = _write_pool_epoch(tmp_path, pool_epoch)
    saver = make_checkpoint_saver(
        output_directory=tmp_path,
        rng=rng,
        algorithm=_sample_algorithm,
        master_seed=master_seed,
        save_interval=2,
    )
    saver(2, state, pool_epoch)

    expected_rng = np.random.Generator(np.random.PCG64())
    expected_rng.bit_generator.state = rng.bit_generator.state

    workspace = load_resumption_workspace(tmp_path)

    assert isinstance(workspace, ResumptionWorkspace)
    assert workspace.algorithm is _sample_algorithm
    assert workspace.last_generation == 2
    assert workspace.pool_epoch == pool_epoch
    assert workspace.master_seed == master_seed

    loaded_population = workspace.saved_state.final_population
    assert isinstance(loaded_population, PopulationBatch)
    assert loaded_population.size == 2
    np.testing.assert_array_equal(
        loaded_population.genomes,
        final_population.genomes,
    )
    np.testing.assert_array_equal(
        loaded_population.fitness_values,
        final_population.fitness_values,
    )
    np.testing.assert_array_equal(
        loaded_population.fitness_valid,
        final_population.fitness_valid,
    )
    assert loaded_population.weights == final_population.weights

    workspace_hall_of_fame = workspace.saved_state.hall_of_fame
    assert isinstance(workspace_hall_of_fame, ParetoFront)
    assert workspace_hall_of_fame.max_size == 4
    assert len(workspace_hall_of_fame) == len(hall_of_fame)
    assert [
        (item.genome.tolist(), item.fitness.values)
        for item in workspace_hall_of_fame
    ] == [(item.genome.tolist(), item.fitness.values) for item in hall_of_fame]

    assert (
        workspace.rng.bit_generator.state == expected_rng.bit_generator.state
    )
    assert workspace.rng.random() == expected_rng.random()

    workspace_logbook = workspace.saved_state.logbook
    workspace_history_logger = workspace.saved_state.history_logger
    workspace_time_saver = workspace.saved_state.time_saver

    assert workspace_logbook is not None
    assert workspace_history_logger is not None
    assert workspace_time_saver is not None

    assert workspace_logbook.dataframe.equals(logbook.dataframe)
    assert workspace_history_logger.dataframe.equals(history_logger.dataframe)
    assert workspace_time_saver.dataframe.equals(time_saver.dataframe)


def test_load_resumption_workspace_emergency_round_trip(
    tmp_path: Path,
) -> None:
    master_seed = 777
    pool_epoch = 4
    rng = _advance_rng(seed=123, draws=4)
    logbook, history_logger, time_saver = _make_sample_recorders([5])
    final_population = _make_population_batch([_make_individual([0.25, 0.75])])
    state = TrainingResult(
        final_population=final_population,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        hall_of_fame=None,
    )

    _ = _write_pool_epoch(tmp_path, pool_epoch)
    emergency_saver = EmergencySaver(
        output_directory=tmp_path,
        rng=rng,
        algorithm=_sample_algorithm,
        master_seed=master_seed,
    )
    emergency_saver.update_state(5, state, pool_epoch)
    assert emergency_saver.save_emergency_snapshot() is True

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 5
    assert workspace.pool_epoch == pool_epoch
    assert workspace.master_seed == master_seed
    assert workspace.saved_state.hall_of_fame is None
    np.testing.assert_array_equal(
        workspace.saved_state.final_population.genomes,
        final_population.genomes,
    )
    workspace_logbook = workspace.saved_state.logbook
    workspace_history_logger = workspace.saved_state.history_logger
    workspace_time_saver = workspace.saved_state.time_saver
    assert workspace_logbook is not None
    assert workspace_history_logger is not None
    assert workspace_time_saver is not None
    assert workspace_logbook.dataframe.equals(logbook.dataframe)
    assert workspace_history_logger.dataframe.equals(history_logger.dataframe)
    assert workspace_time_saver.dataframe.equals(time_saver.dataframe)


def test_empty_population_and_none_hall_of_fame_passthrough(
    tmp_path: Path,
) -> None:
    empty_population = _make_population_batch(genome_length=3)

    _ = _write_pool_epoch(tmp_path, 0)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=1,
        pool_epoch=0,
        master_seed=12,
        seed=15,
        final_population=empty_population,
    )

    workspace = load_resumption_workspace(tmp_path)

    loaded_population = workspace.saved_state.final_population
    assert loaded_population.size == 0
    assert loaded_population.genome_length == 3
    assert loaded_population.weights == _DEFAULT_WEIGHTS
    assert workspace.saved_state.hall_of_fame is None


def test_periodic_mode_loads_only_matching_generation_recorders(
    tmp_path: Path,
) -> None:
    generation_2_logbook, _, _ = _make_sample_recorders([2])
    generation_5_logbook, _, _ = _make_sample_recorders([5])
    emergency_logbook, _, _ = _make_sample_recorders([99])

    _ = _write_pool_epoch(tmp_path, 1)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=2,
        pool_epoch=1,
        master_seed=20,
        seed=9,
    )
    _write_recorders(
        tmp_path,
        mode="periodic",
        generation=2,
        logbook=generation_2_logbook,
    )
    _write_recorders(
        tmp_path,
        mode="periodic",
        generation=5,
        logbook=generation_5_logbook,
    )
    _write_recorders(
        tmp_path,
        mode="emergency",
        generation=None,
        logbook=emergency_logbook,
    )

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 2
    assert workspace.pool_epoch == 1
    workspace_logbook = workspace.saved_state.logbook
    assert workspace_logbook is not None
    assert workspace_logbook.dataframe.equals(generation_2_logbook.dataframe)


def test_pointer_overrides_higher_periodic_and_emergency_checkpoints(
    tmp_path: Path,
) -> None:
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    generation_3_name = get_periodic_runtime_filename(3)

    _ = _write_pool_epoch(tmp_path, 2)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=3,
        pool_epoch=2,
        master_seed=10,
        seed=1,
        algorithm_path=algorithm_path,
    )
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=10,
        pool_epoch=99,
        master_seed=20,
        seed=1,
        algorithm_path=algorithm_path,
    )
    _write_raw_payload(
        tmp_path / EMERGENCY_RUNTIME_FILENAME,
        algorithm_path=algorithm_path,
        generation=99,
        pool_epoch=99,
        final_population=_make_population_batch(),
        hall_of_fame=None,
        rng=np.random.Generator(np.random.PCG64(1)),
        master_seed=30,
    )
    update_active_pointer(tmp_path, f"  {generation_3_name}\n")

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 3
    assert workspace.pool_epoch == 2
    assert workspace.master_seed == 10


def test_pointer_to_emergency_checkpoint_uses_emergency_recorders(
    tmp_path: Path,
) -> None:
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    emergency_logbook, _, _ = _make_sample_recorders([8])
    periodic_logbook, _, _ = _make_sample_recorders([8])

    _ = _write_pool_epoch(tmp_path, 5)
    _write_raw_payload(
        tmp_path / EMERGENCY_RUNTIME_FILENAME,
        algorithm_path=algorithm_path,
        generation=8,
        pool_epoch=5,
        final_population=_make_population_batch(),
        hall_of_fame=None,
        rng=np.random.Generator(np.random.PCG64(17)),
        master_seed=33,
    )
    _write_recorders(
        tmp_path,
        mode="emergency",
        generation=None,
        logbook=emergency_logbook,
    )
    _write_recorders(
        tmp_path,
        mode="periodic",
        generation=8,
        logbook=periodic_logbook,
    )
    update_active_pointer(tmp_path, EMERGENCY_RUNTIME_FILENAME)

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 8
    workspace_logbook = workspace.saved_state.logbook
    assert workspace_logbook is not None
    assert workspace_logbook.dataframe.equals(emergency_logbook.dataframe)
    assert workspace.saved_state.history_logger is None
    assert workspace.saved_state.time_saver is None


def test_emergency_checkpoint_takes_precedence_over_periodic_when_no_pointer(
    tmp_path: Path,
) -> None:
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    emergency_logbook, _, _ = _make_sample_recorders([8])
    generation_8_logbook, _, _ = _make_sample_recorders([8])

    _ = _write_pool_epoch(tmp_path, 5)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=10,
        pool_epoch=99,
        master_seed=11,
        seed=2,
        algorithm_path=algorithm_path,
    )
    _write_raw_payload(
        tmp_path / EMERGENCY_RUNTIME_FILENAME,
        algorithm_path=algorithm_path,
        generation=8,
        pool_epoch=5,
        final_population=_make_population_batch(),
        hall_of_fame=None,
        rng=np.random.Generator(np.random.PCG64(2)),
        master_seed=22,
    )
    _write_recorders(
        tmp_path,
        mode="emergency",
        generation=None,
        logbook=emergency_logbook,
    )
    _write_recorders(
        tmp_path,
        mode="periodic",
        generation=8,
        logbook=generation_8_logbook,
    )

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 8
    assert workspace.pool_epoch == 5
    assert workspace.master_seed == 22
    workspace_logbook = workspace.saved_state.logbook
    assert workspace_logbook is not None
    assert workspace_logbook.dataframe.equals(emergency_logbook.dataframe)
    assert workspace.saved_state.history_logger is None
    assert workspace.saved_state.time_saver is None


def test_periodic_selection_uses_numeric_generation_not_lexicographical(
    tmp_path: Path,
) -> None:
    _ = _write_pool_epoch(tmp_path, 10)
    for generation in (2, 10):
        _ = _stage_periodic_checkpoint(
            tmp_path,
            generation=generation,
            pool_epoch=generation,
            master_seed=generation * 100,
            seed=3,
        )

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 10
    assert workspace.pool_epoch == 10
    assert workspace.master_seed == 1000


@pytest.mark.parametrize(
    "present_slots",
    [
        set[str](),
        {"logbook"},
        {"history_logger"},
        {"time_saver"},
    ],
)
def test_partial_or_missing_recorder_artifacts_hydrate_as_none_when_absent(
    tmp_path: Path,
    present_slots: set[str],
) -> None:
    generation = 4
    logbook, history_logger, time_saver = _make_sample_recorders([generation])

    _ = _write_pool_epoch(tmp_path, 1)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=generation,
        pool_epoch=1,
        master_seed=55,
        seed=4,
    )
    _write_recorders(
        tmp_path,
        mode="periodic",
        generation=generation,
        logbook=logbook if "logbook" in present_slots else None,
        history_logger=(
            history_logger if "history_logger" in present_slots else None
        ),
        time_saver=time_saver if "time_saver" in present_slots else None,
    )

    workspace = load_resumption_workspace(tmp_path)

    assert (workspace.saved_state.logbook is not None) is (
        "logbook" in present_slots
    )
    assert (workspace.saved_state.history_logger is not None) is (
        "history_logger" in present_slots
    )
    assert (workspace.saved_state.time_saver is not None) is (
        "time_saver" in present_slots
    )


def test_missing_opponent_pool_epoch_raises_file_not_found(
    tmp_path: Path,
) -> None:
    _ = _write_pool_epoch(tmp_path, 1)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=1,
        pool_epoch=2,
        master_seed=1,
        seed=7,
    )

    with pytest.raises(FileNotFoundError):
        _ = load_resumption_workspace(tmp_path)


def test_missing_pool_epoch_key_in_payload_raises_key_error(
    tmp_path: Path,
) -> None:
    _ = _write_pool_epoch(tmp_path, 0)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=1,
        pool_epoch=None,
        master_seed=1,
        seed=8,
    )

    with pytest.raises(KeyError):
        _ = load_resumption_workspace(tmp_path)


@pytest.mark.parametrize("pointer_target", [None, "runtime_gen_99.pkl.gz"])
def test_missing_checkpoint_target_raises_file_not_found(
    tmp_path: Path, pointer_target: str | None
) -> None:
    if pointer_target is not None:
        _ = (tmp_path / POINTER_FILENAME).write_text(
            pointer_target, encoding="utf-8"
        )

    with pytest.raises(FileNotFoundError):
        _ = load_resumption_workspace(tmp_path)


@pytest.mark.parametrize(
    "algorithm_path",
    [
        "no_module_separator",
        f"{_sample_algorithm.__module__}.does_not_exist_function",
    ],
)
def test_invalid_algorithm_path_raises_import_error(
    tmp_path: Path, algorithm_path: str
) -> None:
    _ = _write_pool_epoch(tmp_path, 0)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=1,
        pool_epoch=0,
        master_seed=1,
        seed=5,
        algorithm_path=algorithm_path,
    )

    with pytest.raises(ImportError):
        _ = load_resumption_workspace(tmp_path)


def test_corrupt_gzip_checkpoint_raises_os_error(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / get_periodic_runtime_filename(1)
    _ = checkpoint_path.write_bytes(b"this is not valid gzip data")

    with pytest.raises(OSError):
        _ = load_resumption_workspace(tmp_path)


def test_corrupt_pickle_payload_raises_unpickling_error(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / get_periodic_runtime_filename(1)
    with gzip.open(checkpoint_path, "wb") as handle:
        _ = handle.write(b"corrupt-pickle-bytes")

    with pytest.raises(pickle.UnpicklingError):
        _ = load_resumption_workspace(tmp_path)


def test_invalid_recorder_parquet_raises_error(tmp_path: Path) -> None:
    _ = _write_pool_epoch(tmp_path, 0)
    _ = _stage_periodic_checkpoint(
        tmp_path,
        generation=1,
        pool_epoch=0,
        master_seed=1,
        seed=6,
    )

    bad_logbook_path = tmp_path / "logbook_gen_1.parquet"
    pl.DataFrame(  # type: ignore[PyTypeChecker]
        {"unexpected_column": [1]},
    ).write_parquet(bad_logbook_path)

    with pytest.raises((ValueError, pl.exceptions.PolarsError)):
        _ = load_resumption_workspace(tmp_path)

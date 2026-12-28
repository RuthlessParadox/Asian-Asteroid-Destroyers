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
    Gene,
    HistoryLogger,
    Individual,
    Logbook,
    ParetoFront,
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
        PoolRefreshHook,
    )
    from asian_asteroid_destroyers.infrastructure import ArtifactMode


def _make_individual(
    genes: Sequence[float] | None = None,
) -> Individual[list[Gene]]:
    return Individual[list[Gene]](
        genome=list(genes) if genes is not None else [],
        fitness=Fitness(weights=(1.0, -1.0)),
    )


def _sample_algorithm(
    toolbox: object,
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    *,
    seed: int | np.random.Generator | None = None,
    master_seed: int | None = None,
    workers: int | None = None,
    re_evaluate_interval: int | None = None,
    initial_pool_epoch: int = 0,
    refresh_pool_epoch: PoolRefreshHook[list[Gene]] | None = None,
    hall_of_fame: HallOfFame[list[Gene]] | None = None,
    statistics: object = None,
    training_timer: object = None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger[list[Gene]] | None = None,
    time_saver: TimeSaver | None = None,
    checkpoint_callback: CheckpointCallback[list[Gene]] | None = None,
    initial_population: Sequence[Individual[list[Gene]]] | None = None,
    start_generation: int = 1,
) -> TrainingResult[list[Gene]]:
    _ = (
        toolbox,
        cx_pb,
        mut_pb,
        generations,
        population_size,
        seed,
        master_seed,
        workers,
        re_evaluate_interval,
        initial_pool_epoch,
        refresh_pool_epoch,
        statistics,
        training_timer,
        checkpoint_callback,
        start_generation,
    )
    population = (
        list(initial_population)
        if initial_population is not None
        else [_make_individual([0.1, 0.2])]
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
    hall_of_fame: HallOfFame[list[Gene]] | None = None,
) -> tuple[Logbook, HistoryLogger[list[Gene]], TimeSaver]:
    logbook = Logbook()
    history_logger = HistoryLogger[list[Gene]]()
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
    final_population: Sequence[Individual[list[Gene]]],
    hall_of_fame: HallOfFame[list[Gene]] | None,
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


def _write_recorders(
    directory: Path,
    *,
    mode: ArtifactMode,
    generation: int | None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger[list[Gene]] | None = None,
    time_saver: TimeSaver | None = None,
) -> None:
    recorders_by_slot = {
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

    hall_of_fame = ParetoFront[list[Gene]](max_size=4, seed=11)
    individual_a = _make_individual([1.5, -2.5])
    individual_a.fitness.values = (3.0, -1.0)
    individual_b = _make_individual([0.5, -4.0])
    individual_b.fitness.values = (2.0, -2.5)
    hall_of_fame.update([individual_a, individual_b])

    logbook, history_logger, time_saver = _make_sample_recorders(
        [1, 2],
        hall_of_fame=hall_of_fame,
    )
    state = TrainingResult(
        final_population=[individual_a, individual_b],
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
    assert len(workspace.saved_state.final_population) == 2
    assert list(workspace.saved_state.final_population[0].genome) == [
        1.5,
        -2.5,
    ]
    assert workspace.saved_state.final_population[0].fitness.values == (
        3.0,
        -1.0,
    )
    workspace_hall_of_fame = workspace.saved_state.hall_of_fame
    assert isinstance(workspace_hall_of_fame, ParetoFront)
    assert workspace_hall_of_fame.max_size == 4
    assert len(workspace_hall_of_fame) == len(hall_of_fame)
    assert [
        (list(item.genome), item.fitness.values)
        for item in workspace_hall_of_fame
    ] == [(list(item.genome), item.fitness.values) for item in hall_of_fame]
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
    state = TrainingResult(
        final_population=[_make_individual([0.25, 0.75])],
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
    workspace_logbook = workspace.saved_state.logbook
    workspace_history_logger = workspace.saved_state.history_logger
    workspace_time_saver = workspace.saved_state.time_saver
    assert workspace_logbook is not None
    assert workspace_history_logger is not None
    assert workspace_time_saver is not None
    assert workspace_logbook.dataframe.equals(logbook.dataframe)
    assert workspace_history_logger.dataframe.equals(history_logger.dataframe)
    assert workspace_time_saver.dataframe.equals(time_saver.dataframe)


def test_periodic_mode_loads_only_matching_generation_recorders(
    tmp_path: Path,
) -> None:
    rng = np.random.Generator(np.random.PCG64(9))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    generation_2_logbook, _, _ = _make_sample_recorders([2])
    generation_5_logbook, _, _ = _make_sample_recorders([5])
    emergency_logbook, _, _ = _make_sample_recorders([99])

    _ = _write_pool_epoch(tmp_path, 1)
    _write_raw_payload(
        tmp_path / get_periodic_runtime_filename(2),
        algorithm_path=algorithm_path,
        generation=2,
        pool_epoch=1,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=20,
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
    rng = np.random.Generator(np.random.PCG64(1))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )

    generation_3_name = get_periodic_runtime_filename(3)
    generation_10_name = get_periodic_runtime_filename(10)

    _ = _write_pool_epoch(tmp_path, 2)
    _write_raw_payload(
        tmp_path / generation_3_name,
        algorithm_path=algorithm_path,
        generation=3,
        pool_epoch=2,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=10,
    )
    _write_raw_payload(
        tmp_path / generation_10_name,
        algorithm_path=algorithm_path,
        generation=10,
        pool_epoch=99,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=20,
    )
    _write_raw_payload(
        tmp_path / EMERGENCY_RUNTIME_FILENAME,
        algorithm_path=algorithm_path,
        generation=99,
        pool_epoch=99,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=30,
    )
    update_active_pointer(tmp_path, f"  {generation_3_name}\n")

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 3
    assert workspace.pool_epoch == 2
    assert workspace.master_seed == 10


def test_emergency_checkpoint_takes_precedence_over_periodic_when_no_pointer(
    tmp_path: Path,
) -> None:
    rng = np.random.Generator(np.random.PCG64(2))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    emergency_logbook, _, _ = _make_sample_recorders([8])
    generation_8_logbook, _, _ = _make_sample_recorders([8])

    _ = _write_pool_epoch(tmp_path, 5)
    _write_raw_payload(
        tmp_path / get_periodic_runtime_filename(10),
        algorithm_path=algorithm_path,
        generation=10,
        pool_epoch=99,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=11,
    )
    _write_raw_payload(
        tmp_path / EMERGENCY_RUNTIME_FILENAME,
        algorithm_path=algorithm_path,
        generation=8,
        pool_epoch=5,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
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
    rng = np.random.Generator(np.random.PCG64(3))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )

    _ = _write_pool_epoch(tmp_path, 10)
    for generation in (2, 10):
        _write_raw_payload(
            tmp_path / get_periodic_runtime_filename(generation),
            algorithm_path=algorithm_path,
            generation=generation,
            pool_epoch=generation,
            final_population=[],
            hall_of_fame=None,
            rng=rng,
            master_seed=generation * 100,
        )

    workspace = load_resumption_workspace(tmp_path)

    assert workspace.last_generation == 10
    assert workspace.pool_epoch == 10
    assert workspace.master_seed == 1000


@pytest.mark.parametrize(
    ("present_slots", "expected_present_slots"),
    [
        (set[str](), set[str]()),
        (
            {"logbook", "history_logger", "time_saver"},
            {"logbook", "history_logger", "time_saver"},
        ),
    ],
)
def test_partial_or_missing_recorder_artifacts_hydrate_as_none_when_absent(
    tmp_path: Path,
    present_slots: set[str],
    expected_present_slots: set[str],
) -> None:
    rng = np.random.Generator(np.random.PCG64(4))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    generation = 4
    logbook, history_logger, time_saver = _make_sample_recorders([generation])

    _ = _write_pool_epoch(tmp_path, 1)
    _write_raw_payload(
        tmp_path / get_periodic_runtime_filename(generation),
        algorithm_path=algorithm_path,
        generation=generation,
        pool_epoch=1,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=55,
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
        "logbook" in expected_present_slots
    )
    assert (workspace.saved_state.history_logger is not None) is (
        "history_logger" in expected_present_slots
    )
    assert (workspace.saved_state.time_saver is not None) is (
        "time_saver" in expected_present_slots
    )


def test_missing_opponent_pool_epoch_raises_file_not_found(
    tmp_path: Path,
) -> None:
    rng = np.random.Generator(np.random.PCG64(7))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )

    _ = _write_pool_epoch(tmp_path, 1)
    _write_raw_payload(
        tmp_path / get_periodic_runtime_filename(1),
        algorithm_path=algorithm_path,
        generation=1,
        pool_epoch=2,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=1,
    )

    with pytest.raises(FileNotFoundError):
        _ = load_resumption_workspace(tmp_path)


def test_missing_pool_epoch_key_in_payload_raises_key_error(
    tmp_path: Path,
) -> None:
    rng = np.random.Generator(np.random.PCG64(8))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )

    _ = _write_pool_epoch(tmp_path, 0)
    _write_raw_payload(
        tmp_path / get_periodic_runtime_filename(1),
        algorithm_path=algorithm_path,
        generation=1,
        pool_epoch=None,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=1,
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
    rng = np.random.Generator(np.random.PCG64(5))
    checkpoint_path = tmp_path / get_periodic_runtime_filename(1)
    _ = _write_pool_epoch(tmp_path, 0)
    _write_raw_payload(
        checkpoint_path,
        algorithm_path=algorithm_path,
        generation=1,
        pool_epoch=0,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=1,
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
    rng = np.random.Generator(np.random.PCG64(6))
    algorithm_path = (
        f"{_sample_algorithm.__module__}.{_sample_algorithm.__name__}"
    )
    checkpoint_path = tmp_path / get_periodic_runtime_filename(1)
    _ = _write_pool_epoch(tmp_path, 0)
    _write_raw_payload(
        checkpoint_path,
        algorithm_path=algorithm_path,
        generation=1,
        pool_epoch=0,
        final_population=[],
        hall_of_fame=None,
        rng=rng,
        master_seed=1,
    )

    bad_logbook_path = tmp_path / "logbook_gen_1.parquet"
    pl.DataFrame(  # type: ignore[PyTypeChecker]
        {"unexpected_column": [1]},
    ).write_parquet(bad_logbook_path)

    with pytest.raises((ValueError, pl.exceptions.PolarsError)):
        _ = load_resumption_workspace(tmp_path)

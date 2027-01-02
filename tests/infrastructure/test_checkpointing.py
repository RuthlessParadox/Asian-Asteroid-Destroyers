from __future__ import annotations

import gzip
import inspect
import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest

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
    EmergencySaver,
    get_periodic_runtime_filename,
    make_checkpoint_saver,
)

if TYPE_CHECKING:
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

_ALL_RECORDER_STEMS: tuple[str, ...] = ("logbook", "history", "times")


def _periodic_recorder_filename(stem: str, generation: int) -> str:
    return f"{stem}_gen_{generation}.parquet"


def _emergency_recorder_filename(stem: str) -> str:
    return f"emergency_{stem}.parquet"


def _dummy_algorithm(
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
        hall_of_fame,
        statistics,
        training_timer,
        logbook,
        history_logger,
        time_saver,
        checkpoint_callback,
        initial_population,
        start_generation,
    )
    raise NotImplementedError(
        "Dummy algorithm is only used for its name and module."
    )


def _make_population(size: int = 2) -> PopulationBatch:
    genomes = np.arange(size, dtype=np.float64).reshape(size, 1)
    fitness_values = np.arange(size, dtype=np.float64).reshape(size, 1) * 2.0
    fitness_valid = np.array([i % 2 == 0 for i in range(size)], dtype=bool)
    return PopulationBatch(
        genomes=genomes,
        fitness_values=fitness_values,
        fitness_valid=fitness_valid,
        weights=(1.0,),
    )


def _make_state(
    population: PopulationBatch | None = None,
    *,
    with_recorders: bool = False,
    hall_of_fame: HallOfFame | None = None,
) -> TrainingResult:
    return TrainingResult(
        final_population=(
            population if population is not None else _make_population()
        ),
        logbook=Logbook() if with_recorders else None,
        history_logger=HistoryLogger() if with_recorders else None,
        time_saver=TimeSaver() if with_recorders else None,
        hall_of_fame=hall_of_fame,
    )


def _assert_batch_equal(
    actual: object,
    expected: PopulationBatch,
) -> None:
    assert isinstance(actual, PopulationBatch)
    np.testing.assert_array_equal(actual.genomes, expected.genomes)
    np.testing.assert_array_equal(
        actual.fitness_values,
        expected.fitness_values,
    )
    np.testing.assert_array_equal(actual.fitness_valid, expected.fitness_valid)
    assert actual.weights == expected.weights


def _make_populated_hof() -> ParetoFront:
    hall_of_fame = ParetoFront(seed=42)
    hall_of_fame.insert(
        Individual(
            genome=np.array([0.25, 0.75], dtype=np.float64),
            fitness=Fitness(weights=(1.0, -1.0), values=(12.5, 3.0)),
        )
    )
    return hall_of_fame


def _load_payload(path: Path) -> dict[str, object]:
    with gzip.open(path, "rb") as file:
        loaded = pickle.load(file)  # pyright: ignore[reportAny]
    assert isinstance(loaded, dict)
    result: dict[str, object] = {}
    for (
        key,  # pyright: ignore[reportUnknownVariableType]
        value,  # pyright: ignore[reportUnknownVariableType]
    ) in loaded.items():
        assert isinstance(key, str)
        result[key] = value
    return result


class TestMakeCheckpointSaver:
    @pytest.mark.parametrize("invalid_interval", [0, -1, True])
    def test_rejects_invalid_save_interval_on_construction(
        self,
        tmp_path: Path,
        invalid_interval: int,
    ) -> None:
        target = tmp_path / "should_not_exist"

        with pytest.raises(ValueError, match="save_interval"):
            _ = make_checkpoint_saver(
                output_directory=target,
                rng=np.random.default_rng(123),
                algorithm=_dummy_algorithm,
                master_seed=42,
                save_interval=invalid_interval,
            )

        assert not target.exists()

    def test_skips_non_matching_generations(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(123)
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=99,
            save_interval=10,
        )
        state = _make_state(with_recorders=True)

        for generation in (1, 2, 9, 11):
            saver(generation, state, 0)

        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("invalid_epoch", [-1, True])
    def test_skips_pool_epoch_validation_on_non_matching_generations(
        self,
        tmp_path: Path,
        invalid_epoch: int,
    ) -> None:
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=np.random.default_rng(123),
            algorithm=_dummy_algorithm,
            master_seed=99,
            save_interval=10,
        )

        saver(3, _make_state(), invalid_epoch)

        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("invalid_epoch", [-1, True])
    def test_rejects_invalid_pool_epoch_on_matching_generation(
        self,
        tmp_path: Path,
        invalid_epoch: int,
    ) -> None:
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=np.random.default_rng(123),
            algorithm=_dummy_algorithm,
            master_seed=99,
            save_interval=5,
        )

        with pytest.raises(ValueError, match="pool_epoch"):
            saver(5, _make_state(), invalid_epoch)

        assert list(tmp_path.iterdir()) == []

    def test_saves_payload_recorders_and_pointer_on_interval(
        self,
        tmp_path: Path,
    ) -> None:
        nested_directory = tmp_path / "nested" / "sub" / "checkpoints"
        rng = np.random.default_rng(777)
        expected_rng_state = rng.bit_generator.state
        expected_population = _make_population(3)
        hall_of_fame = _make_populated_hof()
        saver = make_checkpoint_saver(
            output_directory=nested_directory,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=2026,
            save_interval=5,
        )
        assert callable(saver)
        assert nested_directory.is_dir()

        state = _make_state(
            expected_population,
            with_recorders=True,
            hall_of_fame=hall_of_fame,
        )

        saver(5, state, 2)

        runtime_name = get_periodic_runtime_filename(5)
        runtime_path = nested_directory / runtime_name
        assert runtime_path.is_file()

        payload = _load_payload(runtime_path)
        assert (
            payload["algorithm_path"]
            == f"{_dummy_algorithm.__module__}.{_dummy_algorithm.__name__}"
        )
        assert payload["generation"] == 5
        assert payload["pool_epoch"] == 2
        _assert_batch_equal(payload["final_population"], expected_population)
        payload_hall_of_fame = payload["hall_of_fame"]
        assert isinstance(payload_hall_of_fame, ParetoFront)
        assert len(payload_hall_of_fame) == 1
        assert payload["master_seed"] == 2026
        assert payload["rng_state"] == expected_rng_state

        pointer_path = nested_directory / POINTER_FILENAME
        assert pointer_path.is_file()
        assert pointer_path.read_text(encoding="utf-8") == runtime_name

        expected_recorder_files = {
            nested_directory / _periodic_recorder_filename(stem, 5)
            for stem in _ALL_RECORDER_STEMS
        }
        actual_recorder_files = set(nested_directory.glob("*.parquet"))
        assert actual_recorder_files == expected_recorder_files
        for path in expected_recorder_files:
            assert path.is_file()

    @pytest.mark.parametrize(
        ("logbook", "history_logger", "time_saver", "expected_stems"),
        [
            (None, None, None, set[str]()),
            (Logbook(), None, None, {"logbook"}),
            (
                Logbook(),
                HistoryLogger(),
                TimeSaver(),
                set(_ALL_RECORDER_STEMS),
            ),
        ],
    )
    def test_saves_only_active_recorders(
        self,
        tmp_path: Path,
        logbook: Logbook | None,
        history_logger: HistoryLogger | None,
        time_saver: TimeSaver | None,
        expected_stems: set[str],
    ) -> None:
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=np.random.default_rng(19),
            algorithm=_dummy_algorithm,
            master_seed=19,
            save_interval=1,
        )
        state = TrainingResult(
            final_population=_make_population(),
            logbook=logbook,
            history_logger=history_logger,
            time_saver=time_saver,
            hall_of_fame=None,
        )

        saver(1, state, 0)

        parquet_files = {path.name for path in tmp_path.glob("*.parquet")}
        expected_files = {
            _periodic_recorder_filename(stem, 1) for stem in expected_stems
        }
        assert parquet_files == expected_files
        if not expected_stems:
            payload = _load_payload(
                tmp_path / get_periodic_runtime_filename(1)
            )
            assert payload["hall_of_fame"] is None

    def test_generation_zero_triggers_checkpoint(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(1)
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=10,
            save_interval=10,
        )

        saver(0, _make_state(), 0)

        runtime_name = get_periodic_runtime_filename(0)
        runtime_path = tmp_path / runtime_name
        assert runtime_path.is_file()
        assert _load_payload(runtime_path)["pool_epoch"] == 0
        assert (tmp_path / POINTER_FILENAME).read_text(
            encoding="utf-8"
        ) == runtime_name

    def test_captures_rng_state_and_pool_epoch_at_checkpoint_time(
        self,
        tmp_path: Path,
    ) -> None:
        rng = np.random.default_rng(55)
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=55,
            save_interval=2,
        )
        state = _make_state()

        saver(2, state, 1)
        payload_at_generation_2 = _load_payload(
            tmp_path / get_periodic_runtime_filename(2)
        )

        _ = rng.random(10)
        expected_state_at_generation_4 = rng.bit_generator.state

        saver(4, state, 3)
        payload_at_generation_4 = _load_payload(
            tmp_path / get_periodic_runtime_filename(4)
        )

        assert payload_at_generation_2["pool_epoch"] == 1
        assert payload_at_generation_4["pool_epoch"] == 3
        assert (
            payload_at_generation_2["rng_state"]
            != payload_at_generation_4["rng_state"]
        )
        assert (
            payload_at_generation_4["rng_state"]
            == expected_state_at_generation_4
        )

    def test_invokes_pruning_for_old_periodic_checkpoints(
        self,
        tmp_path: Path,
    ) -> None:
        rng = np.random.default_rng(12)
        saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=12,
            save_interval=1,
        )
        state = _make_state()

        for generation in range(0, 4):
            saver(generation, state, 0)

        assert (tmp_path / get_periodic_runtime_filename(0)).is_file()
        assert not (tmp_path / get_periodic_runtime_filename(1)).exists()
        assert (tmp_path / get_periodic_runtime_filename(2)).is_file()
        assert (tmp_path / get_periodic_runtime_filename(3)).is_file()


class TestEmergencySaver:
    def test_snapshot_before_any_update_returns_false_without_writing(
        self,
        tmp_path: Path,
    ) -> None:
        target_directory = tmp_path / "missing_emergency"
        saver = EmergencySaver(
            output_directory=target_directory,
            rng=np.random.default_rng(3),
            algorithm=_dummy_algorithm,
            master_seed=3,
        )

        saved = saver.save_emergency_snapshot()

        assert saved is False
        assert not target_directory.exists()

    @pytest.mark.parametrize("invalid_epoch", [-1, True])
    def test_invalid_update_state_rejects_and_preserves_prior_state(
        self,
        tmp_path: Path,
        invalid_epoch: int,
    ) -> None:
        target_directory = tmp_path / "emergency"
        saver = EmergencySaver(
            output_directory=target_directory,
            rng=np.random.default_rng(3),
            algorithm=_dummy_algorithm,
            master_seed=3,
        )
        prior_population = _make_population(2)
        prior_state = _make_state(prior_population)
        rejected_state = _make_state(_make_population(5))

        saver.update_state(4, prior_state, 2)

        with pytest.raises(ValueError, match="pool_epoch"):
            saver.update_state(9, rejected_state, invalid_epoch)

        assert saver.save_emergency_snapshot() is True
        payload = _load_payload(target_directory / EMERGENCY_RUNTIME_FILENAME)
        assert payload["generation"] == 4
        assert payload["pool_epoch"] == 2
        _assert_batch_equal(payload["final_population"], prior_population)

    def test_snapshot_uses_latest_updated_state_and_rotates_pointer(
        self,
        tmp_path: Path,
    ) -> None:
        target_directory = tmp_path / "emergency"
        rng = np.random.default_rng(202)
        hall_of_fame = _make_populated_hof()
        saver = EmergencySaver(
            output_directory=target_directory,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=808,
        )

        first_state = _make_state(_make_population(1), with_recorders=True)
        second_population = _make_population(4)
        second_state = TrainingResult(
            final_population=second_population,
            logbook=Logbook(),
            history_logger=None,
            time_saver=TimeSaver(),
            hall_of_fame=hall_of_fame,
        )

        saver.update_state(3, first_state, 1)
        saver.update_state(7, second_state, 4)

        saved = saver.save_emergency_snapshot()

        assert saved is True
        runtime_path = target_directory / EMERGENCY_RUNTIME_FILENAME
        assert runtime_path.is_file()

        payload = _load_payload(runtime_path)
        assert payload["generation"] == 7
        assert payload["pool_epoch"] == 4
        _assert_batch_equal(payload["final_population"], second_population)
        payload_hall_of_fame = payload["hall_of_fame"]
        assert isinstance(payload_hall_of_fame, ParetoFront)
        assert len(payload_hall_of_fame) == 1
        assert payload["master_seed"] == 808
        assert (
            payload["algorithm_path"]
            == f"{_dummy_algorithm.__module__}.{_dummy_algorithm.__name__}"
        )

        assert (target_directory / POINTER_FILENAME).read_text(
            encoding="utf-8"
        ) == EMERGENCY_RUNTIME_FILENAME

        expected_emergency_files = {
            _emergency_recorder_filename("logbook"),
            _emergency_recorder_filename("times"),
        }
        assert {
            path.name for path in target_directory.glob("*.parquet")
        } == expected_emergency_files

    def test_captures_rng_state_at_snapshot_time_across_snapshots(
        self,
        tmp_path: Path,
    ) -> None:
        rng = np.random.default_rng(101)
        saver = EmergencySaver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=101,
        )
        state = _make_state()

        saver.update_state(2, state, 0)
        assert saver.save_emergency_snapshot() is True
        first_payload = _load_payload(tmp_path / EMERGENCY_RUNTIME_FILENAME)

        _ = rng.random(10)
        expected_second_rng_state = rng.bit_generator.state
        saver.update_state(5, state, 1)
        assert saver.save_emergency_snapshot() is True
        second_payload = _load_payload(tmp_path / EMERGENCY_RUNTIME_FILENAME)

        assert first_payload["rng_state"] != second_payload["rng_state"]
        assert second_payload["rng_state"] == expected_second_rng_state
        assert second_payload["generation"] == 5
        assert second_payload["pool_epoch"] == 1

    def test_emergency_snapshot_overrides_prior_periodic_pointer(
        self,
        tmp_path: Path,
    ) -> None:
        rng = np.random.default_rng(31)
        periodic_saver = make_checkpoint_saver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=31,
            save_interval=5,
        )
        emergency_saver = EmergencySaver(
            output_directory=tmp_path,
            rng=rng,
            algorithm=_dummy_algorithm,
            master_seed=31,
        )
        state = _make_state()

        periodic_saver(5, state, 1)
        assert (tmp_path / POINTER_FILENAME).read_text(
            encoding="utf-8"
        ) == get_periodic_runtime_filename(5)

        emergency_saver.update_state(7, state, 2)
        assert emergency_saver.save_emergency_snapshot() is True
        assert (tmp_path / POINTER_FILENAME).read_text(
            encoding="utf-8"
        ) == EMERGENCY_RUNTIME_FILENAME

    def test_handle_interrupt_exits_zero_when_snapshot_succeeds(
        self,
        tmp_path: Path,
    ) -> None:
        saver = EmergencySaver(
            output_directory=tmp_path,
            rng=np.random.default_rng(11),
            algorithm=_dummy_algorithm,
            master_seed=11,
        )
        state = TrainingResult(
            final_population=_make_population(),
            logbook=Logbook(),
            history_logger=None,
            time_saver=None,
            hall_of_fame=None,
        )
        saver.update_state(4, state, 1)

        with pytest.raises(SystemExit) as exception_info:
            saver.handle_interrupt(2, inspect.currentframe())

        assert exception_info.value.code == 0
        runtime_path = tmp_path / EMERGENCY_RUNTIME_FILENAME
        assert runtime_path.is_file()
        assert _load_payload(runtime_path)["pool_epoch"] == 1

    def test_handle_interrupt_exits_one_when_no_state_available(
        self,
        tmp_path: Path,
    ) -> None:
        saver = EmergencySaver(
            output_directory=tmp_path,
            rng=np.random.default_rng(11),
            algorithm=_dummy_algorithm,
            master_seed=11,
        )

        with pytest.raises(SystemExit) as exception_info:
            saver.handle_interrupt(2, None)

        assert exception_info.value.code == 1

    def test_handle_interrupt_exits_one_on_os_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        saver = EmergencySaver(
            output_directory=tmp_path,
            rng=np.random.default_rng(11),
            algorithm=_dummy_algorithm,
            master_seed=11,
        )
        saver.update_state(2, _make_state(), 0)

        def boom(*_args: object, **_kwargs: object) -> object:
            raise OSError("disk full")

        monkeypatch.setattr(gzip, "open", boom)

        with pytest.raises(SystemExit) as exception_info:
            saver.handle_interrupt(2, None)

        assert exception_info.value.code == 1

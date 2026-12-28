from pathlib import Path

import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    HistoryLogger,
    Individual,
    Logbook,
    TimeSaver,
    TrainingResult,
)
from asian_asteroid_destroyers.infrastructure import (
    RECORDER_ARTIFACTS,
    RecorderArtifactSpec,
    iter_active_recorders,
)


def _make_training_result(
    *,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger[list[Gene]] | None = None,
    time_saver: TimeSaver | None = None,
    final_population: list[Individual[list[Gene]]] | None = None,
) -> TrainingResult[list[Gene]]:
    population = (
        final_population
        if final_population is not None
        else [
            Individual[list[Gene]](
                genome=[0.25, 0.75],
                fitness=Fitness(weights=(1.0,)),
            )
        ]
    )
    return TrainingResult(
        final_population=population,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        hall_of_fame=None,
    )


def _make_recorders() -> tuple[Logbook, HistoryLogger[list[Gene]], TimeSaver]:
    return Logbook(), HistoryLogger[list[Gene]](), TimeSaver()


def test_registry_has_unique_slots_and_non_empty_metadata() -> None:
    assert len(RECORDER_ARTIFACTS) > 0

    slots = [spec.slot for spec in RECORDER_ARTIFACTS]
    assert len(slots) == len(set(slots))

    for spec in RECORDER_ARTIFACTS:
        assert spec.stem
        assert spec.label


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        (0, "custom_gen_0.parquet"),
        (1, "custom_gen_1.parquet"),
        (42, "custom_gen_42.parquet"),
    ],
)
def test_filename_periodic_with_generation(
    generation: int,
    expected: str,
) -> None:
    spec = RecorderArtifactSpec(
        slot="logbook",
        stem="custom",
        label="Custom metrics",
    )

    assert spec.filename("periodic", generation=generation) == expected


@pytest.mark.parametrize("stem", ["run_metrics", "eval-v2", "step_1-final"])
def test_filename_preserves_stems_with_underscores_and_hyphens(
    stem: str,
) -> None:
    spec = RecorderArtifactSpec(
        slot="logbook",
        stem=stem,
        label="Custom stem metrics",
    )

    assert spec.filename("periodic", generation=5) == f"{stem}_gen_5.parquet"
    assert spec.filename("emergency") == f"emergency_{stem}.parquet"
    assert spec.filename("final") == f"final_{stem}.parquet"


def test_filename_periodic_requires_generation() -> None:
    spec = RecorderArtifactSpec(
        slot="logbook",
        stem="custom",
        label="Custom metrics",
    )

    with pytest.raises(ValueError, match="generation"):
        _ = spec.filename("periodic", generation=None)


@pytest.mark.parametrize("generation", [None, 7])
def test_filename_emergency_ignores_generation(generation: int | None) -> None:
    spec = RecorderArtifactSpec(
        slot="history_logger",
        stem="history",
        label="History",
    )

    assert spec.filename("emergency", generation=generation) == (
        "emergency_history.parquet"
    )


@pytest.mark.parametrize("generation", [None, 7])
def test_filename_final_ignores_generation(generation: int | None) -> None:
    spec = RecorderArtifactSpec(
        slot="time_saver",
        stem="timing",
        label="Timing",
    )

    assert spec.filename("final", generation=generation) == (
        "final_timing.parquet"
    )


def test_path_joins_directory_and_filename_across_modes(
    tmp_path: Path,
) -> None:
    spec = RecorderArtifactSpec(
        slot="logbook",
        stem="metrics",
        label="Metrics",
    )
    target_directory = tmp_path / "artifacts"

    assert spec.path(target_directory, "periodic", generation=3) == (
        target_directory / "metrics_gen_3.parquet"
    )
    assert spec.path(target_directory, "emergency") == (
        target_directory / "emergency_metrics.parquet"
    )
    assert spec.path(target_directory, "final") == (
        target_directory / "final_metrics.parquet"
    )


def test_path_works_with_relative_directory() -> None:
    spec = RecorderArtifactSpec(
        slot="history_logger",
        stem="hof_history",
        label="Hall of fame history",
    )
    relative_directory = Path("checkpoints") / "run-1"

    assert spec.path(relative_directory, "periodic", generation=2) == (
        Path("checkpoints/run-1/hof_history_gen_2.parquet")
    )
    assert spec.path(relative_directory, "final") == (
        Path("checkpoints/run-1/final_hof_history.parquet")
    )


def test_path_periodic_without_generation_raises_value_error(
    tmp_path: Path,
) -> None:
    spec = RecorderArtifactSpec(
        slot="logbook",
        stem="metrics",
        label="Metrics",
    )

    with pytest.raises(ValueError, match="generation"):
        _ = spec.path(tmp_path, "periodic")


def test_iter_active_recorders_returns_empty_when_all_none() -> None:
    result = _make_training_result()

    assert iter_active_recorders(result) == []


def test_iter_active_recorders_preserves_registry_order_and_identity() -> None:
    logbook, history_logger, time_saver = _make_recorders()
    result = _make_training_result(
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
    )

    active = iter_active_recorders(result)

    assert [spec for spec, _ in active] == list(RECORDER_ARTIFACTS)
    assert active[0][1] is logbook
    assert active[1][1] is history_logger
    assert active[2][1] is time_saver


@pytest.mark.parametrize(
    ("include_logbook", "include_history", "include_time_saver"),
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, False, True),
        (False, True, True),
    ],
)
def test_iter_active_recorders_partial_combinations(
    include_logbook: bool,
    include_history: bool,
    include_time_saver: bool,
) -> None:
    logbook, history_logger, time_saver = _make_recorders()
    result = _make_training_result(
        logbook=logbook if include_logbook else None,
        history_logger=history_logger if include_history else None,
        time_saver=time_saver if include_time_saver else None,
    )

    expected: list[tuple[RecorderArtifactSpec, object]] = []
    for spec in RECORDER_ARTIFACTS:
        if spec.slot == "logbook" and include_logbook:
            expected.append((spec, logbook))
        elif spec.slot == "history_logger" and include_history:
            expected.append((spec, history_logger))
        elif spec.slot == "time_saver" and include_time_saver:
            expected.append((spec, time_saver))

    active = iter_active_recorders(result)

    assert len(active) == len(expected)
    for (actual_spec, actual_recorder), (
        expected_spec,
        expected_recorder,
    ) in zip(
        active,
        expected,
    ):
        assert actual_spec == expected_spec
        assert actual_recorder is expected_recorder

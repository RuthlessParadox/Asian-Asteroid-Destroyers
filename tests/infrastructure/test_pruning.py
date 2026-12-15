from pathlib import Path

import pytest

from asian_asteroid_destroyers.infrastructure import prune_periodic_checkpoints

_PERIODIC_PARQUET_STEMS: tuple[str, ...] = ("logbook", "history", "times")


def _create_generation_bundle(
    directory: Path,
    generation: int,
    *,
    include_runtime: bool = True,
    parquet_stems: tuple[str, ...] = _PERIODIC_PARQUET_STEMS,
) -> list[Path]:
    created: list[Path] = []
    if include_runtime:
        runtime_path = directory / f"runtime_gen_{generation}.pkl.gz"
        _ = runtime_path.write_bytes(b"runtime")
        created.append(runtime_path)
    for stem in parquet_stems:
        artifact_path = directory / f"{stem}_gen_{generation}.parquet"
        _ = artifact_path.write_bytes(b"parquet")
        created.append(artifact_path)
    return created


def _existing_generations(directory: Path) -> set[int]:
    generations: set[int] = set()
    for path in directory.glob("runtime_gen_*.pkl.gz"):
        stem = path.name.removeprefix("runtime_gen_").removesuffix(".pkl.gz")
        if stem.isdigit():
            generations.add(int(stem))
    return generations


@pytest.mark.parametrize(
    (
        "generations",
        "current_generation",
        "save_interval",
        "milestone_interval",
        "expected_kept",
    ),
    [
        pytest.param(
            [0, 10, 20, 30, 40, 50],
            50,
            10,
            25,
            {0, 40, 50},
            id="standard_milestones_current_and_previous_save",
        ),
        pytest.param(
            [0, 5, 10, 15, 20],
            5,
            5,
            10,
            {0, 5, 10, 20},
            id="early_run_negative_previous_save_kept_milestones",
        ),
        pytest.param(
            [12, 24],
            24,
            12,
            24,
            {12, 24},
            id="overlapping_keep_conditions_current_is_milestone",
        ),
        pytest.param(
            [0],
            0,
            10,
            50,
            {0},
            id="generation_zero_only",
        ),
    ],
)
def test_retention_rules(
    tmp_path: Path,
    generations: list[int],
    current_generation: int,
    save_interval: int,
    milestone_interval: int,
    expected_kept: set[int],
) -> None:
    for generation in generations:
        _ = _create_generation_bundle(tmp_path, generation)

    prune_periodic_checkpoints(
        tmp_path,
        current_generation=current_generation,
        save_interval=save_interval,
        milestone_interval=milestone_interval,
    )

    assert _existing_generations(tmp_path) == expected_kept

    pruned = set(generations) - expected_kept
    for generation in pruned:
        assert not (tmp_path / f"runtime_gen_{generation}.pkl.gz").exists()
        for stem in _PERIODIC_PARQUET_STEMS:
            assert not (tmp_path / f"{stem}_gen_{generation}.parquet").exists()

    for generation in expected_kept:
        assert (tmp_path / f"runtime_gen_{generation}.pkl.gz").exists()
        for stem in _PERIODIC_PARQUET_STEMS:
            assert (tmp_path / f"{stem}_gen_{generation}.parquet").exists()


def test_preserves_non_periodic_and_unrelated_files(tmp_path: Path) -> None:
    _ = _create_generation_bundle(tmp_path, 10)
    _ = _create_generation_bundle(tmp_path, 20)
    _ = _create_generation_bundle(tmp_path, 30)

    preserved_files = [
        tmp_path / "emergency_runtime.pkl.gz",
        tmp_path / "emergency_logbook.parquet",
        tmp_path / "emergency_history.parquet",
        tmp_path / "emergency_times.parquet",
        tmp_path / "final_logbook.parquet",
        tmp_path / "final_history.parquet",
        tmp_path / "final_times.parquet",
        tmp_path / "active_checkpoint.txt",
        tmp_path / "notes.txt",
    ]
    for file_path in preserved_files:
        _ = file_path.write_text("keep", encoding="utf-8")

    prune_periodic_checkpoints(
        tmp_path,
        current_generation=30,
        save_interval=10,
        milestone_interval=100,
    )

    assert not (tmp_path / "runtime_gen_10.pkl.gz").exists()
    assert not (tmp_path / "logbook_gen_10.parquet").exists()
    for file_path in preserved_files:
        assert file_path.exists()


def test_prunes_generation_when_some_artifacts_are_missing(
    tmp_path: Path,
) -> None:
    _ = _create_generation_bundle(tmp_path, 10, parquet_stems=("logbook",))
    _ = _create_generation_bundle(tmp_path, 20)
    _ = _create_generation_bundle(tmp_path, 30)

    prune_periodic_checkpoints(
        tmp_path,
        current_generation=30,
        save_interval=10,
        milestone_interval=100,
    )

    assert not (tmp_path / "runtime_gen_10.pkl.gz").exists()
    assert not (tmp_path / "logbook_gen_10.parquet").exists()
    assert not (tmp_path / "history_gen_10.parquet").exists()
    assert not (tmp_path / "times_gen_10.parquet").exists()
    assert _existing_generations(tmp_path) == {20, 30}


def test_accepts_str_path_and_handles_empty_or_missing_directory(
    tmp_path: Path,
) -> None:
    missing_directory = tmp_path / "does_not_exist"
    prune_periodic_checkpoints(
        str(missing_directory),
        current_generation=10,
        save_interval=10,
        milestone_interval=50,
    )

    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    prune_periodic_checkpoints(
        str(empty_directory),
        current_generation=10,
        save_interval=10,
        milestone_interval=50,
    )
    assert list(empty_directory.iterdir()) == []


@pytest.mark.parametrize(
    (
        "failing_filename_for_gen_10",
        "expected_present_in_gen_10",
        "expected_existing_generations",
    ),
    [
        pytest.param(
            "logbook_gen_10.parquet",
            {"logbook_gen_10.parquet"},
            {40},
            id="parquet_unlink_error",
        ),
        pytest.param(
            "runtime_gen_10.pkl.gz",
            {"runtime_gen_10.pkl.gz"},
            {10, 40},
            id="runtime_unlink_error_still_deletes_sibling_parquets",
        ),
    ],
)
def test_unlink_os_error_logs_warning_and_continues_pruning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing_filename_for_gen_10: str,
    expected_present_in_gen_10: set[str],
    expected_existing_generations: set[int],
) -> None:
    _ = _create_generation_bundle(tmp_path, 10)
    _ = _create_generation_bundle(tmp_path, 20)
    _ = _create_generation_bundle(tmp_path, 40)

    failing_target = tmp_path / failing_filename_for_gen_10
    original_unlink = Path.unlink

    def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == failing_target:
            raise OSError("permission denied")
        original_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)

    prune_periodic_checkpoints(
        tmp_path,
        current_generation=40,
        save_interval=10,
        milestone_interval=100,
    )

    gen_10_names = {
        path.name for path in tmp_path.glob("*_gen_10.*") if path.exists()
    }
    assert gen_10_names == expected_present_in_gen_10
    assert not (tmp_path / "runtime_gen_20.pkl.gz").exists()
    assert not (tmp_path / "logbook_gen_20.parquet").exists()
    assert _existing_generations(tmp_path) == expected_existing_generations

    captured = capsys.readouterr()
    assert "Warning: Could not prune intermediate asset" in captured.out
    assert failing_target.name in captured.out


@pytest.mark.parametrize(
    (
        "current_generation",
        "save_interval",
        "milestone_interval",
        "exception_type",
    ),
    [
        pytest.param(-1, 10, 50, ValueError, id="negative_current_generation"),
        pytest.param(10, 0, 50, ValueError, id="zero_save_interval"),
        pytest.param(10, -5, 50, ValueError, id="negative_save_interval"),
        pytest.param(10, 10, 0, ValueError, id="zero_milestone_interval"),
        pytest.param(
            10,
            10,
            -20,
            ValueError,
            id="negative_milestone_interval",
        ),
        pytest.param(True, 10, 50, TypeError, id="bool_current_generation"),
        pytest.param(10, True, 50, TypeError, id="bool_save_interval"),
    ],
)
def test_invalid_arguments_raise_before_modifying_files(
    tmp_path: Path,
    current_generation: int,
    save_interval: int,
    milestone_interval: int,
    exception_type: type[Exception],
) -> None:
    _ = _create_generation_bundle(tmp_path, 10)
    _ = _create_generation_bundle(tmp_path, 20)

    with pytest.raises(exception_type):
        prune_periodic_checkpoints(
            tmp_path,
            current_generation=current_generation,
            save_interval=save_interval,
            milestone_interval=milestone_interval,
        )

    assert _existing_generations(tmp_path) == {10, 20}

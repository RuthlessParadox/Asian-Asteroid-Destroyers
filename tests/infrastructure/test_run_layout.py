from __future__ import annotations

import datetime
import re
from typing import TYPE_CHECKING, final

import pytest

from asian_asteroid_destroyers.infrastructure import (
    POINTER_FILENAME,
    create_experiment_directory,
    update_active_pointer,
)

if TYPE_CHECKING:
    from pathlib import Path

_RUN_DIR_PATTERN = re.compile(r"^run_(\d{8}_\d{6})$")


@final
class _FixedDateTime:
    __slots__: tuple[str, ...] = ("_fixed_now",)

    def __init__(self, fixed_now: datetime.datetime) -> None:
        self._fixed_now = fixed_now

    def now(
        self,
        time_zone: datetime.tzinfo | None = None,
    ) -> datetime.datetime:
        if time_zone is not None:
            return self._fixed_now.astimezone(time_zone)
        return self._fixed_now


def test_create_experiment_directory_uses_real_clock_format(
    tmp_path: Path,
) -> None:
    before = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    created = create_experiment_directory(tmp_path)
    after = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    assert created.parent == tmp_path
    assert created.is_dir()

    match = _RUN_DIR_PATTERN.fullmatch(created.name)
    assert match is not None

    stamp = match.group(1)
    assert before <= stamp <= after


def test_create_experiment_directory_default_base_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        datetime,
        "datetime",
        _FixedDateTime(datetime.datetime(2026, 3, 14, 9, 5, 7)),
    )

    created = create_experiment_directory()

    expected = tmp_path / "data" / "run_20260314_090507"
    assert created.resolve() == expected
    assert created.is_dir()


def test_create_experiment_directory_accepts_path_and_str(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        datetime,
        "datetime",
        _FixedDateTime(datetime.datetime(2026, 12, 31, 23, 59, 59)),
    )

    from_path = create_experiment_directory(tmp_path / "from_path")
    from_str = create_experiment_directory(str(tmp_path / "from_str"))

    assert from_path == tmp_path / "from_path" / "run_20261231_235959"
    assert from_str == tmp_path / "from_str" / "run_20261231_235959"
    assert from_path.is_dir()
    assert from_str.is_dir()


def test_create_experiment_directory_creates_missing_nested_parents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        datetime,
        "datetime",
        _FixedDateTime(datetime.datetime(2026, 1, 2, 3, 4, 5)),
    )
    nested_base = tmp_path / "nested" / "level_2" / "level_3"

    created = create_experiment_directory(nested_base)

    assert created == nested_base / "run_20260102_030405"
    assert created.is_dir()


def test_create_experiment_directory_is_idempotent_for_same_timestamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        datetime,
        "datetime",
        _FixedDateTime(datetime.datetime(2026, 6, 15, 12, 30, 0)),
    )

    first = create_experiment_directory(tmp_path)
    second = create_experiment_directory(tmp_path)

    assert first == second
    assert second.is_dir()


def test_update_active_pointer_creates_file_and_leaves_no_temp_file(
    tmp_path: Path,
) -> None:
    update_active_pointer(tmp_path, "checkpoint_0001")

    pointer_file = tmp_path / POINTER_FILENAME
    temp_file = pointer_file.with_suffix(".tmp")

    assert pointer_file.is_file()
    assert pointer_file.read_text(encoding="utf-8") == "checkpoint_0001"
    assert not temp_file.exists()


def test_update_active_pointer_overwrites_existing_pointer_and_stale_tmp(
    tmp_path: Path,
) -> None:
    pointer_file = tmp_path / POINTER_FILENAME
    temp_file = pointer_file.with_suffix(".tmp")
    _ = temp_file.write_text("stale_temp_content", encoding="utf-8")

    update_active_pointer(tmp_path, "checkpoint_0001")
    assert pointer_file.read_text(encoding="utf-8") == "checkpoint_0001"

    update_active_pointer(tmp_path, "checkpoint_0002_shorter")
    assert (
        pointer_file.read_text(encoding="utf-8") == "checkpoint_0002_shorter"
    )
    assert not temp_file.exists()


@pytest.mark.parametrize(
    "checkpoint_name",
    [
        "",
        "checkpoint with spaces",
        "checkpoint\nwith\nnewlines",
        "checkpoint_αβγ_🚀_日本語",
    ],
)
def test_update_active_pointer_handles_various_utf8_strings(
    tmp_path: Path,
    checkpoint_name: str,
) -> None:
    update_active_pointer(tmp_path, checkpoint_name)

    pointer_file = tmp_path / POINTER_FILENAME
    assert pointer_file.read_text(encoding="utf-8") == checkpoint_name


def test_update_active_pointer_accepts_str_directory(
    tmp_path: Path,
) -> None:
    directory_as_str = tmp_path / "str_directory"
    directory_as_str.mkdir()

    update_active_pointer(str(directory_as_str), "checkpoint_from_str")

    assert (directory_as_str / POINTER_FILENAME).read_text(
        encoding="utf-8"
    ) == "checkpoint_from_str"


def test_update_active_pointer_raises_for_missing_directory(
    tmp_path: Path,
) -> None:
    missing_directory = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        update_active_pointer(missing_directory, "checkpoint_0001")

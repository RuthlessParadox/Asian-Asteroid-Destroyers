from __future__ import annotations

import gzip
import pickle
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evaluation import OpponentSpec
from asian_asteroid_destroyers.infrastructure.opponent_pools import (
    POOL_DIRECTORY_NAME,
    CachedOpponentPoolLoader,
    pool_epoch_path,
    require_opponent_pool_epoch,
    write_opponent_pool_epoch,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _make_heuristic_spec(label: str = "heuristic-0") -> OpponentSpec:
    return OpponentSpec(kind="heuristic", chromosome=None, label=label)


def _write_raw_pickle_gz(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


@pytest.mark.parametrize(
    ("epoch", "expected_name"),
    [
        (0, "pool_epoch_0000.pkl.gz"),
        (9999, "pool_epoch_9999.pkl.gz"),
        (10000, "pool_epoch_10000.pkl.gz"),
    ],
)
def test_pool_epoch_path_formats_filename(
    tmp_path: Path,
    epoch: int,
    expected_name: str,
) -> None:
    result = pool_epoch_path(tmp_path, epoch)
    assert result == tmp_path / expected_name


def test_pool_epoch_path_accepts_string_directory(tmp_path: Path) -> None:
    result = pool_epoch_path(str(tmp_path), 3)
    assert result == tmp_path / "pool_epoch_0003.pkl.gz"


def _write_single_heuristic_epoch(directory: Path, epoch: int) -> Path:
    return write_opponent_pool_epoch(
        directory,
        epoch,
        [_make_heuristic_spec()],
    )


@pytest.mark.parametrize("invalid_epoch", [-1, -100, False, True])
@pytest.mark.parametrize(
    "call_with_epoch",
    [
        pool_epoch_path,
        require_opponent_pool_epoch,
        _write_single_heuristic_epoch,
    ],
)
def test_invalid_epoch_rejected_before_io(
    tmp_path: Path,
    invalid_epoch: int,
    call_with_epoch: Callable[[Path, int], Path],
) -> None:
    target_directory = tmp_path / "nested"
    with pytest.raises(ValueError, match="non-negative int"):
        _ = call_with_epoch(target_directory, invalid_epoch)
    assert not target_directory.exists()


def test_require_opponent_pool_epoch_returns_existing_file(
    tmp_path: Path,
) -> None:
    pool = (_make_heuristic_spec("a"),)
    written = write_opponent_pool_epoch(tmp_path, 2, pool)

    found = require_opponent_pool_epoch(tmp_path, 2)
    assert found == written
    assert found.is_file()


def test_require_opponent_pool_epoch_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="epoch 5"):
        _ = require_opponent_pool_epoch(tmp_path, 5)


def test_require_opponent_pool_epoch_directory_at_path_raises(
    tmp_path: Path,
) -> None:
    collision = pool_epoch_path(tmp_path, 1)
    collision.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="epoch 1"):
        _ = require_opponent_pool_epoch(tmp_path, 1)


def test_write_and_load_round_trip_from_sequence(tmp_path: Path) -> None:
    pool_directory = tmp_path / "nested" / POOL_DIRECTORY_NAME
    specs = [_make_heuristic_spec("h0"), _make_heuristic_spec("h1")]

    path = write_opponent_pool_epoch(pool_directory, 0, specs)
    assert path == pool_directory / "pool_epoch_0000.pkl.gz"
    assert path.is_file()
    assert list(pool_directory.glob("*.tmp")) == []

    loader = CachedOpponentPoolLoader(str(pool_directory))
    loaded = loader.load(0)
    assert isinstance(loaded, tuple)
    assert loaded == tuple(specs)


def test_write_opponent_pool_epoch_rejects_empty_pool(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        _ = write_opponent_pool_epoch(tmp_path, 0, ())

    assert not (tmp_path / "pool_epoch_0000.pkl.gz").exists()


def test_write_opponent_pool_epoch_overwrites_existing_snapshot(
    tmp_path: Path,
) -> None:
    first = (_make_heuristic_spec("old"),)
    second = (_make_heuristic_spec("new-a"), _make_heuristic_spec("new-b"))

    _ = write_opponent_pool_epoch(tmp_path, 1, first)
    _ = write_opponent_pool_epoch(tmp_path, 1, second)

    loader = CachedOpponentPoolLoader(tmp_path)
    assert loader.load(1) == second


def test_loader_caches_same_epoch_and_reloads_on_epoch_change(
    tmp_path: Path,
) -> None:
    pool_0 = (_make_heuristic_spec("e0"),)
    pool_1 = (_make_heuristic_spec("e1"),)
    _ = write_opponent_pool_epoch(tmp_path, 0, pool_0)
    _ = write_opponent_pool_epoch(tmp_path, 1, pool_1)

    loader = CachedOpponentPoolLoader(tmp_path)
    first_load_0 = loader.load(0)
    second_load_0 = loader.load(0)
    load_1 = loader.load(1)
    third_load_0 = loader.load(0)

    assert first_load_0 == pool_0
    assert second_load_0 is first_load_0
    assert load_1 == pool_1
    assert load_1 is not first_load_0
    assert third_load_0 == pool_0
    assert third_load_0 is not first_load_0


def test_loader_keeps_cached_tuple_when_same_epoch_file_overwritten(
    tmp_path: Path,
) -> None:
    initial_pool = (_make_heuristic_spec("v1"),)
    updated_pool = (_make_heuristic_spec("v2"),)
    _ = write_opponent_pool_epoch(tmp_path, 0, initial_pool)

    loader = CachedOpponentPoolLoader(tmp_path)
    cached = loader.load(0)
    assert cached == initial_pool

    _ = write_opponent_pool_epoch(tmp_path, 0, updated_pool)

    after_overwrite = loader.load(0)
    assert after_overwrite is cached
    assert after_overwrite == initial_pool

    fresh_loader = CachedOpponentPoolLoader(tmp_path)
    assert fresh_loader.load(0) == updated_pool


def test_loader_failed_load_does_not_poison_cache(tmp_path: Path) -> None:
    pool_0 = (_make_heuristic_spec("e0"),)
    pool_1 = (_make_heuristic_spec("e1"),)
    _ = write_opponent_pool_epoch(tmp_path, 0, pool_0)

    loader = CachedOpponentPoolLoader(tmp_path)
    cached_0 = loader.load(0)

    with pytest.raises(FileNotFoundError):
        _ = loader.load(1)

    assert loader.load(0) is cached_0

    _write_raw_pickle_gz(
        pool_epoch_path(tmp_path, 2),
        ("not-an-opponent-spec",),
    )
    with pytest.raises(ValueError, match="Invalid opponent pool snapshot"):
        _ = loader.load(2)

    assert loader.load(0) is cached_0

    _ = write_opponent_pool_epoch(tmp_path, 1, pool_1)
    assert loader.load(1) == pool_1


@pytest.mark.parametrize("invalid_epoch", [-1, False, True])
def test_loader_rejects_invalid_epoch(
    tmp_path: Path,
    invalid_epoch: int,
) -> None:
    loader = CachedOpponentPoolLoader(tmp_path)
    with pytest.raises(ValueError, match="non-negative int"):
        _ = loader.load(invalid_epoch)


def test_loader_missing_epoch_raises(tmp_path: Path) -> None:
    loader = CachedOpponentPoolLoader(tmp_path)
    with pytest.raises(FileNotFoundError):
        _ = loader.load(0)


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"not-a-gzip-stream",
        gzip.compress(b"not-a-pickle")[:-4],
    ],
)
def test_loader_corrupt_bytes_raise_io_or_unpickling_error(
    tmp_path: Path,
    raw_bytes: bytes,
) -> None:
    path = pool_epoch_path(tmp_path, 0)
    _ = path.write_bytes(raw_bytes)

    loader = CachedOpponentPoolLoader(tmp_path)
    with pytest.raises((OSError, EOFError, pickle.UnpicklingError)):
        _ = loader.load(0)


@pytest.mark.parametrize(
    "bad_payload",
    [
        [],
        (),
        ("not-an-opponent-spec",),
        (_make_heuristic_spec(), "bad-element"),
    ],
)
def test_loader_invalid_payload_structure_raises_value_error(
    tmp_path: Path,
    bad_payload: object,
) -> None:
    path = pool_epoch_path(tmp_path, 0)
    _write_raw_pickle_gz(path, bad_payload)

    loader = CachedOpponentPoolLoader(tmp_path)
    with pytest.raises(ValueError, match="Invalid opponent pool snapshot"):
        _ = loader.load(0)

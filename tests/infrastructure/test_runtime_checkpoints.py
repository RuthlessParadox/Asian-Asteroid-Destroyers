import os
from pathlib import Path

import pytest

from asian_asteroid_destroyers.infrastructure import (
    EMERGENCY_RUNTIME_FILENAME,
    PERIODIC_RUNTIME_FILENAME_TEMPLATE,
    PERIODIC_RUNTIME_PATTERN,
    PERIODIC_RUNTIME_PREFIX,
    PERIODIC_RUNTIME_REGEX,
    PERIODIC_RUNTIME_SUFFIX,
    get_periodic_runtime_filename,
    iter_periodic_runtime_files,
    parse_periodic_runtime_generation,
)


class _StringPathLike:
    __slots__: tuple[str, ...] = ("_target",)
    _target: Path

    def __init__(self, target: Path) -> None:
        self._target = target

    def __fspath__(self) -> str:
        return os.fspath(self._target)


def test_public_constants_contracts() -> None:
    assert len(EMERGENCY_RUNTIME_FILENAME) > 0
    assert PERIODIC_RUNTIME_REGEX.fullmatch(EMERGENCY_RUNTIME_FILENAME) is None

    assert len(PERIODIC_RUNTIME_PREFIX) > 0
    assert len(PERIODIC_RUNTIME_SUFFIX) > 0
    assert len(PERIODIC_RUNTIME_PATTERN) > 0
    assert len(PERIODIC_RUNTIME_FILENAME_TEMPLATE) > 0

    sample_name = get_periodic_runtime_filename(42)
    assert sample_name.startswith(PERIODIC_RUNTIME_PREFIX)
    assert sample_name.endswith(PERIODIC_RUNTIME_SUFFIX)
    assert PERIODIC_RUNTIME_REGEX.fullmatch(sample_name) is not None
    assert PERIODIC_RUNTIME_REGEX.fullmatch("runtime_gen_01.pkl.gz") is None


@pytest.mark.parametrize(
    ("generation", "expected_filename"),
    [
        (0, "runtime_gen_0.pkl.gz"),
        (1, "runtime_gen_1.pkl.gz"),
        (10**18, f"runtime_gen_{10**18}.pkl.gz"),
    ],
)
def test_get_periodic_runtime_filename_valid(
    generation: int,
    expected_filename: str,
) -> None:
    assert get_periodic_runtime_filename(generation) == expected_filename


@pytest.mark.parametrize("negative_generation", [-1, -100])
def test_get_periodic_runtime_filename_rejects_negative_int(
    negative_generation: int,
) -> None:
    with pytest.raises(ValueError, match=r"non-negative|>= 0|generation"):
        _ = get_periodic_runtime_filename(negative_generation)


@pytest.mark.parametrize("flag", [True, False])
def test_get_periodic_runtime_filename_rejects_bool(flag: bool) -> None:
    with pytest.raises(TypeError, match=r"generation|int|bool"):
        _ = get_periodic_runtime_filename(flag)


@pytest.mark.parametrize(
    ("candidate", "expected_generation"),
    [
        ("runtime_gen_0.pkl.gz", 0),
        ("runtime_gen_1.pkl.gz", 1),
        ("runtime_gen_250.pkl.gz", 250),
        (Path("runtime_gen_7.pkl.gz"), 7),
        (Path("/tmp/checkpoints/runtime_gen_99.pkl.gz"), 99),
        (Path("run_[0-9]+.(test)/runtime_gen_14.pkl.gz"), 14),
        ("/var/run/checkpoints/runtime_gen_13.pkl.gz", 13),
    ],
)
def test_parse_periodic_runtime_generation_valid(
    candidate: str | Path,
    expected_generation: int,
) -> None:
    assert parse_periodic_runtime_generation(candidate) == expected_generation


def test_parse_periodic_runtime_generation_accepts_pathlike(
    tmp_path: Path,
) -> None:
    path_like = _StringPathLike(tmp_path / "runtime_gen_8.pkl.gz")
    assert parse_periodic_runtime_generation(path_like) == 8


@pytest.mark.parametrize(
    "malformed_name",
    [
        "",
        "runtime_gen_01.pkl.gz",
        "runtime_gen_-1.pkl.gz",
        "runtime_gen_+1.pkl.gz",
        "runtime_gen_.pkl.gz",
        "runtime_gen_abc.pkl.gz",
        "runtime_gen_12abc.pkl.gz",
        "runtime_gen_1.pkl",
        "runtime_gen_1.gz",
        "runtime_gen_1.pkl.gz.tmp",
        "prefix_runtime_gen_1.pkl.gz",
        "runtime_gen_1_extra.pkl.gz",
        EMERGENCY_RUNTIME_FILENAME,
        "runtime_gen_1.pkl.gz\n",
        "runtime_gen_1\n.pkl.gz",
    ],
)
def test_parse_periodic_runtime_generation_malformed_raises_value_error(
    malformed_name: str,
) -> None:
    with pytest.raises(ValueError, match=r"Malformed|corrupted|filename"):
        _ = parse_periodic_runtime_generation(malformed_name)


@pytest.mark.parametrize("generation", [0, 1, 123456])
def test_roundtrip_filename_and_generation_parse(generation: int) -> None:
    filename = get_periodic_runtime_filename(generation)
    assert parse_periodic_runtime_generation(filename) == generation


def test_iter_periodic_runtime_files_empty_directory(tmp_path: Path) -> None:
    result = iter_periodic_runtime_files(tmp_path)
    assert isinstance(result, list)
    assert result == []


def test_iter_periodic_runtime_files_nonexistent_directory(
    tmp_path: Path,
) -> None:
    missing_directory = tmp_path / "does_not_exist"
    result = iter_periodic_runtime_files(missing_directory)
    assert isinstance(result, list)
    assert result == []


def test_iter_periodic_runtime_files_filters_and_accepts_path_types(
    tmp_path: Path,
) -> None:
    gen_0 = tmp_path / "runtime_gen_0.pkl.gz"
    gen_10 = tmp_path / "runtime_gen_10.pkl.gz"
    _ = gen_0.write_bytes(b"checkpoint-0")
    _ = gen_10.write_bytes(b"checkpoint-10")

    for ignored_name in (
        EMERGENCY_RUNTIME_FILENAME,
        "runtime_gen_01.pkl.gz",
        "runtime_gen_-1.pkl.gz",
        "runtime_gen_abc.pkl.gz",
        "runtime_gen_5.pkl",
        "notes.txt",
    ):
        _ = (tmp_path / ignored_name).write_bytes(b"ignored")

    matching_directory = tmp_path / "runtime_gen_3.pkl.gz"
    matching_directory.mkdir()

    nested_directory = tmp_path / "nested"
    nested_directory.mkdir()
    _ = (nested_directory / "runtime_gen_99.pkl.gz").write_bytes(b"nested")

    expected = sorted([gen_0, gen_10])

    found_from_path = iter_periodic_runtime_files(tmp_path)
    assert isinstance(found_from_path, list)
    assert all(isinstance(item, Path) for item in found_from_path)
    assert sorted(found_from_path) == expected

    assert sorted(iter_periodic_runtime_files(str(tmp_path))) == expected
    assert (
        sorted(iter_periodic_runtime_files(_StringPathLike(tmp_path)))
        == expected
    )

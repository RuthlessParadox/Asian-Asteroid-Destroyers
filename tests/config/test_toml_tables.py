from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import tomli

from asian_asteroid_destroyers.config import load_tool_table

if TYPE_CHECKING:
    import os
    from collections.abc import Callable
    from pathlib import Path


def _write_toml(
    tmp_path: Path,
    content: str,
    filename: str = "pyproject.toml",
) -> Path:
    path = tmp_path / filename
    _ = path.write_text(content, encoding="utf-8")
    return path


def _as_path(path: Path) -> Path:
    return path


def _as_str(path: Path) -> str:
    return str(path)


def _as_path_like(path: Path) -> os.PathLike[str]:
    return _CustomPathLike(path)


class _CustomPathLike:
    __slots__: tuple[str, ...] = ("_path",)
    _path: Path

    def __init__(self, path: Path) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return str(self._path)


def test_load_single_level_table(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.asteroid_scanner]
        enabled = true
        max_targets = 250
        sensitivity = 0.85
        tags = ["near-earth", "high-priority"]
        """,
    )

    result = load_tool_table(toml_file, ("asteroid_scanner",))

    assert result == {
        "enabled": True,
        "max_targets": 250,
        "sensitivity": 0.85,
        "tags": ["near-earth", "high-priority"],
    }


def test_load_nested_table_preserves_siblings_and_subtables(
    tmp_path: Path,
) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.defense]
        mode = "active"
        
        [tool.defense.lasers]
        power_megawatts = 500
        cooldown_seconds = 1.5
        
        [tool.defense.lasers.targeting]
        algorithm = "kalman"
        
        [tool.defense.missiles]
        count = 12
        """,
    )

    result = load_tool_table(toml_file, ("defense", "lasers"))

    assert result == {
        "power_megawatts": 500,
        "cooldown_seconds": 1.5,
        "targeting": {"algorithm": "kalman"},
    }


def test_load_table_with_inline_table_and_array_of_tables(
    tmp_path: Path,
) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.fleet]
        inline_options = { retries = 3, timeout = 0.5 }
        
        [[tool.fleet.ships]]
        name = "Aegis"
        role = "interceptor"
        
        [[tool.fleet.ships]]
        name = "Vanguard"
        role = "tracker"
        """,
    )

    result = load_tool_table(toml_file, ("fleet",))

    assert result == {
        "inline_options": {"retries": 3, "timeout": 0.5},
        "ships": [
            {"name": "Aegis", "role": "interceptor"},
            {"name": "Vanguard", "role": "tracker"},
        ],
    }


@pytest.mark.parametrize(
    "path_factory",
    [
        _as_path,
        _as_str,
        _as_path_like,
    ],
)
def test_accepts_path_str_and_os_pathlike(
    tmp_path: Path,
    path_factory: Callable[[Path], str | os.PathLike[str]],
) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.telemetry]
        interval_milliseconds = 100
        """,
    )

    result = load_tool_table(path_factory(toml_file), ("telemetry",))

    assert result == {"interval_milliseconds": 100}


def test_allows_empty_target_table(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.empty_section]
        """,
    )

    result = load_tool_table(toml_file, ("empty_section",))

    assert result == {}


def test_allows_empty_nested_target_table(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.outer]
        active = true
        
        [tool.outer.empty_subtable]
        """,
    )

    result = load_tool_table(toml_file, ("outer", "empty_subtable"))

    assert result == {}


def test_empty_section_path_raises_value_error(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.anything]
        value = 1
        """,
    )

    with pytest.raises(ValueError, match="section_path cannot be empty"):
        _ = load_tool_table(toml_file, ())


def test_missing_file_raises_file_not_found_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"

    with pytest.raises(
        FileNotFoundError,
        match="Required configuration file missing",
    ):
        _ = load_tool_table(missing, ("tool_name",))


def test_directory_path_raises_file_not_found_error(tmp_path: Path) -> None:
    subdir = tmp_path / "a_directory"
    subdir.mkdir()

    with pytest.raises(
        FileNotFoundError,
        match="Required configuration file missing",
    ):
        _ = load_tool_table(subdir, ("tool_name",))


def test_missing_tool_root_raises_key_error(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [project]
        name = "asian-asteroid-destroyers"
        """,
    )

    with pytest.raises(KeyError, match=r"\[tool\.missing\]"):
        _ = load_tool_table(toml_file, ("missing",))


def test_non_table_tool_root_raises_key_error(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        tool = "not-a-table"
        """,
    )

    with pytest.raises(KeyError, match=r"\[tool\.section\]"):
        _ = load_tool_table(toml_file, ("section",))


@pytest.mark.parametrize(
    ("section_path", "expected_missing_table"),
    [
        (("known", "missing_child"), "[tool.known.missing_child]"),
        (
            ("known", "empty_child", "grandchild"),
            "[tool.known.empty_child.grandchild]",
        ),
    ],
)
def test_missing_nested_table_raises_key_error(
    tmp_path: Path,
    section_path: tuple[str, ...],
    expected_missing_table: str,
) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.known]
        present = true
        
        [tool.known.empty_child]
        """,
    )

    with pytest.raises(
        KeyError,
        match=expected_missing_table.replace("[", r"\[").replace("]", r"\]"),
    ):
        _ = load_tool_table(toml_file, section_path)


@pytest.mark.parametrize(
    ("toml_body", "section_path", "expected_table"),
    [
        (
            """
            [tool]
            scalar_str = "not-a-table"
            """,
            ("scalar_str",),
            "[tool.scalar_str]",
        ),
        (
            """
            [tool]
            scalar_int = 42
            """,
            ("scalar_int",),
            "[tool.scalar_int]",
        ),
        (
            """
            [tool]
            array_value = ["a", "b"]
            """,
            ("array_value",),
            "[tool.array_value]",
        ),
        (
            """
            [tool.branch]
            leaf_str = "hello"
            """,
            ("branch", "leaf_str", "deeper"),
            "[tool.branch.leaf_str]",
        ),
    ],
)
def test_non_table_value_raises_key_error(
    tmp_path: Path,
    toml_body: str,
    section_path: tuple[str, ...],
    expected_table: str,
) -> None:
    toml_file = _write_toml(tmp_path, toml_body)

    escaped = expected_table.replace("[", r"\[").replace("]", r"\]")
    with pytest.raises(KeyError, match=escaped):
        _ = load_tool_table(toml_file, section_path)


def test_malformed_toml_raises_decode_error(tmp_path: Path) -> None:
    toml_file = _write_toml(
        tmp_path,
        """
        [tool.broken
        unterminated_string = "oops
        """,
    )

    with pytest.raises(tomli.TOMLDecodeError):
        _ = load_tool_table(toml_file, ("broken",))

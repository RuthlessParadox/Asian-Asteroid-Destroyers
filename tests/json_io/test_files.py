from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.json_io import load_json_file

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("raw_json", "expected"),
    [
        ('{"key": "value", "count": 3}', {"key": "value", "count": 3}),
        ("[1, 2, 3, true, false, null]", [1, 2, 3, True, False, None]),
        ("{}", {}),
        ("[]", []),
        ('"hello"', "hello"),
        ("42", 42),
        ("3.14", 3.14),
        ("true", True),
        ("false", False),
        ("null", None),
        (
            '{"nested": {"items": [{"active": true}, {"active": false}]}}',
            {"nested": {"items": [{"active": True}, {"active": False}]}},
        ),
    ],
)
def test_load_json_file_parses_valid_json(
    tmp_path: Path,
    raw_json: str,
    expected: object,
) -> None:
    json_path = tmp_path / "data.json"
    _ = json_path.write_text(raw_json, encoding="utf-8")

    result = load_json_file(json_path)

    assert result == expected


def test_load_json_file_accepts_str_path(tmp_path: Path) -> None:
    json_path = tmp_path / "as_string.json"
    _ = json_path.write_text('{"status": "ok"}', encoding="utf-8")

    result = load_json_file(str(json_path))

    assert isinstance(result, dict)
    assert result["status"] == "ok"


def test_load_json_file_supports_utf8_characters(tmp_path: Path) -> None:
    json_path = tmp_path / "utf8.json"
    payload = {"greeting": "こんにちは", "accent": "café", "symbol": "🚀"}
    _ = json_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    result = load_json_file(json_path)

    assert result == payload


@pytest.mark.parametrize(
    ("context", "expected_context"),
    [
        (None, "JSON file"),
        ("Controller config", "Controller config"),
    ],
)
def test_load_json_file_raises_for_missing_file(
    tmp_path: Path,
    context: str | None,
    expected_context: str,
) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    pattern = rf"{re.escape(f'{expected_context} not found: {missing_path}')}"

    with pytest.raises(FileNotFoundError, match=pattern):
        if context is None:
            _ = load_json_file(missing_path)
        else:
            _ = load_json_file(missing_path, context=context)


def test_load_json_file_raises_for_directory_path(tmp_path: Path) -> None:
    directory_path = tmp_path / "subdir"
    directory_path.mkdir()
    pattern = rf"{re.escape(f'JSON file not found: {directory_path}')}"

    with pytest.raises(FileNotFoundError, match=pattern):
        _ = load_json_file(directory_path)


@pytest.mark.parametrize(
    "malformed_json",
    [
        "",
        "{",
        '{"unterminated": "string"',
        '{"trailing_comma": 1,}',
        "[1, 2,]",
        "not json at all",
    ],
)
def test_load_json_file_raises_on_malformed_json(
    tmp_path: Path,
    malformed_json: str,
) -> None:
    bad_json_path = tmp_path / "malformed.json"
    _ = bad_json_path.write_text(malformed_json, encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        _ = load_json_file(bad_json_path)


def test_load_json_file_raises_on_invalid_utf8(tmp_path: Path) -> None:
    invalid_utf8_path = tmp_path / "invalid_utf8.json"
    _ = invalid_utf8_path.write_bytes(b'{"text": "\xff\xfe"}')

    with pytest.raises(UnicodeDecodeError):
        _ = load_json_file(invalid_utf8_path)

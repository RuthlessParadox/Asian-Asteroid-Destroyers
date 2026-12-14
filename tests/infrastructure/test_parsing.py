from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from asian_asteroid_destroyers.infrastructure import (
    CANONICAL_NON_NEGATIVE_INT_PATTERN,
    DEFAULT_GENERATION_PATTERN,
    extract_generation_number,
)


@dataclass(frozen=True)
class _FakePathLike:
    raw_path: str

    def __fspath__(self) -> str:
        return self.raw_path


@pytest.mark.parametrize(
    ("raw_path", "expected_generation"),
    [
        ("checkpoint_gen_0.pt", 0),
        ("checkpoint_gen_42.json", 42),
        ("run.v2_gen_15.checkpoint.pkl.zst", 15),
        (".hidden_gen_3.pt", 3),
        ("my run_gen_4.pt", 4),
        ("run_gen_1_backup_gen_2.pt", 2),
        ("directory_gen_999/sub.directory/model_gen_12.pt", 12),
        (r"C:\checkpoints_gen_88\nested\agent_gen_3.pt", 3),
    ],
)
def test_extract_generation_number_valid_filenames(
    raw_path: str, expected_generation: int
) -> None:
    assert extract_generation_number(raw_path) == expected_generation
    assert extract_generation_number(Path(raw_path)) == expected_generation
    assert (
        extract_generation_number(_FakePathLike(raw_path))
        == expected_generation
    )


@pytest.mark.parametrize(
    "filename",
    [
        "checkpoint_gen_01.pt",
        "checkpoint_gen_01.pt\n",
        "checkpoint_gen_-1.pt",
        "checkpoint_gen_abc.pt",
        "checkpoint_gen_.pt",
        "checkpoint_gen_5",
        "checkpoint_gen_5.",
        "run_gen_1_gen_invalid.pt",
        "gen_5.pt",
        "_gen_5.pt",
        "",
        ".pt",
    ],
)
def test_extract_generation_number_malformed_filenames_raise_value_error(
    filename: str,
) -> None:
    resolved_name = Path(filename).name
    expected_match = re.escape(resolved_name) if resolved_name else r"''"
    with pytest.raises(ValueError, match=expected_match):
        _ = extract_generation_number(filename)


@pytest.mark.parametrize(
    "token",
    [
        "0",
        "1",
        "42",
        "00",
        "01",
        "-1",
        "1a",
        "",
    ],
)
def test_canonical_non_negative_int_pattern_agrees_with_default_extraction(
    token: str,
) -> None:
    candidate = f"checkpoint_gen_{token}.pt"
    matches_canonical = (
        re.fullmatch(CANONICAL_NON_NEGATIVE_INT_PATTERN, token) is not None
    )

    if matches_canonical:
        assert extract_generation_number(candidate) == int(token)
    else:
        with pytest.raises(ValueError):
            _ = extract_generation_number(candidate)


def test_extract_generation_number_custom_pattern() -> None:
    custom_pattern = re.compile(r"\Aepoch-(?P<generation>\d+)\.weights\Z")

    with pytest.raises(ValueError):
        _ = extract_generation_number(
            "epoch-007.weights",
            pattern=DEFAULT_GENERATION_PATTERN,
        )

    assert (
        extract_generation_number(
            "epoch-007.weights",
            pattern=custom_pattern,
        )
        == 7
    )

    with pytest.raises(ValueError, match="unmatched.weights"):
        _ = extract_generation_number(
            "unmatched.weights",
            pattern=custom_pattern,
        )

    non_int_token_pattern = re.compile(
        r"\Aepoch-(?P<generation>[^.]+)\.weights\Z"
    )
    with pytest.raises(ValueError, match="Invalid generation token 'abc'"):
        _ = extract_generation_number(
            "epoch-abc.weights",
            pattern=non_int_token_pattern,
        )


def test_extract_generation_number_missing_generation_group_raises_value_error() -> (
    None
):
    pattern_without_group = re.compile(r"\Ackpt_\d+\.pt\Z")

    with pytest.raises(ValueError, match="generation"):
        _ = extract_generation_number(
            "ckpt_10.pt",
            pattern=pattern_without_group,
        )


def test_extract_generation_number_expected_format_hint() -> None:
    with pytest.raises(ValueError) as without_hint:
        _ = extract_generation_number("bad_name.pt")

    assert "Ensure file follows the" not in str(without_hint.value)

    with pytest.raises(ValueError) as with_hint:
        _ = extract_generation_number(
            "bad_name.pt",
            expected_format="<prefix>_gen_<int>.<ext>",
        )

    message = str(with_hint.value)
    assert "bad_name.pt" in message
    assert "<prefix>_gen_<int>.<ext>" in message

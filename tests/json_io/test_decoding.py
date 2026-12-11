from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.json_io import (
    expect_bool,
    expect_float,
    expect_int,
    expect_list,
    expect_object,
    expect_optional_float,
    expect_pair_floats,
    expect_pair_ints,
    expect_str,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.json_io import JsonObject


def _ctx_pattern(context: str) -> str:
    return re.escape(context)


class TestContextEscaping:
    def test_regex_metacharacters_in_context_are_escaped(self) -> None:
        context = "a.b[0]+(1)$*\\?^|/"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_int("not-an-int", context)


class TestExpectObject:
    def test_valid_empty_dict(self) -> None:
        raw: dict[str, object] = {}
        result = expect_object(raw, "root")
        assert result == {}
        assert result is not raw

    def test_valid_populated_dict_returns_shallow_copy(self) -> None:
        nested: list[object] = [1, 2]
        raw: dict[str, object] = {
            "name": "asteroid",
            "coords": nested,
            "count": 3,
        }
        result: JsonObject = expect_object(raw, "payload.entity")

        assert result == {"name": "asteroid", "coords": [1, 2], "count": 3}
        assert result is not raw
        assert result["coords"] is nested

        result["extra"] = True
        assert "extra" not in raw

    @pytest.mark.parametrize(
        "bad_value",
        [None, [], "{}", 42, 3.14, True, {1: "a"}, {(1, 2): "b"}],
    )
    def test_invalid_object_raises_with_context(
        self,
        bad_value: object,
    ) -> None:
        context = "item.meta[0]"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_object(bad_value, context)


class TestExpectList:
    def test_valid_empty_list(self) -> None:
        raw: list[object] = []
        result = expect_list(raw, "items")
        assert result == []
        assert result is not raw

    def test_valid_populated_list_returns_shallow_copy(self) -> None:
        inner: dict[str, object] = {"id": 1}
        raw: list[object] = [inner, "two", None]
        result = expect_list(raw, "wave.spawns")

        assert result == [{"id": 1}, "two", None]
        assert result is not raw
        assert result[0] is inner

        result.append("mutated")
        assert len(raw) == 3

    @pytest.mark.parametrize(
        "bad_value",
        [None, {}, (), "abc", 123, True],
    )
    def test_invalid_list_raises_with_context(self, bad_value: object) -> None:
        context = "level.asteroids"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_list(bad_value, context)


class TestExpectStr:
    @pytest.mark.parametrize(
        "valid_str",
        ["", "hello", "  spaces  ", "unicode_☄️_日本語", "line1\nline2"],
    )
    def test_valid_str(self, valid_str: str) -> None:
        assert expect_str(valid_str, "label") == valid_str

    @pytest.mark.parametrize(
        "bad_value",
        [None, 0, 1, 1.5, True, False, [], {}, b"bytes"],
    )
    def test_invalid_str_raises_with_context(self, bad_value: object) -> None:
        context = "ship.id"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_str(bad_value, context)


class TestExpectBool:
    @pytest.mark.parametrize("flag", [True, False])
    def test_valid_bool(self, flag: bool) -> None:
        result = expect_bool(flag, "active")
        assert isinstance(result, bool)
        assert result is flag

    @pytest.mark.parametrize(
        "bad_value",
        [None, 0, 1, -1, 0.0, 1.0, "true", "false", "", [], {}],
    )
    def test_invalid_bool_raises_with_context(self, bad_value: object) -> None:
        context = "settings.fullscreen"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_bool(bad_value, context)


class TestExpectInt:
    @pytest.mark.parametrize(
        "valid_int",
        [0, 1, -1, 42, -999_999, 10**30, -(10**30)],
    )
    def test_valid_int(self, valid_int: int) -> None:
        result = expect_int(valid_int, "score")
        assert type(result) is int
        assert result == valid_int

    @pytest.mark.parametrize(
        "bad_value",
        [True, False, None, 1.0, -2.0, 3.5, "10", "-5", [], {}],
    )
    def test_invalid_int_raises_with_context(self, bad_value: object) -> None:
        context = "player.lives"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_int(bad_value, context)


class TestExpectFloat:
    @pytest.mark.parametrize(
        ("raw_number", "expected"),
        [
            (0, 0.0),
            (-0, 0.0),
            (5, 5.0),
            (-12, -12.0),
            (0.0, 0.0),
            (-0.0, 0.0),
            (3.14, 3.14),
            (-2.5, -2.5),
            (1e-12, 1e-12),
        ],
    )
    def test_valid_finite_number_returns_float(
        self,
        raw_number: float,
        expected: float,
    ) -> None:
        result = expect_float(raw_number, "velocity.x")
        assert isinstance(result, float)
        assert result == expected
        assert math.isfinite(result)

    @pytest.mark.parametrize(
        "bad_value",
        [
            True,
            False,
            None,
            float("inf"),
            float("-inf"),
            float("nan"),
            "1.5",
            "0",
            "nan",
            "inf",
            [],
            {},
        ],
    )
    def test_invalid_or_non_finite_float_raises_with_context(
        self,
        bad_value: object,
    ) -> None:
        context = "asteroid.radius"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_float(bad_value, context)


class TestExpectOptionalFloat:
    def test_none_returns_none(self) -> None:
        assert expect_optional_float(None, "boost.duration") is None

    @pytest.mark.parametrize(
        ("raw_number", "expected"),
        [
            (0, 0.0),
            (2.5, 2.5),
            (-3, -3.0),
        ],
    )
    def test_valid_number_returns_float(
        self,
        raw_number: float,
        expected: float,
    ) -> None:
        result = expect_optional_float(raw_number, "boost.duration")
        assert isinstance(result, float)
        assert result == expected

    @pytest.mark.parametrize(
        "bad_value",
        [True, False, float("inf"), float("-inf"), float("nan"), "1.0", []],
    )
    def test_invalid_optional_float_raises_with_context(
        self,
        bad_value: object,
    ) -> None:
        context = "boost.duration"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_optional_float(bad_value, context)


class TestExpectPairFloats:
    @pytest.mark.parametrize(
        ("raw_pair", "expected"),
        [
            ([0, 0], (0.0, 0.0)),
            ([1.5, -2.5], (1.5, -2.5)),
            ([3, 4.25], (3.0, 4.25)),
            ([-10, 20], (-10.0, 20.0)),
        ],
    )
    def test_valid_pair_floats(
        self,
        raw_pair: list[object],
        expected: tuple[float, float],
    ) -> None:
        result = expect_pair_floats(raw_pair, "pos")
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert result == expected
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    @pytest.mark.parametrize(
        "bad_value",
        [
            None,
            {},
            (1.0, 2.0),
            "ab",
            [],
            [1.0],
            [1.0, 2.0, 3.0],
        ],
    )
    def test_wrong_container_or_length_raises_with_context(
        self,
        bad_value: object,
    ) -> None:
        context = "entity.pos"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_pair_floats(bad_value, context)

    @pytest.mark.parametrize(
        ("bad_pair", "bad_index"),
        [
            (["bad", 1.0], 0),
            ([1.0, "bad"], 1),
            ([True, 1.0], 0),
            ([1.0, False], 1),
            ([float("inf"), 1.0], 0),
            ([1.0, float("nan")], 1),
        ],
    )
    def test_bad_element_raises_with_indexed_context(
        self,
        bad_pair: list[object],
        bad_index: int,
    ) -> None:
        context = "entity.pos"
        expected_subcontext = f"{context}[{bad_index}]"
        with pytest.raises(
            ValueError,
            match=_ctx_pattern(expected_subcontext),
        ):
            _ = expect_pair_floats(bad_pair, context)


class TestExpectPairInts:
    @pytest.mark.parametrize(
        ("raw_pair", "expected"),
        [
            ([0, 0], (0, 0)),
            ([10, 20], (10, 20)),
            ([-5, 15], (-5, 15)),
        ],
    )
    def test_valid_pair_ints(
        self,
        raw_pair: list[object],
        expected: tuple[int, int],
    ) -> None:
        result = expect_pair_ints(raw_pair, "grid_size")
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert result == expected
        assert type(result[0]) is int
        assert type(result[1]) is int

    @pytest.mark.parametrize(
        "bad_value",
        [
            None,
            {},
            (1, 2),
            "12",
            [],
            [1],
            [1, 2, 3],
        ],
    )
    def test_wrong_container_or_length_raises_with_context(
        self,
        bad_value: object,
    ) -> None:
        context = "map.bounds"
        with pytest.raises(ValueError, match=_ctx_pattern(context)):
            _ = expect_pair_ints(bad_value, context)

    @pytest.mark.parametrize(
        ("bad_pair", "bad_index"),
        [
            (["bad", 1], 0),
            ([1, "bad"], 1),
            ([True, 1], 0),
            ([1, False], 1),
            ([1.0, 2], 0),
            ([1, 2.5], 1),
        ],
    )
    def test_bad_element_raises_with_indexed_context(
        self,
        bad_pair: list[object],
        bad_index: int,
    ) -> None:
        context = "map.bounds"
        expected_subcontext = f"{context}[{bad_index}]"
        with pytest.raises(
            ValueError,
            match=_ctx_pattern(expected_subcontext),
        ):
            _ = expect_pair_ints(bad_pair, context)

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import pytest

from asian_asteroid_destroyers.config import (
    optional_bool,
    optional_float,
    optional_int,
    optional_non_empty_str_list,
    optional_non_negative_float,
    optional_non_negative_int,
    optional_positive_int,
    require_bool,
    require_float,
    require_int,
    require_non_empty_str,
    require_non_empty_str_list,
    require_non_negative_int,
    require_positive_float,
    require_positive_int,
    require_probability,
    require_seaborn_context,
    require_seaborn_palette,
    require_seaborn_style,
)
from asian_asteroid_destroyers.plotting import (
    is_seaborn_context,
    is_seaborn_palette,
    is_seaborn_style,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.plotting import (
        SeabornContext,
        SeabornPalette,
        SeabornStyle,
    )

_KEY: Final[str] = "setting"
_TABLE: Final[str] = "section"

_VALID_STYLES: Final[tuple[SeabornStyle, ...]] = (
    "white",
    "dark",
    "whitegrid",
    "darkgrid",
    "ticks",
)
_VALID_CONTEXTS: Final[tuple[SeabornContext, ...]] = (
    "paper",
    "notebook",
    "talk",
    "poster",
)
_VALID_PALETTES: Final[tuple[SeabornPalette, ...]] = (
    "deep",
    "deep6",
    "muted",
    "muted6",
    "pastel",
    "pastel6",
    "bright",
    "bright6",
    "dark",
    "dark6",
    "colorblind",
    "colorblind6",
)


def _assert_error_contains_context(
    exception_info: pytest.ExceptionInfo[Exception],
) -> None:
    message = str(exception_info.value)
    assert _KEY in message
    assert _TABLE in message


def _alternate_case(text: str) -> str:
    return "".join(
        character.upper() if index % 2 == 0 else character.lower()
        for index, character in enumerate(text)
    )


class TestRequireNonEmptyStr:
    @pytest.mark.parametrize("raw", ["alpha", "a", "  spaces  ", "   "])
    def test_valid_strings_preserved(self, raw: str) -> None:
        table: dict[str, object] = {_KEY: raw}
        result = require_non_empty_str(table, _KEY, _TABLE)
        assert result == raw

    @pytest.mark.parametrize(
        "invalid",
        ["", None, 0, 1, 1.5, True, False, ["a"], {"a": "b"}],
    )
    def test_missing_or_invalid_raises_type_error(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_non_empty_str(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestRequireNonEmptyStrList:
    @pytest.mark.parametrize(
        "items",
        [["one"], ["one", "two"], ["  padded  ", "other"]],
    )
    def test_valid_string_lists_return_isolated_copy(
        self,
        items: list[str],
    ) -> None:
        original_snapshot = list(items)
        table: dict[str, object] = {_KEY: items}
        result = require_non_empty_str_list(table, _KEY, _TABLE)
        assert result == items
        assert result is not items

        result.append("mutated")
        assert items == original_snapshot

    @pytest.mark.parametrize(
        "invalid",
        [
            [],
            [""],
            ["   "],
            ["valid", ""],
            ["valid", "  "],
            ["valid", 1],
            ["valid", None],
            "not_a_list",
            ("a", "b"),
            123,
            True,
        ],
    )
    def test_missing_or_invalid_raises_type_error(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_non_empty_str_list(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestIntegerGetters:
    @pytest.mark.parametrize("value", [0, 1, -1, 42, -999])
    def test_require_int_valid(self, value: int) -> None:
        table: dict[str, object] = {_KEY: value}
        result = require_int(table, _KEY, _TABLE)
        assert result == value
        assert type(result) is int

    @pytest.mark.parametrize(
        "invalid",
        [True, False, 1.0, 0.0, "1", [1], None],
    )
    def test_require_int_rejects_non_int_and_bool(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_int(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("value", [1, 2, 100])
    def test_require_positive_int_valid(self, value: int) -> None:
        assert require_positive_int({_KEY: value}, _KEY, _TABLE) == value

    @pytest.mark.parametrize("value", [0, -1, -50])
    def test_require_positive_int_rejects_non_positive(
        self,
        value: int,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = require_positive_int({_KEY: value}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, 1.5, "1", None])
    def test_require_positive_int_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_positive_int(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("value", [0, 1, 100])
    def test_require_non_negative_int_valid(self, value: int) -> None:
        assert require_non_negative_int({_KEY: value}, _KEY, _TABLE) == value

    @pytest.mark.parametrize("value", [-1, -50])
    def test_require_non_negative_int_rejects_negative(
        self,
        value: int,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = require_non_negative_int({_KEY: value}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, 0.0, "0", None])
    def test_require_non_negative_int_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_non_negative_int(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestFloatAndProbabilityGetters:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            (0, 0.0),
            (-3, -3.0),
            (2.5, 2.5),
            (-0.0, 0.0),
            (math.inf, math.inf),
            (-math.inf, -math.inf),
        ],
    )
    def test_require_float_valid_values(
        self,
        raw: float,
        expected: float,
    ) -> None:
        result = require_float({_KEY: raw}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert result == expected

    def test_require_float_nan_returns_nan(self) -> None:
        result = require_float({_KEY: math.nan}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert math.isnan(result)

    @pytest.mark.parametrize("invalid", [True, False, "1.0", [1.0], None])
    def test_require_float_rejects_bad_types(self, invalid: object) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_float(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("raw", [1, 0.001, 10.5, math.inf])
    def test_require_positive_float_valid(self, raw: float) -> None:
        result = require_positive_float({_KEY: raw}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert result > 0.0

    @pytest.mark.parametrize("raw", [0, 0.0, -0.0, -0.001, -math.inf])
    def test_require_positive_float_rejects_non_positive(
        self,
        raw: float,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = require_positive_float({_KEY: raw}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, "0.5", None])
    def test_require_positive_float_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_positive_float(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("raw", [0, 1, 0.0, 1.0, 0.5, 0.25])
    def test_require_probability_boundaries_and_interior(
        self,
        raw: float,
    ) -> None:
        result = require_probability({_KEY: raw}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0
        assert result == float(raw)

    @pytest.mark.parametrize(
        "raw",
        [-1e-12, 1.0 + 1e-12, -1, 2, math.nan, math.inf, -math.inf],
    )
    def test_require_probability_out_of_range_or_non_finite_raises_value_error(
        self,
        raw: float,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = require_probability({_KEY: raw}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, "0.5", None])
    def test_require_probability_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_probability(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestBoolGetters:
    @pytest.mark.parametrize("value", [True, False])
    def test_require_bool_valid(self, value: bool) -> None:
        assert require_bool({_KEY: value}, _KEY, _TABLE) is value

    @pytest.mark.parametrize("invalid", [0, 1, "true", "false", None, []])
    def test_require_bool_rejects_non_bool(self, invalid: object) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_bool(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestSeabornGetters:
    @pytest.mark.parametrize("style", _VALID_STYLES)
    @pytest.mark.parametrize("mode", ["lower", "upper", "mixed"])
    @pytest.mark.parametrize("wrapper", ["{}", "  {}  ", "\t{}\n"])
    def test_require_seaborn_style_normalizes(
        self,
        style: SeabornStyle,
        mode: str,
        wrapper: str,
    ) -> None:
        cased = (
            style.upper()
            if mode == "upper"
            else _alternate_case(style)
            if mode == "mixed"
            else style
        )
        candidate = wrapper.format(cased)
        result = require_seaborn_style({_KEY: candidate}, _KEY, _TABLE)
        assert result == style
        assert is_seaborn_style(result)

    @pytest.mark.parametrize(
        "invalid",
        ["", "   ", "ggplot", "dark_grid", 123, True, None],
    )
    def test_require_seaborn_style_rejects_invalid(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_seaborn_style(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("context", _VALID_CONTEXTS)
    @pytest.mark.parametrize("mode", ["lower", "upper", "mixed"])
    @pytest.mark.parametrize("wrapper", ["{}", "  {}  ", "\t{}\n"])
    def test_require_seaborn_context_normalizes(
        self,
        context: SeabornContext,
        mode: str,
        wrapper: str,
    ) -> None:
        cased = (
            context.upper()
            if mode == "upper"
            else _alternate_case(context)
            if mode == "mixed"
            else context
        )
        candidate = wrapper.format(cased)
        result = require_seaborn_context({_KEY: candidate}, _KEY, _TABLE)
        assert result == context
        assert is_seaborn_context(result)

    @pytest.mark.parametrize(
        "invalid",
        ["", "   ", "presentation", 42, False, None],
    )
    def test_require_seaborn_context_rejects_invalid(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_seaborn_context(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("palette", _VALID_PALETTES)
    @pytest.mark.parametrize("mode", ["lower", "upper", "mixed"])
    @pytest.mark.parametrize("wrapper", ["{}", "  {}  ", "\t{}\n"])
    def test_require_seaborn_palette_normalizes(
        self,
        palette: SeabornPalette,
        mode: str,
        wrapper: str,
    ) -> None:
        cased = (
            palette.upper()
            if mode == "upper"
            else _alternate_case(palette)
            if mode == "mixed"
            else palette
        )
        candidate = wrapper.format(cased)
        result = require_seaborn_palette({_KEY: candidate}, _KEY, _TABLE)
        assert result == palette
        assert is_seaborn_palette(result)

    @pytest.mark.parametrize(
        "invalid",
        ["", "   ", "viridis", "deep7", 99, True, None],
    )
    def test_require_seaborn_palette_rejects_invalid(
        self,
        invalid: object,
    ) -> None:
        table: dict[str, object] = {} if invalid is None else {_KEY: invalid}
        with pytest.raises(TypeError) as exception_info:
            _ = require_seaborn_palette(table, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)


class TestOptionalGetters:
    def test_optional_non_empty_str_list_none_and_missing(self) -> None:
        assert optional_non_empty_str_list({}, _KEY, _TABLE) is None
        assert optional_non_empty_str_list({_KEY: None}, _KEY, _TABLE) is None

    def test_optional_non_empty_str_list_valid_returns_isolated_copy(
        self,
    ) -> None:
        items = ["a", "b"]
        original_snapshot = list(items)
        result = optional_non_empty_str_list({_KEY: items}, _KEY, _TABLE)
        assert result == items
        assert result is not items
        assert result is not None

        result.append("mutated")
        assert items == original_snapshot

    @pytest.mark.parametrize("invalid", [[], [" "], ["a", 1], "a", True])
    def test_optional_non_empty_str_list_rejects_invalid(
        self,
        invalid: object,
    ) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_non_empty_str_list({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_int_none_missing_and_valid(self) -> None:
        assert optional_int({}, _KEY, _TABLE) is None
        assert optional_int({_KEY: None}, _KEY, _TABLE) is None
        assert optional_int({_KEY: -7}, _KEY, _TABLE) == -7

    @pytest.mark.parametrize("invalid", [True, False, 1.0, "7", []])
    def test_optional_int_rejects_invalid(self, invalid: object) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_int({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_positive_int_none_and_missing(self) -> None:
        assert optional_positive_int({}, _KEY, _TABLE) is None
        assert optional_positive_int({_KEY: None}, _KEY, _TABLE) is None

    @pytest.mark.parametrize("value", [1, 2, 100])
    def test_optional_positive_int_valid(self, value: int) -> None:
        result = optional_positive_int({_KEY: value}, _KEY, _TABLE)
        assert result == value
        assert type(result) is int

    @pytest.mark.parametrize("value", [0, -1, -50])
    def test_optional_positive_int_rejects_non_positive(
        self,
        value: int,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = optional_positive_int({_KEY: value}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, 1.0, 1.5, "1", [], {}])
    def test_optional_positive_int_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_positive_int({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_non_negative_int_none_and_missing(self) -> None:
        assert optional_non_negative_int({}, _KEY, _TABLE) is None
        assert optional_non_negative_int({_KEY: None}, _KEY, _TABLE) is None

    @pytest.mark.parametrize("value", [0, 1, 100])
    def test_optional_non_negative_int_valid(self, value: int) -> None:
        result = optional_non_negative_int({_KEY: value}, _KEY, _TABLE)
        assert result == value
        assert type(result) is int

    @pytest.mark.parametrize("value", [-1, -50])
    def test_optional_non_negative_int_rejects_negative(
        self,
        value: int,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = optional_non_negative_int({_KEY: value}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, 0.0, 1.0, "0", [], {}])
    def test_optional_non_negative_int_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_non_negative_int({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_float_none_missing_and_valid(self) -> None:
        assert optional_float({}, _KEY, _TABLE) is None
        assert optional_float({_KEY: None}, _KEY, _TABLE) is None
        assert optional_float({_KEY: 3}, _KEY, _TABLE) == 3.0
        assert optional_float({_KEY: -2.5}, _KEY, _TABLE) == -2.5

    @pytest.mark.parametrize("invalid", [True, False, "2.5", []])
    def test_optional_float_rejects_invalid(self, invalid: object) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_float({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_non_negative_float_none_and_missing(self) -> None:
        assert optional_non_negative_float({}, _KEY, _TABLE) is None
        assert optional_non_negative_float({_KEY: None}, _KEY, _TABLE) is None

    @pytest.mark.parametrize(
        "raw, expected",
        [
            (0, 0.0),
            (0.0, 0.0),
            (-0.0, 0.0),
            (1, 1.0),
            (0.001, 0.001),
            (2.5, 2.5),
            (math.inf, math.inf),
        ],
    )
    def test_optional_non_negative_float_valid(
        self,
        raw: float,
        expected: float,
    ) -> None:
        result = optional_non_negative_float({_KEY: raw}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert result == expected

    def test_optional_non_negative_float_nan_returns_nan(self) -> None:
        result = optional_non_negative_float({_KEY: math.nan}, _KEY, _TABLE)
        assert isinstance(result, float)
        assert math.isnan(result)

    @pytest.mark.parametrize(
        "raw",
        [-0.001, -1, -1.0, -math.inf],
    )
    def test_optional_non_negative_float_rejects_negative(
        self,
        raw: float,
    ) -> None:
        with pytest.raises(ValueError) as exception_info:
            _ = optional_non_negative_float({_KEY: raw}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    @pytest.mark.parametrize("invalid", [True, False, "1.0", [], {}])
    def test_optional_non_negative_float_rejects_bad_types(
        self,
        invalid: object,
    ) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_non_negative_float({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

    def test_optional_bool_none_missing_and_valid(self) -> None:
        assert optional_bool({}, _KEY, _TABLE) is None
        assert optional_bool({_KEY: None}, _KEY, _TABLE) is None
        assert optional_bool({_KEY: True}, _KEY, _TABLE) is True
        assert optional_bool({_KEY: False}, _KEY, _TABLE) is False

    @pytest.mark.parametrize("invalid", [0, 1, "true", []])
    def test_optional_bool_rejects_invalid(self, invalid: object) -> None:
        with pytest.raises(TypeError) as exception_info:
            _ = optional_bool({_KEY: invalid}, _KEY, _TABLE)
        _assert_error_contains_context(exception_info)

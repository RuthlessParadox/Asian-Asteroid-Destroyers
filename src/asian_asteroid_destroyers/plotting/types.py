from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from typing_extensions import TypeIs

ColorSpec = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)

LineStyle = Literal["solid", "dotted", "dashed", "dashdot", "None"]
_LINE_STYLES: frozenset[str] = frozenset(
    {"solid", "dotted", "dashed", "dashdot", "None"}
)

Marker = Literal[
    ".",
    ",",
    "o",
    "v",
    "^",
    "<",
    ">",
    "1",
    "2",
    "3",
    "4",
    "8",
    "s",
    "p",
    "P",
    "*",
    "h",
    "H",
    "+",
    "x",
    "X",
    "D",
    "d",
    "|",
    "_",
    "None",
    "none",
    " ",
    "",
]
_MARKERS: frozenset[str] = frozenset(
    {
        ".",
        ",",
        "o",
        "v",
        "^",
        "<",
        ">",
        "1",
        "2",
        "3",
        "4",
        "8",
        "s",
        "p",
        "P",
        "*",
        "h",
        "H",
        "+",
        "x",
        "X",
        "D",
        "d",
        "|",
        "_",
        "None",
        "none",
        " ",
        "",
    }
)

SeabornStyle = Literal["white", "dark", "whitegrid", "darkgrid", "ticks"]
_SEABORN_STYLES: frozenset[str] = frozenset(
    {"white", "dark", "whitegrid", "darkgrid", "ticks"}
)

SeabornContext = Literal["paper", "notebook", "talk", "poster"]
_SEABORN_CONTEXTS: frozenset[str] = frozenset(
    {"paper", "notebook", "talk", "poster"}
)

SeabornPalette = Literal[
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
]
_SEABORN_PALETTES: frozenset[str] = frozenset(
    {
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
    }
)


def is_line_style(value: str) -> TypeIs[LineStyle]:
    return value in _LINE_STYLES


def is_marker(value: str) -> TypeIs[Marker]:
    return value in _MARKERS


def is_seaborn_style(value: str) -> TypeIs[SeabornStyle]:
    return value in _SEABORN_STYLES


def is_seaborn_context(value: str) -> TypeIs[SeabornContext]:
    return value in _SEABORN_CONTEXTS


def is_seaborn_palette(value: str) -> TypeIs[SeabornPalette]:
    return value in _SEABORN_PALETTES

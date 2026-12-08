from typing import Literal

ColorSpec = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)
LineStyle = Literal["solid", "dotted", "dashed", "dashdot", "None"]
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

SeabornStyle = Literal["white", "dark", "whitegrid", "darkgrid", "ticks"]
SeabornContext = Literal["paper", "notebook", "talk", "poster"]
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

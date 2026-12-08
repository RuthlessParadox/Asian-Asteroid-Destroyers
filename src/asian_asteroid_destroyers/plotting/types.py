from typing import Literal

ColorSpec = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)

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
